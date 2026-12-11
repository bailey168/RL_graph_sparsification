"""Refinement round r: fine-tune the reward predictor on the agent's masks (RL v6, 2026-12-10).

Round r of a λ chain (rl.sparsity_lambda):
  previous predictor = the shared {FC}/{TEST}/predictor/ (r = 1) or lam{λ}_r{r-1}/predictor/ (r >= 2)
  previous agent     = lam{λ}/agent/ (r = 1) or lam{λ}_r{r-1}/agent/ (r >= 2)
1. The previous agent prunes half A (the predictor's train subjects), val and test greedily under rl.greedy_stop
   (scored by the previous predictor, as in final_gnn.py).
2. A fixed, seeded half of each set keeps those agent-stopped masks; the other half gets random masks at every keep
   level: redrawn every batch on train (the original mask augmentation), fixed level-stratified masks on val / test.
3. The previous predictor is fine-tuned from its weights on half A with rl.refine.training (merged over training:):
   lower lr, no warmup, short patience, no collapse retry. Early stopping on val MSE with the same mixed masks.
Output in lam{λ}_r{r}/predictor/ (the same files as a predictor stage, so load_frozen_predictor and the summaries read it):
  model.pt, config.yaml, losses.csv, test_predictions.csv, best_trial.json, timing.json, metrics.json (written last).
metrics.json holds val/test R² before (the previous predictor) and after, on: the agent masks of every subject
('agent'), level-stratified random masks ('random'), top-|raw FC| masks with each subject's agent keep count ('topk',
same sparsity as the agent, the top-K rule) and the full graphs ('full'), so forgetting is visible.
Then the agent of round r is fine-tuned from the previous agent on this predictor (rl/train_agent.py with
rl.variant=r{r} rl.predictor_variant=r{r} rl.init_agent_variant=<previous>), and rl/final_gnn.py trains a fresh final
GNN on its masks.

Skips (exit 0) when the previous agent keeps every edge on val: there are no agent masks to learn from.

Example:
    python rl/refine_predictor.py --config configs/rl_v6.yaml --tests GF --round 1 --set rl.sparsity_lambda=0.06
"""
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated", category=FutureWarning)

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import deep_merge, snapshot
from common.models import build_model, graph_format
from common.train import fit
from rl.env import PruningEnv
from rl.final_gnn import agent_keeps_all
from rl.masking import stratified_masks
from rl.ppo import run_greedy
from rl.predictor import STUDY_FILES, clear_stage, raw_fc_magnitude
from rl.setup import (base_parser, get_device, greedy_stop_rule, load_cli_config, load_rl_data, run_tag,
                      sparsity_lambda, stage_dir)
from rl.similarity import keep_topk_by
from rl.study import make_masked_loaders, original_scale_metrics, predict_masked
from rl.timing import StageTimer
from rl.train_agent import load_agent
from topk.run_optuna import write_best_artifacts
from topk.run_sweep import free_memory, write_json

SETS = {'train': 'train_pred', 'val': 'val', 'test': 'test'}


def round_variant(r):
    """Run variant of refinement round r (None = round 0, the main run lam{λ}/)."""
    return None if r == 0 else f'r{r}'


def round_dirs(cfg, fc_type, test, r):
    """(previous predictor dir, previous agent dir, output predictor dir) for round r >= 1."""
    lam = sparsity_lambda(cfg)
    base = stage_dir(cfg, fc_type, test)
    prev = round_variant(r - 1)
    prev_pred = (stage_dir(cfg, fc_type, test, 'predictor') if prev is None
                 else os.path.join(base, run_tag(lam, prev), 'predictor'))
    prev_agent = stage_dir(cfg, fc_type, test, 'agent', lam, prev)
    return prev_pred, prev_agent, os.path.join(base, run_tag(lam, round_variant(r)), 'predictor')


def load_gnn(model_dir, data, device, trainable=False):
    with open(os.path.join(model_dir, 'config.yaml')) as f:
        model_cfg = yaml.safe_load(f)['model']
    model = build_model(model_cfg, data.num_nodes, data.demo_dim)
    model.load_state_dict(torch.load(os.path.join(model_dir, 'model.pt'), map_location='cpu'))
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(trainable)
    return model.train() if trainable else model.eval(), model_cfg


def half_rows(n, generator):
    """(n,) bool: a fixed random half of the rows (True = random masks, False = agent masks)."""
    rows = torch.zeros(n, dtype=torch.bool)
    rows[torch.randperm(n, generator=generator)[:n // 2]] = True
    return rows


def eval_masks(model, data, sets, agent_masks, eval_random):
    """{split_masktype_r2: value} for val / test (see the module docstring)."""
    out = {}
    y_pre = data.preprocessors['y']
    for split in ('val', 'test'):
        subjects = sets[split]
        agent = agent_masks[split].to(subjects.y.device)
        k = agent.sum(1)
        masks = {'agent': agent, 'random': eval_random[split].to(subjects.y.device),
                 'topk': keep_topk_by(raw_fc_magnitude(subjects, data.preprocessors['edge']), k),
                 'full': torch.ones_like(agent)}
        for name, mask in masks.items():
            pred = predict_masked(model, subjects, mask, data)
            out[f'{split}_{name}_r2'] = original_scale_metrics(subjects.y, pred, y_pre)['r2']
    return out


def refine(cfg, fc_type, test, r, data, out_dir, device, timer):
    rl_cfg = cfg['rl']
    seed, n_steps = rl_cfg['seed'], rl_cfg['n_steps']
    prev_pred, prev_agent, _ = round_dirs(cfg, fc_type, test, r)
    rule = greedy_stop_rule(rl_cfg)
    sets = {name: data.sets[src] for name, src in SETS.items()}

    with timer.section('agent_masks'):
        predictor, model_cfg = load_gnn(prev_pred, data, device)
        policy = load_agent(cfg, data, prev_agent, device)
        env = PruningEnv(predictor, data, n_steps, sparsity_lambda=sparsity_lambda(cfg))
        agent_masks = {name: run_greedy(policy, env, subjects, rl_cfg['ppo']['eval_batch_size'], rule)['mask']
                       for name, subjects in sets.items()}
        del policy, env, predictor
        free_memory()

    generator = torch.Generator().manual_seed(seed + 11)   # the same halves in every round
    random_rows = {name: half_rows(len(subjects), generator) for name, subjects in sets.items()}
    eval_random = {name: stratified_masks(len(sets[name]), data.num_edges, n_steps, generator) for name in ('val', 'test')}
    masks = {'train': agent_masks['train']}
    for name in ('val', 'test'):   # fixed mixed masks: agent masks on one half, stratified random masks on the other
        m = agent_masks[name].clone()
        m[random_rows[name]] = eval_random[name][random_rows[name]]
        masks[name] = m

    with timer.section('eval_before'):
        before_model, _ = load_gnn(prev_pred, data, device)
        before = eval_masks(before_model, data, sets, agent_masks, eval_random)
        del before_model

    train_cfg = deep_merge(cfg['training'], rl_cfg.get('refine', {}).get('training', {}))
    with timer.section('fine_tune'):
        loaders = make_masked_loaders(sets, masks, data, train_cfg['batch_size'], seed + 100 * r, n_steps,
                                      graph_format(model_cfg), random_rows={'train': random_rows['train']})
        model, _ = load_gnn(prev_pred, data, device, trainable=True)
        start = time.time()
        result = fit(model, loaders, train_cfg, device, data.preprocessors['y'])
        os.makedirs(out_dir, exist_ok=True)
        write_best_artifacts(out_dir, None, model, result)
        with open(os.path.join(out_dir, 'config.yaml'), 'w') as f:
            yaml.safe_dump(snapshot({**cfg, 'model': model_cfg, 'training': train_cfg}, fc=fc_type, test=test,
                                    stage='refine_predictor', refine_round=r, previous_predictor=prev_pred,
                                    previous_agent=prev_agent), f, sort_keys=False)

    with timer.section('eval_after'):
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        after = eval_masks(model, data, sets, agent_masks, eval_random)
    timer.finish()

    keep = {name: agent_masks[name].sum(1).float() / data.num_edges for name in sets}
    row = {'fc': fc_type, 'test': test, 'stage': 'refine_predictor', 'sparsity_lambda': sparsity_lambda(cfg),
           'refine_round': r, 'greedy_stop': rule, 'n_train': len(sets['train']),
           'n_train_agent_masks': int((~random_rows['train']).sum()),
           **{f'{name}_agent_keep_frac_mean': keep[name].mean().item() for name in sets},
           **{f'{name}_agent_keep_frac_sd': keep[name].std().item() for name in sets},
           'best_val_loss': result['best_val_loss'], 'best_epoch': result['best_epoch'],
           'epochs_run': result['epochs_run'], 'fine_tune_minutes': (time.time() - start) / 60,
           **{f'{k}_before': v for k, v in before.items()}, **{f'{k}_after': v for k, v in after.items()},
           **result['metrics'], **timer.flat()}
    write_json(os.path.join(out_dir, 'metrics.json'), row)   # written last: marks the stage as complete
    return row


def main():
    parser = base_parser("Refinement: fine-tune the reward predictor on the previous agent's masks")
    parser.add_argument('--round', type=int, required=True, help='Refinement round r >= 1')
    args = parser.parse_args()
    if args.round < 1:
        parser.error("--round must be >= 1 (round 0 is the plain predictor + agent)")
    cfg, fc_types, tests = load_cli_config(args)
    if (cfg['rl'].get('action') or 'edges') != 'edges':
        parser.error("Refinement rounds are for the edge action only (rl.action: edges)")
    device = get_device()
    failed = False
    for test in tests:
        for fc_type in fc_types:
            prev_pred, prev_agent, out_dir = round_dirs(cfg, fc_type, test, args.round)
            label = f"{fc_type}|{test}|{run_tag(sparsity_lambda(cfg), round_variant(args.round))}"
            if args.overwrite:
                clear_stage(out_dir, STUDY_FILES)
            if os.path.exists(os.path.join(out_dir, 'metrics.json')):
                print(f"[{label}] Refined predictor complete, skipping")
                continue
            for path in (prev_pred, prev_agent):
                if not os.path.exists(os.path.join(path, 'metrics.json')):
                    print(f"[{label}] Missing previous round ({path}/metrics.json)")
                    failed = True
                    break
            else:
                if agent_keeps_all(prev_agent, greedy_stop_rule(cfg['rl'])):
                    print(f"[{label}] The previous agent keeps every edge: nothing to refine on; skipped")
                    continue
                print(f"\n=== {label}: fine-tune the reward predictor on {prev_agent} ===")
                try:
                    timer = StageTimer(out_dir, device)
                    with timer.section('load_data'):
                        data = load_rl_data(cfg, test, fc_type, device, args.max_subjects, save=False)
                    row = refine(cfg, fc_type, test, args.round, data, out_dir, device, timer)
                    print(f"  val R² agent masks {row['val_agent_r2_before']:.4f} -> {row['val_agent_r2_after']:.4f}, "
                          f"random {row['val_random_r2_before']:.4f} -> {row['val_random_r2_after']:.4f}, "
                          f"full {row['val_full_r2_before']:.4f} -> {row['val_full_r2_after']:.4f} | "
                          f"{row['time_total_min']:.1f} min")
                except Exception:   # noqa: BLE001
                    traceback.print_exc()
                    failed = True
                finally:
                    free_memory()
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
