"""Stage 3: prune every subject with the trained agent, then train the final GATv2 on the agent-stopped graphs.

The best stage-2 agent prunes each train (A+B), val and test subject greedily until it STOPs (or reaches 0 edges).
A fresh GATv2 is then trained on the train subjects' stopped graphs, early-stopped on val MSE and evaluated once on
test. Each subject has its own sparsity. rl.gnn_tuning: 'fixed' (default) uses the model / training blocks of
configs/rl.yaml; 'optuna' tunes it with the same Optuna setup as the top-K sweep (search space, trials, seed, TPE).

Output in {output_dir}/{FC}/{TEST}/lam{λ}/final/ (λ = rl.sparsity_lambda; the agent from .../lam{λ}/agent/):
  stopped_masks_{split}.npy (n, E) bool   removal_step_{split}.npy (n, E) int8 (-1 = kept)   stop_step_{split}.npy
  eids_{split}.npy   model.pt, config.yaml, losses.csv, test_predictions.csv, best_trial.json
  (+ study.db, trials.csv, best_params.json, plots/ with Optuna)   timing.json (minutes per component)
  metrics.json (written last; includes time_*_min, {predictor,agent,final}_minutes and pipeline_minutes_total, the
  whole run's compute time summed from the three stages' timing.json). Also appends a row to {output_dir}/results.csv, then runs rl/summarize.py.

--extra-seeds S [S ...] (2026-12-11): extra training seeds of the final GNN on the SAME agent masks (read from
final/stopped_masks_*.npy; the agent is not run again), each in final/seed{S}/ (model.pt, losses.csv, best_trial.json,
config.yaml, test_predictions.csv). The main run in final/ is seed rl.seed. final/metrics.json then gains
{train,val,test}_r2_seed{S} for every seed (main included), {val,test}_r2_seeds_mean / _sd and n_final_seeds, and the
run's row in results.csv is replaced. Fixed architecture only; seeds that already have best_trial.json are skipped, so
a final GNN that is complete with all its seeds is skipped entirely. Without a finished main run, it is trained first.

--skip-if-keep-all: skip the run (exit 0) when the greedy agent keeps every edge on val (mean keep >= 0.999): its
final GNN would be the full-graph GATv2, i.e. the top-K keep 1.0 baseline that already exists. Only checked when the
agent was evaluated with the same greedy STOP rule.

Greedy STOP rule: rl.greedy_stop ('threshold' default, or 'median'). To build a final GNN with the median rule from an
existing agent, give the run its own variant and point it at the agent (rl.agent_variant, 'main' = the main run):
    python rl/final_gnn.py --tests GF --set rl.sparsity_lambda=0.06 rl.variant=median rl.agent_variant=main \
        rl.greedy_stop=median          # agent from lam0.06/agent, final GNN in lam0.06_median/final

Example:
    python rl/final_gnn.py --tests GF --max-subjects 2000 --max-epochs 5 --set rl.sparsity_lambda=0.02
"""
import fcntl
import io
import json
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated", category=FutureWarning)

import numpy as np
import optuna
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl.env import PruningEnv
from rl.ppo import greedy_metrics, run_greedy
from rl.predictor import STUDY_FILES, clear_stage
from rl.setup import (SPLITS, agent_variant, base_parser, get_device, greedy_stop_rule, load_cli_config, load_rl_data,
                      pipeline_stage_dirs, rl_action, run_tag, run_variant, sparsity_lambda, stage_dir)
from rl.study import gnn_tuning_mode, run_fixed_training, train_stage_gnn
from rl.summarize import auto_summarize
from rl.train_agent import load_agent, load_frozen_predictor
from rl.timing import StageTimer, pipeline_timing
from topk.run_sweep import append_row, free_memory, write_json

KEEP_ALL_FRAC = 0.999   # --skip-if-keep-all: an agent at or above this greedy val mean keep counts as keeping all


def agent_keeps_all(agent_dir, stop_rule='threshold'):
    """True when the finished agent's greedy val mean keep fraction is >= KEEP_ALL_FRAC under the same greedy STOP rule
    (False if not finished, or if its metrics were computed with another rule)."""
    path = os.path.join(agent_dir, 'metrics.json')
    if not os.path.exists(path):
        return False
    with open(path) as f:
        metrics = json.load(f)
    if (metrics.get('greedy_stop') or 'threshold') != stop_rule:
        return False
    return metrics.get('val_keep_frac_mean', 0.0) >= KEEP_ALL_FRAC


def prune_all(cfg, data, predictor, policy, out_dir):
    """Greedy agent masks for train/val/test, saved as .npy. Returns ({split: mask tensor}, frozen-predictor metrics)."""
    lam = sparsity_lambda(cfg)
    env = PruningEnv(predictor, data, cfg['rl']['n_steps'], sparsity_lambda=lam, action=rl_action(cfg['rl']))
    masks, metrics = {}, {}
    stop_rule = greedy_stop_rule(cfg['rl'])
    for name in SPLITS:
        subjects = data.sets[name]
        res = run_greedy(policy, env, subjects, cfg['rl']['ppo']['eval_batch_size'], stop_rule)
        np.save(os.path.join(out_dir, f'stopped_masks_{name}.npy'), res['mask'].numpy())
        np.save(os.path.join(out_dir, f'removal_step_{name}.npy'), res['removal_step'].numpy())
        np.save(os.path.join(out_dir, f'stop_step_{name}.npy'), res['stop_step'].numpy().astype(np.int8))
        np.save(os.path.join(out_dir, f'eids_{name}.npy'), subjects.eid.cpu().numpy())
        masks[name] = res['mask']
        metrics.update(greedy_metrics(res, subjects, data.preprocessors['y'], data.num_edges, f'predictor_{name}_',
                                      lam))
    return masks, metrics


def run_final(cfg, fc_type, test, data, out_dir, device, n_trials, timer):
    os.makedirs(out_dir, exist_ok=True)
    agent_dir = stage_dir(cfg, fc_type, test, 'agent')
    if not os.path.exists(os.path.join(agent_dir, 'metrics.json')):
        raise FileNotFoundError(f"Run rl/train_agent.py first (no {agent_dir}/metrics.json)")
    with timer.section('load_models'):
        predictor = load_frozen_predictor(cfg, fc_type, test, data, device)
        policy = load_agent(cfg, data, agent_dir, device)
    policy_fixed_keep = (None if policy.fixed_stop_step is None
                         else 1 - policy.fixed_stop_step / cfg['rl']['n_steps'])
    with timer.section('prune_all'):
        masks, predictor_metrics = prune_all(cfg, data, predictor, policy, out_dir)
    del predictor, policy
    free_memory()

    sets = {name: data.sets[name] for name in SPLITS}
    with timer.section('gnn_training'):
        res = train_stage_gnn(cfg, out_dir, f"{fc_type}|{test}|final", data, sets, masks, device, n_trials)
    timer.finish()
    saved = res['saved']
    keep = {name: masks[name].sum(1).float() / data.num_edges for name in SPLITS}
    row = {'fc': fc_type, 'test': test, 'stage': 'final', 'sparsity_lambda': sparsity_lambda(cfg),
           'variant': run_variant(cfg), 'agent_variant': agent_variant(cfg), 'greedy_stop': greedy_stop_rule(cfg['rl']),
           'fixed_keep': policy_fixed_keep, 'predictor_variant': cfg['rl'].get('predictor_variant') or '',
           'action': rl_action(cfg['rl']),
           'n_train': len(sets['train']), 'n_val': len(sets['val']), 'n_test': len(sets['test']),
           **{f'{name}_keep_frac_mean': keep[name].mean().item() for name in SPLITS},
           **{f'{name}_keep_frac_sd': keep[name].std().item() for name in SPLITS},
           'best_trial': res['best_trial'], 'best_val_loss': res['best_val_loss'],
           'best_epoch': saved['best_epoch'], 'epochs_run': saved['epochs_run'],
           'n_trials_complete': res['states']['complete'], 'n_pruned': res['states']['pruned'],
           'n_failed': res['states']['failed'], 'study_minutes': res['study_minutes'],
           **{k: saved[k] for k in saved if k.split('_')[0] in SPLITS},
           **predictor_metrics, **res['best_values'], **res.get('retry', {}), **timer.flat(),
           **pipeline_timing(pipeline_stage_dirs(cfg, fc_type, test))}
    write_json(os.path.join(out_dir, 'metrics.json'), row)   # written last: marks the stage as complete
    return row


SEED_SPLITS = ('train', 'val', 'test')
RUN_KEYS = ('fc', 'test', 'sparsity_lambda', 'variant')


def seed_dir(out_dir, seed):
    return os.path.join(out_dir, f'seed{seed}')


def pending_seeds(out_dir, seeds):
    """Extra seeds without a finished run (best_trial.json) in final/seed{s}/."""
    return [s for s in seeds if not os.path.exists(os.path.join(seed_dir(out_dir, s), 'best_trial.json'))]


def saved_masks(out_dir, device):
    """The agent-stopped masks the main final GNN was trained on ({split: (n, E) bool tensor})."""
    return {name: torch.from_numpy(np.load(os.path.join(out_dir, f'stopped_masks_{name}.npy'))).to(device)
            for name in SPLITS}


SEED_EPOCH_KEYS = ('best_epoch', 'epochs_run')


def seed_metrics(metrics, out_dir, main_seed, seeds):
    """metrics.json fields for every finished seed: {split}_r2_seed{s}, {val,test}_r2_seeds_mean / _sd, n_final_seeds,
    and (2026-12-11) best_epoch_seed{s} / epochs_run_seed{s}, to see which seeds ran into training.max_epochs.
    The main run (final/) is main_seed."""
    per_seed = {main_seed: {f'{name}_r2': metrics[f'{name}_r2'] for name in SEED_SPLITS}}
    epochs = {main_seed: {k: metrics.get(k) for k in SEED_EPOCH_KEYS}}
    for s in seeds:
        path = os.path.join(seed_dir(out_dir, s), 'best_trial.json')
        if os.path.exists(path):
            with open(path) as f:
                saved = json.load(f)
            per_seed[s] = {f'{name}_r2': saved[f'{name}_r2'] for name in SEED_SPLITS}
            epochs[s] = {k: saved.get(k) for k in SEED_EPOCH_KEYS}
    out = {f'{name}_r2_seed{s}': v[f'{name}_r2'] for s, v in sorted(per_seed.items()) for name in SEED_SPLITS}
    out.update({f'{k}_seed{s}': v[k] for s, v in sorted(epochs.items()) for k in SEED_EPOCH_KEYS})
    for name in ('val', 'test'):
        vals = np.array([v[f'{name}_r2'] for v in per_seed.values()])
        out[f'{name}_r2_seeds_mean'] = float(vals.mean())
        out[f'{name}_r2_seeds_sd'] = float(vals.std(ddof=1)) if len(vals) > 1 else float('nan')
    out['n_final_seeds'] = len(per_seed)
    out['final_seeds'] = ' '.join(str(s) for s in sorted(per_seed))
    return out


def replace_row(path, row, keys=RUN_KEYS):
    """Replace the row matching `keys` in a results CSV (or append it), under the same file lock as append_row."""
    with open(path, 'a+', newline='') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            text = f.read()
            df = pd.read_csv(io.StringIO(text)) if text.strip() else pd.DataFrame()
            new = pd.DataFrame([row])
            if len(df):
                same = np.ones(len(df), dtype=bool)
                for k in keys:
                    a, b = df[k] if k in df else pd.Series([None] * len(df)), row.get(k)
                    same &= (a.fillna('').astype(str) == ('' if b is None else str(b))).to_numpy()
                df = df[~same]
            out = pd.concat([df, new], ignore_index=True)
            f.seek(0)
            f.truncate()
            out.to_csv(f, index=False)
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def run_extra_seeds(cfg, fc_type, test, data, out_dir, seeds, device, results_path):
    """Train the pending extra seeds on the saved agent masks, then update metrics.json and the results.csv row."""
    masks = saved_masks(out_dir, device)
    sets = {name: data.sets[name] for name in SPLITS}
    for s in pending_seeds(out_dir, seeds):
        print(f"  extra seed {s}: training on the saved agent masks")
        res = run_fixed_training(cfg, seed_dir(out_dir, s), f"{fc_type}|{test}|final|seed{s}", data, sets, masks,
                                 device, seed=s)
        print(f"    test R²={res['saved']['test_r2']:.4f} (val {res['saved']['val_r2']:.4f}, best epoch "
              f"{res['saved']['best_epoch']}, {res['study_minutes']:.1f} min)")
    return update_seed_metrics(cfg, out_dir, seeds, results_path)


def update_seed_metrics(cfg, out_dir, seeds, results_path):
    """Add the per-seed / mean / SD fields to final/metrics.json and replace the run's results.csv row."""
    with open(os.path.join(out_dir, 'metrics.json')) as f:
        metrics = json.load(f)
    metrics.update(seed_metrics(metrics, out_dir, int(cfg['rl']['seed']), seeds))
    write_json(os.path.join(out_dir, 'metrics.json'), metrics)
    replace_row(results_path, metrics)
    return metrics


def main():
    parser = base_parser("Stage 3: final GNN on agent-stopped graphs")
    parser.add_argument('--n-trials', type=int, help='Override optuna.n_trials (rl.gnn_tuning=optuna only)')
    parser.add_argument('--max-epochs', type=int, help='Override training.max_epochs')
    parser.add_argument('--no-summary', action='store_true', help="Don't run rl/summarize.py at the end")
    parser.add_argument('--skip-if-keep-all', action='store_true',
                        help='Skip when the agent keeps every edge on val (final GNN = full-graph top-K keep 1.0)')
    parser.add_argument('--extra-seeds', nargs='+', type=int, default=[],
                        help='Extra training seeds on the same agent masks (final/seed{S}/), see the module docstring')
    args = parser.parse_args()
    cfg, fc_types, tests = load_cli_config(args)
    if args.extra_seeds and gnn_tuning_mode(cfg) != 'fixed':
        parser.error("--extra-seeds needs rl.gnn_tuning=fixed")
    if int(cfg['rl']['seed']) in args.extra_seeds:
        parser.error(f"--extra-seeds must differ from rl.seed ({cfg['rl']['seed']}), the main run's seed")
    if args.max_epochs is not None:
        cfg['training']['max_epochs'] = args.max_epochs
    n_trials = args.n_trials or cfg['optuna']['n_trials']
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = get_device()
    if gnn_tuning_mode(cfg) == 'fixed':
        if args.n_trials is not None:
            print("Note: --n-trials is ignored with rl.gnn_tuning=fixed")
        print(f"Using device: {device} | fixed GNN architecture (rl.gnn_tuning=fixed)")
    else:
        print(f"Using device: {device} | Optuna, {n_trials} trials")
    results_path = os.path.join(cfg['paths']['output_dir'], 'results.csv')

    failed = False
    for test in tests:
        for fc_type in fc_types:
            out_dir = stage_dir(cfg, fc_type, test, 'final')
            if args.overwrite:
                clear_stage(out_dir, STUDY_FILES)
            main_done = os.path.exists(os.path.join(out_dir, 'metrics.json'))
            seeds_todo = pending_seeds(out_dir, args.extra_seeds)
            if main_done and not seeds_todo:
                print(f"[{fc_type}|{test}] Final GNN complete{' with every extra seed' if args.extra_seeds else ''}, "
                      f"skipping")
                if args.extra_seeds:   # keep metrics.json / results.csv in step (e.g. after a crash mid-update)
                    try:
                        update_seed_metrics(cfg, out_dir, args.extra_seeds, results_path)
                    except Exception:   # noqa: BLE001
                        traceback.print_exc()
                        failed = True
                continue
            if main_done:
                print(f"\n=== {fc_type} | {test} | final GNN | {run_tag(sparsity_lambda(cfg), run_variant(cfg))}: "
                      f"extra seeds {seeds_todo} ===")
                try:
                    data = load_rl_data(cfg, test, fc_type, device, args.max_subjects, save=False)
                    row = run_extra_seeds(cfg, fc_type, test, data, out_dir, args.extra_seeds, device, results_path)
                    print(f"  test R² over {row['n_final_seeds']} seeds: {row['test_r2_seeds_mean']:.4f} ± "
                          f"{row['test_r2_seeds_sd']:.4f} (val {row['val_r2_seeds_mean']:.4f} ± "
                          f"{row['val_r2_seeds_sd']:.4f})")
                except Exception:   # noqa: BLE001
                    traceback.print_exc()
                    failed = True
                finally:
                    free_memory()
                continue
            if args.skip_if_keep_all and agent_keeps_all(stage_dir(cfg, fc_type, test, 'agent'),
                                                         greedy_stop_rule(cfg['rl'])):
                print(f"[{fc_type}|{test}] {run_tag(sparsity_lambda(cfg), run_variant(cfg))}: agent keeps every edge; "
                      f"final GNN = full-graph top-K keep 1.0; skipped")
                continue
            print(f"\n=== {fc_type} | {test} | final GNN on agent-stopped graphs | "
                  f"{run_tag(sparsity_lambda(cfg), run_variant(cfg))} ===")
            try:
                timer = StageTimer(out_dir, device)
                with timer.section('load_data'):
                    data = load_rl_data(cfg, test, fc_type, device, args.max_subjects, save=False)
                row = run_final(cfg, fc_type, test, data, out_dir, device, n_trials, timer)
                append_row(results_path, row)
                if args.extra_seeds:
                    row = run_extra_seeds(cfg, fc_type, test, data, out_dir, args.extra_seeds, device, results_path)
                print(f"  test R²={row['test_r2']:.4f} R²corr={row['test_r2_corr']:.4f} | "
                      f"edges kept {row['test_keep_frac_mean']:.2f}±{row['test_keep_frac_sd']:.2f} | "
                      f"frozen predictor test R²={row['predictor_test_r2']:.4f}")
                print(f"  minutes: predictor {row['predictor_minutes'] or 0:.1f} + agent {row['agent_minutes'] or 0:.1f}"
                      f" + final {row['final_minutes']:.1f} = {row['pipeline_minutes_total']:.1f} total")
            except Exception:
                traceback.print_exc()
                failed = True
            finally:
                free_memory()

    if not args.no_summary:
        auto_summarize(cfg)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
