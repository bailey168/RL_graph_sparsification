"""Shared data setup for every RL stage: seed-0 split, A/B halves of train, train-fitted preprocessing, GPU tensors.

The split is the same seed-0 70/15/15 split as the top-K Optuna sweep (common.data.make_split). Train is split
again into half A ('train_pred', trains the reward predictor) and half B ('train_agent', trains the PPO agent).
Preprocessors (demographics, target, edge z-scores) are fit on the whole train split and shared by all stages.
Every stage recomputes this deterministically from the config, so stages can run as separate jobs.
"""
import argparse
import glob
import os
import re
from dataclasses import dataclass

import joblib
import numpy as np
import torch

from common.config import load_config
from common.data import (SPLITS, extract_arrays, graph_edge_features, load_subject_table, make_split,
                         node_stats_enabled, prepare_splits)
from rl.masking import ACTIONS, SubjectTensors
from rl.policy import GREEDY_STOP_RULES

RL_SPLITS = SPLITS + ('train_pred', 'train_agent')
STAGES = ('predictor', 'agent', 'final')


@dataclass
class RLData:
    sets: dict              # split name -> SubjectTensors (train, val, test, train_pred, train_agent)
    edge_list: torch.Tensor  # (E, 2) long, on the device
    node_names: list
    num_nodes: int
    preprocessors: dict      # 'demo', 'y', 'edge' (fit on train)
    halves: dict             # 'train_pred' / 'train_agent' -> positions within the train split
    self_loop_weight: float = 1.0   # graph.self_loop_weight: GCN predictor / policy self-loops (unused by GATv2)

    @property
    def num_edges(self):
        return self.edge_list.shape[0]

    @property
    def demo_dim(self):
        return self.sets['train'].demo.shape[1]


def base_parser(description):
    """CLI arguments shared by the rl/ scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', default='configs/rl.yaml')
    parser.add_argument('--fc', nargs='+', help='FC types (default: sweep.fc)')
    parser.add_argument('--tests', nargs='+', help='Cognitive tests (default: sweep.tests)')
    parser.add_argument('--max-subjects', type=int, help='Subsample subjects (smoke tests)')
    parser.add_argument('--overwrite', action='store_true', help='Redo this stage even if it finished')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='Config overrides')
    return parser


def load_cli_config(args):
    cfg = load_config(args.config, args.set)
    if cfg['graph']['edge_value'] != 'standardized':
        raise ValueError("The RL stage expects graph.edge_value: standardized")
    if cfg['model'].get('type') not in ('gatv2', 'gcn'):
        raise ValueError("The RL predictor / final GNN must be model.type gatv2 or gcn")
    if graph_edge_features(cfg) != ['z']:
        raise NotImplementedError("graph.edge_features other than [z] are top-K only for now: the RL predictor and "
                                  "final GNN use the z-scored edge value (the policy has rl.policy.edge_features)")
    action = rl_action(cfg['rl'])
    if action == 'nodes':
        if cfg['rl'].get('fixed_keep') is not None:
            raise ValueError("rl.fixed_keep is for the edge action only (rl.action: edges)")
        if cfg['rl'].get('predictor_variant') not in (None, '') or cfg['rl'].get('init_agent_variant') not in (None, ''):
            raise ValueError("Refinement rounds (rl.predictor_variant / rl.init_agent_variant) are for the edge action "
                             "only (rl.action: edges)")
    fc_types = args.fc or cfg['sweep'].get('fc') or list(cfg['fc_types'])
    tests = args.tests or cfg['sweep'].get('tests') or list(cfg['tests'])
    return cfg, fc_types, tests


LAMBDA_STAGES = ('agent', 'final')   # depend on rl.sparsity_lambda (and rl.variant); the predictor and splits/ are shared
VARIANT_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9-]*$')


def sparsity_lambda(cfg):
    return float(cfg['rl'].get('sparsity_lambda', 0.0))


def run_variant(cfg):
    """rl.variant: optional tag for an agent run that differs in something other than λ (e.g. 'bs1024' for the PPO
    batch-size ablation). None (default) = the main run. Letters, digits and '-' only."""
    variant = cfg['rl'].get('variant')
    if variant in (None, ''):
        return None
    variant = str(variant)
    if not VARIANT_RE.match(variant):
        raise ValueError(f"rl.variant must be letters, digits and '-' (got {variant!r})")
    return variant


def agent_variant(cfg):
    """rl.agent_variant: the variant whose agent this run uses (null = rl.variant, 'main' = the main run). Lets a
    final GNN in lam{λ}_{variant}/ use an agent trained in another run directory, e.g. the median STOP rule on the
    existing lam0.06 agent: --set rl.variant=median rl.agent_variant=main rl.greedy_stop=median."""
    value = cfg['rl'].get('agent_variant')
    if value in (None, ''):
        return run_variant(cfg)
    if str(value) == 'main':
        return None
    return run_variant({'rl': {'variant': value}})


def named_variant(value, key):
    """A variant reference from the config: None / '' / 'main' -> None (the main run lam{λ}/), else a valid variant."""
    if value in (None, '') or str(value) == 'main':
        return None
    value = str(value)
    if not VARIANT_RE.match(value):
        raise ValueError(f"rl.{key} must be letters, digits and '-' (got {value!r})")
    return value


def shared_predictor_dir(cfg, fc_type, test):
    """The shared reward predictor {output_dir}/{FC}/{TEST}/predictor/. With paths.predictor_output_dir set
    (2026-12-11), that output dir's predictor instead: a run directory that reuses another run's finished predictor
    (same split, halves and seed) without training its own, e.g. the PPO tuning runs on rl_ppo_v6's."""
    root = cfg['paths'].get('predictor_output_dir')
    if root in (None, ''):
        return stage_dir(cfg, fc_type, test, 'predictor')
    return os.path.join(root, fc_type, test, 'predictor')


def predictor_dir(cfg, fc_type, test):
    """The reward predictor a run uses: the shared one (shared_predictor_dir), or with rl.predictor_variant = v
    (2026-12-10, refinement rounds) the fine-tuned one in lam{λ}_{v}/predictor/."""
    variant = cfg['rl'].get('predictor_variant')
    if variant in (None, ''):
        return shared_predictor_dir(cfg, fc_type, test)
    return os.path.join(stage_dir(cfg, fc_type, test), run_tag(sparsity_lambda(cfg), named_variant(variant,
                                                                                                    'predictor_variant')),
                        'predictor')


def init_agent_dir(cfg, fc_type, test):
    """rl.init_agent_variant (2026-12-10): the agent run a new agent warm-starts from (its best.pt), at the same λ;
    'main' = lam{λ}/agent. None (default) = a fresh policy."""
    value = cfg['rl'].get('init_agent_variant')
    if value in (None, ''):
        return None
    return stage_dir(cfg, fc_type, test, 'agent', sparsity_lambda(cfg), named_variant(value, 'init_agent_variant'))


def rl_action(rl_cfg):
    """rl.action (2026-12-12): 'edges' (default; each step removes 1/n_steps of the original edges) or 'nodes' (each
    step isolates one node: every edge it still has is removed; rl/masking.py node_schedule)."""
    action = rl_cfg.get('action') or 'edges'
    if action not in ACTIONS:
        raise ValueError(f"rl.action must be one of {ACTIONS}, got {action!r}")
    return action


def greedy_stop_rule(rl_cfg):
    """rl.greedy_stop: 'threshold' (default, v1-v4) or 'median' (rl/policy.py ActorCritic.greedy_action)."""
    rule = rl_cfg.get('greedy_stop') or 'threshold'
    if rule not in GREEDY_STOP_RULES:
        raise ValueError(f"rl.greedy_stop must be one of {GREEDY_STOP_RULES}, got {rule!r}")
    return rule


def fixed_stop_step(rl_cfg):
    """rl.fixed_keep (null = the agent learns when to STOP) as removal steps s: keep level 1 − s/n_steps (5% levels)."""
    keep = rl_cfg.get('fixed_keep')
    if keep is None:
        return None
    if rl_action(rl_cfg) != 'edges':
        raise ValueError("rl.fixed_keep is for the edge action only (rl.action: edges)")
    n = rl_cfg['n_steps']
    s = round((1 - float(keep)) * n)
    if abs((1 - float(keep)) * n - s) > 1e-6 or not 0 < s < n:
        raise ValueError(f"rl.fixed_keep={keep} must be a schedule level strictly between 0 and 1 (a multiple of 1/{n})")
    return s


def lambda_tag(value):
    """Directory name for one sparsity_lambda: lam0, lam0.005, lam0.02, ..."""
    return f'lam{float(value):g}'


def run_tag(lam, variant=None):
    """Directory/file tag of one agent run: lam0.04, or lam0.04_bs1024 for a variant."""
    return lambda_tag(lam) + (f'_{variant}' if variant else '')


def stage_dir(cfg, fc_type, test, stage=None, lam=None, variant=None):
    """{output_dir}/{FC}/{TEST}[/predictor | /{run}/agent | /{run}/final], run = lam{λ}[_{variant}].

    With lam=None the run comes from the config (rl.sparsity_lambda and rl.variant; for the agent stage
    rl.agent_variant, if set); an explicit lam names a run together with variant (None = the main run)."""
    path = os.path.join(cfg['paths']['output_dir'], fc_type, test)
    if stage is None:
        return path
    if stage in LAMBDA_STAGES:
        if lam is None:
            lam = sparsity_lambda(cfg)
            variant = agent_variant(cfg) if stage == 'agent' else run_variant(cfg)
        path = os.path.join(path, run_tag(lam, variant))
    return os.path.join(path, stage)


def pipeline_stage_dirs(cfg, fc_type, test, lam=None, variant=None):
    """{stage: dir} for the three trained stages, in pipeline order (used for timing)."""
    return {stage: stage_dir(cfg, fc_type, test, stage, lam, variant) for stage in STAGES}


def parse_run_tag(name):
    """'lam0.04' -> (0.04, None), 'lam0.04_bs1024' -> (0.04, 'bs1024'); None if name is not a run directory."""
    if not name.startswith('lam'):
        return None
    lam, _, variant = name[len('lam'):].partition('_')
    try:
        lam = float(lam)
    except ValueError:
        return None
    if variant and not VARIANT_RE.match(variant):
        return None
    return lam, variant or None


def agent_runs(cfg, fc_type, test):
    """Sorted (λ, variant) of every run directory under {output_dir}/{FC}/{TEST}/ (variant None = the main run)."""
    runs = [parse_run_tag(os.path.basename(p)) for p in glob.glob(os.path.join(stage_dir(cfg, fc_type, test), 'lam*'))
            if os.path.isdir(p)]
    return sorted((r for r in runs if r is not None), key=lambda r: (r[0], r[1] or ''))


def lambda_runs(cfg, fc_type, test):
    """Sorted λ values of the main runs (no variant)."""
    return [lam for lam, variant in agent_runs(cfg, fc_type, test) if variant is None]


def split_halves(n_train, agent_frac, seed):
    """Positions (within the train split) of half A (predictor) and half B (agent)."""
    perm = np.random.default_rng(seed).permutation(n_train)
    n_agent = int(round(agent_frac * n_train))
    return {'train_agent': np.sort(perm[:n_agent]), 'train_pred': np.sort(perm[n_agent:])}


def load_rl_data(cfg, test, fc_type, device, max_subjects=None, save=True):
    if node_stats_enabled(cfg):
        raise NotImplementedError("model.node_stats is top-K only for now (RL support is a later design round)")
    rl_cfg = cfg['rl']
    df = load_subject_table(test, cfg, max_subjects)
    eids = df.index.to_numpy()
    split_idx = make_split(eids, cfg, seed=rl_cfg['seed'])
    arrays = extract_arrays(df, test, fc_type, cfg)
    prepared, preprocessors = prepare_splits(arrays, split_idx, cfg)
    halves = split_halves(len(split_idx['train']), rl_cfg['agent_frac'], rl_cfg['seed'])

    sets = {name: SubjectTensors.from_prepared(prepared[name], device) for name in SPLITS}
    for name, pos in halves.items():
        sets[name] = sets['train'].subset(torch.as_tensor(pos, device=device))

    if save:
        out = stage_dir(cfg, fc_type, test)
        os.makedirs(os.path.join(out, 'splits'), exist_ok=True)
        for name in RL_SPLITS:
            np.savetxt(os.path.join(out, 'splits', f'{test}_{name}_eids.txt'), sets[name].eid.cpu().numpy(), fmt='%d')
        joblib.dump(preprocessors, os.path.join(out, 'preprocessors.pkl'))

    print(f"[{fc_type}|{test}] " + ", ".join(f"{name}: {len(sets[name])}" for name in RL_SPLITS))
    return RLData(sets=sets, edge_list=torch.as_tensor(arrays['edge_list'], dtype=torch.long, device=device),
                  node_names=arrays['node_names'], num_nodes=cfg['fc_types'][fc_type]['num_nodes'],
                  preprocessors=preprocessors, halves=halves,
                  self_loop_weight=float(cfg['graph'].get('self_loop_weight', 1.0)))


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
