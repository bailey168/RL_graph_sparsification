"""Diagnostic: is the agent's choice of WHICH edges to remove any better than simple rules?

RL v3 (2026-12-06) kept every edge at λ <= 0.02 and was all-or-nothing at λ = 0.04, although by the frozen predictor's
own numbers removing the weakest-|FC| edges first would have earned more reward than keeping everything. This script
separates the two decisions: it ignores STOP and forces all n_steps removal steps (5% of the original edges each), so
only the removal order is compared, scored by the frozen reward predictor at every keep level:
  agent_{run}     each finished agent run (lam{λ}[_{variant}]): at every step the m highest removal logits given the
                  current mask (the greedy removal), plus the agent's mean P(STOP) at each level (where it would stop)
  weak_fc_first   keep each subject's top-|raw FC| edges (the top-K personal rule, nested across levels)
  random          one random edge order per subject (nested masks)

Writes to {output_dir}/summary/ (then the aggregate-only export into the repo, common/export_results.py):
  removal_quality_{FC}_{TEST}.csv     split × order × level: keep_frac, MSE (scaled target), ΔMSE vs the full graph,
                                      R² (original scale), agent mean P(STOP)
  removal_objective_{FC}_{TEST}.csv   per agent run (its λ) and order: the best single keep level for everyone, chosen
                                      on val by objective = MSE − λ·(1 − keep), with its val and test objective, next to
                                      the agent's own greedy result (its removal order + its STOP) and keep-all
  removal_quality_{FC}_{TEST}.png     R² vs keep % per order (val, test) and the agents' P(STOP) along the path
  greedy_rules_{FC}_{TEST}.csv        per agent run, greedy STOP rule (threshold | median, rl.greedy_stop) and split:
                                      the agent's own greedy result (its order + its STOP under that rule): objective,
                                      gain vs keep-all, R², keep mean / SD and the fraction of subjects at 0% / 100%.
                                      Re-scores existing agents under the median rule without retraining
  fixed_keep_{FC}_{TEST}.csv          per fixed-keep agent (rl.fixed_keep), split and order: R² and MSE at the agent's
                                      own keep level, next to weakest-|FC|-first and random at the same level
  topk_similarity_{FC}_{TEST}.csv/.png  (2026-12-09) is the agent's edge choice the top-K rule? Per agent run, split
                                      and keep level of the forced removal path (scope 'forced'), and at the agent's
                                      own greedy-stopped masks (scope 'greedy', its own STOP rule): overlap and
                                      excess = (overlap − keep)/(1 − keep) (0 = random, 1 = identical) against each
                                      subject's top-|raw FC| (top_fc), top-|z| (top_z) and a population ranking
                                      (shared); pairwise Jaccard between masks (agent vs top-K: how personal);
                                      fraction of kept edges with positive FC; retention correlation across edges;
                                      Spearman ρ between removal step and |raw FC| (> 0: weak edges go first).
                                      run 'random' = a random order (sanity check: excess ≈ 0). See rl/similarity.py
  feature_importance_{FC}_{TEST}.csv  per agent run and policy edge feature (z / sign / abs, rl.policy.edge_features):
                                      the forced removal path on val with that feature permuted across edges within
                                      each subject. auc = mean val R² over levels 1..n-1 of the path (higher = better
                                      removal order); auc_drop = auc − auc_permuted (> 0: the agent uses the feature);
                                      p_stop0 = mean P(STOP) on the full graph, intact vs permuted

Node action (rl.action: nodes, 2026-12-12; every agent in the output dir has the config's action): the forced path is
the agent's node removal (one node isolated a step, N - 1 levels), and two node baselines join the edge ones at the same
edge counts: weak_node_first (isolate the nodes with the lowest strength Σ_j |raw FC_ij| first, per subject) and
random_node. topk_similarity_* gains spearman_node_removal_vs_strength (> 0: weak nodes go first).

Uses the shared reward predictor and the saved agents only (no training): minutes on a GPU.

Example:
    python rl/diagnose_removal.py --tests GF
"""
import json
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated", category=FutureWarning)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.export_results import auto_export
from rl.env import PruningEnv
from rl.masking import action_schedule, alive_nodes, edge_mask_from_alive, topk_masks
from rl.policy import GREEDY_STOP_RULES
from rl.ppo import greedy_metrics, run_greedy
from rl.predictor import raw_fc_magnitude
from rl.similarity import keep_topk_by, level_row, removal_rank_corr
from rl.setup import (agent_runs, base_parser, get_device, load_cli_config, load_rl_data, rl_action, run_tag,
                      stage_dir)
from rl.study import original_scale_metrics, predict_masked
from rl.train_agent import load_agent, load_frozen_predictor
from topk.run_sweep import free_memory

BASELINES = ('weak_fc_first', 'random')
NODE_BASELINES = ('weak_node_first', 'random_node')


def baselines(action):
    """Fixed removal orders compared with the agents: edge rules, plus node rules for the node action."""
    return BASELINES + NODE_BASELINES if action == 'nodes' else BASELINES


def schedule_of(cfg, data):
    return action_schedule(rl_action(cfg['rl']), data.num_edges, data.num_nodes, cfg['rl']['n_steps'])


def node_strength(subjects, data):
    """(n, N) Σ_j |raw FC_ij| per node: the node analogue of |FC| (weak_node_first isolates the weakest first)."""
    absfc = raw_fc_magnitude(subjects, data.preprocessors['edge'])
    strength = torch.zeros(absfc.shape[0], data.num_nodes, device=absfc.device, dtype=absfc.dtype)
    return strength.index_add(1, data.edge_list[:, 0], absfc).index_add(1, data.edge_list[:, 1], absfc)
SPLIT_NAMES = ('val', 'test')


def agent_masks(policy, subjects, schedule, batch_size, edge_inputs=None):
    """Forced greedy removal by the agent. Yields (level, (n, E) mask) for levels 0..n, and fills p_stop[level]
    (mean P(STOP) of the agent at that level; no decision at the last level). edge_inputs: precomputed (n, E, F) policy
    edge features (default: computed from the subjects' z-scored FC)."""
    vals = subjects.edge_vals if edge_inputs is None else edge_inputs
    n_steps = len(schedule) - 1
    n, E = subjects.edge_vals.shape
    masks = torch.ones(n, E, dtype=torch.bool, device=subjects.y.device)
    p_stop = []
    yield 0, masks, p_stop
    for t in range(n_steps):
        m = schedule[t] - schedule[t + 1]
        stops = []
        for start in range(0, n, batch_size):
            sl = slice(start, start + batch_size)
            logits, stop_logit = policy.policy_logits(vals[sl], masks[sl], t, subjects.demo[sl])
            stops.append(torch.sigmoid(stop_logit))
            order = logits.topk(policy.draws(m), dim=1).indices
            masks[sl] = masks[sl] & ~policy.removal_edges(masks[sl], order)
        p_stop.append(torch.cat(stops).mean().item())
        yield t + 1, masks, p_stop


def baseline_masks(order, subjects, data, schedule, generator):
    """Nested masks of a fixed rule: (level, mask) for levels 0..n. Edge rules keep the schedule's k top-scoring
    edges; node rules (node action: level t = t nodes isolated) isolate the t lowest-scoring nodes."""
    if order in NODE_BASELINES:
        if order == 'weak_node_first':
            scores = node_strength(subjects, data)
        else:
            scores = torch.rand(len(subjects), data.num_nodes, generator=generator).to(subjects.y.device)
        ranks = scores.argsort(dim=1).argsort(dim=1)   # 0 = weakest
        for level in range(len(schedule)):
            yield level, edge_mask_from_alive(ranks >= level, data.edge_list), None
        return
    if order == 'weak_fc_first':
        scores = raw_fc_magnitude(subjects, data.preprocessors['edge'])
    else:
        scores = torch.rand(subjects.edge_vals.shape, generator=generator).to(subjects.y.device)
    for level, k in enumerate(schedule):
        yield level, topk_masks(scores, k), None


def score_path(path, predictor, subjects, data, y_pre, keys):
    rows, mse0 = [], None
    for level, mask, p_stop in path:
        pred = predict_masked(predictor, subjects, mask, data)
        mse = float(((pred - subjects.y) ** 2).mean())
        mse0 = mse if mse0 is None else mse0
        keep = mask.sum(1).float().mean().item() / data.num_edges
        rows.append({**keys, 'level': level, 'keep_frac': keep, 'mse': mse, 'delta_mse': mse - mse0,
                     **original_scale_metrics(subjects.y, pred, y_pre), 'p_stop_mean': np.nan})
    if keys['order'].startswith('agent_'):   # p_stop is complete once the path is exhausted
        for row, p in zip(rows, p_stop):
            row['p_stop_mean'] = p
    return rows


def agent_stop_rule(agent_dir):
    """The greedy STOP rule an agent was trained and checkpointed with (from its metrics.json; threshold before
    2026-12-07)."""
    path = os.path.join(agent_dir, 'metrics.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f).get('greedy_stop') or 'threshold'
    return 'threshold'


def removal_quality(cfg, fc_type, test, data, predictor, runs, device):
    """Rows of removal_quality_*.csv for every split and order, the agents' greedy val/test metrics under every greedy
    STOP rule ({(run, split, rule): metrics}) and each run's fixed keep level ({run: level or None})."""
    n_steps, action = cfg['rl']['n_steps'], rl_action(cfg['rl'])
    schedule = schedule_of(cfg, data)
    batch_size = cfg['rl']['ppo']['eval_batch_size']
    y_pre = data.preprocessors['y']
    base = {'fc': fc_type, 'test': test}
    rows, greedy, fixed_levels = [], {}, {}
    with torch.no_grad():
        for split in SPLIT_NAMES:
            subjects = data.sets[split]
            generator = torch.Generator().manual_seed(cfg['rl']['seed'] + 5)
            for order in baselines(action):
                keys = {**base, 'split': split, 'order': order, 'run': '', 'sparsity_lambda': np.nan, 'variant': ''}
                rows += score_path(baseline_masks(order, subjects, data, schedule, generator), predictor, subjects,
                                   data, y_pre, keys)
        for lam, variant in runs:
            agent_dir = stage_dir(cfg, fc_type, test, 'agent', lam, variant)
            policy = load_agent(cfg, data, agent_dir, device)
            env = PruningEnv(predictor, data, n_steps, sparsity_lambda=lam, action=action)
            tag = run_tag(lam, variant)
            fixed_levels[tag] = policy.fixed_stop_step
            for split in SPLIT_NAMES:
                subjects = data.sets[split]
                keys = {**base, 'split': split, 'order': f'agent_{tag}', 'run': tag, 'sparsity_lambda': lam,
                        'variant': variant or ''}
                rows += score_path(agent_masks(policy, subjects, schedule, batch_size), predictor, subjects, data,
                                   y_pre, keys)
                for rule in GREEDY_STOP_RULES:
                    greedy[(tag, split, rule)] = greedy_metrics(run_greedy(policy, env, subjects, batch_size, rule),
                                                                subjects, y_pre, data.num_edges, '', lam)
            del policy
            free_memory()
    return pd.DataFrame(rows), greedy, fixed_levels


def greedy_rules(greedy, runs, fixed_levels, n_steps):
    """Rows of greedy_rules_*.csv: each agent's greedy result per STOP rule and split, relative to keep-all."""
    rows = []
    for lam, variant in runs:
        tag = run_tag(lam, variant)
        level = fixed_levels.get(tag)
        for rule in GREEDY_STOP_RULES:
            for split in SPLIT_NAMES:
                g = greedy[(tag, split, rule)]
                rows.append({'run': tag, 'sparsity_lambda': lam, 'variant': variant or '',
                             'fixed_keep': np.nan if level is None else 1 - level / n_steps, 'rule': rule,
                             'split': split, 'objective': g['objective'], 'gain_vs_keep_all': g['objective'] - g['mse_full'],
                             'mse': g['mse'], 'r2': g['r2'], 'r2_full': g['r2_full'],
                             'keep_frac_mean': g['keep_frac_mean'], 'keep_frac_sd': g['keep_frac_sd'],
                             'keep0_frac': g['keep0_frac'], 'keep_all_frac': g['keep_all_frac'],
                             'stop_step_mean': g['stop_step_mean']})
    return pd.DataFrame(rows)


def fixed_keep_comparison(quality, runs, fixed_levels):
    """Rows of fixed_keep_*.csv: each fixed-keep agent at its own level vs weakest-|FC|-first and random there."""
    rows = []
    for lam, variant in runs:
        tag = run_tag(lam, variant)
        level = fixed_levels.get(tag)
        if level is None:
            continue
        for split in SPLIT_NAMES:
            at = quality[(quality['split'] == split) & (quality['level'] == level)].set_index('order')
            ref = at.loc['weak_fc_first']
            for order in (f'agent_{tag}',) + BASELINES:
                r = at.loc[order]
                rows.append({'run': tag, 'sparsity_lambda': lam, 'variant': variant or '', 'split': split,
                             'order': 'agent' if order.startswith('agent_') else order, 'level': level,
                             'keep_frac': r['keep_frac'], 'r2': r['r2'], 'mse': r['mse'], 'delta_mse': r['delta_mse'],
                             'r2_minus_weak_fc_first': r['r2'] - ref['r2'],
                             'mse_minus_weak_fc_first': r['mse'] - ref['mse']})
    return pd.DataFrame(rows)


def path_summary(policy, predictor, subjects, data, schedule, batch_size, edge_inputs):
    """(auc = mean R² over the interior levels of the forced removal path, mean P(STOP) on the full graph)."""
    keys = {'order': 'agent_features'}
    rows = score_path(agent_masks(policy, subjects, schedule, batch_size, edge_inputs), predictor, subjects, data,
                      data.preprocessors['y'], keys)
    return float(np.mean([r['r2'] for r in rows[1:-1]])), rows[0]['p_stop_mean']


def feature_importance(cfg, fc_type, test, data, predictor, runs, device):
    """Rows of feature_importance_*.csv: per agent run and policy edge feature, the val forced-path AUC and P(STOP)
    at step 0 with that feature permuted across edges within each subject (one seeded permutation per subject)."""
    schedule = schedule_of(cfg, data)
    batch_size = cfg['rl']['ppo']['eval_batch_size']
    subjects = data.sets['val']
    rows = []
    with torch.no_grad():
        for lam, variant in runs:
            policy = load_agent(cfg, data, stage_dir(cfg, fc_type, test, 'agent', lam, variant), device)
            feats = policy.edge_inputs(subjects.edge_vals)
            auc, p0 = path_summary(policy, predictor, subjects, data, schedule, batch_size, feats)
            generator = torch.Generator().manual_seed(cfg['rl']['seed'] + 7)
            for j, name in enumerate(policy.edge_features):
                perm = torch.rand(feats.shape[:2], generator=generator).argsort(dim=1).to(feats.device)
                shuffled = feats.clone()
                shuffled[..., j] = feats[..., j].gather(1, perm)
                auc_p, p0_p = path_summary(policy, predictor, subjects, data, schedule, batch_size, shuffled)
                rows.append({'fc': fc_type, 'test': test, 'run': run_tag(lam, variant), 'sparsity_lambda': lam,
                             'variant': variant or '', 'feature': name, 'auc': auc, 'auc_permuted': auc_p,
                             'auc_drop': auc - auc_p, 'p_stop0': p0, 'p_stop0_permuted': p0_p})
                del shuffled
            del policy, feats
            free_memory()
    return pd.DataFrame(rows)


def raw_fc(subjects, edge_pre):
    """Signed raw FC (n, E) from the z-scored edge values (inverse of the train-fitted edge scaler)."""
    as_t = lambda a: torch.as_tensor(a, dtype=subjects.edge_vals.dtype, device=subjects.edge_vals.device)
    return subjects.edge_vals * as_t(edge_pre.scale_) + as_t(edge_pre.mean_)


def population_edge_scores(subjects, edge_pre):
    """(E,) mean within-subject rank percentile of |raw FC| over the given (train) subjects: a population ranking,
    nested across keep levels, close to the shared frequency mask (top-K consensus) at every level."""
    absfc = raw_fc(subjects, edge_pre).abs()
    return (absfc.argsort(dim=1).argsort(dim=1).float() / absfc.shape[1]).mean(0)


def similarity_refs(absfc, absz, shared_scores, k):
    return {'top_fc': keep_topk_by(absfc, k), 'top_z': keep_topk_by(absz, k),
            'shared': keep_topk_by(shared_scores.expand_as(absfc), k)}


def topk_similarity(cfg, fc_type, test, data, predictor, runs, device):
    """Rows of topk_similarity_*.csv (see the module docstring and rl/similarity.py)."""
    n_steps, action = cfg['rl']['n_steps'], rl_action(cfg['rl'])
    schedule = schedule_of(cfg, data)
    batch_size = cfg['rl']['ppo']['eval_batch_size']
    edge_pre = data.preprocessors['edge']
    shared_scores = population_edge_scores(data.sets['train_agent'], edge_pre)
    base = {'fc': fc_type, 'test': test}
    rows = []
    with torch.no_grad():
        prepared = {}
        for split in SPLIT_NAMES:
            subjects = data.sets[split]
            raw = raw_fc(subjects, edge_pre)
            prepared[split] = (subjects, raw, raw.abs(), subjects.edge_vals.abs())
            generator = torch.Generator().manual_seed(cfg['rl']['seed'] + 8)
            rand_scores = torch.rand(raw.shape, generator=generator).to(raw.device)
            for level in range(1, n_steps):
                k = int(schedule[level])
                agent = keep_topk_by(rand_scores, k)
                rows.append({**base, 'run': 'random', 'sparsity_lambda': np.nan, 'variant': '', 'split': split,
                             'scope': 'forced', 'level': level, 'greedy_stop': '',
                             **level_row(agent, similarity_refs(raw.abs(), subjects.edge_vals.abs(), shared_scores, k),
                                         raw, torch.Generator().manual_seed(cfg['rl']['seed'] + 9))})
        for lam, variant in runs:
            agent_dir = stage_dir(cfg, fc_type, test, 'agent', lam, variant)
            policy = load_agent(cfg, data, agent_dir, device)
            rule = agent_stop_rule(agent_dir)
            env = PruningEnv(predictor, data, n_steps, sparsity_lambda=lam, action=action)
            keys = {**base, 'run': run_tag(lam, variant), 'sparsity_lambda': lam, 'variant': variant or ''}
            for split in SPLIT_NAMES:
                subjects, raw, absfc, absz = prepared[split]
                run_rows = []
                removal_step = torch.full(raw.shape, n_steps, dtype=torch.long, device=raw.device)
                node_step = torch.full((len(subjects), data.num_nodes), n_steps, dtype=torch.long, device=raw.device)
                prev, prev_alive = None, None
                for level, masks, _ in agent_masks(policy, subjects, schedule, batch_size):
                    alive = alive_nodes(masks, data.edge_list, data.num_nodes) if action == 'nodes' else None
                    if prev is not None:
                        removal_step[prev & ~masks] = level - 1
                        if alive is not None:
                            node_step[prev_alive & ~alive] = level - 1
                    prev, prev_alive = masks.clone(), alive
                    if 0 < level < n_steps:
                        k = int(schedule[level])
                        run_rows.append({**keys, 'split': split, 'scope': 'forced', 'level': level, 'greedy_stop': '',
                                         **level_row(prev, similarity_refs(absfc, absz, shared_scores, k), raw,
                                                     torch.Generator().manual_seed(cfg['rl']['seed'] + 9))})
                rho_mean, rho_sd = removal_rank_corr(removal_step, absfc)
                greedy_mask = run_greedy(policy, env, subjects, batch_size, rule)['mask'].to(raw.device)
                k = greedy_mask.sum(1)
                run_rows.append({**keys, 'split': split, 'scope': 'greedy', 'level': np.nan, 'greedy_stop': rule,
                                 'keep_frac_sd': (k.float() / data.num_edges).std().item(),
                                 **level_row(greedy_mask, similarity_refs(absfc, absz, shared_scores, k), raw,
                                             torch.Generator().manual_seed(cfg['rl']['seed'] + 9))})
                node_rho = {}
                if action == 'nodes':
                    nm, nsd = removal_rank_corr(node_step, node_strength(subjects, data))
                    node_rho = {'spearman_node_removal_vs_strength_mean': nm,
                                'spearman_node_removal_vs_strength_sd': nsd}
                for row in run_rows:
                    row.update(spearman_removal_vs_absfc_mean=rho_mean, spearman_removal_vs_absfc_sd=rho_sd,
                               **node_rho)
                rows += run_rows
            del policy
            free_memory()
    return pd.DataFrame(rows)


def plot_similarity(sim, title, out_path):
    """val, forced path: excess over random vs top-|FC| and vs the population ranking, and how personal the masks
    are (pairwise Jaccard; dashed = top-K at the same level)."""
    forced = sim[(sim['scope'] == 'forced') & (sim['split'] == 'val')]
    runs = list(dict.fromkeys(forced['run']))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    panels = (('excess_top_fc', 'excess over random vs top-|FC| (1 = top-K)'),
              ('excess_shared', 'excess over random vs population ranking'),
              ('pairwise_jaccard_agent', 'pairwise Jaccard between masks (dashed: top-K)'))
    for ax, (col, label) in zip(axes, panels):
        for i, run in enumerate(runs):
            r = forced[forced['run'] == run].sort_values('level')
            color = 'grey' if run == 'random' else f'C{i % 10}'
            ax.plot(r['keep_frac'] * 100, r[col], marker='o', ms=3, color=color, label=run,
                    lw=2 if run == 'random' else 1.2)
        if col == 'pairwise_jaccard_agent':
            r = forced[forced['run'] == runs[0]].sort_values('level')
            ax.plot(r['keep_frac'] * 100, r['pairwise_jaccard_top_fc'], 'k--', lw=2, label='top-K')
        else:
            ax.axhline(0, color='grey', ls=':')
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Edges kept (%)')
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def baseline_orders(quality):
    """The fixed-rule orders present in a removal_quality table (edge rules, plus node rules for the node action)."""
    present = set(quality['order'])
    return tuple(o for o in BASELINES + NODE_BASELINES if o in present)


def removal_objective(quality, greedy, runs, rules):
    """Per agent run and order: the single keep level (for everyone) with the lowest val objective MSE − λ·(1 − keep),
    its val/test objective, and the agent's own greedy result (under its own greedy STOP rule, rules[run]), all relative
    to keeping every edge (< 0 = better)."""
    rows = []
    for lam, variant in runs:
        tag = run_tag(lam, variant)
        rule = rules[tag]
        for order in (f'agent_{tag}',) + baseline_orders(quality):
            q = {split: quality[(quality['order'] == order) & (quality['split'] == split)].sort_values('level')
                 for split in SPLIT_NAMES}
            if any(len(v) == 0 for v in q.values()):
                continue
            obj = {split: q[split]['mse'].to_numpy() - lam * (1 - q[split]['keep_frac'].to_numpy())
                   for split in SPLIT_NAMES}
            best = int(np.argmin(obj['val']))
            g_val, g_test = greedy[(tag, 'val', rule)], greedy[(tag, 'test', rule)]
            rows.append({
                'run': tag, 'sparsity_lambda': lam, 'variant': variant or '',
                'order': 'agent' if order.startswith('agent_') else order,
                'best_level': best, 'best_keep_frac': float(q['val']['keep_frac'].iloc[best]),
                'val_objective': float(obj['val'][best]), 'test_objective': float(obj['test'][best]),
                'val_keep_all_mse': float(obj['val'][0]), 'test_keep_all_mse': float(obj['test'][0]),
                'val_gain_vs_keep_all': float(obj['val'][best] - obj['val'][0]),
                'test_gain_vs_keep_all': float(obj['test'][best] - obj['test'][0]),
                'agent_greedy_stop': rule, 'agent_greedy_val_objective': g_val['objective'], 'agent_greedy_val_keep': g_val['keep_frac_mean'],
                'agent_greedy_val_gain_vs_keep_all': g_val['objective'] - g_val['mse_full'],
                'agent_greedy_test_gain_vs_keep_all': g_test['objective'] - g_test['mse_full'],
            })
    return pd.DataFrame(rows)


def plot_quality(quality, title, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    agents = [o for o in quality['order'].unique() if o.startswith('agent_')]
    styles = {'weak_fc_first': ('-', 'black'), 'random': ('--', 'grey'), 'weak_node_first': ('-', 'saddlebrown'),
              'random_node': ('--', 'tan')}
    for ax, split in zip(axes[:2], SPLIT_NAMES):
        for order in list(baseline_orders(quality)) + agents:
            q = quality[(quality['order'] == order) & (quality['split'] == split)].sort_values('level')
            if not len(q):
                continue
            ls, color = styles.get(order, ('-', None))
            if color is None:
                color = f'C{agents.index(order) % 10}'
            ax.plot(q['keep_frac'] * 100, q['r2'], ls, marker='o', ms=3, color=color,
                    lw=2 if order in styles else 1.2, label=order)
        ax.set_title(f'{split}: frozen reward predictor, forced removal (no STOP)')
        ax.set_xlabel('Edges kept (%)')
        ax.set_ylabel('R²')
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    ax = axes[2]
    for order in agents:
        q = quality[(quality['order'] == order) & (quality['split'] == 'val')].sort_values('level')
        ax.plot(q['keep_frac'] * 100, q['p_stop_mean'], marker='o', ms=3, color=f'C{agents.index(order) % 10}',
                label=order)
    ax.set_ylim(-0.02, 1.02)
    ax.invert_xaxis()
    ax.set_title("val: agent's mean P(STOP) along its forced path")
    ax.set_xlabel('Edges kept (%)')
    ax.grid(alpha=0.3)
    if agents:
        ax.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def diagnose(cfg, fc_type, test, device, max_subjects=None):
    runs = [r for r in agent_runs(cfg, fc_type, test)
            if os.path.exists(os.path.join(stage_dir(cfg, fc_type, test, 'agent', *r), 'metrics.json'))]
    if not runs:
        print(f"[{fc_type}|{test}] No finished agents under {stage_dir(cfg, fc_type, test)}")
        return None
    print(f"[{fc_type}|{test}] Agents: {', '.join(run_tag(*r) for r in runs)}")
    data = load_rl_data(cfg, test, fc_type, device, max_subjects, save=False)
    predictor = load_frozen_predictor(cfg, fc_type, test, data, device)
    quality, greedy, fixed_levels = removal_quality(cfg, fc_type, test, data, predictor, runs, device)
    rules = {run_tag(*r): agent_stop_rule(stage_dir(cfg, fc_type, test, 'agent', *r)) for r in runs}
    objective = removal_objective(quality, greedy, runs, rules)
    by_rule = greedy_rules(greedy, runs, fixed_levels, cfg['rl']['n_steps'])
    fixed = fixed_keep_comparison(quality, runs, fixed_levels)
    importance = feature_importance(cfg, fc_type, test, data, predictor, runs, device)
    similarity = topk_similarity(cfg, fc_type, test, data, predictor, runs, device)

    out_dir = os.path.join(cfg['paths']['output_dir'], 'summary')
    os.makedirs(out_dir, exist_ok=True)
    tag = f'{fc_type}_{test}'
    quality.to_csv(os.path.join(out_dir, f'removal_quality_{tag}.csv'), index=False)
    objective.to_csv(os.path.join(out_dir, f'removal_objective_{tag}.csv'), index=False)
    by_rule.to_csv(os.path.join(out_dir, f'greedy_rules_{tag}.csv'), index=False)
    fixed_path = os.path.join(out_dir, f'fixed_keep_{tag}.csv')
    if len(fixed):
        fixed.to_csv(fixed_path, index=False)
    elif os.path.exists(fixed_path):
        os.remove(fixed_path)   # no fixed-keep agents any more: don't leave a stale table
    importance.to_csv(os.path.join(out_dir, f'feature_importance_{tag}.csv'), index=False)
    similarity.to_csv(os.path.join(out_dir, f'topk_similarity_{tag}.csv'), index=False)
    plot_similarity(similarity, f'{fc_type} | {test}: is the agent choosing the top-K edges? (val, forced path)',
                    os.path.join(out_dir, f'topk_similarity_{tag}.png'))
    plot_quality(quality, f'{fc_type} | {test}: which edges does the agent remove?',
                 os.path.join(out_dir, f'removal_quality_{tag}.png'))

    val = quality[quality['split'] == 'val'].pivot_table(index='level', columns='order', values='r2')
    val.insert(0, 'keep_frac', quality[quality['split'] == 'val'].groupby('level')['keep_frac'].first())
    print("Val R² by keep level (frozen predictor, forced removal):")
    print(val.iloc[::2].round(4).to_string())
    print(objective[['run', 'order', 'best_keep_frac', 'val_gain_vs_keep_all', 'test_gain_vs_keep_all',
                     'agent_greedy_val_keep', 'agent_greedy_val_gain_vs_keep_all']].round(4).to_string(index=False))
    print("Greedy result per STOP rule (val; gain < 0 = better than keeping every edge):")
    print(by_rule[by_rule['split'] == 'val'][['run', 'rule', 'gain_vs_keep_all', 'r2', 'keep_frac_mean', 'keep_frac_sd',
                                               'keep0_frac', 'keep_all_frac']].round(4).to_string(index=False))
    if len(fixed):
        print("Fixed-keep agents at their own level (R² minus weakest-|FC|-first at that level):")
        print(fixed[['run', 'split', 'order', 'keep_frac', 'r2', 'r2_minus_weak_fc_first']].round(4)
              .to_string(index=False))
    print("Feature permutation (val forced-path AUC = mean R² over keep levels; drop > 0: the agent uses it):")
    print(importance[['run', 'feature', 'auc', 'auc_permuted', 'auc_drop', 'p_stop0', 'p_stop0_permuted']]
          .round(4).to_string(index=False))
    print("Similarity to top-K (val; excess 0 = random, 1 = top-K; greedy = the agent's own stopped masks):")
    sim_val = similarity[similarity['split'] == 'val']
    forced_mid = sim_val[(sim_val['scope'] == 'forced') & (sim_val['level'].isin([4, 8, 12, 16]))]
    print(forced_mid.pivot_table(index='run', columns='level', values='excess_top_fc', sort=False).round(3)
          .to_string())
    print(sim_val[sim_val['scope'] == 'greedy'][['run', 'greedy_stop', 'keep_frac', 'excess_top_fc', 'excess_shared',
                                                 'pairwise_jaccard_agent', 'pairwise_jaccard_top_fc',
                                                 'spearman_removal_vs_absfc_mean']].round(3).to_string(index=False))
    del predictor, data
    free_memory()
    return quality, objective, importance, by_rule, fixed, similarity


def main():
    parser = base_parser("Diagnostic: the agent's removal order vs weakest-|FC|-first and random")
    args = parser.parse_args()
    cfg, fc_types, tests = load_cli_config(args)
    device = get_device()
    failed = False
    for test in tests:
        for fc_type in fc_types:
            try:
                diagnose(cfg, fc_type, test, device, args.max_subjects)
            except Exception:   # noqa: BLE001
                traceback.print_exc()
                failed = True
    auto_export(cfg)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
