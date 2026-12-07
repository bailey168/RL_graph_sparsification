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
  feature_importance_{FC}_{TEST}.csv  per agent run and policy edge feature (z / sign / abs, rl.policy.edge_features):
                                      the forced removal path on val with that feature permuted across edges within
                                      each subject. auc = mean val R² over levels 1..n-1 of the path (higher = better
                                      removal order); auc_drop = auc − auc_permuted (> 0: the agent uses the feature);
                                      p_stop0 = mean P(STOP) on the full graph, intact vs permuted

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
from rl.masking import removal_schedule, topk_masks
from rl.policy import GREEDY_STOP_RULES
from rl.ppo import greedy_metrics, run_greedy
from rl.predictor import raw_fc_magnitude
from rl.setup import agent_runs, base_parser, get_device, load_cli_config, load_rl_data, run_tag, stage_dir
from rl.study import original_scale_metrics, predict_masked
from rl.train_agent import load_agent, load_frozen_predictor
from topk.run_sweep import free_memory

BASELINES = ('weak_fc_first', 'random')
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
            masks[sl] = masks[sl].scatter(1, logits.topk(m, dim=1).indices, False)
        p_stop.append(torch.cat(stops).mean().item())
        yield t + 1, masks, p_stop


def baseline_masks(order, subjects, data, schedule, generator):
    """Nested masks of a fixed rule: (level, mask) for levels 0..n."""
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
    n_steps = cfg['rl']['n_steps']
    schedule = removal_schedule(data.num_edges, n_steps)
    batch_size = cfg['rl']['ppo']['eval_batch_size']
    y_pre = data.preprocessors['y']
    base = {'fc': fc_type, 'test': test}
    rows, greedy, fixed_levels = [], {}, {}
    with torch.no_grad():
        for split in SPLIT_NAMES:
            subjects = data.sets[split]
            generator = torch.Generator().manual_seed(cfg['rl']['seed'] + 5)
            for order in BASELINES:
                keys = {**base, 'split': split, 'order': order, 'run': '', 'sparsity_lambda': np.nan, 'variant': ''}
                rows += score_path(baseline_masks(order, subjects, data, schedule, generator), predictor, subjects,
                                   data, y_pre, keys)
        for lam, variant in runs:
            agent_dir = stage_dir(cfg, fc_type, test, 'agent', lam, variant)
            policy = load_agent(cfg, data, agent_dir, device)
            env = PruningEnv(predictor, data, n_steps, sparsity_lambda=lam)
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
    schedule = removal_schedule(data.num_edges, cfg['rl']['n_steps'])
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


def removal_objective(quality, greedy, runs, rules):
    """Per agent run and order: the single keep level (for everyone) with the lowest val objective MSE − λ·(1 − keep),
    its val/test objective, and the agent's own greedy result (under its own greedy STOP rule, rules[run]), all relative
    to keeping every edge (< 0 = better)."""
    rows = []
    for lam, variant in runs:
        tag = run_tag(lam, variant)
        rule = rules[tag]
        for order in (f'agent_{tag}',) + BASELINES:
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
    styles = {'weak_fc_first': ('-', 'black'), 'random': ('--', 'grey')}
    for ax, split in zip(axes[:2], SPLIT_NAMES):
        for order in list(BASELINES) + agents:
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
    del predictor, data
    free_memory()
    return quality, objective, importance, by_rule, fixed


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
