"""Stage 4: summarize the RL runs and compare them with the existing top-K GATv2 results.

Every agent run is a directory {FC}/{TEST}/{run}/, run = lam{λ} (λ = rl.sparsity_lambda) or lam{λ}_{variant} (rl.variant,
e.g. lam0.04_bs1024 for the PPO batch-size ablation); {run}/agent/ and, once trained, {run}/final/. Writes to
{output_dir}/summary/ ({run} below is the same tag):
  rl_results.csv                       one row per FC × test × run with a final GNN (final-GNN and frozen-predictor
                                       metrics, sparsity)
  agent_runs_{FC}_{TEST}.csv / .png    one row per agent run (final GNN or not): PPO batch and patience, iterations,
                                       episodes, agent minutes by component, greedy val/test objective, keep and
                                       frozen-predictor R²; the plot shows them against the PPO batch size
  agent_curves_{FC}_{TEST}.csv / .png  PPO training curves of every agent run (rollout stats per iteration, greedy
                                       evaluations every eval_every iterations), against episodes seen
  rl_vs_topk_{FC}_{TEST}.png           top-K test R² vs keep % (read from paths.topk_results, not retrained; the entry
                                       matching rl.gnn_tuning, mean ± SD over seeds), the RL final GNN of every λ at its
                                       mean keep % (± SD across subjects), and the frozen predictor on the agent's graphs
                                       and on top-|FC| graphs (predictor/r2_by_level.csv)
  keep_hist_{FC}_{TEST}_{run}.png      distribution of the agent's chosen keep % on test subjects
  r2_by_keep_{FC}_{TEST}_{run}.csv     final-GNN test metrics grouped by the subject's chosen keep level
  edge_retention_{FC}_{TEST}_{run}.png fraction of test subjects keeping each edge, nodes ordered by network
  network_retention_{FC}_{TEST}_{run}.csv  mean retention within/between networks
  edge_ranking_{FC}_{TEST}_{run}.csv   edges by retention, with node/network names and mean removal step
  loss_curves_{FC}_{TEST}.png / .csv   train/val loss per epoch of the reward predictor and of each run's final GNN
                                       (written whenever predictor/losses.csv exists, even before any final run)
  timing.csv                           minutes per FC × test × run × stage × component (from each stage's timing.json),
                                       a 'total' row per stage and a pipeline/total row (the whole run's compute time;
                                       the shared predictor is counted in every run's pipeline total)
  refine_{FC}_{TEST}.csv               (RL v6, 2026-12-10) one row per λ × refinement round (round 0 = lam{λ}, round r =
                                       lam{λ}_r{r}): the round's predictor (R² on agent / random / top-K / full graphs,
                                       before and after fine-tuning), the agent (greedy val keep, objective and R² under its
                                       own predictor; objective under the shared round-0 predictor from greedy_rules_*,
                                       written by rl/diagnose_removal.py), the val Jaccard of its stopped masks vs the
                                       previous round, and the final GNN's val / test R²; with extra final seeds
                                       (2026-12-11) also their mean ± SD and the change vs the previous round of the
                                       chain, paired by training seed (mean ± SD of the per-seed differences)
  ppo_seeds_{FC}_{TEST}.csv            (2026-12-12) one row per run group = runs that differ only in the PPO seed (variant
                                       tag ending in s{k}: lam0.04 + lam0.04_s1 + lam0.04_s2, lam0_keep20 + lam0_keep20-s1
                                       + ...): final val / test R² as mean ± SD over PPO seeds (each PPO seed = the mean
                                       of its final-GNN seeds), the mean SD over final seeds within a PPO seed, keep
  fixed_keep_vs_topk_{FC}_{TEST}.csv   (2026-12-12) the fixed-keep groups of ppo_seeds_* next to top-K (paths.topk_results)
                                       at the same keep: on the RL split (split seed = rl.seed) and over all splits, the
                                       RL − top-K difference, and (if rl/diagnose_removal.py ran first) the similarity of
                                       the agents' masks to top-K (topk_similarity_*, greedy scope, val) and the
                                       frozen-predictor R² minus top-K at that level (fixed_keep_*), mean ± SD over PPO seeds
  rl_results.csv also flags hit_max_epochs (the main final GNN ran to training.max_epochs) and
  n_seeds_hit_max_epochs (final-GNN seeds that did, from epochs_run_seed{s}). rl_vs_topk_* shows one point per run
  group (mean ± SD over PPO seeds when a group has several, else over final-GNN seeds).
  Node action (rl.action: nodes): keep levels are read from the masks (C(N − t, 2) edges after t nodes), and the
  keep histograms use 2.5% bins.
rl/diagnose_removal.py adds removal_quality_* / removal_objective_* / greedy_rules_* / fixed_keep_* /
feature_importance_* files to the same folder. Fixed-keep runs (rl.fixed_keep) and median-rule runs (rl.greedy_stop) are
ordinary runs here (their variant tag, e.g. lam0_keep80, lam0.06_median); agent_runs_* has fixed_keep / greedy_stop.
Then copies the aggregate files (no per-subject rows) into the repo, see common/export_results.py.

Example:
    python rl/summarize.py --config configs/rl.yaml
"""
import argparse
import json
import os
import re
import sys
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config
from common.data import parse_region_map
from common.export_results import ParticipantDataError, auto_export, check_table
from rl.setup import (agent_runs, pipeline_stage_dirs, rl_action, run_tag, run_variant, shared_predictor_dir,
                      sparsity_lambda, stage_dir)
from rl.study import gnn_tuning_mode
from rl.timing import timing_rows


def load_networks(cfg, fc_type, node_names):
    """Network label per node from region_names/{FC}_network_groupings.json ('Other' if unlisted)."""
    path = os.path.join(cfg['paths']['region_dir'], f'{fc_type}_network_groupings.json')
    labels = {n: 'Other' for n in node_names}
    order = []
    if os.path.exists(path):
        with open(path) as f:
            groups = json.load(f)
        for net, spec in groups.items():
            order.append(net)
            for node in spec['nodes']:
                if node in labels:
                    labels[node] = net
    if 'Other' in labels.values():
        order.append('Other')
    return [labels[n] for n in node_names], order


def topk_results_path(cfg):
    """paths.topk_results: a path, or {fixed: path, optuna: path} picked by rl.gnn_tuning. None if unset."""
    value = cfg['paths'].get('topk_results')
    if isinstance(value, dict):
        return value.get(gnn_tuning_mode(cfg))
    return value


def clean_variant(variant):
    """None for the main run (also NaN/'' as read back from a CSV)."""
    return variant if isinstance(variant, str) and variant else None


def run_label(lam, variant=None):
    variant = clean_variant(variant)
    return f'λ={lam:g}' + (f' {variant}' if variant else '')


def plot_vs_topk(cfg, fc_type, test, runs, out_path):
    """runs: one metrics row per run with a final GNN (rl_results rows of this FC × test)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    model_name = {'gcn': 'GCN', 'gatv2': 'GATv2'}.get(cfg['model'].get('type'), 'GNN')
    topk_path = topk_results_path(cfg)
    if topk_path and os.path.exists(topk_path):
        topk = pd.read_csv(topk_path)
        topk = topk[(topk['fc'] == fc_type) & (topk['test'] == test)]
        if 'mask' not in topk:
            topk['mask'] = 'personal'
        for mask, style in (('personal', '-'), ('shared', '--')):
            sub = topk[topk['mask'] == mask].groupby('keep_frac')['test_r2'].agg(['mean', 'std']).reset_index()
            if len(sub):
                ax.errorbar(sub['keep_frac'] * 100, sub['mean'], yerr=sub['std'].fillna(0.0), fmt=style, marker='o',
                            color='grey', capsize=3, label=f'top-K {mask} + {model_name} (mean ± SD over seeds)')
        if 'split_seed' in topk:   # the same split as RL (split seed = rl.seed): the matched single-seed reference
            same = topk[(topk['mask'] == 'personal') & (topk['split_seed'] == cfg['rl']['seed'])].sort_values('keep_frac')
            if len(same):
                ax.plot(same['keep_frac'] * 100, same['test_r2'], 'x', color='black', ms=7,
                        label=f'top-K personal + {model_name}, RL split (seed {cfg["rl"]["seed"]})')
    by_level = os.path.join(shared_predictor_dir(cfg, fc_type, test), 'r2_by_level.csv')
    if os.path.exists(by_level):
        ref = pd.read_csv(by_level)
        ref = ref[ref['mask'] == 'topk'] if 'mask' in ref else ref.iloc[:0]
        if len(ref):
            ax.plot(ref['keep_frac'] * 100, ref['r2'], ':', color='grey', label='top-|FC| + frozen reward predictor')
    runs = plot_groups(runs).sort_values('test_keep_frac_mean')
    fixed = runs['fixed_keep'].notna() if 'fixed_keep' in runs else pd.Series(False, index=runs.index)
    # learned-STOP runs form the λ curve; fixed-keep runs (rl.fixed_keep: only which edges is learned) are single points
    for sub, color, line, name in ((runs[~fixed], 'crimson', '-', 'RL agent'),
                                   (runs[fixed], 'darkorange', 'none', 'RL fixed keep')):
        if not len(sub):
            continue
        x, xerr = sub['test_keep_frac_mean'] * 100, sub['test_keep_frac_sd'] * 100
        y, yerr = sub['plot_test_r2'], sub['plot_test_r2_sd'].fillna(0.0)
        seeds_label = (' (mean ± SD over PPO seeds, else training seeds)' if (sub['n_ppo_seeds'] > 1).any()
                       else ' (mean ± SD over training seeds)' if (sub['n_final_seeds'] > 1).any() else '')
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, marker='*', ls=line, ms=12, color=color, capsize=4,
                    label=f'{name} + final {model_name}{seeds_label}')
        ax.errorbar(x, sub['predictor_test_r2'], xerr=xerr, marker='o', ls='--' if line == '-' else 'none', mfc='none',
                    color=color, capsize=4, alpha=0.7, label=f'{name} + frozen reward predictor')
        variants = sub['variant'] if 'variant' in sub else [None] * len(sub)
        for xi, yi, lam, variant in zip(x, y, sub['sparsity_lambda'], variants):
            ax.annotate(run_label(lam, variant), (xi, yi), textcoords='offset points', xytext=(4, 6), fontsize=7,
                        color=color)
    ax.set_xlabel('Edges kept (%)  [RL: mean ± SD across test subjects]')
    ax.set_ylabel('Test R²')
    ax.set_title(f'{fc_type} | {test}')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_keep_hist(keep, title, n_steps, out_path, action='edges'):
    fig, ax = plt.subplots(figsize=(6, 4))
    if action == 'nodes':   # C(N − t, 2) levels: uneven, so plain 2.5% bins
        bins = np.linspace(0, 100, 41)
    else:
        bins = np.linspace(0, 100, n_steps + 2) - 100 / (2 * n_steps)
    ax.hist(keep * 100, bins=bins, edgecolor='white')
    ax.set_xlabel("Edges kept at the agent's STOP (%)")
    ax.set_ylabel('Test subjects')
    ax.set_title(f'{title}: personalised sparsity')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def r2_by_keep(final_dir, keep, eids):
    preds = pd.read_csv(os.path.join(final_dir, 'test_predictions.csv'))
    df = preds.merge(pd.DataFrame({'eid': eids, 'keep_frac': keep}), on='eid')
    rows = []
    for k, g in df.groupby('keep_frac'):
        rows.append({'keep_frac': k, 'n': len(g),
                     'r2': r2_score(g['actual'], g['predicted']) if len(g) > 1 else np.nan,
                     'rmse': float(np.sqrt(mean_squared_error(g['actual'], g['predicted'])))})
    return pd.DataFrame(rows)


def retention_outputs(cfg, fc_type, test, final_dir, out_dir, tag, title):
    region_file = os.path.join(cfg['paths']['region_dir'], cfg['fc_types'][fc_type]['regions_file'])
    node_names, edge_list, _ = parse_region_map(region_file)
    masks = np.load(os.path.join(final_dir, 'stopped_masks_test.npy'))
    removal = np.load(os.path.join(final_dir, 'removal_step_test.npy')).astype(float)
    retention = masks.mean(0)
    removal[removal < 0] = np.nan
    with np.errstate(invalid='ignore'):
        mean_removal = np.nanmean(removal, axis=0) if np.isfinite(removal).any() else np.full(len(edge_list), np.nan)
    networks, net_order = load_networks(cfg, fc_type, node_names)

    edges = pd.DataFrame({'edge': np.arange(len(edge_list)),
                          'node_i': [node_names[i] for i in edge_list[:, 0]],
                          'node_j': [node_names[j] for j in edge_list[:, 1]],
                          'network_i': [networks[i] for i in edge_list[:, 0]],
                          'network_j': [networks[j] for j in edge_list[:, 1]],
                          'retention': retention, 'mean_removal_step': mean_removal})
    edges.sort_values('retention', ascending=False).to_csv(
        os.path.join(out_dir, f'edge_ranking_{tag}.csv'), index=False)

    pair = edges.assign(a=[min(a, b, key=net_order.index) for a, b in zip(edges['network_i'], edges['network_j'])],
                        b=[max(a, b, key=net_order.index) for a, b in zip(edges['network_i'], edges['network_j'])])
    table = pair.groupby(['a', 'b'])['retention'].mean().unstack()
    table = table.reindex(index=[n for n in net_order if n in table.index],
                          columns=[n for n in net_order if n in table.columns])
    table.to_csv(os.path.join(out_dir, f'network_retention_{tag}.csv'))

    N = len(node_names)
    mat = np.full((N, N), np.nan)
    mat[edge_list[:, 0], edge_list[:, 1]] = retention
    mat[edge_list[:, 1], edge_list[:, 0]] = retention
    order = sorted(range(N), key=lambda i: (net_order.index(networks[i]), i))
    mat = mat[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(mat, cmap='viridis', vmin=0, vmax=1)
    ax.grid(False)
    labels = [networks[i] for i in order]
    bounds = [i for i in range(1, N) if labels[i] != labels[i - 1]]
    for b in bounds:
        ax.axhline(b - 0.5, color='white', lw=0.8)
        ax.axvline(b - 0.5, color='white', lw=0.8)
    starts = [0] + bounds
    ends = bounds + [N]
    ax.set_xticks([(s + e - 1) / 2 for s, e in zip(starts, ends)])
    ax.set_xticklabels([labels[s] for s in starts], rotation=90)
    ax.set_yticks([(s + e - 1) / 2 for s, e in zip(starts, ends)])
    ax.set_yticklabels([labels[s] for s in starts])
    fig.colorbar(im, ax=ax, label='Fraction of test subjects keeping the edge')
    ax.set_title(f'{title}: edge retention at STOP')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'edge_retention_{tag}.png'), dpi=150)
    plt.close(fig)


def rl_loss_curves(cfg, fc_type, test, out_dir):
    """loss_curves_{FC}_{TEST}.png/.csv: train/val loss per epoch (1-based) of the reward predictor and of every run's
    final GNN. Returns the long table (stage, sparsity_lambda, variant, epoch, train_loss, val_loss, lr), or None."""
    sources = [('predictor', np.nan, '', shared_predictor_dir(cfg, fc_type, test))]
    sources += [('final', lam, variant or '', stage_dir(cfg, fc_type, test, 'final', lam, variant))
                for lam, variant in agent_runs(cfg, fc_type, test)]
    frames = []
    for stage, lam, variant, d in sources:
        path = os.path.join(d, 'losses.csv')
        if os.path.exists(path):
            df = pd.read_csv(path)
            df['epoch'] = df['epoch'] + 1   # losses.csv is indexed from 0; best_epoch counts from 1
            frames.append(df.assign(stage=stage, sparsity_lambda=lam, variant=variant))
    if not frames:
        return None
    losses = pd.concat(frames, ignore_index=True)
    keys = ['stage', 'sparsity_lambda', 'variant']
    losses = losses[keys + [c for c in losses.columns if c not in keys]]
    losses.to_csv(os.path.join(out_dir, f'loss_curves_{fc_type}_{test}.csv'), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, stage, title in ((axes[0], 'predictor', 'Reward predictor (random masks)'),
                             (axes[1], 'final', 'Final GATv2 (agent-stopped graphs)')):
        sub = losses[losses['stage'] == stage]
        for i, ((lam, variant), run) in enumerate(sub.groupby(['sparsity_lambda', 'variant'], dropna=False)):
            label = 'predictor' if stage == 'predictor' else run_label(lam, variant)
            ax.plot(run['epoch'], run['val_loss'], color=f'C{i}', label=f'{label} val')
            ax.plot(run['epoch'], run['train_loss'], '--', color=f'C{i}', alpha=0.5, label=f'{label} train')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.3)
        if len(sub):
            ax.legend(fontsize=7)
    axes[0].set_ylabel('MSE (scaled target)')
    fig.suptitle(f'{fc_type} | {test}: loss per epoch')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'loss_curves_{fc_type}_{test}.png'), dpi=150)
    plt.close(fig)
    return losses


def export_safe(df, name):
    """Drop columns the repo exporter would reject (ID-like names such as 'subjects_per_iter', 7-digit integer
    values), so a training log never aborts the aggregate export."""
    keep = []
    for col in df.columns:
        try:
            check_table(df[[col]], name)
            keep.append(col)
        except ParticipantDataError as e:
            print(f"  {name}: dropping column {col!r} ({e})")
    return df[keep]


def agent_config(agent_dir, cfg):
    """rl block of the run (agent/config.yaml snapshot), falling back to the current config."""
    path = os.path.join(agent_dir, 'config.yaml')
    if os.path.exists(path):
        with open(path) as f:
            snap = yaml.safe_load(f) or {}
        rl = snap.get('rl') or {}
        if rl.get('ppo'):
            return rl
    return cfg['rl']


AGENT_TABLE_METRICS = ['val_objective', 'val_mse', 'val_mse_full', 'val_r2', 'val_r2_full', 'val_keep_frac_mean',
                       'val_keep_frac_sd', 'val_keep0_frac', 'val_keep_all_frac', 'test_objective', 'test_mse',
                       'test_r2', 'test_r2_full', 'test_keep_frac_mean', 'test_keep_frac_sd', 'test_keep0_frac',
                       'test_keep_all_frac']
AGENT_TIME_COMPONENTS = ('ppo_rollout', 'ppo_update', 'ppo_eval', 'total')


def agent_table(cfg, fc_type, test, out_dir):
    """agent_runs_{FC}_{TEST}.csv/.png: one row per finished agent run (agent/metrics.json), for the PPO batch-size
    ablation. Greedy metrics are on the frozen reward predictor; objective = MSE − λ·(1 − keep) (lower is better;
    val_objective − val_mse_full < 0 means the agent beats keeping every edge). Episodes are in thousands."""
    rows = []
    for lam, variant in agent_runs(cfg, fc_type, test):
        agent_dir = stage_dir(cfg, fc_type, test, 'agent', lam, variant)
        path = os.path.join(agent_dir, 'metrics.json')
        if not os.path.exists(path):
            continue
        with open(path) as f:
            m = json.load(f)
        rl = agent_config(agent_dir, cfg)
        ppo = rl['ppo']
        batch = m.get('ppo_batch', ppo['subjects_per_iter'])
        ppo_seed = ppo.get('seed')
        iterations = m['iterations_run']
        minutes = {c: m.get(f'time_{c}_min', np.nan) for c in AGENT_TIME_COMPONENTS}
        episodes_k = iterations * batch / 1000
        rows.append({'fc': fc_type, 'test': test, 'run': run_tag(lam, variant), 'sparsity_lambda': lam,
                     'variant': variant or '', 'ppo_batch': batch, 'ppo_patience': m.get('ppo_patience', ppo['patience']),
                     'ppo_seed': m.get('ppo_seed', rl.get('seed') if ppo_seed is None else ppo_seed),
                     'stop_warmup_iters': m.get('stop_warmup_iters', ppo.get('stop_warmup_iters') or 0),
                     'edge_features': m.get('edge_features', '+'.join((rl.get('policy') or {}).get('edge_features')
                                                                      or ['z'])),
                     'fixed_keep': m.get('fixed_keep', rl.get('fixed_keep')),
                     'greedy_stop': m.get('greedy_stop') or 'threshold',
                     'eval_every': ppo['eval_every'], 'iterations_run': iterations,
                     'best_iteration': m['best_iteration'], 'episodes_k': episodes_k,
                     'best_episodes_k': m['best_iteration'] * batch / 1000,
                     **{f'agent_minutes_{c}': v for c, v in minutes.items()},
                     'minutes_per_100k_episodes': minutes['total'] / episodes_k * 100 if episodes_k else np.nan,
                     **{k: m.get(k, np.nan) for k in AGENT_TABLE_METRICS},
                     'val_objective_vs_keep_all': m.get('val_objective', np.nan) - m.get('val_mse_full', np.nan)})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f'agent_runs_{fc_type}_{test}.csv'), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = (('val_objective_vs_keep_all', 'Greedy val objective − keep-all MSE\n(< 0: beats keeping every edge)'),
              ('val_keep_frac_mean', 'Greedy val mean edges kept'),
              ('agent_minutes_total', 'Agent training minutes'))
    series = df['variant'].replace('', 'main')   # one line per run variant (main, bs1024, s1, ...) against λ
    for ax, (col, title) in zip(axes, panels):
        for i, (name, g) in enumerate(df.groupby(series)):
            g = g.sort_values('sparsity_lambda')
            ax.plot(g['sparsity_lambda'], g[col], 'o-', color=f'C{i}', label=name)
        ax.set_xlabel('Sparsity λ')
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].axhline(0, color='grey', lw=0.8)
    axes[1].set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=8)
    fig.suptitle(f'{fc_type} | {test}: PPO agent runs (frozen reward predictor)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'agent_runs_{fc_type}_{test}.png'), dpi=150)
    plt.close(fig)
    return df


def agent_curves(cfg, fc_type, test, out_dir):
    """agent_curves_{FC}_{TEST}.csv/.png: every agent run's log.csv (rollout statistics per PPO iteration) joined with
    its evals.csv (greedy val / half-B evaluation every eval_every iterations; empty on other iterations), against
    episodes seen (thousands), so runs with different PPO batch sizes line up."""
    frames = []
    for lam, variant in agent_runs(cfg, fc_type, test):
        agent_dir = stage_dir(cfg, fc_type, test, 'agent', lam, variant)
        log_path, evals_path = os.path.join(agent_dir, 'log.csv'), os.path.join(agent_dir, 'evals.csv')
        if not os.path.exists(log_path):
            continue
        df = pd.read_csv(log_path)
        if os.path.exists(evals_path):
            df = df.merge(pd.read_csv(evals_path), on='iteration', how='left', suffixes=('', '_eval'))
        batch = agent_config(agent_dir, cfg)['ppo']['subjects_per_iter']
        df.insert(0, 'episodes_k', df['iteration'] * batch / 1000)
        for i, (k, v) in enumerate((('run', run_tag(lam, variant)), ('sparsity_lambda', lam),
                                    ('variant', variant or ''), ('ppo_batch', batch))):
            df.insert(i, k, v)
        frames.append(df)
    if not frames:
        return None
    curves = export_safe(pd.concat(frames, ignore_index=True), f'agent_curves_{fc_type}_{test}.csv')
    curves.to_csv(os.path.join(out_dir, f'agent_curves_{fc_type}_{test}.csv'), index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for i, (run, g) in enumerate(curves.groupby('run', sort=False)):
        color = f'C{i % 10}'
        label = run_label(g['sparsity_lambda'].iloc[0], g['variant'].iloc[0])
        if 'p_stop_t0' in g:
            axes[0, 0].plot(g['episodes_k'], g['p_stop_t0'], color=color, label=label)
        if 'error_return_mean' in g:
            axes[0, 1].plot(g['episodes_k'], g['error_return_mean'], color=color, label=f'{label} error')
            axes[0, 1].plot(g['episodes_k'], g['sparsity_return_mean'], '--', color=color, alpha=0.7,
                            label=f'{label} sparsity')
        ev = g.dropna(subset=['val_objective']) if 'val_objective' in g else g.iloc[:0]
        if len(ev):
            axes[1, 0].plot(ev['episodes_k'], ev['val_objective'] - ev['val_mse_full'], 'o-', ms=3, color=color,
                            label=label)
            axes[1, 1].plot(ev['episodes_k'], ev['val_keep_frac_mean'], 'o-', ms=3, color=color, label=label)
    titles = (('Mean P(STOP) on the full graph, rollouts', (-0.02, 1.02)),
              ('Rollout return: error (solid), sparsity (dashed)', None),
              ('Greedy val objective − keep-all MSE (< 0: beats keep-all)', None),
              ('Greedy val mean edges kept', (-0.02, 1.02)))
    for ax, (title, ylim) in zip(axes.flat, titles):
        ax.set_title(title)
        ax.set_xlabel('Episodes seen (thousands)')
        ax.grid(alpha=0.3)
        if ylim:
            ax.set_ylim(*ylim)
    axes[1, 0].axhline(0, color='grey', lw=0.8)
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=6, ncol=2)
    fig.suptitle(f'{fc_type} | {test}: PPO training curves')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'agent_curves_{fc_type}_{test}.png'), dpi=150)
    plt.close(fig)
    return curves


def predictor_check(cfg, fc_type, test):
    """The shared reward predictor's full- vs empty-graph test R² (from predictor/metrics.json), for rl_results.csv."""
    path = os.path.join(shared_predictor_dir(cfg, fc_type, test), 'metrics.json')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        m = json.load(f)
    full, empty = m.get('test_r2_full_graph'), m.get('test_r2_empty_graph')
    return {'reward_predictor_test_r2_full_graph': full, 'reward_predictor_test_r2_empty_graph': empty,
            'reward_predictor_uses_fc': m.get('predictor_uses_fc')}


def write_timing(cfg, out_dir):
    """summary/timing.csv for every FC × test × run with at least one timed stage (finished or not). Returns the frame."""
    rows = [r for fc_type in cfg['fc_types'] for test in cfg['tests']
            for lam, variant in (agent_runs(cfg, fc_type, test) or [(sparsity_lambda(cfg), run_variant(cfg))])
            for r in timing_rows(pipeline_stage_dirs(cfg, fc_type, test, lam, variant), fc=fc_type, test=test,
                                 sparsity_lambda=lam, variant=variant or '')]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'timing.csv'), index=False)
    totals = df[df['component'] == 'total'].pivot_table(index=['fc', 'test', 'sparsity_lambda', 'variant'],
                                                         columns='stage', values='minutes')
    print("Minutes per stage (compute time, summed across resumed sessions):")
    print(totals[[c for c in ('predictor', 'agent', 'final', 'pipeline') if c in totals]].round(1).to_string())
    return df


REFINE_RE = re.compile(r'^r(\d+)$')   # refinement round variants: r1, r2, ...


def read_metrics(path):
    path = os.path.join(path, 'metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def mask_jaccard(a, b):
    """Mean per-subject Jaccard of two (n, E) bool mask arrays (two empty masks count as identical)."""
    inter = (a & b).sum(1)
    union = (a | b).sum(1)
    return float(np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean())


def final_seed_values(final):
    """{'val': {seed: R²}, 'test': {...}} from a final metrics.json; only the main run when there are no extra seeds
    (key 'main', which only pairs with another single-seed run)."""
    out = {}
    for split in ('val', 'test'):
        per = {int(k[len(f'{split}_r2_seed'):]): v for k, v in final.items()
               if k.startswith(f'{split}_r2_seed') and k[len(f'{split}_r2_seed'):].isdigit()}
        out[split] = per or {'main': final.get(f'{split}_r2')}
    return out


def refine_table(cfg, fc_type, test, out_dir):
    """refine_{FC}_{TEST}.csv (see the module docstring); None if there are no refinement rounds."""
    runs = agent_runs(cfg, fc_type, test)
    rounds = {}
    for lam, variant in runs:
        m = REFINE_RE.match(variant or '')
        if m:
            rounds.setdefault(lam, {0: None})[int(m.group(1))] = variant
    if not rounds:
        return None
    rules_path = os.path.join(out_dir, f'greedy_rules_{fc_type}_{test}.csv')
    rules = pd.read_csv(rules_path) if os.path.exists(rules_path) else None
    rows = []
    for lam, by_round in sorted(rounds.items()):
        prev_masks, prev_final = None, None
        for r in sorted(by_round):
            variant = by_round[r]
            tag = run_tag(lam, variant)
            row = {'fc': fc_type, 'test': test, 'sparsity_lambda': lam, 'round': r, 'run': tag}
            pred = read_metrics(os.path.join(stage_dir(cfg, fc_type, test), tag, 'predictor')) if r else None
            if pred:
                for split in ('val', 'test'):
                    for kind in ('agent', 'random', 'topk', 'full'):
                        for when in ('before', 'after'):
                            key = f'{split}_{kind}_r2_{when}'
                            row[f'predictor_{key}'] = pred.get(key)
                row['predictor_epochs_run'] = pred.get('epochs_run')
            agent = read_metrics(stage_dir(cfg, fc_type, test, 'agent', lam, variant))
            if agent:
                for key in ('val_keep_frac_mean', 'val_keep_frac_sd', 'val_keep0_frac', 'val_keep_all_frac',
                            'val_objective', 'val_mse_full', 'val_r2', 'val_r2_full', 'test_r2', 'best_iteration',
                            'iterations_run'):
                    row[f'agent_{key}'] = agent.get(key)
                if agent.get('val_objective') is not None and agent.get('val_mse_full') is not None:
                    row['agent_val_gain_vs_keep_all'] = agent['val_objective'] - agent['val_mse_full']
            if rules is not None:
                g = rules[(rules['run'] == tag) & (rules['rule'] == 'median') & (rules['split'] == 'val')]
                if len(g):
                    row['round0_predictor_val_objective'] = float(g['objective'].iloc[0])
                    row['round0_predictor_val_gain_vs_keep_all'] = float(g['gain_vs_keep_all'].iloc[0])
                    row['round0_predictor_val_r2'] = float(g['r2'].iloc[0])
            final_dir = stage_dir(cfg, fc_type, test, 'final', lam, variant)
            final = read_metrics(final_dir)
            if final:
                row.update(final_val_r2=final.get('val_r2'), final_test_r2=final.get('test_r2'),
                           final_test_keep_frac_mean=final.get('test_keep_frac_mean'))
                for key in ('n_final_seeds', 'val_r2_seeds_mean', 'val_r2_seeds_sd', 'test_r2_seeds_mean',
                            'test_r2_seeds_sd'):
                    if key in final:
                        row[f'final_{key}'] = final[key]
                # round r minus round r-1 of the same chain, paired by training seed (seeds both rounds have)
                seeds_r = final_seed_values(final)
                if prev_final is not None:
                    prev_seeds = final_seed_values(prev_final)
                    for split in ('val', 'test'):
                        common = sorted(set(seeds_r[split]) & set(prev_seeds[split]))
                        d = np.array([seeds_r[split][k] - prev_seeds[split][k] for k in common])
                        if len(d):
                            row[f'final_{split}_r2_delta_vs_previous_round_mean'] = float(d.mean())
                            row[f'final_{split}_r2_delta_vs_previous_round_sd'] = (float(d.std(ddof=1)) if len(d) > 1
                                                                                   else float('nan'))
                            row[f'final_{split}_r2_delta_n_seeds'] = len(d)
            prev_final = final
            masks_path = os.path.join(final_dir, 'stopped_masks_val.npy')
            masks = np.load(masks_path) if os.path.exists(masks_path) else None
            if masks is not None and prev_masks is not None and masks.shape == prev_masks.shape:
                row['val_mask_jaccard_vs_previous_round'] = mask_jaccard(masks, prev_masks)
            prev_masks = masks
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f'refine_{fc_type}_{test}.csv'), index=False)
    cols = ['sparsity_lambda', 'round', 'predictor_val_agent_r2_after', 'agent_val_keep_frac_mean',
            'agent_val_gain_vs_keep_all', 'round0_predictor_val_gain_vs_keep_all', 'val_mask_jaccard_vs_previous_round',
            'final_val_r2', 'final_test_r2', 'final_n_final_seeds', 'final_test_r2_seeds_mean', 'final_test_r2_seeds_sd',
            'final_test_r2_delta_vs_previous_round_mean', 'final_test_r2_delta_vs_previous_round_sd']
    print(f"Refinement rounds ({fc_type} {test}):")
    print(df[[c for c in cols if c in df]].round(4).to_string(index=False))
    return df


def epoch_flags(row, max_epochs):
    """hit_max_epochs: the main final GNN ran to training.max_epochs (no early stop); n_seeds_hit_max_epochs: how many
    of its training seeds did (epochs_run_seed{s}, final_gnn.py --extra-seeds; NaN without them)."""
    seeds = [v for k, v in row.items() if k.startswith('epochs_run_seed') and v is not None]
    epochs_run = row.get('epochs_run')
    return {'hit_max_epochs': bool(epochs_run is not None and epochs_run >= max_epochs),
            'n_seeds_hit_max_epochs': int(sum(v >= max_epochs for v in seeds)) if seeds else np.nan}


PPO_SEED_RE = re.compile(r'^(?:(?P<base>.+)-)?s(?P<seed>\d+)$')   # s1, keep20-s2: the same run with another PPO seed


def ppo_group(variant):
    """Variant without its PPO-seed suffix: 's1' -> None (the main run's group), 'keep20-s2' -> 'keep20',
    'keep20' -> 'keep20', None -> None."""
    variant = clean_variant(variant)
    if variant is None:
        return None
    m = PPO_SEED_RE.match(variant)
    return m.group('base') if m else variant


def run_final_r2(row, split):
    """A run's final-GNN R² on a split: the mean over its final-GNN seeds when it has several."""
    value = row.get(f'{split}_r2_seeds_mean')
    return row.get(f'{split}_r2') if value is None or pd.isna(value) else value


def group_runs(runs):
    """{(λ, group): [run rows]} over final-GNN rows (runs: DataFrame of rl_results rows), in a stable order."""
    groups = {}
    for _, row in runs.iterrows():
        groups.setdefault((float(row['sparsity_lambda']), ppo_group(row.get('variant'))), []).append(row)
    return groups


def sd(values):
    values = np.asarray([v for v in values if v is not None and not pd.isna(v)], dtype=float)
    return float(values.std(ddof=1)) if len(values) > 1 else np.nan


def mean(values):
    values = np.asarray([v for v in values if v is not None and not pd.isna(v)], dtype=float)
    return float(values.mean()) if len(values) else np.nan


def plot_groups(runs):
    """One plot point per run group: keep and predictor R² averaged over PPO seeds; plot_test_r2 = mean over PPO
    seeds of each run's final-seed mean, plot_test_r2_sd = SD over PPO seeds (or over final seeds for a single PPO
    seed)."""
    rows = []
    for (lam, group), members in group_runs(runs).items():
        first = members[0]
        final_r2 = [run_final_r2(m, 'test') for m in members]
        n_final = int(np.nanmax([m.get('n_final_seeds', 1) if not pd.isna(m.get('n_final_seeds', np.nan)) else 1
                                 for m in members]))
        rows.append({'sparsity_lambda': lam, 'variant': group,
                     'fixed_keep': first.get('fixed_keep', np.nan),
                     'test_keep_frac_mean': mean([m['test_keep_frac_mean'] for m in members]),
                     'test_keep_frac_sd': mean([m['test_keep_frac_sd'] for m in members]),
                     'predictor_test_r2': mean([m.get('predictor_test_r2') for m in members]),
                     'plot_test_r2': mean(final_r2),
                     'plot_test_r2_sd': (sd(final_r2) if len(members) > 1
                                         else first.get('test_r2_seeds_sd', np.nan)),
                     'n_ppo_seeds': len(members), 'n_final_seeds': n_final})
    return pd.DataFrame(rows)


def ppo_seed_table(cfg, fc_type, test, runs, out_dir):
    """ppo_seeds_{FC}_{TEST}.csv (see the module docstring). Returns the frame."""
    rows = []
    for (lam, group), members in group_runs(runs).items():
        seeds = []
        for m in members:
            agent = read_metrics(stage_dir(cfg, fc_type, test, 'agent', lam, clean_variant(m.get('variant')))) or {}
            seeds.append(agent.get('ppo_seed', cfg['rl']['seed']))
        row = {'fc': fc_type, 'test': test, 'sparsity_lambda': lam, 'group': group or '',
               'fixed_keep': members[0].get('fixed_keep', np.nan), 'action': members[0].get('action') or 'edges',
               'n_ppo_seeds': len(members), 'ppo_seeds': ' '.join(str(s) for s in sorted(seeds)),
               'runs': ' '.join(run_tag(lam, clean_variant(m.get('variant'))) for m in members),
               'n_final_seeds_min': int(min(m.get('n_final_seeds', 1) if not pd.isna(m.get('n_final_seeds', np.nan))
                                            else 1 for m in members)),
               'test_keep_frac_mean': mean([m['test_keep_frac_mean'] for m in members]),
               'test_keep_frac_mean_sd_over_ppo_seeds': sd([m['test_keep_frac_mean'] for m in members]),
               'predictor_test_r2_mean': mean([m.get('predictor_test_r2') for m in members])}
        for split in ('val', 'test'):
            values = [run_final_r2(m, split) for m in members]
            row[f'final_{split}_r2_mean'] = mean(values)
            row[f'final_{split}_r2_sd_over_ppo_seeds'] = sd(values)
            row[f'final_{split}_r2_within_ppo_seed_sd'] = mean([m.get(f'{split}_r2_seeds_sd') for m in members])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(['fixed_keep', 'sparsity_lambda', 'group'], na_position='first')
    df.to_csv(os.path.join(out_dir, f'ppo_seeds_{fc_type}_{test}.csv'), index=False)
    multi = df[df['n_ppo_seeds'] > 1]
    if len(multi):
        print(f"Runs with several PPO seeds ({fc_type} {test}; final R² mean ± SD over PPO seeds):")
        print(multi[['sparsity_lambda', 'group', 'n_ppo_seeds', 'n_final_seeds_min', 'test_keep_frac_mean',
                     'final_test_r2_mean', 'final_test_r2_sd_over_ppo_seeds', 'final_test_r2_within_ppo_seed_sd']]
              .round(4).to_string(index=False))
    return df


def topk_at(topk, keep, split_seed=None):
    """Top-K personal rows at one keep level (optionally one split seed)."""
    sub = topk[(topk['mask'] == 'personal') & np.isclose(topk['keep_frac'], keep)]
    if split_seed is not None and 'split_seed' in sub:
        sub = sub[sub['split_seed'] == split_seed]
    return sub


def fixed_keep_vs_topk(cfg, fc_type, test, groups, out_dir):
    """fixed_keep_vs_topk_{FC}_{TEST}.csv (see the module docstring); None without fixed-keep runs."""
    path = os.path.join(out_dir, f'fixed_keep_vs_topk_{fc_type}_{test}.csv')
    fixed = groups[groups['fixed_keep'].notna()] if 'fixed_keep' in groups else groups.iloc[:0]
    if not len(fixed):
        if os.path.exists(path):
            os.remove(path)
        return None
    topk_path = topk_results_path(cfg)
    topk = pd.read_csv(topk_path) if topk_path and os.path.exists(topk_path) else None
    if topk is not None:
        topk = topk[(topk['fc'] == fc_type) & (topk['test'] == test)]
        if 'mask' not in topk:
            topk['mask'] = 'personal'
    sim_path = os.path.join(out_dir, f'topk_similarity_{fc_type}_{test}.csv')
    sim = pd.read_csv(sim_path) if os.path.exists(sim_path) else None
    fk_path = os.path.join(out_dir, f'fixed_keep_{fc_type}_{test}.csv')
    fk = pd.read_csv(fk_path) if os.path.exists(fk_path) else None
    rows = []
    for _, g in fixed.iterrows():
        keep, runs = float(g['fixed_keep']), g['runs'].split()
        row = {k: g[k] for k in ('fc', 'test', 'fixed_keep', 'sparsity_lambda', 'group', 'n_ppo_seeds', 'ppo_seeds',
                                 'n_final_seeds_min', 'final_val_r2_mean', 'final_val_r2_sd_over_ppo_seeds',
                                 'final_test_r2_mean', 'final_test_r2_sd_over_ppo_seeds',
                                 'final_test_r2_within_ppo_seed_sd')}
        if topk is not None:
            for name, sub in (('rl_split', topk_at(topk, keep, cfg['rl']['seed'])), ('all_splits', topk_at(topk, keep))):
                for split in ('val', 'test'):
                    col = sub[f'{split}_r2'] if f'{split}_r2' in sub else []
                    row[f'topk_{name}_{split}_r2_mean'] = mean(col)
                    row[f'topk_{name}_{split}_r2_sd'] = sd(col)
                row[f'topk_{name}_n'] = len(sub)
            for split in ('val', 'test'):
                row[f'{split}_r2_rl_minus_topk_rl_split'] = row[f'final_{split}_r2_mean'] - row[f'topk_rl_split_{split}_r2_mean']
                row[f'{split}_r2_rl_minus_topk_all_splits'] = (row[f'final_{split}_r2_mean']
                                                              - row[f'topk_all_splits_{split}_r2_mean'])
        if sim is not None:
            sub = sim[(sim['scope'] == 'greedy') & (sim['split'] == 'val') & sim['run'].isin(runs)]
            for col in ('excess_top_fc', 'excess_shared', 'pairwise_jaccard_agent', 'pairwise_jaccard_top_fc',
                        'pos_frac_agent', 'pos_frac_top_fc', 'retention_corr_top_fc', 'spearman_removal_vs_absfc_mean'):
                if col in sub:
                    row[f'sim_val_{col}_mean'] = mean(sub[col])
                    row[f'sim_val_{col}_sd'] = sd(sub[col])
        if fk is not None:
            sub = fk[(fk['order'] == 'agent') & (fk['split'] == 'val') & fk['run'].isin(runs)]
            if len(sub):
                row['predictor_val_r2_agent_mean'] = mean(sub['r2'])
                row['predictor_val_r2_minus_weak_fc_first_mean'] = mean(sub['r2_minus_weak_fc_first'])
                row['predictor_val_r2_minus_weak_fc_first_sd'] = sd(sub['r2_minus_weak_fc_first'])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values('fixed_keep')
    df.to_csv(path, index=False)
    cols = ['fixed_keep', 'n_ppo_seeds', 'final_test_r2_mean', 'final_test_r2_sd_over_ppo_seeds',
            'topk_rl_split_test_r2_mean', 'topk_all_splits_test_r2_mean', 'test_r2_rl_minus_topk_rl_split',
            'sim_val_excess_top_fc_mean', 'sim_val_pairwise_jaccard_agent_mean', 'sim_val_pairwise_jaccard_top_fc_mean']
    print(f"Fixed-keep agents vs top-K ({fc_type} {test}):")
    print(df[[c for c in cols if c in df]].round(4).to_string(index=False))
    return df


def summarize(cfg):
    output_dir = cfg['paths']['output_dir']
    out_dir = os.path.join(output_dir, 'summary')
    os.makedirs(out_dir, exist_ok=True)
    n_steps = cfg['rl']['n_steps']
    write_timing(cfg, out_dir)
    rows = []
    for fc_type in cfg['fc_types']:
        for test in cfg['tests']:
            rl_loss_curves(cfg, fc_type, test, out_dir)
            check = predictor_check(cfg, fc_type, test)
            if check and check['reward_predictor_uses_fc'] is False:
                print(f"WARNING: {fc_type} {test} reward predictor barely uses FC (full-graph test R² "
                      f"{check['reward_predictor_test_r2_full_graph']:.4f} vs empty "
                      f"{check['reward_predictor_test_r2_empty_graph']:.4f}): the agent runs on it are not meaningful")
            agent_table(cfg, fc_type, test, out_dir)
            agent_curves(cfg, fc_type, test, out_dir)
            refine_table(cfg, fc_type, test, out_dir)
            runs = []
            for lam, variant in agent_runs(cfg, fc_type, test):
                final_dir = stage_dir(cfg, fc_type, test, 'final', lam, variant)
                metrics_path = os.path.join(final_dir, 'metrics.json')
                if not os.path.exists(metrics_path):
                    continue
                with open(metrics_path) as f:
                    row = {'variant': variant, **json.load(f), **check}
                runs.append(row)
                row.update(epoch_flags(row, cfg['training']['max_epochs']))
                tag = f'{fc_type}_{test}_{run_tag(lam, variant)}'
                eids = np.load(os.path.join(final_dir, 'eids_test.npy'))
                masks = np.load(os.path.join(final_dir, 'stopped_masks_test.npy'))
                keep = masks.sum(1) / masks.shape[1]   # = schedule[stop step] / E for either action
                plot_keep_hist(keep, f'{fc_type} | {test} | {run_label(lam, variant)}', n_steps,
                               os.path.join(out_dir, f'keep_hist_{tag}.png'), rl_action(cfg['rl']))
                r2_by_keep(final_dir, keep, eids).to_csv(os.path.join(out_dir, f'r2_by_keep_{tag}.csv'), index=False)
                retention_outputs(cfg, fc_type, test, final_dir, out_dir, tag,
                                  f'{fc_type} | {test} | {run_label(lam, variant)}')
            if runs:
                plot_vs_topk(cfg, fc_type, test, pd.DataFrame(runs),
                             os.path.join(out_dir, f'rl_vs_topk_{fc_type}_{test}.png'))
                groups = ppo_seed_table(cfg, fc_type, test, pd.DataFrame(runs), out_dir)
                fixed_keep_vs_topk(cfg, fc_type, test, groups, out_dir)
                rows += runs
    if not rows:
        print(f"No finished final GNNs under {output_dir}")
        return None
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'rl_results.csv'), index=False)
    cols = ['fc', 'test', 'sparsity_lambda', 'variant', 'reward_predictor_test_r2_full_graph', 'test_r2', 'predictor_test_r2', 'predictor_test_r2_full', 'test_keep_frac_mean',
            'test_keep_frac_sd', 'hit_max_epochs', 'n_seeds_hit_max_epochs', 'pipeline_minutes_total']
    print(df[[c for c in cols if c in df]].to_string(index=False))
    print(f"Summary written to {out_dir}")
    return df


def auto_summarize(cfg):
    """Run summarize() at the end of a training script, then the aggregate-only export into the repo; never raises."""
    try:
        with plt.style.context('default'):   # Optuna's matplotlib plots switch the global style to ggplot
            summarize(cfg)
    except Exception:   # noqa: BLE001
        traceback.print_exc()
        print("Summary failed; rerun python rl/summarize.py by hand")
        return
    auto_export(cfg)


def main():
    parser = argparse.ArgumentParser(description="Summarize RL sparsification runs")
    parser.add_argument('--config', default='configs/rl.yaml')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='Config overrides')
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    summarize(cfg)
    auto_export(cfg)


if __name__ == '__main__':
    main()
