"""Stage 4: summarize the RL runs and compare them with the existing top-K GATv2 results.

Every finished final GNN is one run: {FC}/{TEST}/lam{λ}/final/ (λ = rl.sparsity_lambda). Writes to {output_dir}/summary/:
  rl_results.csv                       one row per FC × test × λ (final-GNN and frozen-predictor metrics, sparsity)
  rl_vs_topk_{FC}_{TEST}.png           top-K test R² vs keep % (read from paths.topk_results, not retrained; the entry
                                       matching rl.gnn_tuning, mean ± SD over seeds), the RL final GNN of every λ at its
                                       mean keep % (± SD across subjects), and the frozen predictor on the agent's graphs
                                       and on top-|FC| graphs (predictor/r2_by_level.csv)
  keep_hist_{FC}_{TEST}_lam{λ}.png     distribution of the agent's chosen keep % on test subjects
  r2_by_keep_{FC}_{TEST}_lam{λ}.csv    final-GNN test metrics grouped by the subject's chosen keep level
  edge_retention_{FC}_{TEST}_lam{λ}.png  fraction of test subjects keeping each edge, nodes ordered by network
  network_retention_{FC}_{TEST}_lam{λ}.csv  mean retention within/between networks
  edge_ranking_{FC}_{TEST}_lam{λ}.csv  edges by retention, with node/network names and mean removal step
  loss_curves_{FC}_{TEST}.png / .csv   train/val loss per epoch of the reward predictor and of each λ's final GNN
                                       (written whenever predictor/losses.csv exists, even before any final run)
  timing.csv                           minutes per FC × test × λ × stage × component (from each stage's timing.json),
                                       a 'total' row per stage and a pipeline/total row (the whole run's compute time;
                                       the shared predictor is counted in every λ's pipeline total)
Then copies the aggregate files (no per-subject rows) into the repo, see common/export_results.py.

Example:
    python rl/summarize.py --config configs/rl.yaml
"""
import argparse
import json
import os
import sys
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config
from common.data import parse_region_map
from common.export_results import auto_export
from rl.masking import removal_schedule
from rl.setup import lambda_runs, lambda_tag, pipeline_stage_dirs, sparsity_lambda, stage_dir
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


def plot_vs_topk(cfg, fc_type, test, runs, out_path):
    """runs: one metrics row per λ (rl_results rows of this FC × test)."""
    fig, ax = plt.subplots(figsize=(8, 5))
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
                            color='grey', capsize=3, label=f'top-K {mask} + GATv2 (mean ± SD over seeds)')
    by_level = os.path.join(stage_dir(cfg, fc_type, test, 'predictor'), 'r2_by_level.csv')
    if os.path.exists(by_level):
        ref = pd.read_csv(by_level)
        ref = ref[ref['mask'] == 'topk'] if 'mask' in ref else ref.iloc[:0]
        if len(ref):
            ax.plot(ref['keep_frac'] * 100, ref['r2'], ':', color='grey', label='top-|FC| + frozen reward predictor')
    runs = runs.sort_values('test_keep_frac_mean')
    x, xerr = runs['test_keep_frac_mean'] * 100, runs['test_keep_frac_sd'] * 100
    ax.errorbar(x, runs['test_r2'], xerr=xerr, fmt='*-', ms=12, color='crimson', capsize=4,
                label='RL agent + final GATv2')
    ax.errorbar(x, runs['predictor_test_r2'], xerr=xerr, fmt='o--', mfc='none', color='crimson', capsize=4,
                alpha=0.7, label='RL agent + frozen reward predictor')
    for xi, yi, lam in zip(x, runs['test_r2'], runs['sparsity_lambda']):
        ax.annotate(f'λ={lam:g}', (xi, yi), textcoords='offset points', xytext=(4, 6), fontsize=7, color='crimson')
    ax.set_xlabel('Edges kept (%)  [RL: mean ± SD across test subjects]')
    ax.set_ylabel('Test R²')
    ax.set_title(f'{fc_type} | {test}')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def keep_levels(stop_step, num_edges, n_steps):
    schedule = np.array(removal_schedule(num_edges, n_steps))
    return schedule[stop_step] / num_edges


def plot_keep_hist(keep, title, n_steps, out_path):
    fig, ax = plt.subplots(figsize=(6, 4))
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
    """loss_curves_{FC}_{TEST}.png/.csv: train/val loss per epoch (1-based) of the reward predictor and of every λ's
    final GNN. Returns the long table (stage, sparsity_lambda, epoch, train_loss, val_loss, lr), or None."""
    sources = [('predictor', np.nan, stage_dir(cfg, fc_type, test, 'predictor'))]
    sources += [('final', lam, stage_dir(cfg, fc_type, test, 'final', lam)) for lam in lambda_runs(cfg, fc_type, test)]
    frames = []
    for stage, lam, d in sources:
        path = os.path.join(d, 'losses.csv')
        if os.path.exists(path):
            df = pd.read_csv(path)
            df['epoch'] = df['epoch'] + 1   # losses.csv is indexed from 0; best_epoch counts from 1
            frames.append(df.assign(stage=stage, sparsity_lambda=lam))
    if not frames:
        return None
    losses = pd.concat(frames, ignore_index=True)
    losses = losses[['stage', 'sparsity_lambda'] + [c for c in losses.columns if c not in ('stage', 'sparsity_lambda')]]
    losses.to_csv(os.path.join(out_dir, f'loss_curves_{fc_type}_{test}.csv'), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, stage, title in ((axes[0], 'predictor', 'Reward predictor (random masks)'),
                             (axes[1], 'final', 'Final GATv2 (agent-stopped graphs)')):
        sub = losses[losses['stage'] == stage]
        for i, (lam, run) in enumerate(sub.groupby('sparsity_lambda', dropna=False)):
            label = 'predictor' if stage == 'predictor' else f'λ={lam:g}'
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


def predictor_check(cfg, fc_type, test):
    """The shared reward predictor's full- vs empty-graph test R² (from predictor/metrics.json), for rl_results.csv."""
    path = os.path.join(stage_dir(cfg, fc_type, test, 'predictor'), 'metrics.json')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        m = json.load(f)
    full, empty = m.get('test_r2_full_graph'), m.get('test_r2_empty_graph')
    return {'reward_predictor_test_r2_full_graph': full, 'reward_predictor_test_r2_empty_graph': empty,
            'reward_predictor_uses_fc': m.get('predictor_uses_fc')}


def write_timing(cfg, out_dir):
    """summary/timing.csv for every FC × test × λ with at least one timed stage (finished or not). Returns the frame."""
    rows = [r for fc_type in cfg['fc_types'] for test in cfg['tests']
            for lam in (lambda_runs(cfg, fc_type, test) or [sparsity_lambda(cfg)])
            for r in timing_rows(pipeline_stage_dirs(cfg, fc_type, test, lam), fc=fc_type, test=test,
                                 sparsity_lambda=lam)]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'timing.csv'), index=False)
    totals = df[df['component'] == 'total'].pivot_table(index=['fc', 'test', 'sparsity_lambda'], columns='stage',
                                                         values='minutes')
    print("Minutes per stage (compute time, summed across resumed sessions):")
    print(totals[[c for c in ('predictor', 'agent', 'final', 'pipeline') if c in totals]].round(1).to_string())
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
            runs = []
            for lam in lambda_runs(cfg, fc_type, test):
                final_dir = stage_dir(cfg, fc_type, test, 'final', lam)
                metrics_path = os.path.join(final_dir, 'metrics.json')
                if not os.path.exists(metrics_path):
                    continue
                with open(metrics_path) as f:
                    row = {**json.load(f), **check}
                runs.append(row)
                tag = f'{fc_type}_{test}_{lambda_tag(lam)}'
                stop_step = np.load(os.path.join(final_dir, 'stop_step_test.npy')).astype(int)
                eids = np.load(os.path.join(final_dir, 'eids_test.npy'))
                num_edges = np.load(os.path.join(final_dir, 'stopped_masks_test.npy'), mmap_mode='r').shape[1]
                keep = keep_levels(stop_step, num_edges, n_steps)
                plot_keep_hist(keep, f'{fc_type} | {test} | λ={lam:g}', n_steps,
                               os.path.join(out_dir, f'keep_hist_{tag}.png'))
                r2_by_keep(final_dir, keep, eids).to_csv(os.path.join(out_dir, f'r2_by_keep_{tag}.csv'), index=False)
                retention_outputs(cfg, fc_type, test, final_dir, out_dir, tag, f'{fc_type} | {test} | λ={lam:g}')
            if runs:
                plot_vs_topk(cfg, fc_type, test, pd.DataFrame(runs),
                             os.path.join(out_dir, f'rl_vs_topk_{fc_type}_{test}.png'))
                rows += runs
    if not rows:
        print(f"No finished final GNNs under {output_dir}")
        return None
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'rl_results.csv'), index=False)
    cols = ['fc', 'test', 'sparsity_lambda', 'reward_predictor_test_r2_full_graph', 'test_r2', 'predictor_test_r2', 'predictor_test_r2_full', 'test_keep_frac_mean',
            'test_keep_frac_sd', 'pipeline_minutes_total']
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
