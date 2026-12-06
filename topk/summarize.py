"""Aggregate {paths.output_dir}/results.csv into tables and R²-vs-keep% plots.

Outputs in {paths.output_dir}/summary/:
  {metric}_by_keep.csv / {metric}_vs_keep.png               mean ± SD across seeds
  {metric}_delta_vs_full.csv / {metric}_delta_vs_full.png   per-seed difference from personal keep=1.0
                                                             (same split), mean ± SD across seeds
  loss_curves.csv / loss_curves_{FC}_{TEST}.png             train/val loss per epoch of every run (from each
                                                             run's losses.csv), one panel per keep level × mask
  collapsed_runs.csv                                         runs whose val R² stayed near the demographics-only
                                                             (keep 0.0) level: a training failure, not a sparsity
                                                             effect (see flag_collapsed)
For Optuna runs (topk/run_optuna.py; one seed, so no error bars), also:
  best_params_vs_keep_{TEST}.png                            best hyperparameters per keep level
  param_importance_by_keep.csv / param_importance_by_keep_{FC}_{mask}.png
                                                             fANOVA importance, mean over tests
"""
import argparse
import glob
import json
import os
import sys
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config
from common.export_results import auto_export
from topk.sparsify import is_redundant


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize sparsity sweep results")
    parser.add_argument('--config', default='configs/topk.yaml')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='Config overrides')
    parser.add_argument('--results', help='Default: {paths.output_dir}/results.csv')
    parser.add_argument('--out-dir', help='Default: {paths.output_dir}/summary')
    parser.add_argument('--metric', default='test_r2', help='Column to plot, e.g. test_r2 or test_r2_corr')
    return parser.parse_args()


RUN_KEYS = ['fc', 'test', 'mask', 'keep_frac', 'seed']


def load_results(path):
    """Read results.csv, keep the latest row per run, and fill in the shared runs that are not trained.

    At keep 0.0 and 1.0 the shared mask gives the same graphs as the personal mask, so run_sweep.py
    only trains the personal one; its rows are copied here as mask='shared'.
    """
    df = pd.read_csv(path)
    if 'mask' not in df:
        df['mask'] = 'personal'   # results written before shared masks existed
    df['mask'] = df['mask'].fillna('personal')
    # Keep the latest row per run in case of reruns with --overwrite
    df = df.drop_duplicates(subset=RUN_KEYS, keep='last')
    if (df['mask'] == 'shared').any():
        ends = df[(df['mask'] == 'personal') & df['keep_frac'].map(lambda k: is_redundant('shared', k))]
        df = pd.concat([df, ends.assign(mask='shared')], ignore_index=True)
        df = df.drop_duplicates(subset=RUN_KEYS, keep='first')   # a real shared row wins over a copied one
    return df


def paired_delta(df, metric):
    """Per seed: metric minus the personal keep-1.0 run with the same (test, fc, seed), i.e. on the same split."""
    ref = (df[(df['mask'] == 'personal') & (df['keep_frac'] >= 1.0)]
           .set_index(['test', 'fc', 'seed'])[metric].rename('ref'))
    out = df.join(ref, on=['test', 'fc', 'seed'])
    out['delta'] = out[metric] - out['ref']
    return out.dropna(subset=['delta'])


def aggregate(df, column):
    return (df.groupby(['test', 'fc', 'mask', 'keep_frac'])[column]
              .agg(['mean', 'std', 'count']).reset_index())


def warn_missing_seeds(agg):
    expected = agg['count'].max()
    short = agg[agg['count'] < expected]
    if len(short):
        print(f"WARNING: {len(short)} configs have fewer than {expected} seeds:")
        print(short[['test', 'fc', 'mask', 'keep_frac', 'count']].to_string(index=False))


LINESTYLES = {'personal': '-', 'shared': '--'}   # other masks: ':'


def fc_colors(df):
    return {fc: f'C{i}' for i, fc in enumerate(sorted(df['fc'].unique()))}


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_panels(agg, ylabel, fig_path, zero_line=False):
    """One panel per test; mean across seeds with ±1 SD error bars. Colour = FC, line style = mask."""
    tests = list(dict.fromkeys(agg['test']))
    ncols = 2
    nrows = (len(tests) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4 * nrows), squeeze=False)
    colors = fc_colors(agg)
    offsets = {'personal': -0.6, 'shared': 0.6}   # small x-shift so overlapping error bars stay readable
    for ax, test in zip(axes.flat, tests):
        for (fc, mask), sub in agg[agg['test'] == test].groupby(['fc', 'mask']):
            sub = sub.sort_values('keep_frac')
            x = sub['keep_frac'] * 100 + offsets.get(mask, 0.0)
            yerr = sub['std'].fillna(0.0)
            ax.errorbar(x, sub['mean'], yerr=yerr, marker='o', markersize=4, capsize=3, color=colors[fc],
                        linestyle=LINESTYLES.get(mask, ':'), label=f'{fc} {mask}')
        if zero_line:
            ax.axhline(0.0, color='grey', linestyle=':', linewidth=1)
        ax.set_title(test)
        ax.set_xlabel('Edges kept (%)')
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(tests):]:
        ax.set_visible(False)
    save_fig(fig, fig_path)


LOSS_KEYS = ['fc', 'test', 'mask', 'keep_frac', 'seed']


def collect_losses(output_dir):
    """Long table of every run's losses.csv: fc, test, mask, keep_frac, seed, epoch (1-based), train_loss, val_loss,
    lr. run_sweep layout {FC}/{TEST}/{mask}/keep{pp}/seed{s}/losses.csv; Optuna layout .../keep{pp}/losses.csv
    (seed NaN). Per-epoch losses are aggregates over subjects, so the table holds no participant data."""
    frames = []
    for pattern in (('*', '*', '*', 'keep*', 'seed*', 'losses.csv'), ('*', '*', '*', 'keep*', 'losses.csv')):
        for path in glob.glob(os.path.join(output_dir, *pattern)):
            parts = os.path.relpath(path, output_dir).split(os.sep)
            fc, test, mask, keep = parts[:4]
            seed = int(parts[4][len('seed'):]) if len(parts) == 6 else np.nan
            df = pd.read_csv(path)
            df['epoch'] = df['epoch'] + 1   # losses.csv is indexed from 0; best_epoch counts from 1
            frames.append(df.assign(fc=fc, test=test, mask=mask, keep_frac=int(keep[len('keep'):]) / 100, seed=seed))
    if not frames:
        return pd.DataFrame(columns=LOSS_KEYS + ['epoch', 'train_loss', 'val_loss', 'lr'])
    out = pd.concat(frames, ignore_index=True)
    return out[LOSS_KEYS + [c for c in out.columns if c not in LOSS_KEYS]].sort_values(LOSS_KEYS + ['epoch'])


def plot_loss_curves(losses, out_dir):
    """loss_curves_{FC}_{TEST}.png: one panel per (mask, keep level); val loss solid and train loss dashed per seed
    (colour = seed); dotted line = demographics-only val loss (median over seeds of the keep 0.0 runs' best val loss)."""
    for (fc, test), ft in losses.groupby(['fc', 'test']):
        panels = ft[['mask', 'keep_frac']].drop_duplicates().sort_values(['mask', 'keep_frac'], ascending=[True, False])
        demo = ft[ft['keep_frac'] == 0.0].groupby('seed', dropna=False)['val_loss'].min().median()
        ncols = min(3, len(panels))
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows), squeeze=False, sharey=True)
        seeds = sorted(ft['seed'].dropna().unique())
        for ax, (_, (mask, keep)) in zip(axes.flat, panels.iterrows()):
            sub = ft[(ft['mask'] == mask) & (ft['keep_frac'] == keep)]
            for seed, run in sub.groupby('seed', dropna=False):
                color = f'C{seeds.index(seed) % 10}' if seed in seeds else 'C0'
                label = f'seed {int(seed)}' if seed == seed else 'run'
                ax.plot(run['epoch'], run['val_loss'], color=color, label=label)
                ax.plot(run['epoch'], run['train_loss'], '--', color=color, alpha=0.5)
            if np.isfinite(demo):
                ax.axhline(demo, color='grey', linestyle=':', label='demographics only (keep 0)')
            ax.set_title(f'{mask}, keep {keep * 100:.0f}%', fontsize=10)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('MSE (scaled target)')
            ax.grid(alpha=0.3)
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f'{fc} | {test}: val loss (solid) and train loss (dashed) per epoch')
        save_fig(fig, os.path.join(out_dir, f'loss_curves_{fc}_{test}.png'))


COLLAPSE_COLUMNS = ['fc', 'test', 'mask', 'keep_frac', 'seed', 'val_r2', 'test_r2', 'best_epoch', 'epochs_run',
                    'attempts', 'escaped_plateau']   # attempts > 1: still collapsed after the retry
MIN_FC_GAIN = 0.01   # below this, FC adds too little over demographics to tell a collapse from seed noise (e.g. DSST)


def flag_collapsed(df):
    """Runs (keep > 0) whose val R² stayed near the demographics-only level: val_r2 < r2_demo + 0.5·(r2_top − r2_demo),
    per (fc, test), with r2_demo = median val R² of the keep 0.0 runs and r2_top = the highest per-(mask, keep)
    median val R². Skipped (with a note) when there are no keep 0.0 runs, or when FC adds less than MIN_FC_GAIN
    (r2_top − r2_demo). Uses val, not test, so this stays a training diagnostic."""
    flagged = []
    for (fc, test), g in df.groupby(['fc', 'test']):
        demo = g.loc[g['keep_frac'] <= 0, 'val_r2']
        if demo.empty:
            print(f"Collapse check skipped for {fc} {test}: no keep 0.0 (demographics-only) runs to compare with")
            continue
        r2_demo = demo.median()
        r2_top = g.groupby(['mask', 'keep_frac'])['val_r2'].median().max()
        if r2_top - r2_demo < MIN_FC_GAIN:
            print(f"Collapse check skipped for {fc} {test}: FC adds only {r2_top - r2_demo:.4f} val R² over "
                  f"demographics, too little to tell a collapse from seed noise")
            continue
        threshold = r2_demo + 0.5 * (r2_top - r2_demo)
        flagged.append(g[(g['keep_frac'] > 0) & (g['val_r2'] < threshold)])
    out = pd.concat(flagged) if flagged else df.iloc[:0]
    return out[[c for c in COLLAPSE_COLUMNS if c in out.columns]].sort_values(['fc', 'test', 'mask', 'keep_frac'])


STUDY_KEYS = ['fc', 'test', 'mask', 'keep_frac']


def plot_best_params(params_path, out_dir):
    """One figure per test: a panel per tuned hyperparameter, best value vs keep%. Colour = FC, line style = mask."""
    df = pd.read_csv(params_path).drop_duplicates(subset=STUDY_KEYS, keep='last')
    params = [c for c in df.columns if c not in STUDY_KEYS + ['best_trial', 'best_val_loss', 'test_r2']]
    colors = fc_colors(df)
    for test, tdf in df.groupby('test'):
        ncols = 4
        nrows = int(np.ceil(len(params) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        for ax, param in zip(axes.flat, params):
            numeric = pd.api.types.is_numeric_dtype(df[param])
            if not numeric:   # categorical (e.g. pooling, classifier dims '64-32'): shared category axis
                cats = sorted(df[param].astype(str).unique())
                ax.set_yticks(range(len(cats)), cats, fontsize=7)
            for (fc, mask), sub in tdf.groupby(['fc', 'mask']):
                sub = sub.sort_values('keep_frac')
                y = sub[param] if numeric else sub[param].astype(str).map(cats.index)
                ax.plot(sub['keep_frac'] * 100, y, marker='o', markersize=3, color=colors[fc],
                        linestyle=LINESTYLES.get(mask, ':'), label=f'{fc} {mask}')
            if numeric and df[param].min() > 0 and df[param].max() / df[param].min() > 20:
                ax.set_yscale('log')
            ax.set_title(param, fontsize=9)
            ax.set_xlabel('Edges kept (%)', fontsize=8)
        for ax in list(axes.flat)[len(params):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f'{test}: best hyperparameters per sparsity level')
        save_fig(fig, os.path.join(out_dir, f'best_params_vs_keep_{test}.png'))


def collect_importances(output_dir):
    """Long table of per-study fANOVA importances (param_importances.json + metrics.json in each study dir)."""
    rows = []
    for path in glob.glob(os.path.join(output_dir, '*', '*', '*', 'keep*', 'param_importances.json')):
        meta_path = os.path.join(os.path.dirname(path), 'metrics.json')
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        with open(path) as f:
            for param, imp in json.load(f).items():
                rows.append({**{k: meta[k] for k in STUDY_KEYS}, 'param': param, 'importance': imp})
    return pd.DataFrame(rows)


def plot_importances(imp, out_dir):
    """Heatmap per (FC, mask): hyperparameter x keep%, importance averaged over tests."""
    imp.to_csv(os.path.join(out_dir, 'param_importance_by_keep.csv'), index=False)
    for (fc, mask), sub in imp.groupby(['fc', 'mask']):
        table = sub.pivot_table(index='param', columns='keep_frac', values='importance', aggfunc='mean').fillna(0)
        table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=(1 + 0.7 * table.shape[1], 1 + 0.4 * table.shape[0]))
        im = ax.imshow(table.values, aspect='auto', cmap='viridis', vmin=0)
        ax.set_xticks(range(table.shape[1]), [f'{k * 100:.0f}' for k in table.columns])
        ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
        ax.set_xlabel('Edges kept (%)')
        ax.set_title(f'{fc} {mask}: fANOVA importance (mean over tests)', fontsize=10)
        fig.colorbar(im, ax=ax)
        save_fig(fig, os.path.join(out_dir, f'param_importance_by_keep_{fc}_{mask}.png'))


def optuna_summaries(results_path, out_dir):
    """Extra figures for Optuna runs, when their files sit next to results.csv."""
    output_dir = os.path.dirname(os.path.abspath(results_path))
    params_path = os.path.join(output_dir, 'best_params.csv')
    if os.path.exists(params_path):
        plot_best_params(params_path, out_dir)
    imp = collect_importances(output_dir)
    if not imp.empty:
        plot_importances(imp, out_dir)


def summarize(results_path, out_dir, metric='test_r2'):
    """Write all summary tables and figures for one results.csv into out_dir."""
    df = load_results(results_path)
    os.makedirs(out_dir, exist_ok=True)

    agg = aggregate(df, metric)
    agg.to_csv(os.path.join(out_dir, f'{metric}_by_keep.csv'), index=False)
    warn_missing_seeds(agg)
    spread = '(mean ± SD over seeds)' if agg['count'].max() > 1 else '(single seed)'
    print(agg.pivot_table(index=['test', 'fc', 'mask'], columns='keep_frac', values='mean').round(4).to_string())
    plot_panels(agg, f'{metric} {spread}', os.path.join(out_dir, f'{metric}_vs_keep.png'))

    optuna_summaries(results_path, out_dir)

    losses = collect_losses(os.path.dirname(os.path.abspath(results_path)))
    if not losses.empty:
        losses.to_csv(os.path.join(out_dir, 'loss_curves.csv'), index=False)
        plot_loss_curves(losses, out_dir)
    if 'val_r2' in df:
        collapsed = flag_collapsed(df)
        collapsed.to_csv(os.path.join(out_dir, 'collapsed_runs.csv'), index=False)
        if len(collapsed):
            print(f"\nWARNING: {len(collapsed)} run(s) stayed near the demographics-only R² (training collapse, "
                  f"not a sparsity effect):")
            print(collapsed.to_string(index=False))

    delta = paired_delta(df, metric)
    if delta.empty:
        print("No personal keep=1.0 runs found; skipping the paired delta analysis")
        return
    delta_agg = aggregate(delta, 'delta')
    delta_agg.to_csv(os.path.join(out_dir, f'{metric}_delta_vs_full.csv'), index=False)
    print("\nPaired delta vs 100% kept (mean over seeds):")
    print(delta_agg.pivot_table(index=['test', 'fc', 'mask'], columns='keep_frac', values='mean')
          .round(4).to_string())
    plot_panels(delta_agg, f'Δ {metric} vs 100% kept {spread}',
                os.path.join(out_dir, f'{metric}_delta_vs_full.png'), zero_line=True)


def auto_summarize(cfg):
    """Called at the end of run_sweep.py / run_optuna.py, then the aggregate-only export into the repo
    (common/export_results.py). Never raises: training results matter more than plots."""
    output_dir = cfg['paths']['output_dir']
    results_path = os.path.join(output_dir, 'results.csv')
    if not os.path.exists(results_path):
        print(f"No {results_path}; skipping summary")
        return
    print(f"\n=== Summarizing {results_path} ===")
    try:
        summarize(results_path, os.path.join(output_dir, 'summary'))
    except Exception:   # noqa: BLE001
        traceback.print_exc()
        print("Summary failed; rerun topk/summarize.py by hand")
        return
    auto_export(cfg)


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    output_dir = cfg['paths']['output_dir']
    default_paths = args.results is None and args.out_dir is None
    args.results = args.results or os.path.join(output_dir, 'results.csv')
    args.out_dir = args.out_dir or os.path.join(output_dir, 'summary')
    summarize(args.results, args.out_dir, args.metric)
    if default_paths:   # export only the config's own output folder
        auto_export(cfg)


if __name__ == '__main__':
    main()
