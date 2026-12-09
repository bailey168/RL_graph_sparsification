"""Compare several top-K sweeps (GCN / GATv2 variants, ridge) on one plot and one table (2026-12-09).

Each run is LABEL=PATH, where PATH is a sweep's output dir (with results.csv) or a results.csv. Missing runs are
skipped with a note, so the comparison can be rerun while a batch is still going. Writes into {out_dir}/summary/:
  compare_{metric}_by_keep.csv   run × (test, fc, mask, keep_frac): mean, SD and count over seeds, for every metric
  compare_{FC}_{TEST}.png        one panel per metric (default test R² and train R²: underfitting shows in train R²),
                                 mean ± SD over seeds vs keep %, one line per run
then the aggregate-only export into the repo's code_outputs/{basename(out_dir)}/ (common/export_results.py).

Example:
    python topk/compare_runs.py --out-dir /scratch/.../RL_outputs/topk_compare \\
        --runs gat-v2=/scratch/.../RL_outputs/topk_gat_v2 gcn-v2=/scratch/.../RL_outputs/topk_gcn_v2 ...
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.export_results import auto_export
from topk.summarize import aggregate, load_results, save_fig

METRICS = ('test_r2', 'train_r2')


def parse_args():
    parser = argparse.ArgumentParser(description="Compare top-K sweeps (R² vs keep per run)")
    parser.add_argument('--runs', nargs='+', required=True, metavar='LABEL=PATH',
                        help='Output dir (containing results.csv) or a results.csv, per run')
    parser.add_argument('--out-dir', required=True, help='Comparison output dir (summary/ is written inside)')
    parser.add_argument('--metrics', nargs='+', default=list(METRICS))
    parser.add_argument('--export-dir', default='code_outputs',
                        help="Repo export root (relative to the repo root); '' = no export")
    return parser.parse_args()


def parse_runs(specs):
    runs = []
    for spec in specs:
        label, sep, path = spec.partition('=')
        if not sep or not label or not path:
            raise ValueError(f"--runs entries are LABEL=PATH, got {spec!r}")
        runs.append((label, path if path.endswith('.csv') else os.path.join(path, 'results.csv')))
    return runs


def compare(runs, metrics=METRICS):
    """Long table: run, test, fc, mask, keep_frac, metric, mean, std, count (runs without results.csv skipped)."""
    frames = []
    for label, path in runs:
        if not os.path.exists(path):
            print(f"Skipping {label}: no {path}")
            continue
        df = load_results(path)
        for metric in metrics:
            if metric not in df:
                continue
            frames.append(aggregate(df, metric).assign(run=label, metric=metric))
    if not frames:
        return pd.DataFrame(columns=['run', 'test', 'fc', 'mask', 'keep_frac', 'metric', 'mean', 'std', 'count'])
    out = pd.concat(frames, ignore_index=True)
    return out[['run', 'test', 'fc', 'mask', 'keep_frac', 'metric', 'mean', 'std', 'count']]


def plot_compare(table, out_dir):
    order = list(dict.fromkeys(table['run']))
    for (fc, test), ft in table.groupby(['fc', 'test']):
        metrics = list(dict.fromkeys(ft['metric']))
        fig, axes = plt.subplots(1, len(metrics), figsize=(6.5 * len(metrics), 4.5), squeeze=False)
        for ax, metric in zip(axes.flat, metrics):
            sub = ft[(ft['metric'] == metric) & (ft['mask'] == 'personal')]
            for i, run in enumerate(order):
                r = sub[sub['run'] == run].sort_values('keep_frac')
                if r.empty:
                    continue
                ax.errorbar(r['keep_frac'] * 100 + (i - len(order) / 2) * 0.4, r['mean'], yerr=r['std'].fillna(0),
                            marker='o', markersize=3, capsize=2, color=f'C{i % 10}',
                            linestyle='--' if run.startswith('ridge') else '-', label=run)
            ax.set_xlabel('Edges kept (%)')
            ax.set_ylabel(f'{metric} (mean ± SD over seeds)')
            ax.set_title(f'{fc} | {test}: {metric}')
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=7, ncol=2)
        save_fig(fig, os.path.join(out_dir, f'compare_{fc}_{test}.png'))


def main():
    args = parse_args()
    table = compare(parse_runs(args.runs), args.metrics)
    summary_dir = os.path.join(args.out_dir, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    if table.empty:
        print("No results found for any run")
        return
    for metric, sub in table.groupby('metric'):
        sub.drop(columns='metric').to_csv(os.path.join(summary_dir, f'compare_{metric}_by_keep.csv'), index=False)
    plot_compare(table, summary_dir)
    test = table[(table['metric'] == 'test_r2') & (table['mask'] == 'personal')]
    if len(test):
        print(test.pivot_table(index='run', columns='keep_frac', values='mean', sort=False).round(4).to_string())
    if args.export_dir:
        auto_export({'paths': {'output_dir': args.out_dir, 'export_dir': args.export_dir}})


if __name__ == '__main__':
    main()
