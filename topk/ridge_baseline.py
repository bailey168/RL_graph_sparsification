"""Linear reference for the top-K sweep: ridge regression on the top-K-masked edges + demographics (2026-12-09).

Same subjects, per-seed splits, train-only preprocessing and personal top-|raw FC| masks as topk/run_sweep.py, so the
GNN curves can be read against what a linear model reaches at each keep level. Features per subject = the kept edges'
values (graph.edge_value: per-edge z-scores; dropped edges = 0) followed by the preprocessed demographics. The ridge
penalty α is picked from ALPHAS by val MSE (scaled target) after fitting on train, then test is scored once (train is
not refit with val, matching the GNN runs). The fits are exact closed-form ridge for every α from one eigendecomposition
of the centred train Gram matrix. CPU only; deterministic, so `seed` = the split seed.

Writes {paths.output_dir}/results.csv (the run_sweep columns, best_epoch / epochs_run empty, plus `alpha`), then
topk/summarize.py into {output_dir}/summary/ and the aggregate-only export (common/export_results.py).

Example:
    python topk/ridge_baseline.py --config configs/topk_ridge.yaml
    python topk/ridge_baseline.py --config configs/topk_ridge.yaml --keep 1.0 0.2 --seeds 0 --max-subjects 2000
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated", category=FutureWarning)

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config
from common.data import SPLITS, graph_edge_features, load_subject_table, make_split
from common.utils import calc_r2_corr
from topk.run_sweep import append_row, prepare_fc
from topk.sparsify import num_kept_edges, topk_edge_indices
from topk.summarize import auto_summarize

ALPHAS = np.logspace(-1, 7, 17)


def parse_args():
    parser = argparse.ArgumentParser(description="Ridge regression on top-K masked edges + demographics")
    parser.add_argument('--config', default='configs/topk_ridge.yaml')
    parser.add_argument('--fc', nargs='+', help='FC types (default: sweep.fc)')
    parser.add_argument('--tests', nargs='+', help='Cognitive tests (default: sweep.tests)')
    parser.add_argument('--keep', nargs='+', type=float, help='Keep fractions (default: sweep.keep_fracs)')
    parser.add_argument('--seeds', nargs='+', type=int, help='Split seeds (default: sweep.seeds)')
    parser.add_argument('--max-subjects', type=int, help='Subsample subjects (smoke tests)')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='Config overrides')
    parser.add_argument('--no-summary', action='store_true', help="Don't summarize / export at the end")
    return parser.parse_args()


def design_matrix(split, keep_frac):
    """(N, E + D) float64: kept edge values (0 for dropped edges), then the demographics."""
    vals = split['edge_vals']
    idx = topk_edge_indices(split['rank_scores'], keep_frac)
    X_edges = np.zeros(vals.shape, dtype=np.float64)
    rows = np.arange(len(vals))[:, None]
    X_edges[rows, idx] = vals[rows, idx]
    return np.hstack([X_edges, split['demo'].astype(np.float64)])


def ridge_path(X, y, alphas):
    """Closed-form ridge (intercept unpenalised) for every alpha. Returns [(coef, intercept)] in alpha order."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc = X - x_mean
    evals, evecs = np.linalg.eigh(Xc.T @ Xc)
    proj = evecs.T @ (Xc.T @ (y - y_mean))
    out = []
    for alpha in alphas:
        coef = evecs @ (proj / (evals + alpha))
        out.append((coef, y_mean - x_mean @ coef))
    return out


def original_scale_metrics(y_scaled, pred_scaled, y_pre):
    inv = lambda a: y_pre.inverse_transform(np.asarray(a, dtype=np.float64).reshape(-1, 1)).flatten()
    y, p = inv(y_scaled), inv(pred_scaled)
    return {'r2': float(r2_score(y, p)), 'r2_corr': calc_r2_corr(y, p), 'mae': float(mean_absolute_error(y, p)),
            'rmse': float(np.sqrt(mean_squared_error(y, p)))}


def fit_one(prepared, y_pre, keep_frac, alphas=ALPHAS):
    """Fit on train, pick α on val MSE (scaled target), score every split. Returns (metrics dict, alpha)."""
    X = {name: design_matrix(prepared[name], keep_frac) for name in SPLITS}
    y = {name: prepared[name]['y'].astype(np.float64) for name in SPLITS}
    path = ridge_path(X['train'], y['train'], alphas)
    val_mse = [np.mean((X['val'] @ coef + b - y['val']) ** 2) for coef, b in path]
    best = int(np.argmin(val_mse))
    coef, b = path[best]
    metrics = {}
    for name in SPLITS:
        for key, value in original_scale_metrics(y[name], X[name] @ coef + b, y_pre).items():
            metrics[f'{name}_{key}'] = value
    return metrics, float(alphas[best])


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    if graph_edge_features(cfg) != ['z']:
        raise ValueError("The ridge baseline uses one value per edge (graph.edge_features: [z])")
    fc_types = args.fc or cfg['sweep'].get('fc') or list(cfg['fc_types'])
    tests = args.tests or cfg['sweep'].get('tests') or list(cfg['tests'])
    keep_fracs = args.keep or cfg['sweep']['keep_fracs']
    seeds = args.seeds or cfg['sweep']['seeds']
    output_dir = cfg['paths']['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, 'results.csv')
    if os.path.exists(results_path):   # deterministic and fast: always recomputed in full
        os.remove(results_path)

    for test in tests:
        df = load_subject_table(test, cfg, args.max_subjects, fc_types=fc_types)
        eids = df.index.to_numpy()
        for seed in seeds:
            split_seed = seed if cfg['split'].get('per_seed', False) else cfg['split']['seed']
            split_idx = make_split(eids, cfg, seed=split_seed)
            for fc_type in fc_types:
                arrays, prepared, preprocessors = prepare_fc(df, test, fc_type, split_idx, split_seed, cfg,
                                                             output_dir)
                num_edges = len(arrays['edge_list'])
                for keep_frac in keep_fracs:
                    start = time.time()
                    metrics, alpha = fit_one(prepared, preprocessors['y'], keep_frac)
                    row = {'fc': fc_type, 'test': test, 'mask': 'personal', 'keep_frac': keep_frac,
                           'k_edges': num_kept_edges(num_edges, keep_frac), 'num_edges': num_edges, 'seed': seed,
                           'split_seed': split_seed, **{f'n_{name}': len(split_idx[name]) for name in SPLITS},
                           'best_epoch': np.nan, 'epochs_run': np.nan, **metrics,
                           'minutes': (time.time() - start) / 60, 'alpha': alpha}
                    append_row(results_path, row)
                    print(f"{fc_type} | {test} | keep={keep_frac:.2f} | seed={seed}: test R²={metrics['test_r2']:.4f} "
                          f"(val {metrics['val_r2']:.4f}, α={alpha:g})")
    if not args.no_summary:
        auto_summarize(cfg)


if __name__ == '__main__':
    main()
