"""End-to-end smoke test of topk/run_sweep.py on a synthetic combined_data CSV."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from common.data import parse_region_map


def make_fake_csv(data_dir, test='GF', target_col='p20016_i2', n=300):
    rng = np.random.default_rng(0)
    cols = {}
    for fc in ('FC21', 'FC55'):
        _, _, brain_cols = parse_region_map(os.path.join(ROOT, 'region_names', f'{fc}_regions.txt'))
        for c in brain_cols:
            cols[c] = rng.normal(0, 0.3, n)
    df = pd.DataFrame(cols)
    df.insert(0, 'eid', np.arange(1000000, 1000000 + n))
    df['p31'] = rng.integers(0, 2, n)
    df['p21003_i2'] = rng.normal(64, 7, n)
    df['p54_i2'] = rng.choice([11025, 11026, 11027, 11028], n)
    df['p25741_i2'] = rng.gamma(2, 0.05, n)
    df[target_col] = 6 + 0.5 * (df['p21003_i2'] - 64) / 7 + rng.normal(0, 1, n)
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(os.path.join(data_dir, f'combined_data_{test}_no_outliers.csv'), index=False)


def run_sweep(tmp_path, *extra):
    cmd = [sys.executable, os.path.join(ROOT, 'topk', 'run_sweep.py'),
           '--config', os.path.join(ROOT, 'configs', 'topk.yaml'),
           '--tests', 'GF', '--keep', '0.0', '0.1', '1.0', '--seeds', '0', '1', '--max-epochs', '3',
           '--fc', 'FC21', 'FC55', '--masks', 'personal', 'shared',   # explicit: topk.yaml narrows both
           '--set', f'paths.data_dir={tmp_path / "data"}', f'paths.output_dir={tmp_path / "out"}',
           f'paths.export_dir={tmp_path / "export"}',   # never the repo's code_outputs/
           f'paths.region_dir={os.path.join(ROOT, "region_names")}', 'split.use_eid_file=false',
           'training.batch_size=64', *extra]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def test_sweep_end_to_end(tmp_path):
    make_fake_csv(tmp_path / 'data')
    proc = run_sweep(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    out = tmp_path / 'out'
    results = pd.read_csv(out / 'results.csv')
    # Per FC and seed: keep 0.0 personal, keep 0.1 personal + shared, keep 1.0 personal (shared skipped at 0 and 1)
    assert len(results) == 2 * 2 * 4
    assert set(results['fc']) == {'FC21', 'FC55'}
    assert set(results['mask']) == {'personal', 'shared'}
    assert set(results['seed']) == {0, 1}
    assert (results['split_seed'] == results['seed']).all()
    assert set(results.loc[results['mask'] == 'shared', 'keep_frac']) == {0.1}
    assert not (out / 'failures.csv').exists()
    assert (results[['n_train', 'n_val', 'n_test']].sum(axis=1) == 300).all()
    assert (results.loc[results['keep_frac'] == 0.0, 'k_edges'] == 0).all()

    run_dir = out / 'FC55' / 'GF' / 'personal' / 'keep010' / 'seed0'
    for f in ('metrics.json', 'config.yaml', 'losses.csv', 'test_predictions.csv', 'model.pt', 'edge_retention.npy'):
        assert (run_dir / f).exists(), f
    retention = np.load(run_dir / 'edge_retention.npy')
    assert retention.shape == (1485,)
    assert np.isclose(retention.sum(), 148)  # k = floor(0.1 * 1485) edges kept per subject
    assert np.load(out / 'FC55' / 'GF' / 'personal' / 'keep000' / 'seed0' / 'edge_retention.npy').sum() == 0
    assert not (out / 'FC55' / 'GF' / 'shared' / 'keep000').exists()
    assert not (out / 'FC55' / 'GF' / 'shared' / 'keep100').exists()

    shared_dir = out / 'FC55' / 'GF' / 'shared' / 'keep010' / 'seed0'
    shared = np.load(shared_dir / 'shared_edges.npy')
    assert shared.shape == (148,)
    retention = np.load(shared_dir / 'edge_retention.npy')
    assert set(np.unique(retention)) == {0.0, 1.0} and retention.sum() == 148
    assert np.array_equal(np.flatnonzero(retention), np.sort(shared))
    assert not (run_dir / 'shared_edges.npy').exists()

    # Each seed gets its own split, saved under splits/seed{s}/, and preprocessors per seed
    for seed in (0, 1):
        for split in ('train', 'val', 'test'):
            assert (out / 'splits' / f'seed{seed}' / f'GF_{split}_eids.txt').exists()
        assert (out / 'FC21' / 'GF' / f'preprocessors_seed{seed}.pkl').exists()
    test0 = np.loadtxt(out / 'splits' / 'seed0' / 'GF_test_eids.txt')
    test1 = np.loadtxt(out / 'splits' / 'seed1' / 'GF_test_eids.txt')
    assert len(test0) == len(test1) and not np.array_equal(np.sort(test0), np.sort(test1))

    # Rerun skips completed runs
    assert (out / 'summary' / 'test_r2_vs_keep.png').exists()
    proc = run_sweep(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'All runs complete' in proc.stdout
    assert len(pd.read_csv(out / 'results.csv')) == 16

    # The sweep summarized itself at the end; summarize.py also runs on its own
    proc = subprocess.run([sys.executable, os.path.join(ROOT, 'topk', 'summarize.py'),
                           '--results', str(out / 'results.csv'), '--out-dir', str(out / 'summary')],
                          capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for f in ('test_r2_by_keep.csv', 'test_r2_vs_keep.png', 'test_r2_delta_vs_full.csv', 'test_r2_delta_vs_full.png',
              'loss_curves.csv', 'loss_curves_FC21_GF.png', 'loss_curves_FC55_GF.png', 'collapsed_runs.csv'):
        assert (out / 'summary' / f).exists(), f
    losses = pd.read_csv(out / 'summary' / 'loss_curves.csv')
    assert len(losses.groupby(['fc', 'mask', 'keep_frac', 'seed'])) == 16 and losses['epoch'].min() == 1

    # Aggregate-only export (common/export_results.py) into {export_dir}/{basename(output_dir)}
    exported = tmp_path / 'export' / 'out'
    files = sorted(str(p.relative_to(exported)) for p in exported.rglob('*') if p.is_file())
    assert 'results.csv' in files and 'summary/test_r2_vs_keep.png' in files, files
    assert 'summary/loss_curves.csv' in files and 'summary/collapsed_runs.csv' in files, files
    assert all(f == 'results.csv' or f.startswith('summary/') for f in files), files


def test_sweep_collapse_retry(tmp_path):
    """training.collapse_retry through run_one: with a drop no run can reach, every keep > 0 run is retrained once
    (seed + 1000) and keep 0.0 never is; results.csv records the attempts."""
    make_fake_csv(tmp_path / 'data')
    proc = run_sweep(tmp_path, 'training.collapse_retry.max_retries=1', 'training.collapse_retry.ref_epochs=1',
                     'training.collapse_retry.min_drop=10', '--keep', '0.0', '1.0', '--seeds', '0', '--fc', 'FC21',
                     '--masks', 'personal')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count('retrying with seed 1000') == 1, proc.stdout
    results = pd.read_csv(tmp_path / 'out' / 'results.csv').set_index('keep_frac')
    assert results.loc[1.0, 'attempts'] == 2 and results.loc[0.0, 'attempts'] == 1
    assert not results['escaped_plateau'].any()
    assert results.loc[1.0, 'epochs_run'] == 3
