"""rl/similarity.py metrics, the ridge baseline and topk/compare_runs.py (2026-12-09)."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import Ridge

from common.export_results import check_table
from rl.similarity import (keep_topk_by, level_row, overlap_excess, pairwise_jaccard, removal_rank_corr,
                           retention_corr)
from test_topk_pipeline import ROOT, make_fake_csv
from topk.compare_runs import compare, parse_runs
from topk.ridge_baseline import ridge_path


def _scores(n=200, E=60, seed=0):
    return torch.rand(n, E, generator=torch.Generator().manual_seed(seed))


def test_keep_topk_by_fixed_and_per_subject_k():
    s = _scores()
    m = keep_topk_by(s, 10)
    assert (m.sum(1) == 10).all()
    assert torch.equal(m, torch.zeros_like(m).scatter(1, s.topk(10, dim=1).indices, True))
    k = torch.randint(0, 61, (200,), generator=torch.Generator().manual_seed(1))
    assert torch.equal(keep_topk_by(s, k).sum(1), k)


def test_overlap_excess_identical_random_and_opposite():
    s = _scores()
    ref = keep_topk_by(s, 30)
    assert overlap_excess(ref, ref)[2] == pytest.approx(1.0)
    rand = keep_topk_by(_scores(seed=5), 30)
    overlap, keep, excess = overlap_excess(rand, ref)
    assert keep == pytest.approx(0.5) and abs(excess) < 0.05
    assert overlap_excess(keep_topk_by(-s, 30), ref)[0] == 0.0   # the complement: no overlap
    assert np.isnan(overlap_excess(torch.zeros_like(ref), ref)[2])   # k = 0: undefined


def test_pairwise_jaccard_and_retention():
    shared = keep_topk_by(_scores(1, 60).expand(200, 60), 20)   # one mask for everyone
    assert pairwise_jaccard(shared) == pytest.approx(1.0)
    personal = keep_topk_by(_scores(), 20)
    assert pairwise_jaccard(personal) < 0.3
    assert retention_corr(personal, personal) == pytest.approx(1.0)
    assert np.isnan(retention_corr(torch.ones_like(personal), personal))   # constant retention: undefined


def test_removal_rank_corr():
    s = _scores()
    steps = s.argsort(dim=1).argsort(dim=1) // 6          # weakest first: 10 tie groups of 6 edges
    rho, sd = removal_rank_corr(steps, s)
    assert rho > 0.98 and sd < 0.01
    assert removal_rank_corr(9 - steps, s)[0] < -0.98     # strongest first
    assert abs(removal_rank_corr(torch.randint(0, 10, s.shape, generator=torch.Generator().manual_seed(2)), s)[0]) \
        < 0.05


def test_level_row_columns_are_export_safe():
    s = _scores()
    raw = s - 0.5
    agent = keep_topk_by(s, 25)
    refs = {'top_fc': agent, 'top_z': keep_topk_by(_scores(seed=3), 25), 'shared': keep_topk_by(_scores(seed=4), 25)}
    row = level_row(agent, refs, raw, torch.Generator().manual_seed(0))
    assert row['excess_top_fc'] == pytest.approx(1.0)
    assert row['pairwise_jaccard_agent'] == pytest.approx(row['pairwise_jaccard_top_fc'])   # same sample
    assert row['pos_frac_agent'] == pytest.approx((raw[agent] > 0).float().mean().item())
    check_table(pd.DataFrame([{'run': 'lam0.06', **row}]), 'similarity')


def test_ridge_path_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 20))
    y = X[:, 0] - 2 * X[:, 3] + rng.normal(size=300)
    for alpha, (coef, b) in zip((0.1, 10.0, 1e4), ridge_path(X, y, [0.1, 10.0, 1e4])):
        ref = Ridge(alpha=alpha).fit(X, y)
        np.testing.assert_allclose(coef, ref.coef_, rtol=1e-6, atol=1e-8)
        assert b == pytest.approx(ref.intercept_)


def test_ridge_baseline_end_to_end_and_compare(tmp_path):
    make_fake_csv(tmp_path / 'data')
    out = tmp_path / 'ridge'
    cmd = [sys.executable, os.path.join(ROOT, 'topk', 'ridge_baseline.py'),
           '--config', os.path.join(ROOT, 'configs', 'topk_ridge.yaml'), '--fc', 'FC21', '--seeds', '0', '1',
           '--set', f'paths.data_dir={tmp_path / "data"}', f'paths.output_dir={out}',
           f'paths.export_dir={tmp_path / "export"}', f'paths.region_dir={os.path.join(ROOT, "region_names")}',
           'split.use_eid_file=false']
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = pd.read_csv(out / 'results.csv')
    assert len(results) == 2 * 6 and set(results['keep_frac']) == {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}
    assert (results['split_seed'] == results['seed']).all() and results['alpha'].gt(0).all()
    assert results['best_epoch'].isna().all()
    assert (results[['n_train', 'n_val', 'n_test']].sum(axis=1) == 300).all()
    # the fake target is age + noise: the demographics carry the signal at every keep level
    assert (results['test_r2'] > 0.05).all()
    assert (out / 'summary' / 'test_r2_by_keep.csv').exists()
    assert (tmp_path / 'export' / 'ridge' / 'results.csv').exists()
    rerun = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)   # recomputed, not appended
    assert rerun.returncode == 0 and len(pd.read_csv(out / 'results.csv')) == 12

    # compare_runs: two copies of the ridge run + a missing run (skipped)
    cmp_dir = tmp_path / 'topk_compare'
    proc = subprocess.run([sys.executable, os.path.join(ROOT, 'topk', 'compare_runs.py'), '--out-dir', str(cmp_dir),
                           '--export-dir', str(tmp_path / 'export'), '--runs', f'ridge={out}',
                           f'ridge-csv={out / "results.csv"}', f'missing={tmp_path / "nope"}'],
                          capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'Skipping missing' in proc.stdout
    table = pd.read_csv(cmp_dir / 'summary' / 'compare_test_r2_by_keep.csv')
    assert set(table['run']) == {'ridge', 'ridge-csv'} and (table['count'] == 2).all()
    a, b = (table[table['run'] == r].set_index('keep_frac')['mean'] for r in ('ridge', 'ridge-csv'))
    pd.testing.assert_series_equal(a, b, check_names=False)
    assert (cmp_dir / 'summary' / 'compare_FC21_GF.png').exists()
    assert (cmp_dir / 'summary' / 'compare_train_r2_by_keep.csv').exists()
    assert (tmp_path / 'export' / 'topk_compare' / 'summary' / 'compare_test_r2_by_keep.csv').exists()


def test_compare_helpers(tmp_path):
    assert parse_runs(['a=/x', 'b=/y/results.csv']) == [('a', '/x/results.csv'), ('b', '/y/results.csv')]
    with pytest.raises(ValueError):
        parse_runs(['nolabel'])
    assert compare([('a', str(tmp_path / 'none.csv'))]).empty
