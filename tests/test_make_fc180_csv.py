"""data_prep/make_fc180_csv.py on synthetic seed-based files (no real data)."""
import os

import numpy as np
import pandas as pd
import pytest

from common.data import parse_region_map
from data_prep import make_fc180_csv as mk

N = mk.N


def fake_matrix(seed):
    """Asymmetric 'beta' matrix with a strong diagonal, rows/cols in Glasser order."""
    rng = np.random.default_rng(seed)
    M = rng.normal(0, 0.3, size=(N, N)) + rng.normal(0, 0.2, size=(N, 1))   # per-seed offset -> asymmetric
    M[np.arange(N), np.arange(N)] = 3.0 + rng.normal(0, 0.05, N)        # clearly each row's max
    return M


def write_sbc(path, M, order=None, repeat=(), empty=None, nan_row=None, drop_label=None, col_perm=None):
    """Write M as a seed-based file: row labels first, rows in `order`, values in Glasser column order
    (or permuted by col_perm, to fake a file whose columns are not in Glasser order)."""
    order = list(range(N)) if order is None else list(order)
    if col_perm is not None:
        M = M[:, col_perm]
    lines = []
    for i in list(order) + list(repeat):
        label = mk.LABELS[i]
        if i == drop_label:
            continue
        if i == empty:
            lines.append(label)
            continue
        vals = np.full(N, np.nan) if i == nan_row else M[i]
        lines.append(label + ' ' + ' '.join(f'{v:.6f}' for v in vals))
    path.write_text('\n'.join(lines) + '\n')
    return path


def expected_vec(M, edge_value='rowz'):
    M = np.round(M, 6)                                   # files hold 6 decimals
    off = ~np.eye(N, dtype=bool)
    mu = np.array([M[i, off[i]].mean() for i in range(N)])
    sd = np.array([M[i, off[i]].std() for i in range(N)])
    A = (M - mu[:, None]) / sd[:, None] if edge_value == 'rowz' else M
    S = (A + A.T) / 2
    iu = np.triu_indices(N, 1)
    return np.concatenate([S[iu], mu, sd, [M[off].mean()]])


@pytest.mark.parametrize('edge_value', ['rowz', 'raw'])
def test_parse_clean_file_matches_hand_computation(tmp_path, edge_value):
    M = fake_matrix(0)
    st, vec, diag = mk.parse_sbc_file(write_sbc(tmp_path / '1.txt', M), edge_value)
    assert st == 'ok'
    assert vec.dtype == np.float32 and vec.shape == (len(mk.NEW_COLS),)
    np.testing.assert_allclose(vec, expected_vec(M, edge_value), rtol=1e-5, atol=1e-5)
    assert diag == 1.0


def test_shuffled_and_repeated_rows_match_clean_file(tmp_path):
    M = fake_matrix(1)
    _, clean, _ = mk.parse_sbc_file(write_sbc(tmp_path / 'a.txt', M))
    order = np.random.default_rng(2).permutation(N)
    st, messy, _ = mk.parse_sbc_file(write_sbc(tmp_path / 'b.txt', M, order=order, repeat=[5, 17, 5, 100]))
    assert st == 'ok_deduplicated'
    np.testing.assert_array_equal(clean, messy)


def test_rowz_edges_symmetric_part_of_row_zscored_matrix(tmp_path):
    M = fake_matrix(3)
    _, vec, _ = mk.parse_sbc_file(write_sbc(tmp_path / '1.txt', M))
    E = len(mk.EDGE_COLS)
    assert E == N * (N - 1) // 2 == 16110
    edges = vec[:E]
    assert abs(edges.mean()) < 0.05 and 0.5 < edges.std() < 1.5      # roughly z-scored
    assert np.isclose(vec[-1], np.round(M, 6)[~np.eye(N, dtype=bool)].mean(), atol=1e-6)


@pytest.mark.parametrize('kwargs, status', [
    ({'empty': 42}, 'empty_or_short_row'),
    ({'nan_row': 7}, 'nan'),
    ({'drop_label': 3}, 'wrong_labels'),
])
def test_bad_files_are_rejected(tmp_path, kwargs, status):
    st, vec, diag = mk.parse_sbc_file(write_sbc(tmp_path / '1.txt', fake_matrix(4), **kwargs))
    assert st == status and vec is None and diag is None


def test_missing_file_and_bad_edge_value(tmp_path):
    assert mk.parse_sbc_file(tmp_path / 'nope.txt')[0] == 'read_error'
    with pytest.raises(ValueError):
        mk.parse_sbc_file(tmp_path / 'nope.txt', 'zscore')


def test_edge_columns_parse_as_region_map(tmp_path):
    region_file = tmp_path / 'FC180_regions.txt'
    region_file.write_text('\n'.join(mk.EDGE_COLS) + '\n')
    node_names, edge_list, cols = parse_region_map(str(region_file))
    assert node_names == mk.NAMES
    assert edge_list.shape == (16110, 2)
    np.testing.assert_array_equal(edge_list[:, 0], mk.IU[0])
    np.testing.assert_array_equal(edge_list[:, 1], mk.IU[1])
    assert cols == mk.EDGE_COLS


@pytest.mark.parametrize('workers', [1, 2])
def test_main_end_to_end(tmp_path, workers):
    sbc, old_dir, out_root = tmp_path / 'sbc', tmp_path / 'old', tmp_path / 'out'
    sbc.mkdir(), old_dir.mkdir()
    eids = [1000004, 1000001, 1000003, 1000002, 1000005]      # old CSV order (not sorted)
    mats = {e: fake_matrix(e % 100) for e in eids}
    write_sbc(sbc / '1000004.txt', mats[1000004], order=np.random.default_rng(0).permutation(N), repeat=[9])
    write_sbc(sbc / '1000001.txt', mats[1000001])
    write_sbc(sbc / '1000003.txt', mats[1000003], empty=11)  # dropped
    write_sbc(sbc / '1000002.txt', mats[1000002])
    write_sbc(sbc / '9999999.txt', fake_matrix(9))           # no GF row
    # 1000005 has no file
    old = pd.DataFrame({'eid': eids, 'p31': [0, 1, 0, 1, 0], 'p21003_i2': [60.5, 70.25, 55.0, 64.0, 58.0],
                        'p20016_i2': [6, 7, 8, 9, 5], 'FC25 (IC1-IC2)': [0.1, -0.2, 0.3, 0.4, 0.5]})
    old.to_csv(old_dir / 'combined_data_GF_no_outliers.csv', index=False)

    argv = ['--test', 'GF', '--sbc-dir', str(sbc), '--old-dir', str(old_dir), '--out-root', str(out_root),
            '--workers', str(workers), '--chunk-rows', '2']
    out_path = mk.main(argv)
    assert out_path == mk.output_path(str(out_root), 'GF', 'rowz')

    df = pd.read_csv(out_path)
    assert df['eid'].tolist() == [1000004, 1000001, 1000002]          # old order, invalid/missing dropped
    assert list(df.columns) == list(old.columns) + mk.NEW_COLS
    pd.testing.assert_frame_equal(df[old.columns], old.iloc[[0, 1, 3]].reset_index(drop=True))
    for e in df['eid']:
        got = df.loc[df['eid'] == e, mk.NEW_COLS].to_numpy()[0]
        np.testing.assert_allclose(got, expected_vec(mats[e]), atol=2e-6)
    assert not (out_root / 'combined_data_FC180_rowz_no_outliers' / 'combined_data_GF_no_outliers.csv.tmp').exists()

    # Parquet copy: same rows and columns; old columns unchanged, FC180 columns = the CSV values as float32
    pq = pd.read_parquet(mk.output_path(str(out_root), 'GF', 'rowz', fmt='parquet'))
    assert list(pq.columns) == list(df.columns)
    pd.testing.assert_frame_equal(pq[old.columns], df[old.columns])
    assert (pq[mk.NEW_COLS].dtypes == np.float32).all()
    np.testing.assert_array_equal(pq[mk.NEW_COLS].to_numpy(), df[mk.NEW_COLS].to_numpy(dtype=np.float32))

    with pytest.raises(SystemExit):                                     # no silent overwrite
        mk.main(argv)
    limited = mk.main(argv + ['--limit', '1'])
    assert limited.endswith('combined_data_GF_no_outliers_limit1.csv')
    assert pd.read_csv(limited)['eid'].tolist() == [1000004]
    assert os.path.exists(limited[:-4] + '.parquet')


def test_low_qc_subjects_dropped(tmp_path):
    sbc, old_dir, out_root = tmp_path / 'sbc', tmp_path / 'old', tmp_path / 'out'
    sbc.mkdir(), old_dir.mkdir()
    write_sbc(sbc / '1000001.txt', fake_matrix(1))
    write_sbc(sbc / '1000002.txt', fake_matrix(2), col_perm=np.random.default_rng(0).permutation(N))  # QC ~ 0
    pd.DataFrame({'eid': [1000001, 1000002], 'p20016_i2': [5, 6]}).to_csv(
        old_dir / 'combined_data_GF_no_outliers.csv', index=False)
    argv = ['--sbc-dir', str(sbc), '--old-dir', str(old_dir), '--out-root', str(out_root), '--workers', '1',
            '--formats', 'csv']
    assert pd.read_csv(mk.main(argv))['eid'].tolist() == [1000001]
    assert not os.path.exists(mk.output_path(str(out_root), 'GF', 'rowz', fmt='parquet'))   # csv only
    kept = mk.main(argv + ['--overwrite', '--min-diag-frac', '0'])
    assert pd.read_csv(kept)['eid'].tolist() == [1000001, 1000002]


def test_committed_region_file_matches_edge_columns(tmp_path):
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'region_names',
                           'FC180_regions.txt')) as f:
        assert f.read().splitlines() == mk.EDGE_COLS
    path = mk.main(['--write-region-file', str(tmp_path / 'r.txt')])
    assert open(path).read().splitlines() == mk.EDGE_COLS
