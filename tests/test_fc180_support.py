"""FC180 support in the shared top-K code: Parquet / column-subset loading, node stats, GraphTensors.from_arrays and
the node-stat projection in the models (synthetic data only)."""
import copy
import os

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from common.config import load_config
from common.data import (extract_arrays, load_subject_table, make_split, needed_columns, parse_region_map,
                         prepare_splits, subject_table_path)
from common.graphs import build_graphs
from common.loader import GraphTensors, TensorLoader
from common.models import build_model
from topk.sparsify import shared_edge_indices, tile_mask, topk_edge_indices

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGION_DIR = os.path.join(ROOT, 'region_names')


def base_cfg(data_dir, node_stats=False):
    cfg = load_config(os.path.join(ROOT, 'configs', 'topk_gat.yaml'))
    cfg['paths'].update(data_dir=str(data_dir), region_dir=REGION_DIR)
    cfg['split']['use_eid_file'] = False
    cfg['model']['node_stats'] = node_stats
    return cfg


def fake_table(n=40, seed=0):
    """eid, demographics, GF target, FC21 + FC180 edges and FC180 node stats."""
    rng = np.random.default_rng(seed)
    blocks = {'eid': np.arange(2000000, 2000000 + n)}
    df = pd.DataFrame(blocks)
    df['p31'] = rng.integers(0, 2, n)
    df['p21003_i2'] = rng.normal(64, 7, n)
    df['p54_i2'] = rng.choice([11025, 11026], n)
    df['p25741_i2'] = rng.gamma(2, 0.05, n)
    df['p20016_i2'] = rng.normal(6, 1, n)
    df['FC180_global_mean'] = rng.normal(-0.05, 0.03, n)
    df['unused_col'] = rng.normal(size=n)
    _, _, fc21 = parse_region_map(os.path.join(REGION_DIR, 'FC21_regions.txt'))
    nodes, _, fc180 = parse_region_map(os.path.join(REGION_DIR, 'FC180_regions.txt'))
    stats = [f'FC180_seed_mean ({v})' for v in nodes] + [f'FC180_seed_sd ({v})' for v in nodes]
    extra = pd.DataFrame(rng.normal(size=(n, len(fc21) + len(fc180) + len(stats))).astype(np.float32),
                         columns=fc21 + fc180 + stats)
    return pd.concat([df, extra], axis=1)


@pytest.fixture(scope='module')
def table_dirs(tmp_path_factory):
    """The same table as CSV only and as CSV + Parquet."""
    df = fake_table()
    csv_dir, pq_dir = tmp_path_factory.mktemp('csv'), tmp_path_factory.mktemp('pq')
    df.to_csv(csv_dir / 'combined_data_GF_no_outliers.csv', index=False)
    df.to_csv(pq_dir / 'combined_data_GF_no_outliers.csv', index=False)
    df.to_parquet(pq_dir / 'combined_data_GF_no_outliers.parquet', index=False)
    return csv_dir, pq_dir


# ---------- loading ----------

def test_parquet_preferred_and_column_subset(table_dirs):
    csv_dir, pq_dir = table_dirs
    assert subject_table_path('GF', base_cfg(csv_dir)).endswith('.csv')
    assert subject_table_path('GF', base_cfg(pq_dir)).endswith('.parquet')

    full = load_subject_table('GF', base_cfg(csv_dir))
    assert 'unused_col' in full.columns
    for d in table_dirs:
        cfg = base_cfg(d, node_stats=True)
        sub = load_subject_table('GF', cfg, fc_types=['FC180'])
        assert list(sub.columns) == needed_columns('GF', ['FC180'], cfg)   # same order for CSV and Parquet
        assert 'unused_col' not in sub.columns and len(sub) == len(full)
        a, b = extract_arrays(sub, 'GF', 'FC180', cfg), extract_arrays(full, 'GF', 'FC180', cfg)
        for key in ('X_raw', 'y', 'eids', 'X_node'):
            np.testing.assert_array_equal(a[key], b[key])
        pd.testing.assert_frame_equal(a['X_demo'], b['X_demo'], check_dtype=False)


def test_subset_respects_max_subjects_and_missing_columns(table_dirs):
    csv_dir, pq_dir = table_dirs
    rows = [load_subject_table('GF', base_cfg(d), max_subjects=10, fc_types=['FC21']).index.tolist()
            for d in table_dirs]
    assert rows[0] == rows[1] == load_subject_table('GF', base_cfg(csv_dir), max_subjects=10).index.tolist()
    with pytest.raises(ValueError, match='Missing'):
        load_subject_table('GF', base_cfg(pq_dir), fc_types=['FC55'])


# ---------- node stats ----------

def test_node_stats_extracted_and_scaled_on_train(table_dirs):
    cfg = base_cfg(table_dirs[1], node_stats=True)
    df = load_subject_table('GF', cfg, fc_types=['FC180'])
    arrays = extract_arrays(df, 'GF', 'FC180', cfg)
    assert arrays['X_node'].shape == (len(df), 180, 2)
    np.testing.assert_array_equal(arrays['X_node'][:, 3, 1], df['FC180_seed_sd (V2)'].to_numpy(np.float32))
    split = make_split(arrays['eids'], cfg, seed=0)
    prepared, pre = prepare_splits(arrays, split, cfg)
    assert 'node' in pre
    tr = prepared['train']['node_feats']
    assert tr.shape == (len(split['train']), 180, 2) and tr.dtype == np.float32
    np.testing.assert_allclose(tr.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(tr.std(0), 1, atol=1e-4)
    assert prepared['val']['node_feats'].shape == (len(split['val']), 180, 2)


def test_node_stats_off_or_unsupported(table_dirs):
    cfg = base_cfg(table_dirs[1])
    df = load_subject_table('GF', cfg, fc_types=['FC180'])
    arrays = extract_arrays(df, 'GF', 'FC180', cfg)
    assert 'X_node' not in arrays
    prepared, pre = prepare_splits(arrays, make_split(arrays['eids'], cfg, seed=0), cfg)
    assert 'node' not in pre and 'node_feats' not in prepared['train']
    with pytest.raises(ValueError, match='node_stat_prefixes'):
        extract_arrays(df, 'GF', 'FC21', base_cfg(table_dirs[1], node_stats=True))


def test_rl_rejects_node_stats():
    from rl.setup import load_rl_data
    with pytest.raises(NotImplementedError):
        load_rl_data({'model': {'node_stats': True}}, 'GF', 'FC180', 'cpu')


# ---------- GraphTensors.from_arrays ----------

def _inputs(fc21, n, keep_frac, mask, seed=0, node_stats=False):
    edge_list, _ = fc21
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.5, size=(n, len(edge_list))).astype(np.float32)
    demo = rng.normal(size=(n, 5)).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)
    if mask == 'personal':
        top_idx = topk_edge_indices(np.abs(X), keep_frac)
    else:
        top_idx = tile_mask(shared_edge_indices(np.abs(X), keep_frac), n)
    node = rng.normal(size=(n, 21, 2)).astype(np.float32) if node_stats else None
    return X, top_idx, demo, y, np.arange(1000, 1000 + n), edge_list, node


TENSORS = ('edge_index', 'edge_values', 'demographics', 'y', 'eid', 'node_ids')


@pytest.mark.parametrize('graph_format,loop', [('gcn_norm', 1.0), ('gcn_norm', 0.0), ('gcn_norm', 0.5),
                                               ('edge_attr', 1.0)])
@pytest.mark.parametrize('keep_frac,mask', [(0.0, 'personal'), (0.5, 'personal'), (0.5, 'shared'), (1.0, 'personal')])
@pytest.mark.parametrize('node_stats', [False, True])
def test_from_arrays_bit_identical(fc21, graph_format, loop, keep_frac, mask, node_stats):
    X, top_idx, demo, y, eids, edge_list, node = _inputs(fc21, 23, keep_frac, mask, node_stats=node_stats)
    ref = GraphTensors(build_graphs(X, top_idx, demo, y, eids, edge_list, 21, loop, graph_format=graph_format,
                                    node_feats=node), 'cpu')
    ours = GraphTensors.from_arrays(X, top_idx, demo, y, eids, edge_list, 21, loop, graph_format, 'cpu',
                                    node_feats=node, chunk_size=5)
    assert ours.edge_feature == ref.edge_feature and ours.num_nodes == ref.num_nodes and len(ours) == len(ref)
    for f in TENSORS:
        a, b = getattr(ref, f), getattr(ours, f)
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), f
    if node_stats:
        assert torch.equal(ref.node_feats, ours.node_feats)
    else:
        assert ref.node_feats is None and ours.node_feats is None


def test_node_feats_batches_match_pyg(fc21):
    X, top_idx, demo, y, eids, edge_list, node = _inputs(fc21, 30, 0.5, 'personal', node_stats=True)
    graphs = build_graphs(X, top_idx, demo, y, eids, edge_list, 21, graph_format='edge_attr', node_feats=node)
    pyg = DataLoader(graphs, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(1))
    ours = TensorLoader(GraphTensors.from_arrays(X, top_idx, demo, y, eids, edge_list, 21, 1.0, 'edge_attr', 'cpu',
                                                 node_feats=node),
                        batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(1))
    for a, b in zip(pyg, ours, strict=True):
        for f in ('x', 'edge_index', 'edge_attr', 'batch', 'demographics', 'y', 'eid', 'node_feats'):
            assert torch.equal(a[f], getattr(b, f)), f


# ---------- models ----------

MODEL = {'embedding_dim': 8, 'hidden_channels': 8, 'gnn_num_layers': 2, 'classifier_hidden_dims': [4],
         'node_dropout': 0.1, 'edge_dropout': 0.1, 'classifier_dropout': 0.1, 'pooling': 'attention',
         'include_demo': True, 'demo_embed_dim': 4, 'heads': 2}


@pytest.mark.parametrize('kind,fmt', [('gcn', 'gcn_norm'), ('gatv2', 'edge_attr')])
def test_node_stat_projection(fc21, kind, fmt):
    cfg = {**MODEL, 'type': kind}
    torch.manual_seed(0)
    plain = build_model(cfg, 21, 5)
    torch.manual_seed(0)
    with_stats = build_model(cfg, 21, 5, node_stat_dim=2)
    assert not any('node_stat' in k for k in plain.state_dict())
    for k, v in plain.state_dict().items():   # created last: shared parameters initialised identically
        assert torch.equal(v, with_stats.state_dict()[k]), k
    assert with_stats.node_stat_proj.weight.shape == (8, 2)

    X, top_idx, demo, y, eids, edge_list, node = _inputs(fc21, 12, 0.5, 'personal', node_stats=True)
    batch = GraphTensors.from_arrays(X, top_idx, demo, y, eids, edge_list, 21, 1.0, fmt, 'cpu',
                                     node_feats=node).batch(torch.arange(12))
    with_stats.eval()
    out = with_stats(batch)
    assert out.shape == (12,) and torch.isfinite(out).all()
    shifted = copy.copy(batch)
    shifted.node_feats = batch.node_feats + 1.0
    assert not torch.allclose(out, with_stats(shifted))   # the stats reach the output
    if kind == 'gcn':
        with pytest.raises(NotImplementedError):
            with_stats.forward_dense(torch.zeros(1, 21, 21))
