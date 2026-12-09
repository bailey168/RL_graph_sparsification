"""GCN residual option and graph.edge_features (2026-12-09)."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

from common.config import load_config
from common.data import edge_feature_stack, fc_rms, graph_edge_features, prepare_splits
from common.graphs import build_graphs, dense_gcn_adj
from common.loader import GraphTensors, TensorLoader
from common.models import GCNNet, build_model
from test_graphs import keep_mask
from test_topk_pipeline import ROOT, make_fake_csv
from topk.sparsify import topk_edge_indices

MODEL_CFG = {'type': 'gcn', 'heads': 2, 'embedding_dim': 8, 'hidden_channels': 16, 'gnn_num_layers': 3,
             'classifier_hidden_dims': [8], 'node_dropout': 0.1, 'edge_dropout': 0.0, 'classifier_dropout': 0.1,
             'pooling': 'attention', 'include_demo': True, 'demo_embed_dim': 4}


def _batch(fc21, keep_frac=0.5, graph_format='gcn_norm', vals=None):
    edge_list, X = fc21
    demo = np.random.default_rng(1).normal(size=(len(X), 5)).astype(np.float32)
    top_idx = topk_edge_indices(np.abs(X), keep_frac)
    graphs = build_graphs(X if vals is None else vals, top_idx, demo, np.zeros(len(X), np.float32), np.arange(len(X)),
                          edge_list, 21, graph_format=graph_format)
    return graphs, next(iter(DataLoader(graphs, batch_size=len(graphs)))), demo, top_idx


# ---------------------------------------------------------------- GCN residual

def test_residual_off_is_the_original_gcn(fc21):
    _, batch, _, _ = _batch(fc21)
    torch.manual_seed(0)
    old = build_model({k: v for k, v in MODEL_CFG.items()}, 21, 5)        # no 'residual' key (old configs)
    torch.manual_seed(0)
    new = build_model({**MODEL_CFG, 'residual': False}, 21, 5)
    assert old.skips is None and new.skips is None
    assert old.state_dict().keys() == new.state_dict().keys()
    for k, v in old.state_dict().items():
        assert torch.equal(v, new.state_dict()[k]), k
    old.eval(), new.eval()
    with torch.no_grad():
        assert torch.equal(old(batch), new(batch))


def test_residual_on_changes_the_model_but_not_the_other_weights(fc21):
    _, batch, _, _ = _batch(fc21)
    torch.manual_seed(0)
    plain = build_model(MODEL_CFG, 21, 5)
    torch.manual_seed(0)
    res = build_model({**MODEL_CFG, 'residual': True}, 21, 5)
    # embedding 8 -> hidden 16: a Linear skip at layer 0, identities after
    assert isinstance(res.skips[0], torch.nn.Linear) and all(isinstance(s, torch.nn.Identity) for s in res.skips[1:])
    for k, v in plain.state_dict().items():   # skips are created last: the shared weights are initialised the same
        assert torch.equal(v, res.state_dict()[k]), k
    plain.eval(), res.eval()
    with torch.no_grad():
        assert not torch.allclose(plain(batch), res(batch))


@pytest.mark.parametrize('embedding_dim', [8, 16])
def test_residual_forward_dense_matches_forward(fc21, embedding_dim):
    edge_list, X = fc21
    _, batch, demo, top_idx = _batch(fc21, keep_frac=0.3)
    torch.manual_seed(0)
    model = build_model({**MODEL_CFG, 'embedding_dim': embedding_dim, 'residual': True}, 21, 5).eval()
    adj = dense_gcn_adj(torch.from_numpy(X), torch.from_numpy(edge_list).long(), 21, 1.0,
                        mask=torch.from_numpy(keep_mask(X, top_idx)))
    with torch.no_grad():
        torch.testing.assert_close(model.forward_dense(adj, torch.from_numpy(demo)), model(batch), atol=1e-5, rtol=1e-5)


def test_residual_gcn_trains(fc21):
    _, batch, _, _ = _batch(fc21)
    model = build_model({**MODEL_CFG, 'residual': True}, 21, 5).train()
    loss = model(batch).pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in model.skips[0].parameters())


# ---------------------------------------------------------------- edge features

def _scaler(X_raw):
    return StandardScaler().fit(X_raw)


def test_edge_feature_stack_recovers_raw_fc():
    rng = np.random.default_rng(0)
    X_raw = rng.normal(0.2, 0.4, size=(50, 30)).astype(np.float32)
    pre = _scaler(X_raw)
    z = pre.transform(X_raw).astype(np.float32)
    feats = edge_feature_stack(z, pre, ['z', 'sign', 'abs'])
    assert feats.shape == (50, 30, 3) and feats.dtype == np.float32
    np.testing.assert_array_equal(feats[..., 0], z)
    np.testing.assert_array_equal(feats[..., 1], np.sign(X_raw))
    np.testing.assert_allclose(feats[..., 2], np.abs(X_raw) / fc_rms(pre), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(feats[..., 1] * feats[..., 2] * fc_rms(pre), X_raw, rtol=1e-5, atol=1e-6)
    assert edge_feature_stack(z, pre, ['sign', 'abs']).shape == (50, 30, 2)


def test_graph_edge_features_validation():
    assert graph_edge_features({}) == ['z'] and graph_edge_features({'graph': {}}) == ['z']
    assert graph_edge_features({'graph': {'edge_features': ['sign', 'abs']}}) == ['sign', 'abs']
    for bad in (['z', 'z'], ['raw']):
        with pytest.raises(ValueError, match='edge_features'):
            graph_edge_features({'graph': {'edge_features': bad}})


def _prepare(edge_value, feats):
    rng = np.random.default_rng(0)
    n, E = 40, 12
    arrays = {'X_raw': rng.normal(0.1, 0.3, (n, E)).astype(np.float32),
              'X_demo': pd.DataFrame({'a': rng.normal(size=n), 'c': rng.integers(0, 2, n)}),
              'y': rng.normal(size=n), 'eids': np.arange(n)}
    cfg = {'demographics': {'numeric': ['a'], 'categorical': ['c']},
           'graph': {'edge_value': edge_value, 'edge_features': feats}}
    split = {'train': np.arange(30), 'val': np.arange(30, 35), 'test': np.arange(35, 40)}
    return prepare_splits(arrays, split, cfg)


def test_prepare_splits_edge_features():
    plain, _ = _prepare('standardized', None)
    three, pre = _prepare('standardized', ['z', 'sign', 'abs'])
    for name in plain:
        assert plain[name]['edge_vals'].shape == (len(plain[name]['y']), 12)
        assert three[name]['edge_vals'].shape == (len(plain[name]['y']), 12, 3)
        np.testing.assert_array_equal(three[name]['edge_vals'][..., 0], plain[name]['edge_vals'])
        np.testing.assert_array_equal(three[name]['rank_scores'], plain[name]['rank_scores'])   # top-K unchanged
    with pytest.raises(ValueError, match='standardized'):
        _prepare('raw', ['sign', 'abs'])


@pytest.mark.parametrize('keep_frac', [0.0, 0.5, 1.0])
def test_multi_feature_graphs_and_loader(fc21, keep_frac):
    edge_list, X = fc21
    pre = _scaler(X)
    vals = edge_feature_stack(pre.transform(X).astype(np.float32), pre, ['z', 'sign', 'abs'])
    graphs, batch, demo, top_idx = _batch(fc21, keep_frac, 'edge_attr', vals)
    k = top_idx.shape[1]
    assert graphs[0].edge_attr.shape == (2 * k, 3)
    np.testing.assert_array_equal(graphs[0].edge_attr[:k].numpy(), vals[0, top_idx[0]])
    # from_arrays (the sweep's default path) gives exactly the stacked Data list
    a = GraphTensors(graphs, 'cpu')
    b = GraphTensors.from_arrays(vals, top_idx, demo, np.zeros(len(X), np.float32), np.arange(len(X)), edge_list, 21,
                                 graph_format='edge_attr')
    assert a.edge_values.shape == b.edge_values.shape == (len(X), 2 * k, 3)
    assert torch.equal(a.edge_values, b.edge_values) and torch.equal(a.edge_index, b.edge_index)
    tb = next(iter(TensorLoader(b, batch_size=len(X))))
    assert torch.equal(tb.edge_attr, batch.edge_attr)
    model = build_model({**MODEL_CFG, 'type': 'gatv2'}, 21, 5, edge_dim=3).eval()
    with torch.no_grad():
        assert torch.equal(model(batch), model(tb))
        assert model(batch).shape == (len(X),)


def test_one_feature_unchanged(fc21):
    """A (N, E) array still gives the (2k, 1) edge_attr of before."""
    graphs, _, _, top_idx = _batch(fc21, 0.5, 'edge_attr')
    assert graphs[0].edge_attr.shape == (2 * top_idx.shape[1], 1)


def test_gcn_refuses_several_edge_features(fc21):
    edge_list, X = fc21
    with pytest.raises(ValueError, match='edge_attr'):
        build_graphs(np.stack([X, X], -1), topk_edge_indices(np.abs(X), 0.5), np.zeros((len(X), 2), np.float32),
                     np.zeros(len(X), np.float32), np.arange(len(X)), edge_list, 21, graph_format='gcn_norm')
    with pytest.raises(ValueError, match='one value per edge'):
        build_model(MODEL_CFG, 21, 5, edge_dim=3)


def test_rl_refuses_edge_features():
    from rl.setup import load_cli_config

    class Args:
        config = os.path.join(ROOT, 'configs', 'rl.yaml')
        set = ['graph.edge_features=[z,sign,abs]']
        fc = tests = None
    with pytest.raises(NotImplementedError, match='edge_features'):
        load_cli_config(Args)


def test_configs():
    v5 = load_config(os.path.join(ROOT, 'configs', 'rl_v5.yaml'))
    rl = load_config(os.path.join(ROOT, 'configs', 'rl.yaml'))
    assert v5['rl']['greedy_stop'] == 'median' and rl['rl']['greedy_stop'] == 'threshold'
    assert v5['paths']['output_dir'].endswith('rl_ppo_v5')
    assert {k: v for k, v in v5['rl'].items() if k != 'greedy_stop'} == {k: v for k, v in rl['rl'].items()
                                                                          if k != 'greedy_stop'}
    for name in ('topk.yaml', 'topk_gat.yaml', 'topk_gcn_v2.yaml'):
        cfg = load_config(os.path.join(ROOT, 'configs', name))
        assert cfg['model']['residual'] is False and graph_edge_features(cfg) == ['z']
    ridge = load_config(os.path.join(ROOT, 'configs', 'topk_ridge.yaml'))
    assert ridge['sweep'] == load_config(os.path.join(ROOT, 'configs', 'topk_gat.yaml'))['sweep']


def test_gat_edge_feature_sweep_end_to_end(tmp_path):
    make_fake_csv(tmp_path / 'data')
    cmd = [sys.executable, os.path.join(ROOT, 'topk', 'run_sweep.py'),
           '--config', os.path.join(ROOT, 'configs', 'topk_gat.yaml'),
           '--fc', 'FC21', '--tests', 'GF', '--keep', '0.0', '0.5', '--seeds', '0', '--max-epochs', '2',
           '--set', f'paths.data_dir={tmp_path / "data"}', f'paths.output_dir={tmp_path / "out"}',
           f'paths.export_dir={tmp_path / "export"}', f'paths.region_dir={os.path.join(ROOT, "region_names")}',
           'split.use_eid_file=false', 'training.batch_size=64', 'graph.edge_features=[sign,abs]',
           'training.early_stop_min_epochs=0']
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = pd.read_csv(tmp_path / 'out' / 'results.csv')
    assert len(results) == 2 and results['test_r2'].notna().all()
    state = torch.load(tmp_path / 'out' / 'FC21' / 'GF' / 'personal' / 'keep050' / 'seed0' / 'model.pt')
    assert state['conv_layers.0.lin_edge.weight'].shape[1] == 2   # GATv2Conv(edge_dim=2)
