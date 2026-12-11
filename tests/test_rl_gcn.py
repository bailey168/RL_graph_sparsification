"""RL v6 (2026-12-10): GCN reward predictor / final GNN, GCN policy trunk, refinement rounds."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch_geometric.loader import DataLoader

from common.config import load_config
from common.export_results import check_table
from common.graphs import build_graphs, signed_gcn_norm
from common.models import build_model
from rl.env import PruningEnv
from rl.masking import MaskedLoader, SubjectTensors, masked_batch
from rl.policy import ActorCritic, GCNTrunk, Trunk
from rl.ppo import collect_rollout, ppo_update, run_greedy
from rl.setup import RLData
from rl.study import predict_masked
from test_rl_env import PPO_CFG, POLICY_CFG, SumPredictor, toy_problem
from test_topk_pipeline import ROOT, make_fake_csv
from topk.sparsify import topk_edge_indices

GCN_CFG = {'type': 'gcn', 'residual': True, 'embedding_dim': 8, 'hidden_channels': 16, 'gnn_num_layers': 3,
           'classifier_hidden_dims': [8], 'node_dropout': 0.1, 'edge_dropout': 0.3, 'classifier_dropout': 0.1,
           'pooling': 'attention', 'include_demo': True, 'demo_embed_dim': 4}


def _dense(edge_index, weight, n):
    return torch.sparse_coo_tensor(edge_index, weight, (n, n)).to_dense()


@pytest.mark.parametrize('self_loop_weight', [1.0, 0.5, 0.0])
def test_masked_batch_gcn_norm_matches_signed_gcn_norm(fc21, self_loop_weight):
    """Per-row kept counts differ (incl. an empty and a full row): each graph equals graphs.signed_gcn_norm."""
    edge_list, X = fc21
    E = len(edge_list)
    rng = np.random.default_rng(3)
    mask = torch.from_numpy(rng.random(X.shape) < np.linspace(0, 1, len(X))[:, None])
    mask[0] = False
    mask[-1] = True
    batch = masked_batch(torch.from_numpy(X), mask, torch.from_numpy(edge_list), 21, torch.zeros(len(X), 2),
                         graph_format='gcn_norm', self_loop_weight=self_loop_weight)
    got = _dense(batch.edge_index, batch.edge_weight, 21 * len(X))
    for i in range(len(X)):
        idx = np.flatnonzero(mask[i].numpy())
        ei, w = signed_gcn_norm(edge_list[idx, 0], edge_list[idx, 1], X[i, idx].astype(np.float64), 21,
                                self_loop_weight)
        ref = _dense(torch.from_numpy(ei), torch.from_numpy(w).float(), 21)
        sl = slice(21 * i, 21 * (i + 1))
        torch.testing.assert_close(got[sl, sl], ref, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(batch.edge_weight).all()
    assert batch.edge_index.shape[1] == 2 * int(mask.sum()) + (21 * len(X) if self_loop_weight > 0 else 0)


def test_masked_batch_gcn_norm_matches_build_graphs_batch(fc21):
    edge_list, X = fc21
    idx = topk_edge_indices(np.abs(X), 0.4)
    ref = next(iter(DataLoader(build_graphs(X, idx, np.zeros((len(X), 2), np.float32), np.zeros(len(X), np.float32),
                                            np.arange(len(X)), edge_list, 21), batch_size=len(X))))
    mask = torch.zeros(X.shape, dtype=torch.bool)
    mask[torch.arange(len(X))[:, None], torch.from_numpy(idx)] = True
    mb = masked_batch(torch.from_numpy(X), mask, torch.from_numpy(edge_list), 21, torch.zeros(len(X), 2),
                      graph_format='gcn_norm')
    n = 21 * len(X)
    torch.testing.assert_close(_dense(mb.edge_index, mb.edge_weight, n), _dense(ref.edge_index, ref.edge_weight, n),
                               atol=1e-7, rtol=1e-6)


def _subjects(X, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(X)
    return SubjectTensors(torch.from_numpy(X), torch.randn(n, 3, generator=g), torch.randn(n, generator=g),
                          torch.arange(n))


def test_masked_loader_random_rows(fc21):
    edge_list, X = fc21
    subjects = _subjects(X)
    fixed = torch.rand(X.shape, generator=torch.Generator().manual_seed(1)) < 0.5
    random_rows = torch.tensor([i % 2 == 0 for i in range(len(X))])
    loader = MaskedLoader(subjects, torch.from_numpy(edge_list), 21, batch_size=len(X), masks=fixed,
                          random_rows=random_rows, mask_generator=torch.Generator().manual_seed(2))

    def kept_per_row(batch):   # edge_attr format: kept edges in both directions
        return torch.bincount(batch.batch[batch.edge_index[0]], minlength=len(X)) // 2

    epochs = [kept_per_row(next(iter(loader))) for _ in range(3)]
    for e in epochs:   # fixed rows keep their mask
        assert torch.equal(e[~random_rows], fixed[~random_rows].sum(1))
    assert not all(torch.equal(epochs[0][random_rows], e[random_rows]) for e in epochs[1:])   # random rows redrawn
    with pytest.raises(ValueError, match='random_rows'):
        MaskedLoader(subjects, torch.from_numpy(edge_list), 21, 4, random_rows=random_rows)


def test_predict_masked_dense_gcn_matches_sparse(fc21):
    edge_list, X = fc21
    subjects = _subjects(X)
    data = RLData(sets={}, edge_list=torch.from_numpy(edge_list), node_names=[], num_nodes=21, preprocessors={},
                  halves={}, self_loop_weight=1.0)
    torch.manual_seed(0)
    model = build_model(GCN_CFG, 21, 3).eval()
    mask = torch.rand(X.shape, generator=torch.Generator().manual_seed(4)) < 0.6
    batch = masked_batch(subjects.edge_vals, mask, data.edge_list, 21, subjects.demo, graph_format='gcn_norm')
    with torch.no_grad():
        sparse = model(batch)
    torch.testing.assert_close(predict_masked(model, subjects, mask, data, batch_size=3), sparse, atol=1e-5, rtol=1e-5)


def _policy(trunk, edge_list, features=('z',)):
    torch.manual_seed(0)
    return ActorCritic({**POLICY_CFG, 'trunk': trunk, 'edge_features': list(features)}, 21, 3, edge_list, 20)


def test_gcn_trunk_policy(fc21):
    edge_list, X = fc21
    el = torch.from_numpy(edge_list)
    policy = _policy('gcn', el)
    assert isinstance(policy.actor, GCNTrunk) and policy.trunk_type == 'gcn'
    assert isinstance(_policy(None, el).actor, Trunk)   # missing trunk = GATv2 (v1-v5 agents)
    with pytest.raises(ValueError, match='edge_features must be \\[z\\]'):
        _policy('gcn', el, ('z', 'sign'))
    with pytest.raises(ValueError, match='trunk'):
        _policy('gin', el)
    z = torch.from_numpy(X)
    mask = torch.rand(X.shape, generator=torch.Generator().manual_seed(5)) < 0.7
    demo = torch.randn(len(X), 3)
    logits, stop = policy.policy_logits(z, mask, 2, demo)
    assert logits.shape == X.shape and stop.shape == (len(X),)
    assert (logits[~mask] < -1e8).all() and torch.isfinite(logits[mask]).all()
    # Edge order does not matter: permuting the edge list and the values together gives the same logits
    perm = torch.randperm(len(edge_list), generator=torch.Generator().manual_seed(6))
    permuted = ActorCritic({**POLICY_CFG, 'trunk': 'gcn', 'edge_features': ['z']}, 21, 3, el[perm], 20)
    permuted.load_state_dict(policy.state_dict())
    logits_p, stop_p = permuted.policy_logits(z[:, perm], mask[:, perm], 2, demo)
    torch.testing.assert_close(logits_p, logits[:, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stop_p, stop, atol=1e-5, rtol=1e-5)
    # gradients reach the trunk through PPO's evaluate_actions
    s, order, _, _ = policy.act(z, mask, 2, demo, 10)
    logp, entropy, value = policy.evaluate_actions(z, mask, torch.full((len(X),), 2), demo, s, order)
    (logp.sum() + entropy.sum() + value.sum()).backward()
    assert policy.actor.lins[0].weight.grad.abs().sum() > 0 and policy.critic.lins[0].weight.grad.abs().sum() > 0


@pytest.mark.slow
def test_gcn_agent_learns_planted_toy_problem():
    """The planted toy problem of tests/test_rl_env.py with the GCN trunk: keep the signal edges, drop the noise."""
    gamma = 0.8
    subjects, data, signal = toy_problem(n=256, num_nodes=7, n_signal=5)
    val, _, _ = toy_problem(n=256, num_nodes=7, seed=9, signal=signal)
    env = PruningEnv(SumPredictor(), data, n_steps=20)
    torch.manual_seed(0)
    policy = ActorCritic({**POLICY_CFG, 'trunk': 'gcn', 'edge_features': ['z']}, data.num_nodes, 2, data.edge_list,
                         n_steps=20)
    cfg = {**PPO_CFG, 'minibatch_size': 512, 'gamma': gamma}
    opt = torch.optim.Adam(policy.parameters(), lr=cfg['lr'])
    g = torch.Generator().manual_seed(0)
    for _ in range(60):
        roll = collect_rollout(policy, env, subjects, g, gamma=gamma)
        ppo_update(policy, opt, roll, subjects, cfg, generator=g)
    res = run_greedy(policy, env, val)
    full_mse, agent_mse = res['err0'].mean().item(), res['err'].mean().item()
    signal_kept = res['mask'][:, signal].float().mean().item()
    noise_kept = res['mask'][:, ~signal].float().mean().item()
    msg = f"full={full_mse:.3f} agent={agent_mse:.3f} signal={signal_kept:.2f} noise={noise_kept:.2f}"
    assert agent_mse < 0.5 * full_mse, msg
    assert signal_kept > noise_kept + 0.3, msg


# ---------------------------------------------------------------- end to end (synthetic CSV)

def run_v6(tmp_path, script, *extra):
    """extra: CLI flags (with their values) and KEY=VALUE config overrides, in any order."""
    flags, sets = [], []
    for item in extra:
        (sets if '=' in item and not item.startswith('-') else flags).append(item)
    cmd = [sys.executable, os.path.join(ROOT, 'rl', script), '--config', os.path.join(ROOT, 'configs', 'rl_v6.yaml'),
           '--fc', 'FC21', '--tests', 'GF', *flags,
           '--set', f'paths.data_dir={tmp_path / "data"}', f'paths.output_dir={tmp_path / "out"}',
           f'paths.export_dir={tmp_path / "export"}', f'paths.region_dir={os.path.join(ROOT, "region_names")}',
           f'paths.topk_results={tmp_path / "topk.csv"}', 'split.use_eid_file=false', 'training.batch_size=64',
           'training.early_stop_min_epochs=0', 'rl.ppo.subjects_per_iter=32', 'rl.ppo.minibatch_size=128',
           'rl.ppo.eval_every=1', 'rl.ppo.eval_batch_size=50', 'rl.ppo.stop_warmup_iters=1',
           'rl.policy.hidden_channels=8', 'rl.policy.mlp_hidden=8', 'rl.refine.training.max_epochs=2', *sets]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def test_rl_v6_refinement_end_to_end(tmp_path):
    make_fake_csv(tmp_path / 'data')
    pd.DataFrame({'fc': 'FC21', 'test': 'GF', 'mask': 'personal', 'keep_frac': [0.0, 0.5, 1.0], 'seed': 0,
                  'split_seed': 0, 'test_r2': [0.1, 0.12, 0.15]}).to_csv(tmp_path / 'topk.csv', index=False)
    base = tmp_path / 'out' / 'FC21' / 'GF'
    lam = 'rl.sparsity_lambda=0.5'   # a large λ on the toy data, so the agent prunes and refinement has masks

    proc = run_v6(tmp_path, 'predictor.py', '--max-epochs', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    with open(base / 'predictor' / 'config.yaml') as f:
        saved = yaml.safe_load(f)['model']
    assert saved['type'] == 'gcn' and saved['residual'] is True
    for script, extra in (('train_agent.py', ['--iterations', '3']), ('final_gnn.py', ['--max-epochs', '2'])):
        proc = run_v6(tmp_path, script, *extra, lam)
        assert proc.returncode == 0, proc.stdout + proc.stderr
    agent0 = json.loads((base / 'lam0.5' / 'agent' / 'metrics.json').read_text())
    assert agent0['policy_trunk'] == 'gcn' and agent0['greedy_stop'] == 'median' and agent0['edge_features'] == 'z'

    # Round 1: predictor fine-tune -> warm-started agent -> final GNN
    proc = run_v6(tmp_path, 'refine_predictor.py', '--round', '1', lam)
    if 'nothing to refine' in proc.stdout:
        pytest.skip("the toy round-0 agent kept every edge")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pred1 = json.loads((base / 'lam0.5_r1' / 'predictor' / 'metrics.json').read_text())
    assert pred1['refine_round'] == 1 and pred1['epochs_run'] <= 2
    assert pred1['n_train_agent_masks'] == pred1['n_train'] - pred1['n_train'] // 2
    for split in ('val', 'test'):
        for kind in ('agent', 'random', 'topk', 'full'):
            for when in ('before', 'after'):
                assert np.isfinite(pred1[f'{split}_{kind}_r2_{when}'])
    # 'before' = the shared predictor: its full-graph R² matches the round-0 predictor's own evaluation path
    with open(base / 'lam0.5_r1' / 'predictor' / 'config.yaml') as f:
        snap = yaml.safe_load(f)
    assert snap['model']['type'] == 'gcn' and snap['training']['lr'] == 0.001 and snap['run']['refine_round'] == 1

    r1 = [lam, 'rl.variant=r1', 'rl.predictor_variant=r1']
    proc = run_v6(tmp_path, 'train_agent.py', '--iterations', '2', *r1, 'rl.init_agent_variant=main')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'Warm start from' in proc.stdout and str(base / 'lam0.5' / 'agent' / 'best.pt') in proc.stdout
    agent1 = json.loads((base / 'lam0.5_r1' / 'agent' / 'metrics.json').read_text())
    assert agent1['init_agent_variant'] == 'main' and agent1['predictor_variant'] == 'r1'
    proc = run_v6(tmp_path, 'final_gnn.py', '--max-epochs', '2', *r1)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    final1 = json.loads((base / 'lam0.5_r1' / 'final' / 'metrics.json').read_text())
    assert final1['predictor_variant'] == 'r1'

    # Round 2 reads round 1; the summary gets the refinement table
    proc = run_v6(tmp_path, 'refine_predictor.py', '--round', '2', lam)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if 'nothing to refine' not in proc.stdout:
        with open(base / 'lam0.5_r2' / 'predictor' / 'config.yaml') as f:
            assert yaml.safe_load(f)['run']['previous_predictor'].endswith(os.path.join('lam0.5_r1', 'predictor'))
    proc = run_v6(tmp_path, 'refine_predictor.py', '--round', '1', lam)   # rerun: skipped, not redone
    assert proc.returncode == 0 and 'complete, skipping' in proc.stdout

    # Extra final-GNN seeds on the saved agent masks (2026-12-11), for round 0 and round 1
    import hashlib
    digest = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    masks_before = {d: digest(base / d / 'final' / 'stopped_masks_train.npy') for d in ('lam0.5', 'lam0.5_r1')}
    for extra in ([lam], r1):
        proc = run_v6(tmp_path, 'final_gnn.py', '--max-epochs', '2', '--extra-seeds', '1', '2', '--no-summary', *extra)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert 'extra seed 1' in proc.stdout and 'extra seed 2' in proc.stdout
    for d in ('lam0.5', 'lam0.5_r1'):
        final_dir = base / d / 'final'
        assert digest(final_dir / 'stopped_masks_train.npy') == masks_before[d]   # masks reused, agent not rerun
        for seed in (1, 2):
            for f in ('model.pt', 'losses.csv', 'best_trial.json', 'config.yaml'):
                assert (final_dir / f'seed{seed}' / f).exists(), (d, seed, f)
            with open(final_dir / f'seed{seed}' / 'config.yaml') as f:
                assert yaml.safe_load(f)['run']['training_seed'] == seed
        m = json.loads((final_dir / 'metrics.json').read_text())
        vals = [m[f'test_r2_seed{s}'] for s in (0, 1, 2)]
        assert m['n_final_seeds'] == 3 and m['test_r2_seed0'] == m['test_r2']
        assert m['test_r2_seeds_mean'] == pytest.approx(np.mean(vals))
        assert m['test_r2_seeds_sd'] == pytest.approx(np.std(vals, ddof=1))
        assert len(set(vals)) > 1   # different seeds, different models
    results = pd.read_csv(tmp_path / 'out' / 'results.csv')
    assert len(results) == len(results.drop_duplicates(['sparsity_lambda', 'variant']))   # rows replaced, not appended
    assert results.set_index(results['variant'].fillna('main'))['n_final_seeds'].to_dict() == {'main': 3, 'r1': 3}
    proc = run_v6(tmp_path, 'final_gnn.py', '--extra-seeds', '1', '2', '--no-summary', lam)   # rerun: nothing to do
    assert proc.returncode == 0 and 'complete with every extra seed' in proc.stdout, proc.stdout + proc.stderr
    proc = run_v6(tmp_path, 'final_gnn.py', '--extra-seeds', '0', '--no-summary', lam)   # = rl.seed: refused
    assert proc.returncode != 0 and 'must differ from rl.seed' in proc.stderr

    proc = subprocess.run([sys.executable, os.path.join(ROOT, 'rl', 'summarize.py'), '--config',
                           os.path.join(ROOT, 'configs', 'rl_v6.yaml'), '--set', f'paths.output_dir={tmp_path / "out"}',
                           f'paths.export_dir={tmp_path / "export"}', f'paths.region_dir={os.path.join(ROOT, "region_names")}',
                           f'paths.topk_results={tmp_path / "topk.csv"}'], capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    refine = pd.read_csv(tmp_path / 'out' / 'summary' / 'refine_FC21_GF.csv')
    assert refine['round'].tolist()[:2] == [0, 1] and set(refine['sparsity_lambda']) == {0.5}
    r1row = refine[refine['round'] == 1].iloc[0]
    assert r1row['predictor_val_agent_r2_after'] == pytest.approx(pred1['val_agent_r2_after'])
    assert r1row['final_test_r2'] == pytest.approx(final1['test_r2'])
    assert 0 <= r1row['val_mask_jaccard_vs_previous_round'] <= 1
    exported = tmp_path / 'export' / 'out' / 'summary' / 'refine_FC21_GF.csv'
    assert exported.exists()
    check_table(pd.read_csv(exported), 'refine')
    assert (tmp_path / 'out' / 'summary' / 'rl_vs_topk_FC21_GF.png').exists()
    # paired round-1 minus round-0 change over the 3 training seeds
    assert r1row['final_n_final_seeds'] == 3 and r1row['final_test_r2_delta_n_seeds'] == 3
    m0 = json.loads((base / 'lam0.5' / 'final' / 'metrics.json').read_text())
    m1 = json.loads((base / 'lam0.5_r1' / 'final' / 'metrics.json').read_text())
    deltas = [m1[f'test_r2_seed{s}'] - m0[f'test_r2_seed{s}'] for s in (0, 1, 2)]
    assert r1row['final_test_r2_delta_vs_previous_round_mean'] == pytest.approx(np.mean(deltas))
    assert r1row['final_test_r2_delta_vs_previous_round_sd'] == pytest.approx(np.std(deltas, ddof=1))
    rl_results = pd.read_csv(tmp_path / 'out' / 'summary' / 'rl_results.csv')
    assert {'test_r2_seeds_mean', 'test_r2_seeds_sd', 'n_final_seeds'} <= set(rl_results.columns)
    check_table(rl_results, 'rl_results')


def test_refine_skips_when_previous_agent_keeps_all(tmp_path):
    base = tmp_path / 'out' / 'FC21' / 'GF'
    for d in (base / 'predictor', base / 'lam0.06' / 'agent'):
        d.mkdir(parents=True)
    (base / 'predictor' / 'metrics.json').write_text('{}')
    (base / 'lam0.06' / 'agent' / 'metrics.json').write_text(json.dumps({'greedy_stop': 'median',
                                                                         'val_keep_frac_mean': 1.0}))
    proc = run_v6(tmp_path, 'refine_predictor.py', '--round', '1', 'rl.sparsity_lambda=0.06')
    assert proc.returncode == 0 and 'nothing to refine' in proc.stdout, proc.stdout + proc.stderr
    assert not (base / 'lam0.06_r1' / 'predictor' / 'metrics.json').exists()


def test_rl_v6_config():
    v6 = load_config(os.path.join(ROOT, 'configs', 'rl_v6.yaml'))
    ref = load_config(os.path.join(ROOT, 'configs', 'topk_gcn_v2.yaml'),
                      ['model.residual=true', 'training.collapse_retry.max_retries=0'])
    assert v6['model'] == ref['model'] and v6['training'] == ref['training']   # = topk_gcn_v3_res
    assert v6['rl']['greedy_stop'] == 'median' and v6['rl']['policy']['trunk'] == 'gcn'
    assert v6['rl']['policy']['edge_features'] == ['z'] and v6['rl']['ppo']['stop_warmup_iters'] == 30
    assert v6['paths']['topk_results']['fixed'].endswith('topk_gcn_v3_res/results.csv')
