"""Batch 2026-12-12: the node action (rl.action: nodes), fixed keep with the GCN trunk and PPO seeds, per-seed epochs,
and the PPO-seed / fixed-keep-vs-top-K summary tables."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from common.config import load_config
from common.export_results import check_table
from rl.env import PruningEnv
from rl.masking import (action_schedule, alive_nodes, edge_mask_from_alive, node_incident_edges,
                        node_masks_for_counts, node_schedule, random_node_masks, removal_schedule,
                        stratified_node_masks)
from rl.policy import NEG, ActorCritic, removal_entropy
from rl.ppo import collect_rollout, ppo_update, run_greedy
from rl.summarize import epoch_flags, plot_groups, ppo_group
from test_rl_env import PPO_CFG, POLICY_CFG, SumPredictor, toy_problem
from test_topk_pipeline import ROOT, make_fake_csv


def is_node_mask(mask, edge_list, num_nodes):
    """Every row keeps exactly the edges between its live nodes (what node removals can produce)."""
    return torch.equal(mask, edge_mask_from_alive(alive_nodes(mask, edge_list, num_nodes), edge_list))


# ---------------------------------------------------------------- schedule and masks

def test_node_schedule():
    assert node_schedule(7) == [21, 15, 10, 6, 3, 1, 0]
    sched = node_schedule(55)
    assert sched[0] == 1485 and sched[-1] == 0 and len(sched) == 55
    assert [sched[t] - sched[t + 1] for t in range(54)] == list(range(54, 0, -1))   # step t removes N − t − 1 edges
    assert action_schedule('nodes', 21, 7, 6) == node_schedule(7)
    assert action_schedule('edges', 21, 7, 20) == removal_schedule(21, 20)
    with pytest.raises(ValueError, match='n_steps'):
        action_schedule('nodes', 21, 7, 20)
    with pytest.raises(ValueError, match='complete graph'):
        action_schedule('nodes', 20, 7, 6)
    with pytest.raises(ValueError, match='rl.action'):
        action_schedule('vertices', 21, 7, 6)


def test_node_masks():
    edge_list = torch.combinations(torch.arange(7), 2)
    g = torch.Generator().manual_seed(0)
    removed = torch.tensor([0, 1, 3, 5, 6])
    masks = node_masks_for_counts(removed, edge_list, 7, g)
    assert masks.sum(1).tolist() == [node_schedule(7)[t] for t in removed.tolist()]
    assert is_node_mask(masks, edge_list, 7)
    rnd = random_node_masks(500, edge_list, 7, g)
    assert is_node_mask(rnd, edge_list, 7) and set(rnd.sum(1).tolist()) == set(node_schedule(7))
    strat = stratified_node_masks(70, edge_list, 7, g)
    counts = pd.Series(strat.sum(1).tolist()).value_counts()
    assert sorted(counts.index) == sorted(node_schedule(7)) and (counts == 10).all()   # every level exactly 10 times
    mask = torch.ones(2, 21, dtype=torch.bool)
    drop = node_incident_edges(mask, torch.tensor([0, 3]), edge_list)
    assert drop.sum(1).tolist() == [6, 6]
    assert ((edge_list[:, 0] == 3) | (edge_list[:, 1] == 3))[drop[1]].all()


# ---------------------------------------------------------------- policy

@pytest.mark.parametrize('trunk', ['gcn', 'gatv2'])
def test_node_policy_logits_sampling_and_log_prob(trunk):
    subjects, data, _ = toy_problem(n=16, num_nodes=7)
    torch.manual_seed(0)
    cfg = {**POLICY_CFG, 'trunk': trunk, 'edge_features': ['z']}
    policy = ActorCritic(cfg, 7, 2, data.edge_list, n_steps=6, action='nodes')
    assert not hasattr(policy, 'edge_head') and hasattr(policy, 'node_head')
    mask = torch.ones(16, 21, dtype=torch.bool)
    dead = torch.tensor([2, 5])
    for v in dead.tolist():
        mask &= ~node_incident_edges(mask, torch.full((16,), v), data.edge_list)
    logits, stop_logit = policy.policy_logits(subjects.edge_vals, mask, 2, subjects.demo)
    assert logits.shape == (16, 7) and (logits[:, dead] == NEG).all() and (logits[:, [0, 1, 3, 4, 6]] > NEG).all()
    g = torch.Generator().manual_seed(0)
    stop, order, logp, _ = policy.act(subjects.edge_vals, mask, 2, subjects.demo, m=4, generator=g)
    assert order.shape == (16, 1) and not torch.isin(order, dead).any()
    expected = torch.where(stop, F.logsigmoid(stop_logit),
                           F.logsigmoid(-stop_logit) + logits.log_softmax(1).gather(1, order).squeeze(1))
    assert torch.allclose(logp, expected, atol=1e-5)
    logp2, entropy, _ = policy.evaluate_actions(subjects.edge_vals, mask, torch.full((16,), 2), subjects.demo, stop,
                                                order)
    assert torch.allclose(logp2, logp, atol=1e-5)
    alive = alive_nodes(mask, data.edge_list, 7)
    p = torch.sigmoid(stop_logit)
    h_stop = -(p * p.log() + (1 - p) * (1 - p).log())
    assert torch.allclose(entropy, h_stop + removal_entropy(logits, alive), atol=1e-5)
    assert (removal_entropy(logits, alive) <= 1 + 1e-6).all()
    drop = policy.removal_edges(mask, order)
    assert torch.equal(drop, node_incident_edges(mask, order[:, 0], data.edge_list))
    assert (drop.sum(1) == 4).all()   # 5 live nodes: each has 4 kept edges


def test_edge_removal_edges_unchanged():
    _, data, _ = toy_problem(n=4, num_nodes=7)
    policy = ActorCritic(POLICY_CFG, 7, 2, data.edge_list, n_steps=20)
    mask = torch.ones(4, 21, dtype=torch.bool)
    order = torch.tensor([[0, 3], [5, 1], [20, 7], [2, 9]])
    expected = torch.zeros(4, 21, dtype=torch.bool).scatter_(1, order, True)
    assert torch.equal(policy.removal_edges(mask, order), expected)
    assert policy.draws(5) == 5 and ActorCritic(POLICY_CFG, 7, 2, data.edge_list, 6, action='nodes').draws(5) == 1


def test_node_policy_refuses_fixed_keep():
    _, data, _ = toy_problem(n=4, num_nodes=7)
    with pytest.raises(ValueError, match='edge action'):
        ActorCritic(POLICY_CFG, 7, 2, data.edge_list, n_steps=6, fixed_stop_step=2, action='nodes')


# ---------------------------------------------------------------- env, rollouts, learning

def test_node_rollout_greedy_and_update():
    subjects, data, _ = toy_problem(n=64, num_nodes=7)
    env = PruningEnv(SumPredictor(), data, n_steps=6, sparsity_lambda=0.1, action='nodes')
    assert env.schedule == node_schedule(7)
    torch.manual_seed(0)
    policy = ActorCritic({**POLICY_CFG, 'trunk': 'gcn', 'edge_features': ['z']}, 7, 2, data.edge_list, n_steps=6,
                         action='nodes')
    g = torch.Generator().manual_seed(0)
    roll = collect_rollout(policy, env, subjects, g, gamma=0.9)
    assert roll.order.shape[1] == 1 and torch.isfinite(roll.adv).all()
    assert torch.equal(env.mask.sum(1), torch.tensor([node_schedule(7)[s] for s in env.stop_step.tolist()]))
    assert is_node_mask(env.mask, data.edge_list, 7) and is_node_mask(roll.mask, data.edge_list, 7)
    stats = ppo_update(policy, torch.optim.Adam(policy.parameters(), lr=1e-3), roll, subjects, PPO_CFG, generator=g)
    assert all(math.isfinite(v) for v in stats.values())
    for rule in ('threshold', 'median'):
        res = run_greedy(policy, env, subjects, batch_size=40, stop_rule=rule)
        assert is_node_mask(res['mask'], data.edge_list, 7)
        assert torch.equal(res['mask'].sum(1), torch.tensor([node_schedule(7)[s] for s in res['stop_step'].tolist()]))
        # each removal step takes away all the edges of one node: N − t − 1 edges at step t
        steps = res['removal_step'][res['removal_step'] >= 0].long()
        counts = torch.bincount(steps, minlength=6)
        n_reached = torch.tensor([(res['stop_step'] > t).sum().item() for t in range(6)])
        assert torch.equal(counts, n_reached * torch.tensor([6, 5, 4, 3, 2, 1]))


def test_node_agent_learns_planted_toy_problem():
    """y = the sum of the edges among nodes 0-2; the summing predictor also adds every other kept edge, so the best
    policy isolates the other 4 nodes (keeping 3 of 21 edges) and stops there. With a STOP warmup (30 of 80
    iterations, as rl.ppo.stop_warmup_iters): without it STOP collapses to 'never' while the remover is still random
    (removing anything helps then) and the agent isolates every node."""
    gamma = 0.8
    edge_list = torch.combinations(torch.arange(7), 2)
    signal = (edge_list < 3).all(1)
    subjects, data, _ = toy_problem(n=256, num_nodes=7, signal=signal)
    val, _, _ = toy_problem(n=256, num_nodes=7, seed=9, signal=signal)
    env = PruningEnv(SumPredictor(), data, n_steps=6, action='nodes')
    torch.manual_seed(0)
    policy = ActorCritic({**POLICY_CFG, 'trunk': 'gcn', 'edge_features': ['z'], 'init_stop_prob': 0.1}, 7, 2,
                         data.edge_list, n_steps=6, action='nodes')
    cfg = {**PPO_CFG, 'minibatch_size': 512, 'gamma': gamma}
    opt = torch.optim.Adam(policy.parameters(), lr=cfg['lr'])
    g = torch.Generator().manual_seed(0)
    for it in range(80):
        policy.freeze_stop = it < 30
        roll = collect_rollout(policy, env, subjects, g, gamma=gamma)
        ppo_update(policy, opt, roll, subjects, cfg, generator=g)
    policy.freeze_stop = False
    res = run_greedy(policy, env, val, stop_rule='median')
    full_mse, agent_mse = res['err0'].mean().item(), res['err'].mean().item()
    signal_kept = res['mask'][:, signal].float().mean().item()
    noise_kept = res['mask'][:, ~signal].float().mean().item()
    msg = f"full={full_mse:.3f} agent={agent_mse:.3f} signal={signal_kept:.2f} noise={noise_kept:.2f}"
    assert agent_mse < 0.5 * full_mse, msg
    assert signal_kept > noise_kept + 0.3, msg


# ---------------------------------------------------------------- summary helpers

def test_ppo_group_and_plot_groups():
    assert [ppo_group(v) for v in (None, '', 's1', 's2', 'keep20', 'keep20-s1', 'r1', 'bs1024')] == \
        [None, None, None, None, 'keep20', 'keep20', 'r1', 'bs1024']
    runs = pd.DataFrame([
        {'sparsity_lambda': 0.04, 'variant': None, 'test_keep_frac_mean': 0.9, 'test_keep_frac_sd': 0.1,
         'test_r2': 0.10, 'test_r2_seeds_mean': 0.11, 'test_r2_seeds_sd': 0.01, 'n_final_seeds': 3,
         'predictor_test_r2': 0.08, 'fixed_keep': np.nan},
        {'sparsity_lambda': 0.04, 'variant': 's1', 'test_keep_frac_mean': 0.8, 'test_keep_frac_sd': 0.1,
         'test_r2': 0.12, 'test_r2_seeds_mean': 0.13, 'test_r2_seeds_sd': 0.01, 'n_final_seeds': 3,
         'predictor_test_r2': 0.09, 'fixed_keep': np.nan},
        {'sparsity_lambda': 0.06, 'variant': None, 'test_keep_frac_mean': 0.7, 'test_keep_frac_sd': 0.2,
         'test_r2': 0.09, 'test_r2_seeds_mean': np.nan, 'test_r2_seeds_sd': np.nan, 'n_final_seeds': np.nan,
         'predictor_test_r2': 0.07, 'fixed_keep': np.nan}])
    groups = plot_groups(runs).set_index('sparsity_lambda')
    assert groups.loc[0.04, 'n_ppo_seeds'] == 2
    assert groups.loc[0.04, 'plot_test_r2'] == pytest.approx(0.12)
    assert groups.loc[0.04, 'plot_test_r2_sd'] == pytest.approx(np.std([0.11, 0.13], ddof=1))
    assert groups.loc[0.04, 'test_keep_frac_mean'] == pytest.approx(0.85)
    assert groups.loc[0.06, 'plot_test_r2'] == pytest.approx(0.09) and groups.loc[0.06, 'n_ppo_seeds'] == 1


def test_epoch_flags():
    row = {'epochs_run': 300, 'epochs_run_seed0': 300, 'epochs_run_seed1': 231, 'epochs_run_seed2': 300}
    assert epoch_flags(row, 300) == {'hit_max_epochs': True, 'n_seeds_hit_max_epochs': 2}
    flags = epoch_flags({'epochs_run': 120}, 300)
    assert flags['hit_max_epochs'] is False and np.isnan(flags['n_seeds_hit_max_epochs'])


def test_rl_v6_nodes_config():
    cfg = load_config(os.path.join(ROOT, 'configs', 'rl_v6_nodes.yaml'))
    v6 = load_config(os.path.join(ROOT, 'configs', 'rl_v6.yaml'))
    assert cfg['rl']['action'] == 'nodes' and cfg['rl']['n_steps'] == cfg['fc_types']['FC55']['num_nodes'] - 1
    assert cfg['rl']['policy']['init_stop_prob'] == 0.025 and cfg['rl']['policy']['trunk'] == 'gcn'
    assert cfg['paths']['output_dir'].endswith('rl_ppo_v6_nodes')
    assert cfg['model'] == v6['model'] and cfg['training'] == v6['training']
    assert (v6['rl'].get('action') or 'edges') == 'edges'


# ---------------------------------------------------------------- end to end (synthetic CSV)

def run_rl(tmp_path, config, script, *extra, out='out'):
    """extra: CLI flags (with their values) and KEY=VALUE config overrides, in any order. FC21: 21 nodes, so the node
    action has n_steps = 20."""
    flags, sets = [], []
    for item in extra:
        (sets if '=' in item and not item.startswith('-') else flags).append(item)
    if script != 'summarize.py':   # summarize takes --config / --set only
        flags = ['--fc', 'FC21', '--tests', 'GF', *flags]
    cmd = [sys.executable, os.path.join(ROOT, 'rl', script), '--config', os.path.join(ROOT, 'configs', config), *flags,
           '--set', f'paths.data_dir={tmp_path / "data"}', f'paths.output_dir={tmp_path / out}',
           f'paths.export_dir={tmp_path / "export"}', f'paths.region_dir={os.path.join(ROOT, "region_names")}',
           f'paths.topk_results={tmp_path / "topk.csv"}', 'split.use_eid_file=false', 'training.batch_size=64',
           'training.early_stop_min_epochs=0', 'rl.ppo.subjects_per_iter=32', 'rl.ppo.minibatch_size=128',
           'rl.ppo.eval_every=1', 'rl.ppo.eval_batch_size=50', 'rl.ppo.stop_warmup_iters=1', 'rl.n_steps=20',
           'rl.policy.hidden_channels=8', 'rl.policy.mlp_hidden=8', *sets]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def write_topk(tmp_path):
    rows = [{'fc': 'FC21', 'test': 'GF', 'mask': 'personal', 'keep_frac': k, 'seed': s, 'split_seed': s,
             'val_r2': 0.1 + 0.01 * s + 0.02 * k, 'test_r2': 0.1 + 0.01 * s + 0.03 * k}
            for k in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) for s in range(3)]
    pd.DataFrame(rows).to_csv(tmp_path / 'topk.csv', index=False)


def test_node_action_end_to_end(tmp_path):
    make_fake_csv(tmp_path / 'data')
    write_topk(tmp_path)
    base = tmp_path / 'out' / 'FC21' / 'GF'
    cfg = 'rl_v6_nodes.yaml'
    proc = run_rl(tmp_path, cfg, 'predictor.py', '--max-epochs', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pred = json.loads((base / 'predictor' / 'metrics.json').read_text())
    assert pred['action'] == 'nodes'
    by_level = pd.read_csv(base / 'predictor' / 'r2_by_level.csv')
    assert set(by_level['mask']) == {'random_node', 'topk'}
    assert sorted(by_level['k_edges'].unique().tolist()) == sorted(node_schedule(21))
    for lam in ('0.2', '0.5'):
        for script, extra in (('train_agent.py', ['--iterations', '3']), ('final_gnn.py', ['--max-epochs', '2',
                                                                                           '--no-summary'])):
            proc = run_rl(tmp_path, cfg, script, *extra, f'rl.sparsity_lambda={lam}')
            assert proc.returncode == 0, proc.stdout + proc.stderr
        agent = json.loads((base / f'lam{lam}' / 'agent' / 'metrics.json').read_text())
        assert agent['action'] == 'nodes' and agent['policy_trunk'] == 'gcn'
        final = json.loads((base / f'lam{lam}' / 'final' / 'metrics.json').read_text())
        assert final['action'] == 'nodes'
        masks = torch.from_numpy(np.load(base / f'lam{lam}' / 'final' / 'stopped_masks_test.npy'))
        from common.data import parse_region_map
        _, edge_list, _ = parse_region_map(os.path.join(ROOT, 'region_names', 'FC21_regions.txt'))
        assert is_node_mask(masks, torch.as_tensor(edge_list, dtype=torch.long), 21)
        assert set(masks.sum(1).tolist()) <= set(node_schedule(21))
    # an edge agent cannot be loaded under the node config (and vice versa)
    proc = run_rl(tmp_path, 'rl_v6.yaml', 'final_gnn.py', '--max-epochs', '2', '--no-summary', 'rl.sparsity_lambda=0.5',
                  'rl.variant=edgecheck', 'rl.agent_variant=main')
    assert proc.returncode != 0 and 'rl.action' in proc.stdout + proc.stderr
    proc = run_rl(tmp_path, cfg, 'train_agent.py', '--iterations', '1', 'rl.fixed_keep=0.5', 'rl.variant=k50')
    assert proc.returncode != 0 and 'edge action only' in proc.stderr

    proc = run_rl(tmp_path, cfg, 'diagnose_removal.py')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = tmp_path / 'out' / 'summary'
    quality = pd.read_csv(summary / 'removal_quality_FC21_GF.csv')
    assert {'weak_fc_first', 'random', 'weak_node_first', 'random_node'} <= set(quality['order'])
    node_rows = quality[quality['order'] == 'weak_node_first']
    assert sorted(node_rows['level'].unique().tolist()) == list(range(21))
    sim = pd.read_csv(summary / 'topk_similarity_FC21_GF.csv')
    agent_sim = sim[sim['run'] != 'random']
    assert agent_sim['spearman_node_removal_vs_strength_mean'].notna().all()
    proc = run_rl(tmp_path, cfg, 'summarize.py')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (summary / 'keep_hist_FC21_GF_lam0.5.png').exists() and (summary / 'rl_vs_topk_FC21_GF.png').exists()
    for f in ('rl_results.csv', 'ppo_seeds_FC21_GF.csv', 'topk_similarity_FC21_GF.csv'):
        check_table(pd.read_csv(summary / f), f)


def test_fixed_keep_gcn_ppo_seeds_end_to_end(tmp_path):
    """Fixed-keep agents with the GCN trunk and two PPO seeds, extra final-GNN seeds, diagnose, then the PPO-seed and
    fixed-keep-vs-top-K tables."""
    make_fake_csv(tmp_path / 'data')
    write_topk(tmp_path)
    base = tmp_path / 'out' / 'FC21' / 'GF'
    cfg = 'rl_v6.yaml'
    proc = run_rl(tmp_path, cfg, 'predictor.py', '--max-epochs', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    runs = {'keep60': [], 'keep60-s1': ['rl.ppo.seed=1']}
    for variant, extra in runs.items():
        sets = ['rl.sparsity_lambda=0', 'rl.fixed_keep=0.6', f'rl.variant={variant}', *extra]
        proc = run_rl(tmp_path, cfg, 'train_agent.py', '--iterations', '3', *sets)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        proc = run_rl(tmp_path, cfg, 'final_gnn.py', '--max-epochs', '2', '--no-summary', '--extra-seeds', '1', *sets)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        agent = json.loads((base / f'lam0_{variant}' / 'agent' / 'metrics.json').read_text())
        assert agent['policy_trunk'] == 'gcn' and agent['fixed_keep'] == 0.6 and agent['stop_warmup_iters'] == 0
        assert agent['ppo_seed'] == (1 if extra else 0) and agent['val_keep_frac_mean'] == pytest.approx(0.6)
        final = json.loads((base / f'lam0_{variant}' / 'final' / 'metrics.json').read_text())
        assert final['fixed_keep'] == pytest.approx(0.6) and final['n_final_seeds'] == 2
        assert final['epochs_run_seed0'] == final['epochs_run'] == 2 and final['epochs_run_seed1'] == 2
        assert 1 <= final['best_epoch_seed1'] <= 2
    proc = run_rl(tmp_path, cfg, 'diagnose_removal.py')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    proc = run_rl(tmp_path, cfg, 'summarize.py', 'training.max_epochs=2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = tmp_path / 'out' / 'summary'
    groups = pd.read_csv(summary / 'ppo_seeds_FC21_GF.csv')
    g = groups[groups['group'] == 'keep60'].iloc[0]
    assert g['n_ppo_seeds'] == 2 and g['ppo_seeds'] == '0 1' and g['n_final_seeds_min'] == 2
    finals = [json.loads((base / f'lam0_{v}' / 'final' / 'metrics.json').read_text()) for v in runs]
    assert g['final_test_r2_mean'] == pytest.approx(np.mean([f['test_r2_seeds_mean'] for f in finals]))
    assert g['final_test_r2_sd_over_ppo_seeds'] == pytest.approx(np.std([f['test_r2_seeds_mean'] for f in finals],
                                                                        ddof=1))
    vs = pd.read_csv(summary / 'fixed_keep_vs_topk_FC21_GF.csv')
    assert len(vs) == 1 and vs['fixed_keep'].iloc[0] == pytest.approx(0.6)
    row = vs.iloc[0]
    assert row['topk_rl_split_n'] == 1 and row['topk_all_splits_n'] == 3
    assert row['topk_rl_split_test_r2_mean'] == pytest.approx(0.1 + 0.03 * 0.6)
    assert row['test_r2_rl_minus_topk_rl_split'] == pytest.approx(row['final_test_r2_mean'] - (0.1 + 0.03 * 0.6))
    assert np.isfinite(row['sim_val_excess_top_fc_mean']) and np.isfinite(row['sim_val_excess_top_fc_sd'])
    assert np.isfinite(row['predictor_val_r2_minus_weak_fc_first_mean'])
    results = pd.read_csv(summary / 'rl_results.csv')
    assert results['hit_max_epochs'].all() and (results['n_seeds_hit_max_epochs'] == 2).all()
    for f in ('ppo_seeds_FC21_GF.csv', 'fixed_keep_vs_topk_FC21_GF.csv', 'rl_results.csv'):
        check_table(pd.read_csv(summary / f), f)
    assert (tmp_path / 'export' / 'out' / 'summary' / 'fixed_keep_vs_topk_FC21_GF.csv').exists()
