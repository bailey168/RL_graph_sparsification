"""rl/sweep.py and the opt-in RL switches: median STOP rule, fixed keep, action sizes (PLAN.md "Change (2026-12-06): RL
variant sweep").

Unit checks of the switches and of the sweep file's group / variant / λ controls, then a smoke sweep on the synthetic
CSV: every variant runs all three stages, runs that differ only after stage 1 share one predictor, switched-off variants
never run, and the summary compares each run with top-K on the same split seed.
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from rl.env import PruningEnv
from rl.masking import removal_schedule
from rl.policy import ActorCritic
from rl.ppo import collect_rollout, ppo_update, run_greedy
from rl.sweep import load_sweep, runs
from test_rl_env import PPO_CFG, SumPredictor, toy_problem
from test_rl_policy import POLICY_CFG
from test_topk_pipeline import make_fake_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def setup(fc21):
    edge_list, X = fc21
    return torch.tensor(edge_list), torch.tensor(X), torch.randn(len(X), 3), len(edge_list), None


def test_policy_size_choice(setup):
    """action_sizes: the drawn removal has the chosen size's edge count, act and evaluate agree, and sizes that would
    go past 0 edges are never chosen."""
    edge_list, edge_vals, demo, E, _ = setup
    torch.manual_seed(0)
    policy = ActorCritic({**POLICY_CFG, 'action_sizes': [1, 2, 4]}, 21, 3, edge_list, n_steps=20)
    sched = removal_schedule(E, 20)
    B = len(edge_vals)
    for level in (2, 17, 19):
        mask = torch.zeros(B, E, dtype=torch.bool)
        mask[:, :sched[level]] = True
        t = torch.full((B,), level)
        stop, order, logp, _ = policy.act(edge_vals, mask, t, demo, 0, generator=torch.Generator().manual_seed(0))
        counts = (order >= 0).sum(1)
        allowed = {sched[level] - sched[level + s] for s in (1, 2, 4) if level + s <= 20}
        assert set(counts.tolist()) <= allowed
        lp, ent, _ = policy.evaluate_actions(edge_vals, mask, t, demo, stop, order)
        assert torch.allclose(lp, logp, atol=1e-5) and torch.isfinite(ent).all()
    (lp.sum() + ent.sum()).backward()
    assert policy.size_head[-1].weight.grad is not None
    with pytest.raises(ValueError):
        ActorCritic({**POLICY_CFG, 'action_sizes': [1, 2]}, 21, 3, edge_list, n_steps=20, fixed_stop_step=4)


def test_env_multi_chunk_step():
    """Removing two 5% chunks at once lands on level 2 with the bonus for both; off-schedule removals are refused."""
    subjects, data, _ = toy_problem(n=3)
    E, sched = data.num_edges, removal_schedule(data.num_edges)
    env = PruningEnv(SumPredictor(), data, sparsity_lambda=1.0).reset(subjects)
    remove = torch.zeros(3, E, dtype=torch.bool)
    remove[0, :E - sched[2]] = True        # 2 chunks
    remove[1, :E - sched[1]] = True        # 1 chunk
    remove[2, :E - sched[4]] = True        # 4 chunks
    err0 = env.err.clone()
    reward, done = env.step(torch.zeros(3, dtype=torch.bool), remove)
    assert env.level.tolist() == [2, 1, 4] and not done.any()
    assert torch.allclose(reward, err0 - env.err + torch.tensor([E - sched[2], E - sched[1], E - sched[4]]) / E)
    assert (env.removal_step[0, :E - sched[2]] == 0).all()
    bad = torch.zeros(3, E, dtype=torch.bool)
    bad[0, env.mask[0].nonzero().view(-1)[:1]] = True    # one edge: not a whole chunk
    with pytest.raises(ValueError):
        env.step(torch.tensor([False, True, True]), bad)


def test_rollout_update_and_greedy_with_action_sizes():
    subjects, data, _ = toy_problem(n=64)
    env = PruningEnv(SumPredictor(), data, n_steps=20)
    torch.manual_seed(0)
    policy = ActorCritic({**POLICY_CFG, 'action_sizes': [1, 2, 4]}, data.num_nodes, 2, data.edge_list, n_steps=20)
    g = torch.Generator().manual_seed(0)
    roll = collect_rollout(policy, env, subjects, g, gamma=0.9)
    sched = torch.tensor(removal_schedule(data.num_edges))
    assert (env.mask.sum(1) == sched[env.stop_step]).all()
    one_chunk = max(int(sched[k] - sched[k + 1]) for k in range(20))
    assert ((roll.order >= 0).sum(1) > one_chunk).any()   # some steps removed several chunks
    assert torch.isfinite(roll.adv).all()
    with torch.no_grad():   # stored log-probs are reproduced before the update (PPO ratio = 1)
        lp, _, _ = policy.evaluate_actions(subjects.edge_vals[roll.subj], roll.mask, roll.t, subjects.demo[roll.subj],
                                           roll.stop, roll.order)
    assert torch.allclose(lp, roll.logp, atol=1e-4)
    stats = ppo_update(policy, torch.optim.Adam(policy.parameters(), lr=3e-3), roll, subjects, PPO_CFG, g)
    assert all(v == v for v in stats.values())
    res = run_greedy(policy, env, subjects, batch_size=40, stop_rule='median')
    assert (res['mask'].sum(1) == sched[res['stop_step']]).all()


def test_median_stop_rule(setup):
    """Constant p_stop = 0.2: the threshold rule (p >= 0.5) never stops, the median rule stops at the first step where
    P(stopped by t) = 1 - 0.8^(t+1) >= 0.5, i.e. t = 3 (85% of the edges kept)."""
    edge_list, edge_vals, demo, E, _ = setup
    torch.manual_seed(0)
    policy = ActorCritic(POLICY_CFG, 21, 3, edge_list, n_steps=20)
    with torch.no_grad():
        policy.stop_head[-1].weight.zero_()
        policy.stop_head[-1].bias.fill_(float(np.log(0.2 / 0.8)))
    B = len(edge_vals)
    mask = torch.ones(B, E, dtype=torch.bool)
    for rule, expect in (('threshold', [False] * 6), ('median', [False, False, False, True, True, True])):
        log_surv = torch.zeros(B)
        for t, want in enumerate(expect):
            stop, _, log_surv = policy.greedy_action(edge_vals, mask, t, demo, 10, log_surv, rule)
            assert (stop == want).all(), (rule, t)
    with pytest.raises(ValueError):
        policy.greedy_action(edge_vals, mask, 0, demo, 10, torch.zeros(B), 'mode')


def test_sweep_file_switches(tmp_path):
    """groups / enabled / per-variant lambdas, and the --groups / --only / --lambdas overrides."""
    spec = {'config': 'configs/rl.yaml', 'root': str(tmp_path), 'seeds': [0, 1], 'lambdas': [0.01, 0.02],
            'groups': {'ppo': True, 'structure': 'off'},
            'variants': {'base': [],
                         'gamma_0.99': {'group': 'ppo', 'set': ['rl.ppo.gamma=0.99']},
                         'clip_0.1': {'group': 'ppo', 'set': ['rl.ppo.clip=0.1'], 'enabled': False},
                         'one_lam': {'group': 'ppo', 'set': ['rl.ppo.lr=1e-4'], 'lambdas': [0.04]},
                         'stop_median': {'group': 'structure', 'set': ['rl.greedy_stop=median']}}}
    path = tmp_path / 'v.yaml'
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    sw = load_sweep(path)
    assert list(sw['variants']) == ['base', 'gamma_0.99', 'one_lam']
    assert sw['off'] == {'clip_0.1': 'enabled: off', 'stop_median': 'group structure off'}
    assert len(runs(sw)) == 2 * (2 + 2 + 1)                          # 2 seeds × (2 λ, 2 λ, own 1 λ)
    sw = load_sweep(path, groups=['structure'])
    assert list(sw['variants']) == ['base', 'stop_median']           # base always runs
    sw = load_sweep(path, only=['one_lam'], lambdas=[0.005])
    assert list(sw['variants']) == ['base', 'one_lam']
    assert sw['variants']['base']['lambdas'] == [0.005] and sw['variants']['one_lam']['lambdas'] == [0.04]
    with pytest.raises(ValueError):
        load_sweep(path, groups=['nope'])
    with pytest.raises(ValueError):
        load_sweep(path, only=['nope'])
    for bad in ({'base': {'set': [], 'enabled': False}}, {'x': {'group': 'nope', 'set': []}}):
        path.write_text(yaml.safe_dump({**spec, 'variants': {**spec['variants'], **bad}}, sort_keys=False))
        with pytest.raises(ValueError):
            load_sweep(path)


def test_fixed_stop_step(setup):
    edge_list, edge_vals, demo, E, _ = setup
    torch.manual_seed(0)
    policy = ActorCritic(POLICY_CFG, 21, 3, edge_list, n_steps=20, fixed_stop_step=4)
    B = len(edge_vals)
    mask = torch.ones(B, E, dtype=torch.bool)
    for t, expect in ((3, False), (4, True)):
        stop, order, logp, _ = policy.act(edge_vals, mask, t, demo, 10, generator=torch.Generator().manual_seed(0))
        assert (stop == expect).all()
        s, _, _ = policy.greedy_action(edge_vals, mask, t, demo, 10, torch.zeros(B), 'median')
        assert (s == expect).all()
        lp, ent, _ = policy.evaluate_actions(edge_vals, mask, torch.full((B,), t), demo, stop, order)
        assert torch.allclose(lp, logp, atol=1e-5)
        if expect:
            assert (lp == 0).all() and (ent == 0).all()   # forced STOP: no choice, no gradient
    with pytest.raises(ValueError):
        ActorCritic(POLICY_CFG, 21, 3, edge_list, n_steps=20, fixed_stop_step=20)


def test_sweep_smoke(tmp_path):
    make_fake_csv(tmp_path / 'data')
    topk = []
    for seed in (0, 1):
        for keep, val in ((0.0, 0.05), (0.5, 0.12), (1.0, 0.10)):
            topk.append({'fc': 'FC21', 'test': 'GF', 'mask': 'personal', 'keep_frac': keep, 'seed': seed,
                         'split_seed': seed, 'val_r2': val, 'test_r2': val + 0.01})
    pd.DataFrame(topk).to_csv(tmp_path / 'topk.csv', index=False)
    variants = {
        'config': 'configs/rl.yaml', 'root': str(tmp_path / 'sweep'), 'seeds': [0], 'lambdas': [0.0, 0.02],
        'common': [f'paths.data_dir={tmp_path / "data"}', f'paths.region_dir={os.path.join(ROOT, "region_names")}',
                   f'paths.topk_results.fixed={tmp_path / "topk.csv"}', 'split.use_eid_file=false',
                   'training.batch_size=64', 'rl.ppo.subjects_per_iter=32', 'rl.ppo.minibatch_size=128',
                   'rl.ppo.eval_every=1', 'rl.ppo.eval_batch_size=50', 'rl.policy.hidden_channels=8',
                   'rl.policy.mlp_hidden=8', f'paths.export_dir={tmp_path / "export"}'],
        'groups': {'ppo': 'on', 'structure': 'on', 'action': 'on'},
        'variants': {'base': [],
                     'gamma_0.99': {'group': 'ppo', 'set': ['rl.ppo.gamma=0.99'], 'enabled': 'off'},
                     'stop_median': {'group': 'structure', 'set': ['rl.greedy_stop=median'], 'lambdas': [0.02]},
                     'fixed_keep_0.8': {'group': 'structure', 'set': ['rl.fixed_keep=0.8'], 'lambdas': [0.0]},
                     'steps_10': {'group': 'structure', 'set': ['rl.n_steps=10'], 'lambdas': [0.02]},
                     'median_action_sizes': {'group': 'action', 'lambdas': [0.02],
                                             'set': ['rl.greedy_stop=median', 'rl.policy.action_sizes=[1, 2, 4]']}},
    }
    vpath = tmp_path / 'variants.yaml'
    vpath.write_text(yaml.safe_dump(variants, sort_keys=False))
    sweep = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, 'rl', 'sweep.py'), *a, '--variants',
                                       str(vpath), '--fc', 'FC21', '--tests', 'GF', '--max-epochs', '2',
                                       '--iterations', '2'], capture_output=True, text=True, cwd=ROOT)

    proc = sweep('list')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert '6 runs' in proc.stdout and '2 predictor groups' in proc.stdout   # base (λ 0, 0.02) + 4; base, steps_10
    assert 'gamma_0.99 (enabled: off)' in proc.stdout
    proc = sweep('list', '--only', 'stop_median')
    assert '3 runs' in proc.stdout                                 # base × 2 λ + stop_median
    proc = sweep('predictors')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(os.listdir(tmp_path / 'sweep' / '_predictors')) == 2
    proc = sweep('list')
    assert 'uses FC:' in proc.stdout                               # the trained predictors' FC check is shown
    for i in range(6):
        proc = sweep('run', '--index', str(i))
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert 'Predictor complete, skipping' in proc.stdout     # trained once by `predictors`, then shared
    base = tmp_path / 'sweep' / 'base' / 'seed0'
    assert (base / 'FC21' / 'GF' / 'lam0' / 'final' / 'metrics.json').exists()
    assert (base / 'FC21' / 'GF' / 'lam0.02' / 'final' / 'metrics.json').exists()
    assert not (base / 'FC21' / 'GF' / 'predictor').exists()       # the shared predictor lives in _predictors/
    assert not (tmp_path / 'export').exists()                      # runs never export, only the sweep summary
    assert not (tmp_path / 'sweep' / 'gamma_0.99').exists()        # switched off: never runs

    proc = sweep('summary')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    table = pd.read_csv(tmp_path / 'sweep' / 'summary' / 'sweep_summary.csv')
    assert len(table) == 6 and sorted(table['variant'].unique()) == sorted(set(variants['variants']) - {'gamma_0.99'})
    assert set(table['group']) == {'base', 'structure', 'action'}
    assert table['predictor_uses_fc'].notna().all()               # every run carries its shared predictor's FC check
    assert sorted(table[table['variant'] == 'base']['sparsity_lambda']) == [0.0, 0.02]
    assert np.allclose(table['topk_full_test_r2'], 0.11)
    assert np.allclose(table['topk_bestval_keep'], 0.5) and np.allclose(table['topk_bestval_test_r2'], 0.13)
    # top-K at the same keep: linear interpolation of the same-seed top-K curve at the RL run's mean keep
    expect = np.interp(table['test_keep_frac_mean'], [0.0, 0.5, 1.0], [0.06, 0.13, 0.11])
    assert np.allclose(table['topk_test_r2_same_keep'], expect)
    assert np.allclose(table['test_r2_minus_topk_same_keep'], table['test_r2'] - expect)
    assert table['test_r2'].notna().all()
    fixed = table[table['variant'] == 'fixed_keep_0.8'].iloc[0]
    assert fixed['test_keep_frac_mean'] == pytest.approx(removal_schedule(210, 20)[4] / 210)
    assert fixed['test_keep_frac_sd'] == pytest.approx(0.0)
    exported = sorted(os.listdir(tmp_path / 'export' / 'sweep' / 'summary'))
    assert exported == ['sweep_summary.csv', 'sweep_summary_by_variant.csv']
