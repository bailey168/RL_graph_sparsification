"""PPO tuning (study 1, 2026-12-11): rl/tune_agent.py on the synthetic CSV, plus failure handling with fake trainers."""
import json
import os
import subprocess
import sys
import time

import numpy as np
import optuna
import pandas as pd
import pytest
import torch
import yaml

from common.config import load_config
from common.export_results import check_table
from rl.setup import predictor_dir
from rl.tune_agent import (TrialObjective, counts, default_params, open_study, optimize_until, override_line,
                           read_overrides, requeue, yaml_number)
from test_topk_pipeline import ROOT, make_fake_csv

TUNE_CFG = os.path.join(ROOT, 'configs', 'rl_v6_tune.yaml')
State = optuna.trial.TrialState


def common_sets(tmp):
    return [f'paths.data_dir={tmp / "data"}', f'paths.export_dir={tmp / "export"}',
            f'paths.region_dir={os.path.join(ROOT, "region_names")}', f'paths.topk_results={tmp / "topk.csv"}',
            'split.use_eid_file=false', 'training.batch_size=64', 'training.early_stop_min_epochs=0',
            'rl.ppo.subjects_per_iter=32', 'rl.ppo.minibatch_size=128', 'rl.ppo.eval_every=2',
            'rl.ppo.eval_batch_size=50', 'rl.ppo.stop_warmup_iters=2', 'rl.policy.hidden_channels=8',
            'rl.policy.mlp_hidden=8']


def tune_sets(tmp, out='tune'):
    return common_sets(tmp) + [f'paths.output_dir={tmp / out}', f'paths.predictor_output_dir={tmp / "base"}',
                               'rl.tune.pruner.n_startup_trials=100']   # no pruning unless a test asks for it


def run(script, config, sets, *flags):
    cmd = [sys.executable, os.path.join(ROOT, 'rl', script), '--config', config, '--fc', 'FC21', '--tests', 'GF',
           *flags, '--set', *sets]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def tune(tmp, *flags, sets=(), out='tune'):
    proc = run('tune_agent.py', TUNE_CFG, tune_sets(tmp, out) + list(sets), *flags)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


def cfg_for(tmp, out='tune', sets=()):
    return load_config(TUNE_CFG, tune_sets(tmp, out) + list(sets))


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    """Synthetic CSV and a trained shared predictor in base/ (the run whose predictor the tuning reuses)."""
    tmp = tmp_path_factory.mktemp('tune')
    make_fake_csv(tmp / 'data')
    pd.DataFrame({'fc': 'FC21', 'test': 'GF', 'mask': 'personal', 'keep_frac': [0.0, 1.0], 'seed': 0, 'split_seed': 0,
                  'test_r2': [0.1, 0.15]}).to_csv(tmp / 'topk.csv', index=False)
    proc = run('predictor.py', os.path.join(ROOT, 'configs', 'rl_v6.yaml'),
               common_sets(tmp) + [f'paths.output_dir={tmp / "base"}'], '--max-epochs', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return tmp


def trial_dir(tmp, n, seed, out='tune', study='ppo'):
    return tmp / out / 'FC21' / 'GF' / 'tune' / study / f'trial{n:03d}' / f'seed{seed}' / 'agent'


def test_predictor_output_dir(base):
    cfg = cfg_for(base)
    assert predictor_dir(cfg, 'FC21', 'GF') == os.path.join(str(base / 'base'), 'FC21', 'GF', 'predictor')
    proc = run('predictor.py', TUNE_CFG, tune_sets(base), '--max-epochs', '1')
    assert proc.returncode == 1 and 'does not train one' in proc.stdout


def test_trial_seed_equals_standalone_agent(base):
    """A seed stepped in lockstep with another (and without the half-B check evaluation) trains exactly like a
    standalone train_agent.py run: same log, same val evaluations, same checkpoint."""
    tune(base, '--init', out='solo')
    tune(base, '--n-trials', '1', '--iterations', '6', out='solo')
    proc = run('train_agent.py', TUNE_CFG, tune_sets(base, 'solo') + ['rl.ppo.seed=1', 'rl.variant=solo'],
               '--iterations', '6')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    standalone = base / 'solo' / 'FC21' / 'GF' / 'lam0.06_solo' / 'agent'
    trial = trial_dir(base, 0, 1, out='solo')
    drop = lambda df: df[[c for c in df.columns if 'seconds' not in c]]
    pd.testing.assert_frame_equal(drop(pd.read_csv(trial / 'log.csv')), drop(pd.read_csv(standalone / 'log.csv')))
    t_evals, s_evals = pd.read_csv(trial / 'evals.csv'), pd.read_csv(standalone / 'evals.csv')
    assert not any(c.startswith('train_') for c in t_evals.columns)
    pd.testing.assert_frame_equal(drop(t_evals), drop(s_evals[t_evals.columns]))
    a, b = torch.load(trial / 'best.pt'), torch.load(standalone / 'best.pt')
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert 'test_r2' not in json.load(open(trial / 'metrics.json'))   # test is never evaluated in trials


def test_study_end_to_end(base):
    proc = tune(base, '--init')
    assert 'trial 0 = defaults' in proc.stdout
    tune(base, '--init')   # idempotent: no second defaults trial
    tune(base, '--n-trials', '2', '--iterations', '6')
    tune(base, '--n-trials', '3', '--iterations', '6')   # a later worker (same --worker) adds trial 2
    proc = tune(base, '--n-trials', '3', '--iterations', '6')   # and the next finds the study complete
    assert 'nothing to do' in proc.stdout

    cfg = cfg_for(base)
    study = open_study(cfg, 'FC21', 'GF', 'ppo')
    trials = study.get_trials(deepcopy=False)
    assert [t.state for t in trials] == [State.COMPLETE] * 3
    assert trials[2].params != trials[1].params   # a restarted worker does not repeat the start-up proposals
    t0 = trials[0]
    assert t0.user_attrs['defaults'] and t0.params == default_params(cfg)
    assert t0.params == {'clip': 0.2, 'gae_lambda': 0.95, 'lr': 3e-4, 'entropy_coef': 0.01, 'gamma': 0.9}
    for t in trials:   # objective = mean over seeds of the best non-warmup val objective
        bests = []
        for s in (0, 1):
            evals = pd.read_csv(trial_dir(base, t.number, s) / 'evals.csv')
            bests.append(evals.loc[~evals['stop_warmup'], 'val_objective'].min())
            assert t.user_attrs[f'seed{s}_best_val_objective'] == pytest.approx(bests[-1])
            cfg_s = yaml.safe_load(open(trial_dir(base, t.number, s) / 'config.yaml'))
            assert cfg_s['rl']['ppo']['seed'] == s and cfg_s['rl']['ppo']['target_kl'] is None
            assert cfg_s['rl']['ppo']['lr'] == pytest.approx(t.params['lr'])
        assert t.value == pytest.approx(np.mean(bests))
        assert sorted(t.intermediate_values) == [4, 6]   # evaluations after the 2-iteration STOP warmup

    tune(base, '--report')
    summary = base / 'tune' / 'summary'
    table = pd.read_csv(summary / 'tune_ppo_trials.csv')
    assert len(table) == 3 and table['defaults'].tolist() == [True, False, False]
    for name in ('optimization_history', 'parallel_coordinate', 'param_importances', 'slice', 'contour',
                 'intermediate_values'):
        assert (summary / f'tune_ppo_{name}.png').exists(), name
    assert (summary / 'tune_ppo_curves.png').exists()
    for csv in summary.glob('*.csv'):
        check_table(pd.read_csv(csv), csv.name)   # export guard
    assert (base / 'export' / 'tune' / 'summary' / 'tune_ppo_trials.csv').exists()

    overrides = read_overrides(base / 'tune' / 'FC21' / 'GF' / 'tune' / 'ppo' / 'top3_overrides.txt')
    assert list(overrides) == ['t1', 't2', 'default'] or list(overrides) == ['t2', 't1', 'default']
    loaded = load_config(TUNE_CFG, overrides['t1'])
    assert loaded['rl']['ppo']['lr'] == pytest.approx(trials[1].params['lr'])

    # confirmation runs and selection
    for tag in ('t1', 'default'):
        for k in (2, 3):
            proc = run('train_agent.py', TUNE_CFG, tune_sets(base) + overrides[tag] + [f'rl.ppo.seed={k}',
                       f'rl.variant={tag}-s{k}'], '--iterations', '4')
            assert proc.returncode == 0, proc.stdout + proc.stderr
    tune(base, '--select', '2', '3')
    conf = pd.read_csv(summary / 'tune_ppo_confirmation.csv')
    assert set(conf['tag']) == {'t1', 't2', 'default'}
    assert conf.loc[conf['tag'] == 't2', 'n_seeds'].item() == 0 and conf['selected'].sum() == 1
    selected = json.load(open(base / 'tune' / 'FC21' / 'GF' / 'tune' / 'ppo' / 'selected_params.json'))
    assert selected['tag'] in ('t1', 'default')


def test_two_concurrent_workers(base):
    """Two workers on one study (as the 2 lanes): the study stops at n_trials (+1 at most, if both start a trial at
    the same moment), nothing fails, and a trial's runs equal a standalone agent run (sharing changes nothing)."""
    tune(base, '--init', out='lanes')
    cmd = [sys.executable, os.path.join(ROOT, 'rl', 'tune_agent.py'), '--config', TUNE_CFG, '--fc', 'FC21', '--tests',
           'GF', '--n-trials', '3', '--iterations', '4', '--set', *tune_sets(base, 'lanes')]
    workers = [subprocess.Popen(cmd + [f'--worker={w}'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                cwd=ROOT) for w in range(2)]
    outputs = [w.communicate()[0] for w in workers]
    assert all(w.returncode == 0 for w in workers), '\n'.join(outputs)
    trials = open_study(cfg_for(base, 'lanes'), 'FC21', 'GF', 'ppo').get_trials(deepcopy=False)
    assert 3 <= len(trials) <= 4 and all(t.state == State.COMPLETE for t in trials)
    assert len({tuple(sorted(t.params.items())) for t in trials}) == len(trials)   # workers sample different params
    proc = run('train_agent.py', TUNE_CFG, tune_sets(base, 'lanes') + ['rl.variant=solo'], '--iterations', '4')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    drop = lambda df: df[[c for c in df.columns if 'seconds' not in c]]
    pd.testing.assert_frame_equal(drop(pd.read_csv(trial_dir(base, 0, 0, out='lanes') / 'log.csv')),
                                  drop(pd.read_csv(base / 'lanes' / 'FC21' / 'GF' / 'lam0.06_solo' / 'agent' / 'log.csv')))


def test_forced_prune(base):
    sets = ['rl.tune.pruner.type=threshold', 'rl.tune.pruner.upper=-1000000000.0', 'rl.tune.pruner.n_warmup_steps=0']
    tune(base, '--init', sets=sets, out='prune')
    tune(base, '--n-trials', '1', '--iterations', '8', sets=sets, out='prune')
    trial = open_study(cfg_for(base, 'prune', sets), 'FC21', 'GF', 'ppo').trials[0]
    assert trial.state == State.PRUNED and sorted(trial.intermediate_values) == [4]
    assert len(pd.read_csv(trial_dir(base, 0, 0, out='prune') / 'log.csv')) == 4   # stopped at the first report


def test_completion_recovers_interrupted_trial(base):
    tune(base, '--init', out='killed')
    cfg = cfg_for(base, 'killed')
    study = open_study(cfg, 'FC21', 'GF', 'ppo')
    study.ask()   # trial 0 (the queued defaults) left RUNNING, as by a killed worker
    proc = tune(base, '--completion', '--n-trials', '1', '--iterations', '4', out='killed')
    assert 'left RUNNING by a stopped worker' in proc.stdout
    trials = open_study(cfg, 'FC21', 'GF', 'ppo').get_trials(deepcopy=False)
    assert [t.state for t in trials] == [State.FAIL, State.COMPLETE]
    assert trials[1].params == default_params(cfg) and trials[1].user_attrs['retry_of'] == 0


def test_heartbeat_retries_dead_worker_trial(tmp_path):
    from common.tuning import make_study
    study = make_study(str(tmp_path / 'study.db'), 's', {'pruner': None}, 10,
                       heartbeat={'interval': 1, 'grace_period': 1, 'max_retry': 1})
    trial = study.ask({'x': optuna.distributions.FloatDistribution(0, 1)})
    study._storage.record_heartbeat(trial._trial_id)   # the worker's last heartbeat, then it dies
    time.sleep(2)
    optuna.storages.fail_stale_trials(study)
    trials = study.get_trials(deepcopy=False)
    assert trials[0].state == State.FAIL and trials[1].state == State.WAITING
    assert trials[1].params == trials[0].params   # re-queued with the same params


# ---------------------------------------------------------------- failure handling with fake trainers

class FakeTrainer:
    """Stands in for AgentTrainer: `behaviour` = 'oom' raises CUDA OOM at the first step, 'nan' corrupts the policy."""
    behaviour = 'ok'

    def __init__(self, cfg, *args, **kwargs):
        self.policy = torch.nn.Linear(2, 1)
        self.state = {'best_val_objective': float('inf'), 'best_iteration': 0, 'iteration': 0}
        self.next_iteration, self.stopped_early = 1, False

    @property
    def done(self):
        return self.next_iteration > 4

    def step(self):
        if self.behaviour == 'oom':
            raise torch.cuda.OutOfMemoryError('CUDA out of memory (fake)')
        if self.behaviour == 'nan':
            with torch.no_grad():
                self.policy.weight.fill_(float('nan'))
        self.next_iteration += 1
        return None


def fake_study(tmp_path, behaviour):
    cfg = load_config(TUNE_CFG, [f'paths.output_dir={tmp_path}'])
    study = open_study(cfg, 'FC21', 'GF', 'ppo')
    FakeTrainer.behaviour = behaviour
    objective = TrialObjective(cfg, 'FC21', 'GF', None, None, 'cpu', 'ppo', max_failures=1, trainer_cls=FakeTrainer)
    return study, objective


def test_oom_requeues_params_once(tmp_path):
    study, objective = fake_study(tmp_path, 'oom')
    study.optimize(objective, n_trials=1, catch=(torch.cuda.OutOfMemoryError,))
    t0, t1 = study.get_trials(deepcopy=False)
    assert t0.state == State.FAIL and t0.user_attrs['error'] == 'cuda_oom'
    assert t1.state == State.WAITING and t1.system_attrs['fixed_params'] == t0.params
    study.optimize(objective, n_trials=1, catch=(torch.cuda.OutOfMemoryError,))   # the retry also runs out
    trials = study.get_trials(deepcopy=False)
    assert [t.state for t in trials] == [State.FAIL, State.FAIL] and trials[1].params == t0.params
    assert trials[1].user_attrs['retry_of'] == 0
    assert counts(study)['finished'] == 0   # failures never count toward n_trials
    assert not requeue(study, t0.params, 1, max_failures=1)   # 2 failures > max 1


def test_worker_stops_after_repeated_failures(tmp_path):
    """Every trial runs out of memory: the worker gives up after 3 failures in a row instead of looping forever."""
    study, objective = fake_study(tmp_path, 'oom')
    with pytest.raises(RuntimeError, match='3 trials in a row failed'):
        optimize_until(study, objective, n_trials=5)
    trials = study.get_trials(deepcopy=False)
    # 0 fails (re-queued as 1), 1 fails (no 2nd retry), 2 fails (re-queued as 3, left for the completion pass)
    assert [t.state for t in trials] == [State.FAIL] * 3 + [State.WAITING]
    assert trials[1].user_attrs['retry_of'] == 0 and trials[3].user_attrs['retry_of'] == 2


def test_nonfinite_policy_is_pruned(tmp_path):
    study, objective = fake_study(tmp_path, 'nan')
    study.optimize(objective, n_trials=1)
    trial = study.trials[0]
    assert trial.state == State.PRUNED and 'non-finite' in trial.user_attrs['error']


def test_yaml_number_round_trips():
    for value in (1e-05, 1.5e-05, 3e-4, 0.2, 0.95, 1e20):
        text = yaml_number(value)
        assert yaml.safe_load(text) == value and isinstance(yaml.safe_load(text), float), text
    cfg = load_config(TUNE_CFG)
    line = override_line('t3', cfg, {'clip': 0.15, 'lr': 1e-05})
    assert line == 't3 rl.ppo.clip=0.15 rl.ppo.lr=1.0e-05'


def test_tune_config():
    cfg = load_config(TUNE_CFG)
    assert cfg['rl']['sparsity_lambda'] == 0.06 and cfg['rl']['ppo']['target_kl'] is None
    assert cfg['rl']['ppo']['iterations'] == 500 and cfg['rl']['ppo']['patience'] == 30
    assert cfg['rl']['greedy_stop'] == 'median' and cfg['rl'].get('fixed_keep') is None
    assert cfg['rl']['policy']['trunk'] == 'gcn' and cfg['rl']['policy']['edge_features'] == ['z']
    assert cfg['paths']['predictor_output_dir'].endswith('rl_ppo_v6')
    assert sorted(default_params(cfg)) == ['clip', 'entropy_coef', 'gae_lambda', 'gamma', 'lr']
    assert cfg['rl']['tune']['n_trials'] == 40 and cfg['rl']['tune']['ppo_seeds'] == [0, 1]
