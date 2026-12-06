"""End-to-end smoke test of the RL stages (predictor -> agent -> final GNN -> summary -> export) on a synthetic CSV.

The full pipeline runs with the default fixed GNN architecture (rl.gnn_tuning=fixed) for sparsity_lambda 0.02, then
agent + final again for λ = 0 on the same (shared) predictor; the Optuna mode is checked on the predictor stage.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from rl.summarize import topk_results_path
from test_topk_pipeline import make_fake_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_stage(tmp_path, script, *extra):
    cmd = [sys.executable, os.path.join(ROOT, 'rl', script), '--config', os.path.join(ROOT, 'configs', 'rl.yaml'),
           '--fc', 'FC21', '--tests', 'GF',
           '--set', f'paths.data_dir={tmp_path / "data"}', f'paths.output_dir={tmp_path / "out"}',
           f'paths.export_dir={tmp_path / "export"}',   # never the repo's code_outputs/
           f'paths.region_dir={os.path.join(ROOT, "region_names")}', f'paths.topk_results={tmp_path / "topk.csv"}',
           'split.use_eid_file=false', 'training.batch_size=64', 'rl.ppo.subjects_per_iter=32',
           'rl.ppo.minibatch_size=128', 'rl.ppo.eval_every=1', 'rl.ppo.eval_batch_size=50', 'rl.policy.hidden_channels=8',
           'rl.policy.mlp_hidden=8', *extra]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def test_rl_pipeline_end_to_end(tmp_path):
    make_fake_csv(tmp_path / 'data')
    pd.DataFrame({'fc': 'FC21', 'test': 'GF', 'mask': 'personal', 'keep_frac': [0.0, 0.5, 1.0],
                  'test_r2': [0.1, 0.12, 0.15]}).to_csv(tmp_path / 'topk.csv', index=False)
    base = tmp_path / 'out' / 'FC21' / 'GF'

    proc = run_stage(tmp_path, 'predictor.py', '--max-epochs', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'rl.gnn_tuning=fixed' in proc.stdout
    for f in ('model.pt', 'config.yaml', 'best_trial.json', 'losses.csv', 'r2_by_level.csv', 'timing.json',
              'metrics.json'):
        assert (base / 'predictor' / f).exists(), f
    assert not (base / 'predictor' / 'study.db').exists()   # fixed architecture: no Optuna study
    pred_metrics = json.loads((base / 'predictor' / 'metrics.json').read_text())
    assert pred_metrics['best_trial'] is None
    assert isinstance(pred_metrics['predictor_uses_fc'], bool)
    assert {'time_load_data_min', 'time_gnn_training_min', 'time_eval_by_level_min'} <= set(pred_metrics)
    by_level = pd.read_csv(base / 'predictor' / 'r2_by_level.csv')
    for mask_type in ('random', 'topk'):
        sub = by_level[by_level['mask'] == mask_type]
        assert len(sub) == 21 and sub['k_edges'].iloc[0] == 210 and sub['k_edges'].iloc[-1] == 0
    full = by_level[by_level['k_edges'] == 210]   # both mask types keep every edge at level 0: same predictions
    assert full['mse_scaled'].nunique() == 1
    splits = {name: np.loadtxt(base / 'splits' / f'GF_{name}_eids.txt')
              for name in ('train', 'val', 'test', 'train_pred', 'train_agent')}
    assert len(splits['train']) + len(splits['val']) + len(splits['test']) == 300
    assert not set(splits['train_pred']) & set(splits['train_agent'])
    assert set(splits['train_pred']) | set(splits['train_agent']) == set(splits['train'])

    # Agent (λ = 0.02, outputs in lam0.02/): stops early after 2 evaluations without improvement at most, or after 3
    # iterations
    lam = 'rl.sparsity_lambda=0.02'   # first extra argument: joins run_stage's --set list
    proc = run_stage(tmp_path, 'train_agent.py', lam, '--iterations', '3')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    agent = base / 'lam0.02' / 'agent'
    for f in ('best.pt', 'last.pt', 'log.csv', 'evals.csv', 'metrics.json', 'plots/learning_curves.png'):
        assert (agent / f).exists(), f
    metrics = json.loads((agent / 'metrics.json').read_text())
    assert metrics['sparsity_lambda'] == 0.02
    assert 0.0 <= metrics['test_keep_frac_mean'] <= 1.0 and np.isfinite(metrics['test_mse'])
    assert metrics['test_objective'] == pytest.approx(metrics['test_mse'] - 0.02 * (1 - metrics['test_keep_frac_mean']),
                                                      abs=1e-6)
    log = pd.read_csv(agent / 'log.csv')
    assert len(log) == metrics['iterations_run']
    assert log['return_mean'].to_numpy() == pytest.approx((log['error_return_mean'] + log['sparsity_return_mean'])
                                                          .to_numpy(), abs=1e-6)
    assert log['sparsity_return_mean'].to_numpy() == pytest.approx(0.02 * (1 - log['keep_frac_mean']).to_numpy(),
                                                                   abs=1e-6)
    assert log['p_stop_t0'].between(0, 1).all() and log['stop_frac_t0'].between(0, 1).all()
    assert 'val_objective' in pd.read_csv(agent / 'evals.csv')

    # Resume: an unfinished run continues from last.pt instead of restarting
    (agent / 'metrics.json').unlink()
    proc = run_stage(tmp_path, 'train_agent.py', lam, '--iterations', '4')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'Resuming from iteration 3' in proc.stdout
    assert pd.read_csv(agent / 'log.csv')['iteration'].tolist() == [1, 2, 3, 4]
    timing = json.loads((agent / 'timing.json').read_text())
    assert timing['sessions'] == 2 and timing['finished_at']
    assert {'load_data', 'load_predictor', 'setup', 'ppo_rollout', 'ppo_update', 'ppo_eval',
            'final_eval'} <= set(timing['sections'])
    log = pd.read_csv(agent / 'log.csv')
    assert timing['sections']['ppo_rollout'] == pytest.approx(log['rollout_seconds'].sum() / 60, rel=1e-6)

    proc = run_stage(tmp_path, 'final_gnn.py', lam, '--max-epochs', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    final = base / 'lam0.02' / 'final'
    assert (final / 'model.pt').exists() and not (final / 'study.db').exists()
    masks = np.load(final / 'stopped_masks_test.npy')
    stop = np.load(final / 'stop_step_test.npy')
    removal = np.load(final / 'removal_step_test.npy')
    assert masks.shape == (len(splits['test']), 210) and masks.dtype == bool
    assert ((removal >= 0) == ~masks).all()
    sched = [max(1, (20 - t) * 210 // 20) if t < 20 else 0 for t in range(21)]
    assert (masks.sum(1) == np.array(sched)[stop]).all()
    final_metrics = json.loads((final / 'metrics.json').read_text())
    assert {'test_r2', 'predictor_test_r2', 'test_keep_frac_mean', 'time_prune_all_min'} <= set(final_metrics)
    assert final_metrics['sparsity_lambda'] == 0.02
    stage_totals = [json.loads((d / 'timing.json').read_text())['total_minutes']
                    for d in (base / 'predictor', agent, final)]
    assert final_metrics['pipeline_minutes_total'] == pytest.approx(sum(stage_totals))
    assert len(pd.read_csv(tmp_path / 'out' / 'results.csv')) == 1

    # A second λ (0, the default) reuses the shared predictor and writes to lam0/
    for script, extra in (('train_agent.py', ('--iterations', '2')), ('final_gnn.py', ('--max-epochs', '2'))):
        proc = run_stage(tmp_path, script, *extra)
        assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (base / 'lam0' / 'agent' / 'metrics.json').exists() and (base / 'lam0' / 'final' / 'metrics.json').exists()
    assert sorted(pd.read_csv(tmp_path / 'out' / 'results.csv')['sparsity_lambda']) == [0.0, 0.02]

    summary = tmp_path / 'out' / 'summary'
    assert (summary / 'rl_vs_topk_FC21_GF.png').exists()
    assert sorted(pd.read_csv(summary / 'rl_results.csv')['sparsity_lambda']) == [0.0, 0.02]
    for tag in ('lam0', 'lam0.02'):
        for f in ('keep_hist_{}.png', 'r2_by_keep_{}.csv', 'edge_retention_{}.png', 'network_retention_{}.csv',
                  'edge_ranking_{}.csv'):
            assert (summary / f.format(f'FC21_GF_{tag}')).exists(), f.format(tag)
    assert len(pd.read_csv(summary / 'edge_ranking_FC21_GF_lam0.02.csv')) == 210
    assert (summary / 'loss_curves_FC21_GF.png').exists()
    losses = pd.read_csv(summary / 'loss_curves_FC21_GF.csv')
    assert sorted(losses.loc[losses['stage'] == 'final', 'sparsity_lambda'].unique()) == [0.0, 0.02]
    assert (losses['stage'] == 'predictor').sum() == 2   # --max-epochs 2
    rl_results = pd.read_csv(summary / 'rl_results.csv')
    assert {'reward_predictor_test_r2_full_graph', 'reward_predictor_uses_fc'} <= set(rl_results.columns)
    timing_csv = pd.read_csv(summary / 'timing.csv')
    pipe = timing_csv[(timing_csv['stage'] == 'pipeline') & (timing_csv['component'] == 'total')]
    assert sorted(pipe['sparsity_lambda']) == [0.0, 0.02]
    assert pipe.loc[pipe['sparsity_lambda'] == 0.02, 'minutes'].iloc[0] == pytest.approx(
        final_metrics['pipeline_minutes_total'])

    # Aggregate-only export into {export_dir}/{basename(output_dir)}: results.csv and summary/ only, no ID columns
    exported = tmp_path / 'export' / 'out'
    files = sorted(str(p.relative_to(exported)) for p in exported.rglob('*') if p.is_file())
    assert 'results.csv' in files and 'summary/rl_results.csv' in files, files
    assert 'summary/loss_curves_FC21_GF.csv' in files and 'summary/loss_curves_FC21_GF.png' in files, files
    assert all(f == 'results.csv' or f.startswith('summary/') for f in files), files
    assert not any(f.endswith(('.npy', '.pt', '.pkl', '.db', '.txt')) for f in files), files
    for f in files:
        if f.endswith('.csv'):
            assert not any('eid' in c.lower() for c in pd.read_csv(exported / f).columns), f

    # Reruns skip finished stages
    for script in ('predictor.py', 'train_agent.py', 'final_gnn.py'):
        proc = run_stage(tmp_path, script, lam)
        assert proc.returncode == 0 and 'complete, skipping' in proc.stdout, proc.stdout + proc.stderr


def test_rl_predictor_optuna_mode(tmp_path):
    make_fake_csv(tmp_path / 'data')
    proc = run_stage(tmp_path, 'predictor.py', 'rl.gnn_tuning=optuna',   # first: joins run_stage's --set list
                     '--n-trials', '2', '--max-epochs', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pred = tmp_path / 'out' / 'FC21' / 'GF' / 'predictor'
    for f in ('study.db', 'trials.csv', 'best_params.json', 'model.pt', 'config.yaml', 'best_trial.json',
              'metrics.json'):
        assert (pred / f).exists(), f
    assert len(pd.read_csv(pred / 'trials.csv')) == 2


def test_topk_results_path_follows_gnn_tuning():
    paths = {'topk_results': {'fixed': 'gat.csv', 'optuna': 'gat_optuna.csv'}}
    assert topk_results_path({'paths': paths, 'rl': {}}) == 'gat.csv'   # default: fixed
    assert topk_results_path({'paths': paths, 'rl': {'gnn_tuning': 'optuna'}}) == 'gat_optuna.csv'
    assert topk_results_path({'paths': {'topk_results': 'any.csv'}, 'rl': {'gnn_tuning': 'optuna'}}) == 'any.csv'
    assert topk_results_path({'paths': {}, 'rl': {}}) is None
    with pytest.raises(ValueError):
        topk_results_path({'paths': paths, 'rl': {'gnn_tuning': 'grid'}})
