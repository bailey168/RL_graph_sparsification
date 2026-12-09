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

from common.config import load_config
from common.export_results import check_table
from rl.setup import agent_runs, lambda_runs, run_tag
from rl.summarize import topk_results_path
from test_topk_pipeline import make_fake_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = ['z', 'sign', 'abs']   # configs/rl.yaml rl.policy.edge_features (v4)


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
    warm = 'rl.ppo.stop_warmup_iters=1'   # iteration 1 is the STOP warmup, 2-3 are not
    proc = run_stage(tmp_path, 'train_agent.py', lam, warm, '--iterations', '3')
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
    evals = pd.read_csv(agent / 'evals.csv')
    assert 'val_objective' in evals
    # STOP warmup: frozen P(STOP) = init_stop_prob, logged but never the checkpoint
    assert evals['stop_warmup'].tolist()[:1] == [True] and not evals['stop_warmup'].iloc[1:].any()
    assert not evals.loc[evals['stop_warmup'], 'best'].any() and metrics['best_iteration'] >= 2
    assert log.loc[log['stop_warmup'], 'p_stop_t0'].to_numpy() == pytest.approx(0.05, abs=1e-6)
    assert metrics['edge_features'] == 'z+sign+abs' and metrics['stop_warmup_iters'] == 1
    assert metrics['ppo_seed'] == 0   # rl.ppo.seed null: rl.seed

    # Resume: an unfinished run continues from last.pt instead of restarting
    (agent / 'metrics.json').unlink()
    proc = run_stage(tmp_path, 'train_agent.py', lam, warm, '--iterations', '4')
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
    # (default STOP warmup of 30 iterations: a 2-iteration run ends inside it and keeps its last policy)
    for script, extra in (('train_agent.py', ('--iterations', '2')), ('final_gnn.py', ('--max-epochs', '2'))):
        proc = run_stage(tmp_path, script, *extra)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        if script == 'train_agent.py':
            assert 'training ended within the STOP warmup' in proc.stdout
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

    # A variant agent (PPO batch-size ablation: rl.variant) without a final GNN, in lam0.02_bs8/
    proc = run_stage(tmp_path, 'train_agent.py', lam, 'rl.variant=bs8', 'rl.ppo.subjects_per_iter=8',
                     'rl.ppo.patience=4', 'rl.ppo.seed=1', warm, '--iterations', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    variant_metrics = json.loads((base / 'lam0.02_bs8' / 'agent' / 'metrics.json').read_text())
    assert variant_metrics['variant'] == 'bs8' and variant_metrics['ppo_batch'] == 8
    assert variant_metrics['episodes'] == 8 * variant_metrics['iterations_run']
    assert variant_metrics['ppo_seed'] == 1

    # A v3-style agent (z-only policy, no warmup) that stops at once: it must still load from its own saved config
    # under the v4 default config, and --skip-if-keep-all skips its final GNN
    proc = run_stage(tmp_path, 'train_agent.py', lam, 'rl.variant=v3z', 'rl.policy.edge_features=[z]',
                     'rl.ppo.stop_warmup_iters=0', 'rl.policy.init_stop_prob=0.999', '--iterations', '1')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    v3z = json.loads((base / 'lam0.02_v3z' / 'agent' / 'metrics.json').read_text())
    assert v3z['edge_features'] == 'z' and v3z['val_keep_frac_mean'] == 1.0
    proc = run_stage(tmp_path, 'final_gnn.py', lam, 'rl.variant=v3z', '--max-epochs', '1', '--skip-if-keep-all')
    assert proc.returncode == 0 and 'agent keeps every edge' in proc.stdout, proc.stdout + proc.stderr
    assert not (base / 'lam0.02_v3z' / 'final' / 'metrics.json').exists()

    # Fixed keep (rl.fixed_keep = 0.8, no STOP action): every subject keeps 168 of 210 edges; no STOP warmup
    keep80 = ('rl.sparsity_lambda=0', 'rl.fixed_keep=0.8', 'rl.variant=keep80')
    proc = run_stage(tmp_path, 'train_agent.py', *keep80, '--iterations', '2')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    fixed = json.loads((base / 'lam0_keep80' / 'agent' / 'metrics.json').read_text())
    assert fixed['fixed_keep'] == 0.8 and fixed['stop_warmup_iters'] == 0 and fixed['best_iteration'] >= 1
    assert fixed['val_keep_frac_mean'] == pytest.approx(0.8) and fixed['val_keep_frac_sd'] == 0.0
    assert pd.read_csv(base / 'lam0_keep80' / 'agent' / 'log.csv')['keep_frac_mean'].to_numpy() == pytest.approx(0.8)
    proc = run_stage(tmp_path, 'final_gnn.py', *keep80, '--max-epochs', '1', '--no-summary')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (np.load(base / 'lam0_keep80' / 'final' / 'stopped_masks_test.npy').sum(1) == 168).all()
    assert json.loads((base / 'lam0_keep80' / 'final' / 'metrics.json').read_text())['fixed_keep'] == pytest.approx(0.8)

    # Median greedy STOP rule on the existing lam0.02 agent: final GNN in lam0.02_median/final, no new agent
    median = (lam, 'rl.variant=median', 'rl.agent_variant=main', 'rl.greedy_stop=median')
    proc = run_stage(tmp_path, 'final_gnn.py', *median, '--max-epochs', '1', '--no-summary')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    med = json.loads((base / 'lam0.02_median' / 'final' / 'metrics.json').read_text())
    assert med['greedy_stop'] == 'median' and med['variant'] == 'median' and med['agent_variant'] is None
    assert med['agent_minutes'] == pytest.approx(json.loads((agent / 'timing.json').read_text())['total_minutes'])
    assert not (base / 'lam0.02_median' / 'agent').exists()

    cfg = load_config(os.path.join(ROOT, 'configs', 'rl.yaml'), [f'paths.output_dir={tmp_path / "out"}'])
    assert agent_runs(cfg, 'FC21', 'GF') == [(0.0, None), (0.0, 'keep80'), (0.02, None), (0.02, 'bs8'),
                                             (0.02, 'median'), (0.02, 'v3z')]
    assert lambda_runs(cfg, 'FC21', 'GF') == [0.0, 0.02]

    # Removal-order diagnostic on every finished agent, then the summary (agent tables and curves)
    proc = run_stage(tmp_path, 'diagnose_removal.py')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    quality = pd.read_csv(summary / 'removal_quality_FC21_GF.csv')
    orders = {'weak_fc_first', 'random', 'agent_lam0', 'agent_lam0_keep80', 'agent_lam0.02', 'agent_lam0.02_bs8',
              'agent_lam0.02_v3z'}   # lam0.02_median has no agent of its own
    assert set(quality['order']) == orders
    for (split, order), g in quality.groupby(['split', 'order']):
        assert g['level'].tolist() == list(range(21)), (split, order)
        assert g['keep_frac'].iloc[0] == 1.0 and g['keep_frac'].iloc[-1] == 0.0
        assert g['delta_mse'].iloc[0] == 0.0
    # Every order starts from the full graph and ends at the empty graph: same predictions there
    for level in (0, 20):
        assert quality[(quality['split'] == 'val') & (quality['level'] == level)]['mse'].nunique() == 1
    agent_rows = quality[quality['order'].str.startswith('agent_') & (quality['level'] < 20)]
    assert agent_rows['p_stop_mean'].between(0, 1).all()
    p_fixed = quality[(quality['order'] == 'agent_lam0_keep80') & (quality['split'] == 'val')].set_index('level')
    assert (p_fixed.loc[:3, 'p_stop_mean'] == 0).all() and (p_fixed.loc[4:19, 'p_stop_mean'] == 1).all()
    assert quality.loc[~quality['order'].str.startswith('agent_'), 'p_stop_mean'].isna().all()
    objective = pd.read_csv(summary / 'removal_objective_FC21_GF.csv')
    assert len(objective) == 5 * 3 and set(objective['order']) == {'agent', 'weak_fc_first', 'random'}
    assert set(objective['agent_greedy_stop']) == {'threshold'}
    rules = pd.read_csv(summary / 'greedy_rules_FC21_GF.csv')
    assert len(rules) == 5 * 2 * 2 and set(rules['rule']) == {'threshold', 'median'}
    keep_all = objective.drop_duplicates('run').set_index('run')['val_keep_all_mse']
    val_rules = rules[rules['split'] == 'val']
    assert val_rules['gain_vs_keep_all'].to_numpy() == pytest.approx(
        (val_rules['objective'] - val_rules['run'].map(keep_all)).to_numpy(), abs=1e-5)
    r80 = rules[rules['run'] == 'lam0_keep80']
    assert r80['keep_frac_mean'].to_numpy() == pytest.approx(0.8) and (r80['fixed_keep'] == 0.8).all()
    v3z_rules = rules[rules['run'] == 'lam0.02_v3z']   # P(STOP) ≈ 0.999 at step 0: both rules keep everything
    assert (v3z_rules['keep_all_frac'] == 1.0).all()
    # The median rule on lam0.02 matches the median-rule final GNN's frozen-predictor result on val
    m = rules[(rules['run'] == 'lam0.02') & (rules['rule'] == 'median') & (rules['split'] == 'val')].iloc[0]
    assert m['keep_frac_mean'] == pytest.approx(med['predictor_val_keep_frac_mean'], abs=1e-6)
    fk = pd.read_csv(summary / 'fixed_keep_FC21_GF.csv')
    assert set(fk['run']) == {'lam0_keep80'} and len(fk) == 2 * 3 and (fk['level'] == 4).all()
    assert fk['keep_frac'].to_numpy() == pytest.approx(0.8)
    assert (fk.loc[fk['order'] == 'weak_fc_first', 'r2_minus_weak_fc_first'] == 0).all()
    assert (objective['val_gain_vs_keep_all'] <= 1e-9).all()   # level 0 (keep all) is always a candidate
    assert (summary / 'removal_quality_FC21_GF.png').exists()
    importance = pd.read_csv(summary / 'feature_importance_FC21_GF.csv')
    by_run = importance.groupby('run')['feature'].apply(list).to_dict()
    assert by_run == {'lam0': FEATURES, 'lam0_keep80': FEATURES, 'lam0.02': FEATURES, 'lam0.02_bs8': FEATURES,
                      'lam0.02_v3z': ['z']}
    assert importance['auc_drop'].to_numpy() == pytest.approx((importance['auc'] - importance['auc_permuted'])
                                                              .to_numpy())
    assert importance[['auc', 'auc_permuted']].notna().all().all()
    assert importance[['p_stop0', 'p_stop0_permuted']].stack().between(0, 1).all()
    # The intact AUC is the agent's own forced path: mean val R² over levels 1..19 of removal_quality
    own = quality[(quality['split'] == 'val') & (quality['order'] == 'agent_lam0.02') & quality['level'].between(1, 19)]
    assert importance.loc[importance['run'] == 'lam0.02', 'auc'].iloc[0] == pytest.approx(own['r2'].mean(), abs=1e-6)
    # Similarity to top-K (2026-12-09): forced levels 1..19 per run and split, plus the agent's own greedy masks
    sim = pd.read_csv(summary / 'topk_similarity_FC21_GF.csv')
    assert set(sim['run']) == {'random', 'lam0', 'lam0_keep80', 'lam0.02', 'lam0.02_bs8', 'lam0.02_v3z'}
    forced = sim[sim['scope'] == 'forced']
    for (run, split), g in forced.groupby(['run', 'split']):
        assert sorted(g['level']) == list(range(1, 20)), (run, split)
    # forced keep levels follow the schedule, the same for the agents and the random order
    keep_by_level = forced.groupby('level')['keep_frac'].nunique()
    assert (keep_by_level == 1).all()
    greedy_rows = sim[sim['scope'] == 'greedy']
    assert len(greedy_rows) == 5 * 2 and set(greedy_rows['greedy_stop']) == {'threshold'}
    k80 = greedy_rows[greedy_rows['run'] == 'lam0_keep80']
    assert k80['keep_frac'].to_numpy() == pytest.approx(0.8)
    # the agent's greedy keep matches greedy_rules (same rule, same masks)
    g = rules[(rules['run'] == 'lam0_keep80') & (rules['rule'] == 'threshold')].set_index('split')['keep_frac_mean']
    assert k80.set_index('split')['keep_frac'].to_dict() == pytest.approx(g.to_dict(), abs=1e-6)
    rand = forced[forced['run'] == 'random']
    assert rand['excess_top_fc'].abs().max() < 0.15   # random order: no closer to top-K than chance
    for col in ('excess_top_fc', 'excess_top_z', 'excess_shared'):
        assert forced[col].between(-1.0001, 1.0001).all(), col
    assert forced[['pairwise_jaccard_agent', 'pairwise_jaccard_top_fc']].stack().between(0, 1).all()
    assert sim.loc[sim['run'] != 'random', 'spearman_removal_vs_absfc_mean'].between(-1, 1).all()
    assert (summary / 'topk_similarity_FC21_GF.png').exists()

    proc = subprocess.run([sys.executable, os.path.join(ROOT, 'rl', 'summarize.py'), '--config',
                           os.path.join(ROOT, 'configs', 'rl.yaml'), '--set', f'paths.output_dir={tmp_path / "out"}',
                           f'paths.export_dir={tmp_path / "export"}', f'paths.region_dir={os.path.join(ROOT, "region_names")}',
                           f'paths.topk_results={tmp_path / "topk.csv"}'], capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    runs = pd.read_csv(summary / 'agent_runs_FC21_GF.csv')
    assert runs['run'].tolist() == ['lam0', 'lam0_keep80', 'lam0.02', 'lam0.02_bs8', 'lam0.02_v3z']
    assert runs.set_index('run')['fixed_keep'].fillna(-1).to_dict() == {'lam0': -1, 'lam0_keep80': 0.8, 'lam0.02': -1,
                                                                         'lam0.02_bs8': -1, 'lam0.02_v3z': -1}
    assert set(runs['greedy_stop']) == {'threshold'}
    assert runs.set_index('run').loc['lam0.02_bs8', 'ppo_batch'] == 8
    assert runs.set_index('run')['ppo_seed'].to_dict() == {'lam0': 0, 'lam0_keep80': 0, 'lam0.02': 0, 'lam0.02_bs8': 1,
                                                           'lam0.02_v3z': 0}
    assert runs.set_index('run')['edge_features'].to_dict()['lam0.02_v3z'] == 'z'
    assert runs.set_index('run')['stop_warmup_iters'].to_dict() == {'lam0': 30, 'lam0_keep80': 0, 'lam0.02': 1,
                                                                     'lam0.02_bs8': 1, 'lam0.02_v3z': 0}
    assert runs.set_index('run').loc['lam0.02', 'ppo_batch'] == 32   # from the agent's config.yaml snapshot
    assert (runs['episodes_k'] == runs['iterations_run'] * runs['ppo_batch'] / 1000).all()
    assert (summary / 'agent_runs_FC21_GF.png').exists() and (summary / 'agent_curves_FC21_GF.png').exists()
    curves = pd.read_csv(summary / 'agent_curves_FC21_GF.csv')
    assert set(curves['run']) == {'lam0', 'lam0_keep80', 'lam0.02', 'lam0.02_bs8', 'lam0.02_v3z'}
    assert {'p_stop_t0', 'val_objective', 'episodes_k'} <= set(curves.columns)
    rl_results = pd.read_csv(summary / 'rl_results.csv').fillna({'variant': ''})
    assert sorted(zip(rl_results['sparsity_lambda'], rl_results['variant'])) == [
        (0.0, ''), (0.0, 'keep80'), (0.02, ''), (0.02, 'median')]   # no final for bs8 / v3z
    assert 'lam0.02_bs8' in set(pd.read_csv(summary / 'timing.csv').fillna('')
                                .apply(lambda r: run_tag(r['sparsity_lambda'], r['variant'] or None), axis=1))
    files = sorted(str(p.relative_to(exported)) for p in exported.rglob('*') if p.is_file())
    for f in ('removal_quality_FC21_GF.csv', 'removal_objective_FC21_GF.csv', 'greedy_rules_FC21_GF.csv',
              'fixed_keep_FC21_GF.csv', 'agent_runs_FC21_GF.csv',
              'agent_curves_FC21_GF.csv', 'feature_importance_FC21_GF.csv', 'topk_similarity_FC21_GF.csv'):
        assert f'summary/{f}' in files, files
    for f in files:
        if f.endswith('.csv'):
            check_table(pd.read_csv(exported / f), f)   # the exporter's participant-data guard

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
