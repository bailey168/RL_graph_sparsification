"""End-to-end smoke test of topk/run_sweep.py with the FC180 configs on a small synthetic Parquet table."""
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_fc180_support import fake_table

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 60


def run_sweep(tmp_path, config, out):
    cmd = [sys.executable, os.path.join(ROOT, 'topk', 'run_sweep.py'),
           '--config', os.path.join(ROOT, 'configs', config),
           '--fc', 'FC180', '--tests', 'GF', '--keep', '1.0', '0.2', '--seeds', '0', '--max-epochs', '2',
           '--set', f'paths.data_dir={tmp_path / "data"}', f'paths.output_dir={tmp_path / out}',
           f'paths.export_dir={tmp_path / "export"}', f'paths.region_dir={os.path.join(ROOT, "region_names")}',
           'split.use_eid_file=false', 'training.batch_size=16', 'training.collapse_retry.max_retries=0',
           'model.embedding_dim=8', 'model.hidden_channels=8', 'model.heads=1', 'model.gnn_num_layers=2']
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


@pytest.mark.parametrize('config,out,node_stats', [('topk_gat_fc180.yaml', 'plain', False),
                                                    ('topk_gat_fc180_stats.yaml', 'stats', True)])
def test_fc180_sweep(tmp_path, config, out, node_stats):
    (tmp_path / 'data').mkdir()
    fake_table(N).to_parquet(tmp_path / 'data' / 'combined_data_GF_no_outliers.parquet', index=False)
    proc = run_sweep(tmp_path, config, out)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert 'combined_data_GF_no_outliers.parquet' in proc.stdout

    results = pd.read_csv(tmp_path / out / 'results.csv')
    assert len(results) == 2 and set(results['fc']) == {'FC180'}
    assert (results['num_edges'] == 16110).all()
    assert set(results['k_edges']) == {16110, 3222}
    assert (results[['n_train', 'n_val', 'n_test']].sum(axis=1) == N).all()
    assert not (tmp_path / out / 'failures.csv').exists()

    pre = joblib.load(tmp_path / out / 'FC180' / 'GF' / 'preprocessors_seed0.pkl')
    assert ('node' in pre) == node_stats
    numeric = dict((name, cols) for name, _, cols in pre['demo'].transformers_)['num']
    assert ('FC180_global_mean' in numeric) == node_stats      # the stats config also adds the global mean
    run_dir = tmp_path / out / 'FC180' / 'GF' / 'personal' / 'keep020' / 'seed0'
    assert np.load(run_dir / 'edge_retention.npy').shape == (16110,)
    keys = torch.load(run_dir / 'model.pt', map_location='cpu').keys()
    assert any(k.startswith('node_stat_proj') for k in keys) == node_stats
