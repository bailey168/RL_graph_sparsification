"""Times one training epoch (train + val pass) per loader and batch size, with peak GPU memory. Not collected by pytest.

python tests/bench_training.py [--device cuda] [--subjects 20000] [--batch-size 512] [--keep 1.0]
FC180 batch size (model block from the FC180 config, tensor loader only):
python tests/bench_training.py --device cuda --fc FC180 --models gatv2 --loaders tensor --keep 1.0 --subjects 28000 \
    --batch-size 16 32 64 --epochs 1 --config configs/topk_gat_fc180.yaml
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated", category=FutureWarning)

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config
from common.data import parse_region_map
from common.graphs import build_graphs
from common.loader import GraphTensors
from common.models import build_model
from common.train import eval_loss, get_optimizer_params, train_epoch
from topk.run_sweep import make_loaders, stage_graphs
from topk.sparsify import topk_edge_indices

REGION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'region_names')
FC = {'FC21': ('FC21_regions.txt', 21), 'FC55': ('FC55_regions.txt', 55), 'FC180': ('FC180_regions.txt', 180)}
MODEL = {'embedding_dim': 16, 'hidden_channels': 64, 'gnn_num_layers': 3, 'classifier_hidden_dims': [32, 16],
         'node_dropout': 0.3, 'edge_dropout': 0.1, 'classifier_dropout': 0.3, 'pooling': 'attention',
         'include_demo': True, 'demo_embed_dim': 8, 'heads': 4}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--subjects', type=int, default=20000)
    p.add_argument('--batch-size', type=int, nargs='+', default=[512])
    p.add_argument('--keep', type=float, default=1.0)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--fc', nargs='+', default=['FC21', 'FC55'], choices=list(FC))
    p.add_argument('--models', nargs='+', default=['gatv2', 'gcn'])
    p.add_argument('--loaders', nargs='+', default=['pyg', 'tensor'], choices=['pyg', 'tensor'])
    p.add_argument('--config', help="take the model block from this config (e.g. configs/topk_gat_fc180.yaml)")
    args = p.parse_args()
    device = torch.device(args.device)
    model_cfg = load_config(args.config)['model'] if args.config else MODEL
    rng = np.random.default_rng(0)
    n_train, n_val = int(args.subjects * 0.7), int(args.subjects * 0.15)

    for fc in args.fc:
        regions, num_nodes = FC[fc]
        _, edge_list, _ = parse_region_map(os.path.join(REGION_DIR, regions))
        X = rng.normal(0, 0.5, size=(n_train + n_val, len(edge_list))).astype(np.float32)
        demo = rng.normal(size=(len(X), 5)).astype(np.float32)
        y = rng.normal(size=len(X)).astype(np.float32)
        top_idx = topk_edge_indices(np.abs(X), args.keep)
        parts = {'train': slice(0, n_train), 'val': slice(n_train, None), 'test': slice(n_train, n_train + 1)}
        for kind in args.models:
            fmt = 'gcn_norm' if kind == 'gcn' else 'edge_attr'
            for loader in args.loaders:
                t0 = time.perf_counter()
                if loader == 'pyg':   # one Data object per subject (lots of RAM for FC180)
                    full = build_graphs(X, top_idx, demo, y, np.arange(len(X)), edge_list, num_nodes, 1.0,
                                        graph_format=fmt)
                    staged = stage_graphs({k: full[sl] for k, sl in parts.items()}, {'loader': 'pyg'}, device)
                else:                 # what topk/run_sweep.py does (GraphTensors.from_arrays)
                    staged = {k: GraphTensors.from_arrays(X[sl], top_idx[sl], demo[sl], y[sl],
                                                          np.arange(len(X))[sl], edge_list, num_nodes, 1.0, fmt,
                                                          device)
                              for k, sl in parts.items()}
                stage_s = time.perf_counter() - t0
                for batch_size in args.batch_size:
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    try:
                        loaders = make_loaders(staged, batch_size, 0, torch.Generator().manual_seed(0))
                        model = build_model({**model_cfg, 'type': kind}, num_nodes, 5).to(device)
                        opt = torch.optim.AdamW(get_optimizer_params(model, 0.01), lr=1e-3)
                        crit = nn.MSELoss()
                        train_epoch(model, loaders['train'], opt, crit, device)   # warmup
                        if device.type == 'cuda':
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        for _ in range(args.epochs):
                            train_epoch(model, loaders['train'], opt, crit, device)
                            eval_loss(model, loaders['val'], crit, device)
                        sec = (time.perf_counter() - t0) / args.epochs
                        peak = (f", peak GPU {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB"
                                if device.type == 'cuda' else '')
                        print(f"{fc} {kind:5s} keep={args.keep} {loader:6s} batch={batch_size}: {sec:.1f} s/epoch"
                              f"{peak} (staging {stage_s:.1f} s, once per run)", flush=True)
                    except torch.cuda.OutOfMemoryError:
                        print(f"{fc} {kind:5s} keep={args.keep} {loader:6s} batch={batch_size}: out of GPU memory",
                              flush=True)
                    finally:
                        model = loaders = opt = None
                del staged


if __name__ == '__main__':
    main()
