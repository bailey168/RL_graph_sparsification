# Plan: Top-K FC graph sparsification baseline with a fixed GCN (FC21 / FC55)

## Context
The ECE1508 project will train an RL agent (discrete SAC) that decides, edge by edge, which FC edges each subject keeps, with the goal of better cognitive prediction. Before that, we need the **non-RL baseline the proposal names: edge-weight thresholding**. For each subject we keep the top K% of edges by |FC|, train a fixed and configurable GCN, and measure how prediction changes with sparsity. We run this for all 4 cognitive tests (GF, DSST, PAL, TMT) on both FC representations.

The code is new, lives at the repo root, and takes ideas from `others/` without changing it. The most relevant references are:
- `others/gnn_training_pipeline/GNN_all_scaling_law_optuna_nocv.ipynb`: newest pipeline (CSV → 70/15/15 split → train-only scalers → in-memory PyG graphs → AdamW + warmup/cosine + early stopping)
- `others/process_graph_pipeline/csv_to_graph.py`: `parse_region_map`, per-subject top-k
- `others/gnn/architectures_normal.py`: model skeleton (node-ID embedding → conv stack → attentional pooling → demographics projection → MLP head, Kaiming init)
- `others/gnn_training_pipeline/util/{reproducibility,early_stopping}.py`, `metrics.py` (`calc_r2_corr`)

Step 0 of implementation: copy this plan to `PLAN.md` at the repo root (the user asked for the working plan to live there) and keep it updated as decisions change.

## Decisions (agreed)
| Topic | Decision |
|---|---|
| Naming | **FC21** = UKB FC25 (21 nodes, 210 edges, CSV columns `FC25 (ICa-ICb)`); **FC55** = UKB FC100 (55 nodes, 1485 edges, columns `FC100 (...)`). New names are used everywhere in our code and outputs. The CSV column strings are left unchanged. |
| Data | `/scratch/bng/cartbind/data/UKB_new_data/combined_data_no_outliers/combined_data_{TEST}_no_outliers.csv` (edges, demographics and target in one file). Optional EID list `.../MIND_models/scaling_law_splits/{TEST}/{TEST}_all_eids.txt`. All paths set in YAML. |
| Targets | GF `p20016_i2`, PAL `p20197_i2`, DSST `p23324_i2`, TMT `p6350_i2` |
| Split | 70/15/15 train/val/test via `train_test_split`, as in the notebook. **Per-seed split (2026-11-10):** split seed = training seed (`split.per_seed: true`), and each seed's split is shared by every keep level, mask and FC type. Split EIDs are saved to `splits/seed{s}/`. **The RL stage uses the seed-0 split.** Missing values raise an error (notebook behaviour). |
| Sparsification | Two masks are compared (`sweep.masks`). **personal**: each subject keeps `k = max(1, floor(p·E))` edges (`k = 0` at keep 0.0, which leaves self-loops only: the demographics-only reference) with the largest **\|raw FC\|** (`np.argpartition`). **shared** (added 2026-10-31): one set of k edges from the train split, applied to every subject. Edges are ranked by **frequency**: how often an edge is in a train subject's personal top-K, with ties broken by mean \|FC\|. One rule per mask, no ranking options (simplified 2026-11-01). |
| Edge value | **Group z-score** of each edge (`edge_value: standardized`, changed 2026-10-31). A `StandardScaler` per edge is fit on the **pre-sparsified** train edges, then applied to all splits. Selection always ranks by raw \|FC\|. Setting `edge_value: raw` still works but is no longer a baseline we run. |
| Self-loops | Kept, with `self_loop_weight` (default 1.0) |
| GCN normalization | Signed symmetric normalization precomputed per graph: `deg_i = s + Σ_j \|w_ij\|`, `ŵ_ij = w_ij / sqrt(deg_i·deg_j)` (self-loop gets `s/deg_i`). Passed as `edge_weight` to `GCNConv(normalize=False, add_self_loops=False)`. Degrees stay positive and signs are kept. |
| Node features | Learned node-ID embedding `nn.Embedding(num_nodes, embedding_dim)` |
| Demographics | `include_demo: true` by default (age, head motion → StandardScaler; sex, assessment centre → OneHot), fit on train |
| Target scaling | StandardScaler on train. Metrics reported on the original scale. |
| Sweep | keep ∈ {0.0, 0.1, …, 1.0} (11 levels), seeds 0–9. Shared is skipped at 0.0 and 1.0, where it gives the same graphs as personal → 10 × (9×2 + 2) × 4 tests × 2 FC = **1,600 runs** (2026-11-10; was 1 seed, 160 runs). All of these are configurable. |
| Format | Python package + YAML config + CLI runner |

## File layout (all new, at repo root; nothing added to `others/`)
```
PLAN.md
requirements.txt                 # torch, torch_geometric, numpy, pandas, scikit-learn, pyyaml, joblib, matplotlib, tqdm
configs/topk.yaml
region_names/                    # copied from others/region_names, renamed (contents unchanged)
  FC21_regions.txt  FC21_network_groupings.json   # ← FC25_*
  FC55_regions.txt  FC55_network_groupings.json   # ← FC100_*
common/          # shared by every sparsification method (top-K now, RL later)
  __init__.py
  config.py      # load_config(path, overrides) -> dict; FC_TYPES / TARGETS maps
  data.py        # parse_region_map, load_subject_table, make_split, fit_preprocessors
  graphs.py      # signed_gcn_norm(...), build_graphs(...) -> list[Data]
  models.py      # GCNNet, GATv2Net (model.type), build_model, graph_format
  train.py       # train_epoch, evaluate, fit (early stopping, scheduler), get_optimizer_params
  utils.py       # set_deterministic_training, calc_r2_corr, EarlyStopping (adapted from others/)
topk/            # top-K edge-weight thresholding baseline
  __init__.py
  sparsify.py    # topk_edge_indices(scores, keep_frac) -> (N,k) idx   [plug point for the RL agent later]; shared_edge_indices, tile_mask
  run_sweep.py   # CLI over FC types × tests × keep levels × seeds
  summarize.py   # aggregate results.csv → table + R²-vs-keep% plots
tests/
  test_graphs.py        # shared: region maps, normalization, graph structure, model forward
  test_topk.py          # top-K selection
  test_topk_pipeline.py # end-to-end top-K sweep on a synthetic CSV (outputs, resume/skip)
```

## Component details

**config (`configs/topk.yaml`)**
```yaml
paths: {data_dir: ..., eid_dir: ..., region_dir: region_names, output_dir: outputs/topk}
fc_types:  {FC21: {regions_file: FC21_regions.txt, num_nodes: 21},
            FC55: {regions_file: FC55_regions.txt, num_nodes: 55}}
tests:     {GF: p20016_i2, PAL: p20197_i2, DSST: p23324_i2, TMT: p6350_i2}
demographics: {numeric: [p21003_i2, p25741_i2], categorical: [p31, p54_i2]}
split:     {val_frac: 0.15, test_frac: 0.15, seed: 42, use_eid_file: true}
graph:     {edge_value: standardized, self_loop_weight: 1.0}
sweep:     {keep_fracs: [0.1, 0.2, ..., 1.0], seeds: [42], masks: [personal, shared]}
model:     {embedding_dim: 32, hidden_channels: 64, gnn_num_layers: 2,
            classifier_hidden_dims: [32], node_dropout: 0.3, classifier_dropout: 0.3,
            pooling: attention, include_demo: true, demo_embed_dim: 8}
training:  {batch_size: 512, max_epochs: 200, lr: 0.005, weight_decay: 0.01,
            warmup_epochs: 10, early_stop_patience: 15, early_stop_min_delta: 0.0,
            compile: false, num_workers: 0}
```
The CLI can override any key (e.g. `--set training.lr=0.001`).

**data.py**
- `parse_region_map` is adapted from `others/process_graph_pipeline/csv_to_graph.py`. It returns `node_names`, `edge_list (E×2)`, and `columns` in the order of the file.
- `load_subject_table(test, fc_type, cfg)` reads the CSV (indexed by `eid`), optionally filters to the EID file, and checks for NaNs. It returns `X_raw (N×E float32)`, `X_demo_df`, `y`, `eids`.
- `make_split(eids, cfg)` returns train/val/test indices and writes `outputs/topk/splits/{TEST}_{train,val,test}_eids.txt`. The split depends only on the cognitive test, so FC21 and FC55 share it.
- `fit_preprocessors(...)` fits the demographics `ColumnTransformer`, the target `StandardScaler` and, only when needed, an edge `StandardScaler`, all on train. It saves them with joblib.

**topk/sparsify.py**: `topk_edge_indices(scores, keep_frac)`, where `scores = |raw X|`. When `keep_frac == 1.0` it returns all indices. The interface is a per-subject edge selection, so the RL agent can later supply its own selections in the same shape.

**graphs.py**
- `signed_gcn_norm(src, dst, w, num_nodes, s)` → `edge_index` (both directions plus self-loops) and normalized `edge_weight`, as defined in the decisions table.
- `build_graphs(X_val, top_idx, demo, y, eids, edge_list, num_nodes, cfg)` builds a list of `Data(x=arange(num_nodes), edge_index, edge_weight, demographics (1×D), y, eid)` Which edges were kept is not stored on each `Data` (to save memory); `edge_retention.npy` is computed from `top_idx` instead. The list is built in memory like the notebook's `BrainGraphDataset`, once per (FC, test, keep) and freed afterwards.

**models.py `GCNNet`** mirrors `GATv2ConvNet` from `others/gnn/architectures_normal.py`:
- node embedding (normal init, std=0.02)
- `gnn_num_layers` × `GCNConv(normalize=False, add_self_loops=False)`, each followed by BatchNorm → ELU → dropout except the last layer
- pooling: `AttentionalAggregation` by default, or mean
- concatenate `demo_projection(demographics)` when `include_demo`
- MLP head over `classifier_hidden_dims` (Linear → BN → ELU → Dropout) → `out_dim=1`
- Kaiming init on the custom Linear layers
- `forward(data)` uses `data.edge_weight`

**train.py** follows the notebook:
- AdamW with no weight decay on bias and norm parameters (`get_optimizer_params`)
- `LinearLR(start_factor=0.01, warmup_epochs)` → `CosineAnnealingLR`, combined with `SequentialLR`
- MSE loss on the scaled target
- early stopping on **val MSE** (patience 15), keeping the best `state_dict` on the CPU and restoring it at the end
- NaN or inf loss aborts the run and logs it as failed
- `evaluate()` inverse-transforms predictions and reports R², R²-corr, MAE and RMSE on train, val and test

**topk/run_sweep.py**
- CLI: `--config`, `--fc FC21 FC55`, `--tests GF PAL DSST TMT`, `--keep ...`, `--seeds ...`, `--max-subjects N` (for smoke tests), `--max-epochs`, `--overwrite`, `--set k=v`.
- Loop order: test → load the CSV once → FC type → preprocess once → keep level → seed.
- Each run writes to `outputs/topk/{FC}/{TEST}/{mask}/keep{pp}/seed{s}/` (shared runs also write `shared_edges.npy`):
  - `metrics.json`, `config.yaml` snapshot, `losses.csv` (train and val per epoch), `test_predictions.csv` (eid, actual, predicted), `model.pt` (state_dict)
  - `edge_retention.npy`: fraction of training subjects that kept each edge, for interpretability
- Each run appends one row to `outputs/topk/results.csv`: fc, test, keep_frac, k_edges, seed, n_train/val/test, best_epoch, epochs_run, train/val/test R², R²-corr, MAE, RMSE, minutes.
- Runs that already have `metrics.json` are skipped unless `--overwrite` is passed, so the sweep can resume.

**topk/summarize.py** reads `results.csv` and produces a pivot table (test R² by keep% per FC and test) and a 2×2 figure (one panel per test, R² vs keep%; colour = FC, solid = personal, dashed = shared), saved under `{paths.output_dir}/summary/`. It reads `paths.output_dir` from `--config` (default `configs/topk.yaml`, with `--set` overrides like `run_sweep.py`); `--results` / `--out-dir` still override.

## Verification
1. `pytest tests/test_graphs.py tests/test_topk.py` (local, synthetic data). The test checks:
   - the right number of edges is kept per subject (`k` undirected ⇒ `2k` directed + `num_nodes` self-loops)
   - kept edges have the largest |w|
   - signs are preserved
   - the edge set is symmetric
   - all normalized weights are finite, including for nodes that become isolated
   - `keep=1.0` gives the full graph
   - the GCNNet forward pass on a batch has output shape `(B,)`
2. Smoke run on the cluster: `python topk/run_sweep.py --fc FC21 --tests GF --keep 0.1 1.0 --max-subjects 2000 --max-epochs 3`. Confirm that the outputs are written, the results row is appended, and a rerun skips the finished runs.
3. Full FC21 GF at keep 1.0: check that test R² is in the same range as earlier GNN results for GF (a sanity check, not an exact match, since the architecture differs).
4. Full sweep (160 runs), then `topk/summarize.py` for the R²-vs-sparsity curves.

## Notes / risks
- Memory: FC55 at keep 1.0 holds ~3,000 directed edges per graph; with ~65k subjects that is a few GB in memory. That's fine on the cluster. If it becomes a problem, switch to building graphs lazily in `Dataset.__getitem__` from `top_idx`.
- Raw FC magnitudes are small relative to `self_loop_weight=1`. If the GCN ignores neighbours, try a smaller `self_loop_weight` in the config (it's a single setting, not a tuning sweep).

## Status (2026-10-28)
- [x] Implemented: `configs/`, `region_names/` (FC21/FC55 copies), `common/`, `topk/`, `tests/`
- [x] `pytest tests` passes locally (11 tests, synthetic data, CPU)
- [x] Renamed `brainsparse/` → shared `common/` + method-specific `topk/` (scripts and `configs/default.yaml` → `topk/`, `configs/topk.yaml`; outputs → `outputs/topk/`), so future methods (RL) sit beside `topk/` and reuse `common/`
- [x] Fast inference path for the RL stage: `GCNNet.forward_dense(adj, demo)` + `graphs.dense_gcn_adj` (batched torch signed norm, (B,N,N)) + `common/infer.py:predict_dense`. Same weights/maths as `forward` (equivalence tests in `tests/test_graphs.py`). Keep data resident on the GPU and pass (B,E) masks; no `Data`/`Batch`. ELU kept (negligible cost). `tests/bench_inference.py`: 6–9× faster than build+collate+sparse fwd on CPU; GPU numbers TBD
- [ ] Smoke run on the cluster with real UKB data (Verification step 2)
- [x] Shared-mask option (2026-10-31), 25 tests pass
- [x] Single-seed sweep (160 runs, seed 42, fixed split). The curves were too noisy to interpret, which led to the multi-seed sweep below
- [x] Multi-seed code (2026-11-10), 23 tests pass
- [ ] Move the old seed-42 output folder aside by hand, then run the full 1,600-run sweep + `topk/summarize.py`
- [x] Optuna-tuned sweep code (2026-11-19, see below), 28 tests pass
- [x] Optuna scope narrowed to FC55 × {GF, DSST}, pooling fixed, edge dropout added, auto-summary (2026-11-19), 29 tests pass
- [ ] Optuna cluster smoke test, then the full 40-study run (summary is written automatically)
- [x] GATv2 model option + `configs/topk_gat_optuna.yaml` (2026-11-21, see below), 43 tests pass
- [x] `configs/topk_gat.yaml` (2026-11-22): fixed-architecture GATv2 sweep for `run_sweep.py` (`base: topk.yaml`, only `model.type: gatv2` + own output dir; lists the full `model:` / `training:` blocks explicitly, starting from the topk.yaml values, so the GAT architecture is edited in one place). No renames: `topk.yaml` / `topk_optuna.yaml` header comments now say they are the shared bases (GCN when run directly).
- [x] Fixed-sweep scope narrowed in `configs/topk.yaml` (2026-11-22, user edit): `sweep.tests: [GF, DSST]`, `sweep.masks: [personal]`, `keep_fracs` 0.0/0.2/…/1.0, GCN `edge_dropout: 0.3` (topk_gat.yaml keeps its own 0.0). `sweep.fc: [FC55]`. `run_sweep.py` now reads `sweep.fc` / `sweep.tests` like `run_optuna.py` (CLI still overrides). Tests: `test_topk_pipeline.py` passes `--fc FC21 FC55 --masks personal shared` explicitly; `test_tuning.py` no longer asserts base `edge_dropout == 0.0`. Not run locally (no env); run `pytest` on the cluster.
- [ ] GATv2 Optuna: cluster smoke test, then GF keep 1.0 (compare with the GCN study), then the full 40 studies
- [x] Faster training with identical results (2026-11-21, see below): device-resident tensor loader, cheaper epoch loop, file-locked CSV appends for parallel studies
- [ ] Speed check on a cluster GPU: `python tests/bench_training.py --device cuda`, then a 3-trial smoke study with `--set training.loader=pyg` vs the default, diffing trials.csv/metrics.json
- [x] Optuna default scope narrowed in `configs/topk_optuna.yaml` (keep_fracs 1.0/0.8/…/0.0, masks [personal]; 2026-11-21). Two stale tests fixed: `test_tuning.py` now only checks the sweep scope is valid, and the end-to-end Optuna test passes `--masks personal shared` explicitly so the shared path stays covered.

## Usage
```bash
pip install -r requirements.txt
pytest tests                                                      # local sanity checks
python topk/run_sweep.py --fc FC21 --tests GF --keep 0.1 1.0 --max-subjects 2000 --max-epochs 3   # smoke
python topk/run_sweep.py                                       # full sweep from configs/topk.yaml
python topk/run_sweep.py --set graph.self_loop_weight=0.5 paths.output_dir=outputs/topk_sl05          # variant
python topk/summarize.py                                       # mean ± SD + paired Δ tables/figures in {output_dir}/summary/
python topk/summarize.py --set paths.output_dir=outputs/topk_sl05                                    # summarize a variant
# Optuna-tuned sweep (one study per FC × test × mask × keep); defaults FC55 × {GF, DSST} from sweep.fc/sweep.tests
python topk/run_optuna.py --tests GF --keep 0.1 1.0 --max-subjects 2000 --n-trials 5 --max-epochs 5   # smoke
python topk/run_optuna.py --tests GF                           # one cluster job per test; resumable; summarizes at the end
python topk/summarize.py --config configs/topk_optuna.yaml     # re-summarize by hand (e.g. after parallel jobs)
# GATv2 instead of GCN: same scope and search space + heads, separate output dir (topk_gat_optuna)
python topk/run_optuna.py --config configs/topk_gat_optuna.yaml --tests GF --keep 0.0 1.0 --max-subjects 2000 --n-trials 3 --max-epochs 5   # smoke
python topk/run_optuna.py --config configs/topk_gat_optuna.yaml --tests GF --keep 1.0   # first real check vs GCN
python topk/run_sweep.py --config configs/topk_gat.yaml        # fixed-architecture GAT sweep (output topk_gat)
```

## Review (2026-11-21): new top-K/Optuna code vs old GAT notebook, no code changes
Question: why the Optuna top-K results show no clear R²-vs-keep pattern and are worse than the old GAT.
- **Matches the old notebook** (`GNN_all_scaling_law_optuna_nocv.ipynb`): 70/15/15 split, train-only scalers (edges z-scored before top-K), top-K by |raw FC| with `k = max(1, floor(p·E))` and z-values on the edges, AdamW with no decay on bias/norm, warmup + cosine, early stopping on val MSE, best-state restore. No bugs found.
- **Differs (likely cause of the gap):**
  1. Model: old = `GATv2ConvNet_Inject` (`edge_attr` enters the attention logits only, `residual=True`, GATv2 adds self-loops, demographics injected into node features between conv layers, no demographics at readout). New = `GCNConv` with signed sym-normalized z-scores *multiplying* messages and demographics concatenated at readout.
  2. Search space: old lr 1e-3–3e-2, hidden 32–128, embedding ≥ 32, 2–4 conv layers, 100 trials. New lr 1e-4–1e-2, hidden 16–256, embedding ≥ 8, 1–4 layers, 50 trials.
  3. The old "fewer edges → worse" impression came from `sparsity_percent` (0.3–1.0) being *one tuned hyperparameter inside a single study* (`GNN_all_scaling_law_optuna.ipynb`), which mixes keep level with the other params and with TPE sampling. It was not a controlled comparison. The notebooks have no saved outputs, so the old numbers can't be checked here.
- Suggested next checks (not done): Δ test R² vs keep 0.0 (if ≈ 0, the GCN isn't using FC); a ridge baseline on masked edges + demographics per keep level; a GATv2 option in `common/models.py` run through the same pipeline at keep 1.0 to separate the model's effect from the pipeline's.

## Change (2026-11-21): GATv2 model option + Optuna-tuned GATv2 sweep
Why: the review above found the model is the main difference from the old GAT notebook. GATv2 now runs through the same top-K + Optuna pipeline, so GCN and GAT are compared on identical splits, masks and search ranges.

| Topic | Decision |
|---|---|
| Architecture | `GATv2Net` in `common/models.py`: `GATv2ConvNet` from `others/gnn/architectures_normal.py` **without inject or jumping knowledge**. Node-ID embedding → `gnn_num_layers` × `GATv2Conv(edge_dim=1, residual=True, concat=False, heads=H, add_self_loops=True, fill_value='mean')` → BatchNorm → ELU → dropout (not after the last layer) → attention pooling → + demographics projection → MLP head. |
| Selection | `model.type: gcn \| gatv2` (default `gcn`). `build_model` dispatches on it, and `graph_format(model_cfg)` tells `build_graphs` which edge format to build. |
| Edge input | `graph_format='edge_attr'`: kept **z-scored** edge values as `edge_attr` (2k × 1), both directions, no self-loops, no GCN normalization. They enter the attention logits only. GATv2Conv adds self-loops whose attr is the mean incoming attr (0 for isolated nodes and everywhere at keep 0.0). `graph.self_loop_weight` is unused for GAT. |
| `edge_dropout` | GATv2 **attention dropout** (`GATv2Conv(dropout=...)`), as in the reference. Unlike GCN's DropEdge, it can also drop self-loop attention. |
| Search space | Inherited GCN space **plus** `model.heads` (pow2 1–4 → 2–16). No hidden-size constraint because heads are averaged. |
| RL dense path | Deferred: `GATv2Net` has no `forward_dense`, and `predict_dense` raises `NotImplementedError` for it. |
| Scope | `configs/topk_gat_optuna.yaml` (`base: topk_optuna.yaml`): same FC55 × {GF, DSST} × 20 masks/keeps = 40 studies, 50 trials, seed 0, output `/scratch/bng/cartbind/data/RL_outputs/topk_gat_optuna`. |

Files:
- `common/models.py`: shared `_GraphNet` base (embedding, norms, pooling, demographics, head, init, `_post_conv`, `_readout`); `GCNNet` and `GATv2Net` supply the conv layer. GCN parameter names, module order and initialization are unchanged: the state_dict at a fixed seed is bit-identical to the old code, so old `model.pt` files load.
- `common/graphs.py`: `build_graphs(..., graph_format='gcn_norm' | 'edge_attr')`.
- `topk/run_sweep.py` / `run_optuna.py`: `build_split_graphs(..., graph_format)` is fed from `graph_format(cfg['model'])`, so the fixed sweep can also run GAT (`--set model.type=gatv2`).
- `configs/topk.yaml`: + `model.type: gcn`, `model.heads: 4`. New `configs/topk_gat_optuna.yaml`. `common/infer.py`: clear error for models without `forward_dense`.
- Tests: edge_attr graph structure (keep 0.0 → empty), GATv2 forward/backward (incl. keep 0.0), sensitivity to edge values, attention dropout off in eval, `build_model` dispatch, and an end-to-end GAT Optuna run (`tests/test_topk_optuna_pipeline.py::test_gat_optuna_sweep`). 43 tests pass.

## Change (2026-11-09): summarize.py reads paths from config
- `topk/summarize.py` now takes `--config` and `--set` and defaults `--results` to `{paths.output_dir}/results.csv` and `--out-dir` to `{paths.output_dir}/summary`. Previously it was hardcoded to `outputs/topk/`, which didn't match the config's output dir on scratch.

## Follow-up Q&A (2026-10-29), no code changes
- Demographic columns are listed in `configs/topk.yaml` (`demographics.numeric` / `categorical`) and read from the combined CSV. Nothing from `others/region_names` (demo_cols, col_renames data dictionary) needs to be copied.
- Targets are standardized on train only (`common/data.py`) and inverse-transformed before metrics (`common/train.py`).
- Within-subject FC normalization was considered and **declined**: no `graph.within_subject` option. Edges stay raw.

## Change (2026-10-31): group-standardized edge values
- Default switched to `graph.edge_value: standardized` in `configs/topk.yaml`. No code change was needed because `common/data.py:prepare_splits` already supported it. 18 tests pass.
- The scaler is fit on the dense train edges **before** top-K. That way one scaler serves every keep level, and dropped edges don't pull the mean and SD toward zero.
- Points to keep in mind:
  - The sign now means above or below the group mean, not positive or negative correlation.
  - An edge kept for having a large raw \|FC\| can have z ≈ 0, which makes it look the same as a dropped edge.
  - z-values are around 1 in size, much larger than raw FC, so neighbours carry more weight relative to `self_loop_weight=1`.
- The raw-value baseline was dropped at the user's request.
- RL stage: pass `prepared[split]['edge_vals']`, which holds the z-scores, to `predict_dense` and `dense_gcn_adj`, not `X_raw`.
- Shared mask added (see the Sparsification row). Why `frequency` is the default: it is the consensus of the personalized rule itself, so the comparison changes only whether the mask is personalized. `abs_mean` (|mean signed FC|) drops edges whose sign differs between subjects, which mixes sign consistency into the comparison. Averaging standardized edges is meaningless because every train mean is 0. At keep=1.0 both masks give the same graph and the same R², which serves as a sanity check.
- `prepare_splits` now also returns `rank_vals` (the signed ranking values). Run directories gained a `{mask}` level, and `results.csv` gained `mask` and `shared_score` columns. `summarize.py` treats old rows without `mask` as `personal`.

## Change (2026-11-01): one ranking rule per mask
- Removed `graph.rank_by` and `graph.shared_score`. **personal** always ranks by \|raw FC\|. **shared** always uses `frequency` (`shared_edge_indices(train_scores, keep_frac)`, which takes \|raw FC\|).
- Why \|raw FC\| for personal: it is the edge-weight thresholding baseline the proposal names. Ranking by \|z\| selects a subject's deviations from the group, which is a different idea and was incompatible with the shared mask anyway.
- Why `frequency` for shared: see the 2026-10-31 note. `mean_abs` picks nearly the same edges; `abs_mean` mixes sign consistency into the comparison.
- `prepare_splits` no longer returns `rank_vals`; `rank_scores` is always \|raw FC\|. The `shared_score` column was removed from `results.csv`, so move aside any existing `results.csv` written with that column before appending new runs (rows are appended without a header). 20 tests pass.

## Change (2026-11-10): multi-seed sweep with a split per seed
Why: the single-seed curves were jagged. Jumps between neighbouring keep levels (e.g. PAL FC21 shared 0.080 → 0.090 → 0.085) were as large as the effects of interest. The pipeline is deterministic (personal = shared at 100%), so this was training and sampling variance.
- **Seeds 0–9** for every config. The old seed-42 runs are not reused; the user moves the old output folder aside by hand before running (`paths.output_dir` is unchanged).
- **Split per seed** (`split.per_seed: true`). Error bars then cover both training randomness and which subjects are sampled. Within a seed all configs share the split, so comparisons stay paired. Preprocessors and the shared mask are refit per seed on that seed's train split. `split.seed` is still used for `--max-subjects` subsampling and as the split seed when `per_seed: false`.
- **Keep 0.0** added: `num_kept_edges` returns 0, so graphs have self-loops only (normalized weight 1). The graph branch gives the same vector for every subject, which makes the model effectively demographics-only. Fixed two k = 0 edge cases in `topk/sparsify.py`: `[:, -0:]` and `order[-0:]` would have selected every edge.
- **Shared skipped at 0.0 and 1.0** (`topk.sparsify.is_redundant`). `summarize.py` copies the personal rows into those points.
- `run_sweep.py` loop: test → CSV → split seed → FC → preprocess → (keep, mask, seed). Outputs: `splits/seed{s}/{TEST}_{split}_eids.txt`, `{FC}/{TEST}/preprocessors_seed{s}.pkl`. `results.csv` and `metrics.json` gained a `split_seed` column; run directories are unchanged.
- `summarize.py`:
  - `{metric}_vs_keep.png` shows the mean with **±1 SD error bars** across seeds, with personal and shared slightly x-offset.
  - New **paired Δ vs 100% kept**: per seed, the metric minus the personal keep-1.0 run on the same split, aggregated as mean ± SD (`{metric}_delta_vs_full.csv/.png`).
  - Prints a warning if any config has fewer seeds than the rest.
- Tests: keep-0 graphs, `is_redundant`, per-seed splits and skipping in the pipeline test (now `--seeds 0 1`), summarize run end-to-end, and a new `tests/test_summarize.py`.


## Change (2026-11-19): Optuna-tuned sweep (one tuned model per sparsity level)
Why: one fixed hyperparameter config can suit some keep levels better than others, which mixes that fit into the R²-vs-sparsity curve. Each sparsity level now gets its own hyperparameter search and one final model, and the 10-seed repeats are dropped for this run. The 10-seed sweep code and outputs are left as they were.

| Topic | Decision |
|---|---|
| Studies | One per (FC, test, mask, keep): 4 × 2 × (11 personal + 9 shared) = **160 studies**. Shared is still skipped at 0.0 and 1.0. |
| Trials | **100 per study**: TPE (`multivariate`, `group`, 10 random startup trials). Pruner is **off by default** (`optuna.pruner.enabled: false`, updated 2026-11-19): every trial trains to early stopping. Turn on with `--set optuna.pruner.enabled=true`, which uses Hyperband (`min_resource` 50, `reduction_factor` 2, `max_resource` = `max_epochs`). |
| Objective | Best val MSE (scaled target) from early stopping. Test metrics are stored as trial user attrs only and never used for selection. |
| Seed | **0** for the split, every trial's training and the sampler. The RL stage uses the same split. Trials differ only in their hyperparameters. Because the sampler seed is the same, every study starts with the same 10 random configs, which also makes studies easier to compare. |
| Final model | The best trial's weights, saved when the trial finishes. No retraining, unless the checkpoint on disk doesn't match `study.best_trial` after a crash; then that trial is retrained with the same seed. |
| Search space | (updated 2026-11-19) `hidden_channels` 16–256, `embedding_dim` 8–min(64, hidden) (`at_most: model.hidden_channels`, inclusive), `gnn_num_layers` 1–4, `classifier_hidden_dims` (1–3 strictly decreasing powers of 2, first layer ≤ hidden/2 via strict `below:`, last ≥ 4), `node_dropout` / `classifier_dropout` / `edge_dropout` 0–0.7, `demo_embed_dim` 2–8, `lr` 1e-4–1e-2 (log), `weight_decay` 1e-5–1e-1 (log). **Fixed:** `pooling` (attention), `self_loop_weight` (it interacts with sparsity), `batch_size`, `warmup_epochs`, `max_epochs`, patience, `edge_value`. |
| Output | `/scratch/bng/cartbind/data/RL_outputs/topk_optuna` |

Files:
- `common/tuning.py` (new, method-agnostic, for reuse by RL):
  - config-driven search space (`int`, `float`, `categorical`, `pow2`, `decreasing_pow2`; dynamic upper bounds `at_most:` inclusive / `below:` strict from an earlier key), `suggest_config` and `config_from_params`
  - `make_study` (one SQLite file per study, resumable), `remaining_trials`, `pruning_callback`, `is_new_best`
  - `save_study_outputs`: `trials.csv`, `best_params.json`, `param_importances.json` (fANOVA), and plots of optimization history, parallel coordinates, param importances and slices. Each plot is saved as HTML (plotly) and PNG (matplotlib backend, so no kaleido/Chrome is needed on the cluster).
- `common/config.py`: a `base: other.yaml` key deep-merges a parent config. `configs/topk_optuna.yaml` inherits `topk.yaml` this way.
- `common/train.py`: `fit(..., epoch_callback=None)` is used for pruning, and the result gains `best_val_loss`. The existing sweep's behaviour is unchanged.
- `topk/run_optuna.py`: graphs are built once per study.
  - Per study it writes `{output_dir}/{FC}/{TEST}/{mask}/keep{pp}/`, containing `study.db`, `trials.csv`, `best_params.json`, `param_importances.json`, `config.yaml` (with the best params applied), `model.pt`, `losses.csv`, `test_predictions.csv`, `best_trial.json`, `edge_retention.npy`, `[shared_edges.npy]`, `plots/` and `metrics.json` (written last).
  - It appends to `results.csv`, which has the same columns as the old sweep (seed 0) plus `best_trial`, `n_trials_complete`, `n_pruned` and `n_failed`, and to `best_params.csv`.
  - A study without `metrics.json` resumes and tops up to `n_trials`. `--overwrite` restarts a study from scratch.
- `topk/summarize.py`: handles one seed (no error bars; labelled "single seed"). If the Optuna files exist, it also writes `best_params_vs_keep_{TEST}.png` and `param_importance_by_keep.csv` / `param_importance_by_keep_{FC}_{mask}.png`.
- `requirements.txt`: + optuna, plotly. Tests: `tests/test_tuning.py`, `tests/test_topk_optuna_pipeline.py`.
- RL later: write `configs/rl_optuna.yaml` with its own `optuna.search_space` and objective, and reuse `common/tuning.py`.

## Change (2026-11-19, later): narrower Optuna scope, edge dropout, auto-summary
- **Scope:** only **FC55** and **GF, DSST** → 2 × (11 + 9) = **40 studies**. Set with new optional keys `sweep.fc` / `sweep.tests` in `configs/topk_optuna.yaml`; `--fc` / `--tests` still override. `fc_types` / `tests` maps in `topk.yaml` stay complete (the loaders need them).
- **Pooling** is fixed to attention and no longer searched.
- `configs/topk_optuna.yaml` now states `sweep.keep_fracs` and `sweep.masks: [personal, shared]` explicitly instead of inheriting them from `topk.yaml` (same values), so the run's full scope is visible in one file.
- **Edge dropout (DropEdge)** was added to `GCNNet` (`model.edge_dropout`, default 0.0 in `topk.yaml`, so the fixed sweep is unchanged) and is searched over 0–0.5 (step 0.05).
  - During training, each non-self-loop entry of the precomputed normalized `edge_weight` is zeroed with probability p, and the survivors are scaled by 1/(1-p) (inverted dropout, no renormalization). Self-loops are always kept, and one mask is shared by all conv layers. `forward_dense` does the same on the off-diagonal of `adj`.
  - Eval mode is unaffected, so the RL inference path and the sparse/dense equivalence are unchanged.
  - Why: the dense model gets its own regularizer against noisy edges, which makes the comparison with top-K fairer, and the model may be more robust when scoring RL-sparsified graphs. It does nothing at keep 0.0.
- **Auto-summary:** `run_optuna.py` and `run_sweep.py` call `topk.summarize.auto_summarize(output_dir)` at the end (`--no-summary` to skip). It writes into `{output_dir}/summary/` and never raises. `summarize.py`'s logic now lives in `summarize(results_path, out_dir, metric)`. With parallel jobs, the last one to finish writes the complete summary, and it can also be rerun by hand.

## Change (2026-11-19): simplification refactor (no behaviour change)
- `topk/run_sweep.py` now holds shared helpers that `run_optuna.py` reuses: `keep_dir`, `build_split_graphs`, `prepare_fc`, `save_history`, `save_mask`, `result_row`, `write_json` and `free_memory`. Results columns and order are unchanged.
- `get_dotted` / `set_dotted` moved from `common/tuning.py` into `common/config.py` (also used for `--set` overrides).
- `GCNNet`: `_post_conv` and `_readout` are shared by `forward` and `forward_dense`. Parameter names and init are unchanged, so old `model.pt` files still load.
- Smaller cleanups in `common/data.py`, `common/train.py` and `topk/summarize.py` (`save_fig`, `fc_colors`, `LINESTYLES`).
- Tests: `tests/conftest.py` holds the shared `fc21` fixture, and `pytest.ini` sets `pythonpath = .` (no more `sys.path` hacks in test files).
- Verified: all 31 tests pass. Synthetic `run_sweep.py` and `run_optuna.py` outputs (results.csv, metrics.json, model.pt tensors, splits, masks, Optuna trials) are identical to the pre-refactor code, apart from timing fields.

## Change (2026-11-21): faster training, bit-identical results
Goal: speed up the Optuna GATv2 runs (one GPU per job) **without changing any result**. These would change results and are **not** done: turning off deterministic algorithms, AMP/TF32, `torch.compile`, parallel trials within one study (that changes the TPE sample sequence), the pruner.
- **`common/loader.py`** (new): `GraphTensors` stacks a split's `Data` list (from `build_graphs`, so the values are the same tensors) on the device. `TensorLoader` assembles each minibatch with a few indexing ops (node offsets as in `Batch.from_data_list`), with no PyG Python collation per batch and no host→device copy. The shuffle order comes from a torch `DataLoader(range(n), …, generator)`, so the sampler and generator draws match the PyG loader exactly. It needs equal edge counts per graph (always true for top-K).
- New config key **`training.loader: tensor | pyg`** (default `tensor`). `run_sweep.stage_graphs` builds the tensors once per run/study; `run_optuna` shares them across all trials.
- `common/train.py`: train and val losses are summed as a float64 device tensor (same IEEE ops/order as the old Python-float sum), with one host sync per epoch. The per-epoch val pass uses the new `eval_loss` (no CPU copies of predictions). `EarlyStopping` keeps its best state on the device.
- `append_row` holds an `fcntl` lock, so several processes can append to the same results.csv / best_params.csv / failures.csv. **Parallel studies on one GPU** (exact, since studies are independent): `for k in 1.0 0.8 0.6; do python topk/run_optuna.py --config configs/topk_gat_optuna.yaml --keep $k --no-summary & done; wait; python topk/summarize.py --config configs/topk_gat_optuna.yaml`.
- Verified: `tests/test_loader.py` (every batch field equal to the PyG `Batch` over 2 shuffled epochs, GCN/GATv2 × keep 0/0.5/1.0 × personal/shared; `fit()` with `pyg` vs `tensor` gives identical history, metrics and weights). A one-off script also showed `fit()` matches the **original HEAD** `train.py`/`utils.py` + PyG loader bit for bit (GCN/GATv2, keep 0/0.3/1.0).
- Speed: on a laptop **CPU**, GATv2 epochs are dominated by the model itself (FC21, 4,200 train subjects: GATv2 14.8 → 14.2 s/epoch, GCN 1.31 → 1.27 s/epoch), so the loader gives little there. The gain is expected on the **GPU**, where the per-batch CPU collation was the bottleneck; to be measured with `tests/bench_training.py --device cuda`.

---

# RL stage (PPO): personalised edge pruning (planned 2026-11-21)
Why: the proposal's main method. An RL agent prunes each subject's FC graph so that a GNN predicts cognition better. **PPO replaces the proposal's discrete SAC (user decision).** All decisions below were agreed with the user in a design session. The code is a new `rl/` package beside `topk/` that reuses `common/`. No new top-K models are trained; the existing `topk_gat_optuna` results are the comparison.

| Topic | Decision |
|---|---|
| Episode | Iterative pruning. Each step removes 5% of the *original* edge count; max 20 removal steps (100% → 0%). Kept counts `k_t = max(1, floor((20−t)·E/20))` (0 at t=20) are computed in integer arithmetic. FC55 removes 74 or 75 edges per step. |
| Stopping | Learned **STOP** action, so the amount of sparsity is personalised. Episodes end on STOP or at 0 edges. STOP is allowed at step 0. |
| Reward | **Changed 2026-12-05 (user decision): `r_t = (e_t − e_{t+1}) + λ·m_t/E`** per removal (m_t = edges removed, E = original edges; `rl.sparsity_lambda`, swept over {0.005, 0.01, 0.02, 0.04}); STOP gives 0; return = `(e_0 − e_stop) + λ·(1 − keep)`. See "Change (2026-12-05)". Originally: prediction performance only, no sparsity term. `r_t = e_t − e_{t+1}` per removal (e = squared error of the frozen predictor on the scaled target); STOP gives 0. Return = `e_0 − e_stop`, which is relative to the subject's own full-graph error and cancels subject difficulty. (Comparing with the previous step's error would telescope to a policy-independent constant under prune-to-0; with STOP it does not.) |
| Reward predictor | GATv2 (`GATv2Net`, unchanged), frozen during RL, trained with **mask augmentation**: per graph, a keep level drawn uniformly from {0, 5, …, 100}% and that many edges kept uniformly at random. **Default (2026-11-23): fixed architecture, no Optuna** (`rl.gnn_tuning: fixed`, the `configs/topk_gat.yaml` values). Optional `rl.gnn_tuning: optuna` uses the same setup as `topk_gat_optuna` (search space, trials, seed 0, TPE). Early stopping (and the Optuna objective) uses val MSE on fixed, level-stratified random masks. |
| Data split | Seed-0 70/15/15 split (the same as top-K Optuna). Train is split **50/50: half A trains the predictor, half B trains the agent**. Preprocessors are fit on the full train split. |
| State | Current pruned graph (edge features: z-scored value in v1–v3; **v4 (2026-12-06): z + sign(raw FC) + |raw FC|/RMS**, see "Change (2026-12-06, round 2)"), step t, and demographics. Node input = node-ID embedding only. Demographics and t/n_steps are **not** node features (changed 2026-11-22, see below): each trunk builds a context `[projected demo, t/n_steps]` used only at the heads. |
| Policy | Actor: GATv2 trunk → per-edge removal logit from a symmetric MLP `[h_i+h_j, h_i⊙h_j, w_ij, demo, t]`; STOP logit from pooled graph ⊕ demographics ⊕ t. Critic: separate GATv2 trunk → V(s). The m edges to remove are sampled without replacement (Plackett–Luce, Gumbel-top-m). Greedy action = STOP if p ≥ 0.5, else remove the top-m. |
| PPO | Critic + GAE (**γ = 0.9**, λ = 0.95), clip 0.2, standard defaults, checked by hand (no Optuna over PPO). Checkpoint = best greedy val objective `MSE − λ·(1 − keep)` on stopped graphs under the frozen predictor (= val MSE when λ = 0; was val MSE until 2026-12-05). 4,096 subjects per iteration (was 1,024) and patience 10 evaluations (was 20) (2026-12-05; batch kept after the 2026-12-06 ablation). **STOP warmup (v4, 2026-12-06): P(STOP) frozen at 0.05 for the first 30 iterations.** (γ was first 1; changed 2026-11-21, see below.) |
| Final GNN | Fresh GATv2 trained on **agent-stopped graphs** (one per subject, at its own STOP point) of all train subjects. Fixed architecture by default, or the same Optuna setup as top-K with `rl.gnn_tuning: optuna` (same switch as the predictor). Test is reported once. |
| Scope | FC55 × GF (DSST dropped 2026-12-05: driven by demographics). First run: FC55 × {GF, DSST} |

Stages / CLIs (outputs in `{output_dir}/{FC}/{TEST}/{predictor,agent,final}/`, output_dir `/scratch/bng/cartbind/data/RL_outputs/rl_ppo`):
1. `rl/predictor.py`: mask-augmented GATv2 on half A (fixed or Optuna)
2. `rl/train_agent.py`: PPO on half B
3. `rl/final_gnn.py`: greedy masks for every subject → final GATv2 (fixed or Optuna)
4. `rl/summarize.py`: RL vs top-K plot, keep-fraction histogram, edge/network retention

Risks: the agent may learn to STOP at once (a valid finding, but no sparse graphs). The agent may exploit predictor quirks (mitigated by the A/B split, random-mask training and the retrained final GNN). Per-subject signal is weak.

## RL status
- [x] `rl/` package + `configs/rl.yaml` + tests (2026-11-21). 70 fast tests pass, plus the slow toy test (`pytest -m slow`). The 2 failures that remain were there before: `test_tuning.py::test_base_config_inheritance` and `test_topk_optuna_pipeline.py::test_optuna_sweep_end_to_end` still expect the old `configs/topk_optuna.yaml` scope (`keep_fracs`, `masks: [personal, shared]`) from before commit 303c8cf.
- [x] Fixed-architecture GNN option for stages 1 and 3, made the default (2026-11-23, see below). 74 fast tests pass locally (`~/miniconda3/bin/python -m pytest tests`)
- [x] Timing of the whole run and of each component (2026-11-23, see below). 77 fast tests pass
- [x] Cluster smoke test and first full run, FC55 × {GF, DSST}, λ = 0, lr 0.005 (2026-11-24). Results in `code_outputs/rl_ppo/`. GF agent STOPs at step 0 (see 2026-12-05)
- [x] Sparsity term, λ dirs, val-objective checkpoint, STOP-collapse logging, top-|FC| predictor diagnostic, GATv2 lr 0.001, aggregate-only repo export + participant-data rule (2026-12-05). 99 fast tests pass (the two older failures now pass too), plus `pytest -m slow`
- [x] lr check (2026-12-06): **partial**. At lr 0.001, seeds 1 and 3 recovered, seed 4 still collapsed (see "Results and diagnosis (2026-12-06)")
- [x] RL v2 λ = 0.005, 0.01 (2026-12-06): **invalid**, because the reward predictor collapsed to demographics only. λ 0.02/0.04 should be stopped
- [x] Loss-curve plots + collapse flag in the top-K and RL summaries, and a predictor sanity check (2026-12-06). 114 fast tests pass
- [x] Diagnose (2026-12-06): loss curves confirm the plateau cause; the collapsed runs were early-stopped before leaving it
- [x] Fix (2026-12-06): `early_stop_min_epochs` (80) + patience 40, lr back to 0.005, max_epochs 300 for all GATv2 runs. 124 fast tests pass
- [x] GF top-K sweep with the fix → `topk_gat_v2` (2026-12-06): 29 of 30 healthy; keep 1.0 seed 4 still collapsed (see "Results and diagnosis (2026-12-06, top-K v2 / RL v3)")
- [x] RL v3 → `rl_ppo_v3` (2026-12-06): predictor uses FC; the agent keeps every edge at λ ≤ 0.02 and is all-or-nothing at λ = 0.04
- [x] Collapse retry, removal-order diagnostic, agent training curves + agent-runs table in the summary, `rl.variant` run dirs for the PPO batch-size ablation (2026-12-06, later). 154 fast tests pass
- [x] Rerun GF keep 1.0 seed 4 with the retry: attempt 1 collapsed again, the retry (seed 1004) reached test R² 0.100; `collapsed_runs.csv` is empty (2026-12-06)
- [x] PPO batch-size ablation (agent only, λ 0.02 / 0.04 × batch 1024 / 2048): no benefit, keep 4096 (see "Results (2026-12-06, round 2)")
- [x] `rl/diagnose_removal.py` on all v3 + ablation agents: the agent's removal order is at random or worse; P(STOP) is flat along the path
- [x] RL v4 code (2026-12-07): policy edge features z + sign + |FC| (no prior), STOP warmup, `rl.ppo.seed`, `final_gnn.py --skip-if-keep-all`, feature-permutation check in the diagnostic, output_dir `rl_ppo_v4`. 163 fast tests pass
- [x] RL v4 on the cluster: λ 0 / 0.01 / 0.02 / 0.04 (+ PPO seed 1) / 0.06 / 0.08 agents, final GNNs for λ 0.02–0.08, diagnostic + summary (2026-12-07). See "Results (2026-12-07): RL v4"
- [x] Greedy STOP rule `rl.greedy_stop: median`, `rl.fixed_keep`, `rl.agent_variant`, per-rule and fixed-keep diagnostic tables (2026-12-07; the two switches ported by hand from the `rl-variant-sweep` branch). See "Change (2026-12-07)"
- [x] On the cluster (2026-12-07): (A) diagnostic under both greedy rules; (B) z-only + warmup at λ 0.04, PPO seeds 0 / 1; (C) fixed-keep agents at 80 / 60 / 40% (λ 0) with final GNNs. See "Results (2026-12-07, round 2)"
- [x] ~~Next runs not decided yet (proposals in "Results (2026-12-07, round 2)")~~ superseded by the 2026-12-09 batch
- [x] 2026-12-09 batch code: GCN `model.residual`, `graph.edge_features` (GATv2 top-K), ridge baseline, `compare_runs.py`,
  `configs/rl_v5.yaml` (median STOP), top-K similarity analysis, `jobs/batch_2026-12-09.sh`. 295 fast tests + slow pass
- [x] Ran `jobs/batch_2026-12-09.sh` on the cluster (results pulled 2026-12-10, commit 7876a3b). See "Results (2026-12-10)"
- [ ] Rerun v5 λ 0.07 / 0.08 (both agents crashed in their first 10 PPO iterations, likely GPU OOM from the parallel lanes)
- [x] ~~Refinement rounds (predictor ↔ agent), deferred~~ redesigned for RL v6 (2026-12-10), see "Change (2026-12-10)"
- [x] RL v6 code (2026-12-10): GCN predictor / final GNN / policy trunk, refinement rounds, `jobs/batch_2026-12-10.sh`.
  382 fast tests + slow pass
- [x] Ran `jobs/batch_2026-12-10.sh` (results pulled 2026-12-10, commit 322346d). See "Results (2026-12-10): RL v6"
- [x] Extra final-GNN seeds code + `jobs/batch_2026-12-11.sh` (2026-12-11)
- [x] Ran `jobs/batch_2026-12-11.sh` (results pulled 2026-12-11, commit 2d323c6). See "Results (2026-12-11)"
- [x] Batch 2026-12-12 code (2026-12-11): node action (`rl.action: nodes`, `configs/rl_v6_nodes.yaml`), fixed keep with
  the GCN trunk + PPO seeds, per-seed epochs, `ppo_seeds_*` / `fixed_keep_vs_topk_*` tables,
  `jobs/batch_2026-12-12.sh`. 443 fast tests + slow pass. See "Change (2026-12-11): batch 2026-12-12"
- [ ] Run `jobs/batch_2026-12-12.sh` on the cluster (2 lanes, ~7–8.5 h)
- [ ] Later batch (user): top-K GCN res with 5 training seeds on the RL split (split seed 0); needed as the matched
  reference of `fixed_keep_vs_topk_*` (it has 1 seed on the RL split now)

## Results and diagnosis (2026-12-06)
**Top-K check, lr 0.001, GF keep 1.0** (seeds that collapsed at lr 0.005):
| seed | test R² lr 0.005 | test R² lr 0.001 | best epoch / epochs run (lr 0.001) |
|---|---|---|---|
| 1 | 0.030 | 0.098 | 172 / 187 |
| 3 | 0.023 | 0.087 | 178 / 193 |
| 4 | 0.031 | **0.028** (still collapsed) | 51 / 66 |
lr 0.001 is not a reliable fix. Healthy runs now need ~175 of the 200 epochs, where the cosine lr is near 0 (at lr 0.005 they needed ~70).

**RL v2 (λ = 0.005, 0.01) is invalid.**
- The shared reward predictor (lr 0.001) collapsed: full-graph test R² 0.023 vs 0.084 in v1, and it trained 3.6 vs 17 min.
- A predictor that ignores FC doesn't care which edges are kept, so the agent pruned for the bonus (test keep 11% / 13%), and val MSE barely moved (0.956 vs 0.958 full).
- The final GNNs sit at demographics-only R² (0.026 / 0.030). The λ = 0.005 final GNN also collapsed (best epoch 9).
- The agent stage took 95 / 174 min per λ (4096 batch; the objective kept improving by pruning, so early stopping never triggered).
- The sparsity term itself worked: no STOP at step 0, and per-subject keep SD 0.11.

**Two possible causes** of the collapse, which affects top-K and both RL GNNs:
- (a) Plateau: the model learns demographics first, and patience 15 stops it before FC kicks in.
- (b) Unstable start: some initializations never use FC (old seed 3 at lr 0.005 had its best epoch at 9, still in warmup).
They need different fixes. **User decision: diagnose first with loss curves.**

**Diagnostics added (summaries only, no training).**
- `topk/summarize.py`:
  - `collect_losses`: every run's `losses.csv` → `summary/loss_curves.csv` (fc, test, mask, keep_frac, seed, 1-based epoch, train/val loss, lr).
  - `plot_loss_curves` → `loss_curves_{FC}_{TEST}.png`: a panel per mask × keep, val solid and train dashed per seed, dotted line at the demographics-only val loss.
  - `flag_collapsed` → `collapsed_runs.csv` + warning. A keep > 0 run is flagged if val R² < r2_demo + 0.5·(r2_top − r2_demo). Skipped without keep 0.0 runs, or when FC adds < 0.01 val R² (DSST: 0.008, too close to seed noise). On the lr 0.005 results it flags exactly GF keep 1.0 seeds 1/3/4.
- `rl/summarize.py`:
  - `rl_loss_curves` → `loss_curves_{FC}_{TEST}.png/.csv` (predictor + each λ's final GNN; written even without final runs).
  - `rl_results.csv` gains the reward predictor's full/empty-graph R² and `reward_predictor_uses_fc`. The summary warns if the predictor barely uses FC.
- `rl/predictor.py` warns at the end, and stores `predictor_uses_fc` in metrics.json, when full − empty test R² < 0.01.
- All new files are aggregates, exported by `common/export_results.py`.
- Note: train loss is measured in train mode (dropout on), so it sits above val loss. Compare shapes, not levels.

## Change (2026-12-05): sparsity term, lr 0.001, GF only, aggregate-only repo export (user decisions)
**Why.** First full run (2026-11-24), FC55 × GF: the agent learned to STOP at step 0 (test keep 0.9998, mean stop step 0.004; 2 of 9,794 test subjects pruned to 0 edges). Final GNN test R² 0.0950 is effectively the full-graph model. Diagnosis:
1. With a prediction-only reward and a frozen predictor trained to use every edge, removing edges loses information, so the expected error goes up. The agent can't see y, so STOP at once is close to optimal.
2. The checkpoint (lowest greedy val MSE) also favoured "always STOP", which gives exactly the full-graph MSE.
3. The STOP bias is learned quickly. After that there are few removal transitions, so the edge head gets little signal. Per-subject Δerror is mostly residual noise (R² ≈ 0.08).
4. Lookahead is not the problem: STOP is compared with r + γV(s′) through the critic and GAE, so a short dip followed by a gain is counted. γ stays 0.9 (user confirmed).
5. In the top-K GAT (lr 0.005) "80% > 100%" peak for GF, 3 of 5 seeds collapsed at keep 1.0 to demographics-only R² (~0.03). The healthy seeds (0.095–0.098) are about the same as 80%. Sparsity keeps GF performance about the same rather than improving it.

So the claim to test: same R² with fewer edges, and better than top-|FC| at the same mean keep. That needs a sparsity term and an R²-vs-keep curve.

**Decisions.**
| Topic | Decision |
|---|---|
| Sparsity term | Linear, dense: each removal step gets `+ λ·m_t/E`; STOP 0; an episode earns `λ·(1 − keep)`. λ ≈ the scaled MSE (≈ R²) the agent may give up to remove every edge (full → empty costs GF ≈ 0.065). Alternatives considered: Lagrangian target keep (same term, λ adapted, non-stationary; maybe later), terminal-only bonus (discounted by γ^T, which penalises deep pruning), log-shaped, error-relative, ratio, and tolerance forms, edge-weighted cost (puts an |FC| prior in the reward). |
| λ | Fixed sweep {0.005, 0.01, 0.02, 0.04}, one agent and one final GNN per λ, sharing one predictor |
| Checkpoint | Greedy val objective `MSE − λ·(1 − keep)` (minus the greedy return) |
| PPO batch | `subjects_per_iter` 1024 → 4096 (less noisy advantages; rollouts were 1.3 of 6.7 agent minutes), with **`patience` 20 → 10** (user decision): early stopping after 10 evals × 10 iterations × 4096 ≈ 410k episodes without val-objective improvement (first run: ≈ 205k). Each iteration is ~2–4× slower but moves the policy further; `minibatch_size` stays 1024 (the GPU-memory-limited setting) |
| GATv2 lr | 0.005 → 0.001 in `configs/topk_gat.yaml` and `configs/rl.yaml` (predictor + final GNN, so they match). Check first on the collapsed runs (GF keep 1.0, seeds 1/3/4). The PPO policy lr (3e-4) is unchanged. **Reverted to 0.005 on 2026-12-06**, see "Change (2026-12-06, later)" |
| Seeds | Top-K rerun keeps seeds 0–4 (paired before/after comparison; seed 0 = RL split) |
| Scope | GF only (`sweep.tests: [GF]` in both configs) |

**Outputs (nothing old is overwritten).**
- Top-K: `RL_outputs/topk_gat_lr1e-3/`.
- RL: `RL_outputs/rl_ppo_v2/FC55/GF/{predictor, lam{λ}/agent, lam{λ}/final}` (`rl/setup.py:stage_dir`, `lambda_tag`, `lambda_runs`).
- Old `topk_gat/`, `rl_ppo/` and the repo's `code_outputs/topk_gat`, `code_outputs/rl_ppo` are untouched.
- `results.csv` / `metrics.json` gain `sparsity_lambda`.
- `rl/summarize.py` iterates over λ:
  - per-λ files: `keep_hist_`, `r2_by_keep_`, `edge_retention_`, `network_retention_`, `edge_ranking_{FC}_{TEST}_lam{λ}`;
  - one `rl_vs_topk_{FC}_{TEST}.png` with the RL λ curve (final GNN and frozen predictor), top-K mean ± SD over seeds, and the frozen predictor on top-|FC| graphs;
  - `timing.csv` gets a λ column.

**Code.**
- `rl/env.py`: `PruningEnv(sparsity_lambda=…)`, `sparsity_bonus`.
- `rl/ppo.py`:
  - rollout stats `error_return_mean`, `sparsity_return_mean`, `p_stop_t0` (mean P(STOP) on the full graph), `stop_frac_t0`;
  - `greedy_metrics(..., sparsity_lambda)` adds `{prefix}objective`.
- `rl/train_agent.py`: checkpoint on `val_objective` (state key `best_val_objective`). `learning_curves.png` is now 2×4, with return split into error and sparsity parts, the objective, and the STOP-at-step-0 panel.
- `rl/predictor.py`: `r2_by_level.csv` has a `mask` column (random | topk). topk = personal top-|raw FC| (raw recovered from the edge scaler; `rl/masking.py:topk_masks`), a reference that doesn't depend on RL, under the same predictor.

**Participant data (user rule).**
- Never in the git repo: rule added to CLAUDE.md, `.gitignore` patterns, and a memory.
- `common/export_results.py` is the only path into `code_outputs/{basename(output_dir)}/`. It runs after every RL / top-K auto-summary and `rl/summarize.py`; there is also a CLI. `paths.export_dir: code_outputs` is set in `configs/topk.yaml` (null = off; tests point it at tmp).
  - Whitelist: `results.csv`, `best_params.csv`, `summary/*.csv|png`.
  - Guard: ID-like columns, per-subject prediction columns, or 7-digit EID-like values abort the whole export.
  - Files are copied unchanged. Low participant counts in aggregate tables are allowed (user decision): no IDs, no participant-level rows.
  - Deviation from the plan: no "row count = n subjects" check. It collides with edge tables (e.g. FC21's 210 edges = 210 train subjects in the test data), so the whitelist and the column/value guards cover per-subject files instead.
- `tests/test_no_participant_data.py` scans `code_outputs/`.
- Audit: the tracked files hold no EIDs. The old `code_outputs/rl_ppo/summary/r2_by_keep_*.csv` have keep-level groups with n < 10 (GF n = 2). Kept: small groups are allowed (user decision).

**Tests.**
- `test_rl_env.py`: sparsity reward totals and per-step bonus, and a fast learning check that λ flips "STOP at once" (λ = 0, every edge is signal) to "prune all" (λ = 50).
- `test_rl_pipeline.py`: λ = 0.02 then λ = 0 on a shared predictor, λ dirs, objective/log columns, summary per λ, export contents.
- Top-K pipeline tests check the export. New `test_no_participant_data.py`.

## Change (2026-11-23): timing of the whole RL run and of each component (user request)
- New `rl/timing.py`: `StageTimer` keeps `{stage_dir}/timing.json` = `{sections: {name: minutes}, total_minutes, sessions, started_at, finished_at}`. It is rewritten after every section and **accumulates across resumed sessions** (a resume adds to the previous times; `sessions` counts invocations). On CUDA it synchronizes before reading the clock. `--overwrite` deletes it with the other stage files.
- Sections: predictor `load_data`, `gnn_training` (fixed run or whole Optuna study), `eval_by_level`; agent `load_data`, `load_predictor`, `setup`, `ppo_rollout`, `ppo_update`, `ppo_eval` (periodic greedy evals + checkpoint), `final_eval`; final `load_data`, `load_models`, `prune_all`, `gnn_training`.
- PPO per-iteration times: `log.csv` gains `rollout_seconds` / `update_seconds`, `evals.csv` gains `eval_seconds`. They are added to the timer at each checkpoint, in step with `last.pt`, so iterations a resume redoes are counted once.
- Each stage's `metrics.json` gets `time_<section>_min`, `time_total_min`, `time_sessions` (old `study_minutes` / `minutes` kept). `final/metrics.json` (and `results.csv`) also gets `predictor_minutes`, `agent_minutes`, `final_minutes`, **`pipeline_minutes_total`** (their sum) and `pipeline_started_at` / `pipeline_finished_at` (wall-clock span, includes queue gaps between jobs).
- `rl/summarize.py` writes `summary/timing.csv` (long format: fc, test, stage, component, minutes; a `total` row per stage and a `pipeline/total` row), for any FC × test with at least one timed stage, and prints minutes per stage.
- Not timed: the summary step itself, and time between stages/jobs (only visible via the start/finish timestamps).
- Helper `rl/setup.py:pipeline_stage_dirs`. Tests: new `tests/test_rl_timing.py`; `test_rl_pipeline.py` checks timing.json per stage, resumed agent `sessions == 2`, `ppo_rollout` = summed `rollout_seconds`, pipeline total = sum of stage totals, and `timing.csv`.

## Change (2026-11-23): fixed GNN architecture by default, Optuna optional (user request)
- New key **`rl.gnn_tuning: fixed | optuna`** (default `fixed`) in `configs/rl.yaml`. One switch covers the reward predictor (stage 1) and the final GNN (stage 3).
  - `fixed`: one GATv2 trained with `cfg['model']` / `cfg['training']`, seed `rl.seed`, the same `MaskedLoader`s and early stopping on val MSE. Writes `model.pt`, `losses.csv`, `test_predictions.csv`, `best_trial.json` (`trial_number: null`) and `config.yaml`; no `study.db`/plots. `--n-trials` is ignored (with a note). An unfinished run simply retrains.
  - `optuna`: the previous behaviour, unchanged (`--set rl.gnn_tuning=optuna`).
- Fixed architecture = the `configs/topk_gat.yaml` values, so the RL GNNs match the fixed top-K GATv2 baseline. `rl.yaml` now lists the full `model:` / `training:` blocks explicitly (merged values unchanged; checked equal to `topk_gat.yaml`). Base stays `topk_gat_optuna.yaml` so the `optuna:` block is still there.
- `paths.topk_results` is now `{fixed: .../topk_gat/results.csv, optuna: .../topk_gat_optuna/results.csv}`; `rl/summarize.py:topk_results_path` picks the entry for `rl.gnn_tuning` (a plain string still works). The fixed top-K sweep has 10 seeds; the plot already averages over seeds.
- Code: `rl/study.py` gains `gnn_tuning_mode`, `run_fixed_training` and `train_stage_gnn` (dispatch); `rl/predictor.py` / `rl/final_gnn.py` call `train_stage_gnn`. Metrics rows keep the same keys (`best_trial` is `None`, `n_trials_complete` 1 in fixed mode).
- Tests: the end-to-end pipeline now runs in fixed mode (asserts no `study.db`); new `test_rl_predictor_optuna_mode` and `test_topk_results_path_follows_gnn_tuning`.

## Change (2026-11-22): demographics at the policy heads, not on every node (user decision)
- Before: projected demographics (and t) were concatenated onto every node's input in both the actor and critic trunks, and again at readout.
- Now: node input = node-ID embedding ⊕ t. Demographics go only to the heads: STOP (pooled ⊕ demo ⊕ t), value (critic pooled ⊕ demo ⊕ t) and the edge-scoring MLP (`[h_i+h_j, h_i⊙h_j, w_ij, demo, t]`), so edge choice and stopping can still depend on demographics. Actor and critic keep separate projections.
- Why: demographics are one global vector per subject, so message passing adds nothing (on every node they act only as a constant bias in the GATv2 attention). Putting them at the heads matches how the predictor and final GATv2 use demographics (readout). An exact match with top-K (which never sees demographics) was not required. Hard-coded, no config switch. Old agent checkpoints don't load (none exist yet).
- Follow-up (same day, user decision): **t/n_steps** (fraction of original edges removed so far) was also taken off the nodes, for the same reason. Node input is now the node-ID embedding only. t is still in the context of all three heads, so STOP, edge choice and value still depend on the pruning stage (needed for a Markov state: the return depends on how many steps remain).

## Change (2026-11-21): γ = 0.9 instead of 1 (user decision)
- A **planted toy problem** (`tests/test_rl_env.py::test_agent_learns_planted_toy_problem`, marked `slow`): y = sum of 5 "signal" edges out of 21, and the frozen predictor sums all kept edges, so noise edges hurt. The optimal agent removes the noise and stops.
- With **γ = 1 the agent stalls**. Once it prunes every episode to 0 edges, the return `e_0 − e_stop` = (full-graph error − empty-graph error) no longer depends on the removal order, so the order gets zero gradient, and stopping never pays because the order is random. It ended up keeping nothing (val MSE 5.1 vs 16.3 full; optimum ≈ 0).
- With **γ < 1** the order gets signal even in episodes that run to the end (removing a useful edge now costs more than later). With γ = 0.8, after 50 iterations it kept 88% of the signal edges and 16% of the noise (MSE 2.5). γ = 0.9 was improving more slowly (52% signal kept).
- The return becomes `e_0 − (1−γ)·Σ_{t=1}^{T−1} γ^{t−1} e_t − γ^{T−1} e_T`, a weighted average of the errors along the pruning path, with the most weight on the stopped graph. The reward is still prediction performance only.

## Implementation notes (2026-11-21)
- Files:
  - `rl/masking.py`: schedule, random/stratified masks, `masked_batch` (GPU `nonzero`, ragged edge counts), `MaskedLoader`, which is a drop-in for `common/train.fit`
  - `rl/setup.py`: split, A/B halves, preprocessing, `RLData`; saves `splits/` and `preprocessors.pkl`
  - `rl/study.py`: Optuna study over masked graphs, reusing `common/tuning` and `topk/run_optuna` checkpoint helpers; `predict_masked`; `load_trained_gnn`
  - `rl/predictor.py`, `rl/env.py`, `rl/policy.py`, `rl/ppo.py`, `rl/train_agent.py`, `rl/final_gnn.py`, `rl/summarize.py`
  - tests: `tests/test_rl_{masking,policy,env,pipeline}.py`
- Defaults that differ from the plan, chosen for GPU memory (per-edge attention tensors scale as minibatch × 2,970 edges × heads × hidden): policy `hidden_channels: 32`, `heads: 2`; PPO `minibatch_size: 1024` (was 4096).
- Removal log-prob: the ordered Plackett–Luce draw; the forced last step (removing every remaining edge) contributes 0. The entropy bonus is H(STOP) + H(one removal draw)/log(#kept).
- `train_agent.py` resumes from `last.pt`, which holds the policy, optimizer, RNG states and early-stopping state, saved at every evaluation. `final_gnn.py` appends to `{output_dir}/results.csv` and runs the summary.
- `pytest.ini`: `addopts = -m "not slow"`, so the toy learning check (~1 min) only runs with `pytest -m slow`.
- `removal_schedule` needs E ≥ n_steps, otherwise some steps would remove no edges.

## RL usage
```bash
python rl/predictor.py   --tests GF --max-subjects 2000 --max-epochs 5                  # smoke, stage 1 (fixed GATv2)
python rl/train_agent.py --tests GF --max-subjects 2000 --iterations 20                  # smoke, stage 2
python rl/final_gnn.py   --tests GF --max-subjects 2000 --max-epochs 5                  # smoke, stage 3 (+ summary)
python rl/predictor.py   --tests GF --set rl.gnn_tuning=optuna --n-trials 3              # Optuna instead (same for final_gnn.py)
python rl/predictor.py --tests GF && python rl/train_agent.py --tests GF && python rl/final_gnn.py --tests GF   # full
python rl/summarize.py                                                                    # re-summarize by hand
python rl/train_agent.py --tests GF --set rl.sparsity_lambda=0.02 && python rl/final_gnn.py --tests GF --set rl.sparsity_lambda=0.02   # one λ of the sweep (predictor shared)
python common/export_results.py --config configs/rl.yaml                                 # aggregate-only copy into code_outputs/ (also runs after summaries)
python rl/tune_agent.py --config configs/rl_v6_tune.yaml --init && python rl/tune_agent.py --config configs/rl_v6_tune.yaml --worker 0 && python rl/tune_agent.py --config configs/rl_v6_tune.yaml --report   # PPO Optuna study (2026-12-11; batch: jobs/batch_2026-12-13.sh)
pytest tests && pytest -m slow                                                            # unit/pipeline + toy learning check
```

## Change (2026-12-06, later): early stopping waits out the demographics plateau (user decisions)
**Diagnosis (loss curves, commit 97bb5db).** Every GATv2 run fits demographics within ~5 epochs, sits on that plateau, and only later uses FC.
- Escape epoch = first epoch with val loss more than 0.01 below that seed's own keep 0.0 best val loss (each seed is its own split, with demographics-only val losses from 0.936 to 0.985).
  - lr 0.005, healthy runs: escape at epoch 22–57 (median 24 at keep 20%, 41 at keep 80%, 33 at keep 100%); best epochs 60–114.
  - lr 0.001: escape at epoch 93–98.
- Collapsed runs never escaped:
  - lr 0.005, keep 1.0: seed 3 stopped at 24; seeds 1 and 4 at 77/82, with tiny plateau improvements resetting patience 15.
  - lr 0.001: seed 4 stopped at 66.
- RL v1 predictor: flat until ~epoch 100, still improving at the 200 cap. RL v2 predictor: stopped at 36, on the plateau.
- Likely mechanism: node inputs are node-ID embeddings (the same for every subject), so FC enters only through the attention weights (0.3 attention dropout), while demographics feed the MLP head directly.
- Gaps of 10–15 epochs between improvements already occurred under patience 15.

**Decisions (user, 2026-12-06).**
| Topic | Decision |
|---|---|
| Early stopping | New `training.early_stop_min_epochs` (`common/utils.py:EarlyStopping(min_epochs)`; `common/train.py` passes it, default 0): no stop before epoch **80**, then patience **40** (was 15). The minimum never kicks in for a healthy run (best epoch ≥ 60, + 40); it only keeps plateau-stuck runs going. Patience 20 would have stopped seeds 1/4 at about the same epochs as before. 40 vs 30 ≈ +40 min on the GF sweep. Best weights are restored, so longer patience never yields a worse model |
| lr | Back to **0.005** (lr 0.001 escapes ~3× later and did not prevent the collapse) |
| max_epochs | 200 → **300** (the v1 predictor was still improving at 200; the cosine schedule now spans 290 epochs after warmup) |
| Scope | `configs/topk_gat.yaml` and `configs/rl.yaml` (training blocks still identical). The GCN base (`configs/topk.yaml`, min 0) and the Optuna configs are unchanged |
| Not now | Collapse-retry safety net (check `collapsed_runs.csv` after the reruns first); Optuna (each trial has the same early-stopping rule and collapses are partly random, so it would select for lucky escapes; fair once training is reliable); masked-FC-row node features (would let FC enter directly; a later architecture option) |

**Outputs.** `RL_outputs/topk_gat_v2` and `RL_outputs/rl_ppo_v3` (`paths.topk_results.fixed` points at topk_gat_v2). `topk_gat`, `topk_gat_lr1e-3`, `rl_ppo` and `rl_ppo_v2` are kept as they are. Tests: new `tests/test_utils.py` (min_epochs delays the stop, keeps the best state, and a minimum below the escape epoch doesn't help).

## Results and diagnosis (2026-12-06, top-K v2 / RL v3)
**Top-K v2** (`code_outputs/topk_gat_v2/`, lr 0.005, min 80 epochs, patience 40): the early-stopping fix rescued 2 of
the 3 collapsed runs. Keep 1.0 seed 4 still collapsed (val R² 0.034, best epoch 188 of 228): it collapsed in every
version (patience 15, lr 0.001, now), so it comes from that seed's initialisation. Healthy test R², mean over seeds:

| keep | 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| test R² | 0.031 | 0.075 | 0.085 | 0.087 | 0.093 | 0.098 (n = 4, seed 4 left out) |

**RL v3** (`code_outputs/rl_ppo_v3/`):
- Reward predictor uses FC: test R² 0.087 full graph vs 0.029 empty. It left the demographics plateau only at epoch 137
  (best epoch 201): the min-epochs / patience fix is what saved it.
- The agent keeps every edge at λ = 0.005 / 0.01 / 0.02 (final GNN test R² 0.094–0.096, the same as the full graph on
  split seed 0). At λ = 0.04 it is all-or-nothing: 89% of test subjects keep everything, 3.6% go to 0 edges, test R²
  0.090.
- Diagnosis (back-of-envelope from the predictor's top-|FC| curve): keeping the top 60% by |FC| costs ~0.007 R², while
  λ = 0.04 pays 0.016 for it, so "weakest |FC| first, stop at 60%" would beat keep-all (slightly at λ = 0.02 too).
  Random removal costs ~0.003 R² per step vs a bonus of 0.002 per step at λ = 0.04. So the agent's edge ranking looks
  close to random, and STOP-at-once is the right answer to it: the problem is the remover, not STOP. Likely cause: the
  edge head sees z-scored FC (population mean removed) and node-ID embeddings, never raw |FC|; once P(STOP) is high the
  ranking gets little gradient.

## Change (2026-12-06, later): collapse retry, removal-order diagnostic, PPO batch-size ablation (user decisions)
- **RL: diagnostic first**, no policy change yet. `rl/diagnose_removal.py` ignores STOP and forces all 20 removal steps
  with (a) each agent's greedy removal order, (b) weakest raw |FC| first (top-K rule), (c) random, scored by the frozen
  predictor on val and test. Writes `removal_quality_{FC}_{TEST}.csv/.png` (R², MSE, ΔMSE, agent P(STOP) per level) and
  `removal_objective_{FC}_{TEST}.csv` (per agent run: the best single keep level of each order by val objective, vs the
  agent's own greedy result and keep-all). The fix (e.g. a |FC| feature or prior in the edge head) is decided after.
- **Collapse retry** (`common.train.fit_with_retry`, `training.collapse_retry`): a run whose best val loss is not at least
  0.02 below its best over the first 15 epochs (top-K v2: keep 0 / collapsed 0.003–0.006, every healthy run ≥ 0.042)
  is retrained once with seed + 1000 (same split); the attempt with the lower val loss is kept. Skipped at keep 0.0 /
  all-empty agent masks. On in `topk_gat.yaml` and `rl.yaml` (predictor, final GNN), off in `topk.yaml` (GCN); Optuna
  paths untouched. `results.csv` / stage metrics get `attempts`, `escaped_plateau`; `collapsed_runs.csv` shows
  `attempts`. `append_row` now aligns rows to the header (and rewrites the file when a row brings new columns).
- **PPO batch-size ablation** (agent only, reuses the v3 predictor): batch 1024 and 2048 at λ 0.02 and 0.04, patience
  matched by episodes (patience × 10 × batch ≈ 410k: 2048 → 20, 1024 → 40); minibatch 1024 and 4 epochs unchanged.
  New `rl.variant` puts a run in `lam{λ}_{variant}/` (e.g. `lam0.04_bs1024/`); `rl.setup.agent_runs` lists (λ, variant)
  runs. The agent metrics gain `variant`, `ppo_batch`, `ppo_patience`, `episodes`.
- **Summary** (`rl/summarize.py`): `agent_runs_{FC}_{TEST}.csv/.png` (one row per agent run: batch, patience, episodes,
  agent minutes by component, minutes per 100k episodes, greedy val/test objective and keep, val objective vs keep-all)
  and `agent_curves_{FC}_{TEST}.csv/.png` (PPO training curves of every run against episodes seen). Columns the
  exporter would reject are dropped (`export_safe`). `rl_results.csv`, `timing.csv`, `loss_curves_*` get `variant`.
- Cluster commands:
  ```bash
  python topk/run_sweep.py --config configs/topk_gat.yaml --tests GF --keep 1.0 --seeds 4 --overwrite
  for bs in 1024 2048; do for lam in 0.02 0.04; do
    python rl/train_agent.py --tests GF --set rl.sparsity_lambda=$lam rl.ppo.subjects_per_iter=$bs \
      rl.ppo.patience=$((40960 / bs)) rl.variant=bs$bs
  done; done
  python rl/diagnose_removal.py --tests GF
  python rl/summarize.py
  ```

## Results (2026-12-06, round 2): seed-4 retry, removal diagnostic, PPO batch-size ablation

**Top-K v2: fixed.** The retry rescued GF keep 1.0 seed 4 (attempt 1 collapsed again, val R² 0.034; the retry with
seed 1004 reached test R² 0.100). `collapsed_runs.csv` is empty. All keep levels now have n = 5; test R²:

| keep | 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| R² | 0.031 | 0.075 | 0.085 | 0.087 | 0.093 | 0.098 ± 0.003 |

**Removal diagnostic (`removal_quality` / `removal_objective`): the hypothesis is confirmed.**
- Val R² at 60% keep on the frozen predictor (full graph 0.091): weakest-|FC|-first 0.084, random 0.072, the agents'
  own orders 0.059–0.068 (at random or worse).
- Best fixed keep level, val objective gain vs keep-all (more negative is better): λ 0.04: weakest-|FC|-first −0.0088
  (keep 0.55) vs the agent's greedy run −0.0009; λ 0.02: −0.0018 (keep 0.75) vs 0; λ ≤ 0.01: nothing is worth pruning
  even with the good order. On test every λ 0.04 agent is *worse* than keep-all (+0.0003 to +0.0016).
- **P(STOP) is almost flat along the forced path** (≈0.56–0.69, < 0.05 change from 100% to 5% keep), so greedy stops
  at step 0 or never: the all-or-nothing keep at λ 0.04. v3 collapsed to STOP-at-once by iteration 11–30, after which
  deep states were rarely visited, so the remover and P(STOP) at depth got almost no signal.
- Cause: the edge head saw only the per-edge z-score, which removes each edge's population mean; raw |FC| (the top-K
  ranking) is not recoverable from it without learning edge identity under a noisy reward.

**PPO batch size: no benefit.** 1024 / 2048 vs 4096 give the same objective within noise (val gain −0.0004 to −0.0011
at λ 0.04, ≈0 at λ 0.02); bs1024 prunes more (keep 0.81 at λ 0.04) with the worst test objective (+0.0016). Minutes per
100k episodes rise as the batch shrinks (greedy eval 2–4× as often per episode). Batch 4096 kept.

**R² vs λ in v3 (test):** frozen predictor 0.0866 for λ ≤ 0.02 (no pruning), 0.0839 at λ 0.04 (keep 0.94); final GNN
0.094 / 0.096 / 0.096 / 0.090 for λ 0.005 / 0.01 / 0.02 / 0.04 (top-K full graph 0.098).

**Patience 10:** at λ ≤ 0.02 the val objective was exactly keep-all from iteration 30 on; at λ 0.04 it hovered within
±0.001 of keep-all from ~iteration 90, so a longer patience would mostly select a luckier noisy evaluation. Kept.

## Change (2026-12-06, round 2): RL v4 (user decisions)

Decided with the user over several rounds:
- **No |FC| prior** in the removal logits: the agent must find any top-K-like ranking from the reward alone.
- **Policy edge features `rl.policy.edge_features: [z, sign, abs]`**: z = per-edge z-scored FC (kept: subject vs
  population, what the predictor sees), sign = sign of raw FC (±1), abs = |raw FC| / train RMS of raw FC (one scalar
  from the edge scaler, `sqrt(mean_e(scale² + mean²))`). (sign, abs) is an exact, non-redundant split of the raw value
  (chosen over signed + |FC|, which is redundant), and lets the permutation check separate magnitude from sign. Raw FC
  is recovered from z with the train-fitted scaler (non-persistent buffers; state dicts unchanged). Used as the GATv2
  edge attributes of both trunks and in the edge head. A missing key = `[z]`, so v3 agents rebuild unchanged
  (`load_agent` reads the agent's own `config.yaml`). The predictor and final GNN are unchanged (z only), so rewards
  and the RL vs top-K comparison stay comparable.
- **STOP warmup `rl.ppo.stop_warmup_iters: 30`**: the STOP logit is the constant logit(init_stop_prob) (no gradient)
  for the first 30 iterations, so the remover learns on full-depth paths before STOP can collapse. Warmup evals are
  logged (`stop_warmup` column) but are never the checkpoint and do not count toward patience. Does not steer toward
  top-K. A run that ends inside the warmup keeps its last policy (warning).
- **λ grid** 0.02 / 0.04 / 0.08 (with final GNNs); **λ 0 control** and **λ 0.01 / 0.06** agents, final GNN only if the
  agent prunes (`final_gnn.py --skip-if-keep-all`: greedy val keep ≥ 0.999 → skipped, since the final GNN would be the
  full-graph top-K keep 1.0 baseline); **2nd PPO seed at λ 0.04** (`rl.ppo.seed`, default = `rl.seed`; split, halves
  and predictor stay on `rl.seed`) to measure run-to-run noise.
- **Feature-permutation check** in `rl/diagnose_removal.py` → `feature_importance_{FC}_{TEST}.csv`: per agent and
  feature, the val forced-path AUC (mean R² over levels 1–19) with that feature permuted across edges within each
  subject, and P(STOP) on the full graph, intact vs permuted.
- PPO batch 4096 and patience 10 unchanged. GNN training unchanged (max 300 epochs, min 80, patience 40, 1 retry).
- Output dir `rl_ppo_v4` (export → `code_outputs/rl_ppo_v4`); the v3 predictor is copied in (same model and data).

Cluster commands (tmux, repo folder):
```bash
mkdir -p /scratch/bng/cartbind/data/RL_outputs/rl_ppo_v4/FC55/GF
cp -r /scratch/bng/cartbind/data/RL_outputs/rl_ppo_v3/FC55/GF/predictor /scratch/bng/cartbind/data/RL_outputs/rl_ppo_v4/FC55/GF/
# 1. core: agents + final GNNs
for lam in 0.02 0.04 0.08; do
  python rl/train_agent.py --tests GF --set rl.sparsity_lambda=$lam && \
  python rl/final_gnn.py --tests GF --set rl.sparsity_lambda=$lam
done
# 2. control + extra agents, then the diagnostics
for lam in 0 0.01 0.06; do python rl/train_agent.py --tests GF --set rl.sparsity_lambda=$lam; done
python rl/train_agent.py --tests GF --set rl.sparsity_lambda=0.04 rl.ppo.seed=1 rl.variant=s1
python rl/diagnose_removal.py --tests GF
# 3. final GNNs for the control/extras, only if their agent removes edges
for lam in 0 0.01 0.06; do python rl/final_gnn.py --tests GF --set rl.sparsity_lambda=$lam --skip-if-keep-all; done
python rl/summarize.py
```
Estimated 6–9 h typical (agents 0.4–1.8 h each depending on pruning depth, ~0.73 s per 1k removal steps; final GNNs
~0.5 h each); worst case > 8 h. Ordered so the core results and diagnostics finish first.

Success: v4 removal curves above random (ideally ≥ weakest-|FC|-first); greedy objective beats the best fixed
weakest-|FC|-first level (−0.0088 at λ 0.04, −0.0018 at 0.02); P(STOP) varies along the path; the feature-importance
table shows which of z / sign / |FC| the agent uses.

## Results (2026-12-07): RL v4 (`code_outputs/rl_ppo_v4/`)
Frozen reward predictor (v3, copied): val R² 0.091 full / 0.028 empty. Forced-path AUC = mean val R² over keep levels
5–95% with STOP ignored (`removal_quality`): weakest-|FC|-first 0.0706, random 0.0626.

| run | AUC | greedy val keep | greedy val gain vs keep-all | final GNN test R² |
|---|---|---|---|---|
| λ 0 | 0.0670 | 1.00 | 0 | (keep all) |
| λ 0.01 | 0.0604 | 1.00 | 0 | (keep all) |
| λ 0.02 | 0.0515 | 1.00 | 0 | 0.096 |
| λ 0.04 | **0.0706** | 0.89 ± 0.29 | −0.0014 (test +0.0025) | 0.084 |
| λ 0.04, PPO seed 1 | 0.0669 | 0.97 ± 0.16 | −0.0005 | – |
| λ 0.06 | 0.0482 | 0.04 | +0.0009 | 0.029 |
| λ 0.08 | 0.0374 | 0.00 | −0.018 (weakest-|FC|-first at 40%: −0.029) | 0.031 |

Top-K v2 test R²: 0.098 (keep 1.0), 0.093 (0.8), 0.087 (0.6), 0.085 (0.4). **RL still does not beat top-K.**
- **The remover improved.** Every v3 agent was at or below random (AUC 0.048–0.062). In v4, 3 of 7 are above random and
  λ 0.04 matches weakest-|FC|-first on average (better at keep 10–20%, worse at 40–60%). Large run-to-run spread
  (λ 0.04 seeds 0 / 1: 0.0706 / 0.0669; λ 0.02: 0.0515).
- **FC features.** Permuting `abs` drops the AUC by 0.011 (λ 0) and 0.007 (λ 0.04), i.e. to random or below; `z` and
  `sign` ≈ 0. In four agents permuting `z` *raises* the AUC (z used harmfully). The STOP warmup changed at the same time,
  so the z-only + warmup ablation (B) is needed to attribute the gain. Kept as the default (user decision): no
  deployment cost, since the policy recovers raw FC from z with the train edge scaler, which the predictor needs anyway.
- **STOP is the bottleneck.** P(STOP) is flat along the forced path (< 0.04 change from 100% to 5% keep) and does not
  move when any edge feature is permuted: the STOP head ignores the graph. The λ 0.04 agent's own order at a fixed 60%
  keep would give −0.0063 (weakest-|FC|-first −0.0088), but its greedy STOP gives −0.0014.
- **The threshold greedy rule does not match the trained policy.** During training the sampled policy keeps ~80% (λ 0.06)
  and ~55% (λ 0.08); the greedy rule (STOP iff p ≥ 0.5) keeps 4% and 0%, because p ≈ 0.2 / 0.06 never reaches 0.5. At
  λ 0.04 (p ≈ 0.63) it is all-or-nothing again (8% of test subjects at 0 edges, 84% at 100%). The same rule picks the
  checkpoint and builds the final-GNN graphs.
- After the warmup, P(STOP) at step 0 rises within ~20 iterations (λ 0: 0.05 → 0.59 at iteration 51 → 0.95); λ ≤ 0.02
  agents are checkpointed at iterations 50–70.
- For the write-up: the agent can't see y, and the frozen predictor is trained to use every edge, so in expectation
  removing edges can only raise its error. The attainable claim is "same R² with fewer edges / better than top-K at
  equal keep", not a better R² than the full graph under the frozen predictor.

**The `rl-variant-sweep` branch** (1 commit, based on 3249c8a, before v3/v4). Ported by hand: the median rule and fixed
keep. Not ported: the 19-variant sweep (tunes v3 at λ 0.02, where every agent keeps all edges) and `action_sizes` (step
size is not the bottleneck). Not merged: main has changed `rl/policy.py`, `ppo.py`, `train_agent.py` and `setup.py` since.

## Change (2026-12-07): median greedy STOP rule, fixed keep, z-only ablation (user decisions: A + B + C, keep 80% added)
| Key | Default | Effect |
|---|---|---|
| `rl.greedy_stop` | `threshold` | `median`: STOP once P(stopped by t) = 1 − Π_{s≤t}(1 − p_s) ≥ 0.5 along the greedy path (the median of the policy's stopping time; same as threshold at step 0). Used by `run_greedy` in agent evals / checkpoint, final metrics, `final_gnn.py` masks |
| `rl.fixed_keep` | `null` | A 5% level, e.g. 0.8: no STOP action. The STOP logit is forced to ∓1e9 before / at step s = (1 − keep)·n_steps (no gradient), so sampling, log-probs (STOP terms exactly 0), H(STOP) = 0 and both greedy rules are exact without separate code paths; removal entropy is dropped at the forced STOP state. The STOP warmup is off. Only which edges is learned |
| `rl.agent_variant` | `null` (= `rl.variant`) | The variant whose agent a run uses (`main` = the main run): a median-rule final GNN on an existing agent goes to `lam{λ}_median/final`, reading `lam{λ}/agent` |

- With the defaults, results are unchanged: `greedy_action('threshold')` equals the old `act(greedy=True)` (tested).
- `load_agent` rebuilds an agent from its own saved `rl` block (policy, n_steps, fixed keep): `saved_rl_cfg` replaces
  `saved_policy_cfg`.
- `greedy_metrics` gains `keep0_frac` / `keep_all_frac` (subjects at 0% / 100%). Agent and final metrics record
  `greedy_stop` and `fixed_keep` (final also `agent_variant`); `agent_runs_*` shows them.
- `--skip-if-keep-all` only skips when the agent's metrics used the same rule.
- `rl/diagnose_removal.py` scores every agent under **both** rules, without retraining: `greedy_rules_{FC}_{TEST}.csv`
  (run × rule × split: objective, gain vs keep-all, R², keep mean / SD, fraction at 0% / 100%), and
  `fixed_keep_{FC}_{TEST}.csv` (each fixed-keep agent at its own level vs weakest-|FC|-first and random there).
  `removal_objective` uses each agent's own rule (`agent_greedy_stop` column).
- `rl/summarize.py`: fixed-keep runs are separate points on `rl_vs_topk` (not part of the λ curve).
- Variant names are letters, digits and `-` (no `.` or `_`): `keep80`, `zonly-s1`.

Cluster commands (tmux, repo folder; output dir stays `rl_ppo_v4`, predictor shared):
```bash
# A. both greedy rules on the existing v4 agents (no training): greedy_rules_FC55_GF.csv
python rl/diagnose_removal.py --tests GF
# B. z-only + warmup at λ 0.04, PPO seeds 0 and 1 (agents only)
python rl/train_agent.py --tests GF --set rl.sparsity_lambda=0.04 'rl.policy.edge_features=[z]' rl.variant=zonly
python rl/train_agent.py --tests GF --set rl.sparsity_lambda=0.04 'rl.policy.edge_features=[z]' rl.ppo.seed=1 rl.variant=zonly-s1
# C. fixed keep 80 / 60 / 40% at λ 0 (λ only adds a constant there), with final GNNs
for k in 80 60 40; do
  python rl/train_agent.py --tests GF --set rl.sparsity_lambda=0 rl.fixed_keep=0.$k rl.variant=keep$k && \
  python rl/final_gnn.py   --tests GF --set rl.sparsity_lambda=0 rl.fixed_keep=0.$k rl.variant=keep$k --no-summary
done
python rl/diagnose_removal.py --tests GF && python rl/summarize.py
# A, follow-up: a median-rule final GNN for each λ whose median row in greedy_rules beats its threshold row, e.g.
python rl/final_gnn.py --tests GF --set rl.sparsity_lambda=0.06 rl.variant=median rl.agent_variant=main rl.greedy_stop=median
```
Read-outs: (A) `greedy_rules` median vs threshold gain per λ; (B) `feature_importance` / `removal_quality` AUC of
`lam0.04_zonly*` vs v4 λ 0.04 (0.0706 / 0.0669) and v3 (0.0591); (C) `fixed_keep` R² minus weakest-|FC|-first at each
level (frozen predictor) and the final GNNs vs top-K v2 at 0.8 / 0.6 / 0.4 (0.093 / 0.087 / 0.085) on `rl_vs_topk`.

## Results (2026-12-07, round 2): median STOP, z-only, fixed keep (`code_outputs/rl_ppo_v4/`)
FC55 × GF. Reference = top-K v2 personal masks, test R² on split seed 0 (the RL split) and the 5-split mean ± SD:
full 0.0968 (0.0982 ± 0.0026), 0.8 0.0889 (0.0935 ± 0.0069), 0.6 0.0767 (0.0872 ± 0.0075), 0.4 0.0905 (0.0846 ± 0.0052).
Each RL final GNN is one training seed, so test-R² differences below ~0.01 are within seed noise.

**A. Median greedy STOP rule** (`greedy_rules_FC55_GF.csv`, no retraining)
- λ 0.06: fixes the all-or-nothing behaviour. Threshold: 4% keep, 89% of subjects at 0 edges, frozen-predictor val R²
  0.032. Median: 84 ± 10% keep, no subject at 0% or 100%, val R² 0.087, objective gain vs keep-all −0.0056 val /
  −0.0075 test (threshold +0.0009 / −0.0006). Best learned-STOP result so far.
- STOP still adds nothing over a fixed level: weakest-|FC|-first at a fixed 85% gives val R² 0.089; at 55% its λ 0.06
  gain is −0.0178; random order at 60% gives −0.0050 (≈ the agent's −0.0056).
- λ 0.08: median keeps 48%, val R² 0.034, gain +0.015 (worse than keep-all): its remover is the worst (AUC 0.037).
  λ 0.04 / s1 / zonly*: median keeps ~99% (the subjects with p_stop ≥ 0.5 at step 0 keep all under both rules), gain ≈ 0.
  λ ≤ 0.02: keep all under both rules.
- Meaning: median matches the policy PPO trained, and under it a learned STOP acts like a fixed level set by λ, not a
  per-subject choice (consistent with the flat P(STOP) along the path).

**B. FC features** (forced-path AUC at λ 0.04; random 0.0626, weakest-|FC|-first 0.0706)

| policy | PPO seed 0 | PPO seed 1 |
|---|---|---|
| z only + warmup | 0.0647 | 0.0618 |
| z + sign + abs + warmup (v4) | 0.0706 | 0.0669 |
| v3: z only, no warmup | 0.0591 | – |

- The features add ~0.005–0.006 in both seeds and the warmup about as much; only the feature runs reach top-K level.
  Supports keeping `[z, sign, abs]`. Caveats: 2 seeds; the s1 feature agent shows ~0 permutation importance for abs.
- Greedy behaviour is unchanged (λ 0.04 zonly keeps all or prunes to 0; zonly-s1 has 20% of subjects at 0 edges).

**C. Fixed-keep removers** (λ 0; `fixed_keep_FC55_GF.csv`, `rl_results.csv`)

| keep | frozen-predictor val R²: agent / weakest-\|FC\| / random | final GNN test R² (val) | top-K test, split 0 (5-split mean) |
|---|---|---|---|
| 0.8 | 0.0874 / 0.0889 / 0.0805 (test 0.0857 / 0.0829) | **0.0966** (0.0995) | 0.0889 (0.0935) |
| 0.6 | 0.0674 / 0.0838 / 0.0721 (failed run) | 0.0762 (0.0802) | 0.0767 (0.0872) |
| 0.4 | **0.0758** / 0.0724 / 0.0589 (test 0.0699 / 0.0684) | 0.0785 (0.0807) | 0.0905 (0.0846) |

- keep40 is the first RL remover that beats top-K on the RL objective (val and test; on val at every level 0.35–0.6).
  It needed 250 iterations (184 min) to peak.
- keep80's final GNN (0.0966) equals the full graph (0.0959–0.0968) with 20% fewer edges, +0.008 over top-K at 0.8 on
  the same split, but within one top-K seed SD of the 5-split mean.
- keep40's frozen-predictor advantage does not carry over to a retrained GNN (0.0785 vs top-K 0.0905, same split): the
  agent learns which edges this predictor (trained with random masks) can lose, which a retrained GNN does not reward.
- keep60 is an early-stopping artifact: best eval at iteration 10 (R² 0.067, below random), then 10 evals without
  beating it, so patience ended the run at iteration 110. keep40 did not pass its iteration-20 value until iteration 60.
- Sampling stays near random: removal entropy stays at ~99% of its maximum for the whole run (keep40 0.923 → 0.917, max
  12/13 ≈ 0.923). The greedy order improves while rollouts stay almost uniform, so val evals are noisy and patience
  trips easily.

**Overall.** Removal order is at top-K level (features + warmup; fixed keep beats top-K on the predictor at 40%). STOP,
under the right rule, gives sensible keep levels but no per-subject benefit over a fixed level. Final GNNs: RL ≈ top-K;
keep80 is the best RL number (full-graph R² at 80% keep) but rests on one seed. Write-up claim so far: "RL matches top-K
/ full-graph R² with 20% fewer edges", not "RL beats top-K".

**Proposed next steps (not decided; user chose to record only, 2026-12-07)**
1. Rerun keep60 with longer patience (config only), and use patience 30 for later fixed-keep runs:
   `python rl/train_agent.py --tests GF --set rl.sparsity_lambda=0 rl.fixed_keep=0.6 rl.ppo.patience=30 rl.variant=keep60-p30`, then its final GNN.
2. Median-rule final GNN at λ 0.06 (agent exists):
   `python rl/final_gnn.py --tests GF --set rl.sparsity_lambda=0.06 rl.variant=median rl.agent_variant=main rl.greedy_stop=median`
3. Final-GNN seed repeats (small code change): `rl.final_seed` (default null = `rl.seed`) for stage-3 training only, so
   keep80, keep40 and the full graph can be retrained with seeds 1 and 2 on the same split. Needed before claiming
   keep80 ≥ top-K.
4. To discuss (design change): close the frozen-predictor → retrained-GNN gap, e.g. train the reward predictor on
   weakest-|FC|-first masks as well as random ones.
- Not proposed now: median as the default rule (would change v1–v4 reproduction).

## Change (2026-12-07): FC180 data (seed-based, Glasser 180), GF CSV (user request)
New cluster. FC21/FC55 data now under `/external/rprshnas01/tigrlab/scratch/bng/cartbind/data/UKB_new_data/combined_data_no_outliers/`
(configs still point at the old `/scratch/bng/...` paths, to update when FC180 goes into top-K/RL).

**Source.** `/external/rprshnas01/netdata_kcni/dflab/team/ma/ukb/imaging/seed_based_correlation/{eid}.txt`, 30,949 files.
From "Opposing brain signatures of sleep in task-based and resting-state conditions" (Nat Commun 2023,
doi 10.1038/s41467-023-43737-7): resting-state, HCP-MMP1.0 with left and right regions merged (180), FSL dual regression
with each region as a seed, mean over each target region. The paper then divided rows by the diagonal; the files are
before that step. (`rdsa_connectivity_*.npy` in the parent folder is the task representational connectivity, not used.)

**File format** (checked on 1,000–2,000-file samples, no EIDs printed):
- 180 rows × (label + 180 values). Row labels `V1_ROI`, … in a varying order (78 orders in 200 files): match rows by label.
- Columns are in Glasser index order in every file (recovered from the data: own region = row max in 99% of group-mean
  rows; fixed order wins in 1,842/1,842 testable files).
- ~1.7% of files repeat rows (identical copies; keep the first); ~1.2% have an empty or NaN seed row (dropped).
- Values are dual-regression betas: diagonal median 0.92, off-diagonal mean −0.05, tails to about −4 / +2.7, asymmetric
  (corr(M, Mᵀ) median 0.35). Dividing by the diagonal makes it worse (16% of subjects have a diagonal < 0.1).
- After z-scoring each row over its off-diagonal: i→j vs j→i r = 0.75 within subject and 0.78 across subjects per pair
  (99.3% of pairs > 0.5; raw: 0.34). So the asymmetry is mostly per-seed offset and scale.
- GF overlap: 28,536 of 65,293 GF subjects have a file (the paper processed an older UKB release, ~31k subjects).

**Preprocessing (proposed, default of the script):** row z-score (off-diagonal) → (Z + Zᵀ)/2 → 16,110 undirected edges;
the pipeline's per-edge z-score is applied later as usual. `--edge-value raw` gives (M + Mᵀ)/2 instead. The raw seed
means, seed SDs and brain-wide mean are kept as extra columns, so the brain-wide-mean decision can wait.

**Script:** `data_prep/make_fc180_csv.py` (tests: `tests/test_make_fc180_csv.py`, synthetic files only). It keeps every
column of the old GF CSV for subjects with a valid file, in the old row order, and appends `FC180 (A-B)` (16,110; the
`parse_region_map` format), `FC180_seed_mean (A)`, `FC180_seed_sd (A)`, `FC180_global_mean`. Output (never the FC21/FC55
file): `.../UKB_new_data/combined_data_FC180_{rowz|raw}_no_outliers/combined_data_GF_no_outliers.csv`, so configs only
need another `paths.data_dir`. Prints aggregate counts and a QC line (fraction of seeds whose max is their own region).
```bash
python -u data_prep/make_fc180_csv.py --test GF --limit 200 --workers 4   # smoke (writes *_limit200.csv; delete after)
python -u data_prep/make_fc180_csv.py --test GF --workers 8               # full: ~28.2k rows, ~5 GB; job with 32 GB RAM
```

**First full run (2026-12-07, cluster):** 28,536 GF subjects with a file → `ok` 27,815 + `ok_deduplicated` 447 =
**28,262 rows** × 20,585 columns (old 4,114 + 16,110 edges + 360 seed stats + global mean), 6.14 GB CSV, 27 min (files
read in ~2 min, the rest is CSV writing). Dropped: empty seed row 197, NaN seed row 77. QC (fraction of seeds whose
strongest column is their own region): p1 0.556, p5 0.672, median 0.878; 7 subjects < 0.3 (kept in this first file).
Not comparable 1:1 with FC21/FC55 (regression betas between cortical regions vs ICA full correlation); FC55 can run on
the same subjects (its columns are in the FC180 file).

## Change (2026-12-08): FC180 round 2, data rebuild + top-K support (user decisions)
Decisions: (1) drop the 7 QC failures; (2) Parquet copy next to the CSV; (3) seed means / SDs as an optional node
feature; (4) data + top-K now, **RL with FC180 is a separate design round** (16,110 edges: episode length / action
space); (5) FC180 top-K baseline = the same fixed GATv2 as the FC55 v2 baseline, with a smaller batch chosen by a GPU
memory benchmark (FC180 graphs are near-complete: ~32k directed edges per subject at keep 1.0, so batch 512 needs tens
of GB per GATv2 layer); (6) no FC180 network groupings yet (all regions "Other" in the summaries).

- `data_prep/make_fc180_csv.py`: `--min-diag-frac 0.3` (default; status `low_qc`), writes a `.parquet` copy next to the
  CSV (`--formats csv parquet`; FC180 columns float32 = what the loader makes of the CSV values),
  `--write-region-file` → `region_names/FC180_regions.txt` (16,110 edges, Glasser order; a test checks it).
- `common/data.py`: `load_subject_table(..., fc_types=None)` reads the Parquet copy when it exists, and with `fc_types`
  only `eid` + demographics + target + those FCs' edges (+ node stats); same rows and the same column order for CSV
  and Parquet. `model.node_stats: true` → `extract_arrays` gives `X_node` (N, nodes, S) from
  `fc_types.<FC>.node_stat_prefixes`, and `prepare_splits` z-scores each (node, stat) on train (`preprocessors['node']`)
  → `node_feats`.
- `common/models.py`: `node_stat_dim > 0` adds `node_stat_proj = Linear(S, embedding_dim)` to the node-ID embedding.
  Initialised like the embedding (weights N(0, 0.02), bias 0) rather than Kaiming as first planned: with S = 2 Kaiming
  would start ~70× larger than the embedding. Created after all other modules, so with node stats off the parameters,
  init and checkpoints are unchanged (tested). `forward_dense` (RL) raises with node stats; `rl/setup.py` refuses
  `model.node_stats`.
- `common/loader.py`: `GraphTensors.from_arrays` builds the stacked tensors in chunks without per-subject `Data` objects
  (FC180 at keep 1.0 would need ~20 GB RAM for them); bit-identical to `GraphTensors(build_graphs(...))` for both
  formats, any keep / mask / self-loop weight (tested). `topk/run_sweep.py` and `run_optuna.py` use it through
  `stage_split` (PyG lists only for `training.loader: pyg`), so existing results are unchanged. `node_feats` are carried
  by `build_graphs`, `GraphTensors` and the batches.
- Configs: `fc_types.FC180` and `model.node_stats: false` in `topk.yaml`; `configs/topk_gat_fc180.yaml` and
  `configs/topk_gat_fc180_stats.yaml` (node stats + global mean), see the updates below.
- `tests/bench_training.py`: FC180, several `--batch-size` values, peak GPU memory, `--config` for the model block,
  `--loaders`. Tests: `tests/test_fc180_support.py`, `tests/test_fc180_pipeline.py`, more in `test_make_fc180_csv.py`.
- `requirements.txt`: `pyarrow`.

**Update (2026-12-08, user decisions): old cluster, FC180 only, 3 seeds, no node-stats runs.** Work is back on the old
cluster (`/scratch/bng/cartbind/...`; the FC180 file is in the shared scratch). `configs/topk_gat_fc180.yaml`: data
`/scratch/bng/cartbind/data/UKB_new_data/combined_data_FC180_rowz_no_outliers`, output
`/scratch/bng/cartbind/data/RL_outputs/topk_gat_fc180`, `eid_dir` / `region_dir` from `topk.yaml`, `sweep.fc: [FC180]`,
**`sweep.seeds: [0, 1, 2]`** (6 keep levels × 3 seeds = 18 runs), `training.batch_size: 32` placeholder. No FC21 / FC55
reruns for now (FC55 on the same subjects stays possible with `--fc FC55 FC180`). The node-stats config is kept but not
run. `make_fc180_csv.py` defaults now use the `/scratch` paths (seed files still from the dflab folder, `--sbc-dir`).

Cluster steps (old cluster, repo folder):
```bash
pip install --no-cache-dir pyarrow
python -u data_prep/make_fc180_csv.py --test GF --workers 8 --overwrite 2>&1 | tee ../fc180_gf.log   # expect low_qc 7, 28,255 rows
python tests/bench_training.py --device cuda --fc FC180 --models gatv2 --loaders tensor --keep 1.0 --subjects 28000 \
    --batch-size 16 32 64 --epochs 1 --config configs/topk_gat_fc180.yaml        # → training.batch_size
python topk/run_sweep.py --config configs/topk_gat_fc180_stats.yaml --keep 1.0 0.2 --seeds 0 --max-subjects 2000 --max-epochs 3   # smoke
python topk/run_sweep.py --config configs/topk_gat_fc180_stats.yaml              # full (see the 1-seed update below)
```

**Update (2026-12-08, later, user decision): the run uses the summaries removed by row z-scoring.**
`configs/topk_gat_fc180_stats.yaml` (base `topk_gat_fc180.yaml`, output `.../RL_outputs/topk_gat_fc180_stats`):
`model.node_stats: true` (seed means / SDs as node features) and `FC180_global_mean` added to `demographics.numeric`
(z-scored on train like age and head motion; config only, no code change). It replaces the unrun
`topk_gat_fc180_nodestats.yaml`. The plain `topk_gat_fc180.yaml` stays as the later comparison (what the summaries
add). Reading the results: keep 0.0 is no longer demographics-only but demographics + global mean + seed stats (node
features reach the readout without edges); keep > 0 shows what the edges add on top.

**Update (2026-12-08, later): batch 128, 1 seed.** GPU benchmark on the old cluster (FC180, GATv2, keep 1.0, 28k
subjects, `tests/bench_training.py`):

| batch | s/epoch | peak GPU |
|---|---|---|
| 16 | 56.0 | 12.6 GB |
| 32 | 54.2 | 19.2 GB |
| 64 | 53.5 | 32.2 GB |
| 128 | 53.3 | 58.2 GB |

Compute-bound (each epoch is the same ~630M edge evaluations), so batch size does not change speed. Chosen: batch 128,
the largest that fits comfortably in 96 GB and the closest to the FC55 baseline's 512, with lr 0.005 unchanged (revisit
if the smoke run is unstable). Seeds: **1 seed (seed 0, also the RL split) for now** (user decision), so 6 runs, about
5–9 h (min 80 epochs × ~54 s at keep 1.0; lower keep levels are cheaper). More seeds later with `--seeds 1 2`.
```bash
python topk/run_sweep.py --config configs/topk_gat_fc180_stats.yaml --keep 1.0 0.2 --max-subjects 2000 --max-epochs 3   # smoke
python topk/run_sweep.py --config configs/topk_gat_fc180_stats.yaml              # full: 6 runs
```
Open: more seeds; FC180 network groupings; the plain-config comparison run; the RL round.

## Change (2026-12-08): FC180 plain run + FC55 GCN under the GATv2 v2 setup (user request)
The FC180 stats run (node stats + global mean, seed 0) is done (`code_outputs/topk_gat_fc180_stats`). Next:
1. **FC180 plain, seed 0** (user choice: neither node stats nor the global mean): `configs/topk_gat_fc180.yaml`, no
   change needed. Against the stats run it shows what the two summaries add together, and keep 0.0 is demographics-only.
2. **FC55 GCN, seeds 0–4:** new `configs/topk_gcn_v2.yaml` = `topk_gat.yaml` with only `model.type: gcn` and the output
   dir (`/scratch/bng/cartbind/data/RL_outputs/topk_gcn_v2`), so data, splits, keep levels, model sizes and training
   (batch 512, lr 0.005, max 300, min 80, patience 40, collapse retry 1) match the GATv2 v2 baseline (a test checks
   this). Model-level differences: no heads, `edge_dropout` is DropEdge, signed-normalized `edge_weight` + self-loops.
   30 runs.

```bash
# smoke runs in their own folders (a finished smoke run in the real output dir would make the full run skip it)
python topk/run_sweep.py --config configs/topk_gat_fc180.yaml --keep 1.0 0.2 --max-subjects 2000 --max-epochs 3 --no-summary \
  --set paths.output_dir=/scratch/bng/cartbind/data/RL_outputs/smoke_fc180
python topk/run_sweep.py --config configs/topk_gcn_v2.yaml --keep 1.0 --seeds 0 --max-subjects 2000 --max-epochs 3 --no-summary \
  --set paths.output_dir=/scratch/bng/cartbind/data/RL_outputs/smoke_gcn
# full runs
python topk/run_sweep.py --config configs/topk_gat_fc180.yaml   # 6 runs
python topk/run_sweep.py --config configs/topk_gcn_v2.yaml      # 30 runs
```

## Change (2026-12-09): GCN diagnosis + fix grid, edge features for top-K, median-STOP λ sweep (RL v5), top-K similarity (user decisions)

**GCN top-K v2 (`code_outputs/topk_gcn_v2`) does not seed-collapse; it underfits everywhere.** Test R² ≈ 0.040 at every
keep > 0 (0.039–0.042; demographics-only 0.031; GATv2 v2 0.075–0.098). Train R² is only 0.045–0.06 (GATv2 0.13–0.18),
so it is not overfitting. The collapse-retry rule (`min_drop` 0.02, calibrated on GATv2) fired on 29/30 runs, which
doubled the run time for nothing. FC adds ~0.01 val R², so `flag_collapsed` skips the check and `collapsed_runs.csv`
is empty. Hypothesis: on dense signed z-score graphs the degree normalisation makes messages tiny (keep 1.0: deg ≈ 44,
ŵ ≈ z/44), z has mean 0 so neighbour messages cancel on average, and after 3 layers with no residual the conv bias
drowns them out. keep 0.2 (sparser) is the GCN's best level, which is consistent with that. The GATv2 has
`residual=True` and softmax attention (no shrinkage); the GCN had no residual.

**Decisions (user, 2026-12-09).**
| Topic | Decision |
|---|---|
| GCN grid | Retry off; 6 keeps × 5 seeds each: 1 layer, 2 layers, DropEdge 0, lr 1e-3 (config only); residual, residual + 2 layers (new `model.residual`); raw signed FC as the GCN weight (`graph.edge_value=raw`), plain and residual. The GCN takes one weight per edge, so raw FC rather than [z, sign, abs] (user decision) |
| Ridge | Linear reference: ridge on top-K-masked z-edges + demographics, α on val (`topk/ridge_baseline.py`) |
| GATv2 edge features | `graph.edge_features: [z, sign, abs]` and `[sign, abs]` (= raw FC split into sign and magnitude, no deviation) at keep 1.0 / 0.6 / 0.2 × seeds 0–2; reference `topk_gat_v2` (z only). Top-K only: the RL predictor / final GNN stay [z] (a later design round if this helps) |
| STOP rule | **median** from now on (v5). The threshold rule does not match the stochastic policy PPO trains: with a flat P(STOP) it gives all-or-nothing keeps (λ 0.06: 4% keep / val R² 0.032 under threshold vs 84% / 0.087 under median) |
| λ | Fresh median-checkpointed agents at **0.04, 0.05, 0.06, 0.07, 0.08** (≤ 0.02 keeps all under both rules; 0.04 is where pruning starts; 0.08 prunes too deep with a poor remover). Final GNN per λ with `--skip-if-keep-all` |
| Fixed keep | Not for now (user decision) |
| Policy features | Keep `[z, sign, abs]` (+0.005–0.006 forced-path AUC over z only in both PPO seeds ≈ 70% of the random → top-K gap; only the feature runs reach top-K level; no deployment cost) |
| Refinement (deferred) | Agreed design, to run after v5 picks λ (λ 0.06 was the candidate): 2 rounds; fine-tune the reward predictor on **half A only** (the agent never trains on A, and its masks use only FC + demographics) with **only the agent's greedy (median) stopped masks**, warm-started; then fine-tune the agent (warm start) on the new predictor; a fresh final GNN per round. Caveat noted: the reward also scores intermediate states, which stopped masks don't cover; monitor the predictor's R² on random / top-K masks for forgetting. Third round only if round 2 still moves val final-GNN R² by more than ~0.005 |
| Similarity | New analysis: how close is the agent's choice to top-K at a forced keep level? |

**Code.**
- `common/models.py`: `GCNNet(residual=...)` / `model.residual` (default false): `conv(x) + skip(x)` before BN/ELU,
  skip = identity or a bias-free Linear when the dims differ; created after every other module, so with residual off the
  state dict, init and outputs are bit-identical (tested). `forward_dense` matches. `GATv2Net(edge_dim=...)`;
  `build_model(..., edge_dim)` (GCN refuses `edge_dim != 1`).
- `common/data.py`: `graph.edge_features` (`graph_edge_features`, default `[z]` = the configured `edge_value`, unchanged),
  `fc_rms`, `edge_feature_stack` (same definitions as the RL policy: sign of raw FC, |raw FC| / train RMS; raw from
  the train edge scaler). `prepare_splits` gives `edge_vals` (N, E, F) for other features (needs `edge_value:
  standardized`); `rank_scores` (top-K) unchanged. `build_graphs` / `GraphTensors.from_arrays` carry (2k, F) edge
  attributes (edge_attr format only). `run_sweep` / `run_optuna` pass `edge_dim`. `rl/setup.py` refuses other
  `graph.edge_features`.
- `topk/ridge_baseline.py` + `configs/topk_ridge.yaml` (output `topk_ridge`): exact closed-form ridge path from one
  eigendecomposition (checked against sklearn), α ∈ logspace(−1, 7, 17) chosen on val MSE, test once; results.csv with
  the run_sweep columns + `alpha`, then the usual summary and export. Recomputed in full on every run.
- `topk/compare_runs.py`: `--runs LABEL=DIR ...` → `{out}/summary/compare_{metric}_by_keep.csv` (test and train R²,
  mean ± SD by keep per run) and `compare_{FC}_{TEST}.png`, exported (`code_outputs/topk_compare`).
- `configs/rl_v5.yaml` (`base: rl.yaml`, `rl.greedy_stop: median`, output `rl_ppo_v5`); v4 reproduction unchanged.
- `rl/similarity.py` + `rl/diagnose_removal.py` → `topk_similarity_{FC}_{TEST}.csv/.png`: per agent run × split, at
  every forced level (scope `forced`) and at the agent's own greedy masks (scope `greedy`, its own STOP rule): overlap
  and **excess = (overlap − keep)/(1 − keep)** (0 = random, 1 = identical) vs each subject's top-|raw FC| (`top_fc`),
  top-|z| (`top_z`) and a population ranking (`shared`: mean within-subject |FC| rank over half B, ≈ the shared
  frequency mask at every level); pairwise Jaccard between masks (agent vs top-K: how personal); fraction of kept edges
  with positive FC; retention correlation across edges; Spearman ρ between removal step and |raw FC| (> 0 = weak edges
  first). Run `random` = sanity check (excess ≈ 0). Deviation from the plan: the per-network retention difference was
  replaced by the edge-level retention correlation (the existing `network_retention_*` tables already cover networks).
- Tests: `tests/test_edge_features.py`, `tests/test_similarity_ridge.py`, similarity checks in
  `tests/test_rl_pipeline.py`. 295 fast tests + `pytest -m slow` pass.

**Batch (`jobs/batch_2026-12-09.sh`, cluster, tmux, repo folder).** Smoke runs first (2,000 subjects, 3 epochs, own
dirs; a failed smoke skips only its lane), then three lanes in parallel. Each step is logged to
`logs/batch_2026-12-09/<step>.log`; failures go to `FAILED.txt` and the lane moves on.
```bash
bash jobs/batch_2026-12-09.sh 2>&1 | tee ../batch_2026-12-09.out
# options: GPU_GCN=0 GPU_GAT=1 GPU_RL=2 (one GPU per lane), RL_LANES=1 / GCN_LANES=1 (if the GPU runs out of memory)
```
| lane | steps | estimated time (alone) |
|---|---|---|
| GCN | 8 variants, 2 at a time (`topk_gcn_v3_{l1,l2,de0,lr1e-3,res,res-l2,raw,res-raw}`) → ridge (`topk_ridge`) | ~1 h per variant (v2 took ~1.7 h with every run retried), ridge ~15 min |
| GAT | `topk_gat_v3_zsa`, then `topk_gat_v3_sa` (9 runs each) | ~3 h each |
| RL-A | v4 diagnostic (adds `topk_similarity` for every v4 agent) → v5 λ 0.06, 0.04, 0.05 (agent + final) | ~15 min + ~1.5–2.3 h per λ |
| RL-B | v5 λ 0.08, 0.07; after both RL lanes: v5 diagnostic + summary | ~1.5–2.3 h per λ |
| end | `topk/compare_runs.py` → `topk_compare` (GAT v2 / zsa / sa, GCN v2 + 8 variants, ridge); `test_no_participant_data.py` | minutes |

≈ 25 GPU-hours in total: ~12–16 h wall-clock on one shared GPU, ~6–8 h with one GPU per lane.

Read-outs when back: `grep -c . logs/batch_2026-12-09/FAILED.txt`; `code_outputs/topk_compare/` (does any GCN variant
leave ~0.04, GCN vs ridge, GATv2 z vs sign+|FC| vs all three); `code_outputs/rl_ppo_v5/summary` (`greedy_rules`,
`rl_vs_topk`, `agent_runs`: keep and objective per λ under median → the refinement λ); `topk_similarity_FC55_GF.*` in
`code_outputs/rl_ppo_v4` and `rl_ppo_v5` (excess over random per keep level).

## Results (2026-12-10): batch 2026-12-09
**Completeness.** Complete: 8 GCN variants (30/30 runs each), ridge (30/30), GATv2 `[z,sign,abs]` / `[sign,abs]`
(9/9 each), v4 diagnostic with the similarity tables, v5 λ 0.04 / 0.05 / 0.06 (agent + final GNN), v5 diagnostic +
summary, `topk_compare`. `test_no_participant_data.py` passes. **Failed: v5 λ 0.07 and 0.08 agents.** Both finished
setup, then crashed within their first 10 PPO iterations (no eval, no `last.pt`), so no final GNNs. Both ran in RL lane
B at the same time as lane A's agents and the GCN/GAT lanes on one GPU, which points to OOM. Unconfirmed: the logs are
on the cluster only. Rerun alone:
```bash
grep -iE "error|memory" logs/batch_2026-12-09/rl_v5_agent_lam0.0[78].log | tail
for lam in 0.08 0.07; do
  python rl/train_agent.py --config configs/rl_v5.yaml --tests GF --overwrite --set rl.sparsity_lambda=$lam && \
  python rl/final_gnn.py   --config configs/rl_v5.yaml --tests GF --skip-if-keep-all --no-summary --set rl.sparsity_lambda=$lam
done
python rl/diagnose_removal.py --config configs/rl_v5.yaml --tests GF && python rl/summarize.py --config configs/rl_v5.yaml
```

**Top-K, FC55 × GF, test R² mean over 5 seeds** (`code_outputs/topk_compare`)
| run | 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | train R² @1.0 |
|---|---|---|---|---|---|---|---|
| ridge | 0.025 | 0.093 | 0.107 | 0.111 | 0.116 | **0.120** | 0.163 |
| GCN residual + raw FC | 0.031 | 0.089 | 0.102 | 0.104 | 0.105 | 0.112 | 0.154 |
| GCN residual, 2 layers | 0.031 | 0.082 | 0.098 | 0.105 | 0.108 | 0.110 | 0.180 |
| GCN residual | 0.031 | 0.084 | 0.094 | 0.102 | 0.101 | 0.105 | 0.162 |
| GATv2 v2 (z) | 0.031 | 0.075 | 0.085 | 0.087 | 0.094 | 0.098 | 0.166 |
| GCN raw FC (no residual) | 0.031 | 0.057 | 0.062 | 0.065 | 0.065 | 0.070 | 0.085 |
| GCN v2 / 1 layer / 2 layers / no DropEdge / lr 1e-3 | 0.031 | 0.036–0.043 | 0.037–0.041 | 0.037–0.041 | 0.036–0.040 | 0.037–0.040 | 0.044–0.051 |

- **The residual fixes the GCN underfitting**: 0.040 → 0.105–0.112 test R², train R² 0.046 → 0.15–0.18, which
  confirms the "messages shrink, the bias drowns them out" diagnosis. Depth, DropEdge and lr change nothing. Raw FC
  without a residual helps partly (0.070), which supports the "z-scores cancel" part.
- **Ridge beats every GNN at every keep > 0** (0.120 vs best GNN 0.112, GATv2 0.098): the GNNs don't capture even the
  linear FC signal yet. Report it as a baseline. Every curve falls monotonically with sparsity; nothing gains from
  removing edges. Ridge picks α = 1e4 at every keep > 0 (grid up to 1e7).
- **GATv2 edge features** (seeds 0–2, paired vs v2 on the same seeds): `[z,sign,abs]` +0.0056 at keep 0.2, +0.0054 at
  0.6, +0.0001 at 1.0; `[sign,abs]` +0.0047 / +0.0114 / −0.0012, with a much lower seed SD (0.001–0.002 vs
  0.003–0.009). So raw FC helps the GATv2 on sparse graphs, not on the full graph. Only 3 seeds.

**RL v5, median STOP** (final GNN = one training seed on split 0; `code_outputs/rl_ppo_v5`)
| λ | val keep (SD) | greedy val gain vs keep-all | final GNN test R² | forced-path AUC |
|---|---|---|---|---|
| 0.04 | 0.97 (0.03) | −0.0008 | 0.0964 | 0.0663 |
| 0.05 | 0.90 (0.02) | −0.0044 | 0.0899 | 0.0643 |
| 0.06 | 0.82 (0.08) | −0.0064 | **0.0971** | 0.0526 |

Reference, top-K GATv2 v2 on split 0: full 0.0968, keep 0.8 0.0889 (5-split mean 0.0982 / 0.0935). Forced-path AUC:
random 0.0626, weakest-|FC|-first 0.0706.
- Median gives graded keeps. Threshold on the same agents: λ 0.05 / 0.06 prune everyone to 0 edges. λ 0.06 matches
  the full-graph R² at 82% keep, as v4 keep80 did (0.0966). One seed, so within noise of top-K at 0.8.
- STOP is still not personal: one fixed weakest-|FC|-first level beats every agent's own STOP (val gain −0.0088 /
  −0.0133 / −0.0178 vs −0.0008 / −0.0044 / −0.0064). The removers are at or below random (λ 0.06: 0.053) and weaker
  than v4 λ 0.04 (0.0706). Permuting |FC| no longer changes the AUC (auc_drop ≈ 0).

**Top-K similarity** (`topk_similarity_FC55_GF.*` in rl_ppo_v4 / v5; val, forced path; excess 0 = random, 1 = top-K)
- Agents are only weakly top-K-like: excess 0.09–0.12 at 80% keep, 0.20–0.25 at 20%. Spearman ρ between removal step
  and |FC| is 0.24–0.32. The most top-K-like agents are v4 λ 0.04 and λ 0. Agents that don't use |FC| (v4 `s1`,
  `zonly`, keep60) sit at ≈ 0.
- **Much less personal than top-K.** Pairwise Jaccard between masks at 60% keep: agents 0.73–0.92, top-K 0.47, random
  0.43. The agent mostly learns one population-level edge ranking, and not the population |FC| ranking (excess vs the
  shared ranking ≤ 0.19). Retention correlation with top-K is 0.12–0.21.
- Write-up: RL ≈ "drop roughly the same edges for everyone, slightly biased toward weak |FC|". That is not
  personalised top-K, and it doesn't beat it.

**Implications (not decided).** The RL reward predictor (GATv2, full-graph test R² 0.087) is weaker than the residual
GCN (0.105–0.112) and ridge (0.120). A stronger predictor is a candidate design change before the refinement rounds
(design round with the user). Refinement λ: 0.06 is the only λ with real pruning so far; wait for 0.07 / 0.08.

## Change (2026-12-10): RL v6, GCN everywhere + predictor/agent refinement rounds (user decisions)
**Why.** The 2026-12-09 batch: the residual GCN (top-K test R² 0.105 at keep 1.0) beats the GATv2 (0.098), which the
reward predictor (full-graph test R² 0.087) and final GNN used. The v5 agents' STOP is not personal and their removal
order is at random level.

**Decisions (user, 2026-12-10).**
| Topic | Decision |
|---|---|
| Predictor + final GNN | Residual GCN, **3 layers**, z-scored edges: exactly `topk_gcn_v3_res` (model and training blocks equal, tested; collapse retry off). Matched reference: `topk_gcn_v3_res` seed 0 (split seed 0 = the RL split) |
| Policy | Dense residual **GCN trunk** (`rl.policy.trunk: gcn`), edge input **z only** (`edge_features: [z]`) |
| STOP | Median greedy rule |
| λ / rounds | Chains λ **0.04, 0.06, 0.08** × rounds **0, 1, 2**; round 0 only at 0.05, 0.07, 0.1. **One PPO seed, one final-GNN seed** (user decision, after considering 2 PPO seeds and 3 final seeds) |
| Refinement round r | (1) Warm-start fine-tune of predictor r−1 on half A: a fixed half gets agent r−1's **greedy median-stopped masks**, the other half random masks at every level (redrawn per batch); lr 0.001, no warmup, ≤ 100 epochs, patience 20; val mixed the same way. (2) Agent r warm-started from agent r−1 (actor + critic), **with the 30-iteration STOP warmup**, on predictor r. (3) A fresh final GNN. Chains are nested: 0 / 1 / 2 rounds = one chain read at three points; the final GNN never feeds back (it trains on half B's targets too) |
| Batch | 2 lanes on one GPU + automatic sequential retry of failed steps (user decision); smoke first |

**Code.**
- `rl/masking.py`: `masked_batch(..., graph_format='gcn_norm', self_loop_weight)` = signed symmetric normalisation on
  the GPU, equal to `graphs.signed_gcn_norm` per graph (tested, incl. empty / full rows and s = 0). `MaskedLoader`
  gains `graph_format`, `self_loop_weight`, `random_rows` (rows redrawn with random masks every batch).
- `rl/study.py`: loaders follow `graph_format(cfg['model'])`; `predict_masked` runs a `GCNNet` through the dense path
  (`dense_gcn_adj` + `forward_dense`, tested equal to the sparse forward), which is what the env's reward calls use.
  `RLData.self_loop_weight`. `rl/setup.py` accepts `model.type: gcn`.
- `rl/policy.py`: `GCNTrunk` (dense, per layer `ELU(LayerNorm(Â·lin(x) + skip(x)))`, attention pooling over nodes;
  edge-order invariant, tested). `rl.policy.trunk` missing = gatv2, so v1–v5 agents rebuild unchanged.
- Refinement: `rl.predictor_variant` (`rl/setup.py:predictor_dir`, used by `load_frozen_predictor`) and
  `rl.init_agent_variant` (`init_agent_dir`; warm start from that run's `best.pt` when there is no `last.pt`).
  New `rl/refine_predictor.py --round r` → `lam{λ}_r{r}/predictor/` (metrics: val/test R² on agent / random / top-|FC|
  at the agent's keep / full graphs, before and after). Skips (exit 0) when the previous agent keeps every edge. Agent
  and final rows record `policy_trunk`, `predictor_variant`, `init_agent_variant`.
- `rl/summarize.py`: `refine_{FC}_{TEST}.csv` (per λ × round: predictor R² before/after, agent keep and gain under its
  own predictor, gain under the round-0 predictor from `greedy_rules`, val Jaccard of stopped masks vs the previous
  round, final GNN val/test R²); `rl_vs_topk` labels the model type and marks the top-K runs on the RL split.
- `rl/timing.py`: `timing.json` records `peak_gpu_gb` (max reserved GPU memory), printed at the end of each stage.
- `configs/rl_v6.yaml` (output `rl_ppo_v6`). Tests: `tests/test_rl_gcn.py` (incl. an end-to-end round 0 → r1 → r2 run on
  the synthetic CSV and the slow toy problem with the GCN trunk).

**Batch (`jobs/batch_2026-12-10.sh`, cluster, tmux, repo folder).**
```bash
bash jobs/batch_2026-12-10.sh 2>&1 | tee ../batch_2026-12-10.out
```
1. Smoke on the **full data** with 2 epochs / 3 PPO iterations (own folder `smoke_2026-12-10`): every stage incl. a
   refinement round. Prints peak GPU memory per stage and seconds per PPO iteration; any smoke failure (after one
   retry) stops the batch before the long runs. `RL_LANES=auto` picks 2 lanes only if 2 × peak × 1.25 fits the GPU.
2. Shared GCN predictor (retried once, else stop).
3. Lane A: chain λ 0.06 → chain λ 0.08. Lane B: chain λ 0.04 → round 0 at λ 0.05, 0.07, 0.1. A chain ends early,
   without error, if an agent keeps every edge.
4. Failed steps (+ the rest of their chain) are retried once, one at a time, alone on the GPU; agents resume from
   `last.pt`. What still fails is in `logs/batch_2026-12-10/FAILED.txt`, with log tails printed.
5. v6 diagnostic + summary, participant-data check.

Estimated: predictor ~20 min; 12 agents ~0.5–1 h each (dense GCN policy and predictor, vs ~2.3 h for v5 GATv2 agents);
12 final GNNs ~15 min; 6 predictor fine-tunes ~10 min → ~10–16 GPU-h, **~6–9 h** wall-clock with 2 lanes (~17–20 h if
agents run at v5 speed). The smoke run's seconds per iteration confirms it. Not included: the pending v5 λ 0.07 / 0.08
rerun.

## Results (2026-12-10): RL v6, GCN + refinement (`code_outputs/rl_ppo_v6`, one PPO seed, one final-GNN seed)
All 12 runs finished; GCN agents took 10–21 min each (v5 GATv2 ~2.3 h), final GNNs 3–10 min.
- **GCN reward predictor:** full-graph test R² 0.084, empty 0.030. No better than the GATv2 predictor (0.087), although
  the top-K GCN beats the top-K GATv2: mask-augmented training costs it.
- **Round 0 λ curve** (final GNN test R², keep): 0.04 0.106 (92%), 0.05 0.099 (85%), 0.06 0.099 (83%), 0.07 0.087
  (65%), 0.08 0.077 (59%), 0.1 0.053 (25%). Top-K GCN res, 5-split mean: 0.105 (100%), 0.101 (80%), 0.102 (60%),
  0.094 (40%), 0.084 (20%). RL ≈ top-K at ≥ 80% keep, below it when pruning deeper. The top-K split-0 single seed is an
  outlier at keep 1.0 (0.0895 < its own 0.8 run, 0.0983), so it can't serve as the matched reference yet.
- **Refinement does not help (one seed).** Final GNN test R² for rounds 0 / 1 / 2:
  - λ 0.04: 0.106 / 0.098 / 0.098 (keep 92 / 89 / 87%);
  - λ 0.06: 0.099 / 0.091 / 0.084 (keep 83 / 70 / 68%);
  - λ 0.08: 0.077 / 0.081 / 0.085 (keep 59 / 61 / 60%).

  At matched keep, the refined runs fall on the round-0 λ curve. The λ 0.08 gain starts from a weak round 0 (its
  final GNN stopped at epoch 122 vs ~190 elsewhere).
- **Why:** fine-tuning made the predictor slightly worse on val everywhere (λ 0.06 r1: agent masks 0.087 → 0.085, full
  0.087 → 0.083); `fit` never compares with the starting weights. Agents exploit their own predictor: gain vs keep-all
  under it −0.010 → −0.016 → −0.017 (λ 0.06), under the round-0 predictor −0.010 → −0.010 → −0.006. Removal order falls
  below random by round 2 (AUC 0.050–0.056 vs random 0.063, weakest-|FC|-first 0.076). Keep levels become more
  personal (λ 0.06 keep SD 0.07 → 0.27).
- **Removal order and STOP:** round-0 AUC 0.058–0.068 (≈ random). With z only, the policy barely follows |FC| (excess
  over random vs top-K 0.01–0.06). One fixed weakest-|FC|-first level beats every agent's STOP. Masks are still more
  uniform than top-K (pairwise Jaccard 0.60–0.66 vs 0.47).
- The λ 0.04 round-0 final GNN reached the 300-epoch cap (best epoch 264).

## Change (2026-12-11): extra final-GNN seeds (user request)
Why: seed noise (~0.005–0.008 test R²) is as large as the round-to-round changes above.
- `rl/final_gnn.py --extra-seeds 1 2`: trains more seeds of a finished final GNN on its saved
  `stopped_masks_*.npy` (the agent is not rerun), into `final/seed{s}/`.
  - `rl/study.py:run_fixed_training(seed=)`.
  - `metrics.json` gains `{train,val,test}_r2_seed{s}` (main run = seed rl.seed), `{val,test}_r2_seeds_mean` / `_sd`,
    `n_final_seeds`, `final_seeds`.
  - The run's `results.csv` row is replaced (file-locked), not appended.
  - Resumable; seeds equal to rl.seed are refused.
- `rl/summarize.py`: `refine_*.csv` gains the seed mean ± SD and **the round-to-round change paired by training seed**
  (`final_{val,test}_r2_delta_vs_previous_round_mean/_sd`); `rl_vs_topk` plots RL as mean ± SD over seeds.
- `jobs/batch_2026-12-11.sh` (updated 2026-12-11, user request: 3 lanes):
  - Smoke on a copy of the λ 0.1 final (no seed folders left in real runs).
  - **3 lanes** (`LANES=3|2|1`, `GPU_A/B/C`), balanced longest-first on the measured v6 times: 50 / 54 / 51 GPU-min for
    2 seeds.
  - Then a **completion pass**: all 12 runs again, one at a time, alone on the GPU. Finished seeds are skipped in
    seconds, so it trains exactly what is missing, including runs a killed lane never reached. Still-incomplete runs go
    to `FAILED.txt`.
  - Then the summary and the participant check.
  - Measured 155 GPU-min in total → ~1–1.3 h with 3 lanes on one GPU (a third process slows each run ~1.1–1.5×), vs
    ~1.3–1.6 h with 2.
  - Dry-run tested: transient failure, persistent failure, killed lane; all lane modes cover the same 12 runs.
  Top-K seeds are not included (user: 5 seeds of the top-K GCN in a later batch).
- Tests: `tests/test_rl_gcn.py` end-to-end (masks byte-identical, seed folders and configs, mean/SD, row replaced,
  rerun skip, rl.seed refused, paired Δ in `refine_*.csv`, export guard).
```bash
bash jobs/batch_2026-12-11.sh 2>&1 | tee ../batch_2026-12-11.out
```

## Results (2026-12-11): extra final-GNN seeds (`code_outputs/rl_ppo_v6`, 3 final-GNN seeds per run)
Final GNN test R² (mean ± SD over 3 training seeds) and the round-to-round change paired by seed:
- λ 0.04: r0 0.102 ± 0.003, r1 0.099 ± 0.002, r2 0.101 ± 0.003 (Δ −0.003 ± 0.005, then +0.001 ± 0.002).
- λ 0.06: r0 0.097 ± 0.002, r1 0.089 ± 0.002, r2 0.086 ± 0.002 (Δ −0.008 ± 0.001, then −0.003 ± 0.003).
- λ 0.08: r0 0.078 ± 0.002, r1 0.081 ± 0.003, r2 0.085 ± 0.001 (Δ +0.003 ± 0.002, then +0.004 ± 0.004).
- Round 0 only: λ 0.05 0.098 ± 0.002, λ 0.07 0.088 ± 0.002, λ 0.10 0.054 ± 0.002.

**Refinement does not help**: no change at λ 0.04, worse at λ 0.06, and the λ 0.08 gain starts from a weak round 0 and
stays below λ 0.04. Refinement rounds stop here.

**Epochs**: the λ 0.04 r0 seed-0 final GNN ran to the 300-epoch cap (best 264), but the cap is the end of the cosine
schedule (lr ≈ 1e-7). Val loss was flat from ~epoch 240, and epochs 200 → 300 gained 0.0014 val loss, below the
final-seed SD. Its agent stopped on patience (best iteration 170 of 270; val objective flat from iteration 40), and the
predictor early-stopped (epoch 291). No longer training needed. Seeds 1 and 2 epochs were not exported; added below.

## Change (2026-12-11): batch 2026-12-12 (user decisions)
**A. λ 0.04 with 3 PPO seeds × 3 final-GNN seeds.** Existing switches: `rl.ppo.seed=k rl.variant=s{k}`
(`lam0.04_s1`, `lam0.04_s2`; seed 0 = `lam0.04`), then `final_gnn.py --extra-seeds 1 2`. The split, halves and
predictor stay on rl.seed 0.

**B. Fixed keep 0.2 / 0.4 / 0.6 / 0.8 × 3 PPO seeds × 3 final-GNN seeds** (user: 3 final seeds, not 1), for a direct
comparison with top-K. λ 0 (STOP is forced, so the sparsity bonus is a constant). Runs `lam0_keep20`,
`lam0_keep20-s1`, `lam0_keep20-s2`, …; the STOP warmup is off with fixed keep. The GCN trunk works with fixed keep as is
(new end-to-end test).

**C. Node action** (`rl.action: nodes`, `configs/rl_v6_nodes.yaml`, output `rl_ppo_v6_nodes`). User decisions:
- A step **isolates one node**: every edge it still has is removed and the node stays in the graph with its ID
  embedding, so everything downstream still works on edge masks. FC55 is complete, so after t steps every subject keeps
  C(55 − t, 2) edges (`node_schedule`, 54 steps; step t removes 54 − t edges).
- **Own reward predictor**, trained on half A with **random node removal** (0..54 random nodes isolated, uniform over the
  node levels; val/test stratified the same way). `r2_by_level.csv` has `random_node` and `topk` rows per node level.
- **λ 0.02 / 0.04 / 0.06**, sparsity bonus still per edge removed (λ·edges/E). 1 PPO seed, 1 final-GNN seed.
- `rl.policy.init_stop_prob: 0.025` (edge agents 0.05 over 20 steps), so the STOP-warmup rollouts reach keep ≤ 0.2 (30
  node steps) about as often as edge rollouts (16 steps): 0.975^30 ≈ 0.95^16 ≈ 0.44.
- Policy: same trunk; a node head MLP on [h_i, context] gives one logit per node (NEG at isolated nodes); one node is drawn
  per step (the Plackett–Luce code with m = 1); `removal_edges()` turns either action into the edges to drop.
  `rl.fixed_keep` and refinement rounds are refused with nodes; an agent is only loaded under a config with the same
  action.
- Diagnostic: node baselines `weak_node_first` (lowest strength Σ|raw FC| first) and `random_node` next to the edge
  rules at the same edge counts; `spearman_node_removal_vs_strength` in `topk_similarity_*`.
- Toy check (tests/test_rl_nodes.py): with a STOP warmup the node agent isolates the 4 noise nodes and stops on the
  signal triangle; without one, STOP collapses to "never" while the remover is still random, and it isolates every node.

**Summaries.**
- `final/metrics.json` gains `best_epoch_seed{s}` / `epochs_run_seed{s}`; `rl_results.csv` gains `hit_max_epochs` and
  `n_seeds_hit_max_epochs`.
- `ppo_seeds_{FC}_{TEST}.csv`: runs grouped across PPO seeds (variant `s{k}` / `-s{k}`); final R² mean ± SD over PPO
  seeds (each = its final-seed mean) and the mean within-PPO-seed SD.
- `fixed_keep_vs_topk_{FC}_{TEST}.csv`: per keep level, RL vs top-K on the RL split and over all splits, the
  difference, the masks' similarity to top-K (`topk_similarity_*`, greedy scope, val) and the predictor-level R² minus
  weakest-|FC|-first (`fixed_keep_*`), all mean ± SD over PPO seeds.
- `rl_vs_topk_*` shows one point per run group (mean ± SD over PPO seeds).
- Keep levels are read from the masks, not the edge schedule.

**`jobs/batch_2026-12-12.sh`** (2 lanes):
- **Smoke run** (~10 min, scratch copies). It covers the fixed-keep agent with a PPO seed and its final GNN with 1 extra
  seed, the node predictor, agent and final GNN, and diagnose + summarize for both.
- **2 lanes on a shared job queue** (mkdir lock, no `flock` needed), longest first:
  - Order: s1, s2, node λ 0.02/0.04/0.06, keep × PPO seed (agent + final seed 0), then the 12 fixed-keep extra-seed jobs.
  - Lane A first trains the node predictor. Node jobs call it under a lock, so it is never trained twice.
- **Completion pass**, then diagnose (both dirs in parallel), the summaries and the participant check.
- **Dry-run tested** with a stub interpreter: a transient failure is completed, a persistent one lands in `FAILED.txt`,
  a killed lane's queue is taken by the other lane and its interrupted job is finished by the completion pass, and the
  predictor is trained once (the other lane waited on the lock).

**Estimate** ~770 GPU-min: A ~85, B ~520 (12 agents ~115 + 36 final GNNs ~405), C ~120, smoke/diagnose/summary ~45.
That is **~7–8.5 h** with 2 lanes on one GPU.
```bash
bash jobs/batch_2026-12-12.sh 2>&1 | tee ../batch_2026-12-12.out
```

## Results (2026-12-11): batch 2026-12-12 (`code_outputs/rl_ppo_v6`, `code_outputs/rl_ppo_v6_nodes`)
- **A. λ 0.04, 3 PPO seeds:** final test R² 0.101 ± 0.004 over PPO seeds (0.102 / 0.097 / 0.105) at keep 92–95%.
  ≈ keep-all top-K (0.105) and top-K 80% (0.101). PPO-seed SD (0.004) > final-seed SD (0.003).
- **B. Fixed keep vs top-K (same GCN), test R², RL − top-K 5-split mean:** 80% −0.005, 60% −0.014, 40% −0.019,
  20% −0.030.
  - Under the predictor the agent's edge choice ≈ random: at 20%, val R² agent 0.047, random 0.043,
    weakest-|FC|-first 0.069.
  - Spearman of the removal order vs |FC| 0.01–0.04; no excess overlap with top-|FC|.
- **Diagnosis: the edge agent is under-trained, not unable to learn.**
  - Normalised removal entropy 0.922 → 0.913 over 600 iterations: the policy stays near uniform.
  - approx KL ≈ 0.007 per update vs target_kl 0.03: KL early stop never fired (always 4 epochs). Clip fraction ≈ 0.10.
  - Patience 10 stopped most fixed-keep runs at iteration 140–180, best at 40–80. Eval noise (±0.005 val R²) is as
    large as the progress.
  - keep40-s1 escaped early stopping and improved to iteration 510: val R² 0.081 at 40% keep (full graph 0.087),
    above weakest-|FC|-first (≈ 0.076). Final test R² 0.084 vs ≈ 0.07 for its siblings (top-K 0.094).
  - PPO-seed SD of val R² at 40%: 0.013.
- **C. Node action:** node predictor full-graph test R² 0.070 (edge predictor 0.084).
  - Final test R² (one seed each): keep 82% 0.096, 52% 0.078, 27% 0.065. ≈ edge RL at 80–55%, better at 25% (edge
    λ 0.1: 0.054), below top-K (20%: 0.084).
  - Its order ≈ weakest-|FC|-first under the predictor, ≫ random: with 55 choices instead of 1485, the agent learns
    an order.
- **Half-B vs val gap:** half B already has higher full-graph R² than val before any pruning (0.095 vs 0.087), so most
  of the agent's train/val gap is the subject sample, not overfitting.
- **Dropout:** the policy has none (Embedding / Linear / LayerNorm / ELU / attention pooling; the 0.3 dropouts in
  `rl_v6.yaml` are the predictor's and final GNN's).
  - None is added: uncommon in PPO, and it would bias the ratio, since rollouts run in `eval()` and updates in
    `train()`.
  - The problem here is under-fitting.

## Change (2026-12-11): Optuna PPO study 1 (user decisions)
**Why:** the agents are under-trained (above). Tune the PPO hyperparameters with the architecture fixed.

**Decisions (user, 2026-12-11).**
| Topic | Decision |
|---|---|
| Setting | Edge action, free STOP (median rule), STOP warmup 30, v6 policy (GCN trunk, z only), **λ 0.06** (keeps ~83%, the removal order still counts; λ 0.04 keeps 92–95%). rl_ppo_v6's predictor, reused |
| Searched | clip ε 0.1–0.3, **GAE λ** 0.8–1.0, lr 1e-4–3e-3 (log), entropy coef 1e-4–3e-2 (log), **γ 0.80–0.99** (never 1). epochs stay 4 (lr covers "how far per rollout"; epochs cost time linearly) |
| target_kl | **Off** (never fired at 0.03); clip ε is the only step limit |
| Objective | Mean over PPO seeds 0, 1 of each seed's best non-warmup val objective MSE − 0.06·(1 − keep), frozen predictor. Not plain MSE: that favours agents that don't prune. Same seeds in every trial |
| Budget | ≤ 500 iterations, patience 30 evaluations (was 10) |
| Trials | **40**, TPE (10 random start-up), trial 0 = the current defaults (control under the same budget). Median pruner from iteration 150 after 10 trials |
| Lanes | **2 lanes on 1 GPU** (user: not 3). Each lane is a worker running one trial at a time, its 2 seeds alternating iterations in one process |
| Confirmation | Same batch. Top 3 trials + defaults × PPO seeds 2, 3, 4 (12 agents). Selected = best mean val objective. Final GNNs (3 final seeds) for selected + defaults. Test read only here |
| Study 2 | Deferred (user: study 1 only for now). Sparsity λ 0.02–0.12 + GAE λ, the rest from study 1; objectives val MSE and keep → Pareto front vs top-K; ~30 trials × 2 seeds, ~13–16 h |

**Code.**
- `rl/train_agent.py`: the loop is an `AgentTrainer` class.
  - `step()` = one iteration + the evaluation when due; `done`; `finish()`.
  - Options `check_eval` (half-B check evaluation, logged only) and `final_splits`.
  - `train_agent()` drives it. **Bit-identical** to before: log.csv, evals.csv, best.pt and metrics.json of
    golden runs (early stop, fixed keep with a PPO seed, resume from last.pt).
- `rl/tune_agent.py` (new): `--init` (study + defaults as trial 0), worker (default, `--worker N`), `--completion`,
  `--report`, `--select SEEDS`.
  - Trial = one `AgentTrainer` per seed in lockstep, without the half-B check and test evaluations. A seed's run
    equals a standalone `train_agent.py` run (tested); every random draw uses per-run generators.
  - After each evaluation the seeds' mean best-so-far is reported for the pruner.
  - Failures: OOM → FAIL + params re-queued once. Non-finite policy → pruned. Dead worker → heartbeat FAIL +
    re-queue. `--completion` (alone) marks leftover RUNNING trials FAIL and re-queues failed params while trials are
    still needed. Only complete + pruned trials count toward 40. A worker stops after 3 failed trials in a row
    (e.g. repeated OOMs), so it cannot loop forever.
  - Sampler seed = rl.tune.seed + 1000·worker + trials already in the study. With one seed, parallel or restarted
    workers repeated each other's random start-up proposals (seen in the dry run).
- `common/tuning.py`:
  - `make_storage` / `make_study(heartbeat=)`: RDBStorage with heartbeat and retry, works with Optuna < and ≥ 4.9.
  - **Serialized SQLite transactions** (`BEGIN IMMEDIATE`): without them two workers claimed the same queued trial
    and ran it into one folder (4 of 5 concurrent test runs).
  - `sampler.constant_liar`; `threshold` pruner (smoke / tests).
  - `save_study_outputs(plots=)` adds contour (2 most important params) and intermediate values.
  - Defaults unchanged for top-K.
- `rl/setup.py`: `paths.predictor_output_dir` (`shared_predictor_dir`): reuse another output dir's finished
  predictor. `rl/predictor.py` refuses to train when it is set. `rl/summarize.py` reads the predictor through it.
- `configs/rl_v6_tune.yaml` (output `rl_ppo_v6_tune`).
- Tests:
  - `tests/test_rl_tune.py`: seed run = standalone agent; end to end with report, confirmation runs and select;
    2 concurrent workers (cap, no shared trials, unique params, results unchanged); forced prune; completion after a
    killed worker; heartbeat retry; OOM re-queued once and never counted; worker stops after 3 failures in a row;
    non-finite → pruned; `--set` floats round-trip.
  - `tests/test_tuning.py`: make_study defaults/heartbeat, plots.

**Outputs.**
- `{out}/FC55/GF/tune/ppo/`: study.db, trials.csv, best_params.json, param_importances.json, plots/ (HTML + PNG),
  top3_overrides.txt, selected_params.json, and `trial{n}/seed{s}/agent/`.
- `{out}/summary/`, exported:
  - `tune_ppo_trials.csv`, `tune_ppo_importance.csv`, `tune_ppo_confirmation.csv`;
  - `tune_ppo_curves.csv/.png` (top 5 + defaults);
  - `tune_ppo_{optimization_history, parallel_coordinate, param_importances, slice, contour,
    intermediate_values}.png`;
  - the usual RL summaries for the confirmation runs (`ppo_seeds_*` groups `t{n}-s{k}` / `default-s{k}`).

**Batch `jobs/batch_2026-12-13.sh`** (2 lanes on one GPU):
1. Smoke on full data (~20 min): init, 2 trials, forced prune, a killed worker recovered by `--completion`, report,
   confirmation agent, select, final GNN, diagnose, summarize. Then peak GPU memory per worker vs free memory: stops if
   2 × peak × 1.25 does not fit.
2. `--init`, 2 workers (each restarted once after an error exit).
3. Completion pass.
4. Report (`SKIP_CONFIRM=1` stops here).
5. Confirmation queue (12 agents) + completion pass, `--select 2 3 4`.
6. Final GNNs (selected + defaults × PPO seeds 2–4, extra seeds 1 2) + completion pass.
7. Diagnose, summarize, export, participant check.

**Dry-run tested** locally on the synthetic CSV (real scripts, tiny budgets):
- injected worker crash → restarted;
- injected confirmation failure → finished by the completion pass;
- all summaries and plots exported.

**Estimate:** study ~13–17 h, confirmation ~4 h: ~17–21 h.
```bash
bash jobs/batch_2026-12-13.sh 2>&1 | tee ../batch_2026-12-13.out
```
