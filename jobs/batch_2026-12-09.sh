#!/usr/bin/env bash
# Unattended batch, 2026-12-09 (see PLAN.md, "Change (2026-12-09)"). Run from anywhere, e.g. in tmux:
#   bash jobs/batch_2026-12-09.sh 2>&1 | tee ../batch_2026-12-09.out
# Options (environment variables):
#   GPU_GCN / GPU_GAT / GPU_RL   CUDA device per lane (default 0 = everything shares one GPU)
#   RL_LANES=2|1                 two RL lanes in parallel (default) or one after the other (if the GPU runs out of memory)
#   GCN_LANES=2|1                GCN variants two at a time (default) or one at a time
#   PY=python                    interpreter
#   SKIP_SMOKE=1                 skip the smoke runs
# Lanes (they run in parallel; a failed command is logged and its lane moves on):
#   GCN  8 GCN top-K variants (6 keeps x 5 seeds, collapse retry off) -> ridge (CPU) -> comparison table/plot
#   GAT  GATv2 top-K with edge features [z,sign,abs], then [sign,abs] (keep 1.0/0.6/0.2 x seeds 0-2)
#   RL-A v4 diagnostic (adds the top-K similarity tables) -> median-STOP agents + final GNNs at lambda 0.06, 0.04, 0.05
#   RL-B median-STOP agents + final GNNs at lambda 0.08, 0.07; after both RL lanes: v5 diagnostic + summary
# Logs: logs/batch_2026-12-09/<step>.log; failed steps are listed in logs/batch_2026-12-09/FAILED.txt.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-/scratch/bng/cartbind/data/RL_outputs}
SMOKE=$OUT/smoke_2026-12-09
LOG=logs/batch_2026-12-09
GPU_GCN=${GPU_GCN:-0}; GPU_GAT=${GPU_GAT:-0}; GPU_RL=${GPU_RL:-0}
RL_LANES=${RL_LANES:-2}; GCN_LANES=${GCN_LANES:-2}
mkdir -p "$LOG"
: > "$LOG/FAILED.txt"

# run <name> <gpu> <command...>: one step, logged; returns the command's status
run() {
  local name=$1 gpu=$2; shift 2
  echo "[$(date '+%F %T')] start $name"
  if CUDA_VISIBLE_DEVICES=$gpu "$@" > "$LOG/$name.log" 2>&1; then
    echo "[$(date '+%F %T')] done  $name"
  else
    local status=$?
    echo "[$(date '+%F %T')] FAILED $name (exit $status, see $LOG/$name.log)"
    echo "$name" >> "$LOG/FAILED.txt"
    return $status
  fi
}

SWEEP="$PY -u topk/run_sweep.py"
GCN_BASE=(--config configs/topk_gcn_v2.yaml)
GCN_SET=(training.collapse_retry.max_retries=0)

# ------------------------------------------------------------------ smoke runs (2,000 subjects, 3 epochs, own dirs)
smoke_ok_gcn=1; smoke_ok_gat=1; smoke_ok_ridge=1
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  SM=(--max-subjects 2000 --no-summary)
  run smoke_gcn_res "$GPU_GCN" $SWEEP "${GCN_BASE[@]}" --keep 1.0 0.0 --seeds 0 --max-epochs 3 "${SM[@]}" \
      --set "${GCN_SET[@]}" model.residual=true paths.output_dir=$SMOKE/gcn_res paths.export_dir=null || smoke_ok_gcn=0
  run smoke_gcn_raw "$GPU_GCN" $SWEEP "${GCN_BASE[@]}" --keep 0.6 --seeds 0 --max-epochs 3 "${SM[@]}" \
      --set "${GCN_SET[@]}" graph.edge_value=raw paths.output_dir=$SMOKE/gcn_raw paths.export_dir=null || smoke_ok_gcn=0
  run smoke_gat_zsa "$GPU_GAT" $SWEEP --config configs/topk_gat.yaml --keep 1.0 0.2 --seeds 0 --max-epochs 3 "${SM[@]}" \
      --set 'graph.edge_features=[z,sign,abs]' training.early_stop_min_epochs=0 paths.output_dir=$SMOKE/gat_zsa \
      paths.export_dir=null || smoke_ok_gat=0
  run smoke_ridge "$GPU_GCN" $PY -u topk/ridge_baseline.py --config configs/topk_ridge.yaml --keep 1.0 0.0 --seeds 0 \
      "${SM[@]}" --set paths.output_dir=$SMOKE/ridge paths.export_dir=null || smoke_ok_ridge=0
fi

# ------------------------------------------------------------------ lanes
gcn_variant() {   # gcn_variant <name> <overrides...>
  local name=$1; shift
  run "gcn_$name" "$GPU_GCN" $SWEEP "${GCN_BASE[@]}" --set "${GCN_SET[@]}" paths.output_dir=$OUT/topk_gcn_v3_$name "$@"
}
gcn_part1() {
  gcn_variant l1 model.gnn_num_layers=1
  gcn_variant l2 model.gnn_num_layers=2
  gcn_variant de0 model.edge_dropout=0.0
  gcn_variant lr1e-3 training.lr=0.001
}
gcn_part2() {
  gcn_variant res model.residual=true
  gcn_variant res-l2 model.residual=true model.gnn_num_layers=2
  gcn_variant raw graph.edge_value=raw
  gcn_variant res-raw model.residual=true graph.edge_value=raw
}
lane_gcn() {
  if [ "$smoke_ok_gcn" = 1 ]; then
    if [ "$GCN_LANES" = 2 ]; then gcn_part1 & gcn_part2 & wait; else gcn_part1; gcn_part2; fi
  else
    echo "GCN smoke failed: skipping the GCN variants"
  fi
  if [ "$smoke_ok_ridge" = 1 ]; then
    run ridge "$GPU_GCN" $PY -u topk/ridge_baseline.py --config configs/topk_ridge.yaml
  fi
}
lane_gat() {
  if [ "$smoke_ok_gat" = 1 ]; then
    run gat_zsa "$GPU_GAT" $SWEEP --config configs/topk_gat.yaml --keep 1.0 0.6 0.2 --seeds 0 1 2 \
        --set 'graph.edge_features=[z,sign,abs]' paths.output_dir=$OUT/topk_gat_v3_zsa
    run gat_sa "$GPU_GAT" $SWEEP --config configs/topk_gat.yaml --keep 1.0 0.6 0.2 --seeds 0 1 2 \
        --set 'graph.edge_features=[sign,abs]' paths.output_dir=$OUT/topk_gat_v3_sa
  else
    echo "GAT smoke failed: skipping the GAT edge-feature runs"
  fi
}

V5=(--config configs/rl_v5.yaml --tests GF)
rl_lambda() {   # agent, then its final GNN (skipped if the agent keeps every edge)
  local lam=$1
  run "rl_v5_agent_lam$lam" "$GPU_RL" $PY -u rl/train_agent.py "${V5[@]}" --set rl.sparsity_lambda=$lam && \
  run "rl_v5_final_lam$lam" "$GPU_RL" $PY -u rl/final_gnn.py "${V5[@]}" --skip-if-keep-all --no-summary \
      --set rl.sparsity_lambda=$lam
}
lane_rl_a() {
  run rl_v4_diagnose "$GPU_RL" $PY -u rl/diagnose_removal.py --config configs/rl.yaml --tests GF
  for lam in 0.06 0.04 0.05; do rl_lambda $lam; done
}
lane_rl_b() {
  for lam in 0.08 0.07; do rl_lambda $lam; done
}
lane_rl() {
  local pred=$OUT/rl_ppo_v5/FC55/GF/predictor
  if [ ! -f "$pred/metrics.json" ]; then   # same reward predictor as v3/v4
    mkdir -p "$OUT/rl_ppo_v5/FC55/GF" && cp -r "$OUT/rl_ppo_v3/FC55/GF/predictor" "$OUT/rl_ppo_v5/FC55/GF/" \
      || { echo "Could not copy the v3 predictor into v5: skipping RL v5"; echo rl_v5_predictor_copy >> "$LOG/FAILED.txt"; return; }
  fi
  if [ "$RL_LANES" = 2 ]; then lane_rl_a & lane_rl_b & wait; else lane_rl_a; lane_rl_b; fi
  run rl_v5_diagnose "$GPU_RL" $PY -u rl/diagnose_removal.py "${V5[@]}"
  run rl_v5_summarize "$GPU_RL" $PY -u rl/summarize.py --config configs/rl_v5.yaml
}

lane_gcn > "$LOG/lane_gcn.out" 2>&1 &
lane_gat > "$LOG/lane_gat.out" 2>&1 &
lane_rl > "$LOG/lane_rl.out" 2>&1 &
wait
cat "$LOG"/lane_*.out

# ------------------------------------------------------------------ comparison table (after every top-K run)
runs=(gat-v2=$OUT/topk_gat_v2 gat-zsa=$OUT/topk_gat_v3_zsa gat-sa=$OUT/topk_gat_v3_sa gcn-v2=$OUT/topk_gcn_v2)
for v in l1 l2 de0 lr1e-3 res res-l2 raw res-raw; do runs+=(gcn-$v=$OUT/topk_gcn_v3_$v); done
runs+=(ridge=$OUT/topk_ridge)
run compare "$GPU_GCN" $PY -u topk/compare_runs.py --out-dir $OUT/topk_compare --runs "${runs[@]}"
run no_participant_data "$GPU_GCN" $PY -m pytest -q tests/test_no_participant_data.py

echo
if [ -s "$LOG/FAILED.txt" ]; then echo "Failed steps:"; cat "$LOG/FAILED.txt"; else echo "All steps finished."; fi
