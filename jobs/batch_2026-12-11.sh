#!/usr/bin/env bash
# Batch 2026-12-11: 2 extra training seeds (1, 2) for each of the 12 RL v6 final GNNs, on the saved agent masks
# (rl/final_gnn.py --extra-seeds; no agent is rerun). Then the v6 summary (seed mean ± SD, paired round-to-round Δ in
# refine_FC55_GF.csv) and the participant-data check. Run from anywhere, e.g. in tmux:
#   bash jobs/batch_2026-12-11.sh 2>&1 | tee ../batch_2026-12-11.out
# Options: LANES=3|2|1 (default 3), GPU_A / GPU_B / GPU_C (CUDA device per lane, default 0), PY=python, SKIP_SMOKE=1.
# 1. smoke: 2 epochs on a COPY of the λ 0.1 final GNN (so no seed folder is left in the real runs); stops on failure.
# 2. lanes in parallel, balanced on the measured v6 final-GNN times (minutes for 2 seeds):
#      LANES=3  A: 0.04_r0 20, 0.08_r1 13, 0.04_r2 12, 0.1_r0 5 (50)   B: 0.04_r1 16, 0.06_r1 15, 0.07_r0 12, 0.06_r2 11
#               (54)   C: 0.05_r0 15, 0.06_r0 15, 0.08_r2 12, 0.08_r0 9 (51)
#      LANES=2  A: λ 0.06 and 0.08 chains, 0.07, 0.1   B: λ 0.04 chain, 0.05
#    A failed run is logged and its lane moves on.
# 3. completion pass: all 12 runs again, one at a time, alone on the GPU. Finished seeds are skipped (a complete run
#    takes seconds), so this trains only what is missing: failed runs AND runs a lane never reached (e.g. a killed lane).
# Logs: logs/batch_2026-12-11/<run>.log; runs still incomplete after the completion pass: logs/batch_2026-12-11/FAILED.txt.
# Estimated: 155 GPU-min in total (measured); ~1-1.3 h wall-clock with 3 lanes on one GPU, ~1.3-1.6 h with 2.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-/scratch/bng/cartbind/data/RL_outputs}
V6_DIR=$OUT/rl_ppo_v6
SMOKE=$OUT/smoke_2026-12-11/rl_ppo_v6
LOG=logs/batch_2026-12-11
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-0}; GPU_C=${GPU_C:-0}; LANES=${LANES:-3}
mkdir -p "$LOG"
: > "$LOG/FAILED.txt"
: > "$LOG/first_pass_failures.txt"
V6=(--config configs/rl_v6.yaml --tests GF)
ALL_RUNS=(0.04_r0 0.04_r1 0.04_r2 0.05_r0 0.06_r0 0.06_r1 0.06_r2 0.07_r0 0.08_r0 0.08_r1 0.08_r2 0.1_r0)

run() {   # run <name> <gpu> <command...>
  local name=$1 gpu=$2; shift 2
  echo "[$(date '+%F %T')] start $name"
  echo "===== $(date '+%F %T') $*" >> "$LOG/$name.log"
  if CUDA_VISIBLE_DEVICES=$gpu "$@" >> "$LOG/$name.log" 2>&1; then
    echo "[$(date '+%F %T')] done  $name"
  else
    local status=$?
    echo "[$(date '+%F %T')] FAILED $name (exit $status, see $LOG/$name.log)"
    return $status
  fi
}

seeds() {   # seeds <λ>_r<round> <gpu>: extra seeds 1 and 2 for one final GNN (skips seeds that are already done)
  local lam=${1%_r*} r=${1##*_r}
  local sets=(rl.sparsity_lambda=$lam)
  if [ "$r" -gt 0 ]; then sets+=(rl.variant=r$r rl.predictor_variant=r$r); fi
  run "seeds_$1" "$2" $PY -u rl/final_gnn.py "${V6[@]}" --extra-seeds 1 2 --no-summary --set "${sets[@]}"
}

lane() {   # lane <gpu> <runs...>
  local gpu=$1; shift
  for item in "$@"; do seeds "$item" "$gpu" || echo "$item" >> "$LOG/first_pass_failures.txt"; done
}

# ------------------------------------------------------------------ 1. smoke on a copy
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  src=$V6_DIR/FC55/GF/lam0.1/final
  [ -f "$src/metrics.json" ] || { echo "Missing $src/metrics.json: is the v6 output dir right?"; exit 1; }
  rm -rf "$SMOKE" && mkdir -p "$SMOKE/FC55/GF/lam0.1/final"
  find "$src" -maxdepth 1 -type f -exec cp {} "$SMOKE/FC55/GF/lam0.1/final/" \;   # files only, no seed folders
  run smoke "$GPU_A" $PY -u rl/final_gnn.py "${V6[@]}" --extra-seeds 1 --max-epochs 2 --no-summary \
      --set rl.sparsity_lambda=0.1 paths.output_dir=$SMOKE paths.export_dir=null || {
    echo "SMOKE FAILED (see $LOG/smoke.log); stopping."; tail -n 30 "$LOG/smoke.log"; exit 1; }
fi

# ------------------------------------------------------------------ 2. lanes
echo "=== $LANES lane(s)"
case $LANES in
  3)
    lane "$GPU_A" 0.04_r0 0.08_r1 0.04_r2 0.1_r0 > "$LOG/lane_a.out" 2>&1 &
    lane "$GPU_B" 0.04_r1 0.06_r1 0.07_r0 0.06_r2 > "$LOG/lane_b.out" 2>&1 &
    lane "$GPU_C" 0.05_r0 0.06_r0 0.08_r2 0.08_r0 > "$LOG/lane_c.out" 2>&1 &
    wait ;;
  2)
    lane "$GPU_A" 0.06_r0 0.06_r1 0.06_r2 0.08_r0 0.08_r1 0.08_r2 0.07_r0 0.1_r0 > "$LOG/lane_a.out" 2>&1 &
    lane "$GPU_B" 0.04_r0 0.04_r1 0.04_r2 0.05_r0 > "$LOG/lane_b.out" 2>&1 &
    wait ;;
  *)
    lane "$GPU_A" "${ALL_RUNS[@]}" > "$LOG/lane_a.out" 2>&1 ;;
esac
cat "$LOG"/lane_*.out

# ------------------------------------------------------------------ 3. completion pass, alone on the GPU
echo "=== completion pass (finished runs are skipped in seconds)"
for item in "${ALL_RUNS[@]}"; do
  seeds "$item" "$GPU_A" || echo "seeds_$item" >> "$LOG/FAILED.txt"
done
run v6_summarize "$GPU_A" $PY -u rl/summarize.py --config configs/rl_v6.yaml || echo v6_summarize >> "$LOG/FAILED.txt"
run no_participant_data "$GPU_A" $PY -m pytest -q tests/test_no_participant_data.py \
  || echo no_participant_data >> "$LOG/FAILED.txt"

echo
if [ -s "$LOG/first_pass_failures.txt" ]; then
  echo "Failed in the lanes (then completed or listed below): $(tr '\n' ' ' < "$LOG/first_pass_failures.txt")"
fi
if [ -s "$LOG/FAILED.txt" ]; then
  echo "STILL FAILED after the completion pass:"
  while read -r name; do echo "----- $name"; tail -n 15 "$LOG/$name.log"; done < "$LOG/FAILED.txt"
else
  echo "All steps finished."
  grep -h "test R² over" "$LOG"/seeds_*.log | tail -n 12
fi
