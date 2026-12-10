#!/usr/bin/env bash
# Unattended batch, 2026-12-10: RL v6 (GCN reward predictor / final GNN / policy trunk, median STOP) with refinement
# rounds (see PLAN.md, "Change (2026-12-10)"). Run from anywhere, e.g. in tmux:
#   bash jobs/batch_2026-12-10.sh 2>&1 | tee ../batch_2026-12-10.out
# Options (environment variables):
#   RL_LANES=auto|2|1   two lanes in parallel, or one after the other. auto (default): 2 if twice the smoke run's peak
#                       GPU memory (+25%) fits the GPU, else 1
#   GPU_A / GPU_B       CUDA device per lane (default 0 = both lanes share one GPU)
#   PY=python           interpreter;  SKIP_SMOKE=1 skips the smoke run (not recommended)
# Order:
#   1. smoke: the whole v6 pipeline on the full data with 2 epochs / 3 PPO iterations (realistic speed and GPU memory),
#      in its own folder. Any smoke failure (after one retry) stops the batch before the long runs.
#   2. the shared GCN reward predictor (retried once; the batch stops if it fails).
#   3. lanes. A chain = agent r0 -> final r0 -> refine r1 -> agent r1 -> final r1 -> refine r2 -> agent r2 -> final r2.
#        lane A: chain λ 0.06, then chain λ 0.08
#        lane B: chain λ 0.04, then round 0 only (agent + final) at λ 0.05, 0.07, 0.1
#      A chain ends early, without error, when an agent keeps every edge (no masks to refine on).
#   4. retry: every step that failed is retried once, alone on the GPU, then the rest of its chain.
#   5. v6 diagnostic + summary, participant-data check.
# Logs: logs/batch_2026-12-10/<step>.log. Steps that still fail after the retry: logs/batch_2026-12-10/FAILED.txt
# (with the error tail of each log at the end of the output).
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-/scratch/bng/cartbind/data/RL_outputs}
V6_DIR=$OUT/rl_ppo_v6
SMOKE=$OUT/smoke_2026-12-10/rl_ppo_v6
LOG=logs/batch_2026-12-10
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-0}
RL_LANES=${RL_LANES:-auto}
mkdir -p "$LOG/retry"
rm -f "$LOG"/retry/*.txt
: > "$LOG/FAILED.txt"
: > "$LOG/first_pass_failures.txt"

V6=(--config configs/rl_v6.yaml --tests GF)

# run <name> <gpu> <command...>: one logged step (appended to its log, so a retry keeps the first attempt)
run() {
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

# step <name> <gpu> [extra --set overrides]: name = <kind>_<λ>_r<round>, kind = agent | final | refine
step() {
  local name=$1 gpu=$2; shift 2
  local kind lam r
  IFS=_ read -r kind lam r <<< "$name"
  r=${r#r}
  local sets=(rl.sparsity_lambda=$lam)
  if [ "$r" -gt 0 ]; then sets+=(rl.variant=r$r rl.predictor_variant=r$r); fi
  case $kind in
    agent)
      if [ "$r" -gt 0 ]; then
        if [ "$r" -eq 1 ]; then sets+=(rl.init_agent_variant=main); else sets+=(rl.init_agent_variant=r$((r - 1))); fi
      fi
      run "$name" "$gpu" $PY -u rl/train_agent.py "${V6[@]}" ${STEP_FLAGS_AGENT:-} --set "${sets[@]}" "$@" ;;
    final)
      run "$name" "$gpu" $PY -u rl/final_gnn.py "${V6[@]}" --skip-if-keep-all --no-summary ${STEP_FLAGS_FINAL:-} \
          --set "${sets[@]}" "$@" ;;
    refine)
      run "$name" "$gpu" $PY -u rl/refine_predictor.py "${V6[@]}" --round "$r" --set rl.sparsity_lambda=$lam "$@" ;;
    *) echo "unknown step $name"; return 2 ;;
  esac
}

# A refine step that exits 0 without writing its predictor skipped the round (the agent keeps every edge)
refine_skipped() {   # refine_skipped <name> <output dir>
  local kind lam r
  IFS=_ read -r kind lam r <<< "$1"
  [ "$kind" = refine ] && [ ! -f "$2/FC55/GF/lam${lam}_${r}/predictor/metrics.json" ]
}

# chain <id> <gpu> <steps...>: run in order; on a failure, queue the failed step and the rest for the retry phase
chain() {
  local id=$1 gpu=$2; shift 2
  local steps=("$@") i
  for ((i = 0; i < ${#steps[@]}; i++)); do
    if ! step "${steps[$i]}" "$gpu"; then
      echo "${steps[@]:$i}" > "$LOG/retry/$id.txt"
      echo "${steps[$i]}" >> "$LOG/first_pass_failures.txt"
      echo "chain $id: queued for retry from ${steps[$i]}"
      return 1
    fi
    if refine_skipped "${steps[$i]}" "$V6_DIR"; then
      echo "chain $id: ends after ${steps[$i]} (the agent keeps every edge: nothing to refine)"
      return 0
    fi
  done
}

full_chain() {   # full_chain <λ> <gpu>
  local lam=$1
  chain "lam$lam" "$2" agent_${lam}_r0 final_${lam}_r0 refine_${lam}_r1 agent_${lam}_r1 final_${lam}_r1 \
        refine_${lam}_r2 agent_${lam}_r2 final_${lam}_r2
}
lane_a() { full_chain 0.06 "$GPU_A"; full_chain 0.08 "$GPU_A"; }
lane_b() {
  full_chain 0.04 "$GPU_B"
  for lam in 0.05 0.07 0.1; do chain "lam$lam" "$GPU_B" agent_${lam}_r0 final_${lam}_r0; done
}

# ------------------------------------------------------------------ 1. smoke (full data, tiny training)
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  echo "=== smoke run (full data, 2 epochs / 3 PPO iterations) in $SMOKE"
  SM=(paths.output_dir=$SMOKE paths.export_dir=null)
  smoke() {   # smoke <name> <command...>: one retry, then stop the batch
    run "$1" "$GPU_A" "${@:2}" || run "$1" "$GPU_A" "${@:2}" || {
      echo "SMOKE FAILED: $1 (see $LOG/$1.log). Stopping before the long runs."; tail -n 30 "$LOG/$1.log"; exit 1; }
  }
  smoke smoke_predictor $PY -u rl/predictor.py "${V6[@]}" --max-epochs 2 --overwrite --set "${SM[@]}"
  smoke smoke_agent_r0 $PY -u rl/train_agent.py "${V6[@]}" --iterations 3 --overwrite \
      --set "${SM[@]}" rl.sparsity_lambda=0.06
  smoke smoke_final_r0 $PY -u rl/final_gnn.py "${V6[@]}" --max-epochs 2 --no-summary --overwrite \
      --set "${SM[@]}" rl.sparsity_lambda=0.06
  smoke smoke_refine_r1 $PY -u rl/refine_predictor.py "${V6[@]}" --round 1 --overwrite \
      --set "${SM[@]}" rl.sparsity_lambda=0.06 rl.refine.training.max_epochs=2
  if [ -f "$SMOKE/FC55/GF/lam0.06_r1/predictor/metrics.json" ]; then
    smoke smoke_agent_r1 $PY -u rl/train_agent.py "${V6[@]}" --iterations 3 --overwrite \
        --set "${SM[@]}" rl.sparsity_lambda=0.06 rl.variant=r1 rl.predictor_variant=r1 rl.init_agent_variant=main
    smoke smoke_final_r1 $PY -u rl/final_gnn.py "${V6[@]}" --max-epochs 2 --no-summary --overwrite \
        --set "${SM[@]}" rl.sparsity_lambda=0.06 rl.variant=r1 rl.predictor_variant=r1
  else
    echo "Smoke: the 3-iteration agent kept every edge, so the round-1 steps were not smoke-tested"
  fi
  # speed and memory read-out; picks the number of lanes when RL_LANES=auto
  LANES_AUTO=$($PY - "$SMOKE" <<'EOF'
import glob, json, os, sys
import pandas as pd
smoke = sys.argv[1]
peaks = {}
for path in glob.glob(os.path.join(smoke, 'FC55', 'GF', '**', 'timing.json'), recursive=True):
    with open(path) as f:
        peaks[os.path.relpath(os.path.dirname(path), smoke)] = json.load(f).get('peak_gpu_gb') or 0.0
for name, gb in sorted(peaks.items()):
    print(f"  peak GPU memory {gb:6.2f} GB  {name}", file=sys.stderr)
log = os.path.join(smoke, 'FC55', 'GF', 'lam0.06', 'agent', 'log.csv')
if os.path.exists(log):
    sec = pd.read_csv(log)['seconds']
    print(f"  agent: {sec.mean():.1f} s per PPO iteration (v5 GATv2 agents: ~50 s; a v5 agent ran 140-190 "
          f"iterations)", file=sys.stderr)
try:
    import torch
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    peak = max(peaks.values(), default=0.0)
    lanes = 2 if 2 * peak * 1.25 < total else 1
    print(f"  GPU {total:.0f} GB; 2 lanes need ~{2 * peak * 1.25:.0f} GB -> {lanes} lane(s)", file=sys.stderr)
except Exception as e:   # no GPU visible: stay safe
    print(f"  could not read the GPU size ({e}); using 1 lane", file=sys.stderr)
    lanes = 1
print(lanes)
EOF
  )
else
  LANES_AUTO=2
fi
if [ "$RL_LANES" = auto ]; then RL_LANES=$LANES_AUTO; fi
if [ "$GPU_A" != "$GPU_B" ]; then RL_LANES=2; fi   # one GPU per lane
echo "=== lanes: $RL_LANES"

# ------------------------------------------------------------------ 2. shared reward predictor
run predictor "$GPU_A" $PY -u rl/predictor.py "${V6[@]}" || run predictor "$GPU_A" $PY -u rl/predictor.py "${V6[@]}" || {
  echo "The shared GCN reward predictor failed twice (see $LOG/predictor.log); stopping."; exit 1; }

# ------------------------------------------------------------------ 3. lanes
if [ "$RL_LANES" = 2 ]; then
  lane_a > "$LOG/lane_a.out" 2>&1 &
  lane_b > "$LOG/lane_b.out" 2>&1 &
  wait
else
  lane_a > "$LOG/lane_a.out" 2>&1
  lane_b > "$LOG/lane_b.out" 2>&1
fi
cat "$LOG/lane_a.out" "$LOG/lane_b.out"

# ------------------------------------------------------------------ 4. retry, alone on the GPU
for f in "$LOG"/retry/*.txt; do
  [ -e "$f" ] || continue
  read -r -a steps < "$f"
  echo "=== retry $(basename "$f" .txt): ${steps[*]}"
  for ((i = 0; i < ${#steps[@]}; i++)); do
    if ! step "${steps[$i]}" "$GPU_A"; then
      echo "${steps[$i]}" >> "$LOG/FAILED.txt"
      for later in "${steps[@]:$((i + 1))}"; do echo "$later (not run: depends on ${steps[$i]})" >> "$LOG/FAILED.txt"; done
      break
    fi
    if refine_skipped "${steps[$i]}" "$V6_DIR"; then break; fi
  done
done

# ------------------------------------------------------------------ 5. diagnostics, summary, checks
run v6_diagnose "$GPU_A" $PY -u rl/diagnose_removal.py "${V6[@]}" \
  || run v6_diagnose "$GPU_A" $PY -u rl/diagnose_removal.py "${V6[@]}" || echo v6_diagnose >> "$LOG/FAILED.txt"
run v6_summarize "$GPU_A" $PY -u rl/summarize.py --config configs/rl_v6.yaml \
  || echo v6_summarize >> "$LOG/FAILED.txt"
run no_participant_data "$GPU_A" $PY -m pytest -q tests/test_no_participant_data.py \
  || echo no_participant_data >> "$LOG/FAILED.txt"

echo
if [ -s "$LOG/first_pass_failures.txt" ]; then
  echo "Failed on the first pass (then retried): $(tr '\n' ' ' < "$LOG/first_pass_failures.txt")"
fi
if [ -s "$LOG/FAILED.txt" ]; then
  echo "STILL FAILED after the retry:"
  cat "$LOG/FAILED.txt"
  while read -r line; do
    name=${line%% *}
    [ -f "$LOG/$name.log" ] && { echo "----- $name (last 15 lines)"; tail -n 15 "$LOG/$name.log"; }
  done < "$LOG/FAILED.txt"
else
  echo "All steps finished."
fi
