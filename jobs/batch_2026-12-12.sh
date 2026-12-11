#!/usr/bin/env bash
# Batch 2026-12-12 (plan in PLAN.md, "Change (2026-12-11) batch 2026-12-12"). Run from anywhere, e.g. in tmux:
#   bash jobs/batch_2026-12-12.sh 2>&1 | tee ../batch_2026-12-12.out
# Options: LANES (default 2), GPU_A / GPU_B (CUDA device per lane, default 0), PY=python, SKIP_SMOKE=1.
#
# A. λ 0.04 with PPO seeds 1 and 2 (seed 0 = the existing lam0.04), 3 final-GNN seeds each (main 0 + extra 1, 2):
#    rl_ppo_v6/.../lam0.04_s1, lam0.04_s2.
# B. Fixed-keep agents (λ 0; STOP forced) at keep 0.2 / 0.4 / 0.6 / 0.8 × PPO seeds 0, 1, 2, 3 final-GNN seeds each:
#    rl_ppo_v6/.../lam0_keep20, lam0_keep20-s1, lam0_keep20-s2, ... lam0_keep80-s2.
# C. Node action (configs/rl_v6_nodes.yaml, rl_ppo_v6_nodes/): own reward predictor (random node removal), then
#    λ 0.02 / 0.04 / 0.06 (1 PPO seed, 1 final-GNN seed).
# Steps:
# 1. smoke (~10 min, full data, tiny runs into $OUT/smoke_2026-12-12/; stops on failure): a fixed-keep GCN agent with a
#    PPO seed + final GNN + 1 extra seed; the node predictor, agent and final GNN; diagnose and summarize for both.
# 2. LANES lanes pull jobs from one shared queue (a lock-protected counter), longest first, so the lanes stay
#    balanced whatever the real run times. A job is a chain (agent -> final GNN [-> extra seeds]); a failed step stops
#    its chain, is logged, and the lane takes the next job. Lane A first trains the node predictor; node jobs also
#    call it (it skips when complete) under a lock, so it is never trained twice at once.
#    Queue: s1, s2, node λ 0.02 / 0.04 / 0.06, keep20/40/60/80 × PPO seeds 0-2 (agent + final seed 0), then the
#    fixed-keep extra final seeds 1-2 (12 jobs; last, so an interrupted run still has every main result).
# 3. completion pass: every job again, one at a time, alone on the GPU. Finished stages are skipped in seconds and an
#    unfinished agent resumes from last.pt, so this redoes only what is missing (failed jobs, and jobs a killed lane
#    never reached). Jobs still incomplete: logs/batch_2026-12-12/FAILED.txt, with their log tails.
# 4. rl/diagnose_removal.py (similarity to top-K, node baselines) for v6 and v6_nodes in parallel, then rl/summarize.py
#    for both (ppo_seeds_*, fixed_keep_vs_topk_*), then the participant-data check.
# Estimated ~770 GPU-min (A ~85, B ~520, C ~120, smoke/diagnose/summaries ~45): ~7-8.5 h with 2 lanes on one GPU.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-/scratch/bng/cartbind/data/RL_outputs}
V6_DIR=$OUT/rl_ppo_v6
SMOKE=$OUT/smoke_2026-12-12
LOG=${LOG:-logs/batch_2026-12-12}
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-0}; LANES=${LANES:-2}
mkdir -p "$LOG"
: > "$LOG/FAILED.txt"
: > "$LOG/first_pass_failures.txt"
V6=(--config configs/rl_v6.yaml --tests GF)
NODES=(--config configs/rl_v6_nodes.yaml --tests GF)

JOBS=(s1 s2 node_0.02 node_0.04 node_0.06)
for keep in 20 40 60 80; do for k in 0 1 2; do JOBS+=(keep${keep}_s$k); done; done
for keep in 20 40 60 80; do for k in 0 1 2; do JOBS+=(xseeds_keep${keep}_s$k); done; done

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

with_lock() {   # with_lock <lock dir> <command...>: mkdir lock (portable, no flock); a dead holder's lock is taken over
  local dir=$1; shift
  until mkdir "$dir" 2>/dev/null; do
    if [ -f "$dir/pid" ] && ! kill -0 "$(cat "$dir/pid" 2>/dev/null)" 2>/dev/null; then rm -rf "$dir"; continue; fi
    sleep 2
  done
  echo "${BASHPID:-$$}" > "$dir/pid"
  "$@"; local status=$?
  rm -rf "$dir"
  return $status
}

node_predictor() {   # node_predictor <gpu>
  with_lock "$LOG/node_predictor.lock" run node_predictor "$1" $PY -u rl/predictor.py "${NODES[@]}"
}

job() {   # job <name> <gpu>: one chain; each script skips what is already finished
  local name=$1 gpu=$2 sets
  case $name in
    s1|s2)
      sets=(rl.sparsity_lambda=0.04 rl.ppo.seed=${name#s} rl.variant=$name)
      run "${name}_agent" "$gpu" $PY -u rl/train_agent.py "${V6[@]}" --set "${sets[@]}" &&
        run "${name}_final" "$gpu" $PY -u rl/final_gnn.py "${V6[@]}" --extra-seeds 1 2 --no-summary --set "${sets[@]}" ;;
    node_*)
      sets=(rl.sparsity_lambda=${name#node_})
      node_predictor "$gpu" &&
        run "${name}_agent" "$gpu" $PY -u rl/train_agent.py "${NODES[@]}" --set "${sets[@]}" &&
        run "${name}_final" "$gpu" $PY -u rl/final_gnn.py "${NODES[@]}" --no-summary --set "${sets[@]}" ;;
    keep*_s*|xseeds_keep*_s*)
      local spec=${name#xseeds_} keep k variant
      keep=${spec%_s*}; keep=${keep#keep}; k=${spec##*_s}
      variant=keep$keep; [ "$k" -gt 0 ] && variant=keep$keep-s$k
      sets=(rl.sparsity_lambda=0 rl.fixed_keep=0.$keep rl.ppo.seed=$k rl.variant=$variant)
      if [ "${name#xseeds_}" != "$name" ]; then
        run "$name" "$gpu" $PY -u rl/final_gnn.py "${V6[@]}" --extra-seeds 1 2 --no-summary --set "${sets[@]}"
      else
        run "${name}_agent" "$gpu" $PY -u rl/train_agent.py "${V6[@]}" --set "${sets[@]}" &&
          run "${name}_final" "$gpu" $PY -u rl/final_gnn.py "${V6[@]}" --no-summary --set "${sets[@]}"
      fi ;;
    *) echo "unknown job $name"; return 2 ;;
  esac
}

next_job() {   # prints the next queued job (empty when the queue is done)
  local i
  i=$(cat "$LOG/queue.next")
  echo $((i + 1)) > "$LOG/queue.next"
  if [ "$i" -lt "${#JOBS[@]}" ]; then echo "${JOBS[$i]}"; fi
}

lane() {   # lane <gpu> [prelude]
  local gpu=$1 name
  if [ "${2:-}" = node_predictor ]; then node_predictor "$gpu" || echo node_predictor >> "$LOG/first_pass_failures.txt"; fi
  while name=$(with_lock "$LOG/queue.lock" next_job) && [ -n "$name" ]; do
    job "$name" "$gpu" || echo "$name" >> "$LOG/first_pass_failures.txt"
  done
}

# ------------------------------------------------------------------ 1. smoke on scratch copies
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  src=$V6_DIR/FC55/GF/predictor
  [ -f "$src/metrics.json" ] || { echo "Missing $src/metrics.json: is the v6 output dir right?"; exit 1; }
  rm -rf "$SMOKE" && mkdir -p "$SMOKE/rl_ppo_v6/FC55/GF/predictor"
  find "$src" -maxdepth 1 -type f -exec cp {} "$SMOKE/rl_ppo_v6/FC55/GF/predictor/" \;
  S6=(--set paths.output_dir=$SMOKE/rl_ppo_v6 paths.export_dir=null)
  SN=(--set paths.output_dir=$SMOKE/rl_ppo_v6_nodes paths.export_dir=null)
  KEEP=(rl.sparsity_lambda=0 rl.fixed_keep=0.2 rl.ppo.seed=1 rl.variant=keep20-s1)
  smoke_fail() { echo "SMOKE FAILED at $1 (see $LOG/$1.log); stopping."; tail -n 30 "$LOG/$1.log"; exit 1; }
  run smoke_keep_agent "$GPU_A" $PY -u rl/train_agent.py "${V6[@]}" --iterations 2 "${S6[@]}" "${KEEP[@]}" \
    || smoke_fail smoke_keep_agent
  run smoke_keep_final "$GPU_A" $PY -u rl/final_gnn.py "${V6[@]}" --max-epochs 2 --extra-seeds 1 --no-summary \
    "${S6[@]}" "${KEEP[@]}" || smoke_fail smoke_keep_final
  run smoke_node_predictor "$GPU_A" $PY -u rl/predictor.py "${NODES[@]}" --max-epochs 2 "${SN[@]}" \
    || smoke_fail smoke_node_predictor
  run smoke_node_agent "$GPU_A" $PY -u rl/train_agent.py "${NODES[@]}" --iterations 2 "${SN[@]}" rl.sparsity_lambda=0.04 \
    || smoke_fail smoke_node_agent
  run smoke_node_final "$GPU_A" $PY -u rl/final_gnn.py "${NODES[@]}" --max-epochs 2 --no-summary "${SN[@]}" \
    rl.sparsity_lambda=0.04 || smoke_fail smoke_node_final
  run smoke_diagnose_v6 "$GPU_A" $PY -u rl/diagnose_removal.py "${V6[@]}" "${S6[@]}" || smoke_fail smoke_diagnose_v6
  run smoke_diagnose_nodes "$GPU_A" $PY -u rl/diagnose_removal.py "${NODES[@]}" "${SN[@]}" \
    || smoke_fail smoke_diagnose_nodes
  run smoke_summarize_v6 "$GPU_A" $PY -u rl/summarize.py --config configs/rl_v6.yaml "${S6[@]}" \
    || smoke_fail smoke_summarize_v6
  run smoke_summarize_nodes "$GPU_A" $PY -u rl/summarize.py --config configs/rl_v6_nodes.yaml "${SN[@]}" \
    || smoke_fail smoke_summarize_nodes
fi

# ------------------------------------------------------------------ 2. lanes on a shared queue
echo 0 > "$LOG/queue.next"
rm -rf "$LOG/queue.lock" "$LOG/node_predictor.lock"
echo "=== $LANES lane(s), ${#JOBS[@]} jobs"
lane "$GPU_A" node_predictor > "$LOG/lane_a.out" 2>&1 &
if [ "$LANES" -ge 2 ]; then lane "$GPU_B" > "$LOG/lane_b.out" 2>&1 & fi
wait
cat "$LOG"/lane_*.out

# ------------------------------------------------------------------ 3. completion pass, alone on the GPU
echo "=== completion pass (finished stages are skipped in seconds)"
for name in "${JOBS[@]}"; do
  job "$name" "$GPU_A" || echo "$name" >> "$LOG/FAILED.txt"
done

# ------------------------------------------------------------------ 4. diagnostics, summaries, checks
run diagnose_v6 "$GPU_A" $PY -u rl/diagnose_removal.py "${V6[@]}" > "$LOG/diag_a.out" 2>&1 &
run diagnose_nodes "$GPU_B" $PY -u rl/diagnose_removal.py "${NODES[@]}" > "$LOG/diag_b.out" 2>&1 &
wait
cat "$LOG"/diag_*.out
grep -q "FAILED diagnose_v6" "$LOG/diag_a.out" && echo diagnose_v6 >> "$LOG/FAILED.txt"
grep -q "FAILED diagnose_nodes" "$LOG/diag_b.out" && echo diagnose_nodes >> "$LOG/FAILED.txt"
run summarize_v6 "$GPU_A" $PY -u rl/summarize.py --config configs/rl_v6.yaml || echo summarize_v6 >> "$LOG/FAILED.txt"
run summarize_nodes "$GPU_A" $PY -u rl/summarize.py --config configs/rl_v6_nodes.yaml \
  || echo summarize_nodes >> "$LOG/FAILED.txt"
run no_participant_data "$GPU_A" $PY -m pytest -q tests/test_no_participant_data.py \
  || echo no_participant_data >> "$LOG/FAILED.txt"

echo
if [ -s "$LOG/first_pass_failures.txt" ]; then
  echo "Failed in the lanes (then completed or listed below): $(tr '\n' ' ' < "$LOG/first_pass_failures.txt")"
fi
if [ -s "$LOG/FAILED.txt" ]; then
  echo "STILL FAILED after the completion pass:"
  while read -r name; do
    echo "----- $name"
    for f in "$LOG/$name".log "$LOG/${name}"_*.log; do [ -f "$f" ] && { echo "$f:"; tail -n 15 "$f"; }; done
  done < "$LOG/FAILED.txt"
else
  echo "All steps finished."
fi
