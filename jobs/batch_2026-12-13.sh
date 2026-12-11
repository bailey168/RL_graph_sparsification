#!/usr/bin/env bash
# Batch 2026-12-13: Optuna PPO study 1 + confirmation (plan in PLAN.md, "Change (2026-12-11): Optuna PPO study 1").
# Run from anywhere, e.g. in tmux:
#   bash jobs/batch_2026-12-13.sh 2>&1 | tee ../batch_2026-12-13.out
# Options: GPU_A / GPU_B (CUDA device per lane, default 0 = both lanes on one GPU), PY=python, SKIP_SMOKE=1,
#   SKIP_CONFIRM=1 (stop after the study report), OUT (default /scratch/bng/cartbind/data/RL_outputs).
#
# configs/rl_v6_tune.yaml -> $OUT/rl_ppo_v6_tune, reusing rl_ppo_v6's GCN predictor. Free STOP at λ 0.06; tunes clip,
# GAE λ, lr, entropy coefficient, γ; 40 trials × PPO seeds 0 + 1 (in lockstep in one process); ≤ 500 iterations,
# patience 30; trial 0 = the current defaults.
# Steps:
# 1. smoke (~20 min, full data and full 4096-subject rollouts, tiny budgets, into $OUT/smoke_2026-12-13/; any failure
#    stops the batch): study init + 2 trials, a forced prune, a killed worker recovered by --completion, the report,
#    a confirmation agent + final GNN with 1 extra seed, --select, diagnose and summarize. Then peak GPU memory of a
#    worker (2 agents) vs free GPU memory: stops if 2 lanes × peak × 1.25 does not fit.
# 2. study: --init, then 2 workers (lanes) on the same study; each worker is restarted once if it exits with an error.
# 3. completion pass: one worker alone (--completion): recovers trials left RUNNING or failed, tops up to 40.
# 4. --report: trials table, importances, plots, curves, top3_overrides.txt. SKIP_CONFIRM=1 stops here.
# 5. confirmation agents: top 3 trials + defaults × PPO seeds 2, 3, 4 (lam0.06_t{n}-s{k}, lam0.06_default-s{k}):
#    12 jobs on a shared queue (2 lanes), then a completion pass (finished agents are skipped in seconds; unfinished
#    ones resume from last.pt). --select 2 3 4 picks the config with the best mean val objective.
# 6. final GNNs (main seed 0 + extra seeds 1, 2) for the selected config and the defaults × PPO seeds 2-4: up to 6 jobs
#    on 2 lanes + completion pass.
# 7. rl/diagnose_removal.py, rl/summarize.py (ppo_seeds_*, rl_vs_topk), export, participant-data check.
# Estimate: study ~13-17 h (2 lanes), confirmation ~4 h; ~17-21 h in all.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-/scratch/bng/cartbind/data/RL_outputs}
V6_DIR=$OUT/rl_ppo_v6
TUNE_DIR=$OUT/rl_ppo_v6_tune
SMOKE=$OUT/smoke_2026-12-13
LOG=${LOG:-logs/batch_2026-12-13}
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-0}
CONFIRM_SEEDS=(2 3 4)
mkdir -p "$LOG"
: > "$LOG/FAILED.txt"
: > "$LOG/first_pass_failures.txt"
TUNE=(--config configs/rl_v6_tune.yaml --tests GF)
TUNE_SETS=(paths.output_dir=$TUNE_DIR paths.predictor_output_dir=$V6_DIR)
STUDY_DIR=$TUNE_DIR/FC55/GF/tune/ppo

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

overrides() {   # overrides <file> <tag>: the KEY=VALUE overrides of one tag in a top3_overrides.txt
  awk -v t="$2" '$1 == t { $1 = ""; print; exit }' "$1"
}

# ------------------------------------------------------------------ job queue (shared by the 2 lanes)
next_job() {   # prints the next job of $LOG/queue.jobs (empty when done)
  local i
  i=$(cat "$LOG/queue.next")
  echo $((i + 1)) > "$LOG/queue.next"
  sed -n "$((i + 1))p" "$LOG/queue.jobs"
}

job() {   # job <name> <gpu>: conf_<tag>_s<k> (agent) or final_<tag>_s<k> (final GNN + extra seeds); skips what is done
  local name=$1 gpu=$2 kind spec tag k
  kind=${name%%_*}; spec=${name#*_}; tag=${spec%_s*}; k=${spec##*_s}
  # shellcheck disable=SC2046
  local sets=($(overrides "$STUDY_DIR/top3_overrides.txt" "$tag") rl.ppo.seed=$k rl.variant=$tag-s$k)
  case $kind in
    conf) run "$name" "$gpu" $PY -u rl/train_agent.py "${TUNE[@]}" --set "${TUNE_SETS[@]}" "${sets[@]}" ;;
    final) run "$name" "$gpu" $PY -u rl/final_gnn.py "${TUNE[@]}" --extra-seeds 1 2 --no-summary \
             --set "${TUNE_SETS[@]}" "${sets[@]}" ;;
    *) echo "unknown job $name"; return 2 ;;
  esac
}

lane() {   # lane <gpu>
  local gpu=$1 name
  while name=$(with_lock "$LOG/queue.lock" next_job) && [ -n "$name" ]; do
    job "$name" "$gpu" || echo "$name" >> "$LOG/first_pass_failures.txt"
  done
}

run_queue() {   # run_queue <label> <jobs...>: 2 lanes on a shared queue, then a completion pass alone on the GPU
  local label=$1; shift
  printf '%s\n' "$@" > "$LOG/queue.jobs"
  echo 0 > "$LOG/queue.next"
  rm -rf "$LOG/queue.lock"
  echo "=== $label: $# jobs on 2 lanes"
  lane "$GPU_A" > "$LOG/${label}_lane_a.out" 2>&1 &
  lane "$GPU_B" > "$LOG/${label}_lane_b.out" 2>&1 &
  wait
  cat "$LOG/${label}"_lane_*.out
  echo "=== $label: completion pass (finished stages are skipped in seconds)"
  for name in "$@"; do
    job "$name" "$GPU_A" || echo "$name" >> "$LOG/FAILED.txt"
  done
}

# ------------------------------------------------------------------ 1. smoke
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  [ -f "$V6_DIR/FC55/GF/predictor/metrics.json" ] || { echo "Missing $V6_DIR/FC55/GF/predictor: is OUT right?"; exit 1; }
  rm -rf "$SMOKE"
  SS=(paths.output_dir=$SMOKE/rl_ppo_v6_tune paths.predictor_output_dir=$V6_DIR paths.export_dir=null
      rl.ppo.stop_warmup_iters=4 rl.ppo.eval_every=4 rl.tune.pruner.n_startup_trials=100)
  PRUNE=(rl.tune.pruner.type=threshold rl.tune.pruner.upper=-1000000000.0 rl.tune.pruner.n_warmup_steps=0)
  SMOKE_STUDY=$SMOKE/rl_ppo_v6_tune/FC55/GF/tune/ppo
  smoke_fail() { echo "SMOKE FAILED at $1 (see $LOG/$1.log); stopping."; tail -n 30 "$LOG/$1.log"; exit 1; }
  check() {   # check <name> <python code>: an assertion on the smoke outputs
    run "$1" "$GPU_A" $PY -c "$2" || smoke_fail "$1"
  }
  run smoke_init "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --init --set "${SS[@]}" || smoke_fail smoke_init
  run smoke_trials "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --n-trials 2 --iterations 8 --set "${SS[@]}" \
    || smoke_fail smoke_trials
  run smoke_prune "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --study smoke-prune --n-trials 1 --iterations 8 \
    --set "${SS[@]}" "${PRUNE[@]}" || smoke_fail smoke_prune
  check smoke_prune_check "
import optuna; s = optuna.load_study(study_name='FC55|GF|smoke-prune',
    storage='sqlite:///$SMOKE/rl_ppo_v6_tune/FC55/GF/tune/smoke-prune/study.db')
assert [t.state.name for t in s.trials] == ['PRUNED'], [t.state.name for t in s.trials]; print('pruned OK')"
  # a worker killed in its trial (trial 2), then recovered by the completion pass
  echo "[$(date '+%F %T')] start smoke_kill (worker killed during trial 2)"
  CUDA_VISIBLE_DEVICES=$GPU_A $PY -u rl/tune_agent.py "${TUNE[@]}" --n-trials 3 --iterations 8 --set "${SS[@]}" \
    >> "$LOG/smoke_kill.log" 2>&1 &
  pid=$!
  for _ in $(seq 600); do [ -d "$SMOKE_STUDY/trial002" ] && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  sleep "${KILL_AFTER:-20}"; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null   # KILL_AFTER: s into the trial
  [ -d "$SMOKE_STUDY/trial002" ] || smoke_fail smoke_kill
  run smoke_completion "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --completion --worker 2 --n-trials 3 --iterations 8 \
    --set "${SS[@]}" || smoke_fail smoke_completion
  grep -q 'left RUNNING by a stopped worker' "$LOG/smoke_completion.log" || smoke_fail smoke_completion
  check smoke_completion_check "
import optuna; s = optuna.load_study(study_name='FC55|GF|ppo', storage='sqlite:///$SMOKE_STUDY/study.db')
states = [t.state.name for t in s.trials]
assert states.count('COMPLETE') == 3 and states[2] == 'FAIL', states
assert s.trials[-1].params == s.trials[2].params; print('completion OK', states)"
  run smoke_report "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --report --set "${SS[@]}" || smoke_fail smoke_report
  for f in tune_ppo_trials.csv tune_ppo_curves.png tune_ppo_optimization_history.png tune_ppo_parallel_coordinate.png \
           tune_ppo_param_importances.png tune_ppo_slice.png tune_ppo_contour.png tune_ppo_intermediate_values.png; do
    [ -f "$SMOKE/rl_ppo_v6_tune/summary/$f" ] || echo "  (smoke: no $f with 3 trials)"
  done
  tag=$(awk 'NR == 1 { print $1 }' "$SMOKE_STUDY/top3_overrides.txt")
  # shellcheck disable=SC2046
  CONF=($(overrides "$SMOKE_STUDY/top3_overrides.txt" "$tag") rl.ppo.seed=2 rl.variant=$tag-s2)
  run smoke_conf_agent "$GPU_A" $PY -u rl/train_agent.py "${TUNE[@]}" --iterations 8 --set "${SS[@]}" "${CONF[@]}" \
    || smoke_fail smoke_conf_agent
  run smoke_select "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --select 2 --set "${SS[@]}" || smoke_fail smoke_select
  run smoke_conf_final "$GPU_A" $PY -u rl/final_gnn.py "${TUNE[@]}" --max-epochs 2 --extra-seeds 1 --no-summary \
    --set "${SS[@]}" "${CONF[@]}" || smoke_fail smoke_conf_final
  run smoke_diagnose "$GPU_A" $PY -u rl/diagnose_removal.py "${TUNE[@]}" --set "${SS[@]}" || smoke_fail smoke_diagnose
  run smoke_summarize "$GPU_A" $PY -u rl/summarize.py --config configs/rl_v6_tune.yaml --set "${SS[@]}" \
    || smoke_fail smoke_summarize
  # memory: a worker = one process with 2 agents; 2 lanes must fit in the free GPU memory with a 25% margin
  run smoke_memory "$GPU_A" $PY - "$SMOKE_STUDY" <<'EOF' || smoke_fail smoke_memory
import glob, json, os, sys
import pandas as pd, torch
peaks = [json.load(open(p)).get('peak_gpu_gb') or 0.0 for p in glob.glob(f'{sys.argv[1]}/trial*/seed*/agent/timing.json')]
secs = [pd.read_csv(p)['seconds'].mean() for p in glob.glob(f'{sys.argv[1]}/trial*/seed*/agent/log.csv')]
peak = max(peaks, default=0.0)
print(f"  smoke trials: peak GPU memory per worker {peak:.2f} GB; {sum(secs) / max(len(secs), 1):.1f} s per PPO "
      f"iteration per agent (alone on the GPU)")
if torch.cuda.is_available():
    free, total = (x / 1e9 for x in torch.cuda.mem_get_info())
    need = 2 * peak * 1.25
    print(f"  GPU: {free:.1f} GB free of {total:.1f} GB; 2 lanes need ~{need:.1f} GB")
    sys.exit(0 if need < free else 1)
print("  no GPU visible: memory check skipped")
EOF
  tail -n 3 "$LOG/smoke_memory.log"
fi

# ------------------------------------------------------------------ 2. study: 2 workers
run study_init "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --init --set "${TUNE_SETS[@]}" \
  || { echo "study init failed"; exit 1; }
worker() {   # worker <lane> <worker number = sampler seed offset> <gpu>: restarted once after an error exit
  run "study_worker_$1" "$3" $PY -u rl/tune_agent.py "${TUNE[@]}" --worker "$2" --set "${TUNE_SETS[@]}" ||
    { echo "study_worker_$1" >> "$LOG/first_pass_failures.txt";
      run "study_worker_$1" "$3" $PY -u rl/tune_agent.py "${TUNE[@]}" --worker "$2" --set "${TUNE_SETS[@]}"; }
}
echo "=== study: 2 workers"
worker a 0 "$GPU_A" > "$LOG/study_lane_a.out" 2>&1 &
sleep 30   # lane A claims trial 0 (the defaults) first
worker b 1 "$GPU_B" > "$LOG/study_lane_b.out" 2>&1 &
wait
cat "$LOG"/study_lane_*.out

# ------------------------------------------------------------------ 3. completion pass, alone on the GPU
run study_completion "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --completion --worker 2 --set "${TUNE_SETS[@]}" \
  || echo study_completion >> "$LOG/FAILED.txt"

# ------------------------------------------------------------------ 4. report
run study_report "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --report --set "${TUNE_SETS[@]}" \
  || { echo study_report >> "$LOG/FAILED.txt"; echo "Report failed; stopping (see $LOG/study_report.log)"; exit 1; }
tail -n 15 "$LOG/study_report.log"

if [ "${SKIP_CONFIRM:-0}" != 1 ]; then
  # ---------------------------------------------------------------- 5. confirmation agents
  TAGS=($(awk '{ print $1 }' "$STUDY_DIR/top3_overrides.txt"))
  CONF_JOBS=()
  for k in "${CONFIRM_SEEDS[@]}"; do for tag in "${TAGS[@]}"; do CONF_JOBS+=(conf_${tag}_s$k); done; done
  run_queue confirm "${CONF_JOBS[@]}"
  run select "$GPU_A" $PY -u rl/tune_agent.py "${TUNE[@]}" --select "${CONFIRM_SEEDS[@]}" --set "${TUNE_SETS[@]}" \
    || echo select >> "$LOG/FAILED.txt"
  tail -n 8 "$LOG/select.log"

  # ---------------------------------------------------------------- 6. final GNNs: selected config + defaults
  if [ -f "$STUDY_DIR/selected_overrides.txt" ]; then
    selected=$(awk '{ print $1; exit }' "$STUDY_DIR/selected_overrides.txt")
    FINAL_TAGS=("$selected"); [ "$selected" != default ] && FINAL_TAGS+=(default)
    FINAL_JOBS=()
    for k in "${CONFIRM_SEEDS[@]}"; do for tag in "${FINAL_TAGS[@]}"; do FINAL_JOBS+=(final_${tag}_s$k); done; done
    run_queue final "${FINAL_JOBS[@]}"
  fi

  # ---------------------------------------------------------------- 7. diagnostics, summaries, checks
  run diagnose "$GPU_A" $PY -u rl/diagnose_removal.py "${TUNE[@]}" --set "${TUNE_SETS[@]}" \
    || echo diagnose >> "$LOG/FAILED.txt"
  run summarize "$GPU_A" $PY -u rl/summarize.py --config configs/rl_v6_tune.yaml --set "${TUNE_SETS[@]}" \
    || echo summarize >> "$LOG/FAILED.txt"
fi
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
    [ -f "$LOG/$name.log" ] && tail -n 15 "$LOG/$name.log"
  done < "$LOG/FAILED.txt"
else
  echo "All steps finished."
fi
