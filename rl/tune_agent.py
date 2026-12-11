"""Optuna tuning of the PPO agent's hyperparameters (study 1, 2026-12-11, user decisions; see PLAN.md).

Each trial trains the agent once per PPO seed in rl.tune.ppo_seeds (default 0 and 1) with the trial's values of the
rl.tune.search_space keys. The seeds are stepped in lockstep in one process (rl/train_agent.py AgentTrainer), on the
frozen shared reward predictor. Every random draw goes through each run's own generators, so a seed's run is
identical to a standalone train_agent.py run with the same config (tested). Trial runs skip the half-B check
evaluation and the test evaluation: test is never looked at while tuning.

Objective (minimize): the mean over seeds of each seed's best non-warmup greedy val objective MSE − λ·(1 − keep), the
quantity the agent checkpoints on. After every evaluation the seeds' mean best-so-far is reported (step = PPO
iteration) for the pruner.

Workers: run one per lane on the same study (SQLite with heartbeats), each with its own --worker number (sampler
seed, see open_study). Each runs trials until rl.tune.n_trials have finished (complete + pruned), counting the other workers' running
trials, so the study ends at n_trials (n_trials + 1 at most, if two workers start their last trial at once).
  - Worker died: the heartbeat marks its RUNNING trial FAIL after grace_period and re-queues its params.
  - CUDA out of memory: the trial is marked FAIL (error attr) and its params re-queued once; an OOM is never scored.
  - Non-finite policy parameters (e.g. lr too high): pruned, error attr set (a bad region, as in topk/run_optuna.py).
  - --completion (only when no other worker runs): marks leftover RUNNING trials FAIL, re-queues the params of failed
    trials that never finished (up to max_retry + 1 failures each), then runs trials up to n_trials.

Modes:
  --init        create the study; enqueue the defaults (trial 0) when rl.tune.enqueue_defaults. Run once, first.
  (default)     worker
  --completion  worker that first recovers failed / interrupted trials (run alone)
  --report      study outputs in {output_dir}/{FC}/{TEST}/tune/{study}/: trials.csv, best_params.json,
                param_importances.json, plots/ (HTML + PNG), top{k}_overrides.txt (confirmation runs). Aggregate copies
                in {output_dir}/summary/: tune_{study}_trials.csv, _importance.csv, _curves.csv/.png and the plot PNGs
  --select      after the confirmation runs (lam{λ}_{tag}-s{k}): the config with the best mean val objective over
                the confirmation seeds -> selected_params.json, selected_overrides.txt,
                summary/tune_{study}_confirmation.csv

Trial outputs: {output_dir}/{FC}/{TEST}/tune/{study}/trial{n:03d}/seed{s}/agent/ (as a normal agent run).

Example (tiny, local):
    python rl/tune_agent.py --config configs/rl_v6_tune.yaml --init
    python rl/tune_agent.py --config configs/rl_v6_tune.yaml --n-trials 3 --iterations 12 --max-subjects 2000 \\
        --set rl.ppo.eval_every=4
    python rl/tune_agent.py --config configs/rl_v6_tune.yaml --report
"""
import copy
import glob
import json
import math
import os
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated", category=FutureWarning)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import get_dotted
from common.export_results import auto_export
from common.tuning import BASE_PLOTS, EXTRA_PLOTS, check_search_space, make_study, save_study_outputs, suggest_config
from rl.setup import base_parser, get_device, load_cli_config, load_rl_data, run_tag, sparsity_lambda, stage_dir
from rl.timing import StageTimer
from rl.train_agent import AgentTrainer, load_frozen_predictor
from topk.run_sweep import free_memory, write_json

State = optuna.trial.TrialState
FINISHED = (State.COMPLETE, State.PRUNED)
PLOTS = BASE_PLOTS + EXTRA_PLOTS
TOP_K = 3                      # trials taken to the confirmation runs
DEFAULT_TAG = 'default'        # confirmation runs of the defaults: lam{λ}_default-s{k}
MAX_CONSECUTIVE_FAILURES = 3   # a worker stops after this many failed trials in a row (e.g. the GPU keeps running out)
SEED_METRICS = ('val_objective', 'val_mse', 'val_r2', 'val_keep_frac_mean', 'val_keep_frac_sd')


# ------------------------------------------------------------------------------------------------ config and study

def tune_cfg(cfg):
    tcfg = cfg['rl'].get('tune')
    if not tcfg:
        raise ValueError("No rl.tune block in the config (see configs/rl_v6_tune.yaml)")
    check_search_space(tcfg['search_space'])
    return tcfg


def study_name(cfg, override=None):
    return override or tune_cfg(cfg).get('study') or 'ppo'


def tune_dir(cfg, fc_type, test, name):
    return os.path.join(stage_dir(cfg, fc_type, test), 'tune', name)


def open_study(cfg, fc_type, test, name, worker=None):
    """The study (created if new). For a worker, the sampler seed is rl.tune.seed + 1000·worker + the number of trials
    already in the study: TPE's random start-up proposals follow the seed alone, so with one seed every new worker
    process (a parallel lane, or a restarted one) would propose the same params as the others."""
    tcfg = tune_cfg(cfg)
    seed = int(tcfg.get('seed', 0))
    path = os.path.join(tune_dir(cfg, fc_type, test, name), 'study.db')

    def make(seed):
        optuna_cfg = {'seed': seed, 'direction': tcfg.get('direction', 'minimize'),
                      'sampler': tcfg.get('sampler') or {}, 'pruner': tcfg.get('pruner')}
        return make_study(path, f'{fc_type}|{test}|{name}', optuna_cfg, cfg['rl']['ppo']['iterations'],
                          heartbeat=tcfg.get('heartbeat'))

    study = make(seed)
    if worker is None:
        return study
    return make(seed + 1000 * int(worker) + len(study.get_trials(deepcopy=False)))


def param_name(key):
    return key.split('.')[-1]


def default_params(cfg):
    """Current config values of the searched keys, as Optuna params (checked against the search space)."""
    params = {}
    for key, spec in tune_cfg(cfg)['search_space'].items():
        value = get_dotted(cfg, key)
        if spec['type'] == 'float' and not float(spec['low']) <= float(value) <= float(spec['high']):
            raise ValueError(f"Default {key}={value} is outside the search space [{spec['low']}, {spec['high']}]")
        params[param_name(key)] = value
    return params


def trial_params(trial):
    """Params of a trial. A trial queued by enqueue_trial has none yet, only fixed_params; one re-queued by the heartbeat
    retry callback has its params already."""
    return trial.params or trial.system_attrs.get('fixed_params') or {}


def params_key(params):
    return tuple(sorted((k, round(float(v), 12) if isinstance(v, (int, float)) else v) for k, v in params.items()))


def requeue(study, params, retry_of, max_failures):
    """Enqueue params again unless they already finished, are queued or running, or failed max_failures times
    (counting a trial that is failing right now, still RUNNING). Returns True if enqueued."""
    key = params_key(params)
    same = [t for t in study.get_trials(deepcopy=False) if params_key(trial_params(t)) == key]
    if any(t.state in FINISHED + (State.WAITING,) for t in same):
        return False
    if any(t.state == State.RUNNING and t.number != retry_of for t in same):
        return False
    failures = sum(t.state == State.FAIL for t in same) + any(t.number == retry_of and t.state == State.RUNNING
                                                               for t in same)
    if failures > max_failures:
        return False
    study.enqueue_trial(params, user_attrs={'retry_of': int(retry_of)})
    return True


def counts(study):
    trials = study.get_trials(deepcopy=False)
    return {'finished': sum(t.state in FINISHED for t in trials), 'running': sum(t.state == State.RUNNING for t in trials),
            'waiting': sum(t.state == State.WAITING for t in trials), 'failed': sum(t.state == State.FAIL for t in trials)}


# ------------------------------------------------------------------------------------------------ trials

def policy_finite(policy):
    return all(torch.isfinite(p).all() for p in policy.parameters())


class TrialObjective:
    """The Optuna objective: one AgentTrainer per PPO seed, stepped in lockstep."""

    def __init__(self, cfg, fc_type, test, data, predictor, device, name, max_failures=1, trainer_cls=AgentTrainer):
        self.cfg, self.fc_type, self.test, self.data, self.predictor = cfg, fc_type, test, data, predictor
        self.device, self.max_failures, self.trainer_cls = device, max_failures, trainer_cls
        self.tcfg = tune_cfg(cfg)
        self.seeds = [int(s) for s in self.tcfg.get('ppo_seeds', [0, 1])]
        self.dir = tune_dir(cfg, fc_type, test, name)
        self.iterations = cfg['rl']['ppo']['iterations']

    def __call__(self, trial):
        start = time.time()
        trial_cfg, _ = suggest_config(trial, self.cfg, self.tcfg['search_space'])
        trial_dir = os.path.join(self.dir, f'trial{trial.number:03d}')
        trainers, last_rows = [], {}
        try:
            for seed in self.seeds:
                cfg = copy.deepcopy(trial_cfg)
                cfg['rl']['ppo']['seed'] = seed
                agent_dir = os.path.join(trial_dir, f'seed{seed}', 'agent')
                trainers.append(self.trainer_cls(cfg, self.fc_type, self.test, self.data, self.predictor, agent_dir,
                                                 self.device, self.iterations, StageTimer(agent_dir, self.device),
                                                 check_eval=False, final_splits=('val',)))
            while not all(t.done for t in trainers):
                evaluated = None
                for t in trainers:
                    if t.done:
                        continue
                    row = t.step()
                    if not policy_finite(t.policy):
                        raise FloatingPointError(f"non-finite policy parameters at iteration {t.next_iteration - 1}")
                    if row is not None:
                        last_rows[id(t)] = row
                        evaluated = row['iteration']
                if evaluated is not None:
                    value = float(np.mean([t.state['best_val_objective'] for t in trainers]))
                    if math.isfinite(value):
                        trial.report(value, evaluated)
                        if trial.should_prune():
                            self._set_attrs(trial, trainers, last_rows, None, start)
                            raise optuna.TrialPruned()
            rows = [t.finish() for t in trainers]
            return self._set_attrs(trial, trainers, last_rows, rows, start)
        except FloatingPointError as e:
            trial.set_user_attr('error', repr(e))
            self._set_attrs(trial, trainers, last_rows, None, start)
            raise optuna.TrialPruned() from e
        except torch.cuda.OutOfMemoryError:
            trial.set_user_attr('error', 'cuda_oom')
            trainers.clear()
            free_memory()
            if requeue(trial.study, trial.params, trial.number, self.max_failures):
                print(f"  trial {trial.number}: CUDA out of memory; its params are queued again", flush=True)
            raise
        finally:
            trainers.clear()
            free_memory()

    def _set_attrs(self, trial, trainers, last_rows, rows, start):
        """Per-seed and mean attrs; returns the objective. A seed without a non-warmup evaluation (budget within the
        STOP warmup, smoke runs only) counts with its last evaluation."""
        objectives = []
        for i, t in enumerate(trainers):
            s = self.seeds[i]
            best = t.state['best_val_objective']
            if not math.isfinite(best) and id(t) in last_rows:
                best = last_rows[id(t)]['val_objective']
                trial.set_user_attr(f'seed{s}_no_post_warmup_eval', True)
            objectives.append(best)
            trial.set_user_attr(f'seed{s}_best_val_objective', float(best))
            trial.set_user_attr(f'seed{s}_best_iteration', int(t.state['best_iteration']))
            trial.set_user_attr(f'seed{s}_iterations_run', int(t.state['iteration']))
            trial.set_user_attr(f'seed{s}_stopped_early', bool(t.stopped_early))
            if rows is not None:
                for k in SEED_METRICS:
                    trial.set_user_attr(f'seed{s}_{k}', float(rows[i][k]))
        if rows is not None:
            for k in SEED_METRICS[1:]:
                trial.set_user_attr(f'{k}_mean', float(np.mean([r[k] for r in rows])))
        trial.set_user_attr('minutes', (time.time() - start) / 60)
        return float(np.mean(objectives)) if objectives else float('nan')


def progress(study, trial):
    a = trial.user_attrs
    msg = f"  trial {trial.number} {trial.state.name.lower()}"
    if trial.value is not None:
        msg += (f" obj={trial.value:.5f} val R²={a.get('val_r2_mean', float('nan')):.4f} "
                f"keep={a.get('val_keep_frac_mean_mean', float('nan')):.2f}")
    if 'error' in a:
        msg += f" ({a['error']})"
    msg += f" {a.get('minutes', float('nan')):.1f} min | {trial.params}"
    try:
        msg += f" | best #{study.best_trial.number} obj={study.best_value:.5f}"
    except ValueError:
        pass
    c = counts(study)
    print(msg + f" | finished {c['finished']}, running {c['running']}, failed {c['failed']}", flush=True)


def run_worker(cfg, fc_type, test, name, device, n_trials, max_subjects=None, completion=False, worker=0):
    tcfg = tune_cfg(cfg)
    study = open_study(cfg, fc_type, test, name, worker)
    max_retry = int((tcfg.get('heartbeat') or {}).get('max_retry', 1))
    if completion:
        recover(study, max_retry + 1, n_trials)
    if n_trials - counts(study)['finished'] - counts(study)['running'] <= 0:
        print(f"[{fc_type}|{test}|{name}] {counts(study)['finished']} trials finished, nothing to do")
        return study
    data = load_rl_data(cfg, test, fc_type, device, max_subjects, save=False)
    predictor = load_frozen_predictor(cfg, fc_type, test, data, device)
    objective = TrialObjective(cfg, fc_type, test, data, predictor, device, name, max_failures=max_retry)
    optimize_until(study, objective, n_trials)
    return study


def optimize_until(study, objective, n_trials, max_consecutive_failures=MAX_CONSECUTIVE_FAILURES):
    """Run trials one at a time until n_trials are finished, counting the other workers' running trials (they will
    finish the study). Failed trials (e.g. CUDA OOM) don't count, so a worker whose trials keep failing would never
    end: it stops with an error after max_consecutive_failures failures in a row (the lane restart and the completion
    pass, alone on the GPU, take over)."""
    last = {}

    def on_trial(study, trial):
        progress(study, trial)
        last['state'] = trial.state

    failures = 0
    while True:
        c = counts(study)
        if n_trials - c['finished'] - c['running'] <= 0:
            return
        last.clear()
        study.optimize(objective, n_trials=1, catch=(torch.cuda.OutOfMemoryError,), callbacks=[on_trial],
                       gc_after_trial=True)
        failures = failures + 1 if last.get('state') == State.FAIL else 0
        if failures >= max_consecutive_failures:
            raise RuntimeError(f"{failures} trials in a row failed; stopping this worker")


def recover(study, max_failures, n_trials):
    """Completion pass, with no other worker running: every RUNNING trial is left over from a killed worker -> FAIL;
    then, while the study still needs trials, the params of failed trials that never finished are queued again (up to
    max_failures failures each), oldest first. Queued trials run before new samples."""
    for t in study.get_trials(deepcopy=False, states=(State.RUNNING,)):
        study.tell(t.number, state=State.FAIL)
        print(f"  trial {t.number}: left RUNNING by a stopped worker, marked FAIL")
    for t in study.get_trials(deepcopy=False, states=(State.FAIL,)):
        c = counts(study)
        if c['finished'] + c['waiting'] >= n_trials:
            break
        if requeue(study, trial_params(t), t.number, max_failures):
            print(f"  trial {t.number}: params queued again {trial_params(t)}")


def init_study(cfg, fc_type, test, name):
    study = open_study(cfg, fc_type, test, name)
    if tune_cfg(cfg).get('enqueue_defaults', True) and not study.trials:
        study.enqueue_trial(default_params(cfg), user_attrs={'defaults': True})
        print(f"[{fc_type}|{test}|{name}] study created; trial 0 = defaults {default_params(cfg)}")
    else:
        print(f"[{fc_type}|{test}|{name}] study exists with {len(study.trials)} trials")
    return study


# ------------------------------------------------------------------------------------------------ outputs

def yaml_number(value):
    """A float as a --set value YAML reads back as a float ('1e-05' would be a string: no dot)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    text = repr(float(value))
    mantissa, _, exponent = text.partition('e')
    if exponent and '.' not in mantissa:
        text = f'{mantissa}.0e{exponent}'
    return text


def override_line(tag, cfg, params):
    keys = {param_name(k): k for k in tune_cfg(cfg)['search_space']}
    return ' '.join([tag] + [f'{keys[p]}={yaml_number(v)}' for p, v in params.items()])


def trials_table(study, cfg):
    names = [param_name(k) for k in tune_cfg(cfg)['search_space']]
    rows = []
    for t in study.get_trials(deepcopy=False):
        a = t.user_attrs
        steps = sorted(t.intermediate_values)
        rows.append({'trial': t.number, 'state': t.state.name, 'objective': t.value,
                     'defaults': bool(a.get('defaults', False)),
                     'retry_of': a.get('retry_of', t.system_attrs.get('failed_trial')),
                     'error': a.get('error', ''), 'last_reported_iteration': steps[-1] if steps else None,
                     **{n: trial_params(t).get(n) for n in names},
                     **{k: v for k, v in a.items() if k not in ('defaults', 'retry_of', 'error')}})
    return pd.DataFrame(rows)


def trial_curves(sdir, trial_numbers, seeds):
    """Mean over seeds of the greedy val objective / R² / keep per evaluation, and the best-so-far objective."""
    rows = []
    for n in trial_numbers:
        evals = []
        for s in seeds:
            path = os.path.join(sdir, f'trial{n:03d}', f'seed{s}', 'agent', 'evals.csv')
            if os.path.exists(path):
                evals.append(pd.read_csv(path)[['iteration', 'stop_warmup', 'val_objective', 'val_r2',
                                                 'val_keep_frac_mean']])
        if len(evals) != len(seeds):
            continue
        merged = pd.concat(evals).groupby('iteration', as_index=False).mean(numeric_only=True)
        counted = merged['val_objective'].where(merged['stop_warmup'] == 0)   # warmup evals are never the best
        merged['best_so_far'] = counted.cummin()
        merged.insert(0, 'trial', n)
        rows.append(merged.drop(columns='stop_warmup'))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_curves(curves, table, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for n, df in curves.groupby('trial'):
        is_default = bool(table.loc[table['trial'] == n, 'defaults'].iloc[0])
        style = dict(color='black', lw=2, label=f'#{n} defaults') if is_default else dict(label=f'#{n}')
        axes[0].plot(df['iteration'], df['best_so_far'], **style)
        axes[1].plot(df['iteration'], df['val_r2'], **style)
        axes[2].plot(df['iteration'], df['val_keep_frac_mean'], **style)
    for ax, title in zip(axes, ('Best-so-far val objective (mean over seeds)', 'Greedy val R² (mean over seeds)',
                                'Greedy val keep (mean over seeds)')):
        ax.set_title(title)
        ax.set_xlabel('PPO iteration')
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(cfg, fc_type, test, name):
    tcfg = tune_cfg(cfg)
    study = open_study(cfg, fc_type, test, name)
    sdir = tune_dir(cfg, fc_type, test, name)
    complete = sorted(study.get_trials(deepcopy=False, states=(State.COMPLETE,)), key=lambda t: t.value)
    if not complete:
        raise RuntimeError(f"No completed trials yet ({counts(study)})")
    save_study_outputs(study, sdir, importance_seed=tcfg.get('seed', 0), plots=PLOTS)
    summary = os.path.join(cfg['paths']['output_dir'], 'summary')
    os.makedirs(summary, exist_ok=True)
    prefix = os.path.join(summary, f'tune_{name}')

    table = trials_table(study, cfg)
    table.to_csv(f'{prefix}_trials.csv', index=False)
    imp_path = os.path.join(sdir, 'param_importances.json')
    if os.path.exists(imp_path):
        with open(imp_path) as f:
            imp = json.load(f)
        pd.DataFrame({'param': list(imp), 'importance': list(imp.values())}).to_csv(f'{prefix}_importance.csv',
                                                                                  index=False)
    for png in glob.glob(os.path.join(sdir, 'plots', '*.png')):
        shutil.copyfile(png, f'{prefix}_{os.path.basename(png)}')

    defaults = [t.number for t in complete if t.user_attrs.get('defaults')]
    tuned = [t for t in complete if not t.user_attrs.get('defaults')]
    top = tuned[:TOP_K]
    shown = [t.number for t in tuned[:5]] + defaults
    curves = trial_curves(sdir, shown, [int(s) for s in tcfg.get('ppo_seeds', [0, 1])])
    if len(curves):
        curves.to_csv(f'{prefix}_curves.csv', index=False)
        plot_curves(curves, table, f'{prefix}_curves.png')

    lines = [override_line(f't{t.number}', cfg, t.params) for t in top]
    lines.append(override_line(DEFAULT_TAG, cfg, default_params(cfg)))
    with open(os.path.join(sdir, f'top{TOP_K}_overrides.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    c = counts(study)
    print(f"[{fc_type}|{test}|{name}] {c['finished']} finished ({len(complete)} complete), {c['failed']} failed")
    for t in complete[:5]:
        print(f"  #{t.number}{' (defaults)' if t.user_attrs.get('defaults') else ''}: obj={t.value:.5f} "
              f"val R²={t.user_attrs.get('val_r2_mean', float('nan')):.4f} "
              f"keep={t.user_attrs.get('val_keep_frac_mean_mean', float('nan')):.2f} {t.params}")
    for n in defaults:
        rank = [t.number for t in complete].index(n) + 1
        print(f"  defaults (#{n}) rank {rank} of {len(complete)}: obj={study.trials[n].value:.5f}")
    print(f"  confirmation overrides: {os.path.join(sdir, f'top{TOP_K}_overrides.txt')}")
    return table


def read_overrides(path):
    """{tag: [KEY=VALUE, ...]} from a top{k}_overrides.txt."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                tag, *sets = line.split()
                out[tag] = sets
    return out


def select(cfg, fc_type, test, name, seeds):
    """Confirmation runs lam{λ}_{tag}-s{k}: mean val objective per tag over `seeds`; the best tag is selected."""
    sdir = tune_dir(cfg, fc_type, test, name)
    overrides = read_overrides(os.path.join(sdir, f'top{TOP_K}_overrides.txt'))
    lam = sparsity_lambda(cfg)
    rows = []
    for tag, sets in overrides.items():
        metrics = []
        for k in seeds:
            path = os.path.join(stage_dir(cfg, fc_type, test, 'agent', lam, f'{tag}-s{k}'), 'metrics.json')
            if os.path.exists(path):
                with open(path) as f:
                    metrics.append(json.load(f))
        row = {'fc': fc_type, 'test': test, 'tag': tag, 'sparsity_lambda': lam, 'n_seeds': len(metrics),
               'ppo_seeds': ' '.join(str(m['ppo_seed']) for m in metrics),
               **{s.split('=', 1)[0].split('.')[-1]: float(s.split('=', 1)[1]) for s in sets}}
        for key in ('val_objective', 'val_mse', 'val_r2', 'val_keep_frac_mean', 'best_iteration', 'iterations_run'):
            values = [m[key] for m in metrics]
            row[f'{key}_mean'] = float(np.mean(values)) if values else np.nan
            row[f'{key}_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    complete = table[table['n_seeds'] == len(seeds)]
    if complete.empty:
        raise RuntimeError(f"No config has all confirmation seeds {seeds} finished")
    best = complete.sort_values('val_objective_mean').iloc[0]
    table['selected'] = table['tag'] == best['tag']
    summary = os.path.join(cfg['paths']['output_dir'], 'summary')
    os.makedirs(summary, exist_ok=True)
    table.to_csv(os.path.join(summary, f'tune_{name}_confirmation.csv'), index=False)
    write_json(os.path.join(sdir, 'selected_params.json'),
               {'tag': best['tag'], 'overrides': overrides[best['tag']], 'seeds': seeds,
                'val_objective_mean': best['val_objective_mean'], 'val_r2_mean': best['val_r2_mean']})
    with open(os.path.join(sdir, 'selected_overrides.txt'), 'w') as f:
        f.write(' '.join([best['tag']] + overrides[best['tag']]) + '\n')
    print(table[['tag', 'n_seeds', 'val_objective_mean', 'val_objective_sd', 'val_r2_mean', 'val_keep_frac_mean_mean',
                 'selected']].to_string(index=False))
    return table


def main():
    parser = base_parser("Optuna tuning of the PPO agent's hyperparameters (rl.tune)")
    parser.add_argument('--study', help='Study name (default rl.tune.study)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--init', action='store_true', help='Create the study and enqueue the defaults')
    mode.add_argument('--completion', action='store_true',
                      help='Worker that first recovers interrupted / failed trials (no other worker may run)')
    mode.add_argument('--report', action='store_true', help='Write the study outputs and confirmation overrides')
    mode.add_argument('--select', nargs='+', type=int, metavar='SEED',
                      help='Pick the best confirmation config over these PPO seeds')
    parser.add_argument('--n-trials', type=int, help='Override rl.tune.n_trials')
    parser.add_argument('--iterations', type=int, help='Override rl.ppo.iterations')
    parser.add_argument('--worker', type=int, default=0,
                        help='Worker number (0, 1, ...), part of the sampler seed; give each parallel worker its own')
    args = parser.parse_args()
    if args.overwrite:
        raise SystemExit("--overwrite is not supported: delete the tune/{study} folder by hand")
    cfg, fc_types, tests = load_cli_config(args)
    if args.iterations:
        cfg['rl']['ppo']['iterations'] = args.iterations
    name = study_name(cfg, args.study)
    n_trials = args.n_trials or tune_cfg(cfg)['n_trials']
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(f"Optuna {optuna.__version__}, torch {torch.__version__}")
    for test in tests:
        for fc_type in fc_types:
            if args.init:
                init_study(cfg, fc_type, test, name)
            elif args.report:
                report(cfg, fc_type, test, name)
            elif args.select:
                select(cfg, fc_type, test, name, args.select)
            else:
                device = get_device()
                print(f"Using device: {device} | study {name} | {n_trials} trials | seeds "
                      f"{tune_cfg(cfg).get('ppo_seeds', [0, 1])} | ≤ {cfg['rl']['ppo']['iterations']} iterations")
                run_worker(cfg, fc_type, test, name, device, n_trials, args.max_subjects, args.completion,
                           args.worker)
    if args.report or args.select:
        auto_export(cfg)


if __name__ == '__main__':
    main()
