"""Stage 2: train the PPO pruning agent on half B of the train split, rewarded by the frozen stage-1 predictor.

Each iteration runs one stochastic episode for `rl.ppo.subjects_per_iter` half-B subjects, computes GAE and does a
clipped PPO update. The reward includes the sparsity term λ·(edges removed)/E, λ = rl.sparsity_lambda (see rl/env.py).
Every `eval_every` iterations the greedy agent is evaluated on the val subjects (and on a same-size half-B subset, for
the train/val gap); the checkpoint with the lowest val objective = MSE − λ·(1 − keep) on agent-stopped graphs (frozen
predictor, scaled target; minus the greedy return, so it is plain val MSE when λ = 0) is kept, and training stops
after `patience` evaluations without improvement.
STOP warmup (rl.ppo.stop_warmup_iters, 2026-12-06): for the first W iterations the STOP probability is frozen at
rl.policy.init_stop_prob, so the remover learns on full-depth paths before STOP can collapse. Evaluations during the
warmup are logged (stop_warmup column; the greedy agent then prunes to 0 edges, so the val objective traces the
remover's ranking) but cannot become the best checkpoint and do not count toward patience.
PPO seed: rl.ppo.seed (default: rl.seed) seeds the policy initialisation and the rollout / minibatch generators only;
the split, A/B halves and predictor stay on rl.seed (a second PPO seed measures run-to-run noise).
Greedy STOP rule (rl.greedy_stop, 2026-12-07): 'threshold' (default) or 'median', used by every greedy evaluation here
(checkpoint and final metrics). Fixed keep (rl.fixed_keep, 2026-12-07): no STOP action, every episode keeps that level;
the STOP warmup is then off (there is no STOP to freeze).
Action (rl.action, 2026-12-12): 'edges' (default, 5% of the edges a step) or 'nodes' (isolate one node a step, 54 steps
on FC55; configs/rl_v6_nodes.yaml). An agent is only loaded under a config with the same action.

Output in {output_dir}/{FC}/{TEST}/lam{λ}[_{rl.variant}]/agent/: log.csv (per iteration, incl. rollout/update seconds), evals.csv (greedy
evaluations, incl. eval seconds), best.pt (policy), last.pt (resume state), config.yaml, plots/learning_curves.png,
timing.json (minutes per component, accumulated across resumes), metrics.json (written last; val/test
frozen-predictor metrics of the best agent, plus time_*_min). A run without metrics.json resumes from last.pt.

Example:
    python rl/train_agent.py --tests GF --max-subjects 2000 --iterations 20 --set rl.sparsity_lambda=0.02
"""
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated", category=FutureWarning)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import snapshot
from common.utils import set_deterministic_training
from rl.env import PruningEnv
from rl.policy import ActorCritic
from rl.ppo import collect_rollout, greedy_metrics, ppo_update, run_greedy
from rl.predictor import clear_stage
from rl.setup import (agent_variant, base_parser, fixed_stop_step, get_device, greedy_stop_rule, init_agent_dir,
                      load_cli_config, load_rl_data, predictor_dir, rl_action, run_tag, sparsity_lambda, stage_dir)
from rl.study import load_trained_gnn
from rl.timing import TIMING_FILE, StageTimer
from topk.run_sweep import append_row, free_memory, write_json

AGENT_FILES = ('metrics.json', 'best.pt', 'last.pt', 'log.csv', 'evals.csv', TIMING_FILE)


def build_policy(cfg, data, device, rl_cfg=None):
    """ActorCritic for rl_cfg (default cfg['rl']): its policy block, n_steps, fixed keep and action (edges | nodes)."""
    rl_cfg = rl_cfg or cfg['rl']
    edge_pre = data.preprocessors.get('edge')
    edge_scaler = (edge_pre.mean_, edge_pre.scale_) if edge_pre is not None else None
    return ActorCritic(rl_cfg['policy'], data.num_nodes, data.demo_dim, data.edge_list, rl_cfg['n_steps'],
                       edge_scaler=edge_scaler, fixed_stop_step=fixed_stop_step(rl_cfg),
                       self_loop_weight=data.self_loop_weight, action=rl_action(rl_cfg)).to(device)


def saved_rl_cfg(cfg, agent_dir):
    """The rl block the agent was trained with: cfg['rl'] updated with the agent's own config.yaml, so an agent rebuilds
    with its own policy (v3 agents: z only) and fixed keep (null for agents from before 2026-12-07)."""
    rl_cfg = dict(cfg['rl'])
    path = os.path.join(agent_dir, 'config.yaml')
    if os.path.exists(path):
        with open(path) as f:
            saved = (yaml.safe_load(f) or {}).get('rl') or {}
        for key in ('policy', 'n_steps'):
            if saved.get(key):
                rl_cfg[key] = saved[key]
        rl_cfg['fixed_keep'] = saved.get('fixed_keep')
        rl_cfg['action'] = saved.get('action') or 'edges'   # agents from before 2026-12-12: edges
    return rl_cfg


def load_agent(cfg, data, agent_dir, device):
    rl_cfg = saved_rl_cfg(cfg, agent_dir)
    if rl_action(rl_cfg) != rl_action(cfg['rl']):
        raise ValueError(f"{agent_dir}: agent trained with rl.action={rl_action(rl_cfg)}, the config has "
                         f"rl.action={rl_action(cfg['rl'])}")
    policy = build_policy(cfg, data, device, rl_cfg)
    policy.load_state_dict(torch.load(os.path.join(agent_dir, 'best.pt'), map_location=device))
    return policy.eval()


def ppo_seed(cfg):
    seed = cfg['rl']['ppo'].get('seed')
    return cfg['rl']['seed'] if seed is None else int(seed)


def stop_warmup_iters(cfg):
    """rl.ppo.stop_warmup_iters; 0 with rl.fixed_keep (STOP is not a choice there)."""
    if fixed_stop_step(cfg['rl']) is not None:
        return 0
    return int(cfg['rl']['ppo'].get('stop_warmup_iters') or 0)


def load_frozen_predictor(cfg, fc_type, test, data, device):
    """The reward predictor of this run (rl/setup.py:predictor_dir: shared, or a refinement round's), frozen."""
    pred_dir = predictor_dir(cfg, fc_type, test)
    if not os.path.exists(os.path.join(pred_dir, 'metrics.json')):
        raise FileNotFoundError(f"Run rl/predictor.py (or rl/refine_predictor.py) first (no {pred_dir}/metrics.json)")
    return load_trained_gnn(pred_dir, data.num_nodes, data.demo_dim, device)


def truncate_csv(path, max_iteration):
    """Drop rows logged after the iteration a resume restarts from."""
    if os.path.exists(path):
        df = pd.read_csv(path)
        df[df['iteration'] <= max_iteration].to_csv(path, index=False)


def plot_learning_curves(agent_dir):
    log = pd.read_csv(os.path.join(agent_dir, 'log.csv'))
    evals = pd.read_csv(os.path.join(agent_dir, 'evals.csv'))
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    ax = axes.flat[0]
    for col, label in (('return_mean', 'total'), ('error_return_mean', 'error (e0 − e_stop)'),
                       ('sparsity_return_mean', 'sparsity λ·(1 − keep)')):
        ax.plot(log['iteration'], log[col], label=label)
    ax.set_title('Episode return, rollouts')
    ax.legend()
    panels = [
        ('keep_frac_mean', 'Mean edges kept, rollouts', log),
        ('entropy', 'Entropy bonus term', log),
        ('approx_kl', 'Approx. KL per update', log),
    ]
    for ax, (col, title, df) in zip(axes.flat[1:], panels):
        ax.plot(df['iteration'], df[col])
        ax.set_title(title)
    ax = axes.flat[4]
    half_b = 'train_mse' in evals   # absent when the half-B check evaluation is off (tuning trials)
    ax.plot(evals['iteration'], evals['val_mse'], label='val (agent-stopped)')
    if half_b:
        ax.plot(evals['iteration'], evals['train_mse'], label='half B (agent-stopped)')
    ax.plot(evals['iteration'], evals['val_mse_full'], '--', label='val (full graph)')
    ax.set_title('Greedy MSE (scaled target), frozen predictor')
    ax.legend()
    ax = axes.flat[5]
    ax.plot(evals['iteration'], evals['val_objective'], label='val')
    if half_b:
        ax.plot(evals['iteration'], evals['train_objective'], label='half B')
    ax.legend()
    ax.set_title('Greedy objective MSE − λ·(1 − keep) (checkpoint)')
    ax = axes.flat[6]
    ax.plot(evals['iteration'], evals['val_keep_frac_mean'], label='val')
    if half_b:
        ax.plot(evals['iteration'], evals['train_keep_frac_mean'], label='half B')
    ax.set_title('Greedy mean edges kept')
    ax.legend()
    ax = axes.flat[7]
    for col, label in (('p_stop_t0', 'mean P(STOP) on the full graph'), ('stop_frac_t0', 'fraction stopping at once')):
        ax.plot(log['iteration'], log[col], label=label)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title('STOP at step 0, rollouts')
    ax.legend()
    for ax in axes.flat:
        ax.set_xlabel('PPO iteration')
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.join(agent_dir, 'plots'), exist_ok=True)
    fig.savefig(os.path.join(agent_dir, 'plots', 'learning_curves.png'), dpi=150)
    plt.close(fig)


class AgentTrainer:
    """One PPO agent run, stepped from outside: setup (warm start, resume from last.pt), then step() until done, then
    finish(). train_agent() drives one in a loop; rl/tune_agent.py drives two in lockstep (one per PPO seed, 2026-12-11).

    Every random draw in training goes through this run's own generators (cpu_gen, dev_gen) and the policy is
    initialised right after set_deterministic_training(PPO seed), so runs stepped in the same process do not affect
    each other. check_eval=False skips the greedy half-B evaluation (logged only, never the checkpoint), final_splits
    names the splits evaluated by finish(); neither changes training.
    """

    def __init__(self, cfg, fc_type, test, data, predictor, agent_dir, device, iterations, timer, check_eval=True,
                 final_splits=('val', 'test')):
        self.cfg, self.fc_type, self.test, self.data, self.agent_dir = cfg, fc_type, test, data, agent_dir
        self.device, self.iterations, self.timer = device, iterations, timer
        self.final_splits = tuple(final_splits)
        rl_cfg, ppo_cfg = cfg['rl'], cfg['rl']['ppo']
        self.rl_cfg, self.ppo_cfg = rl_cfg, ppo_cfg
        seed, n_steps = rl_cfg['seed'], rl_cfg['n_steps']
        self.train_seed, self.warmup = ppo_seed(cfg), stop_warmup_iters(cfg)
        self.lam, self.stop_rule = sparsity_lambda(cfg), greedy_stop_rule(rl_cfg)
        os.makedirs(agent_dir, exist_ok=True)
        setup_start = time.perf_counter()
        with open(os.path.join(agent_dir, 'config.yaml'), 'w') as f:
            yaml.safe_dump(snapshot(cfg, fc=fc_type, test=test, stage='agent'), f, sort_keys=False)

        set_deterministic_training(self.train_seed)
        self.policy = build_policy(cfg, data, device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=ppo_cfg['lr'])
        self.cpu_gen = torch.Generator().manual_seed(self.train_seed)
        self.dev_gen = torch.Generator(device=device).manual_seed(self.train_seed)
        self.env = PruningEnv(predictor, data, n_steps, sparsity_lambda=self.lam, action=rl_action(rl_cfg))
        self.agent_set, self.val_set = data.sets['train_agent'], data.sets['val']
        self.train_check = None
        if check_eval:
            n_check = min(len(self.val_set), len(self.agent_set))
            check_idx = torch.randperm(len(self.agent_set), generator=torch.Generator().manual_seed(seed + 4))[:n_check]
            self.train_check = self.agent_set.subset(check_idx.to(device))
        self.y_pre = data.preprocessors['y']
        self.log_path, self.evals_path = os.path.join(agent_dir, 'log.csv'), os.path.join(agent_dir, 'evals.csv')
        self.last_path, self.best_path = os.path.join(agent_dir, 'last.pt'), os.path.join(agent_dir, 'best.pt')

        self.state = {'iteration': 0, 'best_val_objective': float('inf'), 'best_iteration': 0, 'evals_since_best': 0}
        init_dir = init_agent_dir(cfg, fc_type, test)
        if init_dir is not None and not os.path.exists(self.last_path):   # refinement: warm start (actor + critic) once
            init_path = os.path.join(init_dir, 'best.pt')
            if not os.path.exists(os.path.join(init_dir, 'metrics.json')):
                raise FileNotFoundError(f"rl.init_agent_variant: no finished agent in {init_dir}")
            self.policy.load_state_dict(torch.load(init_path, map_location=device))
            print(f"  Warm start from {init_path}")
        if os.path.exists(self.last_path):
            ckpt = torch.load(self.last_path, map_location=device, weights_only=False)
            self.policy.load_state_dict(ckpt['policy'])
            self.optimizer.load_state_dict(ckpt['optimizer'])
            self.cpu_gen.set_state(ckpt['cpu_gen'])
            self.dev_gen.set_state(ckpt['dev_gen'])
            self.state = ckpt['state']
            truncate_csv(self.log_path, self.state['iteration'])
            truncate_csv(self.evals_path, self.state['iteration'])
            print(f"  Resuming from iteration {self.state['iteration']} "
                  f"(best val objective {self.state['best_val_objective']:.4f})")
        timer.add('setup', time.perf_counter() - setup_start)

        self.start = time.time()
        self.next_iteration = self.state['iteration'] + 1
        self.stopped_early = False
        self.pending = {'ppo_rollout': 0.0, 'ppo_update': 0.0}   # added to the timer at each checkpoint, with last.pt

    @property
    def done(self):
        return self.stopped_early or self.next_iteration > self.iterations

    def step(self):
        """One PPO iteration (rollout + update), then the greedy evaluation if one is due. Returns the evaluation row
        (as appended to evals.csv), or None."""
        it, ppo_cfg, policy, timer = self.next_iteration, self.ppo_cfg, self.policy, self.timer
        policy.freeze_stop = it <= self.warmup
        timer.sync()
        t0 = time.perf_counter()
        idx = torch.randperm(len(self.agent_set), generator=self.cpu_gen)[:ppo_cfg['subjects_per_iter']].to(self.device)
        subjects = self.agent_set.subset(idx)
        roll = collect_rollout(policy, self.env, subjects, self.dev_gen, ppo_cfg['gamma'], ppo_cfg['gae_lambda'])
        timer.sync()
        t1 = time.perf_counter()
        stats = ppo_update(policy, self.optimizer, roll, subjects, ppo_cfg, self.cpu_gen)
        timer.sync()
        t2 = time.perf_counter()
        self.pending['ppo_rollout'] += t1 - t0
        self.pending['ppo_update'] += t2 - t1
        append_row(self.log_path, {'iteration': it, 'stop_warmup': policy.freeze_stop, **roll.stats, **stats,
                                   'seconds': t2 - t0,
                                   'rollout_seconds': t1 - t0, 'update_seconds': t2 - t1})
        self.next_iteration = it + 1
        if it % ppo_cfg['eval_every'] == 0 or it == self.iterations:
            return self._evaluate(it, roll, t2)
        return None

    def _evaluate(self, it, roll, t2):
        state, policy, batch_size = self.state, self.policy, self.ppo_cfg['eval_batch_size']
        val = greedy_metrics(run_greedy(policy, self.env, self.val_set, batch_size, self.stop_rule), self.val_set,
                             self.y_pre, self.data.num_edges, 'val_', self.lam)
        tr = {}
        if self.train_check is not None:
            tr = greedy_metrics(run_greedy(policy, self.env, self.train_check, batch_size, self.stop_rule),
                                self.train_check, self.y_pre, self.data.num_edges, 'train_', self.lam)
        in_warmup = policy.freeze_stop   # warmup evals: logged, never the checkpoint, no patience
        improved = not in_warmup and val['val_objective'] < state['best_val_objective']
        if improved:
            state.update(best_val_objective=val['val_objective'], best_iteration=it, evals_since_best=0)
            torch.save(policy.state_dict(), self.best_path)
        elif not in_warmup:
            state['evals_since_best'] += 1
        state['iteration'] = it
        torch.save({'policy': policy.state_dict(), 'optimizer': self.optimizer.state_dict(), 'state': state,
                    'cpu_gen': self.cpu_gen.get_state(), 'dev_gen': self.dev_gen.get_state()}, self.last_path)
        eval_seconds = time.perf_counter() - t2
        row = {'iteration': it, 'stop_warmup': in_warmup, **val, **tr, 'best': improved, 'eval_seconds': eval_seconds}
        append_row(self.evals_path, row)
        for name, seconds in self.pending.items():
            self.timer.add(name, seconds, save=False)
        self.timer.add('ppo_eval', eval_seconds)
        self.pending = dict.fromkeys(self.pending, 0.0)
        half_b = f" | half B MSE={tr['train_mse']:.4f}" if tr else ''
        print(f"  it {it}: return={roll.stats['return_mean']:.4f} keep={roll.stats['keep_frac_mean']:.2f} "
              f"P(STOP|t=0)={roll.stats['p_stop_t0']:.2f} | greedy val obj={val['val_objective']:.4f} "
              f"MSE={val['val_mse']:.4f} (full {val['val_mse_full']:.4f}) "
              f"R²={val['val_r2']:.4f} keep={val['val_keep_frac_mean']:.2f}{half_b}"
              f"{' *' if improved else ''}{' (STOP warmup)' if in_warmup else ''} "
              f"({(time.time() - self.start) / 60:.1f}m)", flush=True)
        if state['evals_since_best'] >= self.ppo_cfg['patience']:
            print(f"  Early stop: no val-objective improvement in {self.ppo_cfg['patience']} evaluations")
            self.stopped_early = True
        return row

    def finish(self):
        """Final greedy evaluation of the best checkpoint on final_splits, metrics.json (written last). Returns the row."""
        cfg, rl_cfg, ppo_cfg, state = self.cfg, self.rl_cfg, self.ppo_cfg, self.state
        self.policy.freeze_stop = False
        if not os.path.exists(self.best_path):   # the run ended inside the STOP warmup (e.g. a short smoke run)
            print("  Warning: training ended within the STOP warmup; using the last policy as the checkpoint")
            torch.save(self.policy.state_dict(), self.best_path)
            state['best_iteration'] = state['iteration']
        with self.timer.section('final_eval'):
            plot_learning_curves(self.agent_dir)
            policy = load_agent(cfg, self.data, self.agent_dir, self.device)
            metrics = {}
            for name in self.final_splits:
                metrics.update(greedy_metrics(run_greedy(policy, self.env, self.data.sets[name],
                                                         ppo_cfg['eval_batch_size'], self.stop_rule),
                                              self.data.sets[name], self.y_pre, self.data.num_edges, f'{name}_',
                                              self.lam))
        self.timer.finish()
        row = {'fc': self.fc_type, 'test': self.test, 'stage': 'agent', 'sparsity_lambda': self.lam,
               'variant': agent_variant(cfg), 'greedy_stop': self.stop_rule, 'fixed_keep': rl_cfg.get('fixed_keep'),
               'action': rl_action(rl_cfg),
               'best_iteration': state['best_iteration'], 'iterations_run': state['iteration'],
               'ppo_batch': ppo_cfg['subjects_per_iter'], 'ppo_patience': ppo_cfg['patience'],
               'ppo_seed': self.train_seed,
               'stop_warmup_iters': self.warmup, 'edge_features': '+'.join(policy.edge_features),
               'policy_trunk': policy.trunk_type, 'predictor_variant': cfg['rl'].get('predictor_variant') or '',
               'init_agent_variant': cfg['rl'].get('init_agent_variant') or '',
               'episodes': state['iteration'] * ppo_cfg['subjects_per_iter'],
               'n_agent': len(self.agent_set), 'minutes': (time.time() - self.start) / 60,
               **metrics, **self.timer.flat()}
        write_json(os.path.join(self.agent_dir, 'metrics.json'), row)   # written last: marks the stage as complete
        return row


def train_agent(cfg, fc_type, test, data, predictor, agent_dir, device, iterations, timer):
    trainer = AgentTrainer(cfg, fc_type, test, data, predictor, agent_dir, device, iterations, timer)
    while not trainer.done:
        trainer.step()
    return trainer.finish()


def main():
    parser = base_parser("Stage 2: PPO pruning agent")
    parser.add_argument('--iterations', type=int, help='Override rl.ppo.iterations')
    args = parser.parse_args()
    cfg, fc_types, tests = load_cli_config(args)
    iterations = args.iterations or cfg['rl']['ppo']['iterations']
    device = get_device()
    print(f"Using device: {device} | up to {iterations} PPO iterations")

    failed = False
    for test in tests:
        for fc_type in fc_types:
            agent_dir = stage_dir(cfg, fc_type, test, 'agent')
            if args.overwrite:
                clear_stage(agent_dir, AGENT_FILES)
            if os.path.exists(os.path.join(agent_dir, 'metrics.json')):
                print(f"[{fc_type}|{test}] Agent complete, skipping")
                continue
            fixed = cfg['rl'].get('fixed_keep')
            print(f"\n=== {fc_type} | {test} | PPO agent | {run_tag(sparsity_lambda(cfg), agent_variant(cfg))} | "
                  f"{cfg['rl']['ppo']['subjects_per_iter']} subjects/iteration, patience "
                  f"{cfg['rl']['ppo']['patience']}, PPO seed {ppo_seed(cfg)}, action {rl_action(cfg['rl'])}, STOP warmup "
                  f"{stop_warmup_iters(cfg)} iterations, "
                  f"{f'fixed keep {fixed:g} (no STOP)' if fixed is not None else 'greedy STOP ' + greedy_stop_rule(cfg['rl'])}"
                  f" ===")
            try:
                timer = StageTimer(agent_dir, device)
                with timer.section('load_data'):
                    data = load_rl_data(cfg, test, fc_type, device, args.max_subjects, save=False)
                with timer.section('load_predictor'):
                    predictor = load_frozen_predictor(cfg, fc_type, test, data, device)
                row = train_agent(cfg, fc_type, test, data, predictor, agent_dir, device, iterations, timer)
                print(f"  best iteration {row['best_iteration']}: test MSE={row['test_mse']:.4f} "
                      f"(full {row['test_mse_full']:.4f}) R²={row['test_r2']:.4f} (full {row['test_r2_full']:.4f}) "
                      f"keep={row['test_keep_frac_mean']:.2f}±{row['test_keep_frac_sd']:.2f} | "
                      f"{row['time_total_min']:.1f} min")
            except Exception:
                traceback.print_exc()
                failed = True
            finally:
                free_memory()
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
