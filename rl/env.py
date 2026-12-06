"""Vectorised pruning episodes on the GPU, rewarded by a frozen predictor.

One row per subject. A row starts from its full graph; each step it either STOPs (episode ends, reward 0) or removes
the next 5% of the original edges, with reward

    r_t = (e_t - e_{t+1}) + sparsity_lambda * m_t / E

e = the frozen predictor's squared error on the scaled target, m_t = edges removed at this step, E = original edges.
A row that reaches 0 edges is done. The undiscounted return of an episode is (e_0 - e_stop) + sparsity_lambda * (1 - keep):
sparsity_lambda is the error the agent may give up to remove every edge (0 = prediction-only reward).

Rows leave only by stopping or reaching the end, so every active row has taken the same number of steps t, and they
all remove the same number of edges next (schedule[t] - schedule[t+1]).

Opt-in variant (default = the original env; PLAN.md "Change (2026-12-06): RL variant sweep"): with
rl.policy.action_sizes, e.g. [1, 2, 4], the agent may remove several 5% chunks at once (rl/policy.py), so rows reach
different schedule levels. env.level (B,) is each row's level, read from its kept-edge count (= t by default).
"""
import torch

from rl.masking import removal_schedule
from rl.study import predict_masked


class PruningEnv:
    def __init__(self, predictor, data, n_steps=20, predict_batch_size=4096, sparsity_lambda=0.0):
        self.predictor = predictor
        self.data = data
        self.n_steps = n_steps
        self.sparsity_lambda = float(sparsity_lambda)
        self.schedule = removal_schedule(data.num_edges, n_steps)
        self.predict_batch_size = predict_batch_size

    def _predict(self, subjects, mask):
        return predict_masked(self.predictor, subjects, mask, self.data, self.predict_batch_size)

    def reset(self, subjects):
        """Start one episode per subject (SubjectTensors) from the full graph."""
        self.subjects = subjects
        B, E = len(subjects), self.data.num_edges
        device = subjects.y.device
        self.t = 0
        self.mask = torch.ones(B, E, dtype=torch.bool, device=device)
        self.done = torch.zeros(B, dtype=torch.bool, device=device)
        self.pred = self._predict(subjects, self.mask)
        self.err = (self.pred - subjects.y) ** 2
        self.pred0, self.err0 = self.pred.clone(), self.err.clone()
        self.level = torch.zeros(B, dtype=torch.long, device=device)   # schedule level (= removal steps of 5%)
        self._sched = torch.tensor(self.schedule, device=device)
        S = self.schedule   # _bonus[a, b] = λ·(edges removed going from level a to b)/E, as sparsity_bonus
        self._bonus = torch.tensor([[self.sparsity_lambda * (S[a] - S[b]) / self.data.num_edges for b in range(len(S))]
                                    for a in range(len(S))], dtype=self.err.dtype, device=device)
        self.stop_step = torch.full((B,), self.n_steps, dtype=torch.long, device=device)   # removal steps taken
        self.removal_step = torch.full((B, E), -1, dtype=torch.int8, device=device)       # step an edge was removed
        return self

    @property
    def n_remove(self):
        """Edges every active row removes at the next step."""
        return self.schedule[self.t] - self.schedule[self.t + 1]

    def step(self, stop, remove):
        """Apply one action per row. stop: (B,) bool; remove: (B, E) bool edges to drop (used where not stopping).

        Done rows are ignored. Returns (reward (B,), done (B,) after the step). A row's new level is read from its
        kept-edge count, so `remove` may drop several chunks at once (rl.policy.action_sizes) as long as it lands on a level.
        """
        if self.t >= self.n_steps:
            raise RuntimeError("All episodes are finished")
        active = ~self.done
        stopping = active & stop
        prune = active & ~stop
        reward = torch.zeros_like(self.err)

        if prune.any():
            rows = prune.nonzero(as_tuple=True)[0]
            drop = remove & prune.unsqueeze(1)
            self.mask &= ~drop
            self.removal_step[drop] = self.level.unsqueeze(1).expand_as(drop)[drop].to(torch.int8)
            old_level = self.level[rows]
            kept = self.mask[rows].sum(1)
            new_level = (self._sched > kept.unsqueeze(1)).sum(1)   # schedule is strictly decreasing
            if not (self._sched[new_level] == kept).all():
                raise ValueError("A removal must land on a schedule level (whole 5% chunks)")
            self.level[rows] = new_level
            pred = self._predict(self.subjects.subset(rows), self.mask[rows])
            err = (pred - self.subjects.y[rows]) ** 2
            reward[rows] = self.err[rows] - err + self._bonus[old_level, new_level]
            self.err[rows], self.pred[rows] = err, pred

        self.stop_step[stopping] = self.level[stopping]
        self.t += 1
        self.done |= stopping | (prune & (self.level >= self.n_steps))   # 0 edges left
        return reward, self.done.clone()

    @property
    def sparsity_bonus(self):
        """Sparsity reward of the next removal step: sparsity_lambda * (edges it removes) / E."""
        return self.sparsity_lambda * self.n_remove / self.data.num_edges

    @property
    def keep_frac(self):
        """(B,) fraction of the original edges each row currently keeps."""
        return self.mask.sum(1).float() / self.data.num_edges
