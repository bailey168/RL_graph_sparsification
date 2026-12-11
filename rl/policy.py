"""PPO actor-critic for iterative edge pruning.

State: the current pruned graph (kept edges carrying their FC features), the step t and the subject's demographics.
Edge features (rl.policy.edge_features, 2026-12-06): 'z' = the per-edge z-scored FC (what the predictor sees; the only
feature in v1-v3), 'sign' = sign of the raw FC (±1), 'abs' = |raw FC| / train RMS of raw FC. Raw FC is recovered from z
with the train-fitted edge scaler; (sign, abs) is an exact, non-redundant split of the raw value. No prior: nothing
ties the removal logits to |FC| except what PPO learns.
Each trunk (actor, critic) embeds node IDs and runs GATv2 layers over the kept edges (edge features as edge_attr), or
(rl.policy.trunk: gcn, RL v6, 2026-12-10) residual GCN layers on the dense signed-normalised adjacency of the kept
edges, with the z-scored FC as the edge weight (GCNTrunk; edge_features must be [z]).
Demographics and t/n_steps are NOT node features: each trunk builds a per-subject context [projected demo, t/n_steps]
that is used only at the heads (both are one global value per subject, so message passing adds nothing).

Action: STOP, or remove m edges (m = the next 5% of the original edges). The actor gives a STOP logit (pooled graph
embedding ⊕ context) and a removal logit per kept edge (symmetric MLP of [h_i + h_j, h_i ⊙ h_j, w_ij, context]).
The critic's value head sees its own pooled graph embedding ⊕ context.
The m edges are drawn without replacement from a Plackett–Luce distribution over the removal logits (Gumbel-top-m),
and the log-probability of the ordered draw is the PPO surrogate:
    log π = log(1 - p_stop) + Σ_j [s_(j) - logsumexp(s over kept edges not yet drawn)],   or log p_stop for STOP.
When m equals the number of kept edges (the last step) the removal is forced and contributes log-prob 0.
Greedy action (ActorCritic.greedy_action): remove the m highest-logit edges, and STOP by rl.greedy_stop:
  threshold (default, v1-v4): STOP iff p_stop >= 0.5 at this step. With a flat p_stop this is all-or-nothing: p < 0.5
             everywhere prunes to 0 edges, p >= 0.5 at step 0 keeps every edge.
  median (2026-12-07, ported from the rl-variant-sweep branch): STOP at the median of the policy's own stopping-time
             distribution, once P(stopped by step t) = 1 − Π_{s<=t} (1 − p_s) >= 0.5. Same as threshold at step 0.
STOP warmup (rl.ppo.stop_warmup_iters): while `freeze_stop` is set, the STOP logit is the constant
logit(init_stop_prob) (no gradient), so early training explores full-depth paths and the remover learns before STOP can
collapse to "stop at once".
Fixed keep (rl.fixed_keep, 2026-12-07, ported from the rl-variant-sweep branch): `fixed_stop_step` = s removes STOP as
a choice. The STOP logit is forced to -FORCE before step s and +FORCE at s (no gradient), so every episode removes
exactly s steps and keeps the schedule level s; only which edges is learned. The forced logit makes sampling, the
log-prob (STOP terms are exactly 0), the entropy (H(STOP) = 0) and both greedy rules exact without separate code paths;
the removal entropy is dropped at the forced STOP state, where no removal is possible.
Node action (action='nodes', rl.action, 2026-12-12): each step removes ONE node instead of m edges: every edge the node
still has is dropped and the node stays in the graph, isolated (rl/masking.py node_schedule). The trunks are unchanged;
a node head (MLP of [h_i, context]) gives one removal logit per node, NEG at nodes already isolated (degree 0 in the
mask), and one node is drawn from the softmax (the same Plackett–Luce code with m = 1; `order` holds the node index).
removal_edges() turns either action into the (B, E) edges to drop, so the env, rollouts and greedy episodes only see
edge masks. The removal entropy is normalised by log(#live nodes).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.aggr import AttentionalAggregation

from common.graphs import dense_gcn_adj
from rl.masking import ACTIONS, alive_nodes, masked_batch, node_incident_edges

NEG = -1e9   # logit for edges that cannot be removed (finite, so no NaN gradients)
FORCE = 1e9  # |STOP logit| when STOP is forced (fixed keep): sigmoid gives exactly 0 or 1, logsigmoid exactly 0
GREEDY_STOP_RULES = ('threshold', 'median')
TRUNKS = ('gatv2', 'gcn')
EDGE_FEATURES = ('z', 'sign', 'abs')


def policy_edge_features(policy_cfg):
    """rl.policy.edge_features; missing = ['z'] (the v1-v3 policy, so old checkpoints rebuild unchanged)."""
    feats = list(policy_cfg.get('edge_features') or ['z'])
    bad = [f for f in feats if f not in EDGE_FEATURES]
    if bad or len(set(feats)) != len(feats):
        raise ValueError(f"rl.policy.edge_features must be distinct values from {EDGE_FEATURES}, got {feats}")
    return feats


class Trunk(nn.Module):
    """Node-ID embedding -> GATv2 stack (LayerNorm, ELU) -> node embeddings, attention-pooled graph and the
    head-only context [projected demographics, t]."""

    def __init__(self, num_nodes, demo_dim, embedding_dim, demo_embed_dim, hidden_channels, heads, gnn_num_layers,
                 edge_dim=1):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.normal_(self.node_embedding.weight, std=0.1)
        self.demo_projection = nn.Linear(demo_dim, demo_embed_dim)
        in_dim = embedding_dim   # node ID only (demographics and t go to the heads)
        self.convs = nn.ModuleList([
            GATv2Conv(in_dim if i == 0 else hidden_channels, hidden_channels, heads=heads, concat=False,
                      edge_dim=edge_dim, residual=True, add_self_loops=True, fill_value='mean')
            for i in range(gnn_num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(gnn_num_layers)])
        self.pool = AttentionalAggregation(gate_nn=nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2), nn.ELU(), nn.Linear(hidden_channels // 2, 1)))
        self.context_dim = demo_embed_dim + 1

    def forward(self, edge_vals, mask, t_frac, demo, edge_list):
        """edge_vals: (B, E, F) edge features. Returns node embeddings (B, N, H), graph embedding (B, H) and context
        [demo, t_frac] (B, De + 1)."""
        B, N = mask.shape[0], self.num_nodes
        context = torch.cat([self.demo_projection(demo), t_frac.unsqueeze(1)], dim=1)
        x = self.node_embedding.weight.expand(B, N, -1).reshape(B * N, -1)
        g = masked_batch(edge_vals, mask, edge_list, N, demo)
        for conv, norm in zip(self.convs, self.norms):
            x = F.elu(norm(conv(x, g.edge_index, edge_attr=g.edge_attr)))
        return x.view(B, N, -1), self.pool(x, g.batch, dim_size=B), context


class GCNTrunk(nn.Module):
    """Dense residual GCN trunk (rl.policy.trunk: gcn), with the same interface as Trunk.

    Node-ID embedding -> gnn_num_layers × [x = ELU(LayerNorm(Â·lin(x) + b + skip(x)))] -> attention-pooled graph, with Â
    the signed symmetric-normalised adjacency of the kept edges (graphs.dense_gcn_adj, z-scored FC as the weight,
    self-loops self_loop_weight), as in the GCN reward predictor. skip = identity, or a bias-free Linear when the
    dimensions differ. Demographics and t go to the context only, as in Trunk.
    """

    def __init__(self, num_nodes, demo_dim, embedding_dim, demo_embed_dim, hidden_channels, gnn_num_layers,
                 self_loop_weight=1.0):
        super().__init__()
        self.num_nodes = num_nodes
        self.self_loop_weight = float(self_loop_weight)
        self.node_embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.normal_(self.node_embedding.weight, std=0.1)
        self.demo_projection = nn.Linear(demo_dim, demo_embed_dim)
        dims = [embedding_dim] + [hidden_channels] * (gnn_num_layers - 1)
        self.lins = nn.ModuleList([nn.Linear(d, hidden_channels) for d in dims])
        self.skips = nn.ModuleList([nn.Identity() if d == hidden_channels else nn.Linear(d, hidden_channels, bias=False)
                                    for d in dims])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(gnn_num_layers)])
        self.gate = nn.Sequential(nn.Linear(hidden_channels, hidden_channels // 2), nn.ELU(),
                                  nn.Linear(hidden_channels // 2, 1))
        self.context_dim = demo_embed_dim + 1

    def forward(self, edge_vals, mask, t_frac, demo, edge_list):
        """edge_vals: (B, E, 1) (the z-scored FC). Returns node embeddings (B, N, H), graph embedding (B, H) and
        context [demo, t_frac] (B, De + 1)."""
        context = torch.cat([self.demo_projection(demo), t_frac.unsqueeze(1)], dim=1)
        adj = dense_gcn_adj(edge_vals[..., 0], edge_list, self.num_nodes, self.self_loop_weight, mask=mask)
        x = self.node_embedding.weight                                   # (N, emb), broadcast over the batch
        for lin, skip, norm in zip(self.lins, self.skips, self.norms):
            x = F.elu(norm(adj @ lin(x) + skip(x)))                     # (B, N, H)
        if x.dim() == 2:   # no layers
            x = x.expand(mask.shape[0], -1, -1)
        gate = torch.softmax(self.gate(x), dim=1)                        # (B, N, 1)
        return x, (gate * x).sum(dim=1), context


def mlp(in_dim, hidden, out_dim=1, layers=2):
    mods, d = [], in_dim
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden), nn.ELU()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


def removal_log_prob(logits, order, kept):
    """Plackett–Luce log-probability of drawing `order` (B, M; -1 = padding at the end) in that order from `kept`.

    logits: (B, E) removal logits (only kept entries matter); kept: (B, E) bool.
    Denominator of draw j: logsumexp over kept edges not drawn before j = logaddexp(never-drawn mass, suffix of the
    drawn logits from j on).
    """
    valid = order >= 0
    idx = order.clamp(min=0)
    sel = logits.gather(1, idx).masked_fill(~valid, NEG)
    drawn = torch.zeros_like(logits).scatter_add(1, idx, valid.to(logits.dtype)) > 0
    rest = logits.masked_fill(~kept | drawn, NEG).logsumexp(dim=1, keepdim=True)
    suffix = sel.flip(1).logcumsumexp(dim=1).flip(1)
    return ((sel - torch.logaddexp(rest, suffix)) * valid).sum(dim=1)


def removal_entropy(logits, kept):
    """Entropy of one removal draw (softmax over kept edges), divided by log(#kept) so it lies in [0, 1]."""
    logp = logits.masked_fill(~kept, NEG).log_softmax(dim=1)
    h = -(logp.exp() * logp).masked_fill(~kept, 0.0).sum(dim=1)
    return h / torch.log(kept.sum(dim=1).clamp(min=2).to(logits.dtype))


def bernoulli_entropy(logit):
    p = torch.sigmoid(logit)
    return -(p * F.logsigmoid(logit) + (1 - p) * F.logsigmoid(-logit))


def sample_removal(logits, m, greedy=False, generator=None):
    """(B, m) edge indices in draw order: Gumbel-top-m (= a Plackett–Luce sample), or the top-m logits if greedy."""
    keys = logits
    if not greedy:
        u = torch.rand(logits.shape, generator=generator, device=logits.device).clamp_(1e-10, 1 - 1e-10)
        keys = logits - torch.log(-torch.log(u))
    return keys.topk(m, dim=1).indices


class ActorCritic(nn.Module):
    def __init__(self, policy_cfg, num_nodes, demo_dim, edge_list, n_steps, edge_scaler=None, fixed_stop_step=None,
                 self_loop_weight=1.0, action='edges'):
        """edge_scaler: (mean_, scale_) of the train-fitted per-edge scaler (needed for 'sign' and 'abs').
        self_loop_weight: graph.self_loop_weight, for the GCN trunk.
        fixed_stop_step: None = the agent learns when to STOP; s in 1..n_steps-1 = every episode stops after exactly s
        removal steps (rl.fixed_keep).
        action: 'edges' (remove m edges a step) or 'nodes' (isolate one node a step), see the module docstring."""
        super().__init__()
        c = policy_cfg
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {action!r}")
        if action == 'nodes' and fixed_stop_step is not None:
            raise ValueError("fixed keep is for the edge action only")
        self.action = action
        self.num_nodes = num_nodes
        self.n_steps = n_steps
        if fixed_stop_step is not None and not 0 < int(fixed_stop_step) < n_steps:
            raise ValueError(f"fixed_stop_step must be in 1..{n_steps - 1}, got {fixed_stop_step}")
        self.fixed_stop_step = None if fixed_stop_step is None else int(fixed_stop_step)
        self.edge_features = policy_edge_features(c)
        n_feat = len(self.edge_features)
        self.trunk_type = c.get('trunk') or 'gatv2'   # missing = gatv2 (v1-v5 agents)
        if self.trunk_type not in TRUNKS:
            raise ValueError(f"rl.policy.trunk must be one of {TRUNKS}, got {self.trunk_type!r}")
        if self.trunk_type == 'gcn' and self.edge_features != ['z']:
            raise ValueError("rl.policy.trunk: gcn uses the z-scored FC as the edge weight: edge_features must be [z]")
        self.register_buffer('edge_list', edge_list.clone(), persistent=False)
        if self.edge_features != ['z']:
            if edge_scaler is None:
                raise ValueError(f"edge features {self.edge_features} need the edge scaler (mean_, scale_)")
            mean, scale = (torch.as_tensor(np.asarray(a, dtype=np.float32)) for a in edge_scaler)
            # buffers, not parameters, and not saved: state dicts stay the same as for a ['z'] policy of equal size
            self.register_buffer('edge_mean', mean, persistent=False)
            self.register_buffer('edge_scale', scale, persistent=False)
            self.register_buffer('fc_rms', (scale ** 2 + mean ** 2).mean().sqrt(), persistent=False)
        if self.trunk_type == 'gcn':
            trunk = lambda: GCNTrunk(num_nodes, demo_dim, c['embedding_dim'], c['demo_embed_dim'], c['hidden_channels'],
                                     c['gnn_num_layers'], self_loop_weight)
        else:
            trunk = lambda: Trunk(num_nodes, demo_dim, c['embedding_dim'], c['demo_embed_dim'], c['hidden_channels'],
                                  c['heads'], c['gnn_num_layers'], edge_dim=n_feat)
        self.actor, self.critic = trunk(), trunk()
        H, ctx = c['hidden_channels'], self.actor.context_dim
        if action == 'nodes':
            self.node_head = mlp(H + ctx, c['mlp_hidden'], layers=3)
        else:
            self.edge_head = mlp(2 * H + n_feat + ctx, c['mlp_hidden'], layers=3)
        self.stop_head = mlp(H + ctx, c['mlp_hidden'])
        self.value_head = mlp(H + ctx, c['mlp_hidden'])
        p0 = c['init_stop_prob']
        self.init_stop_logit = math.log(p0 / (1 - p0))
        self.freeze_stop = False   # STOP warmup: constant STOP logit (set per iteration by rl/train_agent.py)
        with torch.no_grad():   # start near p_stop = init_stop_prob regardless of the input
            self.stop_head[-1].weight.mul_(0.01)
            self.stop_head[-1].bias.fill_(self.init_stop_logit)

    def edge_inputs(self, edge_vals):
        """(B, E, F) edge features from z-scored FC (B, E); a (B, E, F) input is returned as is (precomputed, e.g.
        with one feature permuted by rl/diagnose_removal.py)."""
        if edge_vals.dim() == 3:
            return edge_vals
        if self.edge_features == ['z']:
            return edge_vals.unsqueeze(-1)
        raw = edge_vals * self.edge_scale + self.edge_mean
        cols = {'z': edge_vals, 'sign': torch.sign(raw), 'abs': raw.abs() / self.fc_rms}
        return torch.stack([cols[f] for f in self.edge_features], dim=-1)

    def _steps(self, t, B, device):
        t = torch.as_tensor(t, device=device)
        return t.expand(B) if t.dim() == 0 else t

    def _t_frac(self, t, B, device):
        return self._steps(t, B, device).float() / self.n_steps

    def _forced_stop(self, t, B, device):
        """fixed keep: (B,) bool, True where STOP is forced (t >= fixed_stop_step); None without fixed keep."""
        if self.fixed_stop_step is None:
            return None
        return self._steps(t, B, device) >= self.fixed_stop_step

    def kept_items(self, mask):
        """(B, items) bool: what the next removal can draw from, kept edges (edges) or live nodes (nodes)."""
        if self.action == 'nodes':
            return alive_nodes(mask, self.edge_list, self.num_nodes)
        return mask

    def draws(self, m):
        """Items drawn per removal step: the m edges of the step, or one node."""
        return 1 if self.action == 'nodes' else m

    def removal_edges(self, mask, order):
        """(B, E) bool edges an action drops: the drawn edges (order (B, m)), or every kept edge of the drawn node
        (order (B, 1)). -1 entries (padding) are ignored."""
        if self.action == 'nodes':
            return node_incident_edges(mask, order[:, 0], self.edge_list) & (order[:, :1] >= 0)
        valid = order >= 0
        drop = torch.zeros_like(mask).scatter_(1, order.clamp(min=0), valid)
        return drop & mask

    def policy_logits(self, edge_vals, mask, t, demo):
        """(removal logits (B, E) with NEG at removed edges, or (B, N) with NEG at isolated nodes for the node action,
        STOP logit (B,)).

        edge_vals: z-scored FC (B, E), or precomputed edge features (B, E, F)."""
        B = mask.shape[0]
        feats = self.edge_inputs(edge_vals)
        h, g, context = self.actor(feats, mask, self._t_frac(t, B, mask.device), demo, self.edge_list)
        if self.action == 'nodes':
            ctx = context.unsqueeze(1).expand(-1, h.shape[1], -1)
            scores = self.node_head(torch.cat([h, ctx], dim=2)).squeeze(2)                    # (B, N)
            logits = scores.masked_fill(~self.kept_items(mask), NEG)
        else:
            b, e = mask.nonzero(as_tuple=True)
            hi, hj = h[b, self.edge_list[e, 0]], h[b, self.edge_list[e, 1]]
            scores = self.edge_head(torch.cat([hi + hj, hi * hj, feats[b, e], context[b]], dim=1)).squeeze(1)
            logits = feats.new_full(mask.shape, NEG).index_put((b, e), scores)
        forced = self._forced_stop(t, B, mask.device)
        if forced is not None:
            stop_logit = torch.where(forced, feats.new_tensor(FORCE), feats.new_tensor(-FORCE))
        elif self.freeze_stop:
            stop_logit = feats.new_full((B,), self.init_stop_logit)
        else:
            stop_logit = self.stop_head(torch.cat([g, context], dim=1)).squeeze(1)
        return logits, stop_logit

    def value(self, edge_vals, mask, t, demo):
        B = mask.shape[0]
        _, g, context = self.critic(self.edge_inputs(edge_vals), mask, self._t_frac(t, B, mask.device), demo,
                                    self.edge_list)
        return self.value_head(torch.cat([g, context], dim=1)).squeeze(1)

    @torch.no_grad()
    def act(self, edge_vals, mask, t, demo, m, greedy=False, generator=None, with_value=True):
        """One action per row, all rows at the same step t removing m edges.

        Returns stop (B,) bool, order (B, m) long, log-prob (B,) and value (B,) (None if with_value=False).
        """
        logits, stop_logit = self.policy_logits(edge_vals, mask, t, demo)
        if greedy:
            stop = stop_logit >= 0
        else:
            u = torch.rand(stop_logit.shape, generator=generator, device=stop_logit.device)
            stop = u < torch.sigmoid(stop_logit)
        order = sample_removal(logits, self.draws(m), greedy, generator)
        logp = self._log_prob(logits, stop_logit, mask, stop, order)
        value = self.value(edge_vals, mask, t, demo) if with_value else None
        return stop, order, logp, value

    @torch.no_grad()
    def greedy_action(self, edge_vals, mask, t, demo, m, log_surv, stop_rule='threshold'):
        """Deterministic action: the m highest removal logits, and STOP by `stop_rule` (see the module docstring).

        log_surv (B,): log Π_{s<t} (1 − p_s) along this greedy path (zeros at step 0). Returns (stop (B,) bool,
        order (B, m), updated log_surv).
        """
        if stop_rule not in GREEDY_STOP_RULES:
            raise ValueError(f"Unknown greedy stop rule {stop_rule!r} (expected one of {GREEDY_STOP_RULES})")
        logits, stop_logit = self.policy_logits(edge_vals, mask, t, demo)
        order = sample_removal(logits, self.draws(m), greedy=True)
        log_surv = log_surv + F.logsigmoid(-stop_logit)
        stop = stop_logit >= 0 if stop_rule == 'threshold' else log_surv <= math.log(0.5)
        return stop, order, log_surv

    def _log_prob(self, logits, stop_logit, mask, stop, order):
        kept = self.kept_items(mask)
        forced = (order >= 0).sum(1) >= kept.sum(1)   # removing every kept edge: no choice
        logp_remove = torch.where(forced, torch.zeros_like(stop_logit), removal_log_prob(logits, order, kept))
        return torch.where(stop, F.logsigmoid(stop_logit), F.logsigmoid(-stop_logit) + logp_remove)

    def evaluate_actions(self, edge_vals, mask, t, demo, stop, order):
        """Log-prob, entropy bonus (H(STOP) + normalised H(one removal draw)) and value for stored transitions.

        order: (B, M) padded with -1 (rows from different steps remove different numbers of edges).
        """
        logits, stop_logit = self.policy_logits(edge_vals, mask, t, demo)
        logp = self._log_prob(logits, stop_logit, mask, stop, order)
        kept = self.kept_items(mask)
        forced = (order >= 0).sum(1) >= kept.sum(1)
        stop_forced = self._forced_stop(t, mask.shape[0], mask.device)
        if stop_forced is not None:   # fixed keep: no removal choice at the forced STOP state
            forced = forced | stop_forced
        entropy = bernoulli_entropy(stop_logit) + torch.where(forced, torch.zeros_like(stop_logit),
                                                              removal_entropy(logits, kept))
        return logp, entropy, self.value(edge_vals, mask, t, demo)
