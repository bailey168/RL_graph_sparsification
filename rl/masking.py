"""Edge masks and masked minibatches for the RL stage.

Every subject's graph has the same E candidate edges (edge_list), so a sparsified graph is just a (E,) bool mask.
masked_batch turns a (B, E) mask on the GPU into a batched graph with no Python loop over subjects: the `edge_attr` format
GATv2Net expects, or (2026-12-10, RL v6) the `gcn_norm` format GCNNet expects (signed-normalised edge_weight +
self-loops). MaskedLoader wraps it as a drop-in loader for common.train.fit.
"""
from dataclasses import dataclass

import torch

from common.loader import TensorBatch


def removal_schedule(num_edges, n_steps=20):
    """Kept-edge counts k_0..k_n after t removal steps: k_t = max(1, floor((n-t)*E/n)), and k_n = 0.

    Same rule as topk.sparsify.num_kept_edges at keep = (n-t)/n, in integer arithmetic (no float rounding).
    Needs num_edges >= n_steps so that every step removes at least one edge.
    """
    if num_edges < n_steps:
        raise ValueError(f"num_edges={num_edges} < n_steps={n_steps}: some steps would remove no edges")
    return [max(1, (n_steps - t) * num_edges // n_steps) if t < n_steps else 0 for t in range(n_steps + 1)]


ACTIONS = ('edges', 'nodes')


def node_schedule(num_nodes):
    """Node action (rl.action: nodes, 2026-12-12): kept-edge counts k_0..k_{N-1} of a complete graph after t node
    removals, k_t = C(N - t, 2). Removing a node removes every edge it still has (the node stays, isolated), so after
    t removals every subject keeps the same C(N - t, 2) edges' worth: k_{N-1} = 0, n_steps = N - 1."""
    return [(num_nodes - t) * (num_nodes - t - 1) // 2 for t in range(num_nodes)]


def check_complete(num_edges, num_nodes):
    if num_edges != num_nodes * (num_nodes - 1) // 2:
        raise ValueError(f"rl.action: nodes needs the complete graph: {num_edges} edges for {num_nodes} nodes "
                         f"(expected {num_nodes * (num_nodes - 1) // 2})")


def action_schedule(action, num_edges, num_nodes, n_steps):
    """Kept-edge counts per step for rl.action: 'edges' (removal_schedule, 1/n_steps of the edges a step) or 'nodes'
    (node_schedule; n_steps must be num_nodes - 1)."""
    if action == 'edges':
        return removal_schedule(num_edges, n_steps)
    if action != 'nodes':
        raise ValueError(f"rl.action must be one of {ACTIONS}, got {action!r}")
    check_complete(num_edges, num_nodes)
    if n_steps != num_nodes - 1:
        raise ValueError(f"rl.action: nodes needs rl.n_steps = num_nodes - 1 = {num_nodes - 1}, got {n_steps}")
    return node_schedule(num_nodes)


def node_degrees(mask, edge_list, num_nodes):
    """(B, N) number of kept edges per node. mask (B, E) bool, edge_list (E, 2) on the same device."""
    m = mask.to(torch.float32)
    deg = torch.zeros(mask.shape[0], num_nodes, device=mask.device)
    return deg.index_add(1, edge_list[:, 0], m).index_add(1, edge_list[:, 1], m)


def alive_nodes(mask, edge_list, num_nodes):
    """(B, N) bool: nodes with at least one kept edge (the nodes a node action can still remove)."""
    return node_degrees(mask, edge_list, num_nodes) > 0


def node_incident_edges(mask, nodes, edge_list):
    """(B, E) bool: the kept edges touching nodes[b] (B,), i.e. the edges a node removal drops."""
    nodes = nodes.view(-1, 1)
    return mask & ((edge_list[:, 0].view(1, -1) == nodes) | (edge_list[:, 1].view(1, -1) == nodes))


def edge_mask_from_alive(alive, edge_list):
    """(n, E) bool edge masks keeping the edges whose two endpoints are both alive. alive (n, N) bool."""
    return alive[:, edge_list[:, 0]] & alive[:, edge_list[:, 1]]


def node_masks_for_counts(removed, edge_list, num_nodes, generator=None):
    """(n, E) bool masks with removed[i] random nodes isolated in row i (removed: (n,) long, on CPU). CPU output."""
    ranks = torch.rand(len(removed), num_nodes, generator=generator).argsort(dim=1).argsort(dim=1)
    return edge_mask_from_alive(ranks >= removed.view(-1, 1), edge_list.cpu())


def random_node_masks(n, edge_list, num_nodes, generator=None):
    """Node mask augmentation: per row, a number of removed nodes uniform over 0..N-1 (the node_schedule levels),
    then random nodes."""
    return node_masks_for_counts(torch.randint(0, num_nodes, (n,), generator=generator), edge_list, num_nodes,
                                 generator)


def stratified_node_masks(n, edge_list, num_nodes, generator=None):
    """Fixed evaluation masks: the N node levels (0..N-1 nodes removed) balanced across rows, random nodes."""
    levels = (torch.arange(n) % num_nodes)[torch.randperm(n, generator=generator)]
    return node_masks_for_counts(levels, edge_list, num_nodes, generator)


def random_action_masks(n, action, edge_list, num_nodes, n_steps, generator=None):
    """Random masks of the action's kind: random_masks (edges) or random_node_masks (nodes)."""
    if action == 'nodes':
        return random_node_masks(n, edge_list, num_nodes, generator)
    return random_masks(n, edge_list.shape[0], n_steps, generator)


def stratified_action_masks(n, action, edge_list, num_nodes, n_steps, generator=None):
    if action == 'nodes':
        return stratified_node_masks(n, edge_list, num_nodes, generator)
    return stratified_masks(n, edge_list.shape[0], n_steps, generator)


def masks_for_counts(counts, num_edges, generator=None):
    """(n, E) bool masks keeping counts[i] edges of row i, chosen uniformly at random. counts: (n,) long, on CPU."""
    scores = torch.rand(len(counts), num_edges, generator=generator)
    ranks = scores.argsort(dim=1).argsort(dim=1)                  # each row: a random permutation of 0..E-1
    return ranks < counts.view(-1, 1)


def random_masks(n, num_edges, n_steps=20, generator=None):
    """Mask augmentation: per row, a keep level uniform over the n_steps+1 schedule levels, then random edges."""
    schedule = torch.tensor(removal_schedule(num_edges, n_steps))
    levels = torch.randint(0, n_steps + 1, (n,), generator=generator)
    return masks_for_counts(schedule[levels], num_edges, generator)


def stratified_masks(n, num_edges, n_steps=20, generator=None):
    """Fixed evaluation masks: the n_steps+1 levels are balanced across rows (in random order), random edges."""
    schedule = torch.tensor(removal_schedule(num_edges, n_steps))
    levels = (torch.arange(n) % (n_steps + 1))[torch.randperm(n, generator=generator)]
    return masks_for_counts(schedule[levels], num_edges, generator)


def level_masks(n, num_edges, level, n_steps=20, generator=None):
    """n random masks all at schedule level `level` (keep = k_level edges)."""
    k = removal_schedule(num_edges, n_steps)[level]
    return masks_for_counts(torch.full((n,), k, dtype=torch.long), num_edges, generator)


def topk_masks(scores, k):
    """(n, E) bool masks keeping each row's k highest-scoring edges (the top-K personal rule when scores = |raw FC|)."""
    mask = torch.zeros(scores.shape, dtype=torch.bool, device=scores.device)
    if k > 0:
        mask.scatter_(1, scores.topk(k, dim=1).indices, True)
    return mask


MASK_GRAPH_FORMATS = ('edge_attr', 'gcn_norm')


def masked_batch(edge_vals, mask, edge_list, num_nodes, demographics, y=None, eid=None, graph_format='edge_attr',
                 self_loop_weight=1.0):
    """Batched graph from masks, in the format graphs.build_graphs gives for the same kept edges.

    edge_vals: (B, E) signed edge values, or (B, E, F) edge features (the RL policy, edge_attr only); mask: (B, E) bool
    kept edges; edge_list: (E, 2) long node pairs; demographics: (B, D). Kept-edge counts may differ between rows. All
    tensors on one device.
    graph_format 'edge_attr' (GATv2): kept edges in both directions with their value as a 1-d edge_attr (F-d for
    (B, E, F) input); no self-loops (GATv2Conv adds them).
    graph_format 'gcn_norm' (GCN): kept edges in both directions plus a self-loop per node (if self_loop_weight > 0),
    with `edge_weight` = the signed symmetric normalisation of graphs.signed_gcn_norm: deg_i = s + Σ_j |w_ij|,
    ŵ_ij = w_ij / sqrt(deg_i·deg_j), self-loop s / deg_i.
    """
    if graph_format not in MASK_GRAPH_FORMATS:
        raise ValueError(f"Unknown graph_format '{graph_format}' (expected one of {MASK_GRAPH_FORMATS})")
    B = mask.shape[0]
    device = mask.device
    b, e = mask.nonzero(as_tuple=True)
    offsets = b * num_nodes
    src, dst = edge_list[e, 0] + offsets, edge_list[e, 1] + offsets
    w = edge_vals[b, e]
    graph_ids = torch.arange(B, device=device)
    fields = dict(x=torch.arange(num_nodes, device=device).repeat(B), batch=graph_ids.repeat_interleave(num_nodes),
                  demographics=demographics, y=y, eid=eid, num_graphs=B)
    if graph_format == 'edge_attr':
        return TensorBatch(edge_index=torch.stack([torch.cat([src, dst]), torch.cat([dst, src])]),
                           edge_attr=torch.cat([w, w]) if w.dim() == 2 else torch.cat([w, w]).unsqueeze(-1), **fields)
    if w.dim() != 1:
        raise ValueError("The gcn_norm format takes one value per edge (edge_vals (B, E))")
    n_total = B * num_nodes
    w64, abs_w = w.double(), w.abs().double()
    deg = torch.full((n_total,), float(self_loop_weight), dtype=torch.float64, device=device)
    deg = deg.index_add(0, src, abs_w).index_add(0, dst, abs_w)
    deg_inv_sqrt = torch.where(deg > 0, deg.clamp_min(1e-300).rsqrt(), torch.zeros_like(deg))
    src_all, dst_all, w_all = [src, dst], [dst, src], [w64, w64]
    if self_loop_weight > 0:
        nodes = torch.arange(n_total, device=device)
        src_all.append(nodes)
        dst_all.append(nodes)
        w_all.append(torch.full((n_total,), float(self_loop_weight), dtype=torch.float64, device=device))
    src_all, dst_all, w_all = torch.cat(src_all), torch.cat(dst_all), torch.cat(w_all)
    edge_weight = (deg_inv_sqrt[src_all] * w_all * deg_inv_sqrt[dst_all]).float()
    return TensorBatch(edge_index=torch.stack([src_all, dst_all]), edge_weight=edge_weight, **fields)


@dataclass
class SubjectTensors:
    """One subject set's arrays on the device: edge_vals (n, E), demo (n, D), y (n,) scaled target, eid (n,)."""
    edge_vals: torch.Tensor
    demo: torch.Tensor
    y: torch.Tensor
    eid: torch.Tensor

    def __len__(self):
        return self.y.shape[0]

    def subset(self, idx):
        return SubjectTensors(self.edge_vals[idx], self.demo[idx], self.y[idx], self.eid[idx])

    @classmethod
    def from_prepared(cls, split, device):
        """From one split of common.data.prepare_splits (edge_vals, demo, y, eids numpy arrays)."""
        to = lambda a, dtype: torch.as_tensor(a, dtype=dtype).to(device)
        return cls(to(split['edge_vals'], torch.float32), to(split['demo'], torch.float32),
                   to(split['y'], torch.float32), to(split['eids'].astype('int64'), torch.long))


class MaskedLoader:
    """Minibatches of masked graphs, usable wherever common.train.fit expects a loader.

    masks: fixed (n, E) bool masks (any device), or None to draw a fresh random mask per subject per batch
    (random_masks: mask augmentation). `generator` shuffles; `mask_generator` draws the random masks.
    random_rows (2026-12-10, refinement): optional (n,) bool with fixed masks: those rows get a fresh random mask every
    batch, the others keep their fixed mask (half agent masks, half mask augmentation).
    graph_format / self_loop_weight: see masked_batch ('edge_attr' for GATv2, 'gcn_norm' for the GCN).
    action (2026-12-12): the kind of random mask, 'edges' (random_masks) or 'nodes' (random_node_masks).
    """

    def __init__(self, data, edge_list, num_nodes, batch_size, shuffle=False, generator=None, masks=None,
                 n_steps=20, mask_generator=None, random_rows=None, graph_format='edge_attr', self_loop_weight=1.0,
                 action='edges'):
        self.dataset = data
        self.edge_list = edge_list
        self.num_nodes = num_nodes
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator
        self.masks = None if masks is None else masks.to(data.y.device)
        self.n_steps = n_steps
        self.mask_generator = mask_generator
        self.num_edges = edge_list.shape[0]
        if random_rows is not None and masks is None:
            raise ValueError("random_rows needs fixed masks for the other rows")
        self.random_rows = None if random_rows is None else random_rows.to(data.y.device)
        self.graph_format = graph_format
        self.self_loop_weight = self_loop_weight
        self.action = action

    def _random(self, n):
        return random_action_masks(n, self.action, self.edge_list, self.num_nodes, self.n_steps, self.mask_generator)

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        order = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        device = self.dataset.y.device
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size].to(device)
            if self.masks is None:
                mask = self._random(len(idx)).to(device)
            else:
                mask = self.masks[idx]
                if self.random_rows is not None:
                    redraw = self.random_rows[idx]
                    if redraw.any():
                        mask = mask.clone()
                        mask[redraw] = self._random(int(redraw.sum())).to(device)
            d = self.dataset
            yield masked_batch(d.edge_vals[idx], mask, self.edge_list, self.num_nodes, d.demo[idx], d.y[idx],
                               d.eid[idx], self.graph_format, self.self_loop_weight)
