import numpy as np
import torch
from torch_geometric.data import Data


def signed_gcn_norm(src, dst, w, num_nodes, self_loop_weight=1.0):
    """Symmetric GCN normalization that keeps edge signs.

    Degrees use |w| so they stay positive: deg_i = s + sum_j |w_ij|, and
    w_hat_ij = w_ij / sqrt(deg_i * deg_j). Input edges are undirected (one entry per pair);
    the output contains both directions plus self-loops (if self_loop_weight > 0).
    """
    abs_w = np.abs(w)
    deg = np.full(num_nodes, self_loop_weight, dtype=np.float64)
    deg += np.bincount(src, weights=abs_w, minlength=num_nodes)
    deg += np.bincount(dst, weights=abs_w, minlength=num_nodes)
    with np.errstate(divide='ignore'):
        deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)

    src_all = [src, dst]
    dst_all = [dst, src]
    w_all = [w, w]
    if self_loop_weight > 0:
        nodes = np.arange(num_nodes)
        src_all.append(nodes)
        dst_all.append(nodes)
        w_all.append(np.full(num_nodes, self_loop_weight))
    src_all = np.concatenate(src_all)
    dst_all = np.concatenate(dst_all)
    w_all = np.concatenate(w_all)

    edge_weight = deg_inv_sqrt[src_all] * w_all * deg_inv_sqrt[dst_all]
    edge_index = np.stack([src_all, dst_all])
    return edge_index, edge_weight


GRAPH_FORMATS = ('gcn_norm', 'edge_attr')


def check_edge_vals(edge_vals, graph_format):
    """(N, E) values, or (N, E, F) edge features for the edge_attr format only (a GCN weight is one number)."""
    if np.ndim(edge_vals) == 3 and graph_format != 'edge_attr':
        raise ValueError("Several edge features (graph.edge_features) need the edge_attr graph format (GATv2); "
                         "the GCN takes one weight per edge")


def build_graphs(edge_vals, top_idx, demo, y, eids, edge_list, num_nodes, self_loop_weight=1.0,
                 graph_format='gcn_norm', node_feats=None):
    """Build one PyG Data object per subject from its kept edges.

    edge_vals: (N, E) signed values carried by edges, or (N, E, F) edge features (graph.edge_features; edge_attr
    format only); top_idx: (N, k) kept edge indices;
    demo: (N, D); y: (N,) scaled target; edge_list: (E, 2) node index pairs.

    graph_format 'gcn_norm' (GCNNet): `edge_weight` from signed_gcn_norm, both directions plus self-loops.
    graph_format 'edge_attr' (GATv2Net): `edge_attr` (2k, 1) holding the raw edge values, both directions,
    no self-loops (GATv2Conv adds its own); self_loop_weight is ignored.
    node_feats: optional (N, num_nodes, S) per-node inputs (e.g. FC180 seed means / SDs), stored as `node_feats`.
    """
    if graph_format not in GRAPH_FORMATS:
        raise ValueError(f"Unknown graph_format '{graph_format}' (expected one of {GRAPH_FORMATS})")
    check_edge_vals(edge_vals, graph_format)
    x_node = torch.arange(num_nodes, dtype=torch.long)
    demo_t = torch.from_numpy(demo).float().unsqueeze(1)   # (N, 1, D)
    y_t = torch.from_numpy(y).float().unsqueeze(1)          # (N, 1)
    src_global, dst_global = edge_list[:, 0], edge_list[:, 1]
    node_t = None if node_feats is None else torch.from_numpy(np.ascontiguousarray(node_feats)).float()

    data_list = []
    for i in range(len(eids)):
        idx = top_idx[i]
        src, dst, w = src_global[idx], dst_global[idx], edge_vals[i, idx].astype(np.float64)
        if graph_format == 'gcn_norm':
            edge_index, edge_weight = signed_gcn_norm(src, dst, w, num_nodes, self_loop_weight)
            fields = {'edge_weight': torch.from_numpy(edge_weight).float()}
        else:
            edge_index = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
            n_feat = 1 if w.ndim == 1 else w.shape[1]
            attr = np.concatenate([w, w]).reshape(-1, n_feat)    # (2k, F); k may be 0
            fields = {'edge_attr': torch.from_numpy(attr).float()}
        if node_t is not None:
            fields['node_feats'] = node_t[i]
        data_list.append(Data(
            x=x_node,
            edge_index=torch.from_numpy(edge_index).long().view(2, -1),
            **fields,
            demographics=demo_t[i],
            y=y_t[i],
            eid=torch.tensor([int(eids[i])], dtype=torch.long),
            num_nodes=num_nodes,
        ))
    return data_list


def dense_gcn_adj(edge_vals, edge_list, num_nodes, self_loop_weight=1.0, mask=None):
    """Batched torch version of signed_gcn_norm, returning dense (B, N, N) normalized adjacencies.

    edge_vals: (B, E) signed values; edge_list: (E, 2) long tensor of node pairs (one per undirected
    edge); mask: optional (B, E) keep mask (bool or 0/1). Dropped edges are zeroed, which is
    equivalent to removing them. Runs on whatever device edge_vals lives on.
    """
    w = edge_vals if mask is None else edge_vals * mask.to(edge_vals.dtype)
    B = w.shape[0]
    src, dst = edge_list[:, 0], edge_list[:, 1]
    adj = w.new_zeros(B, num_nodes, num_nodes)
    adj[:, src, dst] = w
    adj[:, dst, src] = w
    deg = self_loop_weight + adj.abs().sum(dim=-1)                     # (B, N)
    deg_inv_sqrt = torch.where(deg > 0, deg.clamp_min(1e-12).rsqrt(), torch.zeros_like(deg))
    if self_loop_weight > 0:
        adj = adj + self_loop_weight * torch.eye(num_nodes, device=w.device, dtype=w.dtype)
    return deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(-2)
