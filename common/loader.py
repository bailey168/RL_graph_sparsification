"""Device-resident minibatching for fixed-size graphs, as a drop-in replacement for the PyG DataLoader.

Every graph in a split shares the node set 0..N-1 and has the same number of edges m (top-K keeps a fixed k
per subject), so a split can be stored as stacked tensors on the GPU and a minibatch assembled with a few
indexing ops instead of PyG's per-batch Python collation (Batch.from_data_list) plus a host->device copy.

Batches are bit-identical to what torch_geometric.loader.DataLoader yields for the same graphs: the shuffle
order comes from a torch DataLoader over range(n) with the same generator (same RandomSampler, same generator
draws per epoch), and the fields are built the way Batch.from_data_list concatenates them.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader as IndexLoader

from common.graphs import GRAPH_FORMATS, check_edge_vals

EDGE_FEATURES = ('edge_attr', 'edge_weight')


class TensorBatch:
    """The fields of a PyG Batch that the models and common/train.py use."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def to(self, device):   # already on the device
        return self


class GraphTensors:
    """One split's graphs (a list of Data from graphs.build_graphs) stacked into tensors on `device`."""

    def __init__(self, graphs, device):
        if not graphs:
            raise ValueError("GraphTensors needs at least one graph")
        first = graphs[0]
        self.num_nodes = int(first.num_nodes)
        if self.num_nodes >= 2 ** 15:
            raise ValueError(f"num_nodes={self.num_nodes} does not fit the int16 edge index")
        num_edges = {g.edge_index.shape[1] for g in graphs}
        if len(num_edges) != 1 or any(int(g.num_nodes) != self.num_nodes for g in graphs):
            raise ValueError("GraphTensors needs graphs with equal node and edge counts; use training.loader=pyg")
        self.edge_feature = next((k for k in EDGE_FEATURES if k in first), None)
        self.device = torch.device(device)

        to = lambda t: t.to(self.device)
        self.edge_index = to(torch.stack([g.edge_index for g in graphs]).to(torch.int16))          # (n, 2, m)
        if self.edge_feature is not None:
            self.edge_values = to(torch.stack([g[self.edge_feature] for g in graphs]))             # (n, m[, F])
        self.demographics = to(torch.cat([g.demographics for g in graphs]))                         # (n, D)
        self.y = to(torch.cat([g.y for g in graphs]))                                               # (n,)
        self.eid = to(torch.cat([g.eid for g in graphs]))                                           # (n,)
        self.node_feats = to(torch.stack([g.node_feats for g in graphs])) if 'node_feats' in first else None
        self.node_ids = to(torch.arange(self.num_nodes, dtype=torch.long))

    @classmethod
    def from_arrays(cls, edge_vals, top_idx, demo, y, eids, edge_list, num_nodes, self_loop_weight=1.0,
                    graph_format='gcn_norm', device='cpu', node_feats=None, chunk_size=1024):
        """The same tensors as GraphTensors(graphs.build_graphs(<same arguments>), device), built in chunks of
        subjects without one PyG Data object per subject (which needs ~20 GB of RAM for FC180 at keep 1.0).

        Arguments as in build_graphs (edge_vals (N, E), or (N, E, F) edge features for edge_attr); top_idx must have
        the same number of kept edges for every subject. The gcn_norm weights repeat signed_gcn_norm's float64
        operations in the same order, so values are bit-identical.
        """
        if graph_format not in GRAPH_FORMATS:
            raise ValueError(f"Unknown graph_format '{graph_format}' (expected one of {GRAPH_FORMATS})")
        check_edge_vals(edge_vals, graph_format)
        feat_shape = tuple(np.shape(edge_vals)[2:])   # () or (F,)
        top_idx = np.asarray(top_idx)
        n, k = top_idx.shape
        if n == 0:
            raise ValueError("GraphTensors needs at least one graph")
        if num_nodes >= 2 ** 15:
            raise ValueError(f"num_nodes={num_nodes} does not fit the int16 edge index")
        self = cls.__new__(cls)
        self.num_nodes = num_nodes
        self.device = torch.device(device)
        self.edge_feature = 'edge_weight' if graph_format == 'gcn_norm' else 'edge_attr'

        loops = graph_format == 'gcn_norm' and self_loop_weight > 0
        m = 2 * k + (num_nodes if loops else 0)
        edge_index = np.empty((n, 2, m), dtype=np.int16)
        values = np.empty((n, m) + feat_shape, dtype=np.float32)
        src_global, dst_global = edge_list[:, 0], edge_list[:, 1]
        nodes = np.arange(num_nodes)
        for start in range(0, n, chunk_size):
            sl = slice(start, min(start + chunk_size, n))
            idx = top_idx[sl]
            b = idx.shape[0]
            src, dst = src_global[idx], dst_global[idx]                                   # (b, k)
            take = idx if not feat_shape else idx[:, :, None]
            w = np.take_along_axis(edge_vals[sl], take, axis=1).astype(np.float64)   # (b, k[, F])
            if graph_format == 'gcn_norm':                      # = signed_gcn_norm, per subject
                abs_w = np.abs(w)
                offsets = (np.arange(b) * num_nodes)[:, None]
                deg = np.full((b, num_nodes), self_loop_weight, dtype=np.float64)
                deg += np.bincount((src + offsets).ravel(), weights=abs_w.ravel(),
                                   minlength=b * num_nodes).reshape(b, num_nodes)
                deg += np.bincount((dst + offsets).ravel(), weights=abs_w.ravel(),
                                   minlength=b * num_nodes).reshape(b, num_nodes)
                with np.errstate(divide='ignore'):
                    deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
                src_all, dst_all, w_all = [src, dst], [dst, src], [w, w]
                if loops:
                    src_all.append(np.broadcast_to(nodes, (b, num_nodes)))
                    dst_all.append(np.broadcast_to(nodes, (b, num_nodes)))
                    w_all.append(np.full((b, num_nodes), self_loop_weight))
                src_all = np.concatenate(src_all, axis=1)
                dst_all = np.concatenate(dst_all, axis=1)
                w_all = np.concatenate(w_all, axis=1)
                vals = (np.take_along_axis(deg_inv_sqrt, src_all, axis=1) * w_all
                        * np.take_along_axis(deg_inv_sqrt, dst_all, axis=1))
            else:                                               # edge_attr: both directions, no self-loops
                src_all = np.concatenate([src, dst], axis=1)
                dst_all = np.concatenate([dst, src], axis=1)
                vals = np.concatenate([w, w], axis=1)
            edge_index[sl, 0] = src_all
            edge_index[sl, 1] = dst_all
            values[sl] = vals

        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.device)
        self.edge_index = to(edge_index)                                                            # (n, 2, m)
        self.edge_values = to(values if graph_format == 'gcn_norm' or feat_shape else values[:, :, None])  # (n, m[, F])
        self.demographics = to(np.asarray(demo)).float()                                            # (n, D)
        self.y = to(np.asarray(y)).float()                                                          # (n,)
        self.eid = to(np.asarray(eids).astype(np.int64))                                            # (n,)
        self.node_feats = None if node_feats is None else to(np.asarray(node_feats)).float()       # (n, N, S)
        self.node_ids = torch.arange(num_nodes, dtype=torch.long, device=self.device)
        return self

    def __len__(self):
        return self.y.shape[0]

    def batch(self, idx):
        """TensorBatch for graph indices idx (1-D long tensor), matching Batch.from_data_list."""
        idx = idx.to(self.device)
        B, N = idx.numel(), self.num_nodes
        graph_ids = torch.arange(B, device=self.device)
        offsets = (graph_ids * N).view(B, 1, 1)
        edge_index = (self.edge_index[idx].long() + offsets).permute(1, 0, 2).reshape(2, -1)
        fields = dict(
            x=self.node_ids.repeat(B),
            edge_index=edge_index,
            batch=graph_ids.repeat_interleave(N),
            demographics=self.demographics[idx],
            y=self.y[idx],
            eid=self.eid[idx],
            num_graphs=B,
        )
        if self.edge_feature is not None:
            values = self.edge_values[idx]
            fields[self.edge_feature] = values.reshape(-1, *values.shape[2:])
        if self.node_feats is not None:
            fields['node_feats'] = self.node_feats[idx].reshape(B * N, -1)
        return TensorBatch(**fields)


class TensorLoader:
    """Iterates TensorBatches over a GraphTensors; same batch order as the PyG DataLoader with these args."""

    def __init__(self, tensors, batch_size, shuffle=False, generator=None):
        self.dataset = tensors
        self.index_loader = IndexLoader(range(len(tensors)), batch_size=batch_size, shuffle=shuffle,
                                        generator=generator)

    def __len__(self):
        return len(self.index_loader)

    def __iter__(self):
        for idx in self.index_loader:
            yield self.dataset.batch(idx)
