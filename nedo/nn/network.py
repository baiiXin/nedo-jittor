from dataclasses import dataclass
import math

import jittor as jt
from jittor import nn
import numpy as np

from ..backend import is_acl, use_native, use_optimized
from ..backends.musa import CSRNeighborMean
from ..ops import as_var, segment_reduce_1d, to_numpy
from ..state import History

MIN_LOG_SCALE = -20.0
_FLOAT32_TINY = float(np.finfo(np.float32).tiny)


def _tiny_for(var: jt.Var) -> float:
    return float(np.finfo(np.float64).tiny) if str(var.dtype) == "float64" else _FLOAT32_TINY


def soft_clip(value: jt.Var) -> jt.Var:
    return 10.0 * jt.tanh(value / 10.0)


def free_rms(value: jt.Var, pinned: jt.Var) -> jt.Var:
    peak = value.abs().max(dims=(1, 2), keepdims=True)
    scaled = value / jt.where(peak > 0, peak, jt.ones_like(peak))
    count = jt.maximum((1.0 - pinned.float32()).sum() * value.shape[-1], 1.0)
    mean_square = (scaled * scaled).sum(dims=(1, 2), keepdims=True) / count
    tiny = _tiny_for(value)
    return jt.maximum(peak * jt.sqrt(jt.maximum(mean_square, tiny)), tiny)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    zeros = jt.zeros_like(raw_gradient)
    stacked = jt.concat((
        raw_gradient / gradient_rms,
        jt.where(mask, zeros, history.last_gradient) / gradient_rms,
        jt.where(mask, zeros, history.last_update) / update_scale,
    ), dim=-1)
    return soft_clip(stacked)


def node_features(
    *, gradient: jt.Var, history: History, pinned: jt.Var,
) -> tuple[jt.Var, jt.Var]:
    mask = pinned.reshape(1, -1, 1)
    raw_gradient = jt.where(mask, jt.zeros_like(gradient), gradient.detach())
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = _tiny_for(history.last_update)
    update_scale = jt.maximum(jt.exp(history.log_scale), tiny)
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


def packed_node_features(*, gradient, history, pinned, lengths, node_ids):
    mask = pinned.reshape(-1, 1)
    raw_gradient = jt.where(mask, jt.zeros_like(gradient), gradient.detach())
    tiny = _tiny_for(raw_gradient)
    num_segments = int(lengths.shape[0])
    peak = segment_reduce_1d(raw_gradient.abs().max(dim=-1), "maximum", node_ids, num_segments, lengths)
    peak_safe = jt.where(peak > 0, peak, jt.ones_like(peak))
    scaled = raw_gradient / peak_safe[node_ids].unsqueeze(-1)
    free_count = segment_reduce_1d((1.0 - pinned.cast(raw_gradient.dtype)), "add", node_ids, num_segments, lengths)
    count = jt.maximum(free_count * 3.0, 1.0)
    mean_square = segment_reduce_1d((scaled * scaled).sum(dim=-1), "add", node_ids, num_segments, lengths) / count
    gradient_rms = jt.maximum(peak * jt.sqrt(jt.maximum(mean_square, tiny)), tiny)[node_ids].unsqueeze(-1)
    update_scale = jt.maximum(jt.exp(history.log_scale), tiny).squeeze(1)[node_ids]
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


def _build_gather_table_np(
    sources: np.ndarray, destinations: np.ndarray, num_vertices: int, max_deg_cap: int = 96,
) -> np.ndarray | None:
    if num_vertices == 0 or len(destinations) == 0:
        return None
    counts = np.bincount(destinations, minlength=num_vertices)
    max_deg = int(counts.max()) if counts.size else 0
    if max_deg == 0 or max_deg > max_deg_cap:
        return None
    order = np.argsort(destinations, kind="stable")
    dst_sorted = destinations[order]
    src_sorted = sources[order]
    starts = np.zeros(num_vertices, dtype=np.int64)
    if num_vertices > 1:
        np.cumsum(counts[:-1], out=starts[1:])
    pos_in_row = np.arange(len(destinations), dtype=np.int64) - starts[dst_sorted]
    table = np.full((num_vertices, max_deg), num_vertices, dtype=np.int32)
    table[dst_sorted, pos_in_row] = src_sorted.astype(np.int32)
    return table


class _GatherNeighborMean(jt.Function):
    def execute(
        self, flat: jt.Var, gather_table: jt.Var, inv_degree: jt.Var, transpose_table: jt.Var,
    ) -> jt.Var:
        self.transpose_table = transpose_table
        self.inv_degree = inv_degree
        zero = jt.zeros((1, int(flat.shape[1])), dtype=flat.dtype)
        padded = jt.concat((flat, zero), dim=0)
        return padded[gather_table].sum(dim=1) * inv_degree

    def grad(self, grad_output: jt.Var):
        scaled = grad_output * self.inv_degree
        zero = jt.zeros((1, int(scaled.shape[1])), dtype=scaled.dtype)
        padded = jt.concat((scaled, zero), dim=0)
        return padded[self.transpose_table].sum(dim=1), None, None, None


@dataclass(frozen=True)
class MeshGraph:
    neighbors: jt.Var
    row_ptr: jt.Var | None
    dst_ids: jt.Var | None = None
    inv_degree: jt.Var | None = None
    num_vertices: int | None = None
    symmetric: bool = False
    gather_table: jt.Var | None = None
    transpose_table: jt.Var | None = None
    csr_starts: jt.Var | None = None
    csr_counts: jt.Var | None = None
    t_starts: jt.Var | None = None
    t_counts: jt.Var | None = None
    t_dst: jt.Var | None = None

    @classmethod
    def build(cls, edges: jt.Var, vertices: int, *, symmetric: bool = False) -> "MeshGraph":
        edges_np = to_numpy(edges).astype(np.int64)
        sources, destinations = edges_np[0], edges_np[1]
        order = np.argsort(destinations, kind="stable")
        neighbors_np = sources[order].astype(np.int32)
        dst_sorted = destinations[order].astype(np.int32)
        counts = np.bincount(destinations, minlength=vertices).astype(np.int64)
        row_ptr_np = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        inv_deg_np = (1.0 / np.maximum(counts, 1)).astype(np.float32)[:, None]
        csr_starts = as_var(row_ptr_np[:-1].astype(np.int32), jt.int32)
        csr_counts = as_var(counts.astype(np.int32), jt.int32)
        if symmetric:
            t_starts, t_counts, t_dst = csr_starts, csr_counts, None
        else:
            t_ord = np.argsort(sources, kind="stable")
            t_cnt_np = np.bincount(sources, minlength=vertices).astype(np.int64)
            t_ptr_np = np.concatenate(([0], np.cumsum(t_cnt_np))).astype(np.int64)
            t_starts = as_var(t_ptr_np[:-1].astype(np.int32), jt.int32)
            t_counts = as_var(t_cnt_np.astype(np.int32), jt.int32)
            t_dst = as_var(destinations[t_ord].astype(np.int32), jt.int32)
        g_table = None
        t_table = None
        if use_optimized() or is_acl():
            g_table_np = _build_gather_table_np(sources, destinations, int(vertices))
            if g_table_np is not None:
                g_table = as_var(g_table_np, jt.int32)
                if symmetric:
                    t_table = g_table
                else:
                    t_table_np = _build_gather_table_np(destinations, sources, int(vertices))
                    t_table = as_var(t_table_np, jt.int32) if t_table_np is not None else None
        neighbors_var = as_var(neighbors_np, jt.int32)
        return cls(
            neighbors=neighbors_var,
            row_ptr=as_var(row_ptr_np, jt.int64),
            dst_ids=as_var(dst_sorted, jt.int32),
            inv_degree=as_var(inv_deg_np, jt.float32),
            num_vertices=int(vertices),
            symmetric=symmetric,
            gather_table=g_table,
            transpose_table=t_table,
            csr_starts=csr_starts,
            csr_counts=csr_counts,
            t_starts=t_starts,
            t_counts=t_counts,
            t_dst=neighbors_var if symmetric else t_dst,
        )

    @property
    def vertices(self) -> int:
        if self.num_vertices is not None:
            return self.num_vertices
        return int(self.row_ptr.shape[0]) - 1

    def _ensure_scatter(self):
        if self.dst_ids is not None and self.inv_degree is not None:
            return self.dst_ids, self.inv_degree
        row_ptr_np = to_numpy(self.row_ptr).astype(np.int64)
        counts = np.diff(row_ptr_np)
        dst_np = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        inv_deg_np = (1.0 / np.maximum(counts, 1)).astype(np.float32)[:, None]
        return as_var(dst_np, jt.int32), as_var(inv_deg_np, jt.float32)

    def neighbor_mean(self, values: jt.Var) -> jt.Var:
        dst_ids, inv_degree = self._ensure_scatter()
        flat = values.reshape(values.shape[0], -1).float32()
        v_count = self.vertices
        if int(self.neighbors.numel()) == 0:
            return jt.zeros_like(values)
        if use_native() and self.csr_starts is not None and self.t_dst is not None:
            mean = CSRNeighborMean.apply(
                flat,
                self.csr_starts,
                self.csr_counts,
                self.neighbors,
                inv_degree.reshape(-1),
                self.t_starts,
                self.t_counts,
                self.t_dst,
            )
            return mean.cast(values.dtype).reshape(values.shape)
        if (use_optimized() or is_acl()) and self.gather_table is not None and self.transpose_table is not None:
            mean = _GatherNeighborMean.apply(flat, self.gather_table, inv_degree, self.transpose_table)
            return mean.cast(values.dtype).reshape(values.shape)
        gathered = flat[self.neighbors]
        summed = gathered.reindex_reduce(
            "add", [v_count, int(flat.shape[1])], ["@e0(i0)", "i1"], extras=[dst_ids],
        )
        mean = summed * inv_degree
        return mean.cast(values.dtype).reshape(values.shape)


class NormalizeBackward(jt.Function):
    def execute(self, value: jt.Var) -> jt.Var:
        return value

    def grad(self, gradient: jt.Var) -> jt.Var:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().max(dims=dims, keepdims=True)
        scaled = gradient / jt.where(peak > 0, peak, jt.ones_like(peak))
        norm = jt.sqrt((scaled * scaled).sum(dims=dims, keepdims=True))
        return scaled / jt.where(norm > 0, norm, jt.ones_like(norm))


class NormalizePackedBackward(jt.Function):
    def execute(self, value: jt.Var, lengths: jt.Var, node_ids: jt.Var) -> jt.Var:
        self.num_segments = int(lengths.shape[0])
        self.lengths = lengths
        self.node_ids = node_ids
        return value

    def grad(self, gradient: jt.Var):
        node_ids = self.node_ids
        n_seg = self.num_segments
        peak = segment_reduce_1d(gradient.abs().max(dim=-1), "maximum", node_ids, n_seg, self.lengths)
        peak_safe = jt.where(peak > 0, peak, jt.ones_like(peak))
        scaled = gradient / peak_safe[node_ids].unsqueeze(-1)
        norm = jt.sqrt(segment_reduce_1d((scaled * scaled).sum(dim=-1), "add", node_ids, n_seg, self.lengths))
        norm_safe = jt.where(norm > 0, norm, jt.ones_like(norm))
        return scaled / norm_safe[node_ids].unsqueeze(-1), None, None


class MeanGraphBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def execute(self, x: jt.Var, graph: MeshGraph) -> jt.Var:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.input_encoder = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([MeanGraphBlock(width) for _ in range(depth)])
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.constant_(self.direction_head[-1].weight, 0.0)
        nn.init.constant_(self.direction_head[-1].bias, 0.0)
        nn.init.constant_(self.scale_head[-1].weight, 0.0)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    @property
    def training(self) -> bool:
        return self.is_training()

    def execute(
        self, *, gradient: jt.Var, history: History,
        pinned: jt.Var, graph: MeshGraph,
    ) -> tuple[jt.Var, History]:
        batch, vertices, _ = gradient.shape
        features, raw_gradient = node_features(gradient=gradient, history=history, pinned=pinned)
        hidden, direction = self.encode(features.reshape(batch * vertices, features.shape[-1]), graph)
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        controller = self.scale_controller(hidden.mean(dim=1, keepdims=True))
        log_scale = jt.maximum(
            history.log_scale + NormalizeBackward.apply(controller).cast(history.log_scale.dtype),
            MIN_LOG_SCALE,
        )
        update = jt.exp(log_scale) * direction
        return update, History(raw_gradient, update, log_scale)

    def forward_packed(self, features, graph, previous_log_scale, lengths, node_ids):
        hidden, direction = self.encode(features, graph)
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
        num_segments = int(lengths.shape[0])
        if is_acl():
            idx_h = node_ids.int32().unsqueeze(1).broadcast((int(hidden.shape[0]), int(hidden.shape[1])))
            pooled = jt.scatter(
                jt.zeros((num_segments, int(hidden.shape[1])), dtype=hidden.dtype),
                0, idx_h, hidden, reduce="add",
            )
        else:
            pooled = hidden.reindex_reduce(
                "add", [num_segments, int(hidden.shape[1])], ["@e0(i0)", "i1"], extras=[node_ids],
            )
        pooled = pooled / jt.maximum(lengths.float32(), 1.0).unsqueeze(-1)
        controller = NormalizeBackward.apply(self.scale_controller(pooled.unsqueeze(1)))
        log_scale = jt.maximum(
            previous_log_scale + controller.cast(previous_log_scale.dtype),
            MIN_LOG_SCALE,
        )
        return jt.exp(log_scale).squeeze(1)[node_ids] * direction, log_scale

    def encode(self, features: jt.Var, graph: MeshGraph) -> tuple[jt.Var, jt.Var]:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.cast(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        normalized = self.output_norm(hidden)
        return normalized, jt.tanh(self.direction_head(normalized))

    def initial_history(self, positions):
        return History.zeros(positions, self.initial_scale)

    def scale_controller(self, features):
        return 2.0 * jt.tanh(self.scale_head(features) / 2.0) - 1.0


def forward_packed(network: LearnedOptimizer, features, graph, previous_log_scale, lengths, node_ids):
    return network.forward_packed(features, graph, previous_log_scale, lengths, node_ids)
