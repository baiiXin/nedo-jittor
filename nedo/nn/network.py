from dataclasses import dataclass
import math

import jittor as jt
from jittor import nn
import numpy as np

from ..cuda_ops import cub_lib, cuda_ptr, current_stream_ptr, empty_gpu, from_numpy_gpu, to_numpy_gpu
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
    count = jt.maximum((jt.logical_not(pinned)).float32().sum() * value.shape[-1], 1.0)
    mean_square = (scaled * scaled).sum(dims=(1, 2), keepdims=True) / count
    tiny = _tiny_for(value)
    return jt.maximum(peak * jt.sqrt(jt.maximum(mean_square, tiny)), tiny)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    zeros = jt.zeros_like(raw_gradient)
    return jt.concat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(jt.where(mask, zeros, history.last_gradient) / gradient_rms),
        soft_clip(jt.where(mask, zeros, history.last_update) / update_scale),
    ), dim=-1)


def node_features(
    *, gradient: jt.Var, history: History, pinned: jt.Var,
) -> tuple[jt.Var, jt.Var]:
    mask = pinned.reshape(1, -1, 1)
    raw_gradient = jt.where(mask, jt.zeros_like(gradient), gradient.detach())
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = _tiny_for(history.last_update)
    update_scale = jt.maximum(jt.exp(history.log_scale), tiny)
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


def _segment_reduce(values: jt.Var, op: str, node_ids: jt.Var, num_segments: int) -> jt.Var:
    return values.reindex_reduce(op, [num_segments], ["@e0(i0)"], extras=[node_ids])


def packed_node_features(*, gradient, history, pinned, lengths, node_ids):
    mask = pinned.reshape(-1, 1)
    raw_gradient = jt.where(mask, jt.zeros_like(gradient), gradient.detach())
    tiny = _tiny_for(raw_gradient)
    num_segments = int(lengths.shape[0])
    peak = _segment_reduce(raw_gradient.abs().max(dim=-1), "maximum", node_ids, num_segments)
    peak_safe = jt.where(peak > 0, peak, jt.ones_like(peak))
    scaled = raw_gradient / peak_safe[node_ids].unsqueeze(-1)
    free_count = _segment_reduce(jt.logical_not(pinned).cast(raw_gradient.dtype), "add", node_ids, num_segments)
    count = jt.maximum(free_count * 3.0, 1.0)
    mean_square = _segment_reduce((scaled * scaled).sum(dim=-1), "add", node_ids, num_segments) / count
    gradient_rms = jt.maximum(peak * jt.sqrt(jt.maximum(mean_square, tiny)), tiny)[node_ids].unsqueeze(-1)
    update_scale = jt.maximum(jt.exp(history.log_scale), tiny).squeeze(1)[node_ids]
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


class _CSRNeighborMean(jt.Function):
    def execute(self, values: jt.Var, neighbors: jt.Var, row_ptr: jt.Var,
                inv_degree: jt.Var, symmetric: bool) -> jt.Var:
        self.neighbors = neighbors
        self.row_ptr = row_ptr
        self.inv_degree = inv_degree
        self.symmetric = symmetric
        self.orig_dtype = values.dtype
        self.orig_shape = values.shape
        flat = values.reshape(values.shape[0], -1).float32()
        flat.sync(False)
        n_verts = int(row_ptr.shape[0]) - 1
        cols = int(flat.shape[1])
        out = empty_gpu((n_verts, cols), jt.float32)
        cub_lib().cu_csr_neighbor_mean_fwd(
            cuda_ptr(flat), cuda_ptr(neighbors), cuda_ptr(row_ptr),
            n_verts, cols, cuda_ptr(out), current_stream_ptr(),
        )
        return out.cast(self.orig_dtype).reshape(self.orig_shape)

    def grad(self, grad_out: jt.Var):
        flat = grad_out.reshape(grad_out.shape[0], -1).float32()
        flat.sync(False)
        n_verts = int(self.row_ptr.shape[0]) - 1
        cols = int(flat.shape[1])
        grad_in = empty_gpu((n_verts, cols), jt.float32)
        cub_lib().cu_csr_neighbor_mean_bwd(
            cuda_ptr(flat), cuda_ptr(self.neighbors), cuda_ptr(self.row_ptr),
            cuda_ptr(self.inv_degree), n_verts, cols,
            1 if self.symmetric else 0, cuda_ptr(grad_in), current_stream_ptr(),
        )
        return grad_in.cast(self.orig_dtype).reshape(self.orig_shape), None, None, None, None


@dataclass(frozen=True)
class MeshGraph:
    neighbors: jt.Var
    row_ptr: jt.Var | None
    dst_ids: jt.Var | None = None
    inv_degree: jt.Var | None = None
    num_vertices: int | None = None
    symmetric: bool = False

    @classmethod
    def build(cls, edges: jt.Var, vertices: int, *, symmetric: bool = False) -> "MeshGraph":
        edges_np = to_numpy_gpu(edges).astype(np.int64)
        sources, destinations = edges_np[0], edges_np[1]
        order = np.argsort(destinations, kind="stable")
        neighbors_np = sources[order].astype(np.int64)
        dst_sorted = destinations[order].astype(np.int32)
        counts = np.bincount(destinations, minlength=vertices).astype(np.int64)
        row_ptr_np = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        inv_deg_np = (1.0 / np.maximum(counts, 1)).astype(np.float32)[:, None]
        return cls(
            neighbors=from_numpy_gpu(neighbors_np, jt.int64),
            row_ptr=from_numpy_gpu(row_ptr_np, jt.int64),
            dst_ids=from_numpy_gpu(dst_sorted, jt.int32),
            inv_degree=from_numpy_gpu(inv_deg_np, jt.float32),
            num_vertices=int(vertices),
            symmetric=symmetric,
        )

    @property
    def vertices(self) -> int:
        if self.num_vertices is not None:
            return self.num_vertices
        return int(self.row_ptr.shape[0]) - 1

    def _ensure_scatter(self):
        if self.dst_ids is not None and self.inv_degree is not None:
            return self.dst_ids, self.inv_degree
        row_ptr_np = to_numpy_gpu(self.row_ptr).astype(np.int64)
        counts = np.diff(row_ptr_np)
        dst_np = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        inv_deg_np = (1.0 / np.maximum(counts, 1)).astype(np.float32)[:, None]
        return from_numpy_gpu(dst_np, jt.int32), from_numpy_gpu(inv_deg_np, jt.float32)

    def neighbor_mean(self, values: jt.Var) -> jt.Var:
        if self.row_ptr is not None:
            _, inv_degree = self._ensure_scatter()
            return _CSRNeighborMean.apply(values, self.neighbors, self.row_ptr, inv_degree, self.symmetric)
        dst_ids, inv_degree = self._ensure_scatter()
        flat = values.reshape(values.shape[0], -1).float32()
        gathered = flat[self.neighbors]
        v_count = self.vertices
        summed = gathered.reindex_reduce("add", [v_count, flat.shape[1]], ["@e0(i0)", "i1"], extras=[dst_ids])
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
        self.node_ids = node_ids
        return value

    def grad(self, gradient: jt.Var):
        node_ids = self.node_ids
        n_seg = self.num_segments
        peak = _segment_reduce(gradient.abs().max(dim=-1), "maximum", node_ids, n_seg)
        peak_safe = jt.where(peak > 0, peak, jt.ones_like(peak))
        scaled = gradient / peak_safe[node_ids].unsqueeze(-1)
        norm = jt.sqrt(_segment_reduce((scaled * scaled).sum(dim=-1), "add", node_ids, n_seg))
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
        pooled = hidden.reindex_reduce(
            "add", [num_segments, hidden.shape[1]], ["@e0(i0)", "i1"], extras=[node_ids],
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
