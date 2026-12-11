from dataclasses import dataclass, replace

import jittor as jt
import numpy as np
import triton
import warp as wp

from ..config import SolverConfig
from ..cuda_ops import (
    PinnedBuffer,
    arange_i32_gpu,
    clone_gpu,
    copy_d2d,
    cub_lib,
    cuda_ptr,
    current_stream_ptr,
    default_warp_stream,
    empty_gpu,
    from_numpy_gpu,
    init_cuda,
    item_gpu,
    to_numpy_gpu,
    zero_async,
    zeros_gpu,
)
from ..state import ContactPairs
from ..warp_utils import warp_device

_DEFAULT_ROW_CAPACITY = {"vt": 256, "ee": 512}
_GRID_CELLS = 64 ** 3


def _build_grid_dynamic(positions: jt.Var, primitives: jt.Var, radius: float, pair_margin: bool):
    lib = cub_lib()
    stream = current_stream_ptr()
    count = int(primitives.shape[0])
    k = int(primitives.shape[1])
    counts = zeros_gpu((_GRID_CELLS,), jt.int32, stream=stream)
    extent = zeros_gpu((1,), jt.int32, stream=stream)
    keys = empty_gpu((count,), jt.int32)
    ranks = empty_gpu((count,), jt.int32)
    order = empty_gpu((count,), jt.int32)
    cell = empty_gpu((1,), jt.float32)
    centers = empty_gpu((3, count), jt.float32)
    offsets = zeros_gpu((_GRID_CELLS + 1,), jt.int32, stream=stream)
    prim_data = empty_gpu((count * k, 4), jt.float32)
    aabb_v0 = empty_gpu((count, 4), jt.int32)

    lib.cu_grid_centers_extent(
        cuda_ptr(positions), cuda_ptr(primitives), cuda_ptr(centers), cuda_ptr(extent),
        count, k, stream,
    )
    lib.cu_grid_keys_hist_rank(
        cuda_ptr(centers), cuda_ptr(extent), cuda_ptr(keys),
        cuda_ptr(counts), cuda_ptr(ranks), cuda_ptr(cell),
        float(radius), count, 1 if pair_margin else 0, stream,
    )
    scan_tb = max(lib.cub_inclusive_sum_i32_temp_bytes(_GRID_CELLS), 1)
    temp = empty_gpu((scan_tb,), jt.uint8)
    err = lib.cub_inclusive_sum_i32(cuda_ptr(temp), scan_tb, cuda_ptr(counts), cuda_ptr(offsets) + 4, _GRID_CELLS, stream)
    if err != 0:
        raise RuntimeError(f"cub_inclusive_sum_i32 failed with CUDA error {err}")
    lib.cu_pack_primitives_aabb(
        cuda_ptr(positions), cuda_ptr(primitives),
        cuda_ptr(keys), cuda_ptr(ranks), cuda_ptr(offsets),
        cuda_ptr(order), cuda_ptr(prim_data), cuda_ptr(aabb_v0),
        count, k, 1, stream,
    )
    return keys, cell, offsets, order, prim_data, aabb_v0


def _query_bipartite_kind(positions: jt.Var, dst_prim: jt.Var, rows: int, radius: float, epsilon: float,
                          *, is_vt: bool, src_edges: jt.Var | None = None):
    lib = cub_lib()
    empty_i32 = empty_gpu((0,), jt.int32)
    n = int(dst_prim.shape[0])
    if not n or not rows:
        return empty_i32, empty_i32
    keys, cell, offsets, order, prim_data, aabb_v0 = _build_grid_dynamic(
        positions, dst_prim, radius, pair_margin=not is_vt,
    )
    max_tb = max(lib.cub_max_i32_temp_bytes(rows), 1)
    scan_tb = max(lib.cub_inclusive_sum_i32_to_i64_temp_bytes(rows), 1)
    temp = empty_gpu((max(max_tb, scan_tb),), jt.uint8)
    max_buf = empty_gpu((1,), jt.int32)
    cap = 64
    while True:
        stream = current_stream_ptr()
        targets = empty_gpu((rows, cap), jt.int32)
        counts = empty_gpu((rows,), jt.int32)
        if is_vt:
            lib.cu_query_contacts(
                cuda_ptr(positions), cuda_ptr(order), cuda_ptr(keys), cuda_ptr(offsets),
                cuda_ptr(prim_data), cuda_ptr(aabb_v0),
                0, 0, cuda_ptr(targets), cuda_ptr(counts), cuda_ptr(cell),
                float(radius), float(epsilon), n, rows, cap, 1, 0, 0, stream,
            )
        else:
            lib.cu_query_cross_edges(
                cuda_ptr(positions), cuda_ptr(src_edges), cuda_ptr(offsets),
                cuda_ptr(prim_data), cuda_ptr(aabb_v0),
                cuda_ptr(targets), cuda_ptr(counts), cuda_ptr(cell),
                float(radius), float(epsilon), n, rows, cap, stream,
            )
        lib.cub_max_i32(cuda_ptr(temp), max_tb, cuda_ptr(counts), cuda_ptr(max_buf), rows, stream)
        max_count = int(item_gpu(max_buf))
        if max_count <= cap:
            break
        cap = triton.next_power_of_2(max_count)
    stream = current_stream_ptr()
    out_offsets = zeros_gpu((rows + 1,), jt.int64, stream=stream)
    lib.cub_inclusive_sum_i32_to_i64(cuda_ptr(temp), scan_tb, cuda_ptr(counts), cuda_ptr(out_offsets) + 8, rows, stream)
    total_buf = empty_gpu((1,), jt.int64)
    copy_d2d(total_buf, out_offsets, nbytes=8, src_offset_bytes=rows * 8, stream=stream)
    total = int(item_gpu(total_buf))
    if not total:
        return empty_i32, empty_i32
    src = empty_gpu((total,), jt.int32)
    dst = empty_gpu((total,), jt.int32)
    lib.cu_pack_contacts(
        cuda_ptr(counts), cuda_ptr(targets), cuda_ptr(out_offsets),
        cuda_ptr(src), cuda_ptr(dst), rows, cap, 0, stream,
    )
    return src, dst


def query_bipartite(positions, src_count, src_edges, dst_faces, dst_edges, radius, epsilon):
    """Query cloth vertices/edges against a separate primitive set (e.g. large static colliders)."""
    vt_v, vt_f = _query_bipartite_kind(positions, dst_faces, src_count, radius, epsilon, is_vt=True)
    ee_a, ee_b = _query_bipartite_kind(
        positions, dst_edges, len(src_edges), radius, epsilon, is_vt=False, src_edges=src_edges,
    )
    return vt_v, vt_f, ee_a, ee_b


def _filter_offsets(kind: str, keys: jt.Var, primitives: jt.Var, rows: int) -> jt.Var | None:
    n_keys = int(keys.numel())
    n_prim = int(primitives.shape[0])
    if not n_keys or not n_prim:
        return None
    lib = cub_lib()
    stream = current_stream_ptr()
    flag = empty_gpu((1,), jt.int32)
    lib.cu_check_extra_filter(
        cuda_ptr(keys), cuda_ptr(primitives), n_keys, n_prim, 1 if kind == "vt" else 0, cuda_ptr(flag), stream,
    )
    if not int(item_gpu(flag)):
        return None
    offsets = empty_gpu((rows + 1,), jt.int32)
    lib.cu_filter_row_offsets(cuda_ptr(keys), n_keys, n_prim, rows, cuda_ptr(offsets), stream)
    return offsets


@dataclass
class _QuerySlot:
    kind: str
    primitives: jt.Var
    filters: jt.Var
    filter_offsets: jt.Var | None
    limit: int | None
    capacity: int
    targets: jt.Var
    counts: jt.Var
    kept: jt.Var
    offsets: jt.Var
    max_count: jt.Var
    # Persistent grid & CUB scratch buffers for zero-allocation CUDA Graph capture.
    grid_counts: jt.Var
    grid_extent: jt.Var
    grid_keys: jt.Var
    grid_ranks: jt.Var | None
    grid_keys_sorted: jt.Var | None
    grid_vals_in: jt.Var | None
    grid_order: jt.Var
    grid_cell: jt.Var
    grid_centers: jt.Var
    grid_offsets: jt.Var
    prim_data: jt.Var
    aabb_v0: jt.Var
    cub_temp: jt.Var
    grid_scan_tb: int
    sort_tb: int
    row_scan_tb: int
    row_max_tb: int

    @property
    def is_vt(self) -> bool:
        return self.kind == "vt"


def _make_slot(kind: str, primitives: jt.Var, filters: jt.Var, filter_offsets: jt.Var | None,
               limit: int | None, capacity: int, rows: int) -> _QuerySlot:
    lib = cub_lib()
    n = int(primitives.shape[0])
    k = int(primitives.shape[1])
    targets = empty_gpu((rows, capacity), jt.int32)
    counts = zeros_gpu((rows,), jt.int32)
    kept = empty_gpu((rows,), jt.int32) if limit is not None else counts
    offsets = zeros_gpu((rows + 1,), jt.int64)
    max_count = zeros_gpu((1,), jt.int32)

    grid_counts = zeros_gpu((_GRID_CELLS,), jt.int32)
    grid_extent = zeros_gpu((1,), jt.int32)
    grid_keys = empty_gpu((n,), jt.int32)
    grid_order = empty_gpu((n,), jt.int32)
    grid_cell = empty_gpu((1,), jt.float32)
    grid_centers = empty_gpu((3, n), jt.float32)
    grid_offsets = zeros_gpu((_GRID_CELLS + 1,), jt.int32)
    prim_data = empty_gpu((n * k, 4), jt.float32)
    aabb_v0 = empty_gpu((n, 4), jt.int32)

    if limit is None:
        grid_ranks = empty_gpu((n,), jt.int32)
        grid_keys_sorted = None
        grid_vals_in = None
        sort_tb = 1
    else:
        grid_ranks = None
        grid_keys_sorted = empty_gpu((n,), jt.int32)
        grid_vals_in = arange_i32_gpu(n)
        sort_tb = max(lib.cub_sort_i32_temp_bytes(n, 0, 18), 1) if n > 0 else 1

    grid_scan_tb = max(lib.cub_inclusive_sum_i32_temp_bytes(_GRID_CELLS), 1)
    row_scan_tb = max(lib.cub_inclusive_sum_i32_to_i64_temp_bytes(rows), 1) if rows > 0 else 1
    row_max_tb = max(lib.cub_max_i32_temp_bytes(rows), 1) if rows > 0 else 1
    cub_temp = empty_gpu((max(grid_scan_tb, sort_tb, row_scan_tb, row_max_tb),), jt.uint8)

    return _QuerySlot(
        kind=kind,
        primitives=primitives,
        filters=filters,
        filter_offsets=filter_offsets,
        limit=limit,
        capacity=capacity,
        targets=targets,
        counts=counts,
        kept=kept,
        offsets=offsets,
        max_count=max_count,
        grid_counts=grid_counts,
        grid_extent=grid_extent,
        grid_keys=grid_keys,
        grid_ranks=grid_ranks,
        grid_keys_sorted=grid_keys_sorted,
        grid_vals_in=grid_vals_in,
        grid_order=grid_order,
        grid_cell=grid_cell,
        grid_centers=grid_centers,
        grid_offsets=grid_offsets,
        prim_data=prim_data,
        aabb_v0=aabb_v0,
        cub_temp=cub_temp,
        grid_scan_tb=grid_scan_tb,
        sort_tb=sort_tb,
        row_scan_tb=row_scan_tb,
        row_max_tb=row_max_tb,
    )


class GridQuery:
    """Spatial-hash broadphase + narrowphase contact query for VT and undirected EE pairs."""

    def __init__(self, detector, positions: jt.Var, radius: float, epsilon: float, capacities,
                 *, capture=True, skip_body_body_nv: int = 0):
        init_cuda()
        model = detector.model
        config = detector.config
        self.positions = clone_gpu(positions)
        self.radius = radius
        self.epsilon = epsilon
        self.capacities = capacities
        self.skip_body_body_nv = int(skip_body_body_nv)

        vt_cap, ee_cap = capacities
        n_verts = len(positions)
        cache_key = (id(model), n_verts)
        static = getattr(detector, "_static_grid_cache", None)
        if static is None or static[0] != cache_key:
            faces_np = to_numpy_gpu(model.faces).astype(np.int32)
            edges_np = to_numpy_gpu(model.edges).astype(np.int32)
            faces = from_numpy_gpu(faces_np, jt.int32)
            edges = from_numpy_gpu(edges_np, jt.int32)
            vt_fo = _filter_offsets("vt", model.vertex_triangle_filter, faces, n_verts)
            ee_fo = _filter_offsets("ee", model.edge_edge_filter, edges, len(edges_np))
            static = (cache_key, faces, edges, vt_fo, ee_fo)
            detector._static_grid_cache = static
        _, faces, edges, vt_fo, ee_fo = static
        n_edges = int(edges.shape[0])

        self.vt = _make_slot("vt", faces, model.vertex_triangle_filter, vt_fo, config.vt_buffer_size, vt_cap, n_verts)
        self.ee = _make_slot("ee", edges, model.edge_edge_filter, ee_fo, config.ee_buffer_size, ee_cap, n_edges)
        self.slots = (self.vt, self.ee)
        self.summary = zeros_gpu((4,), jt.int64)
        self._summary_pin = PinnedBuffer((4,), np.int64)
        self.graph = None
        self._capture_stream = None

        if capture:
            dev = warp_device()
            stream = wp.Stream(dev)
            self._capture_stream = stream
            stream.wait_stream(default_warp_stream())
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                self.calculate()
            wp.synchronize_stream(stream)
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                with wp.ScopedCapture(stream=stream, force_module_load=False) as cap:
                    self.calculate()
            self.graph = cap.graph

    def _query_slot(self, slot: _QuerySlot):
        lib = cub_lib()
        stream = current_stream_ptr()
        prim = slot.primitives
        n = int(prim.shape[0])
        k = int(prim.shape[1])
        rows = int(slot.counts.numel())
        if not n or not rows:
            zero_async(slot.counts, stream=stream)
            zero_async(slot.offsets, stream=stream)
            zero_async(slot.max_count, stream=stream)
            return

        zero_async(slot.grid_counts, stream=stream)
        zero_async(slot.grid_extent, stream=stream)
        pos_ptr = cuda_ptr(self.positions)
        prim_ptr = cuda_ptr(prim)
        use_scatter = slot.limit is None

        lib.cu_grid_centers_extent(
            pos_ptr, prim_ptr, cuda_ptr(slot.grid_centers), cuda_ptr(slot.grid_extent),
            n, k, stream,
        )
        lib.cu_grid_keys_hist_rank(
            cuda_ptr(slot.grid_centers), cuda_ptr(slot.grid_extent),
            cuda_ptr(slot.grid_keys), cuda_ptr(slot.grid_counts),
            cuda_ptr(slot.grid_ranks) if use_scatter else 0,
            cuda_ptr(slot.grid_cell), float(self.radius), n, 0 if slot.is_vt else 1, stream,
        )
        temp_ptr = cuda_ptr(slot.cub_temp)
        lib.cub_inclusive_sum_i32(
            temp_ptr, slot.grid_scan_tb, cuda_ptr(slot.grid_counts), cuda_ptr(slot.grid_offsets) + 4,
            _GRID_CELLS, stream,
        )
        if not use_scatter:
            lib.cub_sort_i32(
                temp_ptr, slot.sort_tb,
                cuda_ptr(slot.grid_keys), cuda_ptr(slot.grid_keys_sorted),
                cuda_ptr(slot.grid_vals_in), cuda_ptr(slot.grid_order),
                n, 0, 18, stream,
            )
        lib.cu_pack_primitives_aabb(
            pos_ptr, prim_ptr,
            cuda_ptr(slot.grid_keys),
            cuda_ptr(slot.grid_ranks) if use_scatter else 0,
            cuda_ptr(slot.grid_offsets),
            cuda_ptr(slot.grid_order),
            cuda_ptr(slot.prim_data),
            cuda_ptr(slot.aabb_v0),
            n, k, 1 if use_scatter else 0, stream,
        )
        has_filter = 1 if slot.filter_offsets is not None else 0
        lib.cu_query_contacts(
            pos_ptr, cuda_ptr(slot.grid_order), cuda_ptr(slot.grid_keys), cuda_ptr(slot.grid_offsets),
            cuda_ptr(slot.prim_data), cuda_ptr(slot.aabb_v0),
            cuda_ptr(slot.filters) if has_filter else 0,
            cuda_ptr(slot.filter_offsets) if has_filter else 0,
            cuda_ptr(slot.targets), cuda_ptr(slot.counts), cuda_ptr(slot.grid_cell),
            float(self.radius), float(self.epsilon), n, rows, slot.capacity,
            1 if slot.is_vt else 0, has_filter, self.skip_body_body_nv, stream,
        )
        if slot.limit is not None:
            lib.cu_clamp_max_i32(cuda_ptr(slot.counts), cuda_ptr(slot.kept), rows, int(slot.limit), stream)
        lib.cub_inclusive_sum_i32_to_i64(
            temp_ptr, slot.row_scan_tb, cuda_ptr(slot.kept), cuda_ptr(slot.offsets) + 8, rows, stream,
        )
        lib.cub_max_i32(
            temp_ptr, slot.row_max_tb, cuda_ptr(slot.counts), cuda_ptr(slot.max_count), rows, stream,
        )

    def calculate(self):
        for slot in self.slots:
            self._query_slot(slot)
        stream = current_stream_ptr()
        vt_rows = int(self.vt.counts.numel())
        ee_rows = int(self.ee.counts.numel())
        vt_total_ptr = cuda_ptr(self.vt.offsets) + vt_rows * 8
        ee_total_ptr = cuda_ptr(self.ee.offsets) + ee_rows * 8
        cub_lib().cu_set_summary_i64(
            cuda_ptr(self.summary),
            vt_total_ptr,
            cuda_ptr(self.vt.max_count),
            ee_total_ptr,
            cuda_ptr(self.ee.max_count),
            stream,
        )

    def run(self, positions: jt.Var) -> jt.Var:
        copy_d2d(self.positions, positions)
        if self.graph is None:
            self.calculate()
        else:
            wp.capture_launch(self.graph, stream=wp.get_stream("cuda"))
        return self.summary

    def run_summary(self, positions: jt.Var) -> list[int]:
        self.run(positions)
        return self._summary_pin.copy_full_sync(self.summary).tolist()

    def _pack_slot(self, slot: _QuerySlot, size: int):
        if size == 0:
            return empty_gpu((0,), jt.int32), empty_gpu((0,), jt.int32)
        sources = empty_gpu((size,), jt.int32)
        targets = empty_gpu((size,), jt.int32)
        cub_lib().cu_pack_contacts(
            cuda_ptr(slot.kept), cuda_ptr(slot.targets), cuda_ptr(slot.offsets),
            cuda_ptr(sources), cuda_ptr(targets),
            int(slot.counts.numel()), slot.capacity, 0 if slot.is_vt else 1, current_stream_ptr(),
        )
        return sources, targets

    def pairs(self, summary) -> ContactPairs:
        vt_total, _, ee_total, _ = summary
        vertex_ids, face_ids = self._pack_slot(self.vt, int(vt_total))
        edge_a, edge_b = self._pack_slot(self.ee, int(ee_total))
        return ContactPairs(vertex_ids, face_ids, edge_a, edge_b)


def _next_capacity(slot: _QuerySlot, observed_max: int) -> int:
    if slot.limit is not None or observed_max <= slot.capacity:
        return slot.capacity
    return triton.next_power_of_2(observed_max)


class Detector:
    """Managed spatial-hash contact detector with automatic row-capacity growth."""

    def __init__(self, model, config: SolverConfig | None = None, *, skip_body_body_nv: int = 0):
        self.model = model
        self.config = config or SolverConfig()
        self.skip_body_body_nv = int(skip_body_body_nv)
        self.buffers = {}
        self.captured_query = None
        self.query_key = None

    def get_query(self, positions: jt.Var, radius: float, epsilon: float, capture: bool) -> GridQuery:
        config = self.config
        limits = (config.vt_buffer_size, config.ee_buffer_size)
        key = (radius, epsilon, limits, tuple(int(d) for d in positions.shape), capture, self.skip_body_body_nv)
        if key != self.query_key:
            vt_reserve, ee_reserve = config.grid_row_reserve or (0, 0)
            vt_cap = config.vt_buffer_size or max(_DEFAULT_ROW_CAPACITY["vt"], vt_reserve)
            ee_cap = config.ee_buffer_size or max(_DEFAULT_ROW_CAPACITY["ee"], ee_reserve)
            self.captured_query = GridQuery(
                self, positions, radius, epsilon, (vt_cap, ee_cap),
                capture=capture, skip_body_body_nv=self.skip_body_body_nv,
            )
            self.query_key = key
        return self.captured_query

    def collect_pairs(self, query: GridQuery, summary) -> ContactPairs:
        _, vt_max, _, ee_max = summary
        capacities = (_next_capacity(query.vt, int(vt_max)), _next_capacity(query.ee, int(ee_max)))
        if capacities != query.capacities:
            query = GridQuery(
                self, query.positions, query.radius, query.epsilon, capacities,
                capture=query.graph is not None, skip_body_body_nv=self.skip_body_body_nv,
            )
            self.captured_query = query
            summary = query.run_summary(query.positions)
        self.buffers["vt"] = (query.vt.targets, query.vt.counts)
        self.buffers["ee"] = (query.ee.targets, query.ee.counts)
        return query.pairs(summary)

    def detect(self, positions: jt.Var, radius: float, *, edge_eps=None, capture=True) -> ContactPairs:
        epsilon = self.config.edge_eps if edge_eps is None else edge_eps
        query = self.get_query(positions, radius, epsilon, capture)
        return self.collect_pairs(query, query.run_summary(positions))


class SurfaceDetector(Detector):
    """Run contact queries only on boundary vertices of a tetrahedral mesh."""

    def __init__(self, model, config: SolverConfig | None = None):
        faces_np = to_numpy_gpu(model.faces).astype(np.int64)
        edges_np = to_numpy_gpu(model.edges).astype(np.int64)
        rest_np = to_numpy_gpu(model.rest).astype(np.float32)
        ids_np = np.unique(faces_np).astype(np.int64)
        local_np = np.full((len(rest_np),), -1, dtype=np.int64)
        local_np[ids_np] = np.arange(len(ids_np), dtype=np.int64)
        keys_np = to_numpy_gpu(model.vertex_triangle_filter).astype(np.int64)
        nf = len(faces_np)
        local_vt_np = np.sort(local_np[keys_np // nf] * nf + keys_np % nf).astype(np.int64)
        surface_model = replace(
            model,
            rest=from_numpy_gpu(rest_np[ids_np], jt.float32),
            faces=from_numpy_gpu(local_np[faces_np], jt.int64),
            edges=from_numpy_gpu(local_np[edges_np], jt.int64),
            vertex_triangle_filter=from_numpy_gpu(local_vt_np, jt.int64),
        )
        super().__init__(surface_model, config)
        self.surface_ids = from_numpy_gpu(ids_np.astype(np.int32), jt.int32)
        self._surface_pos_buf = empty_gpu((len(ids_np), 3), jt.float32)
        rest_radius = self.config.rest_exclusion_radius
        if rest_radius > 0.0:
            self._add_rest_exclusions(rest_radius)

    def _add_rest_exclusions(self, radius: float):
        uncapped = replace(self.config, vt_buffer_size=None, ee_buffer_size=None)
        pairs = Detector(self.model, uncapped).detect(self.model.rest, radius, capture=False)
        nf, ne = len(self.model.faces), len(self.model.edges)
        vt = to_numpy_gpu(pairs.vertex_ids).astype(np.int64) * nf + to_numpy_gpu(pairs.face_ids).astype(np.int64)
        ea = to_numpy_gpu(pairs.edge_a).astype(np.int64)
        eb = to_numpy_gpu(pairs.edge_b).astype(np.int64)
        ee = np.concatenate((ea * ne + eb, eb * ne + ea))
        old_vt = to_numpy_gpu(self.model.vertex_triangle_filter).astype(np.int64)
        old_ee = to_numpy_gpu(self.model.edge_edge_filter).astype(np.int64)
        self.model = replace(
            self.model,
            vertex_triangle_filter=from_numpy_gpu(np.unique(np.concatenate((old_vt, vt))), jt.int64),
            edge_edge_filter=from_numpy_gpu(np.unique(np.concatenate((old_ee, ee))), jt.int64),
        )

    def detect(self, positions: jt.Var, radius: float, *, edge_eps=None, capture=True) -> ContactPairs:
        stream = current_stream_ptr()
        cub_lib().cu_gather_vec3_i32(
            cuda_ptr(positions), cuda_ptr(self.surface_ids), cuda_ptr(self._surface_pos_buf),
            len(self.surface_ids), stream,
        )
        pairs = super().detect(self._surface_pos_buf, radius, edge_eps=edge_eps, capture=capture)
        n_vt = int(pairs.vertex_ids.numel())
        if n_vt:
            remapped = empty_gpu((n_vt,), jt.int32)
            cub_lib().cu_gather_i32(
                cuda_ptr(self.surface_ids), cuda_ptr(pairs.vertex_ids), cuda_ptr(remapped), n_vt, current_stream_ptr(),
            )
        else:
            remapped = empty_gpu((0,), jt.int32)
        return ContactPairs(remapped, pairs.face_ids, pairs.edge_a, pairs.edge_b)
