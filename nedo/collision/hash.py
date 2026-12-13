"""100% Pure-Jittor spatial-hash contact detection (CPU & GPU, zero Triton/Warp/CUDA)."""

from dataclasses import replace

import jittor as jt
import numpy as np

from ..config import SolverConfig
from ..ops import (
    _on_acl,
    as_var,
    bool_and,
    bool_not,
    expand_slots,
    safe_max,
    safe_searchsorted,
    scatter_count_1d,
    to_numpy,
    vec_cross,
    vec_dot,
    vec_norm_sq,
)
from ..state import ContactPairs

_GRID_CELLS = 64 ** 3
_OFFSETS_27_NP = np.array(
    [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.int32,
)
# Exact half-space offsets for symmetric self-queries: index 0 is (0,0,0), indices 1..13 are (dx,dy,dz) > (0,0,0)
_OFFSETS_14_NP = np.array(
    [(0, 0, 0)]
    + [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)],
    dtype=np.int32,
)
_OFFSETS_27_VAR: jt.Var | None = None
_OFFSETS_14_VAR: jt.Var | None = None


def _get_offsets(half_space: bool = False) -> jt.Var:
    global _OFFSETS_27_VAR, _OFFSETS_14_VAR
    if half_space:
        if _OFFSETS_14_VAR is None:
            _OFFSETS_14_VAR = as_var(_OFFSETS_14_NP, jt.int32)
        return _OFFSETS_14_VAR
    if _OFFSETS_27_VAR is None:
        _OFFSETS_27_VAR = as_var(_OFFSETS_27_NP, jt.int32)
    return _OFFSETS_27_VAR


def _point_segment_sq(p: jt.Var, a: jt.Var, b: jt.Var) -> jt.Var:
    d = b - a
    denom = vec_norm_sq(d)
    t = jt.where(
        denom > 0.0,
        jt.clamp(vec_dot(p - a, d) / jt.maximum(denom, 1.0e-30), 0.0, 1.0),
        0.0,
    )
    diff = p - (a + t.unsqueeze(-1) * d)
    return vec_norm_sq(diff)


def _triangle_distance_sq(p: jt.Var, a: jt.Var, b: jt.Var, c: jt.Var) -> jt.Var:
    u = b - a
    v = c - a
    n = vec_cross(u, v)
    area = vec_norm_sq(n)
    safe_area = jt.maximum(area, 1.0e-30)
    r = p - a
    bv = vec_dot(vec_cross(r, v), n) / safe_area
    bw = vec_dot(vec_cross(u, r), n) / safe_area
    inside = bool_and(area > 0.0, bv >= 0.0, bw >= 0.0, 1.0 - bv - bw >= 0.0)
    proj = a + bv.unsqueeze(-1) * u + bw.unsqueeze(-1) * v
    d_in = vec_norm_sq(p - proj)
    d_edge = jt.minimum(
        _point_segment_sq(p, a, b),
        jt.minimum(_point_segment_sq(p, a, c), _point_segment_sq(p, b, c)),
    )
    return jt.where(inside, d_in, d_edge)


def _segment_distance_sq(p: jt.Var, q: jt.Var, c: jt.Var, d: jt.Var, eps: float) -> jt.Var:
    u = q - p
    v = d - c
    r = p - c
    a = vec_norm_sq(u)
    e = vec_norm_sq(v)
    f = vec_dot(v, r)
    cd = vec_dot(u, r)
    b = vec_dot(u, v)
    denom = a * e - b * b

    safe_a = jt.maximum(a, 1.0e-30)
    safe_e = jt.maximum(e, 1.0e-30)
    safe_denom = jt.maximum(denom, 1.0e-30)

    s = jt.where(denom > 0.0, jt.clamp((b * f - cd * e) / safe_denom, 0.0, 1.0), jt.zeros_like(a))
    t = (b * s + f) / safe_e
    s = jt.where(
        t < 0.0,
        jt.clamp(-cd / safe_a, 0.0, 1.0),
        jt.where(t > 1.0, jt.clamp((b - cd) / safe_a, 0.0, 1.0), s),
    )
    t = jt.clamp(t, 0.0, 1.0)
    s = jt.where(e <= eps, jt.clamp(-cd / safe_a, 0.0, 1.0), s)
    s = jt.where(a <= eps, jt.zeros_like(s), s)
    t = jt.where(a <= eps, jt.clamp(f / safe_e, 0.0, 1.0), t)
    t = jt.where(e <= eps, jt.zeros_like(t), t)
    diff = t.unsqueeze(-1) * v - s.unsqueeze(-1) * u - r
    return vec_norm_sq(diff)


def _build_grid(
    positions: jt.Var,
    primitives: jt.Var,
    radius: float,
    pair_margin: bool,
    *,
    extra_half_extent: float | None = None,
):
    """Build 64^3 spatial hash grid over triangle (K=3) or edge (K=2) primitives."""
    n = int(primitives.shape[0])
    pts = positions[primitives]  # (N, K, 3)
    p_lo = pts.min(dim=1)  # (N, 3)
    p_hi = pts.max(dim=1)  # (N, 3)
    centers = 0.5 * (p_lo + p_hi)
    extent = float((p_hi - p_lo).max().item()) if n > 0 else 0.0
    if extra_half_extent is not None:
        bound = extent * 0.5 + float(extra_half_extent)
    else:
        bound = extent if pair_margin else extent * 0.5
    cell = (float(radius) + bound) * 1.001 + 1.0e-6

    kx = jt.floor(centers[:, 0] / cell).int32() & 63
    ky = jt.floor(centers[:, 1] / cell).int32() & 63
    kz = jt.floor(centers[:, 2] / cell).int32() & 63
    keys = kx + 64 * ky + 4096 * kz
    order, _ = jt.argsort(keys)
    counts = scatter_count_1d(keys, _GRID_CELLS)
    ends = jt.cumsum(counts, dim=0)
    starts = ends - counts
    return cell, starts, ends, order.int32(), p_lo, p_hi, pts


def _apply_filter_keys(src: jt.Var, dst: jt.Var, filter_keys: jt.Var | None, n_cols: int):
    if filter_keys is None or int(filter_keys.numel()) == 0 or int(src.numel()) == 0:
        return src, dst
    n_keys = int(filter_keys.numel())
    pair_key = src.int64() * int(n_cols) + dst.int64()
    pos = safe_searchsorted(filter_keys, pair_key, right=False)
    pos_clamped = jt.minimum(pos, n_keys - 1)
    is_filtered = bool_and(pos < n_keys, filter_keys[pos_clamped] == pair_key)
    keep = jt.where(bool_not(is_filtered))[0]
    if int(keep.numel()) == 0:
        empty = jt.empty((0,), dtype=jt.int32)
        return empty, empty
    return src[keep], dst[keep]


def _cap_per_row(src: jt.Var, dst: jt.Var, rows: int, limit: int | None):
    if int(src.numel()) == 0:
        return src, dst, jt.zeros((rows,), dtype=jt.int32)
    counts = scatter_count_1d(src, rows)
    if limit is None:
        return src, dst, counts
    max_c = int(safe_max(counts).item()) if rows > 0 else 0
    if max_c <= limit:
        return src, dst, counts
    order, s_src = jt.argsort(src)
    s_dst = dst[order]
    row_starts = jt.cumsum(counts, dim=0) - counts
    rank = jt.arange(int(src.numel()), dtype=jt.int32) - row_starts[s_src]
    keep = jt.where(rank < int(limit))[0]
    return s_src[keep], s_dst[keep], counts


def _iter_slot_batches(nz_counts_np: np.ndarray, budget: int):
    """Yield (s0, s1, total) slices of non-empty slots with sum(counts) <= budget (always < 2^31)."""
    n = len(nz_counts_np)
    if n == 0:
        return
    cs = np.cumsum(nz_counts_np, dtype=np.int64)
    total_all = int(cs[-1])
    if total_all <= budget:
        yield 0, n, total_all
        return
    s0 = 0
    base = 0
    while s0 < n:
        target = base + budget
        s1 = int(np.searchsorted(cs, target, side="right"))
        if s1 <= s0:
            s1 = s0 + 1
        acc = int(cs[s1 - 1]) - base
        yield s0, s1, acc
        base = int(cs[s1 - 1])
        s0 = s1


def _query_vt(
    positions: jt.Var,
    faces: jt.Var,
    rows: int,
    radius: float,
    *,
    filter_keys: jt.Var | None = None,
    limit: int | None = None,
    skip_body_body_nv: int = 0,
    check_shared_vertex: bool = True,
    query_verts: jt.Var | None = None,
):
    n_faces = int(faces.shape[0])
    empty_i32 = jt.empty((0,), dtype=jt.int32)
    if query_verts is not None:
        rows = int(query_verts.shape[0])
    if rows == 0 or n_faces == 0:
        return empty_i32, empty_i32, jt.zeros((rows,), dtype=jt.int32)

    cell, starts, ends, order, f_lo, f_hi, f_pts = _build_grid(positions, faces, radius, pair_margin=False)
    q_pos = positions[query_verts] if query_verts is not None else positions[:rows]
    qx = jt.floor(q_pos[:, 0] / cell).int32()
    qy = jt.floor(q_pos[:, 1] / cell).int32()
    qz = jt.floor(q_pos[:, 2] / cell).int32()
    offsets = _get_offsets(half_space=False)
    nx = (qx.unsqueeze(1) + offsets[:, 0].unsqueeze(0)) & 63
    ny = (qy.unsqueeze(1) + offsets[:, 1].unsqueeze(0)) & 63
    nz = (qz.unsqueeze(1) + offsets[:, 2].unsqueeze(0)) & 63
    ncell = (nx + 64 * ny + 4096 * nz).reshape(-1)

    c_starts = starts[ncell]
    c_counts = ends[ncell] - c_starts
    nz_slots = jt.where(c_counts > 0)[0]
    if int(nz_slots.numel()) == 0:
        return empty_i32, empty_i32, jt.zeros((rows,), dtype=jt.int32)

    nz_slots_i32 = nz_slots.int32()
    nz_starts = c_starts[nz_slots]
    nz_counts = c_counts[nz_slots]
    nz_rows = (nz_slots_i32 // 27).int32()

    r_sq = float(radius) * float(radius)
    budget = 16_000_000 if jt.flags.use_cuda else 500_000
    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]
    f_lo_x, f_lo_y, f_lo_z = f_lo[:, 0], f_lo[:, 1], f_lo[:, 2]
    f_hi_x, f_hi_y, f_hi_z = f_hi[:, 0], f_hi[:, 1], f_hi[:, 2]
    px, py, pz = positions[:, 0], positions[:, 1], positions[:, 2]
    src_parts = []
    dst_parts = []

    on_acl = _on_acl()
    if on_acl:
        # Materialize lazy slot arrays before any SliceV2 batching (avoids Jittor ACL
        # pool-reuse aliasing when slicing unevaluated expressions on multi-batch queries).
        jt.sync([nz_starts, nz_counts, nz_rows])
        nz_counts_np = to_numpy(nz_counts)
        total_all = int(nz_counts_np.sum(dtype=np.int64))
        cum_all = None
    else:
        cum_all = jt.cumsum(nz_counts, dim=0)
        total_all = int(cum_all[-1].item())
    if total_all == 0:
        return empty_i32, empty_i32, jt.zeros((rows,), dtype=jt.int32)

    if total_all <= budget:
        batches = [(0, int(nz_counts.shape[0]), total_all, cum_all, True)]
    else:
        if not on_acl:
            nz_counts_np = to_numpy(nz_counts)
        batches = [(s0, s1, bt, None, False) for s0, s1, bt in _iter_slot_batches(nz_counts_np, budget)]

    for s0, s1, batch_total, pre_cum, is_full in batches:
        if batch_total == 0:
            continue
        if is_full:
            b_starts, b_rows, b_counts, cum = nz_starts, nz_rows, nz_counts, pre_cum
        else:
            b_starts = nz_starts[s0:s1]
            b_rows = nz_rows[s0:s1]
            b_counts = nz_counts[s0:s1]
            cum = None if on_acl else jt.cumsum(b_counts, dim=0)
        slot, local = expand_slots(b_counts, cum, batch_total)
        f_id = order[b_starts[slot] + local]
        v_id = b_rows[slot]

        # Stage 1: Fused 1D AABB cull + shared-vertex + skip_body_body
        if query_verts is not None:
            v_global = query_verts[v_id]
        else:
            v_global = v_id
        vpx, vpy, vpz = px[v_global], py[v_global], pz[v_global]
        dx = jt.maximum(0.0, jt.maximum(f_lo_x[f_id] - vpx, vpx - f_hi_x[f_id]))
        dy = jt.maximum(0.0, jt.maximum(f_lo_y[f_id] - vpy, vpy - f_hi_y[f_id]))
        dz = jt.maximum(0.0, jt.maximum(f_lo_z[f_id] - vpz, vpz - f_hi_z[f_id]))
        mask = (dx * dx + dy * dy + dz * dz) < r_sq
        if check_shared_vertex:
            mask = bool_and(mask, v_global != f0[f_id], v_global != f1[f_id], v_global != f2[f_id])
        if skip_body_body_nv > 0:
            mask = bool_and(mask, bool_not(bool_and(v_global >= skip_body_body_nv, f0[f_id] >= skip_body_body_nv)))

        keep1 = jt.where(mask)[0]
        if int(keep1.numel()) == 0:
            continue
        v_k = v_global[keep1]
        f_k = f_id[keep1]

        # Stage 2: Exact vertex-triangle distance
        d2 = _triangle_distance_sq(positions[v_k], f_pts[f_k, 0], f_pts[f_k, 1], f_pts[f_k, 2])
        keep2 = jt.where(d2 < r_sq)[0]
        if int(keep2.numel()) == 0:
            continue
        src_parts.append(v_k[keep2])
        dst_parts.append(f_k[keep2])

    if not src_parts:
        return empty_i32, empty_i32, jt.zeros((rows,), dtype=jt.int32)
    src = src_parts[0] if len(src_parts) == 1 else jt.concat(src_parts, dim=0)
    dst = dst_parts[0] if len(dst_parts) == 1 else jt.concat(dst_parts, dim=0)
    src, dst = _apply_filter_keys(src, dst, filter_keys, n_faces)
    if query_verts is not None:
        return src, dst, jt.empty((0,), dtype=jt.int32)
    return _cap_per_row(src, dst, rows, limit)


def _query_ee(
    positions: jt.Var,
    src_edges: jt.Var,
    dst_edges: jt.Var,
    radius: float,
    epsilon: float,
    *,
    self_query: bool = True,
    filter_keys: jt.Var | None = None,
    limit: int | None = None,
    skip_body_body_nv: int = 0,
):
    rows = int(src_edges.shape[0])
    n_dst = int(dst_edges.shape[0])
    empty_i32 = jt.empty((0,), dtype=jt.int32)
    if rows == 0 or n_dst == 0:
        return empty_i32, empty_i32, jt.zeros((rows,), dtype=jt.int32)

    if self_query:
        cell, starts, ends, order, d_lo, d_hi, d_pts = _build_grid(positions, dst_edges, radius, pair_margin=True)
        s_lo, s_hi, s_pts = d_lo, d_hi, d_pts
    else:
        s_pts = positions[src_edges]
        s_lo = s_pts.min(dim=1)
        s_hi = s_pts.max(dim=1)
        s_half_ext = 0.5 * float((s_hi - s_lo).max().item())
        cell, starts, ends, order, d_lo, d_hi, d_pts = _build_grid(
            positions, dst_edges, radius, pair_margin=False, extra_half_extent=s_half_ext,
        )

    q_centers = 0.5 * (s_lo + s_hi)
    qx = jt.floor(q_centers[:, 0] / cell).int32()
    qy = jt.floor(q_centers[:, 1] / cell).int32()
    qz = jt.floor(q_centers[:, 2] / cell).int32()
    n_off = 14 if self_query else 27
    offsets = _get_offsets(half_space=self_query)
    nx = (qx.unsqueeze(1) + offsets[:, 0].unsqueeze(0)) & 63
    ny = (qy.unsqueeze(1) + offsets[:, 1].unsqueeze(0)) & 63
    nz = (qz.unsqueeze(1) + offsets[:, 2].unsqueeze(0)) & 63
    ncell = (nx + 64 * ny + 4096 * nz).reshape(-1)

    c_starts = starts[ncell]
    c_counts = ends[ncell] - c_starts
    nz_slots = jt.where(c_counts > 0)[0]
    if int(nz_slots.numel()) == 0:
        return empty_i32, empty_i32, jt.zeros((rows,), dtype=jt.int32)

    nz_slots_i32 = nz_slots.int32()
    nz_starts = c_starts[nz_slots]
    nz_counts = c_counts[nz_slots]
    nz_rows = (nz_slots_i32 // n_off).int32()
    nz_same_cell = ((nz_slots_i32 - nz_rows * n_off) == 0) if self_query else None

    r_sq = float(radius) * float(radius)
    budget = 16_000_000 if jt.flags.use_cuda else 500_000
    se0, se1 = src_edges[:, 0], src_edges[:, 1]
    de0, de1 = dst_edges[:, 0], dst_edges[:, 1]
    d_lo_x, d_lo_y, d_lo_z = d_lo[:, 0], d_lo[:, 1], d_lo[:, 2]
    d_hi_x, d_hi_y, d_hi_z = d_hi[:, 0], d_hi[:, 1], d_hi[:, 2]
    s_lo_x, s_lo_y, s_lo_z = s_lo[:, 0], s_lo[:, 1], s_lo[:, 2]
    s_hi_x, s_hi_y, s_hi_z = s_hi[:, 0], s_hi[:, 1], s_hi[:, 2]
    src_parts = []
    dst_parts = []

    on_acl = _on_acl()
    if on_acl:
        # Materialize lazy slot arrays before any SliceV2 batching (avoids Jittor ACL
        # pool-reuse aliasing when slicing unevaluated expressions on multi-batch queries).
        sync_list = [nz_starts, nz_counts, nz_rows]
        if nz_same_cell is not None:
            sync_list.append(nz_same_cell)
        jt.sync(sync_list)
        nz_counts_np = to_numpy(nz_counts)
        total_all = int(nz_counts_np.sum(dtype=np.int64))
        cum_all = None
    else:
        cum_all = jt.cumsum(nz_counts, dim=0)
        total_all = int(cum_all[-1].item())
    if total_all == 0:
        return empty_i32, empty_i32, jt.zeros((rows,), dtype=jt.int32)

    if total_all <= budget:
        batches = [(0, int(nz_counts.shape[0]), total_all, cum_all, True)]
    else:
        if not on_acl:
            nz_counts_np = to_numpy(nz_counts)
        batches = [(s0, s1, bt, None, False) for s0, s1, bt in _iter_slot_batches(nz_counts_np, budget)]

    for s0, s1, batch_total, pre_cum, is_full in batches:
        if batch_total == 0:
            continue
        if is_full:
            b_starts, b_rows, b_counts, cum = nz_starts, nz_rows, nz_counts, pre_cum
            b_same = nz_same_cell
        else:
            b_starts = nz_starts[s0:s1]
            b_rows = nz_rows[s0:s1]
            b_counts = nz_counts[s0:s1]
            cum = None if on_acl else jt.cumsum(b_counts, dim=0)
            b_same = nz_same_cell[s0:s1] if self_query else None
        slot, local = expand_slots(b_counts, cum, batch_total)
        eb = order[b_starts[slot] + local]
        ea = b_rows[slot]

        # Stage 1: Fused 1D AABB cull + canonical ordering (self_query) + shared-vertex + skip_body_body
        dx = jt.maximum(0.0, jt.maximum(d_lo_x[eb] - s_hi_x[ea], s_lo_x[ea] - d_hi_x[eb]))
        dy = jt.maximum(0.0, jt.maximum(d_lo_y[eb] - s_hi_y[ea], s_lo_y[ea] - d_hi_y[eb]))
        dz = jt.maximum(0.0, jt.maximum(d_lo_z[eb] - s_hi_z[ea], s_lo_z[ea] - d_hi_z[eb]))
        mask = (dx * dx + dy * dy + dz * dz) < r_sq
        if self_query:
            same_c = b_same[slot]
            # Same-cell offset (0,0,0) visits both (ea,eb) & (eb,ea) -> keep ea < eb.
            # Positive half-space offsets visit each adjacent cell pair once -> canonicalize (min, max).
            keep_ord = bool_not(bool_and(same_c, ea >= eb))
            mask = bool_and(
                mask, keep_ord,
                se0[ea] != de0[eb], se0[ea] != de1[eb],
                se1[ea] != de0[eb], se1[ea] != de1[eb],
            )
        if skip_body_body_nv > 0:
            mask = bool_and(mask, bool_not(bool_and(se0[ea] >= skip_body_body_nv, de0[eb] >= skip_body_body_nv)))

        keep1 = jt.where(mask)[0]
        if int(keep1.numel()) == 0:
            continue
        ea_k = ea[keep1]
        eb_k = eb[keep1]

        # Stage 2: Exact segment-segment distance
        d2 = _segment_distance_sq(s_pts[ea_k, 0], s_pts[ea_k, 1], d_pts[eb_k, 0], d_pts[eb_k, 1], float(epsilon))
        keep2 = jt.where(d2 < r_sq)[0]
        if int(keep2.numel()) == 0:
            continue
        ea_out = ea_k[keep2]
        eb_out = eb_k[keep2]
        if self_query:
            c_min = jt.minimum(ea_out, eb_out)
            c_max = jt.maximum(ea_out, eb_out)
            ea_out, eb_out = c_min, c_max
        src_parts.append(ea_out)
        dst_parts.append(eb_out)

    if not src_parts:
        return empty_i32, empty_i32, jt.zeros((rows,), dtype=jt.int32)
    src = src_parts[0] if len(src_parts) == 1 else jt.concat(src_parts, dim=0)
    dst = dst_parts[0] if len(dst_parts) == 1 else jt.concat(dst_parts, dim=0)
    src, dst = _apply_filter_keys(src, dst, filter_keys, n_dst)
    return _cap_per_row(src, dst, rows, limit)


def query_bipartite(positions, src_count, src_edges, dst_faces, dst_edges, radius, epsilon):
    """Query cloth vertices/edges against a separate primitive set (e.g. large static colliders)."""
    vt_v, vt_f, _ = _query_vt(
        positions, dst_faces.int32(), int(src_count), float(radius),
        filter_keys=None, limit=None, skip_body_body_nv=0, check_shared_vertex=False,
    )
    ee_a, ee_b, _ = _query_ee(
        positions, src_edges.int32(), dst_edges.int32(), float(radius), float(epsilon),
        self_query=False, filter_keys=None, limit=None, skip_body_body_nv=0,
    )
    return vt_v, vt_f, ee_a, ee_b


def query_cross_cloth_body(
    positions: jt.Var,
    nv: int,
    nf: int,
    ne: int,
    cloth_faces: jt.Var,
    cloth_edges: jt.Var,
    body_surface_verts: jt.Var,
    body_faces: jt.Var,
    body_edges: jt.Var,
    radius: float,
    epsilon: float,
    small_thresh: float,
):
    """Exact cloth-vs-body contact query with cloth-AABB culling and small/large primitive splitting.

    Avoids expanding body-body pairs and prevents large body primitives from inflating the
    cloth-cloth spatial hash cell size.
    """
    empty = jt.empty((0,), dtype=jt.int32)
    r = float(radius)
    cloth_pos = positions[:nv]
    c_lo = cloth_pos.min(dim=0) - r
    c_hi = cloth_pos.max(dim=0) + r
    c_lo_np = to_numpy(c_lo)
    c_hi_np = to_numpy(c_hi)
    pos_np = to_numpy(positions)

    vt_v_parts = []
    vt_f_parts = []
    ee_a_parts = []
    ee_b_parts = []

    def _cat(parts):
        if not parts:
            return empty
        return parts[0] if len(parts) == 1 else jt.concat(parts, dim=0)

    # 1. Body surface vertices overlapping cloth AABB vs cloth faces
    bsv_np = to_numpy(body_surface_verts).astype(np.int32, copy=False)
    if len(bsv_np) > 0:
        bv_pts = pos_np[bsv_np]
        bv_mask = np.all((bv_pts >= c_lo_np) & (bv_pts <= c_hi_np), axis=1)
        bv_near_np = bsv_np[bv_mask]
        if len(bv_near_np) > 0:
            bv_near = as_var(bv_near_np, jt.int32)
            v_hit, f_hit, _ = _query_vt(
                positions, cloth_faces, 0, r,
                filter_keys=None, limit=None, skip_body_body_nv=0, check_shared_vertex=False,
                query_verts=bv_near,
            )
            if int(v_hit.numel()) > 0:
                vt_v_parts.append(v_hit)
                vt_f_parts.append(f_hit)

    # 2. Cloth vertices vs body faces overlapping cloth AABB (split small vs large)
    bf_np = to_numpy(body_faces).astype(np.int32, copy=False)
    if len(bf_np) > 0:
        bf_pts = pos_np[bf_np]
        bf_lo = bf_pts.min(axis=1)
        bf_hi = bf_pts.max(axis=1)
        bf_ov = np.all((bf_hi >= c_lo_np) & (bf_lo <= c_hi_np), axis=1)
        bf_idx = np.flatnonzero(bf_ov)
        if len(bf_idx) > 0:
            bf_ext = (bf_hi[bf_idx] - bf_lo[bf_idx]).max(axis=1)
            for sub_mask in (bf_ext <= small_thresh, bf_ext > small_thresh):
                sub_ids = bf_idx[sub_mask]
                if len(sub_ids) == 0:
                    continue
                sub_faces = as_var(bf_np[sub_ids], jt.int32)
                sub_map = as_var((sub_ids + nf).astype(np.int32), jt.int32)
                v_hit, f_hit, _ = _query_vt(
                    positions, sub_faces, nv, r,
                    filter_keys=None, limit=None, skip_body_body_nv=0, check_shared_vertex=False,
                )
                if int(v_hit.numel()) > 0:
                    vt_v_parts.append(v_hit)
                    vt_f_parts.append(sub_map[f_hit])

    # 3. Cloth edges vs body edges overlapping cloth AABB (split small vs large)
    be_np = to_numpy(body_edges).astype(np.int32, copy=False)
    if len(be_np) > 0:
        be_pts = pos_np[be_np]
        be_lo = be_pts.min(axis=1)
        be_hi = be_pts.max(axis=1)
        be_ov = np.all((be_hi >= c_lo_np) & (be_lo <= c_hi_np), axis=1)
        be_idx = np.flatnonzero(be_ov)
        if len(be_idx) > 0:
            be_ext = (be_hi[be_idx] - be_lo[be_idx]).max(axis=1)
            for sub_mask in (be_ext <= small_thresh, be_ext > small_thresh):
                sub_ids = be_idx[sub_mask]
                if len(sub_ids) == 0:
                    continue
                sub_edges = as_var(be_np[sub_ids], jt.int32)
                sub_map = as_var((sub_ids + ne).astype(np.int32), jt.int32)
                ea_hit, eb_hit, _ = _query_ee(
                    positions, cloth_edges, sub_edges, r, float(epsilon),
                    self_query=False, filter_keys=None, limit=None, skip_body_body_nv=0,
                )
                if int(ea_hit.numel()) > 0:
                    ee_a_parts.append(ea_hit)
                    ee_b_parts.append(sub_map[eb_hit])

    return _cat(vt_v_parts), _cat(vt_f_parts), _cat(ee_a_parts), _cat(ee_b_parts)


class Detector:
    """Pure-Jittor spatial-hash contact detector (CPU & GPU)."""

    def __init__(self, model, config: SolverConfig | None = None, *, skip_body_body_nv: int = 0):
        self.model = model
        self.config = config or SolverConfig()
        self.skip_body_body_nv = int(skip_body_body_nv)
        self.buffers = {}
        self._faces_i32 = model.faces.int32()
        self._edges_i32 = model.edges.int32()

    def detect(self, positions: jt.Var, radius: float, *, edge_eps=None, capture=False) -> ContactPairs:
        _ = capture
        epsilon = self.config.edge_eps if edge_eps is None else edge_eps
        faces = self.model.faces.int32()
        edges = self.model.edges.int32()
        vt_v, vt_f, vt_counts = _query_vt(
            positions, faces, int(positions.shape[0]), float(radius),
            filter_keys=self.model.vertex_triangle_filter,
            limit=self.config.vt_buffer_size,
            skip_body_body_nv=self.skip_body_body_nv,
            check_shared_vertex=True,
        )
        ee_a, ee_b, ee_counts = _query_ee(
            positions, edges, edges, float(radius), float(epsilon),
            self_query=True,
            filter_keys=self.model.edge_edge_filter,
            limit=self.config.ee_buffer_size,
            skip_body_body_nv=self.skip_body_body_nv,
        )
        self.buffers["vt"] = (None, vt_counts)
        self.buffers["ee"] = (None, ee_counts)
        return ContactPairs(vt_v, vt_f, ee_a, ee_b)


class SurfaceDetector(Detector):
    """Run contact queries only on boundary vertices of a tetrahedral mesh."""

    def __init__(self, model, config: SolverConfig | None = None):
        faces_np = to_numpy(model.faces).astype(np.int64)
        edges_np = to_numpy(model.edges).astype(np.int64)
        rest_np = to_numpy(model.rest).astype(np.float32)
        ids_np = np.unique(faces_np).astype(np.int64)
        local_np = np.full((len(rest_np),), -1, dtype=np.int64)
        local_np[ids_np] = np.arange(len(ids_np), dtype=np.int64)
        keys_np = to_numpy(model.vertex_triangle_filter).astype(np.int64)
        nf = len(faces_np)
        local_vt_np = np.sort(local_np[keys_np // nf] * nf + keys_np % nf).astype(np.int64)
        surface_model = replace(
            model,
            rest=as_var(rest_np[ids_np], jt.float32),
            faces=as_var(local_np[faces_np], jt.int64),
            edges=as_var(local_np[edges_np], jt.int64),
            vertex_triangle_filter=as_var(local_vt_np, jt.int64),
        )
        super().__init__(surface_model, config)
        self.surface_ids = as_var(ids_np.astype(np.int32), jt.int32)
        rest_radius = self.config.rest_exclusion_radius
        if rest_radius > 0.0:
            self._add_rest_exclusions(rest_radius)

    def _add_rest_exclusions(self, radius: float):
        uncapped = replace(self.config, vt_buffer_size=None, ee_buffer_size=None)
        pairs = Detector(self.model, uncapped).detect(self.model.rest, radius, capture=False)
        nf, ne = len(self.model.faces), len(self.model.edges)
        vt = to_numpy(pairs.vertex_ids).astype(np.int64) * nf + to_numpy(pairs.face_ids).astype(np.int64)
        ea = to_numpy(pairs.edge_a).astype(np.int64)
        eb = to_numpy(pairs.edge_b).astype(np.int64)
        ee = np.concatenate((ea * ne + eb, eb * ne + ea))
        old_vt = to_numpy(self.model.vertex_triangle_filter).astype(np.int64)
        old_ee = to_numpy(self.model.edge_edge_filter).astype(np.int64)
        self.model = replace(
            self.model,
            vertex_triangle_filter=as_var(np.unique(np.concatenate((old_vt, vt))), jt.int64),
            edge_edge_filter=as_var(np.unique(np.concatenate((old_ee, ee))), jt.int64),
        )

    def detect(self, positions: jt.Var, radius: float, *, edge_eps=None, capture=False) -> ContactPairs:
        surface_pos = positions[self.surface_ids]
        pairs = super().detect(surface_pos, radius, edge_eps=edge_eps, capture=capture)
        if int(pairs.vertex_ids.numel()) > 0:
            remapped = self.surface_ids[pairs.vertex_ids]
        else:
            remapped = jt.empty((0,), dtype=jt.int32)
        return ContactPairs(remapped, pairs.face_ids, pairs.edge_a, pairs.edge_b)
