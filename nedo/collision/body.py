"""100% Pure-Jittor closest-point and signed-distance body contact queries (CPU & GPU)."""

import jittor as jt
import numpy as np
from trimesh.geometry import faces_to_edges
from trimesh.graph import connected_component_labels

from ..ops import as_var, bool_and, bool_not, bool_or, safe_searchsorted, scatter_add_vec3, to_numpy, vec_cross, vec_dot, vec_norm, vec_norm_sq, vec_normalize
from ..state import BodyContact, ContactPlanes

_GRID_CELLS = 64 ** 3
_OFFSETS_27_NP = np.array(
    [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.int32,
)


def _point_segment_closest(p: jt.Var, a: jt.Var, b: jt.Var):
    edge = b - a
    len_sq = vec_norm_sq(edge)
    t = jt.where(
        len_sq > 0.0,
        jt.clamp(vec_dot(p - a, edge) / jt.maximum(len_sq, 1e-30), 0.0, 1.0),
        0.0,
    )
    pt = a + t.unsqueeze(-1) * edge
    d_sq = vec_norm_sq(p - pt)
    return pt, t, d_sq


def triangle_closest_point(a: jt.Var, b: jt.Var, c: jt.Var, p: jt.Var):
    """Vectorized exact closest point and barycentric coordinates on triangle (a, b, c) for point p.

    Supports any matching leading batch shape (..., 3).
    Returns (closest (..., 3), bary (..., 3)).
    """
    ab = b - a
    ac = c - a
    normal = vec_cross(ab, ac)
    area_sq = vec_norm_sq(normal)
    safe_area = jt.maximum(area_sq, 1e-30)

    pa = p - a
    v = vec_dot(vec_cross(pa, ac), normal) / safe_area
    w = vec_dot(vec_cross(ab, pa), normal) / safe_area
    u = 1.0 - v - w
    inside = bool_and(area_sq > 0.0, u >= 0.0, v >= 0.0, w >= 0.0)

    in_pt = a + v.unsqueeze(-1) * ab + w.unsqueeze(-1) * ac
    in_bary = jt.stack((u, v, w), dim=-1)

    # Edge candidates: (a, b), (b, c), (c, a)
    p01, t01, d01 = _point_segment_closest(p, a, b)
    p12, t12, d12 = _point_segment_closest(p, b, c)
    p20, t20, d20 = _point_segment_closest(p, c, a)

    zeros = jt.zeros_like(t01)
    b01 = jt.stack((1.0 - t01, t01, zeros), dim=-1)
    b12 = jt.stack((zeros, 1.0 - t12, t12), dim=-1)
    b20 = jt.stack((t20, zeros, 1.0 - t20), dim=-1)

    # Also match vertex `a` tie-breaking with Warp's triangle_closest_point
    best_d = vec_norm_sq(pa)
    best_p = a
    best_b = jt.stack((jt.ones_like(t01), zeros, zeros), dim=-1)

    m01 = d01 < best_d
    best_d = jt.where(m01, d01, best_d)
    best_p = jt.where(m01.unsqueeze(-1), p01, best_p)
    best_b = jt.where(m01.unsqueeze(-1), b01, best_b)

    m12 = d12 < best_d
    best_d = jt.where(m12, d12, best_d)
    best_p = jt.where(m12.unsqueeze(-1), p12, best_p)
    best_b = jt.where(m12.unsqueeze(-1), b12, best_b)

    m20 = d20 < best_d
    best_p = jt.where(m20.unsqueeze(-1), p20, best_p)
    best_b = jt.where(m20.unsqueeze(-1), b20, best_b)

    closest = jt.where(inside.unsqueeze(-1), in_pt, best_p)
    bary = jt.where(inside.unsqueeze(-1), in_bary, best_b)
    return closest, bary


def _split_components_np(faces_np: np.ndarray) -> list[np.ndarray]:
    if len(faces_np) == 0:
        return []
    vertex_labels = connected_component_labels(faces_to_edges(faces_np))
    groups = {}
    for index, label in enumerate(vertex_labels[faces_np[:, 0]]):
        groups.setdefault(int(label), []).append(index)
    if len(groups) == 1:
        return [faces_np]
    return [faces_np[indices] for indices in groups.values()]


def _build_edge_adjacency_np(faces_np: np.ndarray) -> np.ndarray:
    """For each face f and local edge k in {(0,1), (1,2), (2,0)}, return opposite face id or -1."""
    nf = len(faces_np)
    opp = np.full((nf, 3), -1, dtype=np.int32)
    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for f_idx, (a, b, c) in enumerate(faces_np.tolist()):
        for k, (u, v) in enumerate(((a, b), (b, c), (c, a))):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append((f_idx, k))
    for entries in edge_map.values():
        if len(entries) == 2:
            (f0, k0), (f1, k1) = entries
            opp[f0, k0] = f1
            opp[f1, k1] = f0
    return opp


def _angle_between(u: jt.Var, v: jt.Var) -> jt.Var:
    un = vec_normalize(u)
    vn = vec_normalize(v)
    c = vec_norm(vec_cross(un, vn))
    d = vec_dot(un, vn)
    return jt.atan2(c, d)


class _BodyComponentMesh:
    """Pure-Jittor closest-point + angle-weighted pseudo-normal acceleration structure for one mesh."""

    def __init__(self, faces_np: np.ndarray):
        self.faces_np = faces_np.astype(np.int32, copy=False)
        self.nf = int(len(self.faces_np))
        self.faces = as_var(self.faces_np, jt.int32)
        self.faces_i64 = as_var(self.faces_np, jt.int64)
        active_verts_np = np.unique(self.faces_np).astype(np.int32)
        self.active_verts = as_var(active_verts_np, jt.int32)
        self.n_active = int(len(active_verts_np))
        # Local vertex index mapping for angle-weighted vertex pseudo-normals
        self.max_vert = int(active_verts_np.max()) + 1 if self.n_active > 0 else 0
        opp_np = _build_edge_adjacency_np(self.faces_np)
        self.opp_face = as_var(opp_np, jt.int32)
        self.has_opp = as_var(opp_np >= 0, jt.bool)

        # Dynamic per-frame cached data (populated on refit)
        self._body = None
        self._pa = None
        self._pb = None
        self._pc = None
        self._tri_lo = None
        self._tri_hi = None
        self._tri_centers = None
        self._bound_lo = None
        self._bound_hi = None
        self._face_normals = None
        self._vertex_normals = None
        self._edge_normals = None
        self._active_pos = None
        self._active_norm_sq = None
        self._small_grid = None
        self._large_ids = None
        self._grid_radius = None
        self._max_extent = 0.0

    def reset(self):
        self._body = None
        self._small_grid = None
        self._grid_radius = None

    def refit(self, body: jt.Var):
        self._body = body
        f0 = self.faces[:, 0]
        f1 = self.faces[:, 1]
        f2 = self.faces[:, 2]
        pa = body[f0]
        pb = body[f1]
        pc = body[f2]
        self._pa = pa
        self._pb = pb
        self._pc = pc

        tri_lo = jt.minimum(pa, jt.minimum(pb, pc))
        tri_hi = jt.maximum(pa, jt.maximum(pb, pc))
        self._tri_lo = tri_lo
        self._tri_hi = tri_hi
        self._tri_centers = 0.5 * (tri_lo + tri_hi)
        self._bound_lo = tri_lo.min(dim=0)
        self._bound_hi = tri_hi.max(dim=0)

        # Active vertices for fast GEMM upper-bound queries
        active_pos = body[self.active_verts]
        self._active_pos = active_pos
        self._active_norm_sq = vec_norm_sq(active_pos)

        # Angle-weighted pseudo-normals (Baerentzen & Aanaes 2005)
        ab = pb - pa
        ac = pc - pa
        bc = pc - pb
        fn = vec_normalize(vec_cross(ab, ac))
        self._face_normals = fn

        ang0 = _angle_between(ab, ac).unsqueeze(-1)
        ang1 = _angle_between(-ab, bc).unsqueeze(-1)
        ang2 = _angle_between(-ac, -bc).unsqueeze(-1)
        n_v = max(int(body.shape[0]), self.max_vert)
        vn_raw = (
            scatter_add_vec3(f0, fn * ang0, n_v)
            + scatter_add_vec3(f1, fn * ang1, n_v)
            + scatter_add_vec3(f2, fn * ang2, n_v)
        )
        self._vertex_normals = vec_normalize(vn_raw)

        # Edge pseudo-normals: (F, 3, 3) for edges (0:ab, 1:bc, 2:ca)
        opp_clamped = jt.maximum(self.opp_face, 0)
        opp_fn = fn[opp_clamped]  # (F, 3, 3)
        en_raw = jt.where(
            self.has_opp.unsqueeze(-1),
            fn.unsqueeze(1) + opp_fn,
            fn.unsqueeze(1),
        )
        self._edge_normals = vec_normalize(en_raw)

        # Reset spatial hash so it rebuilds lazily for the requested search radius
        self._small_grid = None
        self._grid_radius = None

    def _ensure_grid(self, grid_radius: float):
        if self._small_grid is not None and self._grid_radius is not None and grid_radius <= self._grid_radius:
            return
        ext = (self._tri_hi - self._tri_lo).max(dim=-1)  # (F,)
        # Keep large triangles (e.g., giant ground box triangles) out of the grid so cell size stays tight
        median_ext = float(np.median(to_numpy(ext))) if self.nf > 0 else 0.0
        large_thresh = max(4.0 * median_ext, 4.0 * grid_radius, 0.08)
        is_large = ext > large_thresh
        large_ids = jt.where(is_large)[0].int32()
        small_ids = jt.where(bool_not(is_large))[0].int32()
        self._large_ids = large_ids

        n_small = int(small_ids.numel())
        if n_small == 0:
            self._small_grid = None
            self._grid_radius = grid_radius
            return

        small_ext_max = float(ext[small_ids].max().item())
        cell = (grid_radius + 0.5 * small_ext_max) * 1.001 + 1.0e-6
        centers = self._tri_centers[small_ids]
        kx = jt.floor(centers[:, 0] / cell).int32() & 63
        ky = jt.floor(centers[:, 1] / cell).int32() & 63
        kz = jt.floor(centers[:, 2] / cell).int32() & 63
        keys = kx + 64 * ky + 4096 * kz
        order, _ = jt.argsort(keys)
        sorted_tri_ids = small_ids[order]
        counts = jt.ones((n_small,), dtype=jt.int32).reindex_reduce(
            "add", [_GRID_CELLS], ["@e0(i0)"], extras=[keys],
        )
        ends = jt.cumsum(counts, dim=0)
        starts = ends - counts
        self._small_grid = (cell, starts, ends, sorted_tri_ids)
        self._grid_radius = grid_radius

    def _nearest_vertex_upper_bound(self, pts: jt.Var) -> jt.Var:
        """Compute strict cancellation-free upper bound d_ub[i] = min_v ||pts[i] - v|| * 1.002 + 1e-3 via centered GEMM."""
        n = int(pts.shape[0])
        if n == 0 or self.n_active == 0:
            return jt.full((n,), 1e8, dtype=jt.float32)
        v_pos = self._active_pos  # (V, 3)
        origin = v_pos.mean(dim=0, keepdims=True)
        v_c = v_pos - origin
        v_nsq = vec_norm_sq(v_c)
        v_c_t = v_c.transpose(1, 0)  # (3, V)
        chunk = 2048 if jt.flags.use_cuda else 512
        out = []
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            p = pts[s:e]  # (B, 3)
            p_c = p - origin
            p_nsq = vec_norm_sq(p_c).unsqueeze(1)  # (B, 1)
            dist_sq = p_nsq + v_nsq.unsqueeze(0) - 2.0 * jt.matmul(p_c, v_c_t)
            min_idx, _ = jt.argmin(dist_sq, dim=1)
            exact_d = vec_norm(p - v_pos[min_idx])
            out.append(exact_d * 1.002 + 1.0e-3)
        return out[0] if len(out) == 1 else jt.concat(out, dim=0)

    def _reduce_candidates(
        self,
        pts: jt.Var,
        q_idx: jt.Var,
        tri_idx: jt.Var,
        n_pts: int,
        best_d2: jt.Var,
        best_face: jt.Var,
    ):
        """Evaluate exact triangle_closest_point on candidate (q_idx, tri_idx) pairs and update best_d2/best_face."""
        n_cand = int(q_idx.numel())
        if n_cand == 0:
            return best_d2, best_face

        # AABB cull before exact triangle_closest_point
        p_c = pts[q_idx]
        t_lo = self._tri_lo[tri_idx]
        t_hi = self._tri_hi[tri_idx]
        d_box = jt.maximum(0.0, t_lo - p_c) + jt.maximum(0.0, p_c - t_hi)
        box_d2 = vec_norm_sq(d_box)
        ok = box_d2 <= best_d2[q_idx]
        keep = jt.where(ok)[0]
        if int(keep.numel()) == 0:
            return best_d2, best_face

        q_k = q_idx[keep]
        t_k = tri_idx[keep]
        p_k = p_c[keep]
        cl, _ = triangle_closest_point(self._pa[t_k], self._pb[t_k], self._pc[t_k], p_k)
        d2 = vec_norm_sq(p_k - cl)

        # Reduce minimum d2 per query point
        min_d2 = d2.reindex_reduce("minimum", [n_pts], ["@e0(i0)"], extras=[q_k])
        has_hit = min_d2 < 1.0e30
        improved = bool_and(has_hit, bool_or(best_face < 0, min_d2 < best_d2))
        new_best_d2 = jt.where(improved, min_d2, best_d2)

        # Recover winning face id for improved points via deterministic minimum face id among ties
        is_win = bool_and(d2 <= new_best_d2[q_k] * (1.0 + 1e-6) + 1e-12, improved[q_k])
        win_idx = jt.where(is_win)[0]
        if int(win_idx.numel()) > 0:
            wq = q_k[win_idx]
            wt = t_k[win_idx]
            win_face = wt.reindex_reduce("minimum", [n_pts], ["@e0(i0)"], extras=[wq])
            best_face = jt.where(improved, win_face, best_face)
        return new_best_d2, best_face

    def _query_direct_all(self, pts: jt.Var, max_d2: jt.Var, best_d2: jt.Var, best_face: jt.Var, tri_ids: jt.Var):
        """Chunked AABB-culled exact query against a set of triangles `tri_ids`."""
        n_pts = int(pts.shape[0])
        n_tri = int(tri_ids.numel())
        if n_pts == 0 or n_tri == 0:
            return best_d2, best_face
        t_lo = self._tri_lo[tri_ids]  # (T, 3)
        t_hi = self._tri_hi[tri_ids]  # (T, 3)
        # Choose chunk size so chunk * n_tri <= 2M
        chunk = max(1, min(n_pts, (2_000_000 if jt.flags.use_cuda else 500_000) // max(n_tri, 1)))
        q_list = []
        t_list = []
        for s in range(0, n_pts, chunk):
            e = min(s + chunk, n_pts)
            p_sub = pts[s:e]  # (B, 3)
            r2_sub = jt.minimum(max_d2[s:e], best_d2[s:e]).unsqueeze(1)  # (B, 1)
            d_box = jt.maximum(0.0, t_lo.unsqueeze(0) - p_sub.unsqueeze(1)) + jt.maximum(
                0.0, p_sub.unsqueeze(1) - t_hi.unsqueeze(0)
            )
            box_d2 = vec_norm_sq(d_box)  # (B, T)
            hit_b, hit_t = jt.where(box_d2 <= r2_sub)
            if int(hit_b.numel()) > 0:
                q_list.append(hit_b.int32() + s)
                t_list.append(tri_ids[hit_t])
        if not q_list:
            return best_d2, best_face
        q_all = q_list[0] if len(q_list) == 1 else jt.concat(q_list, dim=0)
        t_all = t_list[0] if len(t_list) == 1 else jt.concat(t_list, dim=0)
        return self._reduce_candidates(pts, q_all, t_all, n_pts, best_d2, best_face)

    def _query_grid(self, pts: jt.Var, subset_idx: jt.Var, best_d2: jt.Var, best_face: jt.Var):
        """Query points `pts[subset_idx]` against the 27-neighbor spatial hash of small triangles."""
        if self._small_grid is None or int(subset_idx.numel()) == 0:
            return best_d2, best_face
        cell, starts, ends, sorted_tri_ids = self._small_grid
        sub_pts = pts[subset_idx]
        m = int(sub_pts.shape[0])
        qx = jt.floor(sub_pts[:, 0] / cell).int32()
        qy = jt.floor(sub_pts[:, 1] / cell).int32()
        qz = jt.floor(sub_pts[:, 2] / cell).int32()
        offsets = as_var(_OFFSETS_27_NP, jt.int32)
        nx = (qx.unsqueeze(1) + offsets[:, 0].unsqueeze(0)) & 63
        ny = (qy.unsqueeze(1) + offsets[:, 1].unsqueeze(0)) & 63
        nz = (qz.unsqueeze(1) + offsets[:, 2].unsqueeze(0)) & 63
        ncell = (nx + 64 * ny + 4096 * nz).reshape(-1)

        c_starts = starts[ncell]
        c_counts = ends[ncell] - c_starts
        nz_slots = jt.where(c_counts > 0)[0]
        if int(nz_slots.numel()) == 0:
            return best_d2, best_face

        nz_starts = c_starts[nz_slots]
        nz_counts = c_counts[nz_slots]
        nz_q = subset_idx[nz_slots // 27]
        nz_counts_np = to_numpy(nz_counts)
        cs_np = np.cumsum(nz_counts_np, dtype=np.int64)
        total_all = int(cs_np[-1]) if len(cs_np) else 0
        if total_all == 0:
            return best_d2, best_face

        n_pts = int(pts.shape[0])
        budget = 2_000_000 if jt.flags.use_cuda else 500_000
        s0 = 0
        base = 0
        n_nz = len(nz_counts_np)
        while s0 < n_nz:
            s1 = int(np.searchsorted(cs_np, base + budget, side="right"))
            if s1 <= s0:
                s1 = s0 + 1
            batch_total = int(cs_np[s1 - 1]) - base
            b_starts = nz_starts[s0:s1]
            b_counts = nz_counts[s0:s1]
            b_q = nz_q[s0:s1]
            cum = jt.cumsum(b_counts, dim=0)
            cum0 = jt.concat((jt.zeros((1,), dtype=jt.int32), cum), dim=0)
            k = jt.arange(0, batch_total, dtype=jt.int32)
            slot = safe_searchsorted(cum, k, right=True)
            local = k - cum0[slot]
            tri_idx = sorted_tri_ids[b_starts[slot] + local]
            q_idx = b_q[slot]
            best_d2, best_face = self._reduce_candidates(pts, q_idx, tri_idx, n_pts, best_d2, best_face)
            base = int(cs_np[s1 - 1])
            s0 = s1
        return best_d2, best_face

    def query(
        self,
        candidate: jt.Var,
        body_next: jt.Var,
        body_current: jt.Var,
        *,
        max_dist: float = 1.0e8,
        cull_radius: float = 0.0,
        prev_faces: jt.Var | None = None,
    ):
        """Query closest points, outward normals, motion, and signed clearance on this component."""
        n = int(candidate.shape[0])
        up = jt.array([0.0, 1.0, 0.0], dtype=jt.float32).reshape(1, 3)
        if n == 0 or self.nf == 0:
            return (
                candidate - 1.0e8 * up,
                jt.zeros((n, 3), dtype=jt.float32),
                jt.full((n,), -1, dtype=jt.int64),
                jt.zeros((n, 3), dtype=jt.float32),
                up.broadcast((n, 3)).clone(),
                jt.full((n,), float(max_dist), dtype=jt.float32),
            )

        # Optional bounding-box cull
        if cull_radius > 0.0:
            lo = self._bound_lo - float(cull_radius)
            hi = self._bound_hi + float(cull_radius)
            in_box = bool_and(
                candidate[:, 0] >= lo[0], candidate[:, 0] <= hi[0],
                candidate[:, 1] >= lo[1], candidate[:, 1] <= hi[1],
                candidate[:, 2] >= lo[2], candidate[:, 2] <= hi[2],
            )
            active_idx = jt.where(in_box)[0].int32()
        else:
            active_idx = jt.arange(n, dtype=jt.int32)

        n_act = int(active_idx.numel())
        if n_act == 0:
            if prev_faces is not None:
                prev_faces.assign(jt.full(prev_faces.shape, -1, dtype=jt.int32))
            return (
                candidate - 1.0e8 * up,
                jt.zeros((n, 3), dtype=jt.float32),
                jt.full((n,), -1, dtype=jt.int64),
                jt.zeros((n, 3), dtype=jt.float32),
                up.broadcast((n, 3)).clone(),
                jt.full((n,), float(max_dist), dtype=jt.float32),
            )

        pts = candidate[active_idx] if n_act < n else candidate
        max_r = jt.full((n_act,), float(max_dist), dtype=jt.float32)
        best_d2 = max_r * max_r
        best_face = jt.full((n_act,), -1, dtype=jt.int32)

        # Tighten search radius using temporal hint if provided
        if prev_faces is not None:
            hint = prev_faces[active_idx] if n_act < n else prev_faces
            valid_hint = bool_and(hint >= 0, hint < self.nf)
            vh_idx = jt.where(valid_hint)[0].int32()
            if int(vh_idx.numel()) > 0:
                hf = hint[vh_idx]
                hp = pts[vh_idx]
                hcl, _ = triangle_closest_point(self._pa[hf], self._pb[hf], self._pc[hf], hp)
                hd2 = vec_norm_sq(hp - hcl)
                hd = jt.sqrt(hd2)
                hr = jt.minimum(float(max_dist), hd * 1.001 + 1.0e-4)
                hr2 = hr * hr
                # Scatter hint radius/face into best_d2 & best_face
                new_d2 = hr2.reindex_reduce("minimum", [n_act], ["@e0(i0)"], extras=[vh_idx])
                improved_h = new_d2 < best_d2
                best_d2 = jt.where(improved_h, new_d2, best_d2)
                best_face = jt.where(
                    improved_h,
                    hf.reindex_reduce("minimum", [n_act], ["@e0(i0)"], extras=[vh_idx]),
                    best_face,
                )

        if self.nf <= 256:
            all_tris = jt.arange(self.nf, dtype=jt.int32)
            best_d2, best_face = self._query_direct_all(pts, best_d2, best_d2, best_face, all_tris)
        else:
            # Compute tight vertex upper bound for points whose search radius is still large
            grid_cap = min(float(max_dist), 0.05)
            need_ub = jt.where(best_d2 > grid_cap * grid_cap)[0].int32()
            if int(need_ub.numel()) > 0:
                ub_r = jt.minimum(float(max_dist), self._nearest_vertex_upper_bound(pts[need_ub]))
                ub_d2 = ub_r * ub_r
                ub_full = ub_d2.reindex_reduce("minimum", [n_act], ["@e0(i0)"], extras=[need_ub])
                best_d2 = jt.minimum(best_d2, ub_full)

            # Use spatial hash for tight points (search_r <= grid_cap) and direct AABB cull for far points
            self._ensure_grid(grid_cap)
            is_near = best_d2 <= (grid_cap * grid_cap * 1.0001)
            near_idx = jt.where(is_near)[0].int32()
            far_idx = jt.where(bool_not(is_near))[0].int32()

            if int(near_idx.numel()) > 0:
                best_d2, best_face = self._query_grid(pts, near_idx, best_d2, best_face)
                if self._large_ids is not None and int(self._large_ids.numel()) > 0:
                    near_d2, near_f = self._query_direct_all(
                        pts[near_idx], best_d2[near_idx], best_d2[near_idx], best_face[near_idx], self._large_ids,
                    )
                    imp = near_d2 < best_d2[near_idx]
                    upd = jt.where(imp)[0]
                    if int(upd.numel()) > 0:
                        u_q = near_idx[upd]
                        best_d2 = jt.minimum(
                            best_d2,
                            near_d2[upd].reindex_reduce("minimum", [n_act], ["@e0(i0)"], extras=[u_q]),
                        )
                        f_red = near_f[upd].reindex_reduce("minimum", [n_act], ["@e0(i0)"], extras=[u_q])
                        mask_u = jt.ones((int(upd.numel()),), dtype=jt.int32).reindex_reduce(
                            "add", [n_act], ["@e0(i0)"], extras=[u_q],
                        ) > 0
                        best_face = jt.where(mask_u, f_red, best_face)

            if int(far_idx.numel()) > 0:
                all_tris = jt.arange(self.nf, dtype=jt.int32)
                far_d2, far_f = self._query_direct_all(
                    pts[far_idx], best_d2[far_idx], best_d2[far_idx], best_face[far_idx], all_tris,
                )
                imp = far_f >= 0
                upd = jt.where(imp)[0]
                if int(upd.numel()) > 0:
                    u_q = far_idx[upd]
                    best_d2 = jt.minimum(
                        best_d2,
                        far_d2[upd].reindex_reduce("minimum", [n_act], ["@e0(i0)"], extras=[u_q]),
                    )
                    f_red = far_f[upd].reindex_reduce("minimum", [n_act], ["@e0(i0)"], extras=[u_q])
                    mask_u = jt.ones((int(upd.numel()),), dtype=jt.int32).reindex_reduce(
                        "add", [n_act], ["@e0(i0)"], extras=[u_q],
                    ) > 0
                    best_face = jt.where(mask_u, f_red, best_face)

        # Compute final closest point, barycentric, angle-weighted pseudo-normal sign, outward normal, motion, clearance
        found = best_face >= 0
        safe_face = jt.maximum(best_face, 0)
        fa = self.faces[safe_face, 0]
        fb = self.faces[safe_face, 1]
        fc = self.faces[safe_face, 2]
        pa = body_next[fa]
        pb = body_next[fb]
        pc = body_next[fc]
        closest, bary = triangle_closest_point(pa, pb, pc, pts)

        u = bary[:, 0]
        v = bary[:, 1]
        w = bary[:, 2]
        eps_b = 1.0e-5
        # Select feature pseudo-normal (vertex > edge > face)
        pseudo_n = self._face_normals[safe_face]
        e_n = self._edge_normals[safe_face]  # (n_act, 3, 3)
        pseudo_n = jt.where((w < eps_b).unsqueeze(-1), e_n[:, 0], pseudo_n)
        pseudo_n = jt.where((u < eps_b).unsqueeze(-1), e_n[:, 1], pseudo_n)
        pseudo_n = jt.where((v < eps_b).unsqueeze(-1), e_n[:, 2], pseudo_n)
        pseudo_n = jt.where((u > 1.0 - eps_b).unsqueeze(-1), self._vertex_normals[fa], pseudo_n)
        pseudo_n = jt.where((v > 1.0 - eps_b).unsqueeze(-1), self._vertex_normals[fb], pseudo_n)
        pseudo_n = jt.where((w > 1.0 - eps_b).unsqueeze(-1), self._vertex_normals[fc], pseudo_n)

        relative = pts - closest
        length = vec_norm(relative)
        sign = jt.where(vec_dot(relative, pseudo_n) >= 0.0, 1.0, -1.0)
        face_n = self._face_normals[safe_face]
        normal = jt.where(
            (length > 1.0e-7).unsqueeze(-1),
            sign.unsqueeze(-1) * (relative / jt.maximum(length.unsqueeze(-1), 1.0e-30)),
            face_n,
        )
        motion = (
            (pa - body_current[fa]) * u.unsqueeze(-1)
            + (pb - body_current[fb]) * v.unsqueeze(-1)
            + (pc - body_current[fc]) * w.unsqueeze(-1)
        )
        clearance = sign * length

        # Check final distance against max_dist
        found = bool_and(found, length <= float(max_dist))
        default_pt = pts - 1.0e8 * up
        closest = jt.where(found.unsqueeze(-1), closest, default_pt)
        motion = jt.where(found.unsqueeze(-1), motion, jt.zeros_like(motion))
        face_out = jt.where(found, best_face.int64(), jt.full((n_act,), -1, dtype=jt.int64))
        bary = jt.where(found.unsqueeze(-1), bary, jt.zeros_like(bary))
        normal = jt.where(found.unsqueeze(-1), normal, up.broadcast((n_act, 3)))
        clearance = jt.where(found, clearance, jt.full((n_act,), float(max_dist), dtype=jt.float32))

        if n_act == n:
            if prev_faces is not None:
                prev_faces.assign(jt.where(found, best_face, jt.full((n,), -1, dtype=jt.int32)))
            return closest, motion, face_out, bary, normal, clearance

        # Scatter back into full length-n arrays
        full_pt = (candidate - 1.0e8 * up).clone()
        full_mot = jt.zeros((n, 3), dtype=jt.float32)
        full_face = jt.full((n,), -1, dtype=jt.int64)
        full_bary = jt.zeros((n, 3), dtype=jt.float32)
        full_norm = up.broadcast((n, 3)).clone()
        full_clr = jt.full((n,), float(max_dist), dtype=jt.float32)
        full_pt[active_idx] = closest
        full_mot[active_idx] = motion
        full_face[active_idx] = face_out
        full_bary[active_idx] = bary
        full_norm[active_idx] = normal
        full_clr[active_idx] = clearance
        if prev_faces is not None:
            pf_new = jt.full((n,), -1, dtype=jt.int32)
            pf_new[active_idx] = jt.where(found, best_face, jt.full((n_act,), -1, dtype=jt.int32))
            prev_faces.assign(pf_new)
        return full_pt, full_mot, full_face, full_bary, full_norm, full_clr


class BodyContactQuery:
    """Closest-point body contact queries across single or multi-component collider meshes."""

    def __init__(self, body_faces: jt.Var):
        faces_np = to_numpy(body_faces).astype(np.int32)
        self.faces = as_var(faces_np, jt.int32)
        self._full_mesh = _BodyComponentMesh(faces_np) if len(faces_np) else None
        comp_faces_list = _split_components_np(faces_np)
        if len(comp_faces_list) <= 1:
            self.components = [self.faces] if len(faces_np) else []
            self._comp_meshes = [self._full_mesh] if self._full_mesh is not None else []
        else:
            self.components = [as_var(c, jt.int32) for c in comp_faces_list]
            self._comp_meshes = [_BodyComponentMesh(c) for c in comp_faces_list]

    def reset_mesh(self):
        if self._full_mesh is not None:
            self._full_mesh.reset()
        for m in self._comp_meshes:
            m.reset()

    def refit(self, body: jt.Var, *, update_bounds: bool = True):
        _ = update_bounds
        if self._full_mesh is not None:
            self._full_mesh.refit(body)
        if len(self._comp_meshes) > 1:
            for m in self._comp_meshes:
                m.refit(body)

    def allocate_planes(self, num_verts: int) -> ContactPlanes:
        count = max(len(self.components), 1)
        shape = (num_verts, count, 3)
        return ContactPlanes(
            jt.zeros(shape, dtype=jt.float32),
            jt.zeros(shape, dtype=jt.float32),
            jt.zeros(shape, dtype=jt.float32),
        )

    def query(
        self,
        candidate: jt.Var,
        body_next: jt.Var,
        body_current: jt.Var | None = None,
        *,
        max_dist: float = 1.0e8,
    ) -> BodyContact:
        body_current = body_next if body_current is None else body_current
        self.refit(body_next)
        if self._full_mesh is None:
            n = int(candidate.shape[0])
            up = jt.array([0.0, 1.0, 0.0], dtype=jt.float32).reshape(1, 3)
            return BodyContact.single(
                candidate - 1.0e8 * up,
                jt.zeros((n, 3), dtype=jt.float32),
                jt.full((n,), -1, dtype=jt.int64),
                jt.zeros((n, 3), dtype=jt.float32),
                up.broadcast((n, 3)).clone(),
                jt.full((n,), float(max_dist), dtype=jt.float32),
            )
        pts, mot, fids, bary, norms, clr = self._full_mesh.query(
            candidate, body_next, body_current, max_dist=max_dist,
        )
        if len(self._comp_meshes) == 1:
            return BodyContact.single(pts, mot, fids, bary, norms, clr)
        c_pts, c_mot, c_norms = [], [], []
        for mesh in self._comp_meshes:
            p, m, _, _, nrm, _ = mesh.query(candidate, body_next, body_current, max_dist=max_dist)
            c_pts.append(p)
            c_mot.append(m)
            c_norms.append(nrm)
        return BodyContact(
            pts, mot, fids, bary, norms, clr,
            jt.stack(c_pts, dim=1),
            jt.stack(c_mot, dim=1),
            jt.stack(c_norms, dim=1),
        )

    def query_into(
        self,
        candidate: jt.Var,
        body_next: jt.Var,
        body_current: jt.Var,
        out: ContactPlanes,
        *,
        max_dist: float = 1.0e8,
        cull_radius: float = 0.0,
        prev_faces: jt.Var | None = None,
        refit: bool = True,
    ) -> ContactPlanes:
        if refit:
            self.refit(body_next)
        if len(self._comp_meshes) == 0:
            return out
        if len(self._comp_meshes) == 1:
            p, m, _, _, nrm, _ = self._comp_meshes[0].query(
                candidate, body_next, body_current,
                max_dist=max_dist, cull_radius=cull_radius, prev_faces=prev_faces,
            )
            out.collision_points.assign(p.unsqueeze(1))
            out.collision_displacement.assign(m.unsqueeze(1))
            out.collision_normals.assign(nrm.unsqueeze(1))
            return out

        c_pts, c_mot, c_norms = [], [], []
        for c_idx, mesh in enumerate(self._comp_meshes):
            pf_c = prev_faces[:, c_idx] if prev_faces is not None else None
            p, m, _, _, nrm, _ = mesh.query(
                candidate, body_next, body_current,
                max_dist=max_dist, cull_radius=cull_radius, prev_faces=pf_c,
            )
            if prev_faces is not None and pf_c is not None:
                prev_faces[:, c_idx] = pf_c
            c_pts.append(p)
            c_mot.append(m)
            c_norms.append(nrm)
        out.collision_points.assign(jt.stack(c_pts, dim=1))
        out.collision_displacement.assign(jt.stack(c_mot, dim=1))
        out.collision_normals.assign(jt.stack(c_norms, dim=1))
        return out
