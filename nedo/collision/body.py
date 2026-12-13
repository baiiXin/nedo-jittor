# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

import jittor as jt
import numpy as np
from trimesh.geometry import faces_to_edges
from trimesh.graph import connected_component_labels

from ..backend import is_acl, record_host_op, use_native, use_optimized
from ..backends.ascend import ascendc_body_reduce
from ..ops import (
    StaticGatherScatter,
    as_var,
    bool_and,
    bool_or,
    expand_slots,
    safe_max,
    scatter_add_vec3,
    to_numpy,
    vec_cross,
    vec_dot,
    vec_norm,
    vec_norm_sq,
    vec_normalize,
)
from ..state import BodyContact, ContactPlanes

_TINY_MESH_FACES = 32
_MAX_PAD_DEGREE = 48
_UP_VEC: jt.Var | None = None


def _up_vec() -> jt.Var:
    global _UP_VEC
    if _UP_VEC is None:
        _UP_VEC = jt.array([0.0, 1.0, 0.0], dtype=jt.float32).reshape(1, 3)
    return _UP_VEC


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

    p01, t01, d01 = _point_segment_closest(p, a, b)
    p12, t12, d12 = _point_segment_closest(p, b, c)
    p20, t20, d20 = _point_segment_closest(p, c, a)

    zeros = jt.zeros_like(t01)
    b01 = jt.stack((1.0 - t01, t01, zeros), dim=-1)
    b12 = jt.stack((zeros, 1.0 - t12, t12), dim=-1)
    b20 = jt.stack((t20, zeros, 1.0 - t20), dim=-1)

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


def _split_components_np(faces_np: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    if len(faces_np) == 0:
        return []
    vertex_labels = connected_component_labels(faces_to_edges(faces_np))
    groups: dict[int, list[int]] = {}
    for index, label in enumerate(vertex_labels[faces_np[:, 0]]):
        groups.setdefault(int(label), []).append(index)
    if len(groups) == 1:
        return [(faces_np, np.arange(len(faces_np), dtype=np.int64))]
    out = []
    for indices in groups.values():
        idx_arr = np.asarray(indices, dtype=np.int64)
        out.append((faces_np[idx_arr], idx_arr))
    return out


def _build_edge_adjacency_np(faces_np: np.ndarray) -> np.ndarray:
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

    def __init__(self, faces_np: np.ndarray, global_face_ids: np.ndarray | None = None):
        self.faces_np = faces_np.astype(np.int32, copy=False)
        self.nf = int(len(self.faces_np))
        self.faces = as_var(self.faces_np, jt.int32)
        self.global_face_ids = (
            as_var(global_face_ids.astype(np.int64, copy=False), jt.int64)
            if global_face_ids is not None else None
        )

        active_verts_np = np.unique(self.faces_np).astype(np.int32)
        self.active_verts = as_var(active_verts_np, jt.int32)
        self.n_active = int(len(active_verts_np))
        self.max_vert = int(active_verts_np.max()) + 1 if self.n_active > 0 else 0

        self._local_faces = None
        self._pad_faces = None
        self._pad_faces_safe = None
        self._pad_faces_ext = None
        self._v_starts = None
        self._v_counts = None
        self._v_faces = None
        if self.nf > 0 and self.n_active > 0:
            g2l = np.full(self.max_vert, -1, dtype=np.int32)
            g2l[active_verts_np] = np.arange(self.n_active, dtype=np.int32)
            lf_np = g2l[self.faces_np]  # (nf, 3)
            self._local_faces = as_var(lf_np, jt.int32)

            v_flat = lf_np.reshape(-1)
            f_flat = np.repeat(np.arange(self.nf, dtype=np.int32), 3)
            order = np.argsort(v_flat, kind="stable")
            v_faces_np = f_flat[order]
            counts = np.bincount(v_flat, minlength=self.n_active).astype(np.int32)
            v_ends_np = np.cumsum(counts, dtype=np.int32)
            v_starts_np = v_ends_np - counts
            max_deg = int(counts.max())
            if max_deg <= _MAX_PAD_DEGREE:
                pad = np.full((self.n_active, max_deg), -1, dtype=np.int32)
                for vi in range(self.n_active):
                    c = counts[vi]
                    pad[vi, :c] = v_faces_np[v_starts_np[vi]:v_ends_np[vi]]
                self._pad_faces = as_var(pad, jt.int32)
                self._pad_faces_safe = as_var(np.where(pad >= 0, pad, self.nf).astype(np.int32), jt.int32)
                pad_ext = np.vstack([pad, np.full((1, max_deg), -1, dtype=np.int32)])
                self._pad_faces_ext = as_var(pad_ext, jt.int32)
            else:
                self._v_starts = as_var(v_starts_np, jt.int32)
                self._v_counts = as_var(counts, jt.int32)
                self._v_faces = as_var(v_faces_np, jt.int32)

        opp_np = _build_edge_adjacency_np(self.faces_np)
        self.opp_face = as_var(opp_np, jt.int32)
        self.has_opp = as_var(opp_np >= 0, jt.bool)
        self._vn_scatter = StaticGatherScatter(self.faces_np.ravel(), self.max_vert)

        self._body = None
        self._pa = None
        self._pb = None
        self._pc = None
        self._tri_lo = None
        self._tri_hi = None
        self._bound_lo = None
        self._bound_hi = None
        self._face_normals = None
        self._vertex_normals = None
        self._edge_normals = None
        self._active_pos = None
        self._v_origin = None
        self._v_nsq = None
        self._v_c_t = None
        self._v_pad_tol = None
        self._normals_ready = False

    def reset(self):
        self._body = None
        self._normals_ready = False

    def refit_bounds(self, body: jt.Var):
        self._body = body
        self._normals_ready = False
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
        self._bound_lo = tri_lo.min(dim=0)
        self._bound_hi = tri_hi.max(dim=0)

    def _ensure_refit_full(self):
        if self._normals_ready:
            return
        body = self._body
        f0 = self.faces[:, 0]
        f1 = self.faces[:, 1]
        f2 = self.faces[:, 2]
        pa, pb, pc = self._pa, self._pb, self._pc

        active_pos = body[self.active_verts]
        self._active_pos = active_pos
        v_origin = active_pos.mean(dim=0, keepdims=True)
        v_c = active_pos - v_origin
        v_nsq = vec_norm_sq(v_c)
        self._v_origin = v_origin
        self._v_nsq = v_nsq
        self._v_c_t = v_c.transpose(1, 0)

        ab = pb - pa
        ac = pc - pa
        bc = pc - pb
        fn = vec_normalize(vec_cross(ab, ac))
        self._face_normals = fn

        # Pre-fold per-vertex barycentric padding + GEMM tolerance (conservative on ACL HF32 Cube)
        if self._local_faces is not None:
            l2_face = jt.maximum(vec_norm_sq(ab), jt.maximum(vec_norm_sq(ac), vec_norm_sq(bc))) * (1.0 / 3.0)
            if self._pad_faces_safe is not None and (is_acl() or use_native()):
                l2_pad = jt.concat((l2_face, jt.zeros((1,), dtype=jt.float32)), dim=0)
                v_pad_sq = l2_pad[self._pad_faces_safe].max(dim=1)
                tol = 6.0e-4 if is_acl() else 1.0e-5
                bias = 6.0e-4 if is_acl() else 1.1e-5
                self._v_pad_tol = v_pad_sq + v_nsq * tol + bias
            elif is_acl():
                record_host_op("body_vpad_max")
                l2_np = to_numpy(l2_face).astype(np.float32, copy=False)
                lf_np = to_numpy(self._local_faces).astype(np.int64, copy=False)
                v_pad_np = np.zeros((self.n_active,), dtype=np.float32)
                np.maximum.at(v_pad_np, lf_np.ravel(), np.repeat(l2_np, 3))
                v_pad_sq = as_var(v_pad_np, jt.float32)
                self._v_pad_tol = v_pad_sq + v_nsq * 6.0e-4 + 6.0e-4
            else:
                lf_flat = self._local_faces.reshape(-1)
                l2_rep = l2_face.unsqueeze(1).broadcast((self.nf, 3)).reshape(-1)
                v_pad_sq = l2_rep.reindex_reduce(
                    "maximum", [self.n_active], ["@e0(i0)"], extras=[lf_flat],
                )
                self._v_pad_tol = v_pad_sq + v_nsq * 1.0e-5 + 1.1e-5

        ang0 = _angle_between(ab, ac).unsqueeze(-1)
        ang1 = _angle_between(-ab, bc).unsqueeze(-1)
        ang2 = _angle_between(-ac, -bc).unsqueeze(-1)
        n_v = max(int(body.shape[0]), self.max_vert)
        vn_raw = self._vn_scatter.scatter_add_vec3(
            jt.stack((fn * ang0, fn * ang1, fn * ang2), dim=1)
        )
        if n_v > self.max_vert:
            vn_raw = jt.concat((vn_raw, jt.zeros((n_v - self.max_vert, 3), dtype=jt.float32)), dim=0)
        self._vertex_normals = vec_normalize(vn_raw)

        opp_clamped = jt.maximum(self.opp_face, 0)
        opp_fn = fn[opp_clamped]
        en_raw = jt.where(
            self.has_opp.unsqueeze(-1),
            fn.unsqueeze(1) + opp_fn,
            fn.unsqueeze(1),
        )
        self._edge_normals = vec_normalize(en_raw)
        self._normals_ready = True

    def refit(self, body: jt.Var):
        self.refit_bounds(body)
        self._ensure_refit_full()

    def _reduce_candidates(
        self,
        pts: jt.Var,
        q_idx: jt.Var,
        tri_idx: jt.Var,
        n_pts: int,
        best_d2: jt.Var,
        best_face: jt.Var,
        cull_d2: jt.Var | None = None,
    ):
        if int(q_idx.numel()) == 0:
            return best_d2, best_face

        p_c = pts[q_idx]
        t_lo = self._tri_lo[tri_idx]
        t_hi = self._tri_hi[tri_idx]
        dx = jt.maximum(0.0, jt.maximum(t_lo[:, 0] - p_c[:, 0], p_c[:, 0] - t_hi[:, 0]))
        dy = jt.maximum(0.0, jt.maximum(t_lo[:, 1] - p_c[:, 1], p_c[:, 1] - t_hi[:, 1]))
        dz = jt.maximum(0.0, jt.maximum(t_lo[:, 2] - p_c[:, 2], p_c[:, 2] - t_hi[:, 2]))
        box_d2 = dx * dx + dy * dy + dz * dz
        ref_d2 = best_d2 if cull_d2 is None else cull_d2
        keep = jt.where(box_d2 <= ref_d2[q_idx])[0]
        if int(keep.numel()) == 0:
            return best_d2, best_face

        q_k = q_idx[keep]
        t_k = tri_idx[keep]
        p_k = p_c[keep]
        cl, _ = triangle_closest_point(self._pa[t_k], self._pb[t_k], self._pc[t_k], p_k)
        d2 = vec_norm_sq(p_k - cl)

        if is_acl():
            if use_native():
                asc_res = ascendc_body_reduce(q_k, t_k, d2, best_d2, best_face)
                if asc_res is not None:
                    return asc_res
            record_host_op("body_reduce_min")
            q_np = to_numpy(q_k).astype(np.int64, copy=False)
            t_np = to_numpy(t_k).astype(np.int32, copy=False)
            d2_np = to_numpy(d2).astype(np.float32, copy=False)
            bd2_np = to_numpy(best_d2).astype(np.float32, copy=True)
            bf_np = to_numpy(best_face).astype(np.int32, copy=True)
            min_d2_np = np.full((n_pts,), np.float32(1.0e32), dtype=np.float32)
            np.minimum.at(min_d2_np, q_np, d2_np)
            improved_np = (min_d2_np < 1.0e30) & ((bf_np < 0) | (min_d2_np < bd2_np))
            new_bd2_np = np.where(improved_np, min_d2_np, bd2_np)
            is_win_np = (d2_np <= new_bd2_np[q_np] * np.float32(1.0 + 1e-6) + np.float32(1e-12)) & improved_np[q_np]
            if np.any(is_win_np):
                win_face_np = np.full((n_pts,), np.int32(2147483647), dtype=np.int32)
                np.minimum.at(win_face_np, q_np[is_win_np], t_np[is_win_np])
                bf_np = np.where(improved_np, win_face_np, bf_np)
            return as_var(new_bd2_np, jt.float32), as_var(bf_np, jt.int32)

        min_d2 = d2.reindex_reduce("minimum", [n_pts], ["@e0(i0)"], extras=[q_k])
        has_hit = min_d2 < 1.0e30
        improved = bool_and(has_hit, bool_or(best_face < 0, min_d2 < best_d2))
        new_best_d2 = jt.where(improved, min_d2, best_d2)

        is_win = bool_and(d2 <= new_best_d2[q_k] * (1.0 + 1e-6) + 1e-12, improved[q_k])
        win_idx = jt.where(is_win)[0]
        if int(win_idx.numel()) > 0:
            wq = q_k[win_idx]
            wt = t_k[win_idx]
            win_face = wt.reindex_reduce("minimum", [n_pts], ["@e0(i0)"], extras=[wq])
            best_face = jt.where(improved, win_face, best_face)
        return new_best_d2, best_face

    def _query_tiny(self, pts: jt.Var, best_d2: jt.Var, best_face: jt.Var):
        n_pts = int(pts.shape[0])
        nf = self.nf
        chunk = max(1, min(n_pts, (2_000_000 if jt.flags.use_cuda else 200_000) // max(nf, 1)))
        pa = self._pa.unsqueeze(0)  # (1, nf, 3)
        pb = self._pb.unsqueeze(0)
        pc = self._pc.unsqueeze(0)
        d2_parts = []
        f_parts = []
        for s in range(0, n_pts, chunk):
            e = min(s + chunk, n_pts)
            p = pts[s:e].unsqueeze(1)  # (B, 1, 3)
            cl, _ = triangle_closest_point(pa, pb, pc, p)
            d2 = vec_norm_sq(p - cl)  # (B, nf)
            min_f, min_d2 = jt.argmin(d2, dim=1)
            d2_parts.append(min_d2)
            f_parts.append(min_f.int32())
        all_d2 = d2_parts[0] if len(d2_parts) == 1 else jt.concat(d2_parts, dim=0)
        all_f = f_parts[0] if len(f_parts) == 1 else jt.concat(f_parts, dim=0)
        improved = all_d2 <= best_d2
        return jt.where(improved, all_d2, best_d2), jt.where(improved, all_f, best_face)

    def _expand_and_reduce_vertex_hits(
        self,
        pts: jt.Var,
        hq: jt.Var,
        hv: jt.Var,
        n_pts: int,
        best_d2: jt.Var,
        best_face: jt.Var,
        cull_d2: jt.Var,
    ):
        if int(hq.numel()) == 0:
            return best_d2, best_face

        if self._pad_faces is not None:
            pf = self._pad_faces[hv]  # (H, D)
            q_rep = hq.unsqueeze(1).broadcast(pf.shape).reshape(-1)
            f_flat = pf.reshape(-1)
            valid = jt.where(f_flat >= 0)[0]
            if int(valid.numel()) == 0:
                return best_d2, best_face
            return self._reduce_candidates(
                pts, q_rep[valid], f_flat[valid], n_pts, best_d2, best_face, cull_d2=cull_d2,
            )

        b_starts = self._v_starts[hv]
        b_counts = self._v_counts[hv]
        cum_all = jt.cumsum(b_counts, dim=0)
        total_all = int(cum_all[-1].item())
        if total_all == 0:
            return best_d2, best_face

        budget = 8_000_000 if jt.flags.use_cuda else 1_000_000
        if total_all <= budget:
            slot, local = expand_slots(b_counts, cum_all, total_all)
            tri_idx = self._v_faces[b_starts[slot] + local]
            q_idx = hq[slot]
            return self._reduce_candidates(
                pts, q_idx, tri_idx, n_pts, best_d2, best_face, cull_d2=cull_d2,
            )

        counts_np = to_numpy(b_counts)
        cs_np = np.cumsum(counts_np, dtype=np.int64)
        s0 = 0
        base = 0
        n_h = len(counts_np)
        while s0 < n_h:
            s1 = int(np.searchsorted(cs_np, base + budget, side="right"))
            if s1 <= s0:
                s1 = s0 + 1
            batch_total = int(cs_np[s1 - 1]) - base
            sub_s = b_starts[s0:s1]
            sub_c = b_counts[s0:s1]
            sub_q = hq[s0:s1]
            cum = jt.cumsum(sub_c, dim=0)
            slot, local = expand_slots(sub_c, cum, batch_total)
            tri_idx = self._v_faces[sub_s[slot] + local]
            q_idx = sub_q[slot]
            best_d2, best_face = self._reduce_candidates(
                pts, q_idx, tri_idx, n_pts, best_d2, best_face, cull_d2=cull_d2,
            )
            base = int(cs_np[s1 - 1])
            s0 = s1
        return best_d2, best_face

    def _query_vertex_ball_dense2d(self, pts: jt.Var, best_d2: jt.Var, best_face: jt.Var):
        n_pts = int(pts.shape[0])
        v_pos = self._active_pos
        v_origin = self._v_origin
        v_nsq = self._v_nsq
        v_c_t = self._v_c_t
        v_pad_tol = self._v_pad_tol
        max_deg = int(self._pad_faces_ext.shape[1])
        col_idx = jt.arange(self.n_active, dtype=jt.int32).unsqueeze(0)

        pair_budget = 16_000_000 if jt.flags.use_cuda else 2_000_000
        chunk = max(1, min(n_pts, pair_budget // max(self.n_active, 1)))
        gemm_tol = 6.0e-4 if is_acl() else 1.0e-5

        d2_chunks = []
        bf_chunks = []
        fallback_q = []
        fallback_v = []
        cull_parts = []

        for s in range(0, n_pts, chunk):
            e = min(s + chunk, n_pts)
            b_len = e - s
            p = pts[s:e]
            p_c = p - v_origin
            p_nsq = vec_norm_sq(p_c).unsqueeze(1)
            dist_sq = p_nsq + v_nsq.unsqueeze(0) - 2.0 * jt.matmul(p_c, v_c_t)
            min_idx, _ = jt.argmin(dist_sq, dim=1)
            exact_d2 = vec_norm_sq(p - v_pos[min_idx])

            cur_bd2 = best_d2[s:e]
            cur_bf = best_face[s:e]
            bound_d2 = jt.minimum(cur_bd2, exact_d2)
            cull_chunk = bound_d2 * 1.001 + 1.0e-6
            cull_parts.append(cull_chunk)

            hit_mask = dist_sq <= (bound_d2.unsqueeze(1) + p_nsq * gemm_tol + v_pad_tol.unsqueeze(0))
            row_counts = hit_mask.int32().sum(dim=1)
            max_m = int(safe_max(row_counts).item())
            if max_m == 0:
                d2_chunks.append(cur_bd2)
                bf_chunks.append(cur_bf)
                continue
            if max_m > 16:
                hb, hv = jt.where(hit_mask)
                if int(hb.numel()) > 0:
                    fallback_q.append(hb.int32() + s)
                    fallback_v.append(hv.int32())
                d2_chunks.append(cur_bd2)
                bf_chunks.append(cur_bf)
                continue

            act = jt.where(row_counts > 0)[0].int32()
            n_act_rows = int(act.numel())
            sub_work = jt.where(hit_mask[act], dist_sq[act], 1.0e30)
            top_v_list = []
            for step_m in range(max_m):
                vi, vd = jt.argmin(sub_work, dim=1)
                vi_i32 = vi.int32()
                top_v_list.append(jt.where(vd < 1.0e29, vi_i32, self.n_active))
                if step_m + 1 < max_m:
                    sub_work = jt.where(col_idx == vi_i32.unsqueeze(1), 1.0e30, sub_work)
            top_v = top_v_list[0].unsqueeze(1) if max_m == 1 else jt.stack(top_v_list, dim=1)
            k_cand = max_m * max_deg
            cand_tris = self._pad_faces_ext[top_v].reshape(n_act_rows, k_cand)

            sub_chunk = max(1, 500_000 // max(k_cand, 1))
            if n_act_rows < b_len or n_act_rows > sub_chunk:
                cur_bd2 = cur_bd2.clone()
                cur_bf = cur_bf.clone()

            for r0 in range(0, n_act_rows, sub_chunk):
                r1 = min(r0 + sub_chunk, n_act_rows)
                rows = act[r0:r1]
                ct = cand_tris[r0:r1]
                valid_t = ct >= 0
                safe_t = jt.maximum(ct, 0)
                p_sub = p[rows].unsqueeze(1)
                t_lo = self._tri_lo[safe_t]
                t_hi = self._tri_hi[safe_t]
                dx = jt.maximum(0.0, jt.maximum(t_lo[..., 0] - p_sub[..., 0], p_sub[..., 0] - t_hi[..., 0]))
                dy = jt.maximum(0.0, jt.maximum(t_lo[..., 1] - p_sub[..., 1], p_sub[..., 1] - t_hi[..., 1]))
                dz = jt.maximum(0.0, jt.maximum(t_lo[..., 2] - p_sub[..., 2], p_sub[..., 2] - t_hi[..., 2]))
                keep_2d = bool_and(valid_t, dx * dx + dy * dy + dz * dz <= cull_chunk[rows].unsqueeze(1))

                cl, _ = triangle_closest_point(self._pa[safe_t], self._pb[safe_t], self._pc[safe_t], p_sub)
                d2_2d = jt.where(keep_2d, vec_norm_sq(p_sub - cl), 1.0e32)
                min_d2 = d2_2d.min(dim=1)
                rb_d2 = cur_bd2[rows]
                rb_f = cur_bf[rows]
                improved = bool_and(min_d2 < 1.0e30, bool_or(rb_f < 0, min_d2 < rb_d2))
                new_bd2 = jt.where(improved, min_d2, rb_d2)
                is_win = bool_and(keep_2d, d2_2d <= new_bd2.unsqueeze(1) * (1.0 + 1e-6) + 1e-12)
                if self.nf < 16_000_000:
                    win_face = jt.where(is_win, ct.float32(), 1.0e30).min(dim=1).int32()
                else:
                    win_face = jt.where(is_win, ct, 2147483647).min(dim=1)
                new_bf = jt.where(improved, win_face, rb_f)
                if n_act_rows == b_len and n_act_rows <= sub_chunk:
                    cur_bd2 = new_bd2
                    cur_bf = new_bf
                else:
                    cur_bd2[rows] = new_bd2
                    cur_bf[rows] = new_bf

            d2_chunks.append(cur_bd2)
            bf_chunks.append(cur_bf)

        out_d2 = d2_chunks[0] if len(d2_chunks) == 1 else jt.concat(d2_chunks, dim=0)
        out_bf = bf_chunks[0] if len(bf_chunks) == 1 else jt.concat(bf_chunks, dim=0)
        if fallback_q:
            hq = fallback_q[0] if len(fallback_q) == 1 else jt.concat(fallback_q, dim=0)
            hv = fallback_v[0] if len(fallback_v) == 1 else jt.concat(fallback_v, dim=0)
            cull_d2 = cull_parts[0] if len(cull_parts) == 1 else jt.concat(cull_parts, dim=0)
            return self._expand_and_reduce_vertex_hits(pts, hq, hv, n_pts, out_d2, out_bf, cull_d2)
        return out_d2, out_bf

    def _query_vertex_ball(self, pts: jt.Var, best_d2: jt.Var, best_face: jt.Var):
        if use_native() and self._pad_faces_ext is not None:
            return self._query_vertex_ball_dense2d(pts, best_d2, best_face)
        n_pts = int(pts.shape[0])
        v_pos = self._active_pos
        v_origin = self._v_origin
        v_nsq = self._v_nsq
        v_c_t = self._v_c_t
        v_pad_tol = self._v_pad_tol

        pair_budget = 32_000_000 if jt.flags.use_cuda else 2_000_000
        chunk = max(1, min(n_pts, pair_budget // max(self.n_active, 1)))

        q_hits = []
        v_hits = []
        cull_parts = []
        for s in range(0, n_pts, chunk):
            e = min(s + chunk, n_pts)
            p = pts[s:e]
            p_c = p - v_origin
            p_nsq = vec_norm_sq(p_c).unsqueeze(1)
            dist_sq = p_nsq + v_nsq.unsqueeze(0) - 2.0 * jt.matmul(p_c, v_c_t)
            min_idx, _ = jt.argmin(dist_sq, dim=1)
            exact_d2 = vec_norm_sq(p - v_pos[min_idx])

            bound_d2 = jt.minimum(best_d2[s:e], exact_d2)
            cull_parts.append(bound_d2 * 1.001 + 1.0e-6)

            gemm_tol = 6.0e-4 if is_acl() else 1.0e-5
            row_thresh = bound_d2.unsqueeze(1) + p_nsq * gemm_tol
            hb, hv = jt.where(dist_sq <= row_thresh + v_pad_tol.unsqueeze(0))
            if int(hb.numel()) > 0:
                q_hits.append(hb.int32() + s)
                v_hits.append(hv.int32())

        if not q_hits:
            return best_d2, best_face
        hq = q_hits[0] if len(q_hits) == 1 else jt.concat(q_hits, dim=0)
        hv = v_hits[0] if len(v_hits) == 1 else jt.concat(v_hits, dim=0)
        cull_d2 = cull_parts[0] if len(cull_parts) == 1 else jt.concat(cull_parts, dim=0)
        return self._expand_and_reduce_vertex_hits(pts, hq, hv, n_pts, best_d2, best_face, cull_d2)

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
        n = int(candidate.shape[0])
        up = _up_vec()
        if n == 0 or self.nf == 0:
            return (
                candidate - 1.0e8 * up,
                jt.zeros((n, 3), dtype=jt.float32),
                jt.full((n,), -1, dtype=jt.int64),
                jt.zeros((n, 3), dtype=jt.float32),
                up.broadcast((n, 3)).clone(),
                jt.full((n,), float(max_dist), dtype=jt.float32),
            )

        cull_radius = cull_radius if use_optimized() else 0.0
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

        self._ensure_refit_full()

        pts = candidate[active_idx] if n_act < n else candidate
        max_r = jt.full((n_act,), float(max_dist), dtype=jt.float32)
        best_d2 = max_r * max_r
        best_face = jt.full((n_act,), -1, dtype=jt.int32)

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
                imp_h = hr2 < best_d2[vh_idx]
                best_d2 = best_d2.clone()
                best_face = best_face.clone()
                best_d2[vh_idx] = jt.where(imp_h, hr2, best_d2[vh_idx])
                best_face[vh_idx] = jt.where(imp_h, hf, best_face[vh_idx])

        if self.nf <= _TINY_MESH_FACES or not use_optimized():
            best_d2, best_face = self._query_tiny(pts, best_d2, best_face)
        else:
            best_d2, best_face = self._query_vertex_ball(pts, best_d2, best_face)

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
    """Closest-point and signed-distance body contact queries."""

    def __init__(self, body_faces: jt.Var):
        faces_np = to_numpy(body_faces).astype(np.int32)
        self.faces = as_var(faces_np, jt.int32)
        comp_list = _split_components_np(faces_np)
        if len(comp_list) == 0:
            self.components = []
            self._comp_meshes = []
            self._full_mesh = None
        elif len(comp_list) == 1:
            self.components = [self.faces]
            self._full_mesh = _BodyComponentMesh(faces_np)
            self._comp_meshes = [self._full_mesh]
        else:
            self.components = [as_var(c_faces, jt.int32) for c_faces, _ in comp_list]
            self._comp_meshes = [_BodyComponentMesh(c_faces, g_ids) for c_faces, g_ids in comp_list]
            self._full_mesh = None

    def reset_mesh(self):
        for m in self._comp_meshes:
            m.reset()

    def refit(self, body: jt.Var, *, update_bounds: bool = True):
        _ = update_bounds
        for m in self._comp_meshes:
            m.refit_bounds(body)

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
        cull_radius: float = 0.0,
    ) -> BodyContact:
        body_current = body_next if body_current is None else body_current
        self.refit(body_next)
        n = int(candidate.shape[0])
        if len(self._comp_meshes) == 0:
            up = _up_vec()
            return BodyContact.single(
                candidate - 1.0e8 * up,
                jt.zeros((n, 3), dtype=jt.float32),
                jt.full((n,), -1, dtype=jt.int64),
                jt.zeros((n, 3), dtype=jt.float32),
                up.broadcast((n, 3)).clone(),
                jt.full((n,), float(max_dist), dtype=jt.float32),
            )
        if len(self._comp_meshes) == 1:
            pts, mot, fids, bary, norms, clr = self._comp_meshes[0].query(
                candidate, body_next, body_current, max_dist=max_dist, cull_radius=cull_radius,
            )
            return BodyContact.single(pts, mot, fids, bary, norms, clr)

        c_pts, c_mot, c_fids, c_bary, c_norms, c_clr = [], [], [], [], [], []
        for mesh in self._comp_meshes:
            p, m, f_loc, b, nrm, clr = mesh.query(
                candidate, body_next, body_current, max_dist=max_dist, cull_radius=cull_radius,
            )
            if mesh.global_face_ids is not None:
                f_glob = jt.where(
                    f_loc >= 0,
                    mesh.global_face_ids[jt.maximum(f_loc, 0).int32()],
                    jt.full(f_loc.shape, -1, dtype=jt.int64),
                )
            else:
                f_glob = f_loc
            c_pts.append(p)
            c_mot.append(m)
            c_fids.append(f_glob)
            c_bary.append(b)
            c_norms.append(nrm)
            c_clr.append(clr)

        all_pts = jt.stack(c_pts, dim=1)       # (N, K, 3)
        all_mot = jt.stack(c_mot, dim=1)       # (N, K, 3)
        all_fids = jt.stack(c_fids, dim=1)     # (N, K)
        all_bary = jt.stack(c_bary, dim=1)     # (N, K, 3)
        all_norms = jt.stack(c_norms, dim=1)   # (N, K, 3)
        all_clr = jt.stack(c_clr, dim=1)       # (N, K)

        all_dist = jt.where(all_fids >= 0, jt.abs(all_clr), float(max_dist) + 1.0e9)
        best_c, _ = jt.argmin(all_dist, dim=1)
        idx_n = jt.arange(n, dtype=jt.int32)
        best_c_i32 = best_c.int32()
        k_cnt = len(self._comp_meshes)
        flat_idx = idx_n * k_cnt + best_c_i32

        return BodyContact(
            all_pts.reshape(-1, 3)[flat_idx],
            all_mot.reshape(-1, 3)[flat_idx],
            all_fids.reshape(-1)[flat_idx],
            all_bary.reshape(-1, 3)[flat_idx],
            all_norms.reshape(-1, 3)[flat_idx],
            all_clr.reshape(-1)[flat_idx],
            all_pts,
            all_mot,
            all_norms,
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
