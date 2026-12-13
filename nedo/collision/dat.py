# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

from dataclasses import dataclass

import jittor as jt

from ..backend import use_native, use_optimized
from ..backends.musa import dat_fractions_simt
from ..ops import bool_and, bool_not, bool_or, safe_any, safe_max, scalar_var, scatter_min_1d, vec_dot, vec_norm, vec_norm_sq
from ..state import ContactPairs, ContactSnapshot
from .separators import ee_division_plane, plane_truncation_t, separation_eps, vt_division_plane

# Conservative slack for division_plane's 5% minimum ratio (1 / (1 - 0.05) ~= 1 / 0.94).
_MARGIN_SCALE = 1.0 / 0.94


@dataclass(frozen=True)
class Projection:
    positions: jt.Var
    needs_refresh: jt.Var


def _expand_box(lo: jt.Var, hi: jt.Var, motion: jt.Var):
    scale = jt.maximum(1.0, jt.maximum(jt.abs(lo).max(dim=-1), jt.abs(hi).max(dim=-1)))
    extent = (hi - lo).max(dim=-1)
    pad = ((motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale).unsqueeze(-1)
    return lo - pad, hi + pad


def _aabbs_overlap(lo0: jt.Var, hi0: jt.Var, lo1: jt.Var, hi1: jt.Var) -> jt.Var:
    separated = bool_or(
        hi0[:, 0] < lo1[:, 0], hi1[:, 0] < lo0[:, 0],
        hi0[:, 1] < lo1[:, 1], hi1[:, 1] < lo0[:, 1],
        hi0[:, 2] < lo1[:, 2], hi1[:, 2] < lo0[:, 2],
    )
    return bool_not(separated)


def _overlap_indexed(lo0: jt.Var, hi0: jt.Var, i0: jt.Var, lo1: jt.Var, hi1: jt.Var, i1: jt.Var) -> jt.Var:
    l0x, l0y, l0z = lo0[:, 0], lo0[:, 1], lo0[:, 2]
    h0x, h0y, h0z = hi0[:, 0], hi0[:, 1], hi0[:, 2]
    l1x, l1y, l1z = lo1[:, 0], lo1[:, 1], lo1[:, 2]
    h1x, h1y, h1z = hi1[:, 0], hi1[:, 1], hi1[:, 2]
    separated = bool_or(
        h0x[i0] < l1x[i1], h1x[i1] < l0x[i0],
        h0y[i0] < l1y[i1], h1y[i1] < l0y[i0],
        h0z[i0] < l1z[i1], h1z[i1] < l0z[i0],
    )
    return bool_not(separated)


def _sub_expand_box(lo: jt.Var, hi: jt.Var, r_sub_v: jt.Var, cc_pad: jt.Var):
    scale = jt.maximum(1.0, jt.maximum(jt.abs(lo).max(dim=-1), jt.abs(hi).max(dim=-1))) + r_sub_v
    extent = (hi - lo).max(dim=-1) + 2.0 * r_sub_v
    dat_pad = (r_sub_v + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale
    pad = jt.maximum(dat_pad, cc_pad).unsqueeze(-1)
    return lo - pad, hi + pad


class DAT:
    """Divide and Truncate (DAT) projection for intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        self.query_radius = float(query_radius)
        self.gamma = float(gamma)
        self.faces = model.faces.int32()
        self.edges = model.edges.int32()
        self._fa, self._fb, self._fc = self.faces[:, 0], self.faces[:, 1], self.faces[:, 2]
        self._e0, self._e1 = self.edges[:, 0], self.edges[:, 1]
        self._sub_snapshot: ContactSnapshot | None = None
        self._sub_anchor: jt.Var | None = None
        self._sub_verified_pos: jt.Var | None = None
        self._sub_contacts: ContactPairs | None = None
        self._sub_radius: float = 0.0
        self._sub_cutoff: float = 0.0

    @property
    def radius(self) -> float:
        return self.gamma * self.query_radius * 0.5

    def active_pairs(
        self,
        snapshot: ContactSnapshot,
        current: jt.Var,
        *,
        motion: jt.Var | None = None,
        extra_cutoff: float = 0.0,
    ) -> ContactPairs:
        full_pairs = snapshot.contacts
        if not use_optimized():
            return full_pairs
        vt_n = int(full_pairs.vertex_ids.numel())
        ee_n = int(full_pairs.edge_a.numel())
        if vt_n + ee_n < 16384:
            return full_pairs

        r_sub = min(self.radius, max(0.0015, 0.08 * self.query_radius))
        if self._sub_snapshot is snapshot and self._sub_anchor is not None and extra_cutoff <= self._sub_cutoff:
            if motion is None and (current is self._sub_verified_pos or current is self._sub_anchor):
                return self._sub_contacts
            drift = jt.abs(current - self._sub_anchor).max(dim=-1)
            req = drift + motion if motion is not None else drift
            needed = float(safe_max(req).item())
            if needed <= self._sub_radius:
                return self._sub_contacts
        else:
            needed = float(safe_max(motion).item()) if motion is not None else 0.0

        if needed > r_sub:
            self._sub_snapshot = None
            self._sub_verified_pos = None
            return full_pairs

        sub_cut = max(float(extra_cutoff), 0.0012)
        r_sub_v = scalar_var(r_sub)
        half_cut_v = scalar_var(0.5 * sub_cut)
        anchor = current.clone()
        g_scale = jt.maximum(1.0, safe_max(jt.abs(anchor)).reshape(1)) + r_sub_v
        cc_pad = r_sub_v + half_cut_v + 21.0 * separation_eps(g_scale)

        empty_i32 = jt.empty((0,), dtype=jt.int32)
        if vt_n > 0:
            v_lo, v_hi = _sub_expand_box(anchor, anchor, r_sub_v, cc_pad)
            pa, pb, pc = anchor[self._fa], anchor[self._fb], anchor[self._fc]
            f_lo, f_hi = _sub_expand_box(
                jt.minimum(pa, jt.minimum(pb, pc)),
                jt.maximum(pa, jt.maximum(pb, pc)),
                r_sub_v,
                cc_pad,
            )
            ov_vt = _overlap_indexed(v_lo, v_hi, full_pairs.vertex_ids, f_lo, f_hi, full_pairs.face_ids)
            k_vt = jt.where(ov_vt)[0]
            sub_vv, sub_vf = (full_pairs.vertex_ids[k_vt], full_pairs.face_ids[k_vt]) if int(k_vt.numel()) else (empty_i32, empty_i32)
        else:
            sub_vv, sub_vf = empty_i32, empty_i32

        if ee_n > 0:
            epa, epb = anchor[self._e0], anchor[self._e1]
            e_lo, e_hi = _sub_expand_box(jt.minimum(epa, epb), jt.maximum(epa, epb), r_sub_v, cc_pad)
            ov_ee = _overlap_indexed(e_lo, e_hi, full_pairs.edge_a, e_lo, e_hi, full_pairs.edge_b)
            k_ee = jt.where(ov_ee)[0]
            sub_ea, sub_eb = (full_pairs.edge_a[k_ee], full_pairs.edge_b[k_ee]) if int(k_ee.numel()) else (empty_i32, empty_i32)
        else:
            sub_ea, sub_eb = empty_i32, empty_i32

        self._sub_snapshot = snapshot
        self._sub_anchor = anchor
        self._sub_verified_pos = current
        self._sub_radius = r_sub
        self._sub_cutoff = sub_cut
        self._sub_contacts = ContactPairs(sub_vv, sub_vf, sub_ea, sub_eb)
        return self._sub_contacts

    def project(
        self,
        snapshot: ContactSnapshot,
        proposed: jt.Var | None,
        current: jt.Var,
        *,
        track_moved_from: int = -1,
        delta: jt.Var | None = None,
    ) -> Projection:
        n_verts = int(current.shape[0])
        displacement = delta if delta is not None else (proposed - current)
        disp_len = vec_norm(displacement)
        v_lo, v_hi = _expand_box(current, current, disp_len)

        opt = use_optimized()
        fractions = jt.ones((n_verts,), dtype=jt.float32)
        pairs = self.active_pairs(snapshot, current, motion=disp_len) if opt else snapshot.contacts
        vt_n = int(pairs.vertex_ids.numel())
        ee_n = int(pairs.edge_a.numel())
        id_parts = []
        t_parts = []

        if use_native() and (vt_n > 0 or ee_n > 0):
            if vt_n > 0:
                fa, fb, fc = self._fa, self._fb, self._fc
                pa, pb, pc = current[fa], current[fb], current[fc]
                f_mot = jt.maximum(disp_len[fa], jt.maximum(disp_len[fb], disp_len[fc]))
                f_lo, f_hi = _expand_box(jt.minimum(pa, jt.minimum(pb, pc)), jt.maximum(pa, jt.maximum(pb, pc)), f_mot)
            else:
                f_lo = f_hi = jt.empty((0, 3), dtype=jt.float32)
            if ee_n > 0:
                ea_v0, ea_v1 = self._e0, self._e1
                epa, epb = current[ea_v0], current[ea_v1]
                e_mot = jt.maximum(disp_len[ea_v0], disp_len[ea_v1])
                e_lo, e_hi = _expand_box(jt.minimum(epa, epb), jt.maximum(epa, epb), e_mot)
            else:
                e_lo = e_hi = jt.empty((0, 3), dtype=jt.float32)
            fractions = dat_fractions_simt(
                current, displacement, v_lo, v_hi,
                self.faces, f_lo, f_hi, pairs.vertex_ids, pairs.face_ids,
                self.edges, e_lo, e_hi, pairs.edge_a, pairs.edge_b, self.gamma,
            )
            vt_n = 0
            ee_n = 0

        if vt_n > 0:
            fa, fb, fc = self._fa, self._fb, self._fc
            pa, pb, pc = current[fa], current[fb], current[fc]
            f_lo_raw = jt.minimum(pa, jt.minimum(pb, pc))
            f_hi_raw = jt.maximum(pa, jt.maximum(pb, pc))
            f_mot = jt.maximum(disp_len[fa], jt.maximum(disp_len[fb], disp_len[fc]))
            f_lo, f_hi = _expand_box(f_lo_raw, f_hi_raw, f_mot)

            v_ids = pairs.vertex_ids
            f_ids = pairs.face_ids
            overlap = _overlap_indexed(v_lo, v_hi, v_ids, f_lo, f_hi, f_ids) if opt else _aabbs_overlap(v_lo[v_ids], v_hi[v_ids], f_lo[f_ids], f_hi[f_ids])
            active = jt.where(overlap)[0]
            if int(active.numel()) > 0:
                av = v_ids[active]
                af = f_ids[active]
                t0, t1, t2 = fa[af], fb[af], fc[af]
                dv, dt0, dt1, dt2 = displacement[av], displacement[t0], displacement[t1], displacement[t2]
                moving = bool_or(
                    vec_norm_sq(dv) > 0.0, vec_norm_sq(dt0) > 0.0,
                    vec_norm_sq(dt1) > 0.0, vec_norm_sq(dt2) > 0.0,
                )
                if opt:
                    pv, p0, p1, p2 = current[av], current[t0], current[t1], current[t2]
                    valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
                    valid = bool_and(valid, moving)
                    p4 = jt.stack((pv, p0, p1, p2), dim=0)
                    d4 = jt.stack((dv, dt0, dt1, dt2), dim=0)
                    n4 = jt.stack((normal, -normal, -normal, -normal), dim=0)
                    t4 = jt.where(
                        valid.unsqueeze(0),
                        plane_truncation_t(p4, d4, n4, plane.unsqueeze(0), self.gamma, eps.unsqueeze(0)),
                        1.0,
                    )
                    id_parts.append(jt.concat((av, t0, t1, t2), dim=0))
                    t_parts.append(t4.reshape(-1))
                else:
                    m_idx = jt.where(moving)[0]
                    if int(m_idx.numel()) > 0:
                        av, t0, t1, t2 = av[m_idx], t0[m_idx], t1[m_idx], t2[m_idx]
                        dv, dt0, dt1, dt2 = dv[m_idx], dt0[m_idx], dt1[m_idx], dt2[m_idx]
                        pv, p0, p1, p2 = current[av], current[t0], current[t1], current[t2]
                        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
                        tv = jt.where(valid, plane_truncation_t(pv, dv, normal, plane, self.gamma, eps), 1.0)
                        t_0 = jt.where(valid, plane_truncation_t(p0, dt0, -normal, plane, self.gamma, eps), 1.0)
                        t_1 = jt.where(valid, plane_truncation_t(p1, dt1, -normal, plane, self.gamma, eps), 1.0)
                        t_2 = jt.where(valid, plane_truncation_t(p2, dt2, -normal, plane, self.gamma, eps), 1.0)
                        all_ids = jt.concat((av, t0, t1, t2), dim=0)
                        all_t = jt.concat((tv, t_0, t_1, t_2), dim=0)
                        fractions = jt.minimum(fractions, scatter_min_1d(all_ids, all_t, n_verts, init_val=1.0))

        if ee_n > 0:
            ea_v0, ea_v1 = self._e0, self._e1
            epa, epb = current[ea_v0], current[ea_v1]
            e_lo_raw = jt.minimum(epa, epb)
            e_hi_raw = jt.maximum(epa, epb)
            e_mot = jt.maximum(disp_len[ea_v0], disp_len[ea_v1])
            e_lo, e_hi = _expand_box(e_lo_raw, e_hi_raw, e_mot)

            ea_ids = pairs.edge_a
            eb_ids = pairs.edge_b
            overlap = _overlap_indexed(e_lo, e_hi, ea_ids, e_lo, e_hi, eb_ids) if opt else _aabbs_overlap(e_lo[ea_ids], e_hi[ea_ids], e_lo[eb_ids], e_hi[eb_ids])
            active = jt.where(overlap)[0]
            if int(active.numel()) > 0:
                aea = ea_ids[active]
                aeb = eb_ids[active]
                a0, a1, b0, b1 = ea_v0[aea], ea_v1[aea], ea_v0[aeb], ea_v1[aeb]
                da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
                moving = bool_or(
                    vec_norm_sq(da0) > 0.0, vec_norm_sq(da1) > 0.0,
                    vec_norm_sq(db0) > 0.0, vec_norm_sq(db1) > 0.0,
                )
                if opt:
                    pa0, pa1, pb0, pb1 = current[a0], current[a1], current[b0], current[b1]
                    valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
                    valid = bool_and(valid, moving)
                    p4 = jt.stack((pa0, pa1, pb0, pb1), dim=0)
                    d4 = jt.stack((da0, da1, db0, db1), dim=0)
                    n4 = jt.stack((normal, normal, -normal, -normal), dim=0)
                    t4 = jt.where(
                        valid.unsqueeze(0),
                        plane_truncation_t(p4, d4, n4, plane.unsqueeze(0), self.gamma, eps.unsqueeze(0)),
                        1.0,
                    )
                    id_parts.append(jt.concat((a0, a1, b0, b1), dim=0))
                    t_parts.append(t4.reshape(-1))
                else:
                    m_idx = jt.where(moving)[0]
                    if int(m_idx.numel()) > 0:
                        a0, a1, b0, b1 = a0[m_idx], a1[m_idx], b0[m_idx], b1[m_idx]
                        da0, da1, db0, db1 = da0[m_idx], da1[m_idx], db0[m_idx], db1[m_idx]
                        pa0, pa1, pb0, pb1 = current[a0], current[a1], current[b0], current[b1]
                        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
                        ta0 = jt.where(valid, plane_truncation_t(pa0, da0, normal, plane, self.gamma, eps), 1.0)
                        ta1 = jt.where(valid, plane_truncation_t(pa1, da1, normal, plane, self.gamma, eps), 1.0)
                        tb0 = jt.where(valid, plane_truncation_t(pb0, db0, -normal, plane, self.gamma, eps), 1.0)
                        tb1 = jt.where(valid, plane_truncation_t(pb1, db1, -normal, plane, self.gamma, eps), 1.0)
                        all_ids = jt.concat((a0, a1, b0, b1), dim=0)
                        all_t = jt.concat((ta0, ta1, tb0, tb1), dim=0)
                        fractions = jt.minimum(fractions, scatter_min_1d(all_ids, all_t, n_verts, init_val=1.0))

        if opt and id_parts:
            comb_ids = id_parts[0] if len(id_parts) == 1 else jt.concat(id_parts, dim=0)
            comb_t = t_parts[0] if len(t_parts) == 1 else jt.concat(t_parts, dim=0)
            fractions = jt.minimum(fractions, scatter_min_1d(comb_ids, comb_t, n_verts, init_val=1.0))

        direction = displacement * fractions.unsqueeze(-1)
        offset = current - snapshot.reference
        a = vec_dot(direction, direction)
        b = 2.0 * vec_dot(offset, direction)
        r = self.radius
        c = vec_dot(offset, offset) - r * r
        exceed = bool_and(vec_norm(offset + direction) > r, a > 0.0)
        disc = jt.sqrt(jt.maximum(b * b - 4.0 * a * c, 0.0))
        root = jt.where(
            b >= 0.0,
            -2.0 * c / jt.maximum(b + disc, 1.0e-30),
            (-b + disc) / jt.maximum(2.0 * a, 1.0e-30),
        )
        budget = jt.where(exceed, jt.clamp(root, 0.0, 1.0), jt.ones_like(a))
        positions = current + direction * budget.unsqueeze(-1)
        if opt and self._sub_snapshot is snapshot:
            self._sub_verified_pos = positions

        refresh_radius = r * (1.0 - 1.0e-6)
        need_ref = safe_any(bool_or(budget < 1.0, vec_norm(positions - snapshot.reference) >= refresh_radius)).int32()
        if track_moved_from >= 0:
            if track_moved_from < n_verts:
                moved = safe_any(positions[track_moved_from:] != current[track_moved_from:]).int32()
            else:
                moved = jt.zeros((1,), dtype=jt.int32)[0]
            refresh = jt.stack((need_ref, moved), dim=0)
        else:
            refresh = need_ref.reshape(1)
        return Projection(positions, refresh)
