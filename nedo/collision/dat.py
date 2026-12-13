# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).
"""100% Pure-Jittor Divide and Truncate (DAT) projection (CPU & GPU)."""

from dataclasses import dataclass

import jittor as jt

from ..ops import bool_and, bool_not, bool_or, safe_any, scatter_min_1d, vec_dot, vec_norm, vec_norm_sq
from ..state import ContactSnapshot
from .separators import ee_division_plane, plane_truncation_t, separation_eps, vt_division_plane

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


class DAT:
    """Divide and Truncate (DAT) to guarantee intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        self.query_radius = float(query_radius)
        self.gamma = float(gamma)
        self.faces = model.faces.int32()
        self.edges = model.edges.int32()

    @property
    def radius(self) -> float:
        return self.gamma * self.query_radius * 0.5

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

        fractions = jt.ones((n_verts,), dtype=jt.float32)
        pairs = snapshot.contacts
        vt_n = int(pairs.vertex_ids.numel())
        ee_n = int(pairs.edge_a.numel())

        # VT truncation
        if vt_n > 0:
            fa, fb, fc = self.faces[:, 0], self.faces[:, 1], self.faces[:, 2]
            pa, pb, pc = current[fa], current[fb], current[fc]
            f_lo_raw = jt.minimum(pa, jt.minimum(pb, pc))
            f_hi_raw = jt.maximum(pa, jt.maximum(pb, pc))
            f_mot = jt.maximum(disp_len[fa], jt.maximum(disp_len[fb], disp_len[fc]))
            f_lo, f_hi = _expand_box(f_lo_raw, f_hi_raw, f_mot)

            v_ids = pairs.vertex_ids
            f_ids = pairs.face_ids
            overlap = _aabbs_overlap(v_lo[v_ids], v_hi[v_ids], f_lo[f_ids], f_hi[f_ids])
            active = jt.where(overlap)[0]
            if int(active.numel()) > 0:
                av = v_ids[active]
                af = f_ids[active]
                t0 = self.faces[af, 0]
                t1 = self.faces[af, 1]
                t2 = self.faces[af, 2]
                dv, dt0, dt1, dt2 = displacement[av], displacement[t0], displacement[t1], displacement[t2]
                moving = bool_or(
                    vec_norm_sq(dv) > 0.0,
                    vec_norm_sq(dt0) > 0.0,
                    vec_norm_sq(dt1) > 0.0,
                    vec_norm_sq(dt2) > 0.0,
                )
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

        # EE truncation
        if ee_n > 0:
            ea_v0, ea_v1 = self.edges[:, 0], self.edges[:, 1]
            epa, epb = current[ea_v0], current[ea_v1]
            e_lo_raw = jt.minimum(epa, epb)
            e_hi_raw = jt.maximum(epa, epb)
            e_mot = jt.maximum(disp_len[ea_v0], disp_len[ea_v1])
            e_lo, e_hi = _expand_box(e_lo_raw, e_hi_raw, e_mot)

            ea_ids = pairs.edge_a
            eb_ids = pairs.edge_b
            overlap = _aabbs_overlap(e_lo[ea_ids], e_hi[ea_ids], e_lo[eb_ids], e_hi[eb_ids])
            active = jt.where(overlap)[0]
            if int(active.numel()) > 0:
                aea = ea_ids[active]
                aeb = eb_ids[active]
                a0, a1 = self.edges[aea, 0], self.edges[aea, 1]
                b0, b1 = self.edges[aeb, 0], self.edges[aeb, 1]
                da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
                moving = bool_or(
                    vec_norm_sq(da0) > 0.0,
                    vec_norm_sq(da1) > 0.0,
                    vec_norm_sq(db0) > 0.0,
                    vec_norm_sq(db1) > 0.0,
                )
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

        # Apply truncation + sphere budget relative to snapshot.reference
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
