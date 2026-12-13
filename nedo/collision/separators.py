# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

import jittor as jt

from ..backend import use_optimized
from ..ops import bool_and, bool_not, bool_or, vec_cross, vec_dot, vec_norm, vec_norm_sq
from .body import triangle_closest_point

_SMALL_LEN_EPS = 1.0e-9
SEPARATION_EPS = 1.0e-6
_FP32_EPS = 1.1920929e-7
ULP_FACTOR = 4.0


def separation_eps(scale: jt.Var) -> jt.Var:
    return jt.maximum(SEPARATION_EPS, ULP_FACTOR * _FP32_EPS * scale)


def _certify_separator(raw_n: jt.Var, pos_verts: list[jt.Var], neg_verts: list[jt.Var]):
    length = vec_norm(raw_n)  # (P,)
    ok_len = length > _SMALL_LEN_EPS
    n = jt.where(ok_len.unsqueeze(-1), raw_n / jt.maximum(length.unsqueeze(-1), 1.0e-30), jt.zeros_like(raw_n))

    origin = neg_verts[0]
    pos_min = vec_dot(n, pos_verts[0] - origin)
    for v in pos_verts[1:]:
        pos_min = jt.minimum(pos_min, vec_dot(n, v - origin))

    neg_support = origin
    neg_max = jt.zeros_like(pos_min)
    for v in neg_verts[1:]:
        proj = vec_dot(n, v - origin)
        better = proj > neg_max
        neg_max = jt.where(better, proj, neg_max)
        neg_support = jt.where(better.unsqueeze(-1), v, neg_support)

    gap = jt.where(ok_len, pos_min - neg_max, jt.zeros_like(pos_min))
    valid = bool_and(ok_len, gap > 0.0)
    return valid, n, neg_support, gap


def _certify_unoriented(axis: jt.Var, pos_verts: list[jt.Var], neg_verts: list[jt.Var]):
    if not use_optimized():
        v1, n1, s1, g1 = _certify_separator(axis, pos_verts, neg_verts)
        v2, n2, s2, g2 = _certify_separator(-axis, pos_verts, neg_verts)
        valid = bool_or(v1, v2)
        n = jt.where(v1.unsqueeze(-1), n1, n2)
        support = jt.where(v1.unsqueeze(-1), s1, s2)
        gap = jt.where(v1, g1, g2)
        return valid, n, support, gap

    length = vec_norm(axis)
    ok_len = length > _SMALL_LEN_EPS
    n = jt.where(ok_len.unsqueeze(-1), axis / jt.maximum(length.unsqueeze(-1), 1.0e-30), jt.zeros_like(axis))
    origin = neg_verts[0]
    p0 = vec_dot(n, pos_verts[0] - origin)
    pos_min = p0
    pos_max = p0
    for v in pos_verts[1:]:
        pv = vec_dot(n, v - origin)
        pos_min = jt.minimum(pos_min, pv)
        pos_max = jt.maximum(pos_max, pv)

    z = jt.zeros_like(p0)
    neg_max = z
    neg_min = z
    sup_pos = origin
    sup_neg = origin
    for v in neg_verts[1:]:
        qv = vec_dot(n, v - origin)
        hi = qv > neg_max
        neg_max = jt.where(hi, qv, neg_max)
        sup_pos = jt.where(hi.unsqueeze(-1), v, sup_pos)
        lo = qv < neg_min
        neg_min = jt.where(lo, qv, neg_min)
        sup_neg = jt.where(lo.unsqueeze(-1), v, sup_neg)

    g1 = jt.where(ok_len, pos_min - neg_max, z)
    g2 = jt.where(ok_len, neg_min - pos_max, z)
    v1 = bool_and(ok_len, g1 > 0.0)
    v2 = bool_and(ok_len, g2 > 0.0)
    return (
        bool_or(v1, v2),
        jt.where(v1.unsqueeze(-1), n, -n),
        jt.where(v1.unsqueeze(-1), sup_pos, sup_neg),
        jt.where(v1, g1, g2),
    )


def _certify_axes_batch(axes: jt.Var, pos_verts: list[jt.Var], neg_verts: list[jt.Var],
                        r_n: jt.Var, r_sup: jt.Var, r_gap: jt.Var, active_mask: jt.Var | None = None):
    # axes: (R, A, 3), verts: list of (R, 3)
    length = vec_norm(axes)  # (R, A)
    ok_len = length > _SMALL_LEN_EPS
    n = jt.where(ok_len.unsqueeze(-1), axes / jt.maximum(length.unsqueeze(-1), 1.0e-30), jt.zeros_like(axes))
    origin = neg_verts[0]
    p0 = (n * (pos_verts[0] - origin).unsqueeze(1)).sum(dim=-1)
    pos_min = p0
    pos_max = p0
    for v in pos_verts[1:]:
        pv = (n * (v - origin).unsqueeze(1)).sum(dim=-1)
        pos_min = jt.minimum(pos_min, pv)
        pos_max = jt.maximum(pos_max, pv)

    z = jt.zeros_like(p0)
    neg_max = z
    neg_min = z
    orig_b = origin.unsqueeze(1).broadcast(axes.shape)
    sup_pos = orig_b
    sup_neg = orig_b
    for v in neg_verts[1:]:
        vb = v.unsqueeze(1)
        qv = (n * (v - origin).unsqueeze(1)).sum(dim=-1)
        hi = qv > neg_max
        neg_max = jt.where(hi, qv, neg_max)
        sup_pos = jt.where(hi.unsqueeze(-1), vb, sup_pos)
        lo = qv < neg_min
        neg_min = jt.where(lo, qv, neg_min)
        sup_neg = jt.where(lo.unsqueeze(-1), vb, sup_neg)

    g1 = jt.where(ok_len, pos_min - neg_max, z)
    g2 = jt.where(ok_len, neg_min - pos_max, z)
    v1 = bool_and(ok_len, g1 > 0.0)
    v2 = bool_and(ok_len, g2 > 0.0)
    cand_n = jt.where(v1.unsqueeze(-1), n, -n)
    cand_sup = jt.where(v1.unsqueeze(-1), sup_pos, sup_neg)
    cand_gap = jt.where(v1, g1, jt.where(v2, g2, z))

    best_idx, best_cand_gap = jt.argmax(cand_gap, dim=1)
    rows = jt.arange(int(axes.shape[0]), dtype=jt.int32)
    take = best_cand_gap > r_gap
    if active_mask is not None:
        take = bool_and(active_mask, take)
    return (
        jt.where(take.unsqueeze(-1), cand_n[rows, best_idx], r_n),
        jt.where(take.unsqueeze(-1), cand_sup[rows, best_idx], r_sup),
        jt.where(take, best_cand_gap, r_gap),
    )


def _feature_cross(u: jt.Var, v: jt.Var) -> jt.Var:
    u2 = vec_norm_sq(u)
    v2 = vec_norm_sq(v)
    c = vec_cross(u, v)
    c2 = vec_norm_sq(c)
    ok = bool_and(u2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS, v2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS, c2 > 1.0e-8 * u2 * v2)
    return jt.where(ok.unsqueeze(-1), c / jt.sqrt(jt.maximum(c2.unsqueeze(-1), 1.0e-30)), jt.zeros_like(c))


def _closest_on_segment(p: jt.Var, a: jt.Var, b: jt.Var) -> jt.Var:
    d = b - a
    d2 = vec_norm_sq(d)
    safe_d2 = jt.maximum(d2, 1.0e-30)
    use_a = vec_norm_sq(p - a) <= vec_norm_sq(p - b)
    ta = jt.clamp(vec_dot(p - a, d) / safe_d2, 0.0, 1.0)
    tb = jt.clamp(vec_dot(p - b, -d) / safe_d2, 0.0, 1.0)
    pa = a + ta.unsqueeze(-1) * d
    pb = b - tb.unsqueeze(-1) * d
    res = jt.where(use_a.unsqueeze(-1), pa, pb)
    return jt.where((d2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS).unsqueeze(-1), res, a)


def _closest_edge_edge_st(a0: jt.Var, a1: jt.Var, b0: jt.Var, b1: jt.Var, eps: float):
    u = a1 - a0
    v = b1 - b0
    r = a0 - b0
    a = vec_norm_sq(u)
    e = vec_norm_sq(v)
    f = vec_dot(v, r)
    c = vec_dot(u, r)
    b = vec_dot(u, v)
    denom = a * e - b * b

    safe_a = jt.maximum(a, 1.0e-30)
    safe_e = jt.maximum(e, 1.0e-30)
    safe_denom = jt.maximum(denom, 1.0e-30)

    s = jt.where(denom > 0.0, jt.clamp((b * f - c * e) / safe_denom, 0.0, 1.0), jt.zeros_like(a))
    t = (b * s + f) / safe_e
    s = jt.where(
        t < 0.0,
        jt.clamp(-c / safe_a, 0.0, 1.0),
        jt.where(t > 1.0, jt.clamp((b - c) / safe_a, 0.0, 1.0), s),
    )
    t = jt.clamp(t, 0.0, 1.0)
    s = jt.where(e <= eps, jt.clamp(-c / safe_a, 0.0, 1.0), s)
    s = jt.where(a <= eps, jt.zeros_like(s), s)
    t = jt.where(a <= eps, jt.clamp(f / safe_e, 0.0, 1.0), t)
    t = jt.where(e <= eps, jt.zeros_like(t), t)
    return s, t


def vt_separator(v: jt.Var, a: jt.Var, b: jt.Var, c: jt.Var, eps: jt.Var):
    pv = [v]
    tri = [a, b, c]
    closest, _ = triangle_closest_point(a, b, c, v)
    axis0 = v - closest
    valid, best_n, best_support, best_gap = _certify_unoriented(axis0, pv, tri)
    done = bool_and(valid, best_gap >= 2.0 * eps)
    best_n = jt.where(valid.unsqueeze(-1), best_n, jt.zeros_like(best_n))
    best_support = jt.where(valid.unsqueeze(-1), best_support, a)
    best_gap = jt.where(valid, best_gap, jt.zeros_like(best_gap))

    rem = jt.where(bool_not(done))[0]
    if int(rem.numel()) == 0:
        return best_n, best_support, best_gap

    vr, ar, br, cr = v[rem], a[rem], b[rem], c[rem]
    r_n, r_sup, r_gap = best_n[rem], best_support[rem], best_gap[rem]
    pv_r = [vr]
    tri_r = [ar, br, cr]
    face_n = _feature_cross(br - ar, cr - ar)
    axes = (
        face_n,
        vec_cross(face_n, br - ar),
        vec_cross(face_n, cr - ar),
        vec_cross(face_n, cr - br),
    )
    if use_optimized():
        r_n, r_sup, r_gap = _certify_axes_batch(jt.stack(axes, dim=1), pv_r, tri_r, r_n, r_sup, r_gap)
    else:
        for axis in axes:
            val, n, sup, gap = _certify_unoriented(axis, pv_r, tri_r)
            take = bool_and(val, gap > r_gap)
            r_n = jt.where(take.unsqueeze(-1), n, r_n)
            r_sup = jt.where(take.unsqueeze(-1), sup, r_sup)
            r_gap = jt.where(take, gap, r_gap)
    best_n = best_n.clone()
    best_support = best_support.clone()
    best_gap = best_gap.clone()
    best_n[rem] = r_n
    best_support[rem] = r_sup
    best_gap[rem] = r_gap
    return best_n, best_support, best_gap


def ee_separator(a0: jt.Var, a1: jt.Var, b0: jt.Var, b1: jt.Var, eps: jt.Var):
    ea = [a0, a1]
    eb = [b0, b1]
    da = a1 - a0
    db = b1 - b0
    s, t = _closest_edge_edge_st(a0, a1, b0, b1, _SMALL_LEN_EPS * _SMALL_LEN_EPS)
    axis0 = a0 + s.unsqueeze(-1) * da - b0 - t.unsqueeze(-1) * db

    valid, best_n, best_support, best_gap = _certify_unoriented(axis0, ea, eb)
    done = bool_and(valid, best_gap >= 2.0 * eps)
    best_n = jt.where(valid.unsqueeze(-1), best_n, jt.zeros_like(best_n))
    best_support = jt.where(valid.unsqueeze(-1), best_support, b0)
    best_gap = jt.where(valid, best_gap, jt.zeros_like(best_gap))

    rem = jt.where(bool_not(done))[0]
    if int(rem.numel()) == 0:
        return best_n, best_support, best_gap

    a0r, a1r, b0r, b1r = a0[rem], a1[rem], b0[rem], b1[rem]
    dar, dbr, ax0r = da[rem], db[rem], axis0[rem]
    r_n, r_sup, r_gap = best_n[rem], best_support[rem], best_gap[rem]
    ea_r = [a0r, a1r]
    eb_r = [b0r, b1r]

    da2 = vec_norm_sq(dar)
    db2 = vec_norm_sq(dbr)
    cross_axis = _feature_cross(dbr, dar)
    orth_a = jt.where(
        (da2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS).unsqueeze(-1),
        ax0r - (vec_dot(ax0r, dar) / jt.maximum(da2, 1.0e-30)).unsqueeze(-1) * dar,
        jt.zeros_like(ax0r),
    )
    orth_b = jt.where(
        (db2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS).unsqueeze(-1),
        ax0r - (vec_dot(ax0r, dbr) / jt.maximum(db2, 1.0e-30)).unsqueeze(-1) * dbr,
        jt.zeros_like(ax0r),
    )
    axes = (
        cross_axis,
        a0r - _closest_on_segment(a0r, b0r, b1r),
        a1r - _closest_on_segment(a1r, b0r, b1r),
        _closest_on_segment(b0r, a0r, a1r) - b0r,
        _closest_on_segment(b1r, a0r, a1r) - b1r,
        orth_a,
        orth_b,
    )
    if use_optimized():
        r_n, r_sup, r_gap = _certify_axes_batch(jt.stack(axes, dim=1), ea_r, eb_r, r_n, r_sup, r_gap)
    else:
        for axis in axes:
            val, n, sup, gap = _certify_unoriented(axis, ea_r, eb_r)
            take = bool_and(val, gap > r_gap)
            r_n = jt.where(take.unsqueeze(-1), n, r_n)
            r_sup = jt.where(take.unsqueeze(-1), sup, r_sup)
            r_gap = jt.where(take, gap, r_gap)
    best_n = best_n.clone()
    best_support = best_support.clone()
    best_gap = best_gap.clone()
    best_n[rem] = r_n
    best_support[rem] = r_sup
    best_gap[rem] = r_gap
    return best_n, best_support, best_gap


def division_plane(n: jt.Var, neg_support: jt.Var, gap: jt.Var,
                   pos_approach: jt.Var, neg_approach: jt.Var, eps: jt.Var):
    total = pos_approach + neg_approach
    raw_ratio = jt.where(total > 0.0, neg_approach / jt.maximum(total, 1.0e-30), 0.5)
    lo = jt.maximum(0.05, eps / jt.maximum(gap, 1.0e-30))
    clamped = jt.minimum(jt.maximum(raw_ratio, lo), 1.0 - lo)
    ratio = jt.where(gap >= 2.0 * eps, clamped, 0.5)
    return neg_support + (ratio * gap).unsqueeze(-1) * n, ratio


def plane_truncation_t(v: jt.Var, dv: jt.Var, n: jt.Var, d: jt.Var,
                       gamma: float, min_dist: jt.Var) -> jt.Var:
    s0 = vec_dot(n, v - d) - min_dist
    s1 = s0 + vec_dot(n, dv)
    denom = jt.maximum(s0 - s1, 1.0e-30)
    t_cross = jt.clamp(s0 / denom * float(gamma), 0.0, 1.0)
    t = jt.where(
        s0 < 0.0,
        jt.where(s1 >= s0, jt.ones_like(s0), jt.zeros_like(s0)),
        jt.where(s1 >= 0.0, jt.ones_like(s0), t_cross),
    )
    return t


def _pair_eps(a: jt.Var, b: jt.Var, c: jt.Var, d: jt.Var) -> jt.Var:
    first = jt.maximum(jt.abs(a).max(dim=-1), jt.abs(b).max(dim=-1))
    second = jt.maximum(jt.abs(c).max(dim=-1), jt.abs(d).max(dim=-1))
    return separation_eps(jt.maximum(1.0, jt.maximum(first, second)))


def vt_division_plane(v: jt.Var, dv: jt.Var, t0: jt.Var, dt0: jt.Var,
                      t1: jt.Var, dt1: jt.Var, t2: jt.Var, dt2: jt.Var):
    eps = _pair_eps(v, t0, t1, t2)
    n, support, gap = vt_separator(v, t0, t1, t2, eps)
    valid = gap > 0.0
    v_approach = jt.maximum(-vec_dot(n, dv), 0.0)
    t_approach = jt.maximum(
        jt.maximum(vec_dot(n, dt0), vec_dot(n, dt1)),
        jt.maximum(vec_dot(n, dt2), 0.0),
    )
    plane, _ = division_plane(n, support, gap, v_approach, t_approach, eps)
    return valid, n, plane, eps


def ee_division_plane(a0: jt.Var, da0: jt.Var, a1: jt.Var, da1: jt.Var,
                      b0: jt.Var, db0: jt.Var, b1: jt.Var, db1: jt.Var):
    eps = _pair_eps(a0, a1, b0, b1)
    n, support, gap = ee_separator(a0, a1, b0, b1, eps)
    valid = gap > 0.0
    a_approach = jt.maximum(jt.maximum(-vec_dot(n, da0), -vec_dot(n, da1)), 0.0)
    b_approach = jt.maximum(jt.maximum(vec_dot(n, db0), vec_dot(n, db1)), 0.0)
    plane, _ = division_plane(n, support, gap, a_approach, b_approach, eps)
    return valid, n, plane, eps
