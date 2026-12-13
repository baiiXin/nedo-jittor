# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).
"""100% Pure-Jittor vectorized separating planes for Divide and Truncate (DAT)."""

import jittor as jt

from ..ops import bool_and, bool_not, bool_or, vec_cross, vec_dot, vec_norm, vec_norm_sq
from .body import triangle_closest_point

_SMALL_LEN_EPS = 1.0e-9
SEPARATION_EPS = 1.0e-6
_FP32_EPS = 1.1920929e-7
ULP_FACTOR = 4.0


def separation_eps(scale: jt.Var) -> jt.Var:
    return jt.maximum(SEPARATION_EPS, ULP_FACTOR * _FP32_EPS * scale)


def _certify_separator(raw_n: jt.Var, pos_verts: list[jt.Var], neg_verts: list[jt.Var]):
    """Certify a batch of candidate separator axes `raw_n` (P, 3)."""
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
    v1, n1, s1, g1 = _certify_separator(axis, pos_verts, neg_verts)
    v2, n2, s2, g2 = _certify_separator(-axis, pos_verts, neg_verts)
    valid = bool_or(v1, v2)
    n = jt.where(v1.unsqueeze(-1), n1, n2)
    support = jt.where(v1.unsqueeze(-1), s1, s2)
    gap = jt.where(v1, g1, g2)
    return valid, n, support, gap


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
    """Vectorized closest-point parameters (s, t) in [0, 1]^2 between segments (a0,a1) and (b0,b1)."""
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

    # Compact to only pairs not yet certified with >= 2*eps before testing fallback axes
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

    # Compact to only pairs not yet certified with >= 2*eps before testing 7 fallback axes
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
