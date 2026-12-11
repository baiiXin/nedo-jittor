"""100% Pure-Jittor contact potential, Coulomb friction work, and cloth-body cross contact."""

import jittor as jt

from ..collision.body import triangle_closest_point
from ..collision.separators import _closest_edge_edge_st
from ..ops import bool_and, scatter_add_vec3, vec_dot, vec_norm, vec_norm_sq


def contact_potential(distance: jt.Var, radius: float, stiffness: float):
    penetration = jt.maximum(float(radius) - distance, 0.0)
    load = float(stiffness) * (penetration / float(radius)) * penetration
    return load * penetration / 3.0, load


def friction_work(relative: jt.Var, normal: jt.Var, load: jt.Var, epsilon: float):
    tangent = relative - vec_dot(relative, normal, keepdims=True) * normal
    distance = vec_norm(tangent)
    eps = float(epsilon)
    ratio = jt.minimum(distance / eps, 1.0)
    below = distance < eps
    value = jt.where(
        below,
        load * distance * ratio * (1.0 - ratio / 3.0),
        load * (distance - eps / 3.0),
    )
    derivative = jt.where(below, load * ratio * (2.0 - ratio), load)
    raw_grad = jt.where(
        (distance > 0.0).unsqueeze(-1),
        derivative.unsqueeze(-1) * (tangent / jt.maximum(distance.unsqueeze(-1), 1.0e-30)),
        jt.zeros_like(tangent),
    )
    gradient = raw_grad - vec_dot(raw_grad, normal, keepdims=True) * normal
    return value, gradient


def cross_contact(
    joint,
    cloth: jt.Var,
    body: jt.Var,
    stiffness: float,
    *,
    gradient: bool,
    previous: jt.Var | None = None,
    radius=None,
    friction: float = 0.0,
    current: jt.Var | None = None,
    out: jt.Var | None = None,
):
    model = joint.model
    pairs = joint.cross_pairs
    n_vt = int(pairs.vertex_ids.numel())
    n_ee = int(pairs.edge_a.numel())
    if n_vt == 0 and n_ee == 0:
        if gradient:
            return jt.zeros_like(cloth) if out is None else out
        return 0.0 if jt.flags.no_grad else jt.zeros((1,), dtype=jt.float32)

    if current is None:
        current = jt.concat((cloth, body), dim=0)
    if previous is None:
        previous = current
    if radius is None:
        radius = model.config.body_contact_radius
    radius = float(radius)
    stiffness = float(stiffness)
    friction = float(friction)
    smoothing = float(model.config.friction_eps * model.config.dt)
    edge_eps = float(joint.solver_config.edge_eps)
    n_cloth = int(cloth.shape[0])
    r_sq = radius * radius

    total_val = jt.zeros((1,), dtype=jt.float32)
    grad_out = jt.zeros_like(cloth) if (gradient and out is None) else out

    def _accumulate(ids_list, w_list, sep):
        nonlocal total_val, grad_out
        dist = vec_norm(sep)
        active = bool_and(dist > 1.0e-9, dist < radius)
        a_idx = jt.where(active)[0]
        if int(a_idx.numel()) == 0:
            return
        sep_a = sep[a_idx]
        dist_a = dist[a_idx]
        norm_a = sep_a / dist_a.unsqueeze(-1)
        val_a, load_a = contact_potential(dist_a, radius, stiffness)
        ids_a = [x[a_idx] for x in ids_list]
        w_a = [x[a_idx] for x in w_list]
        slip = jt.zeros_like(sep_a)
        for cid, cw in zip(ids_a, w_a):
            slip = slip + cw.unsqueeze(-1) * (current[cid] - previous[cid])
        work_a, slip_grad_a = friction_work(slip, norm_a, friction * load_a, smoothing)
        if gradient:
            force = slip_grad_a - load_a.unsqueeze(-1) * norm_a
            for cid, cw in zip(ids_a, w_a):
                c_mask = jt.where(cid < n_cloth)[0]
                if int(c_mask.numel()) > 0:
                    grad_out = grad_out + scatter_add_vec3(
                        cid[c_mask], cw[c_mask].unsqueeze(-1) * force[c_mask], n_cloth,
                    )
        else:
            total_val = total_val + (val_a + work_a).sum()

    # Cross VT pairs
    if n_vt > 0:
        v_ids = pairs.vertex_ids
        f_ids = pairs.face_ids
        faces = model.faces_i32
        i0 = v_ids
        i1, i2, i3 = faces[f_ids, 0], faces[f_ids, 1], faces[f_ids, 2]
        p, a, b, c = current[i0], current[i1], current[i2], current[i3]
        lo = jt.minimum(a, jt.minimum(b, c))
        hi = jt.maximum(a, jt.maximum(b, c))
        gap_v = jt.maximum(jt.maximum(lo - p, p - hi), 0.0)
        keep = jt.where(vec_norm_sq(gap_v) < r_sq)[0]
        if int(keep.numel()) > 0:
            i0, i1, i2, i3 = i0[keep], i1[keep], i2[keep], i3[keep]
            p, a, b, c = p[keep], a[keep], b[keep], c[keep]
            closest, bary = triangle_closest_point(a, b, c, p)
            sep = p - closest
            ones = jt.ones((int(keep.numel()),), dtype=jt.float32)
            _accumulate([i0, i1, i2, i3], [ones, -bary[:, 0], -bary[:, 1], -bary[:, 2]], sep)

    # Cross EE pairs
    if n_ee > 0:
        ea = pairs.edge_a
        eb = pairs.edge_b
        edges = model.edges_i32
        i0, i1 = edges[ea, 0], edges[ea, 1]
        i2, i3 = edges[eb, 0], edges[eb, 1]
        a, b, c, d = current[i0], current[i1], current[i2], current[i3]
        lo0, hi0 = jt.minimum(a, b), jt.maximum(a, b)
        lo1, hi1 = jt.minimum(c, d), jt.maximum(c, d)
        gap_v = jt.maximum(jt.maximum(lo0 - hi1, lo1 - hi0), 0.0)
        keep = jt.where(vec_norm_sq(gap_v) < r_sq)[0]
        if int(keep.numel()) > 0:
            i0, i1, i2, i3 = i0[keep], i1[keep], i2[keep], i3[keep]
            a, b, c, d = a[keep], b[keep], c[keep], d[keep]
            s, t = _closest_edge_edge_st(a, b, c, d, edge_eps)
            sep = (a + s.unsqueeze(-1) * (b - a)) - (c + t.unsqueeze(-1) * (d - c))
            _accumulate([i0, i1, i2, i3], [1.0 - s, s, t - 1.0, -t], sep)

    if gradient:
        if out is not None and grad_out is not out:
            out.assign(grad_out)
            return out
        return grad_out
    if jt.flags.no_grad:
        return float(total_val.item())
    return total_val[0]
