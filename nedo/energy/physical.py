import jittor as jt
import numpy as np

from ..backend import use_native, use_optimized
from ..backends.musa import bending_terms_simt, cloth_contact_simt, stretching_terms_simt
from ..collision.body import triangle_closest_point
from ..collision.separators import _closest_edge_edge_st, separation_eps
from ..config import SolverConfig
from ..ops import (
    StaticGatherScatter,
    bool_and,
    bool_not,
    bool_or,
    safe_isfinite,
    scatter_add_vec3,
    to_numpy,
    vec_cross,
    vec_dot,
    vec_norm,
    vec_norm_sq,
)
from .contact import contact_potential, friction_work

TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


def scalar_terms(terms: dict) -> dict[str, float]:
    if not terms:
        return {}
    keys = list(terms.keys())
    vals = [terms[k] for k in keys]
    if all(isinstance(v, (int, float, np.floating, np.integer)) for v in vals):
        return {k: float(v) for k, v in zip(keys, vals)}
    stacked = jt.concat(
        [v.reshape(1).float32() if isinstance(v, jt.Var) else jt.array([float(v)], dtype=jt.float32) for v in vals],
        dim=0,
    )
    return dict(zip(keys, to_numpy(stacked).tolist()))


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1.0) - material.tri_ke) / 2e-10
    return float(bulk), float(slope)


class EnergyTerms(jt.Function):

    def execute(self, candidate: jt.Var, values: jt.Var, gradients: jt.Var, node_ids: jt.Var | None):
        self.gradients = gradients
        self.node_ids = node_ids
        return values

    def grad(self, weights: jt.Var):
        gradients = self.gradients  # (8, N, 3)
        node_ids = self.node_ids
        if node_ids is None:
            w = weights.reshape(8, 1, 1).float32()
            result = (w * gradients).sum(dim=0)
        else:
            w_batch = weights.reshape(-1, 8).float32()  # (B, 8)
            w_node = w_batch[node_ids].transpose(1, 0).unsqueeze(-1)  # (8, N, 1)
            result = (w_node * gradients).sum(dim=0)
        return result, None, None, None


class _TotalEnergyGrad(jt.Function):

    def execute(self, candidate: jt.Var, total: jt.Var, gradient: jt.Var):
        self.gradient = gradient
        return total

    def grad(self, grad_output: jt.Var):
        return grad_output * self.gradient, None, None


def _normal_derivative(normal: jt.Var, length: jt.Var, gradient: jt.Var) -> jt.Var:
    return (gradient - normal * vec_dot(normal, gradient, keepdims=True)) / length.unsqueeze(-1)


def _stretching_terms(
    x: jt.Var, faces: jt.Var, dm: jt.Var, area: jt.Var,
    mu: float, bulk: float, slope: float, n_verts: int,
    *, need_value: bool, need_grad: bool,
    face_scatter: StaticGatherScatter | None = None,
    dm_cols: tuple[jt.Var, jt.Var, jt.Var, jt.Var] | None = None,
    face_cols: tuple[jt.Var, jt.Var, jt.Var] | None = None,
):
    if int(faces.shape[0]) == 0:
        val = jt.zeros((1,), dtype=jt.float32)[0] if need_value else None
        grad = jt.zeros((n_verts, 3), dtype=jt.float32) if need_grad else None
        return val, grad

    if use_native() and isinstance(mu, (int, float)):
        p_var = jt.array(np.array([mu, bulk, slope], dtype=np.float32))
        return stretching_terms_simt(
            x.float32(), faces.int32(), dm.float32().reshape(-1, 4), area.float32(), p_var, n_verts,
            need_value=need_value, need_grad=need_grad,
        )

    if face_cols is not None:
        fi, fj, fk = face_cols
        xi = x[fi]
        a = x[fj] - xi
        b = x[fk] - xi
    else:
        xf = x[faces]  # (F, 3, 3)
        a = xf[:, 1] - xf[:, 0]
        b = xf[:, 2] - xf[:, 0]
    if dm_cols is not None:
        dm00, dm01, dm10, dm11 = dm_cols
    else:
        dm00, dm01 = dm[:, 0, 0:1], dm[:, 0, 1:2]
        dm10, dm11 = dm[:, 1, 0:1], dm[:, 1, 1:2]

    f0 = a * dm00 + b * dm10
    f1 = a * dm01 + b * dm11
    cross = vec_cross(f0, f1)
    det = vec_dot(cross, cross)
    ratio = jt.sqrt(jt.maximum(det, 1.0e-20))
    below = det < 1.0e-20

    val = None
    if need_value:
        inv = vec_dot(f0, f0) + vec_dot(f1, f1)
        density = 0.5 * mu * (inv - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
        density = jt.where(below, density + slope * (det - 1.0e-20), density)
        val = (area * density).sum()

    grad = None
    if need_grad:
        deriv = jt.where(below, slope, (bulk * (ratio - 1.0) - mu) / (2.0 * ratio))
        d2 = (2.0 * deriv).unsqueeze(-1)
        area_u = area.unsqueeze(-1)
        c_pair = vec_cross(jt.stack((f1, cross), dim=1), jt.stack((cross, f0), dim=1))
        p0 = area_u * (mu * f0 + d2 * c_pair[:, 0])
        p1 = area_u * (mu * f1 + d2 * c_pair[:, 1])
        g1 = p0 * dm00 + p1 * dm01
        g2 = p0 * dm10 + p1 * dm11
        if face_scatter is not None:
            grad = face_scatter.scatter_add_vec3(jt.stack((-g1 - g2, g1, g2), dim=1))
        else:
            fi, fj, fk = faces[:, 0], faces[:, 1], faces[:, 2]
            grad = (
                scatter_add_vec3(fi, -g1 - g2, n_verts)
                + scatter_add_vec3(fj, g1, n_verts)
                + scatter_add_vec3(fk, g2, n_verts)
            )
    return val, grad


def _bending_terms(
    x: jt.Var, hinges: jt.Var, weight: jt.Var, n_verts: int,
    *, need_value: bool, need_grad: bool,
    hinge_scatter: StaticGatherScatter | None = None,
    hinge_cols: tuple[jt.Var, jt.Var, jt.Var, jt.Var] | None = None,
):
    if int(hinges.shape[0]) == 0:
        val = jt.zeros((1,), dtype=jt.float32)[0] if need_value else None
        grad = jt.zeros((n_verts, 3), dtype=jt.float32) if need_grad else None
        return val, grad

    if use_native():
        return bending_terms_simt(
            x.float32(), hinges.int32(), weight.float32(), n_verts,
            need_value=need_value, need_grad=need_grad,
        )

    if hinge_cols is not None:
        hi, hj, hk, hl = hinge_cols
        x0, x1, x2, x3 = x[hi], x[hj], x[hk], x[hl]
    else:
        xh = x[hinges]  # (H, 4, 3)
        x0, x1, x2, x3 = xh[:, 0], xh[:, 1], xh[:, 2], xh[:, 3]
    a, b, c, d, edge = x2 - x0, x3 - x0, x3 - x1, x2 - x1, x3 - x2
    fs_cross = vec_cross(jt.stack((a, c), dim=1), jt.stack((b, d), dim=1))
    first, second = fs_cross[:, 0], fs_cross[:, 1]
    norms3 = vec_norm(jt.stack((first, second, edge), dim=1))  # (H, 3)
    al, bl, el = norms3[:, 0], norms3[:, 1], norms3[:, 2]
    valid = (norms3 >= 1.0e-6).int32().sum(dim=1) == 3

    safe_norms = jt.where(valid.unsqueeze(-1), norms3, 1.0)
    safe_al, safe_bl, safe_el = safe_norms[:, 0], safe_norms[:, 1], safe_norms[:, 2]
    n1 = first / safe_al.unsqueeze(-1)
    n2 = second / safe_bl.unsqueeze(-1)
    tangent = edge / safe_el.unsqueeze(-1)
    cross = vec_cross(n1, n2)
    cosine = vec_dot(n1, n2)
    sine = vec_dot(tangent, cross)
    angle = jt.atan2(sine, cosine)

    val = None
    if need_value:
        val = jt.where(valid, 0.5 * weight * angle * angle, 0.0).sum()

    grad = None
    if need_grad:
        denom = jt.maximum(cosine * cosine + sine * sine, 1.0e-30)
        scale = jt.where(valid, weight * angle / denom, 0.0)
        dc = (-sine * scale).unsqueeze(-1)
        ds = (cosine * scale).unsqueeze(-1)
        tc = vec_cross(jt.stack((n2, tangent), dim=1), jt.stack((tangent, n1), dim=1))
        g1 = _normal_derivative(n1, safe_al, dc * n2 + ds * tc[:, 0])
        g2 = _normal_derivative(n2, safe_bl, dc * n1 + ds * tc[:, 1])
        ge = _normal_derivative(tangent, safe_el, ds * cross)
        g4 = vec_cross(
            jt.stack((b, g1, d, g2), dim=1),
            jt.stack((g1, a, g2, c), dim=1),
        )
        ga, gb, gc, gd = g4[:, 0], g4[:, 1], g4[:, 2], g4[:, 3]
        per_hinge = jt.stack((-ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge), dim=1)
        per_hinge = jt.where(valid.reshape(-1, 1, 1), per_hinge, 0.0)
        if hinge_scatter is not None:
            grad = hinge_scatter.scatter_add_vec3(per_hinge)
        else:
            hi, hj, hk, hl = hinges[:, 0], hinges[:, 1], hinges[:, 2], hinges[:, 3]
            grad = (
                scatter_add_vec3(hi, per_hinge[:, 0], n_verts)
                + scatter_add_vec3(hj, per_hinge[:, 1], n_verts)
                + scatter_add_vec3(hk, per_hinge[:, 2], n_verts)
                + scatter_add_vec3(hl, per_hinge[:, 3], n_verts)
            )
    return val, grad


def _body_contact_terms(
    x: jt.Var, current: jt.Var, body_contact,
    body_radius: float, body_k: float, friction: float, epsilon: float,
    *, need_value: bool, need_grad: bool,
):
    n = int(x.shape[0])
    if body_contact is None or body_k == 0.0:
        z0 = jt.zeros((1,), dtype=jt.float32)[0] if need_value else None
        zg = jt.zeros((n, 3), dtype=jt.float32) if need_grad else None
        return z0, z0, zg, zg

    pts = body_contact.collision_points  # (N, S, 3)
    disp = body_contact.collision_displacement  # (N, S, 3)
    norms = body_contact.collision_normals  # (N, S, 3)
    if int(pts.shape[0]) == 0 or int(pts.shape[1]) == 0:
        z0 = jt.zeros((1,), dtype=jt.float32)[0] if need_value else None
        zg = jt.zeros((n, 3), dtype=jt.float32) if need_grad else None
        return z0, z0, zg, zg

    gap = vec_dot(x.unsqueeze(1) - pts, norms)  # (N, S)
    c_val, load = contact_potential(gap, body_radius, body_k)
    active = load > 0.0
    rel = (x - current).unsqueeze(1) - disp
    f_val, f_grad = friction_work(rel, norms, friction * load, epsilon)
    c_val = jt.where(active, c_val, 0.0)
    f_val = jt.where(active, f_val, 0.0)

    vc = c_val.sum() if need_value else None
    vf = f_val.sum() if need_value else None
    gc = None
    gf = None
    if need_grad:
        act3 = active.unsqueeze(-1)
        gc = jt.where(act3, -load.unsqueeze(-1) * norms, 0.0).sum(dim=1)
        gf = jt.where(act3, f_grad, 0.0).sum(dim=1)
    return vc, vf, gc, gf


def _cloth_contact_terms(
    x: jt.Var, current: jt.Var, faces: jt.Var, edges: jt.Var, cloth_pairs,
    radius: float, stiffness: float, friction: float, epsilon: float, edge_eps: float,
    *, need_value: bool, need_grad: bool, split_grads: bool,
):
    n_verts = int(x.shape[0])
    z0 = jt.zeros((1,), dtype=jt.float32)[0]
    vc = z0 if need_value else None
    vf = z0 if need_value else None
    gc = jt.zeros((n_verts, 3), dtype=jt.float32) if need_grad else None
    gf = jt.zeros((n_verts, 3), dtype=jt.float32) if (need_grad and split_grads) else None

    if cloth_pairs is None or stiffness == 0.0:
        return vc, vf, gc, gf

    radius = float(radius)
    stiffness = float(stiffness)
    friction = float(friction)
    epsilon = float(epsilon)
    edge_eps = float(edge_eps)

    opt = use_optimized()
    grad_id_parts = []
    c_force_parts = []
    f_force_parts = []
    delta_x = (x - current) if opt else None

    def _accumulate_pairs(ids_list, w_list, sep):
        nonlocal vc, vf, gc, gf
        dist = vec_norm(sep)
        finite = safe_isfinite(dist)
        in_range = bool_and(finite, dist < radius)
        if need_value:
            vc = vc + jt.where(bool_not(finite), dist, 0.0).sum()
        if opt:
            act = bool_and(in_range, dist > 0.0)
            sep_s = jt.where(act.unsqueeze(-1), sep, jt.zeros_like(sep))
            dist_s = jt.where(act, dist, radius)
            val_a, load_raw = contact_potential(dist_s, radius, stiffness)
            norm_a = jt.where(act.unsqueeze(-1), sep_s / jt.maximum(dist_s.unsqueeze(-1), 1.0e-30), jt.zeros_like(sep_s))
            load_a = jt.where(act, load_raw, jt.zeros_like(load_raw))
            rel = (
                w_list[0].unsqueeze(-1) * delta_x[ids_list[0]]
                + w_list[1].unsqueeze(-1) * delta_x[ids_list[1]]
                + w_list[2].unsqueeze(-1) * delta_x[ids_list[2]]
                + w_list[3].unsqueeze(-1) * delta_x[ids_list[3]]
            )
            work_a, slip_g_a = friction_work(rel, norm_a, friction * load_a, epsilon)
            if need_value:
                vc = vc + jt.where(in_range, val_a, 0.0).sum()
                vf = vf + jt.where(act, work_a, 0.0).sum()
            if need_grad:
                c_force = -load_a.unsqueeze(-1) * norm_a
                all_ids = jt.concat(ids_list, dim=0)
                all_w = jt.concat(w_list, dim=0).unsqueeze(-1)
                grad_id_parts.append(all_ids)
                if split_grads:
                    c_force_parts.append(all_w * jt.concat((c_force, c_force, c_force, c_force), dim=0))
                    f_force_parts.append(all_w * jt.concat((slip_g_a, slip_g_a, slip_g_a, slip_g_a), dim=0))
                else:
                    tot = c_force + slip_g_a
                    c_force_parts.append(all_w * jt.concat((tot, tot, tot, tot), dim=0))
            return
        a_idx = jt.where(in_range)[0]
        if int(a_idx.numel()) == 0:
            return
        sep_a = sep[a_idx]
        dist_a = dist[a_idx]
        val_a, load_raw = contact_potential(dist_a, radius, stiffness)
        pos_d = dist_a > 0.0
        norm_a = jt.where(pos_d.unsqueeze(-1), sep_a / jt.maximum(dist_a.unsqueeze(-1), 1.0e-30), jt.zeros_like(sep_a))
        load_a = jt.where(pos_d, load_raw, jt.zeros_like(load_raw))

        ids_a = [cid[a_idx] for cid in ids_list]
        w_a = [cw[a_idx] for cw in w_list]
        rel = jt.zeros_like(sep_a)
        for cid, cw in zip(ids_a, w_a):
            rel = rel + cw.unsqueeze(-1) * (x[cid] - current[cid])
        work_a, slip_g_a = friction_work(rel, norm_a, friction * load_a, epsilon)

        if need_value:
            vc = vc + val_a.sum()
            vf = vf + work_a.sum()
        if need_grad:
            c_force = -load_a.unsqueeze(-1) * norm_a
            all_ids = jt.concat(ids_a, dim=0)
            all_w = jt.concat(w_a, dim=0).unsqueeze(-1)
            if split_grads:
                gc = gc + scatter_add_vec3(all_ids, all_w * jt.concat([c_force] * len(ids_a), dim=0), n_verts)
                gf = gf + scatter_add_vec3(all_ids, all_w * jt.concat([slip_g_a] * len(ids_a), dim=0), n_verts)
            else:
                tot_force = c_force + slip_g_a
                gc = gc + scatter_add_vec3(all_ids, all_w * jt.concat([tot_force] * len(ids_a), dim=0), n_verts)

    n_vt = int(cloth_pairs.vertex_ids.numel())
    n_ee = int(cloth_pairs.edge_a.numel())
    if n_vt == 0 and n_ee == 0:
        return vc, vf, gc, gf

    max_coord = jt.maximum(1.0, jt.abs(x).max())
    cutoff = radius + 40.0 * separation_eps(max_coord)
    cutoff_sq = cutoff * cutoff

    if use_native():
        return cloth_contact_simt(
            x.float32(), current.float32(), faces.int32(), edges.int32(), cloth_pairs,
            radius, stiffness, friction, epsilon, edge_eps, cutoff_sq,
            need_value=need_value, need_grad=need_grad, split_grads=split_grads,
        )

    if n_vt > 0:
        v_ids = cloth_pairs.vertex_ids
        f_ids = cloth_pairs.face_ids
        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        fa_p, fb_p, fc_p = x[f0], x[f1], x[f2]
        f_lo = jt.minimum(fa_p, jt.minimum(fb_p, fc_p))
        f_hi = jt.maximum(fa_p, jt.maximum(fb_p, fc_p))
        px, py, pz = x[:, 0], x[:, 1], x[:, 2]
        vpx, vpy, vpz = px[v_ids], py[v_ids], pz[v_ids]
        f_lo_x, f_lo_y, f_lo_z = f_lo[:, 0], f_lo[:, 1], f_lo[:, 2]
        f_hi_x, f_hi_y, f_hi_z = f_hi[:, 0], f_hi[:, 1], f_hi[:, 2]
        dx = jt.maximum(0.0, jt.maximum(f_lo_x[f_ids] - vpx, vpx - f_hi_x[f_ids]))
        dy = jt.maximum(0.0, jt.maximum(f_lo_y[f_ids] - vpy, vpy - f_hi_y[f_ids]))
        dz = jt.maximum(0.0, jt.maximum(f_lo_z[f_ids] - vpz, vpz - f_hi_z[f_ids]))
        gap_d2 = dx * dx + dy * dy + dz * dz
        ok = bool_or(gap_d2 <= cutoff_sq, bool_not(safe_isfinite(gap_d2)))
        keep = jt.where(ok)[0]
        if int(keep.numel()) > 0:
            i0 = v_ids[keep]
            fk = f_ids[keep]
            i1, i2, i3 = f0[fk], f1[fk], f2[fk]
            p, a, b, c = x[i0], fa_p[fk], fb_p[fk], fc_p[fk]
            closest, bary = triangle_closest_point(a, b, c, p)
            sep = p - closest
            ones = jt.ones((int(keep.numel()),), dtype=jt.float32)
            _accumulate_pairs([i0, i1, i2, i3], [ones, -bary[:, 0], -bary[:, 1], -bary[:, 2]], sep)

    if n_ee > 0:
        ea = cloth_pairs.edge_a
        eb = cloth_pairs.edge_b
        e0, e1 = edges[:, 0], edges[:, 1]
        ea_p, eb_p = x[e0], x[e1]
        e_lo = jt.minimum(ea_p, eb_p)
        e_hi = jt.maximum(ea_p, eb_p)
        e_lo_x, e_lo_y, e_lo_z = e_lo[:, 0], e_lo[:, 1], e_lo[:, 2]
        e_hi_x, e_hi_y, e_hi_z = e_hi[:, 0], e_hi[:, 1], e_hi[:, 2]
        dx = jt.maximum(0.0, jt.maximum(e_lo_x[ea] - e_hi_x[eb], e_lo_x[eb] - e_hi_x[ea]))
        dy = jt.maximum(0.0, jt.maximum(e_lo_y[ea] - e_hi_y[eb], e_lo_y[eb] - e_hi_y[ea]))
        dz = jt.maximum(0.0, jt.maximum(e_lo_z[ea] - e_hi_z[eb], e_lo_z[eb] - e_hi_z[ea]))
        gap_d2 = dx * dx + dy * dy + dz * dz
        ok = bool_or(gap_d2 <= cutoff_sq, bool_not(safe_isfinite(gap_d2)))
        keep = jt.where(ok)[0]
        if int(keep.numel()) > 0:
            eak, ebk = ea[keep], eb[keep]
            i0, i1 = e0[eak], e1[eak]
            i2, i3 = e0[ebk], e1[ebk]
            a, b, c, d = ea_p[eak], eb_p[eak], ea_p[ebk], eb_p[ebk]
            s, t = _closest_edge_edge_st(a, b, c, d, edge_eps)
            sep = (a + s.unsqueeze(-1) * (b - a)) - (c + t.unsqueeze(-1) * (d - c))
            _accumulate_pairs([i0, i1, i2, i3], [1.0 - s, s, t - 1.0, -t], sep)

    if opt and need_grad and grad_id_parts:
        g_ids = grad_id_parts[0] if len(grad_id_parts) == 1 else jt.concat(grad_id_parts, dim=0)
        g_cf = c_force_parts[0] if len(c_force_parts) == 1 else jt.concat(c_force_parts, dim=0)
        gc = scatter_add_vec3(g_ids, g_cf, n_verts)
        if split_grads:
            g_ff = f_force_parts[0] if len(f_force_parts) == 1 else jt.concat(f_force_parts, dim=0)
            gf = scatter_add_vec3(g_ids, g_ff, n_verts)

    return vc, vf, gc, gf


class Energy:
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.has_cloth_elasticity = model.tets is None
        self.faces_i32 = model.faces.int32()
        self.hinges_i32 = model.bending_indices.int32()
        self.edges_i32 = model.edges.int32()
        n_verts = len(model.rest)
        zeros = jt.zeros((n_verts,), dtype=jt.float32)
        self._gravity_vec = jt.stack((zeros, float(model.config.gravity) * model.vertex_mass, zeros), dim=-1)
        if self.has_cloth_elasticity:
            self._face_scatter = StaticGatherScatter(to_numpy(model.faces), n_verts)
            self._hinge_scatter = StaticGatherScatter(to_numpy(model.bending_indices), n_verts)
            if int(self.faces_i32.shape[0]) > 0:
                dm = model.dm_inverse
                self._dm_cols = (
                    dm[:, 0, 0:1].clone(), dm[:, 0, 1:2].clone(),
                    dm[:, 1, 0:1].clone(), dm[:, 1, 1:2].clone(),
                )
                self._face_cols = (
                    self.faces_i32[:, 0].clone(), self.faces_i32[:, 1].clone(), self.faces_i32[:, 2].clone(),
                )
            else:
                self._dm_cols = None
                self._face_cols = None
            if int(self.hinges_i32.shape[0]) > 0:
                self._hinge_cols = (
                    self.hinges_i32[:, 0].clone(), self.hinges_i32[:, 1].clone(),
                    self.hinges_i32[:, 2].clone(), self.hinges_i32[:, 3].clone(),
                )
            else:
                self._hinge_cols = None
        else:
            self._face_scatter = None
            self._hinge_scatter = None
            self._dm_cols = None
            self._face_cols = None
            self._hinge_cols = None

    def _params(self, body_stiffness, cloth_stiffness):
        config = self.model.config
        material = self.model.material
        body_k = float(config.body_contact_stiffness if body_stiffness is None else body_stiffness)
        cloth_k = float(config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness)
        cloth_fric = float(material.friction if material.cloth_friction is None else material.cloth_friction)
        epsilon = float(config.friction_eps * config.dt)
        bulk, slope = _stretching_coefficients(material)
        return config, material, body_k, cloth_k, cloth_fric, epsilon, bulk, slope

    def evaluate_with_total_grad(
        self, candidate: jt.Var, inertial: jt.Var, current: jt.Var, body_contact=None,
        *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
    ):
        config, material, body_k, cloth_k, cloth_fric, epsilon, bulk, slope = self._params(
            body_stiffness, cloth_stiffness,
        )
        n_verts = int(candidate.shape[0])
        dt = float(config.dt)
        inv_dt2 = 1.0 / (dt * dt)
        mass = self.model.vertex_mass
        disp = candidate - inertial

        v_in = (0.5 * inv_dt2 * mass * vec_norm_sq(disp)).sum()
        g_tot = (inv_dt2 * mass).unsqueeze(-1) * disp + self._gravity_vec
        v_gr = (float(config.gravity) * mass * candidate[:, 1]).sum()

        v_bc, v_bf, g_bc, g_bf = _body_contact_terms(
            candidate, current, body_contact,
            float(config.body_contact_radius), body_k, float(material.friction), epsilon,
            need_value=True, need_grad=True,
        )
        g_tot = g_tot + g_bc + g_bf

        v_st = jt.zeros((1,), dtype=jt.float32)[0]
        v_be = jt.zeros((1,), dtype=jt.float32)[0]
        if self.has_cloth_elasticity:
            v_st, g_st = _stretching_terms(
                candidate, self.faces_i32, self.model.dm_inverse, self.model.face_area,
                float(material.tri_ke), bulk, slope, n_verts, need_value=True, need_grad=True,
                face_scatter=self._face_scatter, dm_cols=self._dm_cols, face_cols=self._face_cols,
            )
            v_be, g_be = _bending_terms(
                candidate, self.hinges_i32, self.model.bending_weight, n_verts,
                need_value=True, need_grad=True, hinge_scatter=self._hinge_scatter, hinge_cols=self._hinge_cols,
            )
            g_tot = g_tot + g_st + g_be

        v_cc, v_cf, g_cc, _ = _cloth_contact_terms(
            candidate, current, self.faces_i32, self.edges_i32, cloth_pairs,
            float(config.cloth_contact_radius), cloth_k, cloth_fric, epsilon, float(self.solver_config.edge_eps),
            need_value=True, need_grad=True, split_grads=False,
        )
        g_tot = g_tot + g_cc
        total = v_in + v_st + v_be + v_gr + v_bc + v_bf + v_cc + v_cf
        return total, g_tot

    def evaluate(
        self, candidate: jt.Var, inertial: jt.Var, current: jt.Var, body_contact=None,
        *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
    ):
        differentiate = (not jt.flags.no_grad) and (not candidate.is_stop_grad())
        config, material, body_k, cloth_k, cloth_fric, epsilon, bulk, slope = self._params(
            body_stiffness, cloth_stiffness,
        )
        n_verts = int(candidate.shape[0])
        dt = float(config.dt)
        inv_dt2 = 1.0 / (dt * dt)
        mass = self.model.vertex_mass
        disp = candidate - inertial

        v_in = (0.5 * inv_dt2 * mass * vec_norm_sq(disp)).sum()
        v_gr = (float(config.gravity) * mass * candidate[:, 1]).sum()
        g_in = (inv_dt2 * mass).unsqueeze(-1) * disp if differentiate else None
        g_gr = self._gravity_vec if differentiate else None

        v_bc, v_bf, g_bc, g_bf = _body_contact_terms(
            candidate, current, body_contact,
            float(config.body_contact_radius), body_k, float(material.friction), epsilon,
            need_value=True, need_grad=differentiate,
        )

        if self.has_cloth_elasticity:
            v_st, g_st = _stretching_terms(
                candidate, self.faces_i32, self.model.dm_inverse, self.model.face_area,
                float(material.tri_ke), bulk, slope, n_verts, need_value=True, need_grad=differentiate,
                face_scatter=self._face_scatter, dm_cols=self._dm_cols, face_cols=self._face_cols,
            )
            v_be, g_be = _bending_terms(
                candidate, self.hinges_i32, self.model.bending_weight, n_verts,
                need_value=True, need_grad=differentiate, hinge_scatter=self._hinge_scatter, hinge_cols=self._hinge_cols,
            )
        else:
            v_st = jt.zeros((1,), dtype=jt.float32)[0]
            v_be = jt.zeros((1,), dtype=jt.float32)[0]
            g_st = jt.zeros((n_verts, 3), dtype=jt.float32) if differentiate else None
            g_be = jt.zeros((n_verts, 3), dtype=jt.float32) if differentiate else None

        v_cc, v_cf, g_cc, g_cf = _cloth_contact_terms(
            candidate, current, self.faces_i32, self.edges_i32, cloth_pairs,
            float(config.cloth_contact_radius), cloth_k, cloth_fric, epsilon, float(self.solver_config.edge_eps),
            need_value=True, need_grad=differentiate, split_grads=True,
        )

        values = jt.stack((v_in, v_st, v_be, v_gr, v_bc, v_bf, v_cc, v_cf), dim=0)
        if differentiate:
            gradients = jt.stack((g_in, g_st, g_be, g_gr, g_bc, g_bf, g_cc, g_cf), dim=0)
            values = EnergyTerms.apply(candidate, values, gradients, None)
            return values.sum(), {name: values[i] for i, name in enumerate(TERM_NAMES)}
        arr = to_numpy(values).ravel()
        return float(arr.sum()), {name: float(arr[i]) for i, name in enumerate(TERM_NAMES)}

    def gradient(
        self, candidate: jt.Var, inertial: jt.Var, current: jt.Var, body_contact=None,
        *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
        out: jt.Var | None = None,
    ) -> jt.Var:
        config, material, body_k, cloth_k, cloth_fric, epsilon, bulk, slope = self._params(
            body_stiffness, cloth_stiffness,
        )
        n_verts = int(candidate.shape[0])
        dt = float(config.dt)
        inv_dt2 = 1.0 / (dt * dt)
        mass = self.model.vertex_mass

        g_tot = (inv_dt2 * mass).unsqueeze(-1) * (candidate - inertial) + self._gravity_vec

        _, _, g_bc, g_bf = _body_contact_terms(
            candidate, current, body_contact,
            float(config.body_contact_radius), body_k, float(material.friction), epsilon,
            need_value=False, need_grad=True,
        )
        g_tot = g_tot + g_bc + g_bf

        if self.has_cloth_elasticity:
            _, g_st = _stretching_terms(
                candidate, self.faces_i32, self.model.dm_inverse, self.model.face_area,
                float(material.tri_ke), bulk, slope, n_verts, need_value=False, need_grad=True,
                face_scatter=self._face_scatter, dm_cols=self._dm_cols, face_cols=self._face_cols,
            )
            _, g_be = _bending_terms(
                candidate, self.hinges_i32, self.model.bending_weight, n_verts,
                need_value=False, need_grad=True, hinge_scatter=self._hinge_scatter, hinge_cols=self._hinge_cols,
            )
            g_tot = g_tot + g_st + g_be

        _, _, g_cc, _ = _cloth_contact_terms(
            candidate, current, self.faces_i32, self.edges_i32, cloth_pairs,
            float(config.cloth_contact_radius), cloth_k, cloth_fric, epsilon, float(self.solver_config.edge_eps),
            need_value=False, need_grad=True, split_grads=False,
        )
        g_tot = g_tot + g_cc
        if out is not None:
            out.assign(g_tot)
            return out
        return g_tot
