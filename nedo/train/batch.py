"""100% Pure-Jittor packed training batch execution (CPU & GPU, zero Warp/CUDA)."""

from dataclasses import dataclass

import jittor as jt
import numpy as np

from ..collision.body import triangle_closest_point
from ..collision.separators import _closest_edge_edge_st, separation_eps
from ..energy.physical import Energy, _normal_derivative, _stretching_coefficients
from ..nn.network import MeshGraph, _segment_reduce, forward_packed, packed_node_features
from ..ops import (
    as_var,
    bool_and,
    bool_not,
    bool_or,
    safe_all,
    safe_isfinite,
    safe_min,
    scatter_add_vec3,
    to_numpy,
    vec_cross,
    vec_dot,
    vec_norm,
    vec_norm_sq,
)
from ..solver.solver import StepResult
from ..state import History


@dataclass
class EpisodeCache:
    """Reusable per-step gradient cache across consecutive optimizer iterations."""

    grad: jt.Var | None = None
    grad_key: tuple[float, float] | None = None
    pending_grad: tuple[tuple[float, float], jt.Var] | None = None

    def commit_gradient(self):
        if self.pending_grad is not None:
            self.grad_key, self.grad = self.pending_grad
            self.pending_grad = None

    def clear_gradient(self):
        self.grad = None
        self.grad_key = None
        self.pending_grad = None


class _TotalEnergy(jt.Function):
    def execute(self, candidate: jt.Var, total: jt.Var, summed_gradient: jt.Var, node_ids: jt.Var):
        self.summed_gradient = summed_gradient
        self.node_ids = node_ids
        return total

    def grad(self, grad_output: jt.Var):
        return grad_output[self.node_ids].unsqueeze(-1) * self.summed_gradient, None, None, None


def join_graphs(graphs) -> MeshGraph:
    nbrs = []
    dsts = []
    inv_degs = []
    v_off = 0
    all_sym = True
    for g in graphs:
        g_dst, g_inv = g._ensure_scatter()
        nbrs.append(g.neighbors + v_off)
        dsts.append(g_dst + v_off)
        inv_degs.append(g_inv)
        v_off += g.vertices
        all_sym = all_sym and bool(g.symmetric)

    gather_table = None
    transpose_table = None
    if graphs and all(g.gather_table is not None and g.transpose_table is not None for g in graphs):
        d_max = max(int(g.gather_table.shape[1]) for g in graphs)
        gt_parts = []
        v_cur = 0
        for g in graphs:
            nv = g.vertices
            gt = jt.where(g.gather_table < nv, g.gather_table + v_cur, v_off)
            if int(gt.shape[1]) < d_max:
                pad = jt.full((nv, d_max - int(gt.shape[1])), v_off, dtype=jt.int32)
                gt = jt.concat((gt, pad), dim=1)
            gt_parts.append(gt)
            v_cur += nv
        gather_table = jt.concat(gt_parts, dim=0)
        if all_sym:
            transpose_table = gather_table
        else:
            td_max = max(int(g.transpose_table.shape[1]) for g in graphs)
            tt_parts = []
            v_cur = 0
            for g in graphs:
                nv = g.vertices
                tt = jt.where(g.transpose_table < nv, g.transpose_table + v_cur, v_off)
                if int(tt.shape[1]) < td_max:
                    pad = jt.full((nv, td_max - int(tt.shape[1])), v_off, dtype=jt.int32)
                    tt = jt.concat((tt, pad), dim=1)
                tt_parts.append(tt)
                v_cur += nv
            transpose_table = jt.concat(tt_parts, dim=0)

    return MeshGraph(
        neighbors=jt.concat(nbrs, dim=0) if nbrs else jt.empty((0,), dtype=jt.int32),
        row_ptr=None,
        dst_ids=jt.concat(dsts, dim=0) if dsts else jt.empty((0,), dtype=jt.int32),
        inv_degree=jt.concat(inv_degs, dim=0) if inv_degs else jt.empty((0, 1), dtype=jt.float32),
        num_vertices=v_off,
        symmetric=all_sym,
        gather_table=gather_table,
        transpose_table=transpose_table,
    )


def _build_node_ids(sizes: list[int]) -> jt.Var:
    arr = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    return as_var(arr, jt.int32)


def _split_by_sizes(tensor: jt.Var, sizes: list[int]) -> list[jt.Var]:
    out = []
    offset = 0
    for s in sizes:
        out.append(tensor[offset:offset + s].clone())
        offset += s
    return out


def _friction_work_vec(relative: jt.Var, normal: jt.Var, load: jt.Var, eps: jt.Var):
    tangent = relative - vec_dot(relative, normal, keepdims=True) * normal
    distance = vec_norm(tangent)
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


def _can_pack_energy(group) -> bool:
    if len(group) <= 1:
        return False
    for ep in group:
        en = ep.solver.energy
        if type(en) is not Energy or not en.has_cloth_elasticity:
            return False
        bc = ep.state.body_contact
        if bc is not None and int(bc.collision_points.shape[1]) != 1:
            return False
    return True


def _evaluate_packed_batch(group, sizes, keys, x: jt.Var, node_ids: jt.Var, *, need_value: bool):
    """Evaluate total energy (optional) and analytical gradient across all B cloth episodes in one GPU pass."""
    b_size = len(group)
    n_verts = int(x.shape[0])

    # Collect per-episode physical parameters into tiny (B,) arrays
    inv_dt2_np = np.empty(b_size, dtype=np.float32)
    grav_np = np.empty(b_size, dtype=np.float32)
    mu_np = np.empty(b_size, dtype=np.float32)
    bulk_np = np.empty(b_size, dtype=np.float32)
    slope_np = np.empty(b_size, dtype=np.float32)
    b_rad_np = np.empty(b_size, dtype=np.float32)
    b_k_np = np.empty(b_size, dtype=np.float32)
    b_fric_np = np.empty(b_size, dtype=np.float32)
    eps_np = np.empty(b_size, dtype=np.float32)
    c_rad_np = np.empty(b_size, dtype=np.float32)
    c_k_np = np.empty(b_size, dtype=np.float32)
    c_fric_np = np.empty(b_size, dtype=np.float32)

    has_any_body = False
    for i, (ep, (bk, ck)) in enumerate(zip(group, keys)):
        en = ep.solver.energy
        cfg, mat, body_k, cloth_k, cloth_fric, eps, bulk, slope = en._params(bk, ck)
        dt = float(cfg.dt)
        inv_dt2_np[i] = 1.0 / (dt * dt)
        grav_np[i] = float(cfg.gravity)
        mu_np[i] = float(mat.tri_ke)
        bulk_np[i] = bulk
        slope_np[i] = slope
        b_rad_np[i] = float(cfg.body_contact_radius)
        if ep.state.body_contact is not None and body_k > 0.0:
            b_k_np[i] = body_k
            has_any_body = True
        else:
            b_k_np[i] = 0.0
        b_fric_np[i] = float(mat.friction)
        eps_np[i] = eps
        c_rad_np[i] = float(cfg.cloth_contact_radius)
        c_k_np[i] = cloth_k
        c_fric_np[i] = cloth_fric

    inv_dt2_ep = as_var(inv_dt2_np, jt.float32)
    grav_ep = as_var(grav_np, jt.float32)
    mu_ep = as_var(mu_np, jt.float32)
    bulk_ep = as_var(bulk_np, jt.float32)
    slope_ep = as_var(slope_np, jt.float32)
    b_rad_ep = as_var(b_rad_np, jt.float32)
    b_k_ep = as_var(b_k_np, jt.float32)
    b_fric_ep = as_var(b_fric_np, jt.float32)
    eps_ep = as_var(eps_np, jt.float32)
    c_rad_ep = as_var(c_rad_np, jt.float32)
    c_k_ep = as_var(c_k_np, jt.float32)
    c_fric_ep = as_var(c_fric_np, jt.float32)

    # 1. Inertia + Gravity
    inertial = jt.concat([e.state.inertial for e in group], dim=0)
    current = jt.concat([e.state.positions for e in group], dim=0)
    mass = jt.concat([e.solver.model.vertex_mass for e in group], dim=0)
    inv_dt2_v = inv_dt2_ep[node_ids]
    grav_v = grav_ep[node_ids]
    disp = x - inertial
    zeros_v = jt.zeros((n_verts,), dtype=jt.float32)
    g_tot = (inv_dt2_v * mass).unsqueeze(-1) * disp + jt.stack((zeros_v, grav_v * mass, zeros_v), dim=-1)
    totals = (
        _segment_reduce(0.5 * inv_dt2_v * mass * vec_norm_sq(disp) + grav_v * mass * x[:, 1], "add", node_ids, b_size)
        if need_value else None
    )

    # 2. Body Contact (all episodes packed)
    if has_any_body:
        b_pts_list, b_disp_list, b_norm_list = [], [], []
        for ep, sz in zip(group, sizes):
            bc = ep.state.body_contact
            if bc is not None:
                b_pts_list.append(bc.collision_points[:, 0, :])
                b_disp_list.append(bc.collision_displacement[:, 0, :])
                b_norm_list.append(bc.collision_normals[:, 0, :])
            else:
                z = jt.zeros((sz, 3), dtype=jt.float32)
                b_pts_list.append(z)
                b_disp_list.append(z)
                b_norm_list.append(z)
        b_pts = jt.concat(b_pts_list, dim=0)
        b_disp = jt.concat(b_disp_list, dim=0)
        b_norms = jt.concat(b_norm_list, dim=0)
        b_rad_v = b_rad_ep[node_ids]
        b_k_v = b_k_ep[node_ids]
        b_fric_v = b_fric_ep[node_ids]
        eps_v = eps_ep[node_ids]

        gap = vec_dot(x - b_pts, b_norms)
        pen = jt.maximum(b_rad_v - gap, 0.0)
        load = b_k_v * (pen / b_rad_v) * pen
        active = load > 0.0
        rel = (x - current) - b_disp
        f_val, f_grad = _friction_work_vec(rel, b_norms, b_fric_v * load, eps_v)
        g_tot = g_tot + jt.where(active.unsqueeze(-1), f_grad - load.unsqueeze(-1) * b_norms, 0.0)
        if need_value:
            c_val = load * pen * (1.0 / 3.0)
            totals = totals + _segment_reduce(jt.where(active, c_val + f_val, 0.0), "add", node_ids, b_size)

    # 3. Stretching (all faces packed)
    face_list, dm_list, area_list, face_counts = [], [], [], []
    v_off = 0
    for ep, sz in zip(group, sizes):
        en = ep.solver.energy
        nf = int(en.faces_i32.shape[0])
        face_counts.append(nf)
        if nf > 0:
            face_list.append(en.faces_i32 + v_off)
            dm_list.append(ep.solver.model.dm_inverse)
            area_list.append(ep.solver.model.face_area)
        v_off += sz
    faces_all = jt.concat(face_list, dim=0) if face_list else jt.empty((0, 3), dtype=jt.int32)
    if int(faces_all.shape[0]) > 0:
        dm_all = jt.concat(dm_list, dim=0)
        area_all = jt.concat(area_list, dim=0)
        face_ep_ids = as_var(np.repeat(np.arange(b_size, dtype=np.int32), face_counts), jt.int32)
        mu_f = mu_ep[face_ep_ids]
        bulk_f = bulk_ep[face_ep_ids]
        slope_f = slope_ep[face_ep_ids]

        fi, fj, fk = faces_all[:, 0], faces_all[:, 1], faces_all[:, 2]
        a = x[fj] - x[fi]
        b = x[fk] - x[fi]
        dm00, dm01 = dm_all[:, 0, 0:1], dm_all[:, 0, 1:2]
        dm10, dm11 = dm_all[:, 1, 0:1], dm_all[:, 1, 1:2]
        f0 = a * dm00 + b * dm10
        f1 = a * dm01 + b * dm11
        cross = vec_cross(f0, f1)
        det = vec_dot(cross, cross)
        ratio = jt.sqrt(jt.maximum(det, 1.0e-20))
        below = det < 1.0e-20

        if need_value:
            inv = vec_dot(f0, f0) + vec_dot(f1, f1)
            density = 0.5 * mu_f * (inv - 2.0 * ratio) + 0.5 * bulk_f * (ratio - 1.0) * (ratio - 1.0)
            density = jt.where(below, density + slope_f * (det - 1.0e-20), density)
            totals = totals + _segment_reduce(area_all * density, "add", face_ep_ids, b_size)

        deriv = jt.where(below, slope_f, (bulk_f * (ratio - 1.0) - mu_f) / (2.0 * ratio))
        d2 = (2.0 * deriv).unsqueeze(-1)
        mu_u = mu_f.unsqueeze(-1)
        area_u = area_all.unsqueeze(-1)
        p0 = area_u * (mu_u * f0 + d2 * vec_cross(f1, cross))
        p1 = area_u * (mu_u * f1 + d2 * vec_cross(cross, f0))
        g1 = p0 * dm00 + p1 * dm01
        g2 = p0 * dm10 + p1 * dm11
        g_tot = g_tot + scatter_add_vec3(
            jt.concat((fi, fj, fk), dim=0),
            jt.concat((-g1 - g2, g1, g2), dim=0),
            n_verts,
        )

    # 4. Bending (all hinges packed)
    hinge_list, bw_list, hinge_counts = [], [], []
    v_off = 0
    for ep, sz in zip(group, sizes):
        en = ep.solver.energy
        nh = int(en.hinges_i32.shape[0])
        hinge_counts.append(nh)
        if nh > 0:
            hinge_list.append(en.hinges_i32 + v_off)
            bw_list.append(ep.solver.model.bending_weight)
        v_off += sz
    if hinge_list:
        hinges_all = jt.concat(hinge_list, dim=0)
        bw_all = jt.concat(bw_list, dim=0)
        hi, hj, hk, hl = hinges_all[:, 0], hinges_all[:, 1], hinges_all[:, 2], hinges_all[:, 3]
        x0, x1, x2, x3 = x[hi], x[hj], x[hk], x[hl]
        a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
        first, second, edge = vec_cross(a, b), vec_cross(c, d), x3 - x2
        al, bl, el = vec_norm(first), vec_norm(second), vec_norm(edge)
        valid = bool_and(al >= 1.0e-6, bl >= 1.0e-6, el >= 1.0e-6)
        safe_al = jt.where(valid, al, 1.0)
        safe_bl = jt.where(valid, bl, 1.0)
        safe_el = jt.where(valid, el, 1.0)
        n1 = first / safe_al.unsqueeze(-1)
        n2 = second / safe_bl.unsqueeze(-1)
        tangent = edge / safe_el.unsqueeze(-1)
        cross = vec_cross(n1, n2)
        cosine = vec_dot(n1, n2)
        sine = vec_dot(tangent, cross)
        angle = jt.atan2(sine, cosine)

        if need_value:
            hinge_ep_ids = as_var(np.repeat(np.arange(b_size, dtype=np.int32), hinge_counts), jt.int32)
            totals = totals + _segment_reduce(
                jt.where(valid, 0.5 * bw_all * angle * angle, 0.0), "add", hinge_ep_ids, b_size,
            )

        denom = jt.maximum(cosine * cosine + sine * sine, 1.0e-30)
        scale = jt.where(valid, bw_all * angle / denom, 0.0)
        dc = (-sine * scale).unsqueeze(-1)
        ds = (cosine * scale).unsqueeze(-1)
        g1 = _normal_derivative(n1, safe_al, dc * n2 + ds * vec_cross(n2, tangent))
        g2 = _normal_derivative(n2, safe_bl, dc * n1 + ds * vec_cross(tangent, n1))
        ge = _normal_derivative(tangent, safe_el, ds * cross)
        ga = vec_cross(b, g1)
        gb = vec_cross(g1, a)
        gc = vec_cross(d, g2)
        gd = vec_cross(g2, c)
        mask3 = valid.unsqueeze(-1)
        g_tot = g_tot + scatter_add_vec3(
            jt.concat((hi, hj, hk, hl), dim=0),
            jt.concat((
                jt.where(mask3, -ga - gb, 0.0),
                jt.where(mask3, -gc - gd, 0.0),
                jt.where(mask3, ga + gd - ge, 0.0),
                jt.where(mask3, gb + gc + ge, 0.0),
            ), dim=0),
            n_verts,
        )

    # 5. Cloth Contact (all VT and EE pairs packed across active episodes)
    vt_v_list, vt_f_list, vt_counts = [], [], []
    ee_a_list, ee_b_list, ee_counts = [], [], []
    edge_list = []
    v_off = f_off = e_off = 0
    for i, (ep, sz) in enumerate(zip(group, sizes)):
        en = ep.solver.energy
        nf = int(en.faces_i32.shape[0])
        ne = int(en.edges_i32.shape[0])
        if ne > 0:
            edge_list.append(en.edges_i32 + v_off)
        pairs = ep.state.collision_snapshot.contacts if ep.state.collision_snapshot is not None else None
        if pairs is not None and c_k_np[i] > 0.0:
            n_vt = int(pairs.vertex_ids.numel())
            n_ee = int(pairs.edge_a.numel())
            if n_vt > 0:
                vt_v_list.append(pairs.vertex_ids + v_off)
                vt_f_list.append(pairs.face_ids + f_off)
            if n_ee > 0:
                ee_a_list.append(pairs.edge_a + e_off)
                ee_b_list.append(pairs.edge_b + e_off)
            vt_counts.append(n_vt)
            ee_counts.append(n_ee)
        else:
            vt_counts.append(0)
            ee_counts.append(0)
        v_off += sz
        f_off += nf
        e_off += ne

    if vt_v_list or ee_a_list:
        max_coord = jt.maximum(1.0, jt.abs(x).max())
        max_c_rad = float(c_rad_np.max())
        cutoff = max_c_rad + 40.0 * separation_eps(max_coord)
        cutoff_sq = cutoff * cutoff

        def _accum_packed_pairs(ids_list, w_list, sep, pair_ep_ids):
            nonlocal g_tot, totals
            dist = vec_norm(sep)
            finite = safe_isfinite(dist)
            rad_p = c_rad_ep[pair_ep_ids]
            in_range = bool_and(finite, dist < rad_p)
            if need_value:
                totals = totals + _segment_reduce(jt.where(bool_not(finite), dist, 0.0), "add", pair_ep_ids, b_size)
            a_idx = jt.where(in_range)[0]
            if int(a_idx.numel()) == 0:
                return
            sep_a = sep[a_idx]
            dist_a = dist[a_idx]
            ep_a = pair_ep_ids[a_idx]
            rad_a = c_rad_ep[ep_a]
            k_a = c_k_ep[ep_a]
            fric_a = c_fric_ep[ep_a]
            eps_a = eps_ep[ep_a]

            pen_a = jt.maximum(rad_a - dist_a, 0.0)
            load_raw = k_a * (pen_a / rad_a) * pen_a
            val_a = load_raw * pen_a * (1.0 / 3.0)
            pos_d = dist_a > 0.0
            norm_a = jt.where(pos_d.unsqueeze(-1), sep_a / jt.maximum(dist_a.unsqueeze(-1), 1.0e-30), jt.zeros_like(sep_a))
            load_a = jt.where(pos_d, load_raw, jt.zeros_like(load_raw))

            ids_a = [cid[a_idx] for cid in ids_list]
            w_a = [cw[a_idx] for cw in w_list]
            rel = jt.zeros_like(sep_a)
            for cid, cw in zip(ids_a, w_a):
                rel = rel + cw.unsqueeze(-1) * (x[cid] - current[cid])
            work_a, slip_g_a = _friction_work_vec(rel, norm_a, fric_a * load_a, eps_a)

            if need_value:
                totals = totals + _segment_reduce(val_a + work_a, "add", ep_a, b_size)
            tot_force = slip_g_a - load_a.unsqueeze(-1) * norm_a
            all_ids = jt.concat(ids_a, dim=0)
            all_w = jt.concat(w_a, dim=0).unsqueeze(-1)
            g_tot = g_tot + scatter_add_vec3(all_ids, all_w * jt.concat([tot_force] * len(ids_a), dim=0), n_verts)

        if vt_v_list:
            v_ids = jt.concat(vt_v_list, dim=0)
            f_ids = jt.concat(vt_f_list, dim=0)
            vt_ep = as_var(np.repeat(np.arange(b_size, dtype=np.int32), vt_counts), jt.int32)
            f0, f1, f2 = faces_all[:, 0], faces_all[:, 1], faces_all[:, 2]
            fa_p, fb_p, fc_p = x[f0], x[f1], x[f2]
            f_lo = jt.minimum(fa_p, jt.minimum(fb_p, fc_p))
            f_hi = jt.maximum(fa_p, jt.maximum(fb_p, fc_p))
            vp = x[v_ids]
            dx = jt.maximum(0.0, jt.maximum(f_lo[f_ids, 0] - vp[:, 0], vp[:, 0] - f_hi[f_ids, 0]))
            dy = jt.maximum(0.0, jt.maximum(f_lo[f_ids, 1] - vp[:, 1], vp[:, 1] - f_hi[f_ids, 1]))
            dz = jt.maximum(0.0, jt.maximum(f_lo[f_ids, 2] - vp[:, 2], vp[:, 2] - f_hi[f_ids, 2]))
            gap_d2 = dx * dx + dy * dy + dz * dz
            keep = jt.where(bool_or(gap_d2 <= cutoff_sq, bool_not(safe_isfinite(gap_d2))))[0]
            if int(keep.numel()) > 0:
                i0 = v_ids[keep]
                fk = f_ids[keep]
                i1, i2, i3 = f0[fk], f1[fk], f2[fk]
                p, a, b, c = vp[keep], fa_p[fk], fb_p[fk], fc_p[fk]
                closest, bary = triangle_closest_point(a, b, c, p)
                sep = p - closest
                ones = jt.ones((int(keep.numel()),), dtype=jt.float32)
                _accum_packed_pairs([i0, i1, i2, i3], [ones, -bary[:, 0], -bary[:, 1], -bary[:, 2]], sep, vt_ep[keep])

        if ee_a_list:
            edges_all = jt.concat(edge_list, dim=0)
            ea = jt.concat(ee_a_list, dim=0)
            eb = jt.concat(ee_b_list, dim=0)
            ee_ep = as_var(np.repeat(np.arange(b_size, dtype=np.int32), ee_counts), jt.int32)
            edge_eps = float(group[0].solver.config.edge_eps)
            e0, e1 = edges_all[:, 0], edges_all[:, 1]
            ea_p, eb_p = x[e0], x[e1]
            e_lo = jt.minimum(ea_p, eb_p)
            e_hi = jt.maximum(ea_p, eb_p)
            dx = jt.maximum(0.0, jt.maximum(e_lo[ea, 0] - e_hi[eb, 0], e_lo[eb, 0] - e_hi[ea, 0]))
            dy = jt.maximum(0.0, jt.maximum(e_lo[ea, 1] - e_hi[eb, 1], e_lo[eb, 1] - e_hi[ea, 1]))
            dz = jt.maximum(0.0, jt.maximum(e_lo[ea, 2] - e_hi[eb, 2], e_lo[eb, 2] - e_hi[ea, 2]))
            gap_d2 = dx * dx + dy * dy + dz * dz
            keep = jt.where(bool_or(gap_d2 <= cutoff_sq, bool_not(safe_isfinite(gap_d2))))[0]
            if int(keep.numel()) > 0:
                eak, ebk = ea[keep], eb[keep]
                i0, i1 = e0[eak], e1[eak]
                i2, i3 = e0[ebk], e1[ebk]
                a, b, c, d = ea_p[eak], eb_p[eak], ea_p[ebk], eb_p[ebk]
                s, t = _closest_edge_edge_st(a, b, c, d, edge_eps)
                sep = (a + s.unsqueeze(-1) * (b - a)) - (c + t.unsqueeze(-1) * (d - c))
                _accum_packed_pairs([i0, i1, i2, i3], [1.0 - s, s, t - 1.0, -t], sep, ee_ep[keep])

    return totals, g_tot


class TrainingBatch:
    def __init__(self, network):
        self.network = network

    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return [], None, True, []
        completed, losses = self.iterate(
            episodes, selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
        )
        if not completed:
            return [], None, True, []
        params = list(self.network.parameters())
        loss = losses.sum()
        grads = jt.grad(loss, params)
        # Single fused device finiteness check across all parameter gradients (1 host sync, ACL-safe)
        non_empty = [safe_all(safe_isfinite(g)).int32() for g in grads if int(g.numel()) > 0]
        finite = bool(safe_min(jt.stack(non_empty, dim=0)).item()) if non_empty else True
        return completed, losses.detach(), finite, grads

    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return [], None

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states = [e.state for e in group]
        b_size = len(group)
        candidate = jt.concat([s.candidate for s in states], dim=0).detach()

        offset = 0
        pin_indices = []
        pin_targets = []
        for episode, size in zip(group, sizes):
            if episode.solver.has_pins:
                pin_indices.append(episode.solver.pin_indices + offset)
                pin_targets.append(episode.control.pin_targets)
            offset += size
        pins = jt.concat(pin_indices, dim=0) if pin_indices else None
        targets = jt.concat(pin_targets, dim=0) if pin_targets else None
        if pins is not None:
            candidate = candidate.clone()
            candidate[pins] = targets
        pinned = jt.concat([e.solver.model.pinned for e in group], dim=0)

        graph = join_graphs([e.solver.graph for e in group])
        lengths = as_var(np.asarray(sizes, dtype=np.int64), jt.int64)
        node_ids = _build_node_ids(sizes)
        keys = [(float(body_stiffness), float(cloth_stiffness) if e.cloth_contact else 0.0) for e in group]
        can_pack = _can_pack_energy(group)

        # Compute per-episode input gradients (using cache when valid; packed GPU pass on full cache miss)
        cache_hits = [
            (getattr(e, "_cache", None) is not None and e._cache.grad_key == key and e._cache.grad is not None)
            for e, key in zip(group, keys)
        ]
        with jt.no_grad():
            if all(cache_hits):
                gradient = jt.concat([e._cache.grad for e in group], dim=0)
            elif can_pack and not any(cache_hits):
                _, gradient = _evaluate_packed_batch(group, sizes, keys, candidate, node_ids, need_value=False)
            else:
                grad_parts = []
                offset = 0
                for episode, size, key, hit in zip(group, sizes, keys, cache_hits):
                    if hit:
                        grad_parts.append(episode._cache.grad)
                    else:
                        bk, ck = key
                        st = episode.state
                        g = episode.solver.energy.gradient(
                            candidate[offset:offset + size],
                            st.inertial,
                            st.positions,
                            st.body_contact,
                            cloth_pairs=st.collision_snapshot.contacts,
                            body_stiffness=bk,
                            cloth_stiffness=ck,
                        )
                        grad_parts.append(g)
                    offset += size
                gradient = jt.concat(grad_parts, dim=0)

        history = History(
            jt.concat([s.history.last_gradient[0] for s in states], dim=0),
            jt.concat([s.history.last_update[0] for s in states], dim=0),
            jt.concat([s.history.log_scale for s in states], dim=0),
        )

        features, raw_gradient = packed_node_features(
            gradient=gradient, history=history, pinned=pinned,
            lengths=lengths, node_ids=node_ids,
        )
        updates, log_scales = forward_packed(self.network, features, graph, history.log_scale, lengths, node_ids)
        proposal = candidate + updates
        if pins is not None:
            proposal = proposal.clone()
            proposal[pins] = targets

        # Compute post-step total energy + analytical gradient (packed GPU pass when homogeneous cloth batch)
        with jt.no_grad():
            prop_det = proposal.detach()
            if can_pack:
                after_raw, proposal_grad = _evaluate_packed_batch(
                    group, sizes, keys, prop_det, node_ids, need_value=True,
                )
            else:
                after_list = []
                pgrad_list = []
                offset = 0
                for episode, size, key in zip(group, sizes, keys):
                    bk, ck = key
                    st = episode.state
                    val, pg = episode.solver.energy.evaluate_with_total_grad(
                        prop_det[offset:offset + size],
                        st.inertial,
                        st.positions,
                        st.body_contact,
                        cloth_pairs=st.collision_snapshot.contacts,
                        body_stiffness=bk,
                        cloth_stiffness=ck,
                    )
                    after_list.append(val.reshape(1))
                    pgrad_list.append(pg)
                    offset += size
                after_raw = jt.concat(after_list, dim=0)
                proposal_grad = jt.concat(pgrad_list, dim=0)
        after = _TotalEnergy.apply(proposal, after_raw, proposal_grad, node_ids)

        # On-GPU stability check per episode (copies only B booleans instead of entire proposal tensor)
        tiny = float(np.finfo(np.float32).tiny)
        prop_v_ok = safe_isfinite(prop_det).int32().min(dim=-1)
        prop_ep_ok = _segment_reduce((1 - prop_v_ok).float32(), "add", node_ids, b_size) == 0
        ls_flat = log_scales.detach().reshape(b_size, -1)
        ls_ep_ok = bool_and(safe_isfinite(ls_flat), jt.exp(ls_flat) >= tiny).int32().min(dim=-1) > 0
        ep_ok_jt = bool_and(safe_isfinite(after_raw), ls_ep_ok, prop_ep_ok)
        episode_ok = to_numpy(ep_ok_jt).astype(bool).tolist()

        if not all(episode_ok):
            valid_selected = [index for index, ok in zip(selected, episode_ok) if ok]
            return self.iterate(
                episodes, valid_selected,
                body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
            )

        positions = _split_by_sizes(prop_det, sizes)
        grad_slices = _split_by_sizes(raw_gradient.detach(), sizes)
        update_slices = _split_by_sizes((prop_det - candidate).detach(), sizes)
        next_grads = _split_by_sizes(proposal_grad.detach(), sizes)
        log_scale_slices = _split_by_sizes(log_scales.detach(), [1] * b_size)
        after_slices = _split_by_sizes(after.detach(), [1] * b_size)

        for row, (episode, key) in enumerate(zip(group, keys)):
            cache = getattr(episode, "_cache", None)
            if cache is not None:
                cache.pending_grad = (key, next_grads[row])

        completed = [
            (index, StepResult(
                positions[row],
                History(
                    grad_slices[row].reshape(1, sizes[row], 3),
                    update_slices[row].reshape(1, sizes[row], 3),
                    log_scale_slices[row],
                ),
                after_slices[row][0],
            ))
            for row, index in enumerate(selected)
        ]
        return completed, after


def prepare_batch(episodes):
    with jt.no_grad():
        for episode in episodes:
            state = episode.state
            solver = episode.solver
            control = episode.control
            if solver.body_query is not None:
                cull_r = max(0.10, 10.0 * float(solver.model.config.body_contact_radius))
                state.body_contact = solver.body_query.query(
                    state.positions, control.body_next, control.body_current, cull_radius=cull_r,
                )
            else:
                state.body_contact = None
            if state.previous_velocity is None:
                state.previous_velocity = state.velocity.clone()
            state.inertial, target = solver.predict(state, control)
            state.candidate = target.detach().clone()
            state.collision_snapshot = solver.detect(state.candidate)
            state.iteration = 0
            if state.history is None:
                state.history = solver.network.initial_history(state.positions.reshape(1, *state.positions.shape))
            episode._cache.clear_gradient()
