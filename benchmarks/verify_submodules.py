"""Zero-dataset 4-submodule exact parity benchmark against the frozen Official NeDO Golden baseline:
1. Collision Detection (Detector VT/EE, SurfaceDetector, 2-component BodyContactQuery)
2. Physical Energy & Analytical Gradients (10 cloth/contact/friction/stitch/attachment terms + TetEnergy + cross_contact)
3. Pretrained Weights (checkpoints/2026-12-05.pt) Network Forward Output (FP32 LearnedOptimizer + optional FusedOptimizer)
4. DAT Truncation on Identical Penetrating Inputs (DAT.project & BodyDAT.project + 0-intersection invariant)

Compatible across NeDO-Jittor `main` (CUDA/Warp/Triton) as well as `pure-jittor`, `opt/musa`, and `opt/ascend`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

if "--device" in sys.argv:
    _d_idx = sys.argv.index("--device")
    if _d_idx + 1 < len(sys.argv) and sys.argv[_d_idx + 1] == "cpu":
        os.environ.setdefault("use_cuda", "0")

import jittor as jt
import numpy as np
from scipy.spatial import cKDTree


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.linalg.norm((a - b).astype(np.float64))
    ref = max(np.linalg.norm(b.astype(np.float64)), 1e-12)
    return float(diff / ref)


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = max(np.linalg.norm(af) * np.linalg.norm(bf), 1e-18)
    return float(np.dot(af, bf) / denom)


def _tri_aabb_bsphere(verts: np.ndarray, faces: np.ndarray):
    tris = verts[faces]
    mn = tris.min(axis=1)
    mx = tris.max(axis=1)
    ctr = 0.5 * (mn + mx)
    rad = np.linalg.norm(mx - ctr, axis=1)
    return tris, mn, mx, ctr, rad


def _exact_seg_tri(p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    mask = np.abs(a) > 1e-12
    if not mask.any():
        return mask
    f = np.zeros_like(a)
    f[mask] = 1.0 / a[mask]
    s = p0 - v0
    u = f * np.einsum("ij,ij->i", s, h)
    mask &= (u > eps) & (u < 1.0 - eps)
    if not mask.any():
        return mask
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", d, q)
    mask &= (v > eps) & (u + v < 1.0 - eps)
    if not mask.any():
        return mask
    t = f * np.einsum("ij,ij->i", e2, q)
    mask &= (t > eps) & (t < 1.0 - eps)
    return mask


def _narrow_tri_tri_hits(ta: np.ndarray, tb: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    if len(ia) == 0:
        return np.zeros(0, dtype=bool)
    A = ta[ia]
    B = tb[ib]
    hit = np.zeros(len(ia), dtype=bool)
    edges = ((0, 1), (1, 2), (2, 0))
    for e0, e1 in edges:
        rem = ~hit
        if not rem.any():
            break
        hit[rem] |= _exact_seg_tri(A[rem, e0], A[rem, e1], B[rem, 0], B[rem, 1], B[rem, 2])
    for e0, e1 in edges:
        rem = ~hit
        if not rem.any():
            break
        hit[rem] |= _exact_seg_tri(B[rem, e0], B[rem, e1], A[rem, 0], A[rem, 1], A[rem, 2])
    return hit


def count_self_intersections(verts: np.ndarray, faces: np.ndarray) -> tuple[int, int]:
    if len(faces) == 0:
        return 0, 0
    ta, mna, mxa, ca, ra = _tri_aabb_bsphere(verts.astype(np.float64), faces)
    rmax = float(ra.max())
    tree = cKDTree(ca)
    pairs = tree.query_pairs(r=2.0 * rmax + 1e-6, output_type="ndarray")
    if len(pairs) == 0:
        return 0, 0
    ia, ib = pairs[:, 0], pairs[:, 1]
    ov = np.all((mxa[ia] >= mna[ib]) & (mxa[ib] >= mna[ia]), axis=1)
    ia, ib = ia[ov], ib[ov]
    if len(ia) == 0:
        return 0, 0
    fa_p, fb_p = faces[ia], faces[ib]
    shared = (
        (fa_p[:, 0:1] == fb_p).any(axis=1)
        | (fa_p[:, 1:2] == fb_p).any(axis=1)
        | (fa_p[:, 2:3] == fb_p).any(axis=1)
    )
    ia, ib = ia[~shared], ib[~shared]
    if len(ia) == 0:
        return 0, 0
    hit = _narrow_tri_tri_hits(ta, ta, ia, ib)
    cnt = int(hit.sum())
    return cnt, cnt


def count_cloth_body_intersections(
    cloth_verts: np.ndarray,
    cloth_faces: np.ndarray,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    large_radius_thresh: float = 0.08,
) -> int:
    if len(cloth_faces) == 0 or len(body_faces) == 0:
        return 0
    ta, mna, mxa, ca, ra = _tri_aabb_bsphere(cloth_verts.astype(np.float64), cloth_faces)
    tb, mnb, mxb, cb, rb = _tri_aabb_bsphere(body_verts.astype(np.float64), body_faces)
    small_mask = rb <= large_radius_thresh
    small_idx = np.nonzero(small_mask)[0]
    large_idx = np.nonzero(~small_mask)[0]

    ia_parts: list[np.ndarray] = []
    ib_parts: list[np.ndarray] = []
    if len(small_idx) > 0:
        tree_a = cKDTree(ca)
        tree_b = cKDTree(cb[small_idx])
        rmax = float(ra.max() + rb[small_idx].max())
        lists = tree_a.query_ball_tree(tree_b, r=rmax + 1e-6)
        counts = [len(x) for x in lists]
        tot = sum(counts)
        if tot > 0:
            ia_s = np.repeat(np.arange(len(cloth_faces), dtype=np.int32), counts)
            ib_local = np.fromiter((j for sub in lists for j in sub), dtype=np.int32, count=tot)
            ib_s = small_idx[ib_local].astype(np.int32)
            ov = np.all((mxa[ia_s] >= mnb[ib_s]) & (mxb[ib_s] >= mna[ia_s]), axis=1)
            if ov.any():
                ia_parts.append(ia_s[ov])
                ib_parts.append(ib_s[ov])
    if len(large_idx) > 0:
        for start in range(0, len(large_idx), 256):
            l_sub = large_idx[start : start + 256]
            ov2d = np.all(
                (mxa[:, None, :] >= mnb[None, l_sub, :]) & (mxb[None, l_sub, :] >= mna[:, None, :]),
                axis=2,
            )
            r_idx, c_idx = np.nonzero(ov2d)
            if len(r_idx) > 0:
                ia_parts.append(r_idx.astype(np.int32))
                ib_parts.append(l_sub[c_idx].astype(np.int32))
    if not ia_parts:
        return 0
    ia = np.concatenate(ia_parts)
    ib = np.concatenate(ib_parts)
    return int(_narrow_tri_tri_hits(ta, tb, ia, ib).sum())


def _build_grid_sheet(nx: int, ny: int, x_span: float, y_span: float, z0: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.5 * x_span, 0.5 * x_span, nx, dtype=np.float32)
    ys = np.linspace(-0.5 * y_span, 0.5 * y_span, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([gx, gy, np.full_like(gx, z0)], axis=-1).reshape(-1, 3)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00, v10 = i * ny + j, (i + 1) * ny + j
            v01, v11 = i * ny + (j + 1), (i + 1) * ny + (j + 1)
            if (i + j) % 2 == 0:
                faces.extend(([v00, v10, v11], [v00, v11, v01]))
            else:
                faces.extend(([v00, v10, v01], [v10, v11, v01]))
    return verts, np.asarray(faces, dtype=np.int64)


def _build_two_sheet_cloth_fixture_np() -> dict:
    rng = np.random.default_rng(20261214)
    v0, f0 = _build_grid_sheet(10, 10, 0.18, 0.18, 0.004)
    v1, f1 = _build_grid_sheet(10, 10, 0.18, 0.18, -0.004)
    nv0 = len(v0)
    rest_np = np.concatenate([v0, v1], axis=0)
    faces_np = np.concatenate([f0, f1 + nv0], axis=0)

    pos_prev = rest_np.copy()
    pos_prev[:nv0, 2] = 0.0011 + 0.00025 * np.sin(22.0 * pos_prev[:nv0, 0]) * np.cos(18.0 * pos_prev[:nv0, 1])
    pos_prev[nv0:, 2] = -0.0005 + 0.00020 * np.cos(19.0 * pos_prev[nv0:, 0])
    theta = np.deg2rad(11.0)
    rot2 = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    pos_prev[nv0:, :2] = pos_prev[nv0:, :2] @ rot2.T

    disp = rng.normal(0.0, 0.00015, size=pos_prev.shape).astype(np.float32)
    disp[:nv0, 0] += 0.0015
    disp[:nv0, 2] -= 0.0002
    pos_curr = pos_prev + disp
    pos_inert = pos_prev + 1.25 * disp + np.array([0.0, -0.0003, 0.0], dtype=np.float32)

    pinned_np = np.zeros(len(rest_np), dtype=bool)
    pinned_np[[0, 9, nv0, nv0 + 9]] = True
    stitch_idx = np.array([[j, nv0 + j, nv0 + j + 1] for j in range(1, 7)], dtype=np.int64)
    stitch_rat = np.linspace(0.25, 0.75, len(stitch_idx), dtype=np.float32)
    att_ids = np.array([45, 55, nv0 + 45, nv0 + 55], dtype=np.int64)

    box_v = np.array(
        [
            [-0.06, -0.06, -0.060], [0.06, -0.06, -0.060], [0.06, 0.06, -0.060], [-0.06, 0.06, -0.060],
            [-0.06, -0.06, -0.0023], [0.06, -0.06, -0.0023], [0.06, 0.06, -0.0023], [-0.06, 0.06, -0.0023],
        ],
        dtype=np.float32,
    )
    box_f = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    panel_v, panel_f = _build_grid_sheet(5, 5, 0.10, 0.10, 0.0029)
    panel_v[:, 2] += 0.004 * (panel_v[:, 0] ** 2 + panel_v[:, 1] ** 2)
    body_prev_np = np.concatenate([box_v, panel_v], axis=0)
    body_faces_np = np.concatenate([box_f, panel_f.astype(np.int32) + len(box_v)], axis=0)
    body_curr_np = body_prev_np + np.array([0.0008, -0.0005, 0.0001], dtype=np.float32)
    att_targets_np = pos_curr[att_ids] + np.array([0.003, -0.002, 0.0025], dtype=np.float32)

    return {
        "rest": rest_np.copy(),
        "faces": faces_np,
        "pos_prev": pos_prev,
        "pos_curr": pos_curr,
        "pos_inert": pos_inert,
        "pinned": pinned_np,
        "stitch_indices": stitch_idx,
        "stitch_ratios": stitch_rat,
        "attachment_ids": att_ids,
        "attachment_targets": att_targets_np,
        "body_prev": body_prev_np,
        "body_curr": body_curr_np,
        "body_faces": body_faces_np,
        "nv_sheet": nv0,
    }


def _build_tet_fixture_np() -> dict:
    rng = np.random.default_rng(20261215)

    def make_block(nx: int, ny: int, nz: int, h: float, offset: tuple[float, float, float]):
        verts = [[offset[0] + i * h, offset[1] + j * h, offset[2] + k * h]
                 for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)]
        verts_arr = np.asarray(verts, dtype=np.float32)

        def vid(i: int, j: int, k: int) -> int:
            return (i * (ny + 1) + j) * (nz + 1) + k

        tets = []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    v000, v100 = vid(i, j, k), vid(i + 1, j, k)
                    v010, v110 = vid(i, j + 1, k), vid(i + 1, j + 1, k)
                    v001, v101 = vid(i, j, k + 1), vid(i + 1, j, k + 1)
                    v011, v111 = vid(i, j + 1, k + 1), vid(i + 1, j + 1, k + 1)
                    for t in (
                        [v000, v100, v110, v101], [v000, v110, v010, v011],
                        [v000, v001, v101, v011], [v110, v111, v011, v101],
                        [v000, v110, v101, v011],
                    ):
                        p = verts_arr[t]
                        if np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]], axis=-1)) < 0:
                            t[2], t[3] = t[3], t[2]
                        tets.append(t)
        return verts_arr, np.asarray(tets, dtype=np.int64)

    v0, t0 = make_block(2, 2, 2, 0.025, (0.0, 0.0, 0.0))
    v1, t1 = make_block(2, 2, 2, 0.025, (0.0, 0.0, 0.12))
    nv0 = len(v0)
    rest = np.concatenate([v0, v1], axis=0)
    tets = np.concatenate([t0, t1 + nv0], axis=0)

    pos_prev = rest.copy()
    pos_prev[nv0:, 2] -= 0.064
    pos_curr = pos_prev + rng.normal(0.0, 0.0018, size=rest.shape).astype(np.float32)
    pos_curr[:, 0] += 0.12 * pos_prev[:, 2]
    pos_inert = pos_prev + 1.2 * (pos_curr - pos_prev)
    density = np.where(np.arange(len(tets)) < len(t0), 400.0, 1200.0).astype(np.float32)
    stiff_scale = np.where(np.arange(len(tets)) % 2 == 0, 1.0, 2.5).astype(np.float32)
    pinned = np.zeros(len(rest), dtype=bool)
    pinned[:4] = True
    return {
        "rest": rest, "tets": tets, "pos_prev": pos_prev, "pos_curr": pos_curr,
        "pos_inert": pos_inert, "density": density, "stiffness_scale": stiff_scale, "pinned": pinned,
    }


def evaluate_all_four_submodules(repo_dir: Path, device: str = "auto", backend: str = "auto", fault: str | None = None):
    repo_str = str(repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    try:
        from nedo.cuda_ops import clone_gpu, cuda_sync, from_numpy_gpu, init_cuda, to_numpy_gpu, zeros_like_gpu
        init_cuda()
        as_var_fn = from_numpy_gpu
        to_np_fn = to_numpy_gpu
        sync_fn = cuda_sync
        clone_fn = clone_gpu
        zeros_like_fn = zeros_like_gpu
        runtime_desc = f"jittor {jt.__version__} (cuda_ops)"
    except ImportError:
        from nedo.backend import resolve_runtime
        from nedo.ops import as_var, to_numpy
        rt = resolve_runtime(device, backend)
        as_var_fn = as_var
        to_np_fn = to_numpy
        sync_fn = lambda: jt.sync_all(True)
        clone_fn = lambda x: x.clone()
        zeros_like_fn = lambda x: jt.zeros_like(x)
        runtime_desc = f"jittor {jt.__version__} (device={rt.device}, backend={rt.backend})"

    from nedo.collision import BodyContactQuery, DAT, Detector, SurfaceDetector
    from nedo.collision.joint import BodyDAT, JointBodyConfig
    from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial, inference_weights, load_checkpoint
    from nedo.energy import Energy, StitchEnergy, TetEnergy, cross_contact, scalar_terms
    from nedo.model import ModelBuilder, TetModelBuilder
    from nedo.nn.network import LearnedOptimizer, MeshGraph
    from nedo.state import ContactSnapshot, History

    try:
        from nedo.nn.fused import FusedOptimizer
    except ImportError:
        FusedOptimizer = None

    def _canonical_vt_keys(vertex_ids: jt.Var, face_ids: jt.Var, num_faces: int) -> np.ndarray:
        v = to_np_fn(vertex_ids).astype(np.int64)
        f = to_np_fn(face_ids).astype(np.int64)
        return np.unique(v * max(num_faces, 1) + f) if len(v) else np.empty(0, dtype=np.int64)

    def _canonical_ee_keys(edge_a: jt.Var, edge_b: jt.Var, num_edges: int) -> np.ndarray:
        ea = to_np_fn(edge_a).astype(np.int64)
        eb = to_np_fn(edge_b).astype(np.int64)
        if not len(ea):
            return np.empty(0, dtype=np.int64)
        return np.unique(np.minimum(ea, eb) * max(num_edges, 1) + np.maximum(ea, eb))

    cf_np = _build_two_sheet_cloth_fixture_np()
    tf_np = _build_tet_fixture_np()

    cloth_fix = {
        "rest": as_var_fn(cf_np["rest"], jt.float32),
        "faces": as_var_fn(cf_np["faces"], jt.int64),
        "pos_prev": as_var_fn(cf_np["pos_prev"], jt.float32),
        "pos_curr": as_var_fn(cf_np["pos_curr"], jt.float32),
        "pos_inert": as_var_fn(cf_np["pos_inert"], jt.float32),
        "pinned": as_var_fn(cf_np["pinned"], jt.bool),
        "stitch_indices": as_var_fn(cf_np["stitch_indices"], jt.int64),
        "stitch_ratios": as_var_fn(cf_np["stitch_ratios"], jt.float32),
        "attachment_ids": as_var_fn(cf_np["attachment_ids"], jt.int64),
        "attachment_targets": as_var_fn(cf_np["attachment_targets"], jt.float32),
        "body_prev": as_var_fn(cf_np["body_prev"], jt.float32),
        "body_curr": as_var_fn(cf_np["body_curr"], jt.float32),
        "body_faces": as_var_fn(cf_np["body_faces"], jt.int32),
        "nv_sheet": cf_np["nv_sheet"],
    }
    tet_fix = {
        "rest": as_var_fn(tf_np["rest"], jt.float32),
        "tets": as_var_fn(tf_np["tets"], jt.int64),
        "pos_prev": as_var_fn(tf_np["pos_prev"], jt.float32),
        "pos_curr": as_var_fn(tf_np["pos_curr"], jt.float32),
        "pos_inert": as_var_fn(tf_np["pos_inert"], jt.float32),
        "density": as_var_fn(tf_np["density"], jt.float32),
        "stiffness_scale": as_var_fn(tf_np["stiffness_scale"], jt.float32),
        "pinned": as_var_fn(tf_np["pinned"], jt.bool),
    }

    mat = Material(density=0.25, tri_ke=15.0, tri_ka=25.0, edge_ke=0.001, friction=0.6, cloth_friction=0.7)
    phys = PhysicsConfig(
        dt=1.0 / 300.0, gravity=9.81, body_contact_radius=0.004, body_contact_stiffness=1200.0,
        cloth_contact_radius=0.0025, cloth_contact_stiffness=1000.0, friction_eps=0.01,
    )
    scfg = SolverConfig(iterations=10, dat=True, query_radius=0.02, filter_rings=2)

    cloth_model = ModelBuilder(
        cloth_fix["rest"], cloth_fix["faces"], pinned=cloth_fix["pinned"],
        stitches=(cloth_fix["stitch_indices"], cloth_fix["stitch_ratios"]),
    ).build(mat, phys, filter_rings=scfg.filter_rings)

    tet_mat = TetMaterial(density=1000.0, young_modulus=80000.0, poisson_ratio=0.35, lame_shift=True)
    tet_model = TetModelBuilder(
        tet_fix["rest"], tet_fix["tets"], pinned=tet_fix["pinned"],
        tet_density=tet_fix["density"], tet_stiffness_scale=tet_fix["stiffness_scale"],
    ).build(tet_mat, phys, filter_rings=2)

    det = Detector(cloth_model, scfg)
    _ = det.detect(cloth_fix["pos_curr"], scfg.query_radius, capture=False)
    sync_fn()

    # 1. Collision Detection
    t0 = time.perf_counter()
    cloth_pairs = det.detect(cloth_fix["pos_curr"], scfg.query_radius, capture=False)
    vt_keys = _canonical_vt_keys(cloth_pairs.vertex_ids, cloth_pairs.face_ids, len(cloth_model.faces))
    ee_keys = _canonical_ee_keys(cloth_pairs.edge_a, cloth_pairs.edge_b, len(cloth_model.edges))
    if fault == "collision":
        vt_keys = vt_keys[:-3]

    vt_dropped = ee_dropped = 0
    if "vt" in getattr(det, "buffers", {}) and scfg.vt_buffer_size is not None:
        vt_dropped = int(np.maximum(to_np_fn(det.buffers["vt"][1]) - scfg.vt_buffer_size, 0).sum())
    if "ee" in getattr(det, "buffers", {}) and scfg.ee_buffer_size is not None:
        ee_dropped = int(np.maximum(to_np_fn(det.buffers["ee"][1]) - scfg.ee_buffer_size, 0).sum())

    leaked_vt = int(np.isin(vt_keys, to_np_fn(cloth_model.vertex_triangle_filter)).sum())
    leaked_ee = int(np.isin(ee_keys, to_np_fn(cloth_model.edge_edge_filter)).sum())

    surf_det = SurfaceDetector(tet_model, scfg)
    tet_pairs = surf_det.detect(tet_fix["pos_curr"], scfg.query_radius, capture=False)
    tet_vt_keys = _canonical_vt_keys(tet_pairs.vertex_ids, tet_pairs.face_ids, len(tet_model.faces))
    tet_ee_keys = _canonical_ee_keys(tet_pairs.edge_a, tet_pairs.edge_b, len(tet_model.edges))

    bquery = BodyContactQuery(cloth_fix["body_faces"])
    bcontact = bquery.query(cloth_fix["pos_curr"], cloth_fix["body_curr"], cloth_fix["body_prev"])
    b_pts = to_np_fn(bcontact.collision_points)
    b_nrm = to_np_fn(bcontact.collision_normals)
    b_dsp = to_np_fn(bcontact.collision_displacement)
    sync_fn()
    t_col = time.perf_counter() - t0

    # 2. Energy & Analytical Gradients
    t1 = time.perf_counter()
    base_energy = Energy(cloth_model, scfg)
    full_cloth_energy = StitchEnergy(
        base_energy, cloth_fix["stitch_indices"], cloth_fix["stitch_ratios"], 250.0,
        cloth_fix["attachment_ids"], 500.0,
    )
    full_cloth_energy.targets = cloth_fix["attachment_targets"]

    with jt.no_grad():
        val_total, terms_dict = full_cloth_energy.evaluate(
            cloth_fix["pos_curr"], cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs,
        )
        terms_scalar = scalar_terms(terms_dict)
        terms_scalar["total"] = float(to_np_fn(val_total).ravel()[0]) if isinstance(val_total, jt.Var) else float(val_total)
        grad_analytical = full_cloth_energy.gradient(
            cloth_fix["pos_curr"], cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs,
        )
        if fault == "gradient":
            grad_analytical = grad_analytical * 1.03
        grad_np = to_np_fn(grad_analytical)

    x_ag = clone_fn(cloth_fix["pos_curr"])
    x_ag.start_grad()
    val_base_ag, _ = base_energy.evaluate(
        x_ag, cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs,
    )
    grad_ag = jt.grad(val_base_ag, x_ag)
    with jt.no_grad():
        grad_base_analytical = base_energy.gradient(
            cloth_fix["pos_curr"], cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs,
        )
    ag_vs_analytic_rel_l2 = _rel_l2(to_np_fn(grad_ag), to_np_fn(grad_base_analytical))

    cons_model = ModelBuilder(
        cloth_fix["rest"], cloth_fix["faces"], pinned=cloth_fix["pinned"],
        stitches=(cloth_fix["stitch_indices"], cloth_fix["stitch_ratios"]),
    ).build(Material(density=0.25, tri_ke=15.0, tri_ka=25.0, edge_ke=0.001, friction=0.0, cloth_friction=0.0), phys, filter_rings=scfg.filter_rings)
    cons_energy = StitchEnergy(
        Energy(cons_model, scfg), cloth_fix["stitch_indices"], cloth_fix["stitch_ratios"], 250.0,
        cloth_fix["attachment_ids"], 500.0,
    )
    cons_energy.targets = cloth_fix["attachment_targets"]
    with jt.no_grad():
        cons_grad_np = to_np_fn(
            cons_energy.gradient(cloth_fix["pos_curr"], cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs)
        )
        fd_v_ids = np.random.default_rng(42).choice(len(cf_np["pos_curr"]), size=12, replace=False)
        eps_fd = 1.0e-4
        fd_a, fd_n = [], []
        for vid in fd_v_ids:
            for ax_i in (0, 2):
                xp_np, xm_np = cf_np["pos_curr"].copy(), cf_np["pos_curr"].copy()
                xp_np[vid, ax_i] += eps_fd
                xm_np[vid, ax_i] -= eps_fd
                ep, _ = cons_energy.evaluate(as_var_fn(xp_np, jt.float32), cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs)
                em, _ = cons_energy.evaluate(as_var_fn(xm_np, jt.float32), cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs)
                ep_f = float(to_np_fn(ep).ravel()[0]) if isinstance(ep, jt.Var) else float(ep)
                em_f = float(to_np_fn(em).ravel()[0]) if isinstance(em, jt.Var) else float(em)
                fd_n.append((ep_f - em_f) / (2.0 * eps_fd))
                fd_a.append(float(cons_grad_np[vid, ax_i]))
        cloth_fd_rel_l2 = _rel_l2(np.asarray(fd_a), np.asarray(fd_n))

        tet_energy = TetEnergy(Energy(tet_model, SolverConfig(iterations=10, dat=False)))
        tet_val, _ = tet_energy.evaluate(tet_fix["pos_curr"], tet_fix["pos_inert"], tet_fix["pos_prev"], None, cloth_pairs=None)
        tet_val_f = float(to_np_fn(tet_val).ravel()[0]) if isinstance(tet_val, jt.Var) else float(tet_val)
        tet_grad_np = to_np_fn(tet_energy.gradient(tet_fix["pos_curr"], tet_fix["pos_inert"], tet_fix["pos_prev"], None, cloth_pairs=None))
        tet_fd_a, tet_fd_n = [], []
        for vid in (5, 12, 20, 30, 41, 50):
            for ax_i in range(3):
                xp_np, xm_np = tf_np["pos_curr"].copy(), tf_np["pos_curr"].copy()
                xp_np[vid, ax_i] += eps_fd
                xm_np[vid, ax_i] -= eps_fd
                ep, _ = tet_energy.evaluate(as_var_fn(xp_np, jt.float32), tet_fix["pos_inert"], tet_fix["pos_prev"], None, cloth_pairs=None)
                em, _ = tet_energy.evaluate(as_var_fn(xm_np, jt.float32), tet_fix["pos_inert"], tet_fix["pos_prev"], None, cloth_pairs=None)
                ep_f = float(to_np_fn(ep).ravel()[0]) if isinstance(ep, jt.Var) else float(ep)
                em_f = float(to_np_fn(em).ravel()[0]) if isinstance(em, jt.Var) else float(em)
                tet_fd_n.append((ep_f - em_f) / (2.0 * eps_fd))
                tet_fd_a.append(float(tet_grad_np[vid, ax_i]))
        tet_fd_rel_l2 = _rel_l2(np.asarray(tet_fd_a), np.asarray(tet_fd_n))

        jb_cfg = JointBodyConfig(refresh_interval=1, pair_contact_stiffness=1000.0, pair_contact_radius=0.005)
        bdat_for_cc = BodyDAT(cloth_model, cloth_fix["body_curr"], as_var_fn(cf_np["body_faces"].astype(np.int64), jt.int64), scfg, jb_cfg)
        combined_prev = as_var_fn(np.concatenate((cf_np["pos_prev"], cf_np["body_prev"]), axis=0), jt.float32)
        combined_curr = clone_fn(bdat_for_cc.pack(cloth_fix["pos_curr"], cloth_fix["body_curr"]))
        bdat_for_cc.detect(combined_curr)
        cc_energy = cross_contact(
            bdat_for_cc, cloth_fix["pos_curr"], cloth_fix["body_curr"], jb_cfg.pair_contact_stiffness,
            gradient=False, previous=combined_prev, radius=jb_cfg.pair_contact_radius,
            friction=cloth_model.material.friction, current=combined_curr,
        )
        cc_val_f = float(to_np_fn(cc_energy).ravel()[0]) if isinstance(cc_energy, jt.Var) else float(cc_energy)
        cc_grad = zeros_like_fn(cloth_fix["pos_curr"])
        cc_grad_ret = cross_contact(
            bdat_for_cc, cloth_fix["pos_curr"], cloth_fix["body_curr"], jb_cfg.pair_contact_stiffness,
            gradient=True, previous=combined_prev, radius=jb_cfg.pair_contact_radius,
            friction=cloth_model.material.friction, current=combined_curr, out=cc_grad,
        )
        cc_grad_np = to_np_fn(cc_grad_ret if cc_grad_ret is not None else cc_grad)
    sync_fn()
    t_grad = time.perf_counter() - t1

    # 3. Pretrained Network Output (checkpoints/2026-12-05.pt)
    t2 = time.perf_counter()
    weights = inference_weights(load_checkpoint(repo_dir / "checkpoints" / "2026-12-05.pt"))
    network = LearnedOptimizer(**weights["config"]["network"])
    network.load_state_dict(weights["network"])
    network.eval()

    edges_np = to_np_fn(cloth_model.edges).astype(np.int64)
    n_rest = len(cloth_model.rest)
    loops_np = np.broadcast_to(np.arange(n_rest, dtype=np.int64), (2, n_rest))
    g_edges_np = np.concatenate((edges_np.T, edges_np.T[::-1], loops_np), axis=1)
    mesh_graph = MeshGraph.build(as_var_fn(g_edges_np, jt.int64), n_rest)

    net_rng = np.random.default_rng(20261205)
    last_grad_np = grad_np * 0.82 + net_rng.normal(0.0, 0.05, size=grad_np.shape).astype(np.float32)
    last_upd_np = net_rng.normal(0.0, 4.0e-4, size=grad_np.shape).astype(np.float32)
    hist_in = History(
        last_gradient=as_var_fn(last_grad_np[None], jt.float32),
        last_update=as_var_fn(last_upd_np[None], jt.float32),
        log_scale=as_var_fn(np.array([[[-7.25, -7.10, -7.40]]], dtype=np.float32), jt.float32),
    )
    grad_in_3d = as_var_fn(grad_np[None], jt.float32)
    with jt.no_grad():
        upd_fp32, hist_fp32 = network(gradient=grad_in_3d, history=hist_in, pinned=cloth_model.pinned, graph=mesh_graph)
        if fault == "network":
            upd_fp32 = upd_fp32 * 1.05
        has_fused = bool(FusedOptimizer is not None and FusedOptimizer.supports(network))
        if has_fused:
            fused_net = FusedOptimizer(network, mesh_graph, n_rest)
            upd_fused, hist_fused = fused_net(gradient=grad_in_3d, history=hist_in, pinned=cloth_model.pinned, graph=mesh_graph)
        else:
            upd_fused, hist_fused = upd_fp32, hist_fp32

    upd_fp32_np = to_np_fn(upd_fp32)
    log_scale_fp32_np = to_np_fn(hist_fp32.log_scale)
    upd_fused_np = to_np_fn(upd_fused)
    log_scale_fused_np = to_np_fn(hist_fused.log_scale)
    pin_mask_cpu = to_np_fn(cloth_model.pinned).astype(bool)
    pinned_net_max_abs = float(np.max(np.abs(to_np_fn(hist_fp32.last_gradient)[:, pin_mask_cpu, :])))
    fused_vs_fp32_rel_l2 = _rel_l2(upd_fused_np, upd_fp32_np)
    fused_vs_fp32_cos = _cosine_sim(upd_fused_np, upd_fp32_np)
    sync_fn()
    t_net = time.perf_counter() - t2

    # 4. DAT & BodyDAT Truncation on Identical Penetrating Inputs
    t3 = time.perf_counter()
    dat = DAT(cloth_model, query_radius=scfg.query_radius, gamma=scfg.dat_gamma)
    snap_curr = ContactSnapshot(clone_fn(cloth_fix["pos_curr"]), det.detect(cloth_fix["pos_curr"], scfg.query_radius, capture=False))
    nv0 = cloth_fix["nv_sheet"]
    prop_np = cf_np["pos_curr"].copy()
    r_xy = np.linalg.norm(prop_np[:nv0, :2], axis=-1)
    prop_np[:nv0][r_xy < 0.065, 2] -= 0.015
    prop_np[nv0:][r_xy < 0.065, 2] += 0.008
    prop_np[99, 0] += 0.025

    proj = dat.project(snap_curr, as_var_fn(prop_np, jt.float32), cloth_fix["pos_curr"])
    dat_pos_np = to_np_fn(proj.positions)
    if fault == "dat":
        dat_pos_np = cf_np["pos_curr"] + 1.15 * (dat_pos_np - cf_np["pos_curr"])
    dat_refresh_np = np.atleast_1d(to_np_fn(proj.needs_refresh)).copy()

    curr_np = cf_np["pos_curr"]
    faces_cpu = to_np_fn(cloth_model.faces).astype(np.int32)
    d_prop = prop_np - curr_np
    d_proj = dat_pos_np - curr_np
    move_norm = np.linalg.norm(d_prop, axis=-1)
    moving = move_norm > 1e-8
    alphas = np.ones(len(curr_np), dtype=np.float64)
    alphas[moving] = np.einsum("ij,ij->i", d_proj[moving], d_prop[moving]) / (move_norm[moving] ** 2)
    collinear_err = float(np.linalg.norm(d_proj[moving] - alphas[moving, None] * d_prop[moving], axis=-1).max())
    max_step_from_ref = float(np.linalg.norm(dat_pos_np - curr_np, axis=-1).max())
    dat_frac_np = to_np_fn(dat._fractions).copy() if hasattr(dat, "_fractions") else alphas.astype(np.float32)
    pre_dat_isect, _ = count_self_intersections(prop_np, faces_cpu)
    post_dat_isect, _ = count_self_intersections(dat_pos_np, faces_cpu)

    ground_v = np.array([[-2.0, -2.0, -0.08], [2.0, -2.0, -0.08], [2.0, 2.0, -0.08], [-2.0, 2.0, -0.08]], dtype=np.float32)
    ground_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64) + len(cf_np["body_curr"])
    jb_body_curr_np = np.concatenate((cf_np["body_curr"], ground_v), axis=0)
    jb_body_faces_np = np.concatenate((cf_np["body_faces"].astype(np.int64), ground_f), axis=0)
    jb_body_curr = as_var_fn(jb_body_curr_np, jt.float32)
    bdat = BodyDAT(cloth_model, jb_body_curr, as_var_fn(jb_body_faces_np, jt.int64), scfg, jb_cfg)

    jb_cloth_prop_np = cf_np["pos_curr"].copy()
    jb_cloth_prop_np[:, 2] -= 0.008
    jb_body_prop_np = jb_body_curr_np.copy()
    jb_body_prop_np[:8, 2] += 0.016

    c_proj, b_proj = bdat.project(
        cloth_fix["pos_curr"], jb_body_curr,
        as_var_fn(jb_cloth_prop_np, jt.float32), as_var_fn(jb_body_prop_np, jt.float32),
    )
    c_proj_np, b_proj_np = to_np_fn(c_proj), to_np_fn(b_proj)
    pre_bdat_isect = count_cloth_body_intersections(jb_cloth_prop_np, faces_cpu, jb_body_prop_np, jb_body_faces_np.astype(np.int32))
    post_bdat_isect = count_cloth_body_intersections(c_proj_np, faces_cpu, b_proj_np, jb_body_faces_np.astype(np.int32))
    sync_fn()
    t_dat = time.perf_counter() - t3

    term_names_sorted = sorted(terms_scalar.keys())
    arrays = {
        "col_vt_keys": vt_keys, "col_ee_keys": ee_keys,
        "col_tet_vt_keys": tet_vt_keys, "col_tet_ee_keys": tet_ee_keys,
        "col_body_points": b_pts, "col_body_normals": b_nrm, "col_body_disp": b_dsp,
        "grad_term_names": np.asarray(term_names_sorted),
        "grad_term_values": np.asarray([terms_scalar[k] for k in term_names_sorted], dtype=np.float64),
        "grad_cloth_full": grad_np,
        "grad_tet_value": np.asarray([tet_val_f], dtype=np.float64),
        "grad_tet": tet_grad_np,
        "grad_cross_value": np.asarray([cc_val_f], dtype=np.float64),
        "grad_cross": cc_grad_np,
        "net_upd_fp32": upd_fp32_np, "net_log_scale_fp32": log_scale_fp32_np,
        "net_upd_fused": upd_fused_np, "net_log_scale_fused": log_scale_fused_np,
        "dat_positions": dat_pos_np, "dat_fractions": dat_frac_np, "dat_refresh": dat_refresh_np,
        "bdat_cloth_positions": c_proj_np, "bdat_body_positions": b_proj_np,
    }
    invariants = {
        "runtime": runtime_desc,
        "timings_ms": {
            "1_collision_ms": round(t_col * 1000.0, 2),
            "2_gradient_ms": round(t_grad * 1000.0, 2),
            "3_network_ms": round(t_net * 1000.0, 2),
            "4_dat_ms": round(t_dat * 1000.0, 2),
            "total_ms": round((t_col + t_grad + t_net + t_dat) * 1000.0, 2),
        },
        "collision": {
            "cloth_vt_count": int(len(vt_keys)), "cloth_ee_count": int(len(ee_keys)),
            "vt_dropped": vt_dropped, "ee_dropped": ee_dropped,
            "filter_leaked_pairs": leaked_vt + leaked_ee,
        },
        "gradient": {
            "active_nonzero_terms": int(sum(1 for k, v in terms_scalar.items() if k != "total" and abs(v) > 1e-9)),
            "autograd_vs_analytic_rel_l2": round(ag_vs_analytic_rel_l2, 8),
            "cloth_vs_central_fd_rel_l2": round(cloth_fd_rel_l2, 6),
            "tet_vs_central_fd_rel_l2": round(tet_fd_rel_l2, 6),
        },
        "network": {
            "has_fused": has_fused,
            "pinned_output_max_abs": pinned_net_max_abs,
            "fused_vs_fp32_rel_l2": round(fused_vs_fp32_rel_l2, 6),
            "fused_vs_fp32_cosine": round(fused_vs_fp32_cos, 8),
        },
        "dat": {
            "dat_radius_m": round(float(dat.radius), 6),
            "max_step_from_ref_m": round(max_step_from_ref, 6),
            "ray_collinearity_max_err_m": collinear_err,
            "pre_dat_self_intersections": pre_dat_isect, "post_dat_self_intersections": post_dat_isect,
            "pre_bdat_body_intersections": pre_bdat_isect, "post_bdat_body_intersections": post_bdat_isect,
        },
    }
    return arrays, invariants


def compare_against_golden(arrays: dict, inv: dict, golden_path: Path) -> dict:
    g = dict(np.load(golden_path, allow_pickle=False))

    def set_symdiff(a: np.ndarray, b: np.ndarray) -> int:
        return int(np.setdiff1d(b, a).size + np.setdiff1d(a, b).size)

    vt_sd = set_symdiff(arrays["col_vt_keys"], g["col_vt_keys"])
    ee_sd = set_symdiff(arrays["col_ee_keys"], g["col_ee_keys"])
    tvt_sd = set_symdiff(arrays["col_tet_vt_keys"], g["col_tet_vt_keys"])
    tee_sd = set_symdiff(arrays["col_tet_ee_keys"], g["col_tet_ee_keys"])
    b_pt_err = _max_abs(arrays["col_body_points"], g["col_body_points"])
    b_nrm_err = _max_abs(arrays["col_body_normals"], g["col_body_normals"])
    b_dsp_err = _max_abs(arrays["col_body_disp"], g["col_body_disp"])
    nrm_dots = np.einsum("ijk,ijk->ij", arrays["col_body_normals"], g["col_body_normals"])
    g_nrm_valid = np.linalg.norm(g["col_body_normals"], axis=-1) > 0.5
    sign_flips = int((nrm_dots[g_nrm_valid] < 0.0).sum())

    col_ok = (
        vt_sd == 0 and ee_sd == 0 and tvt_sd == 0 and tee_sd == 0
        and inv["collision"]["vt_dropped"] == 0 and inv["collision"]["ee_dropped"] == 0
        and inv["collision"]["filter_leaked_pairs"] == 0
        and b_pt_err < 1e-5 and b_nrm_err < 1e-5 and b_dsp_err < 1e-6 and sign_flips == 0
    )

    terms_rel = _rel_l2(arrays["grad_term_values"], g["grad_term_values"])
    cloth_grad_rel = _rel_l2(arrays["grad_cloth_full"], g["grad_cloth_full"])
    tet_grad_rel = _rel_l2(arrays["grad_tet"], g["grad_tet"])
    cc_grad_rel = _rel_l2(arrays["grad_cross"], g["grad_cross"])
    grad_ok = (
        inv["gradient"]["active_nonzero_terms"] == 10
        and terms_rel < 1e-5 and cloth_grad_rel < 1e-5 and tet_grad_rel < 1e-5 and cc_grad_rel < 1e-5
        and inv["gradient"]["autograd_vs_analytic_rel_l2"] < 1e-5
        and inv["gradient"]["cloth_vs_central_fd_rel_l2"] < 3e-3
        and inv["gradient"]["tet_vs_central_fd_rel_l2"] < 3e-3
    )

    net_fp32_rel = _rel_l2(arrays["net_upd_fp32"], g["net_upd_fp32"])
    net_fp32_cos = _cosine_sim(arrays["net_upd_fp32"], g["net_upd_fp32"])
    net_ls_err = _max_abs(arrays["net_log_scale_fp32"], g["net_log_scale_fp32"])
    net_fused_rel = _rel_l2(arrays["net_upd_fused"], g["net_upd_fp32"])
    net_ok = (
        inv["network"]["pinned_output_max_abs"] == 0.0
        and net_fp32_rel < 1e-4 and net_fp32_cos > 0.999999 and net_ls_err < 1e-4
        and net_fused_rel < 5e-3 and inv["network"]["fused_vs_fp32_cosine"] > 0.99995
    )

    dat_pos_max = _max_abs(arrays["dat_positions"], g["dat_positions"])
    bdat_cloth_max = _max_abs(arrays["bdat_cloth_positions"], g["bdat_cloth_positions"])
    bdat_body_max = _max_abs(arrays["bdat_body_positions"], g["bdat_body_positions"])
    dat_ok = (
        dat_pos_max < 1e-5 and bdat_cloth_max < 1e-5 and bdat_body_max < 1e-5
        and inv["dat"]["ray_collinearity_max_err_m"] < 1e-6
        and inv["dat"]["max_step_from_ref_m"] <= inv["dat"]["dat_radius_m"] + 1e-5
        and inv["dat"]["pre_dat_self_intersections"] > 20 and inv["dat"]["post_dat_self_intersections"] == 0
        and inv["dat"]["pre_bdat_body_intersections"] > 10 and inv["dat"]["post_bdat_body_intersections"] == 0
    )

    checks = {
        "1_collision_detection": {
            "ok": col_ok, "time_ms": inv["timings_ms"]["1_collision_ms"],
            "vt_symdiff": vt_sd, "ee_symdiff": ee_sd, "tet_symdiff": tvt_sd + tee_sd,
            "bvh_point_max_err_m": round(b_pt_err, 9), "bvh_normal_sign_flips": sign_flips,
        },
        "2_gradient_computation": {
            "ok": grad_ok, "time_ms": inv["timings_ms"]["2_gradient_ms"],
            "energy_rel_err": round(terms_rel, 9), "cloth_grad_rel_l2": round(cloth_grad_rel, 9),
            "tet_grad_rel_l2": round(tet_grad_rel, 9), "cross_grad_rel_l2": round(cc_grad_rel, 9),
            "autograd_rel_l2": inv["gradient"]["autograd_vs_analytic_rel_l2"],
        },
        "3_default_network_output": {
            "ok": net_ok, "time_ms": inv["timings_ms"]["3_network_ms"],
            "fp32_rel_l2": round(net_fp32_rel, 9), "fp32_cosine": round(net_fp32_cos, 9),
            "fused_rel_l2": round(net_fused_rel, 6), "fused_cosine": inv["network"]["fused_vs_fp32_cosine"],
        },
        "4_dat_truncation": {
            "ok": dat_ok, "time_ms": inv["timings_ms"]["4_dat_ms"],
            "dat_pos_max_err_mm": round(dat_pos_max * 1000.0, 7),
            "bdat_cloth_max_err_mm": round(bdat_cloth_max * 1000.0, 7),
            "self_intersections": f"{inv['dat']['pre_dat_self_intersections']} -> {inv['dat']['post_dat_self_intersections']}",
            "body_intersections": f"{inv['dat']['pre_bdat_body_intersections']} -> {inv['dat']['post_bdat_body_intersections']}",
        },
    }
    return {
        "overall_ok": all(v["ok"] for v in checks.values()),
        "passed_count": sum(1 for v in checks.values() if v["ok"]),
        "total_checks": 4,
        "runtime": inv["runtime"],
        "core_compute_ms": inv["timings_ms"]["total_ms"],
        "checks": checks,
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=here.parent)
    parser.add_argument("--golden", type=Path, default=here / "golden" / "official_submodules_golden.npz")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", type=str, default="auto")
    parser.add_argument("--inject-fault", choices=["collision", "gradient", "network", "dat"], default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    arrays, inv = evaluate_all_four_submodules(args.repo, device=args.device, backend=args.backend, fault=args.inject_fault)
    result = compare_against_golden(arrays, inv, args.golden)
    result["wall_seconds"] = round(time.perf_counter() - t0, 3)

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(result, indent=2) + "\n")

    tag = "PASS" if result["overall_ok"] else "FAIL"
    print(f"[SubmoduleVerify: {tag}] ({result['passed_count']}/{result['total_checks']}) {result['runtime']} | core={result['core_compute_ms']:.1f} ms | wall={result['wall_seconds']:.2f} s", flush=True)
    for name, c in result["checks"].items():
        ctag = "PASS" if c["ok"] else "FAIL"
        kv = ", ".join(f"{k}={v}" for k, v in c.items() if k != "ok")
        print(f"  [{ctag}] {name:26s} | {kv}", flush=True)
    sys.exit(0 if result["overall_ok"] else 1)


if __name__ == "__main__":
    main()
