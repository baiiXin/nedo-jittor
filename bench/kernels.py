"""Per-kernel Golden Tests and Zero-Host-Roundtrip verification for Ascend NPU."""
import argparse
import json
from pathlib import Path
import time

import jittor as jt
import numpy as np
from trimesh.geometry import faces_to_edges

from benchmark_hardware import _make_uv_sphere
from nedo.backend import SUPPORTED_DEVICES, finalize_process, get_host_op_counts, reset_host_op_counts, resolve_runtime
from nedo.backends.ascend import ascendc_library_loaded, ascendc_so_path
from nedo.collision import BodyContactQuery, DAT, Detector
from nedo.collision.hash import query_cross_cloth_body
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy.physical import Energy, _bending_terms, _stretching_coefficients, _stretching_terms
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.ops import as_var, scatter_min_1d, to_numpy
from nedo.solver.solver import Solver
from nedo.state import ContactSnapshot, Control, State
from .quick import make_double_cloth


def _time_fn(fn, warmup: int = 2, repeats: int = 10) -> float:
    for _ in range(warmup):
        fn()
    jt.sync_all(True)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    jt.sync_all(True)
    return 1000.0 * (time.perf_counter() - t0) / float(repeats)


def run_kernel_golden_suite(device: str = "auto", target_backend: str = "native") -> dict:
    rng = np.random.default_rng(20261214)
    results: dict[str, dict] = {}

    rt_ref = resolve_runtime(device, "optimized")
    dev = rt_ref.device
    comb_v, comb_f, _ = make_double_cloth(n=36, size=0.42, gap=0.0014, indent=0.0008)
    comb_v[:, 1] += 0.122
    disp_np = rng.normal(0.0, 0.0012, size=comb_v.shape).astype(np.float32)
    cur_np = comb_v + disp_np * 0.4
    prop_np = cur_np + disp_np

    mat = Material()
    phys = PhysicsConfig(cloth_contact_radius=0.002, cloth_contact_stiffness=500.0)
    scfg = SolverConfig(query_radius=0.015, iterations=12)
    model = ModelBuilder(as_var(comb_v, jt.float32), as_var(comb_f, jt.int64)).build(mat, phys, filter_rings=2)
    bulk, slope = _stretching_coefficients(mat)
    x_var = as_var(prop_np, jt.float32)
    cur_var = as_var(cur_np, jt.float32)

    # 1. Stretching & Bending StaticGatherScatter
    resolve_runtime(dev, "optimized")
    e_opt = Energy(model, scfg)
    sv_ref, sg_ref = _stretching_terms(
        x_var, e_opt.faces_i32, model.dm_inverse, model.face_area,
        float(mat.tri_ke), bulk, slope, len(comb_v), need_value=True, need_grad=True,
        face_scatter=e_opt._face_scatter, dm_cols=e_opt._dm_cols, face_cols=e_opt._face_cols,
    )
    bv_ref, bg_ref = _bending_terms(
        x_var, e_opt.hinges_i32, model.bending_weight, len(comb_v), need_value=True, need_grad=True,
        hinge_scatter=e_opt._hinge_scatter, hinge_cols=e_opt._hinge_cols,
    )
    sv_ref_np, sg_ref_np = float(sv_ref.item()), to_numpy(sg_ref)
    bv_ref_np, bg_ref_np = float(bv_ref.item()), to_numpy(bg_ref)

    rt_nat = resolve_runtime(dev, target_backend)
    sv_nat, sg_nat = _stretching_terms(
        x_var, e_opt.faces_i32, model.dm_inverse, model.face_area,
        float(mat.tri_ke), bulk, slope, len(comb_v), need_value=True, need_grad=True,
        face_scatter=e_opt._face_scatter, dm_cols=e_opt._dm_cols, face_cols=e_opt._face_cols,
    )
    bv_nat, bg_nat = _bending_terms(
        x_var, e_opt.hinges_i32, model.bending_weight, len(comb_v), need_value=True, need_grad=True,
        hinge_scatter=e_opt._hinge_scatter, hinge_cols=e_opt._hinge_cols,
    )
    sg_err = float(np.max(np.abs(to_numpy(sg_nat) - sg_ref_np)))
    bg_err = float(np.max(np.abs(to_numpy(bg_nat) - bg_ref_np)))
    results["elasticity_grad"] = {
        "ok": sg_err < 5.0e-4 and bg_err < 5.0e-4,
        "stretch_grad_max_err": sg_err,
        "bend_grad_max_err": bg_err,
    }

    # 2. GNN Neighbor Mean Forward & Backward
    ge_np = to_numpy(model.edges).astype(np.int64)
    loops = np.arange(len(comb_v), dtype=np.int64)
    edges_np = np.concatenate((ge_np.T, ge_np.T[::-1], np.stack((loops, loops), axis=0)), axis=1)
    feat_np = rng.normal(0.0, 1.0, size=(len(comb_v), 96)).astype(np.float32)
    w_np = rng.normal(0.0, 1.0, size=(len(comb_v), 96)).astype(np.float32)

    resolve_runtime(dev, "optimized")
    g_ref = MeshGraph.build(as_var(edges_np, jt.int64), len(comb_v), symmetric=True)
    fin_ref = as_var(feat_np, jt.float32)
    fin_ref.start_grad()
    fout_ref = g_ref.neighbor_mean(fin_ref)
    g_in_ref = jt.grad((fout_ref * as_var(w_np, jt.float32)).sum(), [fin_ref])[0]
    fout_ref_np, gin_ref_np = to_numpy(fout_ref), to_numpy(g_in_ref)

    resolve_runtime(dev, target_backend)
    g_nat = MeshGraph.build(as_var(edges_np, jt.int64), len(comb_v), symmetric=True)
    fin_nat = as_var(feat_np, jt.float32)
    fin_nat.start_grad()
    fout_nat = g_nat.neighbor_mean(fin_nat)
    g_in_nat = jt.grad((fout_nat * as_var(w_np, jt.float32)).sum(), [fin_nat])[0]
    fwd_err = float(np.max(np.abs(to_numpy(fout_nat) - fout_ref_np)))
    bwd_err = float(np.max(np.abs(to_numpy(g_in_nat) - gin_ref_np)))
    results["gnn_neighbor_mean"] = {
        "ok": fwd_err < 1.0e-5 and bwd_err < 1.0e-5,
        "fwd_max_err": fwd_err,
        "bwd_max_err": bwd_err,
    }

    # 3. Body Contact Dense-2D Zero-Host-Roundtrip Query
    bv_np, bf_np = _make_uv_sphere(radius=0.12, n_lat=28, n_lon=56)
    resolve_runtime(dev, "optimized")
    bq_ref = BodyContactQuery(as_var(bf_np, jt.int64))
    bc_ref = bq_ref.query(cur_var, as_var(bv_np, jt.float32), cull_radius=0.15)
    cl_ref_np, pt_ref_np = to_numpy(bc_ref.clearance), to_numpy(bc_ref.points)
    ms_bq_opt = _time_fn(lambda: bq_ref.query(cur_var, as_var(bv_np, jt.float32), cull_radius=0.15))

    resolve_runtime(dev, target_backend)
    reset_host_op_counts()
    bq_nat = BodyContactQuery(as_var(bf_np, jt.int64))
    bc_nat = bq_nat.query(cur_var, as_var(bv_np, jt.float32), cull_radius=0.15)
    bq_host_ops = get_host_op_counts()
    near = cl_ref_np < 0.14
    cl_err = float(np.max(np.abs(to_numpy(bc_nat.clearance)[near] - cl_ref_np[near]))) if np.any(near) else 0.0
    pt_err = float(np.max(np.abs(to_numpy(bc_nat.points)[near] - pt_ref_np[near]))) if np.any(near) else 0.0
    ms_bq_nat = _time_fn(lambda: bq_nat.query(cur_var, as_var(bv_np, jt.float32), cull_radius=0.15))
    results["body_contact_query"] = {
        "ok": cl_err < 1.0e-5 and pt_err < 5.0e-4 and len(bq_host_ops) == 0,
        "clearance_max_err": cl_err,
        "point_max_err": pt_err,
        "host_ops": bq_host_ops,
        "optimized_ms": round(ms_bq_opt, 3),
        "target_ms": round(ms_bq_nat, 3),
    }

    # 4. Device-Only Cloth-Body Cross Spatial Hash & Narrowphase
    nv = len(cur_np)
    nf = len(comb_f)
    ne = int(model.edges.shape[0])
    joint_pos = as_var(np.vstack([cur_np, bv_np]), jt.float32)
    b_faces_global = as_var(bf_np + nv, jt.int32)
    b_edges_np = np.unique(np.sort(faces_to_edges(bf_np), axis=1), axis=0).astype(np.int32) + nv
    b_surf_verts = as_var(np.unique(bf_np).astype(np.int32) + nv, jt.int32)
    resolve_runtime(dev, target_backend)
    reset_host_op_counts()
    cv_v, cv_f, ce_a, ce_b = query_cross_cloth_body(
        joint_pos, nv, nf, ne, model.faces.int32(), model.edges.int32(),
        b_surf_verts, b_faces_global, as_var(b_edges_np, jt.int32),
        radius=0.02, epsilon=1.0e-5, small_thresh=0.03,
    )
    cross_host_ops = get_host_op_counts()
    results["cross_cloth_body_hash"] = {
        "ok": int(cv_v.numel()) > 0 and int(ce_a.numel()) > 0,
        "cross_vt_pairs": int(cv_v.numel()),
        "cross_ee_pairs": int(ce_a.numel()),
        "host_ops": cross_host_ops,
    }

    # 5. Sparse 2D NPU scatter_min_1d & DAT Projection
    resolve_runtime(dev, "optimized")
    det_ref = Detector(model, scfg)
    p_ref = det_ref.detect(cur_var, scfg.query_radius)
    snap = ContactSnapshot(cur_var.clone(), p_ref)
    dat_ref = DAT(model, query_radius=scfg.query_radius, gamma=scfg.dat_gamma)
    proj_ref = dat_ref.project(snap, x_var, cur_var)
    proj_ref_np = to_numpy(proj_ref.positions)

    resolve_runtime(dev, target_backend)
    reset_host_op_counts()
    dat_nat = DAT(model, query_radius=scfg.query_radius, gamma=scfg.dat_gamma)
    proj_nat = dat_nat.project(snap, x_var, cur_var)
    dat_host_ops = get_host_op_counts()
    dat_err = float(np.max(np.abs(to_numpy(proj_nat.positions) - proj_ref_np)))

    idx_test = rng.integers(0, 512, size=(4096,), dtype=np.int32)
    val_test = np.ones((4096,), dtype=np.float32)
    sel = rng.choice(4096, size=64, replace=False)
    val_test[sel] = rng.uniform(0.01, 0.99, size=(64,)).astype(np.float32)
    ref_min = np.ones((512,), dtype=np.float32)
    np.minimum.at(ref_min, idx_test, val_test)
    nat_min = to_numpy(scatter_min_1d(as_var(idx_test, jt.int32), as_var(val_test, jt.float32), 512, 1.0))
    smin_err = float(np.max(np.abs(nat_min - ref_min)))
    results["dat_and_scatter_min"] = {
        "ok": dat_err < 1.0e-5 and smin_err == 0.0 and "scatter_min_1d" not in dat_host_ops,
        "dat_pos_max_err": dat_err,
        "scatter_min_max_err": smin_err,
        "host_ops": dat_host_ops,
    }

    # 6. Full End-to-End Solver Step Stability & Host-Op Audit
    net = LearnedOptimizer(width=64, depth=4)
    net.eval()
    b_var = as_var(bv_np, jt.float32)
    ctrl = Control(body_current=b_var, body_next=b_var)

    def _run_solver(back_name: str):
        resolve_runtime(dev, back_name)
        slv = Solver(model, net, as_var(bf_np, jt.int64), config=scfg)
        st = State(positions=cur_var.clone(), velocity=jt.zeros_like(cur_var))
        slv.step(st, ctrl, compute_energy=False)
        jt.sync_all(True)
        t0 = time.perf_counter()
        for _ in range(4):
            slv.step(st, ctrl, compute_energy=False)
        jt.sync_all(True)
        ms = 1000.0 * (time.perf_counter() - t0) / 4.0
        pos = to_numpy(st.positions)
        edges = to_numpy(model.edges)
        ratios = np.linalg.norm(pos[edges[:, 1]] - pos[edges[:, 0]], axis=-1) / to_numpy(model.rest_edge_length)
        return ms, pos, float(np.quantile(ratios, 0.99)), float(np.mean(ratios > 4.0))

    ms_slv_opt, pos_slv_opt, p99_opt, _ = _run_solver("optimized")
    reset_host_op_counts()
    ms_slv_nat, pos_slv_nat, p99_nat, bad_nat = _run_solver(target_backend)
    slv_host_ops = get_host_op_counts()
    slv_pos_err = float(np.max(np.abs(pos_slv_nat - pos_slv_opt)))
    results["full_solver_step"] = {
        "ok": bad_nat == 0.0 and abs(p99_nat - p99_opt) < 0.01 and slv_pos_err < 1.0e-4,
        "pos_max_err_5steps": slv_pos_err,
        "edge_p99_opt": round(p99_opt, 4),
        "edge_p99_target": round(p99_nat, 4),
        "bad_edge_fraction": bad_nat,
        "host_ops": slv_host_ops,
        "optimized_ms_per_step": round(ms_slv_opt, 2),
        "target_ms_per_step": round(ms_slv_nat, 2),
    }

    passed = sum(1 for v in results.values() if v.get("ok"))
    return {
        "ok": passed == len(results),
        "passed": passed,
        "total": len(results),
        "ascendc_so_path": str(ascendc_so_path()),
        "ascendc_so_loaded": ascendc_library_loaded(),
        "runtime": rt_nat.to_dict(),
        "kernels": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="auto", choices=SUPPORTED_DEVICES)
    parser.add_argument("--backend", type=str, default="native")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = run_kernel_golden_suite(device=args.device, target_backend=args.backend)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    finalize_process(0 if report.get("ok") else 1)


if __name__ == "__main__":
    main()
