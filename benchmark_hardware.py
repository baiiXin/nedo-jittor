"""Self-contained cross-hardware benchmark and operator verification."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import traceback

import jittor as jt
import numpy as np

from nedo.backend import (
    SUPPORTED_BACKENDS,
    SUPPORTED_DEVICES,
    finalize_process,
    get_host_op_counts,
    reset_host_op_counts,
    resolve_runtime,
)
from nedo.collision.body import BodyContactQuery
from nedo.config import Config, Material, TetMaterial, inference_weights, load_checkpoint
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.ops import (
    as_var,
    bool_and,
    safe_all,
    safe_isfinite,
    safe_searchsorted,
    scatter_add_vec3,
    scatter_min_1d,
    to_numpy,
)
from nedo.solver import Solver
from nedo.state import Control, History, State
from nedo.train.batch import _TotalEnergy
from nedo.train.runner import AdamWOptimizer, MuonOptimizer


def _make_cloth_grid(nx: int = 24, ny: int = 24, size: float = 0.5, height: float = 0.146):
    xs = np.linspace(-size / 2, size / 2, nx, dtype=np.float32)
    zs = np.linspace(-size / 2, size / 2, ny, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    verts = np.stack([gx.ravel(), np.full(nx * ny, height, dtype=np.float32), gz.ravel()], axis=-1)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            faces.append([a, d, c])
            faces.append([a, c, b])
    return verts, np.asarray(faces, dtype=np.int32)


def _make_uv_sphere(radius: float = 0.14, n_lat: int = 12, n_lon: int = 20):
    verts = [[0.0, radius, 0.0]]
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        y = radius * np.cos(theta)
        r = radius * np.sin(theta)
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append([r * np.cos(phi), y, r * np.sin(phi)])
    verts.append([0.0, -radius, 0.0])
    verts = np.asarray(verts, dtype=np.float32)
    faces = []
    for j in range(n_lon):
        faces.append([0, 1 + (j + 1) % n_lon, 1 + j])
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([row0 + j, row0 + jn, row1 + jn])
            faces.append([row0 + j, row1 + jn, row1 + j])
    south = len(verts) - 1
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([south, last_row + j, last_row + (j + 1) % n_lon])
    return verts, np.asarray(faces, dtype=np.int32)


def _make_tet_bar(nx: int = 10, ny: int = 4, nz: int = 4, spacing: float = 0.04):
    verts = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                verts.append([i * spacing, j * spacing, k * spacing])
    verts = np.asarray(verts, dtype=np.float32)

    def vid(i, j, k):
        return (i * ny + j) * nz + k

    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c000, c100 = vid(i, j, k), vid(i + 1, j, k)
                c010, c110 = vid(i, j + 1, k), vid(i + 1, j + 1, k)
                c001, c101 = vid(i, j, k + 1), vid(i + 1, j, k + 1)
                c011, c111 = vid(i, j + 1, k + 1), vid(i + 1, j + 1, k + 1)
                tets.extend([
                    [c000, c100, c110, c111],
                    [c000, c110, c010, c111],
                    [c000, c010, c011, c111],
                    [c000, c011, c001, c111],
                    [c000, c001, c101, c111],
                    [c000, c101, c100, c111],
                ])
    tets = np.asarray(tets, dtype=np.int32)
    pinned = verts[:, 0] < 1e-6
    return verts, tets, pinned


def _check_primitives() -> dict:
    checks = {}

    def _run(name, fn):
        t0 = time.monotonic()
        try:
            detail = fn()
            checks[name] = {"ok": True, "ms": round((time.monotonic() - t0) * 1000.0, 2), "detail": detail}
        except Exception as e:
            checks[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=3)}

    def _t_scatter_add():
        idx = as_var(np.array([0, 2, 0, 3, 2], dtype=np.int32), jt.int32)
        val = as_var(np.ones((5, 3), dtype=np.float32), jt.float32)
        out = to_numpy(scatter_add_vec3(idx, val, 4))
        expected = np.array([[2, 2, 2], [0, 0, 0], [2, 2, 2], [1, 1, 1]], dtype=np.float32)
        err = float(np.max(np.abs(out - expected)))
        assert err < 1e-6, f"mismatch {err}"
        return f"max_err={err:.1e}"

    def _t_scatter_min():
        idx = as_var(np.array([0, 0, 2, 2], dtype=np.int32), jt.int32)
        val = as_var(np.array([0.8, 0.3, 0.9, 0.5], dtype=np.float32), jt.float32)
        out = to_numpy(scatter_min_1d(idx, val, 4, init_val=1.0))
        expected = np.array([0.3, 1.0, 0.5, 1.0], dtype=np.float32)
        err = float(np.max(np.abs(out - expected)))
        assert err < 1e-6, f"mismatch {err}"
        return f"max_err={err:.1e}"

    def _t_int64_argsort_searchsorted():
        keys_np = np.array([5000000000, 12, 9999999999, 12, 42], dtype=np.int64)
        _, sorted_k = jt.argsort(as_var(keys_np, jt.int64))
        q = as_var(np.array([12, 42, 5000000000, 77], dtype=np.int64), jt.int64)
        pos_l = to_numpy(safe_searchsorted(sorted_k, q, right=False))
        pos_r = to_numpy(safe_searchsorted(sorted_k, q, right=True))
        sk_np = np.sort(keys_np)
        assert np.array_equal(pos_l, np.searchsorted(sk_np, to_numpy(q), side="left"))
        assert np.array_equal(pos_r, np.searchsorted(sk_np, to_numpy(q), side="right"))
        return "exact int64 sort+search"

    def _t_safe_isfinite():
        arr = np.array([0.0, 1.5, -3.2, np.nan, np.inf, -np.inf], dtype=np.float32)
        res = to_numpy(safe_isfinite(as_var(arr, jt.float32)))
        assert np.array_equal(res, np.array([True, True, True, False, False, False]))
        return "exact NaN/Inf detection"

    def _t_bool_ops():
        a = as_var(np.array([True, True, False, False]), jt.bool)
        b = as_var(np.array([True, False, True, False]), jt.bool)
        res = to_numpy(bool_and(a, b))
        assert np.array_equal(res, np.array([True, False, False, False]))
        return "exact int8 bool ops"

    def _t_sphere_normals():
        v, f = _make_uv_sphere(0.14, 12, 20)
        tri = v[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        dots = np.sum(n * tri.mean(axis=1), axis=-1)
        assert np.all(dots > 0.0), f"inward faces detected: {int((dots <= 0).sum())}"
        bq = BodyContactQuery(as_var(f, jt.int32))
        pts = as_var(np.array([[0.0, 0.05, 0.0], [0.0, 0.25, 0.0]], dtype=np.float32), jt.float32)
        bv = as_var(v, jt.float32)
        contact = bq.query(pts, bv, bv)
        clr = to_numpy(contact.clearance).ravel()
        assert clr[0] < -0.05 and clr[1] > 0.05, f"invalid signed clearance: {clr}"
        return f"440 outward faces, clearance={clr.round(4).tolist()}"

    _run("scatter_add_vec3", _t_scatter_add)
    _run("scatter_min_1d", _t_scatter_min)
    _run("int64_argsort_searchsorted", _t_int64_argsort_searchsorted)
    _run("safe_isfinite", _t_safe_isfinite)
    _run("bool_and", _t_bool_ops)
    _run("sphere_outward_normals_and_clearance", _t_sphere_normals)
    return checks


def _load_network(weights_path: Path | None, *, allow_random: bool = False) -> tuple[LearnedOptimizer, dict]:
    if not allow_random:
        if weights_path is None or not weights_path.is_file():
            raise FileNotFoundError(f"Weights checkpoint not found: {weights_path}")
        weights = inference_weights(load_checkpoint(weights_path))
        net = LearnedOptimizer(**weights["config"]["network"])
        net.load_state_dict(weights["network"])
        net.eval()
        return net, {"weights": str(weights_path.resolve()), "random_weights": False}
    jt.set_global_seed(317)
    cfg = Config()
    net = LearnedOptimizer(**asdict(cfg.network))
    net.eval()
    return net, {"weights": None, "random_weights": True, "seed": 317}


def _bench_cloth_body(net: LearnedOptimizer, steps: int = 12) -> dict:
    verts, faces = _make_cloth_grid(24, 24, 0.5, height=0.145)
    b_verts, b_faces = _make_uv_sphere(0.14, 12, 20)
    cfg = Config()
    model = ModelBuilder(verts, faces).build(Material(), cfg.physics, filter_rings=cfg.solver.filter_rings)
    solver = Solver(model, net, as_var(b_faces, jt.int32), config=cfg.solver)
    state = State(as_var(verts, jt.float32), jt.zeros((len(verts), 3), dtype=jt.float32))

    times = []
    terms = {}
    max_active_contacts = 0
    contact_radius = float(cfg.physics.body_contact_radius)
    with jt.no_grad():
        for s in range(steps):
            b0 = b_verts.copy()
            b1 = b_verts.copy()
            b0[:, 1] += 0.0012 * s
            b1[:, 1] += 0.0012 * (s + 1)
            bv0 = as_var(b0, jt.float32)
            bv1 = as_var(b1, jt.float32)
            control = Control(bv0, bv1, None, None)
            t0 = time.monotonic()
            terms = solver.step(state, control, compute_energy=(s == steps - 1))
            jt.sync_all()
            times.append((time.monotonic() - t0) * 1000.0)
            bc = solver.body_query.query(state.positions, bv1, bv0)
            n_hit = int((to_numpy(bc.clearance).ravel() < contact_radius).sum())
            max_active_contacts = max(max_active_contacts, n_hit)

    pos_np = to_numpy(state.positions)
    vel_np = to_numpy(state.velocity)
    ratios = to_numpy(model.edge_ratios(state.positions))
    terms_finite = all(np.isfinite(float(v)) for v in terms.values())
    all_finite = bool(
        np.all(np.isfinite(pos_np))
        and np.all(np.isfinite(vel_np))
        and np.all(np.isfinite(ratios))
        and terms_finite
    )
    body_energy = float(terms.get("body_contact", 0.0))
    contact_activated = max_active_contacts > 0 and body_energy > 0.0
    ok = bool(all_finite and state.frame == steps and contact_activated)
    return {
        "ok": ok,
        "verts": int(len(verts)),
        "faces": int(len(faces)),
        "steps": int(state.frame),
        "warmup_ms": round(times[0], 1),
        "steady_ms_per_step": round(float(np.median(times[2:])), 1),
        "edge_p99": round(float(np.percentile(ratios, 99)), 4),
        "active_contact_vertices": max_active_contacts,
        "body_contact_energy": round(body_energy, 6),
        "all_finite": all_finite,
    }


def _bench_tet(net: LearnedOptimizer, steps: int = 15) -> dict:
    verts, tets, pinned = _make_tet_bar(10, 4, 4, 0.04)
    cfg = Config()
    model = TetModelBuilder(verts, tets, pinned=pinned).build(TetMaterial(), cfg.physics)
    solver = Solver(model, net, jt.empty((0, 3), dtype=jt.int32), config=cfg.solver)
    state = State(as_var(verts, jt.float32), jt.zeros((len(verts), 3), dtype=jt.float32))
    pin_targets = as_var(verts[pinned], jt.float32)
    control = Control(jt.empty((0, 3), dtype=jt.float32), jt.empty((0, 3), dtype=jt.float32), pin_targets, None)

    times = []
    terms = {}
    with jt.no_grad():
        for s in range(steps):
            t0 = time.monotonic()
            terms = solver.step(state, control, compute_energy=(s == steps - 1))
            jt.sync_all()
            times.append((time.monotonic() - t0) * 1000.0)
    pos_np = to_numpy(state.positions)
    vel_np = to_numpy(state.velocity)
    ratios = to_numpy(model.edge_ratios(state.positions))
    terms_finite = all(np.isfinite(float(v)) for v in terms.values())
    all_finite = bool(
        np.all(np.isfinite(pos_np))
        and np.all(np.isfinite(vel_np))
        and np.all(np.isfinite(ratios))
        and terms_finite
    )
    ok = bool(all_finite and state.frame == steps)
    return {
        "ok": ok,
        "verts": int(len(verts)),
        "tets": int(len(tets)),
        "steps": int(state.frame),
        "warmup_ms": round(times[0], 1),
        "steady_ms_per_step": round(float(np.median(times[2:])), 1),
        "edge_p99": round(float(np.percentile(ratios, 99)), 4),
        "all_finite": all_finite,
    }


def _bench_train_step(steps: int = 6) -> dict:
    verts, faces = _make_cloth_grid(20, 20, 0.45, height=0.118)
    b_verts, b_faces = _make_uv_sphere(0.12, 10, 16)
    cfg = Config()
    jt.set_global_seed(317)
    net = LearnedOptimizer(**asdict(cfg.network))
    net.train()
    model = ModelBuilder(verts, faces).build(Material(), cfg.physics, filter_rings=cfg.solver.filter_rings)
    solver = Solver(model, net, as_var(b_faces, jt.int32), config=cfg.solver)
    state = State(as_var(verts, jt.float32), jt.zeros((len(verts), 3), dtype=jt.float32))
    body_v = as_var(b_verts, jt.float32)
    control = Control(body_v, body_v, None, None)

    state.body_contact = solver.body_query.query(state.positions, control.body_next, control.body_current)
    state.inertial, target = solver.predict(state, control)
    state.candidate = target.detach().clone()
    state.collision_snapshot = solver.detect(state.candidate)

    params = list(net.parameters())
    output_ids = {id(p) for head in (net.direction_head, net.scale_head) for p in head[-1].parameters()}
    m_idx = [i for i, p in enumerate(params) if p.ndim == 2 and id(p) not in output_ids]
    a_idx = [i for i in range(len(params)) if i not in set(m_idx)]
    muon = MuonOptimizer([params[i] for i in m_idx], lr=1e-4)
    adamw = AdamWOptimizer([params[i] for i in a_idx], lr=1e-4)

    state.history = History.zeros(state.positions.unsqueeze(0), initial_scale=net.initial_scale)
    node_ids = jt.zeros((len(verts),), dtype=jt.int32)
    times = []
    losses = []
    grads_finite = True
    for _ in range(steps):
        t0 = time.monotonic()
        with jt.no_grad():
            g_in = solver.energy.gradient(
                state.candidate, state.inertial, state.positions, state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
            )
        upd, _ = net(gradient=g_in.unsqueeze(0), history=state.history, pinned=model.pinned, graph=solver.graph)
        proposal = state.candidate + upd[0]
        with jt.no_grad():
            val, pg = solver.energy.evaluate_with_total_grad(
                proposal.detach(), state.inertial, state.positions, state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
            )
        loss = _TotalEnergy.apply(proposal, val.reshape(1), pg, node_ids).sum()
        grads = jt.grad(loss, params)
        jt.sync(grads)
        if not all(bool(safe_all(safe_isfinite(g)).item()) for g in grads if int(g.numel()) > 0):
            grads_finite = False
            break
        muon.step_with_grads([grads[i] for i in m_idx])
        adamw.step_with_grads([grads[i] for i in a_idx])
        jt.sync_all()
        times.append((time.monotonic() - t0) * 1000.0)
        losses.append(float(loss.item()))

    all_finite = bool(grads_finite and len(losses) == steps and all(np.isfinite(losses)))
    ok = bool(all_finite and losses[-1] < losses[0])
    return {
        "ok": ok,
        "steps": len(losses),
        "n_params": sum(int(p.numel()) for p in params),
        "warmup_ms": round(times[0], 1) if times else None,
        "steady_ms_per_step": round(float(np.median(times[2:])), 1) if len(times) > 2 else None,
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last": round(losses[-1], 5) if losses else None,
        "all_finite": all_finite,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="auto", choices=SUPPORTED_DEVICES)
    parser.add_argument("--backend", type=str, default="auto", choices=SUPPORTED_BACKENDS)
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("checkpoints") / "2026-12-05.pt")
    parser.add_argument("--allow-random-weights", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    reset_host_op_counts()
    try:
        runtime = resolve_runtime(args.device, args.backend)
    except Exception as e:
        print(f"Device/backend resolution failed: {type(e).__name__}: {e}", flush=True)
        finalize_process(1)
        return

    report: dict = {"ok": False, "runtime": runtime.to_dict()}
    print(f"=== NeDO Jittor Hardware Benchmark (device={runtime.device}, backend={runtime.backend}) ===", flush=True)

    report["primitives"] = _check_primitives()
    all_ok = all(v.get("ok", False) for v in report["primitives"].values())
    for k, v in report["primitives"].items():
        status = "PASS" if v["ok"] else "FAIL"
        print(f"  [primitive] {k:40s} {status} ({v.get('detail') or v.get('error')})", flush=True)

    try:
        net, w_meta = _load_network(args.weights, allow_random=args.allow_random_weights)
        report["weights_meta"] = w_meta
    except Exception as e:
        report["weights_meta"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out_path = args.output or Path(f"hardware_bench_{runtime.device}.json")
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"  [weights]   FAIL  {type(e).__name__}: {e}", flush=True)
        finalize_process(1)
        return

    for name, fn in [
        ("tet_infer", lambda: _bench_tet(net)),
        ("cloth_body_infer", lambda: _bench_cloth_body(net)),
        ("train_step_muon_adamw", _bench_train_step),
    ]:
        try:
            res = fn()
            report[name] = res
            ok = bool(res.get("ok", False))
            all_ok = all_ok and ok
            tag = "PASS" if ok else "FAIL"
            print(f"  [bench]     {name:40s} {tag}  steady={res.get('steady_ms_per_step')} ms/step", flush=True)
        except Exception as e:
            all_ok = False
            report[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=5)}
            print(f"  [bench]     {name:40s} FAIL  {type(e).__name__}: {e}", flush=True)

    report["ok"] = bool(all_ok and runtime.vendor_verified)
    report["runtime"]["explicit_host_ops"] = get_host_op_counts()
    out_path = args.output or Path(f"hardware_bench_{runtime.device}.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nOverall: {'PASS' if report['ok'] else 'FAIL'} -> {out_path}", flush=True)
    finalize_process(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
