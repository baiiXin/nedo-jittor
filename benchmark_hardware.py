"""Self-contained cross-hardware benchmark & operator compatibility suite for nedo-jittor-pure.

Runs without requiring external datasets (`nedo-examples/` or training garments) so you can
verify a new hardware backend (Huawei Ascend 910B ACL, AMD ROCm, Hygon DCU, NVIDIA CUDA, CPU)
in under 2 minutes with a single command:

    python benchmark_hardware.py --device acl    # Huawei Ascend 910B (CANN 8.0+)
    python benchmark_hardware.py --device cuda   # NVIDIA GPU
    python benchmark_hardware.py --device rocm   # AMD GPU / Hygon DCU
    python benchmark_hardware.py --device cpu    # Any x86_64 / ARM CPU
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

import jittor as jt
import numpy as np

from nedo.config import Config, Material, TetMaterial, load_checkpoint, resolve_device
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
from nedo.state import Control, State
from nedo.train.runner import AdamWOptimizer, MuonOptimizer


def _probe_cmd(cmd: list[str]) -> str | None:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=5)
        return out.strip().splitlines()[0] if out.strip() else None
    except Exception:
        return None


def _collect_hw_info(resolved_device: str) -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "jittor_version": getattr(jt, "__version__", "unknown"),
        "resolved_device": resolved_device,
        "has_cuda": bool(getattr(jt, "has_cuda", False)),
        "use_cuda": int(getattr(jt.flags, "use_cuda", 0)),
        "use_musa": int(getattr(jt.flags, "use_musa", 0)) if hasattr(jt.flags, "use_musa") else None,
        "use_acl": int(getattr(jt.flags, "use_acl", 0)) if hasattr(jt.flags, "use_acl") else None,
        "use_rocm": int(getattr(jt.flags, "use_rocm", 0)) if hasattr(jt.flags, "use_rocm") else None,
        "nvidia_smi": _probe_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
        "mthreads_gmi": _probe_cmd(["mthreads-gmi", "-L"]),
        "npu_smi": _probe_cmd(["npu-smi", "info", "-l"]),
        "rocm_smi": _probe_cmd(["rocm-smi", "--showproductname"]),
    }


def _check_primitives() -> dict:
    """Verify every backend-sensitive Jittor primitive used by nedo-jittor-pure."""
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
        keys = np.array([1 << 40, (1 << 40) + 5, 1 << 35, (1 << 40) + 5, 7], dtype=np.int64)
        kv = as_var(keys, jt.int64)
        order, sorted_kv = jt.argsort(kv)
        sorted_np = to_numpy(sorted_kv)
        assert np.array_equal(sorted_np, np.sort(keys)), f"argsort int64 mismatch: {sorted_np}"
        q = as_var(np.array([1 << 35, (1 << 40) + 5], dtype=np.int64), jt.int64)
        pos = to_numpy(safe_searchsorted(sorted_kv, q, right=False))
        assert np.array_equal(pos, np.array([1, 3])), f"searchsorted mismatch: {pos}"
        return "exact int64 sort+search"

    def _t_safe_isfinite():
        arr = np.array([0.0, 1.5, -2.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        res = to_numpy(safe_isfinite(as_var(arr, jt.float32)))
        expected = np.array([True, True, True, False, False, False])
        assert np.array_equal(res, expected), f"got {res}"
        return "exact NaN/Inf detection"

    def _t_bool_ops():
        a = as_var(np.array([True, True, False, False]), jt.bool)
        b = as_var(np.array([True, False, True, False]), jt.bool)
        res = to_numpy(bool_and(a, b))
        assert np.array_equal(res, np.array([True, False, False, False]))
        return "exact int8 bool ops"

    _run("scatter_add_vec3 (reindex_reduce add)", _t_scatter_add)
    _run("scatter_min_1d (reindex_reduce minimum)", _t_scatter_min)
    _run("int64 argsort + searchsorted", _t_int64_argsort_searchsorted)
    _run("safe_isfinite (NaN/Inf)", _t_safe_isfinite)
    _run("bool_and (int8 logic)", _t_bool_ops)
    return checks


def _make_cloth_grid(nx: int = 24, ny: int = 24, size: float = 0.5):
    xs = np.linspace(-size / 2, size / 2, nx, dtype=np.float32)
    ys = np.linspace(-size / 2, size / 2, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([gx.ravel(), np.full(nx * ny, 0.25, dtype=np.float32), gy.ravel()], axis=-1)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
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
        faces.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([row0 + j, row1 + j, row1 + jn])
            faces.append([row0 + j, row1 + jn, row0 + jn])
    south = len(verts) - 1
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([south, last_row + (j + 1) % n_lon, last_row + j])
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
                c000 = vid(i, j, k)
                c100 = vid(i + 1, j, k)
                c010 = vid(i, j + 1, k)
                c110 = vid(i + 1, j + 1, k)
                c001 = vid(i, j, k + 1)
                c101 = vid(i + 1, j, k + 1)
                c011 = vid(i, j + 1, k + 1)
                c111 = vid(i + 1, j + 1, k + 1)
                tets.extend([
                    [c000, c100, c110, c111],
                    [c000, c110, c010, c111],
                    [c000, c010, c011, c111],
                    [c000, c011, c001, c111],
                    [c000, c001, c101, c111],
                    [c000, c101, c100, c111],
                ])
    tets = np.asarray(tets, dtype=np.int32)
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[verts[:, 0] < 1e-6] = True
    return verts, tets, pinned


def _load_network(weights_path: Path | None) -> LearnedOptimizer:
    cfg = Config()
    net = LearnedOptimizer(**asdict(cfg.network))
    if weights_path is not None and weights_path.exists():
        ckpt = load_checkpoint(weights_path)
        net.load_state_dict(ckpt["network"])
    net.eval()
    return net


def _bench_cloth_body(net: LearnedOptimizer, steps: int = 12) -> dict:
    verts, faces = _make_cloth_grid(24, 24, 0.5)
    b_verts, b_faces = _make_uv_sphere(0.14, 12, 20)
    cfg = Config()
    model = ModelBuilder(verts, faces).build(Material(), cfg.physics, filter_rings=cfg.solver.filter_rings)
    solver = Solver(model, net, as_var(b_faces, jt.int32), config=cfg.solver)
    state = State(as_var(verts, jt.float32), jt.zeros((len(verts), 3), dtype=jt.float32))
    body_v = as_var(b_verts, jt.float32)
    control = Control(body_v, body_v, None, None)

    times = []
    with jt.no_grad():
        for s in range(steps):
            t0 = time.monotonic()
            solver.step(state, control, compute_energy=(s == steps - 1))
            jt.sync_all()
            times.append((time.monotonic() - t0) * 1000.0)
    ratios = to_numpy(model.edge_ratios(state.positions))
    return {
        "ok": True,
        "verts": int(len(verts)),
        "faces": int(len(faces)),
        "steps": steps,
        "warmup_ms": round(times[0], 1),
        "steady_ms_per_step": round(float(np.median(times[2:])), 1),
        "edge_p99": round(float(np.percentile(ratios, 99)), 4),
        "all_finite": bool(np.all(np.isfinite(to_numpy(state.positions)))),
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
    with jt.no_grad():
        for s in range(steps):
            t0 = time.monotonic()
            solver.step(state, control, compute_energy=(s == steps - 1))
            jt.sync_all()
            times.append((time.monotonic() - t0) * 1000.0)
    ratios = to_numpy(model.edge_ratios(state.positions))
    return {
        "ok": True,
        "verts": int(len(verts)),
        "tets": int(len(tets)),
        "steps": steps,
        "warmup_ms": round(times[0], 1),
        "steady_ms_per_step": round(float(np.median(times[2:])), 1),
        "edge_p99": round(float(np.percentile(ratios, 99)), 4),
        "all_finite": bool(np.all(np.isfinite(to_numpy(state.positions)))),
    }


def _bench_train_step(steps: int = 6) -> dict:
    """Self-contained synthetic training step (forward + energy grad + backward + Muon/AdamW)."""
    verts, faces = _make_cloth_grid(20, 20, 0.45)
    b_verts, b_faces = _make_uv_sphere(0.12, 10, 16)
    cfg = Config()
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

    from nedo.state import History
    from nedo.train.batch import _TotalEnergy

    state.history = History.zeros(state.positions.unsqueeze(0), initial_scale=net.initial_scale)
    node_ids = jt.zeros((len(verts),), dtype=jt.int32)
    times = []
    losses = []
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
        assert all(bool(safe_all(safe_isfinite(g)).item()) for g in grads), "non-finite training grad!"
        muon.step_with_grads([grads[i] for i in m_idx])
        adamw.step_with_grads([grads[i] for i in a_idx])
        jt.sync_all()
        times.append((time.monotonic() - t0) * 1000.0)
        losses.append(float(loss.item()))

    return {
        "ok": True,
        "steps": steps,
        "n_params": sum(int(p.numel()) for p in params),
        "warmup_ms": round(times[0], 1),
        "steady_ms_per_step": round(float(np.median(times[2:])), 1),
        "loss_first": round(losses[0], 5),
        "loss_last": round(losses[-1], 5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="auto",
                        choices=("auto", "cuda", "gpu", "musa", "mthreads", "acl", "npu", "ascend", "rocm", "hip", "mps", "cpu"))
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("checkpoints") / "2026-12-05.pt")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    resolved = resolve_device(args.device)
    report = {"hardware": _collect_hw_info(resolved)}
    print(f"=== NeDO Pure-Jittor Hardware Benchmark (device={resolved}) ===", flush=True)
    print(json.dumps(report["hardware"], indent=2, ensure_ascii=False), flush=True)

    report["primitives"] = _check_primitives()
    for k, v in report["primitives"].items():
        status = "PASS" if v["ok"] else "FAIL"
        print(f"  [primitive] {k:40s} {status} ({v.get('detail') or v.get('error')})", flush=True)

    net = _load_network(args.weights)
    for name, fn in [
        ("tet_infer", lambda: _bench_tet(net)),
        ("cloth_body_infer", lambda: _bench_cloth_body(net)),
        ("train_step_muon_adamw", lambda: _bench_train_step()),
    ]:
        try:
            report[name] = fn()
            print(f"  [bench]     {name:40s} PASS  steady={report[name]['steady_ms_per_step']} ms/step", flush=True)
        except Exception as e:
            report[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=5)}
            print(f"  [bench]     {name:40s} FAIL  {type(e).__name__}: {e}", flush=True)

    out_path = args.output or Path(f"hardware_bench_{resolved}.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved report -> {out_path}", flush=True)
    if resolved == "musa":
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
