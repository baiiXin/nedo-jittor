from dataclasses import replace
from pathlib import Path
import time
import traceback

import jittor as jt
import numpy as np

from benchmark_hardware import _make_cloth_grid, _make_tet_bar, _make_uv_sphere
from nedo.backend import current_runtime, get_host_op_counts, reset_host_op_counts, resolve_runtime
from nedo.collision.body import BodyContactQuery
from nedo.collision.dat import DAT
from nedo.collision.hash import Detector
from nedo.config import Config, Material, SolverConfig, TetMaterial, inference_weights, load_checkpoint
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.network import LearnedOptimizer, NormalizeBackward
from nedo.ops import as_var, safe_all, safe_isfinite, to_numpy
from nedo.solver import Solver
from nedo.state import ContactSnapshot, Control, History, State
from nedo.train.batch import EpisodeCache, TrainingBatch, prepare_batch
from nedo.train.runner import build_optimizers


def make_double_cloth(n: int = 8, size: float = 0.24, gap: float = 0.008, indent: float = 0.005):
    v0, f0 = _make_cloth_grid(n, n, size, height=0.0)
    v1, f1 = _make_cloth_grid(n, n, size, height=gap)
    ang = 0.35
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    rot = np.array([[ca, 0.0, -sa], [0.0, 1.0, 0.0], [sa, 0.0, ca]], dtype=np.float32)
    v1 = v1 @ rot.T
    r2 = v1[:, 0] ** 2 + v1[:, 2] ** 2
    v1[:, 1] -= indent * np.exp(-r2 / (0.06 ** 2)).astype(np.float32)
    verts = np.concatenate([v0, v1], axis=0).astype(np.float32)
    faces = np.concatenate([f0, f1 + len(v0)], axis=0).astype(np.int32)
    return verts, faces, len(v0)


def _pt_seg_sq_np(p, a, b):
    d = b - a
    l2 = float(np.dot(d, d))
    t = 0.0 if l2 <= 0.0 else float(np.clip(np.dot(p - a, d) / l2, 0.0, 1.0))
    diff = p - (a + t * d)
    return float(np.dot(diff, diff))


def _pt_tri_sq_np(p, a, b, c):
    u, v = b - a, c - a
    n = np.cross(u, v)
    area = float(np.dot(n, n))
    if area > 0.0:
        r = p - a
        bv = float(np.dot(np.cross(r, v), n)) / area
        bw = float(np.dot(np.cross(u, r), n)) / area
        if bv >= 0.0 and bw >= 0.0 and 1.0 - bv - bw >= 0.0:
            diff = p - (a + bv * u + bw * v)
            return float(np.dot(diff, diff))
    return min(_pt_seg_sq_np(p, a, b), _pt_seg_sq_np(p, a, c), _pt_seg_sq_np(p, b, c))


def _seg_seg_sq_np(p, q, c, d, eps: float = 1e-5):
    u, v, r = q - p, d - c, p - c
    a, e = float(np.dot(u, u)), float(np.dot(v, v))
    f, cd, b = float(np.dot(v, r)), float(np.dot(u, r)), float(np.dot(u, v))
    denom = a * e - b * b
    s = float(np.clip((b * f - cd * e) / denom, 0.0, 1.0)) if denom > 0.0 else 0.0
    t = (b * s + f) / max(e, 1e-30)
    if t < 0.0:
        s = float(np.clip(-cd / max(a, 1e-30), 0.0, 1.0))
        t = 0.0
    elif t > 1.0:
        s = float(np.clip((b - cd) / max(a, 1e-30), 0.0, 1.0))
        t = 1.0
    if e <= eps:
        s = float(np.clip(-cd / max(a, 1e-30), 0.0, 1.0))
        t = 0.0
    if a <= eps:
        s = 0.0
        t = float(np.clip(f / max(e, 1e-30), 0.0, 1.0)) if e > eps else 0.0
    diff = t * v - s * u - r
    return float(np.dot(diff, diff))


def brute_force_vt_ee(positions_np: np.ndarray, model, radius: float, edge_eps: float = 1e-5):
    pos = positions_np.astype(np.float64)
    faces = to_numpy(model.faces).astype(np.int64)
    edges = to_numpy(model.edges).astype(np.int64)
    vt_excl = set(to_numpy(model.vertex_triangle_filter).astype(np.int64).tolist())
    ee_excl = set(to_numpy(model.edge_edge_filter).astype(np.int64).tolist())
    nf, ne = len(faces), len(edges)
    r2 = float(radius) * float(radius)

    vt_pairs = {}
    for vid in range(len(pos)):
        p = pos[vid]
        for fid in range(nf):
            tri = faces[fid]
            if vid == tri[0] or vid == tri[1] or vid == tri[2]:
                continue
            if (vid * nf + fid) in vt_excl:
                continue
            d2 = _pt_tri_sq_np(p, pos[tri[0]], pos[tri[1]], pos[tri[2]])
            if d2 < r2:
                vt_pairs[(vid, fid)] = d2

    ee_pairs = {}
    for ea in range(ne):
        e0 = edges[ea]
        for eb in range(ea + 1, ne):
            e1 = edges[eb]
            if e0[0] == e1[0] or e0[0] == e1[1] or e0[1] == e1[0] or e0[1] == e1[1]:
                continue
            if (ea * ne + eb) in ee_excl:
                continue
            d2 = _seg_seg_sq_np(pos[e0[0]], pos[e0[1]], pos[e1[0]], pos[e1[1]], edge_eps)
            if d2 < r2:
                ee_pairs[(ea, eb)] = d2
    return vt_pairs, ee_pairs


def _check_sphere_and_body_parity() -> dict:
    v1, f1 = _make_uv_sphere(0.12, 10, 16)
    v2, f2 = _make_uv_sphere(0.10, 10, 16)
    v2 = v2 + np.array([0.28, 0.02, 0.0], dtype=np.float32)
    b_verts = np.concatenate([v1, v2], axis=0)
    b_faces = np.concatenate([f1, f2 + len(v1)], axis=0)
    tri = v1[f1]
    dots = np.sum(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * tri.mean(axis=1), axis=-1)
    assert np.all(dots > 0.0), "sphere normals must point outward"

    rng = np.random.default_rng(7)
    q_np = rng.uniform(-0.15, 0.42, size=(96, 3)).astype(np.float32)
    q_var = as_var(q_np, jt.float32)
    bv0 = as_var(b_verts, jt.float32)
    bv1 = as_var(b_verts + np.array([0.002, -0.001, 0.001], dtype=np.float32), jt.float32)

    rt = current_runtime()
    resolve_runtime(rt.device, "jittor")
    c_ref = BodyContactQuery(as_var(b_faces, jt.int32)).query(q_var, bv1, bv0, cull_radius=0.08)
    resolve_runtime(rt.device, "optimized")
    c_opt = BodyContactQuery(as_var(b_faces, jt.int32)).query(q_var, bv1, bv0, cull_radius=0.08)
    resolve_runtime(rt.device, rt.requested_backend)

    near = to_numpy(c_ref.clearance) < 0.075
    assert int(near.sum()) > 10
    clr_err = float(np.max(np.abs(to_numpy(c_ref.clearance)[near] - to_numpy(c_opt.clearance)[near])))
    pt_err = float(np.max(np.abs(to_numpy(c_ref.points)[near] - to_numpy(c_opt.points)[near])))
    cp_ref = to_numpy(c_ref.collision_points)
    cp_opt = to_numpy(c_opt.collision_points)
    comp_near = np.linalg.norm(q_np[:, None, :] - cp_ref, axis=-1) < 0.075
    plane_err = float(np.max(np.abs(cp_ref[comp_near] - cp_opt[comp_near])))
    assert clr_err < 1e-4 and pt_err < 1e-4 and plane_err < 1e-4, (
        f"body query mismatch clr={clr_err}, pt={pt_err}, plane={plane_err}"
    )
    return {"near_points": int(near.sum()), "clearance_max_err": clr_err, "point_max_err": pt_err, "plane_max_err": plane_err}


def _check_double_cloth_collision_and_dat() -> dict:
    verts, faces, n_layer = make_double_cloth(7, size=0.20, gap=0.007, indent=0.004)
    cfg = Config()
    scfg = replace(cfg.solver, dat=True, query_radius=0.015)
    model = ModelBuilder(verts, faces).build(Material(), cfg.physics, filter_rings=scfg.filter_rings)
    pos = as_var(verts, jt.float32)

    rt = current_runtime()
    resolve_runtime(rt.device, "jittor")
    p_ref = Detector(model, scfg).detect(pos, scfg.query_radius)
    resolve_runtime(rt.device, "optimized")
    p_opt = Detector(model, scfg).detect(pos, scfg.query_radius)
    resolve_runtime(rt.device, rt.requested_backend)

    vt_oracle, ee_oracle = brute_force_vt_ee(verts, model, scfg.query_radius, scfg.edge_eps)
    assert len(vt_oracle) > 0 and len(ee_oracle) > 0

    for label, pairs in (("jittor", p_ref), ("optimized", p_opt)):
        vt_got = list(zip(to_numpy(pairs.vertex_ids).tolist(), to_numpy(pairs.face_ids).tolist()))
        ee_got = list(zip(to_numpy(pairs.edge_a).tolist(), to_numpy(pairs.edge_b).tolist()))
        assert len(vt_got) == len(set(vt_got)), f"{label} duplicate VT pairs"
        assert len(ee_got) == len(set(ee_got)), f"{label} duplicate EE pairs"
        assert all(a < b for a, b in ee_got), f"{label} non-canonical EE pairs"
        vt_set, ee_set = set(vt_got), set(ee_got)
        r2 = scfg.query_radius ** 2
        missed_vt = [k for k, d2 in vt_oracle.items() if d2 < r2 * (1.0 - 1e-4) and k not in vt_set]
        missed_ee = [k for k, d2 in ee_oracle.items() if d2 < r2 * (1.0 - 1e-4) and k not in ee_set]
        extra_vt = [k for k in vt_set if k not in vt_oracle]
        extra_ee = [k for k in ee_set if k not in ee_oracle]
        assert not missed_vt and not missed_ee, f"{label} missed pairs vt={len(missed_vt)} ee={len(missed_ee)}"
        assert not extra_vt and not extra_ee, f"{label} false positive pairs vt={len(extra_vt)} ee={len(extra_ee)}"

    # Separated no-collision control
    verts_far = verts.copy()
    verts_far[n_layer:, 1] += 0.20
    p_far = Detector(model, scfg).detect(as_var(verts_far, jt.float32), scfg.query_radius)
    cross_vt_far = int(((to_numpy(p_far.vertex_ids) < n_layer) != (to_numpy(p_far.face_ids) < len(faces) // 2)).sum())
    assert cross_vt_far == 0

    # DAT: small safe motion must not lock; forced crossing must truncate
    dat = DAT(model, query_radius=scfg.query_radius, gamma=scfg.dat_gamma)
    snap = ContactSnapshot(pos.clone(), p_opt)
    small_prop = pos + as_var(np.full_like(verts, 1.0e-4), jt.float32)
    proj_free = dat.project(snap, small_prop, pos)
    retention = float(np.linalg.norm(to_numpy(proj_free.positions) - verts) / np.linalg.norm(to_numpy(small_prop) - verts))
    assert retention > 0.99, f"DAT over-truncated safe step: retention={retention}"

    forced = verts.copy()
    forced[n_layer:, 1] -= 0.030
    proj_cross = dat.project(snap, as_var(forced, jt.float32), pos)
    proj_np = to_numpy(proj_cross.positions)
    assert float(proj_np[n_layer:, 1].min()) > float(verts[:n_layer, 1].min()) - 1e-4
    assert float(np.linalg.norm(proj_np[n_layer:] - forced[n_layer:])) > 1e-2

    far_step = pos + as_var(np.full_like(verts, 0.020), jt.float32)
    proj_refresh = dat.project(snap, far_step, pos)
    assert int(to_numpy(proj_refresh.needs_refresh)[0]) == 1
    return {
        "vt_pairs": len(vt_oracle),
        "ee_pairs": len(ee_oracle),
        "free_retention": round(retention, 4),
    }


def _check_energy_gradients_fd64() -> dict:
    verts, faces, _ = make_double_cloth(4, size=0.12, gap=0.0035, indent=0.001)
    b_verts, b_faces = _make_uv_sphere(0.08, 8, 12)
    b_verts[:, 1] -= 0.079
    cfg = Config()
    model = ModelBuilder(verts, faces).build(Material(), cfg.physics, filter_rings=cfg.solver.filter_rings)
    net = LearnedOptimizer()
    net.eval()
    solver = Solver(model, net, as_var(b_faces, jt.int32), config=cfg.solver)

    rng = np.random.default_rng(11)
    cur_np = verts.copy()
    cand_np = (verts + rng.normal(0.0, 4e-4, size=verts.shape)).astype(np.float32)
    inert_np = (verts + rng.normal(0.0, 2e-4, size=verts.shape)).astype(np.float32)
    bv = as_var(b_verts, jt.float32)
    cur = as_var(cur_np, jt.float32)
    inert = as_var(inert_np, jt.float32)
    cand = as_var(cand_np, jt.float32)
    bc = solver.body_query.query(cur, bv, bv)
    pairs = solver.detector.detect(cand, cfg.solver.query_radius)

    g_ana = to_numpy(solver.energy.gradient(cand, inert, cur, bc, cloth_pairs=pairs)).astype(np.float64)
    eps = 2.0e-4
    fd = np.zeros_like(g_ana)
    sample_v = [0, 5, 10, 17, 22, 27]
    for vid in sample_v:
        for axis in range(3):
            p_plus = cand_np.copy()
            p_minus = cand_np.copy()
            p_plus[vid, axis] += eps
            p_minus[vid, axis] -= eps
            v_p, _ = solver.energy.evaluate(as_var(p_plus, jt.float32), inert, cur, bc, cloth_pairs=pairs)
            v_m, _ = solver.energy.evaluate(as_var(p_minus, jt.float32), inert, cur, bc, cloth_pairs=pairs)
            fd[vid, axis] = (float(v_p) - float(v_m)) / (2.0 * eps)

    a_sub = g_ana[sample_v].ravel()
    f_sub = fd[sample_v].ravel()
    rel_err = float(np.linalg.norm(a_sub - f_sub) / max(np.linalg.norm(f_sub), 1e-12))
    cos = float(np.dot(a_sub, f_sub) / (np.linalg.norm(a_sub) * np.linalg.norm(f_sub)))
    assert rel_err < 1.5e-2 and cos > 0.9995, f"cloth energy grad FD mismatch rel={rel_err}, cos={cos}"

    # Tet elasticity gradient finite-difference check
    tv, tt, tpin = _make_tet_bar(4, 3, 3, 0.04)
    tmodel = TetModelBuilder(tv, tt, pinned=tpin).build(TetMaterial(), cfg.physics)
    tsolver = Solver(tmodel, net, jt.empty((0, 3), dtype=jt.int32), config=cfg.solver)
    tcand_np = (tv + rng.normal(0.0, 5e-4, size=tv.shape)).astype(np.float32)
    tcur = as_var(tv, jt.float32)
    ep = tsolver._empty_pairs
    tg_ana = to_numpy(tsolver.energy.gradient(as_var(tcand_np, jt.float32), tcur, tcur, None, cloth_pairs=ep)).astype(np.float64)
    t_sample = [4, 13, 21, 30]
    t_fd = np.zeros((len(t_sample), 3), dtype=np.float64)
    for r_i, vid in enumerate(t_sample):
        for axis in range(3):
            pp, pm = tcand_np.copy(), tcand_np.copy()
            pp[vid, axis] += eps
            pm[vid, axis] -= eps
            vp, _ = tsolver.energy.evaluate(as_var(pp, jt.float32), tcur, tcur, None, cloth_pairs=ep)
            vm, _ = tsolver.energy.evaluate(as_var(pm, jt.float32), tcur, tcur, None, cloth_pairs=ep)
            t_fd[r_i, axis] = (float(vp) - float(vm)) / (2.0 * eps)
    ta_sub = tg_ana[t_sample].ravel()
    tf_sub = t_fd.ravel()
    t_rel = float(np.linalg.norm(ta_sub - tf_sub) / max(np.linalg.norm(tf_sub), 1e-12))
    assert t_rel < 1.5e-2, f"tet energy grad FD mismatch rel={t_rel}"
    return {"cloth_grad_rel_err": round(rel_err, 5), "cloth_grad_cos": round(cos, 6), "tet_grad_rel_err": round(t_rel, 5)}


class _MiniEpisode:
    def __init__(self, solver: Solver, state: State, control: Control):
        self.solver = solver
        self.state = state
        self.control = control
        self.cloth_contact = True
        self._cache = EpisodeCache()


def _check_solver_replay_and_training(weights_path: Path) -> dict:
    weights = inference_weights(load_checkpoint(weights_path))
    net = LearnedOptimizer(**weights["config"]["network"])
    net.load_state_dict(weights["network"])
    net.eval()

    # 1. Non-zero history Solver replay + DAT history displacement check
    verts, faces, _ = make_double_cloth(6, size=0.18, gap=0.006, indent=0.003)
    cfg = Config()
    scfg = replace(cfg.solver, dat=True, iterations=3, query_radius=0.015)
    model = ModelBuilder(verts, faces).build(Material(), cfg.physics, filter_rings=scfg.filter_rings)
    solver = Solver(model, net, jt.empty((0, 3), dtype=jt.int32), config=scfg)
    state = State(as_var(verts, jt.float32), as_var(np.full_like(verts, -0.05), jt.float32))
    empty_b = jt.empty((0, 3), dtype=jt.float32)
    ctrl = Control(empty_b, empty_b, None, None)
    solver.prepare(state, ctrl)
    rng = np.random.default_rng(23)
    state.history = History(
        as_var(rng.normal(0.0, 0.1, size=(1, len(verts), 3)).astype(np.float32), jt.float32),
        as_var(rng.normal(0.0, 1e-4, size=(1, len(verts), 3)).astype(np.float32), jt.float32),
        as_var(np.array([[[-7.5, -7.5, -7.5]]], dtype=np.float32), jt.float32),
    )
    cand_before = to_numpy(state.candidate)
    step_res = solver.iterate(state, ctrl, compute_energy=True)
    accepted_delta = to_numpy(step_res.positions) - cand_before
    hist_delta = to_numpy(step_res.history.last_update)[0]
    assert float(np.max(np.abs(accepted_delta - hist_delta))) < 1e-6

    # 2. NormalizeBackward exact unit-norm backward verification
    x_var = as_var(rng.normal(0.0, 2.0, size=(2, 10, 3)).astype(np.float32), jt.float32)
    x_var.start_grad()
    up_np = (rng.normal(0.0, 5.0, size=(2, 10, 3)) * np.array([[[100.0]], [[0.01]]], dtype=np.float64)).astype(np.float32)
    y_var = NormalizeBackward.apply(x_var)
    loss_nb = (y_var * as_var(up_np, jt.float32)).sum()
    gx = to_numpy(jt.grad(loss_nb, [x_var])[0])
    norms = np.linalg.norm(gx.reshape(2, -1), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), f"NormalizeBackward norm mismatch: {norms}"

    # 3. Packed batch order invariance + real TrainingBatch Muon/AdamW step + NaN episode isolation
    train_net = LearnedOptimizer(**weights["config"]["network"])
    train_net.load_state_dict(weights["network"])
    train_net.train()
    t_scfg = SolverConfig(dat=False, iterations=2, initialization="inertial")
    b_verts, b_faces = _make_uv_sphere(0.10, 8, 12)
    bv = as_var(b_verts, jt.float32)
    t_ctrl = Control(bv, bv, None, None)

    episodes = []
    for nx, ny, h in ((6, 6, 0.102), (8, 7, 0.103)):
        ev, ef = _make_cloth_grid(nx, ny, 0.25, height=h)
        em = ModelBuilder(ev, ef).build(Material(), cfg.physics, filter_rings=t_scfg.filter_rings)
        es = Solver(em, train_net, as_var(b_faces, jt.int32), config=t_scfg)
        est = State(as_var(ev, jt.float32), jt.zeros((len(ev), 3), dtype=jt.float32))
        episodes.append(_MiniEpisode(es, est, t_ctrl))

    prepare_batch(episodes)
    tb = TrainingBatch(train_net)
    with jt.no_grad():
        comp_01, loss_01 = tb.iterate(episodes, [0, 1], body_stiffness=1000.0, cloth_stiffness=1000.0)
        for ep in episodes:
            ep._cache.clear_gradient()
        comp_10, loss_10 = tb.iterate(episodes, [1, 0], body_stiffness=1000.0, cloth_stiffness=1000.0)
        for ep in episodes:
            ep._cache.clear_gradient()
    l01 = to_numpy(loss_01)
    l10 = to_numpy(loss_10)[::-1]
    order_err = float(np.max(np.abs(l01 - l10)))
    assert order_err < 1e-3, f"batch order discrepancy: {order_err}"

    # Poisoned episode isolation + optimizer update
    ep_bad_v, ep_bad_f = _make_cloth_grid(5, 5, 0.2, height=0.105)
    em_bad = ModelBuilder(ep_bad_v, ep_bad_f).build(Material(), cfg.physics, filter_rings=t_scfg.filter_rings)
    es_bad = Solver(em_bad, train_net, as_var(b_faces, jt.int32), config=t_scfg)
    est_bad = State(as_var(ep_bad_v, jt.float32), jt.zeros((len(ep_bad_v), 3), dtype=jt.float32))
    ep_bad = _MiniEpisode(es_bad, est_bad, t_ctrl)
    prepare_batch([ep_bad])
    bad_cand = to_numpy(ep_bad.state.candidate)
    bad_cand[0, 0] = np.nan
    ep_bad.state.candidate = as_var(bad_cand, jt.float32)

    all_eps = [episodes[0], episodes[1], ep_bad]
    selected = [0, 1, 2]
    completed, losses, finite, grads = tb.iterate_and_backward(
        all_eps, selected, body_stiffness=1000.0, cloth_stiffness=1000.0,
    )
    assert finite and [idx for idx, _ in completed] == [0, 1], "poisoned episode failed to isolate cleanly"
    assert all(bool(safe_all(safe_isfinite(g)).item()) for g in grads if int(g.numel()) > 0)

    opts = build_optimizers(train_net, Config().train if hasattr(Config(), "train") else type("T", (), {"optimizer": "muon", "weight_decay": 1e-6, "lr_schedule": [{"step": 0, "rate": 1e-4, "interpolation": "linear"}]})())
    before_p0 = to_numpy(list(train_net.parameters())[0]).copy()
    grad_scale = 1.0 / float(len(selected))
    for opt, idxs in opts.values():
        opt.step_with_grads([grads[i] for i in idxs], grad_scale=grad_scale)
    after_p0 = to_numpy(list(train_net.parameters())[0])
    param_delta = float(np.linalg.norm(after_p0 - before_p0))
    assert param_delta > 0.0 and np.isfinite(param_delta)
    return {
        "batch_order_max_err": order_err,
        "accepted_with_poisoned": [idx for idx, _ in completed],
        "param_update_norm": round(param_delta, 6),
    }


def run_quick_suite(*, device: str = "auto", backend: str = "auto", weights_path: Path | None = None) -> dict:
    reset_host_op_counts()
    runtime = resolve_runtime(device, backend)
    root = Path(__file__).resolve().parent.parent
    w_path = (weights_path or (root / "checkpoints/2026-12-05.pt")).resolve()
    if not w_path.is_file():
        raise FileNotFoundError(f"Weights checkpoint not found: {w_path}")

    cases = [
        ("sphere_and_body_parity", _check_sphere_and_body_parity),
        ("double_cloth_collision_and_dat", _check_double_cloth_collision_and_dat),
        ("energy_gradients_fd64", _check_energy_gradients_fd64),
        ("solver_replay_and_training", lambda: _check_solver_replay_and_training(w_path)),
    ]
    results = {}
    passed = 0
    t_suite = time.monotonic()
    for name, fn in cases:
        t0 = time.monotonic()
        try:
            metrics = fn()
            jt.sync_all()
            results[name] = {
                "ok": True,
                "seconds": round(time.monotonic() - t0, 3),
                "metrics": metrics,
            }
            passed += 1
        except Exception as e:
            results[name] = {
                "ok": False,
                "seconds": round(time.monotonic() - t0, 3),
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=6),
            }

    return {
        "suite": "quick",
        "ok": passed == len(cases) and runtime.vendor_verified,
        "passed": passed,
        "total": len(cases),
        "seconds": round(time.monotonic() - t_suite, 3),
        "runtime": runtime.to_dict(),
        "explicit_host_ops": get_host_op_counts(),
        "cases": results,
    }
