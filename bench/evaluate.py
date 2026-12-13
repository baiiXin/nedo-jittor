from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = Path(__file__).resolve().parent / "baselines" / "official_nedo_14cases.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _can_render() -> bool:
    return (
        importlib.util.find_spec("pyvista") is not None
        and importlib.util.find_spec("imageio") is not None
    )


def _render_rollout_mp4(repo: Path, case_dir: Path, out_mp4: Path) -> tuple[bool, str | None]:
    env = os.environ.copy()
    env["PYVISTA_OFF_SCREEN"] = "true"
    cmd = [
        sys.executable,
        str(repo / "render.py"),
        str(case_dir),
        "--output", str(out_mp4),
    ]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", *cmd]
    proc = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True)
    if proc.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        tail = (proc.stderr or proc.stdout)[-400:].strip()
        return False, f"render failed (rc={proc.returncode}): {tail}"
    return True, None


def _extract_keyframes(mp4_path: Path, count: int = 5) -> list[np.ndarray]:
    import imageio.v3 as iio
    frames = list(iio.imiter(mp4_path))
    if not frames:
        return []
    idxs = np.linspace(0, len(frames) - 1, count).round().astype(int)
    return [np.asarray(frames[i])[..., :3] for i in idxs]


def _resize_rgb(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    if (h, w) == (target_h, target_w):
        return img
    try:
        from PIL import Image
        return np.asarray(Image.fromarray(img).resize((target_w, target_h), Image.Resampling.BILINEAR))
    except ImportError:
        yi = np.linspace(0, h - 1, target_h).round().astype(int)
        xi = np.linspace(0, w - 1, target_w).round().astype(int)
        return img[yi][:, xi]


def _prepend_label(row: np.ndarray, lines: list[str], accent_rgb: tuple[int, int, int], width: int = 136) -> np.ndarray:
    h = row.shape[0]
    panel = np.full((h, width, 3), 248, dtype=np.uint8)
    panel[:, :6] = np.asarray(accent_rgb, dtype=np.uint8)
    panel[:, -1:] = 210
    try:
        from PIL import Image, ImageDraw
        im = Image.fromarray(panel)
        draw = ImageDraw.Draw(im)
        y = max(10, h // 2 - 11 * len(lines))
        for idx, text in enumerate(lines):
            color = (30, 35, 45) if idx == 0 else (95, 102, 115)
            draw.text((14, y + idx * 18), text, fill=color)
        panel = np.asarray(im)
    except ImportError:
        pass
    return np.concatenate([panel, row], axis=1)


def _build_visual_strip(
    case_mp4: Path,
    out_png: Path,
    *,
    case_name: str = "",
    official_mp4: Path | None = None,
    thumb_h: int = 160,
    jittor_sub: str = "",
    official_sub: str = "",
) -> dict:
    import imageio.v3 as iio
    frames = _extract_keyframes(case_mp4, count=5)
    if not frames:
        return {"ok": False, "error": "zero frames decoded"}
    h0, w0 = frames[0].shape[:2]
    thumb_w = max(64, int(round(thumb_h * w0 / max(h0, 1))))
    cur_row = np.concatenate([_resize_rgb(f, thumb_h, thumb_w) for f in frames], axis=1)

    std_val = float(cur_row.astype(np.float32).std())
    non_blank = std_val > 2.0
    info = {
        "ok": non_blank,
        "keyframes": len(frames),
        "pixel_std": round(std_val, 2),
        "strip_png": str(out_png),
    }

    jt_lines = [c for c in [case_name, "NeDO-Jittor", jittor_sub] if c]
    if official_mp4 is not None and official_mp4.is_file():
        off_frames = _extract_keyframes(official_mp4, count=5)
        if len(off_frames) == len(frames):
            off_row = np.concatenate([_resize_rgb(f, thumb_h, thumb_w) for f in off_frames], axis=1)
            mae = float(np.mean(np.abs(off_row.astype(np.float32) - cur_row.astype(np.float32))) / 255.0)
            info["vs_official_pixel_mae"] = round(mae, 4)
            off_labeled = _prepend_label(
                off_row, [c for c in [case_name, "Official NeDO", official_sub] if c], (59, 130, 246),
            )
            cur_labeled = _prepend_label(cur_row, jt_lines, (16, 185, 129))
            sep = np.full((2, cur_labeled.shape[1], 3), 215, dtype=np.uint8)
            grid = np.concatenate([off_labeled, sep, cur_labeled], axis=0)
        else:
            grid = _prepend_label(cur_row, jt_lines, (16, 185, 129))
    else:
        grid = _prepend_label(cur_row, jt_lines, (16, 185, 129))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out_png, grid)
    return info


def _find_official_mp4(official_dir: Path | None, case: str) -> Path | None:
    if official_dir is None or not official_dir.is_dir():
        return None
    cdir = official_dir / case
    if cdir.is_dir():
        mp4s = sorted(cdir.glob("*.mp4"))
        if mp4s:
            return mp4s[0]
    direct = official_dir / f"{case}.mp4"
    return direct if direct.is_file() else None


def _run_one_case(
    *,
    repo: Path,
    case: str,
    ref: dict,
    tolerances: dict,
    weights: Path,
    out_root: Path,
    device: str,
    backend: str,
    gpu_id: str | None,
    max_steps: int | None,
    reuse_existing: bool,
    do_render: bool,
    official_dir: Path | None,
) -> dict:
    case_dir = out_root / case
    cfg_path = repo / "examples/configs" / f"{case}.yaml"
    res_json = case_dir / "result.json"
    met_jsonl = case_dir / "metrics.jsonl"
    rollout_npz = case_dir / "rollout.npz"
    expected_steps = int(ref["steps"]) if max_steps is None else min(int(ref["steps"]), int(max_steps))

    reused = False
    wall_s = 0.0
    if reuse_existing and res_json.is_file() and rollout_npz.is_file():
        existing = json.loads(res_json.read_text())
        if existing.get("status") == "complete" and int(existing.get("steps", -1)) == expected_steps:
            reused = True

    if not reused:
        if case_dir.exists():
            shutil.rmtree(case_dir)
        cmd = [
            sys.executable, "-u", str(repo / "infer.py"),
            "--config", str(cfg_path),
            "--weights", str(weights),
            "--output", str(case_dir),
            "--device", device,
            "--backend", backend,
        ]
        if max_steps is not None:
            cmd.extend(["--steps", str(max_steps)])
        env = os.environ.copy()
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True)
        wall_s = time.monotonic() - t0
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "run.log").write_text(proc.stdout + "\n---STDERR---\n" + proc.stderr)
        if proc.returncode != 0 or not res_json.is_file():
            tail = (proc.stderr or proc.stdout)[-500:].strip()
            return {
                "case": case,
                "ok": False,
                "error": f"infer failed (rc={proc.returncode}): {tail}",
                "wall_seconds": round(wall_s, 3),
            }

    res = json.loads(res_json.read_text())
    rows = [json.loads(line) for line in met_jsonl.read_text().splitlines() if line.strip()] if met_jsonl.is_file() else []
    last = rows[-1] if rows else {}

    steps_done = int(res.get("steps", 0))
    sim_s = float(res.get("seconds", 0.0))
    p99 = float(last.get("edge_p99", float("nan")))
    emax = float(last.get("edge_max", float("nan")))
    bad = float(last.get("bad_edge_fraction", 1.0))
    depth_mm = float(last.get("body_max_depth_mm", 0.0))

    ref_p99 = float(ref["edge_p99"])
    ref_s = float(ref["sim_seconds"])
    p99_abs_diff = abs(p99 - ref_p99)
    p99_rel_diff = p99_abs_diff / max(ref_p99, 1.0)

    is_full = max_steps is None or expected_steps == int(ref["steps"])
    p99_ok = True
    if is_full:
        p99_ok = bool(
            np.isfinite(p99)
            and (
                p99_abs_diff <= float(tolerances["edge_p99_abs_tol"])
                or p99_rel_diff <= float(tolerances["edge_p99_rel_tol"])
            )
        )
    else:
        p99_ok = bool(np.isfinite(p99) and p99 < 3.5)

    sim_ok = (
        res.get("status") == "complete"
        and steps_done == expected_steps
        and np.isfinite(p99)
        and np.isfinite(emax)
        and bad <= float(tolerances["max_bad_edge_fraction"])
        and p99_ok
    )

    visual = {"ok": True, "skipped": True}
    if do_render and rollout_npz.is_file():
        mp4_path = case_dir / f"{case}.mp4"
        if not (reused and mp4_path.is_file() and mp4_path.stat().st_size > 0):
            r_ok, r_err = _render_rollout_mp4(repo, case_dir, mp4_path)
        else:
            r_ok, r_err = True, None
        if r_ok:
            off_mp4 = _find_official_mp4(official_dir, case) if is_full else None
            strip_info = _build_visual_strip(
                mp4_path,
                case_dir / "visual_compare.png",
                case_name=case,
                official_mp4=off_mp4,
                jittor_sub=f"{sim_s:.1f}s | p99={p99:.3f}",
                official_sub=f"{ref_s:.1f}s | p99={ref_p99:.3f}",
            )
            visual = {"mp4": str(mp4_path), **strip_info}
        else:
            visual = {"ok": False, "error": r_err}

    ok = bool(sim_ok and visual.get("ok", False))
    reasons = []
    if res.get("status") != "complete" or steps_done != expected_steps:
        reasons.append(f"steps {steps_done}/{expected_steps} (status={res.get('status')})")
    if bad > float(tolerances["max_bad_edge_fraction"]):
        reasons.append(f"bad_edge_fraction={bad:.4f}")
    if not p99_ok:
        reasons.append(f"edge_p99={p99:.4f} vs official={ref_p99:.4f}")
    if not visual.get("ok", False):
        reasons.append(f"visual: {visual.get('error')}")

    return {
        "case": case,
        "ok": ok,
        "reused": reused,
        "gpu": gpu_id,
        "steps": steps_done,
        "expected_steps": expected_steps,
        "sim_seconds": round(sim_s, 3),
        "ms_per_step": round(1000.0 * sim_s / max(steps_done, 1), 2),
        "official_sim_seconds": ref_s,
        "time_ratio_vs_official": round(sim_s / max(ref_s, 1e-6), 2) if is_full else None,
        "edge_p99": round(p99, 4),
        "official_edge_p99": round(ref_p99, 4),
        "edge_p99_abs_diff": round(p99_abs_diff, 4) if is_full else None,
        "edge_max": round(emax, 4),
        "official_edge_max": round(float(ref["edge_max"]), 4),
        "bad_edge_fraction": round(bad, 6),
        "body_max_depth_mm": round(depth_mm, 3),
        "visual": visual,
        "failure_reasons": reasons,
    }


def _build_overview_mosaic(out_root: Path, case_names: list[str]) -> str | None:
    import imageio.v3 as iio
    strips = []
    for name in case_names:
        p = out_root / name / "visual_compare.png"
        if p.is_file():
            strips.append(np.asarray(iio.imread(p))[..., :3])
    if not strips:
        return None
    w = min(s.shape[1] for s in strips)
    rows = []
    for s in strips:
        h_scaled = max(32, int(round(s.shape[0] * w / max(s.shape[1], 1))))
        rows.append(_resize_rgb(s, h_scaled, w))
        rows.append(np.full((4, w, 3), 165, dtype=np.uint8))
    mosaic = np.concatenate(rows[:-1], axis=0)
    out_png = out_root / "visual_overview_14cases.png"
    iio.imwrite(out_png, mosaic)
    return str(out_png)


def run_14case_evaluation(
    *,
    output_dir: Path,
    repo_dir: Path | None = None,
    baseline_path: Path | None = None,
    weights_path: Path | None = None,
    device: str = "auto",
    backend: str = "auto",
    gpus: list[str] | None = None,
    cases_filter: list[str] | None = None,
    max_steps: int | None = None,
    reuse_existing: bool = False,
    render_videos: bool = True,
    official_results_dir: Path | None = None,
) -> dict:
    repo = (repo_dir or REPO_ROOT).resolve()
    b_path = (baseline_path or DEFAULT_BASELINE).resolve()
    baseline = json.loads(b_path.read_text())
    w_path = (weights_path or (repo / baseline["weights_file"])).resolve()
    if not w_path.is_file():
        raise FileNotFoundError(f"Weights checkpoint not found: {w_path}")

    w_sha = _sha256(w_path)
    weights_verified = w_sha == baseline["weights_sha256"]

    all_cases = list(baseline["cases"].keys())
    selected_cases = [c for c in all_cases if c in set(cases_filter)] if cases_filter else all_cases
    if not selected_cases:
        raise ValueError("No evaluation cases selected.")

    # Schedule heaviest scenes first across multi-GPU workers
    ordered = sorted(selected_cases, key=lambda c: float(baseline["cases"][c]["sim_seconds"]), reverse=True)
    out_root = output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    do_render = bool(render_videos and _can_render())

    worker_gpus = gpus if (gpus and len(gpus) > 0) else [None]
    n_workers = len(worker_gpus)
    t_wall0 = time.monotonic()
    raw_results: dict[str, dict] = {}

    if n_workers == 1:
        for name in ordered:
            print(f"[eval] running {name} ...", flush=True)
            r = _run_one_case(
                repo=repo, case=name, ref=baseline["cases"][name], tolerances=baseline["tolerances"],
                weights=w_path, out_root=out_root, device=device, backend=backend, gpu_id=worker_gpus[0],
                max_steps=max_steps, reuse_existing=reuse_existing, do_render=do_render,
                official_dir=official_results_dir,
            )
            raw_results[name] = r
            tag = "PASS" if r.get("ok") else "FAIL"
            print(f"[eval] {name:22s} {tag}  sim={r.get('sim_seconds')}s  p99={r.get('edge_p99')}", flush=True)
    else:
        import queue
        gpu_queue: queue.Queue[str] = queue.Queue()
        for g in worker_gpus:
            gpu_queue.put(g)

        worker_idx = 0
        def _worker(case_name: str) -> dict:
            nonlocal worker_idx
            gid = gpu_queue.get()
            if worker_idx == 1:
                time.sleep(2.0)
            worker_idx += 1
            try:
                print(f"[eval:gpu{gid}] start {case_name}", flush=True)
                r = _run_one_case(
                    repo=repo, case=case_name, ref=baseline["cases"][case_name], tolerances=baseline["tolerances"],
                    weights=w_path, out_root=out_root, device="cuda", backend=backend, gpu_id=gid,
                    max_steps=max_steps, reuse_existing=reuse_existing, do_render=do_render,
                    official_dir=official_results_dir,
                )
                tag = "PASS" if r.get("ok") else "FAIL"
                print(f"[eval:gpu{gid}] {case_name:22s} {tag}  sim={r.get('sim_seconds')}s  p99={r.get('edge_p99')}", flush=True)
                return r
            finally:
                gpu_queue.put(gid)

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_worker, name): name for name in ordered}
            for fut in as_completed(futs):
                name = futs[fut]
                raw_results[name] = fut.result()

    wall_total = round(time.monotonic() - t_wall0, 3)
    ordered_results = {name: raw_results[name] for name in selected_cases}
    passed = sum(1 for r in ordered_results.values() if r.get("ok"))
    total_sim_s = round(sum(float(r.get("sim_seconds", 0.0)) for r in ordered_results.values()), 3)
    off_total_s = round(sum(float(baseline["cases"][c]["sim_seconds"]) for c in selected_cases), 3)
    is_full = max_steps is None

    overview_png = _build_overview_mosaic(out_root, selected_cases) if do_render else None

    return {
        "suite": "full_14cases" if len(selected_cases) == 14 and is_full else "subset_cases",
        "ok": passed == len(selected_cases),
        "passed": passed,
        "total": len(selected_cases),
        "excluded_cases": baseline["excluded_cases"],
        "device": device,
        "backend": backend,
        "gpus": gpus,
        "weights": str(w_path),
        "weights_sha256": w_sha,
        "weights_matches_official": weights_verified,
        "total_sim_seconds": total_sim_s,
        "official_total_sim_seconds": off_total_s if is_full else None,
        "total_time_ratio_vs_official": round(total_sim_s / max(off_total_s, 1e-6), 2) if is_full else None,
        "wall_clock_seconds": wall_total,
        "render_enabled": do_render,
        "visual_overview_png": overview_png,
        "cases": ordered_results,
    }
