from pathlib import Path
import subprocess
import sys

import jittor as jt
import numpy as np
import pytest

from benchmark_hardware import _bench_cloth_body, _load_network, _make_uv_sphere
from nedo.backend import has_acl_runtime, has_musa_runtime, has_rocm_runtime, resolve_runtime
from nedo.collision.body import BodyContactQuery
from nedo.ops import as_var, to_numpy

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_uv_sphere_outward_normals_and_signed_clearance():
    resolve_runtime("cpu", "optimized")
    verts, faces = _make_uv_sphere(0.14, 12, 20)
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dots = np.sum(normals * tri.mean(axis=1), axis=-1)
    assert len(faces) == 440
    assert np.all(dots > 0.0)

    bv = as_var(verts, jt.float32)
    pts = as_var(np.array([[0.0, 0.02, 0.0], [0.0, 0.24, 0.0]], dtype=np.float32), jt.float32)
    clr = to_numpy(BodyContactQuery(as_var(faces, jt.int32)).query(pts, bv, bv).clearance).ravel()
    assert clr[0] < -0.10
    assert clr[1] > 0.08


def test_cloth_body_benchmark_activates_contact():
    resolve_runtime("cpu", "optimized")
    net, meta = _load_network(REPO_ROOT / "checkpoints/2026-12-05.pt")
    assert meta["random_weights"] is False
    res = _bench_cloth_body(net, steps=8)
    assert res["ok"] is True
    assert res["active_contact_vertices"] > 0
    assert res["body_contact_energy"] > 0.0


def test_missing_weights_rejected_unless_explicit():
    with pytest.raises(FileNotFoundError):
        _load_network(REPO_ROOT / "checkpoints/does_not_exist.pt")
    _, meta = _load_network(None, allow_random=True)
    assert meta["random_weights"] is True
    assert meta["seed"] == 317


def test_unverified_vendor_devices_rejected():
    if not has_musa_runtime():
        with pytest.raises(RuntimeError):
            resolve_runtime("musa")
    if not has_acl_runtime():
        with pytest.raises(RuntimeError):
            resolve_runtime("acl")
    if not has_rocm_runtime():
        with pytest.raises(RuntimeError):
            resolve_runtime("rocm")
    rt = resolve_runtime("cpu", "optimized")
    assert rt.device == "cpu"


def test_cli_nonzero_exit_on_failure(tmp_path: Path):
    out_json = tmp_path / "fail_bench.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmark_hardware.py"),
            "--device", "cpu",
            "--weights", str(tmp_path / "missing.pt"),
            "--output", str(out_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert out_json.is_file()

    proc_infer = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "infer.py"),
            "--config", str(REPO_ROOT / "examples/configs/teapot-flat.yaml"),
            "--weights", str(tmp_path / "missing.pt"),
            "--output", str(tmp_path / "out_infer"),
            "--device", "cpu",
            "--steps", "1",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_infer.returncode != 0


def test_license_is_apache_2():
    lic = (REPO_ROOT / "LICENSE").read_text()
    assert "Apache License" in lic and "Version 2.0" in lic
    readme = (REPO_ROOT / "README.md").read_text()
    assert "MIT License" not in readme
