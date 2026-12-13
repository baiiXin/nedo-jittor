from pathlib import Path
import subprocess
import sys

from bench.kernels import run_kernel_golden_suite
from nedo.backend import has_acl_runtime, has_cuda_runtime


def test_ascend_kernel_builder_dry_run():
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "build_ascend_kernels.py"), "--check"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ascendc_kernels.cpp" in proc.stdout


def test_ascend_native_zero_host_golden_suite():
    dev = "acl" if has_acl_runtime() else ("cuda" if has_cuda_runtime() else "cpu")
    report = run_kernel_golden_suite(device=dev, target_backend="native")
    failed = {k: v for k, v in report["kernels"].items() if not v["ok"]}
    assert report["ok"], f"Ascend native golden failures: {failed}"
    assert report["kernels"]["body_contact_query"]["host_ops"] == {}
    assert "scatter_min_1d" not in report["kernels"]["dat_and_scatter_min"]["host_ops"]
