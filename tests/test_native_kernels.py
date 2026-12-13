import jittor as jt
import pytest

from bench.kernels import run_kernel_golden_suite
from nedo.backend import has_cuda_runtime, has_musa_runtime


@pytest.mark.skipif(not (has_cuda_runtime() or has_musa_runtime()), reason="Requires CUDA or MUSA GPU")
def test_native_simt_kernel_golden_suite():
    dev = "musa" if has_musa_runtime() else "cuda"
    report = run_kernel_golden_suite(device=dev, target_backend="native")
    failed = {k: v for k, v in report["kernels"].items() if not v["ok"]}
    assert report["ok"], f"Native SIMT kernel golden failures: {failed}"
