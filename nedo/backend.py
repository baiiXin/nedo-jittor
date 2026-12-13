from dataclasses import asdict, dataclass
import os
from pathlib import Path
import platform
import subprocess
import sys

import jittor as jt

SUPPORTED_DEVICES = (
    "auto", "cuda", "gpu", "musa", "mthreads",
    "ascend", "acl", "npu", "rocm", "hip", "mps", "cpu",
)
SUPPORTED_BACKENDS = ("auto", "jittor", "optimized", "native")


@dataclass(frozen=True)
class RuntimeInfo:
    requested_device: str
    requested_backend: str
    device: str
    backend: str
    device_name: str | None
    vendor_verified: bool
    jittor_version: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["platform"] = platform.platform()
        data["machine"] = platform.machine()
        data["cpu_count"] = os.cpu_count()
        data["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS")
        data["explicit_host_ops"] = get_host_op_counts()
        return data


_CURRENT_RUNTIME = RuntimeInfo(
    requested_device="auto",
    requested_backend="auto",
    device="cpu",
    backend="optimized",
    device_name=None,
    vendor_verified=True,
    jittor_version=getattr(jt, "__version__", "unknown"),
)
_HOST_OP_COUNTS: dict[str, int] = {}


def _probe_cmd(cmd: list[str]) -> str | None:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=4)
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        return lines[0] if lines else None
    except Exception:
        return None


def _compiler_flag(name: str) -> bool:
    try:
        import jittor.compiler as compiler
        return bool(int(getattr(compiler, name, 0)))
    except Exception:
        return False


def _compiler_has_attr(name: str) -> bool:
    try:
        import jittor.compiler as compiler
        return hasattr(compiler, name)
    except Exception:
        return False


def _set_flag(name: str, value: int):
    if hasattr(jt.flags, name):
        try:
            setattr(jt.flags, name, int(value))
        except Exception:
            pass


def has_acl_runtime() -> bool:
    return _compiler_flag("has_acl")


def has_musa_runtime() -> bool:
    if _compiler_flag("has_musa") or _compiler_has_attr("musa_path"):
        return True
    return Path("/usr/local/musa").exists() and _probe_cmd(["mthreads-gmi", "-L"]) is not None


def has_rocm_runtime() -> bool:
    if _compiler_flag("has_rocm"):
        return True
    return _probe_cmd(["rocm-smi", "--showproductname"]) is not None and _probe_cmd(["nvidia-smi", "-L"]) is None


def has_mps_runtime() -> bool:
    return _compiler_flag("has_mps")


def has_cuda_runtime() -> bool:
    raw_cuda = bool(getattr(jt, "has_cuda", False)) or _compiler_flag("has_cuda")
    return raw_cuda and not (has_acl_runtime() or has_musa_runtime() or has_rocm_runtime())


def _probe_device_name(device: str) -> tuple[str | None, bool]:
    if device == "cpu":
        return platform.processor() or platform.machine(), True
    if device == "cuda":
        smi = _probe_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        return smi, has_cuda_runtime()
    if device == "musa":
        gmi = _probe_cmd(["mthreads-gmi", "-L"])
        return gmi, has_musa_runtime()
    if device == "acl":
        npu = _probe_cmd(["npu-smi", "info", "-l"])
        return npu, has_acl_runtime()
    if device == "rocm":
        roc = _probe_cmd(["rocm-smi", "--showproductname"])
        return roc, has_rocm_runtime()
    if device == "mps":
        return "Apple MPS", has_mps_runtime()
    return None, False


def resolve_runtime(device: str | None = None, backend: str | None = None) -> RuntimeInfo:
    global _CURRENT_RUNTIME
    req_dev = (device or os.environ.get("NEDO_DEVICE") or "auto").strip().lower()
    req_back = (backend or os.environ.get("NEDO_BACKEND") or "auto").strip().lower()
    if req_dev not in SUPPORTED_DEVICES:
        raise ValueError(f"Unknown device: {device!r} (expected one of {SUPPORTED_DEVICES})")
    if req_back not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unknown backend: {backend!r} (expected one of {SUPPORTED_BACKENDS})")

    for fl in ("use_cuda", "use_musa", "use_acl", "use_rocm", "use_mps"):
        _set_flag(fl, 0)

    if req_dev == "cpu":
        resolved_dev = "cpu"
    elif req_dev in ("cuda", "gpu"):
        if not has_cuda_runtime():
            raise RuntimeError("NVIDIA CUDA requested, but no verified CUDA runtime is available.")
        _set_flag("use_cuda", 1)
        resolved_dev = "cuda"
    elif req_dev in ("musa", "mthreads"):
        if not has_musa_runtime():
            raise RuntimeError("Moore Threads MUSA requested, but no verified MUSA runtime is available.")
        _set_flag("use_musa", 1)
        _set_flag("use_cuda", 1)
        resolved_dev = "musa"
    elif req_dev in ("ascend", "acl", "npu"):
        if not has_acl_runtime():
            raise RuntimeError("Huawei Ascend ACL requested, but Jittor was not compiled with ACL enabled.")
        _set_flag("use_acl", 1)
        _set_flag("use_cuda", 1)
        resolved_dev = "acl"
    elif req_dev in ("rocm", "hip"):
        if not has_rocm_runtime():
            raise RuntimeError("AMD ROCm requested, but no verified ROCm runtime is available.")
        _set_flag("use_rocm", 1)
        _set_flag("use_cuda", 1)
        resolved_dev = "rocm"
    elif req_dev == "mps":
        if not has_mps_runtime():
            raise RuntimeError("Apple MPS requested, but Jittor has no MPS runtime available.")
        _set_flag("use_mps", 1)
        resolved_dev = "mps"
    else:
        if has_musa_runtime():
            _set_flag("use_musa", 1)
            _set_flag("use_cuda", 1)
            resolved_dev = "musa"
        elif has_acl_runtime():
            _set_flag("use_acl", 1)
            _set_flag("use_cuda", 1)
            resolved_dev = "acl"
        elif has_rocm_runtime():
            _set_flag("use_rocm", 1)
            _set_flag("use_cuda", 1)
            resolved_dev = "rocm"
        elif has_cuda_runtime():
            _set_flag("use_cuda", 1)
            resolved_dev = "cuda"
        elif has_mps_runtime():
            _set_flag("use_mps", 1)
            resolved_dev = "mps"
        else:
            resolved_dev = "cpu"

    if req_back == "jittor":
        resolved_back = "jittor"
    elif req_back == "optimized":
        resolved_back = "optimized"
    elif req_back == "native":
        if resolved_dev not in ("musa", "cuda", "rocm"):
            raise RuntimeError(f"Native SIMT backend requires a GPU runtime, got device={resolved_dev!r}.")
        from .backends.musa import musa_kernels_available
        if not musa_kernels_available():
            raise RuntimeError("Native SIMT jt.code compilation failed on this runtime.")
        resolved_back = "native"
    else:
        if resolved_dev in ("musa", "cuda"):
            from .backends.musa import musa_kernels_available
            resolved_back = "native" if musa_kernels_available() else "optimized"
        else:
            resolved_back = "optimized"
    dev_name, verified = _probe_device_name(resolved_dev)
    _CURRENT_RUNTIME = RuntimeInfo(
        requested_device=req_dev,
        requested_backend=req_back,
        device=resolved_dev,
        backend=resolved_back,
        device_name=dev_name,
        vendor_verified=verified,
        jittor_version=getattr(jt, "__version__", "unknown"),
    )
    return _CURRENT_RUNTIME


def resolve_device(device: str | None = None, backend: str | None = None) -> str:
    return resolve_runtime(device, backend).device


def current_runtime() -> RuntimeInfo:
    return _CURRENT_RUNTIME


def is_acl() -> bool:
    return bool(int(getattr(jt.flags, "use_cuda", 0))) and has_acl_runtime()


def is_musa() -> bool:
    return _CURRENT_RUNTIME.device == "musa" or (bool(int(getattr(jt.flags, "use_cuda", 0))) and has_musa_runtime())


def use_optimized() -> bool:
    return _CURRENT_RUNTIME.backend in ("optimized", "native")


def use_native() -> bool:
    return _CURRENT_RUNTIME.backend == "native"


def record_host_op(name: str):
    _HOST_OP_COUNTS[name] = _HOST_OP_COUNTS.get(name, 0) + 1


def get_host_op_counts() -> dict[str, int]:
    return dict(_HOST_OP_COUNTS)


def reset_host_op_counts():
    _HOST_OP_COUNTS.clear()


def finalize_process(exit_code: int = 0):
    code = int(exit_code)
    sys.stdout.flush()
    sys.stderr.flush()
    if is_musa():
        os._exit(code)
    if code != 0:
        raise SystemExit(code)
