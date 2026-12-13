from dataclasses import dataclass, field
import hashlib
import io
import os
from pathlib import Path
import pickle
import zipfile

import jittor as jt
import numpy as np
import yaml


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 96
    depth: int = 1
    initial_scale: float = 1e-4


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    tri_ke: float = 10.0  # N/m (includes thickness)
    tri_ka: float = 20.0
    edge_ke: float = 1e-3  # 0.5 * edge_ke * rest_length * angle^2
    friction: float = 0.6
    cloth_friction: float | None = None


@dataclass(frozen=True)
class TetMaterial:
    density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    friction: float = 0.6
    cloth_friction: float | None = None
    lame_shift: bool = True

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1 / 300
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    cuda_graph: bool = False  # Ignored in pure-Jittor mode; kept for YAML compatibility.
    reuse_contacts: bool = False
    dat: bool = False
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    rest_exclusion_radius: float = 0.0
    filter_rings: int = 2
    edge_eps: float = 1e-5
    vt_buffer_size: int | None = None
    ee_buffer_size: int | None = None
    grid_row_reserve: tuple[int, int] | None = None
    graph_pair_reserve: tuple[int, int] | None = None

    def __post_init__(self):
        if self.initialization not in ("inertial", "adaptive", "gravity"):
            raise ValueError(f"Unknown initialization mode: {self.initialization!r}")
        if self.grid_row_reserve is not None:
            object.__setattr__(self, "grid_row_reserve", tuple(self.grid_row_reserve))
        if self.graph_pair_reserve is not None:
            object.__setattr__(self, "graph_pair_reserve", tuple(self.graph_pair_reserve))


@dataclass(frozen=True)
class Config:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    sections = {"network": NetworkConfig, "material": Material,
                "physics": PhysicsConfig, "solver": SolverConfig}
    return Config(**{name: cls(**(raw.get(name) or {})) for name, cls in sections.items()})


SUPPORTED_DEVICES = ("auto", "cuda", "gpu", "musa", "mthreads", "acl", "npu", "ascend", "rocm", "hip", "mps", "cpu")


def _set_flag(name: str, value: int):
    if hasattr(jt.flags, name):
        setattr(jt.flags, name, int(value))


def _has_backend(attr_has: str, flag_name: str) -> bool:
    if hasattr(jt, attr_has) and bool(getattr(jt, attr_has)):
        return True
    if flag_name == "use_acl" and hasattr(jt.flags, "use_acl"):
        return bool(os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_OPP_PATH") or Path("/usr/local/Ascend").exists())
    if flag_name == "use_musa" and hasattr(jt.flags, "use_musa"):
        return bool(os.environ.get("MUSA_HOME") or Path("/usr/local/musa").exists())
    return False


def resolve_device(device: str | None = None) -> str:
    """Configure Jittor execution backend ('auto', 'cuda', 'musa', 'acl', 'rocm', 'mps', 'cpu')."""
    choice = (device or os.environ.get("NEDO_DEVICE") or "auto").strip().lower()
    for fl in ("use_cuda", "use_musa", "use_acl", "use_rocm", "use_mps"):
        _set_flag(fl, 0)

    if choice == "cpu":
        return "cpu"
    if choice in ("cuda", "gpu"):
        if not getattr(jt, "has_cuda", False):
            raise RuntimeError("CUDA/GPU requested, but Jittor has no CUDA backend available.")
        _set_flag("use_cuda", 1)
        return "cuda"
    if choice in ("musa", "mthreads"):
        if hasattr(jt.flags, "use_musa"):
            _set_flag("use_musa", 1)
            return "musa"
        if getattr(jt, "has_cuda", False) or Path("/usr/local/musa").exists():
            # CUDA-on-MUSA builds (e.g. IGLICT/Jittor_MUSA) often reuse jt.flags.use_cuda=1.
            _set_flag("use_cuda", 1)
            return "musa"
        raise RuntimeError(
            "Moore Threads MUSA ('musa') requested, but neither 'jt.flags.use_musa' nor a MUSA runtime "
            "(/usr/local/musa) was detected. Install IGLICT/Jittor_MUSA inside a MUSA container."
        )
    if choice in ("acl", "npu", "ascend"):
        if not hasattr(jt.flags, "use_acl"):
            raise RuntimeError(
                "Ascend NPU ('acl') requested, but this Jittor build has no 'use_acl' flag. "
                "Install Jittor from source on an Ascend CANN 8.0+ host after sourcing ascend-toolkit/set_env.sh."
            )
        _set_flag("use_acl", 1)
        return "acl"
    if choice in ("rocm", "hip"):
        if hasattr(jt.flags, "use_rocm"):
            _set_flag("use_rocm", 1)
            return "rocm"
        if getattr(jt, "has_cuda", False):
            # Many Jittor-ROCm/HIP builds expose HIP devices through use_cuda=1.
            _set_flag("use_cuda", 1)
            return "rocm"
        raise RuntimeError("ROCm/HIP requested, but this Jittor build has no ROCm/HIP backend available.")
    if choice == "mps":
        if not hasattr(jt.flags, "use_mps"):
            raise RuntimeError("Apple MPS requested, but this Jittor build has no 'use_mps' flag.")
        _set_flag("use_mps", 1)
        return "mps"
    if choice == "auto":
        if _has_backend("has_musa", "use_musa"):
            _set_flag("use_musa", 1)
            return "musa"
        if getattr(jt, "has_cuda", False):
            _set_flag("use_cuda", 1)
            return "musa" if Path("/usr/local/musa").exists() else "cuda"
        if _has_backend("has_acl", "use_acl"):
            _set_flag("use_acl", 1)
            return "acl"
        if _has_backend("has_rocm", "use_rocm"):
            _set_flag("use_rocm", 1)
            return "rocm"
        if _has_backend("has_mps", "use_mps"):
            _set_flag("use_mps", 1)
            return "mps"
        return "cpu"
    raise ValueError(f"Unknown device: {device!r} (expected one of {SUPPORTED_DEVICES})")


def _to_cpu_value(value):
    if isinstance(value, jt.Var):
        return np.array(value.numpy(), copy=True)
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    return value


def inference_weights(checkpoint):
    network = {key: _to_cpu_value(value) for key, value in checkpoint["network"].items()}
    return {"network": network, "config": {"network": checkpoint["config"]["network"]}}


def _to_serializable(value):
    if isinstance(value, jt.Var):
        return np.array(value.numpy(), copy=True)
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_serializable(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_serializable(v) for v in value)
    return value


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(_to_serializable(payload), handle, protocol=4)
    os.replace(tmp, path)


_TORCH_STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "IntStorage": np.int32,
    "LongStorage": np.int64,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


def _rebuild_torch_tensor_v2(storage, storage_offset, size, stride,
                             requires_grad=False, backward_hooks=None, metadata=None):
    size = tuple(int(s) for s in size)
    stride = tuple(int(s) for s in stride)
    if len(size) == 0:
        return np.array(storage[storage_offset], copy=True)
    if 0 in size:
        return np.empty(size, dtype=storage.dtype)
    itemsize = storage.dtype.itemsize
    byte_strides = tuple(s * itemsize for s in stride)
    view = np.lib.stride_tricks.as_strided(
        storage[storage_offset:], shape=size, strides=byte_strides,
    )
    return np.array(view, copy=True)


def _load_torch_zip(path: Path):
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        pkl_name = next((n for n in names if n.endswith("data.pkl")), None)
        if pkl_name is None:
            raise ValueError(f"Not a PyTorch zip archive: {path}")
        prefix = pkl_name[:-len("data.pkl")]
        byteorder_name = prefix + "byteorder"
        byteorder = zf.read(byteorder_name).decode("ascii").strip() if byteorder_name in names else "little"
        storages = {}

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch" and name in _TORCH_STORAGE_DTYPES:
                    return _TORCH_STORAGE_DTYPES[name]
                if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return _rebuild_torch_tensor_v2
                return super().find_class(module, name)

            def persistent_load(self, saved_id):
                typename, storage_type, key, _location, numel = saved_id
                if typename != "storage":
                    raise pickle.UnpicklingError(f"Unsupported persistent id: {saved_id!r}")
                cache_key = (key, storage_type)
                if cache_key not in storages:
                    raw = zf.read(f"{prefix}data/{key}")
                    dt = np.dtype(storage_type)
                    if byteorder == "big":
                        dt = dt.newbyteorder(">")
                    arr = np.frombuffer(raw, dtype=dt, count=int(numel)).copy()
                    if byteorder == "big":
                        arr = arr.astype(storage_type, copy=False)
                    storages[cache_key] = arr
                return storages[cache_key]

        return _Unpickler(io.BytesIO(zf.read(pkl_name))).load()


def load_checkpoint(path):
    path = Path(path)
    if zipfile.is_zipfile(path):
        return _load_torch_zip(path)
    raw = path.read_bytes()
    if raw.endswith(b"HCAJSLHD") and len(raw) > 28:
        checksum = raw[-28:-8]
        body = raw[:-28]
        if hashlib.sha1(body).digest() != checksum:
            raise ValueError(f"Pickle checksum mismatch: {path}")
        return pickle.loads(body)
    return pickle.loads(raw)
