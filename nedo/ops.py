"""Backend-agnostic pure-Jittor vector and scatter primitives (CPU & GPU)."""

import jittor as jt
import numpy as np


def as_var(value, dtype=jt.float32) -> jt.Var:
    if isinstance(value, jt.Var):
        return value.cast(dtype) if value.dtype != dtype else value
    arr = np.asarray(value)
    if arr.size == 0:
        return jt.empty(tuple(int(d) for d in arr.shape), dtype=dtype)
    return jt.array(arr, dtype=dtype)


def to_numpy(value) -> np.ndarray:
    if isinstance(value, jt.Var):
        if int(value.numel()) == 0:
            np_dtype = np.dtype(str(value.dtype).replace("bool", "bool_"))
            return np.empty(tuple(int(d) for d in value.shape), dtype=np_dtype)
        return np.array(value.numpy(), copy=True)
    return np.asarray(value)


def vec_dot(a: jt.Var, b: jt.Var, keepdims: bool = False) -> jt.Var:
    return (a * b).sum(dim=-1, keepdims=keepdims)


def vec_norm_sq(a: jt.Var, keepdims: bool = False) -> jt.Var:
    return (a * a).sum(dim=-1, keepdims=keepdims)


def vec_norm(a: jt.Var, keepdims: bool = False) -> jt.Var:
    return jt.sqrt(vec_norm_sq(a, keepdims=keepdims))


def vec_cross(a: jt.Var, b: jt.Var) -> jt.Var:
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return jt.stack(
        (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx),
        dim=-1,
    )


def vec_normalize(a: jt.Var) -> jt.Var:
    n = jt.sqrt((a * a).sum(dim=-1, keepdims=True))
    return jt.where(n > 0.0, a / jt.maximum(n, 1e-30), jt.zeros_like(a))


def scatter_add_vec3(idx: jt.Var, val: jt.Var, n_verts: int) -> jt.Var:
    """Scatter-add (M, 3) values into (n_verts, 3) output via Jittor reindex_reduce."""
    if int(idx.numel()) == 0 or n_verts == 0:
        return jt.zeros((n_verts, 3), dtype=jt.float32)
    return val.float32().reindex_reduce(
        "add",
        [int(n_verts), 3],
        ["@e0(i0)", "i1"],
        extras=[idx.int32()],
    )


def scatter_add_1d(idx: jt.Var, val: jt.Var, n_bins: int) -> jt.Var:
    """Scatter-add (M,) values into (n_bins,) output via Jittor reindex_reduce."""
    if int(idx.numel()) == 0 or n_bins == 0:
        return jt.zeros((n_bins,), dtype=jt.float32)
    return val.float32().reindex_reduce(
        "add",
        [int(n_bins)],
        ["@e0(i0)"],
        extras=[idx.int32()],
    )


def bool_and(*xs: jt.Var) -> jt.Var:
    acc = xs[0].int8()
    for x in xs[1:]:
        acc = acc * x.int8()
    return acc != 0


def bool_or(*xs: jt.Var) -> jt.Var:
    acc = xs[0].int8()
    for x in xs[1:]:
        acc = acc + x.int8()
    return acc != 0


def bool_not(x: jt.Var) -> jt.Var:
    return x.int8() == 0


def _on_acl() -> bool:
    """True when Jittor is executing on the Huawei Ascend ACL backend."""
    try:
        import jittor.compiler as _compiler
        return bool(int(getattr(jt.flags, "use_cuda", 0))) and bool(int(getattr(_compiler, "has_acl", 0)))
    except Exception:
        return False


def _on_musa() -> bool:
    """True when Jittor is executing on the Moore Threads MUSA backend."""
    try:
        from pathlib import Path
        return bool(int(getattr(jt.flags, "use_musa", 0))) or (
            bool(int(getattr(jt.flags, "use_cuda", 0))) and Path("/usr/local/musa").exists()
        )
    except Exception:
        return False


def safe_searchsorted(sorted_seq: jt.Var, values: jt.Var, *, right: bool = False) -> jt.Var:
    """Backend-agnostic searchsorted with fusion barrier (avoids Jittor 1.3.11 compiler segfault)."""
    if _on_musa():
        # Jittor_MUSA (1.3.10) executes searchsorted cleanly without blocking host syncs.
        return jt.searchsorted(sorted_seq, values, right=right)
    jt.sync([sorted_seq, values])
    if _on_acl():
        seq_np = to_numpy(sorted_seq)
        val_np = to_numpy(values)
        out_np = np.searchsorted(seq_np, val_np, side="right" if right else "left")
        return as_var(out_np.astype(np.int32, copy=False), jt.int32)
    out = jt.searchsorted(sorted_seq, values, right=right)
    out.sync()
    return out


def safe_isfinite(x: jt.Var) -> jt.Var:
    """Backend-agnostic finite check (detects NaN and +/-Inf on CPU & GPU without jt.code)."""
    return bool_and(x == x, jt.abs(x) < 1.0e38)


def scatter_min_1d(idx: jt.Var, val: jt.Var, n_bins: int, init_val: float = 1.0) -> jt.Var:
    """Scatter-min (M,) values into (n_bins,) output initialized to init_val."""
    if int(idx.numel()) == 0 or n_bins == 0:
        return jt.full((int(n_bins),), float(init_val), dtype=jt.float32)
    reduced = val.float32().reindex_reduce(
        "minimum",
        [int(n_bins)],
        ["@e0(i0)"],
        extras=[idx.int32()],
    )
    return jt.minimum(float(init_val), reduced)


def segment_reduce_1d(values: jt.Var, op: str, seg_ids: jt.Var, num_segments: int) -> jt.Var:
    """Contention-free 1D segment reduction (add/maximum/minimum) via 2-stage sub-binning on GPU."""
    n = int(values.shape[0])
    num_segments = int(num_segments)
    if n == 0 or num_segments == 0:
        if op == "add":
            return jt.zeros((num_segments,), dtype=values.dtype)
        return values.reindex_reduce(op, [num_segments], ["@e0(i0)"], extras=[seg_ids])
    # When reducing many elements into few bins on GPU (e.g. batch_size=8), sub-binning eliminates
    # severe global atomic contention (e.g. 23ms -> <0.1ms on MTT S4000).
    if jt.flags.use_cuda and num_segments <= 64 and n >= num_segments * 128:
        sub = 64
        bins = seg_ids.int32() * sub + (jt.arange(n, dtype=jt.int32) & (sub - 1))
        partial = values.reindex_reduce(op, [num_segments * sub], ["@e0(i0)"], extras=[bins]).reshape(num_segments, sub)
        if op == "add":
            return partial.sum(dim=1)
        if op == "maximum":
            return partial.max(dim=1)
        if op == "minimum":
            return partial.min(dim=1)
    return values.reindex_reduce(op, [num_segments], ["@e0(i0)"], extras=[seg_ids])
