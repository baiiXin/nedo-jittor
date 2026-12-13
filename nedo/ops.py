import jittor as jt
import numpy as np

from .backend import is_acl, is_musa, record_host_op, use_native, use_optimized
from .backends.ascend import acl_expand_slots, acl_scatter_min_1d, acl_searchsorted

_CROSS_1_CACHE: jt.Var | None = None
_CROSS_2_CACHE: jt.Var | None = None


def as_var(value, dtype=jt.float32) -> jt.Var:
    if isinstance(value, jt.Var):
        return value.cast(dtype) if value.dtype != dtype else value
    arr = np.asarray(value)
    if arr.size == 0:
        return jt.empty(tuple(int(d) for d in arr.shape), dtype=dtype)
    return jt.array(arr, dtype=dtype)


def scalar_var(value: float) -> jt.Var:
    # 1D shape-(1,) tensor avoids Jittor 0D ArrayOp constant-folding recompilations.
    return jt.array(np.array([value], dtype=np.float32))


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
    if is_acl():
        global _CROSS_1_CACHE, _CROSS_2_CACHE
        if _CROSS_1_CACHE is None:
            _CROSS_1_CACHE = as_var(np.array([1, 2, 0], dtype=np.int32), jt.int32)
            _CROSS_2_CACHE = as_var(np.array([2, 0, 1], dtype=np.int32), jt.int32)
        da, db = a.ndim - 1, b.ndim - 1
        a1 = jt.gather(a, da, _CROSS_1_CACHE.broadcast(a.shape))
        a2 = jt.gather(a, da, _CROSS_2_CACHE.broadcast(a.shape))
        b1 = jt.gather(b, db, _CROSS_1_CACHE.broadcast(b.shape))
        b2 = jt.gather(b, db, _CROSS_2_CACHE.broadcast(b.shape))
        return a1 * b2 - a2 * b1
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return jt.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), dim=-1)


def vec_normalize(a: jt.Var) -> jt.Var:
    n = jt.sqrt((a * a).sum(dim=-1, keepdims=True))
    return jt.where(n > 0.0, a / jt.maximum(n, 1e-30), jt.zeros_like(a))


def scatter_add_vec3(idx: jt.Var, val: jt.Var, n_verts: int) -> jt.Var:
    m = int(idx.numel())
    if m == 0 or n_verts == 0:
        return jt.zeros((n_verts, 3), dtype=jt.float32)
    if is_acl():
        idx3 = idx.int32().unsqueeze(1).broadcast((m, 3))
        return jt.scatter(jt.zeros((int(n_verts), 3), dtype=jt.float32), 0, idx3, val.float32(), reduce="add")
    return val.float32().reindex_reduce("add", [int(n_verts), 3], ["@e0(i0)", "i1"], extras=[idx.int32()])


def scatter_add_1d(idx: jt.Var, val: jt.Var, n_bins: int) -> jt.Var:
    if int(idx.numel()) == 0 or n_bins == 0:
        return jt.zeros((n_bins,), dtype=jt.float32)
    if is_acl():
        return jt.scatter(jt.zeros((int(n_bins),), dtype=jt.float32), 0, idx.int32(), val.float32(), reduce="add")
    return val.float32().reindex_reduce("add", [int(n_bins)], ["@e0(i0)"], extras=[idx.int32()])


def scatter_count_1d(idx: jt.Var, n_bins: int) -> jt.Var:
    n = int(idx.numel())
    if n == 0 or n_bins == 0:
        return jt.zeros((int(n_bins),), dtype=jt.int32)
    ones = jt.ones((n,), dtype=jt.int32)
    if is_acl():
        return jt.scatter(jt.zeros((int(n_bins),), dtype=jt.int32), 0, idx.int32(), ones, reduce="add")
    return ones.reindex_reduce("add", [int(n_bins)], ["@e0(i0)"], extras=[idx.int32()])


def scatter_min_1d(idx: jt.Var, val: jt.Var, n_bins: int, init_val: float = 1.0) -> jt.Var:
    if int(idx.numel()) == 0 or n_bins == 0:
        return jt.full((int(n_bins),), float(init_val), dtype=jt.float32)
    if is_acl() and use_native():
        acl_out = acl_scatter_min_1d(idx, val, int(n_bins), float(init_val))
        if acl_out is not None:
            return acl_out
    if use_native():
        init_v = scalar_var(float(init_val))
        vf = val.float32()
        trunc = jt.where(vf < init_v)[0]
        k = int(trunc.numel())
        if k == 0:
            return jt.zeros((int(n_bins),), dtype=jt.float32) + init_v
        if k <= 2048:
            sub_idx = idx[trunc].int32()
            sub_val = vf[trunc]
            same = sub_idx.unsqueeze(1) == sub_idx.unsqueeze(0)
            min_entry = jt.where(same, sub_val.unsqueeze(0).broadcast((k, k)), init_v.unsqueeze(0)).min(dim=1)
            grid_f = jt.arange(k, dtype=jt.float32)
            first_pos = jt.where(same, grid_f.unsqueeze(0).broadcast((k, k)), 1.0e9).min(dim=1).int32()
            uniq = jt.where(first_pos == jt.arange(k, dtype=jt.int32))[0]
            u_idx = sub_idx[uniq]
            u_val = min_entry[uniq]
            hit = scatter_add_1d(u_idx, jt.ones((int(uniq.numel()),), dtype=jt.float32), int(n_bins)) > 0.5
            return jt.where(hit, scatter_add_1d(u_idx, u_val, int(n_bins)), init_v)
    if is_acl():
        record_host_op("scatter_min_1d")
        out_np = np.full((int(n_bins),), float(init_val), dtype=np.float32)
        np.minimum.at(out_np, to_numpy(idx).astype(np.int64, copy=False), to_numpy(val).astype(np.float32, copy=False))
        return as_var(out_np, jt.float32)
    reduced = val.float32().reindex_reduce("minimum", [int(n_bins)], ["@e0(i0)"], extras=[idx.int32()])
    return jt.minimum(float(init_val), reduced)


def segment_reduce_1d(
    values: jt.Var, op: str, seg_ids: jt.Var, num_segments: int, lengths: jt.Var | None = None,
) -> jt.Var:
    n = int(values.shape[0])
    num_segments = int(num_segments)
    if n == 0 or num_segments == 0:
        if op == "add":
            return jt.zeros((num_segments,), dtype=values.dtype)
        return values.reindex_reduce(op, [num_segments], ["@e0(i0)"], extras=[seg_ids])
    if is_acl():
        if op == "add":
            return jt.scatter(
                jt.zeros((num_segments,), dtype=values.dtype), 0, seg_ids.int32(), values, reduce="add",
            )
        if lengths is not None and op in ("maximum", "minimum"):
            sizes = [int(s) for s in to_numpy(lengths)]
            parts = []
            off = 0
            for s in sizes:
                seg = values[off:off + s].reshape(1, -1)
                parts.append((seg.max() if op == "maximum" else seg.min()).reshape(1))
                off += s
            return jt.concat(parts, dim=0)
        record_host_op(f"segment_reduce_{op}")
        val_np = to_numpy(values)
        seg_np = to_numpy(seg_ids).astype(np.int64, copy=False)
        init = -np.inf if op == "maximum" else np.inf
        out_np = np.full((num_segments,), init, dtype=val_np.dtype)
        (np.maximum.at if op == "maximum" else np.minimum.at)(out_np, seg_np, val_np)
        return as_var(out_np, values.dtype)
    if use_optimized() and jt.flags.use_cuda and num_segments <= 64 and n >= num_segments * 128:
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


def safe_max(x: jt.Var) -> jt.Var:
    if is_acl() and x.ndim == 1:
        return x.reshape(1, -1).max()
    return x.max()


def safe_min(x: jt.Var) -> jt.Var:
    if is_acl() and x.ndim == 1:
        return x.reshape(1, -1).min()
    return x.min()


def safe_all(x: jt.Var) -> jt.Var:
    if is_acl():
        return (x.int32() == 0).sum() == 0
    return x.all()


def safe_any(x: jt.Var) -> jt.Var:
    if is_acl():
        return x.int32().sum() > 0
    return x.any()


def bool_and(*xs: jt.Var) -> jt.Var:
    if is_acl():
        acc = xs[0].int8()
        for x in xs[1:]:
            acc = acc * x.int8()
        return acc != 0
    acc = xs[0].bool()
    for x in xs[1:]:
        acc = acc & x.bool()
    return acc


def bool_or(*xs: jt.Var) -> jt.Var:
    if is_acl():
        acc = xs[0].int8()
        for x in xs[1:]:
            acc = acc + x.int8()
        return acc != 0
    acc = xs[0].bool()
    for x in xs[1:]:
        acc = acc | x.bool()
    return acc


def bool_not(x: jt.Var) -> jt.Var:
    if is_acl():
        return x.int8() == 0
    return x.bool().logical_not()


def safe_isfinite(x: jt.Var) -> jt.Var:
    return bool_and(x == x, jt.abs(x) < 1.0e38)


def safe_searchsorted(sorted_seq: jt.Var, values: jt.Var, *, right: bool = False) -> jt.Var:
    if is_musa() and use_optimized():
        return jt.searchsorted(sorted_seq, values, right=right)
    if is_acl() and use_native():
        acl_out = acl_searchsorted(sorted_seq, values, right=right)
        if acl_out is not None:
            return acl_out
    jt.sync([sorted_seq, values])
    if is_acl():
        record_host_op("searchsorted")
        out_np = np.searchsorted(to_numpy(sorted_seq), to_numpy(values), side="right" if right else "left")
        return as_var(out_np.astype(np.int32, copy=False), jt.int32)
    out = jt.searchsorted(sorted_seq, values, right=right)
    out.sync()
    return out


def expand_slots(counts: jt.Var, cum: jt.Var | None, total: int) -> tuple[jt.Var, jt.Var]:
    if is_acl() and use_native():
        acl_pair = acl_expand_slots(counts, cum, total)
        if acl_pair is not None:
            return acl_pair
    if is_acl():
        record_host_op("expand_slots")
        c_np = to_numpy(counts).astype(np.int64, copy=False)
        slot_np = np.repeat(np.arange(len(c_np), dtype=np.int32), c_np)
        starts_np = np.empty(len(c_np), dtype=np.int32)
        if len(c_np) > 0:
            starts_np[0] = 0
            if len(c_np) > 1:
                np.cumsum(c_np[:-1], out=starts_np[1:])
        local_np = np.arange(total, dtype=np.int32) - starts_np[slot_np]
        return as_var(slot_np, jt.int32), as_var(local_np, jt.int32)
    if cum is None:
        cum = jt.cumsum(counts, dim=0)
    cum0 = jt.concat((jt.zeros((1,), dtype=jt.int32), cum), dim=0)
    k = jt.arange(0, total, dtype=jt.int32)
    slot = safe_searchsorted(cum, k, right=True)
    return slot, k - cum0[slot]


class StaticGatherScatter:
    """Fixed-topology scatter-add via padded gather and sum."""

    def __init__(self, dst_ids_np: np.ndarray, n_verts: int, max_deg_cap: int = 96):
        dst = np.asarray(dst_ids_np, dtype=np.int64).ravel()
        self.n_verts = int(n_verts)
        self.n_slots = int(dst.size)
        self.enabled = False
        self._gather_idx: jt.Var | None = None
        self._dst_fallback: jt.Var | None = None
        if self.n_verts == 0 or self.n_slots == 0:
            return
        if not (use_optimized() or is_acl()):
            self._dst_fallback = as_var(dst.astype(np.int32), jt.int32)
            return
        counts = np.bincount(dst, minlength=self.n_verts)
        max_deg = int(counts.max()) if counts.size else 0
        if max_deg == 0 or max_deg > max_deg_cap:
            self._dst_fallback = as_var(dst.astype(np.int32), jt.int32)
            return
        order = np.argsort(dst, kind="stable")
        dst_sorted = dst[order]
        starts = np.zeros(self.n_verts, dtype=np.int64)
        if self.n_verts > 1:
            np.cumsum(counts[:-1], out=starts[1:])
        pos_in_row = np.arange(self.n_slots, dtype=np.int64) - starts[dst_sorted]
        table = np.full((self.n_verts, max_deg), self.n_slots, dtype=np.int32)
        table[dst_sorted, pos_in_row] = order.astype(np.int32)
        self._gather_idx = as_var(table, jt.int32)
        self._zero_vec3 = jt.zeros((1, 3), dtype=jt.float32)
        self.enabled = True

    def scatter_add_vec3(self, values: jt.Var) -> jt.Var:
        if self.n_verts == 0 or self.n_slots == 0:
            return jt.zeros((self.n_verts, 3), dtype=jt.float32)
        flat = values.float32().reshape(self.n_slots, 3)
        if not self.enabled:
            return scatter_add_vec3(self._dst_fallback, flat, self.n_verts)
        padded = jt.concat((flat, self._zero_vec3), dim=0)
        return padded[self._gather_idx].sum(dim=1)
