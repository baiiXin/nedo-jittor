"""Fused 4-stage Triton inference pipeline for LearnedOptimizer(width=96, depth=1).

Pipeline per solver iteration (batch size 1):
1. fused_reduce: mask pinned gradients and compute partial peak/square statistics for free-vertex RMS.
2. fused_encode: build normalized 9-channel node features, run input_encoder (9->96->96) + norm1.
3. fused_update: gather neighbor mean, run graph block (projection + norm2 + 96->384->96 GELU MLP)
                 + output_norm, accumulate fixed-point mean pool, and compute direction head.
4. fused_finish: run scale_head on pooled features, update log_scale, and scale direction -> update.
"""
import jittor as jt
import numpy as np
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from ..cuda_ops import (
    empty_gpu,
    empty_like_gpu,
    from_numpy_gpu,
    init_cuda,
    to_numpy_gpu,
    to_triton,
    zeros_gpu,
)
from ..state import History

WIDTH = 96
TINY = tl.constexpr(1.1754943508222875e-38)
INV_SQRT2 = tl.constexpr(0.7071067811865476)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
MIN_LOG_SCALE = tl.constexpr(-20.0)


@triton.jit
def _weights(W, k0, n0, OUT: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    k = k0 + tl.arange(0, K)
    n = n0 + tl.arange(0, N)
    return tl.load(W + k[:, None] * OUT + n[None, :])


@triton.jit
def _linear(xa, xb, W, B, n0, OUT: tl.constexpr, N: tl.constexpr):
    acc = tl.dot(xa, _weights(W, 0, n0, OUT, 64, N), out_dtype=tl.float32)
    acc = tl.dot(xb, _weights(W, 64, n0, OUT, 32, N), acc, out_dtype=tl.float32)
    return acc + tl.load(B + n0 + tl.arange(0, N))[None, :]


@triton.jit
def _normalize(a, b, EPS: tl.constexpr):
    mean = (tl.sum(a, 1) + tl.sum(b, 1)) * (1.0 / 96.0)
    a = a - mean[:, None]
    b = b - mean[:, None]
    variance = (tl.sum(a * a, 1) + tl.sum(b * b, 1)) * (1.0 / 96.0)
    scale = 1.0 / tl.sqrt(variance + EPS)
    return a * scale[:, None], b * scale[:, None]


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * INV_SQRT2))


@triton.jit
def fused_reduce(G, PIN, RAW, STAT, POOL, N, PARTS: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < N
    mask = valid[:, None] & (col < 3)[None, :]
    at = rows[:, None] * 3 + col[None, :]
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    raw = tl.where(free[:, None], tl.load(G + at, mask, 0.0), 0.0)
    tl.store(RAW + at, raw, mask)
    peak = tl.max(tl.max(tl.abs(raw), 1), 0)
    scaled = raw / tl.where(peak > 0, peak, 1.0)
    tl.store(STAT + pid, peak)
    tl.store(STAT + PARTS + pid, tl.sum(tl.sum(scaled * scaled, 1), 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free.to(tl.float32), 0))
    if pid == 0:
        tl.store(POOL + tl.arange(0, 128), tl.zeros((128,), tl.int64))


@triton.jit
def fused_encode(RAW, LG, LU, LS, PIN, STAT, W1, B1, W2, B2, GAMMA, BETA, H0, V, N, NPARTS,
                 PARTS: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    part = tl.arange(0, PARTS)
    peaks = tl.load(STAT + part, part < NPARTS, 0.0)
    squares = tl.load(STAT + PARTS + part, part < NPARTS, 0.0)
    free = tl.load(STAT + 2 * PARTS + part, part < NPARTS, 0.0)
    peak = tl.max(peaks, 0)
    ratio = peaks / tl.where(peak > 0, peak, 1.0)
    mean_square = tl.sum(squares * ratio * ratio, 0) / tl.maximum(3.0 * tl.sum(free, 0), 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_square, TINY)), TINY)

    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.arange(0, 16)
    valid = (rows < N)[:, None]
    at = rows[:, None] * 3 + col[None, :]
    is_update = (col >= 6) & (col < 9)
    x = tl.load(RAW + at, valid & (col < 3)[None, :], 0.0)
    x += tl.load(LG + at - 3, valid & ((col >= 3) & (col < 6))[None, :], 0.0)
    x += tl.load(LU + at - 6, valid & is_update[None, :], 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    x = tl.where(pinned[:, None] & (col >= 3)[None, :], 0.0, x)
    step = tl.maximum(tl.exp(tl.load(LS + col - 6, is_update, 0.0)), TINY)
    x = x / tl.where(col < 6, rms, step)[None, :]
    dtype = W1.dtype.element_ty
    f = (10.0 * libdevice.tanh(x * 0.1)).to(dtype)

    w = _weights(W1, 0, 0, 96, 16, 64)
    xa = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    w = _weights(W1, 0, 64, 96, 16, 32)
    xb = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    ha = _linear(xa, xb, W2, B2, 0, 96, 64)
    hb = _linear(xa, xb, W2, B2, 64, 96, 32)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty))
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty))
    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + ca)[None, :] + tl.load(BETA + ca)[None, :]
    hb = hb * tl.load(GAMMA + cb)[None, :] + tl.load(BETA + cb)[None, :]
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty))
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty))


@triton.jit
def fused_update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H0, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, POOL, DIRECTION, N,
                 PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty

    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        ma += tl.load(V + source[:, None] * 96 + ca[None, :]).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :]).to(tl.float32)
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    ma *= inverse
    mb *= inverse
    ra = tl.load(H0 + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
    rb = tl.load(H0 + rows[:, None] * 96 + cb[None, :]).to(tl.float32)
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear(pa, pb, P, BP, 0, 96, 64)
    rb += _linear(pa, pb, P, BP, 64, 96, 32)
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    ha = tl.zeros((BM, 64), tl.float32)
    hb = tl.zeros((BM, 32), tl.float32)
    for chunk in range(6):
        t = _gelu(_linear(xa, xb, W3, B3, chunk * 64, 384, 64)).to(dtype)
        ha = tl.dot(t, _weights(W4, chunk * 64, 0, 96, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _weights(W4, chunk * 64, 64, 96, 64, 32), hb, out_dtype=tl.float32)
    ha += tl.load(B4 + ca)[None, :] + ra
    hb += tl.load(B4 + cb)[None, :] + rb

    ha, hb = _normalize(ha, hb, EPS)
    keep = (rows < N)[:, None]
    tl.atomic_add(POOL + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.atomic_add(POOL + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear(xa, xb, D1, BD1, 0, 96, 64)).to(dtype)
    ub = _silu(_linear(xa, xb, D1, BD1, 64, 96, 32)).to(dtype)
    direction = libdevice.tanh(_linear(ua, ub, D2, BD2, 0, 16, 16))
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=(dcol < 4)[None, :])


@triton.jit
def fused_finish(POOL, DIRECTION, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW, N, ROWS: tl.constexpr):
    k = tl.arange(0, 128)
    pooled = tl.load(POOL + k).to(tl.float32) * (1.0 / POOL_SCALE) / N
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    log_scale = tl.maximum(tl.load(LS + col, col < 3, 0.0) + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE)
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(LS_NEW + col, log_scale, col < 3)
    rows = pid * ROWS + tl.arange(0, ROWS)
    mask = (rows < N)[:, None] & (col < 3)[None, :]
    direction = tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], tl.exp(log_scale)[None, :] * direction, mask)


def _pack_weight(linear, *, columns=None, rows=None, scale=None, out_dtype=jt.float16):
    w = to_numpy_gpu(linear.weight).astype(np.float64).T
    if scale is not None:
        w = to_numpy_gpu(scale).astype(np.float64)[:, None] * w
    out = np.zeros((rows or w.shape[0], columns or w.shape[1]), dtype=np.float64)
    out[:w.shape[0], :w.shape[1]] = w
    return from_numpy_gpu(out, dtype=out_dtype)


def _pack_bias(linear, *, size=None, norm=None):
    b = to_numpy_gpu(linear.bias).astype(np.float64)
    if norm is not None:
        b = b + to_numpy_gpu(norm.bias).astype(np.float64) @ to_numpy_gpu(linear.weight).astype(np.float64).T
    out = np.zeros(size or len(b), dtype=np.float64)
    out[:len(b)] = b
    return from_numpy_gpu(out, dtype=jt.float32)


class FusedOptimizer:
    """Fused FP16 Triton inference kernel for LearnedOptimizer(width=96, depth=1)."""

    @staticmethod
    def supports(network) -> bool:
        return network.width == WIDTH and network.depth == 1

    def __init__(self, network, graph, vertices):
        init_cuda()
        if not self.supports(network):
            raise ValueError("fused inference requires width=96 and depth=1")
        block, warps = (32, 2) if vertices < 12000 else (64, 4)
        self.vertices = vertices
        self.block = block
        self.warps = warps
        padded = triton.cdiv(vertices, block) * block

        encoder = network.input_encoder
        block0 = network.blocks[0]
        mlp = block0.mlp
        direction = network.direction_head
        scale = network.scale_head
        norm1 = block0.norm1
        norm2 = block0.norm2
        out_norm = network.output_norm

        self.eps = norm1.eps
        self.w1 = _pack_weight(encoder[0], rows=16)
        self.b1 = _pack_bias(encoder[0])
        self.w2 = _pack_weight(encoder[2])
        self.b2 = _pack_bias(encoder[2])
        self.gamma = from_numpy_gpu(to_numpy_gpu(norm1.weight).astype(np.float32), jt.float32)
        self.beta = from_numpy_gpu(to_numpy_gpu(norm1.bias).astype(np.float32), jt.float32)
        self.p = _pack_weight(block0.projection)
        self.bp = _pack_bias(block0.projection)
        self.w3 = _pack_weight(mlp[0], scale=norm2.weight)
        self.b3 = _pack_bias(mlp[0], norm=norm2)
        self.w4 = _pack_weight(mlp[2])
        self.b4 = _pack_bias(mlp[2])
        self.d1 = _pack_weight(direction[0], scale=out_norm.weight)
        self.bd1 = _pack_bias(direction[0], norm=out_norm)
        self.d2 = _pack_weight(direction[2], columns=16)
        self.bd2 = _pack_bias(direction[2], size=16)
        self.s1 = _pack_weight(scale[0], columns=128, rows=128, scale=out_norm.weight, out_dtype=jt.float32)
        self.bs1 = _pack_bias(scale[0], size=128, norm=out_norm)
        self.s2 = _pack_weight(scale[2], columns=4, rows=128, out_dtype=jt.float32)
        self.bs2 = _pack_bias(scale[2], size=4)

        self.padded = padded
        row_ptr_np = to_numpy_gpu(graph.row_ptr).astype(np.int64)
        neighbors_np = to_numpy_gpu(graph.neighbors).astype(np.int32)
        counts = np.diff(row_ptr_np)
        degree = max(int(counts.max()), 1)
        # Coalesced SoA neighbor table (degree, padded) + per-block max degree to skip padded slots.
        neighbors_table = np.full((degree, padded), padded, dtype=np.int32)
        rows = np.repeat(np.arange(vertices, dtype=np.int64), counts)
        slots = np.arange(len(rows), dtype=np.int64) - row_ptr_np[rows]
        neighbors_table[slots, rows] = neighbors_np
        self.neighbors = from_numpy_gpu(neighbors_table, jt.int32)

        padded_counts = np.zeros(padded, dtype=np.int32)
        padded_counts[:vertices] = counts.astype(np.int32)
        block_degree = np.maximum(padded_counts.reshape(-1, block).max(axis=1), 1).astype(np.int32)
        self.block_degree = from_numpy_gpu(block_degree, jt.int32)

        inverse_degree = np.ones(padded, dtype=np.float32)
        inverse_degree[:vertices] = 1.0 / np.maximum(counts, 1).astype(np.float32)
        self.inverse_degree = from_numpy_gpu(inverse_degree, jt.float32)

        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(vertices, 256)))
        self.parts = triton.cdiv(vertices, self.stat_rows)
        self.parts_padded = triton.next_power_of_2(self.parts)
        self.stat = zeros_gpu((3 * self.parts_padded,), jt.float32)
        self.h0 = zeros_gpu((padded, WIDTH), jt.float16)
        # Extra zero row at index `padded` acts as a sentinel for padded neighbor slots.
        self.v = zeros_gpu((padded + 1, WIDTH), jt.float16)
        self.pool = zeros_gpu((128,), jt.int64)
        self.direction = zeros_gpu((padded, 4), jt.float32)

        # Pre-wrap constant Triton pointer handles to eliminate per-iteration wrapper overhead.
        self._w1_tr = to_triton(self.w1)
        self._b1_tr = to_triton(self.b1)
        self._w2_tr = to_triton(self.w2)
        self._b2_tr = to_triton(self.b2)
        self._gamma_tr = to_triton(self.gamma)
        self._beta_tr = to_triton(self.beta)
        self._p_tr = to_triton(self.p)
        self._bp_tr = to_triton(self.bp)
        self._w3_tr = to_triton(self.w3)
        self._b3_tr = to_triton(self.b3)
        self._w4_tr = to_triton(self.w4)
        self._b4_tr = to_triton(self.b4)
        self._d1_tr = to_triton(self.d1)
        self._bd1_tr = to_triton(self.bd1)
        self._d2_tr = to_triton(self.d2)
        self._bd2_tr = to_triton(self.bd2)
        self._s1_tr = to_triton(self.s1)
        self._bs1_tr = to_triton(self.bs1)
        self._s2_tr = to_triton(self.s2)
        self._bs2_tr = to_triton(self.bs2)
        self._neighbors_tr = to_triton(self.neighbors)
        self._block_degree_tr = to_triton(self.block_degree)
        self._inverse_degree_tr = to_triton(self.inverse_degree)
        self._stat_tr = to_triton(self.stat)
        self._h0_tr = to_triton(self.h0)
        self._v_tr = to_triton(self.v)
        self._pool_tr = to_triton(self.pool)
        self._direction_tr = to_triton(self.direction)

        self._grid_reduce = (self.parts,)
        self._grid_block = (triton.cdiv(vertices, self.block),)
        self._grid_finish = (triton.cdiv(vertices, 512),)

    def __call__(self, *, gradient, history, pinned, graph, out=None):
        if gradient.ndim == 3 and gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        n = self.vertices
        if out is None:
            raw_shape = (1, n, 3) if gradient.ndim == 2 else tuple(gradient.shape)
            raw = empty_gpu(raw_shape, gradient.dtype)
            update = empty_gpu(raw_shape, gradient.dtype)
            log_scale = empty_like_gpu(history.log_scale)
        else:
            raw, update, log_scale = out

        grad_tr = to_triton(gradient, tl.float32)
        pin_tr = to_triton(pinned, tl.uint8)
        raw_tr = to_triton(raw, tl.float32)
        lg_tr = to_triton(history.last_gradient, tl.float32)
        lu_tr = to_triton(history.last_update, tl.float32)
        ls_tr = to_triton(history.log_scale, tl.float32)
        upd_tr = to_triton(update, tl.float32)
        ls_new_tr = to_triton(log_scale, tl.float32)

        fused_reduce[self._grid_reduce](
            grad_tr, pin_tr, raw_tr, self._stat_tr, self._pool_tr, n, self.parts_padded,
            self.stat_rows, num_warps=4)
        fused_encode[self._grid_block](
            raw_tr, lg_tr, lu_tr, ls_tr, pin_tr, self._stat_tr,
            self._w1_tr, self._b1_tr, self._w2_tr, self._b2_tr, self._gamma_tr, self._beta_tr,
            self._h0_tr, self._v_tr, n, self.parts,
            self.parts_padded, self.block, self.eps, num_warps=self.warps, num_stages=1)
        fused_update[self._grid_block](
            self._v_tr, self._neighbors_tr, self._block_degree_tr, self._inverse_degree_tr,
            self._h0_tr, self._p_tr, self._bp_tr,
            self._w3_tr, self._b3_tr, self._w4_tr, self._b4_tr,
            self._d1_tr, self._bd1_tr, self._d2_tr, self._bd2_tr,
            self._pool_tr, self._direction_tr, n,
            self.padded, self.block, self.eps, num_warps=self.warps, num_stages=1)
        fused_finish[self._grid_finish](
            self._pool_tr, self._direction_tr, ls_tr,
            self._s1_tr, self._bs1_tr, self._s2_tr, self._bs2_tr,
            upd_tr, ls_new_tr, n, 512, num_warps=4)
        return update, History(raw, update, log_scale)
