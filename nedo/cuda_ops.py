"""Low-level Jittor <-> CUDA / CUB / Triton / Warp interoperability utilities.

Provides zero-copy GPU pointer access for Jittor Vars (without triggering Jittor's
CPU migration), fast GPU-resident allocation, async memcpy/memset, pinned host
buffers, and CUDA-Graph-capturable CUB radix sort / prefix scan / reduction and
utility kernels.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess

import jittor as jt
from jittor import compiler as _jt_compiler
import numpy as np
import triton
import triton.language as tl
import warp as wp

_INITIALIZED = False
_EXT_MOD = None
_CUB_LIB = None
_DEFAULT_WARP_STREAM = None

_JT_EXT_HEADER = r"""
#pragma once
#include <cuda_runtime.h>
#include "var_holder.h"
#include "var.h"
#include "mem/allocator.h"
#include "executor.h"
#include "helper_cuda.h"

namespace jittor {

// @pyjt(cuda_ptr)
inline uint64 cuda_ptr(VarHolder* vh) {
    if (vh->var->num == 0) {
        return 0;
    }
    if (!vh->var->mem_ptr) {
        vh->sync(false, false);
    }
    if (vh->var->mem_ptr && !vh->var->allocator->is_cuda()) {
        migrate_to_gpu(vh->var, get_allocator());
    }
    return (uint64)vh->var->mem_ptr;
}

// @pyjt(empty_gpu)
inline VarHolder* empty_gpu(NanoVector shape, NanoString dtype=ns_float32) {
    VarPtr vp(shape, dtype);
    vp->finish_pending_liveness();
    vp->alloc(get_allocator());
    return new VarHolder(move(vp));
}

// @pyjt(cuda_memcpy_d2d)
inline void cuda_memcpy_d2d(uint64 dst, uint64 src, int64 nbytes, uint64 stream) {
    if (nbytes > 0) {
        checkCudaErrors(cudaMemcpyAsync((void*)dst, (const void*)src, (size_t)nbytes,
                                        cudaMemcpyDeviceToDevice, (cudaStream_t)stream));
    }
}

// @pyjt(cuda_memcpy_d2h)
inline void cuda_memcpy_d2h(uint64 dst, uint64 src, int64 nbytes, uint64 stream) {
    if (nbytes > 0) {
        checkCudaErrors(cudaMemcpyAsync((void*)dst, (const void*)src, (size_t)nbytes,
                                        cudaMemcpyDeviceToHost, (cudaStream_t)stream));
    }
}

// @pyjt(cuda_memcpy_h2d)
inline void cuda_memcpy_h2d(uint64 dst, uint64 src, int64 nbytes, uint64 stream) {
    if (nbytes > 0) {
        checkCudaErrors(cudaMemcpyAsync((void*)dst, (const void*)src, (size_t)nbytes,
                                        cudaMemcpyHostToDevice, (cudaStream_t)stream));
    }
}

// @pyjt(cuda_memset_async)
inline void cuda_memset_async(uint64 ptr, int value, int64 nbytes, uint64 stream) {
    if (nbytes > 0) {
        checkCudaErrors(cudaMemsetAsync((void*)ptr, value, (size_t)nbytes, (cudaStream_t)stream));
    }
}

// @pyjt(cuda_sync)
inline void cuda_sync() {
    checkCudaErrors(cudaDeviceSynchronize());
}

// @pyjt(cuda_stream_sync)
inline void cuda_stream_sync(uint64 stream) {
    checkCudaErrors(cudaStreamSynchronize((cudaStream_t)stream));
}

// @pyjt(alloc_pinned)
inline uint64 alloc_pinned(int64 nbytes) {
    if (nbytes <= 0) return 0;
    void* ptr = nullptr;
    checkCudaErrors(cudaHostAlloc(&ptr, (size_t)nbytes, cudaHostAllocDefault));
    return (uint64)ptr;
}

// @pyjt(free_pinned)
inline void free_pinned(uint64 ptr) {
    if (ptr != 0) {
        checkCudaErrors(cudaFreeHost((void*)ptr));
    }
}

} // namespace jittor
"""

_NOOP_H = r"""
#pragma once
#include "op.h"
namespace jittor {
struct NedoCudaBridgeOp : Op {
    Var* output;
    NedoCudaBridgeOp();
    const char* name() const override { return "nedo_cuda_bridge"; }
    DECLARE_jit_run;
};
}
"""

_NOOP_CC = r"""
#include "nedo_cuda_bridge_op.h"
namespace jittor {
#ifndef JIT
NedoCudaBridgeOp::NedoCudaBridgeOp() { output = create_output({1}, ns_int32); }
void NedoCudaBridgeOp::jit_prepare(JK& jk) {}
#else
void NedoCudaBridgeOp::jit_run() {}
#endif
}
"""

_CUB_CU_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <math.h>
#include <stdint.h>

namespace {

__global__ void _k_fill_i32(int32_t* __restrict__ dst, int n, int32_t val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void _k_arange_i32(int32_t* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

__global__ void _k_clamp_max_i32(const int32_t* __restrict__ src, int32_t* __restrict__ dst, int n, int32_t limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int32_t v = src[i];
        dst[i] = v < limit ? v : limit;
    }
}

__global__ void _k_set_summary_i64(
    int64_t* __restrict__ summary,
    const int64_t* __restrict__ vt_total,
    const int32_t* __restrict__ vt_max,
    const int64_t* __restrict__ ee_total,
    const int32_t* __restrict__ ee_max
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        summary[0] = vt_total ? *vt_total : 0;
        summary[1] = vt_max ? (int64_t)(*vt_max) : 0;
        summary[2] = ee_total ? *ee_total : 0;
        summary[3] = ee_max ? (int64_t)(*ee_max) : 0;
    }
}

__global__ void _k_reset_step_status(
    int32_t* __restrict__ status,
    int32_t* __restrict__ prepare_pending,
    int32_t* __restrict__ finish_flag,
    int32_t* __restrict__ condition,
    int32_t limit,
    int32_t do_finish,
    int32_t first_step
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (first_step != 0) {
            status[6] = 0;
        } else if (status[1] != 0) {
            status[6] = 1;
        }
        if (status[6] == 0) {
            status[0] = 0;
            status[1] = 0;
            status[2] = limit;
            status[3] = 0;
            prepare_pending[0] = 1;
            finish_flag[0] = do_finish;
        } else {
            prepare_pending[0] = 0;
            status[0] = limit;
            condition[0] = 0;
            finish_flag[0] = 0;
        }
    }
}

__global__ void _k_scatter_vec3_i64(
    float* __restrict__ dst,
    const int64_t* __restrict__ idx,
    const float* __restrict__ vals,
    int n_pins
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_pins) {
        int64_t dst_row = idx[i] * 3;
        int64_t src_row = (int64_t)i * 3;
        dst[dst_row] = vals[src_row];
        dst[dst_row + 1] = vals[src_row + 1];
        dst[dst_row + 2] = vals[src_row + 2];
    }
}

__global__ void _k_add_vec3(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n_floats
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_floats) {
        out[i] = a[i] + b[i];
    }
}

__global__ void _k_gather_vec3_i32(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    float* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int64_t s = (int64_t)idx[i] * 3;
        int64_t d = (int64_t)i * 3;
        dst[d] = src[s];
        dst[d + 1] = src[s + 1];
        dst[d + 2] = src[s + 2];
    }
}

__global__ void _k_gather_vec3_i64(
    const float* __restrict__ src,
    const int64_t* __restrict__ idx,
    float* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int64_t s = idx[i] * 3;
        int64_t d = (int64_t)i * 3;
        dst[d] = src[s];
        dst[d + 1] = src[s + 1];
        dst[d + 2] = src[s + 2];
    }
}

__global__ void _k_gather_i32(
    const int32_t* __restrict__ table,
    const int32_t* __restrict__ idx,
    int32_t* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = table[idx[i]];
    }
}

__global__ void _k_skin_eval(
    const float* __restrict__ cloth,
    const int64_t* __restrict__ skin_tets,
    const float* __restrict__ skin_weights,
    float* __restrict__ out,
    int n_skin
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_skin) {
        int64_t base = (int64_t)i * 4;
        float ox = 0.0f, oy = 0.0f, oz = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int64_t v = skin_tets[base + k] * 3;
            float w = skin_weights[base + k];
            ox += w * cloth[v];
            oy += w * cloth[v + 1];
            oz += w * cloth[v + 2];
        }
        int64_t d = (int64_t)i * 3;
        out[d] = ox;
        out[d + 1] = oy;
        out[d + 2] = oz;
    }
}

__global__ void _k_invert_i32(const int32_t* __restrict__ src, int32_t* __restrict__ dst) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dst[0] = 1 - src[0];
    }
}

__global__ void _k_lerp_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float t,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float va = a[i];
        out[i] = fmaf(t, b[i] - va, va);
    }
}

__global__ void _k_clamp_max_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n,
    float hi
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = src[i];
        dst[i] = v < hi ? v : hi;
    }
}

__global__ void _k_sub_div_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float inv_dt,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = (a[i] - b[i]) * inv_dt;
    }
}

__global__ void _k_sum_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* row_ptr = src + (int64_t)row * cols;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        sum += row_ptr[c];
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0) dst[row] = v;
    }
}

__global__ void _k_sum_f32_atomic(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    float sum = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        sum += src[i];
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0) atomicAdd(dst, v);
    }
}

__global__ void _k_rotate_y_offset_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n,
    float c,
    float s,
    float ox,
    float oy,
    float oz
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int64_t b = (int64_t)i * 3;
        float x = src[b];
        float y = src[b + 1];
        float z = src[b + 2];
        dst[b]     = fmaf(c, x, fmaf(s, z, ox));
        dst[b + 1] = y + oy;
        dst[b + 2] = fmaf(-s, x, fmaf(c, z, oz));
    }
}

__global__ void _k_twist_pins_f32(
    const float* __restrict__ init,
    const float* __restrict__ signs,
    float* __restrict__ dst,
    int n,
    float angle_base
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float ang = signs[i] * angle_base;
        float sa, ca;
        sincosf(ang, &sa, &ca);
        int64_t b = (int64_t)i * 3;
        float x = init[b];
        float y = init[b + 1];
        float z = init[b + 2];
        dst[b]     = x * ca + z * sa;
        dst[b + 1] = y;
        dst[b + 2] = -x * sa + z * ca;
    }
}

__global__ void _k_where_body_moved_f32(
    const uint8_t* __restrict__ surface_mask,
    float* __restrict__ body_out,
    const float* __restrict__ body_proposal,
    const float* __restrict__ body_prev,
    int n_body,
    int32_t* __restrict__ moved_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_body) {
        int64_t b = (int64_t)i * 3;
        float ox, oy, oz;
        if (surface_mask[i]) {
            ox = body_out[b];
            oy = body_out[b + 1];
            oz = body_out[b + 2];
        } else {
            ox = body_proposal[b];
            oy = body_proposal[b + 1];
            oz = body_proposal[b + 2];
            body_out[b] = ox;
            body_out[b + 1] = oy;
            body_out[b + 2] = oz;
        }
        if (ox != body_prev[b] || oy != body_prev[b + 1] || oz != body_prev[b + 2]) {
            atomicMax(moved_out, 1);
        }
    }
}

// =========================================================================
// Native CUDA Spatial-Hash Broadphase & Narrowphase (1-warp-per-row early-out)
// =========================================================================

__device__ __forceinline__ float _dot3(float ax, float ay, float az, float bx, float by, float bz) {
    return fmaf(ax, bx, fmaf(ay, by, __fmul_rn(az, bz)));
}

__device__ __forceinline__ float _diff_product(float a, float b, float c, float d) {
    float cd = __fmul_rn(c, d);
    return fmaf(a, b, -cd) + fmaf(-c, d, cd);
}

__device__ __forceinline__ float _point_segment_sq(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz
) {
    float dx = bx - ax;
    float dy = by - ay;
    float dz = bz - az;
    float denom = _dot3(dx, dy, dz, dx, dy, dz);
    float t = 0.0f;
    if (denom > 0.0f) {
        t = fminf(1.0f, fmaxf(0.0f, _dot3(px - ax, py - ay, pz - az, dx, dy, dz) / denom));
    }
    float x = px - fmaf(t, dx, ax);
    float y = py - fmaf(t, dy, ay);
    float z = pz - fmaf(t, dz, az);
    return _dot3(x, y, z, x, y, z);
}

__device__ __forceinline__ float _triangle_distance(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz,
    float cx, float cy, float cz
) {
    float ux = bx - ax, uy = by - ay, uz = bz - az;
    float vx = cx - ax, vy = cy - ay, vz = cz - az;
    float nx = uy * vz - uz * vy;
    float ny = uz * vx - ux * vz;
    float nz = ux * vy - uy * vx;
    float area = _dot3(nx, ny, nz, nx, ny, nz);
    float rx = px - ax, ry = py - ay, rz = pz - az;
    if (area > 0.0f) {
        float inv_area = 1.0f / area;
        float v = _dot3(ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx, nx, ny, nz) * inv_area;
        float w = _dot3(uy * rz - uz * ry, uz * rx - ux * rz, ux * ry - uy * rx, nx, ny, nz) * inv_area;
        if (v >= 0.0f && w >= 0.0f && (1.0f - v - w) >= 0.0f) {
            float x = px - (ax + v * ux + w * vx);
            float y = py - (ay + v * uy + w * vy);
            float z = pz - (az + v * uz + w * vz);
            return sqrtf(_dot3(x, y, z, x, y, z));
        }
    }
    float best = _point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz);
    best = fminf(best, _point_segment_sq(px, py, pz, ax, ay, az, cx, cy, cz));
    best = fminf(best, _point_segment_sq(px, py, pz, bx, by, bz, cx, cy, cz));
    return sqrtf(best);
}

__device__ __forceinline__ float _segment_distance(
    float px, float py, float pz,
    float qx, float qy, float qz,
    float cx, float cy, float cz,
    float dx, float dy, float dz,
    float eps
) {
    float ux = qx - px, uy = qy - py, uz = qz - pz;
    float vx = dx - cx, vy = dy - cy, vz = dz - cz;
    float rx = px - cx, ry = py - cy, rz = pz - cz;
    float a = _dot3(ux, uy, uz, ux, uy, uz);
    float e = _dot3(vx, vy, vz, vx, vy, vz);
    float f = _dot3(vx, vy, vz, rx, ry, rz);
    float c = _dot3(ux, uy, uz, rx, ry, rz);
    float b = _dot3(ux, uy, uz, vx, vy, vz);
    float s = 0.0f, t = 0.0f;
    if (a <= eps) {
        s = 0.0f;
        t = (e > eps) ? fminf(1.0f, fmaxf(0.0f, f / e)) : 0.0f;
    } else if (e <= eps) {
        t = 0.0f;
        s = fminf(1.0f, fmaxf(0.0f, -c / a));
    } else {
        float denom = _diff_product(a, e, b, b);
        s = (denom > 0.0f) ? fminf(1.0f, fmaxf(0.0f, _diff_product(b, f, c, e) / denom)) : 0.0f;
        t = (b * s + f) / e;
        if (t < 0.0f) {
            t = 0.0f;
            s = fminf(1.0f, fmaxf(0.0f, -c / a));
        } else if (t > 1.0f) {
            t = 1.0f;
            s = fminf(1.0f, fmaxf(0.0f, (b - c) / a));
        }
    }
    float x = fmaf(t, vx, fmaf(-s, ux, -rx));
    float y = fmaf(t, vy, fmaf(-s, uy, -ry));
    float z = fmaf(t, vz, fmaf(-s, uz, -rz));
    return sqrtf(_dot3(x, y, z, x, y, z));
}

template <int K>
__global__ void _k_grid_centers_extent(
    const float* __restrict__ X,
    const int32_t* __restrict__ prims,
    float* __restrict__ centers,
    int32_t* __restrict__ max_ext_i32,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float ext = 0.0f;
    if (i < n) {
        int a = prims[K * i];
        float lx = X[3 * a], hx = lx;
        float ly = X[3 * a + 1], hy = ly;
        float lz = X[3 * a + 2], hz = lz;
        #pragma unroll
        for (int v_idx = 1; v_idx < K; ++v_idx) {
            int v = prims[K * i + v_idx];
            float vx = X[3 * v];
            float vy = X[3 * v + 1];
            float vz = X[3 * v + 2];
            lx = fminf(lx, vx); hx = fmaxf(hx, vx);
            ly = fminf(ly, vy); hy = fmaxf(hy, vy);
            lz = fminf(lz, vz); hz = fmaxf(hz, vz);
        }
        centers[i]         = (lx + hx) * 0.5f;
        centers[n + i]     = (ly + hy) * 0.5f;
        centers[2 * n + i] = (lz + hz) * 0.5f;
        ext = fmaxf(hx - lx, fmaxf(hy - ly, hz - lz));
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ext = fmaxf(ext, __shfl_down_sync(0xffffffff, ext, offset));
    }
    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = ext;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
        }
        if (lane == 0 && v > 0.0f) {
            atomicMax(max_ext_i32, __float_as_int(v));
        }
    }
}

__global__ void _k_grid_keys_hist_rank(
    const float* __restrict__ centers,
    const int32_t* __restrict__ max_ext_i32,
    int32_t* __restrict__ keys,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ ranks,
    float* __restrict__ cell_out,
    float radius,
    int n,
    int pair_margin
) {
    float extent = __int_as_float(*max_ext_i32);
    float bound = pair_margin ? extent : extent * 0.5f;
    float cell = (radius + bound) * 1.001f + 1.0e-6f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        *cell_out = cell;
    }
    if (i < n) {
        int kx = ((int)floorf(centers[i] / cell)) & 63;
        int ky = ((int)floorf(centers[n + i] / cell)) & 63;
        int kz = ((int)floorf(centers[2 * n + i] / cell)) & 63;
        int key = kx + 64 * ky + 4096 * kz;
        keys[i] = key;
        int r = atomicAdd(&counts[key], 1);
        if (ranks) ranks[i] = r;
    }
}

template <int K, bool SCATTER>
__global__ void _k_pack_primitives_aabb(
    const float* __restrict__ X,
    const int32_t* __restrict__ prims,
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ ranks,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ order,
    float4* __restrict__ prim_data,
    uint4* __restrict__ aabb_v0,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int prim_id, dst;
    if (SCATTER) {
        prim_id = i;
        dst = offsets[keys[i]] + ranks[i];
        order[dst] = i;
    } else {
        dst = i;
        prim_id = order[i];
    }
    int v0 = prims[K * prim_id];
    float x0 = X[3 * v0], y0 = X[3 * v0 + 1], z0 = X[3 * v0 + 2];
    int v1 = prims[K * prim_id + 1];
    float x1 = X[3 * v1], y1 = X[3 * v1 + 1], z1 = X[3 * v1 + 2];

    float lx = fminf(x0, x1), hx = fmaxf(x0, x1);
    float ly = fminf(y0, y1), hy = fmaxf(y0, y1);
    float lz = fminf(z0, z1), hz = fmaxf(z0, z1);

    if (K == 3) {
        int v2 = prims[K * prim_id + 2];
        float x2 = X[3 * v2], y2 = X[3 * v2 + 1], z2 = X[3 * v2 + 2];
        prim_data[3 * dst + 0] = make_float4(x0, y0, z0, __int_as_float(v1));
        prim_data[3 * dst + 1] = make_float4(x1, y1, z1, __int_as_float(v2));
        prim_data[3 * dst + 2] = make_float4(x2, y2, z2, __int_as_float(prim_id));
        lx = fminf(lx, x2); hx = fmaxf(hx, x2);
        ly = fminf(ly, y2); hy = fmaxf(hy, y2);
        lz = fminf(lz, z2); hz = fmaxf(hz, z2);
    } else {
        prim_data[2 * dst + 0] = make_float4(x0, y0, z0, __int_as_float(v1));
        prim_data[2 * dst + 1] = make_float4(x1, y1, z1, __int_as_float(prim_id));
    }
    __half2 hx2 = __halves2half2(__float2half_rd(lx), __float2half_ru(hx));
    __half2 hy2 = __halves2half2(__float2half_rd(ly), __float2half_ru(hy));
    __half2 hz2 = __halves2half2(__float2half_rd(lz), __float2half_ru(hz));
    uint4 packed;
    packed.x = *reinterpret_cast<uint32_t*>(&hx2);
    packed.y = *reinterpret_cast<uint32_t*>(&hy2);
    packed.z = *reinterpret_cast<uint32_t*>(&hz2);
    packed.w = (uint32_t)v0;
    aabb_v0[dst] = packed;
}

template <bool IS_VT, bool USE_FILTER>
__device__ __forceinline__ void _flush_narrowphase(
    int other_row, bool active, int lane,
    int source, int a, int b,
    float px, float py, float pz, float qx, float qy, float qz,
    const float4* __restrict__ prim_data,
    const int64_t* __restrict__ filters,
    int f_start, int f_end,
    int32_t* __restrict__ targets,
    float radius, float epsilon, int n, int cap,
    int& count
) {
    int other = 0;
    bool hit = false;
    if (active) {
        if (IS_VT) {
            float4 p0 = __ldg(&prim_data[3 * other_row + 0]);
            float4 p1 = __ldg(&prim_data[3 * other_row + 1]);
            int d = __float_as_int(p0.w);
            int e = __float_as_int(p1.w);
            if (source != d && source != e) {
                float4 p2 = __ldg(&prim_data[3 * other_row + 2]);
                float dist = _triangle_distance(px, py, pz, p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
                if (dist < radius) {
                    other = __float_as_int(p2.w);
                    hit = true;
                }
            }
        } else {
            float4 p0 = __ldg(&prim_data[2 * other_row + 0]);
            int d = __float_as_int(p0.w);
            if (a != d && b != d) {
                float4 p1 = __ldg(&prim_data[2 * other_row + 1]);
                float dist = _segment_distance(px, py, pz, qx, qy, qz, p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, epsilon);
                if (dist < radius) {
                    other = __float_as_int(p1.w);
                    hit = true;
                }
            }
        }
        if (hit && USE_FILTER && f_start < f_end) {
            int64_t fkey = (int64_t)source * n + other;
            int lo = f_start, hi = f_end;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (filters[mid] < fkey) lo = mid + 1;
                else hi = mid;
            }
            if (lo < f_end && filters[lo] == fkey) hit = false;
        }
    }
    uint32_t hit_mask = __ballot_sync(0xffffffff, hit);
    if (hit_mask) {
        int rank = __popc(hit_mask & ((1u << lane) - 1u));
        if (hit && count + rank < cap) {
            targets[(int64_t)source * cap + count + rank] = other;
        }
        count += __popc(hit_mask);
    }
}

template <bool IS_VT, bool USE_FILTER, bool SKIP_BODY_BODY>
__global__ void _k_query_contacts(
    const float* __restrict__ X,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ offsets,
    const float4* __restrict__ prim_data,
    const uint4* __restrict__ aabb_v0,
    const int64_t* __restrict__ filters,
    const int32_t* __restrict__ filter_offsets,
    int32_t* __restrict__ targets,
    int32_t* __restrict__ counts,
    const float* __restrict__ cell_ptr,
    float radius,
    float epsilon,
    int n,
    int rows,
    int cap,
    int skip_nv
) {
    constexpr int WPB = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WPB + warp_id;
    if (row >= rows) return;

    __shared__ int32_t s_first[WPB][18];
    __shared__ int32_t s_cum[WPB][19];
    __shared__ int32_t s_q[WPB][32];

    int source = 0;
    int cx = 0, cy = 0, cz = 0;
    int a = 0, b = 0;
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float qx = 0.0f, qy = 0.0f, qz = 0.0f;
    float plx = 0.0f, phx = 0.0f, ply = 0.0f, phy = 0.0f, plz = 0.0f, phz = 0.0f;
    bool is_body_src = false;

    if (IS_VT) {
        source = row;
        px = X[3 * source];
        py = X[3 * source + 1];
        pz = X[3 * source + 2];
        float cell = *cell_ptr;
        cx = (int)floorf(px / cell);
        cy = (int)floorf(py / cell);
        cz = (int)floorf(pz / cell);
        plx = phx = px;
        ply = phy = py;
        plz = phz = pz;
        if (SKIP_BODY_BODY) is_body_src = (source >= skip_nv);
    } else {
        uint4 my_box = __ldg(&aabb_v0[row]);
        float4 my_p0 = __ldg(&prim_data[2 * row + 0]);
        float4 my_p1 = __ldg(&prim_data[2 * row + 1]);
        a = (int)my_box.w;
        b = __float_as_int(my_p0.w);
        source = __float_as_int(my_p1.w);
        int key = keys[source];
        cx = key & 63;
        cy = (key >> 6) & 63;
        cz = (key >> 12) & 63;
        px = my_p0.x; py = my_p0.y; pz = my_p0.z;
        qx = my_p1.x; qy = my_p1.y; qz = my_p1.z;
        plx = fminf(px, qx); phx = fmaxf(px, qx);
        ply = fminf(py, qy); phy = fmaxf(py, qy);
        plz = fminf(pz, qz); phz = fmaxf(pz, qz);
        if (SKIP_BODY_BODY) is_body_src = (a >= skip_nv);
    }

    int seg_first = 0, seg_size = 0;
    if (lane < 18) {
        int start_x = (cx - 1) & 63;
        int y = (cy + ((lane >> 1) % 3) - 1) & 63;
        int z = (cz + (lane / 6) - 1) & 63;
        int base = z * 4096 + y * 64;
        bool even = (lane & 1) == 0;
        int st = even ? start_x : 0;
        int en = even ? min(64, start_x + 3) : max(0, start_x + 3 - 64);
        int f = offsets[base + st];
        int l = offsets[base + en];
        if (!IS_VT && f < row + 1) f = row + 1;
        seg_first = f;
        seg_size = (l > f) ? (l - f) : 0;
    }

    int cum = seg_size;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(0xffffffff, cum, d);
        if (lane >= d) cum += up;
    }
    int total = __shfl_sync(0xffffffff, cum, 17);
    if (total == 0) {
        if (lane == 0) counts[source] = 0;
        return;
    }

    uint32_t ne_mask = __ballot_sync(0xffffffff, lane < 18 && seg_size > 0);
    int n_seg = __popc(ne_mask);
    if (lane < 18 && seg_size > 0) {
        int pos = __popc(ne_mask & ((1u << lane) - 1u));
        s_first[warp_id][pos] = seg_first;
        s_cum[warp_id][pos] = cum;
    }
    if (lane == 0) {
        s_cum[warp_id][n_seg] = total + 1;
    }
    __syncwarp();

    int f_start = 0, f_end = 0;
    if (USE_FILTER) {
        f_start = filter_offsets[source];
        f_end = filter_offsets[source + 1];
    }

    int count = 0;
    int q_len = 0;
    float r_aabb = radius + 1.0e-6f;
    float r_aabb_sq = r_aabb * r_aabb;
    const int32_t* sc = s_cum[warp_id];
    const int32_t* sf = s_first[warp_id];
    int32_t* sq = s_q[warp_id];

    int seg_cur = 0;
    int seg_end = sc[0];
    int seg_base = sf[0];

    for (int chunk = 0; chunk < total; chunk += 32) {
        while (chunk >= seg_end) {
            seg_cur++;
            seg_base = sf[seg_cur] - seg_end;
            seg_end = sc[seg_cur];
        }
        int idx = chunk + lane;
        bool valid = (idx < total);
        int other_row = 0;
        if (chunk + 31 < seg_end) {
            other_row = seg_base + idx;
        } else if (valid) {
            int g = seg_cur;
            while (sc[g] <= idx) g++;
            int prev = (g > 0) ? sc[g - 1] : 0;
            other_row = sf[g] + (idx - prev);
        }

        if (valid) {
            uint4 box = __ldg(&aabb_v0[other_row]);
            int c = (int)box.w;
            if (SKIP_BODY_BODY && is_body_src && c >= skip_nv) {
                valid = false;
            } else if (IS_VT ? (source == c) : (a == c || b == c)) {
                valid = false;
            } else {
                __half2 hx2 = *reinterpret_cast<__half2*>(&box.x);
                __half2 hy2 = *reinterpret_cast<__half2*>(&box.y);
                __half2 hz2 = *reinterpret_cast<__half2*>(&box.z);
                float2 ax = __half22float2(hx2);
                float2 ay = __half22float2(hy2);
                float2 az = __half22float2(hz2);
                float gx = fmaxf(fmaxf(plx - ax.y, ax.x - phx), 0.0f);
                float gy = fmaxf(fmaxf(ply - ay.y, ay.x - phy), 0.0f);
                float gz = fmaxf(fmaxf(plz - az.y, az.x - phz), 0.0f);
                valid = (fmaf(gz, gz, fmaf(gy, gy, gx * gx)) < r_aabb_sq);
            }
        }

        uint32_t surv_mask = __ballot_sync(0xffffffff, valid);
        if (surv_mask) {
            int n_surv = __popc(surv_mask);
            int s_rank = __popc(surv_mask & ((1u << lane) - 1u));
            if (q_len + n_surv >= 32) {
                int take = 32 - q_len;
                if (valid && s_rank < take) sq[q_len + s_rank] = other_row;
                __syncwarp();
                int cand = sq[lane];
                _flush_narrowphase<IS_VT, USE_FILTER>(
                    cand, true, lane, source, a, b, px, py, pz, qx, qy, qz,
                    prim_data, filters, f_start, f_end, targets,
                    radius, epsilon, n, cap, count
                );
                __syncwarp();
                q_len = n_surv - take;
                if (valid && s_rank >= take) sq[s_rank - take] = other_row;
            } else {
                if (valid) sq[q_len + s_rank] = other_row;
                q_len += n_surv;
            }
        }
    }

    if (q_len > 0) {
        __syncwarp();
        int cand = (lane < q_len) ? sq[lane] : 0;
        _flush_narrowphase<IS_VT, USE_FILTER>(
            cand, lane < q_len, lane, source, a, b, px, py, pz, qx, qy, qz,
            prim_data, filters, f_start, f_end, targets,
            radius, epsilon, n, cap, count
        );
    }

    if (lane == 0) {
        counts[source] = count;
    }
}

__global__ void _k_query_cross_edges(
    const float* __restrict__ X,
    const int32_t* __restrict__ src_edges,
    const int32_t* __restrict__ offsets,
    const float4* __restrict__ prim_data,
    const uint4* __restrict__ aabb_v0,
    int32_t* __restrict__ targets,
    int32_t* __restrict__ counts,
    const float* __restrict__ cell_ptr,
    float radius,
    float epsilon,
    int n,
    int rows,
    int cap
) {
    constexpr int WPB = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int source = blockIdx.x * WPB + warp_id;
    if (source >= rows) return;

    __shared__ int32_t s_first[WPB][18];
    __shared__ int32_t s_cum[WPB][19];
    __shared__ int32_t s_q[WPB][32];

    int a = src_edges[2 * source];
    int b = src_edges[2 * source + 1];
    float px = X[3 * a], py = X[3 * a + 1], pz = X[3 * a + 2];
    float qx = X[3 * b], qy = X[3 * b + 1], qz = X[3 * b + 2];
    float cell = *cell_ptr;
    int cx = (int)floorf((px + qx) * 0.5f / cell);
    int cy = (int)floorf((py + qy) * 0.5f / cell);
    int cz = (int)floorf((pz + qz) * 0.5f / cell);
    float plx = fminf(px, qx), phx = fmaxf(px, qx);
    float ply = fminf(py, qy), phy = fmaxf(py, qy);
    float plz = fminf(pz, qz), phz = fmaxf(pz, qz);

    int seg_first = 0, seg_size = 0;
    if (lane < 18) {
        int start_x = (cx - 1) & 63;
        int y = (cy + ((lane >> 1) % 3) - 1) & 63;
        int z = (cz + (lane / 6) - 1) & 63;
        int base = z * 4096 + y * 64;
        bool even = (lane & 1) == 0;
        int st = even ? start_x : 0;
        int en = even ? min(64, start_x + 3) : max(0, start_x + 3 - 64);
        int f = offsets[base + st];
        int l = offsets[base + en];
        seg_first = f;
        seg_size = (l > f) ? (l - f) : 0;
    }

    int cum = seg_size;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(0xffffffff, cum, d);
        if (lane >= d) cum += up;
    }
    int total = __shfl_sync(0xffffffff, cum, 17);
    if (total == 0) {
        if (lane == 0) counts[source] = 0;
        return;
    }

    uint32_t ne_mask = __ballot_sync(0xffffffff, lane < 18 && seg_size > 0);
    int n_seg = __popc(ne_mask);
    if (lane < 18 && seg_size > 0) {
        int pos = __popc(ne_mask & ((1u << lane) - 1u));
        s_first[warp_id][pos] = seg_first;
        s_cum[warp_id][pos] = cum;
    }
    if (lane == 0) {
        s_cum[warp_id][n_seg] = total + 1;
    }
    __syncwarp();

    int count = 0;
    int q_len = 0;
    float r_aabb = radius + 1.0e-6f;
    float r_aabb_sq = r_aabb * r_aabb;
    const int32_t* sc = s_cum[warp_id];
    const int32_t* sf = s_first[warp_id];
    int32_t* sq = s_q[warp_id];

    int seg_cur = 0;
    int seg_end = sc[0];
    int seg_base = sf[0];

    for (int chunk = 0; chunk < total; chunk += 32) {
        while (chunk >= seg_end) {
            seg_cur++;
            seg_base = sf[seg_cur] - seg_end;
            seg_end = sc[seg_cur];
        }
        int idx = chunk + lane;
        bool valid = (idx < total);
        int other_row = 0;
        if (chunk + 31 < seg_end) {
            other_row = seg_base + idx;
        } else if (valid) {
            int g = seg_cur;
            while (sc[g] <= idx) g++;
            int prev = (g > 0) ? sc[g - 1] : 0;
            other_row = sf[g] + (idx - prev);
        }

        if (valid) {
            uint4 box = __ldg(&aabb_v0[other_row]);
            int c = (int)box.w;
            if (a == c || b == c) {
                valid = false;
            } else {
                __half2 hx2 = *reinterpret_cast<__half2*>(&box.x);
                __half2 hy2 = *reinterpret_cast<__half2*>(&box.y);
                __half2 hz2 = *reinterpret_cast<__half2*>(&box.z);
                float2 ax = __half22float2(hx2);
                float2 ay = __half22float2(hy2);
                float2 az = __half22float2(hz2);
                float gx = fmaxf(fmaxf(plx - ax.y, ax.x - phx), 0.0f);
                float gy = fmaxf(fmaxf(ply - ay.y, ay.x - phy), 0.0f);
                float gz = fmaxf(fmaxf(plz - az.y, az.x - phz), 0.0f);
                valid = (fmaf(gz, gz, fmaf(gy, gy, gx * gx)) < r_aabb_sq);
            }
        }

        uint32_t surv_mask = __ballot_sync(0xffffffff, valid);
        if (surv_mask) {
            int n_surv = __popc(surv_mask);
            int s_rank = __popc(surv_mask & ((1u << lane) - 1u));
            if (q_len + n_surv >= 32) {
                int take = 32 - q_len;
                if (valid && s_rank < take) sq[q_len + s_rank] = other_row;
                __syncwarp();
                int cand = sq[lane];
                _flush_narrowphase<false, false>(
                    cand, true, lane, source, a, b, px, py, pz, qx, qy, qz,
                    prim_data, nullptr, 0, 0, targets,
                    radius, epsilon, n, cap, count
                );
                __syncwarp();
                q_len = n_surv - take;
                if (valid && s_rank >= take) sq[s_rank - take] = other_row;
            } else {
                if (valid) sq[q_len + s_rank] = other_row;
                q_len += n_surv;
            }
        }
    }

    if (q_len > 0) {
        __syncwarp();
        int cand = (lane < q_len) ? sq[lane] : 0;
        _flush_narrowphase<false, false>(
            cand, lane < q_len, lane, source, a, b, px, py, pz, qx, qy, qz,
            prim_data, nullptr, 0, 0, targets,
            radius, epsilon, n, cap, count
        );
    }

    if (lane == 0) {
        counts[source] = count;
    }
}

template <bool CANONICALIZE>
__global__ void _k_pack_contacts(
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ cached,
    const int64_t* __restrict__ offsets,
    int32_t* __restrict__ out_src,
    int32_t* __restrict__ out_dst,
    int rows,
    int cap
) {
    constexpr int WPB = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WPB + warp_id;
    if (row >= rows) return;
    int count = counts[row];
    if (count == 0) return;
    int64_t out_off = offsets[row];
    const int32_t* row_ptr = cached + (int64_t)row * cap;
    for (int s = lane; s < count; s += 32) {
        int32_t tgt = row_ptr[s];
        if (CANONICALIZE) {
            out_src[out_off + s] = min(row, tgt);
            out_dst[out_off + s] = max(row, tgt);
        } else {
            out_src[out_off + s] = row;
            out_dst[out_off + s] = tgt;
        }
    }
}

__global__ void _k_filter_pairs_by_first_mask(
    const int32_t* __restrict__ a_in,
    const int32_t* __restrict__ b_in,
    const uint8_t* __restrict__ mask,
    int n,
    int32_t* __restrict__ a_out,
    int32_t* __restrict__ b_out,
    int32_t* __restrict__ count_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool keep = false;
    int32_t va = 0, vb = 0;
    if (i < n) {
        va = a_in[i];
        vb = b_in[i];
        keep = (mask[va] != 0);
    }
    uint32_t m = __ballot_sync(0xffffffff, keep);
    if (m) {
        int total = __popc(m);
        int base = 0;
        if (lane == 0) base = atomicAdd(count_out, total);
        base = __shfl_sync(0xffffffff, base, 0);
        if (keep) {
            int pos = base + __popc(m & ((1u << lane) - 1u));
            a_out[pos] = va;
            b_out[pos] = vb;
        }
    }
}

__global__ void _k_split_joint_vt(
    const int32_t* __restrict__ v_in,
    const int32_t* __restrict__ f_in,
    int n,
    int nv,
    int nf,
    int32_t* __restrict__ cloth_v,
    int32_t* __restrict__ cloth_f,
    int32_t* __restrict__ cross_v,
    int32_t* __restrict__ cross_f,
    int32_t* __restrict__ counts
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool is_cloth = false, is_cross = false;
    int32_t vv = 0, vf = 0;
    if (i < n) {
        vv = v_in[i];
        vf = f_in[i];
        if (vf < nf) {
            is_cloth = (vv < nv);
            is_cross = !is_cloth;
        }
    }
    uint32_t mc = __ballot_sync(0xffffffff, is_cloth);
    if (mc) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&counts[0], __popc(mc));
        base = __shfl_sync(0xffffffff, base, 0);
        if (is_cloth) {
            int pos = base + __popc(mc & ((1u << lane) - 1u));
            cloth_v[pos] = vv;
            cloth_f[pos] = vf;
        }
    }
    uint32_t mx = __ballot_sync(0xffffffff, is_cross);
    if (mx) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&counts[1], __popc(mx));
        base = __shfl_sync(0xffffffff, base, 0);
        if (is_cross) {
            int pos = base + __popc(mx & ((1u << lane) - 1u));
            cross_v[pos] = vv;
            cross_f[pos] = vf;
        }
    }
}

__global__ void _k_split_joint_ee(
    const int32_t* __restrict__ ea_in,
    const int32_t* __restrict__ eb_in,
    int n,
    int ne,
    int32_t* __restrict__ cloth_a,
    int32_t* __restrict__ cloth_b,
    int32_t* __restrict__ cross_a,
    int32_t* __restrict__ cross_b,
    int32_t* __restrict__ counts
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool is_cloth = false, is_cross = false;
    int32_t va = 0, vb = 0;
    if (i < n) {
        va = ea_in[i];
        vb = eb_in[i];
        if (va < ne) {
            is_cloth = (vb < ne);
            is_cross = !is_cloth;
        }
    }
    uint32_t mc = __ballot_sync(0xffffffff, is_cloth);
    if (mc) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&counts[0], __popc(mc));
        base = __shfl_sync(0xffffffff, base, 0);
        if (is_cloth) {
            int pos = base + __popc(mc & ((1u << lane) - 1u));
            cloth_a[pos] = va;
            cloth_b[pos] = vb;
        }
    }
    uint32_t mx = __ballot_sync(0xffffffff, is_cross);
    if (mx) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&counts[1], __popc(mx));
        base = __shfl_sync(0xffffffff, base, 0);
        if (is_cross) {
            int pos = base + __popc(mx & ((1u << lane) - 1u));
            cross_a[pos] = va;
            cross_b[pos] = vb;
        }
    }
}

__global__ void _k_check_extra_filter_vt(
    const int64_t* __restrict__ keys,
    const int32_t* __restrict__ faces,
    int64_t n_keys,
    int64_t n_faces,
    int32_t* __restrict__ has_extra
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_keys && !(*has_extra)) {
        int64_t k = keys[i];
        int32_t v = (int32_t)(k / n_faces);
        int64_t f = k % n_faces;
        if (v != faces[3 * f] && v != faces[3 * f + 1] && v != faces[3 * f + 2]) {
            *has_extra = 1;
        }
    }
}

__global__ void _k_check_extra_filter_ee(
    const int64_t* __restrict__ keys,
    const int32_t* __restrict__ edges,
    int64_t n_keys,
    int64_t n_edges,
    int32_t* __restrict__ has_extra
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_keys && !(*has_extra)) {
        int64_t k = keys[i];
        int64_t e0 = k / n_edges;
        int64_t e1 = k % n_edges;
        int32_t a = edges[2 * e0], b = edges[2 * e0 + 1];
        int32_t c = edges[2 * e1], d = edges[2 * e1 + 1];
        if (a != c && a != d && b != c && b != d) {
            *has_extra = 1;
        }
    }
}

__global__ void _k_filter_row_offsets(
    const int64_t* __restrict__ keys,
    int64_t n_keys,
    int64_t n_prim,
    int rows,
    int32_t* __restrict__ offsets
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r <= rows) {
        int64_t target = (int64_t)r * n_prim;
        int64_t lo = 0, hi = n_keys;
        while (lo < hi) {
            int64_t mid = (lo + hi) >> 1;
            if (keys[mid] < target) lo = mid + 1;
            else hi = mid;
        }
        offsets[r] = (int32_t)lo;
    }
}

} // anonymous namespace

extern "C" {

size_t cub_sort_i32_temp_bytes(int n, int begin_bit, int end_bit) {
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs<int32_t, int32_t>(
        nullptr, temp_bytes, nullptr, nullptr, nullptr, nullptr, n, begin_bit, end_bit);
    return temp_bytes;
}

int cub_sort_i32(void* temp, size_t temp_bytes,
                 const int32_t* keys_in, int32_t* keys_out,
                 const int32_t* vals_in, int32_t* vals_out,
                 int n, int begin_bit, int end_bit, uintptr_t stream) {
    return (int)cub::DeviceRadixSort::SortPairs<int32_t, int32_t>(
        temp, temp_bytes, keys_in, keys_out, vals_in, vals_out, n,
        begin_bit, end_bit, (cudaStream_t)stream);
}

size_t cub_inclusive_sum_i32_temp_bytes(int n) {
    size_t temp_bytes = 0;
    cub::DeviceScan::InclusiveSum<const int32_t*, int32_t*>(
        nullptr, temp_bytes, nullptr, nullptr, n);
    return temp_bytes;
}

int cub_inclusive_sum_i32(void* temp, size_t temp_bytes,
                          const int32_t* d_in, int32_t* d_out,
                          int n, uintptr_t stream) {
    return (int)cub::DeviceScan::InclusiveSum(
        temp, temp_bytes, d_in, d_out, n, (cudaStream_t)stream);
}

size_t cub_inclusive_sum_i32_to_i64_temp_bytes(int n) {
    size_t temp_bytes = 0;
    cub::DeviceScan::InclusiveSum<const int32_t*, int64_t*>(
        nullptr, temp_bytes, nullptr, nullptr, n);
    return temp_bytes;
}

int cub_inclusive_sum_i32_to_i64(void* temp, size_t temp_bytes,
                                 const int32_t* d_in, int64_t* d_out,
                                 int n, uintptr_t stream) {
    return (int)cub::DeviceScan::InclusiveSum(
        temp, temp_bytes, d_in, d_out, n, (cudaStream_t)stream);
}

size_t cub_max_i32_temp_bytes(int n) {
    size_t temp_bytes = 0;
    cub::DeviceReduce::Max<const int32_t*, int32_t*>(
        nullptr, temp_bytes, nullptr, nullptr, n);
    return temp_bytes;
}

int cub_max_i32(void* temp, size_t temp_bytes,
                const int32_t* d_in, int32_t* d_out,
                int n, uintptr_t stream) {
    return (int)cub::DeviceReduce::Max(
        temp, temp_bytes, d_in, d_out, n, (cudaStream_t)stream);
}

void cu_fill_i32(int32_t* dst, int n, int32_t val, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_fill_i32<<<blocks, 256, 0, (cudaStream_t)stream>>>(dst, n, val);
}

void cu_arange_i32(int32_t* dst, int n, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_arange_i32<<<blocks, 256, 0, (cudaStream_t)stream>>>(dst, n);
}

void cu_clamp_max_i32(const int32_t* src, int32_t* dst, int n, int32_t limit, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_clamp_max_i32<<<blocks, 256, 0, (cudaStream_t)stream>>>(src, dst, n, limit);
}

void cu_set_summary_i64(int64_t* summary, const int64_t* vt_total, const int32_t* vt_max,
                        const int64_t* ee_total, const int32_t* ee_max, uintptr_t stream) {
    _k_set_summary_i64<<<1, 1, 0, (cudaStream_t)stream>>>(summary, vt_total, vt_max, ee_total, ee_max);
}

void cu_reset_step_status(int32_t* status, int32_t* prepare_pending, int32_t* finish_flag,
                          int32_t* condition, int32_t limit, int32_t do_finish, int32_t first_step,
                          uintptr_t stream) {
    _k_reset_step_status<<<1, 1, 0, (cudaStream_t)stream>>>(
        status, prepare_pending, finish_flag, condition, limit, do_finish, first_step);
}

void cu_scatter_vec3_i64(float* dst, const int64_t* idx, const float* vals, int n_pins, uintptr_t stream) {
    if (n_pins <= 0) return;
    int blocks = (n_pins + 255) / 256;
    _k_scatter_vec3_i64<<<blocks, 256, 0, (cudaStream_t)stream>>>(dst, idx, vals, n_pins);
}

void cu_add_constrain_vec3(const float* a, const float* b, float* out, int n_verts,
                           const int64_t* pin_idx, const float* pin_vals, int n_pins, uintptr_t stream) {
    int n_floats = n_verts * 3;
    if (n_floats > 0) {
        int blocks = (n_floats + 255) / 256;
        _k_add_vec3<<<blocks, 256, 0, (cudaStream_t)stream>>>(a, b, out, n_floats);
    }
    if (n_pins > 0) {
        int pblocks = (n_pins + 255) / 256;
        _k_scatter_vec3_i64<<<pblocks, 256, 0, (cudaStream_t)stream>>>(out, pin_idx, pin_vals, n_pins);
    }
}

void cu_gather_vec3_i32(const float* src, const int32_t* idx, float* dst, int n, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_gather_vec3_i32<<<blocks, 256, 0, (cudaStream_t)stream>>>(src, idx, dst, n);
}

void cu_gather_vec3_i64(const float* src, const int64_t* idx, float* dst, int n, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_gather_vec3_i64<<<blocks, 256, 0, (cudaStream_t)stream>>>(src, idx, dst, n);
}

void cu_gather_i32(const int32_t* table, const int32_t* idx, int32_t* out, int n, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_gather_i32<<<blocks, 256, 0, (cudaStream_t)stream>>>(table, idx, out, n);
}

void cu_skin_eval(const float* cloth, const int64_t* skin_tets, const float* skin_weights,
                  float* out, int n_skin, uintptr_t stream) {
    if (n_skin <= 0) return;
    int blocks = (n_skin + 255) / 256;
    _k_skin_eval<<<blocks, 256, 0, (cudaStream_t)stream>>>(cloth, skin_tets, skin_weights, out, n_skin);
}

void cu_invert_i32(const int32_t* src, int32_t* dst, uintptr_t stream) {
    _k_invert_i32<<<1, 1, 0, (cudaStream_t)stream>>>(src, dst);
}

void cu_lerp_f32(const float* a, const float* b, float t, float* out, int n, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_lerp_f32<<<blocks, 256, 0, (cudaStream_t)stream>>>(a, b, t, out, n);
}

void cu_clamp_max_f32(const float* src, float* dst, int n, float hi, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_clamp_max_f32<<<blocks, 256, 0, (cudaStream_t)stream>>>(src, dst, n, hi);
}

void cu_sub_div_f32(const float* a, const float* b, float inv_dt, float* out, int n, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_sub_div_f32<<<blocks, 256, 0, (cudaStream_t)stream>>>(a, b, inv_dt, out, n);
}

void cu_sum_rows_f32(const float* src, float* dst, int rows, int cols, uintptr_t stream) {
    if (rows <= 0) return;
    _k_sum_rows_f32<<<rows, 256, 0, (cudaStream_t)stream>>>(src, dst, rows, cols);
}

void cu_sum_f32(const float* src, float* dst, int n, uintptr_t stream) {
    cudaMemsetAsync(dst, 0, sizeof(float), (cudaStream_t)stream);
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    if (blocks > 256) blocks = 256;
    _k_sum_f32_atomic<<<blocks, 256, 0, (cudaStream_t)stream>>>(src, dst, n);
}

void cu_rotate_y_offset_f32(const float* src, float* dst, int n, float c, float s,
                            float ox, float oy, float oz, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_rotate_y_offset_f32<<<blocks, 256, 0, (cudaStream_t)stream>>>(src, dst, n, c, s, ox, oy, oz);
}

void cu_twist_pins_f32(const float* init, const float* signs, float* dst, int n, float angle_base, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_twist_pins_f32<<<blocks, 256, 0, (cudaStream_t)stream>>>(init, signs, dst, n, angle_base);
}

void cu_where_body_moved_f32(const uint8_t* surface_mask, float* body_out, const float* body_proposal,
                             const float* body_prev, int n_body, int32_t* moved_out, uintptr_t stream) {
    cudaMemsetAsync(moved_out, 0, sizeof(int32_t), (cudaStream_t)stream);
    if (n_body <= 0) return;
    int blocks = (n_body + 255) / 256;
    _k_where_body_moved_f32<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        surface_mask, body_out, body_proposal, body_prev, n_body, moved_out);
}

void cu_grid_centers_extent(const float* X, const int32_t* prims, float* centers,
                            int32_t* max_ext_i32, int n, int k, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    if (k == 3) {
        _k_grid_centers_extent<3><<<blocks, 256, 0, (cudaStream_t)stream>>>(X, prims, centers, max_ext_i32, n);
    } else {
        _k_grid_centers_extent<2><<<blocks, 256, 0, (cudaStream_t)stream>>>(X, prims, centers, max_ext_i32, n);
    }
}

void cu_grid_keys_hist_rank(const float* centers, const int32_t* max_ext_i32,
                            int32_t* keys, int32_t* counts, int32_t* ranks,
                            float* cell_out, float radius, int n, int pair_margin, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_grid_keys_hist_rank<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        centers, max_ext_i32, keys, counts, ranks, cell_out, radius, n, pair_margin);
}

void cu_pack_primitives_aabb(const float* X, const int32_t* prims,
                             const int32_t* keys, const int32_t* ranks, const int32_t* offsets,
                             int32_t* order, void* prim_data, void* aabb_v0,
                             int n, int k, int scatter, uintptr_t stream) {
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    float4* pd = (float4*)prim_data;
    uint4* av = (uint4*)aabb_v0;
    if (k == 3) {
        if (scatter) {
            _k_pack_primitives_aabb<3, true><<<blocks, 256, 0, (cudaStream_t)stream>>>(
                X, prims, keys, ranks, offsets, order, pd, av, n);
        } else {
            _k_pack_primitives_aabb<3, false><<<blocks, 256, 0, (cudaStream_t)stream>>>(
                X, prims, keys, ranks, offsets, order, pd, av, n);
        }
    } else {
        if (scatter) {
            _k_pack_primitives_aabb<2, true><<<blocks, 256, 0, (cudaStream_t)stream>>>(
                X, prims, keys, ranks, offsets, order, pd, av, n);
        } else {
            _k_pack_primitives_aabb<2, false><<<blocks, 256, 0, (cudaStream_t)stream>>>(
                X, prims, keys, ranks, offsets, order, pd, av, n);
        }
    }
}

void cu_query_contacts(
    const float* X, const int32_t* order, const int32_t* keys, const int32_t* offsets,
    const void* prim_data, const void* aabb_v0,
    const int64_t* filters, const int32_t* filter_offsets,
    int32_t* targets, int32_t* counts, const float* cell_ptr,
    float radius, float epsilon, int n, int rows, int cap,
    int is_vt, int use_filter, int skip_nv, uintptr_t stream
) {
    if (rows <= 0) return;
    int blocks = (rows + 3) / 4;
    const float4* pd = (const float4*)prim_data;
    const uint4* av = (const uint4*)aabb_v0;
    cudaStream_t s = (cudaStream_t)stream;
    int mode = (is_vt ? 4 : 0) | (use_filter ? 2 : 0) | (skip_nv > 0 ? 1 : 0);
    switch (mode) {
        case 0: _k_query_contacts<false, false, false><<<blocks, 128, 0, s>>>(X, order, keys, offsets, pd, av, filters, filter_offsets, targets, counts, cell_ptr, radius, epsilon, n, rows, cap, skip_nv); break;
        case 1: _k_query_contacts<false, false, true> <<<blocks, 128, 0, s>>>(X, order, keys, offsets, pd, av, filters, filter_offsets, targets, counts, cell_ptr, radius, epsilon, n, rows, cap, skip_nv); break;
        case 2: _k_query_contacts<false, true,  false><<<blocks, 128, 0, s>>>(X, order, keys, offsets, pd, av, filters, filter_offsets, targets, counts, cell_ptr, radius, epsilon, n, rows, cap, skip_nv); break;
        case 3: _k_query_contacts<false, true,  true> <<<blocks, 128, 0, s>>>(X, order, keys, offsets, pd, av, filters, filter_offsets, targets, counts, cell_ptr, radius, epsilon, n, rows, cap, skip_nv); break;
        case 4: _k_query_contacts<true,  false, false><<<blocks, 128, 0, s>>>(X, order, keys, offsets, pd, av, filters, filter_offsets, targets, counts, cell_ptr, radius, epsilon, n, rows, cap, skip_nv); break;
        case 5: _k_query_contacts<true,  false, true> <<<blocks, 128, 0, s>>>(X, order, keys, offsets, pd, av, filters, filter_offsets, targets, counts, cell_ptr, radius, epsilon, n, rows, cap, skip_nv); break;
        case 6: _k_query_contacts<true,  true,  false><<<blocks, 128, 0, s>>>(X, order, keys, offsets, pd, av, filters, filter_offsets, targets, counts, cell_ptr, radius, epsilon, n, rows, cap, skip_nv); break;
        case 7: _k_query_contacts<true,  true,  true> <<<blocks, 128, 0, s>>>(X, order, keys, offsets, pd, av, filters, filter_offsets, targets, counts, cell_ptr, radius, epsilon, n, rows, cap, skip_nv); break;
    }
}

void cu_query_cross_edges(
    const float* X, const int32_t* src_edges, const int32_t* offsets,
    const void* prim_data, const void* aabb_v0,
    int32_t* targets, int32_t* counts, const float* cell_ptr,
    float radius, float epsilon, int n, int rows, int cap, uintptr_t stream
) {
    if (rows <= 0) return;
    int blocks = (rows + 3) / 4;
    _k_query_cross_edges<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        X, src_edges, offsets,
        (const float4*)prim_data, (const uint4*)aabb_v0,
        targets, counts, cell_ptr, radius, epsilon, n, rows, cap);
}

void cu_pack_contacts(const int32_t* counts, const int32_t* cached, const int64_t* offsets,
                      int32_t* out_src, int32_t* out_dst, int rows, int cap, int canonicalize, uintptr_t stream) {
    if (rows <= 0) return;
    int blocks = (rows + 3) / 4;
    if (canonicalize) {
        _k_pack_contacts<true><<<blocks, 128, 0, (cudaStream_t)stream>>>(
            counts, cached, offsets, out_src, out_dst, rows, cap);
    } else {
        _k_pack_contacts<false><<<blocks, 128, 0, (cudaStream_t)stream>>>(
            counts, cached, offsets, out_src, out_dst, rows, cap);
    }
}

void cu_filter_pairs_by_first_mask(const int32_t* a_in, const int32_t* b_in, const uint8_t* mask,
                                   int n, int32_t* a_out, int32_t* b_out, int32_t* count_out, uintptr_t stream) {
    cudaMemsetAsync(count_out, 0, sizeof(int32_t), (cudaStream_t)stream);
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_filter_pairs_by_first_mask<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        a_in, b_in, mask, n, a_out, b_out, count_out);
}

void cu_split_joint_vt(const int32_t* v_in, const int32_t* f_in, int n, int nv, int nf,
                       int32_t* cloth_v, int32_t* cloth_f, int32_t* cross_v, int32_t* cross_f,
                       int32_t* counts, uintptr_t stream) {
    cudaMemsetAsync(counts, 0, 2 * sizeof(int32_t), (cudaStream_t)stream);
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_split_joint_vt<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        v_in, f_in, n, nv, nf, cloth_v, cloth_f, cross_v, cross_f, counts);
}

void cu_split_joint_ee(const int32_t* ea_in, const int32_t* eb_in, int n, int ne,
                       int32_t* cloth_a, int32_t* cloth_b, int32_t* cross_a, int32_t* cross_b,
                       int32_t* counts, uintptr_t stream) {
    cudaMemsetAsync(counts, 0, 2 * sizeof(int32_t), (cudaStream_t)stream);
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    _k_split_joint_ee<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        ea_in, eb_in, n, ne, cloth_a, cloth_b, cross_a, cross_b, counts);
}

void cu_check_extra_filter(const int64_t* keys, const int32_t* prims, int64_t n_keys,
                           int64_t n_prim, int is_vt, int32_t* has_extra, uintptr_t stream) {
    cudaMemsetAsync(has_extra, 0, sizeof(int32_t), (cudaStream_t)stream);
    if (n_keys <= 0) return;
    int blocks = (int)((n_keys + 255) / 256);
    if (is_vt) {
        _k_check_extra_filter_vt<<<blocks, 256, 0, (cudaStream_t)stream>>>(keys, prims, n_keys, n_prim, has_extra);
    } else {
        _k_check_extra_filter_ee<<<blocks, 256, 0, (cudaStream_t)stream>>>(keys, prims, n_keys, n_prim, has_extra);
    }
}

__global__ void _k_copy_add_i64(const int64_t* __restrict__ src, int64_t* __restrict__ dst, int n, int64_t offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] + offset;
}

__global__ void _k_copy_add_i32(const int32_t* __restrict__ src, int32_t* __restrict__ dst, int n, int32_t offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] + offset;
}

__global__ void _k_check_nonfinite_f32(const float* __restrict__ src, int n, int32_t* __restrict__ bad_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (!isfinite(src[i])) {
            bad_flag[0] = 1;
        }
    }
}

__global__ void _k_check_episodes_nodes(
    const float* __restrict__ proposal,
    const int32_t* __restrict__ node_ids,
    int n_nodes,
    int32_t* __restrict__ ep_ok
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_nodes) {
        int base = i * 3;
        if (!isfinite(proposal[base]) || !isfinite(proposal[base + 1]) || !isfinite(proposal[base + 2])) {
            ep_ok[node_ids[i]] = 0;
        }
    }
}

__global__ void _k_check_episodes_scalars(
    const float* __restrict__ after,
    const float* __restrict__ log_scales,
    int n_ep,
    float tiny,
    int32_t* __restrict__ ep_ok
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ep) {
        if (!isfinite(after[e])) {
            ep_ok[e] = 0;
            return;
        }
        int base = e * 3;
        for (int c = 0; c < 3; ++c) {
            float s = expf(log_scales[base + c]);
            if (!isfinite(s) || s < tiny) {
                ep_ok[e] = 0;
                return;
            }
        }
    }
}

__global__ void _k_adamw_step_f32(
    float* __restrict__ p,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ g,
    int n,
    float lr,
    float wd,
    float b1,
    float b2,
    float inv_bc1,
    float inv_bc2,
    float eps,
    float grad_scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i] * grad_scale;
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float denom = sqrtf(vi * inv_bc2) + eps;
        float step_val = (mi * inv_bc1) / denom;
        float pi = p[i];
        p[i] = (wd != 0.0f ? pi * (1.0f - lr * wd) : pi) - lr * step_val;
    }
}

__global__ void _k_muon_pre_f32(
    float* __restrict__ buf,
    const float* __restrict__ g,
    float* __restrict__ u,
    int n,
    float momentum,
    int nesterov,
    float grad_scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i] * grad_scale;
        float bi = momentum * buf[i] + gi;
        buf[i] = bi;
        u[i] = nesterov ? (gi + momentum * bi) : bi;
    }
}

__global__ void _k_muon_apply_f32(
    float* __restrict__ p,
    const float* __restrict__ orth,
    int n,
    float lr,
    float wd,
    float step_scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float pi = p[i];
        p[i] = (wd != 0.0f ? pi * (1.0f - lr * wd) : pi) - step_scale * orth[i];
    }
}

__global__ void _k_count_bad_edges_f32(
    const float* __restrict__ pos,
    const int64_t* __restrict__ edges,
    const float* __restrict__ rest_len,
    int n_edges,
    float max_ratio,
    int32_t* __restrict__ bad_count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_edges) {
        int64_t a = edges[i * 2] * 3;
        int64_t b = edges[i * 2 + 1] * 3;
        float dx = pos[b] - pos[a];
        float dy = pos[b + 1] - pos[a + 1];
        float dz = pos[b + 2] - pos[a + 2];
        float len = sqrtf(dx * dx + dy * dy + dz * dz);
        float ratio = len / rest_len[i];
        if (ratio > max_ratio) {
            atomicAdd(bad_count, 1);
        }
    }
}

void cu_filter_row_offsets(const int64_t* keys, int64_t n_keys, int64_t n_prim,
                           int rows, int32_t* offsets, uintptr_t stream) {
    int n = rows + 1;
    int blocks = (n + 255) / 256;
    _k_filter_row_offsets<<<blocks, 256, 0, (cudaStream_t)stream>>>(keys, n_keys, n_prim, rows, offsets);
}

void cu_copy_add_i64(const int64_t* src, int64_t* dst, int n, int64_t offset, uintptr_t stream) {
    if (n <= 0) return;
    _k_copy_add_i64<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, dst, n, offset);
}

void cu_copy_add_i32(const int32_t* src, int32_t* dst, int n, int32_t offset, uintptr_t stream) {
    if (n <= 0) return;
    _k_copy_add_i32<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, dst, n, offset);
}

void cu_check_nonfinite_f32(const float* src, int n, int32_t* bad_flag, uintptr_t stream) {
    if (n <= 0) return;
    _k_check_nonfinite_f32<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, n, bad_flag);
}

void cu_check_episodes_ok(const float* proposal, const int32_t* node_ids, int n_nodes,
                          const float* after, const float* log_scales, int n_ep,
                          float tiny, int32_t* ep_ok, uintptr_t stream) {
    if (n_ep <= 0) return;
    _k_fill_i32<<<(n_ep + 255) / 256, 256, 0, (cudaStream_t)stream>>>(ep_ok, n_ep, 1);
    if (n_nodes > 0) {
        _k_check_episodes_nodes<<<(n_nodes + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
            proposal, node_ids, n_nodes, ep_ok);
    }
    _k_check_episodes_scalars<<<(n_ep + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        after, log_scales, n_ep, tiny, ep_ok);
}

void cu_adamw_step_f32(float* p, float* m, float* v, const float* g, int n,
                       float lr, float wd, float b1, float b2, float inv_bc1, float inv_bc2,
                       float eps, float grad_scale, uintptr_t stream) {
    if (n <= 0) return;
    _k_adamw_step_f32<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        p, m, v, g, n, lr, wd, b1, b2, inv_bc1, inv_bc2, eps, grad_scale);
}

void cu_muon_pre_f32(float* buf, const float* g, float* u, int n,
                     float momentum, int nesterov, float grad_scale, uintptr_t stream) {
    if (n <= 0) return;
    _k_muon_pre_f32<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        buf, g, u, n, momentum, nesterov, grad_scale);
}

void cu_muon_apply_f32(float* p, const float* orth, int n,
                       float lr, float wd, float step_scale, uintptr_t stream) {
    if (n <= 0) return;
    _k_muon_apply_f32<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        p, orth, n, lr, wd, step_scale);
}

__global__ void _k_csr_neighbor_mean_fwd(
    const float* __restrict__ values,
    const int64_t* __restrict__ neighbors,
    const int64_t* __restrict__ row_ptr,
    int n_verts,
    int cols,
    float* __restrict__ out
) {
    int v = blockIdx.x;
    if (v >= n_verts) return;
    int64_t start = row_ptr[v];
    int64_t end = row_ptr[v + 1];
    float inv = (end > start) ? (1.0f / (float)(end - start)) : 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float acc = 0.0f;
        for (int64_t e = start; e < end; ++e) {
            acc += values[neighbors[e] * (int64_t)cols + c];
        }
        out[(int64_t)v * cols + c] = acc * inv;
    }
}

__global__ void _k_csr_neighbor_mean_bwd_sym(
    const float* __restrict__ grad_out,
    const int64_t* __restrict__ neighbors,
    const int64_t* __restrict__ row_ptr,
    const float* __restrict__ inv_degree,
    int n_verts,
    int cols,
    float* __restrict__ grad_in
) {
    int u = blockIdx.x;
    if (u >= n_verts) return;
    int64_t start = row_ptr[u];
    int64_t end = row_ptr[u + 1];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float acc = 0.0f;
        for (int64_t e = start; e < end; ++e) {
            int64_t v = neighbors[e];
            acc += grad_out[v * (int64_t)cols + c] * inv_degree[v];
        }
        grad_in[(int64_t)u * cols + c] = acc;
    }
}

__global__ void _k_csr_neighbor_mean_bwd_atomic(
    const float* __restrict__ grad_out,
    const int64_t* __restrict__ neighbors,
    const int64_t* __restrict__ row_ptr,
    int n_verts,
    int cols,
    float* __restrict__ grad_in
) {
    int v = blockIdx.x;
    if (v >= n_verts) return;
    int64_t start = row_ptr[v];
    int64_t end = row_ptr[v + 1];
    if (end <= start) return;
    float inv = 1.0f / (float)(end - start);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float g = grad_out[(int64_t)v * cols + c] * inv;
        for (int64_t e = start; e < end; ++e) {
            atomicAdd(&grad_in[neighbors[e] * (int64_t)cols + c], g);
        }
    }
}

__global__ void _k_set_i64_scalar(int64_t* __restrict__ dst, int64_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) dst[0] = val;
}

void cu_count_bad_edges_f32(const float* pos, const int64_t* edges, const float* rest_len,
                            int n_edges, float max_ratio, int32_t* bad_count, uintptr_t stream) {
    cudaMemsetAsync(bad_count, 0, sizeof(int32_t), (cudaStream_t)stream);
    if (n_edges <= 0) return;
    _k_count_bad_edges_f32<<<(n_edges + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        pos, edges, rest_len, n_edges, max_ratio, bad_count);
}

void cu_csr_neighbor_mean_fwd(const float* values, const int64_t* neighbors, const int64_t* row_ptr,
                              int n_verts, int cols, float* out, uintptr_t stream) {
    if (n_verts <= 0 || cols <= 0) return;
    int threads = cols <= 32 ? 32 : (cols <= 64 ? 64 : (cols <= 96 ? 96 : (cols <= 128 ? 128 : 256)));
    _k_csr_neighbor_mean_fwd<<<n_verts, threads, 0, (cudaStream_t)stream>>>(
        values, neighbors, row_ptr, n_verts, cols, out);
}

void cu_csr_neighbor_mean_bwd(const float* grad_out, const int64_t* neighbors, const int64_t* row_ptr,
                              const float* inv_degree, int n_verts, int cols, int symmetric,
                              float* grad_in, uintptr_t stream) {
    if (n_verts <= 0 || cols <= 0) return;
    int threads = cols <= 32 ? 32 : (cols <= 64 ? 64 : (cols <= 96 ? 96 : (cols <= 128 ? 128 : 256)));
    if (symmetric) {
        _k_csr_neighbor_mean_bwd_sym<<<n_verts, threads, 0, (cudaStream_t)stream>>>(
            grad_out, neighbors, row_ptr, inv_degree, n_verts, cols, grad_in);
    } else {
        cudaMemsetAsync(grad_in, 0, (size_t)n_verts * (size_t)cols * sizeof(float), (cudaStream_t)stream);
        _k_csr_neighbor_mean_bwd_atomic<<<n_verts, threads, 0, (cudaStream_t)stream>>>(
            grad_out, neighbors, row_ptr, n_verts, cols, grad_in);
    }
}

void cu_set_i64_scalar(int64_t* dst, int64_t val, uintptr_t stream) {
    _k_set_i64_scalar<<<1, 1, 0, (cudaStream_t)stream>>>(dst, val);
}

} // extern "C"
"""

_JT_TO_NP_DTYPE = {
    "float32": np.float32,
    "float64": np.float64,
    "float16": np.float16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "bool": np.bool_,
}

_NP_TO_JT_DTYPE = {
    np.dtype(np.float32): jt.float32,
    np.dtype(np.float64): jt.float64,
    np.dtype(np.float16): jt.float16,
    np.dtype(np.int32): jt.int32,
    np.dtype(np.int64): jt.int64,
    np.dtype(np.uint8): jt.uint8,
    np.dtype(np.bool_): jt.bool,
}

_JT_TO_TL_DTYPE = {
    "float32": tl.float32,
    "float64": tl.float64,
    "float16": tl.float16,
    "int32": tl.int32,
    "int64": tl.int64,
    "uint8": tl.uint8,
    "bool": tl.uint8,
}


def _load_ext():
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD
    digest = hashlib.md5(_JT_EXT_HEADER.encode()).hexdigest()[:8]
    cops_dir = os.path.join(_jt_compiler.cache_path, "custom_ops", f"nedo_cuda_ext_{digest}")
    inc_dir = os.path.join(cops_dir, "inc")
    os.makedirs(inc_dir, exist_ok=True)
    hname = os.path.join(inc_dir, "nedo_cuda_helper.h")
    noop_h = os.path.join(cops_dir, "nedo_cuda_bridge_op.h")
    noop_cc = os.path.join(cops_dir, "nedo_cuda_bridge_op.cc")
    for path, content in ((hname, _JT_EXT_HEADER), (noop_h, _NOOP_H), (noop_cc, _NOOP_CC)):
        if not os.path.exists(path):
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf8") as handle:
                handle.write(content)
            os.replace(tmp, path)
    _EXT_MOD = _jt_compiler.compile_custom_ops(
        [hname, noop_h, noop_cc],
        return_module=True,
        gen_name_=f"nedo_cuda_ext_{digest}",
    )
    return _EXT_MOD


def _load_cub_lib():
    global _CUB_LIB
    if _CUB_LIB is not None:
        return _CUB_LIB
    arch = wp.get_device("cuda").arch
    digest = hashlib.md5(f"{arch}:{_CUB_CU_SRC}".encode()).hexdigest()[:10]
    out_dir = os.path.join(_jt_compiler.cache_path, "custom_ops")
    os.makedirs(out_dir, exist_ok=True)
    so_path = os.path.join(out_dir, f"libnedo_cub_ops_sm{arch}_{digest}.so")
    if not os.path.exists(so_path):
        cu_path = os.path.join(out_dir, f"nedo_cub_ops_sm{arch}_{digest}.{os.getpid()}.cu")
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        with open(cu_path, "w", encoding="utf8") as handle:
            handle.write(_CUB_CU_SRC)
        nvcc = _jt_compiler.nvcc_path
        try:
            subprocess.check_call([
                nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC",
                "-gencode", f"arch=compute_{arch},code=sm_{arch}",
                cu_path, "-o", tmp_so,
            ])
            os.replace(tmp_so, so_path)
        finally:
            if os.path.exists(cu_path):
                os.unlink(cu_path)
            if os.path.exists(tmp_so):
                os.unlink(tmp_so)
    lib = ctypes.CDLL(so_path)
    lib.cub_sort_i32_temp_bytes.restype = ctypes.c_size_t
    lib.cub_sort_i32_temp_bytes.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.cub_sort_i32.restype = ctypes.c_int
    lib.cub_sort_i32.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cub_inclusive_sum_i32_temp_bytes.restype = ctypes.c_size_t
    lib.cub_inclusive_sum_i32_temp_bytes.argtypes = [ctypes.c_int]
    lib.cub_inclusive_sum_i32.restype = ctypes.c_int
    lib.cub_inclusive_sum_i32.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cub_inclusive_sum_i32_to_i64_temp_bytes.restype = ctypes.c_size_t
    lib.cub_inclusive_sum_i32_to_i64_temp_bytes.argtypes = [ctypes.c_int]
    lib.cub_inclusive_sum_i32_to_i64.restype = ctypes.c_int
    lib.cub_inclusive_sum_i32_to_i64.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cub_max_i32_temp_bytes.restype = ctypes.c_size_t
    lib.cub_max_i32_temp_bytes.argtypes = [ctypes.c_int]
    lib.cub_max_i32.restype = ctypes.c_int
    lib.cub_max_i32.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_fill_i32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_uint64]
    lib.cu_arange_i32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cu_clamp_max_i32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_uint64]
    lib.cu_set_summary_i64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_reset_step_status.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.cu_scatter_vec3_i64.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cu_add_constrain_vec3.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_gather_vec3_i32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cu_gather_vec3_i64.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cu_gather_i32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cu_skin_eval.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_invert_i32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.cu_lerp_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cu_clamp_max_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_uint64]
    lib.cu_sub_div_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cu_sum_rows_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.cu_sum_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cu_rotate_y_offset_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.cu_twist_pins_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.cu_where_body_moved_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_grid_centers_extent.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_grid_keys_hist_rank.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_pack_primitives_aabb.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_query_contacts.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_query_cross_edges.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_pack_contacts.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.cu_filter_pairs_by_first_mask.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_split_joint_vt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_split_joint_ee.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_check_extra_filter.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_filter_row_offsets.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_copy_add_i64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_uint64,
    ]
    lib.cu_copy_add_i32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.cu_check_nonfinite_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_check_episodes_ok.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_adamw_step_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.cu_muon_pre_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.cu_muon_apply_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.cu_count_bad_edges_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_csr_neighbor_mean_fwd.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_csr_neighbor_mean_bwd.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.cu_set_i64_scalar.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64]
    _CUB_LIB = lib
    return lib


def _triton_current_stream(device=0):
    return wp.get_stream(f"cuda:{device}").cuda_stream


def init_cuda():
    """Initialize Jittor CUDA, Warp (aligned to stream 0), Triton stream hook, and CUB ops."""
    global _INITIALIZED, _DEFAULT_WARP_STREAM
    if _INITIALIZED:
        return
    if not jt.has_cuda:
        raise RuntimeError("NeDO requires a CUDA GPU")
    jt.flags.use_cuda = 1
    wp.init()
    dev = wp.get_device("cuda")
    _DEFAULT_WARP_STREAM = wp.Stream(dev, cuda_stream=0)
    wp.set_stream(_DEFAULT_WARP_STREAM, dev)
    triton.runtime.driver.active.get_current_stream = _triton_current_stream
    _load_ext()
    _load_cub_lib()
    _INITIALIZED = True


def default_warp_stream():
    if not _INITIALIZED:
        init_cuda()
    return _DEFAULT_WARP_STREAM


def current_stream_ptr() -> int:
    if not _INITIALIZED:
        init_cuda()
    return wp.get_stream("cuda").cuda_stream


def cub_lib():
    if not _INITIALIZED:
        init_cuda()
    return _CUB_LIB


def cuda_ptr(var: jt.Var) -> int:
    if not _INITIALIZED:
        init_cuda()
    return _EXT_MOD.cuda_ptr(var)


_DTYPE_OBJ_TO_NAME = {
    jt.float32: "float32",
    jt.float64: "float64",
    jt.float16: "float16",
    jt.int32: "int32",
    jt.int64: "int64",
    jt.uint8: "uint8",
    jt.bool: "bool",
    np.float32: "float32",
    np.float64: "float64",
    np.float16: "float16",
    np.int32: "int32",
    np.int64: "int64",
    np.uint8: "uint8",
    np.bool_: "bool",
    np.dtype(np.float32): "float32",
    np.dtype(np.float64): "float64",
    np.dtype(np.float16): "float16",
    np.dtype(np.int32): "int32",
    np.dtype(np.int64): "int64",
    np.dtype(np.uint8): "uint8",
    np.dtype(np.bool_): "bool",
}


def _dtype_name(dtype) -> str:
    if dtype is None:
        return "float32"
    if isinstance(dtype, str) and dtype in _JT_TO_NP_DTYPE:
        return dtype
    s = str(dtype)
    if s in _JT_TO_NP_DTYPE:
        return s
    name = _DTYPE_OBJ_TO_NAME.get(dtype)
    if name is not None:
        return name
    raise ValueError(f"Unsupported dtype: {dtype!r}")


def _normalize_dtype(dtype):
    return _dtype_name(dtype)


def empty_gpu(shape, dtype=jt.float32) -> jt.Var:
    if not _INITIALIZED:
        init_cuda()
    if isinstance(shape, int):
        shape = (shape,)
    return _EXT_MOD.empty_gpu(tuple(int(d) for d in shape), _normalize_dtype(dtype))


def empty_like_gpu(var: jt.Var, dtype=None) -> jt.Var:
    return empty_gpu(tuple(var.shape), var.dtype if dtype is None else dtype)


def zeros_gpu(shape, dtype=jt.float32, stream: int | None = None) -> jt.Var:
    out = empty_gpu(shape, dtype)
    if out.numel() > 0:
        s = current_stream_ptr() if stream is None else stream
        _EXT_MOD.cuda_memset_async(cuda_ptr(out), 0, out.nbytes, s)
    return out


def zeros_like_gpu(var: jt.Var, dtype=None, stream: int | None = None) -> jt.Var:
    return zeros_gpu(tuple(var.shape), var.dtype if dtype is None else dtype, stream=stream)


def zero_async(var: jt.Var, stream: int | None = None):
    if var.numel() > 0:
        s = current_stream_ptr() if stream is None else stream
        _EXT_MOD.cuda_memset_async(cuda_ptr(var), 0, var.nbytes, s)


def copy_d2d(dst: jt.Var, src: jt.Var, *, nbytes: int | None = None,
             dst_offset_bytes: int = 0, src_offset_bytes: int = 0, stream: int | None = None):
    nb = src.nbytes if nbytes is None else int(nbytes)
    if nb > 0:
        s = current_stream_ptr() if stream is None else stream
        _EXT_MOD.cuda_memcpy_d2d(cuda_ptr(dst) + dst_offset_bytes, cuda_ptr(src) + src_offset_bytes, nb, s)


def clone_gpu(var: jt.Var, stream: int | None = None) -> jt.Var:
    out = empty_gpu(tuple(var.shape), var.dtype)
    if var.numel() > 0:
        copy_d2d(out, var, stream=stream)
    return out


def from_numpy_gpu(array, dtype=None, stream: int | None = None) -> jt.Var:
    if not _INITIALIZED:
        init_cuda()
    if dtype is not None:
        dtype_str = _dtype_name(dtype)
        np_dtype = _JT_TO_NP_DTYPE[dtype_str]
        arr = np.ascontiguousarray(array, dtype=np_dtype)
    else:
        arr = np.ascontiguousarray(array)
        dtype_str = _dtype_name(arr.dtype)
    out = empty_gpu(arr.shape, dtype_str)
    if arr.nbytes > 0:
        s = current_stream_ptr() if stream is None else stream
        _EXT_MOD.cuda_memcpy_h2d(cuda_ptr(out), int(arr.ctypes.data), arr.nbytes, s)
        # Synchronize stream so caller's temporary host buffer can be freed safely.
        _EXT_MOD.cuda_stream_sync(s)
    return out


def to_numpy_gpu(var: jt.Var, stream: int | None = None) -> np.ndarray:
    """Copy a GPU Jittor Var to a NumPy array WITHOUT migrating the Var to CPU."""
    if not _INITIALIZED:
        init_cuda()
    np_dtype = _JT_TO_NP_DTYPE[str(var.dtype)]
    shape = tuple(int(d) for d in var.shape)
    out = np.empty(shape, dtype=np_dtype)
    if out.nbytes > 0:
        s = current_stream_ptr() if stream is None else stream
        _EXT_MOD.cuda_memcpy_d2h(int(out.ctypes.data), cuda_ptr(var), out.nbytes, s)
        _EXT_MOD.cuda_stream_sync(s)
    return out


def to_list_gpu(var: jt.Var, stream: int | None = None):
    return to_numpy_gpu(var, stream=stream).tolist()


def item_gpu(var: jt.Var, stream: int | None = None):
    return to_numpy_gpu(var, stream=stream).item()


def cuda_sync():
    if not _INITIALIZED:
        init_cuda()
    _EXT_MOD.cuda_sync()


def cuda_stream_sync(stream: int | None = None):
    if not _INITIALIZED:
        init_cuda()
    s = current_stream_ptr() if stream is None else stream
    _EXT_MOD.cuda_stream_sync(s)


def fill_i32(var: jt.Var, value: int, *, index: int | None = None, stream: int | None = None):
    s = current_stream_ptr() if stream is None else stream
    if index is None:
        if var.numel() > 0:
            cub_lib().cu_fill_i32(cuda_ptr(var), int(var.numel()), int(value), s)
    else:
        cub_lib().cu_fill_i32(cuda_ptr(var) + int(index) * 4, 1, int(value), s)


def arange_i32_gpu(n: int, out: jt.Var | None = None, stream: int | None = None) -> jt.Var:
    if out is None:
        out = empty_gpu((n,), jt.int32)
    if n > 0:
        s = current_stream_ptr() if stream is None else stream
        cub_lib().cu_arange_i32(cuda_ptr(out), int(n), s)
    return out


class PinnedBuffer:
    """Page-locked host memory exposed as a NumPy ndarray for async D2H recording."""

    def __init__(self, shape, dtype=np.float32):
        init_cuda()
        self.shape = tuple(int(d) for d in shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize
        self.ptr = _EXT_MOD.alloc_pinned(self.nbytes) if self.nbytes > 0 else 0
        self._free_fn = _EXT_MOD.free_pinned
        if self.nbytes > 0:
            buf = (ctypes.c_uint8 * self.nbytes).from_address(self.ptr)
            self.array = np.frombuffer(buf, dtype=self.dtype).reshape(self.shape)
        else:
            self.array = np.empty(self.shape, dtype=self.dtype)

    def copy_from_gpu(self, index: int, src: jt.Var, stream: int | None = None):
        if src.nbytes == 0:
            return
        s = current_stream_ptr() if stream is None else stream
        row_bytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        _EXT_MOD.cuda_memcpy_d2h(self.ptr + index * row_bytes, cuda_ptr(src), src.nbytes, s)

    def copy_full_sync(self, src: jt.Var, stream: int | None = None) -> np.ndarray:
        if src.nbytes > 0:
            s = current_stream_ptr() if stream is None else stream
            _EXT_MOD.cuda_memcpy_d2h(self.ptr, cuda_ptr(src), src.nbytes, s)
            _EXT_MOD.cuda_stream_sync(s)
        return self.array

    def __del__(self):
        try:
            ptr = self.__dict__.get("ptr", 0)
            free_fn = self.__dict__.get("_free_fn", None)
            if ptr and free_fn is not None:
                free_fn(ptr)
                self.ptr = 0
        except Exception:
            pass


class TritonTensor:
    """Zero-copy pointer+dtype handle accepted directly by Triton JIT kernels."""

    __slots__ = ("_ptr", "dtype")

    def __init__(self, ptr: int, dtype):
        self._ptr = int(ptr)
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self._ptr


def to_triton(var, dtype=None, byte_offset: int = 0) -> TritonTensor:
    if isinstance(var, TritonTensor):
        if byte_offset == 0 and dtype is None:
            return var
        return TritonTensor(var._ptr + byte_offset, var.dtype if dtype is None else dtype)
    ptr = cuda_ptr(var) + byte_offset
    tl_dtype = _JT_TO_TL_DTYPE[str(var.dtype)] if dtype is None else dtype
    return TritonTensor(ptr, tl_dtype)
