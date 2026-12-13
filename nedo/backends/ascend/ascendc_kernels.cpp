// Ascend C (dav-c220-vec / Ascend910B) custom device kernels for scatter_min and body candidate reduction.
// Build on Ascend host via: python scripts/build_ascend_kernels.py

#include "kernel_operator.h"
#include <cstdint>

namespace {

__aicore__ inline float fmax_dev(float a, float b) { return a > b ? a : b; }
__aicore__ inline float fmin_dev(float a, float b) { return a < b ? a : b; }

__aicore__ inline void pt_seg_d2(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz,
    float& cx, float& cy, float& cz, float& d2
) {
    float ex = bx - ax, ey = by - ay, ez = bz - az;
    float l2 = ex * ex + ey * ey + ez * ez;
    float t = 0.0f;
    if (l2 > 0.0f) {
        float dot = (px - ax) * ex + (py - ay) * ey + (pz - az) * ez;
        t = fmin_dev(fmax_dev(dot / fmax_dev(l2, 1.0e-30f), 0.0f), 1.0f);
    }
    cx = ax + t * ex; cy = ay + t * ey; cz = az + t * ez;
    float dx = px - cx, dy = py - cy, dz = pz - cz;
    d2 = dx * dx + dy * dy + dz * dz;
}

__aicore__ inline float tri_pt_dist_sq(
    float ax, float ay, float az,
    float bx, float by, float bz,
    float cx, float cy, float cz,
    float px, float py, float pz
) {
    float abx = bx - ax, aby = by - ay, abz = bz - az;
    float acx = cx - ax, acy = cy - ay, acz = cz - az;
    float nx = aby * acz - abz * acy;
    float ny = abz * acx - abx * acz;
    float nz = abx * acy - aby * acx;
    float area_sq = nx * nx + ny * ny + nz * nz;
    float safe_area = fmax_dev(area_sq, 1.0e-30f);
    float pax = px - ax, pay = py - ay, paz = pz - az;

    float c1x = pay * acz - paz * acy, c1y = paz * acx - pax * acz, c1z = pax * acy - pay * acx;
    float c2x = aby * paz - abz * pay, c2y = abz * pax - abx * paz, c2z = abx * pay - aby * pax;
    float v = (c1x * nx + c1y * ny + c1z * nz) / safe_area;
    float w = (c2x * nx + c2y * ny + c2z * nz) / safe_area;
    float u = 1.0f - v - w;
    if (area_sq > 0.0f && u >= 0.0f && v >= 0.0f && w >= 0.0f) {
        float qx = ax + v * abx + w * acx;
        float qy = ay + v * aby + w * acy;
        float qz = az + v * abz + w * acz;
        float dx = px - qx, dy = py - qy, dz = pz - qz;
        return dx * dx + dy * dy + dz * dz;
    }
    float best_d = pax * pax + pay * pay + paz * paz;
    float sx, sy, sz, sd2;
    pt_seg_d2(px, py, pz, ax, ay, az, bx, by, bz, sx, sy, sz, sd2);
    if (sd2 < best_d) best_d = sd2;
    pt_seg_d2(px, py, pz, bx, by, bz, cx, cy, cz, sx, sy, sz, sd2);
    if (sd2 < best_d) best_d = sd2;
    pt_seg_d2(px, py, pz, cx, cy, cz, ax, ay, az, sx, sy, sz, sd2);
    if (sd2 < best_d) best_d = sd2;
    return best_d;
}

} // namespace

extern "C" __global__ __aicore__ void nedo_scatter_min_kernel(
    GM_ADDR idx_gm, GM_ADDR src_gm, int32_t n_src, GM_ADDR out_gm, int32_t n_out, float init_val
) {
    int32_t blk = AscendC::GetBlockIdx();
    int32_t n_blk = AscendC::GetBlockNum();
    __gm__ const int32_t* idx = reinterpret_cast<__gm__ const int32_t*>(idx_gm);
    __gm__ const float* src = reinterpret_cast<__gm__ const float*>(src_gm);
    __gm__ float* out = reinterpret_cast<__gm__ float*>(out_gm);

    // Partition destination range [r0, r1) across AI Vector Cores -> zero cross-core write contention.
    int32_t chunk = (n_out + n_blk - 1) / n_blk;
    int32_t r0 = blk * chunk;
    int32_t r1 = r0 + chunk < n_out ? r0 + chunk : n_out;
    if (r0 >= r1) return;

    for (int32_t r = r0; r < r1; ++r) {
        out[r] = init_val;
    }
    for (int32_t i = 0; i < n_src; ++i) {
        int32_t dst = idx[i];
        if (dst >= r0 && dst < r1) {
            float v = src[i];
            if (v < out[dst]) out[dst] = v;
        }
    }
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
        AscendC::GlobalTensor<float>()
    );
}

extern "C" __global__ __aicore__ void nedo_body_reduce_kernel(
    GM_ADDR pts_gm, GM_ADDR q_gm, GM_ADDR tri_gm,
    GM_ADDR pa_gm, GM_ADDR pb_gm, GM_ADDR pc_gm,
    GM_ADDR tlo_gm, GM_ADDR thi_gm, GM_ADDR ref_gm,
    GM_ADDR bd2_gm, GM_ADDR bface_gm,
    int32_t n_cand, int32_t n_pts,
    GM_ADDR out_d2_gm, GM_ADDR out_face_gm
) {
    int32_t blk = AscendC::GetBlockIdx();
    int32_t n_blk = AscendC::GetBlockNum();
    int32_t chunk = (n_pts + n_blk - 1) / n_blk;
    int32_t q0 = blk * chunk;
    int32_t q1 = q0 + chunk < n_pts ? q0 + chunk : n_pts;
    if (q0 >= q1) return;

    __gm__ const float* pts = reinterpret_cast<__gm__ const float*>(pts_gm);
    __gm__ const int32_t* q_idx = reinterpret_cast<__gm__ const int32_t*>(q_gm);
    __gm__ const int32_t* tri_idx = reinterpret_cast<__gm__ const int32_t*>(tri_gm);
    __gm__ const float* pa = reinterpret_cast<__gm__ const float*>(pa_gm);
    __gm__ const float* pb = reinterpret_cast<__gm__ const float*>(pb_gm);
    __gm__ const float* pc = reinterpret_cast<__gm__ const float*>(pc_gm);
    __gm__ const float* tlo = reinterpret_cast<__gm__ const float*>(tlo_gm);
    __gm__ const float* thi = reinterpret_cast<__gm__ const float*>(thi_gm);
    __gm__ const float* ref_d2 = reinterpret_cast<__gm__ const float*>(ref_gm);
    __gm__ const float* bd2 = reinterpret_cast<__gm__ const float*>(bd2_gm);
    __gm__ const int32_t* bface = reinterpret_cast<__gm__ const int32_t*>(bface_gm);
    __gm__ float* out_d2 = reinterpret_cast<__gm__ float*>(out_d2_gm);
    __gm__ int32_t* out_face = reinterpret_cast<__gm__ int32_t*>(out_face_gm);

    for (int32_t q = q0; q < q1; ++q) {
        out_d2[q] = 1.0e32f;
        out_face[q] = 2147483647;
    }
    for (int32_t i = 0; i < n_cand; ++i) {
        int32_t q = q_idx[i];
        if (q < q0 || q >= q1) continue;
        int32_t t = tri_idx[i];
        float px = pts[q * 3], py = pts[q * 3 + 1], pz = pts[q * 3 + 2];
        float dx = fmax_dev(0.0f, fmax_dev(tlo[t * 3] - px, px - thi[t * 3]));
        float dy = fmax_dev(0.0f, fmax_dev(tlo[t * 3 + 1] - py, py - thi[t * 3 + 1]));
        float dz = fmax_dev(0.0f, fmax_dev(tlo[t * 3 + 2] - pz, pz - thi[t * 3 + 2]));
        if (dx * dx + dy * dy + dz * dz > ref_d2[q]) continue;
        float d2 = tri_pt_dist_sq(
            pa[t * 3], pa[t * 3 + 1], pa[t * 3 + 2],
            pb[t * 3], pb[t * 3 + 1], pb[t * 3 + 2],
            pc[t * 3], pc[t * 3 + 1], pc[t * 3 + 2],
            px, py, pz
        );
        float cur = out_d2[q];
        if (d2 < cur) {
            out_d2[q] = d2;
            out_face[q] = t;
        } else if (d2 <= cur * (1.0f + 1.0e-6f) + 1.0e-12f && t < out_face[q]) {
            out_face[q] = t;
        }
    }
    for (int32_t q = q0; q < q1; ++q) {
        float md2 = out_d2[q];
        int32_t wf = out_face[q];
        bool imp = (md2 < 1.0e30f) && (bface[q] < 0 || md2 < bd2[q]) && (wf < 2147483647);
        if (!imp) {
            out_d2[q] = bd2[q];
            out_face[q] = bface[q];
        }
    }
}

extern "C" int nedo_ascendc_scatter_min_f32(
    void* stream, const int32_t* idx, const float* src, int32_t n_src, float* out, int32_t n_out, float init_val
) {
    uint32_t block_dim = 24;
    nedo_scatter_min_kernel<<<block_dim, nullptr, stream>>>(
        (uint8_t*)idx, (uint8_t*)src, n_src, (uint8_t*)out, n_out, init_val
    );
    return 0;
}

extern "C" int nedo_ascendc_body_reduce(
    void* stream, const float* pts, const int32_t* q_idx, const int32_t* tri_idx,
    const float* pa, const float* pb, const float* pc,
    const float* tri_lo, const float* tri_hi, const float* ref_d2,
    const float* best_d2_in, const int32_t* best_face_in,
    int32_t n_cand, int32_t n_pts, float* out_d2, int32_t* out_face
) {
    uint32_t block_dim = 24;
    nedo_body_reduce_kernel<<<block_dim, nullptr, stream>>>(
        (uint8_t*)pts, (uint8_t*)q_idx, (uint8_t*)tri_idx,
        (uint8_t*)pa, (uint8_t*)pb, (uint8_t*)pc,
        (uint8_t*)tri_lo, (uint8_t*)tri_hi, (uint8_t*)ref_d2,
        (uint8_t*)best_d2_in, (uint8_t*)best_face_in,
        n_cand, n_pts, (uint8_t*)out_d2, (uint8_t*)out_face
    );
    return 0;
}
