# Warp-size-agnostic SIMT kernels via jt.code (compatible with MUSA S4000 warpSize=128 and CUDA warpSize=32).

import jittor as jt
import numpy as np

_PROBE_STATE: bool | None = None

_COMMON_DEVICE_HELPERS = r"""
struct Vec3 {
    float x, y, z;
};

__device__ __forceinline__ Vec3 make_v3(float x, float y, float z) {
    Vec3 r = {x, y, z};
    return r;
}
__device__ __forceinline__ Vec3 load_v3(const float* p, int idx) {
    int o = idx * 3;
    Vec3 r = {p[o], p[o + 1], p[o + 2]};
    return r;
}
__device__ __forceinline__ Vec3 v3_add(Vec3 a, Vec3 b) { return make_v3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ Vec3 v3_sub(Vec3 a, Vec3 b) { return make_v3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ Vec3 v3_neg(Vec3 a) { return make_v3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ Vec3 v3_scale(Vec3 a, float s) { return make_v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float v3_norm_sq(Vec3 a) { return v3_dot(a, a); }
__device__ __forceinline__ float v3_norm(Vec3 a) { return sqrtf(v3_norm_sq(a)); }
__device__ __forceinline__ Vec3 v3_cross(Vec3 a, Vec3 b) {
    return make_v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float v3_max_abs(Vec3 a) {
    return fmaxf(fabsf(a.x), fmaxf(fabsf(a.y), fabsf(a.z)));
}
__device__ __forceinline__ Vec3 v3_min(Vec3 a, Vec3 b) {
    return make_v3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}
__device__ __forceinline__ Vec3 v3_max(Vec3 a, Vec3 b) {
    return make_v3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}
__device__ __forceinline__ void atomic_add_v3(float* dst, int idx, Vec3 v) {
    int o = idx * 3;
    atomicAdd(&dst[o], v.x);
    atomicAdd(&dst[o + 1], v.y);
    atomicAdd(&dst[o + 2], v.z);
}
__device__ __forceinline__ void atomic_min_nonneg_f32(float* addr, float val) {
    float clean = val > 0.0f ? val : 0.0f;
    atomicMin(reinterpret_cast<int*>(addr), __float_as_int(clean));
}

__global__ void nedo_fill_f32_kernel(float* dst, int n, float val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}
__global__ void nedo_fill_i32_kernel(int* dst, int n, int val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__device__ __forceinline__ void pt_segment_closest(Vec3 p, Vec3 a, Vec3 b, Vec3& out_pt, float& out_t, float& out_d2) {
    Vec3 edge = v3_sub(b, a);
    float len_sq = v3_norm_sq(edge);
    float t = 0.0f;
    if (len_sq > 0.0f) {
        t = v3_dot(v3_sub(p, a), edge) / fmaxf(len_sq, 1.0e-30f);
        t = fminf(fmaxf(t, 0.0f), 1.0f);
    }
    out_t = t;
    out_pt = v3_add(a, v3_scale(edge, t));
    out_d2 = v3_norm_sq(v3_sub(p, out_pt));
}

__device__ __forceinline__ Vec3 tri_closest_point(Vec3 a, Vec3 b, Vec3 c, Vec3 p, Vec3& bary) {
    Vec3 ab = v3_sub(b, a);
    Vec3 ac = v3_sub(c, a);
    Vec3 normal = v3_cross(ab, ac);
    float area_sq = v3_norm_sq(normal);
    float safe_area = fmaxf(area_sq, 1.0e-30f);
    Vec3 pa = v3_sub(p, a);
    float v = v3_dot(v3_cross(pa, ac), normal) / safe_area;
    float w = v3_dot(v3_cross(ab, pa), normal) / safe_area;
    float u = 1.0f - v - w;
    if (area_sq > 0.0f && u >= 0.0f && v >= 0.0f && w >= 0.0f) {
        bary = make_v3(u, v, w);
        return v3_add(a, v3_add(v3_scale(ab, v), v3_scale(ac, w)));
    }
    Vec3 best_p = a;
    Vec3 best_b = make_v3(1.0f, 0.0f, 0.0f);
    float best_d = v3_norm_sq(pa);

    Vec3 p01; float t01, d01;
    pt_segment_closest(p, a, b, p01, t01, d01);
    if (d01 < best_d) { best_d = d01; best_p = p01; best_b = make_v3(1.0f - t01, t01, 0.0f); }

    Vec3 p12; float t12, d12;
    pt_segment_closest(p, b, c, p12, t12, d12);
    if (d12 < best_d) { best_d = d12; best_p = p12; best_b = make_v3(0.0f, 1.0f - t12, t12); }

    Vec3 p20; float t20, d20;
    pt_segment_closest(p, c, a, p20, t20, d20);
    if (d20 < best_d) { best_d = d20; best_p = p20; best_b = make_v3(t20, 0.0f, 1.0f - t20); }

    bary = best_b;
    return best_p;
}

__device__ __forceinline__ void closest_ee_st(Vec3 a0, Vec3 a1, Vec3 b0, Vec3 b1, float eps, float& s, float& t) {
    Vec3 u = v3_sub(a1, a0);
    Vec3 v = v3_sub(b1, b0);
    Vec3 r = v3_sub(a0, b0);
    float a = v3_norm_sq(u);
    float e = v3_norm_sq(v);
    float f = v3_dot(v, r);
    float c = v3_dot(u, r);
    float b = v3_dot(u, v);
    float denom = a * e - b * b;
    float sa = fmaxf(a, 1.0e-30f);
    float se = fmaxf(e, 1.0e-30f);
    float sd = fmaxf(denom, 1.0e-30f);

    s = denom > 0.0f ? fminf(fmaxf((b * f - c * e) / sd, 0.0f), 1.0f) : 0.0f;
    t = (b * s + f) / se;
    if (t < 0.0f) {
        s = fminf(fmaxf(-c / sa, 0.0f), 1.0f);
        t = 0.0f;
    } else if (t > 1.0f) {
        s = fminf(fmaxf((b - c) / sa, 0.0f), 1.0f);
        t = 1.0f;
    }
    if (e <= eps) s = fminf(fmaxf(-c / sa, 0.0f), 1.0f);
    if (a <= eps) s = 0.0f;
    if (a <= eps) t = fminf(fmaxf(f / se, 0.0f), 1.0f);
    if (e <= eps) t = 0.0f;
}
"""


def musa_kernels_available() -> bool:
    global _PROBE_STATE
    if _PROBE_STATE is not None:
        return _PROBE_STATE
    if not int(getattr(jt.flags, "use_cuda", 0)):
        _PROBE_STATE = False
        return False
    try:
        x = jt.ones((8,), dtype=jt.float32)
        y = jt.code(
            (8,), jt.float32, [x],
            cuda_header="__global__ void nedo_probe_k(const float* x, float* y, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=x[i]+1.0f;}",
            cuda_src="nedo_probe_k<<<1, 128>>>(in0_p, out0_p, in0_shape0);",
        )
        ok = float(y.sum().item()) == 16.0
        _PROBE_STATE = ok
        return ok
    except Exception:
        _PROBE_STATE = False
        return False


_STRETCH_HEADER = _COMMON_DEVICE_HELPERS + r"""
__global__ void nedo_stretching_kernel(
    const float* __restrict__ x,
    const int* __restrict__ faces,
    const float* __restrict__ dm,
    const float* __restrict__ area,
    const float* __restrict__ params,
    int n_faces,
    int do_val,
    int do_grad,
    float* __restrict__ out_val,
    float* __restrict__ out_grad
) {
    __shared__ float ssum[128];
    int tid = threadIdx.x;
    int f = blockIdx.x * 128 + tid;
    float local_e = 0.0f;

    if (f < n_faces) {
        float mu = params[0];
        float bulk = params[1];
        float slope = params[2];
        int i0 = faces[f * 3];
        int i1 = faces[f * 3 + 1];
        int i2 = faces[f * 3 + 2];
        Vec3 x0 = load_v3(x, i0);
        Vec3 a = v3_sub(load_v3(x, i1), x0);
        Vec3 b = v3_sub(load_v3(x, i2), x0);

        float dm00 = dm[f * 4];
        float dm01 = dm[f * 4 + 1];
        float dm10 = dm[f * 4 + 2];
        float dm11 = dm[f * 4 + 3];

        Vec3 f0 = v3_add(v3_scale(a, dm00), v3_scale(b, dm10));
        Vec3 f1 = v3_add(v3_scale(a, dm01), v3_scale(b, dm11));
        Vec3 cr = v3_cross(f0, f1);
        float det = v3_norm_sq(cr);
        bool below = det < 1.0e-20f;
        float ratio = sqrtf(fmaxf(det, 1.0e-20f));
        float ar = area[f];

        if (do_val) {
            float inv = v3_norm_sq(f0) + v3_norm_sq(f1);
            float dens = 0.5f * mu * (inv - 2.0f * ratio) + 0.5f * bulk * (ratio - 1.0f) * (ratio - 1.0f);
            if (below) dens += slope * (det - 1.0e-20f);
            local_e = ar * dens;
        }
        if (do_grad) {
            float deriv = below ? slope : (bulk * (ratio - 1.0f) - mu) / (2.0f * ratio);
            float d2 = 2.0f * deriv;
            Vec3 c0 = v3_cross(f1, cr);
            Vec3 c1 = v3_cross(cr, f0);
            Vec3 p0 = v3_scale(v3_add(v3_scale(f0, mu), v3_scale(c0, d2)), ar);
            Vec3 p1 = v3_scale(v3_add(v3_scale(f1, mu), v3_scale(c1, d2)), ar);
            Vec3 g1 = v3_add(v3_scale(p0, dm00), v3_scale(p1, dm01));
            Vec3 g2 = v3_add(v3_scale(p0, dm10), v3_scale(p1, dm11));
            Vec3 g0 = v3_neg(v3_add(g1, g2));
            atomic_add_v3(out_grad, i0, g0);
            atomic_add_v3(out_grad, i1, g1);
            atomic_add_v3(out_grad, i2, g2);
        }
    }
    if (do_val) {
        ssum[tid] = local_e;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) ssum[tid] += ssum[tid + s];
            __syncthreads();
        }
        if (tid == 0) atomicAdd(&out_val[0], ssum[0]);
    }
}
"""


def stretching_terms_simt(
    x: jt.Var,
    faces_i32: jt.Var,
    dm_flat: jt.Var,
    area: jt.Var,
    params_var: jt.Var,
    n_verts: int,
    *,
    need_value: bool,
    need_grad: bool,
):
    n_faces = int(faces_i32.shape[0])
    if n_faces == 0:
        val = jt.zeros((1,), dtype=jt.float32)[0] if need_value else None
        grad = jt.zeros((n_verts, 3), dtype=jt.float32) if need_grad else None
        return val, grad
    dv = 1 if need_value else 0
    dg = 1 if need_grad else 0
    g_rows = n_verts if need_grad else 1
    val_out, grad_out = jt.code(
        [(1,), (g_rows, 3)],
        [jt.float32, jt.float32],
        [x, faces_i32, dm_flat, area, params_var],
        cuda_header=_STRETCH_HEADER,
        cuda_src=f"""
            nedo_fill_f32_kernel<<<1, 32>>>(out0_p, 1, 0.0f);
            if ({dg}) {{
                int gn = out1_shape0 * 3;
                nedo_fill_f32_kernel<<<(gn + 255) / 256, 256>>>(out1_p, gn, 0.0f);
            }}
            int nf = in1_shape0;
            if (nf > 0) {{
                nedo_stretching_kernel<<<(nf + 127) / 128, 128>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, nf, {dv}, {dg}, out0_p, out1_p
                );
            }}
        """,
    )
    return (val_out[0] if need_value else None), (grad_out if need_grad else None)


_BEND_HEADER = _COMMON_DEVICE_HELPERS + r"""
__device__ __forceinline__ Vec3 norm_deriv(Vec3 n, float len, Vec3 g) {
    return v3_scale(v3_sub(g, v3_scale(n, v3_dot(n, g))), 1.0f / len);
}

__global__ void nedo_bending_kernel(
    const float* __restrict__ x,
    const int* __restrict__ hinges,
    const float* __restrict__ weight,
    int n_hinges,
    int do_val,
    int do_grad,
    float* __restrict__ out_val,
    float* __restrict__ out_grad
) {
    __shared__ float ssum[128];
    int tid = threadIdx.x;
    int h = blockIdx.x * 128 + tid;
    float local_e = 0.0f;

    if (h < n_hinges) {
        int i0 = hinges[h * 4];
        int i1 = hinges[h * 4 + 1];
        int i2 = hinges[h * 4 + 2];
        int i3 = hinges[h * 4 + 3];
        Vec3 x0 = load_v3(x, i0);
        Vec3 x1 = load_v3(x, i1);
        Vec3 x2 = load_v3(x, i2);
        Vec3 x3 = load_v3(x, i3);

        Vec3 a = v3_sub(x2, x0);
        Vec3 b = v3_sub(x3, x0);
        Vec3 c = v3_sub(x3, x1);
        Vec3 d = v3_sub(x2, x1);
        Vec3 edge = v3_sub(x3, x2);

        Vec3 first = v3_cross(a, b);
        Vec3 second = v3_cross(c, d);
        float al = v3_norm(first);
        float bl = v3_norm(second);
        float el = v3_norm(edge);

        if (al >= 1.0e-6f && bl >= 1.0e-6f && el >= 1.0e-6f) {
            Vec3 n1 = v3_scale(first, 1.0f / al);
            Vec3 n2 = v3_scale(second, 1.0f / bl);
            Vec3 tangent = v3_scale(edge, 1.0f / el);
            Vec3 cr = v3_cross(n1, n2);
            float cosine = v3_dot(n1, n2);
            float sine = v3_dot(tangent, cr);
            float angle = atan2f(sine, cosine);
            float w = weight[h];

            if (do_val) {
                local_e = 0.5f * w * angle * angle;
            }
            if (do_grad) {
                float denom = fmaxf(cosine * cosine + sine * sine, 1.0e-30f);
                float sc = w * angle / denom;
                float dc = -sine * sc;
                float ds = cosine * sc;
                Vec3 tc0 = v3_cross(n2, tangent);
                Vec3 tc1 = v3_cross(tangent, n1);
                Vec3 g1 = norm_deriv(n1, al, v3_add(v3_scale(n2, dc), v3_scale(tc0, ds)));
                Vec3 g2 = norm_deriv(n2, bl, v3_add(v3_scale(n1, dc), v3_scale(tc1, ds)));
                Vec3 ge = norm_deriv(tangent, el, v3_scale(cr, ds));
                Vec3 ga = v3_cross(b, g1);
                Vec3 gb = v3_cross(g1, a);
                Vec3 gc = v3_cross(d, g2);
                Vec3 gd = v3_cross(g2, c);
                atomic_add_v3(out_grad, i0, v3_neg(v3_add(ga, gb)));
                atomic_add_v3(out_grad, i1, v3_neg(v3_add(gc, gd)));
                atomic_add_v3(out_grad, i2, v3_sub(v3_add(ga, gd), ge));
                atomic_add_v3(out_grad, i3, v3_add(v3_add(gb, gc), ge));
            }
        }
    }
    if (do_val) {
        ssum[tid] = local_e;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) ssum[tid] += ssum[tid + s];
            __syncthreads();
        }
        if (tid == 0) atomicAdd(&out_val[0], ssum[0]);
    }
}
"""


def bending_terms_simt(
    x: jt.Var,
    hinges_i32: jt.Var,
    weight: jt.Var,
    n_verts: int,
    *,
    need_value: bool,
    need_grad: bool,
):
    n_hinges = int(hinges_i32.shape[0])
    if n_hinges == 0:
        val = jt.zeros((1,), dtype=jt.float32)[0] if need_value else None
        grad = jt.zeros((n_verts, 3), dtype=jt.float32) if need_grad else None
        return val, grad
    dv = 1 if need_value else 0
    dg = 1 if need_grad else 0
    g_rows = n_verts if need_grad else 1
    val_out, grad_out = jt.code(
        [(1,), (g_rows, 3)],
        [jt.float32, jt.float32],
        [x, hinges_i32, weight],
        cuda_header=_BEND_HEADER,
        cuda_src=f"""
            nedo_fill_f32_kernel<<<1, 32>>>(out0_p, 1, 0.0f);
            if ({dg}) {{
                int gn = out1_shape0 * 3;
                nedo_fill_f32_kernel<<<(gn + 255) / 256, 256>>>(out1_p, gn, 0.0f);
            }}
            int nh = in1_shape0;
            if (nh > 0) {{
                nedo_bending_kernel<<<(nh + 127) / 128, 128>>>(
                    in0_p, in1_p, in2_p, nh, {dv}, {dg}, out0_p, out1_p
                );
            }}
        """,
    )
    return (val_out[0] if need_value else None), (grad_out if need_grad else None)


_CSR_MEAN_HEADER = r"""
__global__ void nedo_csr_mean_fwd_kernel(
    const float* __restrict__ x,
    const int* __restrict__ row_starts,
    const int* __restrict__ row_counts,
    const int* __restrict__ col_idx,
    const float* __restrict__ inv_deg,
    int B, int V, int C,
    float* __restrict__ out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * V * C;
    if (tid >= total) return;
    int c = tid % C;
    int tmp = tid / C;
    int v = tmp % V;
    int b = tmp / V;
    int base = b * V * C;
    int s = row_starts[v];
    int cnt = row_counts[v];
    float acc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        acc += x[base + col_idx[s + k] * C + c];
    }
    out[tid] = acc * inv_deg[v];
}

__global__ void nedo_csr_mean_bwd_kernel(
    const float* __restrict__ dy,
    const int* __restrict__ t_starts,
    const int* __restrict__ t_counts,
    const int* __restrict__ t_dst,
    const float* __restrict__ inv_deg,
    int B, int V, int C,
    float* __restrict__ dx
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * V * C;
    if (tid >= total) return;
    int c = tid % C;
    int tmp = tid / C;
    int u = tmp % V;
    int b = tmp / V;
    int base = b * V * C;
    int s = t_starts[u];
    int cnt = t_counts[u];
    float acc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        int dst = t_dst[s + k];
        acc += dy[base + dst * C + c] * inv_deg[dst];
    }
    dx[tid] = acc;
}
"""


class CSRNeighborMean(jt.Function):

    def execute(
        self,
        x: jt.Var,
        row_starts: jt.Var,
        row_counts: jt.Var,
        col_idx: jt.Var,
        inv_deg: jt.Var,
        t_starts: jt.Var,
        t_counts: jt.Var,
        t_dst: jt.Var,
    ):
        self.t_starts = t_starts
        self.t_counts = t_counts
        self.t_dst = t_dst
        self.inv_deg = inv_deg
        self.orig_shape = tuple(int(d) for d in x.shape)
        b_size = int(x.shape[0]) if x.ndim == 3 else 1
        v_size = int(x.shape[-2])
        c_size = int(x.shape[-1])
        x3 = x.reshape(b_size, v_size, c_size)
        if b_size * v_size * c_size == 0:
            return jt.zeros(self.orig_shape, dtype=x.dtype)
        out = jt.code(
            (b_size, v_size, c_size),
            jt.float32,
            [x3.float32(), row_starts, row_counts, col_idx, inv_deg],
            cuda_header=_CSR_MEAN_HEADER,
            cuda_src="""
                int B = in0_shape0, V = in0_shape1, C = in0_shape2;
                int tot = B * V * C;
                if (tot > 0) {
                    nedo_csr_mean_fwd_kernel<<<(tot + 127) / 128, 128>>>(
                        in0_p, in1_p, in2_p, in3_p, in4_p, B, V, C, out0_p
                    );
                }
            """,
        )
        return out.reshape(self.orig_shape)

    def grad(self, grad_out: jt.Var):
        b_size = self.orig_shape[0] if len(self.orig_shape) == 3 else 1
        v_size = self.orig_shape[-2]
        c_size = self.orig_shape[-1]
        if b_size * v_size * c_size == 0:
            return jt.zeros(self.orig_shape, dtype=grad_out.dtype), None, None, None, None, None, None, None
        dy3 = grad_out.float32().reshape(b_size, v_size, c_size)
        dx = jt.code(
            (b_size, v_size, c_size),
            jt.float32,
            [dy3, self.t_starts, self.t_counts, self.t_dst, self.inv_deg],
            cuda_header=_CSR_MEAN_HEADER,
            cuda_src="""
                int B = in0_shape0, V = in0_shape1, C = in0_shape2;
                int tot = B * V * C;
                if (tot > 0) {
                    nedo_csr_mean_bwd_kernel<<<(tot + 127) / 128, 128>>>(
                        in0_p, in1_p, in2_p, in3_p, in4_p, B, V, C, out0_p
                    );
                }
            """,
        )
        return dx.reshape(self.orig_shape), None, None, None, None, None, None, None


_BODY_REDUCE_HEADER = _COMMON_DEVICE_HELPERS + r"""
__global__ void nedo_body_cand_pass1_kernel(
    const float* __restrict__ pts,
    const int* __restrict__ q_idx,
    const int* __restrict__ tri_idx,
    const float* __restrict__ pa,
    const float* __restrict__ pb,
    const float* __restrict__ pc,
    const float* __restrict__ tri_lo,
    const float* __restrict__ tri_hi,
    const float* __restrict__ ref_d2,
    int n_cand,
    float* __restrict__ cand_d2,
    float* __restrict__ min_d2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cand) return;
    int q = q_idx[i];
    int t = tri_idx[i];
    Vec3 p = load_v3(pts, q);
    Vec3 lo = load_v3(tri_lo, t);
    Vec3 hi = load_v3(tri_hi, t);
    float dx = fmaxf(0.0f, fmaxf(lo.x - p.x, p.x - hi.x));
    float dy = fmaxf(0.0f, fmaxf(lo.y - p.y, p.y - hi.y));
    float dz = fmaxf(0.0f, fmaxf(lo.z - p.z, p.z - hi.z));
    float box_d2 = dx * dx + dy * dy + dz * dz;
    if (box_d2 > ref_d2[q]) {
        cand_d2[i] = -1.0f;
        return;
    }
    Vec3 bary;
    Vec3 cl = tri_closest_point(load_v3(pa, t), load_v3(pb, t), load_v3(pc, t), p, bary);
    float d2 = v3_norm_sq(v3_sub(p, cl));
    cand_d2[i] = d2;
    atomic_min_nonneg_f32(&min_d2[q], d2);
}

__global__ void nedo_body_cand_pass2_kernel(
    const int* __restrict__ q_idx,
    const int* __restrict__ tri_idx,
    const float* __restrict__ cand_d2,
    const float* __restrict__ min_d2,
    const float* __restrict__ best_d2_in,
    const int* __restrict__ best_face_in,
    int n_cand,
    int* __restrict__ win_face
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cand) return;
    float d2 = cand_d2[i];
    if (d2 < 0.0f) return;
    int q = q_idx[i];
    float md2 = min_d2[q];
    if (md2 < 1.0e30f && (best_face_in[q] < 0 || md2 < best_d2_in[q])) {
        if (d2 <= md2 * (1.0f + 1.0e-6f) + 1.0e-12f) {
            atomicMin(&win_face[q], tri_idx[i]);
        }
    }
}

__global__ void nedo_body_cand_finalize_kernel(
    const float* __restrict__ min_d2,
    const int* __restrict__ win_face,
    const float* __restrict__ best_d2_in,
    const int* __restrict__ best_face_in,
    int n_pts,
    float* __restrict__ out_d2,
    int* __restrict__ out_face
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_pts) return;
    float md2 = min_d2[q];
    int wf = win_face[q];
    bool imp = (md2 < 1.0e30f) && (best_face_in[q] < 0 || md2 < best_d2_in[q]) && (wf < 2147483647);
    out_d2[q] = imp ? md2 : best_d2_in[q];
    out_face[q] = imp ? wf : best_face_in[q];
}
"""


def body_reduce_candidates_simt(
    pts: jt.Var,
    q_idx: jt.Var,
    tri_idx: jt.Var,
    pa: jt.Var,
    pb: jt.Var,
    pc: jt.Var,
    tri_lo: jt.Var,
    tri_hi: jt.Var,
    n_pts: int,
    best_d2: jt.Var,
    best_face: jt.Var,
    ref_d2: jt.Var,
):
    n_cand = int(q_idx.numel())
    if n_cand == 0 or n_pts == 0:
        return best_d2, best_face
    out_d2, out_face, _, _, _ = jt.code(
        [(n_pts,), (n_pts,), (n_cand,), (n_pts,), (n_pts,)],
        [jt.float32, jt.int32, jt.float32, jt.float32, jt.int32],
        [pts, q_idx, tri_idx, pa, pb, pc, tri_lo, tri_hi, best_d2, best_face, ref_d2],
        cuda_header=_BODY_REDUCE_HEADER,
        cuda_src="""
            int np = out0_shape0;
            int nc = in1_shape0;
            nedo_fill_f32_kernel<<<(np + 255) / 256, 256>>>(out3_p, np, 1.0e32f);
            nedo_fill_i32_kernel<<<(np + 255) / 256, 256>>>(out4_p, np, 2147483647);
            nedo_body_cand_pass1_kernel<<<(nc + 127) / 128, 128>>>(
                in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, in10_p, nc, out2_p, out3_p
            );
            nedo_body_cand_pass2_kernel<<<(nc + 127) / 128, 128>>>(
                in1_p, in2_p, out2_p, out3_p, in8_p, in9_p, nc, out4_p
            );
            nedo_body_cand_finalize_kernel<<<(np + 127) / 128, 128>>>(
                out3_p, out4_p, in8_p, in9_p, np, out0_p, out1_p
            );
        """,
    )
    return out_d2, out_face


_DAT_PROJECT_HEADER = _COMMON_DEVICE_HELPERS + r"""
__device__ __forceinline__ float sep_eps_dev(float scale) {
    return fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * scale);
}

__device__ __forceinline__ bool certify_unoriented_dev(
    Vec3 axis, const Vec3* pos_v, int n_pos, const Vec3* neg_v, int n_neg,
    Vec3& out_n, Vec3& out_sup, float& out_gap
) {
    float len = v3_norm(axis);
    if (!(len > 1.0e-9f)) {
        out_n = make_v3(0.0f, 0.0f, 0.0f);
        out_sup = neg_v[0];
        out_gap = 0.0f;
        return false;
    }
    Vec3 n = v3_scale(axis, 1.0f / len);
    Vec3 orig = neg_v[0];
    float p0 = v3_dot(n, v3_sub(pos_v[0], orig));
    float pos_min = p0, pos_max = p0;
    for (int i = 1; i < n_pos; ++i) {
        float pv = v3_dot(n, v3_sub(pos_v[i], orig));
        pos_min = fminf(pos_min, pv);
        pos_max = fmaxf(pos_max, pv);
    }
    float neg_max = 0.0f, neg_min = 0.0f;
    Vec3 sup_pos = orig, sup_neg = orig;
    for (int j = 1; j < n_neg; ++j) {
        float qv = v3_dot(n, v3_sub(neg_v[j], orig));
        if (qv > neg_max) { neg_max = qv; sup_pos = neg_v[j]; }
        if (qv < neg_min) { neg_min = qv; sup_neg = neg_v[j]; }
    }
    float g1 = pos_min - neg_max;
    float g2 = neg_min - pos_max;
    if (g1 > 0.0f) {
        out_n = n; out_sup = sup_pos; out_gap = g1;
        return true;
    }
    if (g2 > 0.0f) {
        out_n = v3_neg(n); out_sup = sup_neg; out_gap = g2;
        return true;
    }
    out_n = v3_neg(n); out_sup = sup_neg; out_gap = g2;
    return false;
}

__device__ __forceinline__ Vec3 feature_cross_dev(Vec3 u, Vec3 v) {
    float u2 = v3_norm_sq(u), v2 = v3_norm_sq(v);
    Vec3 c = v3_cross(u, v);
    float c2 = v3_norm_sq(c);
    if (u2 > 1.0e-18f && v2 > 1.0e-18f && c2 > 1.0e-8f * u2 * v2) {
        return v3_scale(c, 1.0f / sqrtf(fmaxf(c2, 1.0e-30f)));
    }
    return make_v3(0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ Vec3 closest_on_seg_dev(Vec3 p, Vec3 a, Vec3 b) {
    Vec3 d = v3_sub(b, a);
    float d2 = v3_norm_sq(d);
    if (!(d2 > 1.0e-18f)) return a;
    float sd2 = fmaxf(d2, 1.0e-30f);
    if (v3_norm_sq(v3_sub(p, a)) <= v3_norm_sq(v3_sub(p, b))) {
        float ta = fminf(fmaxf(v3_dot(v3_sub(p, a), d) / sd2, 0.0f), 1.0f);
        return v3_add(a, v3_scale(d, ta));
    }
    float tb = fminf(fmaxf(v3_dot(v3_sub(p, b), v3_neg(d)) / sd2, 0.0f), 1.0f);
    return v3_sub(b, v3_scale(d, tb));
}

__device__ __forceinline__ Vec3 division_plane_dev(Vec3 n, Vec3 sup, float gap, float pos_app, float neg_app, float eps) {
    float total = pos_app + neg_app;
    float raw = total > 0.0f ? neg_app / fmaxf(total, 1.0e-30f) : 0.5f;
    float lo = fmaxf(0.05f, eps / fmaxf(gap, 1.0e-30f));
    float clamped = fminf(fmaxf(raw, lo), 1.0f - lo);
    float ratio = gap >= 2.0f * eps ? clamped : 0.5f;
    return v3_add(sup, v3_scale(n, ratio * gap));
}

__device__ __forceinline__ float plane_trunc_t_dev(Vec3 v, Vec3 dv, Vec3 n, Vec3 d, float gamma, float min_dist) {
    float s0 = v3_dot(n, v3_sub(v, d)) - min_dist;
    float s1 = s0 + v3_dot(n, dv);
    if (s0 < 0.0f) return s1 >= s0 ? 1.0f : 0.0f;
    if (s1 >= 0.0f) return 1.0f;
    float denom = fmaxf(s0 - s1, 1.0e-30f);
    return fminf(fmaxf((s0 / denom) * gamma, 0.0f), 1.0f);
}

__global__ void nedo_dat_vt_kernel(
    const float* __restrict__ current,
    const float* __restrict__ disp,
    const float* __restrict__ v_lo,
    const float* __restrict__ v_hi,
    const int* __restrict__ faces,
    const float* __restrict__ f_lo,
    const float* __restrict__ f_hi,
    const int* __restrict__ vt_v,
    const int* __restrict__ vt_f,
    int vt_n,
    float gamma,
    float* __restrict__ fractions
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vt_n) return;
    int vid = vt_v[idx];
    int fid = vt_f[idx];
    Vec3 vlo = load_v3(v_lo, vid), vhi = load_v3(v_hi, vid);
    Vec3 flo = load_v3(f_lo, fid), fhi = load_v3(f_hi, fid);
    if (vhi.x < flo.x || fhi.x < vlo.x || vhi.y < flo.y || fhi.y < vlo.y || vhi.z < flo.z || fhi.z < vlo.z) return;

    int t0 = faces[fid * 3], t1 = faces[fid * 3 + 1], t2 = faces[fid * 3 + 2];
    Vec3 dv = load_v3(disp, vid);
    Vec3 dt0 = load_v3(disp, t0), dt1 = load_v3(disp, t1), dt2 = load_v3(disp, t2);
    if (!(v3_norm_sq(dv) > 0.0f || v3_norm_sq(dt0) > 0.0f || v3_norm_sq(dt1) > 0.0f || v3_norm_sq(dt2) > 0.0f)) return;

    Vec3 pv = load_v3(current, vid);
    Vec3 p0 = load_v3(current, t0), p1 = load_v3(current, t1), p2 = load_v3(current, t2);
    float sc = fmaxf(1.0f, fmaxf(fmaxf(v3_max_abs(pv), v3_max_abs(p0)), fmaxf(v3_max_abs(p1), v3_max_abs(p2))));
    float eps = sep_eps_dev(sc);

    Vec3 pos_arr[1] = {pv};
    Vec3 tri_arr[3] = {p0, p1, p2};
    Vec3 bary;
    Vec3 cl = tri_closest_point(p0, p1, p2, pv, bary);
    Vec3 best_n, best_sup;
    float best_gap;
    bool ok0 = certify_unoriented_dev(v3_sub(pv, cl), pos_arr, 1, tri_arr, 3, best_n, best_sup, best_gap);
    if (!ok0) { best_n = make_v3(0.0f, 0.0f, 0.0f); best_sup = p0; best_gap = 0.0f; }

    if (!(ok0 && best_gap >= 2.0f * eps)) {
        Vec3 e01 = v3_sub(p1, p0), e02 = v3_sub(p2, p0), e12 = v3_sub(p2, p1);
        Vec3 fn = feature_cross_dev(e01, e02);
        Vec3 axes[4] = {fn, v3_cross(fn, e01), v3_cross(fn, e02), v3_cross(fn, e12)};
        for (int a = 0; a < 4; ++a) {
            Vec3 cn, cs; float cg;
            if (certify_unoriented_dev(axes[a], pos_arr, 1, tri_arr, 3, cn, cs, cg) && cg > best_gap) {
                best_n = cn; best_sup = cs; best_gap = cg;
            }
        }
    }
    if (!(best_gap > 0.0f)) return;

    float v_app = fmaxf(-v3_dot(best_n, dv), 0.0f);
    float t_app = fmaxf(fmaxf(v3_dot(best_n, dt0), v3_dot(best_n, dt1)), fmaxf(v3_dot(best_n, dt2), 0.0f));
    Vec3 plane = division_plane_dev(best_n, best_sup, best_gap, v_app, t_app, eps);
    Vec3 nn = v3_neg(best_n);

    float tv = plane_trunc_t_dev(pv, dv, best_n, plane, gamma, eps);
    float tt0 = plane_trunc_t_dev(p0, dt0, nn, plane, gamma, eps);
    float tt1 = plane_trunc_t_dev(p1, dt1, nn, plane, gamma, eps);
    float tt2 = plane_trunc_t_dev(p2, dt2, nn, plane, gamma, eps);
    if (tv < 1.0f) atomic_min_nonneg_f32(&fractions[vid], tv);
    if (tt0 < 1.0f) atomic_min_nonneg_f32(&fractions[t0], tt0);
    if (tt1 < 1.0f) atomic_min_nonneg_f32(&fractions[t1], tt1);
    if (tt2 < 1.0f) atomic_min_nonneg_f32(&fractions[t2], tt2);
}

__global__ void nedo_dat_ee_kernel(
    const float* __restrict__ current,
    const float* __restrict__ disp,
    const int* __restrict__ edges,
    const float* __restrict__ e_lo,
    const float* __restrict__ e_hi,
    const int* __restrict__ ee_a,
    const int* __restrict__ ee_b,
    int ee_n,
    float gamma,
    float* __restrict__ fractions
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ee_n) return;
    int ea_id = ee_a[idx];
    int eb_id = ee_b[idx];
    Vec3 alo = load_v3(e_lo, ea_id), ahi = load_v3(e_hi, ea_id);
    Vec3 blo = load_v3(e_lo, eb_id), bhi = load_v3(e_hi, eb_id);
    if (ahi.x < blo.x || bhi.x < alo.x || ahi.y < blo.y || bhi.y < alo.y || ahi.z < blo.z || bhi.z < alo.z) return;

    int a0 = edges[ea_id * 2], a1 = edges[ea_id * 2 + 1];
    int b0 = edges[eb_id * 2], b1 = edges[eb_id * 2 + 1];
    Vec3 da0 = load_v3(disp, a0), da1 = load_v3(disp, a1);
    Vec3 db0 = load_v3(disp, b0), db1 = load_v3(disp, b1);
    if (!(v3_norm_sq(da0) > 0.0f || v3_norm_sq(da1) > 0.0f || v3_norm_sq(db0) > 0.0f || v3_norm_sq(db1) > 0.0f)) return;

    Vec3 pa0 = load_v3(current, a0), pa1 = load_v3(current, a1);
    Vec3 pb0 = load_v3(current, b0), pb1 = load_v3(current, b1);
    float sc = fmaxf(1.0f, fmaxf(fmaxf(v3_max_abs(pa0), v3_max_abs(pa1)), fmaxf(v3_max_abs(pb0), v3_max_abs(pb1))));
    float eps = sep_eps_dev(sc);

    Vec3 ea_arr[2] = {pa0, pa1};
    Vec3 eb_arr[2] = {pb0, pb1};
    Vec3 da = v3_sub(pa1, pa0), db = v3_sub(pb1, pb0);
    float s, t;
    closest_ee_st(pa0, pa1, pb0, pb1, 1.0e-18f, s, t);
    Vec3 axis0 = v3_sub(v3_add(pa0, v3_scale(da, s)), v3_add(pb0, v3_scale(db, t)));

    Vec3 best_n, best_sup; float best_gap;
    bool ok0 = certify_unoriented_dev(axis0, ea_arr, 2, eb_arr, 2, best_n, best_sup, best_gap);
    if (!ok0) { best_n = make_v3(0.0f, 0.0f, 0.0f); best_sup = pb0; best_gap = 0.0f; }

    if (!(ok0 && best_gap >= 2.0f * eps)) {
        float da2 = v3_norm_sq(da), db2 = v3_norm_sq(db);
        Vec3 orth_a = da2 > 1.0e-18f ? v3_sub(axis0, v3_scale(da, v3_dot(axis0, da) / fmaxf(da2, 1.0e-30f))) : make_v3(0.0f, 0.0f, 0.0f);
        Vec3 orth_b = db2 > 1.0e-18f ? v3_sub(axis0, v3_scale(db, v3_dot(axis0, db) / fmaxf(db2, 1.0e-30f))) : make_v3(0.0f, 0.0f, 0.0f);
        Vec3 axes[7] = {
            feature_cross_dev(db, da),
            v3_sub(pa0, closest_on_seg_dev(pa0, pb0, pb1)),
            v3_sub(pa1, closest_on_seg_dev(pa1, pb0, pb1)),
            v3_sub(closest_on_seg_dev(pb0, pa0, pa1), pb0),
            v3_sub(closest_on_seg_dev(pb1, pa0, pa1), pb1),
            orth_a,
            orth_b,
        };
        for (int a = 0; a < 7; ++a) {
            Vec3 cn, cs; float cg;
            if (certify_unoriented_dev(axes[a], ea_arr, 2, eb_arr, 2, cn, cs, cg) && cg > best_gap) {
                best_n = cn; best_sup = cs; best_gap = cg;
            }
        }
    }
    if (!(best_gap > 0.0f)) return;

    float a_app = fmaxf(fmaxf(-v3_dot(best_n, da0), -v3_dot(best_n, da1)), 0.0f);
    float b_app = fmaxf(fmaxf(v3_dot(best_n, db0), v3_dot(best_n, db1)), 0.0f);
    Vec3 plane = division_plane_dev(best_n, best_sup, best_gap, a_app, b_app, eps);
    Vec3 nn = v3_neg(best_n);

    float ta0 = plane_trunc_t_dev(pa0, da0, best_n, plane, gamma, eps);
    float ta1 = plane_trunc_t_dev(pa1, da1, best_n, plane, gamma, eps);
    float tb0 = plane_trunc_t_dev(pb0, db0, nn, plane, gamma, eps);
    float tb1 = plane_trunc_t_dev(pb1, db1, nn, plane, gamma, eps);
    if (ta0 < 1.0f) atomic_min_nonneg_f32(&fractions[a0], ta0);
    if (ta1 < 1.0f) atomic_min_nonneg_f32(&fractions[a1], ta1);
    if (tb0 < 1.0f) atomic_min_nonneg_f32(&fractions[b0], tb0);
    if (tb1 < 1.0f) atomic_min_nonneg_f32(&fractions[b1], tb1);
}
"""


def dat_fractions_simt(
    current: jt.Var,
    displacement: jt.Var,
    v_lo: jt.Var,
    v_hi: jt.Var,
    faces_i32: jt.Var,
    f_lo: jt.Var,
    f_hi: jt.Var,
    vt_v: jt.Var,
    vt_f: jt.Var,
    edges_i32: jt.Var,
    e_lo: jt.Var,
    e_hi: jt.Var,
    ee_a: jt.Var,
    ee_b: jt.Var,
    gamma: float,
) -> jt.Var:
    n_verts = int(current.shape[0])
    vt_n = int(vt_v.numel())
    ee_n = int(ee_a.numel())
    if n_verts == 0 or (vt_n == 0 and ee_n == 0):
        return jt.ones((n_verts,), dtype=jt.float32)
    vv = vt_v if vt_n > 0 else jt.zeros((1,), dtype=jt.int32)
    vf = vt_f if vt_n > 0 else jt.zeros((1,), dtype=jt.int32)
    ea = ee_a if ee_n > 0 else jt.zeros((1,), dtype=jt.int32)
    eb = ee_b if ee_n > 0 else jt.zeros((1,), dtype=jt.int32)
    flo = f_lo if int(f_lo.shape[0]) > 0 else jt.zeros((1, 3), dtype=jt.float32)
    fhi = f_hi if int(f_hi.shape[0]) > 0 else jt.zeros((1, 3), dtype=jt.float32)
    elo = e_lo if int(e_lo.shape[0]) > 0 else jt.zeros((1, 3), dtype=jt.float32)
    ehi = e_hi if int(e_hi.shape[0]) > 0 else jt.zeros((1, 3), dtype=jt.float32)
    fc = faces_i32 if int(faces_i32.shape[0]) > 0 else jt.zeros((1, 3), dtype=jt.int32)
    ed = edges_i32 if int(edges_i32.shape[0]) > 0 else jt.zeros((1, 2), dtype=jt.int32)
    gam_v = jt.array(np.array([gamma], dtype=np.float32))
    do_vt = 1 if vt_n > 0 else 0
    do_ee = 1 if ee_n > 0 else 0
    return jt.code(
        (n_verts,),
        jt.float32,
        [current, displacement, v_lo, v_hi, fc, flo, fhi, vv, vf, ed, elo, ehi, ea, eb, gam_v],
        cuda_header=_DAT_PROJECT_HEADER,
        cuda_src=f"""
            int nv = out0_shape0;
            nedo_fill_f32_kernel<<<(nv + 255) / 256, 256>>>(out0_p, nv, 1.0f);
            float gam = {float(gamma)}f;
            if ({do_vt}) {{
                int nvt = in7_shape0;
                nedo_dat_vt_kernel<<<(nvt + 127) / 128, 128>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, in8_p, nvt, gam, out0_p
                );
            }}
            if ({do_ee}) {{
                int nee = in12_shape0;
                nedo_dat_ee_kernel<<<(nee + 127) / 128, 128>>>(
                    in0_p, in1_p, in9_p, in10_p, in11_p, in12_p, in13_p, nee, gam, out0_p
                );
            }}
        """,
    )


_CLOTH_CONTACT_HEADER = _COMMON_DEVICE_HELPERS + r"""
__device__ __forceinline__ void eval_pair_contact_dev(
    Vec3 sep,
    const int ids[4],
    const float w[4],
    const float* __restrict__ x,
    const float* __restrict__ cur,
    float radius,
    float stiffness,
    float friction,
    float eps_f,
    int do_val,
    int do_grad,
    int split_grads,
    float& out_vc,
    float& out_vf,
    float* __restrict__ gc,
    float* __restrict__ gf
) {
    float dist = v3_norm(sep);
    bool fin = isfinite(dist) && fabsf(dist) < 1.0e38f;
    if (!fin) {
        if (do_val) out_vc += dist;
        return;
    }
    if (!(dist < radius)) return;
    float pen = fmaxf(radius - dist, 0.0f);
    float load_raw = stiffness * (pen / radius) * pen;
    float val_c = load_raw * pen / 3.0f;
    bool pos_d = dist > 0.0f;
    Vec3 norm = pos_d ? v3_scale(sep, 1.0f / fmaxf(dist, 1.0e-30f)) : make_v3(0.0f, 0.0f, 0.0f);
    float load = pos_d ? load_raw : 0.0f;

    Vec3 rel = make_v3(0.0f, 0.0f, 0.0f);
    for (int k = 0; k < 4; ++k) {
        Vec3 dx = v3_sub(load_v3(x, ids[k]), load_v3(cur, ids[k]));
        rel = v3_add(rel, v3_scale(dx, w[k]));
    }
    Vec3 tang = v3_sub(rel, v3_scale(norm, v3_dot(rel, norm)));
    float t_dist = v3_norm(tang);
    float fload = friction * load;
    float ratio = fminf(t_dist / eps_f, 1.0f);
    bool below = t_dist < eps_f;
    float work = below ? (fload * t_dist * ratio * (1.0f - ratio / 3.0f)) : (fload * (t_dist - eps_f / 3.0f));
    if (do_val) {
        out_vc += val_c;
        out_vf += work;
    }
    if (do_grad) {
        float deriv = below ? (fload * ratio * (2.0f - ratio)) : fload;
        Vec3 raw_g = t_dist > 0.0f ? v3_scale(tang, deriv / fmaxf(t_dist, 1.0e-30f)) : make_v3(0.0f, 0.0f, 0.0f);
        Vec3 slip_g = v3_sub(raw_g, v3_scale(norm, v3_dot(raw_g, norm)));
        Vec3 c_force = v3_scale(norm, -load);
        if (split_grads) {
            for (int k = 0; k < 4; ++k) {
                atomic_add_v3(gc, ids[k], v3_scale(c_force, w[k]));
                atomic_add_v3(gf, ids[k], v3_scale(slip_g, w[k]));
            }
        } else {
            Vec3 tot = v3_add(c_force, slip_g);
            for (int k = 0; k < 4; ++k) {
                atomic_add_v3(gc, ids[k], v3_scale(tot, w[k]));
            }
        }
    }
}

__global__ void nedo_cloth_vt_kernel(
    const float* __restrict__ x,
    const float* __restrict__ cur,
    const int* __restrict__ faces,
    const int* __restrict__ vt_v,
    const int* __restrict__ vt_f,
    const float* __restrict__ params,
    int n_vt,
    int do_val,
    int do_grad,
    int split_grads,
    float* __restrict__ out_vals,
    float* __restrict__ gc,
    float* __restrict__ gf
) {
    __shared__ float svc[128];
    __shared__ float svf[128];
    int tid = threadIdx.x;
    int idx = blockIdx.x * 128 + tid;
    float lvc = 0.0f, lvf = 0.0f;

    if (idx < n_vt) {
        float radius = params[0], stiffness = params[1], friction = params[2], eps_f = params[3], cutoff_sq = params[5];
        int vid = vt_v[idx];
        int fid = vt_f[idx];
        int i1 = faces[fid * 3], i2 = faces[fid * 3 + 1], i3 = faces[fid * 3 + 2];
        Vec3 p = load_v3(x, vid);
        Vec3 a = load_v3(x, i1), b = load_v3(x, i2), c = load_v3(x, i3);
        Vec3 flo = v3_min(a, v3_min(b, c));
        Vec3 fhi = v3_max(a, v3_max(b, c));
        float dx = fmaxf(0.0f, fmaxf(flo.x - p.x, p.x - fhi.x));
        float dy = fmaxf(0.0f, fmaxf(flo.y - p.y, p.y - fhi.y));
        float dz = fmaxf(0.0f, fmaxf(flo.z - p.z, p.z - fhi.z));
        float gap_d2 = dx * dx + dy * dy + dz * dz;
        if (gap_d2 <= cutoff_sq || !isfinite(gap_d2)) {
            Vec3 bary;
            Vec3 cl = tri_closest_point(a, b, c, p, bary);
            int ids[4] = {vid, i1, i2, i3};
            float w[4] = {1.0f, -bary.x, -bary.y, -bary.z};
            eval_pair_contact_dev(
                v3_sub(p, cl), ids, w, x, cur, radius, stiffness, friction, eps_f,
                do_val, do_grad, split_grads, lvc, lvf, gc, gf
            );
        }
    }
    if (do_val) {
        svc[tid] = lvc; svf[tid] = lvf;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) { svc[tid] += svc[tid + s]; svf[tid] += svf[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            atomicAdd(&out_vals[0], svc[0]);
            atomicAdd(&out_vals[1], svf[0]);
        }
    }
}

__global__ void nedo_cloth_ee_kernel(
    const float* __restrict__ x,
    const float* __restrict__ cur,
    const int* __restrict__ edges,
    const int* __restrict__ ee_a,
    const int* __restrict__ ee_b,
    const float* __restrict__ params,
    int n_ee,
    int do_val,
    int do_grad,
    int split_grads,
    float* __restrict__ out_vals,
    float* __restrict__ gc,
    float* __restrict__ gf
) {
    __shared__ float svc[128];
    __shared__ float svf[128];
    int tid = threadIdx.x;
    int idx = blockIdx.x * 128 + tid;
    float lvc = 0.0f, lvf = 0.0f;

    if (idx < n_ee) {
        float radius = params[0], stiffness = params[1], friction = params[2], eps_f = params[3], edge_eps = params[4], cutoff_sq = params[5];
        int ea_id = ee_a[idx];
        int eb_id = ee_b[idx];
        int i0 = edges[ea_id * 2], i1 = edges[ea_id * 2 + 1];
        int i2 = edges[eb_id * 2], i3 = edges[eb_id * 2 + 1];
        Vec3 a = load_v3(x, i0), b = load_v3(x, i1);
        Vec3 c = load_v3(x, i2), d = load_v3(x, i3);
        Vec3 alo = v3_min(a, b), ahi = v3_max(a, b);
        Vec3 blo = v3_min(c, d), bhi = v3_max(c, d);
        float dx = fmaxf(0.0f, fmaxf(alo.x - bhi.x, blo.x - ahi.x));
        float dy = fmaxf(0.0f, fmaxf(alo.y - bhi.y, blo.y - ahi.y));
        float dz = fmaxf(0.0f, fmaxf(alo.z - bhi.z, blo.z - ahi.z));
        float gap_d2 = dx * dx + dy * dy + dz * dz;
        if (gap_d2 <= cutoff_sq || !isfinite(gap_d2)) {
            float s, t;
            closest_ee_st(a, b, c, d, edge_eps, s, t);
            Vec3 pa = v3_add(a, v3_scale(v3_sub(b, a), s));
            Vec3 pb = v3_add(c, v3_scale(v3_sub(d, c), t));
            int ids[4] = {i0, i1, i2, i3};
            float w[4] = {1.0f - s, s, t - 1.0f, -t};
            eval_pair_contact_dev(
                v3_sub(pa, pb), ids, w, x, cur, radius, stiffness, friction, eps_f,
                do_val, do_grad, split_grads, lvc, lvf, gc, gf
            );
        }
    }
    if (do_val) {
        svc[tid] = lvc; svf[tid] = lvf;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) { svc[tid] += svc[tid + s]; svf[tid] += svf[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            atomicAdd(&out_vals[0], svc[0]);
            atomicAdd(&out_vals[1], svf[0]);
        }
    }
}
"""


def cloth_contact_simt(
    x: jt.Var,
    current: jt.Var,
    faces_i32: jt.Var,
    edges_i32: jt.Var,
    cloth_pairs,
    radius: float,
    stiffness: float,
    friction: float,
    epsilon: float,
    edge_eps: float,
    cutoff_sq_var: jt.Var,
    *,
    need_value: bool,
    need_grad: bool,
    split_grads: bool,
):
    n_verts = int(x.shape[0])
    n_vt = int(cloth_pairs.vertex_ids.numel())
    n_ee = int(cloth_pairs.edge_a.numel())
    if n_verts == 0 or stiffness == 0.0 or (n_vt == 0 and n_ee == 0):
        z0 = jt.zeros((1,), dtype=jt.float32)[0]
        vc = z0 if need_value else None
        vf = z0 if need_value else None
        gc = jt.zeros((n_verts, 3), dtype=jt.float32) if need_grad else None
        gf = jt.zeros((n_verts, 3), dtype=jt.float32) if (need_grad and split_grads) else None
        return vc, vf, gc, gf

    p5 = jt.array(
        np.array([radius, stiffness, friction, epsilon, edge_eps], dtype=np.float32)
    )
    params = jt.concat((p5, cutoff_sq_var.reshape(1).float32()), dim=0)
    vv = cloth_pairs.vertex_ids if n_vt > 0 else jt.zeros((1,), dtype=jt.int32)
    vf_ids = cloth_pairs.face_ids if n_vt > 0 else jt.zeros((1,), dtype=jt.int32)
    ea = cloth_pairs.edge_a if n_ee > 0 else jt.zeros((1,), dtype=jt.int32)
    eb = cloth_pairs.edge_b if n_ee > 0 else jt.zeros((1,), dtype=jt.int32)
    fc = faces_i32 if int(faces_i32.shape[0]) > 0 else jt.zeros((1, 3), dtype=jt.int32)
    ed = edges_i32 if int(edges_i32.shape[0]) > 0 else jt.zeros((1, 2), dtype=jt.int32)

    dv = 1 if need_value else 0
    dg = 1 if need_grad else 0
    ds = 1 if (need_grad and split_grads) else 0
    do_vt = 1 if n_vt > 0 else 0
    do_ee = 1 if n_ee > 0 else 0
    gc_rows = n_verts if need_grad else 1
    gf_rows = n_verts if (need_grad and split_grads) else 1

    vals_out, gc_out, gf_out = jt.code(
        [(2,), (gc_rows, 3), (gf_rows, 3)],
        [jt.float32, jt.float32, jt.float32],
        [x, current, fc, vv, vf_ids, ed, ea, eb, params],
        cuda_header=_CLOTH_CONTACT_HEADER,
        cuda_src=f"""
            nedo_fill_f32_kernel<<<1, 32>>>(out0_p, 2, 0.0f);
            if ({dg}) {{
                int gn = out1_shape0 * 3;
                nedo_fill_f32_kernel<<<(gn + 255) / 256, 256>>>(out1_p, gn, 0.0f);
            }}
            if ({ds}) {{
                int fn = out2_shape0 * 3;
                nedo_fill_f32_kernel<<<(fn + 255) / 256, 256>>>(out2_p, fn, 0.0f);
            }}
            if ({do_vt}) {{
                int nvt = in3_shape0;
                nedo_cloth_vt_kernel<<<(nvt + 127) / 128, 128>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, in8_p, nvt, {dv}, {dg}, {ds}, out0_p, out1_p, out2_p
                );
            }}
            if ({do_ee}) {{
                int nee = in6_shape0;
                nedo_cloth_ee_kernel<<<(nee + 127) / 128, 128>>>(
                    in0_p, in1_p, in5_p, in6_p, in7_p, in8_p, nee, {dv}, {dg}, {ds}, out0_p, out1_p, out2_p
                );
            }}
        """,
    )
    vc = vals_out[0] if need_value else None
    vf = vals_out[1] if need_value else None
    gc = gc_out if need_grad else None
    gf = gf_out if (need_grad and split_grads) else None
    return vc, vf, gc, gf


_HASH_NARROW_HEADER = _COMMON_DEVICE_HELPERS + r"""
__global__ void nedo_hash_vt_narrow_kernel(
    const float* __restrict__ pos,
    const int* __restrict__ faces,
    const float* __restrict__ f_lo,
    const float* __restrict__ f_hi,
    const int* __restrict__ v_global,
    const int* __restrict__ f_id,
    const float* __restrict__ params,
    int n_cand,
    int check_shared,
    int skip_nv,
    bool* __restrict__ out_keep
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cand) return;
    int vg = v_global[i];
    int fid = f_id[i];
    int i0 = faces[fid * 3], i1 = faces[fid * 3 + 1], i2 = faces[fid * 3 + 2];
    if (check_shared && (vg == i0 || vg == i1 || vg == i2)) {
        out_keep[i] = false;
        return;
    }
    if (skip_nv > 0 && vg >= skip_nv && i0 >= skip_nv) {
        out_keep[i] = false;
        return;
    }
    float r_sq = params[0];
    Vec3 p = load_v3(pos, vg);
    Vec3 flo = load_v3(f_lo, fid), fhi = load_v3(f_hi, fid);
    float dx = fmaxf(0.0f, fmaxf(flo.x - p.x, p.x - fhi.x));
    float dy = fmaxf(0.0f, fmaxf(flo.y - p.y, p.y - fhi.y));
    float dz = fmaxf(0.0f, fmaxf(flo.z - p.z, p.z - fhi.z));
    if (!(dx * dx + dy * dy + dz * dz < r_sq)) {
        out_keep[i] = false;
        return;
    }
    Vec3 bary;
    Vec3 cl = tri_closest_point(load_v3(pos, i0), load_v3(pos, i1), load_v3(pos, i2), p, bary);
    out_keep[i] = v3_norm_sq(v3_sub(p, cl)) < r_sq;
}

__global__ void nedo_hash_ee_narrow_kernel(
    const float* __restrict__ pos,
    const int* __restrict__ src_edges,
    const int* __restrict__ dst_edges,
    const float* __restrict__ s_lo,
    const float* __restrict__ s_hi,
    const float* __restrict__ d_lo,
    const float* __restrict__ d_hi,
    const int* __restrict__ ea_arr,
    const int* __restrict__ eb_arr,
    const int* __restrict__ slot_arr,
    const bool* __restrict__ same_cell,
    const float* __restrict__ params,
    int n_cand,
    int self_query,
    int half_space,
    int skip_nv,
    bool* __restrict__ out_keep
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cand) return;
    int ea = ea_arr[i];
    int eb = eb_arr[i];
    if (self_query) {
        if (half_space) {
            if (same_cell[slot_arr[i]] && ea >= eb) { out_keep[i] = false; return; }
        } else {
            if (ea >= eb) { out_keep[i] = false; return; }
        }
    }
    int a0 = src_edges[ea * 2], a1 = src_edges[ea * 2 + 1];
    int b0 = dst_edges[eb * 2], b1 = dst_edges[eb * 2 + 1];
    if (self_query && (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1)) {
        out_keep[i] = false;
        return;
    }
    if (skip_nv > 0 && a0 >= skip_nv && b0 >= skip_nv) {
        out_keep[i] = false;
        return;
    }
    float r_sq = params[0], eps = params[1];
    Vec3 slo = load_v3(s_lo, ea), shi = load_v3(s_hi, ea);
    Vec3 dlo = load_v3(d_lo, eb), dhi = load_v3(d_hi, eb);
    float dx = fmaxf(0.0f, fmaxf(dlo.x - shi.x, slo.x - dhi.x));
    float dy = fmaxf(0.0f, fmaxf(dlo.y - shi.y, slo.y - dhi.y));
    float dz = fmaxf(0.0f, fmaxf(dlo.z - shi.z, slo.z - dhi.z));
    if (!(dx * dx + dy * dy + dz * dz < r_sq)) {
        out_keep[i] = false;
        return;
    }
    Vec3 pa = load_v3(pos, a0), qa = load_v3(pos, a1);
    Vec3 cb = load_v3(pos, b0), db = load_v3(pos, b1);
    float s, t;
    closest_ee_st(pa, qa, cb, db, eps, s, t);
    Vec3 diff = v3_sub(v3_add(cb, v3_scale(v3_sub(db, cb), t)), v3_add(pa, v3_scale(v3_sub(qa, pa), s)));
    out_keep[i] = v3_norm_sq(diff) < r_sq;
}
"""


def hash_narrow_vt_simt(
    positions: jt.Var,
    faces_i32: jt.Var,
    f_lo: jt.Var,
    f_hi: jt.Var,
    v_global: jt.Var,
    f_id: jt.Var,
    r_sq: float,
    *,
    check_shared_vertex: bool,
    skip_body_body_nv: int,
) -> jt.Var:
    n_cand = int(v_global.numel())
    if n_cand == 0:
        return jt.empty((0,), dtype=jt.bool)
    p_var = jt.array(np.array([r_sq], dtype=np.float32))
    cs = 1 if check_shared_vertex else 0
    sk = int(skip_body_body_nv)
    return jt.code(
        (n_cand,),
        jt.bool,
        [positions, faces_i32, f_lo, f_hi, v_global, f_id, p_var],
        cuda_header=_HASH_NARROW_HEADER,
        cuda_src=f"""
            int nc = in4_shape0;
            nedo_hash_vt_narrow_kernel<<<(nc + 127) / 128, 128>>>(
                in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, nc, {cs}, {sk}, out0_p
            );
        """,
    )


def hash_narrow_ee_simt(
    positions: jt.Var,
    src_edges: jt.Var,
    dst_edges: jt.Var,
    s_lo: jt.Var,
    s_hi: jt.Var,
    d_lo: jt.Var,
    d_hi: jt.Var,
    ea: jt.Var,
    eb: jt.Var,
    slot: jt.Var,
    b_same: jt.Var | None,
    r_sq: float,
    epsilon: float,
    *,
    self_query: bool,
    half: bool,
    skip_body_body_nv: int,
) -> jt.Var:
    n_cand = int(ea.numel())
    if n_cand == 0:
        return jt.empty((0,), dtype=jt.bool)
    p_var = jt.array(np.array([r_sq, epsilon], dtype=np.float32))
    same_var = b_same if (half and b_same is not None) else jt.zeros((1,), dtype=jt.bool)
    sq = 1 if self_query else 0
    hf = 1 if half else 0
    sk = int(skip_body_body_nv)
    return jt.code(
        (n_cand,),
        jt.bool,
        [positions, src_edges, dst_edges, s_lo, s_hi, d_lo, d_hi, ea, eb, slot, same_var, p_var],
        cuda_header=_HASH_NARROW_HEADER,
        cuda_src=f"""
            int nc = in7_shape0;
            nedo_hash_ee_narrow_kernel<<<(nc + 127) / 128, 128>>>(
                in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, in8_p, in9_p, in10_p, in11_p,
                nc, {sq}, {hf}, {sk}, out0_p
            );
        """,
    )
