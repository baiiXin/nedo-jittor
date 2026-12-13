# Zero-copy CANN aclnn & Ascend C custom kernel bridge on Jittor's active aclrtStream.

from pathlib import Path
import jittor as jt
import numpy as np

_SEARCHSORTED_OK: bool | None = None
_REPEAT_OK: bool | None = None
_ASCENDC_OK: bool | None = None


def ascendc_so_path() -> Path:
    return Path(__file__).resolve().with_name("libnedo_ascendc.so")


_ACL_BRIDGE_HEADER = r"""
#include <dlfcn.h>
#include "acl/aclops/aclops.h"

namespace nedo_acl {

typedef aclnnStatus (*SearchSortedWsFn)(
    const aclTensor*, const aclTensor*, bool, bool, const aclTensor*, aclTensor*, uint64_t*, aclOpExecutor**
);
typedef aclnnStatus (*SearchSortedRunFn)(void*, uint64_t, aclOpExecutor*, aclrtStream);

typedef aclnnStatus (*RepeatInterleaveWsFn)(
    const aclTensor*, int64_t, int64_t, aclTensor*, uint64_t*, aclOpExecutor**
);
typedef aclnnStatus (*RepeatInterleaveRunFn)(void*, uint64_t, aclOpExecutor*, aclrtStream);

typedef int (*AscendCScatterMinFn)(
    void* stream, const int32_t* idx, const float* src, int32_t n_src, float* out, int32_t n_out, float init_val
);
typedef int (*AscendCBodyReduceFn)(
    void* stream, const float* pts, const int32_t* q_idx, const int32_t* tri_idx,
    const float* pa, const float* pb, const float* pc,
    const float* tri_lo, const float* tri_hi, const float* ref_d2,
    const float* best_d2_in, const int32_t* best_face_in,
    int32_t n_cand, int32_t n_pts, float* out_d2, int32_t* out_face
);

inline void* open_ascendc_lib(const char* path) {
    static void* handle = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    }
    return handle;
}

} // namespace nedo_acl
"""


def _run_acl_searchsorted_raw(sorted_seq: jt.Var, values: jt.Var, right: bool) -> tuple[jt.Var, int]:
    out = jt.empty(values.shape, dtype=jt.int32)
    status = jt.zeros((1,), dtype=jt.int32)
    r_flag = "true" if right else "false"
    jt.code(
        outputs=[out, status],
        inputs=[sorted_seq, values],
        cuda_header=_ACL_BRIDGE_HEADER,
        cuda_src=f"""
            static auto ws_fn = reinterpret_cast<nedo_acl::SearchSortedWsFn>(
                dlsym(RTLD_DEFAULT, "aclnnSearchSortedGetWorkspaceSize")
            );
            static auto run_fn = reinterpret_cast<nedo_acl::SearchSortedRunFn>(
                dlsym(RTLD_DEFAULT, "aclnnSearchSorted")
            );
            int32_t ok = 0;
            if (ws_fn && run_fn) {{
                std::vector<int64_t> s0 = {{in0_shape0}};
                std::vector<int64_t> s1 = {{in1_shape0}};
                aclTensor *t_seq = nullptr, *t_val = nullptr, *t_out = nullptr;
                if (CreateAclTensor(s0, in0->mem_ptr, in0->size, get_dtype(in0->dtype()), &t_seq, false) == ACL_SUCCESS &&
                    CreateAclTensor(s1, in1->mem_ptr, in1->size, get_dtype(in1->dtype()), &t_val, false) == ACL_SUCCESS &&
                    CreateAclTensor(s1, out0->mem_ptr, out0->size, get_dtype(out0->dtype()), &t_out, false) == ACL_SUCCESS) {{
                    uint64_t ws = 0;
                    aclOpExecutor* exec = nullptr;
                    if (ws_fn(t_seq, t_val, true, {r_flag}, nullptr, t_out, &ws, &exec) == ACL_SUCCESS) {{
                        if (ws > 0) mallocWorkSpace(ws);
                        if (run_fn(workspaceAddr, ws, exec, aclstream) == ACL_SUCCESS) ok = 1;
                    }}
                }}
                if (t_seq) aclDestroyTensor(t_seq);
                if (t_val) aclDestroyTensor(t_val);
                if (t_out) aclDestroyTensor(t_out);
            }}
            aclrtMemcpyAsync(out1->mem_ptr, sizeof(int32_t), &ok, sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
        """,
    )
    return out, int(status.numpy().ravel()[0])


def acl_searchsorted(sorted_seq: jt.Var, values: jt.Var, *, right: bool = False) -> jt.Var | None:
    global _SEARCHSORTED_OK
    if _SEARCHSORTED_OK is False:
        return None
    if int(values.numel()) == 0:
        return jt.empty((0,), dtype=jt.int32)
    if _SEARCHSORTED_OK is None:
        try:
            s_probe = jt.array(np.array([10, 20, 30], dtype=np.int32))
            v_probe = jt.array(np.array([5, 20, 25], dtype=np.int32))
            o_l, ok_l = _run_acl_searchsorted_raw(s_probe, v_probe, False)
            o_r, ok_r = _run_acl_searchsorted_raw(s_probe, v_probe, True)
            _SEARCHSORTED_OK = bool(
                ok_l == 1 and ok_r == 1
                and np.array_equal(o_l.numpy(), np.array([0, 1, 2], dtype=np.int32))
                and np.array_equal(o_r.numpy(), np.array([0, 2, 2], dtype=np.int32))
            )
        except Exception:
            _SEARCHSORTED_OK = False
        if not _SEARCHSORTED_OK:
            return None
    out, ok = _run_acl_searchsorted_raw(sorted_seq, values, right)
    return out if ok == 1 else None


def _run_acl_repeat_raw(counts_i64: jt.Var, total: int) -> tuple[jt.Var, int]:
    out = jt.empty((total,), dtype=jt.int64)
    status = jt.zeros((1,), dtype=jt.int32)
    jt.code(
        outputs=[out, status],
        inputs=[counts_i64],
        cuda_header=_ACL_BRIDGE_HEADER,
        cuda_src=f"""
            static auto ws_fn = reinterpret_cast<nedo_acl::RepeatInterleaveWsFn>(
                dlsym(RTLD_DEFAULT, "aclnnRepeatInterleaveIntWithDimGetWorkspaceSize")
            );
            static auto run_fn = reinterpret_cast<nedo_acl::RepeatInterleaveRunFn>(
                dlsym(RTLD_DEFAULT, "aclnnRepeatInterleaveIntWithDim")
            );
            int32_t ok = 0;
            if (ws_fn && run_fn) {{
                std::vector<int64_t> s0 = {{in0_shape0}};
                std::vector<int64_t> s1 = {{out0_shape0}};
                aclTensor *t_rep = nullptr, *t_out = nullptr;
                if (CreateAclTensor(s0, in0->mem_ptr, in0->size, get_dtype(in0->dtype()), &t_rep, false) == ACL_SUCCESS &&
                    CreateAclTensor(s1, out0->mem_ptr, out0->size, get_dtype(out0->dtype()), &t_out, false) == ACL_SUCCESS) {{
                    uint64_t ws = 0;
                    aclOpExecutor* exec = nullptr;
                    if (ws_fn(t_rep, 0, {int(total)}, t_out, &ws, &exec) == ACL_SUCCESS) {{
                        if (ws > 0) mallocWorkSpace(ws);
                        if (run_fn(workspaceAddr, ws, exec, aclstream) == ACL_SUCCESS) ok = 1;
                    }}
                }}
                if (t_rep) aclDestroyTensor(t_rep);
                if (t_out) aclDestroyTensor(t_out);
            }}
            aclrtMemcpyAsync(out1->mem_ptr, sizeof(int32_t), &ok, sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
        """,
    )
    return out, int(status.numpy().ravel()[0])


def acl_expand_slots(counts: jt.Var, cum: jt.Var | None, total: int) -> tuple[jt.Var, jt.Var] | None:
    if total == 0:
        empty = jt.empty((0,), dtype=jt.int32)
        return empty, empty
    if cum is None:
        cum = jt.cumsum(counts.int32(), dim=0)
    k = jt.arange(0, total, dtype=jt.int32)
    slot = acl_searchsorted(cum, k, right=True)
    if slot is not None:
        starts = cum - counts.int32()
        return slot, k - starts[slot]
    return None


def ascendc_library_loaded() -> bool:
    global _ASCENDC_OK
    if _ASCENDC_OK is not None:
        return _ASCENDC_OK
    so = ascendc_so_path()
    _ASCENDC_OK = so.is_file()
    return _ASCENDC_OK


def acl_scatter_min_1d(idx: jt.Var, src: jt.Var, dim_size: int, init_val: float) -> jt.Var | None:
    if not ascendc_library_loaded() or dim_size == 0:
        return None
    n_src = int(src.numel())
    if n_src == 0:
        return jt.full((dim_size,), float(init_val), dtype=jt.float32)
    so_str = str(ascendc_so_path())
    out = jt.empty((dim_size,), dtype=jt.float32)
    status = jt.zeros((1,), dtype=jt.int32)
    jt.code(
        outputs=[out, status],
        inputs=[idx.int32(), src.float32()],
        cuda_header=_ACL_BRIDGE_HEADER,
        cuda_src=f"""
            int32_t ok = 0;
            void* h = nedo_acl::open_ascendc_lib("{so_str}");
            if (h) {{
                auto fn = reinterpret_cast<nedo_acl::AscendCScatterMinFn>(dlsym(h, "nedo_ascendc_scatter_min_f32"));
                if (fn && fn(aclstream, in0_p, in1_p, in0_shape0, out0_p, out0_shape0, {float(init_val)}f) == 0) {{
                    ok = 1;
                }}
            }}
            aclrtMemcpyAsync(out1->mem_ptr, sizeof(int32_t), &ok, sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
        """,
    )
    return out if int(status.numpy().ravel()[0]) == 1 else None


def ascendc_body_reduce(
    pts: jt.Var,
    q_idx: jt.Var,
    tri_idx: jt.Var,
    pa: jt.Var,
    pb: jt.Var,
    pc: jt.Var,
    tri_lo: jt.Var,
    tri_hi: jt.Var,
    ref_d2: jt.Var,
    best_d2: jt.Var,
    best_face: jt.Var,
    n_pts: int,
) -> tuple[jt.Var, jt.Var] | None:
    if not ascendc_library_loaded() or int(q_idx.numel()) == 0 or n_pts == 0:
        return None
    so_str = str(ascendc_so_path())
    out_d2 = jt.empty((n_pts,), dtype=jt.float32)
    out_face = jt.empty((n_pts,), dtype=jt.int32)
    status = jt.zeros((1,), dtype=jt.int32)
    jt.code(
        outputs=[out_d2, out_face, status],
        inputs=[
            pts.float32(), q_idx.int32(), tri_idx.int32(),
            pa.float32(), pb.float32(), pc.float32(),
            tri_lo.float32(), tri_hi.float32(), ref_d2.float32(),
            best_d2.float32(), best_face.int32(),
        ],
        cuda_header=_ACL_BRIDGE_HEADER,
        cuda_src=f"""
            int32_t ok = 0;
            void* h = nedo_acl::open_ascendc_lib("{so_str}");
            if (h) {{
                auto fn = reinterpret_cast<nedo_acl::AscendCBodyReduceFn>(dlsym(h, "nedo_ascendc_body_reduce"));
                if (fn && fn(
                    aclstream, in0_p, in1_p, in2_p, in3_p, in4_p, in5_p,
                    in6_p, in7_p, in8_p, in9_p, in10_p, in1_shape0, out0_shape0, out0_p, out1_p
                ) == 0) {{
                    ok = 1;
                }}
            }}
            aclrtMemcpyAsync(out2->mem_ptr, sizeof(int32_t), &ok, sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
        """,
    )
    if int(status.numpy().ravel()[0]) == 1:
        return out_d2, out_face
    return None
