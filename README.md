# Neural Deformable Optimizer (NeDO) — Huawei Ascend NPU Native Branch (`opt/ascend`)

Hardware-accelerated branch of [Pure-Jittor NeDO](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) eliminating **NPU-to-CPU NumPy host round-trips** and adding **zero-copy CANN `aclnn` + optional Ascend C AI-Vector-Core kernels** (`--backend native`, default under `--backend auto` on Ascend ACL) for **Huawei Ascend 910B NPUs (`Jittor ACL` + CANN 8.x/9.x)**.

Built directly on top of the unified `pure-jittor` engine (`667ba2b`), retaining automatic fallback so the repository runs out-of-the-box with **zero mandatory compilation** while supporting one-command Ascend C shared-library compilation when `bisheng` is present.

---

## Ascend NPU Zero-Host-Roundtrip & Native Extensions

1. **Dense-2D Zero-Host-Roundtrip Body Contact Reduction (`_query_vertex_ball_dense2d` + `_MAX_PAD_DEGREE = 48`)**:
   - Eliminates `body_vpad_max` and `body_reduce_min` (`to_numpy` + `np.maximum.at` / `np.minimum.at`) on Ascend ACL.
   - Peels per-query hit vertices on-device via 2D `jt.argmin`, expands padded incident faces (`_pad_faces_ext`), and evaluates exact `triangle_closest_point` + deterministic smallest-face-ID tie-break purely via 2D NPU `ReduceMin` / `ReduceMax` (`explicit_host_ops = {}`).
2. **100% Device-Side Cloth–Body Cross Spatial Hash (`query_cross_cloth_body`)**:
   - Replaces CPU `to_numpy(positions)` AABB filtering and small/large primitive partitioning with pure device-side Jittor tensor ops for joint cloth–body scenes (`franka`, `kick`).
3. **Sparse 2D NPU `scatter_min_1d` (`nedo/ops.py`)**:
   - Filters active DAT separator truncations (`alpha < 1.0`) on-device; returns immediately in zero-truncation steps and reduces active truncations via bit-exact 2D NPU `ReduceMin` + unique `jt.scatter(..., reduce="add")` with zero CPU transfers.
4. **Zero-Copy CANN `aclnn` Bridge (`nedo/backends/ascend/aclnn_ops.py`)**:
   - Dynamically resolves `aclnnSearchSorted` and `aclnnRepeatInterleaveIntWithDim` from `libopapi.so` via `dlsym` inside Jittor ACL's `jt.code` C++ context (`CreateAclTensor` + active `aclstream`), eliminating `np.searchsorted` / `np.repeat` host copies in spatial hashing.
5. **Optional Ascend C AI-Vector-Core Kernels (`nedo/backends/ascend/ascendc_kernels.cpp`)**:
   - Partitioned multi-core `AscendC` (`dav-c220-vec`) kernels `nedo_scatter_min_kernel` and `nedo_body_reduce_kernel` compiled into `libnedo_ascendc.so` via `python scripts/build_ascend_kernels.py` for extreme high-degree / dense-truncation regimes.

---

## Quick Verification on Huawei Ascend 910B2 / 910B4

```bash
# 1. Inspect / apply Jittor 1.3.11 ACL operator compatibility fixes
python scripts/patch_jittor_acl.py --check
python scripts/patch_jittor_acl.py

# 2. (Optional) Compile Ascend C AI-Vector-Core kernels if CANN bisheng is installed
python scripts/build_ascend_kernels.py --check
python scripts/build_ascend_kernels.py --soc Ascend910B2

# 3. Run 6-family Golden Tests & Zero-Host-Op audit (verifies host_ops == {})
python -m bench.kernels --device ascend --backend native --output outputs/ascend_kernels.json

# 4. Run unit + quick regression suite
pytest -q
python -m bench.score --quick --device ascend --backend native --output outputs/quick_ascend

# 5. Compare native zero-host-roundtrip vs baseline optimized on official scenes
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-05.pt --device ascend --backend optimized --steps 60 --output outputs/sphere_opt
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-05.pt --device ascend --backend native --steps 60 --output outputs/sphere_nat
python infer.py --config examples/configs/franka.yaml --weights checkpoints/2026-12-05.pt --device ascend --backend native --steps 60 --output outputs/franka_nat
```

---

## License

Apache-2.0 (see [`LICENSE`](./LICENSE)).
