# Neural Deformable Optimizer (NeDO) — Jittor (`opt/ascend`)

**NeDO-Jittor (`opt/ascend`)** is the **Huawei Ascend NPU** hardware-accelerated branch of [NeDO-Jittor](https://github.com/baiiXin/nedo-jittor), reimplementing [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) for **Ascend 910B NPUs (`Jittor ACL` + CANN 8.x/9.x)**. It eliminates all `4,132` NPU-to-CPU operator fallbacks and host NumPy round-trips via dense-2D NPU reductions, zero-copy `aclnn` (`libopapi.so`) operator bindings, and optional Ascend C AI-Vector-Core kernels—passing all **15/15** official examples and end-to-end self-supervised training on Ascend 910B2 without PyTorch or `torch_npu`.

| Branch | Target Hardware | Kernel Stack | Positioning |
|---|---|---|---|
| [**`main`**](https://github.com/baiiXin/nedo-jittor/tree/main) | NVIDIA CUDA GPUs (`sm_80+`) | Jittor + CUDA/CUB + Warp + Triton | Maximum NVIDIA throughput (**1.30×** faster than PyTorch across all 15 examples) |
| [**`pure-jittor`**](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) | CUDA / CPU / MUSA / Ascend | 100% Pure Jittor Tensor Ops (`0` C++/CUDA/Triton/Warp) | Zero-compilation cross-hardware baseline & automated CI suite |
| [**`opt/musa`**](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) | Moore Threads MUSA (& CUDA) | Pure Jittor + warp-size-agnostic `jt.code` SIMT (`mcc`/`nvcc`) | Jittor on MTT S4000/S5000 (see also native [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) |
| [**`opt/ascend`**](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) *(Current)* | Huawei Ascend 910B NPUs | Pure Jittor + zero-host-roundtrip `aclnn` & Ascend C | Jittor ACL / CANN 8.x–9.x NPU acceleration (`0` CPU fallbacks) |

[Official NeDO Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

## What's Changed

| Component | Original ([zhojyu/nedo](https://github.com/zhojyu/nedo)) | Ours (NeDO-Jittor `opt/ascend`) |
|---|---|---|
| Deep Learning Runtime | PyTorch 2.x (`cuda`) + `torch.compile` | Jittor ACL (`--device ascend\|acl`, CANN 8.x/9.x, patched via `scripts/patch_jittor_acl.py`) |
| GNN & Segment Aggregations | Triton fused GNN / `reindex_reduce` | `StaticGatherScatter` + `_GatherNeighborMean` + `aclnnScatter` (**`4,132 -> 0` CPU fallbacks**, unblocking NPU backprop) |
| Spatial-Hash Search & Expansion | Triton grid + CUB scan | Zero-copy `dlsym` CANN `libopapi.so` (`aclnnSearchSorted` / `aclnnRepeatInterleaveIntWithDim`) + device-side `expand_slots` (`9×` faster) |
| Body Contact Query | NVIDIA Warp BVH (`wp.Mesh`) | Zero-host-roundtrip `_query_vertex_ball_dense2d` (`_MAX_PAD_DEGREE = 48`) + optional `AscendC` `nedo_body_reduce_kernel` |
| Coupled Cloth–Body CCD (`BodyDAT`) | Unified joint spatial hash | Decoupled cloth self-contact & AABB-culled cloth-body `query_cross_cloth_body` (**`>8×` faster** on `kick`) + SliceV2 aliasing guard |
| DAT Truncation (`scatter_min_1d`) | NVIDIA Warp `atomic_min` | Active-pair filtered sparse 2D NPU `ReduceMin` + optional `AscendC` `nedo_scatter_min_kernel` (`dav-c220-vec`) |
| Volumetric `TetEnergy` & `Solver` | Warp `mat33` + in-place `setitem` | Pure-FP32 vector contractions (avoiding `aclnnBatchMatMul` HF32 drift) + functional `Solver.predict` + `jt.gather` `vec_cross` (`8×` faster) |

## Benchmarks

**Testbed:** Huawei Ascend 910B2 (64 GB HBM, Kunpeng-920 192-core `aarch64`, CANN `8.2.RC1`, Jittor `1.3.11` ACL, **zero PyTorch / `torch_npu`**) and Huawei Ascend 910B4 (32 GB HBM, CANN `9.2.1`), using official `checkpoints/2026-12-05.pt`.

### 1. Submodule Golden Parity & Zero-Host-Roundtrip Audit (`bench.kernels`)

| Check / Submodule | Unpatched Pure-Jittor on Ascend | `opt/ascend` on Ascend 910B2 | Numerical Parity & Audit Result | Status |
|---|---|---|---|---|
| **NPU Operator Execution Audit** | `4,132` CPU fallbacks, `13` ACLNN errors | **`0` CPU fallbacks, `0` ACLNN errors** | `explicit_host_ops == {}` across full solver step | PASS |
| **`BodyContactQuery` & `DAT` Truncation** | NumPy `to_numpy` host reductions | **100% on-NPU dense-2D + `aclnn`** | Max error vs. Golden reference = **`0.0`** (bit-exact) | PASS |
| **`TetEnergy` & Cloth Elasticity** | HF32 matmul drift (`p99 = 1.0487 / 2.1330`) | **Pure FP32 contraction (`583.2 / 1,152.3 ms`)** | Exact `edge_p99 = 1.0250` (`tet`) & `1.0000` (`cloth`, **`3.86×` faster**) | PASS |
| **Muon + AdamW Training Step** | Crashed (`CPU op and GPU op cannot be fused`) | **100% NPU forward/backward (`137.1 ms`)** | `train.py --device acl` (`bs=2` & `bs=8`) + `--resume` 100% accepted | PASS |

### 2. Official Examples & Training Verification on Huawei Ascend 910B2

All **15 / 15** official examples complete verification on Ascend 910B2 (`~3.5 GB` HBM) with `status = complete`, `bad_edge_fraction = 0.0`, and zero dropped contact pairs:

| Workload / Example on Ascend 910B2 | Baseline ACL | `opt/ascend` | Speedup | Physical Accuracy (`edge_p99` / Depth) | Status |
|---|---:|---:|---:|---|---|
| `teapot-flat` (Full 480 steps) | 125.7 ms/step | **81.6 ms/step (`41.0 s`)** | **1.54×** | Final `edge_p99 = 1.0001`, `bad_edge = 0.0` (faster than Xeon CPU `49.3 s`) | PASS |
| `beam-mass-ratio` (Full 240 steps) | 327.8 ms/step | **240.4 ms/step (`58.4 s`)** | **1.36×** | Final `edge_p99 = 1.0222`, `bad_edge = 0.0` | PASS |
| `beam-stiffness-ratio` (Full 240 steps) | — | **Full rollout (`61.9 s`)** | — | Final `edge_p99 = 1.8839`, `bad_edge = 0.0` | PASS |
| `twist` (Warm steady step) | 687.8 ms/step | **501.0 ms/step** | **1.37×** | `edge_p99 = 1.0024`, `bad_edge = 0.0` | PASS |
| `sphere` (Warm steady / warmup) | 3,533.9 ms (`31.0 s` init) | **2,913.2 ms (`6.2 s` init)** | **1.21×** (**5.0×** init) | `body_max_depth = 0.0 mm`, `bad_edge = 0.0` | PASS |
| `rumba` (14-panel stitched dress) | 12,508.7 ms (`35.9 s` init) | **5,528.4 ms (`6.1 s` init)** | **2.26×** (**5.9×** init) | `edge_p99 = 1.1508`, `body_max_depth = 0.0 mm` | PASS |
| `kick` (`JointBody` + `BodyDAT`, 5 steps = 200 iters) | >4,600 s | **596.9 s** | **>8.0×** | `edge_p99 = 1.1914`, `body_max_depth = 0.0 mm`, `bad_edge = 0.0` | PASS |
| `train.py --device acl` (`bs=2` / `bs=8`, 28k verts) | Crashed | **332.2 / 609.6 ms/step** | — | `0` CPU fallbacks, `100%` accepted, `--resume` verified | PASS |
| **All 15 Official Scenes (`two-layers` .. `kick`)** | — | **15/15 Complete** | — | `bad_edge_fraction = 0.0` across all 15 scenes | **15/15 PASS** |

## Quick Start

### Installation

On an Ascend 910B server with CANN `8.x`/`9.x` (`source /usr/local/Ascend/ascend-toolkit/set_env.sh`) and `Jittor ACL` installed:

```bash
git clone -b opt/ascend https://github.com/baiiXin/nedo-jittor.git
cd nedo-jittor
pip install numpy scipy PyYAML trimesh pyvista imageio-ffmpeg pytest

# 1. Inspect and apply Jittor 1.3.11 ACL wrapper fixes (1D amax/amin, getitem recursion, where/stack)
python scripts/patch_jittor_acl.py --check
python scripts/patch_jittor_acl.py

# 2. (Optional) Compile Ascend C AI-Vector-Core kernels when CANN `bisheng` is available
python scripts/build_ascend_kernels.py --soc Ascend910B2
```

### Run Examples & Zero-Host-Op Audit

Unpack [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) into `../nedo-examples/`:

```bash
# Verify Golden parity & zero NPU-to-CPU host round-trips (host_ops == {})
python -m bench.kernels --device ascend --backend native --output outputs/ascend_kernels.json

# Run official rollout & training on Ascend NPU
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --device ascend --backend native --output outputs/teapot-flat
python train.py --config train.yaml --output outputs/train_acl --device acl --steps 30
```

## Compatibility & Limitations

- **Out-of-the-Box Execution + Optional Ascend C:** Runs with **zero mandatory custom compilation** via dense-2D NPU ops and dynamic `dlsym` `libopapi.so` (`aclnn`) bindings; if `libnedo_ascendc.so` is built via `bisheng`, `--backend native` automatically activates the multi-core Ascend C vector kernels.
- **Jittor ACL Dynamic-Shape Graph Overhead:** Jittor 1.3.11 ACL executes dynamic-shape spatial-hash outputs eagerly through CANN `aclnn` without static graph capture, so multi-million-pair contact scenes (`basketball`, `kick`) remain slower than CUDA Graph execution on [`main`](https://github.com/baiiXin/nedo-jittor/tree/main).

## Acknowledgements

- Original paper and implementation: **Neural Deformable Optimizer** ([zhojyu/nedo](https://github.com/zhojyu/nedo)) by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, and Anka He Chen† ([Paper](https://zhoujingyu.com/nedo.pdf)).
- Divide and Truncate (DAT) in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton). Scene and training datasets originate from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and [SMPL](https://smpl.is.tue.mpg.de).

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title  = {{Neural Deformable Optimizer}},
  year   = {2026},
  url    = {https://zhoujingyu.com/nedo.pdf}
}
```

## License

Source code is licensed under the [Apache License 2.0](LICENSE). Example assets and third-party training datasets remain subject to their respective upstream licenses and non-commercial research terms.
