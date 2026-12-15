# Neural Deformable Optimizer (NeDO) — Jittor (`opt/musa`)

**NeDO-Jittor (`opt/musa`)** is the **Moore Threads MUSA** hardware-accelerated branch of [NeDO-Jittor](https://github.com/baiiXin/nedo-jittor), reimplementing [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) on top of the unified Pure-Jittor engine with **warp-size-agnostic native SIMT `jt.code` kernels** (`mcc` / `nvcc`). It runs all **15/15** official examples and end-to-end training on **Moore Threads MTT S4000 (48 GB, MUSA 5.2)** without PyTorch, Triton, or NVIDIA Warp, accelerating key collision/physics kernels by up to **19.8×** and end-to-end steps by up to **9.1×** over unoptimized Pure-Jittor. *(For maximum MUSA speed via `torch_musa` + `warp-musa` + `MUSAGraph`, see also [`baiiXin/nedo-musa`](https://github.com/baiiXin/nedo-musa).)*

| Branch | Target Hardware | Kernel Stack | Positioning |
|---|---|---|---|
| [**`main`**](https://github.com/baiiXin/nedo-jittor/tree/main) | NVIDIA CUDA GPUs (`sm_80+`) | Jittor + CUDA/CUB + Warp + Triton | Maximum NVIDIA throughput (**1.30×** faster than PyTorch across all 15 examples) |
| [**`pure-jittor`**](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) | CUDA / CPU / MUSA / Ascend | 100% Pure Jittor Tensor Ops (`0` C++/CUDA/Triton/Warp) | Zero-compilation cross-hardware baseline & automated CI suite |
| [**`opt/musa`**](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) *(Current)* | Moore Threads MUSA (& CUDA) | Pure Jittor + warp-size-agnostic `jt.code` SIMT (`mcc`/`nvcc`) | Jittor on MTT S4000/S5000 (see also native [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) |
| [**`opt/ascend`**](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) | Huawei Ascend 910B NPUs | Pure Jittor + zero-host-roundtrip `aclnn` & Ascend C | Jittor ACL / CANN 8.x–9.x NPU acceleration (`0` CPU fallbacks) |

[Official NeDO Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

## What's Changed

| Component | Original ([zhojyu/nedo](https://github.com/zhojyu/nedo)) | Ours (NeDO-Jittor `opt/musa`) |
|---|---|---|
| Deep Learning Runtime | PyTorch 2.x (`cuda`) + `torch.compile` | Jittor + `IGLICT/Jittor_MUSA` (`--device musa\|cuda`, patched via `scripts/patch_jittor_musa.py`) |
| Elasticity Gradients | NVIDIA Warp (`elasticity_gradient`) | Native 128-thread SIMT `jt.code` (`stretching_terms_simt` / `bending_terms_simt`, **`19.8×`** vs. pure Jittor) |
| GNN Neighbor Aggregation | Triton 4-stage fused GNN (`warpSize=32`) | Fused forward/backward `CSRNeighborMean` (`jt.Function` SIMT kernel, **`2.15×`**, zero 32-lane masks) |
| Spatial-Hash Collision | Triton grid + CUB radix sort | 14-offset half-space spatial hash + `hash_narrow_vt_simt` / `hash_narrow_ee_simt` (**`2.30×`**, `symdiff = 0`) |
| Body Contact Query | NVIDIA Warp BVH (`wp.Mesh`) | Exact vertex-ball centered GEMM + 2-pass IEEE-754 `atomicMin` `body_reduce_candidates_simt` (**`174×`** body query speedup on `sphere`) |
| DAT Projection & Cloth Contact | NVIDIA Warp (`DAT` + `cloth_vt/ee_gradient`) | Zero-sync `dat_fractions_simt` + `cloth_contact_simt` (`atomicMin` TOI + contact/friction, **`19.4×`**) + narrow-band `active_pairs` |
| Training Reductions & Batching | `torch.compile` + `index_add` | Two-stage contention-free `segment_reduce_1d` + packed multi-episode `Muon` / `AdamW` (**`2.20×`** at `bs=8`) |

## Benchmarks

### 1. Native SIMT Kernel Golden Parity & Speedup (`--backend native` vs. `--backend optimized`)

All `nedo/backends/musa/kernels.py` operators use `block=128` with **zero `__shfl_*` or 32-lane warp assumptions** (safe across MTT S4000 `warpSize = 128`, MTT S5000 `warpSize = 32`, and NVIDIA `warpSize = 32`) and automatic fallback if `mcc`/`nvcc` is absent:

| Submodule / Benchmark | `optimized` (Pure Jittor) | `native` (SIMT `jt.code`) | Speedup | Error vs. Reference Golden | Status |
|---|---:|---:|---:|---|---|
| **Elasticity Gradients (Stretch + Bend)** | 1.087 ms | **0.055 ms** | **19.8×** | `max_err = 1.64e-7` | PASS |
| **GNN `CSRNeighborMean` (Fwd + Bwd)** | 0.086 ms | **0.040 ms** | **2.15×** | `fwd/bwd max_err = 2.38e-7` | PASS |
| **Body Contact Candidate Reduction** | 6.722 ms | **4.610 ms** | **1.46×** | `clearance_err = 5.96e-8` | PASS |
| **Spatial-Hash VT + EE Narrowphase** | 6.832 ms | **2.974 ms** | **2.30×** | `vt_symdiff = 0`, `ee_symdiff = 0` | PASS |
| **DAT Projection + Cloth Contact/Friction** | 10.261 ms | **0.529 ms** | **19.4×** | `grad_rel_err = 2.70e-5` | PASS |
| **Official `basketball` (60 steps, warm)** | 373.00 ms/step | **127.86 ms/step** | **2.92×** | `RMS = 0.13 mm`, `Δp99 = 0.0002` | PASS |

### 2. Moore Threads MTT S4000 (48 GB, MUSA 5.2.0) Real-Hardware Verification

Tested on a single **Moore Threads MTT S4000** (`Driver & MUSA Toolkit 5.2.0`, `mcc` + `mublas` + `murand`, `checkpoints/2026-12-05.pt`). All **15 / 15** official examples pass end-to-end verification with `status = complete` and `bad_edge_fraction = 0.0`:

| Workload / Scene on MTT S4000 | Baseline Pure-Jittor | `opt/musa` on MTT S4000 | Speedup | Physical / Quality Metrics | Status |
|---|---:|---:|---:|---|---|
| `benchmark_hardware.py` (`cloth_body_infer`) | 1,152.5 ms/step | **221.5 ms/step** | **5.20×** | **8/8 PASS**, primitive errors `0.0` | PASS |
| `teapot-flat` (Full 480 steps) | 30.7 ms/step (`36.4 s`) | **25.8 ms/step (`11.7 s`)** | **1.19×** | `edge_p99 = 1.0000`, `bad_edge = 0.0` | PASS |
| `beam-mass-ratio` (Full 240 steps) | 74.3 ms/step (`24.7 s`) | **67.6 ms/step (`15.8 s`)** | **1.10×** | `edge_p99 = 1.0222`, `bad_edge = 0.0` | PASS |
| `twist` (Warm steady step) | 109.6 ms/step | **97.0 ms/step** | **1.13×** | `edge_p99 = 1.0032`, `bad_edge = 0.0` | PASS |
| `sphere` (5-layer cloth + sphere + ground) | 3,653.3 ms/step | **400.1 ms/step** | **9.13×** | `body_max_depth = 0.0 mm`, `bad_edge = 0.0` | PASS |
| `rumba` (14-panel stitched dress) | 5,274.3 ms/step | **646.3 ms/step** | **8.16×** | `edge_p99 = 1.1396`, `body_max_depth = 0.0 mm` | PASS |
| `train.py --device musa` (`batch_size=8`) | 535.2 ms/step | **242.9 ms/step** | **2.20×** | `100%` accepted, `--resume` verified | PASS |
| **All 15 Official Scenes (`two-layers` .. `kick`)** | — | **15/15 Complete** | — | `bad_edge_fraction = 0.0` across all 15 scenes | **15/15 PASS** |

## Quick Start

### Installation

On a Moore Threads GPU server with MUSA Toolkit `5.x` and [`IGLICT/Jittor_MUSA`](https://github.com/IGLICT/Jittor_MUSA) installed:

```bash
git clone -b opt/musa https://github.com/baiiXin/nedo-jittor.git
cd nedo-jittor
pip install numpy scipy PyYAML trimesh pyvista imageio-ffmpeg pytest

# Inspect and apply MUSA 5.x enum/switch compiler compatibility fixes to Jittor_MUSA
python scripts/patch_jittor_musa.py --check
python scripts/patch_jittor_musa.py
```

### Run Examples & Kernel Golden Tests

Unpack [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) into `../nedo-examples/`:

```bash
# 1. Verify all 6 native SIMT kernel families against Golden reference
python -m bench.kernels --device musa --backend native --output outputs/musa_kernels.json

# 2. Run official examples & preview rendering on MTT S4000
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --device musa --backend native --output outputs/teapot-flat
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-05.pt --device musa --backend native --output outputs/sphere
python render.py outputs/teapot-flat
```

## Compatibility & Limitations

- **Full Feature Support & Automatic Fallback:** Supports all 15 official scenes, official `.pt` checkpoints, `prepare_data.py`, `train.py` (`--resume`), and `render.py`. If `mcc`/`nvcc` compilation is unavailable, `--backend auto` transparently falls back to `--backend optimized` (Pure-Jittor).
- **MUSA Runtime Teardown & Native Alternative:** `Jittor_MUSA` on MUSA 5.2 can occasionally hang during Python C++ `atexit` destructor teardown after files are saved; entrypoints flush outputs and exit cleanly on MUSA. Because `Jittor_MUSA` lacks graph capture and `muBLAS` FP16 TensorCore fusion, users seeking maximum production speed on MTT S4000/S5000 (~`7.5×` of RTX 4090 across all 15 full-length scenes and `35 ms/step` 500k training) should use [`baiiXin/nedo-musa`](https://github.com/baiiXin/nedo-musa).

## Acknowledgements

- Original paper and implementation: **Neural Deformable Optimizer** ([zhojyu/nedo](https://github.com/zhojyu/nedo)) by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, and Anka He Chen† ([Paper](https://zhoujingyu.com/nedo.pdf)).
- Divide and Truncate (DAT) in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton); MUSA Jittor backend builds upon [`IGLICT/Jittor_MUSA`](https://github.com/IGLICT/Jittor_MUSA). Scene and training datasets originate from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and [SMPL](https://smpl.is.tue.mpg.de).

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
