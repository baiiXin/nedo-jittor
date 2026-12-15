# Neural Deformable Optimizer (NeDO) — Jittor (`pure-jittor`)

**NeDO-Jittor (`pure-jittor`)** is a 100% hardware-portable, Pure-[Jittor](https://github.com/Jittor/jittor) reimplementation of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo). It replaces all PyTorch, Triton, NVIDIA Warp, and custom CUDA/C++ kernels with standard Jittor tensor operators (`jt.Var`, `matmul`, `argsort`, `searchsorted`, `reindex_reduce`, `scatter`), running out of the box across **NVIDIA CUDA GPUs**, **x86_64/ARM64 CPUs**, **Moore Threads MUSA GPUs**, and **Huawei Ascend CANN NPUs** with full CLI, YAML, and `.pt` checkpoint compatibility.

| Branch | Target Hardware | Kernel Stack | Positioning |
|---|---|---|---|
| [**`main`**](https://github.com/baiiXin/nedo-jittor/tree/main) | NVIDIA CUDA GPUs (`sm_80+`) | Jittor + CUDA/CUB + Warp + Triton | Maximum NVIDIA throughput (**1.30×** faster than PyTorch across all 15 examples) |
| [**`pure-jittor`**](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) *(Current)* | CUDA / CPU / MUSA / Ascend | 100% Pure Jittor Tensor Ops (`0` C++/CUDA/Triton/Warp) | Zero-compilation cross-hardware baseline & automated CI suite |
| [**`opt/musa`**](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) | Moore Threads MUSA (& CUDA) | Pure Jittor + warp-size-agnostic `jt.code` SIMT (`mcc`/`nvcc`) | Jittor on MTT S4000/S5000 (see also native [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) |
| [**`opt/ascend`**](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) | Huawei Ascend 910B NPUs | Pure Jittor + zero-host-roundtrip `aclnn` & Ascend C | Jittor ACL / CANN 8.x–9.x NPU acceleration (`0` CPU fallbacks) |

[Official NeDO Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

## What's Changed

| Component | Original ([zhojyu/nedo](https://github.com/zhojyu/nedo)) | Ours (NeDO-Jittor `pure-jittor`) |
|---|---|---|
| Deep Learning & Tensor Runtime | PyTorch 2.x + `torch.compile` | Pure Jittor (`>=1.3.10`) meta-operators (**zero PyTorch / Triton / Warp / `jt.code`**) |
| Device & Backend Dispatch | CUDA / CPU (`torch.device`) | Unified `--device auto\|cuda\|musa\|ascend\|rocm\|mps\|cpu` + `--backend optimized\|jittor` |
| Checkpoint & Asset I/O | `torch.load` / `torch.save` | Pure-Python PyTorch ZIP `.pt` reader & protocol-4 pickle writer |
| Neural Inference (`LearnedOptimizer`) | Triton 4-stage fused CUDA kernel | Vectorized Jittor GNN with static gather-scatter neighbor aggregation & `scalar_var` compile guards |
| Spatial-Hash Collision (`Detector` / `BodyDAT`) | Triton grid + CUB radix sort | Batched `int32`-safe Jittor spatial hash (`argsort` + `searchsorted`) + 14-offset half-space EE culling |
| Body Contact (`BodyContactQuery`) | NVIDIA Warp BVH (`wp.Mesh`) | Exact vertex-ball centered GEMM culling + vectorized point-triangle projection & parity sign |
| Physics Energy & DAT Truncation | NVIDIA Warp kernels + CUDA Graph | Vectorized Jittor analytical gradients + narrow-band triangle-inequality `DAT.active_pairs` cache (`2.7×` faster) |
| Training Loop & Optimizers | `torch.optim.Muon` + `AdamW` | Pure-Jittor Newton-Schulz `Muon` + `AdamW` + packed multi-episode graph batching |

## Benchmarks

### 1. Cross-Hardware Portability & Numerical Parity (vs. Official PyTorch Reference)

| Hardware Platform | Runtime Stack | Verified Parity & Capabilities | Status |
|---|---|---|---|
| **NVIDIA RTX 4090 (24 GB)** | Jittor `1.3.11` (`cuda`) | `basketball` VT `symdiff = 0` (`643,462`), EE `symdiff = 0` (`1,593,314`); **14/14** full-length + `kick` verified | PASS |
| **Dual Intel Xeon Platinum 8336C** | Jittor `1.3.11` (`cpu`, AVX-512) | 24-param training gradient `rel_L2 = 3.68e-5` vs. GPU; `--resume` & GPU-to-CPU checkpoint inference verified | PASS |
| **Moore Threads MTT S4000 (48 GB)** | `Jittor_MUSA` + MUSA `5.2.0` | `benchmark_hardware.py` **8/8 PASS** (`0.0` primitive error); official cloth/tet/stitch rollouts & training verified | PASS |
| **Huawei Ascend 910B2 / 910B4** | `Jittor ACL` + CANN `8.2` / `9.2` | `benchmark_hardware.py` **8/8 PASS**; 15/15 scenes & NPU training further accelerated on [`opt/ascend`](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) | PASS |

### 2. Full-Horizon 14-Example Regression Benchmark (`--device cuda --backend optimized`, RTX 4090)

Tested with `checkpoints/2026-12-05.pt` against the frozen Official NeDO baseline (`bench/baselines/official_nedo_14cases.json`, `61,853` total steps across all 14 standard scenes; note Original uses custom Triton + Warp + `torch.compile` CUDA Graph kernels while `pure-jittor` uses **zero** custom device kernels):

| Example | Steps | Original (Warp+Triton) Sim (s) | Pure-Jittor Sim (s) | Official `edge_p99` | Pure-Jittor `edge_p99` | `\|Δp99\|` | `bad_edge` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `beam-mass-ratio` | 240 | 2.75 | 5.51 | 1.0222 | 1.0222 | 0.0000 | 0.0000 | PASS |
| `beam-stiffness-ratio` | 240 | 2.38 | 5.46 | 1.8841 | 1.8839 | 0.0001 | 0.0000 | PASS |
| `teapot-flat` | 480 | 1.03 | 3.77 | 1.0000 | 1.0005 | 0.0005 | 0.0000 | PASS |
| `teapot-random` | 1,200 | 2.55 | 46.86 | 1.0001 | 1.0001 | 0.0001 | 0.0000 | PASS |
| `squishy-ball` | 1,200 | 11.35 | 839.03 | 1.1026 | 1.0960 | 0.0066 | 0.0000 | PASS |
| `twist` | 10,801 | 14.74 | 1,527.63 | 1.7902 | 1.8261 | 0.0359 | 0.0000 | PASS |
| `sphere` | 1,800 | 8.47 | 452.80 | 1.0635 | 1.0653 | 0.0019 | 0.0000 | PASS |
| `two-layers` | 4,040 | 8.59 | 586.58 | 1.2417 | 1.1836 | 0.0581 | 0.0000 | PASS |
| `jump` | 2,890 | 4.33 | 232.74 | 1.1262 | 1.1230 | 0.0032 | 0.0000 | PASS |
| `ballet` | 3,870 | 11.22 | 692.28 | 1.1403 | 1.1393 | 0.0011 | 0.0000 | PASS |
| `franka` | 10,140 | 9.44 | 1,295.64 | 1.0397 | 1.0385 | 0.0012 | 0.0000 | PASS |
| `rumba` | 1,452 | 3.25 | 180.00 | 1.1422 | 1.1443 | 0.0020 | 0.0000 | PASS |
| `basketball` | 12,260 | 79.86 | 5,296.00 | 1.1273 | 1.1277 | 0.0003 | 0.0000 | PASS |
| `breakdancing` | 11,240 | 50.10 | 3,724.66 | 1.3317 | 1.2733 | 0.0584 | 0.0004 | PASS |
| **14-Case Total / Max** | **61,853** | **210.07** | **14,888.98** | **—** | **—** | **0.0584** | **13/14 = 0** | **14/14 PASS** |

## Quick Start

### Installation

```bash
git clone -b pure-jittor https://github.com/baiiXin/nedo-jittor.git
cd nedo-jittor
pip install "jittor>=1.3.10" numpy scipy PyYAML trimesh
pip install pyvista imageio imageio-ffmpeg Pillow pytest  # optional, for rendering & automated tests
```

- **CUDA 12 without cuDNN:** Export `conv_opt=1`.
- **Moore Threads MUSA / Huawei Ascend ACL:** Check optional upstream Jittor wrapper fixes via `python scripts/patch_jittor_musa.py --check` or `python scripts/patch_jittor_acl.py --check`.

### Run Examples & Automated Tests

Unpack [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) into `../nedo-examples/`:

```bash
# Single example inference & preview video on any supported device (auto | cuda | musa | ascend | cpu)
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat --device auto
python render.py outputs/teapot-flat

# Unit tests, zero-dataset quick regression (~30-70s), and cross-hardware micro-benchmark
pytest -q
python -m bench.score --quick --device auto --backend optimized --output outputs/quick
python benchmark_hardware.py --device auto --json outputs/hw_bench.json
```

## Compatibility & Limitations

- **100% Feature Parity, Zero Custom Kernels:** Supports all 15 upstream scenes (cloth, self-collision `DAT`, `BodyContactQuery`, `StitchEnergy`, `JointBody` / `BodyDAT`, volumetric `TetEnergy` / `SurfaceDetector`), `prepare_data.py`, `train.py` (`--resume`), and `render.py` using pure Jittor operators.
- **Throughput vs. Native Kernel Branches:** Because fine-grained BVH traversal and 2M-pair CCD separator checks execute as high-level tensor ops without Warp/CUDA Graph fusion, `pure-jittor` runs ~`50×–70×` slower than `main` on heavy cloth scenes (`kick` is excluded from `--full` CI for runtime budget). Use [`main`](https://github.com/baiiXin/nedo-jittor/tree/main) on NVIDIA GPUs, [`opt/musa`](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) (or [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) on Moore Threads GPUs, and [`opt/ascend`](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) on Huawei Ascend NPUs for hardware-specific acceleration.

## Acknowledgements

- Original paper and implementation: **Neural Deformable Optimizer** ([zhojyu/nedo](https://github.com/zhojyu/nedo)) by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, and Anka He Chen† ([Paper](https://zhoujingyu.com/nedo.pdf)).
- Divide and Truncate (DAT) in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton); scene and training assets originate from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and [SMPL](https://smpl.is.tue.mpg.de).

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
