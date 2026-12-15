# Neural Deformable Optimizer (NeDO) — Jittor

**NeDO-Jittor** is a zero-PyTorch, [Jittor](https://github.com/Jittor/jittor)-based high-performance reimplementation of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo). This `main` branch targets NVIDIA CUDA GPUs with custom CUDA/CUB, Warp, and Triton kernels—preserving full CLI, YAML configuration, and official `.pt` checkpoint drop-in compatibility while achieving **1.30×** faster total simulation across all 15 official examples (**1.40×** on heavy contact scenes, up to **1.67×** on `kick`).

| Branch | Target Hardware | Kernel Stack | Positioning |
|---|---|---|---|
| [**`main`**](https://github.com/baiiXin/nedo-jittor/tree/main) *(Current)* | NVIDIA CUDA GPUs (`sm_80+`) | Jittor + CUDA/CUB + Warp + Triton | Maximum NVIDIA throughput (**1.30×** faster than PyTorch across all 15 examples) |
| [**`pure-jittor`**](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) | CUDA / CPU / MUSA / Ascend | 100% Pure Jittor Tensor Ops (`0` C++/CUDA/Triton/Warp) | Zero-compilation cross-hardware baseline & automated CI suite |
| [**`opt/musa`**](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) | Moore Threads MUSA (& CUDA) | Pure Jittor + warp-size-agnostic `jt.code` SIMT (`mcc`/`nvcc`) | Jittor on MTT S4000/S5000 (see also native [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) |
| [**`opt/ascend`**](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) | Huawei Ascend 910B NPUs | Pure Jittor + zero-host-roundtrip `aclnn` & Ascend C | Jittor ACL / CANN 8.x–9.x NPU acceleration (`0` CPU fallbacks) |

[Official NeDO Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

## What's Changed

| Component | Original ([zhojyu/nedo](https://github.com/zhojyu/nedo)) | Ours (NeDO-Jittor `main`) |
|---|---|---|
| Deep Learning Framework | PyTorch 2.x + `torch.compile` | Jittor (`>=1.3.11`) + `jt.Function` (**zero PyTorch**) |
| Checkpoint & Asset I/O | `torch.load` / `torch.save` | Pure-Python PyTorch ZIP `.pt` reader & protocol-4 pickle writer |
| Neural Inference (`batch=1`) | Triton 4-stage fused GNN | Triton 4-stage fused GNN via zero-copy Jittor pointer bridge + CUDA CSR `neighbor_mean` |
| Spatial-Hash Collision (`Detector` / `BodyDAT`) | Triton grid + PyTorch sort/scan | Custom CUDA C++ / CUB radix sort & prefix scan + warp-level narrowphase + Morton mesh reordering |
| Body BVH & DAT Truncation | NVIDIA Warp | NVIDIA Warp via zero-copy Jittor-Warp array bridge (`nedo/warp_utils.py`) |
| Physics Energy & Gradients | NVIDIA Warp + PyTorch reductions | NVIDIA Warp + CUDA/CUB reductions & pinned host buffers |
| Graph Capture & Rollout I/O | Single-step CUDA Graph + sync copies | Resident multi-step Warp CUDA Graph (`step_many`) + async pinned-memory `RolloutRecorder` |
| Training Loop & Optimizers | `torch.optim.Muon` + `AdamW` | Fused CUDA AdamW + batched 3D Muon Newton-Schulz + GPU-only episode packing |

## Benchmarks

**Testbed:** Single exclusive NVIDIA GeForce RTX 4090 (24 GB, Driver `555.58`). **Original:** `zhojyu/nedo` (`main@8124a20`, Python 3.14, PyTorch `2.14.1+cu126`, Warp `1.17.0`). **Ours:** `NeDO-Jittor` (`main`, Python 3.12, Jittor `1.3.11`, CUDA `12.4`, Triton `3.9.0`, Warp `1.17.0`, no PyTorch). Pretrained weights: `checkpoints/2026-12-05.pt`. All timings measure Warm-JIT pure simulation time (`result.json["seconds"]`, `Steps/s = Steps / Sim_s`).

### 1. Core Submodule Exact Parity (Identical Fixed Inputs vs. Official PyTorch Golden)

| Submodule | Tested Components | Error vs. Official PyTorch Golden | Status |
|---|---|---|---|
| **Collision Detection** | `Detector` (VT/EE), `SurfaceDetector`, 2-part `BodyContactQuery` | VT `symdiff = 0` (`2,127/2,127`), EE `symdiff = 0` (`5,489/5,489`), BVH point/normal `max_err = 0.0 m` | PASS |
| **Energy & Gradients** | All 10 cloth/contact/friction/stitch/attachment terms, `TetEnergy`, `cross_contact` | Energy & analytical gradients `rel_L2 = 5.6e-8 ~ 1.2e-7`; Jittor autograd vs. analytic `1.8e-7` | PASS |
| **Network Forward** | `checkpoints/2026-12-05.pt` (`LearnedOptimizer` FP32 & `FusedOptimizer` FP16) | FP32 `rel_L2 = 9.02e-7` (`cos = 1.000000`); Triton FP16 vs. FP32 `rel_L2 = 1.83e-3` (`cos = 0.999998`) | PASS |
| **DAT Truncation** | Penetrating `DAT.project` (VT/EE/trust-radius) & coupled `BodyDAT.project` | `max_pos_err = 0.0 mm` (bit-exact); intersections eliminated `106 -> 0` (self) & `114 -> 0` (body) | PASS |

### 2. All 15 Official Examples — Performance & Physical Accuracy

| Suite / Example | Steps | Original Sim (s) | Ours Sim (s) | Original Steps/s | Ours Steps/s | Speedup | Official `edge_p99` | Ours `edge_p99` | `\|Δp99\|` | Bad Edges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Fast-12` Subtotal / Mean** | **38,353** | **70.71** | **66.36** | **542.4** | **578.0** | **1.07×** | **1.2091** | **1.2094** | **0.0020** | **0** |
| **`Heavy-3` Subtotal / Mean** | **24,952** | **234.80** | **167.85** | **106.3** | **148.7** | **1.40×** | **1.1866** | **1.1822** | **0.0065** | **0** |
| **`All-15` Total / Mean** | **63,305** | **305.51** | **234.20** | **207.2** | **270.3** | **1.30×** | **1.2046** | **1.2040** | **0.0029** | **0** |
| `two-layers` | 4,040 | 8.24 | 7.64 | 490.3 | 528.7 | 1.08× | 1.2120 | 1.2106 | 0.0015 | 0 |
| `jump` | 2,890 | 4.05 | 4.08 | 713.6 | 708.0 | 0.99× | 1.1232 | 1.1207 | 0.0025 | 0 |
| `ballet` | 3,870 | 10.35 | 8.91 | 373.9 | 434.2 | 1.16× | 1.1264 | 1.1391 | 0.0127 | 0 |
| `sphere` | 1,800 | 5.74 | 5.70 | 313.6 | 315.8 | 1.01× | 1.0650 | 1.0639 | 0.0011 | 0 |
| `twist` | 10,801 | 13.89 | 10.87 | 777.6 | 994.1 | 1.28× | 1.7944 | 1.7950 | 0.0005 | 0 |
| `franka` | 10,140 | 8.94 | 9.02 | 1,134.2 | 1,124.5 | 0.99× | 1.0382 | 1.0346 | 0.0035 | 0 |
| `rumba` | 1,452 | 3.05 | 3.31 | 476.1 | 439.1 | 0.92× | 1.1449 | 1.1439 | 0.0011 | 0 |
| `squishy-ball` | 1,200 | 11.30 | 10.99 | 106.2 | 109.2 | 1.03× | 1.0985 | 1.0983 | 0.0002 | 0 |
| `teapot-random` | 1,200 | 2.47 | 2.61 | 485.8 | 459.1 | 0.94× | 1.0002 | 1.0008 | 0.0006 | 0 |
| `teapot-flat` | 480 | 1.07 | 1.02 | 448.6 | 468.3 | 1.04× | 1.0001 | 1.0001 | 0.0000 | 0 |
| `beam-mass-ratio` | 240 | 0.80 | 1.10 | 300.0 | 217.4 | 0.72× | 1.0222 | 1.0222 | 0.0000 | 0 |
| `beam-stiffness-ratio` | 240 | 0.81 | 1.09 | 296.3 | 220.0 | 0.74× | 1.8839 | 1.8838 | 0.0001 | 0 |
| `basketball` *(Heavy)* | 12,260 | 86.41 | 66.40 | 141.9 | 184.7 | **1.30×** | 1.1203 | 1.1234 | 0.0032 | 0 |
| `breakdancing` *(Heavy)* | 11,240 | 50.47 | 42.79 | 222.7 | 262.7 | **1.18×** | 1.3377 | 1.3247 | 0.0130 | 0 |
| `kick` *(Heavy)* | 1,452 | 97.92 | 58.66 | 14.8 | 24.8 | **1.67×** | 1.1017 | 1.0985 | 0.0032 | 0 |

*Metrics:* `edge_p99` is the final-frame 99th-percentile edge stretch ratio; `Bad Edges` is the final-frame count of edges exceeding `4×` rest length (`0` across all 15 scenes, `0` dropped VT/EE contact pairs, `0` inverted tetrahedra).

## Quick Start

### Installation

Requires Linux with an NVIDIA GPU and CUDA 12 (**no PyTorch required**):

```bash
git clone https://github.com/baiiXin/nedo-jittor.git
cd nedo-jittor
conda env create -f environment.yml && conda activate nedo-jittor
pip install pyvista imageio-ffmpeg  # optional, for video rendering
```

If multiple CUDA toolkits exist or cuDNN headers are absent, set `export nvcc_path=/path/to/cuda-12.4/bin/nvcc` and `export conv_opt=1` before running.

### Run Examples

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack `nedo-examples/` next to `nedo-jittor/`, then run any or all 15 scenes with the official pretrained checkpoint:

```bash
# Single example + quick preview video (prefix with `xvfb-run -a` on headless servers)
python infer.py --config examples/configs/two-layers.yaml --weights checkpoints/2026-12-05.pt --output outputs/two-layers
python render.py outputs/two-layers

# Reproduce all 15 official benchmark rollouts
for cfg in examples/configs/*.yaml; do
  python infer.py --config "$cfg" --weights checkpoints/2026-12-05.pt --output "outputs/$(basename "$cfg" .yaml)"
done
```

For training dataset setup (`datasets/` next to `nedo-jittor/`), run `python prepare_data.py --config train.yaml` followed by `python train.py --config train.yaml --output outputs/train` (same dataset layout as [upstream NeDO](https://github.com/zhojyu/nedo)).

## Compatibility & Limitations

- **Full Inference & Scene Coverage:** Supports 100% of upstream features—cloth simulation, self-collision (`DAT`), body BVH contact, multi-panel stitches & attachments (`StitchEnergy`), coupled body-cloth CCD (`JointBody` / `BodyDAT`), volumetric Neo-Hookean tetrahedra (`TetEnergy` / `SurfaceDetector`), `prepare_data.py`, and `render.py`.
- **NVIDIA CUDA Specialization (`main`):** This branch uses custom CUDA/CUB, Warp, and Triton kernels (`sm_80+`, CUDA 12) for maximum throughput. Tiny meshes (<2k vertices, e.g., `beam-*`) incur ~0.3 s fixed Jittor runtime startup inside `seconds`, while compute-heavy scenes achieve `1.18×–1.67×` speedups.
- **Training (`train.py`):** Executes all 500,000 steps end-to-end without PyTorch (~`8.8 ms/step` on RTX 4090 vs. ~`5.7 ms/step` with `torch.compile`), but self-trained checkpoints can still show higher checkpoint-to-checkpoint variance on hard contact scenes than `checkpoints/2026-12-05.pt`; we recommend the official pretrained weights for inference.
- **Trajectory Non-Determinism:** Parallel GPU `atomic_add` operations introduce micro-fold trajectory divergence over 4,000–12,000 steps (matching the run-to-run variance of official PyTorch itself), while macroscopic stretch (`max |Δedge_p99| = 0.0130`) remains tightly aligned.

## Acknowledgements

- Original paper and implementation: **Neural Deformable Optimizer** ([zhojyu/nedo](https://github.com/zhojyu/nedo)) by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, and Anka He Chen† ([Paper](https://zhoujingyu.com/nedo.pdf)).
- Divide and Truncate (DAT) in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton).
- Scene assets and training datasets originate from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and [SMPL](https://smpl.is.tue.mpg.de).

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title  = {{Neural Deformable Optimizer}},
  year   = {2026},
  url    = {https://zhoujingyu.com/nedo.pdf}
}
```

## License

Source code is licensed under the [Apache License 2.0](LICENSE). Example assets and third-party training datasets remain subject to their respective upstream licenses and non-commercial research terms (e.g., SMPL, HOOD, ContourCraft, VTO-Dataset).
