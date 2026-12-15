# Neural Deformable Optimizer (NeDO) — Jittor

**NeDO-Jittor** is a zero-PyTorch, [Jittor](https://github.com/Jittor/jittor) + CUDA reimplementation of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo). This `main` branch targets NVIDIA GPUs with custom CUDA/CUB, Warp, and Triton kernels—preserving full CLI, YAML configuration, and official `.pt` checkpoint drop-in compatibility while completing all 15 official examples in **234.2 s** (**1.30×** faster than `zhojyu/nedo@8124a20` and on par with the latest upstream release) and 500,000-step training in **1h14m** on a single RTX 4090.

| Branch | Target Hardware | Kernel Stack | Performance vs. Official & Usability |
|---|---|---|---|
| [**`main`**](https://github.com/baiiXin/nedo-jittor/tree/main) *(Current)* | NVIDIA CUDA GPUs (`sm_80+`) | Jittor + CUDA/CUB + Warp + Triton | **Production-ready** — `234.2 s` across all 15 scenes on RTX 4090 (`1.30×` vs. `8124a20`, on par with latest upstream); `500k` training in `1h14m` |
| | | | |
| [**`pure-jittor`**](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) | CUDA / CPU / MUSA / Ascend | 100% Pure Jittor Tensor Ops (`0` custom kernels) | **Experimental / Low usability** — `~50×–70×` slower than official on cloth (`~4.1h` for 14 scenes); portability reference only |
| [**`opt/musa`**](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) | Moore Threads MUSA (& CUDA) | Pure Jittor + `jt.code` SIMT (`mcc`/`nvcc`) | **Experimental / Limited usability** — `~15×–25×` slower than official RTX 4090 on cloth (for usable MUSA speed, use [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) |
| [**`opt/ascend`**](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) | Huawei Ascend 910B NPUs | Pure Jittor + `aclnn` & Ascend C | **Experimental / Low usability** — `~60×–400×` slower than official RTX 4090 on cloth (`~2.9–5.5 s/step`); functional NPU baseline |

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

**Testbed:** Single exclusive NVIDIA GeForce RTX 4090 (24 GB, Driver `555.58`). **Official:** `zhojyu/nedo` (`main@8124a20`, Python 3.14, PyTorch `2.14.1+cu126`, Warp `1.17.0`). **Ours:** `NeDO-Jittor` (`main`, Python 3.12, Jittor `1.3.11`, CUDA `12.4`, Triton `3.9.0`, Warp `1.17.0`, no PyTorch). Pretrained weights: `checkpoints/2026-12-05.pt`. All timings report Warm-JIT pure simulation time (`result.json["seconds"]`, `Steps/s = Steps / Sim_s`).

### 1. Core Submodule Exact Parity (Identical Fixed Inputs vs. Official PyTorch Golden)

| Submodule | Tested Components | Error vs. Official PyTorch Golden | Status |
|---|---|---|---|
| **Collision Detection** | `Detector` (VT/EE), `SurfaceDetector`, 2-part `BodyContactQuery` | VT `symdiff = 0` (`2,127/2,127`), EE `symdiff = 0` (`5,489/5,489`), BVH point/normal `max_err = 0.0 m` | PASS |
| **Energy & Gradients** | All 10 cloth/contact/friction/stitch/attachment terms, `TetEnergy`, `cross_contact` | Energy & analytical gradients `rel_L2 = 5.6e-8 ~ 1.2e-7`; Jittor autograd vs. analytic `1.8e-7` | PASS |
| **Network Forward** | `checkpoints/2026-12-05.pt` (`LearnedOptimizer` FP32 & `FusedOptimizer` FP16) | FP32 `rel_L2 = 9.02e-7` (`cos = 1.000000`); Triton FP16 vs. FP32 `rel_L2 = 1.83e-3` (`cos = 0.999998`) | PASS |
| **DAT Truncation** | Penetrating `DAT.project` (VT/EE/trust-radius) & coupled `BodyDAT.project` | `max_pos_err = 0.0 mm` (bit-exact); intersections eliminated `106 -> 0` (self) & `114 -> 0` (body) | PASS |

### 2. All 15 Official Examples — Performance & Physical Accuracy

| Suite / Example | Steps | Official Sim (s) | Ours Sim (s) | Official Steps/s | Ours Steps/s | Speedup | Official `edge_p99` | Ours `edge_p99` | `\|Δp99\|` | Bad Edges |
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

*Metrics:* `edge_p99` is the final-frame 99th-percentile edge stretch ratio; `Bad Edges` counts final-frame edges exceeding `4×` rest length (`0` across all 15 scenes, `0` dropped VT/EE contact pairs, `0` inverted tetrahedra).

### 3. Reproduce Benchmarks & Community Contributions

The two-layer verification suite is included under [`benchmarks/`](./benchmarks):

```bash
# Layer 1: ~3s zero-dataset 4-submodule exact Golden check (Collision, Gradients, Network, DAT)
python benchmarks/verify_submodules.py

# Layer 2: 15-example (Fast-12 + Heavy-3) rollout benchmark & 4x4 final-frame visual audit PNG
python benchmarks/run_benchmark.py --suite all15 --render-audit
```

Community contributions and kernel/backend optimizations are warmly welcome! Please run `benchmarks/verify_submodules.py` and `benchmarks/run_benchmark.py` to check numerical accuracy and performance before submitting a Pull Request; issues and PRs proposing improvements to the benchmark suite itself are also welcome.

## Quick Start

### Installation

Requires Linux with an NVIDIA GPU and CUDA 12 (**no PyTorch required**):

```bash
git clone https://github.com/baiiXin/nedo-jittor.git
cd nedo-jittor
conda env create -f environment.yml && conda activate nedo-jittor
pip install pyvista imageio-ffmpeg matplotlib  # optional, for video & audit sheet rendering
```

If multiple CUDA toolkits exist or cuDNN headers are absent, set `export nvcc_path=/path/to/cuda-12.4/bin/nvcc` and `export conv_opt=1` before running.

### Run Examples & Training

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack `nedo-examples/` next to `nedo-jittor/`:

```bash
# Single example + preview video (prefix with `xvfb-run -a` on headless servers)
python infer.py --config examples/configs/two-layers.yaml --weights checkpoints/2026-12-05.pt --output outputs/two-layers
python render.py outputs/two-layers

# Self-supervised 500k training (place unpacked datasets/ next to nedo-jittor/, see upstream NeDO layout)
python prepare_data.py --config train.yaml
python train.py --config train.yaml --output outputs/train
```

## Compatibility & Limitations

- **Full Scene Coverage (Synced to Upstream `5f9e94f`):** Supports cloth simulation, self-collision (`DAT`), body BVH contact, multi-panel stitches & attachments (`StitchEnergy`), coupled body-cloth CCD (`JointBody` / `BodyDAT`), volumetric Neo-Hookean tetrahedra (`TetEnergy` / `SurfaceDetector`), `prepare_data.py`, and `render.py` (newer upstream `DeformableBody` co-simulation is not yet ported).
- **Training (`train.py`):** Completes 500,000 steps end-to-end without PyTorch in **1h14m** (`8.82 ms/step` on RTX 4090 vs. `48m23s` / `5.67 ms/step` with `torch.compile`); self-trained checkpoints can still show higher checkpoint-to-checkpoint variance on hard contact scenes than `checkpoints/2026-12-05.pt`.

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

Source code is licensed under the [Apache License 2.0](LICENSE). Example assets and third-party training datasets remain subject to their respective upstream licenses and non-commercial research terms (e.g., SMPL, HOOD, ContourCraft, VTO-Dataset).
