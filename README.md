# Neural Deformable Optimizer (NeDO) — Unified Pure Jittor

A clean, hardware-portable Pure-Jittor implementation of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) (synced to upstream commit `5f9e94f`).

This branch (`pure-jittor`) uses **only standard Jittor tensor operators** (`jt.Var`, `matmul`, `argsort`, `searchsorted`, `reindex_reduce`, `scatter`) with **zero PyTorch, zero Triton, zero NVIDIA Warp, and zero hand-written CUDA/C++ kernels**. A single codebase runs across **NVIDIA CUDA GPUs**, **x86_64/ARM64 CPUs**, **Moore Threads MUSA GPUs**, and **Huawei Ascend CANN NPUs**.

**Original Authors:** Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen† (\* Equal contribution, † Corresponding authors)

[Upstream PyTorch Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

---

## Branch Layout

| Branch | Purpose | Custom Device Kernels |
| :--- | :--- | :--- |
| **`pure-jittor`** (this branch) | Universal pure-Jittor baseline across CUDA / CPU / MUSA / Ascend | None (`0` `jt.code` / C++) |
| **`opt/musa`** | Moore Threads MUSA (& CUDA) native SIMT `jt.code` fused kernels | Optional `--backend native` (`mcc` / `nvcc`) |
| **`opt/ascend`** | Huawei Ascend CANN zero-host-roundtrip & Ascend C / `aclnn` ops | Optional `--backend native` (`bisheng` / `aclnn`) |
| **`main`** | NVIDIA-specialized Jittor + Triton + Warp port | CUDA + Triton + Warp |

---

## Installation

```bash
conda env create -f environment.yml
conda activate nedo-jittor-pure
```

Or via `pip`:

```bash
pip install "jittor>=1.3.10" numpy scipy PyYAML trimesh
# Optional: headless MP4 rendering and automated test suite
pip install pyvista imageio imageio-ffmpeg Pillow pytest
```

- **CUDA 12 without cuDNN**: NeDO uses no convolution operators; export `conv_opt=1` if cuDNN headers are absent.
- **Moore Threads MUSA (`Jittor_MUSA` + MUSA 5.x)**: inspect/apply compiler compatibility fixes via `python scripts/patch_jittor_musa.py --check` (remove `--check` to apply).
- **Huawei Ascend CANN (`Jittor ACL` 1.3.11)**: inspect/apply ACL operator fixes via `python scripts/patch_jittor_acl.py --check` (remove `--check` to apply).

---

## Usage (`--device` × `--backend`)

All entrypoints support:
- `--device auto | cuda | musa | ascend | rocm | mps | cpu` (strictly verified against actual hardware runtime)
- `--backend auto | optimized | jittor` (`optimized` enables exact narrow-band DAT sub-caching, static gather-scatter tables, vertex-ball GEMM body culling, 14-offset half-space EE spatial hashing, and packed multi-episode training; `jittor` runs the unculled reference path)

### 1. Inference & Rendering

Unpack `nedo-examples/` next to the repository root, then run any of the 15 official scenes using `checkpoints/2026-12-05.pt` (loaded without PyTorch):

```bash
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat --device auto
python render.py outputs/teapot-flat
```

### 2. Data Preparation & Training

```bash
python prepare_data.py --config train.yaml
python train.py --config train.yaml --output outputs/train --device cuda
python train.py --config train.yaml --output outputs/train --resume outputs/train/checkpoint.pt --steps 1000 --device cuda
```

---

## Automated Testing & Continuous Maintenance

The repository includes a two-tier verification pipeline designed for automated PR validation and upstream synchronization:

```bash
# 1. Unit & regression checks + zero-dataset quick suite (CPU or GPU, ~30-70s)
pytest -q
python -m bench.score --quick --device cpu --backend optimized --output outputs/quick_cpu
python -m bench.score --quick --device cuda --backend optimized --output outputs/quick_cuda

# 2. Standalone cross-hardware primitive + end-to-end micro-benchmark
python benchmark_hardware.py --device auto --json outputs/hw_bench.json

# 3. Full 14-case official regression & visual comparison (excludes kick)
python -m bench.score --full --device cuda --backend optimized --gpus 0,1 --output outputs/eval_14cases
```

`bench.score --full` simulates all 14 official examples (61,853 total steps, excluding `kick`) to full length against the frozen upstream baseline [`bench/baselines/official_nedo_14cases.json`](./bench/baselines/official_nedo_14cases.json), checking completion steps, `edge_p99` stretch parity, `bad_edge_fraction`, per-case/total simulation runtime, and rendering MP4 preview videos plus keyframe comparison strips.

---

## Official 14-Case Full-Length Benchmark (`pure-jittor`, RTX 4090)

All **14 / 14** official examples (61,853 steps total, excluding `kick`) pass full-horizon rollout and visual verification against Official PyTorch NeDO (`zhojyu/nedo` `5f9e94f`, which uses `torch.compile` + custom Triton + NVIDIA Warp kernels):

| Case | Steps | Pure-Jittor Sim (s) | Official PyTorch+Triton+Warp (s) | Pure-Jittor `edge_p99` | Official `edge_p99` | `\|Δp99\|` | `bad_edge` | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `beam-mass-ratio` | 240 | 5.51 | 2.75 | 1.0222 | 1.0222 | 0.0000 | 0.0000 | PASS |
| `beam-stiffness-ratio` | 240 | 5.46 | 2.38 | 1.8839 | 1.8841 | 0.0001 | 0.0000 | PASS |
| `teapot-flat` | 480 | 3.77 | 1.03 | 1.0005 | 1.0000 | 0.0005 | 0.0000 | PASS |
| `teapot-random` | 1,200 | 46.86 | 2.55 | 1.0001 | 1.0001 | 0.0001 | 0.0000 | PASS |
| `squishy-ball` | 1,200 | 839.03 | 11.35 | 1.0960 | 1.1026 | 0.0066 | 0.0000 | PASS |
| `twist` | 10,801 | 1,527.63 | 14.74 | 1.8261 | 1.7902 | 0.0359 | 0.0000 | PASS |
| `sphere` | 1,800 | 452.80 | 8.47 | 1.0653 | 1.0635 | 0.0019 | 0.0000 | PASS |
| `two-layers` | 4,040 | 586.58 | 8.59 | 1.1836 | 1.2417 | 0.0581 | 0.0000 | PASS |
| `basketball` | 12,260 | 5,296.00 | 79.86 | 1.1277 | 1.1273 | 0.0003 | 0.0000 | PASS |
| `breakdancing` | 11,240 | 3,724.66 | 50.10 | 1.2733 | 1.3317 | 0.0584 | 0.0004 | PASS |
| `jump` | 2,890 | 232.74 | 4.33 | 1.1230 | 1.1262 | 0.0032 | 0.0000 | PASS |
| `ballet` | 3,870 | 692.28 | 11.22 | 1.1393 | 1.1403 | 0.0011 | 0.0000 | PASS |
| `franka` | 10,140 | 1,295.64 | 9.44 | 1.0385 | 1.0397 | 0.0012 | 0.0000 | PASS |
| `rumba` | 1,452 | 180.00 | 3.25 | 1.1443 | 1.1422 | 0.0020 | 0.0000 | PASS |
| **Total (14 cases)** | **61,853** | **14,888.98** | **210.07** | — | — | **max 0.0584** | — | **14/14 PASS** |

Cross-hardware end-to-end verification (`15 / 15` examples including `kick` smoke/full checks, plus Muon + AdamW training & `--resume`) has also been validated on **Dual Intel Xeon Platinum 8336C (CPU)**, **Moore Threads MTT S4000 (48 GB, MUSA 5.2.0)**, and **Huawei Ascend 910B2 / 910B4 (64 GB / 32 GB, CANN 8.x/9.x)**.

---

## License & Third-Party Notices

Source code is licensed under the **Apache-2.0 License** (see [`LICENSE`](./LICENSE)). Collision geometry routines in `nedo/collision/` adapt Apache-2.0 components from [Newton](https://github.com/newton-physics/newton). External scene/training datasets (`nedo-examples/`, `Cloth3D`, `AMASS`, `SMPL`) remain subject to their respective upstream dataset licenses.
