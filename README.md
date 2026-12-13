# Neural Deformable Optimizer (NeDO) — 100% Pure Jittor

A **100% Pure-Jittor**, hardware-agnostic implementation of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) (synced to upstream commit `5f9e94f`).

Unlike CUDA-specialized builds that rely on Triton, NVIDIA Warp, or hand-written CUDA/CUB kernels, this repository uses **only standard Jittor meta-operators (`jt.Var`, `reindex_reduce`, `matmul`, `argsort`, `searchsorted`)** plus `numpy` / `scipy` / `PyYAML` / `trimesh`. The exact same codebase executes out of the box on **CPU (`--device cpu`)** and **GPU (`--device cuda`, or any Jittor-supported backend)** with **zero PyTorch, zero Triton, zero Warp, and zero custom CUDA code**.

**Original Authors:** Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen† (\* Equal contribution, † Corresponding authors)

[Official Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

---

## Architecture & Portability

| Dimension | Official `zhojyu/nedo` | `nedo-jittor` (CUDA-specialized) | **`nedo-jittor-pure` (This Repo)** |
| --- | --- | --- | --- |
| **Core Framework** | PyTorch + `torch.compile` | Jittor | **100% Pure Jittor** |
| **External Kernel Dependencies** | Triton + NVIDIA Warp | Triton + Warp + Custom CUDA/CUB | **None (zero `torch`, `triton`, `warp`, `jt.code`, `cuda_ops`)** |
| **Hardware Support** | NVIDIA GPU (CUDA) | NVIDIA GPU (CUDA) | **CPU (`--device cpu`) + NVIDIA GPU (`--device cuda`) + any Jittor backend** |
| **Checkpoint Compatibility** | PyTorch `.pt` | Torch-free `.pt` loader | **Torch-free `.pt` loader (bidirectional CPU/GPU portable)** |
| **Inference Speed (RTX 4090)** | ~443 s (15 examples) | ~279 s (15 examples, 1.59×) | Portable meta-ops (`~30–66 ms/step` tet; `~0.35–0.65 s/step` cloth) |
| **Training Speed (RTX 4090)** | `8.39 ms/step` (`batch=32`) | `8.82 ms/step` (`batch=32`) | `~128–150 ms/step` (`batch=8`, GPU) / `~550 ms/step` (`batch=2`, CPU) |

> **When to use which repository?**
> - Choose **`nedo-jittor-pure`** when you need **hardware portability** (CPU-only machines, non-NVIDIA/multi-backend Jittor targets, or clean pure-Jittor research/education without maintaining Triton/Warp/CUDA C++ kernels).
> - Choose **`nedo-jittor`** (CUDA/Warp/Triton) when targeting **maximum throughput on NVIDIA GPUs**.

---

## Installation

Pure Jittor requires only standard Python scientific packages (no PyTorch, no Triton, no Warp):

```bash
conda env create -f environment.yml
conda activate nedo-jittor-pure
```

Or install directly via `pip`:

```bash
pip install "jittor>=1.3.10" numpy scipy PyYAML trimesh
# Optional: for rendering preview videos
pip install pyvista imageio imageio-ffmpeg
```

> **Note for CUDA 12 without cuDNN**: NeDO contains no convolution layers. If your CUDA toolkit does not include cuDNN headers, set `export conv_opt=1` before running on GPU.

### Huawei Ascend NPU (Ascend 910B2 64 GB, CANN 8.2.RC1, Jittor 1.3.11 ACL)

On a Huawei Ascend 910B host with CANN 8.0+ / 8.2.RC1 and `jittor>=1.3.11`, source CANN and run the idempotent one-command compatibility patch before your first run (fixes `acl_compiler.py` identity checks & `getitem_acl` fallback recursion, `stack_op.py` negative `dim`, and `where_op.py` scalar broadcast):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python scripts/patch_jittor_acl.py
python benchmark_hardware.py --device acl
```

Then run inference or training with `--device acl` (or `--device npu` / `--device auto`):

```bash
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat --device acl
python train.py --config train.yaml --output outputs/train_acl --device acl
```

#### Ascend 910B2 Optimization Summary (`opt/ascend` vs. `main`)

| Benchmark / Scene | `main` Baseline | `opt/ascend` | Speedup | Parity / Notes |
| --- | ---: | ---: | ---: | --- |
| `benchmark_hardware.py` (`tet_infer`, 160V) | `749.6 ms/step` (`p99=1.0487`) | **`583.2 ms/step`** (`p99=1.0250`) | **1.29×** | Fixed HF32 3×3 matmul & `predict` 2× gravity; **0 CPU fallbacks** |
| `benchmark_hardware.py` (`cloth_body_infer`, 576V) | `4,445.5 ms/step` (`p99=2.1330`) | **`1,152.3 ms/step`** (`p99=1.0000`) | **3.86×** | Fixed 1D `amax` & `predict` aliasing; **0 ACLNN errors** |
| `beam-mass-ratio` (153V, 15 iters) | `327.8 ms/step` | **`240.4 ms/step`** | **1.36×** | Full 240/240 rollout: `58.4 s`, `edge_p99=1.0222` (exact) |
| `teapot-flat` (1,510V, 5 iters) | `125.7 ms/step` | **`81.6 ms/step`** | **1.54×** | Full 480/480 rollout: `41.0 s`, `bad=0.0` (faster than Xeon CPU `49.3 s`) |
| `twist` (2,500V, 10 iters, DAT) | `687.8 ms/step` | **`501.0 ms/step`** | **1.37×** | `bad=0.0`, `depth=0.00 mm` |
| `sphere` (13,005V, 15 iters, DAT) | `3,533.9 ms/step` (warmup `31.0 s`) | **`2,913.2 ms/step`** (warmup `6.2 s`) | **1.21×** (warmup **5.0×**) | `bad=0.0`, `depth=0.00 mm` |
| `rumba` (15,656V, 5 iters, DAT) | `12,508.7 ms/step` (warmup `35.9 s`) | **`5,528.4 ms/step`** (warmup `6.1 s`) | **2.26×** (warmup **5.9×**) | `bad=0.0`, `depth=0.00 mm` |
| Real `train.py --device acl` (`bs=2` / `bs=8`) | Crashes in backward (CPU/NPU fusion) | **`332.2 ms/step`** (`bs=2` + resume) / **`609.6 ms/step`** (`bs=8`, 28k verts) | Unblocked | `30/30` steps accepted, **0 CPU fallbacks** |

---

## Usage (`--device auto | cuda | cpu`)

All CLI entrypoints preserve the exact interface of `zhojyu/nedo`, with `--device` supporting `auto` (default), `cuda`, and `cpu`.

### 1. Inference (`infer.py`)

Download and unpack `nedo-examples/` next to this repository, then run any of the 15 official examples using the included pretrained checkpoint `checkpoints/2026-12-05.pt` (loaded without PyTorch):

```bash
# GPU inference (auto-detected or explicit --device cuda)
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat --device cuda

# CPU-only inference (runs identically on any x86_64/ARM CPU without a GPU)
OMP_NUM_THREADS=16 python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat-cpu --device cpu

# Render preview video (use xvfb-run -a on headless Linux)
python render.py outputs/teapot-flat
```

### 2. Data Preparation (`prepare_data.py`)

```bash
python prepare_data.py --config train.yaml
```

### 3. Training (`train.py`)

```bash
# GPU training
python train.py --config train.yaml --output outputs/train_gpu --device cuda

# CPU training (smaller pool/batch recommended for CPU debugging/testing)
OMP_NUM_THREADS=16 python train.py --config train.yaml --output outputs/train_cpu --device cpu --steps 100

# Resume from any saved checkpoint (cross-hardware compatible between CPU and GPU)
python train.py --config train.yaml --output outputs/train_cpu --resume outputs/train_cpu/checkpoint.pt --steps 200 --device cpu
```

---

## Verification Results (Cross-Hardware: Dual Xeon CPU & RTX 4090 GPU)

Tested on **Dual Intel Xeon Platinum 8336C (CPU, AVX-512)** and **NVIDIA GeForce RTX 4090 (GPU, sm_89)** with zero forbidden imports (`torch`, `triton`, `warp`, `libcudart`, `cuda_ops`, `jt.code` = **0 matches**).

### 1. Numerical Parity vs. Official PyTorch `zhojyu/nedo` (`5f9e94f`)

| Module / Test | Hardware | Key Metric vs. Official PyTorch |
| --- | --- | --- |
| `Detector` (`basketball` frame 0, VT/EE) | GPU | VT **`symdiff=0`** (`643,462/643,462`), EE **`symdiff=0`** (`1,593,314/1,593,314`) |
| `Detector` (`basketball` frame 0, VT/EE) | CPU | VT `symdiff=3`, EE **`symdiff=0`** |
| `BodyContactQuery` (`basketball`, open body mesh) | GPU & CPU | **`missed=0`**, **`sign_mismatch=0`**, clearance max diff `4.44e-7`–`4.62e-7` |
| `DAT` (`basketball` 1-step) | GPU / CPU | `pos_max = 1.38e-5` (GPU) / `1.50e-5` (CPU), `refresh=[1]==[1]` |
| 3-Step Solver (`beam-mass-ratio`, 90 iters) | GPU / CPU | `pos_max = 2.88e-5` (GPU) / `3.06e-5` (CPU) |
| 3-Step Solver (`sphere`, cloth+body, 90 iters) | GPU / CPU | `pos_max = 2.66e-5` (GPU) / `3.20e-5` (CPU) |
| 3-Step Solver (`basketball`, 3 garments, 90 iters) | GPU / CPU | `pos_max = 9.15e-4` (GPU) / `5.43e-4` (CPU) |
| 3-Step Solver (`kick`, `JointBody` + `BodyDAT`) | GPU | `body_pos_max = 0.00e+00`, `pair_contact` within `0.01%` |

### 2. Cross-Hardware Training Verification (Muon + AdamW)

| Test | Hardware | Result |
| --- | --- | --- |
| **CPU vs. GPU Gradient Parity** (`24` param tensors) | Xeon CPU vs. RTX 4090 | Loss rel diff **`1.33e-6`**, all 24 grads max rel L2 diff **`3.68e-5`** |
| **GPU Training Convergence Test** (`pool=12, batch=8`) | RTX 4090 (`--device cuda`) | **2,000 steps** complete in `300.5 s` (`~128 ms/step` steady), `8/8` accepted, zero `stop_grad`/NaN warnings |
| **CPU Training + `--resume` Test** (`pool=2, batch=2`) | Xeon CPU (`--device cpu`) | Steps `0→10` (`~550 ms/step` steady) + `--resume` `10→14` complete, `2/2` accepted |
| **Cross-Hardware Checkpoint Portability** | GPU-trained → CPU infer | `weights_002000.pt` (trained on RTX 4090) loaded & ran on CPU (`teapot-flat`, 30 steps in `3.51 s`, `bad=0.0`) |

> Note: The 2,000-step GPU run (`batch=8`) is a functional/convergence verification run (~0.1% of the official 500,000-step `batch=32` schedule). For production inference, use `checkpoints/2026-12-05.pt`.

### 3. Official 15-Example Inference Verification (`checkpoints/2026-12-05.pt`)

All **15 / 15 official examples** pass with `status = complete`, `bad_edge_fraction = 0.0000`, and zero dropped collision candidates (`vt_dropped = 0`, `ee_dropped = 0`):

- **Full-Length GPU Rollouts (6 cases)**:
  - `beam-mass-ratio` (`240/240`, `13.3 s`, `edge_p99 = 1.0222` vs official `1.022`)
  - `beam-stiffness-ratio` (`240/240`, `6.9 s`, `edge_p99 = 1.8842` vs official `1.884`)
  - `teapot-flat` (`480/480`, `20.1 s`, `edge_p99 = 1.0001` vs official `1.000`)
  - `teapot-random` (`1200/1200`, `79.4 s`, `edge_p99 = 1.0004` vs official `1.000`)
  - `rumba` (`1452/1452`, `613.5 s`, `edge_p99 = 1.1440` vs official `1.142`, `depth = 0.00 mm`)
  - `sphere` (`1800/1800`, `1145.9 s`, `edge_p99 = 1.0647` vs official `1.064`, `depth = 0.00 mm`)
- **60-Step End-to-End GPU Rollouts (9 heavy contact / long-horizon cases)**:
  - `twist` (`4.0 s`), `jump` (`11.0 s`), `two-layers` (`18.5 s`), `franka` (`23.3 s`), `ballet` (`28.9 s`), `breakdancing` (`38.2 s`), `basketball` (`42.4 s`), `squishy-ball` (`104.6 s`), `kick` (`300.0 s`, `JointBody` + `BodyDAT`, `depth = 0.00 mm`) — all `bad_edge_fraction = 0.0000`.
- **CPU-Only End-to-End Rollouts (`--device cpu`)**:
  - `beam-mass-ratio` (30 steps, `4.38 s`, `bad = 0.0`), `teapot-flat` (30 steps, `11.40 s`, `bad = 0.0`), `sphere` (10 steps, `59.53 s`, `bad = 0.0`, `depth = 0.00 mm`).

---

## License

MIT License (see [LICENSE](./LICENSE)).
