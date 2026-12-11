# Neural Deformable Optimizer (NeDO) — Jittor

A **Jittor** framework drop-in replacement of the official [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) implementation (synced to upstream commit `5f9e94f`), removing the PyTorch dependency while preserving full CLI, configuration, and checkpoint compatibility.

**Original Authors:** Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen† (\* Equal contribution, † Corresponding authors)

[Official Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

---

## Status

| Component | Status | Notes |
| --- | --- | --- |
| **Inference (`infer.py`)** | Verified (15/15 examples) | Torch-free; directly loads official PyTorch `.pt` checkpoints (`checkpoints/2026-12-05.pt`); exact collision parity with upstream PyTorch; ~1.59× faster total simulation time across all 15 official examples on RTX 4090. |
| **Rendering (`render.py`)** | Verified | Works out of the box with `pyvista` and `imageio-ffmpeg`. |
| **Data Preparation (`prepare_data.py`)** | Verified | Torch-free SMPL/garment/motion preprocessing. |
| **Training (`train.py`)** | **Experimental / Known Issues** | Runs end-to-end without PyTorch (~8.8 ms/step on RTX 4090, ~74 min for 500k steps), **but self-trained checkpoints currently still have stability/quality issues on several hard contact scenes** (e.g., `kick`, `franka`, `basketball`, `breakdancing`) and do not yet reliably match `checkpoints/2026-12-05.pt`. **Please use the official pretrained checkpoint for inference.** |

> [!WARNING]
> **Training is currently experimental and still has known issues.** Although `train.py` completes 500,000 steps end-to-end with Jittor, self-trained checkpoints exhibit instability and checkpoint-to-checkpoint variance on challenging contact/friction scenes. Training parity and stability improvements are ongoing.

---

## Key Changes vs. Official PyTorch Repo

This repository keeps the exact same entrypoints (`infer.py`, `render.py`, `prepare_data.py`, `train.py`), YAML configs (`config.yaml`, `train.yaml`, `examples/configs/*.yaml`), and simulation physics as [zhojyu/nedo](https://github.com/zhojyu/nedo), with the PyTorch runtime replaced by Jittor and custom CUDA kernels:

- **Zero PyTorch Dependency**: Pure Jittor (`jittor>=1.3.11`) + NVIDIA Warp + Triton + native CUDA/CUB helpers (`nedo/cuda_ops.py`).
- **Torch-Free Checkpoint Loading**: Built-in pure-Python reader (`nedo/config.py`) loads official PyTorch ZIP `.pt` checkpoints (e.g., `checkpoints/2026-12-05.pt`) directly without importing `torch`.
- **Native CUDA Spatial-Hash Broadphase & Narrowphase**: Custom warp-level CUDA/CUB collision kernels (`nedo/collision/hash.py`, `nedo/cuda_ops.py`) with verified set-exact VT/EE contact parity against the official Triton implementation.
- **CUDA Graph Inference & Fused Network**: Preserves Warp CUDA Graph capture (`nedo/solver/graph.py`) and Triton fused inference (`nedo/nn/fused.py`).

---

## Installation

Tested environment: Linux with an NVIDIA GPU (CUDA 12, Jittor 1.3.11, **no PyTorch required**).

```bash
conda env create -f environment.yml
conda activate nedo-jittor
```

Optional dependencies for rendering rollout videos:

```bash
python -m pip install pyvista imageio-ffmpeg
```

### Environment Notes

- **CUDA Toolkit Selection**: If multiple CUDA toolkits are installed, point Jittor to your CUDA 12 `nvcc` (for example `export nvcc_path=/usr/local/cuda-12.4/bin/nvcc`).
- **Skipping Unused cuDNN Check**: NeDO uses no convolution layers. If cuDNN 8 headers are not installed in your CUDA 12 toolkit, set `export conv_opt=1` before running Jittor.
- **Warp & Driver Compatibility**: On CUDA 12 drivers (e.g., Driver 555 / CUDA 12.5), install a CUDA 12-compatible `warp-lang` build (e.g., `warp-lang==1.17.0`).

---

## Inference

### Pretrained Checkpoint

Use the official pretrained checkpoint `checkpoints/2026-12-05.pt` directly (loaded without PyTorch).

### Running the 15 Official Examples

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack it next to this repository:

```text
path/to/workspace/
├── nedo-jittor/
└── nedo-examples/
```

Run any of the 15 official examples:

```bash
# Climbing stairs with two garments
python infer.py --config examples/configs/two-layers.yaml --weights checkpoints/2026-12-05.pt --output outputs/two-layers
python render.py outputs/two-layers

# Playing basketball with three garments
python infer.py --config examples/configs/basketball.yaml --weights checkpoints/2026-12-05.pt --output outputs/basketball
python render.py outputs/basketball

# Breakdancing with three garments
python infer.py --config examples/configs/breakdancing.yaml --weights checkpoints/2026-12-05.pt --output outputs/breakdancing
python render.py outputs/breakdancing

# Jumping with a sleeveless dress
python infer.py --config examples/configs/jump.yaml --weights checkpoints/2026-12-05.pt --output outputs/jump
python render.py outputs/jump

# Ballet with two garments
python infer.py --config examples/configs/ballet.yaml --weights checkpoints/2026-12-05.pt --output outputs/ballet
python render.py outputs/ballet

# Five cloth sheets on a rotating sphere
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-05.pt --output outputs/sphere
python render.py outputs/sphere

# Twisting a cloth mesh
python infer.py --config examples/configs/twist.yaml --weights checkpoints/2026-12-05.pt --output outputs/twist
python render.py outputs/twist

# Folding a T-shirt with a Franka robot
python infer.py --config examples/configs/franka.yaml --weights checkpoints/2026-12-05.pt --output outputs/franka
python render.py outputs/franka

# Rumba with a dress stitched from multiple panels (unseen stitching energy)
python infer.py --config examples/configs/rumba.yaml --weights checkpoints/2026-12-05.pt --output outputs/rumba
python render.py outputs/rumba

# High kick with a multi-layer dress stitched from multiple panels (unseen stitching energy)
python infer.py --config examples/configs/kick.yaml --weights checkpoints/2026-12-05.pt --output outputs/kick
python render.py outputs/kick

# Dropping a squishy ball onto the ground (unseen volumetric elasticity)
python infer.py --config examples/configs/squishy-ball.yaml --weights checkpoints/2026-12-05.pt --output outputs/squishy-ball
python render.py outputs/squishy-ball

# Recovering a volumetric teapot from random vertex positions (unseen volumetric elasticity)
python infer.py --config examples/configs/teapot-random.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-random
python render.py outputs/teapot-random

# Recovering a volumetric teapot from a flattened plane (unseen volumetric elasticity)
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat
python render.py outputs/teapot-flat

# Hanging volumetric beam with a 100:1 mass ratio (unseen volumetric elasticity)
python infer.py --config examples/configs/beam-mass-ratio.yaml --weights checkpoints/2026-12-05.pt --output outputs/beam-mass-ratio
python render.py outputs/beam-mass-ratio

# Cantilever volumetric beam with a 100:1 stiffness ratio (unseen volumetric elasticity)
python infer.py --config examples/configs/beam-stiffness-ratio.yaml --weights checkpoints/2026-12-05.pt --output outputs/beam-stiffness-ratio
python render.py outputs/beam-stiffness-ratio
```

On headless Linux servers, prefix rendering with `xvfb-run -a python render.py outputs/<case>`.

### Inference Verification Summary (RTX 4090, `checkpoints/2026-12-05.pt`)

- **15 / 15 examples completed** with `bad_edge_fraction = 0.0` and visually matching rollouts against official PyTorch `zhojyu/nedo` (`5f9e94f`).
- **Collision parity**: 100% exact VT/EE pair set match across uncapped `Detector`, capped overflow `Detector`, `BodyDAT`, `SurfaceDetector`, and bit-exact `BodyContactQuery`.
- **Total pure simulation time (15 examples)**: **`279.1 s`** (Jittor) vs **`443.5 s`** (official PyTorch, ~**1.59×** speedup; e.g., `kick` 2.01×, `twist` 1.80×, `two-layers` 1.69×, `basketball` 1.54×).

---

## Training (Experimental / Known Issues)

> [!CAUTION]
> Training in this Jittor port is currently **experimental** and **known to have stability issues**. While the training loop executes end-to-end (~8.8 ms/step, ~74 min for 500k steps on RTX 4090) and uses the same `train.yaml` recipe as upstream, self-trained checkpoints can still fail or degrade on difficult contact/friction scenes (such as `kick`, `franka`, `basketball`, and `breakdancing`). Further investigation into training parity (e.g., Muon Newton-Schulz precision/momentum details, RNG trajectory variance, and checkpoint averaging/EMA) is still needed.

### Training Data

Training uses 15 garment assets from [HOOD](https://github.com/dolorousrtur/hood) and [ContourCraft](https://github.com/dolorousrtur/ContourCraft), 56 human motion sequences from [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and the [SMPL](https://smpl.is.tue.mpg.de) body model.

1. Download [hood_data.zip](https://drive.google.com/file/d/1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs/view?usp=sharing) and [ccraft_data.zip](https://drive.google.com/file/d/1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD/view?usp=sharing).
2. Download `SMPL_python_v.1.1.0.zip` from [SMPL](https://smpl.is.tue.mpg.de).
3. Clone `vto-dataset`:

   ```bash
   git clone https://github.com/isantesteban/vto-dataset.git
   ```

Place all datasets under a `datasets/` directory next to this repository:

```text
path/to/workspace/
├── nedo-jittor/
└── datasets/
    ├── SMPL_python_v.1.1.0/
    ├── hood_data/
    ├── ccraft_data/
    └── vto-dataset/
```

Prepare the cached garment meshes and motion sequences:

```bash
python prepare_data.py --config train.yaml
```

### Start Training

```bash
python train.py --config train.yaml --output outputs/train

# Resume from checkpoint
python train.py --config train.yaml --output outputs/train --resume outputs/train/checkpoint.pt
```

---

## Repository Structure

```text
nedo-jittor/
├── checkpoints/        # Pretrained weights (compatible with official PyTorch .pt format)
├── examples/           # Scene configs and procedural scene builders
├── nedo/               # Core Jittor library
│   ├── collision/      # Spatial-hash broadphase, body BVH, and DAT
│   ├── energy/         # Elasticity, contact, stitches, and tetrahedral energy
│   ├── nn/             # Graph neural optimizer and Triton fused inference
│   ├── solver/         # Solver, joint-body solver, and CUDA Graph runner
│   ├── train/          # Self-supervised training loop, dataset, and SMPL helpers (experimental)
│   ├── cuda_ops.py     # Native CUDA/CUB kernels and zero-copy Jittor/Warp/Triton bridges
│   └── warp_utils.py   # Warp array/stream interop
├── config.yaml         # Default inference configuration
├── train.yaml          # Training configuration
├── environment.yml     # Conda environment specification (no PyTorch)
├── prepare_data.py     # Training data preparation entrypoint
├── train.py            # Training entrypoint (experimental)
├── infer.py            # Inference entrypoint
└── render.py           # Rollout renderer
```

---

## Citation

If you use this codebase, please cite the original NeDO paper:

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```

## Acknowledgements

- This repository is a Jittor port of the official [zhojyu/nedo](https://github.com/zhojyu/nedo) codebase.
- The Divide and Truncate (DAT) implementation in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton).
- The inference examples use assets from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), and [ContourCraft](https://github.com/dolorousrtur/ContourCraft).
- The pretrained checkpoint was trained on data from [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), and [VTO-Dataset](https://github.com/isantesteban/vto-dataset).

## License

This repository is licensed under [Apache License 2.0](LICENSE).
