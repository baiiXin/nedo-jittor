# Neural Deformable Optimizer (NeDO) — Jittor (`pure-jittor`)

**NeDO-Jittor (`pure-jittor`)** is an experimental, 100% hardware-portable Pure-[Jittor](https://github.com/Jittor/jittor) reference implementation of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo). It replaces all PyTorch, Triton, NVIDIA Warp, and custom CUDA/C++ kernels with standard Jittor tensor operators (`jt.Var`, `matmul`, `argsort`, `searchsorted`, `reindex_reduce`, `scatter`) to run across CUDA, CPU, MUSA, and Ascend—serving as a zero-custom-kernel portability baseline (running `~50×–70×` slower than official NeDO on heavy cloth scenes).

| Branch | Target Hardware | Kernel Stack | Performance vs. Official & Usability |
|---|---|---|---|
| [**`main`**](https://github.com/baiiXin/nedo-jittor/tree/main) | NVIDIA CUDA GPUs (`sm_80+`) | Jittor + CUDA/CUB + Warp + Triton | **Production-ready** — `234.2 s` across all 15 scenes on RTX 4090 (`1.30×` vs. `8124a20`, on par with latest upstream); `500k` training in `1h14m` |
| | | | |
| [**`pure-jittor`**](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) *(Current)* | CUDA / CPU / MUSA / Ascend | 100% Pure Jittor Tensor Ops (`0` custom kernels) | **Experimental / Low usability** — `~50×–70×` slower than official on cloth (`~4.1h` for 14 scenes); portability reference only |
| [**`opt/musa`**](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) | Moore Threads MUSA (& CUDA) | Pure Jittor + `jt.code` SIMT (`mcc`/`nvcc`) | **Experimental / Limited usability** — `~15×–25×` slower than official RTX 4090 on cloth (for usable MUSA speed, use [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) |
| [**`opt/ascend`**](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) | Huawei Ascend 910B NPUs | Pure Jittor + `aclnn` & Ascend C | **Experimental / Low usability** — `~60×–400×` slower than official RTX 4090 on cloth (`~2.9–5.5 s/step`); functional NPU baseline |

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

Tested with `checkpoints/2026-12-05.pt` (`61,853` total steps across all 14 standard scenes; Official RTX 4090 reference from `zhojyu/nedo` `main@8124a20` Warm-JIT):

| Example | Steps | Official RTX 4090 Sim (s) | Pure-Jittor Sim (s) | Ratio vs. Official | Official `edge_p99` | Pure-Jittor `edge_p99` | `\|Δp99\|` | `bad_edge` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `two-layers` | 4,040 | 8.24 | 586.58 | 71.2× | 1.2120 | 1.1836 | 0.0284 | 0.0000 | PASS |
| `jump` | 2,890 | 4.05 | 232.74 | 57.5× | 1.1232 | 1.1230 | 0.0002 | 0.0000 | PASS |
| `ballet` | 3,870 | 10.35 | 692.28 | 66.9× | 1.1264 | 1.1393 | 0.0129 | 0.0000 | PASS |
| `sphere` | 1,800 | 5.74 | 452.80 | 78.9× | 1.0650 | 1.0653 | 0.0003 | 0.0000 | PASS |
| `twist` | 10,801 | 13.89 | 1,527.63 | 110.0× | 1.7944 | 1.8261 | 0.0317 | 0.0000 | PASS |
| `franka` | 10,140 | 8.94 | 1,295.64 | 144.9× | 1.0382 | 1.0385 | 0.0003 | 0.0000 | PASS |
| `rumba` | 1,452 | 3.05 | 180.00 | 59.0× | 1.1449 | 1.1443 | 0.0006 | 0.0000 | PASS |
| `squishy-ball` | 1,200 | 11.30 | 839.03 | 74.2× | 1.0985 | 1.0960 | 0.0025 | 0.0000 | PASS |
| `teapot-random` | 1,200 | 2.47 | 46.86 | 19.0× | 1.0002 | 1.0001 | 0.0001 | 0.0000 | PASS |
| `teapot-flat` | 480 | 1.07 | 3.77 | 3.5× | 1.0001 | 1.0005 | 0.0004 | 0.0000 | PASS |
| `beam-mass-ratio` | 240 | 0.80 | 5.51 | 6.9× | 1.0222 | 1.0222 | 0.0000 | 0.0000 | PASS |
| `beam-stiffness-ratio` | 240 | 0.81 | 5.46 | 6.7× | 1.8839 | 1.8839 | 0.0000 | 0.0000 | PASS |
| `basketball` *(Heavy)* | 12,260 | 86.41 | 5,296.00 | 61.3× | 1.1203 | 1.1277 | 0.0074 | 0.0000 | PASS |
| `breakdancing` *(Heavy)* | 11,240 | 50.47 | 3,724.66 | 73.8× | 1.3377 | 1.2733 | 0.0644 | 0.0004 | PASS |
| **14-Case Total (excl. `kick`)** | **61,853** | **207.59** | **14,888.98** | **71.7×** | **—** | **—** | **max 0.0644** | **13/14 = 0** | **14/14 PASS** |

### 3. Reproduce Benchmarks & Community Contributions

The unified two-layer verification suite is included under [`benchmarks/`](./benchmarks) alongside [`bench/`](./bench):

```bash
# Layer 1: zero-dataset 4-submodule exact Golden check (Collision, Gradients, Network, DAT)
python benchmarks/verify_submodules.py --device auto --backend optimized

# Layer 2: rollout benchmark (--suite fast12 | heavy3 | all15) & 4x4 final-frame audit PNG
python benchmarks/run_benchmark.py --suite fast12 --device auto --backend optimized --render-audit
```

Community contributions to accelerate this pure-operator engine are warmly welcome! Please verify numerical parity and runtime improvements via `benchmarks/verify_submodules.py` and `benchmarks/run_benchmark.py` before submitting a Pull Request; suggestions and PRs to improve the benchmark suite itself are also welcome.

## Quick Start

### Installation

```bash
git clone -b pure-jittor https://github.com/baiiXin/nedo-jittor.git
cd nedo-jittor
pip install "jittor>=1.3.10" numpy scipy PyYAML trimesh
pip install pyvista imageio imageio-ffmpeg matplotlib Pillow pytest  # optional, for rendering & tests
```

### Run Examples

Unpack [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) into `../nedo-examples/`:

```bash
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat --device auto
python render.py outputs/teapot-flat
pytest -q
```

## Compatibility & Limitations

- **Experimental Usability Warning:** Because BVH queries and 2M-pair CCD separator checks run as high-level Jittor tensor operators without Warp/CUDA Graph fusion, `pure-jittor` is **`~50×–70×` slower** than official NeDO on heavy cloth scenes and is **not recommended for production rollouts**. Use [`main`](https://github.com/baiiXin/nedo-jittor/tree/main) on NVIDIA GPUs and [`baiiXin/nedo-musa`](https://github.com/baiiXin/nedo-musa) on Moore Threads GPUs.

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
