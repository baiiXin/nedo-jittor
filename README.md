# Neural Deformable Optimizer (NeDO) — Jittor (`opt/musa`)

**NeDO-Jittor (`opt/musa`)** is an experimental **Moore Threads MUSA** branch of [NeDO-Jittor](https://github.com/baiiXin/nedo-jittor), adding **warp-size-agnostic native SIMT `jt.code` kernels** (`mcc` / `nvcc`) on top of the Pure-Jittor engine for `IGLICT/Jittor_MUSA`. While `3×–9×` faster than unoptimized Pure-Jittor, it still lacks graph capture and `muBLAS` TensorCore fusion (`~15×–25×` slower than official RTX 4090 on heavy cloth); **for practical MUSA simulation and 500k training (`4h51m`), please use [`baiiXin/nedo-musa`](https://github.com/baiiXin/nedo-musa)**.

| Branch | Target Hardware | Kernel Stack | Performance vs. Official & Usability |
|---|---|---|---|
| [**`main`**](https://github.com/baiiXin/nedo-jittor/tree/main) | NVIDIA CUDA GPUs (`sm_80+`) | Jittor + CUDA/CUB + Warp + Triton | **Production-ready** — `234.2 s` across all 15 scenes on RTX 4090 (`1.30×` vs. `8124a20`, on par with latest upstream); `500k` training in `1h14m` |
| | | | |
| [**`pure-jittor`**](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) | CUDA / CPU / MUSA / Ascend | 100% Pure Jittor Tensor Ops (`0` custom kernels) | **Experimental / Low usability** — `~50×–70×` slower than official on cloth (`~4.1h` for 14 scenes); portability reference only |
| [**`opt/musa`**](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) *(Current)* | Moore Threads MUSA (& CUDA) | Pure Jittor + `jt.code` SIMT (`mcc`/`nvcc`) | **Experimental / Limited usability** — `~15×–25×` slower than official RTX 4090 on cloth (for usable MUSA speed, use [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) |
| [**`opt/ascend`**](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) | Huawei Ascend 910B NPUs | Pure Jittor + `aclnn` & Ascend C | **Experimental / Low usability** — `~60×–400×` slower than official RTX 4090 on cloth (`~2.9–5.5 s/step`); functional NPU baseline |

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

All `nedo/backends/musa/kernels.py` operators use `block=128` with **zero `__shfl_*` or 32-lane warp assumptions** (safe across MTT S4000 `warpSize = 128`, MTT S5000 `warpSize = 32`, and NVIDIA `warpSize = 32`):

| Submodule / Benchmark | `optimized` (Pure Jittor) | `native` (SIMT `jt.code`) | Speedup vs. Pure Jittor | Error vs. Reference Golden | Status |
|---|---:|---:|---:|---|---|
| **Elasticity Gradients (Stretch + Bend)** | 1.087 ms | **0.055 ms** | **19.8×** | `max_err = 1.64e-7` | PASS |
| **GNN `CSRNeighborMean` (Fwd + Bwd)** | 0.086 ms | **0.040 ms** | **2.15×** | `fwd/bwd max_err = 2.38e-7` | PASS |
| **Body Contact Candidate Reduction** | 6.722 ms | **4.610 ms** | **1.46×** | `clearance_err = 5.96e-8` | PASS |
| **Spatial-Hash VT + EE Narrowphase** | 6.832 ms | **2.974 ms** | **2.30×** | `vt_symdiff = 0`, `ee_symdiff = 0` | PASS |
| **DAT Projection + Cloth Contact/Friction** | 10.261 ms | **0.529 ms** | **19.4×** | `grad_rel_err = 2.70e-5` | PASS |
| **Official `basketball` (60 steps, RTX 4090)** | 373.00 ms/step | **127.86 ms/step** | **2.92×** *(still `~18×` slower than Official `6.96 ms`)* | `RMS = 0.13 mm`, `Δp99 = 0.0002` | PASS |

### 2. Moore Threads MTT S4000 (48 GB, MUSA 5.2.0) Real-Hardware Verification

| Workload / Scene on MTT S4000 | Official RTX 4090 Steady | `opt/musa` on MTT S4000 | Ratio vs. Official RTX 4090 | Quality Metrics | Status |
|---|---:|---:|---:|---|---|
| `teapot-flat` (Full 480 steps) | 0.43 ms/step (`1.07 s`) | **25.8 ms/step (`11.7 s`)** | 10.9× | `edge_p99 = 1.0000`, `bad_edge = 0.0` | PASS |
| `beam-mass-ratio` (Full 240 steps) | 0.85 ms/step (`0.80 s`) | **67.6 ms/step (`15.8 s`)** | 19.8× | `edge_p99 = 1.0222`, `bad_edge = 0.0` | PASS |
| `twist` (Early steady step) | 1.20 ms/step | **97.0 ms/step** | 80.8× | `edge_p99 = 1.0032`, `bad_edge = 0.0` | PASS |
| `sphere` (5-layer cloth + sphere) | 2.70 ms/step | **400.1 ms/step** *(9.1× over Pure-Jittor)* | 148.2× | `body_max_depth = 0.0 mm`, `bad_edge = 0.0` | PASS |
| `rumba` (14-panel stitched dress) | 1.36 ms/step | **646.3 ms/step** *(8.2× over Pure-Jittor)* | 475.2× | `edge_p99 = 1.1396`, `body_max_depth = 0.0 mm` | PASS |
| `train.py --device musa` (`batch_size=8`) | 5.67 ms/step | **242.9 ms/step** *(2.2× over Pure-Jittor)* | 42.8× | `100%` accepted, `--resume` verified | PASS |
| **All 15 Official Scenes (Short Smoke)** | — | **15/15 Complete** | — | `bad_edge_fraction = 0.0` across all 15 scenes | **15/15 PASS** |

### 3. Reproduce Benchmarks & Community Contributions

```bash
# Layer 1: 4-submodule exact Golden parity check + 6-family SIMT kernel Golden check
python benchmarks/verify_submodules.py --device musa --backend native
python -m bench.kernels --device musa --backend native --output outputs/musa_kernels.json

# Layer 2: Rollout benchmark suite
python benchmarks/run_benchmark.py --suite fast12 --device musa --backend native
```

Community contributions to further optimize Jittor-MUSA kernels are welcome! Verify your changes with `benchmarks/verify_submodules.py` and `benchmarks/run_benchmark.py` before submitting a Pull Request; feedback and PRs improving the benchmark suite itself are also welcome.

## Quick Start

### Installation & Run Examples

```bash
git clone -b opt/musa https://github.com/baiiXin/nedo-jittor.git
cd nedo-jittor
pip install numpy scipy PyYAML trimesh pyvista imageio-ffmpeg matplotlib pytest
python scripts/patch_jittor_musa.py  # apply MUSA 5.x enum/switch fix to Jittor_MUSA

python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --device musa --backend native --output outputs/teapot-flat
python render.py outputs/teapot-flat
```

## Compatibility & Limitations

- **Limited Usability vs. Native `nedo-musa`:** Because `IGLICT/Jittor_MUSA` lacks `MUSAGraph` capture, BVH acceleration, and `muBLAS` FP16 TensorCore fusion, full-length cloth rollouts on this branch remain an order of magnitude slower than [`baiiXin/nedo-musa`](https://github.com/baiiXin/nedo-musa) (which achieves `3.7 ms/step` on `teapot-flat`, `28.0 ms/step` on `rumba`, and `35.0 ms/step` 500k training on the same MTT S4000).

## Acknowledgements

- Original paper and implementation: **Neural Deformable Optimizer** ([zhojyu/nedo](https://github.com/zhojyu/nedo)) by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, and Anka He Chen† ([Paper](https://zhoujingyu.com/nedo.pdf)).
- Divide and Truncate (DAT) in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton); MUSA Jittor backend builds upon [`IGLICT/Jittor_MUSA`](https://github.com/IGLICT/Jittor_MUSA).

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
