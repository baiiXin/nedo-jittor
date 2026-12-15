# Neural Deformable Optimizer (NeDO) — Jittor (`opt/ascend`)

**NeDO-Jittor (`opt/ascend`)** is an experimental **Huawei Ascend NPU** branch of [NeDO-Jittor](https://github.com/baiiXin/nedo-jittor) for **Ascend 910B NPUs (`Jittor ACL` + CANN 8.x/9.x)**. It eliminates all `4,132` NPU-to-CPU operator fallbacks via dense-2D NPU reductions, zero-copy `aclnn` (`libopapi.so`) bindings, and optional Ascend C vector kernels—verifying functional execution across all **15/15** scenes and NPU training without PyTorch/`torch_npu`, though cloth simulation remains `~60×–400×` slower than an RTX 4090 due to eager dynamic-shape `aclnn` dispatch.

| Branch | Target Hardware | Kernel Stack | Performance vs. Official & Usability |
|---|---|---|---|
| [**`main`**](https://github.com/baiiXin/nedo-jittor/tree/main) | NVIDIA CUDA GPUs (`sm_80+`) | Jittor + CUDA/CUB + Warp + Triton | **Production-ready** — `234.2 s` across all 15 scenes on RTX 4090 (`1.30×` vs. `8124a20`, on par with latest upstream); `500k` training in `1h14m` |
| | | | |
| [**`pure-jittor`**](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) | CUDA / CPU / MUSA / Ascend | 100% Pure Jittor Tensor Ops (`0` custom kernels) | **Experimental / Low usability** — `~50×–70×` slower than official on cloth (`~4.1h` for 14 scenes); portability reference only |
| [**`opt/musa`**](https://github.com/baiiXin/nedo-jittor/tree/opt/musa) | Moore Threads MUSA (& CUDA) | Pure Jittor + `jt.code` SIMT (`mcc`/`nvcc`) | **Experimental / Limited usability** — `~15×–25×` slower than official RTX 4090 on cloth (for usable MUSA speed, use [`nedo-musa`](https://github.com/baiiXin/nedo-musa)) |
| [**`opt/ascend`**](https://github.com/baiiXin/nedo-jittor/tree/opt/ascend) *(Current)* | Huawei Ascend 910B NPUs | Pure Jittor + `aclnn` & Ascend C | **Experimental / Low usability** — `~60×–400×` slower than official RTX 4090 on cloth (`~2.9–5.5 s/step`); functional NPU baseline |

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

**Testbed:** Huawei Ascend 910B2 (64 GB HBM, Kunpeng-920 `aarch64`, CANN `8.2.RC1`, Jittor `1.3.11` ACL, **zero PyTorch / `torch_npu`**) vs. Official NeDO (`zhojyu/nedo` `main@8124a20`) on NVIDIA RTX 4090, using `checkpoints/2026-12-05.pt`.

### 1. Submodule Golden Parity & Zero-Host-Roundtrip Audit (`bench.kernels`)

| Check / Submodule | Unpatched Pure-Jittor on Ascend | `opt/ascend` on Ascend 910B2 | Numerical Parity & Audit Result | Status |
|---|---|---|---|---|
| **NPU Operator Execution Audit** | `4,132` CPU fallbacks, `13` ACLNN errors | **`0` CPU fallbacks, `0` ACLNN errors** | `explicit_host_ops == {}` across full solver step | PASS |
| **`BodyContactQuery` & `DAT` Truncation** | NumPy `to_numpy` host reductions | **100% on-NPU dense-2D + `aclnn`** | Max error vs. Golden reference = **`0.0`** (bit-exact) | PASS |
| **`TetEnergy` & Cloth Elasticity** | HF32 matmul drift (`p99 = 1.0487 / 2.1330`) | **Pure FP32 contraction (`583.2 / 1,152.3 ms`)** | Exact `edge_p99 = 1.0250` (`tet`) & `1.0000` (`cloth`, **`3.86×` faster**) | PASS |
| **Muon + AdamW Training Step** | Crashed (`CPU op and GPU op cannot be fused`) | **100% NPU forward/backward (`137.1 ms`)** | `train.py --device acl` (`bs=2` & `bs=8`) + `--resume` 100% accepted | PASS |

### 2. Official Examples & Training on Huawei Ascend 910B2 (vs. Official RTX 4090)

| Workload / Example | Official RTX 4090 | `opt/ascend` (Ascend 910B2) | Ratio vs. Official RTX 4090 | Physical Accuracy (`edge_p99` / Depth) | Status |
|---|---:|---:|---:|---|---|
| `teapot-flat` (Full 480 steps) | 0.43 ms/step (`1.07 s`) | **81.6 ms/step (`41.0 s`)** | 38.3× | Final `edge_p99 = 1.0001`, `bad_edge = 0.0` (faster than Xeon CPU `49.3 s`) | PASS |
| `beam-mass-ratio` (Full 240 steps) | 0.85 ms/step (`0.80 s`) | **240.4 ms/step (`58.4 s`)** | 73.0× | Final `edge_p99 = 1.0222`, `bad_edge = 0.0` | PASS |
| `beam-stiffness-ratio` (Full 240 steps) | 0.85 ms/step (`0.81 s`) | **257.9 ms/step (`61.9 s`)** | 76.4× | Final `edge_p99 = 1.8839`, `bad_edge = 0.0` | PASS |
| `twist` (Early steady step) | 1.20 ms/step | **501.0 ms/step** | 417.5× | `edge_p99 = 1.0024`, `bad_edge = 0.0` | PASS |
| `sphere` (Warm steady) | 2.70 ms/step | **2,913.2 ms/step** | 1,079× | `body_max_depth = 0.0 mm`, `bad_edge = 0.0` | PASS |
| `rumba` (14-panel stitched dress) | 1.36 ms/step | **5,528.4 ms/step** | 4,065× | `edge_p99 = 1.1508`, `body_max_depth = 0.0 mm` | PASS |
| `train.py --device acl` (`bs=8`, 28k verts) | 5.67 ms/step | **609.6 ms/step** | 107.5× | `0` CPU fallbacks, `100%` accepted, `--resume` verified | PASS |
| **All 15 Official Scenes (Short Smoke)** | — | **15/15 Complete** | — | `bad_edge_fraction = 0.0` across all 15 scenes | **15/15 PASS** |

### 3. Reproduce Benchmarks & Community Contributions

```bash
# Layer 1: 4-submodule exact Golden parity check & zero-host-op NPU audit
python benchmarks/verify_submodules.py --device ascend --backend native
python -m bench.kernels --device ascend --backend native --output outputs/ascend_kernels.json

# Layer 2: Rollout benchmark suite
python benchmarks/run_benchmark.py --cases teapot-flat beam-mass-ratio beam-stiffness-ratio --device ascend --backend native
```

Community contributions—especially Ascend C AI-Core/Vector-Core kernels and static CANN graph capture—are warmly welcome! Please verify numerical accuracy and speedups via `benchmarks/verify_submodules.py` and `benchmarks/run_benchmark.py` before submitting a Pull Request; suggestions and PRs to improve the benchmark suite itself are also welcome.

## Quick Start

### Installation & Run Examples

```bash
git clone -b opt/ascend https://github.com/baiiXin/nedo-jittor.git
cd nedo-jittor
pip install numpy scipy PyYAML trimesh pyvista imageio-ffmpeg matplotlib pytest
python scripts/patch_jittor_acl.py                 # apply Jittor 1.3.11 ACL wrapper fixes
python scripts/build_ascend_kernels.py --soc Ascend910B2  # optional, when CANN bisheng is installed

python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --device ascend --backend native --output outputs/teapot-flat
```

## Compatibility & Limitations

- **Experimental Usability Warning:** Jittor 1.3.11 ACL dispatches dynamic-shape spatial-hash tensors eagerly without graph capture or hardware BVH acceleration, making multi-layer cloth rollouts **`~60×–4,000×` slower** than an RTX 4090 and **impractical for full-horizon production cloth simulation** without further custom Ascend C kernel fusion.

## Acknowledgements

- Original paper and implementation: **Neural Deformable Optimizer** ([zhojyu/nedo](https://github.com/zhojyu/nedo)) by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, and Anka He Chen† ([Paper](https://zhoujingyu.com/nedo.pdf)).
- Divide and Truncate (DAT) in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton).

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
