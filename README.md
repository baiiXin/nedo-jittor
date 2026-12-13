# Neural Deformable Optimizer (NeDO) — Moore Threads MUSA Native SIMT Branch (`opt/musa`)

Hardware-accelerated branch of [Pure-Jittor NeDO](https://github.com/baiiXin/nedo-jittor/tree/pure-jittor) adding **warp-size-agnostic native SIMT `jt.code` kernels** (`--backend native`, default under `--backend auto` on MUSA and CUDA) for **Moore Threads MUSA GPUs (`IGLICT/Jittor_MUSA` + `mcc`)** and **NVIDIA CUDA GPUs (`nvcc`)**.

Built directly on top of the unified `pure-jittor` engine (`667ba2b`), retaining automatic fallback to `--backend optimized` if native SIMT kernel compilation is unavailable.

---

## Native SIMT Fused Kernels (`nedo/backends/musa/kernels.py`)

All kernels use **128-thread blocks with zero warp-size assumptions** (no `__shfl_*` or 32-lane masks — safe across **Moore Threads MTT S4000 `warpSize = 128`**, **MTT S5000 `warpSize = 32`**, and **NVIDIA `warpSize = 32`**) and **zero host `cuda*` runtime API calls** so `Jittor_MUSA`'s `musa_compiler.py` compiles them directly via `mcc`:

1. **Fused Elasticity Gradients (`stretching_terms_simt`, `bending_terms_simt`)**: Single-launch Baraff–Witkin triangle stretching and discrete shell hinge bending energy + atomic vertex gradient accumulation (`1.087 ms -> 0.055 ms`, **`19.8×`**).
2. **CSR GNN Neighbor Aggregation (`CSRNeighborMean`, `jt.Function`)**: Fused forward and backward CSR neighbor mean (`(V, W)` with `W = 96`) replacing edge-list `gather` + `reindex_reduce` (`0.086 ms -> 0.040 ms`, **`2.15×`**).
3. **2-Pass Atomic Body Candidate Reduction (`body_reduce_candidates_simt`)**: Fused AABB filter + exact point-triangle distance + IEEE-754 32-bit `atomicMin` distance & deterministic smallest-face-ID tie-break with zero host `jt.where` syncs (`6.722 ms -> 4.610 ms`, **`1.46×`**).
4. **Fused Spatial Hash Narrowphase (`hash_narrow_vt_simt`, `hash_narrow_ee_simt`)**: Single-pass shared-vertex check + AABB culling + exact point-triangle / segment-segment distance test (`6.832 ms -> 2.974 ms`, **`2.30×`**, exact `vt_symdiff = 0`, `ee_symdiff = 0`).
5. **Zero-Sync Fused DAT Projection & Cloth Contact (`dat_fractions_simt`, `cloth_contact_simt`)**: Single-pass VT+EE separator certification, line-search truncation `atomicMin`, and cloth contact + friction gradient accumulation (`10.261 ms -> 0.529 ms`, **`19.4×`**).

---

## Quick Verification on Moore Threads MTT S4000 (`Jittor_MUSA`)

```bash
# 1. Inspect / apply Jittor_MUSA + MUSA 5.x compatibility patch
python scripts/patch_jittor_musa.py --check
python scripts/patch_jittor_musa.py

# 2. Run 6-family per-kernel Golden Tests & Solver-Step benchmark
python -m bench.kernels --device musa --backend native --output outputs/musa_kernels.json

# 3. Run unit + quick regression suite
pytest -q
python -m bench.score --quick --device musa --backend native --output outputs/quick_musa

# 4. Compare native SIMT vs pure-Jittor optimized on official scenes
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-05.pt --device musa --backend optimized --steps 60 --output outputs/sphere_opt
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-05.pt --device musa --backend native --steps 60 --output outputs/sphere_nat
python infer.py --config examples/configs/basketball.yaml --weights checkpoints/2026-12-05.pt --device musa --backend native --steps 60 --output outputs/bball_nat
```

---

## Pre-Verified Golden & End-to-End Speedup (`--backend native` vs `--backend optimized`, RTX 4090)

| Benchmark | `optimized` (Pure Jittor) | `native` (SIMT `jt.code`) | Speedup | Accuracy vs `optimized` |
| :--- | ---: | ---: | ---: | :--- |
| Elasticity Gradients (Stretch + Bend) | 1.087 ms | **0.055 ms** | **19.8×** | `max_err = 1.64e-7` |
| GNN Neighbor Mean (Fwd + Bwd) | 0.086 ms | **0.040 ms** | **2.15×** | `fwd/bwd max_err = 2.38e-7` |
| Body Contact Candidate Query | 6.722 ms | **4.610 ms** | **1.46×** | `clearance_err = 5.96e-8` |
| Spatial Hash VT + EE Narrowphase | 6.832 ms | **2.974 ms** | **2.30×** | `vt_symdiff = 0, ee_symdiff = 0` |
| DAT Projection + Cloth Contact/Friction | 10.261 ms | **0.529 ms** | **19.4×** | `grad_rel_err = 2.70e-5` |
| Synthetic 2-Layer Cloth + Sphere `Solver.step` | 162.52 ms/step | **54.18 ms/step** | **3.00×** | `pos_err = 0.0, p99 = 1.1230` |
| Official `basketball` (60 steps, warm cache) | 373.00 ms/step | **127.86 ms/step** | **2.92×** | `RMS = 0.13 mm, p99 = 1.1295` |

---

## License

Apache-2.0 (see [`LICENSE`](./LICENSE)).
