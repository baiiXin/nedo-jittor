# Contributing & Automated Maintenance Guide

This repository tracks [zhojyu/nedo](https://github.com/zhojyu/nedo) with a unified, cross-hardware Jittor implementation supporting **NVIDIA CUDA**, **Moore Threads MUSA**, **Huawei Ascend ACL**, and **CPU**.

## 1. Automated Verification Tiers

1. **CPU Quick Check (Required on every PR, runs automatically in GitHub Actions CI)**
   Verifies outward sphere normals & signed clearance, double-cloth brute-force VT/EE collision oracle, DAT truncation, FP64 finite-difference energy gradients, non-zero-history solver replay, `NormalizeBackward`, packed batch invariance, and NaN episode isolation without external datasets:
   ```bash
   python -m pytest -q
   python -m bench.score --quick --device cpu --backend optimized --output outputs/quick_cpu
   ```

2. **Hardware Benchmark (Required for backend or performance PRs)**
   Run both `--backend jittor` (portable reference) and `--backend optimized` on the same machine:
   ```bash
   python benchmark_hardware.py --device auto --backend jittor --output outputs/hw_ref.json
   python benchmark_hardware.py --device auto --backend optimized --output outputs/hw_opt.json
   ```

3. **Full 14-Case Official Regression & Visual Check (Required for upstream syncs & releases)**
   Runs all 14 official examples (excluding `kick`), compares `edge_p99` / `bad_edge_fraction` and per-case + total simulation runtime against `bench/baselines/official_nedo_14cases.json`, renders MP4 previews, and generates keyframe visual comparison strips (`visual_overview_14cases.png`):
   ```bash
   python -m bench.score --full --device cuda --gpus 0,1 --output outputs/eval_14cases
   ```

## 2. Code & Architecture Conventions

- **Minimal Comments**: Keep comment and docstring density aligned with upstream `zhojyu/nedo` (concise one-line class docstrings on primary classes; inline `#` comments reserved strictly for non-obvious mathematical invariants or backend workarounds).
- **Backend Isolation**: Device probing, vendor verification, and explicit host-op counters live in `nedo/backend.py`; backend-dispatched tensor primitives live in `nedo/ops.py`. Core physics, collision, and solver modules share a single unified implementation.
- **Baseline Integrity**: Do not overwrite `bench/baselines/official_nedo_14cases.json` to make failing tests pass. Baseline updates require a dedicated PR documenting the upstream `zhojyu/nedo` commit SHA and checkpoint SHA-256.
