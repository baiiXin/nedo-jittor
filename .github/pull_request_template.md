## Summary

- **Change Type**: `Parity` / `Optimization` / `Upstream Sync` / `Bugfix`
- **Affected Modules**:
- **Tested Devices / Backends**:
- **Base SHA / Head SHA**:

## Verification Commands

```bash
python -m pytest -q
python -m bench.score --quick --device cpu --backend optimized --output outputs/quick_cpu
```

## 14-Case Official Benchmark (`--full`, excl. `kick`)

| Metric | Base / Official NeDO | Head | Status |
| :--- | ---: | ---: | :---: |
| Completed Cases (`bad_edge == 0`) | 14 / 14 | | |
| Max `|Δ edge_p99|` vs Official | - | | |
| Total Simulation Time (14 cases) | `210.07s` (Official RTX 4090) | | |
| Visual Previews (`visual_overview_14cases.png`) | Verified | | |

## Checklist

- [ ] `python -m pytest -q` passes with zero errors.
- [ ] `python -m bench.score --quick` passes on target hardware.
- [ ] Comment density remains concise and aligned with upstream `zhojyu/nedo`.
- [ ] Frozen baseline (`bench/baselines/official_nedo_14cases.json`) was **not** modified (or includes explicit maintainer justification).
