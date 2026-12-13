#!/usr/bin/env python3
"""Idempotent MUSA 5.2.0 compatibility patch for IGLICT/Jittor_MUSA.

MUSA 5.2.0 removed several legacy status enum constants (e.g.
MUBLAS_STATUS_INVALID_POINTER, MUBLAS_STATUS_INVALID_SIZE,
MURAND_STATUS_NOT_CREATED, and duplicate MUSPARSE_STATUS_* aliases) that cause
compile errors in Jittor's generated helper_cublas.cc, helper_curand.cc, and
helper_cusparse.cc wrappers.

Usage:
    python scripts/patch_jittor_musa.py
    python scripts/patch_jittor_musa.py --jittor-root /path/to/Jittor_MUSA
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

_CUBLAS_NEW = """#ifdef _MUBLAS_H_
const char *_cudaGetErrorEnum(mublasStatus_t error) {
  if (error == MUBLAS_STATUS_SUCCESS)         return "MUBLAS_STATUS_SUCCESS";
  if (error == MUBLAS_STATUS_INVALID_HANDLE)  return "MUBLAS_STATUS_INVALID_HANDLE";
  if (error == MUBLAS_STATUS_NOT_IMPLEMENTED) return "MUBLAS_STATUS_NOT_IMPLEMENTED";
  if (error == MUBLAS_STATUS_INVALID_VALUE)   return "MUBLAS_STATUS_INVALID_VALUE";
  if (error == MUBLAS_STATUS_MEMORY_ERROR)    return "MUBLAS_STATUS_MEMORY_ERROR";
  if (error == MUBLAS_STATUS_INTERNAL_ERROR)  return "MUBLAS_STATUS_INTERNAL_ERROR";
  return "<unknown>";
}
#endif"""

_CUSPARSE_NEW = """const char *_cudaGetErrorEnum(musparseStatus_t error) {
  if (error == MUSPARSE_STATUS_SUCCESS) return "MUSPARSE_STATUS_SUCCESS";
  return "MUSPARSE_STATUS_ERROR";
}"""


def _locate_musa_compiler(jittor_root: Path | None) -> Path:
    candidates: list[Path] = []
    if jittor_root is not None:
        candidates.append(jittor_root / "python" / "jittor" / "extern" / "musa" / "musa_compiler.py")
        candidates.append(jittor_root / "extern" / "musa" / "musa_compiler.py")
    else:
        try:
            import importlib.util
            spec = importlib.util.find_spec("jittor")
            if spec and spec.origin:
                candidates.append(Path(spec.origin).parent / "extern" / "musa" / "musa_compiler.py")
        except Exception:
            pass
        candidates.append(Path("/root/autodl-tmp/Jittor_MUSA/python/jittor/extern/musa/musa_compiler.py"))

    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not locate jittor/extern/musa/musa_compiler.py. "
        "Pass --jittor-root /path/to/Jittor_MUSA explicitly."
    )


def patch_file(path: Path, *, dry_run: bool = False) -> tuple[bool, list[str]]:
    src = path.read_text(encoding="utf-8")
    updated = src
    changes: list[str] = []

    # 1. helper_cublas.cc: replace switch(error) with MUSA 5.2.0-safe if-chain
    cublas_pat = re.compile(
        r"#ifdef _MUBLAS_H_\nconst char \*_cudaGetErrorEnum\(mublasStatus_t error\) \{.*?\n\}\n#endif",
        re.DOTALL,
    )
    m = cublas_pat.search(updated)
    if m and "switch (error)" in m.group(0):
        updated = updated[:m.start()] + _CUBLAS_NEW + updated[m.end():]
        changes.append("helper_cublas.cc (MUBLAS_STATUS_* switch -> MUSA 5.2.0 if-chain)")

    # 2. helper_curand.cc: remove MURAND_STATUS_NOT_CREATED case
    curand_line = re.compile(r"^[ \t]*case MURAND_STATUS_NOT_CREATED:[^\n]*\n", re.MULTILINE)
    if curand_line.search(updated):
        updated = curand_line.sub("", updated)
        changes.append("helper_curand.cc (removed MURAND_STATUS_NOT_CREATED)")

    # 3. helper_cusparse.cc: replace switch(error) with MUSA 5.2.0-safe check
    cusparse_pat = re.compile(
        r"const char \*_cudaGetErrorEnum\(musparseStatus_t error\) \{.*?\n\}",
        re.DOTALL,
    )
    m = cusparse_pat.search(updated)
    if m and "switch (error)" in m.group(0):
        updated = updated[:m.start()] + _CUSPARSE_NEW + updated[m.end():]
        changes.append("helper_cusparse.cc (MUSPARSE_STATUS_* switch -> MUSA 5.2.0 check)")

    changed = updated != src
    if changed and not dry_run:
        path.write_text(updated, encoding="utf-8")
    return changed, changes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jittor-root", type=Path, default=None, help="Path to Jittor_MUSA repo or jittor package dir")
    parser.add_argument("--check", action="store_true", help="Check status without modifying files")
    args = parser.parse_args()

    target = _locate_musa_compiler(args.jittor_root)
    changed, changes = patch_file(target, dry_run=args.check)
    if not changed:
        print(f"[ok] Already MUSA 5.2.0 compatible: {target}")
        return 0
    verb = "Would patch" if args.check else "Patched"
    print(f"[{verb}] {target}:")
    for item in changes:
        print(f"  - {item}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
