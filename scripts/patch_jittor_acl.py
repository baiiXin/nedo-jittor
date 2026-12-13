"""Idempotent patcher for Jittor 1.3.11 Huawei Ascend ACL backend bugs.

Fixes four verified bugs in upstream Jittor 1.3.11's ACL wrapper:
  1. acl_compiler.py: identity checks (`is None` / `is Ellipsis`) instead of `==` on jt.Var slices.
  2. acl_compiler.py: fix infinite recursion in `getitem_acl` fallback (`x[...]` -> original `getitem`).
  3. aclops/stack_op.py: normalize negative `dim` (e.g. `dim=-1`) before computing output shape.
  4. aclops/where_op.py: promote Python scalar branches and broadcast output shape across (cond, x, y).

Usage:
    python3 scripts/patch_jittor_acl.py
"""

from pathlib import Path
import sys


def _patch_file(path: Path, replacements: list[tuple[str, str, str]]) -> bool:
    if not path.exists():
        print(f"  [skip] not found: {path}")
        return False
    text = path.read_text()
    changed = False
    for desc, old, new in replacements:
        if new in text:
            print(f"  [ok]   already patched ({desc}): {path.name}")
            continue
        if old not in text:
            print(f"  [warn] anchor not found ({desc}) in {path}")
            continue
        text = text.replace(old, new, 1)
        changed = True
        print(f"  [fix]  applied ({desc}): {path.name}")
    if changed:
        path.write_text(text)
    return changed


def main():
    import importlib.util
    spec = importlib.util.find_spec("jittor")
    if spec is None or not spec.origin:
        print("ERROR: jittor is not installed in the current Python environment.", file=sys.stderr)
        sys.exit(1)
    jt_root = Path(spec.origin).resolve().parent
    acl_dir = jt_root / "extern" / "acl"
    if not acl_dir.exists():
        print(f"ERROR: {acl_dir} not found (this Jittor build has no ACL backend).", file=sys.stderr)
        sys.exit(1)

    print(f"Patching Jittor ACL backend at {acl_dir} ...")

    _patch_file(
        acl_dir / "acl_compiler.py",
        [
            (
                "slices.count(None) -> identity",
                "not_none_cnt = len(slices) - slices.count(None)",
                "not_none_cnt = len(slices) - sum(1 for s in slices if s is None)",
            ),
            (
                "s == Ellipsis -> s is Ellipsis",
                "elif s == Ellipsis:",
                "elif s is Ellipsis:",
            ),
            (
                "fix getitem_acl fallback infinite recursion",
                "        try:\n"
                "            result = GetItemACL()(x, slices_without_none, return_x)\n"
                "        except Exception as e:\n"
                "            result = x[slices_without_none]",
                "        try:\n"
                "            result = GetItemACL()(x, slices_without_none, return_x)\n"
                "        except Exception as e:\n"
                "            result = fake_getitem(x, slices_without_none)",
            ),
        ],
    )

    _patch_file(
        acl_dir / "aclops" / "stack_op.py",
        [
            (
                "normalize negative dim",
                "        input_shape = list(input_tensors[0].shape)\n"
                "        output_shape = input_shape[:dim] + [len(input_tensors)",
                "        input_shape = list(input_tensors[0].shape)\n"
                "        if dim < 0:\n"
                "            dim += len(input_shape) + 1\n"
                "        output_shape = input_shape[:dim] + [len(input_tensors)",
            ),
        ],
    )

    _patch_file(
        acl_dir / "aclops" / "where_op.py",
        [
            (
                "promote scalar branches",
                "            self.condition = condition\n\n            if x.dtype != y.dtype:",
                "            self.condition = condition\n\n"
                "            if not isinstance(x, jt.Var) and isinstance(y, jt.Var):\n"
                "                x = jt.full_like(y, x)\n"
                "            if not isinstance(y, jt.Var) and isinstance(x, jt.Var):\n"
                "                y = jt.full_like(x, y)\n"
                "            if not isinstance(x, jt.Var):\n"
                "                x = jt.array(x)\n"
                "            if not isinstance(y, jt.Var):\n"
                "                y = jt.array(y)\n\n"
                "            if x.dtype != y.dtype:",
            ),
            (
                "broadcast output shape",
                "            result = where_cmd(\"Where\", [condition, x, y],\n"
                "                               output_dtypes=[x.dtype],\n"
                "                               output_shapes=[x.shape],",
                "            out_shape = np.broadcast_shapes(tuple(condition.shape), tuple(x.shape), tuple(y.shape))\n"
                "            self.out_shape = out_shape\n"
                "            result = where_cmd(\"Where\", [condition, x, y],\n"
                "                               output_dtypes=[x.dtype],\n"
                "                               output_shapes=[out_shape],",
            ),
        ],
    )
    print("Done.")


if __name__ == "__main__":
    main()
