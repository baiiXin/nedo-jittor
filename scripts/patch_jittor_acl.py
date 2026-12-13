"""Idempotent compatibility patch for Jittor 1.3.11 Huawei Ascend ACL backend."""
import argparse
import importlib.util
from pathlib import Path
import sys


def _patch_file(path: Path, replacements: list[tuple[str, str, str]], *, dry_run: bool = False) -> tuple[bool, list[str]]:
    if not path.is_file():
        return False, [f"missing target file: {path}"]
    text = path.read_text(encoding="utf-8")
    errors: list[str] = []
    changed = False
    for desc, old, new in replacements:
        if new in text:
            continue
        if old not in text:
            errors.append(f"anchor not found ({desc}) in {path}")
            continue
        text = text.replace(old, new, 1)
        changed = True
        print(f"  [{'would-fix' if dry_run else 'fix'}] {path.name}: {desc}")
    if changed and not dry_run and not errors:
        path.write_text(text, encoding="utf-8")
    return changed, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jittor-root", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="Verify patch status without modifying files")
    args = parser.parse_args()

    if args.jittor_root is not None:
        jt_root = args.jittor_root.resolve()
        if (jt_root / "python" / "jittor").is_dir():
            jt_root = jt_root / "python" / "jittor"
    else:
        spec = importlib.util.find_spec("jittor")
        if spec is None or not spec.origin:
            print("ERROR: jittor is not installed in the current Python environment.", file=sys.stderr)
            return 1
        jt_root = Path(spec.origin).resolve().parent

    acl_dir = jt_root / "extern" / "acl"
    if not acl_dir.is_dir():
        print(f"ERROR: {acl_dir} not found (no ACL backend in this Jittor build).", file=sys.stderr)
        return 1

    targets = [
        (
            acl_dir / "acl_compiler.py",
            [
                (
                    "slices.count(None) -> identity",
                    "not_none_cnt = len(slices) - slices.count(None)",
                    "not_none_cnt = len(slices) - sum(1 for s in slices if s is None)",
                ),
                ("s == Ellipsis -> s is Ellipsis", "elif s == Ellipsis:", "elif s is Ellipsis:"),
                (
                    "getitem_acl fallback recursion",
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
        ),
        (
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
        ),
        (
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
        ),
    ]

    all_errors: list[str] = []
    any_changed = False
    for path, rules in targets:
        changed, errs = _patch_file(path, rules, dry_run=args.check)
        any_changed = any_changed or changed
        all_errors.extend(errs)

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if not any_changed:
        print(f"[ok] Already ACL-patched: {acl_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
