"""Train nedo with gradients of the physical objective (100% Pure Jittor, CPU & GPU)."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

from nedo.train import load_train_config, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/train"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Override total training steps")
    parser.add_argument("--device", type=str, default=None,
                        choices=("auto", "cuda", "gpu", "musa", "mthreads", "acl", "npu", "ascend", "rocm", "hip", "mps", "cpu"),
                        help="Execution backend (default: auto, supports CUDA / MUSA / Ascend ACL / ROCm / MPS / CPU)")
    args = parser.parse_args()
    train(load_train_config(args.config), args.output, resume=args.resume, steps=args.steps, device=args.device)
    from nedo.ops import _on_musa
    if args.device in ("musa", "mthreads") or _on_musa():
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
