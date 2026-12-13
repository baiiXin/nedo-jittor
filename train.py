"""Train nedo with gradients of the physical objective."""
import argparse
import os
from pathlib import Path
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "4")

from nedo.backend import SUPPORTED_BACKENDS, SUPPORTED_DEVICES, finalize_process
from nedo.train import load_train_config, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/train"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Override total training steps")
    parser.add_argument("--device", type=str, default=None, choices=SUPPORTED_DEVICES)
    parser.add_argument("--backend", type=str, default=None, choices=SUPPORTED_BACKENDS)
    args = parser.parse_args()
    try:
        train(
            load_train_config(args.config), args.output,
            resume=args.resume, steps=args.steps, device=args.device, backend=args.backend,
        )
    except Exception:
        traceback.print_exc()
        finalize_process(1)
    finalize_process(0)


if __name__ == "__main__":
    main()
