"""Compile optional Ascend C custom kernels (libnedo_ascendc.so) using CANN bisheng."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
ASCEND_DIR = REPO_ROOT / "nedo" / "backends" / "ascend"
SRC_CPP = ASCEND_DIR / "ascendc_kernels.cpp"
OUT_SO = ASCEND_DIR / "libnedo_ascendc.so"


def _find_cann_home() -> Path | None:
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        val = os.environ.get(var)
        if val and Path(val).is_dir():
            return Path(val)
    default = Path("/usr/local/Ascend/ascend-toolkit/latest")
    return default if default.is_dir() else None


def _detect_soc() -> str:
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.STDOUT, timeout=4)
        for line in out.splitlines():
            for tag in ("910B1", "910B2", "910B3", "910B4", "310P3"):
                if tag in line:
                    return f"Ascend{tag}"
    except Exception:
        pass
    return "Ascend910B2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Probe CANN bisheng toolchain without compiling")
    parser.add_argument("--soc", type=str, default=None, help="Override SoC version (e.g. Ascend910B2, Ascend910B4)")
    args = parser.parse_args()

    cann = _find_cann_home()
    bisheng = None
    if cann is not None:
        cand = cann / "bin" / "bisheng"
        if cand.is_file():
            bisheng = str(cand)
        else:
            cand2 = cann / "compiler" / "ccec_compiler" / "bin" / "bisheng"
            if cand2.is_file():
                bisheng = str(cand2)
    if bisheng is None:
        bisheng = shutil.which("bisheng")

    soc = args.soc or _detect_soc()
    print(f"CANN home : {cann}")
    print(f"bisheng   : {bisheng}")
    print(f"Target SoC: {soc}")
    print(f"Source    : {SRC_CPP}")
    print(f"Output    : {OUT_SO}")

    if args.check:
        if cann is None or bisheng is None:
            print("Status: CANN bisheng compiler not present on this host (pure-NPU 2D & aclnn paths remain active).")
        else:
            print("Status: Ready to compile libnedo_ascendc.so.")
        return

    if cann is None or bisheng is None:
        print("ERROR: CANN bisheng compiler not found; source set_env.sh first.", file=sys.stderr)
        raise SystemExit(1)

    inc_tik = cann / "tikcpp" / "tikcfw"
    inc_impl = inc_tik / "impl"
    inc_iface = inc_tik / "interface"
    inc_acl = cann / "include"
    lib_dir = cann / "lib64"

    cmd = [
        bisheng,
        "--cce-aicore-arch=dav-c220-vec",
        "-fPIC", "-shared", "-O2", "-std=c++17",
        f"-I{inc_tik}", f"-I{inc_impl}", f"-I{inc_iface}", f"-I{inc_acl}",
        f"-L{lib_dir}", "-lascendcl", "-lruntime",
        "-x", "asc", str(SRC_CPP),
        "-o", str(OUT_SO),
    ]
    print("Compiling:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    print(f"Built {OUT_SO} ({OUT_SO.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
