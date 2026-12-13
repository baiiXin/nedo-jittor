"""Unified evaluation CLI for quick CI checks and full 14-case regression maintenance."""
import argparse
import json
from pathlib import Path
import subprocess

from nedo.backend import SUPPORTED_BACKENDS, SUPPORTED_DEVICES, finalize_process
from .evaluate import run_14case_evaluation
from .quick import run_quick_suite


def _git_sha(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def format_markdown_summary(report: dict) -> str:
    lines = [
        f"# NeDO-Jittor Evaluation Summary (`{report.get('suite')}`)",
        "",
        f"- **Overall**: **{'PASS' if report.get('ok') else 'FAIL'}** ({report.get('passed')}/{report.get('total')})",
        f"- **Commit**: `{report.get('git_sha', 'unknown')}`",
    ]
    if "runtime" in report:
        rt = report["runtime"]
        lines.append(
            f"- **Runtime**: device=`{rt.get('device')}` ({rt.get('device_name')}), "
            f"backend=`{rt.get('backend')}`, jittor=`{rt.get('jittor_version')}`, "
            f"elapsed=`{report.get('seconds')}s`"
        )
        lines.append("")
        lines.append("| Sub-test | Status | Time (s) | Key Metrics |")
        lines.append("| :--- | :---: | ---: | :--- |")
        for name, item in report["cases"].items():
            tag = "PASS" if item.get("ok") else "FAIL"
            detail = json.dumps(item.get("metrics") or {"error": item.get("error")}, ensure_ascii=False)
            lines.append(f"| `{name}` | {tag} | {item.get('seconds', 0.0):.2f} | `{detail}` |")
    else:
        lines.append(
            f"- **Device / Backend**: `{report.get('device')}` / `{report.get('backend')}` "
            f"(GPUs: `{report.get('gpus')}`)"
        )
        lines.append(
            f"- **Total Simulation Time (14 cases excl. `kick`)**: **`{report.get('total_sim_seconds')}s`** "
            f"(Official NeDO RTX 4090: `{report.get('official_total_sim_seconds')}s`, "
            f"ratio: `{report.get('total_time_ratio_vs_official')}x`, wall: `{report.get('wall_clock_seconds')}s`)"
        )
        lines.append("")
        lines.append(
            "| Case | Steps | Sim (s) | Official (s) | Ratio | `edge_p99` | Official `p99` | `|Δp99|` | `bad_edge` | Visual | Status |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
        for name, c in report["cases"].items():
            if "steps" not in c:
                lines.append(f"| `{name}` | - | - | - | - | - | - | - | - | - | FAIL (`{c.get('error')}`) |")
                continue
            vis = "SKIP" if c.get("visual", {}).get("skipped") else ("OK" if c.get("visual", {}).get("ok") else "FAIL")
            ratio = f"{c['time_ratio_vs_official']:.2f}x" if c.get("time_ratio_vs_official") is not None else "-"
            dp99 = f"{c['edge_p99_abs_diff']:.4f}" if c.get("edge_p99_abs_diff") is not None else "-"
            tag = "PASS" if c.get("ok") else "FAIL"
            lines.append(
                f"| `{name}` | {c['steps']} | {c['sim_seconds']:.2f} | {c['official_sim_seconds']:.2f} | "
                f"{ratio} | {c['edge_p99']:.4f} | {c['official_edge_p99']:.4f} | {dp99} | "
                f"{c['bad_edge_fraction']:.4f} | {vis} | {tag} |"
            )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Fast zero-dataset correctness & training suite")
    mode.add_argument("--full", action="store_true", help="All 14 official examples (excl. kick) evaluation")
    parser.add_argument("--device", type=str, default="auto", choices=SUPPORTED_DEVICES)
    parser.add_argument("--backend", type=str, default="auto", choices=SUPPORTED_BACKENDS)
    parser.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU IDs for parallel --full runs")
    parser.add_argument("--cases", type=str, default=None, help="Optional comma-separated subset of cases for --full")
    parser.add_argument("--steps", type=int, default=None, help="Optional step cap per case for smoke tests")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--repo", type=Path, default=None)
    parser.add_argument("--official-results", type=Path, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/bench"))
    args = parser.parse_args()

    repo = (args.repo or Path(__file__).resolve().parent.parent).resolve()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.full:
            gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()] if args.gpus else None
            case_list = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
            report = run_14case_evaluation(
                output_dir=out_dir,
                repo_dir=repo,
                weights_path=args.weights,
                device=args.device,
                backend=args.backend,
                gpus=gpu_list,
                cases_filter=case_list,
                max_steps=args.steps,
                reuse_existing=args.reuse_existing,
                render_videos=not args.no_render,
                official_results_dir=args.official_results,
            )
        else:
            report = run_quick_suite(device=args.device, backend=args.backend, weights_path=args.weights)
    except Exception as e:
        import traceback
        report = {"suite": "full" if args.full else "quick", "ok": False, "passed": 0, "total": 1, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}

    report["git_sha"] = _git_sha(repo)
    json_path = out_dir / "report.json"
    md_path = out_dir / "summary.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    summary_md = format_markdown_summary(report) if "cases" in report else f"# Evaluation Failed\n\n`{report.get('error')}`\n"
    md_path.write_text(summary_md)
    print(summary_md, flush=True)
    print(f"Saved: {json_path} and {md_path}", flush=True)
    finalize_process(0 if report.get("ok") else 1)


if __name__ == "__main__":
    main()
