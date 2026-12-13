from bench.quick import run_quick_suite


def test_cpu_quick_suite():
    report = run_quick_suite(device="cpu", backend="optimized")
    assert report["ok"] is True, report
    assert report["passed"] == report["total"] == 4
