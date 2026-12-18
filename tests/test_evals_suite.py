"""Regression test ensuring the 5-dimensional offline eval suite maintains 100% deterministic baseline."""

from __future__ import annotations

from evals.run_evals import run_eval_suite


def test_five_dimensional_offline_eval_baseline() -> None:
    report = run_eval_suite(offline_mode=True)
    for dim_name, metrics in report["dimensions"].items():
        assert metrics["rate"] == 1.0, f"{dim_name} regressed: {metrics}"
