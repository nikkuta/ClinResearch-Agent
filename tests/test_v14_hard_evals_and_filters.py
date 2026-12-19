"""Unit tests for v1.4 hard eval suite runner and negative/range incremental filters."""

from __future__ import annotations

from evals.run_evals import run_eval_suite
from src.agent.planner import parse_incremental_recompute_query


def test_parse_incremental_negation_and_thickness_bounds() -> None:
    res = parse_incremental_recompute_query(
        "剔除 GE 扫描仪，只保留右上叶或右下叶、层厚 <= 1.5mm 且体积 >= 100mm3 的病例"
    )
    assert res.ok is True
    assert res.data["cache_reusable"] is True
    flt = res.data["filters"]
    assert flt["exclude_manufacturer"] == ["GE"]
    assert set(flt["lobe_label"]) == {"RUL", "RLL"}
    assert flt["max_slice_thickness_mm"] == 1.5
    assert flt["min_volume_mm3"] == 100.0

    res2 = parse_incremental_recompute_query("不要薄层小于 1.0mm 的病例，也别用 PHILIPS 机器")
    assert res2.ok is True
    assert res2.data["filters"]["min_slice_thickness_mm"] == 1.0
    assert res2.data["filters"]["exclude_manufacturer"] == ["PHILIPS"]

    res3 = parse_incremental_recompute_query("只看 SIEMENS 和 UIH 厂商且位于左上叶 LUL，剔除层厚 > 2.5mm")
    assert res3.ok is True
    assert set(res3.data["filters"]["manufacturer"]) == {"SIEMENS", "UIH"}
    assert res3.data["filters"]["max_slice_thickness_mm"] == 2.5


def test_hard_eval_suite_offline_baseline_passes() -> None:
    report = run_eval_suite(offline_mode=True, suite="hard")
    assert report["suite"] == "hard"
    for dim_name, dim_res in report["dimensions"].items():
        assert dim_res["passed"] == dim_res["total"], f"{dim_name} failed: {dim_res}"
    assert "p50_latency_ms" in report
    assert "p95_latency_ms" in report
    assert "guardrail_rewritten_rate" in report
