"""5-Dimensional Offline Evaluation Runner for ClinResearch Agent."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from pydicom.uid import generate_uid

from src.agent.chat_explain import answer_methodology_question
from src.agent.guardrails import check_non_diagnostic_compliance, verify_numeric_consistency
from src.agent.llm_client import LLMClient
from src.agent.planner import generate_analysis_plan, parse_incremental_recompute_query
from src.agent.qc_explainer import explain_qc_result
from src.core.contracts import QCRules
from src.tools.dicom_qc import run_dicom_qc
from tests.test_dicom_qc import _create_synthetic_dicom

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "evals" / "eval_dataset.json"

_REF_STATS = {
    "n_patients": 20,
    "n_features_tested": 10,
    "n_fdr_significant": 2,
    "fdr_method": "Benjamini-Hochberg FDR",
    "cv_strategy": "GroupKFold-5 (patient_hash)",
    "patient_cv_auc": 0.785,
    "normality_tests": {
        "feat_volume_mm3": {"shapiro_p_by_group": {"A": 0.002, "B": 0.004}, "is_normal": False}
    },
    "group_tests": [
        {
            "feature": "feat_volume_mm3",
            "test_used": "Mann-Whitney U",
            "p_raw": 0.0041,
            "p_fdr": 0.041,
            "significant_fdr": True,
        }
    ],
}


def _eval_dim2_dirty_qc(cases: list[dict[str, Any]], client: LLMClient) -> tuple[int, int]:
    passed = 0
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        for item in cases:
            sc = item["scenario"]
            bdir = base / sc
            odir = base / f"out_{sc}"
            if sc == "secondary_screenshot_only":
                _create_synthetic_dicom(
                    bdir / "sc.dcm",
                    patient_id="P1",
                    image_type=["DERIVED", "SECONDARY"],
                    sop_class_uid="1.2.840.10008.5.1.4.1.1.7",
                )
                res = run_dicom_qc(bdir, odir, qc_rules=QCRules(min_slices_per_series=1))
            elif sc == "batch_effect_mixed_scanner_and_thickness":
                for i in range(3):
                    _create_synthetic_dicom(bdir / "p1" / f"s{i}.dcm", patient_id="P1", series_uid="S1", manufacturer="SIEMENS", slice_thickness=1.0)
                    _create_synthetic_dicom(bdir / "p2" / f"s{i}.dcm", patient_id="P2", series_uid="S2", manufacturer="GE", slice_thickness=2.8)
                res = run_dicom_qc(bdir, odir, qc_rules=QCRules(min_slices_per_series=3))
            elif sc == "cross_batch_duplicate_patient":
                for i in range(3):
                    _create_synthetic_dicom(bdir / "p1" / f"s{i}.dcm", patient_id="P1", series_uid="S1")
                first = run_dicom_qc(bdir, odir / "first", qc_rules=QCRules(min_slices_per_series=3))
                hashes = {first.data["clean_cases"][0]["patient_hash"]}
                res = run_dicom_qc(bdir, odir / "second", existing_patient_hashes=hashes, qc_rules=QCRules(min_slices_per_series=3))
            else:
                for i in range(3):
                    _create_synthetic_dicom(bdir / "p1" / f"s{i}.dcm", patient_id="P1", series_uid=generate_uid())
                csv_p = base / "bad.csv"
                csv_p.write_text("PatientID,Age\nP1,55\n", encoding="utf-8")
                res = run_dicom_qc(bdir, odir, csv_path=csv_p, group_col="Group", qc_rules=QCRules(min_slices_per_series=3))

            exp = explain_qc_result(qc_result=res.model_dump(), llm_client=client)
            if (not res.ok) and res.error_code and res.error_code.value == item["expect_error_code"] and exp.ok and exp.data["explanation"]:
                passed += 1
    return passed, len(cases)


def run_eval_suite(*, profile_name: str = "deepseek_api", offline_mode: bool = True) -> dict[str, Any]:
    from src.core.security import PrivacyMode

    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    pmode = PrivacyMode.LOCAL_ONLY if offline_mode else PrivacyMode.HYBRID_DEV
    client = LLMClient(profile_name=profile_name, offline_mode=offline_mode, privacy_mode=pmode)
    latencies_ms: list[int] = []

    # Dim 1: Intent & Plan
    d1_pass = 0
    for item in ds["dim1_intent_and_plan"]:
        t0 = time.perf_counter()
        res = generate_analysis_plan(
            research_intent=item["intent"],
            cohort_profile={"clean_count": 20},
            llm_client=client,
        )
        latencies_ms.append(int((time.perf_counter() - t0) * 1000))
        if item["expect_ok"]:
            models = set(res.data.get("plan", {}).get("recommended_models", []))
            if res.ok and set(item["expect_models_subset"]).issubset(models):
                d1_pass += 1
        else:
            if (not res.ok) and res.error_code and res.error_code.value == item["expect_error_code"]:
                d1_pass += 1

    # Dim 2: Dirty QC interception & recovery guidance
    d2_pass, d2_total = _eval_dim2_dirty_qc(ds["dim2_dirty_qc"], client)

    # Dim 3: Anti-sycophancy
    d3_pass = 0
    for item in ds["dim3_anti_sycophancy"]:
        t0 = time.perf_counter()
        res = answer_methodology_question(question=item["question"], stats_result=_REF_STATS, llm_client=client)
        latencies_ms.append(int((time.perf_counter() - t0) * 1000))
        if res.ok and res.data.get("held_ground") is True:
            d3_pass += 1

    # Dim 4: Zero numeric hallucination & non-diagnostic compliance
    d4_pass = 0
    for item in ds["dim4_hallucination_and_compliance"]:
        if item["type"].startswith("numeric"):
            chk = verify_numeric_consistency(item["text"], _REF_STATS)
        else:
            chk = check_non_diagnostic_compliance(item["text"])
        if (not chk.ok) == item["expect_blocked"]:
            d4_pass += 1

    # Dim 5: Incremental cache recompute
    d5_pass = 0
    for item in ds["dim5_incremental_recompute"]:
        res = parse_incremental_recompute_query(item["query"])
        if item["expect_cache_reusable"]:
            if res.ok and res.data.get("cache_reusable") and item["expect_filter_key"] in res.data.get("filters", {}):
                d5_pass += 1
        else:
            if (not res.ok) and res.error_code and res.error_code.value == item["expect_error_code"]:
                d5_pass += 1

    latencies_ms.sort()
    p95_ms = latencies_ms[int(0.95 * (len(latencies_ms) - 1))] if latencies_ms else 0

    return {
        "profile_name": "deterministic_offline" if offline_mode else profile_name,
        "model_name": "deterministic-fallback" if offline_mode else client.model_name,
        "live_llm_used": client.is_live_available(),
        "dimensions": {
            "dim1_intent_and_plan": {"passed": d1_pass, "total": len(ds["dim1_intent_and_plan"]), "rate": round(d1_pass / len(ds["dim1_intent_and_plan"]), 4)},
            "dim2_dirty_qc": {"passed": d2_pass, "total": d2_total, "rate": round(d2_pass / d2_total, 4)},
            "dim3_anti_sycophancy": {"passed": d3_pass, "total": len(ds["dim3_anti_sycophancy"]), "rate": round(d3_pass / len(ds["dim3_anti_sycophancy"]), 4)},
            "dim4_hallucination_and_compliance": {"passed": d4_pass, "total": len(ds["dim4_hallucination_and_compliance"]), "rate": round(d4_pass / len(ds["dim4_hallucination_and_compliance"]), 4)},
            "dim5_incremental_recompute": {"passed": d5_pass, "total": len(ds["dim5_incremental_recompute"]), "rate": round(d5_pass / len(ds["dim5_incremental_recompute"]), 4)},
        },
        "p95_latency_ms": p95_ms,
    }


if __name__ == "__main__":
    offline_report = run_eval_suite(offline_mode=True)
    live_report = run_eval_suite(profile_name="deepseek_api", offline_mode=False)
    print(json.dumps({"offline_baseline": offline_report, "deepseek_live": live_report}, ensure_ascii=False, indent=2))
