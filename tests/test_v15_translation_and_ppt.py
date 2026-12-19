"""Unit tests for v1.5 safe medical translation and deterministic PPTX export skills."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from pptx import Presentation

from src.core.contracts import ErrorCode
from src.skills.ppt_export import export_research_ppt
from src.skills.translation import translate_with_numeric_guard


def _mock_client(content: str) -> MagicMock:
    c = MagicMock()
    c.is_live_available.return_value = True
    c.model_name = "Qwen/Qwen2.5-14B-Instruct"
    c.chat.return_value = {
        "ok": True,
        "content": content,
        "model_name": "Qwen/Qwen2.5-14B-Instruct",
        "latency_ms": 600,
        "error": None,
    }
    return c


def test_translation_numeric_multiset_and_non_diagnostic_guardrails() -> None:
    src = "本研究共纳入 20 例脱敏患者，患者级 AUC 为 0.7850，校正后 p_fdr=0.0410。"
    good_en = "This study enrolled 20 de-identified patients, with a patient-level AUC of 0.7850 and adjusted p_fdr=0.0410."
    ok_res = translate_with_numeric_guard(text=src, direction="zh_to_en", llm_client=_mock_client(good_en))
    assert ok_res.ok is True
    assert ok_res.data["translation_applied"] is True
    assert ok_res.data["guardrail_passed"] is True

    # Altered AUC -> fallback to original
    bad_num = good_en.replace("0.7850", "0.8500")
    fb_num = translate_with_numeric_guard(text=src, direction="zh_to_en", llm_client=_mock_client(bad_num))
    assert fb_num.data["translation_applied"] is False
    assert fb_num.data["translated_text"] == src
    assert fb_num.data["fallback_reason"] == "numeric_multiset_mismatch"

    # Dropped p_fdr -> fallback to original
    bad_drop = "This study enrolled 20 de-identified patients, with a patient-level AUC of 0.7850."
    fb_drop = translate_with_numeric_guard(text=src, direction="zh_to_en", llm_client=_mock_client(bad_drop))
    assert fb_drop.data["translation_applied"] is False
    assert fb_drop.data["fallback_reason"] == "numeric_multiset_mismatch"

    # Diagnostic term -> fallback to original
    bad_diag = good_en + " 高度怀疑恶性，建议尽快手术。"
    fb_diag = translate_with_numeric_guard(text=src, direction="zh_to_en", llm_client=_mock_client(bad_diag))
    assert fb_diag.data["translation_applied"] is False
    assert fb_diag.data["fallback_reason"] == "non_diagnostic_violation"


def test_export_research_ppt_generates_valid_editable_deck(tmp_path: Path) -> None:
    out_pptx = tmp_path / "research_report.pptx"
    res = export_research_ppt(
        output_path=out_pptx,
        title="肺结节队列定量特征汇报",
        cohort_summary={"cohort_id": "COH_001", "n_patients": 20, "research_question": "比较两组结节体积差异"},
        stats_result={
            "n_patients": 20,
            "n_features_tested": 10,
            "n_fdr_significant": 2,
            "patient_cv_auc": 0.785,
            "group_patient_counts": {"A": 10, "B": 10},
            "group_tests": [
                {"feature": "volume_mm3", "test_used": "Mann-Whitney U", "p_raw": 0.0041, "p_fdr": 0.041}
            ],
        },
        seg_qc_summary={
            "pseudo_id": "SUBJ_001",
            "roi_id": "ROI_01",
            "overall_status": "WARN",
            "connectivity": {"cc6_count": 2, "cc26_count": 2, "cc26_largest_ratio_pct": 92.5},
            "has_truncation": True,
            "truncated_face_count": 1,
        },
    )
    assert res.ok is True
    assert out_pptx.is_file()
    prs = Presentation(str(out_pptx))
    assert len(prs.slides) >= 4

    # Non-diagnostic violation blocked
    bad = export_research_ppt(
        output_path=tmp_path / "bad.pptx",
        title="肺癌确诊与手术建议汇报",
    )
    assert bad.ok is False
    assert bad.error_code == ErrorCode.ERR_NON_DIAGNOSTIC_VIOLATION
