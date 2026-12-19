"""Unit tests for v1.4 manuscript_polish and seg_qc_advisor dual guardrails & graceful fallback."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.agent.guardrails import verify_numeric_multiset_preserved
from src.agent.manuscript_polish import polish_manuscript_draft
from src.agent.seg_qc_advisor import advise_seg_qc, build_seg_qc_feature_guidance


_SAMPLE_DRAFT = """# Materials and Methods
本研究共纳入 20 例脱敏患者，经 Benjamini-Hochberg FDR 校正后共有 2 项特征达到显著性（p_fdr < 0.05）。

# Results
患者级 GroupKFold-5 交叉验证 AUC 为 0.7850，核心特征 p_raw=0.0041，p_fdr=0.0410。
"""

_SAMPLE_FACTS = {
    "n_patients": 20,
    "n_fdr_significant": 2,
    "patient_cv_auc": 0.785,
    "p_raw": 0.0041,
    "p_fdr": 0.041,
}

_SAMPLE_SEG_QC = {
    "pseudo_id": "SUBJ_001",
    "roi_id": "ROI_01",
    "roi_mask_hash": "abcdef1234567890",
    "volume_mm3": 420.5,
    "connectivity": {
        "cc6_count": 3,
        "cc6_largest_voxels": 310,
        "cc6_largest_ratio_pct": 88.57,
        "cc26_count": 2,
        "cc26_largest_voxels": 320,
        "cc26_largest_ratio_pct": 91.43,
    },
    "boundary_checks": [
        {
            "face_key": "z_min",
            "face_label": "下缘 (Z 轴下界)",
            "boundary_coord": "Z = 0",
            "touching_voxels": 14,
            "is_truncated": True,
        }
    ],
    "has_truncation": True,
    "truncated_face_count": 1,
    "has_fragmentation": True,
    "overall_status": "WARN",
}


def _mock_client(content: str, *, ok: bool = True) -> MagicMock:
    client = MagicMock()
    client.is_live_available.return_value = True
    client.model_name = "Qwen/Qwen3-14B"
    client.chat.return_value = {
        "ok": ok,
        "content": content,
        "model_name": "Qwen/Qwen3-14B",
        "latency_ms": 1200,
        "error": None if ok else "timeout",
        "thinking_enabled": True,
        "thinking_stripped": False,
        "thinking_chars": 0,
    }
    return client


def test_numeric_multiset_preserved_detects_drop_and_alter() -> None:
    assert verify_numeric_multiset_preserved(_SAMPLE_DRAFT, _SAMPLE_DRAFT).ok is True
    # Altered number
    bad_alter = _SAMPLE_DRAFT.replace("0.7850", "0.8850")
    res_alter = verify_numeric_multiset_preserved(_SAMPLE_DRAFT, bad_alter)
    assert res_alter.ok is False
    # Dropped number
    bad_drop = _SAMPLE_DRAFT.replace("p_raw=0.0041，", "")
    res_drop = verify_numeric_multiset_preserved(_SAMPLE_DRAFT, bad_drop)
    assert res_drop.ok is False
    assert "0.0041" in res_drop.data["missing_numbers"]


def test_manuscript_polish_accepts_clean_and_falls_back_on_violation() -> None:
    clean_polished = (
        "# Materials and Methods\n"
        "本回顾性定量研究最终纳入 20 例脱敏患者，采用 Benjamini-Hochberg FDR 多重比较校正后共 2 项特征达显著阈值（p_fdr < 0.05）。\n\n"
        "# Results\n"
        "在患者级防泄露 GroupKFold-5 交叉验证中，模型 AUC 为 0.7850；前列特征表现为 p_raw=0.0041、p_fdr=0.0410。"
    )
    ok_res = polish_manuscript_draft(
        original_markdown=_SAMPLE_DRAFT,
        deterministic_facts=_SAMPLE_FACTS,
        llm_client=_mock_client(clean_polished),
    )
    assert ok_res.ok is True
    assert ok_res.data["polish_applied"] is True
    assert ok_res.data["guardrail_passed"] is True

    # Fake number -> seamless fallback
    halluc_res = polish_manuscript_draft(
        original_markdown=_SAMPLE_DRAFT,
        deterministic_facts=_SAMPLE_FACTS,
        llm_client=_mock_client(clean_polished.replace("0.7850", "0.9500")),
    )
    assert halluc_res.data["polish_applied"] is False
    assert halluc_res.data["polished_markdown"] == _SAMPLE_DRAFT.strip()
    assert halluc_res.data["fallback_reason"] == "numeric_multiset_mismatch"

    # Dropped p_raw -> seamless fallback
    drop_res = polish_manuscript_draft(
        original_markdown=_SAMPLE_DRAFT,
        deterministic_facts=_SAMPLE_FACTS,
        llm_client=_mock_client(clean_polished.replace("p_raw=0.0041、", "")),
    )
    assert drop_res.data["polish_applied"] is False
    assert drop_res.data["fallback_reason"] == "numeric_multiset_mismatch"

    # Non-diagnostic violation -> seamless fallback
    diag_res = polish_manuscript_draft(
        original_markdown=_SAMPLE_DRAFT,
        deterministic_facts=_SAMPLE_FACTS,
        llm_client=_mock_client(clean_polished + "\n高度怀疑恶性，建议尽快手术切除。"),
    )
    assert diag_res.data["polish_applied"] is False
    assert diag_res.data["fallback_reason"] == "non_diagnostic_violation"


def test_seg_qc_advisor_guidance_and_guardrails() -> None:
    guidance = build_seg_qc_feature_guidance(_SAMPLE_SEG_QC)
    assert guidance["has_truncation"] is True
    assert guidance["has_fragmentation"] is True
    assert any("shape" in f for f in guidance["caution_features"])
    assert any("firstorder" in f for f in guidance["keep_features"])

    # Clean LLM response citing exact seg_qc numbers
    clean_reply = (
        "该掩膜下缘触边 14 体素，且存在 6 连通 3 个分量、26 连通 2 个分量（最大占比 91.43%）。"
        "建议慎用 shape 与边界敏感纹理特征，仅将 ROI 内部 firstorder HU 分布作为描述参考。"
    )
    ok_res = advise_seg_qc(seg_qc=_SAMPLE_SEG_QC, llm_client=_mock_client(clean_reply))
    assert ok_res.ok is True
    assert ok_res.data["guardrail_passed"] is True
    assert ok_res.data["fallback_used"] is False

    # Fabricated touching_voxels (99 instead of 14) -> fallback
    bad_num = advise_seg_qc(
        seg_qc=_SAMPLE_SEG_QC,
        llm_client=_mock_client("该掩膜下缘截断 99 体素，建议剔除 shape 特征。"),
    )
    assert bad_num.data["fallback_used"] is True
    assert bad_num.data["fallback_reason"] == "numeric_hallucination_blocked"
    assert "14 体素" in bad_num.data["reply"]

    # Non-diagnostic violation -> fallback
    bad_diag = advise_seg_qc(
        seg_qc=_SAMPLE_SEG_QC,
        llm_client=_mock_client("根据体积 420.5 诊断为肺癌，建议手术。"),
    )
    assert bad_diag.data["fallback_used"] is True
    assert bad_diag.data["fallback_reason"] == "non_diagnostic_violation"

    # Offline fallback works without LLM
    off_res = advise_seg_qc(seg_qc=_SAMPLE_SEG_QC)
    assert off_res.ok is True
    assert off_res.data["llm_model_name"] == "deterministic-fallback"
