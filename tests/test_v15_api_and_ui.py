"""API E2E tests for v1.5 SkillRegistry, safe translation, polish, seg-QC advisor, and PPTX export."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.contracts import ErrorCode
from src.core.security import PrivacyMode


def test_v15_skills_endpoints_and_local_only_lock(tmp_path: Path) -> None:
    app = create_app(work_dir=tmp_path, offline_llm=True, privacy_mode=PrivacyMode.LOCAL_ONLY)
    client = TestClient(app)

    # List skills
    r_list = client.get("/api/skills")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["ok"] is True
    by_id = {s["skill_id"]: s for s in body["data"]["skills"]}
    assert "manuscript_polish" in by_id
    assert "medical_translation_safe" in by_id
    assert by_id["pubmed_review_beta"]["blocked_by_privacy"] is True

    # Attempt to enable internet skill under LOCAL_ONLY -> blocked
    r_block = client.patch("/api/skills/pubmed_review_beta", json={"enabled": True})
    assert r_block.status_code == 200
    assert r_block.json()["ok"] is False
    assert r_block.json()["error_code"] == ErrorCode.ERR_PRIVACY_MODE_BLOCKED.value

    # Toggle local skill off & back on
    r_off = client.patch("/api/skills/medical_translation_safe", json={"enabled": False})
    assert r_off.status_code == 200 and r_off.json()["data"]["enabled"] is False
    r_on = client.patch("/api/skills/medical_translation_safe", json={"enabled": True})
    assert r_on.status_code == 200 and r_on.json()["data"]["enabled"] is True

    # Offline polish & translation gracefully fallback
    r_pol = client.post(
        "/api/skills/manuscript-polish",
        json={"original_markdown": "共纳入 20 例患者，AUC=0.7850。", "style": "zh_academic"},
    )
    assert r_pol.status_code == 200
    assert r_pol.json()["data"]["polish_applied"] is False

    r_tr = client.post(
        "/api/skills/translate",
        json={"text": "共纳入 20 例患者，p_fdr=0.0410。", "direction": "zh_to_en"},
    )
    assert r_tr.status_code == 200
    assert r_tr.json()["data"]["translation_applied"] is False

    # Seg-QC advisor works offline
    r_qc = client.post(
        "/api/skills/seg-qc-advisor",
        json={
            "seg_qc": {
                "pseudo_id": "SUBJ_001",
                "roi_id": "ROI_01",
                "overall_status": "WARN",
                "has_truncation": True,
                "has_fragmentation": False,
                "connectivity": {"cc6_count": 1, "cc26_count": 1, "cc26_largest_ratio_pct": 100.0},
                "boundary_checks": [{"face_label": "下缘", "touching_voxels": 8, "is_truncated": True}],
            },
            "question": "哪些特征可以保留？",
        },
    )
    assert r_qc.status_code == 200
    assert r_qc.json()["ok"] is True
    assert r_qc.json()["data"]["feature_guidance"]["has_truncation"] is True

    # PPTX export endpoint generates valid editable file
    r_ppt = client.post(
        "/api/skills/ppt-export",
        json={
            "cohort_id": "COH_DEMO",
            "title": "肺结节组会定量汇报",
            "stats_result": {"n_patients": 20, "n_features_tested": 8, "n_fdr_significant": 2, "patient_cv_auc": 0.785},
        },
    )
    assert r_ppt.status_code == 200
    assert r_ppt.json()["ok"] is True
    assert r_ppt.json()["data"]["slide_count"] >= 4

    # Workbench UI includes skills drawer controls
    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "科研技能" in r_html.text
    assert "skillsModal" in r_html.text
