"""Unit tests for v1.5 pluggable SkillRegistry and LOCAL_ONLY hard lock."""

from __future__ import annotations

from src.core.contracts import ErrorCode
from src.core.security import PrivacyMode
from src.core.skill_registry import SkillRegistry


def test_skill_registry_lists_core_skills_and_locks_internet_skill_in_local_only() -> None:
    reg = SkillRegistry(privacy_mode=PrivacyMode.LOCAL_ONLY)
    skills = reg.list_skills()
    ids = {s["skill_id"] for s in skills}
    assert {"manuscript_polish", "seg_qc_advisor", "medical_translation_safe", "research_ppt_export", "pubmed_review_beta"}.issubset(ids)

    pub = reg.get_skill("pubmed_review_beta")
    assert pub is not None
    assert pub["available"] is False
    assert pub["blocked_by_privacy"] is True
    assert pub["blocked_reason"] == ErrorCode.ERR_PRIVACY_MODE_BLOCKED.value

    block_res = reg.set_enabled("pubmed_review_beta", True)
    assert block_res.ok is False
    assert block_res.error_code == ErrorCode.ERR_PRIVACY_MODE_BLOCKED


def test_skill_registry_toggle_and_category_filter() -> None:
    reg = SkillRegistry(privacy_mode=PrivacyMode.HYBRID_DEV)
    polish_list = reg.list_skills(category="汇报交付")
    assert [s["skill_id"] for s in polish_list] == ["research_ppt_export"]

    off_res = reg.set_enabled("medical_translation_safe", False)
    assert off_res.ok is True
    assert off_res.data["enabled"] is False

    on_res = reg.set_enabled("medical_translation_safe", True)
    assert on_res.ok is True
    assert on_res.data["enabled"] is True
