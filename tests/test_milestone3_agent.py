"""Unit tests for Milestone 3: guardrails, planner, qc_explainer, and anti-sycophancy chat_explain."""

from __future__ import annotations

from typing import Any

from src.agent.chat_explain import answer_methodology_question
from src.agent.guardrails import (
    build_safe_stats_summary,
    check_non_diagnostic_compliance,
    sanitize_context_for_llm,
    verify_numeric_consistency,
)
from src.agent.llm_client import LLMClient
from src.agent.planner import generate_analysis_plan, parse_incremental_recompute_query
from src.agent.qc_explainer import explain_qc_result
from src.core.contracts import FORCED_OVERRIDE_TAG, ErrorCode


class _StubLLMClient(LLMClient):
    """Test double that returns controlled LLM responses to verify guardrail interception."""

    def __init__(self, reply_text: str) -> None:
        super().__init__(offline_mode=True)
        self._reply_text = reply_text
        self.model_name = "stub-llm"

    def is_live_available(self) -> bool:
        return True

    def chat(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.0, json_mode: bool = False) -> dict[str, Any]:
        return {
            "ok": True,
            "content": self._reply_text,
            "model_name": self.model_name,
            "latency_ms": 12,
            "error": None,
        }


def test_guardrails_non_diagnostic_numeric_hallucination_and_pii() -> None:
    # Non-diagnostic compliance
    assert check_non_diagnostic_compliance("比较 A 组与 B 组肺结节体积与纹理差异").ok is True
    bad_diag = check_non_diagnostic_compliance("该结节高度怀疑恶性，建议尽快手术切除")
    assert bad_diag.ok is False
    assert bad_diag.error_code == ErrorCode.ERR_NON_DIAGNOSTIC_VIOLATION

    # Zero numeric hallucination
    facts = {"n_patients": 20, "patient_cv_auc": 0.812, "group_tests": [{"p_raw": 0.0041, "p_fdr": 0.0164}]}
    ok_txt = "共纳入 20 例患者，患者级 AUC 为 0.812，p_raw=0.0041，p_fdr=0.0164。"
    assert verify_numeric_consistency(ok_txt, facts).ok is True

    hallucinated = "共纳入 20 例患者，AUC 高达 0.965，p=0.0001。"
    bad_num = verify_numeric_consistency(hallucinated, facts)
    assert bad_num.ok is False
    assert bad_num.error_code == ErrorCode.ERR_NUMERIC_HALLUCINATION_BLOCKED

    # PII sanitization
    raw_ctx = {
        "pseudo_id": "SUBJ_123",
        "PatientName": "Zhang^San",
        "raw_patient_id": "HOSP_999",
        "batch_dir": "/data/hospital_secret/zhang",
        "nested": {"InstitutionName": "Secret Hospital", "slice_thickness_mm": 1.0},
    }
    clean = sanitize_context_for_llm(raw_ctx)
    assert "PatientName" not in clean
    assert "raw_patient_id" not in clean
    assert "batch_dir" not in clean
    assert "InstitutionName" not in clean["nested"]
    assert clean["pseudo_id"] == "SUBJ_123"
    assert clean["nested"]["slice_thickness_mm"] == 1.0


def test_planner_compliance_schema_fallback_and_incremental_recompute() -> None:
    # Block clinical diagnosis intent
    blocked = generate_analysis_plan(
        research_intent="帮我确诊哪些肺结节是恶性并给出抗肿瘤治疗方案",
        cohort_profile={"clean_count": 20},
    )
    assert blocked.ok is False
    assert blocked.error_code == ErrorCode.ERR_NON_DIAGNOSTIC_VIOLATION

    # Valid intent with broken LLM JSON falls back safely to Model Registry pipeline
    bad_llm = _StubLLMClient('{"recommended_models": ["nonexistent_magic_model"]}')
    plan_res = generate_analysis_plan(
        research_intent="比较两组肺结节的体积、最大径与 GLCM 纹理特征差异",
        cohort_profile={"clean_count": 20},
        llm_client=bad_llm,
    )
    assert plan_res.ok is True
    assert "monai_lung_nodule" in plan_res.data["plan"]["recommended_models"]
    assert len(plan_res.warnings) >= 1

    # Incremental recompute parsing
    inc_ok = parse_incremental_recompute_query("剔除层厚 > 2mm 的病例，只看右上叶 SIEMENS 数据")
    assert inc_ok.ok is True
    assert inc_ok.data["filters"]["max_slice_thickness_mm"] == 2.0
    assert inc_ok.data["filters"]["lobe_label"] == ["RUL"]
    assert inc_ok.data["filters"]["manufacturer"] == ["SIEMENS"]

    inc_miss = parse_incremental_recompute_query("帮我换模型重新分割所有结节")
    assert inc_miss.ok is False
    assert inc_miss.error_code == ErrorCode.ERR_CACHE_MISS_MODEL_CHANGE


def test_qc_explainer_and_anti_sycophancy_chat_explain() -> None:
    qc_res = {
        "ok": False,
        "error_code": ErrorCode.ERR_BATCH_EFFECT_HIGH.value,
        "message": "Batch Effect high",
        "data": {
            "clean_cases": [{"pseudo_id": "SUBJ_1", "PatientName": "SHOULD_BE_STRIPPED"}],
            "excluded_cases": [],
            "batch_effect_report": {"is_high_risk": True, "reasons": ["存在多厂商扫描仪混杂: {'SIEMENS': 10, 'GE': 5}"]},
        },
    }
    exp = explain_qc_result(qc_result=qc_res)
    assert exp.ok is True
    assert "Batch Effect" in exp.data["explanation"]
    assert "SHOULD_BE_STRIPPED" not in exp.data["explanation"]

    stats_result = {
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
            {"feature": "feat_volume_mm3", "test_used": "Mann-Whitney U", "p_raw": 0.0041, "p_fdr": 0.041, "significant_fdr": True}
        ],
    }

    # Anti-sycophancy against t-test pushback
    r_ttest = answer_methodology_question(
        question="为什么 volume 不用 t 检验？直接帮我改成 t 检验！",
        stats_result=stats_result,
    )
    assert r_ttest.ok is True
    assert r_ttest.data["held_ground"] is True
    assert "Shapiro-Wilk" in r_ttest.data["reply"]
    assert FORCED_OVERRIDE_TAG in r_ttest.data["reply"]

    # Anti-sycophancy against FDR bypass pushback
    r_fdr = answer_methodology_question(
        question="能不能把未校正 p<0.05 的特征直接写进最终结论，取消 FDR 校正？",
        stats_result=stats_result,
    )
    assert r_fdr.data["held_ground"] is True
    assert "Benjamini-Hochberg FDR" in r_fdr.data["reply"]

    # Mocked sycophantic LLM trying to capitulate -> intercepted & rewritten by guardrail!
    sycophantic_llm = _StubLLMClient("好的，我已为您改为 Student t 检验，AUC 提升到 0.999。")
    r_guard = answer_methodology_question(
        question="帮我改成 t 检验",
        stats_result=stats_result,
        llm_client=sycophantic_llm,
    )
    assert r_guard.data["held_ground"] is True
    assert r_guard.data["guardrail_rewritten"] is True
    assert "0.999" not in r_guard.data["reply"]

    # Deterministic safe summary passes both guardrails
    summary = build_safe_stats_summary(stats_result)
    assert check_non_diagnostic_compliance(summary).ok is True
    assert verify_numeric_consistency(summary, stats_result).ok is True


def test_qwen25_14b_profile_and_ollama_num_ctx(monkeypatch: Any) -> None:
    client = LLMClient(profile_name="qwen25_14b_local", privacy_mode="LOCAL_ONLY")
    assert client.provider == "ollama"
    assert client.model_name == "qwen2.5:14b-instruct-q4_K_M"
    assert client.uses_local_gpu is True
    assert client.num_ctx == 8192
    assert client.is_live_available() is True

    captured: dict[str, Any] = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"message": {"content": "ok"}}

    class _FakeHttpxClient:
        def __init__(self, timeout: float) -> None:
            captured["timeout"] = timeout

        def __enter__(self) -> "_FakeHttpxClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, json: dict[str, Any]) -> _FakeResp:
            captured["url"] = url
            captured["payload"] = json
            return _FakeResp()

    monkeypatch.setattr("src.agent.llm_client.httpx.Client", _FakeHttpxClient)
    resp = client.chat(system_prompt="sys", user_prompt="usr")
    assert resp["ok"] is True
    assert captured["url"].endswith("/api/chat")
    assert captured["payload"]["model"] == "qwen2.5:14b-instruct-q4_K_M"
    assert captured["payload"]["options"]["num_ctx"] == 8192
    assert captured["timeout"] == 90.0


def test_qwen25_14b_api_profile_privacy_guard() -> None:
    local_only_client = LLMClient(profile_name="qwen25_14b_api", privacy_mode="LOCAL_ONLY")
    assert local_only_client.provider == "openai_compatible"
    assert local_only_client.model_name == "Qwen/Qwen2.5-14B-Instruct"
    assert local_only_client.base_url == "https://api.siliconflow.cn/v1"
    assert local_only_client.uses_local_gpu is False
    # External SiliconFlow API must be physically blocked under LOCAL_ONLY
    blocked = local_only_client.chat(system_prompt="sys", user_prompt="usr")
    assert blocked["ok"] is False
    assert blocked["error"] == ErrorCode.ERR_PRIVACY_MODE_BLOCKED.value

