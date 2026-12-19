"""Safe academic polishing layer for deterministic manuscript_draft.md.

Strictly enforces dual guardrails:
1. check_non_diagnostic_compliance (zero diagnosis/treatment terms)
2. verify_numeric_consistency + verify_numeric_multiset_preserved (zero added, altered, OR dropped numbers)

Any guardrail failure, timeout, offline state, or LOCAL_ONLY block seamlessly falls back to the original draft.
"""

from __future__ import annotations

import json
from typing import Any

from src.agent.guardrails import (
    check_non_diagnostic_compliance,
    sanitize_context_for_llm,
    verify_numeric_consistency,
    verify_numeric_multiset_preserved,
)
from src.agent.llm_client import LLMClient
from src.core.contracts import NON_DIAGNOSTIC_DISCLAIMER, ToolResult

MANUSCRIPT_POLISH_PROMPT_VERSION = "manuscript-polish-v1.4"

_SYSTEM_PROMPTS = {
    "zh_academic": (
        "你是医学影像科研论文学术润色助手（非诊断科研工具）。\n"
        "硬性铁律：\n"
        "1. 仅改善原稿的学术流畅度、衔接逻辑与句式专业度；严禁增删、四舍五入、换算或改写原稿中的任何数字、百分比、p 值、AUC、HR、CI 或样本量。\n"
        "2. 严禁输出任何临床诊断结论、恶性定性判断或治疗/手术建议。\n"
        "3. 保留原稿的 Markdown 标题层级与免责声明。\n"
        f"4. 免责声明基线：{NON_DIAGNOSTIC_DISCLAIMER}\n"
        "5. 直接输出润色后的 Markdown 正文，不要附加解释。"
    ),
    "sci_en": (
        "You are an academic copy-editor for a non-diagnostic medical imaging research manuscript.\n"
        "STRICT RULES:\n"
        "1. Improve clarity and scholarly flow only. Do NOT add, delete, round, convert, or alter ANY numeric value, percentage, p-value, AUC, HR, CI, or sample size from the draft.\n"
        "2. NEVER add any clinical diagnosis, malignancy claim, or treatment/surgical recommendation.\n"
        "3. Preserve all Markdown headings and include the non-diagnostic research disclaimer.\n"
        "4. Output ONLY the polished Markdown text without extra commentary."
    ),
}


def polish_manuscript_draft(
    *,
    original_markdown: str,
    deterministic_facts: dict[str, Any] | None = None,
    style: str = "zh_academic",
    llm_client: LLMClient | None = None,
    enable_thinking: bool | None = False,
) -> ToolResult:
    """Polish deterministic manuscript markdown with strict dual guardrails and seamless fallback."""
    orig = (original_markdown or "").strip()
    if not orig:
        return ToolResult(ok=False, message="原稿内容为空，无法执行学术润色。")

    facts = sanitize_context_for_llm(deterministic_facts or {})
    style_key = style if style in _SYSTEM_PROMPTS else "zh_academic"
    client = llm_client or LLMClient(offline_mode=True)

    def _fallback(reason: str, model_name: str, thinking_enabled: bool = False, numeric_diff: dict[str, Any] | None = None) -> ToolResult:
        return ToolResult(
            ok=True,
            message=f"已无感回退至确定性原稿（原因：{reason}）。",
            data={
                "original_markdown": orig,
                "polished_markdown": orig,
                "polish_applied": False,
                "guardrail_passed": False,
                "fallback_reason": reason,
                "numeric_diff": numeric_diff or {"missing_numbers": [], "added_numbers": []},
                "style": style_key,
                "llm_model_name": model_name,
                "prompt_version": MANUSCRIPT_POLISH_PROMPT_VERSION,
                "thinking_enabled": thinking_enabled,
            },
        )

    if not client.is_live_available():
        return _fallback("offline_or_privacy_blocked", "deterministic-fallback")

    user_payload = json.dumps(
        {
            "style": style_key,
            "original_markdown": orig,
            "deterministic_facts": facts,
        },
        ensure_ascii=False,
    )
    resp = client.chat(
        system_prompt=_SYSTEM_PROMPTS[style_key],
        user_prompt=user_payload,
        temperature=0.1,
        enable_thinking=enable_thinking,
    )
    thinking_used = bool(resp.get("thinking_enabled", False))
    model_name = str(resp.get("model_name", client.model_name))

    if not resp["ok"] or not resp["content"].strip():
        return _fallback(str(resp.get("error") or "empty_response"), model_name, thinking_used)

    candidate = resp["content"].strip()

    # Gate 1: Non-diagnostic compliance
    comp_res = check_non_diagnostic_compliance(candidate)
    if not comp_res.ok:
        return _fallback("non_diagnostic_violation", model_name, thinking_used)

    # Gate 2a: Exact numeric multiset equality against original draft (no drop / no add / no alter)
    ms_res = verify_numeric_multiset_preserved(orig, candidate)
    if not ms_res.ok:
        return _fallback("numeric_multiset_mismatch", model_name, thinking_used, ms_res.data)

    # Gate 2b: Deterministic facts consistency (when facts provided)
    if facts:
        num_res = verify_numeric_consistency(candidate, facts)
        if not num_res.ok:
            return _fallback("numeric_hallucination_blocked", model_name, thinking_used, num_res.data)

    return ToolResult(
        ok=True,
        message="论文骨架学术润色完成（已通过非诊断合规、事实一致性与数字多重集完全一致校验）。",
        data={
            "original_markdown": orig,
            "polished_markdown": candidate,
            "polish_applied": True,
            "guardrail_passed": True,
            "fallback_reason": None,
            "numeric_diff": {"missing_numbers": [], "added_numbers": []},
            "style": style_key,
            "llm_model_name": model_name,
            "prompt_version": MANUSCRIPT_POLISH_PROMPT_VERSION,
            "thinking_enabled": thinking_used,
            "latency_ms": resp.get("latency_ms", 0),
        },
    )
