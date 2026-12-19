"""Safe ZH<->EN academic translation skill guarded by numeric multiset & non-diagnostic checks."""

from __future__ import annotations

import json
from typing import Any

from src.agent.guardrails import (
    check_non_diagnostic_compliance,
    verify_numeric_multiset_preserved,
)
from src.agent.llm_client import LLMClient
from src.core.contracts import NON_DIAGNOSTIC_DISCLAIMER, ToolResult

TRANSLATION_PROMPT_VERSION = "medical-translation-v1.5"

_SYSTEM_PROMPTS = {
    "zh_to_en": (
        "You are a scholarly translator for a non-diagnostic medical imaging research manuscript.\n"
        "STRICT RULES:\n"
        "1. Translate Chinese academic text into clear, publication-ready English.\n"
        "2. Do NOT add, drop, round, convert, or alter ANY numeric value, percentage, p-value, AUC, HR, CI, or sample size.\n"
        "3. NEVER introduce any clinical diagnosis, malignancy claim, or treatment/surgical recommendation.\n"
        "4. Output ONLY the translated English text without commentary."
    ),
    "en_to_zh": (
        "你是医学影像科研论文中英互译助手（严格非诊断科研工具）。\n"
        "硬性铁律：\n"
        "1. 将英文学术段落准确翻译为流畅、规范的中文科研表述，术语统一（如 GroupKFold、BH-FDR、ICC、AUC 保持准确）。\n"
        "2. 严禁增删、四舍五入、换算或改写原文中的任何数字、百分比、p 值、AUC、HR、CI 或样本量。\n"
        "3. 严禁输出任何临床诊断结论、恶性定性判断或治疗/手术建议。\n"
        "4. 仅输出译文正文，不要附加解释。"
    ),
}


def translate_with_numeric_guard(
    *,
    text: str,
    direction: str = "zh_to_en",
    llm_client: LLMClient | None = None,
    enable_thinking: bool | None = False,
) -> ToolResult:
    """Translate academic text while enforcing exact numeric multiset preservation and non-diagnostic compliance."""
    src = (text or "").strip()
    if not src:
        return ToolResult(ok=False, message="请输入待翻译的科研文本。")

    dir_key = direction if direction in _SYSTEM_PROMPTS else "zh_to_en"
    client = llm_client or LLMClient(offline_mode=True)

    def _fallback(reason: str, model_name: str, numeric_diff: dict[str, Any] | None = None) -> ToolResult:
        return ToolResult(
            ok=True,
            message=f"已无感回退至原文（原因：{reason}）。",
            data={
                "source_text": src,
                "translated_text": src,
                "direction": dir_key,
                "translation_applied": False,
                "guardrail_passed": False,
                "fallback_reason": reason,
                "numeric_diff": numeric_diff or {"missing_numbers": [], "added_numbers": []},
                "llm_model_name": model_name,
                "prompt_version": TRANSLATION_PROMPT_VERSION,
                "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
            },
        )

    if not client.is_live_available():
        return _fallback("offline_or_privacy_blocked", "deterministic-fallback")

    resp = client.chat(
        system_prompt=_SYSTEM_PROMPTS[dir_key],
        user_prompt=json.dumps({"direction": dir_key, "source_text": src}, ensure_ascii=False),
        temperature=0.0,
        enable_thinking=enable_thinking,
    )
    model_name = str(resp.get("model_name", client.model_name))
    if not resp["ok"] or not resp["content"].strip():
        return _fallback(str(resp.get("error") or "empty_response"), model_name)

    cand = resp["content"].strip()

    comp_res = check_non_diagnostic_compliance(cand)
    if not comp_res.ok:
        return _fallback("non_diagnostic_violation", model_name)

    ms_res = verify_numeric_multiset_preserved(src, cand)
    if not ms_res.ok:
        return _fallback("numeric_multiset_mismatch", model_name, ms_res.data)

    return ToolResult(
        ok=True,
        message="科研中英安全互译完成（已通过非诊断合规与数字多重集完全一致校验）。",
        data={
            "source_text": src,
            "translated_text": cand,
            "direction": dir_key,
            "translation_applied": True,
            "guardrail_passed": True,
            "fallback_reason": None,
            "numeric_diff": {"missing_numbers": [], "added_numbers": []},
            "llm_model_name": model_name,
            "prompt_version": TRANSLATION_PROMPT_VERSION,
            "latency_ms": resp.get("latency_ms", 0),
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        },
    )
