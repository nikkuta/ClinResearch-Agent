"""Clinical plain-language translator for deterministic DICOM QC errors (HITL-1 guidance)."""

from __future__ import annotations

import json
from typing import Any

from src.agent.guardrails import (
    check_non_diagnostic_compliance,
    sanitize_context_for_llm,
    verify_numeric_consistency,
)
from src.agent.llm_client import LLMClient
from src.core.contracts import NON_DIAGNOSTIC_DISCLAIMER, ErrorCode, ToolResult

QC_EXPLAINER_PROMPT_VERSION = "qc-explainer-v1.0"

_SYSTEM_PROMPT = f"""你是医学影像科研质控助手，负责把确定性 DICOM 质控错误码翻译成临床医生易懂的人话，并给出可执行的 HITL-1 修复选项。
严格规则：
1. 只能引用输入 JSON 中的真实数字，严禁编造任何病例数、层厚或比例。
2. {NON_DIAGNOSTIC_DISCLAIMER}
3. 输出简洁中文段落 + 1~3 条建议修复动作。
"""


def _deterministic_qc_explanation(error_code: str | None, data: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    clean_n = len(data.get("clean_cases", []))
    excl_n = len(data.get("excluded_cases", []))
    be = data.get("batch_effect_report", {})
    csv_align = data.get("csv_alignment", {})

    if error_code == ErrorCode.ERR_BATCH_EFFECT_HIGH.value:
        reasons = "；".join(be.get("reasons", [])) or "多厂商或层厚跨度过大"
        text = (
            f"本次质控共识别 {clean_n} 例有效脱敏 CT 序列（已剔除 {excl_n} 例），但检测到高风险设备/层厚混杂（Batch Effect）："
            f"{reasons}。直接合并统计可能导致设备差异被误判为病灶组学差异。"
        )
        options = [
            {"action_type": "recheck", "label": "剔除少数厂商/厚层子集后重新质控（推荐）"},
            {"action_type": "override_batch_effect", "label": "PI 填写理由并批准分层保留（写入审计报告）"},
        ]
        return text, options

    if error_code == ErrorCode.ERR_DUPLICATE_PATIENT_ACROSS_BATCH.value:
        text = (
            f"检测到当前批次包含与同队列历史批次重复的患者（已自动按哈希隔离，当前剩余 {clean_n} 例新序列）。"
            "为防止同一患者跨批次重复入组导致患者级数据泄露，已阻断自动放行。"
        )
        options = [
            {"action_type": "exclude_duplicates", "label": "PI 确认剔除重复副本，仅放行新增有效序列"},
        ]
        return text, options

    if error_code == ErrorCode.ERR_SECONDARY_SCREENSHOT_ONLY.value:
        text = "当前目录仅包含含潜在烧录文字的二次截图或剂量报告（DERIVED\\SECONDARY），已全部自动隔离以防隐私泄露，未发现有效原始 CT 序列。"
        options = [{"action_type": "reupload", "label": "请补充原始轴位 CT DICOM 目录后重新导入"}]
        return text, options

    if error_code in (ErrorCode.ERR_CSV_ID_MISMATCH.value, ErrorCode.ERR_MISSING_GROUP_LABEL.value):
        text = (
            f"临床基线表（CSV）与影像序列对齐失败：影像有效序列 {clean_n} 例，成功匹配 {len(csv_align.get('matched_pseudo_ids', []))} 例。"
            "请核查 PatientID 列名、分组列名是否存在缺失值。"
        )
        options = [{"action_type": "reupload_csv", "label": "修正临床 CSV 文件或分组列名后重新质控"}]
        return text, options

    text = f"质控未通过（错误码：{error_code or 'UNKNOWN'}，有效序列 {clean_n} 例，已剔除 {excl_n} 例），请根据异常明细修复后复检。"
    options = [{"action_type": "recheck", "label": "修复输入数据后重新执行确定性复检"}]
    return text, options


def explain_qc_result(
    *,
    qc_result: dict[str, Any],
    llm_client: LLMClient | None = None,
) -> ToolResult:
    """Translate deterministic QC output into clinical plain language with zero PII and zero hallucination."""
    safe_qc = sanitize_context_for_llm(qc_result)
    error_code = safe_qc.get("error_code")
    data = safe_qc.get("data", {})
    det_text, options = _deterministic_qc_explanation(error_code, data)

    client = llm_client or LLMClient(offline_mode=True)
    if client.is_live_available() and not safe_qc.get("ok", False):
        resp = client.chat(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=json.dumps(
                {
                    "error_code": error_code,
                    "message": safe_qc.get("message"),
                    "clean_count": len(data.get("clean_cases", [])),
                    "excluded_count": len(data.get("excluded_cases", [])),
                    "batch_effect_report": data.get("batch_effect_report", {}),
                    "csv_alignment": data.get("csv_alignment", {}),
                },
                ensure_ascii=False,
            ),
        )
        if resp["ok"] and resp["content"].strip():
            cand = resp["content"].strip()
            num_ok = verify_numeric_consistency(cand, safe_qc).ok
            comp_ok = check_non_diagnostic_compliance(cand).ok
            if num_ok and comp_ok:
                return ToolResult(
                    ok=True,
                    message="已生成质控异常人话解读。",
                    data={
                        "explanation": cand,
                        "recommended_actions": options,
                        "llm_model_name": resp["model_name"],
                        "prompt_version": QC_EXPLAINER_PROMPT_VERSION,
                        "used_fallback": False,
                    },
                )

    return ToolResult(
        ok=True,
        message="已生成确定性质控异常人话解读。",
        data={
            "explanation": det_text,
            "recommended_actions": options,
            "llm_model_name": "deterministic-fallback",
            "prompt_version": QC_EXPLAINER_PROMPT_VERSION,
            "used_fallback": True,
        },
    )
