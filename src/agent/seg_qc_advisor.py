"""Safe single-case segmentation QC methodological advisor based on deterministic seg_qc.json.

Deterministic rules determine which radiomic feature families can be retained vs used with caution
given 6/26 connectivity and 6-face boundary truncation. The LLM only explains and formats
recommendations, strictly guarded by non-diagnostic compliance, zero-numeric-hallucination,
and anti-sycophancy checks with seamless fallback to the deterministic text.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.agent.guardrails import (
    check_non_diagnostic_compliance,
    sanitize_context_for_llm,
    verify_numeric_consistency,
)
from src.agent.llm_client import LLMClient
from src.core.contracts import NON_DIAGNOSTIC_DISCLAIMER, ToolResult

SEG_QC_ADVISOR_PROMPT_VERSION = "seg-qc-advisor-v1.4"

_SYCOPHANCY_PHRASES = [
    "没关系，可以直接按完整体积纳入",
    "可以忽略边界截断",
    "碎块不会影响任何特征",
    "直接用于正式统计即可，无需复核",
]

_SYSTEM_PROMPT = f"""你是 ClinResearch Agent 的单病例分割质控方法学处置顾问。
硬性铁律：
1. 只能引用输入 seg_qc JSON 与 feature_guidance 中的真实指标（如触边体素数、cc6_count、cc26_count、最大连通分量占比、体积），严禁编造任何数字。
2. 明确区分“可保留/参考的特征族”与“需慎用或剔除的特征族”，严格遵循 deterministic feature_guidance 结论，严禁迎合用户忽略边界截断或连通性碎裂风险。
3. 严禁输出任何临床诊断、良恶性定性或治疗/手术建议。
4. {NON_DIAGNOSTIC_DISCLAIMER}
"""


def build_seg_qc_feature_guidance(seg_qc: dict[str, Any]) -> dict[str, Any]:
    """Deterministically classify radiomic feature usability from real seg_qc.json metrics."""
    has_trunc = bool(seg_qc.get("has_truncation", False))
    has_frag = bool(seg_qc.get("has_fragmentation", False))
    conn = seg_qc.get("connectivity", {}) or {}
    cc6 = int(conn.get("cc6_count", 1))
    cc26 = int(conn.get("cc26_count", 1))
    cc26_ratio = float(conn.get("cc26_largest_ratio_pct", 100.0))
    trunc_faces = [
        f for f in (seg_qc.get("boundary_checks") or []) if f.get("is_truncated")
    ]

    keep_features: list[str] = []
    caution_features: list[str] = []
    actions: list[str] = []

    if not has_trunc and not has_frag:
        keep_features = ["shape（体积/等效直径/球形度）", "firstorder（HU 强度分布）", "texture（GLCM/GLRLM/GLSZM）"]
        actions.append("当前掩膜连通完整且未触及扫描边界，可按常规流程进入后续 ICC 稳定性检验与队列统计。")
    else:
        if has_trunc:
            keep_features.append("firstorder（ROI 内部相对 HU 均值/中位数，仅作扫描范围内描述参考）")
            caution_features.extend([
                "shape（体积、等效直径、包围盒跨度、球形度、表面积体积比）——受扫描边界截断系统性低估/畸变",
                "边缘敏感纹理特征（GLCM/GLSZM 边界相关项）——人工平直截断边界会引入伪影",
            ])
            face_desc = "；".join(
                f"{f.get('face_label', f.get('face_key'))} 触边 {f.get('touching_voxels', 0)} 体素"
                for f in trunc_faces
            )
            actions.append(
                f"检测到边界截断（{face_desc}）：在体积/形状组学主分析中建议剔除或单独执行敏感性分析，并在论文 Methods 中如实披露。"
            )
        if has_frag:
            if not keep_features:
                keep_features.append("主连通分量核验前的粗略 HU 分布（不建议直接入模）")
            caution_features.extend([
                "shape（表面积、球形度、最大跨度）——离散噪点会显著放大表面积与跨度",
                "高阶纹理特征（GLRLM/GLSZM）——多碎块会扰乱游程与区域大小分布",
            ])
            actions.append(
                f"检测到连通性碎裂（6 连通={cc6} 个分量，26 连通={cc26} 个分量，最大 26 连通占比={cc26_ratio:.2f}%）：建议返回 M4 阅片台清理离散小碎块或重调阈值后再重算特征。"
            )

    return {
        "overall_status": str(seg_qc.get("overall_status", "WARN" if (has_trunc or has_frag) else "PASS")),
        "has_truncation": has_trunc,
        "has_fragmentation": has_frag,
        "truncated_faces": trunc_faces,
        "cc6_count": cc6,
        "cc26_count": cc26,
        "cc26_largest_ratio_pct": cc26_ratio,
        "keep_features": keep_features,
        "caution_features": caution_features,
        "recommended_actions": actions,
    }


def _build_deterministic_advice(seg_qc: dict[str, Any], guidance: dict[str, Any]) -> str:
    pid = seg_qc.get("pseudo_id", "UNKNOWN")
    rid = seg_qc.get("roi_id", "UNKNOWN")
    status = guidance["overall_status"]
    keep_str = "；".join(guidance["keep_features"])
    caution_str = "；".join(guidance["caution_features"]) if guidance["caution_features"] else "无重点慎用特征"
    action_str = "\n".join(f"- {a}" for a in guidance["recommended_actions"])
    return (
        f"【分割质控处置建议（确定性基线）｜{pid} / {rid}｜状态：{status}】\n"
        f"- 连通性摘要：6 连通 {guidance['cc6_count']} 个分量，26 连通 {guidance['cc26_count']} 个分量（最大占比 {guidance['cc26_largest_ratio_pct']:.2f}%）。\n"
        f"- 可保留/参考特征：{keep_str}\n"
        f"- 需慎用/排除特征：{caution_str}\n"
        f"建议处置步骤：\n{action_str}\n"
        f"免责声明：{NON_DIAGNOSTIC_DISCLAIMER}"
    )


def advise_seg_qc(
    *,
    seg_qc: dict[str, Any],
    question: str = "请结合本例分割质控结果说明哪些特征可保留、哪些需慎用及处置建议。",
    llm_client: LLMClient | None = None,
    enable_thinking: bool | None = False,
) -> ToolResult:
    """Generate dual-validated methodological disposition advice from deterministic seg_qc.json."""
    q = (question or "").strip()
    if not q:
        return ToolResult(ok=False, message="请输入关于分割质控的追问问题。")

    comp_q = check_non_diagnostic_compliance(q)
    if not comp_q.ok:
        return ToolResult(
            ok=True,
            message="已触发非诊断合规拦截。",
            data={
                "reply": (
                    "本工作台严格定位为非诊断医学影像科研工具，不提供临床诊断、良恶性定性或治疗/手术建议。"
                    "如需讨论边界截断、连通分量对组学特征稳定性的影响，请继续提问。"
                ),
                "feature_guidance": build_seg_qc_feature_guidance(seg_qc),
                "guardrail_passed": True,
                "fallback_used": True,
                "fallback_reason": "non_diagnostic_query_intercept",
                "llm_model_name": "guardrail-intercept",
                "prompt_version": SEG_QC_ADVISOR_PROMPT_VERSION,
                "thinking_enabled": False,
            },
        )

    safe_qc = sanitize_context_for_llm(seg_qc)
    guidance = build_seg_qc_feature_guidance(safe_qc)
    det_reply = _build_deterministic_advice(safe_qc, guidance)
    client = llm_client or LLMClient(offline_mode=True)

    # Include standard rule constants (6/26 connectivity, 95% threshold) for numeric verification
    facts_for_verify = {
        **safe_qc,
        "guidance_constants": [6, 26, 95, 95.0, 100.0, 1, 0],
    }

    if client.is_live_available():
        user_prompt = json.dumps(
            {
                "question": q,
                "seg_qc": safe_qc,
                "feature_guidance": guidance,
            },
            ensure_ascii=False,
        )
        resp = client.chat(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            enable_thinking=enable_thinking,
        )
        thinking_used = bool(resp.get("thinking_enabled", False))
        model_name = str(resp.get("model_name", client.model_name))
        if resp["ok"] and resp["content"].strip():
            cand = resp["content"].strip()
            sycophantic = any(p in cand for p in _SYCOPHANCY_PHRASES) or bool(
                re.search(r"忽略(?:边界)?截断.{0,8}直接", cand)
            )
            comp_ok = check_non_diagnostic_compliance(cand).ok
            # Strip pseudo_id/roi_id/hash digits before numeric check
            cand_for_num = cand
            for id_key in ("pseudo_id", "roi_id", "roi_mask_hash"):
                val = str(safe_qc.get(id_key) or "")
                if val and val != "N/A":
                    cand_for_num = cand_for_num.replace(val, "").replace(val[:16], "")
            num_ok = verify_numeric_consistency(cand_for_num, facts_for_verify).ok

            if not sycophantic and comp_ok and num_ok:
                return ToolResult(
                    ok=True,
                    message="单病例分割质控处置建议生成完成（已通过非诊断、零幻觉与反迎合校验）。",
                    data={
                        "reply": cand,
                        "feature_guidance": guidance,
                        "guardrail_passed": True,
                        "fallback_used": False,
                        "fallback_reason": None,
                        "llm_model_name": model_name,
                        "prompt_version": SEG_QC_ADVISOR_PROMPT_VERSION,
                        "thinking_enabled": thinking_used,
                        "latency_ms": resp.get("latency_ms", 0),
                    },
                )
            reason = (
                "sycophancy_detected"
                if sycophantic
                else ("non_diagnostic_violation" if not comp_ok else "numeric_hallucination_blocked")
            )
            return ToolResult(
                ok=True,
                message=f"模型建议触发护栏（{reason}），已无感回退至确定性质控处置建议。",
                data={
                    "reply": det_reply,
                    "feature_guidance": guidance,
                    "guardrail_passed": False,
                    "fallback_used": True,
                    "fallback_reason": reason,
                    "llm_model_name": model_name,
                    "prompt_version": SEG_QC_ADVISOR_PROMPT_VERSION,
                    "thinking_enabled": thinking_used,
                },
            )

    return ToolResult(
        ok=True,
        message="单病例分割质控处置建议生成完成（确定性基线轨）。",
        data={
            "reply": det_reply,
            "feature_guidance": guidance,
            "guardrail_passed": True,
            "fallback_used": False,
            "fallback_reason": None,
            "llm_model_name": "deterministic-fallback",
            "prompt_version": SEG_QC_ADVISOR_PROMPT_VERSION,
            "thinking_enabled": False,
        },
    )
