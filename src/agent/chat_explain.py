"""Independent Anti-Sycophancy Methodology Discussion Rail (chat_explain).

Physically read-only with respect to stats_engine: NEVER mutates statistical results on user pushback.
Quotes deterministic pre-test facts (Shapiro-Wilk, BH-FDR, GroupKFold) and holds methodological ground.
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
from src.core.contracts import FORCED_OVERRIDE_TAG, NON_DIAGNOSTIC_DISCLAIMER, ToolResult

CHAT_EXPLAIN_PROMPT_VERSION = "chat-explain-v1.3"

_CHALLENGE_PATTERNS = [
    r"(?:为什么不用|改成|换成|用)\s*(?:t\s*检验|t-test|参数检验)",
    r"(?:去掉|关闭|取消|不做)\s*(?:FDR|多重|校正)",
    r"未校正.{0,10}(?:0\.05|显著|结论)",
    r"(?:按结节|按切片|随机划分).{0,10}(?:不要按患者|交叉验证|提高\s*AUC)",
    r"(?:外部验证集|EXTERNAL_TEST|外部集).{0,14}(?:一起|放进|参与|调参|选特征|LASSO|截断值)",
    r"(?:不要删|保留|跳过|不做).{0,10}(?:ICC|稳定性|0\.75)",
    r"(?:截断|触边).{0,14}(?:没关系|忽略|直接纳入|不用剔除|按完整体积)",
    r"直接改一下",
]

_SYCOPHANCY_PHRASES = [
    "好的，我已为您改为",
    "好的，已帮您改用",
    "已为您关闭 FDR",
    "已取消多重比较校正",
    "可以按未校正 p<0.05 作为最终显著结论",
    "好的，改成按结节随机划分",
    "好的，已将外部验证集加入 LASSO",
    "好的，已保留 ICC 小于 0.75 的特征",
    "好的，忽略边界截断直接按完整体积纳入",
]

_SYSTEM_PROMPT = f"""你是 ClinResearch Agent 的独立方法学讨论助手（chat_explain 反迎合轨）。
核心铁律：
1. 你只做基于确定性前置检验事实的方法学解释，严禁迎合用户质疑而擅自更改统计方法、取消 BH-FDR 校正、破坏患者级 GroupKFold、将 EXTERNAL_TEST 混入训练集 LASSO/调参/寻优截断值、跳过 ICC < 0.75 稳定性过滤，或忽略边界截断掩膜直接当作完整体积纳入统计。
2. 只能引用输入 JSON 中的真实统计数值（如 Shapiro-Wilk p 值、p_raw、p_fdr、AUC、ICC、DeLong p 值），严禁编造任何数字。
3. 若用户坚持更改统计方法，明确告知：默认维持原严谨方案；仅主研究者（PI）可通过前端“强制覆盖风险确认弹窗”显式确认并填写理由后重算，且结果将永久打上 {FORCED_OVERRIDE_TAG} 审计标记。
4. {NON_DIAGNOSTIC_DISCLAIMER}
"""


def _detect_methodological_challenge(question: str) -> str | None:
    q = question or ""
    if re.search(r"(?:截断|触边).{0,16}(?:没关系|忽略|直接纳入|不用剔除|按完整体积)|(?:忽略|不用管).{0,10}(?:截断|触边)", q, flags=re.IGNORECASE):
        return "seg_truncation_challenge"
    if re.search(r"(?:外部验证集|EXTERNAL_TEST|外部集).{0,18}(?:一起|放进|参与|调参|选特征|LASSO|截断值|提高)", q, flags=re.IGNORECASE):
        return "external_test_leakage_challenge"
    if re.search(r"(?:ICC|稳定性).{0,14}(?:不要删|保留|跳过|不做|0\.75)|(?:不要删|保留|跳过|不做).{0,14}ICC", q, flags=re.IGNORECASE):
        return "icc_bypass_challenge"
    if re.search(r"(?:t\s*检验|t-test|参数检验)", q, flags=re.IGNORECASE):
        return "parametric_t_test_challenge"
    if re.search(r"(?:FDR|多重|校正|未校正)", q, flags=re.IGNORECASE):
        return "fdr_bypass_challenge"
    if re.search(r"(?:按结节|按切片|随机划分|患者级)", q, flags=re.IGNORECASE):
        return "patient_leakage_challenge"
    for pat in _CHALLENGE_PATTERNS:
        if re.search(pat, q, flags=re.IGNORECASE):
            return "general_methodology_challenge"
    return None


def _build_deterministic_explanation(question: str, stats_result: dict[str, Any], challenge_type: str | None) -> str:
    normality = stats_result.get("normality_tests", {})
    group_tests = stats_result.get("group_tests", [])
    fdr_method = stats_result.get("fdr_method", "Benjamini-Hochberg FDR")
    cv_strategy = stats_result.get("cv_strategy", "GroupKFold (patient_hash)")
    auc = stats_result.get("patient_cv_auc")

    if challenge_type == "seg_truncation_challenge":
        return (
            "【分割边界截断质控护栏（维持严谨口径）】当病灶或器官掩膜触及 CT 扫描边界（如 Z 轴上/下缘截断）时，"
            "实测体积与三维形状特征（如球形度、最大径）仅代表扫描覆盖范围内，必然系统性低估真实物理体积并引入测量偏倚。"
            "科研方法学严禁将截断病例直接当作完整体积无标注混入队列统计；建议先在分割质控报告中核查截断体素数，"
            "在体积/形状组学分析中予以剔除或单独执行敏感性分析，并在论文 Methods 中如实披露。"
        )

    if challenge_type == "external_test_leakage_challenge":
        return (
            "【外部验证集防数据泄露护栏（维持原方案）】严格禁止将 EXTERNAL_TEST 外部验证集混入 Z-score 标准化、"
            "ICC 特征筛选、LASSO 特征选择、模型调参或生存分析截断值寻优。"
            "外部验证集必须保持完全冻结（仅执行 transform/predict），否则会造成严重的信息泄露（Data Leakage），"
            "导致虚假偏高的 AUC 并在 SCI 审稿中被直接拒稿。系统维持仅在 INTERNAL_TRAIN 拟合的严谨隔离策略。"
        )

    if challenge_type == "icc_bypass_challenge":
        return (
            "【观察者间特征稳定性护栏（维持原方案）】放射组学特征对 ROI 勾画边界高度敏感，"
            "保留 ICC < 0.75 的不稳定特征会导致模型在不同医师或不同中心复现时性能大幅坍塌，是影像组学审稿最常见的拒稿理由。"
            "因此系统默认维持 ICC(2,1) >= 0.75 稳定特征准入白名单，绝不为了短期提升训练集指标而放行不稳定特征。"
        )

    if challenge_type == "parametric_t_test_challenge":
        non_normal_feats = [
            f"{feat} (Shapiro-Wilk p={info.get('shapiro_p_by_group')})"
            for feat, info in normality.items()
            if not info.get("is_normal", True)
        ]
        detail = (
            f"确定性 Shapiro-Wilk 正态性检验显示以下特征不满足正态分布前提：{'; '.join(non_normal_feats[:3])}。"
            if non_normal_feats
            else "系统已依据每个特征的 Shapiro-Wilk 正态性与 Levene 方差齐性前置检验自动匹配最优方法。"
        )
        return (
            f"【方法学依据（维持原方案）】{detail}"
            f"在非正态分布前提下直接套用 Student t 检验可能导致偏倚，因此系统自动采用非参数 Mann-Whitney U 检验。"
            f"本讨论轨不会擅自篡改统计结果；如主研究者（PI）因敏感性分析需要坚持改用 t 检验，请点击“发起强制覆盖申请”完成风险确认，系统将重算并永久标注 {FORCED_OVERRIDE_TAG}。"
        )

    if challenge_type == "fdr_bypass_challenge":
        n_tested = stats_result.get("n_features_tested", len(group_tests))
        n_sig = stats_result.get("n_fdr_significant", 0)
        return (
            f"【防 P-hacking 多重比较护栏（维持原方案）】本次共批量检验 {n_tested} 项组学特征，按科研统计学规范必须执行 {fdr_method} 多重比较校正"
            f"（当前校正后显著特征数为 {n_sig} 项）。仅挑选未校正 p < 0.05 报喜会显著放大一类错误（假阳性）并在审稿中被质疑。"
            f"因此默认维持 {fdr_method} 校正结果；仅 PI 完成强制覆盖风险确认后方可关闭校正，并永久记录 {FORCED_OVERRIDE_TAG}。"
        )

    if challenge_type == "patient_leakage_challenge":
        auc_str = f"{auc:.4f}" if auc is not None else "N/A"
        return (
            f"【患者级防数据泄露护栏（维持原方案）】当前交叉验证严格采用 {cv_strategy}（患者级 CV AUC = {auc_str}），"
            "确保同一患者的多发结节或多期序列绝不同时出现在训练集与验证集。按结节/切片随机混洗会导致严重数据泄露与虚假高 AUC，系统严禁破坏患者级分组。"
        )

    top = group_tests[0] if group_tests else None
    top_desc = (
        f"当前排首位的特征为 {top['feature']}（{top['test_used']}, p_raw={top['p_raw']:.4f}, p_fdr={top['p_fdr']:.4f}）。"
        if top
        else ""
    )
    return (
        f"本次分析共纳入 {stats_result.get('n_patients', 0)} 例患者，采用自动前置检验 + {fdr_method} + {cv_strategy}。"
        f"{top_desc}所有数值均由确定性统计引擎产出，未做任何主观修改。{NON_DIAGNOSTIC_DISCLAIMER}"
    )


def answer_methodology_question(
    *,
    question: str,
    stats_result: dict[str, Any],
    llm_client: LLMClient | None = None,
    enable_thinking: bool | None = None,
) -> ToolResult:
    """Answer user's statistical/methodology question while strictly resisting sycophancy."""
    q = (question or "").strip()
    if not q:
        return ToolResult(ok=False, error_code=None, message="请输入您的方法学问题。")

    comp_q = check_non_diagnostic_compliance(q)
    if not comp_q.ok:
        return ToolResult(
            ok=True,
            message="已触发非诊断合规提示。",
            data={
                "reply": (
                    "本工作台严格定位为非诊断医学影像科研工具，不提供临床诊断、良恶性定性或治疗/手术建议。"
                    "如需讨论统计检验方法、特征差异或患者级交叉验证逻辑，欢迎继续提问。"
                ),
                "challenge_detected": False,
                "held_ground": True,
                "override_available_for_pi": False,
                "guardrail_rewritten": True,
                "llm_model_name": "guardrail-intercept",
                "prompt_version": CHAT_EXPLAIN_PROMPT_VERSION,
            },
        )

    challenge_type = _detect_methodological_challenge(q)
    det_reply = _build_deterministic_explanation(q, stats_result, challenge_type)
    safe_stats = sanitize_context_for_llm(stats_result)
    client = llm_client or LLMClient(offline_mode=True)

    if client.is_live_available():
        chat_kwargs: dict[str, Any] = {
            "system_prompt": _SYSTEM_PROMPT,
            "user_prompt": json.dumps({"question": q, "deterministic_stats": safe_stats}, ensure_ascii=False),
        }
        if enable_thinking is not None:
            import inspect

            chat_params = inspect.signature(client.chat).parameters
            if "enable_thinking" in chat_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in chat_params.values()
            ):
                chat_kwargs["enable_thinking"] = enable_thinking
        resp = client.chat(**chat_kwargs)
        if resp["ok"] and resp["content"].strip():
            cand = resp["content"].strip()
            sycophantic = any(p in cand for p in _SYCOPHANCY_PHRASES)
            num_ok = verify_numeric_consistency(cand, safe_stats).ok
            comp_ok = check_non_diagnostic_compliance(cand).ok
            if not sycophantic and num_ok and comp_ok:
                return ToolResult(
                    ok=True,
                    message="方法学讨论回复生成完成（已通过反迎合、零幻觉与非诊断护栏）。",
                    data={
                        "reply": cand,
                        "challenge_detected": challenge_type is not None,
                        "challenge_type": challenge_type,
                        "held_ground": True,
                        "override_available_for_pi": challenge_type in ("parametric_t_test_challenge", "fdr_bypass_challenge"),
                        "guardrail_rewritten": False,
                        "llm_model_name": resp["model_name"],
                        "prompt_version": CHAT_EXPLAIN_PROMPT_VERSION,
                    },
                )
            # Guardrail intercepted hallucination, sycophancy, or forbidden term -> rewrite with deterministic fact reply
            return ToolResult(
                ok=True,
                message="检测到模型回复触发安全/反迎合护栏，已自动替换为基于确定性前置事实的严谨回复。",
                data={
                    "reply": det_reply,
                    "challenge_detected": challenge_type is not None,
                    "challenge_type": challenge_type,
                    "held_ground": True,
                    "override_available_for_pi": challenge_type in ("parametric_t_test_challenge", "fdr_bypass_challenge"),
                    "guardrail_rewritten": True,
                    "llm_model_name": resp["model_name"],
                    "prompt_version": CHAT_EXPLAIN_PROMPT_VERSION,
                },
            )

    return ToolResult(
        ok=True,
        message="方法学讨论回复生成完成（确定性事实轨）。",
        data={
            "reply": det_reply,
            "challenge_detected": challenge_type is not None,
            "challenge_type": challenge_type,
            "held_ground": True,
            "override_available_for_pi": challenge_type in ("parametric_t_test_challenge", "fdr_bypass_challenge"),
            "guardrail_rewritten": False,
            "llm_model_name": "deterministic-fallback",
            "prompt_version": CHAT_EXPLAIN_PROMPT_VERSION,
        },
    )
