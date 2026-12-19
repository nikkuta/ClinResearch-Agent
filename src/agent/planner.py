"""Research intent parser, Model Registry plan generator, and incremental recompute filter parser."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from src.agent.guardrails import check_non_diagnostic_compliance, sanitize_context_for_llm
from src.agent.llm_client import LLMClient
from src.core.contracts import NON_DIAGNOSTIC_DISCLAIMER, AnalysisPlan, ErrorCode, ToolResult
from src.tools.imaging_runner import load_model_registry

PLANNER_PROMPT_VERSION = "planner-v1.0"

_SYSTEM_PROMPT = f"""你是 ClinResearch Agent 的科研意图规划助手。
严格规则：
1. {NON_DIAGNOSTIC_DISCLAIMER}
2. 严禁输出任何临床诊断、良恶性定性或治疗/手术建议。
3. 只能从提供的 allowed_models 白名单中选择模型 ID，严禁编造不存在的模型。
4. 仅输出合法 JSON，包含字段: research_question, recommended_models (list[str]), target_features (list[str]), stat_plan (str), filters (dict)。
"""


def _extract_json_block(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    return json.loads(text)


def _deterministic_default_plan(research_intent: str, registry: dict[str, Any]) -> AnalysisPlan:
    default_models = [
        m
        for m in ("dcm2niix", "totalsegmentator_lung", "monai_lung_nodule", "pyradiomics_ibsi")
        if m in registry
    ]
    return AnalysisPlan(
        research_question=research_intent.strip(),
        recommended_models=default_models,
        target_features=["shape", "firstorder", "glcm"],
        stat_plan="自动 Shapiro-Wilk 正态性/Levene 方差齐性检验 + 强制 Benjamini-Hochberg FDR 多重校正 + 患者级 GroupKFold 防泄露交叉验证",
        filters={},
        non_diagnostic_notice=NON_DIAGNOSTIC_DISCLAIMER,
        llm_model_name="deterministic-fallback",
        prompt_version=PLANNER_PROMPT_VERSION,
    )


def generate_analysis_plan(
    *,
    research_intent: str,
    cohort_profile: dict[str, Any],
    llm_client: LLMClient | None = None,
) -> ToolResult:
    """Parse natural-language research intent into a schema-validated, registry-checked AnalysisPlan."""
    intent = (research_intent or "").strip()
    if not intent:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message="请输入自然语言科研意图后再生成分析计划。",
        )

    # 1. Non-diagnostic compliance hard gate
    comp = check_non_diagnostic_compliance(intent)
    if not comp.ok:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NON_DIAGNOSTIC_VIOLATION,
            message=(
                "本工具仅用于医学影像科研定量分析，不提供临床诊断、良恶性判断或治疗建议。"
                "请改写为定量特征/组间差异研究问题（例如：比较两组肺结节体积与纹理组学特征差异）。"
            ),
            data=comp.data,
        )

    registry = load_model_registry()
    allowed_ids = set(registry.keys())
    safe_profile = sanitize_context_for_llm(cohort_profile)
    client = llm_client or LLMClient(offline_mode=True)
    warnings: list[str] = []

    if client.is_live_available():
        user_prompt = json.dumps(
            {
                "research_intent": intent,
                "cohort_profile": safe_profile,
                "allowed_models": [
                    {"model_id": k, "task_type": v["task_type"], "description": v["description"]}
                    for k, v in registry.items()
                ],
            },
            ensure_ascii=False,
        )
        import inspect

        chat_params = inspect.signature(client.chat).parameters
        supports_ethink = "enable_thinking" in chat_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in chat_params.values()
        )
        for attempt in range(2):
            chat_kwargs: dict[str, Any] = {
                "system_prompt": _SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "json_mode": True,
            }
            if supports_ethink:
                chat_kwargs["enable_thinking"] = False
            resp = client.chat(**chat_kwargs)
            if not resp["ok"]:
                warnings.append(f"LLM 调用失败（{resp['error']}），已降级为标准肺结节科研流水线。")
                break
            try:
                raw_obj = _extract_json_block(resp["content"])
                plan = AnalysisPlan(
                    research_question=str(raw_obj.get("research_question") or intent),
                    recommended_models=list(raw_obj.get("recommended_models") or []),
                    target_features=list(raw_obj.get("target_features") or ["shape", "firstorder", "glcm"]),
                    stat_plan=str(
                        raw_obj.get("stat_plan")
                        or "自动正态性/方差齐性检验 + 强制 BH-FDR 校正 + 患者级 GroupKFold"
                    ),
                    filters=dict(raw_obj.get("filters") or {}),
                    llm_model_name=resp["model_name"],
                    prompt_version=PLANNER_PROMPT_VERSION,
                )
                # Validate all recommended models exist in Model Registry
                unknown = [m for m in plan.recommended_models if m not in allowed_ids]
                if unknown or not plan.recommended_models:
                    raise ValueError(f"Invalid or unknown model IDs: {unknown}")
                # Verify generated plan text obeys non-diagnostic guardrails
                if not check_non_diagnostic_compliance(plan.research_question + " " + plan.stat_plan).ok:
                    raise ValueError("Non-diagnostic violation in generated plan")

                return ToolResult(
                    ok=True,
                    message="已生成结构化科研分析计划，请主研究者（PI）勾选确认模型后执行（HITL-2）。",
                    data={
                        "plan": plan.model_dump(),
                        "available_models": list(registry.values()),
                        "latency_ms": resp["latency_ms"],
                        "schema_valid": True,
                    },
                    warnings=warnings,
                )
            except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
                if attempt == 0:
                    continue
                warnings.append(f"LLM 输出计划校验未通过（{exc}），已自动切换为标准肺结节科研流水线。")

    fallback = _deterministic_default_plan(intent, registry)
    return ToolResult(
        ok=True,
        message="已生成标准肺结节定量科研分析计划，请主研究者（PI）勾选确认模型后执行（HITL-2）。",
        data={
            "plan": fallback.model_dump(),
            "available_models": list(registry.values()),
            "latency_ms": 0,
            "schema_valid": True,
        },
        warnings=warnings,
    )


def parse_incremental_recompute_query(query: str) -> ToolResult:
    """Parse follow-up filter conditions deterministically so stats_engine reuses feature cache (0 GPU)."""
    q = (query or "").strip()
    if not q:
        return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message="请输入追问筛选条件。")

    comp = check_non_diagnostic_compliance(q)
    if not comp.ok:
        return comp

    # Detect model change request -> cannot hit feature cache
    if any(k in q for k in ("换模型", "更换模型", "换分割", "重新分割", "改用另一个模型")):
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_CACHE_MISS_MODEL_CHANGE,
            message="该修改涉及更换影像模型或分割参数，无法命中现有特征缓存，请返回 M3 解锁模型版本锁并重新执行 GPU 推理。",
        )

    filters: dict[str, Any] = {}
    # Parse lower-bound slice thickness: e.g. "不要薄层小于 1.0mm" or "层厚 >= 1.0mm"
    m_min_thick = re.search(
        r"(?:不要(?:薄层)?|剔除|排除).{0,6}(?:小于|<)\s*(\d+(?:\.\d+)?)\s*mm|层厚\s*(?:>=|>|大于等于)\s*(\d+(?:\.\d+)?)\s*mm",
        q,
        flags=re.IGNORECASE,
    )
    if m_min_thick:
        val_str = m_min_thick.group(1) or m_min_thick.group(2)
        if not re.search(r"(?:剔除|排除)\s*层厚\s*(?:>|>=)", q, flags=re.IGNORECASE):
            filters["min_slice_thickness_mm"] = float(val_str)

    # Parse upper-bound slice thickness: e.g. "剔除层厚 > 2mm" or "层厚 <= 1.5mm"
    m_max_thick = re.search(
        r"(?:剔除|排除).{0,6}层厚\s*(?:>|>=|大于|超过)\s*(\d+(?:\.\d+)?)\s*mm|(?<!不要)(?<!剔除)(?<!排除)(?<!不要薄层)层厚\s*(?:<=|小于等于|<|小于)\s*(\d+(?:\.\d+)?)\s*mm",
        q,
        flags=re.IGNORECASE,
    )
    if m_max_thick and not (m_min_thick and re.search(r"(?:不要|剔除|排除).{0,6}(?:小于|<)\s*\d+(?:\.\d+)?\s*mm", q, flags=re.IGNORECASE)):
        val_str = m_max_thick.group(1) or m_max_thick.group(2)
        filters["max_slice_thickness_mm"] = float(val_str)

    # Parse manufacturer include/exclude filters
    mfr_aliases = {
        "SIEMENS": ("siemens", "西门子"),
        "GE": ("ge", "通用"),
        "PHILIPS": ("philips", "飞利浦"),
        "TOSHIBA": ("toshiba", "东芝"),
        "CANON": ("canon", "佳能"),
        "UIH": ("uih", "联影"),
    }
    for mfr, aliases in mfr_aliases.items():
        alias_pat = "|".join(re.escape(a) for a in aliases)
        neg_pat = rf"(?:剔除|排除|不要|别用|去掉|不看|不含).{{0,8}}\b(?:{alias_pat})\b"
        if re.search(neg_pat, q, flags=re.IGNORECASE) or re.search(
            rf"(?:剔除|排除|不要|别用|去掉|不看|不含).{{0,8}}(?:{alias_pat})", q, flags=re.IGNORECASE
        ):
            filters.setdefault("exclude_manufacturer", []).append(mfr)
        elif re.search(rf"(?<![A-Za-z])(?:{alias_pat})(?![A-Za-z])", q, flags=re.IGNORECASE):
            filters.setdefault("manufacturer", []).append(mfr)

    # Parse lobe include/exclude filters
    lobe_aliases = {
        "RUL": ("RUL", "右上叶"),
        "RML": ("RML", "右中叶"),
        "RLL": ("RLL", "右下叶"),
        "LUL": ("LUL", "左上叶"),
        "LLL": ("LLL", "左下叶"),
    }
    for code, aliases in lobe_aliases.items():
        alias_pat = "|".join(re.escape(a) for a in aliases)
        if re.search(rf"(?:剔除|排除|不要|别用|去掉|不看|不含).{{0,8}}(?:{alias_pat})", q, flags=re.IGNORECASE):
            filters.setdefault("exclude_lobe_label", []).append(code)
        elif any(a.lower() in q.lower() for a in aliases):
            filters.setdefault("lobe_label", []).append(code)

    # Parse volume filter: e.g. "体积 >= 100"
    m_vol = re.search(r"体积\s*(?:>|>=|大于)\s*(\d+(?:\.\d+)?)", q)
    if m_vol:
        filters["min_volume_mm3"] = float(m_vol.group(1))

    return ToolResult(
        ok=True,
        message="已解析增量重算筛选条件，将 100% 复用特征缓存（0 次 GPU 推理）。",
        data={"filters": filters, "cache_reusable": True},
    )
