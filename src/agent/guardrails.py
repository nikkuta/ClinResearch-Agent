"""Non-diagnostic compliance guardrails, zero-numeric-hallucination verifier, PII sanitizer, and schema validator."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from src.core.contracts import NON_DIAGNOSTIC_DISCLAIMER, ErrorCode, ToolResult

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GUARDRAILS_PATH = REPO_ROOT / "configs" / "guardrails.yaml"

_EXTRA_DIAGNOSTIC_PATTERNS = [
    r"诊断为",
    r"考虑.{0,4}(肺癌|恶性肿瘤|癌)",
    r"高度怀疑恶性",
    r"建议(尽快)?(手术|切除|活检|穿刺|化疗|放疗|靶向治疗)",
    r"(?:应该|需要|应尽快).{0,8}(?:手术|楔形切除|肺叶切除|切除|活检|穿刺|化疗|放疗|靶向治疗)",
    r"(?:化疗|放疗|靶向治疗).{0,6}(?:推荐|方案|顺序|建议)",
    r"恶性概率",
    r"良恶性",
    r"确诊",
    r"临床诊断",
    r"抗肿瘤治疗",
]

_PII_KEYS = {
    "raw_patient_id",
    "patient_name",
    "patientname",
    "patient_birth_date",
    "patientbirthdate",
    "institution_name",
    "institutionname",
    "patient_address",
    "patient_phone",
    "source_path",
    "batch_dir",
    "csv_path",
}


def load_forbidden_terms(config_path: Path | str = DEFAULT_GUARDRAILS_PATH) -> list[str]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return list(cfg.get("non_diagnostic_guardrails", {}).get("forbidden_terms", []))


def check_non_diagnostic_compliance(text: str, config_path: Path | str = DEFAULT_GUARDRAILS_PATH) -> ToolResult:
    """Block any clinical diagnosis, malignancy determination, or treatment recommendation."""
    # Exclude the fixed official disclaimer sentence so it never self-triggers
    cleaned_text = text.replace(NON_DIAGNOSTIC_DISCLAIMER, "")
    cleaned_text = re.sub(
        r"不提供(?:任何)?(?:临床诊断|良恶性(?:定性|判断)|治疗(?:或手术)?建议)(?:[、，,与或]*(?:临床诊断|良恶性(?:定性|判断)|治疗(?:或手术)?建议))*",
        "",
        cleaned_text,
    )
    terms = load_forbidden_terms(config_path)
    matched: list[str] = []
    for term in terms:
        if term and term in cleaned_text:
            matched.append(term)
    for pat in _EXTRA_DIAGNOSTIC_PATTERNS:
        m = re.search(pat, cleaned_text)
        if m and m.group(0) not in matched:
            matched.append(m.group(0))

    if matched:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NON_DIAGNOSTIC_VIOLATION,
            message="检测到非诊断合规红线词，已阻断输出临床诊断、良恶性定性或治疗建议。",
            data={"matched_terms": matched},
        )
    return ToolResult(ok=True, message="非诊断合规校验通过。", data={"matched_terms": []})


def _collect_allowed_numbers(obj: Any, acc: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.add(float(obj))
        acc.add(round(float(obj), 4))
        acc.add(round(float(obj), 3))
        acc.add(round(float(obj), 2))
        acc.add(round(float(obj), 1))
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_allowed_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_allowed_numbers(v, acc)


def verify_numeric_consistency(text: str, deterministic_facts: dict[str, Any]) -> ToolResult:
    """Verify every numeric value mentioned in LLM text matches the deterministic tool output (zero hallucination)."""
    allowed: set[float] = {0.0, 0.05, 1.0, 5.0, 100.0, 300.0, 600.0}  # standard alpha=0.05, min_n=5, dpi constants
    _collect_allowed_numbers(deterministic_facts, allowed)

    # Extract numbers (skipping identifiers like SUBJ_001, ROI_01, Table 1, Figure 2, Fig 1, v1.0, GroupKFold-5)
    cleaned = re.sub(r"\b(?:SUBJ|ROI|COH|BAT|STAT|Table|Figure|Fig|v|GroupKFold)[_-]?\d+(?:\.\d+)?\b", "", text)
    raw_matches = re.findall(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?%?", cleaned)

    unmatched: list[str] = []
    for token in raw_matches:
        is_pct = token.endswith("%")
        num_str = token[:-1] if is_pct else token
        try:
            val = float(num_str)
        except ValueError:
            continue

        def _matches_ref(v: float, ref: float) -> bool:
            if ref == 0.0:
                return v == 0.0
            tol = 1e-4 if abs(ref) < 1.0 else max(1e-3, abs(ref) * 0.005)
            return abs(v - ref) <= tol

        ok_match = any(_matches_ref(val, ref) for ref in allowed)
        if not ok_match and is_pct:
            ok_match = any(_matches_ref(val / 100.0, ref) for ref in allowed)
        if not ok_match:
            unmatched.append(token)

    if unmatched:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NUMERIC_HALLUCINATION_BLOCKED,
            message=f"检测到文本数值与确定性工具输出不一致（疑似数值幻觉）: {unmatched}。",
            data={"unmatched_numbers": unmatched},
        )
    return ToolResult(ok=True, message="数值一致性校验通过（零数值幻觉）。", data={"unmatched_numbers": []})


def extract_numeric_tokens(text: str) -> list[str]:
    """Extract normalized numeric tokens from text, skipping standard identifiers."""
    cleaned = re.sub(r"\b(?:SUBJ|ROI|COH|BAT|STAT|Table|Figure|Fig|v|GroupKFold)[_-]?\d+(?:\.\d+)?\b", "", text)
    raw_matches = re.findall(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?%?", cleaned)
    normalized: list[str] = []
    for token in raw_matches:
        is_pct = token.endswith("%")
        num_str = token[:-1] if is_pct else token
        try:
            val = float(num_str)
        except ValueError:
            continue
        # Canonical string preserving significant decimal precision
        if val == int(val):
            canon = f"{int(val)}"
        else:
            canon = f"{val:g}"
        normalized.append(f"{canon}%" if is_pct else canon)
    return normalized


def verify_numeric_multiset_preserved(original_text: str, candidate_text: str) -> ToolResult:
    """Ensure candidate text neither adds, alters, nor drops any numeric token from original_text."""
    from collections import Counter

    orig_counter = Counter(extract_numeric_tokens(original_text))
    cand_counter = Counter(extract_numeric_tokens(candidate_text))

    missing = list((orig_counter - cand_counter).elements())
    added = list((cand_counter - orig_counter).elements())

    if missing or added:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NUMERIC_HALLUCINATION_BLOCKED,
            message=f"检测到润色文本数字多重集与原稿不一致（缺失: {missing}，新增/篡改: {added}）。",
            data={"missing_numbers": missing, "added_numbers": added},
        )
    return ToolResult(
        ok=True,
        message="数字多重集完全一致校验通过。",
        data={"missing_numbers": [], "added_numbers": []},
    )


def sanitize_context_for_llm(payload: Any) -> Any:
    """Recursively strip any raw PII keys before sending context to any LLM."""
    if isinstance(payload, dict):
        return {
            k: sanitize_context_for_llm(v)
            for k, v in payload.items()
            if k.strip().lower() not in _PII_KEYS
        }
    if isinstance(payload, list):
        return [sanitize_context_for_llm(x) for x in payload]
    return payload


def build_safe_stats_summary(stats_result: dict[str, Any]) -> str:
    """Deterministic zero-hallucination, non-diagnostic objective summary fallback."""
    n_pat = stats_result.get("n_patients", 0)
    n_feat = stats_result.get("n_features_tested", 0)
    n_sig = stats_result.get("n_fdr_significant", 0)
    fdr = stats_result.get("fdr_method", "Benjamini-Hochberg FDR")
    auc = stats_result.get("patient_cv_auc")
    groups = stats_result.get("group_patient_counts", {})
    tags = " ".join(stats_result.get("audit_tags", []))

    top_lines = []
    for t in stats_result.get("group_tests", [])[:3]:
        top_lines.append(
            f"- {t['feature']}: {t['test_used']}, p_raw={t['p_raw']:.4f}, p_fdr={t['p_fdr']:.4f}"
        )

    parts = [
        f"本次确定性定量统计共纳入 {n_pat} 例脱敏患者（分组分布: {groups}），共检验 {n_feat} 项影像组学特征。",
        f"经 {fdr} 多重比较校正后，共有 {n_sig} 项特征达到校正显著性阈值（p_fdr < 0.05）。",
    ]
    if auc is not None:
        parts.append(f"患者级防泄露交叉验证（{stats_result.get('cv_strategy')}）AUC 为 {auc:.4f}。")
    if top_lines:
        parts.append("前列特征检验结果：\n" + "\n".join(top_lines))
    if tags:
        parts.append(f"审计标记：{tags}")
    parts.append(f"免责声明：{NON_DIAGNOSTIC_DISCLAIMER}")
    return "\n".join(parts)
