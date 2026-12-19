"""Deterministic statistical engine: normality/variance pre-tests, BH-FDR, patient-level GroupKFold, Table 1, and 300/600dpi plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.contracts import (
    FORCED_OVERRIDE_TAG,
    NON_DIAGNOSTIC_DISCLAIMER,
    ErrorCode,
    ForceOverrideRequest,
    ToolResult,
    UserRole,
)


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Deterministic Benjamini-Hochberg FDR adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_vals = [1.0] * m
    prev_q = 1.0
    for rank_rev in range(m, 0, -1):
        orig_idx, p = indexed[rank_rev - 1]
        q = min(prev_q, p * m / float(rank_rev))
        q = max(0.0, min(1.0, q))
        q_vals[orig_idx] = q
        prev_q = q
    return q_vals


def _apply_filters(df: pd.DataFrame, filters: dict[str, Any] | None) -> pd.DataFrame:
    if not filters:
        return df
    out = df.copy()
    if "min_slice_thickness_mm" in filters and "slice_thickness_mm" in out.columns:
        out = out[out["slice_thickness_mm"].astype(float) >= float(filters["min_slice_thickness_mm"])]
    if "max_slice_thickness_mm" in filters and "slice_thickness_mm" in out.columns:
        out = out[out["slice_thickness_mm"].astype(float) <= float(filters["max_slice_thickness_mm"])]
    if "manufacturer" in filters and "manufacturer" in out.columns:
        allowed = filters["manufacturer"]
        if isinstance(allowed, str):
            allowed = [allowed]
        allowed_upper = {str(x).strip().upper() for x in allowed}
        out = out[out["manufacturer"].astype(str).str.strip().str.upper().isin(allowed_upper)]
    if "exclude_manufacturer" in filters and "manufacturer" in out.columns:
        excluded = filters["exclude_manufacturer"]
        if isinstance(excluded, str):
            excluded = [excluded]
        excluded_upper = {str(x).strip().upper() for x in excluded}
        out = out[~out["manufacturer"].astype(str).str.strip().str.upper().isin(excluded_upper)]
    if "lobe_label" in filters and "lobe_label" in out.columns:
        allowed_lobes = filters["lobe_label"]
        if isinstance(allowed_lobes, str):
            allowed_lobes = [allowed_lobes]
        out = out[out["lobe_label"].isin(allowed_lobes)]
    if "exclude_lobe_label" in filters and "lobe_label" in out.columns:
        excluded_lobes = filters["exclude_lobe_label"]
        if isinstance(excluded_lobes, str):
            excluded_lobes = [excluded_lobes]
        out = out[~out["lobe_label"].isin(excluded_lobes)]
    if "min_volume_mm3" in filters and "feat_volume_mm3" in out.columns:
        out = out[out["feat_volume_mm3"].astype(float) >= float(filters["min_volume_mm3"])]
    if "max_volume_mm3" in filters and "feat_volume_mm3" in out.columns:
        out = out[out["feat_volume_mm3"].astype(float) <= float(filters["max_volume_mm3"])]
    return out


def _aggregate_target_nodule(df: pd.DataFrame, policy: str = "user_selected") -> pd.DataFrame:
    """Enforce strict 1-Patient-1-Row aggregation when a patient has multiple approved nodules."""
    if "patient_hash" not in df.columns:
        df = df.copy()
        df["patient_hash"] = df["pseudo_id"]
    if df["patient_hash"].nunique() == len(df):
        return df

    work = df.copy()
    if "is_target_nodule" not in work.columns:
        work["is_target_nodule"] = False
    vol_col = "feat_volume_mm3" if "feat_volume_mm3" in work.columns else None

    if policy == "user_selected":
        sort_cols = ["is_target_nodule"] + ([vol_col] if vol_col else [])
        work = work.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
    elif vol_col:
        work = work.sort_values(by=[vol_col], ascending=[False])
    return work.drop_duplicates(subset=["patient_hash"], keep="first").reset_index(drop=True)


def run_stats_and_plots(
    *,
    feature_parquet_path: str | Path,
    output_dir: str | Path,
    group_col: str | None = "clinical_group",
    analysis_mode: str = "group_compare",  # "descriptive" | "group_compare"
    target_nodule_policy: str = "user_selected",  # "user_selected" | "largest_volume"
    filters: dict[str, Any] | None = None,
    force_override: ForceOverrideRequest | None = None,
    operator_role: UserRole | str = UserRole.PI,
    min_group_size: int = 5,
    dpi: int = 300,
) -> ToolResult:
    """Execute deterministic descriptive or group-comparison stats, BH-FDR, GroupKFold, Table 1, and plots."""
    pq_path = Path(feature_parquet_path)
    if not pq_path.exists():
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message="特征缓存 Parquet 文件不存在。",
        )

    df = pd.read_parquet(pq_path)
    if "active" in df.columns:
        df = df[df["active"] == True].copy()  # noqa: E712

    df = _apply_filters(df, filters)
    if df.empty:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_SAMPLE_SIZE_TOO_SMALL,
            message="筛选后无有效病例可供统计分析。",
        )

    if "patient_hash" not in df.columns:
        df["patient_hash"] = df["pseudo_id"]

    # Multi-nodule patient-level aggregation (1-Patient-1-Row)
    df = _aggregate_target_nodule(df, policy=target_nodule_policy)
    feature_cols = [c for c in df.columns if c.startswith("feat_") and pd.api.types.is_numeric_dtype(df[c])]
    if not feature_cols:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_RADIOMICS_FAILED,
            message="未发现可用的数值型组学特征列。",
        )

    safe_dpi = 600 if int(dpi) >= 600 else 300
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Mode 1: Descriptive baseline analysis (works even without clinical group_col!)
    if analysis_mode == "descriptive" or not group_col:
        desc_rows: list[dict[str, Any]] = []
        for feat in feature_cols:
            arr = df[feat].dropna().to_numpy(dtype=np.float64)
            if len(arr) == 0:
                continue
            q25, q50, q75 = np.percentile(arr, [25, 50, 75])
            desc_rows.append(
                {
                    "feature": feat,
                    "n": int(len(arr)),
                    "mean": round(float(np.mean(arr)), 4),
                    "sd": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
                    "median": round(float(q50), 4),
                    "iqr_q25": round(float(q25), 4),
                    "iqr_q75": round(float(q75), 4),
                    "min": round(float(np.min(arr)), 4),
                    "max": round(float(np.max(arr)), 4),
                }
            )
        table1_path = out_dir / "table1_baseline.csv"
        pd.DataFrame(desc_rows).to_csv(table1_path, index=False, encoding="utf-8-sig")

        top_feat = feature_cols[0]
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.hist(df[top_feat].dropna().to_numpy(), bins=min(15, max(5, len(df) // 2)), color="#0f766e", alpha=0.8)
        ax.set_xlabel(top_feat)
        ax.set_ylabel("Patient Count")
        ax.set_title(f"Descriptive Distribution: {top_feat} (N={len(df)})", fontsize=10)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        dist_path = fig_dir / f"descriptive_dist_{safe_dpi}dpi.png"
        fig.savefig(dist_path, dpi=safe_dpi)
        plt.close(fig)

        payload = {
            "analysis_mode": "descriptive",
            "target_nodule_policy": target_nodule_policy,
            "n_cases": int(len(df)),
            "n_patients": int(df["patient_hash"].nunique()),
            "group_patient_counts": {"ALL": int(df["patient_hash"].nunique())},
            "filters": filters or {},
            "fdr_method": "N/A (descriptive)",
            "cv_strategy": "N/A (descriptive)",
            "patient_cv_auc": None,
            "n_features_tested": len(desc_rows),
            "n_fdr_significant": 0,
            "descriptive_summary": desc_rows,
            "normality_tests": {},
            "group_tests": [],
            "table1_path": str(table1_path),
            "figure_paths": [str(dist_path)],
            "dpi": safe_dpi,
            "force_override": ForceOverrideRequest().model_dump(),
            "audit_tags": [],
            "non_diagnostic_disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        }
        stats_json_path = out_dir / "stats_results.json"
        stats_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        payload["stats_json_path"] = str(stats_json_path)
        return ToolResult(
            ok=True,
            message=f"探索性基线定量统计完成：共纳入 {payload['n_patients']} 例患者（策略: {target_nodule_policy}），输出 {len(desc_rows)} 项特征分布。",
            data=payload,
        )

    if group_col not in df.columns or df[group_col].isna().all():
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_MISSING_GROUP_LABEL,
            message=f"特征表缺少有效分组列 `{group_col}`（若无临床分组表，可切换为 descriptive 探索模式）。",
        )

    df = df.dropna(subset=[group_col]).copy()
    df[group_col] = df[group_col].astype(str).str.strip()

    # Validate force_override protocol & RBAC
    override = force_override or ForceOverrideRequest()
    audit_tags: list[str] = []
    if override.enabled:
        if UserRole(operator_role) != UserRole.PI:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_PERMISSION_DENIED,
                message="统计学强制覆盖仅允许主研究者（PI）签批执行。",
            )
        if not override.confirmed_by_pi or not override.reason.strip():
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_STAT_ASSUMPTION_VIOLATED,
                message="强制覆盖统计学方法必须由 PI 勾选风险确认并填写方法学理由。",
            )
        audit_tags.append(FORCED_OVERRIDE_TAG)

    # Ensure each patient belongs to a single group
    patient_groups = df.groupby("patient_hash")[group_col].nunique()
    if (patient_groups > 1).any():
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED,
            message="检测到同一患者存在多个冲突分组标签，已阻断统计以防患者级数据泄露。",
        )

    unique_groups = sorted(df[group_col].unique().tolist())
    if len(unique_groups) < 2:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_MISSING_GROUP_LABEL,
            message=f"当前仅存在 {len(unique_groups)} 个分组，无法执行组间比较。",
        )

    group_patient_counts = {
        g: int(df[df[group_col] == g]["patient_hash"].nunique()) for g in unique_groups
    }
    too_small = {g: n for g, n in group_patient_counts.items() if n < min_group_size}
    if too_small:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_SAMPLE_SIZE_TOO_SMALL,
            message=f"分组样本量不足（最低要求每组 ≥ {min_group_size} 例患者）：{group_patient_counts}。",
            data={"group_patient_counts": group_patient_counts},
        )

    normality_tests: dict[str, dict[str, Any]] = {}
    group_tests: list[dict[str, Any]] = []
    table1_rows: list[dict[str, Any]] = []

    for feat in feature_cols:
        samples = [df[df[group_col] == g][feat].dropna().to_numpy(dtype=np.float64) for g in unique_groups]
        shapiro_ps: dict[str, float] = {}
        is_normal_all = True
        for g, arr in zip(unique_groups, samples):
            if len(arr) >= 3 and np.std(arr) > 1e-12:
                _, sp = stats.shapiro(arr)
                shapiro_ps[g] = round(float(sp), 6)
                if sp < 0.05:
                    is_normal_all = False
            else:
                shapiro_ps[g] = 0.0
                is_normal_all = False

        if all(len(a) >= 2 for a in samples) and any(np.std(a) > 1e-12 for a in samples):
            _, lev_p = stats.levene(*samples)
            equal_var = bool(lev_p >= 0.05)
        else:
            lev_p = 1.0
            equal_var = True

        normality_tests[feat] = {
            "shapiro_p_by_group": shapiro_ps,
            "is_normal": is_normal_all,
            "levene_p": round(float(lev_p), 6),
            "equal_var": equal_var,
        }

        # Select test (or apply PI force_override)
        if len(unique_groups) == 2:
            a, b = samples[0], samples[1]
            if override.enabled and override.forced_test == "student_t":
                stat_val, p_raw = stats.ttest_ind(a, b, equal_var=True)
                test_used = f"Student t-test {FORCED_OVERRIDE_TAG}"
            elif override.enabled and override.forced_test == "mann_whitney":
                stat_val, p_raw = stats.mannwhitneyu(a, b, alternative="two-sided")
                test_used = f"Mann-Whitney U {FORCED_OVERRIDE_TAG}"
            elif is_normal_all:
                stat_val, p_raw = stats.ttest_ind(a, b, equal_var=equal_var)
                test_used = "Student t-test" if equal_var else "Welch t-test"
            else:
                stat_val, p_raw = stats.mannwhitneyu(a, b, alternative="two-sided")
                test_used = "Mann-Whitney U"
        else:
            stat_val, p_raw = stats.kruskal(*samples)
            test_used = "Kruskal-Wallis"

        p_raw_f = float(1.0 if np.isnan(p_raw) else p_raw)
        stat_f = float(0.0 if np.isnan(stat_val) else stat_val)

        group_tests.append(
            {
                "feature": feat,
                "test_used": test_used,
                "statistic": round(stat_f, 4),
                "p_raw": round(p_raw_f, 6),
                "p_fdr": round(p_raw_f, 6),  # populated below
                "significant_fdr": False,
            }
        )

        row_t1: dict[str, Any] = {"feature": feat, "test_used": test_used}
        for g, arr in zip(unique_groups, samples):
            if is_normal_all:
                row_t1[f"{g} (mean±sd)"] = f"{np.mean(arr):.2f} ± {np.std(arr, ddof=1):.2f}"
            else:
                q25, q50, q75 = np.percentile(arr, [25, 50, 75])
                row_t1[f"{g} (median [IQR])"] = f"{q50:.2f} [{q25:.2f}, {q75:.2f}]"
        table1_rows.append(row_t1)

    # Mandatory BH-FDR unless PI explicitly forced disable_fdr
    raw_ps = [t["p_raw"] for t in group_tests]
    if override.enabled and override.disable_fdr:
        fdr_ps = raw_ps
        fdr_method = f"DISABLED {FORCED_OVERRIDE_TAG}"
    else:
        fdr_ps = _benjamini_hochberg(raw_ps)
        fdr_method = "Benjamini-Hochberg FDR"

    for t, q, t1 in zip(group_tests, fdr_ps, table1_rows):
        t["p_fdr"] = round(float(q), 6)
        t["significant_fdr"] = bool(q < 0.05)
        t1["p_raw"] = t["p_raw"]
        t1["p_fdr"] = t["p_fdr"]

    group_tests.sort(key=lambda x: x["p_fdr"])

    # Patient-level GroupKFold CV (binary classification)
    patient_cv_auc: float | None = None
    roc_data: tuple[np.ndarray, np.ndarray] | None = None
    cv_strategy = "GroupKFold (patient_hash)"

    if len(unique_groups) == 2:
        n_patients = int(df["patient_hash"].nunique())
        n_splits = min(5, min(group_patient_counts.values()), n_patients)
        if n_splits >= 2:
            X = df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
            y = (df[group_col] == unique_groups[1]).astype(int).to_numpy()
            groups = df["patient_hash"].to_numpy()

            gkf = GroupKFold(n_splits=n_splits)
            oof_probs = np.zeros(len(df), dtype=np.float64)
            oof_valid = np.zeros(len(df), dtype=bool)

            for tr_idx, te_idx in gkf.split(X, y, groups):
                # Hard runtime patient-level leakage guard
                if not set(groups[tr_idx]).isdisjoint(set(groups[te_idx])):
                    return ToolResult(
                        ok=False,
                        error_code=ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED,
                        message="交叉验证检测到同一患者同时出现在训练集与验证集，已中止评估。",
                    )
                if len(np.unique(y[tr_idx])) < 2:
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
                clf.fit(X[tr_idx], y[tr_idx])
                oof_probs[te_idx] = clf.predict_proba(X[te_idx])[:, 1]
                oof_valid[te_idx] = True

            if np.all(oof_valid) and len(np.unique(y)) == 2:
                patient_cv_auc = round(float(roc_auc_score(y, oof_probs)), 4)
                fpr, tpr, _ = roc_curve(y, oof_probs)
                roc_data = (fpr, tpr)
                cv_strategy = f"GroupKFold-{n_splits} (patient_hash)"

    # Export Table 1 CSV, JSON, and 300/600 dpi publication figures
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    table1_path = out_dir / "table1_baseline.csv"
    pd.DataFrame(table1_rows).to_csv(table1_path, index=False, encoding="utf-8-sig")

    figure_paths: list[str] = []
    safe_dpi = 600 if int(dpi) >= 600 else 300

    # Figure 1: Patient-level GroupKFold ROC Curve
    if roc_data is not None and patient_cv_auc is not None:
        fpr, tpr = roc_data
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(fpr, tpr, color="#0f766e", lw=2.0, label=f"Patient-level CV AUC = {patient_cv_auc:.3f}")
        ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle="--")
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        title = f"Quantitative Radiomics ROC ({cv_strategy})"
        if audit_tags:
            title += " [PI Force Override]"
        ax.set_title(title, fontsize=10)
        ax.legend(loc="lower right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        roc_path = fig_dir / f"roc_curve_{safe_dpi}dpi.png"
        fig.savefig(roc_path, dpi=safe_dpi)
        plt.close(fig)
        figure_paths.append(str(roc_path))

    # Figure 2: Top Feature Boxplot
    top_feat = group_tests[0]["feature"]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    box_data = [df[df[group_col] == g][top_feat].dropna().to_numpy() for g in unique_groups]
    ax.boxplot(box_data, tick_labels=unique_groups, patch_artist=True)
    ax.set_ylabel(top_feat)
    ax.set_title(
        f"{top_feat} (p_raw={group_tests[0]['p_raw']:.4f}, p_fdr={group_tests[0]['p_fdr']:.4f})",
        fontsize=10,
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    box_path = fig_dir / f"top_feature_boxplot_{safe_dpi}dpi.png"
    fig.savefig(box_path, dpi=safe_dpi)
    plt.close(fig)
    figure_paths.append(str(box_path))

    n_sig = sum(1 for t in group_tests if t["significant_fdr"])
    result_payload = {
        "analysis_mode": "group_compare",
        "target_nodule_policy": target_nodule_policy,
        "n_cases": int(len(df)),
        "n_patients": int(df["patient_hash"].nunique()),
        "group_patient_counts": group_patient_counts,
        "filters": filters or {},
        "fdr_method": fdr_method,
        "cv_strategy": cv_strategy,
        "patient_cv_auc": patient_cv_auc,
        "n_features_tested": len(group_tests),
        "n_fdr_significant": n_sig,
        "normality_tests": normality_tests,
        "group_tests": group_tests,
        "table1_path": str(table1_path),
        "figure_paths": figure_paths,
        "dpi": safe_dpi,
        "force_override": override.model_dump(),
        "audit_tags": audit_tags,
        "non_diagnostic_disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }

    stats_json_path = out_dir / "stats_results.json"
    stats_json_path.write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    result_payload["stats_json_path"] = str(stats_json_path)

    return ToolResult(
        ok=True,
        message=f"确定性统计与 {safe_dpi}dpi 出图完成：共纳入 {result_payload['n_patients']} 例患者，{n_sig}/{len(group_tests)} 项特征经 {fdr_method} 显著。",
        data=result_payload,
    )
