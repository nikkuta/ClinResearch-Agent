"""Deterministic Publication-Grade Research Modeling & Survival Suite (v1.2, Pure CPU).

Capabilities (strictly patient-level, INTERNAL_TRAIN vs EXTERNAL_TEST isolated):
1. LASSO feature selection (patient-level CV lambda_min & lambda_1se, Rad-score, path & coef plots)
2. Clinical vs Radiomics vs Combined ROC comparison + Sun & Xu (2014) Fast DeLong test
3. Calibration Curve (Brier Score + Hosmer-Lemeshow) & Decision Curve Analysis (DCA, non-diagnostic)
4. Survival Analysis via lifelines (Kaplan-Meier + Risk Table + Log-rank + Cox PH + Schoenfeld PH test)
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import logrank_test, proportional_hazard_test
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.contracts import BatchRole, ErrorCode, NON_DIAGNOSTIC_DISCLAIMER, ToolResult
from src.core.security import get_or_create_desensitize_salt
from src.tools.stats_engine import _aggregate_target_nodule, _apply_filters


# ---------------------------------------------------------------------------
# Fast DeLong (Sun & Xu 2014) for Paired ROC AUC 95% CI and Two-Sided p-value
# ---------------------------------------------------------------------------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute DeLong AUCs and covariance matrix.

    preds_sorted: shape (n_models, n_samples), where first m columns are positive class
    and remaining n = n_samples - m columns are negative class.
    """
    n_models, total = preds_sorted.shape
    n = total - m
    pos_preds = preds_sorted[:, :m]
    neg_preds = preds_sorted[:, m:]

    tx = np.empty((n_models, m), dtype=np.float64)
    ty = np.empty((n_models, n), dtype=np.float64)
    tz = np.empty((n_models, total), dtype=np.float64)
    for r in range(n_models):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(preds_sorted[r])

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01) if n_models > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.cov(v10) if n_models > 1 else np.array([[np.var(v10, ddof=1)]])
    if sx.ndim == 0:
        sx = np.array([[float(sx)]])
    if sy.ndim == 0:
        sy = np.array([[float(sy)]])
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_auc_ci(y_true: np.ndarray, y_score: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    pos_mask = y == 1
    m = int(np.sum(pos_mask))
    n = int(len(y) - m)
    if m < 2 or n < 2:
        auc = float(roc_auc_score(y, s)) if m >= 1 and n >= 1 else 0.5
        return {"auc": round(auc, 4), "ci_low": round(auc, 4), "ci_high": round(auc, 4), "se": 0.0}
    ordered = np.concatenate([s[pos_mask], s[~pos_mask]])[None, :]
    aucs, cov = _fast_delong(ordered, m)
    auc = float(aucs[0])
    var = max(0.0, float(cov[0, 0]))
    se = float(np.sqrt(var))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_l = float(np.clip(auc - z_crit * se, 0.0, 1.0))
    ci_h = float(np.clip(auc + z_crit * se, 0.0, 1.0))
    return {"auc": round(auc, 4), "ci_low": round(ci_l, 4), "ci_high": round(ci_h, 4), "se": round(se, 4)}


def delong_roc_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict[str, float]:
    """Paired two-sided DeLong test comparing AUC(score_a) vs AUC(score_b)."""
    y = np.asarray(y_true, dtype=np.int32)
    a = np.asarray(score_a, dtype=np.float64)
    b = np.asarray(score_b, dtype=np.float64)
    pos_mask = y == 1
    m = int(np.sum(pos_mask))
    n = int(len(y) - m)
    if m < 2 or n < 2:
        return {"auc_a": 0.5, "auc_b": 0.5, "delta_auc": 0.0, "z_score": 0.0, "p_value": 1.0}
    ordered = np.vstack([np.concatenate([a[pos_mask], a[~pos_mask]]), np.concatenate([b[pos_mask], b[~pos_mask]])])
    aucs, cov = _fast_delong(ordered, m)
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-12:
        z_stat, p_val = 0.0, 1.0
    else:
        z_stat = diff / float(np.sqrt(var_diff))
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "delta_auc": round(diff, 4),
        "z_score": round(float(z_stat), 4),
        "p_value": round(float(p_val), 6),
    }


# ---------------------------------------------------------------------------
# Calibration (Hosmer-Lemeshow) & Decision Curve Analysis (DCA)
# ---------------------------------------------------------------------------
def _hosmer_lemeshow_test(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> dict[str, float | None]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if len(y) < max(10, n_bins * 2):
        return {"chi2": None, "df": None, "p_value": None}
    try:
        bins = pd.qcut(p, q=n_bins, duplicates="drop")
    except Exception:
        return {"chi2": None, "df": None, "p_value": None}
    df_hl = pd.DataFrame({"y": y, "p": p, "bin": bins})
    grouped = df_hl.groupby("bin", observed=True)
    if grouped.ngroups < 3:
        return {"chi2": None, "df": None, "p_value": None}
    chi2 = 0.0
    for _, g in grouped:
        n_g = len(g)
        obs_1 = float(g["y"].sum())
        exp_1 = float(g["p"].sum())
        obs_0 = n_g - obs_1
        exp_0 = n_g - exp_1
        if exp_1 > 1e-6:
            chi2 += ((obs_1 - exp_1) ** 2) / exp_1
        if exp_0 > 1e-6:
            chi2 += ((obs_0 - exp_0) ** 2) / exp_0
    dof = max(1, grouped.ngroups - 2)
    p_val = float(stats.chi2.sf(chi2, dof))
    return {"chi2": round(float(chi2), 4), "df": int(dof), "p_value": round(p_val, 6)}


def compute_dca_curves(
    y_true: np.ndarray, model_probs: dict[str, np.ndarray], thresholds: np.ndarray | None = None
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    n = float(len(y))
    pts = thresholds if thresholds is not None else np.linspace(0.05, 0.95, 91)
    prevalence = float(np.mean(y))
    treat_all = prevalence - (1.0 - prevalence) * (pts / (1.0 - pts))
    treat_none = np.zeros_like(pts)

    curves: dict[str, list[float]] = {
        "All-Positive Reference": [round(float(v), 5) for v in treat_all],
        "None Reference": [round(float(v), 5) for v in treat_none],
    }
    for name, prob in model_probs.items():
        p = np.asarray(prob, dtype=np.float64)
        nb_list: list[float] = []
        for pt in pts:
            pred = p >= pt
            tp = float(np.sum(pred & (y == 1)))
            fp = float(np.sum(pred & (y == 0)))
            nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
            nb_list.append(round(float(nb), 5))
        curves[name] = nb_list

    return {"thresholds": [round(float(t), 4) for t in pts], "net_benefit": curves}


# ---------------------------------------------------------------------------
# Helpers for Clinical CSV Merge, Preprocessing, and CV Splits
# ---------------------------------------------------------------------------
def _merge_clinical_table(
    df: pd.DataFrame,
    clinical_csv_path: str | Path | None,
    patient_id_col: str = "PatientID",
    desensitize_salt: str = "",
) -> pd.DataFrame:
    if not clinical_csv_path or not Path(clinical_csv_path).exists():
        return df
    cdf = pd.read_csv(clinical_csv_path)
    if patient_id_col not in cdf.columns:
        return df
    salt = desensitize_salt or get_or_create_desensitize_salt()
    cdf = cdf.copy()
    cdf["patient_hash"] = (
        cdf[patient_id_col]
        .astype(str)
        .str.strip()
        .map(lambda raw: hashlib.sha256(f"{salt}:{raw}".encode("utf-8")).hexdigest())
    )
    cdf = cdf.drop(columns=[patient_id_col]).drop_duplicates(subset=["patient_hash"], keep="first")
    new_cols = [c for c in cdf.columns if c == "patient_hash" or c not in df.columns]
    if len(new_cols) <= 1:
        return df
    return pd.merge(df, cdf[new_cols], on="patient_hash", how="left")


def _make_clinical_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
    num_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _make_patient_cv_splits(y: np.ndarray, groups: np.ndarray, max_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    min_class = int(min(np.sum(y == 0), np.sum(y == 1)))
    n_groups = int(len(np.unique(groups)))
    n_splits = min(max_splits, min_class, n_groups)
    n_splits = max(2, n_splits)
    try:
        splitter = StratifiedGroupKFold(n_splits=n_splits)
        splits = list(splitter.split(np.zeros((len(y), 1)), y, groups))
        if all(len(np.unique(y[tr])) == 2 for tr, _ in splits):
            return splits
    except Exception:
        pass
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(np.zeros((len(y), 1)), y, groups))


def _fit_l1_logistic(X: np.ndarray, y: np.ndarray, c_val: float) -> LogisticRegression:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            clf = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=float(c_val), max_iter=2000, random_state=42)
            clf.fit(X, y)
        except (TypeError, ValueError):
            clf = LogisticRegression(penalty="l1", solver="liblinear", C=float(c_val), max_iter=2000, random_state=42)
            clf.fit(X, y)
    return clf


# ---------------------------------------------------------------------------
# Main v1.2 Deterministic Research Modeling & Survival Entrypoint
# ---------------------------------------------------------------------------
def run_research_modeling(
    *,
    feature_parquet_path: str | Path,
    output_dir: str | Path,
    group_col: str = "clinical_group",
    positive_label: str | None = None,
    clinical_csv_path: str | Path | None = None,
    patient_id_col: str = "PatientID",
    desensitize_salt: str = "",
    clinical_predictors: list[str] | None = None,
    stable_features: list[str] | None = None,
    target_nodule_policy: str = "user_selected",
    filters: dict[str, Any] | None = None,
    time_col: str | None = None,
    event_col: str | None = None,
    min_group_size: int = 5,
    min_survival_events: int = 5,
    dpi: int = 300,
) -> ToolResult:
    """Run full v1.2 publication-grade deterministic modeling & survival pipeline (pure CPU)."""
    pq_path = Path(feature_parquet_path)
    if not pq_path.exists():
        return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message="特征缓存 Parquet 文件不存在。")

    df = pd.read_parquet(pq_path)
    if "active" in df.columns:
        df = df[df["active"] == True].copy()  # noqa: E712
    if "observer_id" in df.columns:
        prim = df[df["observer_id"] == "primary"].copy()
        if not prim.empty:
            df = prim

    df = _apply_filters(df, filters)
    if df.empty:
        return ToolResult(ok=False, error_code=ErrorCode.ERR_SAMPLE_SIZE_TOO_SMALL, message="筛选后无有效病例可供建模。")

    if "patient_hash" not in df.columns:
        df["patient_hash"] = df["pseudo_id"]
    if "batch_role" not in df.columns:
        df["batch_role"] = BatchRole.INTERNAL_TRAIN.value

    # Merge optional clinical CSV (hashed PatientID -> patient_hash, zero PII)
    df = _merge_clinical_table(df, clinical_csv_path, patient_id_col=patient_id_col, desensitize_salt=desensitize_salt)

    # Check cross-role patient leakage BEFORE aggregation
    train_raw = df[df["batch_role"] != BatchRole.EXTERNAL_TEST.value].copy()
    ext_raw = df[df["batch_role"] == BatchRole.EXTERNAL_TEST.value].copy()
    overlap = sorted(set(train_raw["patient_hash"].astype(str)) & set(ext_raw["patient_hash"].astype(str)))
    if overlap:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED,
            message=f"检测到 {len(overlap)} 例患者同时出现在 INTERNAL_TRAIN 与 EXTERNAL_TEST，已阻断建模以防数据泄露。",
            data={"leaked_patient_count": len(overlap)},
        )

    # Strict 1-Patient-1-Row aggregation within each split
    train_df = _aggregate_target_nodule(train_raw, policy=target_nodule_policy)
    ext_df = _aggregate_target_nodule(ext_raw, policy=target_nodule_policy) if not ext_raw.empty else pd.DataFrame()

    if group_col not in train_df.columns or train_df[group_col].isna().all():
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_MISSING_GROUP_LABEL,
            message=f"训练集缺少有效的二分类结局列 `{group_col}`。",
        )

    train_df = train_df.dropna(subset=[group_col]).copy()
    train_df[group_col] = train_df[group_col].astype(str).str.strip()
    if not ext_df.empty and group_col in ext_df.columns:
        ext_df = ext_df.dropna(subset=[group_col]).copy()
        ext_df[group_col] = ext_df[group_col].astype(str).str.strip()

    unique_groups = sorted(train_df[group_col].unique().tolist())
    if len(unique_groups) != 2:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_STAT_ASSUMPTION_VIOLATED,
            message=f"v1.2 二分类预测建模仅支持 2 个结局分组，当前检测到 {len(unique_groups)} 组: {unique_groups}。",
        )

    pos_lbl = positive_label if (positive_label and positive_label in unique_groups) else unique_groups[1]
    neg_lbl = unique_groups[0] if unique_groups[1] == pos_lbl else unique_groups[1]
    y_train = (train_df[group_col] == pos_lbl).astype(np.int32).to_numpy()
    if int(np.sum(y_train == 1)) < min_group_size or int(np.sum(y_train == 0)) < min_group_size:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_SAMPLE_SIZE_TOO_SMALL,
            message=(
                f"训练集各组患者数不足（{neg_lbl}: {int(np.sum(y_train == 0))}, {pos_lbl}: {int(np.sum(y_train == 1))}），"
                f"每组至少需要 {min_group_size} 例。"
            ),
        )

    # Candidate radiomics features (apply optional ICC stable whitelist)
    all_rad_cols = [c for c in train_df.columns if c.startswith("feat_") and pd.api.types.is_numeric_dtype(train_df[c])]
    if stable_features is not None:
        rad_cols = [c for c in all_rad_cols if c in set(stable_features)]
        if not rad_cols:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_NO_STABLE_FEATURES,
                message="经 ICC 稳定性过滤后未保留任何可用组学特征。",
            )
    else:
        rad_cols = all_rad_cols
    if not rad_cols:
        return ToolResult(ok=False, error_code=ErrorCode.ERR_RADIOMICS_FAILED, message="未找到可用数值型组学特征列。")

    # Sanitize clinical predictors (strictly forbid ID / outcome / survival leakage columns)
    forbidden_cols = {
        patient_id_col,
        "patient_hash",
        "pseudo_id",
        "batch_id",
        "cohort_id",
        "roi_id",
        "cache_key",
        "batch_role",
        "observer_id",
        group_col,
    }
    if time_col:
        forbidden_cols.add(time_col)
    if event_col:
        forbidden_cols.add(event_col)

    audit_warnings: list[str] = []
    clean_clin_cols: list[str] = []
    for c in clinical_predictors or []:
        if c in forbidden_cols:
            audit_warnings.append(f"已自动剔除禁止进入特征池的列: `{c}`（防靶/标识泄露）。")
            continue
        if c in train_df.columns and not train_df[c].isna().all():
            clean_clin_cols.append(c)

    # Check univariate target leakage on numeric clinical predictors
    for c in clean_clin_cols:
        if pd.api.types.is_numeric_dtype(train_df[c]):
            valid = train_df[c].notna()
            if valid.sum() >= 6 and len(np.unique(y_train[valid])) == 2:
                uni_auc = float(roc_auc_score(y_train[valid], train_df.loc[valid, c].to_numpy(dtype=np.float64)))
                uni_auc = max(uni_auc, 1.0 - uni_auc)
                if uni_auc >= 0.999:
                    audit_warnings.append(f"高危靶泄露告警：临床协变量 `{c}` 单变量 AUC={uni_auc:.4f}，请核查是否误传入结局派生列。")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    safe_dpi = 600 if int(dpi) >= 600 else 300
    figure_paths: list[str] = []

    # -----------------------------------------------------------------------
    # 1. LASSO Feature Selection (strictly fit on INTERNAL_TRAIN!)
    # -----------------------------------------------------------------------
    X_rad_tr_raw = train_df[rad_cols].fillna(train_df[rad_cols].median()).to_numpy(dtype=np.float64)
    rad_scaler = StandardScaler()
    X_rad_tr = rad_scaler.fit_transform(X_rad_tr_raw)
    groups_tr = train_df["patient_hash"].astype(str).to_numpy()
    splits = _make_patient_cv_splits(y_train, groups_tr, max_splits=5)

    c_grid = np.logspace(-1.5, 1.5, 25)  # C = 1 / lambda
    lam_grid = 1.0 / c_grid
    cv_loss_mean: list[float] = []
    cv_loss_se: list[float] = []
    nonzero_counts: list[int] = []

    for c_val in c_grid:
        fold_losses: list[float] = []
        for tr_idx, va_idx in splits:
            clf_f = _fit_l1_logistic(X_rad_tr[tr_idx], y_train[tr_idx], float(c_val))
            prob_va = np.clip(clf_f.predict_proba(X_rad_tr[va_idx])[:, 1], 1e-6, 1.0 - 1e-6)
            fold_losses.append(float(log_loss(y_train[va_idx], prob_va, labels=[0, 1])))
        cv_loss_mean.append(float(np.mean(fold_losses)))
        cv_loss_se.append(float(np.std(fold_losses, ddof=1) / np.sqrt(len(fold_losses))) if len(fold_losses) > 1 else 0.0)
        full_clf_tmp = _fit_l1_logistic(X_rad_tr, y_train, float(c_val))
        nonzero_counts.append(int(np.sum(np.abs(full_clf_tmp.coef_[0]) > 1e-6)))

    best_idx = int(np.argmin(cv_loss_mean))
    lam_min = float(lam_grid[best_idx])
    thresh_1se = cv_loss_mean[best_idx] + cv_loss_se[best_idx]
    # Largest lambda (smallest C) within 1 SE of min CV deviance
    eligible_1se = [i for i, loss_v in enumerate(cv_loss_mean) if loss_v <= thresh_1se]
    idx_1se = int(min(eligible_1se))  # smaller index -> smaller C -> larger lambda
    lam_1se = float(lam_grid[idx_1se])

    chosen_c = float(c_grid[idx_1se])
    chosen_lam_label = "lambda_1se"
    lasso_model = _fit_l1_logistic(X_rad_tr, y_train, chosen_c)
    coefs = lasso_model.coef_[0]
    selected_idx = [i for i, w in enumerate(coefs) if abs(w) > 1e-6]

    if not selected_idx:
        # Safe deterministic fallback from lambda_1se -> lambda_min
        chosen_c = float(c_grid[best_idx])
        chosen_lam_label = "lambda_min (fallback from zero-feature lambda_1se)"
        audit_warnings.append("LASSO lambda_1se 选中 0 个特征，已自动回退至 lambda_min。")
        lasso_model = _fit_l1_logistic(X_rad_tr, y_train, chosen_c)
        coefs = lasso_model.coef_[0]
        selected_idx = [i for i, w in enumerate(coefs) if abs(w) > 1e-6]

    if not selected_idx:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_LASSO_ZERO_FEATURES,
            message="LASSO 正则化路径（含 lambda_min 回退）均未筛选出非零特征，请检查样本信噪比或特征稳定性。",
            warnings=audit_warnings,
        )

    selected_feats = [rad_cols[i] for i in selected_idx]
    selected_coefs = {rad_cols[i]: round(float(coefs[i]), 6) for i in selected_idx}
    rad_intercept = round(float(lasso_model.intercept_[0]), 6)

    # Compute deterministic Rad-score (fit ONLY on INTERNAL_TRAIN!)
    train_df["rad_score"] = lasso_model.decision_function(X_rad_tr)

    has_external = False
    y_ext = np.array([], dtype=np.int32)
    if not ext_df.empty and group_col in ext_df.columns:
        y_ext_cand = (ext_df[group_col] == pos_lbl).astype(np.int32).to_numpy()
        if int(np.sum(y_ext_cand == 1)) >= 2 and int(np.sum(y_ext_cand == 0)) >= 2:
            has_external = True
            y_ext = y_ext_cand
            train_medians = train_df[rad_cols].median()
            X_rad_ext_raw = ext_df[rad_cols].fillna(train_medians).to_numpy(dtype=np.float64)
            X_rad_ext = rad_scaler.transform(X_rad_ext_raw)
            ext_df["rad_score"] = lasso_model.decision_function(X_rad_ext)
        else:
            audit_warnings.append("EXTERNAL_TEST 批次存在但单类样本 < 2，已跳过外部测试集 ROC/校准评估。")
    else:
        audit_warnings.append("当前队列仅含 INTERNAL_TRAIN（无独立 EXTERNAL_TEST 外部测试集），仅输出内部患者级交叉验证指标。")

    # LASSO CV Curve Plot
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    log_lams = np.log(lam_grid)
    ax.errorbar(log_lams, cv_loss_mean, yerr=cv_loss_se, fmt="o-", color="#0f766e", ecolor="#94a3b8", markersize=3.5, capsize=2)
    ax.axvline(np.log(lam_min), color="#2563eb", linestyle="--", label=f"lambda.min = {lam_min:.4f}")
    ax.axvline(np.log(lam_1se), color="#dc2626", linestyle=":", label=f"lambda.1se = {lam_1se:.4f}")
    ax.set_xlabel("log(Lambda)")
    ax.set_ylabel("Patient-Level CV Binomial Deviance")
    ax.set_title(f"LASSO Regularization Path ({len(selected_feats)} Features Selected)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    lasso_cv_png = fig_dir / f"lasso_cv_curve_{safe_dpi}dpi.png"
    fig.savefig(lasso_cv_png, dpi=safe_dpi)
    plt.close(fig)
    figure_paths.append(str(lasso_cv_png))

    # LASSO Coefficient Bar Plot
    sorted_sel = sorted(selected_coefs.items(), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(6.2, max(3.2, 0.35 * len(sorted_sel) + 1.2)))
    bar_labels = [k.replace("feat_", "") for k, _ in sorted_sel]
    bar_vals = [v for _, v in sorted_sel]
    bar_colors = ["#0f766e" if v >= 0 else "#dc2626" for v in bar_vals]
    ax.barh(bar_labels, bar_vals, color=bar_colors, alpha=0.88)
    ax.axvline(0.0, color="#334155", linewidth=0.9)
    ax.set_xlabel("Standardized LASSO Coefficient")
    ax.set_title(f"Selected Radiomics Features (Rad-score, {chosen_lam_label})", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    lasso_coef_png = fig_dir / f"lasso_coef_bar_{safe_dpi}dpi.png"
    fig.savefig(lasso_coef_png, dpi=safe_dpi)
    plt.close(fig)
    figure_paths.append(str(lasso_coef_png))

    lasso_summary = {
        "n_input_features": len(rad_cols),
        "n_selected_features": len(selected_feats),
        "selected_features": selected_feats,
        "coefficients": selected_coefs,
        "intercept": rad_intercept,
        "lambda_min": round(lam_min, 6),
        "lambda_1se": round(lam_1se, 6),
        "lambda_used": round(1.0 / chosen_c, 6),
        "selection_rule": chosen_lam_label,
    }
    lasso_json_path = out_dir / "lasso_selected_features.json"
    lasso_json_path.write_text(json.dumps(lasso_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 2. Three-Model ROC Comparison (Clinical vs Radiomics vs Combined) + Fast DeLong
    # -----------------------------------------------------------------------
    oof_probs: dict[str, np.ndarray] = {}
    ext_probs: dict[str, np.ndarray] = {}

    # 2a. Radiomics OOF & External (using LASSO-selected features, fit inside each fold!)
    oof_rad = np.zeros(len(train_df), dtype=np.float64)
    X_sel_tr = train_df[selected_feats].fillna(train_df[selected_feats].median()).to_numpy(dtype=np.float64)
    for tr_idx, va_idx in splits:
        pipe_r = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
        pipe_r.fit(X_sel_tr[tr_idx], y_train[tr_idx])
        oof_rad[va_idx] = pipe_r.predict_proba(X_sel_tr[va_idx])[:, 1]
    oof_probs["Radiomics"] = oof_rad

    pipe_r_full = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    pipe_r_full.fit(X_sel_tr, y_train)
    if has_external:
        X_sel_ext = ext_df[selected_feats].fillna(train_df[selected_feats].median()).to_numpy(dtype=np.float64)
        ext_probs["Radiomics"] = pipe_r_full.predict_proba(X_sel_ext)[:, 1]

    # 2b. Clinical & Combined Models (when clinical_predictors provided)
    if clean_clin_cols:
        oof_clin = np.zeros(len(train_df), dtype=np.float64)
        oof_comb = np.zeros(len(train_df), dtype=np.float64)
        for tr_idx, va_idx in splits:
            # Clinical only
            pre_c = _make_clinical_preprocessor(train_df.iloc[tr_idx][clean_clin_cols])
            pipe_c = Pipeline([("pre", pre_c), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
            pipe_c.fit(train_df.iloc[tr_idx][clean_clin_cols], y_train[tr_idx])
            oof_clin[va_idx] = pipe_c.predict_proba(train_df.iloc[va_idx][clean_clin_cols])[:, 1]

            # Combined: Clinical + fold-derived Radiomics logit (strictly zero leakage!)
            pipe_rf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
            pipe_rf.fit(X_sel_tr[tr_idx], y_train[tr_idx])
            tr_comb_df = train_df.iloc[tr_idx][clean_clin_cols].copy()
            va_comb_df = train_df.iloc[va_idx][clean_clin_cols].copy()
            tr_comb_df["__rad_logit__"] = pipe_rf.decision_function(X_sel_tr[tr_idx])
            va_comb_df["__rad_logit__"] = pipe_rf.decision_function(X_sel_tr[va_idx])
            pre_comb = _make_clinical_preprocessor(tr_comb_df)
            pipe_comb = Pipeline([("pre", pre_comb), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
            pipe_comb.fit(tr_comb_df, y_train[tr_idx])
            oof_comb[va_idx] = pipe_comb.predict_proba(va_comb_df)[:, 1]

        oof_probs["Clinical"] = oof_clin
        oof_probs["Combined"] = oof_comb

        if has_external:
            pre_c_full = _make_clinical_preprocessor(train_df[clean_clin_cols])
            pipe_c_full = Pipeline([("pre", pre_c_full), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
            pipe_c_full.fit(train_df[clean_clin_cols], y_train)
            ext_probs["Clinical"] = pipe_c_full.predict_proba(ext_df[clean_clin_cols])[:, 1]

            tr_comb_full = train_df[clean_clin_cols].copy()
            ext_comb_full = ext_df[clean_clin_cols].copy()
            tr_comb_full["__rad_logit__"] = pipe_r_full.decision_function(X_sel_tr)
            ext_comb_full["__rad_logit__"] = pipe_r_full.decision_function(X_sel_ext)
            pre_comb_full = _make_clinical_preprocessor(tr_comb_full)
            pipe_comb_full = Pipeline([("pre", pre_comb_full), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
            pipe_comb_full.fit(tr_comb_full, y_train)
            ext_probs["Combined"] = pipe_comb_full.predict_proba(ext_comb_full)[:, 1]
    else:
        audit_warnings.append("未指定临床基线协变量（clinical_predictors），已跳过 Clinical 与 Combined 模型，仅运行 Radiomics 模型。")

    def _evaluate_split(y_vec: np.ndarray, probs_map: dict[str, np.ndarray], split_name: str) -> dict[str, Any]:
        metrics_by_model: dict[str, Any] = {}
        for m_name, p_vec in probs_map.items():
            ci_info = delong_auc_ci(y_vec, p_vec)
            brier = round(float(brier_score_loss(y_vec, p_vec)), 4)
            hl = _hosmer_lemeshow_test(y_vec, p_vec)
            metrics_by_model[m_name] = {**ci_info, "brier_score": brier, "hosmer_lemeshow": hl}

        delong_pairs: list[dict[str, Any]] = []
        model_names = list(probs_map.keys())
        for i in range(len(model_names)):
            for j in range(i + 1, len(model_names)):
                m1, m2 = model_names[i], model_names[j]
                res_dl = delong_roc_test(y_vec, probs_map[m1], probs_map[m2])
                delong_pairs.append({"model_a": m1, "model_b": m2, **res_dl})

        # Plot ROC comparison
        palette = {"Clinical": "#2563eb", "Radiomics": "#0f766e", "Combined": "#d97706"}
        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        for m_name in ("Clinical", "Radiomics", "Combined"):
            if m_name not in probs_map:
                continue
            fpr, tpr, _ = roc_curve(y_vec, probs_map[m_name])
            info = metrics_by_model[m_name]
            ax.plot(
                fpr,
                tpr,
                linewidth=2.0,
                color=palette.get(m_name, "#334155"),
                label=f"{m_name}: AUC={info['auc']:.3f} (95% CI {info['ci_low']:.3f}-{info['ci_high']:.3f})",
            )
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1.0)
        ax.set_xlabel("1 - Specificity (FPR)")
        ax.set_ylabel("Sensitivity (TPR)")
        dl_note = ""
        for dp in delong_pairs:
            if {dp["model_a"], dp["model_b"]} == {"Combined", "Clinical"}:
                dl_note = f"\nDeLong (Combined vs Clinical): p = {dp['p_value']:.4f}"
                break
        ax.set_title(f"ROC Comparison — {split_name} (N={len(y_vec)}){dl_note}", fontsize=10)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        roc_png = fig_dir / f"roc_comparison_{split_name.lower().replace(' ', '_')}_{safe_dpi}dpi.png"
        fig.savefig(roc_png, dpi=safe_dpi)
        plt.close(fig)
        figure_paths.append(str(roc_png))

        return {
            "n_patients": int(len(y_vec)),
            "n_positive": int(np.sum(y_vec == 1)),
            "n_negative": int(np.sum(y_vec == 0)),
            "models": metrics_by_model,
            "delong_tests": delong_pairs,
            "roc_plot_path": str(roc_png),
        }

    internal_eval = _evaluate_split(y_train, oof_probs, "Internal_CV")
    external_eval = _evaluate_split(y_ext, ext_probs, "External_Test") if has_external else None

    # -----------------------------------------------------------------------
    # 3. Calibration Curve & Decision Curve Analysis (DCA, strictly non-diagnostic)
    # -----------------------------------------------------------------------
    cal_y = y_ext if has_external else y_train
    cal_probs = ext_probs if has_external else oof_probs
    cal_label = "External_Test" if has_external else "Internal_CV"
    n_cal_bins = min(8, max(4, len(cal_y) // 8))
    palette = {"Clinical": "#2563eb", "Radiomics": "#0f766e", "Combined": "#d97706"}

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Ideal Calibration")
    for m_name in ("Clinical", "Radiomics", "Combined"):
        if m_name not in cal_probs:
            continue
        prob_true, prob_pred = calibration_curve(cal_y, cal_probs[m_name], n_bins=n_cal_bins, strategy="quantile")
        brier = brier_score_loss(cal_y, cal_probs[m_name])
        ax.plot(prob_pred, prob_true, "o-", color=palette[m_name], label=f"{m_name} (Brier={brier:.3f})")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Proportion")
    ax.set_title(f"Calibration Curve — {cal_label} (Research Only)", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    cal_png = fig_dir / f"calibration_curve_{safe_dpi}dpi.png"
    fig.savefig(cal_png, dpi=safe_dpi)
    plt.close(fig)
    figure_paths.append(str(cal_png))

    dca_data = compute_dca_curves(cal_y, cal_probs)
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    pts = dca_data["thresholds"]
    ax.plot(pts, dca_data["net_benefit"]["All-Positive Reference"], ":", color="#475569", label="All-Positive Reference")
    ax.plot(pts, dca_data["net_benefit"]["None Reference"], "-", color="#94a3b8", label="None Reference")
    for m_name in ("Clinical", "Radiomics", "Combined"):
        if m_name in dca_data["net_benefit"]:
            ax.plot(pts, dca_data["net_benefit"][m_name], linewidth=2.0, color=palette[m_name], label=m_name)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(-0.05, max(0.5, float(np.mean(cal_y)) + 0.12))
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title(f"Research Model Net Benefit Curve (DCA, {cal_label}, Non-Diagnostic)", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    dca_png = fig_dir / f"dca_curve_{safe_dpi}dpi.png"
    fig.savefig(dca_png, dpi=safe_dpi)
    plt.close(fig)
    figure_paths.append(str(dca_png))

    # -----------------------------------------------------------------------
    # 4. Survival Analysis via lifelines (KM + Risk Table + Log-rank + Cox PH)
    # -----------------------------------------------------------------------
    survival_summary: dict[str, Any] | None = None
    if time_col and event_col:
        if time_col not in train_df.columns or event_col not in train_df.columns:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_INVALID_SURVIVAL_COLUMNS,
                message=f"队列数据缺少生存分析列: time_col=`{time_col}`, event_col=`{event_col}`。",
            )
        surv_tr = train_df[[time_col, event_col, "rad_score"] + [c for c in clean_clin_cols if pd.api.types.is_numeric_dtype(train_df[c])]].copy()
        surv_tr[time_col] = pd.to_numeric(surv_tr[time_col], errors="coerce")
        surv_tr[event_col] = pd.to_numeric(surv_tr[event_col], errors="coerce")
        before_n = len(surv_tr)
        surv_tr = surv_tr.dropna(subset=[time_col, event_col])
        surv_tr = surv_tr[(surv_tr[time_col] > 0) & (surv_tr[event_col].isin([0, 1]))].copy()
        dropped_surv = before_n - len(surv_tr)
        if dropped_surv > 0:
            audit_warnings.append(f"生存分析已剔除 {dropped_surv} 例随访时间 <= 0 或结局缺失的病例。")

        n_events = int(surv_tr[event_col].sum())
        if n_events < min_survival_events or len(surv_tr) < min_group_size * 2:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_SURVIVAL_EVENTS_TOO_FEW,
                message=f"训练集有效生存结局事件数不足（当前 {n_events} 例，至少需 {min_survival_events} 例），已拒绝拟合 Cox 模型。",
                data={"n_events": n_events, "n_valid_survival_cases": len(surv_tr)},
            )

        # Cutoff strictly determined on INTERNAL_TRAIN (never tuned on EXTERNAL_TEST!)
        rad_cutoff = float(surv_tr["rad_score"].median())
        surv_tr["stratum"] = np.where(surv_tr["rad_score"] >= rad_cutoff, "High-Score Stratum", "Low-Score Stratum")
        high_g = surv_tr[surv_tr["stratum"] == "High-Score Stratum"]
        low_g = surv_tr[surv_tr["stratum"] == "Low-Score Stratum"]
        lr = logrank_test(high_g[time_col], low_g[time_col], event_observed_A=high_g[event_col], event_observed_B=low_g[event_col])

        # KM Plot with Risk Table
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        kmf_high = KaplanMeierFitter()
        kmf_low = KaplanMeierFitter()
        kmf_high.fit(high_g[time_col], event_observed=high_g[event_col], label=f"High-Score Stratum (n={len(high_g)})")
        kmf_low.fit(low_g[time_col], event_observed=low_g[event_col], label=f"Low-Score Stratum (n={len(low_g)})")
        kmf_high.plot_survival_function(ax=ax, ci_show=True, color="#dc2626")
        kmf_low.plot_survival_function(ax=ax, ci_show=True, color="#0f766e")
        add_at_risk_counts(kmf_high, kmf_low, ax=ax)
        ax.set_xlabel(f"Follow-up Time ({time_col})")
        ax.set_ylabel("Event-Free Probability")
        ax.set_title(f"Kaplan-Meier Survival Analysis (Log-rank p = {lr.p_value:.4f}, Research Only)", fontsize=10)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        km_png = fig_dir / f"km_survival_curve_{safe_dpi}dpi.png"
        fig.savefig(km_png, dpi=safe_dpi)
        plt.close(fig)
        figure_paths.append(str(km_png))

        # Univariate & Multivariable Cox PH via lifelines
        cox_rows: list[dict[str, Any]] = []
        cox_covs = ["rad_score"] + [c for c in clean_clin_cols if c in surv_tr.columns and pd.api.types.is_numeric_dtype(surv_tr[c])]
        for cov in cox_covs:
            sub = surv_tr[[time_col, event_col, cov]].dropna()
            if sub[cov].nunique() < 2:
                continue
            cph_u = CoxPHFitter(penalizer=0.05)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cph_u.fit(sub, duration_col=time_col, event_col=event_col)
            s_row = cph_u.summary.loc[cov]
            cox_rows.append(
                {
                    "model_type": "univariate",
                    "covariate": cov,
                    "hr": round(float(s_row["exp(coef)"]), 4),
                    "ci_95_low": round(float(s_row["exp(coef) lower 95%"]), 4),
                    "ci_95_high": round(float(s_row["exp(coef) upper 95%"]), 4),
                    "p_value": round(float(s_row["p"]), 6),
                    "c_index": round(float(cph_u.concordance_index_), 4),
                }
            )

        mv_df = surv_tr[[time_col, event_col] + cox_covs].copy()
        for cov in cox_covs:
            mv_df[cov] = mv_df[cov].fillna(mv_df[cov].median())
        cph_mv = CoxPHFitter(penalizer=0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph_mv.fit(mv_df, duration_col=time_col, event_col=event_col)
        mv_c_index = round(float(cph_mv.concordance_index_), 4)
        for cov in cox_covs:
            if cov in cph_mv.summary.index:
                s_row = cph_mv.summary.loc[cov]
                cox_rows.append(
                    {
                        "model_type": "multivariable",
                        "covariate": cov,
                        "hr": round(float(s_row["exp(coef)"]), 4),
                        "ci_95_low": round(float(s_row["exp(coef) lower 95%"]), 4),
                        "ci_95_high": round(float(s_row["exp(coef) upper 95%"]), 4),
                        "p_value": round(float(s_row["p"]), 6),
                        "c_index": mv_c_index,
                    }
                )

        # Schoenfeld proportional hazards assumption check
        ph_min_p: float | None = None
        ph_violated = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ph_res = proportional_hazard_test(cph_mv, mv_df, time_transform="rank")
            ph_min_p = round(float(ph_res.summary["p"].min()), 6)
            ph_violated = bool(ph_min_p < 0.05)
            if ph_violated:
                audit_warnings.append(f"Cox 比例风险（PH）假设检验告警：Schoenfeld 残差最小 p={ph_min_p:.4f} < 0.05，建议审慎解读 HR。")
        except Exception:
            pass

        cox_csv_path = out_dir / "cox_results.csv"
        pd.DataFrame(cox_rows).to_csv(cox_csv_path, index=False, encoding="utf-8-sig")

        ext_logrank_p: float | None = None
        if has_external and time_col in ext_df.columns and event_col in ext_df.columns:
            surv_ext = ext_df[[time_col, event_col, "rad_score"]].copy()
            surv_ext[time_col] = pd.to_numeric(surv_ext[time_col], errors="coerce")
            surv_ext[event_col] = pd.to_numeric(surv_ext[event_col], errors="coerce")
            surv_ext = surv_ext.dropna()
            surv_ext = surv_ext[(surv_ext[time_col] > 0) & (surv_ext[event_col].isin([0, 1]))]
            if len(surv_ext) >= 6:
                eh = surv_ext[surv_ext["rad_score"] >= rad_cutoff]
                el = surv_ext[surv_ext["rad_score"] < rad_cutoff]
                if len(eh) >= 2 and len(el) >= 2:
                    ext_lr = logrank_test(eh[time_col], el[time_col], event_observed_A=eh[event_col], event_observed_B=el[event_col])
                    ext_logrank_p = round(float(ext_lr.p_value), 6)

        survival_summary = {
            "time_col": time_col,
            "event_col": event_col,
            "n_train_valid": int(len(surv_tr)),
            "n_train_events": n_events,
            "rad_score_cutoff_train_median": round(rad_cutoff, 6),
            "logrank_p_train": round(float(lr.p_value), 6),
            "logrank_p_external": ext_logrank_p,
            "multivariable_c_index": mv_c_index,
            "ph_assumption_min_p": ph_min_p,
            "ph_assumption_violated": ph_violated,
            "cox_results": cox_rows,
            "cox_csv_path": str(cox_csv_path),
            "km_plot_path": str(km_png),
        }

    # -----------------------------------------------------------------------
    # 5. Persist Unified Modeling Summary JSON
    # -----------------------------------------------------------------------
    payload = {
        "group_col": group_col,
        "positive_label": pos_lbl,
        "negative_label": neg_lbl,
        "target_nodule_policy": target_nodule_policy,
        "icc_filter_applied": stable_features is not None,
        "clinical_predictors_used": clean_clin_cols,
        "has_external_validation": has_external,
        "n_train_patients": int(len(train_df)),
        "n_external_patients": int(len(ext_df)) if has_external else 0,
        "lasso": lasso_summary,
        "internal_cv": internal_eval,
        "external_test": external_eval,
        "calibration_split": cal_label,
        "calibration_plot_path": str(cal_png),
        "dca_plot_path": str(dca_png),
        "survival": survival_summary,
        "figure_paths": figure_paths,
        "lasso_json_path": str(lasso_json_path),
        "warnings": audit_warnings,
        "non_diagnostic_disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }
    summary_path = out_dir / "modeling_summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["modeling_summary_path"] = str(summary_path)

    best_auc = internal_eval["models"].get("Combined", internal_eval["models"]["Radiomics"])["auc"]
    ext_msg = (
        f"，独立外部验证集 N={len(ext_df)}（AUC={external_eval['models'].get('Combined', external_eval['models']['Radiomics'])['auc']:.3f}）"
        if has_external and external_eval
        else "（无独立外部测试集）"
    )
    return ToolResult(
        ok=True,
        message=(
            f"v1.2 确定性科研建模完成：训练集 N={len(train_df)}，LASSO 选出 {len(selected_feats)} 项特征，"
            f"内部 CV 最优 AUC={best_auc:.3f}{ext_msg}。"
        ),
        data=payload,
        warnings=audit_warnings,
    )
