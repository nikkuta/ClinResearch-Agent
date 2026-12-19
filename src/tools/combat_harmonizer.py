"""Deterministic Empirical Bayes ComBat harmonization (pure NumPy/SciPy) for multi-scanner Batch Effect.

Strictly non-diagnostic: harmonizes quantitative radiomics features across imaging batch covariates
(e.g., Manufacturer) and generates a 300 dpi before/after PCA scatter comparison plus Kruskal-Wallis summary.
"""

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

from src.core.cache_store import CacheStore
from src.core.contracts import ErrorCode, ToolResult


def _combat_parametric(data: np.ndarray, batch_labels: np.ndarray) -> np.ndarray:
    """Apply simplified parametric Empirical Bayes ComBat (Johnson et al., Biostatistics 2007).

    Parameters
    ----------
    data:
        Shape (n_features, n_samples), finite float64 array.
    batch_labels:
        Length n_samples array of discrete batch identifiers (>= 2 batches, each with >= 2 samples).
    """
    n_features, n_samples = data.shape
    batches = np.unique(batch_labels)
    n_batches = len(batches)
    batch_indices = [np.where(batch_labels == b)[0] for b in batches]
    n_array = np.array([len(idx) for idx in batch_indices], dtype=np.float64)

    # Grand mean & pooled variance per feature
    grand_mean = np.mean(data, axis=1, keepdims=True)
    design = np.zeros((n_samples, n_batches), dtype=np.float64)
    for b_idx, sample_idx in enumerate(batch_indices):
        design[sample_idx, b_idx] = 1.0

    # Ordinary least squares batch means
    b_hat = np.linalg.lstsq(design, data.T, rcond=None)[0]  # (n_batches, n_features)
    var_pooled = np.sum((data - (design @ b_hat).T) ** 2, axis=1, keepdims=True) / max(n_samples - n_batches, 1)
    var_pooled = np.maximum(var_pooled, 1e-8)
    stand_std = np.sqrt(var_pooled)

    # Standardized data
    s_data = (data - grand_mean) / stand_std

    # Naive batch location (gamma_hat) and scale (delta_hat) estimates
    gamma_hat = np.zeros((n_batches, n_features), dtype=np.float64)
    delta_hat = np.ones((n_batches, n_features), dtype=np.float64)
    for b_idx, sample_idx in enumerate(batch_indices):
        sub = s_data[:, sample_idx]
        gamma_hat[b_idx] = np.mean(sub, axis=1)
        if sub.shape[1] > 1:
            delta_hat[b_idx] = np.maximum(np.var(sub, axis=1, ddof=1), 1e-6)

    # Empirical Bayes prior hyperparameters
    gamma_bar = np.mean(gamma_hat, axis=1)
    t2 = np.maximum(np.var(gamma_hat, axis=1, ddof=1 if n_features > 1 else 0), 1e-6)

    def _aprior(delta_vec: np.ndarray) -> float:
        m = float(np.mean(delta_vec))
        s2 = float(np.var(delta_vec, ddof=1)) if delta_vec.size > 1 else 1e-4
        return float((2.0 * s2 + m * m) / max(s2, 1e-6))

    def _bprior(delta_vec: np.ndarray) -> float:
        m = float(np.mean(delta_vec))
        s2 = float(np.var(delta_vec, ddof=1)) if delta_vec.size > 1 else 1e-4
        return float((m * s2 + m**3) / max(s2, 1e-6))

    gamma_star = np.zeros_like(gamma_hat)
    delta_star = np.ones_like(delta_hat)

    for b_idx, sample_idx in enumerate(batch_indices):
        n_b = n_array[b_idx]
        g_h = gamma_hat[b_idx]
        d_h = delta_hat[b_idx]
        sub = s_data[:, sample_idx]

        a_p = _aprior(d_h)
        b_p = _bprior(d_h)
        g_old = g_h.copy()
        d_old = d_h.copy()

        for _ in range(50):
            g_new = (t2[b_idx] * n_b * g_h + d_old * gamma_bar[b_idx]) / (t2[b_idx] * n_b + d_old)
            sum2 = np.sum((sub - g_new[:, None]) ** 2, axis=1)
            d_new = np.maximum((0.5 * sum2 + b_p) / max(n_b / 2.0 + a_p - 1.0, 1e-6), 1e-6)
            change = max(
                float(np.max(np.abs(g_new - g_old) / np.maximum(np.abs(g_old), 1e-6))),
                float(np.max(np.abs(d_new - d_old) / np.maximum(np.abs(d_old), 1e-6))),
            )
            g_old = g_new
            d_old = d_new
            if change < 1e-4:
                break

        gamma_star[b_idx] = g_old
        delta_star[b_idx] = d_old

    # Apply Empirical Bayes adjustment back to original scale
    bayes_data = s_data.copy()
    for b_idx, sample_idx in enumerate(batch_indices):
        adj = (s_data[:, sample_idx] - gamma_star[b_idx][:, None]) / np.sqrt(delta_star[b_idx][:, None])
        bayes_data[:, sample_idx] = adj

    harmonized = bayes_data * stand_std + grand_mean
    return harmonized


def _pca_2d(matrix: np.ndarray) -> np.ndarray:
    """Compute 2D PCA coordinates from (n_samples, n_features) standardized matrix."""
    x = matrix - np.mean(matrix, axis=0, keepdims=True)
    stds = np.std(x, axis=0, keepdims=True)
    stds[stds < 1e-8] = 1.0
    x = x / stds
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    comps = vt[:2].T
    if comps.shape[1] < 2:
        padded = np.zeros((x.shape[1], 2), dtype=np.float64)
        padded[:, : comps.shape[1]] = comps
        comps = padded
    return x @ comps


def _kruskal_p(values: np.ndarray, batch_labels: np.ndarray) -> float:
    groups = [values[batch_labels == b] for b in np.unique(batch_labels)]
    if any(len(g) == 0 for g in groups):
        return 1.0
    # Guard constant vectors across all batches
    if float(np.std(values)) < 1e-12:
        return 1.0
    try:
        _, p_val = stats.kruskal(*groups)
        return float(p_val) if np.isfinite(p_val) else 1.0
    except ValueError:
        return 1.0


def run_combat_harmonization(
    *,
    store: CacheStore,
    cohort_id: str,
    output_dir: str | Path,
    batch_col: str = "manufacturer",
    dpi: int = 300,
) -> ToolResult:
    """Harmonize cached radiomics features across imaging batches without overwriting raw Parquet cache."""
    raw_df = store.load_features(cohort_id)
    if raw_df.empty:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NO_APPROVED_ROI,
            message="无已缓存组学特征，无法执行 ComBat 谐和化校正。",
        )

    df = raw_df.copy()
    if "active" in df.columns:
        df = df[df["active"].astype(bool)].copy()

    if batch_col not in df.columns:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message=f"特征表中不存在批次列 `{batch_col}`。",
        )

    df[batch_col] = df[batch_col].fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
    counts = df[batch_col].value_counts()
    valid_batches = counts[counts >= 2].index.tolist()
    if len(valid_batches) < 2:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message=f"批次列 `{batch_col}` 有效分组（样本数 >= 2）不足 2 个，无需或无法执行 ComBat 谐和化。",
            data={"batch_counts": counts.to_dict()},
        )

    # Keep only samples belonging to batches with >= 2 cases for stable variance estimation
    work_df = df[df[batch_col].isin(valid_batches)].copy().reset_index(drop=True)
    feat_cols = [c for c in work_df.columns if c.startswith("feat_")]
    if not feat_cols:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message="未找到连续定量特征列（feat_*）。",
        )

    # Filter out constant or NaN-heavy features
    usable_feats: list[str] = []
    for col in feat_cols:
        vals = pd.to_numeric(work_df[col], errors="coerce").to_numpy(dtype=np.float64)
        if np.all(np.isfinite(vals)) and float(np.std(vals)) > 1e-8:
            usable_feats.append(col)

    if not usable_feats:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message="所有特征方差接近 0 或含缺失值，无法执行 ComBat 谐和化。",
        )

    batch_arr = work_df[batch_col].to_numpy()
    mat_before = work_df[usable_feats].to_numpy(dtype=np.float64).T  # (n_features, n_samples)
    mat_after = _combat_parametric(mat_before, batch_arr)

    harmonized_df = work_df.copy()
    for idx, col in enumerate(usable_feats):
        harmonized_df[col] = np.round(mat_after[idx], 6)

    # Evaluate batch-effect reduction with Kruskal-Wallis p < 0.05 counts
    feature_tests: list[dict[str, Any]] = []
    sig_before = 0
    sig_after = 0
    for idx, col in enumerate(usable_feats):
        p_b = _kruskal_p(mat_before[idx], batch_arr)
        p_a = _kruskal_p(mat_after[idx], batch_arr)
        if p_b < 0.05:
            sig_before += 1
        if p_a < 0.05:
            sig_after += 1
        feature_tests.append(
            {
                "feature": col,
                "p_before": round(p_b, 6),
                "p_after": round(p_a, 6),
                "significant_before": p_b < 0.05,
                "significant_after": p_a < 0.05,
            }
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"features_combat_{cohort_id}.parquet"
    harmonized_df.to_parquet(parquet_path, index=False)

    # Generate 300 dpi PCA comparison plot
    pca_b = _pca_2d(mat_before.T)
    pca_a = _pca_2d(mat_after.T)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=dpi)
    unique_b = sorted(np.unique(batch_arr).tolist())
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(unique_b), 2)))

    for ax, coords, title in (
        (axes[0], pca_b, f"Before ComBat (sig={sig_before}/{len(usable_feats)})"),
        (axes[1], pca_a, f"After ComBat (sig={sig_after}/{len(usable_feats)})"),
    ):
        for c_idx, b_name in enumerate(unique_b):
            mask = batch_arr == b_name
            ax.scatter(coords[mask, 0], coords[mask, 1], label=b_name, alpha=0.82, s=36, color=colors[c_idx])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, alpha=0.25)
        ax.legend(title=batch_col, fontsize=8)

    fig.suptitle(f"ComBat Harmonization PCA ({cohort_id})", fontsize=12)
    fig.tight_layout()
    pca_path = out_dir / "combat_pca_comparison.png"
    fig.savefig(pca_path, dpi=dpi)
    plt.close(fig)

    report = {
        "cohort_id": cohort_id,
        "batch_col": batch_col,
        "n_samples": int(len(work_df)),
        "n_batches": int(len(unique_b)),
        "batches": unique_b,
        "dropped_small_batches": {k: int(v) for k, v in counts.items() if k not in valid_batches},
        "n_features_harmonized": int(len(usable_feats)),
        "significant_before": int(sig_before),
        "significant_after": int(sig_after),
        "harmonized_parquet_path": str(parquet_path),
        "pca_plot_path": str(pca_path),
        "feature_tests": feature_tests,
    }
    report_path = out_dir / "combat_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_json_path"] = str(report_path)

    return ToolResult(
        ok=True,
        message=(
            f"ComBat 谐和化完成（{len(usable_feats)} 个特征，批次列 {batch_col}）："
            f"显著批次差异特征数 {sig_before} → {sig_after}。"
        ),
        data=report,
    )
