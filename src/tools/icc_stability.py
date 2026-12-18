"""Deterministic Inter-/Intra-Observer ROI ICC Feature Stability Engine (v1.2).

Implements pure numpy/scipy ICC(2,1) (two-way random, absolute agreement, single rater)
and ICC(3,1) (two-way mixed, consistency, single rater) with 95% confidence intervals,
strictly restricted to INTERNAL_TRAIN cases to prevent EXTERNAL_TEST leakage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

from src.core.cache_store import CacheStore
from src.core.contracts import BatchRole, ErrorCode, NON_DIAGNOSTIC_DISCLAIMER, ROIStatus, ToolResult
from src.tools.radiomics_runner import run_radiomics_extraction


def compute_icc_2_1(
    x: np.ndarray, y: np.ndarray, alpha: float = 0.05
) -> tuple[float | None, tuple[float | None, float | None]]:
    """Compute ICC(2,1): two-way random effects, absolute agreement, single measurement (k=2)."""
    mat = np.column_stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])
    valid = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid]
    n, k = mat.shape
    if n < 3:
        return None, (None, None)

    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)

    ss_r = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_c = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_t = float(np.sum((mat - grand_mean) ** 2))
    ss_e = max(0.0, ss_t - ss_r - ss_c)

    ms_r = ss_r / (n - 1)
    ms_c = ss_c / (k - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    if abs(denom) < 1e-12 or (ms_r < 1e-12 and ms_e < 1e-12):
        return None, (None, None)

    r = float((ms_r - ms_e) / denom)
    r = float(np.clip(r, -1.0, 1.0))

    if ms_e < 1e-12 and ms_c < 1e-12 and ms_r > 0:
        return 1.0, (1.0, 1.0)

    # McGraw & Wong (1996) 95% CI for ICC(A,1)
    try:
        if r >= 0.999999:
            return round(r, 4), (1.0, 1.0)
        a = (k * r) / (n * (1.0 - r))
        b = 1.0 + (k * r * (n - 1)) / (n * (1.0 - r))
        num_v = (a * ms_c + b * ms_e) ** 2
        den_v = ((a * ms_c) ** 2) / (k - 1) + ((b * ms_e) ** 2) / ((n - 1) * (k - 1))
        v = max(1.0, num_v / max(den_v, 1e-12))

        f_l = float(stats.f.ppf(1.0 - alpha / 2.0, n - 1, v))
        f_u = float(stats.f.ppf(1.0 - alpha / 2.0, v, n - 1))

        ci_low = (n * (ms_r - f_l * ms_e)) / (
            f_l * (k * ms_c + (k * n - k - n) * ms_e) + n * ms_r
        )
        ci_high = (n * (f_u * ms_r - ms_e)) / (
            k * ms_c + (k * n - k - n) * ms_e + n * f_u * ms_r
        )
        ci_low = round(float(np.clip(ci_low, -1.0, 1.0)), 4)
        ci_high = round(float(np.clip(ci_high, -1.0, 1.0)), 4)
        if ci_low > ci_high:
            ci_low, ci_high = ci_high, ci_low
        return round(r, 4), (ci_low, ci_high)
    except Exception:
        return round(r, 4), (None, None)


def compute_icc_3_1(
    x: np.ndarray, y: np.ndarray, alpha: float = 0.05
) -> tuple[float | None, tuple[float | None, float | None]]:
    """Compute ICC(3,1): two-way mixed effects, consistency, single measurement (k=2)."""
    mat = np.column_stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])
    valid = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid]
    n, k = mat.shape
    if n < 3:
        return None, (None, None)

    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)
    ss_r = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_c = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_t = float(np.sum((mat - grand_mean) ** 2))
    ss_e = max(0.0, ss_t - ss_r - ss_c)

    ms_r = ss_r / (n - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e
    if abs(denom) < 1e-12 or (ms_r < 1e-12 and ms_e < 1e-12):
        return None, (None, None)

    r = float(np.clip((ms_r - ms_e) / denom, -1.0, 1.0))
    if ms_e < 1e-12 and ms_r > 0:
        return 1.0, (1.0, 1.0)
    f0 = ms_r / max(ms_e, 1e-12)
    f_l = f0 / float(stats.f.ppf(1.0 - alpha / 2.0, n - 1, (n - 1) * (k - 1)))
    f_u = f0 * float(stats.f.ppf(1.0 - alpha / 2.0, (n - 1) * (k - 1), n - 1))
    ci_low = round(float(np.clip((f_l - 1.0) / (f_l + k - 1.0), -1.0, 1.0)), 4)
    ci_high = round(float(np.clip((f_u - 1.0) / (f_u + k - 1.0), -1.0, 1.0)), 4)
    return round(r, 4), (ci_low, ci_high)


def _select_one_row_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "patient_hash" not in work.columns:
        work["patient_hash"] = work["pseudo_id"]
    if "is_target_nodule" not in work.columns:
        work["is_target_nodule"] = False
    sort_cols = ["is_target_nodule"] + (["feat_volume_mm3"] if "feat_volume_mm3" in work.columns else [])
    work = work.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
    return work.drop_duplicates(subset=["patient_hash"], keep="first").reset_index(drop=True)


def import_second_observer_masks(
    *,
    store: CacheStore,
    cohort_id: str,
    mask_dir: str | Path,
    observer_id: str = "reader_2",
    imaging_model_id: str = "manual_recontour",
    imaging_model_version: str = "1.0.0",
) -> ToolResult:
    """Import external .nii.gz masks for a second observer matching pseudo_id, register ROIs, and extract features."""
    m_dir = Path(mask_dir)
    if not m_dir.exists() or not m_dir.is_dir():
        return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message=f"复勾 Mask 目录不存在: {m_dir}")

    role_map = store.get_batch_role_map(cohort_id)
    cases = store.list_cases(cohort_id, active_only=True)
    case_by_pid = {c["pseudo_id"]: c for c in cases}

    matched_items: list[dict[str, Any]] = []
    skipped: list[str] = []
    for mask_path in sorted(m_dir.glob("*.nii*")):
        stem = mask_path.name.replace(".nii.gz", "").replace(".nii", "")
        # Accept filenames like SUBJ_XXX.nii.gz or SUBJ_XXX_mask.nii.gz
        pid = stem.split("_mask")[0]
        case = case_by_pid.get(pid)
        if not case or not case.get("nifti_path"):
            skipped.append(mask_path.name)
            continue

        # Anti-leakage: only use INTERNAL_TRAIN cases for ICC stability
        b_role = role_map.get(case["batch_id"], BatchRole.INTERNAL_TRAIN.value)
        if b_role == BatchRole.EXTERNAL_TEST.value:
            skipped.append(f"{mask_path.name} (EXTERNAL_TEST excluded from ICC)")
            continue

        m_img = nib.load(str(mask_path))
        ct_img = nib.load(str(case["nifti_path"]))
        mask_arr = np.asarray(m_img.get_fdata(), dtype=np.uint8) > 0
        if not np.any(mask_arr):
            skipped.append(f"{mask_path.name} (empty mask)")
            continue

        ct_arr = np.asarray(ct_img.get_fdata(), dtype=np.float32)
        spacing = tuple(float(abs(s)) for s in ct_img.header.get_zooms()[:3])
        vox_vol = spacing[0] * spacing[1] * spacing[2]
        coords = np.argwhere(mask_arr)
        mins, maxs = coords.min(axis=0), coords.max(axis=0)
        extents_mm = (maxs - mins + 1) * np.array(spacing)
        vol_mm3 = float(np.count_nonzero(mask_arr) * vox_vol)
        max_diam_mm = float(np.max(extents_mm))
        mean_hu = float(np.mean(ct_arr[mask_arr]))
        mask_hash = hashlib.sha256(mask_path.read_bytes()).hexdigest()[:16]
        roi_id = f"ROI_{pid}_{observer_id}_{mask_hash[:6]}"

        store.upsert_roi(
            roi_id=roi_id,
            cohort_id=cohort_id,
            batch_id=case["batch_id"],
            pseudo_id=pid,
            status=ROIStatus.APPROVED.value,
            source="external_mask",
            mask_path=str(mask_path),
            roi_mask_hash=mask_hash,
            bbox=[int(mins[0]), int(mins[1]), int(mins[2]), int(maxs[0]), int(maxs[1]), int(maxs[2])],
            volume_mm3=round(vol_mm3, 2),
            max_diameter_mm=round(max_diam_mm, 2),
            mean_hu=round(mean_hu, 2),
            lobe_label="UNKNOWN",
            is_target_nodule=True,
            observer_id=observer_id,
        )
        matched_items.append(
            {
                "cohort_id": cohort_id,
                "batch_id": case["batch_id"],
                "batch_role": b_role,
                "observer_id": observer_id,
                "pseudo_id": pid,
                "patient_hash": case["patient_hash"],
                "series_instance_uid": case["series_instance_uid"],
                "roi_id": roi_id,
                "roi_mask_hash": mask_hash,
                "nifti_path": case["nifti_path"],
                "mask_path": str(mask_path),
                "clinical_group": case.get("clinical_group"),
                "manufacturer": case.get("manufacturer", "UNKNOWN"),
                "slice_thickness_mm": case.get("slice_thickness_mm"),
                "lobe_label": "UNKNOWN",
                "is_target_nodule": True,
            }
        )

    if not matched_items:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message="未能匹配到任何有效的 INTERNAL_TRAIN 复勾 Mask 文件。",
            data={"skipped": skipped},
        )

    rad_res = run_radiomics_extraction(
        store=store,
        cohort_id=cohort_id,
        approved_items=matched_items,
        imaging_model_id=imaging_model_id,
        imaging_model_version=imaging_model_version,
    )
    if not rad_res.ok:
        return rad_res

    return ToolResult(
        ok=True,
        message=f"已导入 {len(matched_items)} 例观察者 `{observer_id}` 复勾 Mask 并完成确定性组学特征提取。",
        data={
            "observer_id": observer_id,
            "matched_count": len(matched_items),
            "skipped": skipped,
            "parquet_path": rad_res.data.get("parquet_path"),
        },
    )


def run_icc_stability(
    *,
    output_dir: str | Path,
    feature_parquet_path: str | Path | None = None,
    df_a: pd.DataFrame | None = None,
    df_b: pd.DataFrame | None = None,
    observer_a: str = "primary",
    observer_b: str = "reader_2",
    icc_type: str = "ICC(2,1)",  # "ICC(2,1)" | "ICC(3,1)"
    icc_threshold: float = 0.75,
    min_icc_cases: int = 5,
    dpi: int = 300,
) -> ToolResult:
    """Compute per-feature ICC between two observers on INTERNAL_TRAIN cases and filter unstable features."""
    if df_a is None or df_b is None:
        if not feature_parquet_path or not Path(feature_parquet_path).exists():
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_EMPTY_INPUT,
                message="缺少用于 ICC 检验的特征 Parquet 文件或双观察者特征矩阵。",
            )
        full_df = pd.read_parquet(feature_parquet_path)
        if "active" in full_df.columns:
            full_df = full_df[full_df["active"] == True].copy()  # noqa: E712
        # Anti-leakage: strictly exclude EXTERNAL_TEST from ICC feature selection
        if "batch_role" in full_df.columns:
            full_df = full_df[full_df["batch_role"] != BatchRole.EXTERNAL_TEST.value].copy()
        if "observer_id" not in full_df.columns:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_ICC_SAMPLE_TOO_SMALL,
                message="特征表中未包含 observer_id 列，无法配对双人/双次勾画结果。",
            )
        df_a = full_df[full_df["observer_id"] == observer_a].copy()
        df_b = full_df[full_df["observer_id"] == observer_b].copy()
    else:
        df_a = df_a.copy()
        df_b = df_b.copy()
        if "batch_role" in df_a.columns:
            df_a = df_a[df_a["batch_role"] != BatchRole.EXTERNAL_TEST.value].copy()
        if "batch_role" in df_b.columns:
            df_b = df_b[df_b["batch_role"] != BatchRole.EXTERNAL_TEST.value].copy()

    a_one = _select_one_row_per_patient(df_a)
    b_one = _select_one_row_per_patient(df_b)

    feat_cols_a = {c for c in a_one.columns if c.startswith("feat_") and pd.api.types.is_numeric_dtype(a_one[c])}
    feat_cols_b = {c for c in b_one.columns if c.startswith("feat_") and pd.api.types.is_numeric_dtype(b_one[c])}
    common_feats = sorted(feat_cols_a & feat_cols_b)
    if not common_feats:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_RADIOMICS_FAILED,
            message="两组观察者特征表之间无共同数值型组学特征列。",
        )

    merged = pd.merge(
        a_one[["patient_hash"] + common_feats],
        b_one[["patient_hash"] + common_feats],
        on="patient_hash",
        suffixes=("__a", "__b"),
        how="inner",
    )
    n_paired = int(len(merged))
    if n_paired < min_icc_cases:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_ICC_SAMPLE_TOO_SMALL,
            message=(
                f"双人/双次 ROI 配对病例数不足：当前 {n_paired} 例，至少需要 {min_icc_cases} 例 "
                f"INTERNAL_TRAIN 病例才可进行稳定 ICC 评估。"
            ),
            data={"n_paired": n_paired, "min_icc_cases": min_icc_cases},
        )

    icc_fn = compute_icc_3_1 if icc_type == "ICC(3,1)" else compute_icc_2_1
    rows: list[dict[str, Any]] = []
    stable_features: list[str] = []
    dropped_features: list[str] = []

    for feat in common_feats:
        x = merged[f"{feat}__a"].to_numpy(dtype=np.float64)
        y = merged[f"{feat}__b"].to_numpy(dtype=np.float64)
        icc_val, (ci_l, ci_u) = icc_fn(x, y)
        passed = bool(icc_val is not None and icc_val >= icc_threshold)
        if passed:
            stable_features.append(feat)
        else:
            dropped_features.append(feat)
        rows.append(
            {
                "feature": feat,
                "icc_type": icc_type,
                "icc_value": icc_val,
                "ci_95_low": ci_l,
                "ci_95_high": ci_u,
                "threshold": icc_threshold,
                "passed": passed,
                "status": "STABLE" if passed else ("ZERO_VARIANCE" if icc_val is None else "UNSTABLE"),
            }
        )

    rows.sort(key=lambda r: (r["icc_value"] is not None, r["icc_value"] or -2.0), reverse=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    safe_dpi = 600 if int(dpi) >= 600 else 300

    icc_csv_path = out_dir / "icc_table.csv"
    pd.DataFrame(rows).to_csv(icc_csv_path, index=False, encoding="utf-8-sig")

    # Publication-ready horizontal bar plot
    plot_rows = [r for r in rows if r["icc_value"] is not None][:30]
    fig, ax = plt.subplots(figsize=(6.8, max(3.5, 0.28 * len(plot_rows) + 1.2)))
    if plot_rows:
        labels = [r["feature"].replace("feat_", "") for r in reversed(plot_rows)]
        vals = [float(r["icc_value"]) for r in reversed(plot_rows)]
        colors = ["#0f766e" if v >= icc_threshold else "#dc2626" for v in vals]
        ax.barh(labels, vals, color=colors, alpha=0.88)
    ax.axvline(icc_threshold, color="#b91c1c", linestyle="--", linewidth=1.3, label=f"Threshold = {icc_threshold:.2f}")
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel(f"{icc_type} Value")
    ax.set_title(
        f"Inter-Observer Feature Stability ({observer_a} vs {observer_b}, N={n_paired})\n"
        f"Retained: {len(stable_features)}/{len(common_feats)} (ICC >= {icc_threshold:.2f})",
        fontsize=10,
    )
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    plot_path = fig_dir / f"icc_stability_{safe_dpi}dpi.png"
    fig.savefig(plot_path, dpi=safe_dpi)
    plt.close(fig)

    payload = {
        "observer_a": observer_a,
        "observer_b": observer_b,
        "icc_type": icc_type,
        "icc_threshold": icc_threshold,
        "n_paired_patients": n_paired,
        "n_total_features": len(common_feats),
        "n_stable_features": len(stable_features),
        "n_dropped_features": len(dropped_features),
        "stable_features": stable_features,
        "dropped_features": dropped_features,
        "feature_results": rows,
        "icc_table_path": str(icc_csv_path),
        "icc_plot_path": str(plot_path),
        "non_diagnostic_disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }
    report_path = out_dir / "icc_report.json"
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["icc_report_path"] = str(report_path)

    if not stable_features:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NO_STABLE_FEATURES,
            message=f"所有 {len(common_feats)} 项特征的 {icc_type} 均低于阈值 {icc_threshold:.2f}，已阻断下游建模，请复核双人 ROI 勾画一致性。",
            data=payload,
        )

    return ToolResult(
        ok=True,
        message=(
            f"ICC 稳定性检验完成（{icc_type}，配对 N={n_paired}）：保留 {len(stable_features)}/{len(common_feats)} 项稳定特征"
            f"（ICC >= {icc_threshold:.2f}），剔除 {len(dropped_features)} 项不稳定特征。"
        ),
        data=payload,
    )
