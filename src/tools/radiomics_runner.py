"""Deterministic CPU-parallel IBSI-style radiomics feature extraction with Parquet cache hit reuse."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage, stats

from src.core.cache_store import CacheStore
from src.core.contracts import ErrorCode, ToolResult, compute_cache_key

DEFAULT_PARAMS_PRESET = "ibsi_ct_v1"
RADIOMICS_PARAMS_HASH = hashlib.sha256(DEFAULT_PARAMS_PRESET.encode("utf-8")).hexdigest()[:16]


def _extract_single_roi_features(item: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract deterministic shape, first-order, and GLCM texture features for one approved ROI."""
    nifti_path = Path(item["nifti_path"])
    mask_path = Path(item["mask_path"])
    pseudo_id = item["pseudo_id"]
    roi_id = item["roi_id"]

    try:
        ct_img = nib.load(str(nifti_path))
        m_img = nib.load(str(mask_path))
    except Exception as exc:
        return None, {
            "pseudo_id": pseudo_id,
            "roi_id": roi_id,
            "error_code": ErrorCode.ERR_RADIOMICS_FAILED.value,
            "detail": f"无法读取影像或 Mask: {exc}",
        }

    if ct_img.shape != m_img.shape:
        return None, {
            "pseudo_id": pseudo_id,
            "roi_id": roi_id,
            "error_code": ErrorCode.ERR_MASK_IMAGE_GEOMETRY_MISMATCH.value,
            "detail": f"Mask 维度 {m_img.shape} 与 CT 维度 {ct_img.shape} 不匹配。",
        }

    vol = np.asarray(ct_img.get_fdata(), dtype=np.float32)
    mask = np.asarray(m_img.get_fdata(), dtype=np.uint8) > 0
    vox_count = int(np.count_nonzero(mask))
    if vox_count < 4:
        return None, {
            "pseudo_id": pseudo_id,
            "roi_id": roi_id,
            "error_code": ErrorCode.ERR_RADIOMICS_FAILED.value,
            "detail": f"ROI 体素数过少 ({vox_count})，无法稳定计算组学特征。",
        }

    spacing = tuple(float(abs(s)) for s in ct_img.header.get_zooms()[:3])
    vox_vol = spacing[0] * spacing[1] * spacing[2]
    vals = vol[mask].astype(np.float64)

    # 1. Shape features
    coords = np.argwhere(mask)
    mins, maxs = coords.min(axis=0), coords.max(axis=0)
    extents_mm = (maxs - mins + 1) * np.array(spacing)
    volume_mm3 = float(vox_count * vox_vol)
    max_diameter_mm = float(np.max(extents_mm))
    min_extent = float(max(np.min(extents_mm), 1e-3))
    elongation = float(min_extent / max(max_diameter_mm, 1e-3))

    # Surface voxel estimate
    eroded = ndimage.binary_erosion(mask)
    surface_vox = int(np.count_nonzero(mask ^ eroded))
    face_area = float((spacing[0] * spacing[1] + spacing[1] * spacing[2] + spacing[0] * spacing[2]) / 3.0)
    surface_area_mm2 = float(max(surface_vox * face_area * 2.0, 1e-3))
    sphericity = float(min(1.0, (np.pi ** (1.0 / 3.0) * (6.0 * volume_mm3) ** (2.0 / 3.0)) / surface_area_mm2))

    # 2. First-order intensity features
    mean_hu = float(np.mean(vals))
    median_hu = float(np.median(vals))
    std_hu = float(np.std(vals))
    p10_hu = float(np.percentile(vals, 10))
    p90_hu = float(np.percentile(vals, 90))
    skewness = float(stats.skew(vals)) if std_hu > 1e-6 else 0.0
    kurtosis = float(stats.kurtosis(vals)) if std_hu > 1e-6 else 0.0
    energy = float(np.sum((vals + 1000.0) ** 2))

    hist, _ = np.histogram(vals, bins=16)
    probs = hist[hist > 0] / float(vox_count)
    entropy = float(-np.sum(probs * np.log2(probs)))

    # 3. 3D GLCM-style texture features (quantized to 16 gray levels along x-offset=1)
    v_min, v_max = float(vals.min()), float(vals.max())
    if v_max - v_min > 1e-5:
        q_vol = np.clip(((vol - v_min) / (v_max - v_min) * 15.0).astype(np.int32), 0, 15)
    else:
        q_vol = np.zeros(vol.shape, dtype=np.int32)

    valid_pairs = mask[:-1, :, :] & mask[1:, :, :]
    if np.any(valid_pairs):
        i_vals = q_vol[:-1, :, :][valid_pairs]
        j_vals = q_vol[1:, :, :][valid_pairs]
        glcm = np.zeros((16, 16), dtype=np.float64)
        np.add.at(glcm, (i_vals, j_vals), 1.0)
        np.add.at(glcm, (j_vals, i_vals), 1.0)
        glcm /= max(glcm.sum(), 1.0)
        ii, jj = np.indices((16, 16))
        glcm_contrast = float(np.sum(glcm * ((ii - jj) ** 2)))
        glcm_homogeneity = float(np.sum(glcm / (1.0 + np.abs(ii - jj))))
        glcm_energy = float(np.sum(glcm**2))
    else:
        glcm_contrast, glcm_homogeneity, glcm_energy = 0.0, 1.0, 1.0

    row = {
        "cache_key": item["cache_key"],
        "cohort_id": item["cohort_id"],
        "batch_id": item["batch_id"],
        "batch_role": item.get("batch_role", "INTERNAL_TRAIN"),
        "observer_id": item.get("observer_id", "primary"),
        "pseudo_id": pseudo_id,
        "patient_hash": item["patient_hash"],
        "roi_id": roi_id,
        "clinical_group": item.get("clinical_group"),
        "manufacturer": item.get("manufacturer", "UNKNOWN"),
        "slice_thickness_mm": item.get("slice_thickness_mm"),
        "lobe_label": item.get("lobe_label", "UNKNOWN"),
        "is_target_nodule": bool(item.get("is_target_nodule", False)),
        "active": True,
        "feat_volume_mm3": round(volume_mm3, 4),
        "feat_max_diameter_mm": round(max_diameter_mm, 4),
        "feat_surface_area_mm2": round(surface_area_mm2, 4),
        "feat_sphericity": round(sphericity, 4),
        "feat_elongation": round(elongation, 4),
        "feat_mean_hu": round(mean_hu, 4),
        "feat_median_hu": round(median_hu, 4),
        "feat_std_hu": round(std_hu, 4),
        "feat_p10_hu": round(p10_hu, 4),
        "feat_p90_hu": round(p90_hu, 4),
        "feat_skewness": round(skewness, 4),
        "feat_kurtosis": round(kurtosis, 4),
        "feat_energy": round(energy, 4),
        "feat_entropy": round(entropy, 4),
        "feat_glcm_contrast": round(glcm_contrast, 4),
        "feat_glcm_homogeneity": round(glcm_homogeneity, 4),
        "feat_glcm_energy": round(glcm_energy, 4),
    }
    return row, None


def run_radiomics_extraction(
    *,
    store: CacheStore,
    cohort_id: str,
    approved_items: list[dict[str, Any]],
    imaging_model_id: str = "monai_lung_nodule",
    imaging_model_version: str = "1.0.0",
    params_preset: str = DEFAULT_PARAMS_PRESET,
    max_workers: int = 4,
) -> ToolResult:
    """Extract features in parallel on CPU, reusing Parquet cache whenever cache_key matches."""
    if not approved_items:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NO_APPROVED_ROI,
            message="无已签批有效 ROI，无法执行组学特征提取。",
        )

    params_hash = hashlib.sha256(params_preset.encode("utf-8")).hexdigest()[:16]
    cached_keys = store.get_cached_keys(cohort_id)

    to_compute: list[dict[str, Any]] = []
    cache_hit_count = 0

    for item in approved_items:
        ckey = compute_cache_key(
            pseudo_id=item["pseudo_id"],
            series_instance_uid=item["series_instance_uid"],
            imaging_model_id=imaging_model_id,
            imaging_model_version=imaging_model_version,
            roi_mask_hash=item["roi_mask_hash"],
            radiomics_params_hash=params_hash,
        )
        enriched = {**item, "cohort_id": cohort_id, "cache_key": ckey}
        if ckey in cached_keys:
            cache_hit_count += 1
        else:
            to_compute.append(enriched)

    new_rows: list[dict[str, Any]] = []
    failed_cases: list[dict[str, Any]] = []

    if to_compute:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(to_compute))) as pool:
            for row, err in pool.map(_extract_single_roi_features, to_compute):
                if row is not None:
                    new_rows.append(row)
                if err is not None:
                    failed_cases.append(err)

    parquet_path = store.feature_parquet_path(cohort_id)
    if new_rows:
        parquet_path = store.upsert_features(cohort_id, pd.DataFrame(new_rows))

    full_df = store.load_features(cohort_id)
    feature_cols = [c for c in full_df.columns if c.startswith("feat_")]

    if not new_rows and cache_hit_count == 0 and failed_cases:
        first_err = failed_cases[0]["error_code"]
        return ToolResult(
            ok=False,
            error_code=ErrorCode(first_err),
            message=f"所有病例组学特征提取均失败（共 {len(failed_cases)} 例）。",
            data={
                "feature_parquet_path": str(parquet_path),
                "feature_count": 0,
                "cache_hit_count": 0,
                "recomputed_count": 0,
                "failed_cases": failed_cases,
            },
        )

    return ToolResult(
        ok=True,
        message=f"组学特征提取完成：命中缓存 {cache_hit_count} 例，增量计算 {len(new_rows)} 例，失败 {len(failed_cases)} 例。",
        data={
            "feature_parquet_path": str(parquet_path),
            "feature_count": len(feature_cols),
            "cache_hit_count": cache_hit_count,
            "recomputed_count": len(new_rows),
            "failed_cases": failed_cases,
        },
    )
