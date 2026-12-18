"""Deterministic DICOM-to-NIfTI conversion, Model Registry loading, and GPU-isolated imaging runner."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom
import yaml
from PIL import Image

from src.core.contracts import ErrorCode, ToolResult
from src.core.gpu_mutex import GPUMutex

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = REPO_ROOT / "configs" / "model_registry.yaml"


def load_model_registry(registry_path: Path | str = DEFAULT_REGISTRY_PATH) -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(Path(registry_path).read_text(encoding="utf-8")) or {}
    return {m["model_id"]: m for m in raw.get("models", [])}


def dicom_series_to_nifti(desensitized_dir: str | Path, output_nifti_path: str | Path) -> Path:
    """Convert a desensitized DICOM directory to a standard 3D NIfTI (.nii.gz) volume."""
    dcm_files = sorted(Path(desensitized_dir).glob("*.dcm"))
    if not dcm_files:
        raise FileNotFoundError(f"No DICOM slices found in {desensitized_dir}")

    datasets = [pydicom.dcmread(str(p)) for p in dcm_files]
    datasets.sort(key=lambda d: float(getattr(d, "InstanceNumber", 0)))

    slices = []
    for ds in datasets:
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        slices.append(arr * slope + intercept)

    # Stack to (X, Y, Z)
    vol_zyx = np.stack(slices, axis=0)
    vol_xyz = np.transpose(vol_zyx, (2, 1, 0))

    ps = getattr(datasets[0], "PixelSpacing", [1.0, 1.0])
    dx = float(ps[0]) if len(ps) >= 1 else 1.0
    dy = float(ps[1]) if len(ps) >= 2 else 1.0
    dz = float(getattr(datasets[0], "SliceThickness", 1.0) or 1.0)
    affine = np.diag([dx, dy, dz, 1.0])

    out_path = Path(output_nifti_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol_xyz, affine), str(out_path))
    return out_path


def render_slice_preview_png(
    nifti_path: str | Path,
    mask_path: str | Path | None,
    output_png_path: str | Path,
    *,
    slice_z: int | None = None,
    window_width: float = 1500.0,
    window_level: float = -600.0,
) -> Path:
    """Render an axial 2D CT slice with optional green ROI contour overlay."""
    vol = np.asarray(nib.load(str(nifti_path)).get_fdata(), dtype=np.float32)
    mask: np.ndarray | None = None
    if mask_path and Path(mask_path).exists():
        mask = np.asarray(nib.load(str(mask_path)).get_fdata(), dtype=np.uint8) > 0

    nz = vol.shape[2]
    if slice_z is None:
        if mask is not None and np.any(mask):
            z_counts = mask.sum(axis=(0, 1))
            slice_z = int(np.argmax(z_counts))
        else:
            slice_z = nz // 2
    slice_z = max(0, min(nz - 1, int(slice_z)))

    sl = vol[:, :, slice_z].T
    low = window_level - window_width / 2.0
    high = window_level + window_width / 2.0
    norm = np.clip((sl - low) / max(high - low, 1e-5), 0.0, 1.0)
    gray = (norm * 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)

    if mask is not None and mask.shape == vol.shape:
        m2d = mask[:, :, slice_z].T
        if np.any(m2d):
            # Highlight ROI in semi-transparent bright green
            rgb[m2d, 0] = (rgb[m2d, 0].astype(np.float32) * 0.4).astype(np.uint8)
            rgb[m2d, 1] = np.clip(rgb[m2d, 1].astype(np.float32) * 0.4 + 155, 0, 255).astype(np.uint8)
            rgb[m2d, 2] = (rgb[m2d, 2].astype(np.float32) * 0.4).astype(np.uint8)

    out_png = Path(output_png_path)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(str(out_png))
    return out_png


def run_imaging_pipeline_for_case(
    *,
    pseudo_id: str,
    nifti_path: str | Path,
    output_dir: str | Path,
    model_ids: list[str],
    gpu_mutex: GPUMutex | None = None,
    external_mask_path: str | Path | None = None,
    timeout_seconds: float = 120.0,
    simulate_oom: bool = False,
    simulate_timeout: float = 0.0,
    registry_path: Path | str = DEFAULT_REGISTRY_PATH,
) -> ToolResult:
    """Run selected imaging models serially in isolated subprocesses under gpu_mutex."""
    registry = load_model_registry(registry_path)
    mutex = gpu_mutex or GPUMutex()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nifti_p = Path(nifti_path)

    # Support importing external pre-segmented .nii.gz mask directly (skipping GPU segmentation)
    if external_mask_path is not None:
        ext_p = Path(external_mask_path)
        ct_img = nib.load(str(nifti_p))
        m_img = nib.load(str(ext_p))
        if ct_img.shape != m_img.shape:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_MASK_IMAGE_GEOMETRY_MISMATCH,
                message=f"外部 Mask 尺寸 {m_img.shape} 与 CT 尺寸 {ct_img.shape} 不匹配。",
            )
        vol = np.asarray(ct_img.get_fdata(), dtype=np.float32)
        mask = np.asarray(m_img.get_fdata(), dtype=np.uint8) > 0
        vox = int(np.count_nonzero(mask))
        if vox == 0:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_EMPTY_MASK,
                message="导入的外部 Mask 为全空。",
            )
        spacing = tuple(float(abs(s)) for s in ct_img.header.get_zooms()[:3])
        coords = np.argwhere(mask)
        mins, maxs = coords.min(axis=0), coords.max(axis=0)
        bbox = [int(mins[2]), int(mins[1]), int(mins[0]), int(maxs[2]), int(maxs[1]), int(maxs[0])]
        roi_id = f"{pseudo_id}_EXT_01"
        preview = render_slice_preview_png(nifti_p, ext_p, out_dir / f"{roi_id}_preview.png")
        cand = {
            "roi_id": roi_id,
            "pseudo_id": pseudo_id,
            "source": "external_mask",
            "mask_path": str(ext_p),
            "roi_mask_hash": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
            "bbox": bbox,
            "volume_mm3": round(float(vox * spacing[0] * spacing[1] * spacing[2]), 2),
            "max_diameter_mm": round(float(np.max((maxs - mins + 1) * np.array(spacing))), 2),
            "mean_hu": round(float(np.mean(vol[mask])), 2),
            "lobe_label": "UNKNOWN",
            "qa_flags": [],
            "preview_png": str(preview),
        }
        return ToolResult(
            ok=True,
            message="已导入外部 Mask 并完成几何对齐校验（跳过 GPU 分割）。",
            data={"roi_candidates": [cand], "lung_mask_path": None},
        )

    lung_mask_path: Path | None = None
    warnings: list[str] = []

    # Step 1: Lung/lobe anatomy segmentation (optional)
    if "totalsegmentator_lung" in model_ids:
        entry = registry["totalsegmentator_lung"]
        script = REPO_ROOT / entry["cli_entrypoint"]
        lung_mask_path = out_dir / f"{pseudo_id}_lung_lobes.nii.gz"
        cmd = [sys.executable, str(script), "--input", str(nifti_p), "--output", str(lung_mask_path)]
        if simulate_oom:
            cmd.append("--simulate-oom")
        res = mutex.run_gpu_subprocess(cmd, timeout_seconds=timeout_seconds)
        if not res.ok:
            return res

    # Step 2: Lung nodule quantitative detection/segmentation
    roi_candidates: list[dict[str, Any]] = []
    if "monai_lung_nodule" in model_ids:
        entry = registry["monai_lung_nodule"]
        script = REPO_ROOT / entry["cli_entrypoint"]
        cmd = [
            sys.executable,
            str(script),
            "--input",
            str(nifti_p),
            "--output-dir",
            str(out_dir),
            "--pseudo-id",
            pseudo_id,
        ]
        if lung_mask_path and lung_mask_path.exists():
            cmd.extend(["--lung-mask", str(lung_mask_path)])
        if simulate_oom:
            cmd.append("--simulate-oom")
        if simulate_timeout > 0:
            cmd.extend(["--simulate-timeout", str(simulate_timeout)])

        res = mutex.run_gpu_subprocess(cmd, timeout_seconds=timeout_seconds)
        if not res.ok:
            return res

        payload = json.loads(res.data["stdout"].strip().splitlines()[-1])
        roi_candidates = payload.get("roi_candidates", [])
        for cand in roi_candidates:
            preview = render_slice_preview_png(
                nifti_p, cand["mask_path"], out_dir / f"{cand['roi_id']}_preview.png"
            )
            cand["preview_png"] = str(preview)
            if "OUTSIDE_LUNG" in cand.get("qa_flags", []):
                warnings.append(f"{cand['roi_id']} 位于肺实质外，已标红待 M4 复核。")

    if not roi_candidates:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_MASK,
            message=f"病例 {pseudo_id} 未自动检出候选结节（空 Mask），请在 M4 使用单点补漏手动定位。",
            data={"roi_candidates": [], "lung_mask_path": str(lung_mask_path) if lung_mask_path else None},
            warnings=warnings,
        )

    return ToolResult(
        ok=True,
        message=f"病例 {pseudo_id} 影像推理完成，共检出 {len(roi_candidates)} 个物理候选区域。",
        data={
            "roi_candidates": roi_candidates,
            "lung_mask_path": str(lung_mask_path) if lung_mask_path else None,
        },
        warnings=warnings,
    )
