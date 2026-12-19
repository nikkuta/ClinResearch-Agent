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


def _try_dcm2niix(desensitized_dir: Path, output_nifti_path: Path) -> bool:
    import shutil
    import subprocess

    exe = shutil.which("dcm2niix")
    if not exe:
        return False
    output_nifti_path.parent.mkdir(parents=True, exist_ok=True)
    stem = output_nifti_path.name
    if stem.endswith(".nii.gz"):
        stem = stem[:-7]
    elif stem.endswith(".nii"):
        stem = stem[:-4]
    proc = subprocess.run(
        [exe, "-z", "y", "-f", stem, "-o", str(output_nifti_path.parent), str(desensitized_dir)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return proc.returncode == 0 and output_nifti_path.exists()


def dicom_series_to_nifti(
    desensitized_dir: str | Path,
    output_nifti_path: str | Path,
    *,
    cleanup_intermediate_dicoms: bool = False,
) -> Path:
    """Convert a desensitized DICOM directory to a standard 3D NIfTI (.nii.gz) volume.

    Tries native `dcm2niix` binary first when available, falling back to deterministic
    ImagePositionPatient/InstanceNumber stacking. Optionally cleans intermediate desensitized
    DICOM slices after `.nii.gz` is verified on disk (512GB SSD protection).
    """
    src_dir = Path(desensitized_dir)
    out_path = Path(output_nifti_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    converted = _try_dcm2niix(src_dir, out_path)
    if not converted:
        dcm_files = sorted(src_dir.glob("*.dcm"))
        if not dcm_files:
            raise FileNotFoundError(f"No DICOM slices found in {desensitized_dir}")

        datasets = [pydicom.dcmread(str(p)) for p in dcm_files]

        def _sort_key(d: pydicom.Dataset) -> tuple[float, float]:
            ipp = getattr(d, "ImagePositionPatient", None)
            z_pos = float(ipp[2]) if (ipp is not None and len(ipp) >= 3) else 0.0
            inst = float(getattr(d, "InstanceNumber", 0))
            return (z_pos, inst)

        datasets.sort(key=_sort_key)

        slices = []
        for ds in datasets:
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            slices.append(arr * slope + intercept)

        vol_zyx = np.stack(slices, axis=0)
        vol_xyz = np.transpose(vol_zyx, (2, 1, 0))

        ps = getattr(datasets[0], "PixelSpacing", [1.0, 1.0])
        dx = float(ps[0]) if len(ps) >= 1 else 1.0
        dy = float(ps[1]) if len(ps) >= 2 else 1.0
        dz = float(getattr(datasets[0], "SliceThickness", 1.0) or 1.0)
        affine = np.diag([dx, dy, dz, 1.0])
        nib.save(nib.Nifti1Image(vol_xyz, affine), str(out_path))

    if cleanup_intermediate_dicoms and out_path.exists() and out_path.stat().st_size > 0:
        for dcm_file in src_dir.glob("*.dcm"):
            try:
                dcm_file.unlink()
            except OSError:
                pass
    return out_path


def assess_image_quality(nifti_path: str | Path) -> dict[str, Any]:
    """Deterministic image-level QC: slice count, intensity range, and inter-slice motion/artifact score."""
    vol = np.asarray(nib.load(str(nifti_path)).get_fdata(), dtype=np.float32)
    nz = int(vol.shape[2]) if vol.ndim == 3 else 1
    if nz >= 2:
        diffs = np.abs(np.diff(vol, axis=2))
        inter_slice_mad = float(np.median(diffs))
        global_std = float(np.std(vol)) + 1e-5
        artifact_score = round(min(1.0, inter_slice_mad / global_std), 4)
    else:
        artifact_score = 0.0
    bg_std = float(np.std(vol[vol < -500])) if np.any(vol < -500) else float(np.std(vol))
    snr_est = round(float(abs(np.mean(vol)) / max(bg_std, 1.0)), 2)
    return {
        "slice_count": nz,
        "volume_shape": list(vol.shape),
        "snr_estimate": snr_est,
        "artifact_score": artifact_score,
        "artifact_risk": "HIGH" if artifact_score > 0.65 else "LOW",
    }


def get_nifti_slice_count(nifti_path: str | Path) -> int:
    img = nib.load(str(nifti_path))
    return int(img.shape[2]) if len(img.shape) >= 3 else 1


def render_slice_preview_png(
    nifti_path: str | Path,
    mask_path: str | Path | None,
    output_png_path: str | Path,
    *,
    slice_z: int | None = None,
    window_width: float = 1500.0,
    window_level: float = -600.0,
    show_mask: bool = True,
    mask_alpha: float = 0.55,
) -> Path:
    """Render an axial 2D CT slice with configurable window/level and optional green ROI overlay."""
    vol = np.asarray(nib.load(str(nifti_path)).get_fdata(), dtype=np.float32)
    mask: np.ndarray | None = None
    if show_mask and mask_path and Path(mask_path).exists():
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
            alpha = max(0.0, min(1.0, float(mask_alpha)))
            keep = 1.0 - alpha
            rgb[m2d, 0] = (rgb[m2d, 0].astype(np.float32) * keep).astype(np.uint8)
            rgb[m2d, 1] = np.clip(rgb[m2d, 1].astype(np.float32) * keep + 255.0 * alpha, 0, 255).astype(np.uint8)
            rgb[m2d, 2] = (rgb[m2d, 2].astype(np.float32) * keep).astype(np.uint8)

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

    import os as _os

    if (
        ("totalsegmentator_lung" in model_ids or "monai_lung_nodule" in model_ids)
        and _os.environ.get("CLINRESEARCH_AUTO_UNLOAD_OLLAMA", "0").strip() == "1"
        and not simulate_oom
    ):
        from src.agent.llm_client import unload_ollama_if_running

        unload_ollama_if_running(
            base_url=_os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            timeout_seconds=3.0,
        )

    backends: dict[str, str] = {}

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
        try:
            ts_payload = json.loads(res.data["stdout"].strip().splitlines()[-1])
            backends["totalsegmentator_lung"] = str(ts_payload.get("backend", "unknown"))
            if ts_payload.get("warning"):
                warnings.append(str(ts_payload["warning"]))
        except Exception:
            backends["totalsegmentator_lung"] = "unknown"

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
        backends["monai_lung_nodule"] = str(payload.get("backend", "unknown"))
        if payload.get("warning"):
            warnings.append(str(payload["warning"]))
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
            data={
                "roi_candidates": [],
                "lung_mask_path": str(lung_mask_path) if lung_mask_path else None,
                "backends": backends,
            },
            warnings=warnings,
        )

    return ToolResult(
        ok=True,
        message=f"病例 {pseudo_id} 影像推理完成，共检出 {len(roi_candidates)} 个物理候选区域。",
        data={
            "roi_candidates": roi_candidates,
            "lung_mask_path": str(lung_mask_path) if lung_mask_path else None,
            "backends": backends,
        },
        warnings=warnings,
    )
