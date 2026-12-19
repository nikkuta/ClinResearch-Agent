"""Pure-CPU 3-plane MPR (Axial/Coronal/Sagittal) slice renderer with multi-label mask controls."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image

from src.core.contracts import ErrorCode, ToolResult

VALID_PLANES = ("axial", "coronal", "sagittal")

# Fixed high-contrast color palette (RGB 0..255) for 5 lung lobes + lesion ROI
LUNG_LOBE_INFO: dict[int, dict[str, Any]] = {
    1: {"code": "RUL", "name": "右肺上叶 (RUL)", "rgb": (59, 130, 246), "hex": "#3b82f6"},
    2: {"code": "RML", "name": "右肺中叶 (RML)", "rgb": (14, 165, 233), "hex": "#0ea5e9"},
    3: {"code": "RLL", "name": "右肺下叶 (RLL)", "rgb": (99, 102, 241), "hex": "#6366f1"},
    4: {"code": "LUL", "name": "左肺上叶 (LUL)", "rgb": (168, 85, 247), "hex": "#a855f7"},
    5: {"code": "LLL", "name": "左肺下叶 (LLL)", "rgb": (236, 72, 153), "hex": "#ec4899"},
}
ROI_COLOR_RGB = (34, 197, 94)
ROI_COLOR_HEX = "#22c55e"


def resolve_lung_mask_path(case_row: dict[str, Any], base_work: Path) -> Path | None:
    """Resolve lung/lobe mask NIfTI path from case metadata or standard imaging directory fallback."""
    stored = case_row.get("lung_mask_path")
    if stored and Path(stored).exists():
        return Path(stored)
    cohort_id = case_row.get("cohort_id")
    batch_id = case_row.get("batch_id")
    pseudo_id = case_row.get("pseudo_id")
    if cohort_id and batch_id and pseudo_id:
        cand = base_work / "batches" / cohort_id / batch_id / "imaging" / pseudo_id / "rois" / f"{pseudo_id}_lung_lobes.nii.gz"
        if cand.exists():
            return cand
    return None


def _extract_plane_2d(arr: np.ndarray, plane: str, idx: int) -> np.ndarray:
    """Extract a 2D slice oriented for radiological viewing across axial, coronal, or sagittal planes."""
    if plane == "axial":
        return arr[:, :, idx].T
    if plane == "coronal":
        return np.flipud(arr[:, idx, :].T)
    if plane == "sagittal":
        return np.flipud(arr[idx, :, :].T)
    raise ValueError(f"Unsupported plane: {plane}")


def _plane_axis(plane: str) -> int:
    if plane == "axial":
        return 2
    if plane == "coronal":
        return 1
    if plane == "sagittal":
        return 0
    raise ValueError(f"Unsupported plane: {plane}")


def get_volume_meta(
    nifti_path: str | Path,
    *,
    lung_mask_path: str | Path | None = None,
    rois: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return deterministic volume shape, physical spacing, and available mask layers."""
    img = nib.load(str(nifti_path))
    shape = [int(x) for x in img.shape[:3]]
    zooms = [round(float(z), 4) for z in img.header.get_zooms()[:3]]

    has_lung = bool(lung_mask_path and Path(lung_mask_path).exists())
    present_lobes: list[dict[str, Any]] = []
    if has_lung:
        lobe_arr = np.asarray(nib.load(str(lung_mask_path)).get_fdata(), dtype=np.int32)
        uniq = set(int(v) for v in np.unique(lobe_arr) if int(v) > 0)
        for lid, info in LUNG_LOBE_INFO.items():
            if lid in uniq:
                present_lobes.append(
                    {
                        "label_id": lid,
                        "code": info["code"],
                        "name": info["name"],
                        "color": info["hex"],
                        "voxels": int(np.count_nonzero(lobe_arr == lid)),
                    }
                )

    roi_items: list[dict[str, Any]] = []
    for r in rois or []:
        bbox = r.get("bbox") or []
        # bbox is stored as [z0, y0, x0, z1, y1, x1] in contracts/adapters
        if len(bbox) == 6:
            cx = int((bbox[2] + bbox[5]) // 2)
            cy = int((bbox[1] + bbox[4]) // 2)
            cz = int((bbox[0] + bbox[3]) // 2)
        else:
            cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
        roi_items.append(
            {
                "roi_id": r["roi_id"],
                "status": r.get("status"),
                "lobe_label": r.get("lobe_label", "UNKNOWN"),
                "is_target_nodule": bool(r.get("is_target_nodule", False)),
                "volume_mm3": r.get("volume_mm3"),
                "color": ROI_COLOR_HEX,
                "centroid_xyz": [
                    max(0, min(shape[0] - 1, cx)),
                    max(0, min(shape[1] - 1, cy)),
                    max(0, min(shape[2] - 1, cz)),
                ],
            }
        )

    return {
        "shape": shape,
        "spacing_mm": zooms,
        "planes": {
            "axial": {"axis": 2, "slice_count": shape[2], "default_index": shape[2] // 2},
            "coronal": {"axis": 1, "slice_count": shape[1], "default_index": shape[1] // 2},
            "sagittal": {"axis": 0, "slice_count": shape[0], "default_index": shape[0] // 2},
        },
        "has_lung_mask": has_lung,
        "lung_labels": present_lobes,
        "rois": roi_items,
    }


def _render_mpr_rgb(
    vol: np.ndarray,
    *,
    plane: str,
    slice_index: int | None,
    window_width: float,
    window_level: float,
    lung_mask: np.ndarray | None,
    roi_mask: np.ndarray | None,
    show_lung: bool,
    lung_alpha: float,
    lung_labels: set[int] | None,
    show_roi: bool,
    roi_alpha: float,
) -> tuple[np.ndarray, int, int]:
    axis = _plane_axis(plane)
    n_slices = int(vol.shape[axis])

    if slice_index is None:
        if roi_mask is not None and np.any(roi_mask):
            sum_axes = tuple(i for i in range(3) if i != axis)
            counts = roi_mask.sum(axis=sum_axes)
            idx = int(np.argmax(counts))
        else:
            idx = n_slices // 2
    else:
        idx = int(slice_index)
    idx = max(0, min(n_slices - 1, idx))

    sl = _extract_plane_2d(vol, plane, idx)
    low = window_level - window_width / 2.0
    high = window_level + window_width / 2.0
    norm = np.clip((sl - low) / max(high - low, 1e-5), 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)

    if show_lung and lung_mask is not None and lung_mask.shape == vol.shape:
        la = max(0.0, min(1.0, float(lung_alpha)))
        if la > 0.0:
            l2d = _extract_plane_2d(lung_mask, plane, idx)
            keep = 1.0 - la
            for lid, info in LUNG_LOBE_INFO.items():
                if lung_labels is not None and lid not in lung_labels:
                    continue
                sel = l2d == lid
                if np.any(sel):
                    cr, cg, cb = info["rgb"]
                    rgb[sel, 0] = rgb[sel, 0] * keep + cr * la
                    rgb[sel, 1] = rgb[sel, 1] * keep + cg * la
                    rgb[sel, 2] = rgb[sel, 2] * keep + cb * la
            # Fallback if lung mask uses binary/other positive label outside 1..5
            if lung_labels is None:
                other = l2d > 5
                if np.any(other):
                    rgb[other, 0] = rgb[other, 0] * keep + 56.0 * la
                    rgb[other, 1] = rgb[other, 1] * keep + 189.0 * la
                    rgb[other, 2] = rgb[other, 2] * keep + 248.0 * la

    if show_roi and roi_mask is not None and roi_mask.shape == vol.shape:
        ra = max(0.0, min(1.0, float(roi_alpha)))
        if ra > 0.0:
            r2d = _extract_plane_2d(roi_mask, plane, idx) > 0
            if np.any(r2d):
                keep = 1.0 - ra
                rr, rg, rb = ROI_COLOR_RGB
                rgb[r2d, 0] = rgb[r2d, 0] * keep + rr * ra
                rgb[r2d, 1] = rgb[r2d, 1] * keep + rg * ra
                rgb[r2d, 2] = rgb[r2d, 2] * keep + rb * ra

    return np.clip(rgb, 0.0, 255.0).astype(np.uint8), idx, n_slices


def render_mpr_slice_png(
    nifti_path: str | Path,
    output_png_path: str | Path,
    *,
    plane: str = "axial",
    slice_index: int | None = None,
    window_width: float = 1500.0,
    window_level: float = -600.0,
    lung_mask_path: str | Path | None = None,
    roi_mask_path: str | Path | None = None,
    show_lung: bool = False,
    lung_alpha: float = 0.25,
    lung_labels: set[int] | None = None,
    show_roi: bool = True,
    roi_alpha: float = 0.55,
) -> ToolResult:
    """Render an Axial, Coronal, or Sagittal 2D CT slice with independent multi-label mask controls."""
    plane_norm = (plane or "axial").strip().lower()
    if plane_norm not in VALID_PLANES:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_INVALID_PLANE,
            message=f"非法切面参数 '{plane}'，仅支持 {list(VALID_PLANES)}。",
        )

    vol = np.asarray(nib.load(str(nifti_path)).get_fdata(), dtype=np.float32)
    lung_arr: np.ndarray | None = None
    if show_lung and lung_mask_path and Path(lung_mask_path).exists():
        lung_arr = np.asarray(nib.load(str(lung_mask_path)).get_fdata(), dtype=np.int32)
    roi_arr: np.ndarray | None = None
    if show_roi and roi_mask_path and Path(roi_mask_path).exists():
        roi_arr = (np.asarray(nib.load(str(roi_mask_path)).get_fdata(), dtype=np.float32) > 0).astype(np.uint8)

    rgb, idx, n_slices = _render_mpr_rgb(
        vol,
        plane=plane_norm,
        slice_index=slice_index,
        window_width=window_width,
        window_level=window_level,
        lung_mask=lung_arr,
        roi_mask=roi_arr,
        show_lung=show_lung,
        lung_alpha=lung_alpha,
        lung_labels=lung_labels,
        show_roi=show_roi,
        roi_alpha=roi_alpha,
    )

    out_png = Path(output_png_path)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(str(out_png))
    return ToolResult(
        ok=True,
        message=f"MPR {plane_norm} 切面渲染完成。",
        data={
            "png_path": str(out_png),
            "plane": plane_norm,
            "slice_index": idx,
            "slice_count": n_slices,
            "shape": [int(x) for x in vol.shape[:3]],
        },
    )


def render_mpr_triptych_base64(
    nifti_path: str | Path,
    roi_mask_path: str | Path | None,
    *,
    lung_mask_path: str | Path | None = None,
    window_width: float = 1500.0,
    window_level: float = -600.0,
) -> dict[str, dict[str, Any]]:
    """Render Axial/Coronal/Sagittal representative thumbnails as base64 data URIs for self-contained HTML reports."""
    vol = np.asarray(nib.load(str(nifti_path)).get_fdata(), dtype=np.float32)
    lung_arr = (
        np.asarray(nib.load(str(lung_mask_path)).get_fdata(), dtype=np.int32)
        if lung_mask_path and Path(lung_mask_path).exists()
        else None
    )
    roi_arr = (
        (np.asarray(nib.load(str(roi_mask_path)).get_fdata(), dtype=np.float32) > 0).astype(np.uint8)
        if roi_mask_path and Path(roi_mask_path).exists()
        else None
    )

    out: dict[str, dict[str, Any]] = {}
    for plane in VALID_PLANES:
        rgb, idx, n_slices = _render_mpr_rgb(
            vol,
            plane=plane,
            slice_index=None,
            window_width=window_width,
            window_level=window_level,
            lung_mask=lung_arr,
            roi_mask=roi_arr,
            show_lung=lung_arr is not None,
            lung_alpha=0.22,
            lung_labels=None,
            show_roi=roi_arr is not None,
            roi_alpha=0.58,
        )
        img = Image.fromarray(rgb)
        # Upscale small synthetic test volumes cleanly with NEAREST so thumbnails look sharp
        if max(img.size) < 192:
            scale = max(1, int(round(192 / max(1, max(img.size)))))
            img = img.resize((img.size[0] * scale, img.size[1] * scale), Image.Resampling.NEAREST)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        out[plane] = {
            "slice_index": idx,
            "slice_count": n_slices,
            "data_uri": f"data:image/png;base64,{b64}",
        }
    return out
