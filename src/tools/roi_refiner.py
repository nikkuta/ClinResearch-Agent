"""In-app CPU 3D ROI refiner: single-click seed 3D region growing, HU/morph slider refinement, and lobe override."""

from __future__ import annotations

import hashlib
import time
from collections import deque
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from src.core.contracts import ErrorCode, ToolResult
from src.tools.imaging_runner import render_slice_preview_png

VALID_LOBES = {"RUL", "RML", "RLL", "LUL", "LLL", "UNKNOWN"}


def refine_roi_from_seed(
    *,
    pseudo_id: str,
    nifti_path: str | Path,
    output_dir: str | Path,
    seed_xyz: tuple[int, int, int],
    hu_range: tuple[float, float] = (-750.0, 250.0),
    morph_delta_mm: float = 0.0,
    lobe_override: str | None = None,
    roi_id: str | None = None,
    max_volume_ratio: float = 0.15,
    max_voxels_hard_cap: int = 80000,
    max_radius_mm: float | None = None,
) -> ToolResult:
    """CPU <1s 3D region growing from a 2D-clicked seed coordinate with boundary & explosion guards."""
    t0 = time.perf_counter()
    img = nib.load(str(nifti_path))
    vol = np.asarray(img.get_fdata(), dtype=np.float32)
    spacing = tuple(float(abs(s)) for s in img.header.get_zooms()[:3])
    nx, ny, nz = vol.shape

    sx, sy, sz = int(seed_xyz[0]), int(seed_xyz[1]), int(seed_xyz[2])
    if not (0 <= sx < nx and 0 <= sy < ny and 0 <= sz < nz):
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_SEED_OUT_OF_BOUNDS,
            message=f"种子坐标 ({sx}, {sy}, {sz}) 超出影像尺寸 ({nx}, {ny}, {nz})。",
        )

    hu_min, hu_max = float(hu_range[0]), float(hu_range[1])
    if hu_min >= hu_max:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_REFINED_MASK,
            message=f"HU 阈值区间无效: [{hu_min}, {hu_max}]。",
        )

    # 6-connected BFS region growing strictly bounded by max_voxels and optional max_radius_mm to prevent leakage
    in_range = (vol >= hu_min) & (vol <= hu_max)
    if not in_range[sx, sy, sz]:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_REFINED_MASK,
            message=f"种子点 ({sx}, {sy}, {sz}) 的 HU 值 ({vol[sx, sy, sz]:.1f}) 不在阈值区间 [{hu_min}, {hu_max}] 内。",
        )

    radius_limit_sq: float | None = None
    if max_radius_mm is not None and float(max_radius_mm) > 0:
        r_val = float(max_radius_mm)
        radius_limit_sq = r_val * r_val
    radius_clamped = False

    max_allowed = min(max_voxels_hard_cap, max(64, int(vol.size * max_volume_ratio)))
    mask = np.zeros(vol.shape, dtype=bool)
    queue: deque[tuple[int, int, int]] = deque([(sx, sy, sz)])
    mask[sx, sy, sz] = True
    count = 1
    sp_x, sp_y, sp_z = spacing[0], spacing[1], spacing[2]

    while queue:
        x, y, z = queue.popleft()
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx_, ny_, nz_ = x + dx, y + dy, z + dz
            if 0 <= nx_ < nx and 0 <= ny_ < ny and 0 <= nz_ < nz:
                if not mask[nx_, ny_, nz_] and in_range[nx_, ny_, nz_]:
                    if radius_limit_sq is not None:
                        d_sq = (
                            ((nx_ - sx) * sp_x) ** 2
                            + ((ny_ - sy) * sp_y) ** 2
                            + ((nz_ - sz) * sp_z) ** 2
                        )
                        if d_sq > radius_limit_sq + 1e-6:
                            radius_clamped = True
                            continue
                    mask[nx_, ny_, nz_] = True
                    count += 1
                    if count > max_allowed:
                        return ToolResult(
                            ok=False,
                            error_code=ErrorCode.ERR_REGION_GROW_EXPLODED,
                            message="区域生长扩散超出安全体积上限（可能泄漏至周围正常组织），请收窄 HU 阈值范围或减小最大生长半径。",
                        )
                    queue.append((nx_, ny_, nz_))

    # Optional morphological dilation/erosion slider
    if abs(morph_delta_mm) >= 0.25:
        mean_sp = float(np.mean(spacing))
        iters = max(1, int(round(abs(morph_delta_mm) / max(mean_sp, 0.5))))
        if morph_delta_mm > 0:
            mask = ndimage.binary_dilation(mask, iterations=iters)
        else:
            mask = ndimage.binary_erosion(mask, iterations=iters)

    vox_count = int(np.count_nonzero(mask))
    if vox_count == 0:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_REFINED_MASK,
            message="形态学微调后 Mask 为空，请放宽 HU 阈值或减小腐蚀幅度。",
        )
    if vox_count > max_allowed:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_REGION_GROW_EXPLODED,
            message="膨胀后 ROI 体积超出安全上限，请减小膨胀幅度。",
        )

    coords = np.argwhere(mask)
    mins, maxs = coords.min(axis=0), coords.max(axis=0)
    bbox = [int(mins[2]), int(mins[1]), int(mins[0]), int(maxs[2]), int(maxs[1]), int(maxs[0])]
    volume_mm3 = float(vox_count * spacing[0] * spacing[1] * spacing[2])
    max_diameter_mm = float(np.max((maxs - mins + 1) * np.array(spacing)))
    mean_hu = float(np.mean(vol[mask]))
    roi_mask_hash = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_roi_id = roi_id or f"{pseudo_id}_MANUAL_{roi_mask_hash[:6].upper()}"
    mask_path = out_dir / f"{final_roi_id}.nii.gz"
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine), str(mask_path))

    preview_path = render_slice_preview_png(
        nifti_path, mask_path, out_dir / f"{final_roi_id}_preview.png", slice_z=sz
    )

    lobe_val = lobe_override if (lobe_override in VALID_LOBES) else "UNKNOWN"
    latency_ms = int((time.perf_counter() - t0) * 1000)

    return ToolResult(
        ok=True,
        message=f"站内单点补漏/微调完成（{latency_ms}ms），已生成新 roi_mask_hash。",
        data={
            "updated_roi_id": final_roi_id,
            "pseudo_id": pseudo_id,
            "source": "manual_seed_refine",
            "mask_path": str(mask_path),
            "roi_mask_hash": roi_mask_hash,
            "bbox": bbox,
            "volume_mm3": round(volume_mm3, 2),
            "max_diameter_mm": round(max_diameter_mm, 2),
            "mean_hu": round(mean_hu, 2),
            "lobe_label": lobe_val,
            "lobe_override": lobe_override is not None and lobe_override in VALID_LOBES,
            "preview_png": str(preview_path),
            "refine_latency_ms": latency_ms,
            "max_radius_mm": float(max_radius_mm) if (max_radius_mm is not None and float(max_radius_mm) > 0) else None,
            "radius_clamped": radius_clamped,
        },
    )
