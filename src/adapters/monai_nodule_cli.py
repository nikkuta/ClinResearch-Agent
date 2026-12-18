"""Subprocess adapter for MONAI lung nodule candidate detection & quantitative 3D segmentation.

Strictly non-diagnostic: outputs ONLY physical candidate masks and geometric/intensity metrics.
Runs in an isolated CLI process under gpu_mutex so VRAM is released on exit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

_LOBE_MAP = {0: "UNKNOWN", 1: "RUL", 2: "RML", 3: "RLL", 4: "LUL", 5: "LLL"}


def _mask_sha256(mask: np.ndarray) -> str:
    return hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()


def detect_nodules_deterministic(
    nifti_path: Path,
    output_dir: Path,
    *,
    lung_mask_path: Path | None = None,
    pseudo_id: str = "SUBJ_UNKNOWN",
) -> list[dict]:
    """Detect high-attenuation focal 3D candidate regions inside lung parenchyma (or whole volume)."""
    img = nib.load(str(nifti_path))
    vol = np.asarray(img.get_fdata(), dtype=np.float32)
    spacing = tuple(float(abs(s)) for s in img.header.get_zooms()[:3])
    voxel_vol_mm3 = spacing[0] * spacing[1] * spacing[2]

    lobe_vol: np.ndarray | None = None
    if lung_mask_path and lung_mask_path.exists():
        lobe_img = nib.load(str(lung_mask_path))
        lobe_vol = np.asarray(lobe_img.get_fdata(), dtype=np.uint8)

    # Candidate focal high-density lesions in lung window: HU in [-350, 300]
    cand_bin = (vol >= -350.0) & (vol <= 300.0)
    labeled, n_comp = ndimage.label(cand_bin)

    output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict] = []

    for comp_id in range(1, n_comp + 1):
        comp_mask = labeled == comp_id
        vox_count = int(np.count_nonzero(comp_mask))
        # Filter tiny noise (< 8 voxels) and massive body wall (> 25% of volume)
        if vox_count < 8 or vox_count > int(0.25 * vol.size):
            continue

        coords = np.argwhere(comp_mask)
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        # Skip non-focal body/chest-wall frames spanning >= 90% of axial extent
        if (maxs[0] - mins[0] + 1) >= 0.9 * vol.shape[0] or (maxs[1] - mins[1] + 1) >= 0.9 * vol.shape[1]:
            continue
        bbox = [int(mins[2]), int(mins[1]), int(mins[0]), int(maxs[2]), int(maxs[1]), int(maxs[0])]

        extents_mm = (maxs - mins + 1) * np.array(spacing)
        max_diameter_mm = float(np.max(extents_mm))
        volume_mm3 = float(vox_count * voxel_vol_mm3)
        mean_hu = float(np.mean(vol[comp_mask]))

        qa_flags: list[str] = []
        lobe_label = "UNKNOWN"
        if lobe_vol is not None and lobe_vol.shape == vol.shape:
            in_lung_ratio = float(np.count_nonzero(comp_mask & (lobe_vol > 0))) / float(vox_count)
            if in_lung_ratio < 0.5:
                qa_flags.append("OUTSIDE_LUNG")
            else:
                lobe_vals = lobe_vol[comp_mask & (lobe_vol > 0)]
                if lobe_vals.size > 0:
                    vals, counts = np.unique(lobe_vals, return_counts=True)
                    lobe_label = _LOBE_MAP.get(int(vals[np.argmax(counts)]), "UNKNOWN")

        if volume_mm3 > 50000.0:
            qa_flags.append("EXTREME_VOLUME")

        roi_id = f"{pseudo_id}_ROI_{len(candidates) + 1:02d}"
        mask_path = output_dir / f"{roi_id}.nii.gz"
        nib.save(nib.Nifti1Image(comp_mask.astype(np.uint8), img.affine), str(mask_path))

        candidates.append(
            {
                "roi_id": roi_id,
                "pseudo_id": pseudo_id,
                "source": "model_auto",
                "mask_path": str(mask_path),
                "roi_mask_hash": _mask_sha256(comp_mask),
                "bbox": bbox,
                "volume_mm3": round(volume_mm3, 2),
                "max_diameter_mm": round(max_diameter_mm, 2),
                "mean_hu": round(mean_hu, 2),
                "lobe_label": lobe_label,
                "qa_flags": qa_flags,
            }
        )

    candidates.sort(key=lambda c: ("OUTSIDE_LUNG" in c["qa_flags"], -c["volume_mm3"]))
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="MONAI Lung Nodule Quantitative Subprocess Adapter")
    parser.add_argument("--input", required=True, help="Input 3D NIfTI path")
    parser.add_argument("--output-dir", required=True, help="Output directory for candidate masks")
    parser.add_argument("--lung-mask", default=None, help="Optional lung lobe NIfTI path")
    parser.add_argument("--pseudo-id", default="SUBJ_UNKNOWN", help="Desensitized case pseudo_id")
    parser.add_argument("--simulate-oom", action="store_true", help="Simulate 8GB VRAM OOM")
    parser.add_argument("--simulate-timeout", type=float, default=0.0, help="Sleep seconds to simulate timeout")
    args = parser.parse_args()

    if args.simulate_oom:
        sys.stderr.write("RuntimeError: CUDA out of memory on RTX 4060 8GB.\n")
        return 137
    if args.simulate_timeout > 0:
        time.sleep(args.simulate_timeout)

    candidates = detect_nodules_deterministic(
        Path(args.input),
        Path(args.output_dir),
        lung_mask_path=Path(args.lung_mask) if args.lung_mask else None,
        pseudo_id=args.pseudo_id,
    )
    print(json.dumps({"ok": True, "roi_candidates": candidates}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
