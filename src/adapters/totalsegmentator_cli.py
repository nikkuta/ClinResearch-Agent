"""Subprocess adapter for TotalSegmentator lung/lobe anatomy segmentation.

Runs in an isolated CLI process under gpu_mutex so VRAM is released on exit.
Supports `--backend auto|real|fallback`:
- `real`: invokes installed `TotalSegmentator` CLI with `--fast` and lung-lobe `--roi_subset`
  (optimized for RTX 4060 Laptop 8GB VRAM); fails loudly if missing or errored.
- `auto`: uses real `TotalSegmentator` when installed, otherwise falls back to deterministic
  HU thresholding with an explicit `backend: "rule_fallback"` and warning.
- `fallback`: always uses deterministic rule-based lobe partition (for CPU unit tests).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

_LOBE_FILE_MAP: list[tuple[str, str, int]] = [
    ("lung_upper_lobe_right.nii.gz", "RUL", 1),
    ("lung_middle_lobe_right.nii.gz", "RML", 2),
    ("lung_lower_lobe_right.nii.gz", "RLL", 3),
    ("lung_upper_lobe_left.nii.gz", "LUL", 4),
    ("lung_lower_lobe_left.nii.gz", "LLL", 5),
]
_ROI_SUBSET = [name.replace(".nii.gz", "") for name, _, _ in _LOBE_FILE_MAP]


def merge_totalseg_lobe_files(
    lobe_dir: Path,
    reference_nifti: Path,
    output_mask_path: Path,
) -> dict[str, int]:
    """Merge TotalSegmentator per-lobe binary NIfTI masks into a single uint8 1..5 label volume."""
    ref_img = nib.load(str(reference_nifti))
    merged = np.zeros(ref_img.shape[:3], dtype=np.uint8)
    counts: dict[str, int] = {}

    for filename, short_name, label_id in _LOBE_FILE_MAP:
        fpath = lobe_dir / filename
        if not fpath.exists():
            alt = lobe_dir / filename.replace(".nii.gz", ".nii")
            fpath = alt if alt.exists() else fpath
        if fpath.exists():
            arr = np.asarray(nib.load(str(fpath)).get_fdata()) > 0
            if arr.shape[:3] == merged.shape:
                merged[arr] = label_id
        counts[short_name] = int(np.count_nonzero(merged == label_id))

    output_mask_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(merged, ref_img.affine), str(output_mask_path))
    return {"lung_voxels": int(np.count_nonzero(merged > 0)), **counts}


def segment_lung_lobes_real(
    nifti_path: Path,
    output_mask_path: Path,
    *,
    device: str = "gpu",
) -> dict[str, int]:
    """Run real TotalSegmentator CLI (`--fast` + lung-lobe `--roi_subset`)."""
    exe = shutil.which("TotalSegmentator")
    if not exe:
        raise RuntimeError(
            "未检测到 `TotalSegmentator` 可执行文件。请在虚拟环境中执行 `pip install TotalSegmentator` "
            "并确保 TOTALSEG_HOME_DIR 指向有足够空间的目录（如 D:\\ClinResearch\\models\\totalsegmentator）。"
        )

    with tempfile.TemporaryDirectory(prefix="totalseg_") as tmp_dir:
        tmp_out = Path(tmp_dir)
        cmd = [
            exe,
            "-i",
            str(nifti_path),
            "-o",
            str(tmp_out),
            "--fast",
            "--roi_subset",
            *_ROI_SUBSET,
            "--device",
            device,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise RuntimeError(f"TotalSegmentator 执行失败 (exit={proc.returncode}): {err_tail}")
        stats = merge_totalseg_lobe_files(tmp_out, nifti_path, output_mask_path)
    return stats


def segment_lung_lobes_deterministic(nifti_path: Path, output_mask_path: Path) -> dict[str, int]:
    """Segment lung parenchyma (HU in [-1000, -250]) and assign 5 anatomical lobe labels (1..5)."""
    img = nib.load(str(nifti_path))
    vol = np.asarray(img.get_fdata(), dtype=np.float32)

    lung_air = (vol >= -1000.0) & (vol <= -250.0)
    lung_mask = ndimage.binary_fill_holes(lung_air)
    if not np.any(lung_mask):
        lung_mask = np.ones_like(vol, dtype=bool)

    nx, ny, nz = vol.shape
    lobe_vol = np.zeros(vol.shape, dtype=np.uint8)
    coords = np.argwhere(lung_mask)
    if coords.size > 0:
        x_mid = nx / 2.0
        z_t1 = nz / 3.0
        z_t2 = 2.0 * nz / 3.0
        xs, zs = coords[:, 0], coords[:, 2]
        right = xs < x_mid
        left = ~right

        r_upper = right & (zs >= z_t2)
        r_mid = right & (zs >= z_t1) & (zs < z_t2)
        r_lower = right & (zs < z_t1)
        l_upper = left & (zs >= nz / 2.0)
        l_lower = left & (zs < nz / 2.0)

        for mask_idx, label_id in [
            (r_upper, 1),
            (r_mid, 2),
            (r_lower, 3),
            (l_upper, 4),
            (l_lower, 5),
        ]:
            pts = coords[mask_idx]
            if len(pts) > 0:
                lobe_vol[pts[:, 0], pts[:, 1], pts[:, 2]] = label_id

    output_mask_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(lobe_vol, img.affine), str(output_mask_path))
    return {
        "lung_voxels": int(np.count_nonzero(lobe_vol > 0)),
        "RUL": int(np.count_nonzero(lobe_vol == 1)),
        "RML": int(np.count_nonzero(lobe_vol == 2)),
        "RLL": int(np.count_nonzero(lobe_vol == 3)),
        "LUL": int(np.count_nonzero(lobe_vol == 4)),
        "LLL": int(np.count_nonzero(lobe_vol == 5)),
    }


def main() -> int:
    default_backend = os.environ.get("CLINRESEARCH_IMAGING_BACKEND", "auto").strip().lower()
    parser = argparse.ArgumentParser(description="TotalSegmentator Lung Subprocess Adapter")
    parser.add_argument("--input", required=True, help="Input 3D NIfTI path")
    parser.add_argument("--output", required=True, help="Output lung lobe mask NIfTI path")
    parser.add_argument("--backend", choices=["auto", "real", "fallback"], default=default_backend)
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--simulate-oom", action="store_true", help="Simulate 8GB VRAM OOM for testing")
    args = parser.parse_args()

    if args.simulate_oom:
        sys.stderr.write("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB on 8GB RTX 4060.\n")
        return 137

    in_path = Path(args.input)
    out_path = Path(args.output)

    if args.backend == "real":
        try:
            stats = segment_lung_lobes_real(in_path, out_path, device=args.device)
        except Exception as exc:
            sys.stderr.write(f"TotalSegmentator real backend error: {exc}\n")
            return 2
        print(json.dumps({"ok": True, "backend": "totalsegmentator_real", "lobe_voxels": stats}, ensure_ascii=False))
        return 0

    if args.backend == "auto" and shutil.which("TotalSegmentator"):
        try:
            stats = segment_lung_lobes_real(in_path, out_path, device=args.device)
            print(json.dumps({"ok": True, "backend": "totalsegmentator_real", "lobe_voxels": stats}, ensure_ascii=False))
            return 0
        except Exception as exc:
            stats = segment_lung_lobes_deterministic(in_path, out_path)
            print(
                json.dumps(
                    {
                        "ok": True,
                        "backend": "rule_fallback",
                        "warning": f"TotalSegmentator 真后端运行失败，已回退规则肺叶分割: {exc}",
                        "lobe_voxels": stats,
                    },
                    ensure_ascii=False,
                )
            )
            return 0

    stats = segment_lung_lobes_deterministic(in_path, out_path)
    payload = {"ok": True, "backend": "rule_fallback", "lobe_voxels": stats}
    if args.backend == "auto":
        payload["warning"] = "未检测到 TotalSegmentator，当前使用规则肺叶分割（rule_fallback）。"
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
