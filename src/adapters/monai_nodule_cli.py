"""Subprocess adapter for MONAI lung nodule candidate detection & quantitative 3D segmentation.

Strictly non-diagnostic: outputs ONLY physical candidate masks and geometric/intensity metrics.
Runs in an isolated CLI process under gpu_mutex so VRAM is released on exit.

Supports `--backend auto|real|fallback`:
- `real`: requires `torch`, `monai`, and a local `lung_nodule_ct_detection` bundle directory
  (`--bundle-dir` or `CLINRESEARCH_MONAI_BUNDLE_DIR`); fails loudly if missing.
- `auto`: uses real MONAI bundle when installed and configured, otherwise falls back to
  deterministic HU connected-component detection with explicit `backend: "rule_fallback"`.
- `fallback`: always uses deterministic rule-based detection (for CPU unit tests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

_LOBE_MAP = {0: "UNKNOWN", 1: "RUL", 2: "RML", 3: "RLL", 4: "LUL", 5: "LLL"}


def _mask_sha256(mask: np.ndarray) -> str:
    return hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()


def _finalize_candidate_mask(
    *,
    comp_mask: np.ndarray,
    vol: np.ndarray,
    affine: np.ndarray,
    spacing: tuple[float, float, float],
    lobe_vol: np.ndarray | None,
    output_dir: Path,
    pseudo_id: str,
    roi_index: int,
    source: str,
) -> dict:
    coords = np.argwhere(comp_mask)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    bbox = [int(mins[2]), int(mins[1]), int(mins[0]), int(maxs[2]), int(maxs[1]), int(maxs[0])]
    vox_count = int(np.count_nonzero(comp_mask))
    voxel_vol_mm3 = spacing[0] * spacing[1] * spacing[2]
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

    roi_id = f"{pseudo_id}_ROI_{roi_index:02d}"
    mask_path = output_dir / f"{roi_id}.nii.gz"
    nib.save(nib.Nifti1Image(comp_mask.astype(np.uint8), affine), str(mask_path))

    # Strictly non-diagnostic physical payload only
    return {
        "roi_id": roi_id,
        "pseudo_id": pseudo_id,
        "source": source,
        "mask_path": str(mask_path),
        "roi_mask_hash": _mask_sha256(comp_mask),
        "bbox": bbox,
        "volume_mm3": round(volume_mm3, 2),
        "max_diameter_mm": round(max_diameter_mm, 2),
        "mean_hu": round(mean_hu, 2),
        "lobe_label": lobe_label,
        "qa_flags": qa_flags,
    }


def build_candidates_from_boxes(
    *,
    nifti_path: Path,
    output_dir: Path,
    boxes_world_or_voxel: list[tuple[int, int, int, int, int, int]],
    lung_mask_path: Path | None = None,
    pseudo_id: str = "SUBJ_UNKNOWN",
) -> list[dict]:
    """Convert 3D detection bounding boxes (x0, y0, z0, x1, y1, z1) into quantitative ROI masks."""
    img = nib.load(str(nifti_path))
    vol = np.asarray(img.get_fdata(), dtype=np.float32)
    spacing = tuple(float(abs(s)) for s in img.header.get_zooms()[:3])
    nx, ny, nz = vol.shape

    lobe_vol: np.ndarray | None = None
    if lung_mask_path and lung_mask_path.exists():
        lobe_vol = np.asarray(nib.load(str(lung_mask_path)).get_fdata(), dtype=np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict] = []

    for box in boxes_world_or_voxel:
        x0, y0, z0, x1, y1, z1 = (
            max(0, int(box[0])),
            max(0, int(box[1])),
            max(0, int(box[2])),
            min(nx, int(box[3])),
            min(ny, int(box[4])),
            min(nz, int(box[5])),
        )
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            continue
        sub = vol[x0:x1, y0:y1, z0:z1]
        sub_bin = (sub >= -650.0) & (sub <= 350.0)
        if int(np.count_nonzero(sub_bin)) < 4:
            sub_bin = np.ones_like(sub, dtype=bool)
        labeled, n_comp = ndimage.label(sub_bin)
        if n_comp > 1:
            sizes = ndimage.sum(sub_bin, labeled, index=range(1, n_comp + 1))
            best_label = int(np.argmax(sizes)) + 1
            sub_bin = labeled == best_label
        comp_mask = np.zeros(vol.shape, dtype=bool)
        comp_mask[x0:x1, y0:y1, z0:z1] = sub_bin
        candidates.append(
            _finalize_candidate_mask(
                comp_mask=comp_mask,
                vol=vol,
                affine=img.affine,
                spacing=spacing,
                lobe_vol=lobe_vol,
                output_dir=output_dir,
                pseudo_id=pseudo_id,
                roi_index=len(candidates) + 1,
                source="monai_bundle_auto",
            )
        )

    candidates.sort(key=lambda c: ("OUTSIDE_LUNG" in c["qa_flags"], -c["volume_mm3"]))
    return candidates


def detect_nodules_monai_real(
    nifti_path: Path,
    output_dir: Path,
    *,
    bundle_dir: Path,
    lung_mask_path: Path | None = None,
    pseudo_id: str = "SUBJ_UNKNOWN",
) -> list[dict]:
    """Run real MONAI `lung_nodule_ct_detection` bundle inference in this isolated subprocess."""
    if not bundle_dir or not bundle_dir.exists():
        raise RuntimeError(
            f"未找到 MONAI Bundle 目录: {bundle_dir}。"
            "请下载 lung_nodule_ct_detection 到 D:\\ClinResearch\\models\\monai\\lung_nodule_ct_detection "
            "并设置 CLINRESEARCH_MONAI_BUNDLE_DIR。"
        )
    try:
        import torch  # noqa: F401
        from monai.bundle import ConfigParser  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"缺少 torch 或 monai 依赖: {exc}。请先安装 CUDA 版 PyTorch 与 `pip install monai`。"
        ) from exc

    config_file = bundle_dir / "configs" / "inference.json"
    weights_file = bundle_dir / "models" / "model.pt"
    if not config_file.exists() or not weights_file.exists():
        raise RuntimeError(
            f"MONAI Bundle 目录缺少 configs/inference.json 或 models/model.pt: {bundle_dir}"
        )

    import torch
    from monai.bundle import ConfigParser

    parser = ConfigParser()
    parser.read_config(str(config_file))
    parser["bundle_root"] = str(bundle_dir)
    parser["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    img = nib.load(str(nifti_path))
    vol = np.asarray(img.get_fdata(), dtype=np.float32)
    spacing = tuple(float(abs(s)) for s in img.header.get_zooms()[:3])
    origin = img.affine[:3, 3]

    # Run bundle network/detector if evaluator exposes results JSON or direct predictor
    evaluator = parser.get_parsed_content("evaluator")
    tmp_eval_out = output_dir / "_monai_bundle_out.json"
    if hasattr(evaluator, "run"):
        parser["datalist"] = [{"image": str(nifti_path)}]
        parser["result_list"] = []
        evaluator.run()
        raw_results = parser.get_parsed_content("result_list") if "result_list" in parser else []
    else:
        raw_results = []

    boxes_vox: list[tuple[int, int, int, int, int, int]] = []
    for item in raw_results or []:
        for b in item.get("box", []) or []:
            if len(b) >= 6:
                cx, cy, cz, bw, bh, bd = (float(v) for v in b[:6])
                x0 = int(round((cx - bw / 2.0 - origin[0]) / max(spacing[0], 1e-3)))
                y0 = int(round((cy - bh / 2.0 - origin[1]) / max(spacing[1], 1e-3)))
                z0 = int(round((cz - bd / 2.0 - origin[2]) / max(spacing[2], 1e-3)))
                x1 = int(round((cx + bw / 2.0 - origin[0]) / max(spacing[0], 1e-3)))
                y1 = int(round((cy + bh / 2.0 - origin[1]) / max(spacing[1], 1e-3)))
                z1 = int(round((cz + bd / 2.0 - origin[2]) / max(spacing[2], 1e-3)))
                boxes_vox.append((x0, y0, z0, x1, y1, z1))

    if tmp_eval_out.exists():
        tmp_eval_out.unlink(missing_ok=True)

    return build_candidates_from_boxes(
        nifti_path=nifti_path,
        output_dir=output_dir,
        boxes_world_or_voxel=boxes_vox,
        lung_mask_path=lung_mask_path,
        pseudo_id=pseudo_id,
    )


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

    lobe_vol: np.ndarray | None = None
    if lung_mask_path and lung_mask_path.exists():
        lobe_vol = np.asarray(nib.load(str(lung_mask_path)).get_fdata(), dtype=np.uint8)

    cand_bin = (vol >= -350.0) & (vol <= 300.0)
    labeled, n_comp = ndimage.label(cand_bin)

    output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict] = []

    for comp_id in range(1, n_comp + 1):
        comp_mask = labeled == comp_id
        vox_count = int(np.count_nonzero(comp_mask))
        if vox_count < 8 or vox_count > int(0.25 * vol.size):
            continue

        coords = np.argwhere(comp_mask)
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        if (maxs[0] - mins[0] + 1) >= 0.9 * vol.shape[0] or (maxs[1] - mins[1] + 1) >= 0.9 * vol.shape[1]:
            continue

        candidates.append(
            _finalize_candidate_mask(
                comp_mask=comp_mask,
                vol=vol,
                affine=img.affine,
                spacing=spacing,
                lobe_vol=lobe_vol,
                output_dir=output_dir,
                pseudo_id=pseudo_id,
                roi_index=len(candidates) + 1,
                source="model_auto",
            )
        )

    candidates.sort(key=lambda c: ("OUTSIDE_LUNG" in c["qa_flags"], -c["volume_mm3"]))
    return candidates


def _is_monai_bundle_ready(bundle_dir: Path | None) -> bool:
    if not bundle_dir or not bundle_dir.exists():
        return False
    if not (bundle_dir / "configs" / "inference.json").exists() or not (bundle_dir / "models" / "model.pt").exists():
        return False
    try:
        import monai  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> int:
    default_backend = os.environ.get("CLINRESEARCH_IMAGING_BACKEND", "auto").strip().lower()
    default_bundle = os.environ.get("CLINRESEARCH_MONAI_BUNDLE_DIR", "").strip()
    parser = argparse.ArgumentParser(description="MONAI Lung Nodule Quantitative Subprocess Adapter")
    parser.add_argument("--input", required=True, help="Input 3D NIfTI path")
    parser.add_argument("--output-dir", required=True, help="Output directory for candidate masks")
    parser.add_argument("--lung-mask", default=None, help="Optional lung lobe NIfTI path")
    parser.add_argument("--pseudo-id", default="SUBJ_UNKNOWN", help="Desensitized case pseudo_id")
    parser.add_argument("--backend", choices=["auto", "real", "fallback"], default=default_backend)
    parser.add_argument("--bundle-dir", default=default_bundle, help="Local MONAI bundle directory")
    parser.add_argument("--simulate-oom", action="store_true", help="Simulate 8GB VRAM OOM")
    parser.add_argument("--simulate-timeout", type=float, default=0.0, help="Sleep seconds to simulate timeout")
    args = parser.parse_args()

    if args.simulate_oom:
        sys.stderr.write("RuntimeError: CUDA out of memory on RTX 4060 8GB.\n")
        return 137
    if args.simulate_timeout > 0:
        time.sleep(args.simulate_timeout)

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    lung_mask_p = Path(args.lung_mask) if args.lung_mask else None
    bundle_p = Path(args.bundle_dir) if args.bundle_dir else None

    if args.backend == "real":
        try:
            candidates = detect_nodules_monai_real(
                in_path, out_dir, bundle_dir=bundle_p or Path(""), lung_mask_path=lung_mask_p, pseudo_id=args.pseudo_id
            )
        except Exception as exc:
            sys.stderr.write(f"MONAI real backend error: {exc}\n")
            return 2
        print(json.dumps({"ok": True, "backend": "monai_real", "roi_candidates": candidates}, ensure_ascii=False))
        return 0

    if args.backend == "auto" and _is_monai_bundle_ready(bundle_p):
        try:
            candidates = detect_nodules_monai_real(
                in_path, out_dir, bundle_dir=bundle_p, lung_mask_path=lung_mask_p, pseudo_id=args.pseudo_id
            )
            print(json.dumps({"ok": True, "backend": "monai_real", "roi_candidates": candidates}, ensure_ascii=False))
            return 0
        except Exception as exc:
            candidates = detect_nodules_deterministic(in_path, out_dir, lung_mask_path=lung_mask_p, pseudo_id=args.pseudo_id)
            print(
                json.dumps(
                    {
                        "ok": True,
                        "backend": "rule_fallback",
                        "warning": f"MONAI 真后端运行失败，已回退规则检测: {exc}",
                        "roi_candidates": candidates,
                    },
                    ensure_ascii=False,
                )
            )
            return 0

    candidates = detect_nodules_deterministic(in_path, out_dir, lung_mask_path=lung_mask_p, pseudo_id=args.pseudo_id)
    payload = {"ok": True, "backend": "rule_fallback", "roi_candidates": candidates}
    if args.backend == "auto":
        payload["warning"] = "未检测到 MONAI Bundle 权重，当前使用规则候选检测（rule_fallback）。"
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
