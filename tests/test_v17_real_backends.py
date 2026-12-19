"""Tests for v1.7 real open-source imaging backends (TotalSegmentator --fast, MONAI bundle, PyRadiomics)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from src.adapters.monai_nodule_cli import build_candidates_from_boxes
from src.adapters.totalsegmentator_cli import merge_totalseg_lobe_files
from src.core.cache_store import CacheStore
from src.core.contracts import ErrorCode
from src.tools.imaging_runner import run_imaging_pipeline_for_case
from src.tools.radiomics_runner import DEFAULT_PYRADIOMICS_YAML, run_radiomics_extraction

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_chest_phantom(path: Path) -> Path:
    vol = np.full((32, 32, 16), -800.0, dtype=np.float32)
    vol[10:16, 12:18, 6:10] = 40.0  # focal nodule candidate inside lung
    nib.save(nib.Nifti1Image(vol, np.diag([1.0, 1.0, 1.0, 1.0])), str(path))
    return path


def test_totalseg_merge_lobes_and_real_mode_guard(tmp_path: Path) -> None:
    ct_path = _make_chest_phantom(tmp_path / "ct.nii.gz")
    lobe_dir = tmp_path / "lobes"
    lobe_dir.mkdir()
    affine = np.diag([1.0, 1.0, 1.0, 1.0])

    names = [
        ("lung_upper_lobe_right.nii.gz", (0, 8, 0, 8, 8, 16)),
        ("lung_middle_lobe_right.nii.gz", (0, 8, 0, 8, 4, 8)),
        ("lung_lower_lobe_right.nii.gz", (0, 8, 0, 8, 0, 4)),
        ("lung_upper_lobe_left.nii.gz", (24, 32, 0, 8, 8, 16)),
        ("lung_lower_lobe_left.nii.gz", (24, 32, 0, 8, 0, 8)),
    ]
    for fname, (x0, x1, y0, y1, z0, z1) in names:
        arr = np.zeros((32, 32, 16), dtype=np.uint8)
        arr[x0:x1, y0:y1, z0:z1] = 1
        nib.save(nib.Nifti1Image(arr, affine), str(lobe_dir / fname))

    out_mask = tmp_path / "merged_lobes.nii.gz"
    stats = merge_totalseg_lobe_files(lobe_dir, ct_path, out_mask)
    assert stats["lung_voxels"] > 0
    assert stats["RUL"] > 0 and stats["RML"] > 0 and stats["RLL"] > 0
    assert stats["LUL"] > 0 and stats["LLL"] > 0
    merged = np.asarray(nib.load(str(out_mask)).get_fdata(), dtype=np.uint8)
    assert set(np.unique(merged).tolist()) == {0, 1, 2, 3, 4, 5}

    # Explicit --backend fallback reports rule_fallback
    proc_fb = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "adapters" / "totalsegmentator_cli.py"),
            "--input",
            str(ct_path),
            "--output",
            str(tmp_path / "fb_lobes.nii.gz"),
            "--backend",
            "fallback",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fb.returncode == 0
    fb_payload = json.loads(proc_fb.stdout.strip().splitlines()[-1])
    assert fb_payload["backend"] == "rule_fallback"

    # Explicit --backend real fails loudly when TotalSegmentator CLI is absent
    proc_real = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "adapters" / "totalsegmentator_cli.py"),
            "--input",
            str(ct_path),
            "--output",
            str(tmp_path / "real_lobes.nii.gz"),
            "--backend",
            "real",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_real.returncode != 0
    assert "TotalSegmentator" in proc_real.stderr


def test_monai_boxes_builder_and_real_mode_guard(tmp_path: Path) -> None:
    ct_path = _make_chest_phantom(tmp_path / "ct.nii.gz")
    lung_mask = np.zeros((32, 32, 16), dtype=np.uint8)
    lung_mask[8:20, 10:20, 4:12] = 1  # RUL covers first box only
    lung_p = tmp_path / "lung.nii.gz"
    nib.save(nib.Nifti1Image(lung_mask, np.diag([1.0, 1.0, 1.0, 1.0])), str(lung_p))

    cands = build_candidates_from_boxes(
        nifti_path=ct_path,
        output_dir=tmp_path / "monai_out",
        boxes_world_or_voxel=[(10, 12, 6, 16, 18, 10), (26, 26, 1, 30, 30, 4)],
        lung_mask_path=lung_p,
        pseudo_id="SUBJ_M1",
    )
    assert len(cands) == 2
    assert cands[0]["source"] == "monai_bundle_auto"
    assert cands[0]["lobe_label"] == "RUL"
    assert "OUTSIDE_LUNG" in cands[1]["qa_flags"]
    for c in cands:
        assert "malignancy" not in c and "diagnosis" not in c

    # Explicit --backend real fails loudly when bundle dir is missing
    proc_real = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "adapters" / "monai_nodule_cli.py"),
            "--input",
            str(ct_path),
            "--output-dir",
            str(tmp_path / "monai_real_fail"),
            "--pseudo-id",
            "SUBJ_M1",
            "--backend",
            "real",
            "--bundle-dir",
            str(tmp_path / "nonexistent_bundle"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_real.returncode != 0
    assert "MONAI" in proc_real.stderr


def test_pyradiomics_yaml_and_backend_switch(tmp_path: Path) -> None:
    assert DEFAULT_PYRADIOMICS_YAML.exists()
    cfg = yaml.safe_load(DEFAULT_PYRADIOMICS_YAML.read_text(encoding="utf-8"))
    assert "shape" in cfg["featureClass"]
    assert "glrlm" in cfg["featureClass"]
    assert "glszm" in cfg["featureClass"]

    ct_path = _make_chest_phantom(tmp_path / "ct.nii.gz")
    mask = np.zeros((32, 32, 16), dtype=np.uint8)
    mask[10:16, 12:18, 6:10] = 1
    mask_path = tmp_path / "roi.nii.gz"
    nib.save(nib.Nifti1Image(mask, np.diag([1.0, 1.0, 1.0, 1.0])), str(mask_path))

    store = CacheStore(tmp_path / "work")
    cohort = store.create_cohort(name="rad-v17", description="test", status="ROI_REVIEW", created_by_role="PI")
    item = {
        "pseudo_id": "P01",
        "roi_id": "P01_ROI_01",
        "batch_id": "B01",
        "patient_hash": "ph01",
        "series_instance_uid": "1.2.3",
        "roi_mask_hash": "abc123",
        "nifti_path": str(ct_path),
        "mask_path": str(mask_path),
    }

    fb = run_radiomics_extraction(store=store, cohort_id=cohort["cohort_id"], approved_items=[item], backend="fallback")
    assert fb.ok is True
    assert fb.data["backend"] == "rule_fallback"

    real = run_radiomics_extraction(store=store, cohort_id=cohort["cohort_id"], approved_items=[item], backend="real")
    assert real.ok is False
    assert real.error_code == ErrorCode.ERR_RADIOMICS_FAILED


def test_imaging_runner_propagates_backends_and_warnings(tmp_path: Path) -> None:
    ct_path = _make_chest_phantom(tmp_path / "ct.nii.gz")
    res = run_imaging_pipeline_for_case(
        pseudo_id="SUBJ_B1",
        nifti_path=ct_path,
        output_dir=tmp_path / "pipe_out",
        model_ids=["totalsegmentator_lung", "monai_lung_nodule"],
    )
    assert res.ok is True
    assert "backends" in res.data
    assert res.data["backends"]["totalsegmentator_lung"] == "rule_fallback"
    assert res.data["backends"]["monai_lung_nodule"] == "rule_fallback"
    assert any("rule_fallback" in w for w in res.warnings)
