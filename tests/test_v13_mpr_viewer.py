"""Unit and API tests for v1.3 Step 1: 3-plane MPR viewer & multi-label mask rendering."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api.app import create_app
from src.core.contracts import BatchStatus, CaseImagingStatus, CohortStatus, ErrorCode, ROIStatus
from src.tools.mpr_viewer import get_volume_meta, render_mpr_slice_png


def _make_synthetic_nifti_and_masks(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a 24x20x16 synthetic CT volume, 5-lobe lung mask, and lesion ROI mask."""
    shape = (24, 20, 16)
    affine = np.diag([0.8, 0.8, 1.5, 1.0])
    vol = np.full(shape, -750.0, dtype=np.float32)
    # Lesion sphere/box inside right upper lobe
    vol[6:10, 8:12, 10:14] = -50.0

    lung = np.zeros(shape, dtype=np.uint8)
    lung[2:11, 4:16, 10:15] = 1  # RUL
    lung[2:11, 4:16, 5:10] = 2   # RML
    lung[2:11, 4:16, 1:5] = 3    # RLL
    lung[13:22, 4:16, 8:15] = 4  # LUL
    lung[13:22, 4:16, 1:8] = 5   # LLL

    roi = np.zeros(shape, dtype=np.uint8)
    roi[6:10, 8:12, 10:14] = 1

    ct_p = tmp_path / "case_ct.nii.gz"
    lung_p = tmp_path / "case_lung_lobes.nii.gz"
    roi_p = tmp_path / "case_roi.nii.gz"
    nib.save(nib.Nifti1Image(vol, affine), str(ct_p))
    nib.save(nib.Nifti1Image(lung, affine), str(lung_p))
    nib.save(nib.Nifti1Image(roi, affine), str(roi_p))
    return ct_p, lung_p, roi_p


def test_mpr_three_planes_and_multi_label_rendering(tmp_path: Path) -> None:
    ct_p, lung_p, roi_p = _make_synthetic_nifti_and_masks(tmp_path)

    meta = get_volume_meta(ct_p, lung_mask_path=lung_p, rois=[{"roi_id": "ROI_1", "bbox": [10, 8, 6, 13, 11, 9]}])
    assert meta["shape"] == [24, 20, 16]
    assert meta["spacing_mm"] == [0.8, 0.8, 1.5]
    assert meta["has_lung_mask"] is True
    assert len(meta["lung_labels"]) == 5
    assert meta["rois"][0]["centroid_xyz"] == [7, 9, 11]

    # Axial -> (X=24, Y=20), Coronal -> (X=24, Z=16), Sagittal -> (Y=20, Z=16)
    expected_sizes = {"axial": (24, 20), "coronal": (24, 16), "sagittal": (20, 16)}
    expected_counts = {"axial": 16, "coronal": 20, "sagittal": 24}

    for plane in ("axial", "coronal", "sagittal"):
        out_png = tmp_path / f"{plane}.png"
        res = render_mpr_slice_png(
            ct_p,
            out_png,
            plane=plane,
            lung_mask_path=lung_p,
            roi_mask_path=roi_p,
            show_lung=True,
            lung_alpha=0.35,
            show_roi=True,
            roi_alpha=0.6,
        )
        assert res.ok
        assert res.data["slice_count"] == expected_counts[plane]
        with Image.open(out_png) as im:
            assert im.size == expected_sizes[plane]
            arr = np.asarray(im)
            # Multi-label colors must produce non-grayscale pixels (R != G or G != B)
            assert np.any(arr[:, :, 0] != arr[:, :, 1]) or np.any(arr[:, :, 1] != arr[:, :, 2])

    # Independent label toggle: both masks off -> pure grayscale
    gray_png = tmp_path / "gray.png"
    res_gray = render_mpr_slice_png(
        ct_p,
        gray_png,
        plane="axial",
        slice_index=11,
        lung_mask_path=lung_p,
        roi_mask_path=roi_p,
        show_lung=False,
        show_roi=False,
    )
    assert res_gray.ok
    with Image.open(gray_png) as im:
        arr = np.asarray(im)
        assert np.array_equal(arr[:, :, 0], arr[:, :, 1])
        assert np.array_equal(arr[:, :, 1], arr[:, :, 2])

    # Invalid plane -> ERR_INVALID_PLANE
    bad = render_mpr_slice_png(ct_p, tmp_path / "bad.png", plane="oblique")
    assert not bad.ok
    assert bad.error_code == ErrorCode.ERR_INVALID_PLANE


def test_mpr_api_volume_meta_and_backward_compat(tmp_path: Path) -> None:
    ct_p, lung_p, roi_p = _make_synthetic_nifti_and_masks(tmp_path)
    app = create_app(work_dir=tmp_path / "work")
    store = app.state.store

    coh = store.create_cohort(name="MPR Test", description="", status=CohortStatus.ROI_REVIEW.value, created_by_role="PI")
    cid = coh["cohort_id"]
    bat = store.create_batch(
        cohort_id=cid,
        batch_dir=str(tmp_path),
        csv_path=None,
        group_col=None,
        status=BatchStatus.ROI_REVIEW.value,
        created_by_role="PI",
    )
    bid = bat["batch_id"]
    store.upsert_case(
        cohort_id=cid,
        batch_id=bid,
        pseudo_id="SUBJ_MPR1",
        patient_hash="hash_mpr1",
        series_instance_uid="1.2.3",
        desensitized_dir=str(tmp_path),
        nifti_path=str(ct_p),
        manufacturer="SIEMENS",
        slice_thickness_mm=1.5,
        convolution_kernel="B31f",
        slice_count=16,
        clinical_group="A",
        imaging_status=CaseImagingStatus.IMAGING_DONE.value,
    )
    store.update_case_status(cid, bid, "SUBJ_MPR1", lung_mask_path=str(lung_p))
    store.upsert_roi(
        roi_id="ROI_MPR1",
        cohort_id=cid,
        batch_id=bid,
        pseudo_id="SUBJ_MPR1",
        status=ROIStatus.APPROVED.value,
        source="model_auto",
        mask_path=str(roi_p),
        roi_mask_hash="abc12345",
        bbox=[10, 8, 6, 13, 11, 9],
        volume_mm3=61.44,
        max_diameter_mm=6.0,
        mean_hu=-50.0,
        lobe_label="RUL",
        is_target_nodule=True,
    )

    client = TestClient(app)
    r_meta = client.get(f"/api/cohorts/{cid}/cases/SUBJ_MPR1/volume-meta")
    assert r_meta.status_code == 200
    meta = r_meta.json()["meta"]
    assert meta["shape"] == [24, 20, 16]
    assert meta["has_lung_mask"] is True

    # Backward-compatible v1.1 call using slice_z & show_mask
    r_old = client.get(f"/api/cohorts/{cid}/cases/SUBJ_MPR1/slice?slice_z=11&roi_id=ROI_MPR1&show_mask=true")
    assert r_old.status_code == 200
    assert r_old.headers["X-Slice-Count"] == "16"
    assert r_old.headers["X-Plane"] == "axial"

    # New coronal & sagittal calls with lung overlay
    r_cor = client.get(
        f"/api/cohorts/{cid}/cases/SUBJ_MPR1/slice?plane=coronal&slice_index=9&roi_id=ROI_MPR1&show_lung=true&lung_alpha=0.3"
    )
    assert r_cor.status_code == 200
    assert r_cor.headers["X-Slice-Count"] == "20"
    assert r_cor.headers["X-Plane"] == "coronal"

    r_sag = client.get(
        f"/api/cohorts/{cid}/cases/SUBJ_MPR1/slice?plane=sagittal&slice_index=7&roi_id=ROI_MPR1&show_lung=true&lung_labels=1,4"
    )
    assert r_sag.status_code == 200
    assert r_sag.headers["X-Slice-Count"] == "24"
    assert r_sag.headers["X-Plane"] == "sagittal"

    # Invalid plane returns 400 with ERR_INVALID_PLANE
    r_bad = client.get(f"/api/cohorts/{cid}/cases/SUBJ_MPR1/slice?plane=invalid")
    assert r_bad.status_code == 400
    assert r_bad.json()["detail"]["error_code"] == ErrorCode.ERR_INVALID_PLANE.value
