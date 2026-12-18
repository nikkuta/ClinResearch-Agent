"""Unit and API tests for v1.3 Step 2: pure-CPU marching_cubes 3D mesh & binary STL exporter."""

from __future__ import annotations

import struct
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.contracts import BatchStatus, CaseImagingStatus, CohortStatus, ErrorCode, ROIStatus
from src.tools.mesh_exporter import extract_case_surface_meshes


def _make_mesh_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    shape = (20, 20, 16)
    affine = np.diag([1.0, 1.0, 1.5, 1.0])
    ct = np.full(shape, -700.0, dtype=np.float32)

    lung = np.zeros(shape, dtype=np.uint8)
    lung[2:18, 3:17, 2:14] = 1

    # Boundary-touching ROI (touches z=0) to verify watertight zero-padding
    roi = np.zeros(shape, dtype=np.uint8)
    roi[6:12, 7:13, 0:5] = 1

    empty = np.zeros(shape, dtype=np.uint8)

    ct_p = tmp_path / "ct.nii.gz"
    lung_p = tmp_path / "lung.nii.gz"
    roi_p = tmp_path / "roi.nii.gz"
    empty_p = tmp_path / "empty.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_p))
    nib.save(nib.Nifti1Image(lung, affine), str(lung_p))
    nib.save(nib.Nifti1Image(roi, affine), str(roi_p))
    nib.save(nib.Nifti1Image(empty, affine), str(empty_p))
    return ct_p, lung_p, roi_p, empty_p


def test_mesh_extraction_and_binary_stl_format(tmp_path: Path) -> None:
    ct_p, lung_p, roi_p, empty_p = _make_mesh_fixture(tmp_path)

    res = extract_case_surface_meshes(
        nifti_path=ct_p,
        output_dir=tmp_path / "meshes",
        pseudo_id="SUBJ_3D01",
        roi_id="ROI_3D01",
        roi_mask_path=roi_p,
        lung_mask_path=lung_p,
        include_lung=True,
    )
    assert res.ok
    layers = {l["layer_id"]: l for l in res.data["layers"]}
    assert "lung" in layers and "roi" in layers
    assert layers["roi"]["n_faces"] > 0
    assert len(layers["roi"]["vertices"]) == layers["roi"]["n_vertices"] * 3
    assert len(layers["roi"]["faces"]) == layers["roi"]["n_faces"] * 3

    # Verify standard binary STL structure: 80B header + 4B uint32 + 50 * n_faces
    for key in ("lung", "roi"):
        stl_p = Path(res.data["stl_paths"][key])
        assert stl_p.exists()
        raw = stl_p.read_bytes()
        assert len(raw) >= 84
        n_tris = struct.unpack("<I", raw[80:84])[0]
        assert n_tris == layers[key]["n_faces"]
        assert len(raw) == 84 + 50 * n_tris

    # Empty mask -> ERR_MESH_EMPTY_SURFACE
    res_empty = extract_case_surface_meshes(
        nifti_path=ct_p,
        output_dir=tmp_path / "meshes_empty",
        pseudo_id="SUBJ_EMPTY",
        roi_id="ROI_EMPTY",
        roi_mask_path=empty_p,
        lung_mask_path=None,
        include_lung=False,
    )
    assert not res_empty.ok
    assert res_empty.error_code == ErrorCode.ERR_MESH_EMPTY_SURFACE


def test_mesh_and_stl_api_endpoints(tmp_path: Path) -> None:
    ct_p, lung_p, roi_p, _ = _make_mesh_fixture(tmp_path)
    app = create_app(work_dir=tmp_path / "work")
    store = app.state.store

    coh = store.create_cohort(name="3D Test", description="", status=CohortStatus.ROI_REVIEW.value, created_by_role="PI")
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
        pseudo_id="SUBJ_3D02",
        patient_hash="hash_3d02",
        series_instance_uid="1.2.3.4",
        desensitized_dir=str(tmp_path),
        nifti_path=str(ct_p),
        manufacturer="GE",
        slice_thickness_mm=1.5,
        convolution_kernel="STANDARD",
        slice_count=16,
        clinical_group="B",
        imaging_status=CaseImagingStatus.IMAGING_DONE.value,
    )
    store.update_case_status(cid, bid, "SUBJ_3D02", lung_mask_path=str(lung_p))
    store.upsert_roi(
        roi_id="ROI_3D02",
        cohort_id=cid,
        batch_id=bid,
        pseudo_id="SUBJ_3D02",
        status=ROIStatus.APPROVED.value,
        source="model_auto",
        mask_path=str(roi_p),
        roi_mask_hash="hash3d02",
        bbox=[0, 7, 6, 4, 12, 11],
        volume_mm3=270.0,
        max_diameter_mm=8.5,
        mean_hu=-120.0,
        lobe_label="RLL",
        is_target_nodule=True,
    )

    client = TestClient(app)
    r_mesh = client.get(f"/api/cohorts/{cid}/cases/SUBJ_3D02/mesh?roi_id=ROI_3D02&include_lung=true")
    assert r_mesh.status_code == 200
    body = r_mesh.json()
    assert body["ok"] is True
    assert len(body["data"]["layers"]) == 2

    r_stl_roi = client.get(f"/api/cohorts/{cid}/cases/SUBJ_3D02/mesh/stl?target=roi&roi_id=ROI_3D02")
    assert r_stl_roi.status_code == 200
    assert len(r_stl_roi.content) > 84
    n_tris = struct.unpack("<I", r_stl_roi.content[80:84])[0]
    assert len(r_stl_roi.content) == 84 + 50 * n_tris

    r_stl_lung = client.get(f"/api/cohorts/{cid}/cases/SUBJ_3D02/mesh/stl?target=lung&roi_id=ROI_3D02")
    assert r_stl_lung.status_code == 200
    assert len(r_stl_lung.content) > 84
