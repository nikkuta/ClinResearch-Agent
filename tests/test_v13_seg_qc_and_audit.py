"""Unit and integration tests for v1.3 Step 3: Single-case Seg-QC HTML report & M6 ZIP bundle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from src.agent.guardrails import check_non_diagnostic_compliance
from src.api.app import create_app
from src.core.audit import export_reproducible_bundle
from src.core.contracts import BatchStatus, CaseImagingStatus, CohortStatus, ErrorCode, ROIStatus
from src.tools.seg_qc_report import generate_seg_qc_html_report


def _make_truncated_fragmented_case(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create a CT volume with:
    1) A fragmented + Z=0 bottom-truncated ROI mask (2 disconnected components, touches z=0);
    2) A clean interior single-component ROI mask;
    3) A lung mask.
    """
    shape = (24, 24, 16)
    affine = np.diag([1.0, 1.0, 1.5, 1.0])
    ct = np.full(shape, -750.0, dtype=np.float32)
    ct[6:11, 8:13, 0:4] = -80.0
    ct[16:18, 16:18, 10:12] = -120.0

    lung = np.zeros(shape, dtype=np.uint8)
    lung[2:22, 2:22, 1:15] = 1

    # Fragmented + truncated at Z=0 (5x5 = 25 voxels touching z=0) + separate 2x2x2 island
    trunc_roi = np.zeros(shape, dtype=np.uint8)
    trunc_roi[6:11, 8:13, 0:4] = 1
    trunc_roi[16:18, 16:18, 10:12] = 1

    # Clean interior single-component mask
    clean_roi = np.zeros(shape, dtype=np.uint8)
    clean_roi[8:14, 8:14, 5:11] = 1

    ct_p = tmp_path / "ct.nii.gz"
    lung_p = tmp_path / "lung.nii.gz"
    trunc_p = tmp_path / "roi_trunc.nii.gz"
    clean_p = tmp_path / "roi_clean.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_p))
    nib.save(nib.Nifti1Image(lung, affine), str(lung_p))
    nib.save(nib.Nifti1Image(trunc_roi, affine), str(trunc_p))
    nib.save(nib.Nifti1Image(clean_roi, affine), str(clean_p))
    return ct_p, lung_p, trunc_p, clean_p


def test_seg_qc_connectivity_truncation_and_zero_leakage(tmp_path: Path) -> None:
    ct_p, lung_p, trunc_p, clean_p = _make_truncated_fragmented_case(tmp_path)

    # Case 1: Fragmented + bottom-truncated ROI
    res = generate_seg_qc_html_report(
        nifti_path=ct_p,
        mask_path=trunc_p,
        output_dir=tmp_path / "qc_out",
        pseudo_id="SUBJ_QC01",
        roi_id="ROI_TRUNC",
        roi_mask_hash="deadbeef12345678",
        lobe_label="RLL",
        lung_mask_path=lung_p,
    )
    assert res.ok, res.data
    assert res.data["compliance_verified"] is True
    assert res.data["overall_status"] == "WARN"
    assert res.data["has_truncation"] is True
    assert res.data["has_fragmentation"] is True
    assert res.data["connectivity"]["cc6_count"] == 2
    assert res.data["connectivity"]["cc26_count"] == 2
    assert res.data["connectivity"]["cc26_largest_ratio_pct"] < 100.0

    z_min = next(b for b in res.data["boundary_checks"] if b["face_key"] == "z_min")
    assert z_min["is_truncated"] is True
    assert z_min["touching_voxels"] == 25

    html_p = Path(res.data["html_path"])
    assert html_p.exists()
    assert html_p.name == "SUBJ_QC01_ROI_TRUNC_分割质控报告.html"
    html_text = html_p.read_text(encoding="utf-8")
    assert "下缘 (Z 轴下界)" in html_text
    assert "截断 25 体素" in html_text
    assert "当前测得体积仅代表扫描覆盖范围内" in html_text
    assert "@media print" in html_text
    assert "data:image/png;base64," in html_text
    # Zero local path & zero PII leakage
    assert str(tmp_path) not in html_text
    assert "/tmp/" not in html_text
    assert "/home/" not in html_text
    assert check_non_diagnostic_compliance(html_text).ok

    # Case 2: Clean interior single-component ROI
    res_clean = generate_seg_qc_html_report(
        nifti_path=ct_p,
        mask_path=clean_p,
        output_dir=tmp_path / "qc_out",
        pseudo_id="SUBJ_QC02",
        roi_id="ROI_CLEAN",
        roi_mask_hash="cafebabe87654321",
        lobe_label="RUL",
        lung_mask_path=lung_p,
    )
    assert res_clean.ok
    assert res_clean.data["overall_status"] == "PASS"
    assert res_clean.data["has_truncation"] is False
    assert res_clean.data["has_fragmentation"] is False
    assert res_clean.data["connectivity"]["cc26_count"] == 1
    assert res_clean.data["connectivity"]["cc26_largest_ratio_pct"] == 100.0


def test_seg_qc_api_and_m6_zip_bundle_integration(tmp_path: Path) -> None:
    ct_p, lung_p, trunc_p, _ = _make_truncated_fragmented_case(tmp_path)
    app = create_app(work_dir=tmp_path / "work")
    store = app.state.store

    coh = store.create_cohort(name="QC Zip Cohort", description="", status=CohortStatus.REPORT_READY.value, created_by_role="PI")
    cid = coh["cohort_id"]
    store.update_cohort(cid, model_version_lock="monai_nodule@1.0+totalsegmentator@2.0", metadata_patch={"llm_model_name": "qwen2.5:7b"})
    bat = store.create_batch(
        cohort_id=cid,
        batch_dir=str(tmp_path),
        csv_path=None,
        group_col=None,
        status=BatchStatus.CACHED.value,
        created_by_role="PI",
    )
    bid = bat["batch_id"]
    store.upsert_case(
        cohort_id=cid,
        batch_id=bid,
        pseudo_id="SUBJ_ZIP1",
        patient_hash="hash_zip1",
        series_instance_uid="1.2.840.1",
        desensitized_dir=str(tmp_path),
        nifti_path=str(ct_p),
        manufacturer="SIEMENS",
        slice_thickness_mm=1.5,
        convolution_kernel="B31f",
        slice_count=16,
        clinical_group="A",
        imaging_status=CaseImagingStatus.FEATURE_CACHED.value,
    )
    store.update_case_status(cid, bid, "SUBJ_ZIP1", lung_mask_path=str(lung_p))
    store.upsert_roi(
        roi_id="ROI_ZIP1",
        cohort_id=cid,
        batch_id=bid,
        pseudo_id="SUBJ_ZIP1",
        status=ROIStatus.APPROVED.value,
        source="model_auto",
        mask_path=str(trunc_p),
        roi_mask_hash="aabbccdd11223344",
        bbox=[0, 8, 6, 11, 17, 17],
        volume_mm3=162.0,
        max_diameter_mm=12.0,
        mean_hu=-85.0,
        lobe_label="RLL",
        is_target_nodule=True,
    )
    store.save_stats_run(
        cohort_id=cid,
        filters={},
        result={"n_patients": 1, "analysis_mode": "descriptive", "dpi": 300},
        force_override={},
        audit_tags=[],
        created_by_role="PI",
    )

    # Test HTTP endpoints
    client = TestClient(app)
    r_post = client.post(f"/api/cohorts/{cid}/cases/SUBJ_ZIP1/seg-qc-report?roi_id=ROI_ZIP1")
    assert r_post.status_code == 200
    body = r_post.json()
    assert body["ok"] is True
    assert body["data"]["has_truncation"] is True
    assert "seg-qc-report/html" in body["data"]["html_url"]

    r_html = client.get(body["data"]["html_url"])
    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    assert "单病例医学影像分割质控报告" in r_html.text

    # Test M6 ZIP bundle includes qc_reports/ and meshes/*.stl with SHA-256 checksums
    exp = export_reproducible_bundle(store=store, cohort_id=cid, output_dir=tmp_path / "exports", operator_role="PI")
    assert exp.ok, exp.message
    zip_p = Path(exp.data["zip_path"])
    assert zip_p.exists()

    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
        assert "qc_reports/SUBJ_ZIP1_ROI_ZIP1_分割质控报告.html" in names
        assert "qc_reports/SUBJ_ZIP1_ROI_ZIP1_seg_qc.json" in names
        assert "meshes/SUBJ_ZIP1_ROI_ZIP1.stl" in names
        assert "meshes/SUBJ_ZIP1_lung.stl" in names
        manifest = json.loads(zf.read("audit_manifest.json").decode("utf-8"))
        assert manifest["v13_viewer_and_seg_qc"]["seg_qc_report_count"] == 1
        assert manifest["v13_viewer_and_seg_qc"]["stl_mesh_count"] == 2
        assert "ROI_ZIP1" in manifest["v13_viewer_and_seg_qc"]["truncated_roi_ids"]
        assert "qc_reports/SUBJ_ZIP1_ROI_ZIP1_分割质控报告.html" in manifest["file_checksums"]
        assert "meshes/SUBJ_ZIP1_ROI_ZIP1.stl" in manifest["file_checksums"]
