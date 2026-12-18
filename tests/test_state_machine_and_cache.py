"""Unit tests for Milestone 1: SQLite/Parquet CacheStore, CohortStateMachine, RBAC, rollback, and crash recovery."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydicom.uid import generate_uid

from src.core.cache_store import CacheStore
from src.core.contracts import (
    BatchStatus,
    CaseImagingStatus,
    CohortStatus,
    ErrorCode,
    QCRules,
    ROIStatus,
    UserRole,
    compute_cache_key,
)
from src.core.state_machine import CohortStateMachine
from tests.test_dicom_qc import _create_synthetic_dicom


def _make_batch(base: Path, patients: list[tuple[str, str, float, str]]) -> tuple[Path, Path]:
    """patients: list of (patient_id, manufacturer, slice_thickness, group)"""
    bdir = base / "dicoms"
    csv_lines = ["PatientID,Group"]
    for pid, mfr, thick, grp in patients:
        s_uid = generate_uid()
        for i in range(3):
            _create_synthetic_dicom(
                bdir / pid / f"s{i}.dcm",
                patient_id=pid,
                series_uid=s_uid,
                manufacturer=mfr,
                slice_thickness=thick,
            )
        csv_lines.append(f"{pid},{grp}")
    csv_path = base / "clinical.csv"
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    return bdir, csv_path


def test_multi_batch_ingest_cross_batch_duplicate_and_rbac(tmp_path: Path) -> None:
    store = CacheStore(tmp_path / "work")
    sm = CohortStateMachine(store)

    # Create cohort as ASSISTANT (allowed as draft)
    c_res = sm.create_cohort(name="肺结节回顾性队列 A", role=UserRole.ASSISTANT)
    assert c_res.ok is True
    cohort_id = c_res.data["cohort"]["cohort_id"]

    # Batch 1: 2 clean cases
    b1_dir, b1_csv = _make_batch(
        tmp_path / "b1",
        [("PAT_001", "SIEMENS", 1.0, "A"), ("PAT_002", "SIEMENS", 1.0, "B")],
    )
    res1 = sm.ingest_and_qc_batch(
        cohort_id=cohort_id,
        batch_dir=b1_dir,
        output_base_dir=tmp_path / "out",
        csv_path=b1_csv,
        group_col="Group",
        qc_rules=QCRules(min_slices_per_series=3),
        role=UserRole.ASSISTANT,
    )
    assert res1.ok is True
    assert store.get_cohort(cohort_id)["status"] == CohortStatus.PLAN_AND_MODEL_CONFIRM.value
    cases_b1 = store.list_cases(cohort_id, batch_id=res1.data["batch_id"])
    assert len(cases_b1) == 2
    assert {c["clinical_group"] for c in cases_b1} == {"A", "B"}

    # Batch 2: includes duplicate PAT_001 + new PAT_003 -> blocked by cross-batch duplicate
    b2_dir, b2_csv = _make_batch(
        tmp_path / "b2",
        [("PAT_001", "SIEMENS", 1.0, "A"), ("PAT_003", "SIEMENS", 1.0, "A")],
    )
    res2 = sm.ingest_and_qc_batch(
        cohort_id=cohort_id,
        batch_dir=b2_dir,
        output_base_dir=tmp_path / "out",
        csv_path=b2_csv,
        group_col="Group",
        qc_rules=QCRules(min_slices_per_series=3),
        role=UserRole.ASSISTANT,
    )
    assert res2.ok is False
    assert res2.error_code == ErrorCode.ERR_DUPLICATE_PATIENT_ACROSS_BATCH
    assert store.get_cohort(cohort_id)["status"] == CohortStatus.QC_RECOVERY.value

    # ASSISTANT cannot confirm HITL-1 recovery
    denied = sm.confirm_qc_recovery(
        cohort_id=cohort_id,
        batch_id=res2.data["batch_id"],
        role=UserRole.ASSISTANT,
        action_type="exclude_duplicates",
        output_base_dir=tmp_path / "out",
        qc_rules=QCRules(min_slices_per_series=3),
    )
    assert denied.ok is False
    assert denied.error_code == ErrorCode.ERR_PERMISSION_DENIED

    # PI confirms excluding duplicate -> passes with remaining clean PAT_003
    ok_pi = sm.confirm_qc_recovery(
        cohort_id=cohort_id,
        batch_id=res2.data["batch_id"],
        role=UserRole.PI,
        action_type="exclude_duplicates",
        output_base_dir=tmp_path / "out",
        qc_rules=QCRules(min_slices_per_series=3),
    )
    assert ok_pi.ok is True
    assert store.get_cohort(cohort_id)["status"] == CohortStatus.PLAN_AND_MODEL_CONFIRM.value


def test_model_version_lock_crash_recovery_roi_rollback_and_merge_qc(tmp_path: Path) -> None:
    store = CacheStore(tmp_path / "work")
    sm = CohortStateMachine(store)
    cohort_id = sm.create_cohort(name="多批合并测试队列", role=UserRole.PI).data["cohort"]["cohort_id"]

    # RBAC on model version lock
    assert sm.lock_model_version(cohort_id=cohort_id, model_version_lock="monai_lung_nodule@1.0.0", role=UserRole.ASSISTANT).error_code == ErrorCode.ERR_PERMISSION_DENIED
    assert sm.lock_model_version(cohort_id=cohort_id, model_version_lock="monai_lung_nodule@1.0.0", role=UserRole.PI).ok is True
    assert sm.lock_model_version(cohort_id=cohort_id, model_version_lock="monai_lung_nodule@2.0.0", role=UserRole.PI).error_code == ErrorCode.ERR_MODEL_VERSION_CONFLICT

    # Ingest batch 1
    b1_dir, b1_csv = _make_batch(tmp_path / "b1", [("P1", "SIEMENS", 1.0, "A"), ("P2", "SIEMENS", 1.0, "B")])
    r1 = sm.ingest_and_qc_batch(
        cohort_id=cohort_id,
        batch_dir=b1_dir,
        output_base_dir=tmp_path / "out",
        csv_path=b1_csv,
        group_col="Group",
        qc_rules=QCRules(min_slices_per_series=3),
        role=UserRole.PI,
    )
    b1_id = r1.data["batch_id"]
    cases = store.list_cases(cohort_id, batch_id=b1_id)

    # Simulate crash mid-imaging: case 0 done, case 1 running
    store.update_batch(b1_id, status=BatchStatus.IMAGING_RUNNING.value)
    store.update_case_status(cohort_id, b1_id, cases[0]["pseudo_id"], imaging_status=CaseImagingStatus.IMAGING_DONE.value)
    store.update_case_status(cohort_id, b1_id, cases[1]["pseudo_id"], imaging_status=CaseImagingStatus.IMAGING_RUNNING.value)

    rec = sm.recover_interrupted_tasks(cohort_id)
    assert rec.ok is True
    assert b1_id in rec.data["recovered_batches"]
    assert rec.data["recovered_cases"] == 1
    assert store.get_batch(b1_id)["status"] == BatchStatus.INTERRUPTED.value
    refreshed = {c["pseudo_id"]: c["imaging_status"] for c in store.list_cases(cohort_id, batch_id=b1_id)}
    assert refreshed[cases[0]["pseudo_id"]] == CaseImagingStatus.IMAGING_DONE.value
    assert refreshed[cases[1]["pseudo_id"]] == CaseImagingStatus.PENDING_RESUME.value

    # M4 rollback: 0 approved ROIs blocks merge and marks report STALE
    store.update_batch(b1_id, status=BatchStatus.CACHED.value)
    gate = sm.check_roi_gate_and_rollback(cohort_id=cohort_id, batch_id=b1_id)
    assert gate.ok is False
    assert gate.error_code == ErrorCode.ERR_NO_APPROVED_ROI
    assert store.get_cohort(cohort_id)["report_stale"] is True

    # Approve 1 ROI and verify merge passes
    store.update_batch(b1_id, status=BatchStatus.CACHED.value)
    store.upsert_roi(
        roi_id="ROI_1",
        cohort_id=cohort_id,
        batch_id=b1_id,
        pseudo_id=cases[0]["pseudo_id"],
        status=ROIStatus.APPROVED.value,
        source="model_auto",
        mask_path="/tmp/m1.nii.gz",
        roi_mask_hash="abc123",
        bbox=[0, 0, 0, 5, 5, 5],
        volume_mm3=120.0,
        max_diameter_mm=8.5,
        mean_hu=-200.0,
        lobe_label="RUL",
    )
    merge_res = sm.merge_cohort_qc(cohort_id=cohort_id, role=UserRole.PI)
    assert merge_res.ok is True
    assert store.get_cohort(cohort_id)["status"] == CohortStatus.STAT_AND_PLOT.value

    # Unlock model lock marks report stale
    unlock_res = sm.unlock_model_version(cohort_id=cohort_id, role=UserRole.PI, confirmed=True)
    assert unlock_res.ok is True
    assert store.get_cohort(cohort_id)["report_stale"] is True
    assert store.get_cohort(cohort_id)["model_version_lock"] is None


def test_parquet_feature_cache_and_cache_key(tmp_path: Path) -> None:
    store = CacheStore(tmp_path / "work")
    cid = store.create_cohort(name="CacheTest", description="", status="COHORT_INIT", created_by_role="PI")["cohort_id"]

    k1 = compute_cache_key(
        pseudo_id="SUBJ_1",
        series_instance_uid="1.2.3",
        imaging_model_id="monai_lung_nodule",
        imaging_model_version="1.0.0",
        roi_mask_hash="hash_v1",
        radiomics_params_hash="rad_v1",
    )
    k2 = compute_cache_key(
        pseudo_id="SUBJ_1",
        series_instance_uid="1.2.3",
        imaging_model_id="monai_lung_nodule",
        imaging_model_version="1.0.0",
        roi_mask_hash="hash_v2",
        radiomics_params_hash="rad_v1",
    )
    assert k1 != k2

    df = pd.DataFrame([{"cache_key": k1, "pseudo_id": "SUBJ_1", "roi_id": "R1", "volume_mm3": 100.0}])
    store.upsert_features(cid, df)
    assert k1 in store.get_cached_keys(cid)

    store.deactivate_case_features(cid, "SUBJ_1")
    assert k1 not in store.get_cached_keys(cid)
