"""Unit tests for v1.2 Step 1: INTERNAL_TRAIN/EXTERNAL_TEST isolation and ICC(2,1) feature stability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydicom.uid import generate_uid

from src.core.cache_store import CacheStore
from src.core.contracts import BatchRole, ErrorCode, UserRole
from src.core.state_machine import CohortStateMachine
from src.tools.icc_stability import compute_icc_2_1, run_icc_stability
from tests.test_api_e2e import _create_nodule_dicom_series


def test_batch_role_isolation_blocks_cross_role_patient_leakage(tmp_path: Path) -> None:
    store = CacheStore(tmp_path / "work")
    sm = CohortStateMachine(store)
    cid = sm.create_cohort(name="外部验证隔离测试队列", role=UserRole.PI).data["cohort"]["cohort_id"]

    # Batch 1: INTERNAL_TRAIN with P1, P2
    b_train = tmp_path / "train_dicoms"
    for pid in ("P1", "P2"):
        _create_nodule_dicom_series(
            b_train / pid, patient_id=pid, series_uid=generate_uid(), nodule_radius=2, nodule_hu=-120, n_slices=10
        )

    res_train = sm.ingest_and_qc_batch(
        cohort_id=cid,
        batch_dir=b_train,
        output_base_dir=tmp_path / "out",
        role=UserRole.ASSISTANT,
        batch_role=BatchRole.INTERNAL_TRAIN,
        center_code="CENTER_A",
    )
    assert res_train.ok is True
    assert res_train.data["batch_role"] == "INTERNAL_TRAIN"

    # Batch 2: EXTERNAL_TEST containing leaked patient P1 -> MUST block with ERR_PATIENT_LEAKAGE_DETECTED
    b_ext_leak = tmp_path / "ext_leak_dicoms"
    _create_nodule_dicom_series(
        b_ext_leak / "P1", patient_id="P1", series_uid=generate_uid(), nodule_radius=2, nodule_hu=-120, n_slices=10
    )
    _create_nodule_dicom_series(
        b_ext_leak / "P99", patient_id="P99", series_uid=generate_uid(), nodule_radius=2, nodule_hu=-120, n_slices=10
    )

    res_leak = sm.ingest_and_qc_batch(
        cohort_id=cid,
        batch_dir=b_ext_leak,
        output_base_dir=tmp_path / "out",
        role=UserRole.ASSISTANT,
        batch_role=BatchRole.EXTERNAL_TEST,
        center_code="CENTER_B",
    )
    assert res_leak.ok is False
    assert res_leak.error_code == ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED
    assert len(res_leak.data["leaked_pseudo_ids"]) == 1

    # Batch 3: Clean EXTERNAL_TEST with distinct patient P99 -> passes and stays strictly isolated
    b_ext_clean = tmp_path / "ext_clean_dicoms"
    _create_nodule_dicom_series(
        b_ext_clean / "P99", patient_id="P99", series_uid=generate_uid(), nodule_radius=2, nodule_hu=-120, n_slices=10
    )
    res_ext = sm.ingest_and_qc_batch(
        cohort_id=cid,
        batch_dir=b_ext_clean,
        output_base_dir=tmp_path / "out",
        role=UserRole.ASSISTANT,
        batch_role=BatchRole.EXTERNAL_TEST,
        center_code="CENTER_B",
    )
    assert res_ext.ok is True
    assert res_ext.data["batch_role"] == "EXTERNAL_TEST"
    assert store.check_cross_role_patient_leakage(cid) == []


def test_icc_2_1_stability_filters_noisy_and_zero_variance_features(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 12
    base_vol = rng.uniform(100.0, 900.0, size=n)
    base_hu = rng.uniform(-600.0, -100.0, size=n)

    # Identical measurement -> ICC == 1.0
    icc_id, ci_id = compute_icc_2_1(base_vol, base_vol)
    assert icc_id == 1.0
    assert ci_id == (1.0, 1.0)

    # Build Parquet with observer_id = primary vs reader_2 + an EXTERNAL_TEST row that must be ignored
    rows = []
    for i in range(n):
        rows.append(
            {
                "patient_hash": f"p{i}",
                "pseudo_id": f"SUBJ_{i}",
                "batch_role": "INTERNAL_TRAIN",
                "observer_id": "primary",
                "active": True,
                "is_target_nodule": True,
                "feat_stable_vol": float(base_vol[i]),
                "feat_noisy_texture": float(rng.normal(0.0, 50.0)),
                "feat_constant": 1.0,
            }
        )
        rows.append(
            {
                "patient_hash": f"p{i}",
                "pseudo_id": f"SUBJ_{i}",
                "batch_role": "INTERNAL_TRAIN",
                "observer_id": "reader_2",
                "active": True,
                "is_target_nodule": True,
                "feat_stable_vol": float(base_vol[i] + rng.normal(0.0, 8.0)),
                "feat_noisy_texture": float(rng.normal(0.0, 50.0)),
                "feat_constant": 1.0,
            }
        )
    # Add an EXTERNAL_TEST paired case to confirm it is excluded from ICC count
    for obs in ("primary", "reader_2"):
        rows.append(
            {
                "patient_hash": "ext_0",
                "pseudo_id": "SUBJ_EXT_0",
                "batch_role": "EXTERNAL_TEST",
                "observer_id": obs,
                "active": True,
                "is_target_nodule": True,
                "feat_stable_vol": 500.0,
                "feat_noisy_texture": 10.0,
                "feat_constant": 1.0,
            }
        )

    pq_path = tmp_path / "features.parquet"
    pd.DataFrame(rows).to_parquet(pq_path, index=False)

    res = run_icc_stability(
        output_dir=tmp_path / "icc_out",
        feature_parquet_path=pq_path,
        observer_a="primary",
        observer_b="reader_2",
        icc_threshold=0.75,
    )
    assert res.ok is True
    assert res.data["n_paired_patients"] == n  # EXTERNAL_TEST excluded!
    assert "feat_stable_vol" in res.data["stable_features"]
    assert "feat_noisy_texture" in res.data["dropped_features"]
    assert "feat_constant" in res.data["dropped_features"]
    assert Path(res.data["icc_table_path"]).exists()
    assert Path(res.data["icc_plot_path"]).exists()

    # Too few paired cases -> ERR_ICC_SAMPLE_TOO_SMALL
    small_res = run_icc_stability(
        output_dir=tmp_path / "icc_small",
        df_a=pd.DataFrame(rows[:4]),
        df_b=pd.DataFrame(rows[1:5]),
        min_icc_cases=5,
    )
    assert small_res.ok is False
    assert small_res.error_code == ErrorCode.ERR_ICC_SAMPLE_TOO_SMALL
