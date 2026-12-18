"""Unit tests for Milestone 2: gpu_mutex, imaging_runner, roi_refiner, radiomics_runner, stats_engine, and audit export."""

from __future__ import annotations

import json
import threading
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from src.core.audit import export_reproducible_bundle
from src.core.cache_store import CacheStore
from src.core.contracts import (
    FORCED_OVERRIDE_TAG,
    ErrorCode,
    ForceOverrideRequest,
    UserRole,
)
from src.core.gpu_mutex import GPUMutex
from src.tools.imaging_runner import run_imaging_pipeline_for_case
from src.tools.radiomics_runner import run_radiomics_extraction
from src.tools.roi_refiner import refine_roi_from_seed
from src.tools.stats_engine import run_stats_and_plots


def _create_synthetic_lung_ct(path: Path, *, nodule_center: tuple[int, int, int] = (10, 16, 12), radius: int = 3, nodule_hu: float = -80.0, add_nodule: bool = True) -> Path:
    """Create a synthetic 32x32x24 3D CT NIfTI with lung parenchyma (-750 HU) and an optional spherical nodule."""
    vol = np.full((32, 32, 24), -750.0, dtype=np.float32)
    # Add outer chest wall (+50 HU) around edges so lung parenchyma is bounded
    vol[0:2, :, :] = 50.0
    vol[-2:, :, :] = 50.0
    vol[:, 0:2, :] = 50.0
    vol[:, -2:, :] = 50.0

    if add_nodule:
        cx, cy, cz = nodule_center
        xx, yy, zz = np.ogrid[:32, :32, :24]
        sphere = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2 <= radius**2
        vol[sphere] = nodule_hu

    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol, np.diag([1.0, 1.0, 1.0, 1.0])), str(path))
    return path


def test_gpu_mutex_serializes_concurrent_calls(tmp_path: Path) -> None:
    mutex = GPUMutex(lock_file=tmp_path / "gpu.lock")
    max_observed = 0
    lock_obs = threading.Lock()

    def worker() -> None:
        nonlocal max_observed
        with mutex.acquire("test"):
            cur = mutex.active_count()
            with lock_obs:
                max_observed = max(max_observed, cur)
            time.sleep(0.05)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_observed == 1
    assert mutex.active_count() == 0


def test_imaging_runner_normal_oom_timeout_and_empty_mask(tmp_path: Path) -> None:
    ct_path = _create_synthetic_lung_ct(tmp_path / "ct1.nii.gz", nodule_center=(10, 16, 16), radius=3)
    mutex = GPUMutex(lock_file=tmp_path / "gpu.lock")

    # Normal run with both lung lobe & nodule models
    res = run_imaging_pipeline_for_case(
        pseudo_id="SUBJ_001",
        nifti_path=ct_path,
        output_dir=tmp_path / "out_ok",
        model_ids=["totalsegmentator_lung", "monai_lung_nodule"],
        gpu_mutex=mutex,
    )
    assert res.ok is True
    assert len(res.data["roi_candidates"]) >= 1
    cand = res.data["roi_candidates"][0]
    assert cand["volume_mm3"] > 0
    assert cand["lobe_label"] in {"RUL", "RML", "RLL", "LUL", "LLL"}
    assert Path(cand["preview_png"]).exists()

    # Simulated 8GB VRAM OOM
    oom_res = run_imaging_pipeline_for_case(
        pseudo_id="SUBJ_001",
        nifti_path=ct_path,
        output_dir=tmp_path / "out_oom",
        model_ids=["monai_lung_nodule"],
        gpu_mutex=mutex,
        simulate_oom=True,
    )
    assert oom_res.ok is False
    assert oom_res.error_code == ErrorCode.ERR_VRAM_OOM

    # Simulated timeout
    to_res = run_imaging_pipeline_for_case(
        pseudo_id="SUBJ_001",
        nifti_path=ct_path,
        output_dir=tmp_path / "out_to",
        model_ids=["monai_lung_nodule"],
        gpu_mutex=mutex,
        timeout_seconds=0.3,
        simulate_timeout=2.0,
    )
    assert to_res.ok is False
    assert to_res.error_code == ErrorCode.ERR_MODEL_TIMEOUT

    # Empty mask (no nodule)
    empty_ct = _create_synthetic_lung_ct(tmp_path / "ct_empty.nii.gz", add_nodule=False)
    empty_res = run_imaging_pipeline_for_case(
        pseudo_id="SUBJ_EMPTY",
        nifti_path=empty_ct,
        output_dir=tmp_path / "out_empty",
        model_ids=["monai_lung_nodule"],
        gpu_mutex=mutex,
    )
    assert empty_res.ok is False
    assert empty_res.error_code == ErrorCode.ERR_EMPTY_MASK


def test_roi_refiner_seed_bounds_explosion_and_radiomics_local_cache(tmp_path: Path) -> None:
    ct_path = _create_synthetic_lung_ct(tmp_path / "ct_ref.nii.gz", nodule_center=(14, 16, 12), radius=3, nodule_hu=-50.0)

    # Normal <1s 3D region growing + lobe override
    ref = refine_roi_from_seed(
        pseudo_id="SUBJ_REF",
        nifti_path=ct_path,
        output_dir=tmp_path / "ref_out",
        seed_xyz=(14, 16, 12),
        hu_range=(-300.0, 200.0),
        lobe_override="RUL",
    )
    assert ref.ok is True
    assert ref.data["refine_latency_ms"] < 1000
    assert ref.data["lobe_label"] == "RUL"
    assert ref.data["lobe_override"] is True
    assert Path(ref.data["preview_png"]).exists()

    # Out of bounds
    oob = refine_roi_from_seed(
        pseudo_id="SUBJ_REF",
        nifti_path=ct_path,
        output_dir=tmp_path / "ref_out",
        seed_xyz=(99, 16, 12),
    )
    assert oob.error_code == ErrorCode.ERR_SEED_OUT_OF_BOUNDS

    # Region grow exploded (includes entire lung parenchyma -750 HU)
    exp = refine_roi_from_seed(
        pseudo_id="SUBJ_REF",
        nifti_path=ct_path,
        output_dir=tmp_path / "ref_out",
        seed_xyz=(14, 16, 12),
        hu_range=(-1000.0, 200.0),
    )
    assert exp.error_code == ErrorCode.ERR_REGION_GROW_EXPLODED

    # Radiomics incremental cache hit test: 2 cases -> modify 1 ROI hash -> 1 hit, 1 recompute
    store = CacheStore(tmp_path / "work")
    cid = store.create_cohort(name="RadCache", description="", status="ROI_REVIEW", created_by_role="PI")["cohort_id"]
    item1 = {
        "batch_id": "B1",
        "pseudo_id": "SUBJ_1",
        "patient_hash": "h1",
        "series_instance_uid": "s1",
        "roi_id": "R1",
        "nifti_path": str(ct_path),
        "mask_path": ref.data["mask_path"],
        "roi_mask_hash": ref.data["roi_mask_hash"],
        "clinical_group": "A",
    }
    item2 = {
        "batch_id": "B1",
        "pseudo_id": "SUBJ_2",
        "patient_hash": "h2",
        "series_instance_uid": "s2",
        "roi_id": "R2",
        "nifti_path": str(ct_path),
        "mask_path": ref.data["mask_path"],
        "roi_mask_hash": ref.data["roi_mask_hash"],
        "clinical_group": "B",
    }
    r1 = run_radiomics_extraction(store=store, cohort_id=cid, approved_items=[item1, item2])
    assert r1.ok is True
    assert r1.data["cache_hit_count"] == 0
    assert r1.data["recomputed_count"] == 2

    # Modify only item2's roi_mask_hash -> item1 hits cache, item2 recomputes
    item2_mod = {**item2, "roi_mask_hash": "updated_hash_v2"}
    r2 = run_radiomics_extraction(store=store, cohort_id=cid, approved_items=[item1, item2_mod])
    assert r2.ok is True
    assert r2.data["cache_hit_count"] == 1
    assert r2.data["recomputed_count"] == 1


def test_stats_engine_fdr_groupkfold_override_and_audit_zip(tmp_path: Path) -> None:
    store = CacheStore(tmp_path / "work")
    cid = store.create_cohort(name="StatsAuditTest", description="", status="STAT_AND_PLOT", created_by_role="PI")["cohort_id"]
    store.update_cohort(
        cid,
        model_version_lock="monai_lung_nodule@1.0.0",
        metadata_patch={"llm_model_name": "deepseek-chat"},
    )

    # Synthetic 16 patients (8 group A, 8 group B) with skewed volume feature
    rng = np.random.default_rng(42)
    rows = []
    for i in range(16):
        grp = "A" if i < 8 else "B"
        pid = f"SUBJ_{i:03d}"
        phash = f"hash_{i:03d}"
        vol = float(rng.exponential(200.0) + (500.0 if grp == "B" else 50.0))
        hu = float(rng.normal(-200.0 if grp == "A" else -60.0, 25.0))
        rows.append(
            {
                "cache_key": f"ck_{i}",
                "cohort_id": cid,
                "batch_id": "B1",
                "pseudo_id": pid,
                "patient_hash": phash,
                "roi_id": f"ROI_{i}",
                "clinical_group": grp,
                "manufacturer": "SIEMENS",
                "slice_thickness_mm": 1.0 if i < 14 else 4.0,
                "lobe_label": "RUL",
                "active": True,
                "feat_volume_mm3": vol,
                "feat_mean_hu": hu,
                "feat_glcm_contrast": float(rng.normal(2.0 if grp == "A" else 5.0, 0.8)),
            }
        )
    pq_path = store.upsert_features(cid, pd.DataFrame(rows))

    # 1. Normal deterministic stats run
    res = run_stats_and_plots(feature_parquet_path=pq_path, output_dir=tmp_path / "stats_out", dpi=300)
    assert res.ok is True
    assert res.data["fdr_method"] == "Benjamini-Hochberg FDR"
    assert res.data["patient_cv_auc"] is not None
    assert Path(res.data["table1_path"]).exists()
    assert len(res.data["figure_paths"]) == 2
    assert all("p_fdr" in t and "p_raw" in t for t in res.data["group_tests"])

    # 2. Sample size too small gate
    small_res = run_stats_and_plots(
        feature_parquet_path=pq_path,
        output_dir=tmp_path / "stats_small",
        filters={"max_slice_thickness_mm": 0.5},
    )
    assert small_res.ok is False
    assert small_res.error_code == ErrorCode.ERR_SAMPLE_SIZE_TOO_SMALL

    # 3. Force override without PI confirmation blocked; with PI confirmation tagged [研究者强制指定]
    bad_ov = run_stats_and_plots(
        feature_parquet_path=pq_path,
        output_dir=tmp_path / "stats_ov_bad",
        force_override=ForceOverrideRequest(enabled=True, forced_test="student_t", confirmed_by_pi=False, reason=""),
        operator_role=UserRole.PI,
    )
    assert bad_ov.error_code == ErrorCode.ERR_STAT_ASSUMPTION_VIOLATED

    ok_ov = run_stats_and_plots(
        feature_parquet_path=pq_path,
        output_dir=tmp_path / "stats_ov_ok",
        force_override=ForceOverrideRequest(
            enabled=True, forced_test="student_t", confirmed_by_pi=True, reason="审稿人要求补充参数检验敏感性分析"
        ),
        operator_role=UserRole.PI,
    )
    assert ok_ov.ok is True
    assert FORCED_OVERRIDE_TAG in ok_ov.data["audit_tags"]

    # Save stats run & test Audit ZIP export (RBAC + Stale + Normal)
    store.save_stats_run(
        cohort_id=cid,
        filters={},
        result=ok_ov.data,
        force_override=ok_ov.data["force_override"],
        audit_tags=ok_ov.data["audit_tags"],
        created_by_role="PI",
    )

    # ASSISTANT denied
    assert (
        export_reproducible_bundle(
            store=store, cohort_id=cid, output_dir=tmp_path / "export", operator_role=UserRole.ASSISTANT
        ).error_code
        == ErrorCode.ERR_PERMISSION_DENIED
    )

    # STALE report blocked
    store.update_cohort(cid, report_stale=True)
    assert (
        export_reproducible_bundle(
            store=store, cohort_id=cid, output_dir=tmp_path / "export", operator_role=UserRole.PI
        ).error_code
        == ErrorCode.ERR_REPORT_STALE
    )

    # Fresh stats run -> ZIP export succeeds with full manifest & checksums
    store.save_stats_run(
        cohort_id=cid,
        filters={},
        result=ok_ov.data,
        force_override=ok_ov.data["force_override"],
        audit_tags=ok_ov.data["audit_tags"],
        created_by_role="PI",
    )
    exp_res = export_reproducible_bundle(
        store=store, cohort_id=cid, output_dir=tmp_path / "export", operator_role=UserRole.PI
    )
    assert exp_res.ok is True
    zip_path = Path(exp_res.data["zip_path"])
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "DISCLAIMER_NON_DIAGNOSTIC.txt" in names
        assert "audit_manifest.json" in names
        assert "table1_baseline.csv" in names
        assert "stats_results.json" in names
        manifest = json.loads(zf.read("audit_manifest.json").decode("utf-8"))
        assert manifest["reproducible_archived"] is True
        assert manifest["stats_summary"]["has_force_override"] is True
        assert FORCED_OVERRIDE_TAG in manifest["stats_summary"]["audit_tags"]
        assert "table1_baseline.csv" in manifest["file_checksums"]
