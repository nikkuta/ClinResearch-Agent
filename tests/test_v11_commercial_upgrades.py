"""Unit & API tests for v1.1 commercial upgrades: dynamic salt, LOCAL_ONLY lock, Cohort CSV, multi-nodule policy, descriptive mode, async jobs, and image quality QC."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from pydicom.uid import generate_uid

from src.agent.llm_client import LLMClient
from src.api.app import create_app
from src.core.contracts import ErrorCode
from src.core.security import PrivacyMode, get_or_create_desensitize_salt
from src.tools.imaging_runner import assess_image_quality, dicom_series_to_nifti
from src.tools.stats_engine import run_stats_and_plots
from tests.test_api_e2e import _create_nodule_dicom_series


def test_dynamic_salt_and_local_only_privacy_lock(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("CLINRESEARCH_SALT", raising=False)
    secret_file = tmp_path / ".local_secret"
    s1 = get_or_create_desensitize_salt(secret_file)
    s2 = get_or_create_desensitize_salt(secret_file)
    assert len(s1) == 64
    assert s1 == s2

    # LOCAL_ONLY physically blocks external DeepSeek API even if key exists
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-dummy-test-key")
    client = LLMClient(profile_name="deepseek_api", offline_mode=False, privacy_mode=PrivacyMode.LOCAL_ONLY)
    assert client.is_live_available() is False
    resp = client.chat(system_prompt="sys", user_prompt="hi")
    assert resp["ok"] is False
    assert resp["error"] == ErrorCode.ERR_PRIVACY_MODE_BLOCKED.value
    assert resp.get("privacy_blocked") is True


def test_dual_stats_mode_and_multi_nodule_target_policy(tmp_path: Path) -> None:
    # 6 patients, patient 0 has TWO approved nodules: small one marked is_target_nodule=True, large one False
    rows = [
        {"patient_hash": "p0", "pseudo_id": "SUBJ_0", "roi_id": "R0_TARGET", "is_target_nodule": True, "active": True, "feat_volume_mm3": 120.0, "feat_mean_hu": -200.0},
        {"patient_hash": "p0", "pseudo_id": "SUBJ_0", "roi_id": "R0_LARGE", "is_target_nodule": False, "active": True, "feat_volume_mm3": 900.0, "feat_mean_hu": -50.0},
    ]
    for i in range(1, 6):
        rows.append(
            {"patient_hash": f"p{i}", "pseudo_id": f"SUBJ_{i}", "roi_id": f"R{i}", "is_target_nodule": True, "active": True, "feat_volume_mm3": 200.0 + i * 10, "feat_mean_hu": -150.0}
        )
    pq_path = tmp_path / "feat.parquet"
    pd.DataFrame(rows).to_parquet(pq_path, index=False)

    # Descriptive mode (no group_col!) with user_selected policy -> picks 120.0 for p0
    res_user = run_stats_and_plots(
        feature_parquet_path=pq_path,
        output_dir=tmp_path / "out_user",
        group_col=None,
        analysis_mode="descriptive",
        target_nodule_policy="user_selected",
    )
    assert res_user.ok is True
    assert res_user.data["analysis_mode"] == "descriptive"
    assert res_user.data["n_patients"] == 6
    vol_stat_user = next(r for r in res_user.data["descriptive_summary"] if r["feature"] == "feat_volume_mm3")
    assert vol_stat_user["min"] == 120.0

    # largest_volume policy -> picks 900.0 for p0
    res_large = run_stats_and_plots(
        feature_parquet_path=pq_path,
        output_dir=tmp_path / "out_large",
        group_col=None,
        analysis_mode="descriptive",
        target_nodule_policy="largest_volume",
    )
    assert res_large.ok is True
    vol_stat_large = next(r for r in res_large.data["descriptive_summary"] if r["feature"] == "feat_volume_mm3")
    assert vol_stat_large["max"] == 900.0


def test_async_job_cohort_csv_disk_cleanup_and_viewer_apis(tmp_path: Path) -> None:
    app = create_app(work_dir=tmp_path / "work", offline_llm=True, privacy_mode=PrivacyMode.LOCAL_ONLY)
    client = TestClient(app)

    # Health shows LOCAL_ONLY
    h = client.get("/api/health").json()
    assert h["privacy_mode"] == "LOCAL_ONLY"

    # Prepare 2 synthetic cases + Cohort-level clinical CSV
    bdir = tmp_path / "dicoms"
    for pid in ("P1", "P2"):
        _create_nodule_dicom_series(bdir / pid, patient_id=pid, series_uid=generate_uid(), nodule_radius=2, nodule_hu=-120, n_slices=10)
    csv_path = tmp_path / "master_clinical.csv"
    csv_path.write_text("PatientID,Group\nP1,A\nP2,B\n", encoding="utf-8")

    # Create Cohort & attach Cohort-level unified CSV
    cid = client.post("/api/cohorts", json={"name": "v1.1 异步与三栏测试队列"}, headers={"X-User-Role": "PI"}).json()["data"]["cohort"]["cohort_id"]
    att = client.post(f"/api/cohorts/{cid}/clinical-csv", json={"csv_path": str(csv_path), "group_col": "Group"}).json()
    assert att["ok"] is True

    # Ingest batch WITHOUT passing csv_path -> inherits Cohort CSV automatically!
    ing = client.post(f"/api/cohorts/{cid}/batches/ingest", json={"batch_dir": str(bdir)}, headers={"X-User-Role": "ASSISTANT"}).json()
    assert ing["ok"] is True
    assert ing["data"]["csv_alignment"]["group_counts"] == {"A": 1, "B": 1}
    bid = ing["data"]["batch_id"]

    # Launch async imaging job with intermediate DICOM cleanup enabled
    job_res = client.post(
        f"/api/cohorts/{cid}/batches/{bid}/imaging-exec-async",
        json={"selected_model_ids": ["totalsegmentator_lung", "monai_lung_nodule"], "cleanup_intermediate_dicoms": True},
        headers={"X-User-Role": "PI"},
    ).json()
    assert job_res["ok"] is True
    job_id = job_res["data"]["job_id"]

    # Poll until completed
    final_job = None
    for _ in range(60):
        j = client.get(f"/api/jobs/{job_id}").json()["job"]
        if j["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            final_job = j
            break
        time.sleep(0.25)
    assert final_job is not None
    assert final_job["status"] == "COMPLETED"
    assert final_job["completed"] == 2

    # Verify synchronized viewer slice API (with window/level + X-Slice-Count header) & image quality QC
    detail = client.get(f"/api/cohorts/{cid}").json()
    pid0 = detail["cases"][0]["pseudo_id"]
    sl = client.get(f"/api/cohorts/{cid}/cases/{pid0}/slice?slice_z=5&window_width=350&window_level=40&show_mask=true")
    assert sl.status_code == 200
    assert int(sl.headers["x-slice-count"]) == 10

    q = client.get(f"/api/cohorts/{cid}/cases/{pid0}/quality").json()
    assert q["ok"] is True
    assert q["quality"]["slice_count"] == 10

    # Verify intermediate desensitized DICOMs were cleaned up after NIfTI conversion (512GB SSD protection)
    desens_dir = Path(detail["cases"][0]["desensitized_dir"])
    assert len(list(desens_dir.glob("*.dcm"))) == 0
