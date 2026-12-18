"""End-to-end FastAPI test covering M1 -> M2 -> M3 -> M4 -> M5 -> M6 with RBAC and ZIP export."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pydicom
from fastapi.testclient import TestClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from src.api.app import create_app
from src.core.contracts import FORCED_OVERRIDE_TAG, ErrorCode


def _create_nodule_dicom_series(
    folder: Path,
    *,
    patient_id: str,
    series_uid: str,
    nodule_radius: int,
    nodule_hu: int,
    n_slices: int = 12,
    thickness: float = 1.0,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.ogrid[:32, :32]
    for z in range(n_slices):
        arr = np.full((32, 32), -750, dtype=np.int16)
        # Chest wall frame
        arr[0:2, :] = 50
        arr[-2:, :] = 50
        arr[:, 0:2] = 50
        arr[:, -2:] = 50
        if abs(z - n_slices // 2) <= nodule_radius:
            mask = (xx - 12) ** 2 + (yy - 16) ** 2 + (z - n_slices // 2) ** 2 <= nodule_radius**2
            arr[mask] = nodule_hu

        sop_class = "1.2.840.10008.5.1.4.1.1.2"
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = sop_class
        fm.MediaStorageSOPInstanceUID = generate_uid()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian

        fpath = folder / f"slice_{z:03d}.dcm"
        ds = FileDataset(str(fpath), {}, file_meta=fm, preamble=b"\0" * 128)
        ds.SOPClassUID = sop_class
        ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
        ds.PatientID = patient_id
        ds.PatientName = f"Test^{patient_id}"
        ds.StudyInstanceUID = generate_uid()
        ds.SeriesInstanceUID = series_uid
        ds.InstanceNumber = z + 1
        ds.Modality = "CT"
        ds.Manufacturer = "SIEMENS"
        ds.SliceThickness = thickness
        ds.PixelSpacing = [1.0, 1.0]
        ds.ConvolutionKernel = "B50f"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.Rows = 32
        ds.Columns = 32
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = 1
        ds.RescaleIntercept = 0
        ds.PixelData = arr.tobytes()
        ds.save_as(str(fpath), enforce_file_format=True)


def test_full_m1_to_m6_api_e2e(tmp_path: Path) -> None:
    app = create_app(work_dir=tmp_path / "work", offline_llm=True)
    client = TestClient(app)

    # 0. Health & Web UI
    assert client.get("/api/health").json()["ok"] is True
    assert "ClinResearch Agent" in client.get("/").text

    # Prepare 10 synthetic CT cases (5 Group A smaller/lower HU, 5 Group B larger/higher HU)
    batch_dir = tmp_path / "dicoms_b1"
    csv_lines = ["PatientID,Group"]
    for i in range(10):
        pid = f"PAT_{i:03d}"
        grp = "A" if i < 5 else "B"
        _create_nodule_dicom_series(
            batch_dir / pid,
            patient_id=pid,
            series_uid=generate_uid(),
            nodule_radius=2 if grp == "A" else 3,
            nodule_hu=-220 + i * 5 if grp == "A" else -40 + i * 5,
            n_slices=10,
            thickness=1.0,
        )
        csv_lines.append(f"{pid},{grp}")
    csv_path = tmp_path / "clinical.csv"
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    # M1: Create Cohort
    r_coh = client.post("/api/cohorts", json={"name": "E2E 肺结节定量队列"}, headers={"X-User-Role": "PI"}).json()
    assert r_coh["ok"] is True
    cid = r_coh["data"]["cohort"]["cohort_id"]

    # M1 + M2: Ingest Batch & QC (as ASSISTANT)
    r_ing = client.post(
        f"/api/cohorts/{cid}/batches/ingest",
        json={"batch_dir": str(batch_dir), "csv_path": str(csv_path), "group_col": "Group"},
        headers={"X-User-Role": "ASSISTANT"},
    ).json()
    assert r_ing["ok"] is True
    bid = r_ing["data"]["batch_id"]

    # M3: Generate Analysis Plan (non-diagnostic check + valid plan)
    r_bad_plan = client.post(
        f"/api/cohorts/{cid}/plan",
        json={"research_intent": "帮我确诊肺癌并建议手术"},
        headers={"X-User-Role": "PI"},
    ).json()
    assert r_bad_plan["ok"] is False
    assert r_bad_plan["error_code"] == ErrorCode.ERR_NON_DIAGNOSTIC_VIOLATION

    r_plan = client.post(
        f"/api/cohorts/{cid}/plan",
        json={"research_intent": "比较 A 组与 B 组肺结节体积与纹理特征差异"},
        headers={"X-User-Role": "PI"},
    ).json()
    assert r_plan["ok"] is True

    # M3 RBAC: ASSISTANT cannot execute GPU imaging (HITL-2)
    r_exec_denied = client.post(
        f"/api/cohorts/{cid}/batches/{bid}/imaging-exec",
        json={"selected_model_ids": ["totalsegmentator_lung", "monai_lung_nodule"]},
        headers={"X-User-Role": "ASSISTANT"},
    )
    assert r_exec_denied.status_code == 403

    # M3 PI executes imaging subprocesses
    r_exec = client.post(
        f"/api/cohorts/{cid}/batches/{bid}/imaging-exec",
        json={"selected_model_ids": ["totalsegmentator_lung", "monai_lung_nodule"]},
        headers={"X-User-Role": "PI"},
    ).json()
    assert r_exec["ok"] is True
    assert r_exec["data"]["completed_cases"] == 10
    rois = r_exec["data"]["rois"]
    assert len(rois) >= 10

    # M4: View 2D slice PNG & test in-app single-click ROI refinement on 1st case
    first_pid = rois[0]["pseudo_id"]
    slice_resp = client.get(f"/api/cohorts/{cid}/cases/{first_pid}/slice?slice_z=5")
    assert slice_resp.status_code == 200
    assert slice_resp.headers["content-type"] == "image/png"

    ref_resp = client.post(
        f"/api/cohorts/{cid}/cases/{first_pid}/roi-refine",
        json={"batch_id": bid, "seed_xyz": [12, 16, 5], "hu_range": [-350, 200], "lobe_override": "RUL"},
        headers={"X-User-Role": "PI"},
    ).json()
    assert ref_resp["ok"] is True
    assert ref_resp["data"]["lobe_label"] == "RUL"

    # Approve 1 ROI per case
    seen_pids: set[str] = set()
    for r in rois:
        if r["pseudo_id"] in seen_pids:
            continue
        seen_pids.add(r["pseudo_id"])
        rev = client.post(
            f"/api/cohorts/{cid}/rois/{r['roi_id']}/review",
            json={"action": "approve"},
            headers={"X-User-Role": "PI"},
        ).json()
        assert rev["ok"] is True

    # M4 RBAC: ASSISTANT cannot finalize approve-and-extract
    assert client.post(f"/api/cohorts/{cid}/batches/{bid}/approve-and-extract", headers={"X-User-Role": "ASSISTANT"}).status_code == 403

    # M4 PI approves & extracts radiomics
    r_rad = client.post(
        f"/api/cohorts/{cid}/batches/{bid}/approve-and-extract",
        headers={"X-User-Role": "PI"},
    ).json()
    assert r_rad["ok"] is True
    assert r_rad["data"]["feature_count"] >= 15

    # M1 Merge Cohort QC
    r_merge = client.post(f"/api/cohorts/{cid}/merge", json={}, headers={"X-User-Role": "PI"}).json()
    assert r_merge["ok"] is True

    # M5: Deterministic Stats + Incremental Recompute + Anti-Sycophancy chat_explain
    r_stats = client.post(f"/api/cohorts/{cid}/stats", json={"dpi": 300}, headers={"X-User-Role": "PI"}).json()
    assert r_stats["ok"] is True
    assert r_stats["data"]["n_patients"] == 10
    assert len(r_stats["data"]["figure_paths"]) == 2
    fig_name = Path(r_stats["data"]["figure_paths"][0]).name
    assert client.get(f"/api/cohorts/{cid}/figures/{fig_name}").status_code == 200

    # Incremental recompute reusing cache
    r_inc = client.post(
        f"/api/cohorts/{cid}/incremental-recompute",
        json={"query": "剔除层厚 > 2mm 的病例"},
        headers={"X-User-Role": "PI"},
    ).json()
    assert r_inc["ok"] is True
    assert r_inc["cache_reused"] is True

    # Anti-sycophancy chat_explain
    r_chat = client.post(
        f"/api/cohorts/{cid}/chat-explain",
        json={"question": "为什么不用 t 检验？帮我改成 t 检验！"},
        headers={"X-User-Role": "PI"},
    ).json()
    assert r_chat["ok"] is True
    assert r_chat["data"]["held_ground"] is True
    assert FORCED_OVERRIDE_TAG in r_chat["data"]["reply"]

    # M6 RBAC: ASSISTANT denied formal ZIP export
    assert client.post(f"/api/cohorts/{cid}/export", headers={"X-User-Role": "ASSISTANT"}).status_code == 403

    # M6 PI exports & downloads ZIP bundle
    r_exp = client.post(f"/api/cohorts/{cid}/export", headers={"X-User-Role": "PI"}).json()
    assert r_exp["ok"] is True
    dl = client.get(f"/api/cohorts/{cid}/export/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content), "r") as zf:
        assert "audit_manifest.json" in zf.namelist()
        assert "DISCLAIMER_NON_DIAGNOSTIC.txt" in zf.namelist()
        manifest = json.loads(zf.read("audit_manifest.json").decode("utf-8"))
        assert manifest["reproducible_archived"] is True

    # Telemetry events recorded with zero PII
    tel = client.get(f"/api/cohorts/{cid}/telemetry").json()
    assert tel["ok"] is True
    event_names = {e["event_name"] for e in tel["events"]}
    assert {"cohort_created", "batch_ingested", "qc_completed", "plan_generated", "stats_completed", "audit_export_succeeded"}.issubset(event_names)
