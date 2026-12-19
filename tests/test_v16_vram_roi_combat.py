"""Tests for v1.6: Ollama VRAM unload, ROI max_radius_mm & Undo snapshots, ComBat harmonization, and UI stepper."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import nibabel as nib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.agent.llm_client import LLMClient, unload_ollama_if_running
from src.api.app import create_app
from src.core.cache_store import CacheStore
from src.core.contracts import ErrorCode
from src.tools.combat_harmonizer import run_combat_harmonization
from src.tools.roi_refiner import refine_roi_from_seed


def _make_connected_nifti(path: Path) -> Path:
    """Create a 32x32x16 CT volume with a large connected focal bar at HU=50 (spacing=1mm)."""
    vol = np.full((32, 32, 16), -800.0, dtype=np.float32)
    vol[8:24, 10:22, 5:11] = 50.0
    img = nib.Nifti1Image(vol, np.diag([1.0, 1.0, 1.0, 1.0]))
    nib.save(img, str(path))
    return path


def test_ollama_unload_model_and_skip_non_ollama(monkeypatch) -> None:
    # Offline / API profiles skip safely without HTTP requests
    api_client = LLMClient(profile_name="deepseek_api", offline_mode=False)
    res_api = api_client.unload_model()
    assert res_api["ok"] is True and res_api["skipped"] is True

    offline_ollama = LLMClient(profile_name="qwen25_7b_local", offline_mode=True)
    res_off = offline_ollama.unload_model()
    assert res_off["ok"] is True and res_off["skipped"] is True

    # Live local Ollama sends keep_alive=0 to /api/generate
    posted_calls: list[tuple[str, dict]] = []

    class DummyResp:
        status_code = 200

        @staticmethod
        def json():
            return {"models": [{"name": "qwen2.5:7b-instruct-q4_K_M"}]}

    class DummyClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            return DummyResp()

        def post(self, url, json=None):
            posted_calls.append((url, json or {}))
            return DummyResp()

    with patch("src.agent.llm_client.httpx.Client", DummyClient):
        res = unload_ollama_if_running(base_url="http://127.0.0.1:11434")
        assert res["ok"] is True
        assert res["unloaded_models"] == ["qwen2.5:7b-instruct-q4_K_M"]
        assert posted_calls
        assert posted_calls[0][0].endswith("/api/generate")
        assert posted_calls[0][1]["keep_alive"] == 0


def test_roi_refine_max_radius_mm_clamps_leakage(tmp_path: Path) -> None:
    nifti_p = _make_connected_nifti(tmp_path / "case.nii.gz")
    seed = (16, 16, 8)

    res_unclamped = refine_roi_from_seed(
        pseudo_id="SUBJ_01",
        nifti_path=nifti_p,
        output_dir=tmp_path / "out_free",
        seed_xyz=seed,
        hu_range=(-100.0, 200.0),
    )
    res_clamped = refine_roi_from_seed(
        pseudo_id="SUBJ_01",
        nifti_path=nifti_p,
        output_dir=tmp_path / "out_clamp",
        seed_xyz=seed,
        hu_range=(-100.0, 200.0),
        max_radius_mm=3.0,
    )

    assert res_unclamped.ok is True
    assert res_clamped.ok is True
    assert res_clamped.data["radius_clamped"] is True
    assert res_clamped.data["volume_mm3"] < res_unclamped.data["volume_mm3"]

    clamped_mask = np.asarray(nib.load(res_clamped.data["mask_path"]).get_fdata()) > 0
    coords = np.argwhere(clamped_mask)
    dists = np.sqrt(np.sum((coords - np.array(seed)) ** 2, axis=1))
    assert float(dists.max()) <= 3.0 + 1e-4


def test_roi_undo_api_restores_previous_snapshot_and_marks_stale(tmp_path: Path) -> None:
    app = create_app(work_dir=tmp_path / "work")
    client = TestClient(app)
    store: CacheStore = app.state.store

    c_resp = client.post("/api/cohorts", json={"name": "v16-undo"})
    assert c_resp.status_code == 200
    cid = c_resp.json()["data"]["cohort"]["cohort_id"]

    batch = store.create_batch(
        cohort_id=cid,
        batch_dir=str(tmp_path),
        csv_path=None,
        group_col=None,
        status="QC_PASSED",
        created_by_role="PI",
    )
    bid = batch["batch_id"]
    nifti_p = _make_connected_nifti(tmp_path / "c1.nii.gz")
    store.upsert_case(
        cohort_id=cid,
        batch_id=bid,
        pseudo_id="SUBJ_U1",
        patient_hash="hash_u1",
        series_instance_uid="1.2.3.4",
        desensitized_dir=str(tmp_path),
        manufacturer="SIEMENS",
        slice_thickness_mm=1.0,
        convolution_kernel="B30f",
        slice_count=16,
        nifti_path=str(nifti_p),
    )

    # First refine creates ROI with no radius clamp
    r1 = client.post(
        f"/api/cohorts/{cid}/cases/SUBJ_U1/roi-refine",
        json={"batch_id": bid, "seed_xyz": [16, 16, 8], "hu_range": [-100, 200], "roi_id": "ROI_U1"},
    )
    assert r1.status_code == 200 and r1.json()["ok"] is True
    vol1 = r1.json()["data"]["volume_mm3"]
    hash1 = r1.json()["data"]["roi_mask_hash"]

    # Second refine clamps radius to 2.0mm and snapshots v1
    r2 = client.post(
        f"/api/cohorts/{cid}/cases/SUBJ_U1/roi-refine",
        json={
            "batch_id": bid,
            "seed_xyz": [16, 16, 8],
            "hu_range": [-100, 200],
            "max_radius_mm": 2.0,
            "roi_id": "ROI_U1",
        },
    )
    assert r2.status_code == 200 and r2.json()["ok"] is True
    assert r2.json()["data"]["volume_mm3"] < vol1
    assert r2.json()["data"]["undo_depth"] == 1

    # Clear report_stale to prove undo marks it stale again
    store.update_cohort(cid, report_stale=False)

    u1 = client.post(f"/api/cohorts/{cid}/rois/ROI_U1/undo")
    assert u1.status_code == 200 and u1.json()["ok"] is True
    assert u1.json()["data"]["roi"]["volume_mm3"] == vol1
    assert u1.json()["data"]["roi"]["roi_mask_hash"] == hash1
    assert store.get_cohort(cid)["report_stale"] is True

    # Second undo with empty history returns HTTP 400
    u2 = client.post(f"/api/cohorts/{cid}/rois/ROI_U1/undo")
    assert u2.status_code == 400
    assert u2.json()["error_code"] == ErrorCode.ERR_EMPTY_INPUT.value


def test_combat_harmonization_reduces_batch_effect_and_keeps_raw_parquet(tmp_path: Path) -> None:
    store = CacheStore(tmp_path / "work")
    cohort = store.create_cohort(
        name="combat-test",
        description="synthetic multi-scanner batch effect test",
        status="REPORT_READY",
        created_by_role="PI",
    )
    cid = cohort["cohort_id"]

    rng = np.random.default_rng(42)
    rows = []
    for i in range(40):
        mfg = "SIEMENS" if i < 20 else "GE"
        shift = 0.0 if mfg == "SIEMENS" else 15.0
        scale = 1.0 if mfg == "SIEMENS" else 2.5
        rows.append(
            {
                "cache_key": f"ck_{i}",
                "cohort_id": cid,
                "batch_id": "B1",
                "pseudo_id": f"P_{i:02d}",
                "patient_hash": f"ph_{i:02d}",
                "roi_id": f"R_{i:02d}",
                "manufacturer": mfg,
                "active": True,
                "feat_a": float(rng.normal(10.0 + shift, 1.5 * scale)),
                "feat_b": float(rng.normal(-50.0 - shift * 2.0, 3.0 * scale)),
                "feat_c": float(rng.normal(100.0 + shift * 0.8, 2.0 * scale)),
            }
        )
    raw_parquet = store.upsert_features(cid, pd.DataFrame(rows))
    raw_bytes_before = raw_parquet.read_bytes()

    res = run_combat_harmonization(
        store=store,
        cohort_id=cid,
        output_dir=tmp_path / "combat_out",
        batch_col="manufacturer",
        dpi=150,
    )
    assert res.ok is True
    assert res.data["significant_before"] == 3
    assert res.data["significant_after"] < res.data["significant_before"]
    assert Path(res.data["harmonized_parquet_path"]).exists()
    assert Path(res.data["pca_plot_path"]).stat().st_size > 1000
    assert Path(res.data["report_json_path"]).exists()
    # Original cached Parquet must remain untouched
    assert raw_parquet.read_bytes() == raw_bytes_before

    report = json.loads(Path(res.data["report_json_path"]).read_text(encoding="utf-8"))
    assert report["n_batches"] == 2
    assert report["n_samples"] == 40


def test_v16_ui_elements_present() -> None:
    html = (Path(__file__).resolve().parents[1] / "src" / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="workflowStepper"' in html
    assert 'id="staleAlertChip"' in html
    assert 'id="maxRadiusMm"' in html
    assert 'id="btnUndoROI"' in html
    assert 'id="btnComBat"' in html
    assert "updateWorkflowStepper" in html
    assert "undoActiveROI" in html
    assert "runComBatHarmonize" in html
