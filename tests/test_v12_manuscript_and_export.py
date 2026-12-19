"""Unit tests for v1.2 Step 3: Flowchart PNG, Deterministic Manuscript Skeleton, and M6 ZIP Audit Bundle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from src.agent.guardrails import check_non_diagnostic_compliance
from src.core.audit import export_reproducible_bundle
from src.core.cache_store import CacheStore
from src.core.contracts import CohortStatus, UserRole
from src.tools.icc_stability import run_icc_stability
from src.tools.manuscript_generator import generate_manuscript_and_flowchart
from src.tools.modeling_engine import run_research_modeling
from src.tools.stats_engine import run_stats_and_plots
from tests.test_v12_modeling_engine import _build_synthetic_cohort_parquet


def test_manuscript_flowchart_and_zip_bundle_v12_integration(tmp_path: Path) -> None:
    store = CacheStore(tmp_path / "work")
    cohort = store.create_cohort(
        name="肺结节 v1.2 发文交付测试队列",
        description="internal + external validation",
        status=CohortStatus.REPORT_READY.value,
        created_by_role=UserRole.PI.value,
    )
    cid = cohort["cohort_id"]
    store.update_cohort(
        cid,
        model_version_lock="monai_lung_nodule@1.0.0",
        metadata_patch={"llm_model_name": "qwen2.5:7b-instruct"},
    )

    # Record a batch with 2 synthetic excluded QC records for Flowchart realism
    b1 = store.create_batch(
        cohort_id=cid,
        batch_dir=str(tmp_path / "b1"),
        csv_path=None,
        group_col="clinical_group",
        status="CACHED",
        created_by_role=UserRole.PI.value,
        batch_role="INTERNAL_TRAIN",
        center_code="CENTER_A",
    )
    store.update_batch(
        b1["batch_id"],
        qc_result={
            "ok": True,
            "data": {
                "excluded_cases": [
                    {"pseudo_id": None, "reason_code": "ERR_SECONDARY_SCREENSHOT_ONLY", "reason_detail": "Secondary capture"},
                    {"pseudo_id": None, "reason_code": "ERR_NO_VALID_CT", "reason_detail": "MR series"},
                ]
            },
        },
    )

    pq = _build_synthetic_cohort_parquet(tmp_path / "cohort.parquet", include_external=True)

    # 1. Run baseline stats & save
    st_res = run_stats_and_plots(feature_parquet_path=pq, output_dir=tmp_path / "stats_out", group_col="clinical_group")
    assert st_res.ok is True
    store.save_stats_run(
        cohort_id=cid,
        filters={},
        result=st_res.data,
        force_override={},
        audit_tags=[],
        created_by_role=UserRole.PI.value,
    )

    # 2. Run v1.2 modeling + survival & save
    mod_res = run_research_modeling(
        feature_parquet_path=pq,
        output_dir=tmp_path / "mod_out",
        group_col="clinical_group",
        positive_label="Group_B",
        clinical_predictors=["age", "smoking_pack_years"],
        time_col="os_months",
        event_col="os_event",
    )
    assert mod_res.ok is True
    store.save_modeling_run(
        cohort_id=cid,
        config={"clinical_predictors": ["age", "smoking_pack_years"], "time_col": "os_months", "event_col": "os_event"},
        result=mod_res.data,
        created_by_role=UserRole.PI.value,
    )

    # 3. Generate standalone manuscript skeleton & flowchart PNG
    ms_res = generate_manuscript_and_flowchart(store=store, cohort_id=cid, output_dir=tmp_path / "ms_out")
    assert ms_res.ok is True, ms_res.message
    md_path = Path(ms_res.data["manuscript_md_path"])
    fc_path = Path(ms_res.data["flowchart_png_path"])
    assert md_path.exists()
    assert fc_path.exists()

    md_text = md_path.read_text(encoding="utf-8")
    assert "## 1. Materials and Methods" in md_text
    assert "## 2. Results" in md_text
    assert "EXTERNAL_TEST" in md_text
    assert "Kaplan-Meier" in md_text
    assert check_non_diagnostic_compliance(md_text).ok is True

    # 4. Export M6 Reproducible ZIP Bundle -> must package manuscript, flowchart, modeling JSON/CSV/PNGs & SHA-256
    exp_res = export_reproducible_bundle(
        store=store,
        cohort_id=cid,
        output_dir=tmp_path / "export_out",
        operator_role=UserRole.PI,
    )
    assert exp_res.ok is True, exp_res.message
    zip_path = Path(exp_res.data["zip_path"])
    assert zip_path.exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "audit_manifest.json" in names
        assert "manuscript/manuscript_draft.md" in names
        assert "modeling/modeling_summary.json" in names
        assert "modeling/lasso_selected_features.json" in names
        assert "modeling/cox_results.csv" in names
        assert any("cohort_flowchart_" in n for n in names)
        assert any("roc_comparison_internal_cv_" in n for n in names)
        assert any("roc_comparison_external_test_" in n for n in names)
        assert any("calibration_curve_" in n for n in names)
        assert any("dca_curve_" in n for n in names)
        assert any("km_survival_curve_" in n for n in names)

        manifest = json.loads(zf.read("audit_manifest.json").decode("utf-8"))
        from src.core.contracts import APP_VERSION

        assert manifest["manifest_version"] == APP_VERSION
        assert manifest["v12_research_delivery"]["manuscript_generated"] is True
        assert manifest["v12_research_delivery"]["has_external_validation"] is True
        assert manifest["v12_research_delivery"]["has_survival_analysis"] is True
        assert "manuscript/manuscript_draft.md" in manifest["file_checksums"]
