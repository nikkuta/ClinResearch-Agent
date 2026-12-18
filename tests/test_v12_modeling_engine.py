"""Unit tests for v1.2 Step 2: LASSO, 3-model ROC + Fast DeLong, Calibration, DCA, and lifelines KM/Cox."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.agent.guardrails import check_non_diagnostic_compliance
from src.core.contracts import ErrorCode
from src.tools.modeling_engine import delong_auc_ci, delong_roc_test, run_research_modeling


def _build_synthetic_cohort_parquet(path: Path, include_external: bool = True, leak_patient: bool = False) -> Path:
    rng = np.random.default_rng(2026)
    rows = []

    def _make_split(n: int, role: str, prefix: str) -> None:
        for i in range(n):
            y = 1 if i >= n // 2 else 0
            # Signal in clinical + radiomics features so Combined > single models
            clin_age = float(rng.normal(64.0 if y == 1 else 55.0, 6.0))
            clin_smoking = float(rng.normal(25.0 if y == 1 else 10.0, 8.0))
            f_vol = float(rng.normal(850.0 if y == 1 else 320.0, 140.0))
            f_hu = float(rng.normal(-120.0 if y == 1 else -450.0, 90.0))
            f_ent = float(rng.normal(3.6 if y == 1 else 2.2, 0.5))
            f_noise1 = float(rng.normal(0.0, 1.0))
            f_noise2 = float(rng.normal(0.0, 1.0))
            # Survival outcome correlated with y
            surv_time = float(rng.exponential(18.0 if y == 1 else 42.0) + 1.0)
            surv_event = int(rng.random() < (0.75 if y == 1 else 0.25))
            phash = f"p_{prefix}_{i}"
            if leak_patient and role == "EXTERNAL_TEST" and i == 0:
                phash = "p_tr_0"  # Deliberate cross-role patient leakage
            rows.append(
                {
                    "patient_hash": phash,
                    "pseudo_id": f"SUBJ_{prefix.upper()}_{i}",
                    "batch_role": role,
                    "observer_id": "primary",
                    "active": True,
                    "is_target_nodule": True,
                    "clinical_group": "Group_B" if y == 1 else "Group_A",
                    "age": round(clin_age, 2),
                    "smoking_pack_years": round(max(0.0, clin_smoking), 2),
                    "os_months": round(surv_time, 2),
                    "os_event": surv_event,
                    "feat_volume_mm3": round(f_vol, 3),
                    "feat_mean_hu": round(f_hu, 3),
                    "feat_entropy": round(f_ent, 3),
                    "feat_noise_1": round(f_noise1, 3),
                    "feat_noise_2": round(f_noise2, 3),
                }
            )

    _make_split(44, "INTERNAL_TRAIN", "tr")
    if include_external:
        _make_split(24, "EXTERNAL_TEST", "ext")

    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_fast_delong_auc_and_paired_test() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0] * 30 + [1] * 30)
    weak = rng.normal(0.0, 1.0, size=60) + 0.3 * y
    strong = rng.normal(0.0, 1.0, size=60) + 2.2 * y

    ci = delong_auc_ci(y, strong)
    assert ci["auc"] > 0.85
    assert ci["ci_low"] < ci["auc"] <= ci["ci_high"]

    dl = delong_roc_test(y, strong, weak)
    assert dl["delta_auc"] > 0.2
    assert dl["p_value"] < 0.05


def test_full_research_modeling_suite_internal_external_and_survival(tmp_path: Path) -> None:
    pq = _build_synthetic_cohort_parquet(tmp_path / "cohort.parquet", include_external=True)

    res = run_research_modeling(
        feature_parquet_path=pq,
        output_dir=tmp_path / "model_out",
        group_col="clinical_group",
        positive_label="Group_B",
        clinical_predictors=["age", "smoking_pack_years", "clinical_group"],  # clinical_group must be auto-stripped!
        stable_features=["feat_volume_mm3", "feat_mean_hu", "feat_entropy", "feat_noise_1"],
        time_col="os_months",
        event_col="os_event",
        dpi=300,
    )
    assert res.ok is True, res.message
    data = res.data
    assert data["has_external_validation"] is True
    assert data["n_train_patients"] == 44
    assert data["n_external_patients"] == 24
    # Outcome column auto-stripped from clinical_predictors
    assert "clinical_group" not in data["clinical_predictors_used"]
    assert data["lasso"]["n_selected_features"] >= 1
    assert set(data["internal_cv"]["models"].keys()) == {"Clinical", "Radiomics", "Combined"}
    assert set(data["external_test"]["models"].keys()) == {"Clinical", "Radiomics", "Combined"}
    assert len(data["internal_cv"]["delong_tests"]) == 3
    assert len(data["external_test"]["delong_tests"]) == 3
    assert data["internal_cv"]["models"]["Combined"]["auc"] > 0.80
    assert data["external_test"]["models"]["Combined"]["auc"] > 0.80

    # Survival checks
    surv = data["survival"]
    assert surv is not None
    assert surv["n_train_events"] >= 5
    assert 0.0 <= surv["logrank_p_train"] <= 1.0
    assert surv["multivariable_c_index"] > 0.5
    assert Path(surv["cox_csv_path"]).exists()
    assert Path(surv["km_plot_path"]).exists()

    # All publication figures exist
    assert len(data["figure_paths"]) >= 7
    for p in data["figure_paths"]:
        assert Path(p).exists()

    # Strict non-diagnostic compliance on summary message
    assert check_non_diagnostic_compliance(res.message).ok is True


def test_modeling_blocks_cross_role_leakage_and_few_survival_events(tmp_path: Path) -> None:
    # 1. Cross-role patient leakage -> ERR_PATIENT_LEAKAGE_DETECTED
    pq_leak = _build_synthetic_cohort_parquet(tmp_path / "leak.parquet", include_external=True, leak_patient=True)
    res_leak = run_research_modeling(
        feature_parquet_path=pq_leak,
        output_dir=tmp_path / "out_leak",
        group_col="clinical_group",
    )
    assert res_leak.ok is False
    assert res_leak.error_code == ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED

    # 2. Too few survival events (< 5) -> ERR_SURVIVAL_EVENTS_TOO_FEW
    pq_surv = _build_synthetic_cohort_parquet(tmp_path / "few_events.parquet", include_external=False)
    df = pd.read_parquet(pq_surv)
    df["os_event"] = 0
    df.loc[:1, "os_event"] = 1  # only 2 events
    df.to_parquet(pq_surv, index=False)

    res_surv = run_research_modeling(
        feature_parquet_path=pq_surv,
        output_dir=tmp_path / "out_surv",
        group_col="clinical_group",
        time_col="os_months",
        event_col="os_event",
    )
    assert res_surv.ok is False
    assert res_surv.error_code == ErrorCode.ERR_SURVIVAL_EVENTS_TOO_FEW
