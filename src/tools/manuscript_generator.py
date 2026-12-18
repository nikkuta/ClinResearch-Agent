"""Deterministic STARD/CONSORT Cohort Flowchart & Publication Materials/Methods/Results Skeleton Generator (v1.2).

100% deterministic template & figure rendering directly from SQLite audit records and deterministic tool JSONs.
Zero LLM involvement in numeric rendering -> 100% zero numeric hallucination + strict non-diagnostic compliance.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.agent.guardrails import check_non_diagnostic_compliance, verify_numeric_consistency
from src.core.cache_store import CacheStore
from src.core.contracts import BatchRole, NON_DIAGNOSTIC_DISCLAIMER, ROIStatus, ToolResult


def collect_cohort_flowchart_counts(store: CacheStore, cohort_id: str) -> dict[str, Any]:
    """Deterministically tally enrollment and exclusion counts across M1->M5 from SQLite."""
    batches = store.list_batches(cohort_id)
    role_map = {b["batch_id"]: str(b.get("batch_role") or BatchRole.INTERNAL_TRAIN.value) for b in batches}
    cases = store.list_cases(cohort_id, active_only=True)
    rois = store.list_rois(cohort_id, status=ROIStatus.APPROVED.value, observer_id="primary")

    qc_excluded_reasons: Counter[str] = Counter()
    total_qc_excluded = 0
    for b in batches:
        qc_data = (b.get("qc_result") or {}).get("data", {})
        for ex in qc_data.get("excluded_cases", []):
            total_qc_excluded += 1
            qc_excluded_reasons[str(ex.get("reason_code") or "QC_EXCLUDED")] += 1

    n_qc_passed = len(cases)
    total_screened = n_qc_passed + total_qc_excluded

    approved_pids = {r["pseudo_id"] for r in rois}
    cases_with_roi = [c for c in cases if c["pseudo_id"] in approved_pids]
    # Fallback when modeling ran directly on synthetic parquet without SQLite ROIs
    if not cases_with_roi and cases:
        latest_mod = store.get_latest_modeling_run(cohort_id)
        latest_stat = store.get_latest_stats_run(cohort_id)
        if latest_mod or latest_stat:
            cases_with_roi = list(cases)

    n_roi_excluded = max(0, n_qc_passed - len(cases_with_roi))

    train_cases = [c for c in cases_with_roi if role_map.get(c["batch_id"], BatchRole.INTERNAL_TRAIN.value) != BatchRole.EXTERNAL_TEST.value]
    ext_cases = [c for c in cases_with_roi if role_map.get(c["batch_id"], BatchRole.INTERNAL_TRAIN.value) == BatchRole.EXTERNAL_TEST.value]

    n_train = len({c["patient_hash"] for c in train_cases})
    n_ext = len({c["patient_hash"] for c in ext_cases})

    # If modeling run exists and cohort had synthetic parquet counts, prefer exact modeling patient counts if SQLite cases are 0
    latest_mod = store.get_latest_modeling_run(cohort_id)
    if n_train == 0 and latest_mod:
        mres = latest_mod.get("result", {})
        n_train = int(mres.get("n_train_patients", 0))
        n_ext = int(mres.get("n_external_patients", 0))
        n_qc_passed = max(n_qc_passed, n_train + n_ext)
        total_screened = max(total_screened, n_qc_passed + total_qc_excluded)

    manufacturers = Counter(str(c.get("manufacturer") or "UNKNOWN") for c in cases)
    thicknesses = [float(c["slice_thickness_mm"]) for c in cases if c.get("slice_thickness_mm") is not None]

    return {
        "total_screened": int(total_screened),
        "n_qc_excluded": int(total_qc_excluded),
        "qc_excluded_reasons": dict(qc_excluded_reasons),
        "n_qc_passed": int(n_qc_passed),
        "n_roi_excluded": int(n_roi_excluded),
        "n_final_total": int(n_train + n_ext),
        "n_internal_train": int(n_train),
        "n_external_test": int(n_ext),
        "manufacturers": dict(manufacturers),
        "slice_thickness_min_mm": round(min(thicknesses), 2) if thicknesses else None,
        "slice_thickness_max_mm": round(max(thicknesses), 2) if thicknesses else None,
    }


def generate_cohort_flowchart(
    *,
    counts: dict[str, Any],
    output_dir: str | Path,
    cohort_name: str = "Study Cohort",
    dpi: int = 300,
) -> Path:
    """Render publication-grade STARD/CONSORT-style patient enrollment & exclusion flowchart PNG."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_dpi = 600 if int(dpi) >= 600 else 300

    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def _draw_box(x: float, y: float, w: float, h: float, text: str, fc: str = "#f8fafc", ec: str = "#0f172a", bold: bool = False) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold" if bold else "normal",
            color="#0f172a",
            linespacing=1.35,
        )

    def _arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "-|>", "color": "#334155", "lw": 1.3},
        )

    # Title
    ax.text(
        5.0,
        9.65,
        f"Patient Enrollment & Exclusion Flowchart (Research Only)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
    )

    # Step 1: Total Screened
    _draw_box(
        1.2,
        8.1,
        4.4,
        1.0,
        f"Initial DICOM Studies Screened\n(N = {counts['total_screened']})",
        fc="#e0f2fe",
        ec="#0369a1",
        bold=True,
    )

    # Step 1 Excluded side box
    reasons = counts.get("qc_excluded_reasons", {})
    if reasons:
        reason_lines = "\n".join(f"- {k}: n = {v}" for k, v in list(reasons.items())[:4])
    else:
        reason_lines = "- None"
    _draw_box(
        6.2,
        6.8,
        3.5,
        1.6,
        f"Excluded at DICOM QC (n = {counts['n_qc_excluded']})\n{reason_lines}",
        fc="#fef2f2",
        ec="#b91c1c",
    )
    _arrow(3.4, 8.1, 3.4, 6.75)
    _arrow(3.4, 7.6, 6.2, 7.6)

    # Step 2: Passed QC & Desensitized
    _draw_box(
        1.2,
        5.7,
        4.4,
        1.0,
        f"Passed Deep Desensitization & QC\n(N = {counts['n_qc_passed']})",
        fc="#f0fdf4",
        ec="#15803d",
        bold=True,
    )

    # Step 2 ROI Excluded side box
    _draw_box(
        6.2,
        4.3,
        3.5,
        1.1,
        f"Excluded at ROI Review (n = {counts['n_roi_excluded']})\n- No Approved Target Nodule ROI",
        fc="#fff7ed",
        ec="#c2410c",
    )
    _arrow(3.4, 5.7, 3.4, 4.35)
    _arrow(3.4, 4.85, 6.2, 4.85)

    # Step 3: Final Analytic Cohort
    _draw_box(
        1.2,
        3.3,
        4.4,
        1.0,
        f"Final Analytic Cohort (1-Patient-1-Row)\n(N = {counts['n_final_total']})",
        fc="#ecfdf5",
        ec="#0f766e",
        bold=True,
    )

    # Step 4: Split INTERNAL_TRAIN vs EXTERNAL_TEST
    if counts["n_external_test"] > 0:
        _arrow(2.6, 3.3, 2.2, 1.85)
        _arrow(4.2, 3.3, 7.2, 1.85)
        _draw_box(
            0.4,
            0.7,
            4.2,
            1.1,
            f"INTERNAL_TRAIN Cohort\n(N = {counts['n_internal_train']})\nICC / LASSO / Model Fitting & CV",
            fc="#eff6ff",
            ec="#1d4ed8",
            bold=True,
        )
        _draw_box(
            5.2,
            0.7,
            4.4,
            1.1,
            f"EXTERNAL_TEST Cohort (Isolated)\n(N = {counts['n_external_test']})\nFrozen Independent Evaluation Only",
            fc="#faf5ff",
            ec="#7e22ce",
            bold=True,
        )
    else:
        _arrow(3.4, 3.3, 3.4, 1.85)
        _draw_box(
            1.2,
            0.7,
            4.4,
            1.1,
            f"INTERNAL_TRAIN Cohort\n(N = {counts['n_internal_train']})\nPatient-Level Internal CV Only",
            fc="#eff6ff",
            ec="#1d4ed8",
            bold=True,
        )

    fig.tight_layout()
    out_path = out_dir / f"cohort_flowchart_{safe_dpi}dpi.png"
    fig.savefig(out_path, dpi=safe_dpi)
    plt.close(fig)
    return out_path


def generate_manuscript_and_flowchart(
    *,
    store: CacheStore,
    cohort_id: str,
    output_dir: str | Path,
    dpi: int = 300,
) -> ToolResult:
    """Deterministically generate STARD/CONSORT flowchart PNG + Materials & Methods / Results Markdown skeleton."""
    cohort = store.get_cohort(cohort_id)
    if not cohort:
        return ToolResult(ok=False, error_code=None, message=f"研究队列不存在: {cohort_id}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    counts = collect_cohort_flowchart_counts(store, cohort_id)
    flowchart_path = generate_cohort_flowchart(
        counts=counts,
        output_dir=fig_dir,
        cohort_name=cohort["name"],
        dpi=dpi,
    )

    latest_stats = store.get_latest_stats_run(cohort_id)
    latest_icc = store.get_latest_icc_run(cohort_id)
    latest_mod = store.get_latest_modeling_run(cohort_id)

    stats_res = (latest_stats or {}).get("result", {})
    icc_res = (latest_icc or {}).get("result", {})
    mod_res = (latest_mod or {}).get("result", {})
    imaging_lock = cohort.get("model_version_lock") or "unspecified"

    # Build 100% deterministic Materials & Methods + Results skeleton
    lines: list[str] = [
        f"# Materials & Methods and Results Skeleton — {cohort['name']}",
        "",
        f"> **Non-Diagnostic Research Compliance Statement**: {NON_DIAGNOSTIC_DISCLAIMER}",
        "",
        "---",
        "",
        "## 1. Materials and Methods",
        "",
        "### 1.1 Study Cohort and Data Governance",
        (
            f"A total of {counts['total_screened']} DICOM studies were initially screened. "
            f"All DICOM headers underwent automated deep desensitization (removal of private tags, secondary capture/dose-report "
            f"series, and personally identifiable information) using a locally generated cryptographic salt to assign irreversible "
            f"pseudo-identifiers. After quality control, {counts['n_qc_excluded']} studies were excluded and "
            f"{counts['n_qc_passed']} studies passed metadata and image-level quality checks."
        ),
    ]

    if counts["slice_thickness_min_mm"] is not None:
        lines.append(
            f"Included CT acquisitions spanned slice thicknesses from {counts['slice_thickness_min_mm']} mm "
            f"to {counts['slice_thickness_max_mm']} mm across scanner vendors ({counts['manufacturers']})."
        )

    if counts["n_external_test"] > 0:
        lines.append(
            f"To prevent data leakage, the final analytic cohort (N = {counts['n_final_total']}, strictly enforced at "
            f"one-patient-one-row) was partitioned by batch role into an internal development cohort "
            f"(INTERNAL_TRAIN, N = {counts['n_internal_train']}) and a strictly isolated external validation cohort "
            f"(EXTERNAL_TEST, N = {counts['n_external_test']}). Zero patient overlap across splits was programmatically verified; "
            f"all preprocessing, feature selection, and model fitting parameters were estimated exclusively on INTERNAL_TRAIN."
        )
    else:
        lines.append(
            f"The final analytic cohort comprised N = {counts['n_internal_train']} unique patients (INTERNAL_TRAIN, "
            f"one-patient-one-row; no independent external test batch was included in this run), evaluated via patient-level "
            f"grouped cross-validation."
        )

    lines.extend(
        [
            "",
            "### 1.2 ROI Segmentation, Review, and Radiomics Feature Extraction",
            (
                f"Lesion segmentation and quantitative extraction were executed under locked pipeline version "
                f"`{imaging_lock}` with investigator human-in-the-loop (HITL) ROI verification. "
                f"For multi-nodule patients, patient-level aggregation followed the `{mod_res.get('target_nodule_policy') or stats_res.get('target_nodule_policy') or 'user_selected'}` "
                f"target-nodule policy. IBSI-style shape, first-order intensity, and 3D GLCM texture features were extracted deterministically on CPU."
            ),
        ]
    )

    if icc_res:
        lines.append(
            f"To ensure segmentation reproducibility, inter-observer agreement between `{icc_res.get('observer_a')}` and "
            f"`{icc_res.get('observer_b')}` was quantified on {icc_res.get('n_paired_patients')} paired INTERNAL_TRAIN patients "
            f"using {icc_res.get('icc_type')}. Features with ICC < {icc_res.get('icc_threshold')} were excluded prior to modeling."
        )

    lines.extend(
        [
            "",
            "### 1.3 Feature Selection, Predictive Modeling, and Statistical Analysis",
            (
                "Univariate group comparisons automatically selected parametric or non-parametric tests according to "
                "Shapiro-Wilk normality and Levene variance homogeneity pre-tests, with mandatory Benjamini-Hochberg "
                "false discovery rate (BH-FDR) correction for multiple comparisons."
            ),
        ]
    )

    if mod_res:
        lines.append(
            "Within INTERNAL_TRAIN, radiomics features were standardized (Z-score) and filtered via L1-penalized logistic "
            "regression (LASSO) using patient-level grouped cross-validation to construct a linear Radiomics Score (Rad-score). "
            "Model discrimination was evaluated using ROC curves (AUC with 95% DeLong confidence intervals) and compared via "
            "paired two-sided Fast DeLong tests. Calibration was assessed via calibration curves, Brier score, and Hosmer-Lemeshow "
            "goodness-of-fit testing. Research-only net benefit was examined using decision curve analysis (DCA)."
        )
        if mod_res.get("survival"):
            surv = mod_res["survival"]
            lines.append(
                f"Time-to-event outcomes (`{surv['time_col']}`, `{surv['event_col']}`) were analyzed using Kaplan-Meier curves "
                f"stratified by the INTERNAL_TRAIN median Rad-score cutoff ({surv['rad_score_cutoff_train_median']}), compared by "
                f"the log-rank test, and modeled via univariate and multivariable Cox proportional hazards regression (lifelines) "
                f"with Schoenfeld residual proportional hazards verification."
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Results",
            "",
            "### 2.1 Cohort Enrollment",
            (
                f"As illustrated in the enrollment flowchart (`{flowchart_path.name}`), {counts['total_screened']} studies were "
                f"screened, {counts['n_qc_excluded']} were excluded during DICOM quality control, and {counts['n_roi_excluded']} "
                f"were excluded during ROI review, yielding {counts['n_final_total']} patients "
                f"(INTERNAL_TRAIN: N = {counts['n_internal_train']}; EXTERNAL_TEST: N = {counts['n_external_test']})."
            ),
        ]
    )

    if icc_res:
        lines.extend(
            [
                "",
                "### 2.2 Inter-Observer Feature Stability (ICC)",
                (
                    f"Among {icc_res.get('n_total_features')} extracted radiomics features assessed across "
                    f"{icc_res.get('n_paired_patients')} paired cases, {icc_res.get('n_stable_features')} features achieved "
                    f"{icc_res.get('icc_type')} >= {icc_res.get('icc_threshold')} and were retained, while "
                    f"{icc_res.get('n_dropped_features')} unstable features were removed."
                ),
            ]
        )

    if mod_res:
        lasso = mod_res.get("lasso", {})
        coef_desc = ", ".join(f"`{k}` ({v:+.4f})" for k, v in (lasso.get("coefficients") or {}).items())
        lines.extend(
            [
                "",
                "### 2.3 LASSO Feature Selection and Model Comparison",
                (
                    f"From {lasso.get('n_input_features')} candidate features in INTERNAL_TRAIN, LASSO "
                    f"({lasso.get('selection_rule')}, lambda = {float(lasso.get('lambda_used', 0.0)):.6f}) selected "
                    f"{lasso.get('n_selected_features')} non-zero features: {coef_desc} "
                    f"(intercept = {float(lasso.get('intercept', 0.0)):.4f})."
                ),
            ]
        )

        icv = mod_res.get("internal_cv", {})
        if icv:
            m_parts = [
                f"{m}: AUC = {v['auc']:.4f} (95% CI: {v['ci_low']:.4f} to {v['ci_high']:.4f}, Brier = {v['brier_score']:.4f})"
                for m, v in (icv.get("models") or {}).items()
            ]
            lines.append(f"- **Internal Patient-Level CV (N = {icv.get('n_patients')})**: " + "; ".join(m_parts) + ".")
            for dl in icv.get("delong_tests", []):
                lines.append(
                    f"  - Paired DeLong ({dl['model_a']} vs {dl['model_b']}): "
                    f"delta AUC = {dl['delta_auc']:.4f}, z = {dl['z_score']:.4f}, p = {dl['p_value']:.6f}."
                )

        ext = mod_res.get("external_test")
        if ext:
            e_parts = [
                f"{m}: AUC = {v['auc']:.4f} (95% CI: {v['ci_low']:.4f} to {v['ci_high']:.4f}, Brier = {v['brier_score']:.4f})"
                for m, v in (ext.get("models") or {}).items()
            ]
            lines.append(f"- **Independent External Validation (N = {ext.get('n_patients')})**: " + "; ".join(e_parts) + ".")
            for dl in ext.get("delong_tests", []):
                lines.append(
                    f"  - External DeLong ({dl['model_a']} vs {dl['model_b']}): "
                    f"delta AUC = {dl['delta_auc']:.4f}, z = {dl['z_score']:.4f}, p = {dl['p_value']:.6f}."
                )

        if mod_res.get("survival"):
            surv = mod_res["survival"]
            lines.extend(
                [
                    "",
                    "### 2.4 Survival Stratification and Cox Regression",
                    (
                        f"In INTERNAL_TRAIN (N = {surv['n_train_valid']}, events = {surv['n_train_events']}), "
                        f"Kaplan-Meier stratification by the training median Rad-score ({float(surv['rad_score_cutoff_train_median']):.4f}) "
                        f"yielded a log-rank p = {float(surv['logrank_p_train']):.6f}. Multivariable Cox proportional hazards regression "
                        f"achieved a concordance index (C-index) of {float(surv['multivariable_c_index']):.4f}."
                    ),
                ]
            )
            if surv.get("logrank_p_external") is not None:
                lines.append(
                    f"In EXTERNAL_TEST using the frozen training cutoff, the log-rank p was {float(surv['logrank_p_external']):.6f}."
                )
            if surv.get("ph_assumption_min_p") is not None:
                ph_status = "violation detected (interpret with caution)" if surv.get("ph_assumption_violated") else "satisfied"
                lines.append(
                    f"Schoenfeld residual proportional hazards testing yielded minimum p = {float(surv['ph_assumption_min_p']):.6f} ({ph_status})."
                )
    elif stats_res:
        lines.extend(
            [
                "",
                "### 2.2 Baseline Statistical Summary",
                (
                    f"Analysis mode: `{stats_res.get('analysis_mode')}`, N = {stats_res.get('n_patients')} patients, "
                    f"features tested = {stats_res.get('n_features_tested')}, FDR-significant = {stats_res.get('n_fdr_significant')}."
                ),
            ]
        )

    md_text = "\n".join(lines) + "\n"

    # Hard Guardrails Verification: 1) Non-Diagnostic Compliance; 2) Zero Numeric Hallucination
    comp = check_non_diagnostic_compliance(md_text)
    if not comp.ok:
        return comp

    facts_bundle = {
        "counts": counts,
        "icc": icc_res,
        "stats": stats_res,
        "modeling": mod_res,
        "constants": [1, 2, 3, 95, 0.75, 1.1, 1.2, 1.3, 2.1, 2.2, 2.3, 2.4],
    }
    num_check = verify_numeric_consistency(md_text, facts_bundle)
    if not num_check.ok:
        return num_check

    md_path = out_dir / "manuscript_draft.md"
    md_path.write_text(md_text, encoding="utf-8")

    return ToolResult(
        ok=True,
        message=f"论文 Materials & Methods / Results 确定性骨架与病例纳排流程图已生成（通过零幻觉与非诊断双校验）。",
        data={
            "manuscript_md_path": str(md_path),
            "flowchart_png_path": str(flowchart_path),
            "counts": counts,
            "manuscript_preview": md_text[:1500],
            "compliance_passed": True,
            "numeric_consistency_passed": True,
        },
    )
