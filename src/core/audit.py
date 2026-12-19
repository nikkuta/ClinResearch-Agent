"""Full-pipeline audit manifest validation, zero-PII scan, and reproducible ZIP bundle exporter."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.cache_store import CacheStore
from src.core.contracts import (
    APP_VERSION,
    FORCED_OVERRIDE_TAG,
    NON_DIAGNOSTIC_DISCLAIMER,
    CohortStatus,
    ErrorCode,
    ToolResult,
    UserRole,
)

_FORBIDDEN_PII_COLUMNS = {
    "patientname",
    "patientsname",
    "patientbirthdate",
    "patientage",
    "patientsex",
    "institutionname",
    "institutionaddress",
    "raw_patient_id",
    "patientid",
    "patientaddress",
    "patienttelephonenumbers",
    "accessionnumber",
    "studydate",
    "seriesdate",
    "acquisitiondate",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _scan_csv_for_pii(csv_path: Path) -> list[str]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    try:
        df = pd.read_csv(csv_path, nrows=1)
    except pd.errors.EmptyDataError:
        return []
    bad = [c for c in df.columns if c.strip().lower() in _FORBIDDEN_PII_COLUMNS]
    return bad


def export_reproducible_bundle(
    *,
    store: CacheStore,
    cohort_id: str,
    output_dir: str | Path,
    operator_role: UserRole | str = UserRole.PI,
    llm_model_name: str | None = None,
    prompt_version: str = "v1.0",
) -> ToolResult:
    """Validate audit completeness, scan for PII, and package reproducible research ZIP bundle."""
    if UserRole(operator_role) != UserRole.PI:
        store.record_event(
            event_name="permission_denied",
            operator_role=UserRole(operator_role).value,
            cohort_id=cohort_id,
            payload={"attempted_action": "export_reproducible_bundle", "required_role": UserRole.PI.value},
        )
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_PERMISSION_DENIED,
            message="正式可复现科研工程包仅允许主研究者（PI）签发导出。",
        )

    cohort = store.get_cohort(cohort_id)
    if not cohort:
        return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message="研究队列不存在。")

    if cohort.get("report_stale"):
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_REPORT_STALE,
            message="上游质控、ROI 或筛选条件已更新，当前统计报告已过期（STALE），禁止归档导出。请先在 M5 重算统计。",
        )

    latest_stats = store.get_latest_stats_run(cohort_id)
    if not latest_stats or latest_stats.get("stale"):
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_AUDIT_INCOMPLETE,
            message="审计溯源清单不完整：缺少有效的最新统计运行记录，禁止标记为可复现已归档。",
        )

    imaging_lock = cohort.get("model_version_lock")
    meta = cohort.get("metadata", {})
    resolved_llm = llm_model_name or meta.get("llm_model_name")
    missing_fields: list[str] = []
    if not imaging_lock:
        missing_fields.append("imaging_model_version")
    if not resolved_llm:
        missing_fields.append("llm_model_name")
    if missing_fields:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_AUDIT_INCOMPLETE,
            message=f"审计溯源清单不完整，缺少必填版本字段: {missing_fields}。",
            data={"missing_fields": missing_fields},
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir / f"{cohort_id}_bundle_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fixed Non-Diagnostic Disclaimer
    disclaimer_path = stage_dir / "DISCLAIMER_NON_DIAGNOSTIC.txt"
    disclaimer_path.write_text(
        f"ClinResearch Agent 非诊断科研合规声明\n{'=' * 40}\n{NON_DIAGNOSTIC_DISCLAIMER}\n",
        encoding="utf-8",
    )

    # 2. Desensitized included cases CSV (pseudo_id only, zero raw PII)
    cases = store.list_cases(cohort_id, active_only=True)
    cases_rows = [
        {
            "pseudo_id": c["pseudo_id"],
            "batch_id": c["batch_id"],
            "series_instance_uid": c["series_instance_uid"],
            "manufacturer": c["manufacturer"],
            "slice_thickness_mm": c["slice_thickness_mm"],
            "convolution_kernel": c["convolution_kernel"],
            "slice_count": c["slice_count"],
            "clinical_group": c["clinical_group"],
        }
        for c in cases
    ]
    cases_csv = stage_dir / "cohort_desensitized_cases.csv"
    pd.DataFrame(
        cases_rows,
        columns=[
            "pseudo_id",
            "batch_id",
            "series_instance_uid",
            "manufacturer",
            "slice_thickness_mm",
            "convolution_kernel",
            "slice_count",
            "clinical_group",
        ],
    ).to_csv(cases_csv, index=False, encoding="utf-8-sig")

    # 3. Excluded cases CSV from all batches
    excluded_rows: list[dict[str, Any]] = []
    for b in store.list_batches(cohort_id):
        qc_data = (b.get("qc_result") or {}).get("data", {})
        for ex in qc_data.get("excluded_cases", []):
            excluded_rows.append(
                {
                    "batch_id": b["batch_id"],
                    "pseudo_id": ex.get("pseudo_id"),
                    "reason_code": ex.get("reason_code"),
                    "reason_detail": ex.get("reason_detail"),
                }
            )
    excluded_csv = stage_dir / "qc_excluded_cases.csv"
    pd.DataFrame(excluded_rows, columns=["batch_id", "pseudo_id", "reason_code", "reason_detail"]).to_csv(
        excluded_csv, index=False, encoding="utf-8-sig"
    )

    # 4. Stats JSON, Table 1, and Figures
    stats_res = latest_stats["result"]
    table1_src = Path(stats_res.get("table1_path", ""))
    stats_json_src = Path(stats_res.get("stats_json_path", ""))
    figure_srcs = [Path(p) for p in stats_res.get("figure_paths", []) if Path(p).exists()]

    bundle_files: dict[str, Path] = {
        "DISCLAIMER_NON_DIAGNOSTIC.txt": disclaimer_path,
        "cohort_desensitized_cases.csv": cases_csv,
        "qc_excluded_cases.csv": excluded_csv,
    }

    if table1_src.is_file():
        pii_cols = _scan_csv_for_pii(table1_src)
        if pii_cols:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_PII_LEAK_BLOCKED,
                message=f"安全扫描在待导出 Table 1 中发现未脱敏列 {pii_cols}，已中止打包。",
            )
        bundle_files["table1_baseline.csv"] = table1_src

    if stats_json_src.is_file():
        bundle_files["stats_results.json"] = stats_json_src
    else:
        fallback_stats = stage_dir / "stats_results.json"
        fallback_stats.write_text(json.dumps(stats_res, ensure_ascii=False, indent=2), encoding="utf-8")
        bundle_files["stats_results.json"] = fallback_stats

    for fig_p in figure_srcs:
        bundle_files[f"figures/{fig_p.name}"] = fig_p

    # 5. v1.2 Deliverables: ICC, Research Modeling, Flowchart PNG & Deterministic Manuscript Skeleton
    latest_icc = store.get_latest_icc_run(cohort_id)
    icc_res = (latest_icc or {}).get("result", {})
    if icc_res:
        for key, arc in (
            ("icc_report_path", "modeling/icc_report.json"),
            ("icc_table_path", "modeling/icc_table.csv"),
        ):
            p = Path(icc_res.get(key, ""))
            if p.exists():
                bundle_files[arc] = p
        icc_fig = Path(icc_res.get("icc_plot_path", ""))
        if icc_fig.exists():
            bundle_files[f"figures/{icc_fig.name}"] = icc_fig

    latest_mod = store.get_latest_modeling_run(cohort_id)
    mod_res = (latest_mod or {}).get("result", {}) if latest_mod and not latest_mod.get("stale") else {}
    if mod_res:
        for key, arc in (
            ("modeling_summary_path", "modeling/modeling_summary.json"),
            ("lasso_json_path", "modeling/lasso_selected_features.json"),
        ):
            p = Path(mod_res.get(key, ""))
            if p.exists():
                bundle_files[arc] = p
        surv_block = mod_res.get("survival") or {}
        cox_csv = Path(surv_block.get("cox_csv_path", ""))
        if cox_csv.exists():
            bundle_files["modeling/cox_results.csv"] = cox_csv
        for mfig in mod_res.get("figure_paths", []):
            mp = Path(mfig)
            if mp.exists():
                bundle_files[f"figures/{mp.name}"] = mp

    # Always deterministically generate fresh Flowchart PNG + Manuscript Skeleton for the ZIP bundle
    from src.tools.manuscript_generator import generate_manuscript_and_flowchart

    ms_res = generate_manuscript_and_flowchart(
        store=store,
        cohort_id=cohort_id,
        output_dir=stage_dir / "manuscript_stage",
        dpi=int(stats_res.get("dpi", 300)),
    )
    if ms_res.ok:
        ms_md = Path(ms_res.data["manuscript_md_path"])
        fc_png = Path(ms_res.data["flowchart_png_path"])
        if ms_md.exists():
            bundle_files["manuscript/manuscript_draft.md"] = ms_md
        if fc_png.exists():
            bundle_files[f"figures/{fc_png.name}"] = fc_png

    # 6. v1.3 Deliverables: Single-case Seg-QC HTML reports & pure-CPU 3D .stl surface meshes for approved target ROIs
    from src.core.contracts import ROIStatus
    from src.tools.mesh_exporter import extract_case_surface_meshes
    from src.tools.seg_qc_report import generate_seg_qc_html_report

    case_by_pid = {c["pseudo_id"]: c for c in cases}
    approved_rois = [r for r in store.list_rois(cohort_id) if r.get("status") == ROIStatus.APPROVED.value]
    target_rois_by_pid: dict[str, dict[str, Any]] = {}
    for r in approved_rois:
        pid = r["pseudo_id"]
        prev = target_rois_by_pid.get(pid)
        if prev is None:
            target_rois_by_pid[pid] = r
        elif r.get("is_target_nodule") and not prev.get("is_target_nodule"):
            target_rois_by_pid[pid] = r
        elif bool(r.get("is_target_nodule")) == bool(prev.get("is_target_nodule")) and float(r.get("volume_mm3", 0)) > float(prev.get("volume_mm3", 0)):
            target_rois_by_pid[pid] = r

    seg_qc_count = 0
    stl_count = 0
    truncated_roi_ids: list[str] = []
    for pid, roi in sorted(target_rois_by_pid.items()):
        c_row = case_by_pid.get(pid)
        if not c_row or not c_row.get("nifti_path"):
            continue
        nifti_p = Path(c_row["nifti_path"])
        mask_p = Path(roi["mask_path"])
        if not nifti_p.exists() or not mask_p.exists():
            continue
        lung_p_str = c_row.get("lung_mask_path")
        lung_p = Path(lung_p_str) if lung_p_str and Path(lung_p_str).exists() else None

        qc_res = generate_seg_qc_html_report(
            nifti_path=nifti_p,
            mask_path=mask_p,
            output_dir=stage_dir / "qc_reports_stage",
            pseudo_id=pid,
            roi_id=roi["roi_id"],
            roi_mask_hash=roi.get("roi_mask_hash", ""),
            lobe_label=roi.get("lobe_label", "UNKNOWN"),
            lung_mask_path=lung_p,
        )
        if qc_res.ok:
            hp = Path(qc_res.data["html_path"])
            jp = Path(qc_res.data["json_path"])
            if hp.exists():
                bundle_files[f"qc_reports/{hp.name}"] = hp
                seg_qc_count += 1
            if jp.exists():
                bundle_files[f"qc_reports/{jp.name}"] = jp
            if qc_res.data.get("has_truncation"):
                truncated_roi_ids.append(roi["roi_id"])

        mesh_res = extract_case_surface_meshes(
            nifti_path=nifti_p,
            output_dir=stage_dir / "meshes_stage",
            pseudo_id=pid,
            roi_id=roi["roi_id"],
            roi_mask_path=mask_p,
            lung_mask_path=lung_p,
            include_lung=(lung_p is not None),
        )
        if mesh_res.ok:
            for sp_str in mesh_res.data.get("stl_paths", {}).values():
                sp = Path(sp_str)
                if sp.exists():
                    bundle_files[f"meshes/{sp.name}"] = sp
                    stl_count += 1

    # Zero-PII scan on generated CSVs
    for rel, path in bundle_files.items():
        if rel.endswith(".csv"):
            bad_cols = _scan_csv_for_pii(path)
            if bad_cols:
                return ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_PII_LEAK_BLOCKED,
                    message=f"安全扫描在 `{rel}` 中发现潜在未脱敏 PII 列 {bad_cols}，已中止打包。",
                )

    file_checksums = {rel: _sha256_file(path) for rel, path in sorted(bundle_files.items())}

    force_override = latest_stats.get("force_override") or {}
    audit_tags = list(latest_stats.get("audit_tags") or [])
    has_force_override = bool(force_override.get("enabled"))
    if has_force_override and FORCED_OVERRIDE_TAG not in audit_tags:
        audit_tags.append(FORCED_OVERRIDE_TAG)

    from src.core.security import get_privacy_mode

    manifest = {
        "manifest_version": APP_VERSION,
        "cohort_id": cohort_id,
        "cohort_name": cohort["name"],
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "exported_by_role": UserRole.PI.value,
        "privacy_mode": get_privacy_mode().value,
        "non_diagnostic_disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        "llm_model_name": resolved_llm,
        "prompt_version": prompt_version,
        "imaging_model_version": imaging_lock,
        "qc_summary": {
            "clean_count": len(cases),
            "excluded_count": len(excluded_rows),
            "batch_effect_override_by_pi": bool(meta.get("batch_effect_override_by_pi", False)),
            "batch_effect_override_reason": meta.get("batch_effect_override_reason", ""),
        },
        "stats_summary": {
            "stats_run_id": latest_stats["run_id"],
            "analysis_mode": stats_res.get("analysis_mode", "group_compare"),
            "target_nodule_policy": stats_res.get("target_nodule_policy", "user_selected"),
            "fdr_method": stats_res.get("fdr_method"),
            "cv_strategy": stats_res.get("cv_strategy"),
            "patient_cv_auc": stats_res.get("patient_cv_auc"),
            "has_force_override": has_force_override,
            "force_override": force_override,
            "audit_tags": audit_tags,
        },
        "v12_research_delivery": {
            "icc_run_id": latest_icc["run_id"] if latest_icc else None,
            "icc_stable_features_count": icc_res.get("n_stable_features") if icc_res else None,
            "modeling_run_id": latest_mod["run_id"] if latest_mod else None,
            "has_external_validation": bool(mod_res.get("has_external_validation", False)) if mod_res else False,
            "has_survival_analysis": bool(mod_res.get("survival")) if mod_res else False,
            "manuscript_generated": bool(ms_res.ok),
            "flowchart_generated": bool(ms_res.ok),
        },
        "v13_viewer_and_seg_qc": {
            "seg_qc_report_count": seg_qc_count,
            "stl_mesh_count": stl_count,
            "truncated_roi_ids": truncated_roi_ids,
        },
        "file_checksums": file_checksums,
        "reproducible_archived": True,
    }

    manifest_path = stage_dir / "audit_manifest.json"
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    zip_path = out_dir / f"{cohort_id}_repro_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest_path, arcname="audit_manifest.json")
        for rel, src_path in sorted(bundle_files.items()):
            zf.write(src_path, arcname=rel)

    store.update_cohort(cohort_id, status=CohortStatus.AUDIT_EXPORT.value)
    store.record_event(
        event_name="audit_export_succeeded",
        operator_role=UserRole.PI.value,
        cohort_id=cohort_id,
        payload={
            "zip_size_bytes": zip_path.stat().st_size,
            "has_force_override": has_force_override,
            "manifest_sha256": manifest_sha256,
        },
    )

    return ToolResult(
        ok=True,
        message=f"可复现科研工程包已签发导出：{zip_path.name}",
        data={
            "zip_path": str(zip_path),
            "manifest": manifest,
            "manifest_sha256": manifest_sha256,
        },
    )
