"""FastAPI backend exposing M1-M6 endpoints, async job queue, synchronized viewer APIs, RBAC, and 3-pane Web UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from src.agent.chat_explain import answer_methodology_question
from src.agent.guardrails import build_safe_stats_summary, check_non_diagnostic_compliance, verify_numeric_consistency
from src.agent.llm_client import LLMClient
from src.agent.manuscript_polish import polish_manuscript_draft
from src.agent.planner import generate_analysis_plan, parse_incremental_recompute_query
from src.agent.qc_explainer import explain_qc_result
from src.agent.seg_qc_advisor import advise_seg_qc
from src.core.audit import export_reproducible_bundle
from src.core.cache_store import CacheStore
from src.core.contracts import (
    APP_VERSION,
    NON_DIAGNOSTIC_DISCLAIMER,
    BatchStatus,
    CaseImagingStatus,
    CohortStatus,
    ErrorCode,
    ForceOverrideRequest,
    QCRules,
    ROIStatus,
    ToolResult,
    UserRole,
)
from src.core.gpu_mutex import GPUMutex
from src.core.job_manager import JobManager
from src.core.security import PrivacyMode, get_privacy_mode
from src.core.skill_registry import SkillRegistry
from src.core.state_machine import CohortStateMachine
from src.skills.ppt_export import export_research_ppt
from src.skills.translation import translate_with_numeric_guard
from src.tools.imaging_runner import (
    assess_image_quality,
    dicom_series_to_nifti,
    load_model_registry,
    run_imaging_pipeline_for_case,
)
from src.tools.mesh_exporter import extract_case_surface_meshes
from src.tools.mpr_viewer import (
    get_volume_meta,
    render_mpr_slice_png,
    resolve_lung_mask_path,
)
from src.tools.radiomics_runner import run_radiomics_extraction
from src.tools.roi_refiner import refine_roi_from_seed
from src.tools.stats_engine import run_stats_and_plots

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "src" / "web"


# --- Request Schemas ---
class CreateCohortReq(BaseModel):
    name: str
    description: str = ""


class SkillToggleReq(BaseModel):
    enabled: bool


class ManuscriptPolishReq(BaseModel):
    original_markdown: str
    deterministic_facts: dict[str, Any] = Field(default_factory=dict)
    style: str = "zh_academic"
    enable_thinking: bool | None = False


class SegQCAdvisorReq(BaseModel):
    seg_qc: dict[str, Any]
    question: str = "请结合本例分割质控结果说明哪些特征可保留、哪些需慎用及处置建议。"
    enable_thinking: bool | None = False


class TranslateReq(BaseModel):
    text: str
    direction: str = "zh_to_en"


class PPTExportReq(BaseModel):
    cohort_id: str = "COH_DEMO"
    title: str = "肺结节影像组学定量科研汇报"
    cohort_summary: dict[str, Any] = Field(default_factory=dict)
    stats_result: dict[str, Any] = Field(default_factory=dict)
    figure_paths: list[str] = Field(default_factory=list)
    seg_qc_summary: dict[str, Any] = Field(default_factory=dict)


class CohortCSVReq(BaseModel):
    csv_path: str
    patient_id_col: str = "PatientID"
    group_col: str | None = None


class IngestBatchReq(BaseModel):
    batch_dir: str
    csv_path: str | None = None
    patient_id_col: str = "PatientID"
    group_col: str | None = None
    batch_role: str = "INTERNAL_TRAIN"
    center_code: str = ""
    qc_rules: QCRules | None = None


class QCConfirmReq(BaseModel):
    action_type: str = "recheck"
    reason: str = ""
    qc_rules: QCRules | None = None


class UnlockModelReq(BaseModel):
    confirmed: bool = False


class MergeCohortReq(BaseModel):
    allow_batch_effect_override: bool = False
    override_reason: str = ""


class PlanReq(BaseModel):
    research_intent: str


class ImagingExecReq(BaseModel):
    selected_model_ids: list[str] = Field(default_factory=lambda: ["totalsegmentator_lung", "monai_lung_nodule"])
    external_mask_dir: str | None = None
    resume_only: bool = False
    cleanup_intermediate_dicoms: bool = False


class ROIReviewReq(BaseModel):
    action: str  # approve | reject_fp | draft_review | set_target
    lobe_override: str | None = None
    is_target_nodule: bool | None = None


class ROIRefineReq(BaseModel):
    batch_id: str
    seed_xyz: tuple[int, int, int]
    hu_range: tuple[float, float] = (-750.0, 250.0)
    morph_delta_mm: float = 0.0
    max_radius_mm: float | None = None
    lobe_override: str | None = None
    roi_id: str | None = None
    observer_id: str = "primary"


class HarmonizeReq(BaseModel):
    batch_col: str = "manufacturer"
    dpi: int = 300


class StatsReq(BaseModel):
    group_col: str | None = "clinical_group"
    analysis_mode: str = "group_compare"  # descriptive | group_compare
    target_nodule_policy: str = "user_selected"  # user_selected | largest_volume
    filters: dict[str, Any] = Field(default_factory=dict)
    force_override: ForceOverrideRequest | None = None
    min_group_size: int = 5
    dpi: int = 300


class IncrementalRecomputeReq(BaseModel):
    query: str
    group_col: str | None = "clinical_group"
    analysis_mode: str = "group_compare"
    target_nodule_policy: str = "user_selected"
    min_group_size: int = 5
    dpi: int = 300


class ChatExplainReq(BaseModel):
    question: str
    viewer_context: dict[str, Any] | None = None


class ICCImportMasksReq(BaseModel):
    mask_dir: str
    observer_id: str = "reader_2"


class ICCReq(BaseModel):
    observer_a: str = "primary"
    observer_b: str = "reader_2"
    icc_type: str = "ICC(2,1)"
    icc_threshold: float = 0.75
    min_icc_cases: int = 5
    dpi: int = 300


class ModelingReq(BaseModel):
    group_col: str = "clinical_group"
    positive_label: str | None = None
    clinical_predictors: list[str] = Field(default_factory=list)
    use_icc_filter: bool = True
    target_nodule_policy: str = "user_selected"
    filters: dict[str, Any] = Field(default_factory=dict)
    time_col: str | None = None
    event_col: str | None = None
    min_group_size: int = 5
    min_survival_events: int = 5
    dpi: int = 300


class ManuscriptReq(BaseModel):
    dpi: int = 300


def _parse_role(x_user_role: str | None) -> UserRole:
    try:
        return UserRole((x_user_role or "PI").strip().upper())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid X-User-Role header; expected PI or ASSISTANT.")


def create_app(
    work_dir: str | Path | None = None,
    *,
    offline_llm: bool | None = None,
    privacy_mode: PrivacyMode | str | None = None,
) -> FastAPI:
    base_work = Path(work_dir or os.environ.get("CLINRESEARCH_WORK_DIR", REPO_ROOT / ".work"))
    store = CacheStore(base_work)
    sm = CohortStateMachine(store)
    gpu_mutex = GPUMutex(lock_file=base_work / "gpu.lock")
    job_manager = JobManager()
    eff_privacy = get_privacy_mode(privacy_mode)
    use_offline = offline_llm if offline_llm is not None else (os.environ.get("CLINRESEARCH_OFFLINE_LLM", "0") == "1")
    llm_client = LLMClient(gpu_mutex=gpu_mutex, offline_mode=use_offline, privacy_mode=eff_privacy)
    skill_registry = SkillRegistry(privacy_mode=eff_privacy)

    app = FastAPI(title="ClinResearch Agent", version=APP_VERSION)
    static_dir = WEB_DIR / "static"
    if static_dir.exists():
        from fastapi.staticfiles import StaticFiles

        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    app.state.store = store
    app.state.sm = sm
    app.state.gpu_mutex = gpu_mutex
    app.state.job_manager = job_manager
    app.state.work_dir = base_work

    def _require_pi_http(role: UserRole, action: str, *, cohort_id: str | None = None, batch_id: str | None = None) -> None:
        if role != UserRole.PI:
            store.record_event(
                event_name="permission_denied",
                operator_role=role.value,
                cohort_id=cohort_id,
                batch_id=batch_id,
                payload={"attempted_action": action, "required_role": UserRole.PI.value},
            )
            raise HTTPException(
                status_code=403,
                detail=ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_PERMISSION_DENIED,
                    message=f"当前角色（{role.value}）无权执行「{action}」，请切换为主研究者（PI）。",
                ).model_dump(),
            )

    def _is_path_under(root: Path, candidate: Path) -> bool:
        try:
            return candidate.resolve().is_relative_to(root.resolve())
        except OSError:
            return False

    def _get_scoped_roi(cohort_id: str, pseudo_id: str, roi_id: str) -> dict[str, Any]:
        roi = store.get_roi(roi_id)
        if not roi or roi.get("cohort_id") != cohort_id or roi.get("pseudo_id") != pseudo_id:
            raise HTTPException(status_code=404, detail="ROI not found for specified cohort/case")
        return roi

    def _require_skill_enabled(skill_id: str) -> dict[str, Any] | None:
        skill = skill_registry.get_skill(skill_id, privacy_mode=eff_privacy)
        if skill is None:
            return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message=f"未找到科研技能: {skill_id}").model_dump()
        if skill.get("blocked_by_privacy"):
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_PRIVACY_MODE_BLOCKED,
                message=f"当前为 LOCAL_ONLY 纯离线模式，已阻断调用技能「{skill['name']}」。",
            ).model_dump()
        if not skill.get("enabled"):
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_PERMISSION_DENIED,
                message=f"技能「{skill['name']}」当前已停用，请先在科研技能中心启用后再调用。",
            ).model_dump()
        return None

    def _run_batch_imaging_core(
        cohort_id: str,
        batch_id: str,
        req: ImagingExecReq,
        role: UserRole,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        store.update_batch(batch_id, status=BatchStatus.IMAGING_RUNNING.value, resumed_from_checkpoint=req.resume_only)
        store.update_cohort(cohort_id, status=CohortStatus.IMAGING_EXEC.value)
        cases = store.list_cases(cohort_id, batch_id=batch_id, active_only=True)
        store.record_event(
            event_name="imaging_started",
            operator_role=role.value,
            cohort_id=cohort_id,
            batch_id=batch_id,
            payload={"selected_models": req.selected_model_ids, "case_count": len(cases), "resumed": req.resume_only},
        )

        completed = 0
        failed_cases: list[dict[str, Any]] = []
        cancelled = False

        for c in cases:
            if job_id and job_manager.is_cancelled(job_id):
                cancelled = True
                break

            pid = c["pseudo_id"]
            if req.resume_only and c["imaging_status"] in (
                CaseImagingStatus.IMAGING_DONE.value,
                CaseImagingStatus.FEATURE_CACHED.value,
            ):
                completed += 1
                if job_id:
                    job_manager.update(job_id, completed=completed, current_pseudo_id=pid, step_msg=f"{pid} 已命中断点缓存跳过")
                continue

            if job_id:
                job_manager.update(job_id, current_pseudo_id=pid, step_msg=f"正在执行 {pid} DICOM→NIfTI 与显存隔离推理")

            store.update_case_status(cohort_id, batch_id, pid, imaging_status=CaseImagingStatus.IMAGING_RUNNING.value)
            case_work = base_work / "batches" / cohort_id / batch_id / "imaging" / pid
            nifti_path = Path(c["nifti_path"]) if c.get("nifti_path") else case_work / f"{pid}.nii.gz"
            if not nifti_path.exists():
                dicom_series_to_nifti(
                    c["desensitized_dir"],
                    nifti_path,
                    cleanup_intermediate_dicoms=req.cleanup_intermediate_dicoms,
                )
            store.update_case_status(cohort_id, batch_id, pid, nifti_path=str(nifti_path))

            ext_mask: Path | None = None
            if req.external_mask_dir:
                cand_ext = Path(req.external_mask_dir) / f"{pid}.nii.gz"
                if cand_ext.exists():
                    ext_mask = cand_ext

            res = run_imaging_pipeline_for_case(
                pseudo_id=pid,
                nifti_path=nifti_path,
                output_dir=case_work / "rois",
                model_ids=req.selected_model_ids,
                gpu_mutex=gpu_mutex,
                external_mask_path=ext_mask,
            )

            if res.ok:
                cands = res.data.get("roi_candidates", [])
                for idx, cand in enumerate(cands):
                    store.upsert_roi(
                        roi_id=cand["roi_id"],
                        cohort_id=cohort_id,
                        batch_id=batch_id,
                        pseudo_id=pid,
                        status=ROIStatus.PENDING.value,
                        source=cand["source"],
                        mask_path=cand["mask_path"],
                        roi_mask_hash=cand["roi_mask_hash"],
                        bbox=cand["bbox"],
                        volume_mm3=cand["volume_mm3"],
                        max_diameter_mm=cand["max_diameter_mm"],
                        mean_hu=cand["mean_hu"],
                        lobe_label=cand["lobe_label"],
                        is_target_nodule=(idx == 0),
                        qa_flags=cand.get("qa_flags", []),
                        preview_png=cand.get("preview_png"),
                    )
                store.update_case_status(
                    cohort_id,
                    batch_id,
                    pid,
                    imaging_status=CaseImagingStatus.IMAGING_DONE.value,
                    lung_mask_path=res.data.get("lung_mask_path"),
                    error_code=None,
                    error_message=None,
                )
                completed += 1
            else:
                store.update_case_status(
                    cohort_id,
                    batch_id,
                    pid,
                    imaging_status=CaseImagingStatus.FAILED.value,
                    error_code=res.error_code.value if res.error_code else None,
                    error_message=res.message,
                )
                failed_cases.append({"pseudo_id": pid, "error_code": res.error_code, "message": res.message})

            if job_id:
                job_manager.update(job_id, completed=completed, failed=len(failed_cases), current_pseudo_id=pid)

        if cancelled:
            store.update_batch(batch_id, status=BatchStatus.INTERRUPTED.value)
            return ToolResult(
                ok=True,
                message=f"任务已安全取消：已完成 {completed} 例缓存已保留，可随时断点续传。",
                data={"completed_cases": completed, "failed_cases": failed_cases, "cancelled": True},
            ).model_dump()

        store.update_batch(batch_id, status=BatchStatus.ROI_REVIEW.value)
        store.update_cohort(cohort_id, status=CohortStatus.ROI_REVIEW.value)
        return ToolResult(
            ok=True,
            message=f"批次影像推理完成：成功 {completed} 例，失败/空Mask {len(failed_cases)} 例，已进入 M4 站内 ROI 审核。",
            data={"completed_cases": completed, "failed_cases": failed_cases, "rois": store.list_rois(cohort_id, batch_id=batch_id)},
        ).model_dump()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = WEB_DIR / "index.html"
        if html_path.exists():
            return HTMLResponse(html_path.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>ClinResearch Agent</h1>")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": APP_VERSION,
            "privacy_mode": eff_privacy.value,
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
            "gpu_active_jobs": gpu_mutex.active_count(),
            "llm_profile": llm_client.profile_name,
            "llm_live_available": llm_client.is_live_available(),
        }

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        return {"ok": True, "models": list(load_model_registry().values())}

    # --- M1: Cohorts & Batches ---
    @app.post("/api/cohorts")
    def create_cohort(req: CreateCohortReq, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        return sm.create_cohort(name=req.name, description=req.description, role=role).model_dump()

    @app.post("/api/cohorts/{cohort_id}/clinical-csv")
    def attach_cohort_csv(
        cohort_id: str, req: CohortCSVReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        _require_pi_http(role, "绑定队列级统一临床基线表", cohort_id=cohort_id)
        if not store.get_cohort(cohort_id):
            raise HTTPException(status_code=404, detail="Cohort not found")
        updated = store.set_cohort_clinical_csv(
            cohort_id, csv_path=req.csv_path, patient_id_col=req.patient_id_col, group_col=req.group_col
        )
        return ToolResult(ok=True, message="已绑定 Cohort 级统一临床基线表（多批次自动对齐）。", data={"cohort": updated}).model_dump()

    @app.get("/api/cohorts")
    def list_cohorts() -> dict[str, Any]:
        return {"ok": True, "cohorts": store.list_cohorts()}

    @app.get("/api/cohorts/{cohort_id}")
    def get_cohort_detail(cohort_id: str) -> dict[str, Any]:
        cohort = store.get_cohort(cohort_id)
        if not cohort:
            raise HTTPException(status_code=404, detail="Cohort not found")
        return {
            "ok": True,
            "cohort": cohort,
            "batches": store.list_batches(cohort_id),
            "cases": store.list_cases(cohort_id, active_only=False),
            "rois": store.list_rois(cohort_id),
            "latest_stats": store.get_latest_stats_run(cohort_id),
            "jobs": job_manager.list_jobs(cohort_id),
        }

    @app.post("/api/cohorts/{cohort_id}/batches/ingest")
    def ingest_batch(cohort_id: str, req: IngestBatchReq, x_user_role: str | None = Header(default="ASSISTANT")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        res = sm.ingest_and_qc_batch(
            cohort_id=cohort_id,
            batch_dir=req.batch_dir,
            output_base_dir=base_work / "batches",
            csv_path=req.csv_path,
            patient_id_col=req.patient_id_col,
            group_col=req.group_col,
            qc_rules=req.qc_rules,
            role=role,
            batch_role=req.batch_role,
            center_code=req.center_code,
        )
        out = res.model_dump()
        if not res.ok:
            exp = explain_qc_result(qc_result=out, llm_client=llm_client)
            out["qc_explanation"] = exp.data
        return out

    @app.post("/api/cohorts/{cohort_id}/recover")
    def recover_tasks(cohort_id: str, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        _require_pi_http(role, "执行中断批次断点续传扫描", cohort_id=cohort_id)
        return sm.recover_interrupted_tasks(cohort_id).model_dump()

    @app.post("/api/cohorts/{cohort_id}/unlock-model")
    def unlock_model(cohort_id: str, req: UnlockModelReq, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        res = sm.unlock_model_version(cohort_id=cohort_id, role=role, confirmed=req.confirmed)
        if res.error_code == ErrorCode.ERR_PERMISSION_DENIED:
            raise HTTPException(status_code=403, detail=res.model_dump())
        return res.model_dump()

    @app.post("/api/cohorts/{cohort_id}/merge")
    def merge_cohort(cohort_id: str, req: MergeCohortReq, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        res = sm.merge_cohort_qc(
            cohort_id=cohort_id,
            role=role,
            allow_batch_effect_override=req.allow_batch_effect_override,
            override_reason=req.override_reason,
        )
        if res.error_code == ErrorCode.ERR_PERMISSION_DENIED:
            raise HTTPException(status_code=403, detail=res.model_dump())
        return res.model_dump()

    # --- M2: QC HITL-1 & Explainer ---
    @app.post("/api/cohorts/{cohort_id}/batches/{batch_id}/qc-confirm")
    def confirm_qc(cohort_id: str, batch_id: str, req: QCConfirmReq, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        res = sm.confirm_qc_recovery(
            cohort_id=cohort_id,
            batch_id=batch_id,
            role=role,
            action_type=req.action_type,
            reason=req.reason,
            output_base_dir=base_work / "batches",
            qc_rules=req.qc_rules,
        )
        if res.error_code == ErrorCode.ERR_PERMISSION_DENIED:
            raise HTTPException(status_code=403, detail=res.model_dump())
        return res.model_dump()

    @app.get("/api/cohorts/{cohort_id}/batches/{batch_id}/qc-explain")
    def get_qc_explain(cohort_id: str, batch_id: str) -> dict[str, Any]:
        batch = store.get_batch(batch_id)
        if not batch or batch["cohort_id"] != cohort_id:
            raise HTTPException(status_code=404, detail="Batch not found")
        return explain_qc_result(qc_result=batch["qc_result"], llm_client=llm_client).model_dump()

    # --- M3: Research Intent & Sync/Async GPU-Isolated Imaging Exec ---
    @app.post("/api/cohorts/{cohort_id}/plan")
    def plan_research(cohort_id: str, req: PlanReq, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        cohort = store.get_cohort(cohort_id)
        if not cohort:
            raise HTTPException(status_code=404, detail="Cohort not found")
        cases = store.list_cases(cohort_id, active_only=True)
        profile = {"cohort_id": cohort_id, "clean_count": len(cases)}
        res = generate_analysis_plan(research_intent=req.research_intent, cohort_profile=profile, llm_client=llm_client)
        if res.ok:
            store.update_cohort(cohort_id, metadata_patch={"llm_model_name": res.data["plan"]["llm_model_name"]})
            store.record_event(
                event_name="plan_generated",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={"llm_model": res.data["plan"]["llm_model_name"], "recommended_models": res.data["plan"]["recommended_models"]},
            )
        else:
            store.record_event(
                event_name="guardrail_blocked",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={"block_type": "non_diagnostic_term", "source_module": "M3"},
            )
        return res.model_dump()

    def _validate_imaging_gate(cohort_id: str, batch_id: str, req: ImagingExecReq, role: UserRole) -> ToolResult | None:
        if role != UserRole.PI:
            store.record_event(
                event_name="permission_denied",
                operator_role=role.value,
                cohort_id=cohort_id,
                batch_id=batch_id,
                payload={"attempted_action": "imaging_exec", "required_role": UserRole.PI.value},
            )
            raise HTTPException(
                status_code=403,
                detail=ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_PERMISSION_DENIED,
                    message="仅主研究者（PI）可确认分析计划并启动 GPU 影像推理（HITL-2）。",
                ).model_dump(),
            )
        batch = store.get_batch(batch_id)
        if not batch or batch["cohort_id"] != cohort_id:
            raise HTTPException(status_code=404, detail="Batch not found")
        if batch["status"] == BatchStatus.QC_BLOCKED.value:
            return ToolResult(ok=False, error_code=ErrorCode.ERR_BATCH_EFFECT_HIGH, message="该批次质控未通过，禁止启动下游影像推理。")
        if not req.selected_model_ids:
            return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message="请至少选择一个影像模型后再启动推理。")
        registry = load_model_registry()
        primary_model = "monai_lung_nodule" if "monai_lung_nodule" in req.selected_model_ids else req.selected_model_ids[0]
        version = registry.get(primary_model, {}).get("version", "1.0.0")
        lock_res = sm.lock_model_version(cohort_id=cohort_id, model_version_lock=f"{primary_model}@{version}", role=role)
        return None if lock_res.ok else lock_res

    @app.post("/api/cohorts/{cohort_id}/batches/{batch_id}/imaging-exec")
    def execute_imaging(
        cohort_id: str, batch_id: str, req: ImagingExecReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        err = _validate_imaging_gate(cohort_id, batch_id, req, role)
        if err:
            return err.model_dump()
        return _run_batch_imaging_core(cohort_id, batch_id, req, role)

    @app.post("/api/cohorts/{cohort_id}/batches/{batch_id}/imaging-exec-async")
    def execute_imaging_async(
        cohort_id: str, batch_id: str, req: ImagingExecReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        err = _validate_imaging_gate(cohort_id, batch_id, req, role)
        if err:
            return err.model_dump()
        total = len(store.list_cases(cohort_id, batch_id=batch_id, active_only=True))
        job_id = job_manager.create_job(cohort_id=cohort_id, batch_id=batch_id, total=total)
        job_manager.start_async(job_id, lambda jid: _run_batch_imaging_core(cohort_id, batch_id, req, role, job_id=jid))
        return ToolResult(ok=True, message=f"已提交后台异步影像任务 {job_id}（共 {total} 例）。", data={"job_id": job_id, "job": job_manager.get_job(job_id)}).model_dump()

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"ok": True, "job": job}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        _require_pi_http(role, "取消异步影像推理任务", cohort_id=job.get("cohort_id"), batch_id=job.get("batch_id"))
        job_manager.request_cancel(job_id)
        return {"ok": True, "message": "已发出安全取消指令，将在当前病例完成后停止并保留已完成缓存。"}

    # --- M4: Synchronized Viewer, Image Quality QC & ROI Review/Refinement ---
    @app.get("/api/cohorts/{cohort_id}/rois")
    def list_rois(cohort_id: str, batch_id: str | None = None) -> dict[str, Any]:
        return {"ok": True, "rois": store.list_rois(cohort_id, batch_id=batch_id)}

    @app.get("/api/cohorts/{cohort_id}/cases/{pseudo_id}/quality")
    def get_case_image_quality(cohort_id: str, pseudo_id: str) -> dict[str, Any]:
        cases = [c for c in store.list_cases(cohort_id, active_only=False) if c["pseudo_id"] == pseudo_id]
        if not cases or not cases[0].get("nifti_path"):
            raise HTTPException(status_code=404, detail="Case NIfTI not found")
        return {"ok": True, "quality": assess_image_quality(cases[0]["nifti_path"])}

    @app.get("/api/cohorts/{cohort_id}/cases/{pseudo_id}/volume-meta")
    def get_case_volume_meta(cohort_id: str, pseudo_id: str) -> dict[str, Any]:
        cases = [c for c in store.list_cases(cohort_id, active_only=False) if c["pseudo_id"] == pseudo_id]
        if not cases or not cases[0].get("nifti_path"):
            raise HTTPException(status_code=404, detail="Case NIfTI not found")
        case_row = cases[0]
        lung_p = resolve_lung_mask_path(case_row, base_work)
        rois = store.list_rois(cohort_id, pseudo_id=pseudo_id)
        return {
            "ok": True,
            "meta": get_volume_meta(case_row["nifti_path"], lung_mask_path=lung_p, rois=rois),
        }

    @app.get("/api/cohorts/{cohort_id}/cases/{pseudo_id}/slice")
    def get_case_slice_png(
        cohort_id: str,
        pseudo_id: str,
        plane: str = "axial",
        slice_index: int | None = None,
        slice_z: int | None = None,
        roi_id: str | None = None,
        window_width: float = 1500.0,
        window_level: float = -600.0,
        show_mask: bool | None = None,
        mask_alpha: float | None = None,
        show_roi: bool = True,
        roi_alpha: float = 0.55,
        show_lung: bool = False,
        lung_alpha: float = 0.25,
        lung_labels: str | None = None,
    ) -> FileResponse:
        cases = [c for c in store.list_cases(cohort_id, active_only=False) if c["pseudo_id"] == pseudo_id]
        if not cases or not cases[0].get("nifti_path"):
            raise HTTPException(status_code=404, detail="Case NIfTI not found")
        case_row = cases[0]
        nifti_p = case_row["nifti_path"]
        lung_p = resolve_lung_mask_path(case_row, base_work)
        roi_mask_p = None
        if roi_id:
            r = _get_scoped_roi(cohort_id, pseudo_id, roi_id)
            roi_mask_p = r["mask_path"]

        eff_idx = slice_index if slice_index is not None else slice_z
        eff_show_roi = show_mask if show_mask is not None else show_roi
        eff_roi_alpha = mask_alpha if mask_alpha is not None else roi_alpha
        parsed_lung_labels: set[int] | None = None
        if lung_labels:
            parsed_lung_labels = {int(tok.strip()) for tok in lung_labels.split(",") if tok.strip().isdigit()}

        lbl_tag = "-".join(str(x) for x in sorted(parsed_lung_labels)) if parsed_lung_labels else "all"
        safe_pid = Path(pseudo_id).name
        safe_rid = Path(roi_id).name if roi_id else "none"
        cache_tag = (
            f"{safe_pid}_{plane}_{eff_idx if eff_idx is not None else 'mid'}_"
            f"{safe_rid}_w{int(window_width)}_l{int(window_level)}_"
            f"r{int(eff_show_roi)}_{int(eff_roi_alpha * 100)}_"
            f"g{int(show_lung)}_{int(lung_alpha * 100)}_{lbl_tag}"
        )
        out_png = base_work / "previews" / Path(cohort_id).name / f"{cache_tag}.png"
        res = render_mpr_slice_png(
            nifti_p,
            out_png,
            plane=plane,
            slice_index=eff_idx,
            window_width=window_width,
            window_level=window_level,
            lung_mask_path=lung_p,
            roi_mask_path=roi_mask_p,
            show_lung=show_lung,
            lung_alpha=lung_alpha,
            lung_labels=parsed_lung_labels,
            show_roi=eff_show_roi,
            roi_alpha=eff_roi_alpha,
        )
        if not res.ok:
            raise HTTPException(
                status_code=400,
                detail={"error_code": res.error_code.value if res.error_code else None, "message": res.message},
            )
        shape_str = ",".join(str(x) for x in res.data["shape"])
        return FileResponse(
            str(out_png),
            media_type="image/png",
            headers={
                "X-Slice-Count": str(res.data["slice_count"]),
                "X-Volume-Shape": shape_str,
                "X-Plane": res.data["plane"],
                "X-Slice-Index": str(res.data["slice_index"]),
            },
        )

    @app.get("/api/cohorts/{cohort_id}/cases/{pseudo_id}/mesh")
    def get_case_mesh(
        cohort_id: str,
        pseudo_id: str,
        roi_id: str | None = None,
        include_lung: bool = True,
        lung_step_size: int = 2,
        roi_step_size: int = 1,
    ) -> dict[str, Any]:
        cases = [c for c in store.list_cases(cohort_id, active_only=False) if c["pseudo_id"] == pseudo_id]
        if not cases or not cases[0].get("nifti_path"):
            raise HTTPException(status_code=404, detail="Case NIfTI not found")
        case_row = cases[0]
        lung_p = resolve_lung_mask_path(case_row, base_work) if include_lung else None
        roi_mask_p = None
        if roi_id:
            r = _get_scoped_roi(cohort_id, pseudo_id, roi_id)
            roi_mask_p = r["mask_path"]
        else:
            case_rois = store.list_rois(cohort_id, pseudo_id=pseudo_id)
            if case_rois:
                target = next((r for r in case_rois if r.get("is_target_nodule")), case_rois[0])
                roi_id = target["roi_id"]
                roi_mask_p = target["mask_path"]

        mesh_dir = base_work / "meshes" / Path(cohort_id).name / Path(pseudo_id).name
        res = extract_case_surface_meshes(
            nifti_path=case_row["nifti_path"],
            output_dir=mesh_dir,
            pseudo_id=pseudo_id,
            roi_id=roi_id,
            roi_mask_path=roi_mask_p,
            lung_mask_path=lung_p,
            include_lung=include_lung,
            lung_step_size=max(1, lung_step_size),
            roi_step_size=max(1, roi_step_size),
        )
        return res.model_dump()

    @app.get("/api/cohorts/{cohort_id}/cases/{pseudo_id}/mesh/stl")
    def download_case_stl(
        cohort_id: str,
        pseudo_id: str,
        target: str = "roi",
        roi_id: str | None = None,
    ) -> FileResponse:
        cases = [c for c in store.list_cases(cohort_id, active_only=False) if c["pseudo_id"] == pseudo_id]
        if not cases or not cases[0].get("nifti_path"):
            raise HTTPException(status_code=404, detail="Case NIfTI not found")
        case_row = cases[0]
        lung_p = resolve_lung_mask_path(case_row, base_work)
        roi_mask_p = None
        if roi_id:
            r = _get_scoped_roi(cohort_id, pseudo_id, roi_id)
            roi_mask_p = r["mask_path"]
        else:
            case_rois = store.list_rois(cohort_id, pseudo_id=pseudo_id)
            if case_rois:
                t_roi = next((r for r in case_rois if r.get("is_target_nodule")), case_rois[0])
                roi_id = t_roi["roi_id"]
                roi_mask_p = t_roi["mask_path"]

        mesh_dir = base_work / "meshes" / Path(cohort_id).name / Path(pseudo_id).name
        res = extract_case_surface_meshes(
            nifti_path=case_row["nifti_path"],
            output_dir=mesh_dir,
            pseudo_id=pseudo_id,
            roi_id=roi_id,
            roi_mask_path=roi_mask_p if target == "roi" else None,
            lung_mask_path=lung_p if target == "lung" else None,
            include_lung=(target == "lung"),
        )
        if not res.ok or target not in res.data.get("stl_paths", {}):
            raise HTTPException(
                status_code=404,
                detail={"error_code": res.error_code.value if res.error_code else ErrorCode.ERR_MESH_EMPTY_SURFACE.value, "message": res.message},
            )
        stl_p = Path(res.data["stl_paths"][target])
        return FileResponse(str(stl_p), media_type="application/octet-stream", filename=stl_p.name)

    @app.post("/api/cohorts/{cohort_id}/cases/{pseudo_id}/seg-qc-report")
    def generate_case_seg_qc_report(
        cohort_id: str,
        pseudo_id: str,
        roi_id: str | None = None,
    ) -> dict[str, Any]:
        from src.tools.seg_qc_report import generate_seg_qc_html_report

        cases = [c for c in store.list_cases(cohort_id, active_only=False) if c["pseudo_id"] == pseudo_id]
        if not cases or not cases[0].get("nifti_path"):
            raise HTTPException(status_code=404, detail="Case NIfTI not found")
        case_row = cases[0]
        lung_p = resolve_lung_mask_path(case_row, base_work)

        roi = _get_scoped_roi(cohort_id, pseudo_id, roi_id) if roi_id else None
        if roi is None:
            case_rois = store.list_rois(cohort_id, pseudo_id=pseudo_id)
            if not case_rois:
                raise HTTPException(status_code=404, detail="No ROI found for case")
            roi = next((r for r in case_rois if r.get("is_target_nodule")), case_rois[0])

        res = generate_seg_qc_html_report(
            nifti_path=case_row["nifti_path"],
            mask_path=roi["mask_path"],
            output_dir=base_work / "qc_reports" / Path(cohort_id).name,
            pseudo_id=pseudo_id,
            roi_id=roi["roi_id"],
            roi_mask_hash=roi.get("roi_mask_hash", ""),
            lobe_label=roi.get("lobe_label", "UNKNOWN"),
            lung_mask_path=lung_p,
        )
        payload = res.model_dump()
        if res.ok:
            payload["data"]["html_url"] = (
                f"/api/cohorts/{cohort_id}/cases/{pseudo_id}/seg-qc-report/html?roi_id={roi['roi_id']}"
            )
        return payload

    @app.get("/api/cohorts/{cohort_id}/cases/{pseudo_id}/seg-qc-report/html")
    def get_case_seg_qc_report_html(
        cohort_id: str,
        pseudo_id: str,
        roi_id: str | None = None,
    ) -> HTMLResponse:
        from src.tools.seg_qc_report import generate_seg_qc_html_report

        cases = [c for c in store.list_cases(cohort_id, active_only=False) if c["pseudo_id"] == pseudo_id]
        if not cases or not cases[0].get("nifti_path"):
            raise HTTPException(status_code=404, detail="Case NIfTI not found")
        case_row = cases[0]
        lung_p = resolve_lung_mask_path(case_row, base_work)

        roi = _get_scoped_roi(cohort_id, pseudo_id, roi_id) if roi_id else None
        if roi is None:
            case_rois = store.list_rois(cohort_id, pseudo_id=pseudo_id)
            if not case_rois:
                raise HTTPException(status_code=404, detail="No ROI found for case")
            roi = next((r for r in case_rois if r.get("is_target_nodule")), case_rois[0])

        out_dir = base_work / "qc_reports" / Path(cohort_id).name
        html_p = out_dir / f"{Path(pseudo_id).name}_{Path(roi['roi_id']).name}_分割质控报告.html"
        if not html_p.exists():
            res = generate_seg_qc_html_report(
                nifti_path=case_row["nifti_path"],
                mask_path=roi["mask_path"],
                output_dir=out_dir,
                pseudo_id=pseudo_id,
                roi_id=roi["roi_id"],
                roi_mask_hash=roi.get("roi_mask_hash", ""),
                lobe_label=roi.get("lobe_label", "UNKNOWN"),
                lung_mask_path=lung_p,
            )
            if not res.ok:
                raise HTTPException(
                    status_code=400,
                    detail={"error_code": res.error_code.value if res.error_code else None, "message": res.message},
                )
            html_p = Path(res.data["html_path"])
        return HTMLResponse(content=html_p.read_text(encoding="utf-8"))

    @app.post("/api/cohorts/{cohort_id}/rois/{roi_id}/review")
    def review_roi(cohort_id: str, roi_id: str, req: ROIReviewReq, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        roi = store.get_roi(roi_id)
        if not roi or roi["cohort_id"] != cohort_id:
            raise HTTPException(status_code=404, detail="ROI not found")

        if req.action == "reject_fp":
            new_status = ROIStatus.REJECTED_FP.value
        elif req.action == "approve":
            new_status = ROIStatus.APPROVED.value if role == UserRole.PI else ROIStatus.DRAFT_REVIEWED.value
        elif req.action == "set_target":
            new_status = roi["status"]
        else:
            new_status = ROIStatus.DRAFT_REVIEWED.value

        is_target = True if req.action == "set_target" else (
            req.is_target_nodule if req.is_target_nodule is not None else roi.get("is_target_nodule", False)
        )

        updated = store.upsert_roi(
            roi_id=roi["roi_id"],
            cohort_id=cohort_id,
            batch_id=roi["batch_id"],
            pseudo_id=roi["pseudo_id"],
            status=new_status,
            source=roi["source"],
            mask_path=roi["mask_path"],
            roi_mask_hash=roi["roi_mask_hash"],
            bbox=roi["bbox"],
            volume_mm3=roi["volume_mm3"],
            max_diameter_mm=roi["max_diameter_mm"],
            mean_hu=roi["mean_hu"],
            lobe_label=req.lobe_override or roi["lobe_label"],
            lobe_override=bool(req.lobe_override) or roi["lobe_override"],
            is_target_nodule=is_target,
            qa_flags=roi["qa_flags"],
            preview_png=roi["preview_png"],
            reviewed_by_role=role.value,
        )
        case_rois = store.list_rois(cohort_id, pseudo_id=roi["pseudo_id"])
        if all(r["status"] == ROIStatus.REJECTED_FP.value for r in case_rois):
            store.deactivate_case_features(cohort_id, roi["pseudo_id"])
        status_changed = new_status != roi["status"]
        target_changed = bool(is_target) != bool(roi.get("is_target_nodule", False))
        lobe_changed = bool(req.lobe_override and req.lobe_override != roi["lobe_label"])
        if status_changed or target_changed or lobe_changed:
            store.update_cohort(cohort_id, report_stale=True)

        store.record_event(
            event_name="roi_reviewed",
            operator_role=role.value,
            cohort_id=cohort_id,
            batch_id=roi["batch_id"],
            payload={"action": req.action, "lobe_override": bool(req.lobe_override), "is_target_nodule": is_target},
        )
        return ToolResult(ok=True, message=f"ROI {roi_id} 已更新（状态: {new_status}, 靶病灶: {is_target}）。", data={"roi": updated}).model_dump()

    @app.post("/api/cohorts/{cohort_id}/cases/{pseudo_id}/roi-refine")
    def refine_case_roi(
        cohort_id: str, pseudo_id: str, req: ROIRefineReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        cases = [c for c in store.list_cases(cohort_id, batch_id=req.batch_id) if c["pseudo_id"] == pseudo_id]
        if not cases or not cases[0].get("nifti_path"):
            raise HTTPException(status_code=404, detail="Case NIfTI not found")

        out_dir = base_work / "batches" / cohort_id / req.batch_id / "imaging" / pseudo_id / "refined"
        res = refine_roi_from_seed(
            pseudo_id=pseudo_id,
            nifti_path=cases[0]["nifti_path"],
            output_dir=out_dir,
            seed_xyz=req.seed_xyz,
            hu_range=req.hu_range,
            morph_delta_mm=req.morph_delta_mm,
            max_radius_mm=req.max_radius_mm,
            lobe_override=req.lobe_override,
            roi_id=req.roi_id,
        )
        if res.ok:
            d = res.data
            # Snapshot existing ROI before overwrite to enable one-click Undo
            store.push_roi_snapshot(d["updated_roi_id"])
            status = ROIStatus.APPROVED.value if role == UserRole.PI else ROIStatus.DRAFT_REVIEWED.value
            saved = store.upsert_roi(
                roi_id=d["updated_roi_id"],
                cohort_id=cohort_id,
                batch_id=req.batch_id,
                pseudo_id=pseudo_id,
                status=status,
                source="manual_seed_refine",
                mask_path=d["mask_path"],
                roi_mask_hash=d["roi_mask_hash"],
                bbox=d["bbox"],
                volume_mm3=d["volume_mm3"],
                max_diameter_mm=d["max_diameter_mm"],
                mean_hu=d["mean_hu"],
                lobe_label=d["lobe_label"],
                lobe_override=d["lobe_override"],
                is_target_nodule=True,
                observer_id=req.observer_id,
                qa_flags=[],
                preview_png=d["preview_png"],
                reviewed_by_role=role.value,
            )
            store.update_cohort(cohort_id, report_stale=True)
            store.record_event(
                event_name="roi_reviewed",
                operator_role=role.value,
                cohort_id=cohort_id,
                batch_id=req.batch_id,
                payload={
                    "action": "refine_seed",
                    "refine_latency_ms": d["refine_latency_ms"],
                    "max_radius_mm": d.get("max_radius_mm"),
                    "radius_clamped": d.get("radius_clamped"),
                },
            )
            res.data["roi"] = saved
            res.data["undo_depth"] = store.count_roi_snapshots(d["updated_roi_id"])
        return res.model_dump()

    @app.post("/api/cohorts/{cohort_id}/rois/{roi_id}/undo")
    def undo_roi(
        cohort_id: str, roi_id: str, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        current = store.get_roi(roi_id)
        if not current or current.get("cohort_id") != cohort_id:
            raise HTTPException(status_code=404, detail="ROI not found in cohort")
        snap = store.pop_roi_snapshot(roi_id)
        if not snap:
            return JSONResponse(
                status_code=400,
                content=ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_EMPTY_INPUT,
                    message=f"ROI {roi_id} 无可撤销的历史快照。",
                ).model_dump(),
            )
        restored_status = snap.get("status", ROIStatus.PENDING.value)
        if role != UserRole.PI and restored_status == ROIStatus.APPROVED.value:
            restored_status = ROIStatus.DRAFT_REVIEWED.value
        restored = store.upsert_roi(
            roi_id=snap["roi_id"],
            cohort_id=snap["cohort_id"],
            batch_id=snap["batch_id"],
            pseudo_id=snap["pseudo_id"],
            status=restored_status,
            source=snap["source"],
            mask_path=snap["mask_path"],
            roi_mask_hash=snap["roi_mask_hash"],
            bbox=snap.get("bbox", []),
            volume_mm3=float(snap["volume_mm3"]),
            max_diameter_mm=float(snap["max_diameter_mm"]),
            mean_hu=float(snap["mean_hu"]),
            lobe_label=snap["lobe_label"],
            lobe_override=bool(snap.get("lobe_override", False)),
            is_target_nodule=bool(snap.get("is_target_nodule", False)),
            observer_id=snap.get("observer_id", "primary"),
            qa_flags=snap.get("qa_flags", []),
            preview_png=snap.get("preview_png"),
            reviewed_by_role=role.value,
        )
        store.update_cohort(cohort_id, report_stale=True)
        store.record_event(
            event_name="roi_reviewed",
            operator_role=role.value,
            cohort_id=cohort_id,
            batch_id=snap["batch_id"],
            payload={"action": "undo_roi", "roi_id": roi_id},
        )
        return ToolResult(
            ok=True,
            message=f"ROI {roi_id} 已撤销回退至上一版本快照，报告已标记为 STALE。",
            data={"roi": restored, "undo_depth": store.count_roi_snapshots(roi_id)},
        ).model_dump()

    @app.post("/api/cohorts/{cohort_id}/harmonize")
    def harmonize_cohort(
        cohort_id: str, req: HarmonizeReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        if not store.get_cohort(cohort_id):
            raise HTTPException(status_code=404, detail="Cohort not found")
        from src.tools.combat_harmonizer import run_combat_harmonization

        out_dir = base_work / "harmonization" / cohort_id
        res = run_combat_harmonization(
            store=store,
            cohort_id=cohort_id,
            output_dir=out_dir,
            batch_col=req.batch_col,
            dpi=req.dpi,
        )
        if res.ok:
            store.record_event(
                event_name="combat_harmonized",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={
                    "batch_col": req.batch_col,
                    "significant_before": res.data.get("significant_before"),
                    "significant_after": res.data.get("significant_after"),
                },
            )
        return res.model_dump()

    @app.post("/api/cohorts/{cohort_id}/batches/{batch_id}/approve-and-extract")
    def approve_and_extract(cohort_id: str, batch_id: str, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        if role != UserRole.PI:
            store.record_event(
                event_name="permission_denied",
                operator_role=role.value,
                cohort_id=cohort_id,
                batch_id=batch_id,
                payload={"attempted_action": "approve_and_extract", "required_role": UserRole.PI.value},
            )
            raise HTTPException(
                status_code=403,
                detail=ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_PERMISSION_DENIED,
                    message="最终签批 ROI 并锁定组学特征需由主研究者（PI）完成。",
                ).model_dump(),
            )

        gate = sm.check_roi_gate_and_rollback(cohort_id=cohort_id, batch_id=batch_id)
        if not gate.ok:
            return gate.model_dump()

        approved_rois = store.list_rois(cohort_id, batch_id=batch_id, status=ROIStatus.APPROVED.value)
        cases_by_pid = {c["pseudo_id"]: c for c in store.list_cases(cohort_id, batch_id=batch_id)}
        batch_info = store.get_batch(batch_id) or {}
        b_role = str(batch_info.get("batch_role") or "INTERNAL_TRAIN")
        items = []
        for r in approved_rois:
            c = cases_by_pid.get(r["pseudo_id"])
            if not c or not c.get("nifti_path"):
                continue
            items.append(
                {
                    "batch_id": batch_id,
                    "batch_role": b_role,
                    "observer_id": str(r.get("observer_id") or "primary"),
                    "pseudo_id": r["pseudo_id"],
                    "patient_hash": c["patient_hash"],
                    "series_instance_uid": c["series_instance_uid"],
                    "roi_id": r["roi_id"],
                    "nifti_path": c["nifti_path"],
                    "mask_path": r["mask_path"],
                    "roi_mask_hash": r["roi_mask_hash"],
                    "clinical_group": c.get("clinical_group"),
                    "manufacturer": c.get("manufacturer", "UNKNOWN"),
                    "slice_thickness_mm": c.get("slice_thickness_mm"),
                    "lobe_label": r.get("lobe_label", "UNKNOWN"),
                    "is_target_nodule": bool(r.get("is_target_nodule", False)),
                }
            )

        cohort = store.get_cohort(cohort_id) or {}
        lock = (cohort.get("model_version_lock") or "monai_lung_nodule@1.0.0").split("@")
        rad_res = run_radiomics_extraction(
            store=store,
            cohort_id=cohort_id,
            approved_items=items,
            imaging_model_id=lock[0],
            imaging_model_version=lock[1] if len(lock) > 1 else "1.0.0",
        )
        if rad_res.ok:
            for item in items:
                store.update_case_status(
                    cohort_id, batch_id, item["pseudo_id"], imaging_status=CaseImagingStatus.FEATURE_CACHED.value
                )
            store.update_batch(batch_id, status=BatchStatus.CACHED.value)
            store.update_cohort(cohort_id, status=CohortStatus.BATCH_CACHED.value)
            store.record_event(
                event_name="radiomics_extracted",
                operator_role=role.value,
                cohort_id=cohort_id,
                batch_id=batch_id,
                payload={
                    "total_cases": len(items),
                    "cache_hit_count": rad_res.data["cache_hit_count"],
                    "recomputed_count": rad_res.data["recomputed_count"],
                    "feature_count": rad_res.data["feature_count"],
                },
            )
        return rad_res.model_dump()

    # --- M5: Dual-Mode Stats, Plots, Incremental Recompute & Anti-Sycophancy Chat ---
    @app.post("/api/cohorts/{cohort_id}/stats")
    def run_stats(cohort_id: str, req: StatsReq, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        pq_path = store.feature_parquet_path(cohort_id)
        out_dir = base_work / "stats" / cohort_id
        res = run_stats_and_plots(
            feature_parquet_path=pq_path,
            output_dir=out_dir,
            group_col=req.group_col,
            analysis_mode=req.analysis_mode,
            target_nodule_policy=req.target_nodule_policy,
            filters=req.filters,
            force_override=req.force_override,
            operator_role=role,
            min_group_size=req.min_group_size,
            dpi=req.dpi,
        )
        if res.error_code == ErrorCode.ERR_PERMISSION_DENIED:
            raise HTTPException(status_code=403, detail=res.model_dump())

        if res.ok:
            summary = build_safe_stats_summary(res.data)
            comp_res = check_non_diagnostic_compliance(summary)
            if not comp_res.ok:
                return comp_res.model_dump()
            num_res = verify_numeric_consistency(summary, res.data)
            if not num_res.ok:
                return num_res.model_dump()
            res.data["summary_text"] = summary
            store.save_stats_run(
                cohort_id=cohort_id,
                filters=req.filters,
                result=res.data,
                force_override=res.data["force_override"],
                audit_tags=res.data["audit_tags"],
                created_by_role=role.value,
            )
            store.update_cohort(cohort_id, status=CohortStatus.REPORT_READY.value, report_stale=False)
            store.record_event(
                event_name="stats_completed",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={
                    "ok": True,
                    "analysis_mode": req.analysis_mode,
                    "target_nodule_policy": req.target_nodule_policy,
                    "force_override": bool((req.force_override or ForceOverrideRequest()).enabled),
                    "n_features_tested": res.data["n_features_tested"],
                    "n_fdr_significant": res.data["n_fdr_significant"],
                },
            )
        return res.model_dump()

    @app.post("/api/cohorts/{cohort_id}/incremental-recompute")
    def incremental_recompute(
        cohort_id: str, req: IncrementalRecomputeReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        parsed = parse_incremental_recompute_query(req.query)
        if not parsed.ok:
            return parsed.model_dump()
        stats_res = run_stats(
            cohort_id,
            StatsReq(
                group_col=req.group_col,
                analysis_mode=req.analysis_mode,
                target_nodule_policy=req.target_nodule_policy,
                filters=parsed.data["filters"],
                min_group_size=req.min_group_size,
                dpi=req.dpi,
            ),
            x_user_role=role.value,
        )
        stats_res["parsed_filters"] = parsed.data["filters"]
        stats_res["cache_reused"] = True
        return stats_res

    @app.post("/api/cohorts/{cohort_id}/chat-explain")
    def chat_explain_endpoint(
        cohort_id: str, req: ChatExplainReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        latest = store.get_latest_stats_run(cohort_id)
        if not latest:
            return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message="请先完成确定性统计分析后再进入方法学讨论。").model_dump()
        res = answer_methodology_question(question=req.question, stats_result=latest["result"], llm_client=llm_client)
        if res.ok:
            if req.viewer_context:
                res.data["synced_viewer_context"] = req.viewer_context
            store.record_event(
                event_name="chat_explain_responded",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={
                    "challenge_detected": res.data.get("challenge_detected", False),
                    "held_ground": res.data.get("held_ground", True),
                    "guardrail_rewritten": res.data.get("guardrail_rewritten", False),
                },
            )
        return res.model_dump()

    # --- v1.2: ICC Feature Stability, Publication-Grade Modeling Suite & Manuscript Skeleton ---
    @app.post("/api/cohorts/{cohort_id}/icc/import-masks")
    def import_icc_masks(
        cohort_id: str, req: ICCImportMasksReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        _require_pi_http(role, "导入第二观察者 ICC 复勾掩膜", cohort_id=cohort_id)
        from src.tools.icc_stability import import_second_observer_masks

        res = import_second_observer_masks(
            store=store,
            cohort_id=cohort_id,
            mask_dir=req.mask_dir,
            observer_id=req.observer_id,
        )
        if res.ok:
            store.record_event(
                event_name="icc_masks_imported",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={"observer_id": req.observer_id, "matched_count": res.data.get("matched_count", 0)},
            )
        return res.model_dump()

    @app.post("/api/cohorts/{cohort_id}/icc")
    def run_icc_endpoint(
        cohort_id: str, req: ICCReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        _require_pi_http(role, "运行 ICC 稳定性评估", cohort_id=cohort_id)
        from src.tools.icc_stability import run_icc_stability

        pq_path = store.feature_parquet_path(cohort_id)
        out_dir = base_work / "icc" / cohort_id
        res = run_icc_stability(
            output_dir=out_dir,
            feature_parquet_path=pq_path,
            observer_a=req.observer_a,
            observer_b=req.observer_b,
            icc_type=req.icc_type,
            icc_threshold=req.icc_threshold,
            min_icc_cases=req.min_icc_cases,
            dpi=req.dpi,
        )
        if res.ok:
            store.save_icc_run(
                cohort_id=cohort_id,
                observer_a=req.observer_a,
                observer_b=req.observer_b,
                icc_threshold=req.icc_threshold,
                result=res.data,
                created_by_role=role.value,
            )
            store.record_event(
                event_name="icc_completed",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={
                    "n_paired": res.data["n_paired_patients"],
                    "n_stable": res.data["n_stable_features"],
                    "n_dropped": res.data["n_dropped_features"],
                },
            )
        return res.model_dump()

    @app.post("/api/cohorts/{cohort_id}/modeling")
    def run_modeling_endpoint(
        cohort_id: str, req: ModelingReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        _require_pi_http(role, "运行论文级预测建模与生存分析", cohort_id=cohort_id)
        from src.tools.modeling_engine import run_research_modeling

        cohort = store.get_cohort(cohort_id) or {}
        meta = cohort.get("metadata", {})
        stable_feats: list[str] | None = None
        if req.use_icc_filter:
            latest_icc = store.get_latest_icc_run(cohort_id)
            if latest_icc and latest_icc.get("result", {}).get("stable_features"):
                stable_feats = list(latest_icc["result"]["stable_features"])

        pq_path = store.feature_parquet_path(cohort_id)
        out_dir = base_work / "modeling" / cohort_id
        res = run_research_modeling(
            feature_parquet_path=pq_path,
            output_dir=out_dir,
            group_col=req.group_col,
            positive_label=req.positive_label,
            clinical_csv_path=meta.get("cohort_csv_path"),
            patient_id_col=meta.get("cohort_patient_id_col", "PatientID"),
            clinical_predictors=req.clinical_predictors,
            stable_features=stable_feats,
            target_nodule_policy=req.target_nodule_policy,
            filters=req.filters,
            time_col=req.time_col,
            event_col=req.event_col,
            min_group_size=req.min_group_size,
            min_survival_events=req.min_survival_events,
            dpi=req.dpi,
        )
        if res.ok:
            store.save_modeling_run(
                cohort_id=cohort_id,
                config=req.model_dump(),
                result=res.data,
                created_by_role=role.value,
            )
            store.record_event(
                event_name="modeling_completed",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={
                    "n_train": res.data["n_train_patients"],
                    "n_external": res.data["n_external_patients"],
                    "n_lasso_features": res.data["lasso"]["n_selected_features"],
                    "has_survival": res.data["survival"] is not None,
                },
            )
        return res.model_dump()

    @app.post("/api/cohorts/{cohort_id}/manuscript")
    def generate_manuscript_endpoint(
        cohort_id: str, req: ManuscriptReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        _require_pi_http(role, "生成纳排流程图与论文骨架", cohort_id=cohort_id)
        from src.tools.manuscript_generator import generate_manuscript_and_flowchart

        out_dir = base_work / "manuscript" / cohort_id
        res = generate_manuscript_and_flowchart(
            store=store,
            cohort_id=cohort_id,
            output_dir=out_dir,
            dpi=req.dpi,
        )
        if res.ok:
            store.record_event(
                event_name="manuscript_generated",
                operator_role=role.value,
                cohort_id=cohort_id,
                payload={"compliance_passed": True, "numeric_consistency_passed": True},
            )
        return res.model_dump()

    @app.get("/api/cohorts/{cohort_id}/figures/{filename}")
    def get_figure(cohort_id: str, filename: str) -> FileResponse:
        safe_name = Path(filename).name
        for subdir in ("stats", "modeling", "icc", "manuscript"):
            fig_path = base_work / subdir / cohort_id / "figures" / safe_name
            if fig_path.exists():
                return FileResponse(str(fig_path), media_type="image/png")
        raise HTTPException(status_code=404, detail="Figure not found")

    # --- M6: Reproducible Audit Bundle Export ---
    @app.post("/api/cohorts/{cohort_id}/export")
    def export_bundle(cohort_id: str, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        cohort = store.get_cohort(cohort_id)
        recorded_llm = (cohort or {}).get("metadata", {}).get("llm_model_name")
        res = export_reproducible_bundle(
            store=store,
            cohort_id=cohort_id,
            output_dir=base_work / "exports",
            operator_role=role,
            llm_model_name=recorded_llm or llm_client.model_name,
        )
        if res.error_code == ErrorCode.ERR_PERMISSION_DENIED:
            raise HTTPException(status_code=403, detail=res.model_dump())
        return res.model_dump()

    @app.get("/api/cohorts/{cohort_id}/export/download")
    def download_bundle(cohort_id: str) -> FileResponse:
        safe_cid = Path(cohort_id).name
        zip_path = base_work / "exports" / f"{safe_cid}_repro_bundle.zip"
        if not zip_path.exists():
            raise HTTPException(status_code=404, detail="Export bundle not found; run POST /export first.")
        return FileResponse(str(zip_path), media_type="application/zip", filename=zip_path.name)

    @app.get("/api/cohorts/{cohort_id}/telemetry")
    def get_telemetry(cohort_id: str) -> dict[str, Any]:
        return {"ok": True, "events": store.list_events(cohort_id)}

    # --- v1.5: Pluggable Skill Registry & Extensions ---
    @app.get("/api/skills")
    def list_skills(category: str | None = None) -> dict[str, Any]:
        skills = skill_registry.list_skills(category=category)
        return ToolResult(ok=True, message="已加载插件化科研技能注册表。", data={"skills": skills, "privacy_mode": eff_privacy.value}).model_dump()

    @app.patch("/api/skills/{skill_id}")
    def toggle_skill(
        skill_id: str, req: SkillToggleReq, x_user_role: str | None = Header(default="PI")
    ) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        _require_pi_http(role, f"切换科研技能开关 ({skill_id})")
        res = skill_registry.set_enabled(skill_id, req.enabled)
        return res.model_dump()

    @app.post("/api/skills/manuscript-polish")
    def run_manuscript_polish(req: ManuscriptPolishReq) -> dict[str, Any]:
        blocked = _require_skill_enabled("manuscript_polish")
        if blocked:
            return blocked
        res = polish_manuscript_draft(
            original_markdown=req.original_markdown,
            deterministic_facts=req.deterministic_facts,
            style=req.style,
            llm_client=llm_client,
            enable_thinking=req.enable_thinking,
        )
        return res.model_dump()

    @app.post("/api/skills/seg-qc-advisor")
    def run_seg_qc_advisor(req: SegQCAdvisorReq) -> dict[str, Any]:
        blocked = _require_skill_enabled("seg_qc_advisor")
        if blocked:
            return blocked
        res = advise_seg_qc(
            seg_qc=req.seg_qc,
            question=req.question,
            llm_client=llm_client,
            enable_thinking=req.enable_thinking,
        )
        return res.model_dump()

    @app.post("/api/skills/translate")
    def run_safe_translate(req: TranslateReq) -> dict[str, Any]:
        blocked = _require_skill_enabled("medical_translation_safe")
        if blocked:
            return blocked
        res = translate_with_numeric_guard(
            text=req.text,
            direction=req.direction,
            llm_client=llm_client,
            enable_thinking=False,
        )
        return res.model_dump()

    @app.post("/api/skills/ppt-export")
    def run_ppt_export(req: PPTExportReq, x_user_role: str | None = Header(default="PI")) -> dict[str, Any]:
        role = _parse_role(x_user_role)
        _require_pi_http(role, "导出组会汇报 PPTX", cohort_id=req.cohort_id)
        blocked = _require_skill_enabled("research_ppt_export")
        if blocked:
            return blocked
        safe_figs = [p for p in req.figure_paths if _is_path_under(base_work, Path(p))]
        out_path = base_work / "exports" / f"{Path(req.cohort_id).name}_research_report.pptx"
        cohort_sum = {**req.cohort_summary, "cohort_id": req.cohort_id}
        res = export_research_ppt(
            output_path=out_path,
            title=req.title,
            cohort_summary=cohort_sum,
            stats_result=req.stats_result,
            figure_paths=safe_figs,
            seg_qc_summary=req.seg_qc_summary,
        )
        return res.model_dump()

    return app


app = create_app()
