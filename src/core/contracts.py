"""Standard tool envelope, structured error codes, RBAC roles, state enums, and data contracts."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

APP_VERSION = "1.5.0"

NON_DIAGNOSTIC_DISCLAIMER = (
    "本工具仅用于医学影像科研定量分析与统计学辅助，不提供任何临床诊断、良恶性定性或治疗建议；"
    "学术结论由研究者自负。"
)

FORCED_OVERRIDE_TAG = "[研究者强制指定]"


class UserRole(StrEnum):
    PI = "PI"
    ASSISTANT = "ASSISTANT"


class CohortStatus(StrEnum):
    COHORT_INIT = "COHORT_INIT"
    BATCH_INGEST = "BATCH_INGEST"
    QC_AND_ALIGN = "QC_AND_ALIGN"
    QC_RECOVERY = "QC_RECOVERY"
    PLAN_AND_MODEL_CONFIRM = "PLAN_AND_MODEL_CONFIRM"
    IMAGING_EXEC = "IMAGING_EXEC"
    ROI_REVIEW = "ROI_REVIEW"
    BATCH_CACHED = "BATCH_CACHED"
    COHORT_MERGE_QC = "COHORT_MERGE_QC"
    STAT_AND_PLOT = "STAT_AND_PLOT"
    REPORT_READY = "REPORT_READY"
    AUDIT_EXPORT = "AUDIT_EXPORT"


class BatchStatus(StrEnum):
    CREATED = "CREATED"
    QC_RUNNING = "QC_RUNNING"
    QC_BLOCKED = "QC_BLOCKED"
    QC_PASSED = "QC_PASSED"
    IMAGING_RUNNING = "IMAGING_RUNNING"
    INTERRUPTED = "INTERRUPTED"
    ROI_REVIEW = "ROI_REVIEW"
    CACHED = "CACHED"


class BatchRole(StrEnum):
    INTERNAL_TRAIN = "INTERNAL_TRAIN"
    EXTERNAL_TEST = "EXTERNAL_TEST"


class CaseImagingStatus(StrEnum):
    PENDING = "PENDING"
    IMAGING_RUNNING = "IMAGING_RUNNING"
    IMAGING_DONE = "IMAGING_DONE"
    PENDING_RESUME = "PENDING_RESUME"
    FAILED = "FAILED"
    FEATURE_CACHED = "FEATURE_CACHED"


class ROIStatus(StrEnum):
    PENDING = "PENDING"
    DRAFT_REVIEWED = "DRAFT_REVIEWED"
    APPROVED = "APPROVED"
    REJECTED_FP = "REJECTED_FP"


class ErrorCode(StrEnum):
    # Global / RBAC / State Machine
    ERR_PERMISSION_DENIED = "ERR_PERMISSION_DENIED"
    ERR_MODEL_VERSION_CONFLICT = "ERR_MODEL_VERSION_CONFLICT"
    ERR_NO_CACHED_BATCH = "ERR_NO_CACHED_BATCH"
    ERR_TASK_INTERRUPTED = "ERR_TASK_INTERRUPTED"
    ERR_NON_DIAGNOSTIC_VIOLATION = "ERR_NON_DIAGNOSTIC_VIOLATION"
    ERR_INVALID_PLAN_SCHEMA = "ERR_INVALID_PLAN_SCHEMA"
    ERR_NO_APPROVED_ROI = "ERR_NO_APPROVED_ROI"
    ERR_CACHE_MISS_MODEL_CHANGE = "ERR_CACHE_MISS_MODEL_CHANGE"
    ERR_NUMERIC_HALLUCINATION_BLOCKED = "ERR_NUMERIC_HALLUCINATION_BLOCKED"
    ERR_REPORT_STALE = "ERR_REPORT_STALE"
    ERR_AUDIT_INCOMPLETE = "ERR_AUDIT_INCOMPLETE"
    ERR_PII_LEAK_BLOCKED = "ERR_PII_LEAK_BLOCKED"
    ERR_PRIVACY_MODE_BLOCKED = "ERR_PRIVACY_MODE_BLOCKED"

    # DICOM QC & Alignment
    ERR_EMPTY_INPUT = "ERR_EMPTY_INPUT"
    ERR_NO_VALID_CT = "ERR_NO_VALID_CT"
    ERR_SECONDARY_SCREENSHOT_ONLY = "ERR_SECONDARY_SCREENSHOT_ONLY"
    ERR_BATCH_EFFECT_HIGH = "ERR_BATCH_EFFECT_HIGH"
    ERR_CSV_ID_MISMATCH = "ERR_CSV_ID_MISMATCH"
    ERR_MISSING_GROUP_LABEL = "ERR_MISSING_GROUP_LABEL"
    ERR_DUPLICATE_PATIENT_ACROSS_BATCH = "ERR_DUPLICATE_PATIENT_ACROSS_BATCH"

    # Imaging & ROI Refinement
    ERR_VRAM_OOM = "ERR_VRAM_OOM"
    ERR_MODEL_TIMEOUT = "ERR_MODEL_TIMEOUT"
    ERR_EMPTY_MASK = "ERR_EMPTY_MASK"
    ERR_ROI_OUTSIDE_LUNG = "ERR_ROI_OUTSIDE_LUNG"
    ERR_SEED_OUT_OF_BOUNDS = "ERR_SEED_OUT_OF_BOUNDS"
    ERR_REGION_GROW_EXPLODED = "ERR_REGION_GROW_EXPLODED"
    ERR_EMPTY_REFINED_MASK = "ERR_EMPTY_REFINED_MASK"

    # Radiomics & Stats
    ERR_MASK_IMAGE_GEOMETRY_MISMATCH = "ERR_MASK_IMAGE_GEOMETRY_MISMATCH"
    ERR_RADIOMICS_FAILED = "ERR_RADIOMICS_FAILED"
    ERR_SAMPLE_SIZE_TOO_SMALL = "ERR_SAMPLE_SIZE_TOO_SMALL"
    ERR_PATIENT_LEAKAGE_DETECTED = "ERR_PATIENT_LEAKAGE_DETECTED"
    ERR_STAT_ASSUMPTION_VIOLATED = "ERR_STAT_ASSUMPTION_VIOLATED"

    # v1.2 Reviewer-Defense & Research Modeling
    ERR_ICC_SAMPLE_TOO_SMALL = "ERR_ICC_SAMPLE_TOO_SMALL"
    ERR_NO_STABLE_FEATURES = "ERR_NO_STABLE_FEATURES"
    ERR_LASSO_ZERO_FEATURES = "ERR_LASSO_ZERO_FEATURES"
    ERR_SURVIVAL_EVENTS_TOO_FEW = "ERR_SURVIVAL_EVENTS_TOO_FEW"
    ERR_INVALID_SURVIVAL_COLUMNS = "ERR_INVALID_SURVIVAL_COLUMNS"

    # v1.3 MPR Viewer, 3D Surface Mesh & Single-Case Seg-QC Report
    ERR_INVALID_PLANE = "ERR_INVALID_PLANE"
    ERR_MESH_EMPTY_SURFACE = "ERR_MESH_EMPTY_SURFACE"
    ERR_SEG_QC_COMPLIANCE_FAILED = "ERR_SEG_QC_COMPLIANCE_FAILED"


class ToolResult(BaseModel):
    """Standardized deterministic tool response envelope."""

    ok: bool
    error_code: ErrorCode | None = None
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class QCRules(BaseModel):
    require_modality: str = "CT"
    max_slice_thickness_mm: float = 3.0
    min_slices_per_series: int = 10
    batch_effect_thickness_spread_mm: float = 1.5
    desensitize_salt: str = ""  # Empty -> auto-resolved via dynamic local secret
    allow_batch_effect_override: bool = False


class CleanCase(BaseModel):
    pseudo_id: str
    patient_hash: str
    series_instance_uid: str
    desensitized_dir: str
    modality: str
    manufacturer: str
    slice_thickness_mm: float | None = None
    convolution_kernel: str
    slice_count: int
    clinical_group: str | None = None


class ExcludedCase(BaseModel):
    pseudo_id: str | None = None
    series_instance_uid: str | None = None
    source_path: str
    reason_code: str
    reason_detail: str


class BatchEffectReport(BaseModel):
    is_high_risk: bool = False
    manufacturers: dict[str, int] = Field(default_factory=dict)
    slice_thickness_distribution: dict[str, int] = Field(default_factory=dict)
    convolution_kernels: dict[str, int] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class CSVAlignmentReport(BaseModel):
    csv_provided: bool = False
    patient_id_col: str = "PatientID"
    group_col: str | None = None
    matched_pseudo_ids: list[str] = Field(default_factory=list)
    imaging_only_pseudo_ids: list[str] = Field(default_factory=list)
    csv_only_count: int = 0
    group_counts: dict[str, int] = Field(default_factory=dict)
    pseudo_to_group: dict[str, str] = Field(default_factory=dict)


class ROICandidate(BaseModel):
    roi_id: str
    pseudo_id: str
    status: ROIStatus = ROIStatus.PENDING
    source: str = "model_auto"  # model_auto | manual_seed_refine | external_mask
    mask_path: str
    roi_mask_hash: str
    bbox: list[int] = Field(default_factory=list)  # [z0, y0, x0, z1, y1, x1]
    volume_mm3: float
    max_diameter_mm: float
    mean_hu: float
    lobe_label: str = "UNKNOWN"
    lobe_override: bool = False
    is_target_nodule: bool = False
    observer_id: str = "primary"
    qa_flags: list[str] = Field(default_factory=list)
    preview_png: str | None = None


class AnalysisPlan(BaseModel):
    research_question: str
    recommended_models: list[str]
    target_features: list[str] = Field(default_factory=lambda: ["shape", "firstorder", "glcm"])
    stat_plan: str = "自动正态性/方差齐性检验 + 强制 BH-FDR 校正 + 患者级 GroupKFold"
    filters: dict[str, Any] = Field(default_factory=dict)
    non_diagnostic_notice: str = NON_DIAGNOSTIC_DISCLAIMER
    llm_model_name: str = "deterministic-fallback"
    prompt_version: str = "planner-v1.0"


class ForceOverrideRequest(BaseModel):
    enabled: bool = False
    forced_test: str | None = None  # e.g. "student_t" | "mann_whitney"
    disable_fdr: bool = False
    reason: str = ""
    confirmed_by_pi: bool = False


def compute_cache_key(
    *,
    pseudo_id: str,
    series_instance_uid: str,
    imaging_model_id: str,
    imaging_model_version: str,
    roi_mask_hash: str,
    radiomics_params_hash: str,
) -> str:
    """Deterministic feature cache key per docs/03-architecture-and-contracts.md."""
    raw = (
        f"{pseudo_id}|{series_instance_uid}|"
        f"{imaging_model_id}@{imaging_model_version}|"
        f"{roi_mask_hash}|{radiomics_params_hash}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
