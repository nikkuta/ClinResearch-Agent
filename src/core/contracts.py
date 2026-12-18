"""Standard tool envelope, structured error codes, and QC data contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ErrorCode(StrEnum):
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
    desensitize_salt: str = "clinresearch-local-salt-v1"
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
