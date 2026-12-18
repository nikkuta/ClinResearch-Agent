"""Deterministic DICOM deep desensitization, metadata QC, Batch Effect check, and CSV alignment."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pydicom
from pydicom.errors import InvalidDicomError

from src.core.contracts import (
    BatchEffectReport,
    CleanCase,
    CSVAlignmentReport,
    ErrorCode,
    ExcludedCase,
    QCRules,
    ToolResult,
)
from src.core.security import get_or_create_desensitize_salt

# Secondary capture & radiation dose SR SOP Class UIDs (often contain burned-in text)
_BLOCKED_SOP_CLASSES = {
    "1.2.840.10008.5.1.4.1.1.7",  # Secondary Capture Image Storage
    "1.2.840.10008.5.1.4.1.1.7.1",
    "1.2.840.10008.5.1.4.1.1.7.2",
    "1.2.840.10008.5.1.4.1.1.7.3",
    "1.2.840.10008.5.1.4.1.1.7.4",
    "1.2.840.10008.5.1.4.1.1.88.67",  # X-Ray Radiation Dose SR
}

_PII_TAGS_TO_CLEAR = (
    "PatientName",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "AccessionNumber",
    "StudyID",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
)


def _hash_patient_id(raw_patient_id: str, salt: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{salt}:{raw_patient_id}".encode("utf-8")).hexdigest()
    pseudo_id = f"SUBJ_{digest[:12].upper()}"
    return pseudo_id, digest


def _is_secondary_capture(ds: pydicom.Dataset) -> bool:
    sop_uid = str(getattr(ds, "SOPClassUID", "")).strip()
    if sop_uid in _BLOCKED_SOP_CLASSES:
        return True
    image_type = getattr(ds, "ImageType", None)
    if image_type is not None:
        tokens = {str(t).strip().upper() for t in image_type}
        if "SECONDARY" in tokens or "SCREEN SAVE" in tokens:
            return True
    return False


def _desensitize_dataset(ds: pydicom.Dataset, pseudo_id: str) -> pydicom.Dataset:
    ds_copy = ds.copy()
    ds_copy.remove_private_tags()
    for tag_name in _PII_TAGS_TO_CLEAR:
        if hasattr(ds_copy, tag_name):
            setattr(ds_copy, tag_name, "")
    ds_copy.PatientID = pseudo_id
    return ds_copy


def run_dicom_qc(
    batch_dir: str | Path,
    output_dir: str | Path,
    csv_path: str | Path | None = None,
    patient_id_col: str = "PatientID",
    group_col: str | None = None,
    existing_patient_hashes: set[str] | None = None,
    qc_rules: QCRules | None = None,
) -> ToolResult:
    """Scan a DICOM batch directory, perform deep desensitization, QC, and CSV alignment."""
    rules = qc_rules or QCRules()
    batch_path = Path(batch_dir)
    out_path = Path(output_dir)
    existing_hashes = existing_patient_hashes or set()

    if not batch_path.exists() or not batch_path.is_dir():
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message=f"输入目录不存在或不可访问: {batch_path}",
        )

    all_files = [p for p in batch_path.rglob("*") if p.is_file()]
    if not all_files:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_INPUT,
            message="输入目录为空，未发现任何文件。",
        )

    dicom_records: list[tuple[Path, pydicom.Dataset]] = []
    secondary_only_files: list[Path] = []
    non_ct_files: list[Path] = []

    for fpath in sorted(all_files):
        try:
            ds = pydicom.dcmread(str(fpath), force=False)
        except (InvalidDicomError, OSError):
            continue

        if _is_secondary_capture(ds):
            secondary_only_files.append(fpath)
            continue

        modality = str(getattr(ds, "Modality", "")).strip().upper()
        if modality != rules.require_modality.upper():
            non_ct_files.append(fpath)
            continue

        dicom_records.append((fpath, ds))

    if not dicom_records:
        if secondary_only_files and not non_ct_files:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_SECONDARY_SCREENSHOT_ONLY,
                message=f"仅检测到 {len(secondary_only_files)} 个二次截图/剂量报告文件（DERIVED\\SECONDARY），无有效原始 {rules.require_modality} 序列。",
            )
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NO_VALID_CT,
            message=f"未检测到有效的 {rules.require_modality} DICOM 序列（已过滤二次截图 {len(secondary_only_files)} 个）。",
        )

    # Group by (raw_patient_id, series_instance_uid)
    series_groups: dict[tuple[str, str], list[tuple[Path, pydicom.Dataset]]] = defaultdict(list)
    for fpath, ds in dicom_records:
        raw_pid = str(getattr(ds, "PatientID", "")).strip() or "UNKNOWN_PATIENT"
        series_uid = str(getattr(ds, "SeriesInstanceUID", "")).strip() or f"UNKNOWN_SERIES_{fpath.parent.name}"
        series_groups[(raw_pid, series_uid)].append((fpath, ds))

    clean_cases: list[CleanCase] = []
    excluded_cases: list[ExcludedCase] = []
    raw_pid_to_pseudo: dict[str, str] = {}
    duplicate_found = False
    warnings: list[str] = []

    if secondary_only_files:
        warnings.append(f"已自动过滤 {len(secondary_only_files)} 个含潜在烧录信息的二次截图/剂量报告文件。")

    out_path.mkdir(parents=True, exist_ok=True)

    effective_salt = rules.desensitize_salt.strip() or get_or_create_desensitize_salt()
    for (raw_pid, series_uid), items in series_groups.items():
        pseudo_id, p_hash = _hash_patient_id(raw_pid, effective_salt)
        sample_ds = items[0][1]
        manufacturer = str(getattr(sample_ds, "Manufacturer", "UNKNOWN")).strip() or "UNKNOWN"
        kernel = str(getattr(sample_ds, "ConvolutionKernel", "UNKNOWN")).strip() or "UNKNOWN"

        raw_thickness = getattr(sample_ds, "SliceThickness", None)
        thickness: float | None = None
        if raw_thickness is not None and str(raw_thickness).strip() != "":
            try:
                thickness = float(raw_thickness)
            except (TypeError, ValueError):
                thickness = None

        # Cross-batch duplicate patient check
        if p_hash in existing_hashes:
            duplicate_found = True
            excluded_cases.append(
                ExcludedCase(
                    pseudo_id=pseudo_id,
                    series_instance_uid=series_uid,
                    source_path=str(items[0][0].parent),
                    reason_code=ErrorCode.ERR_DUPLICATE_PATIENT_ACROSS_BATCH.value,
                    reason_detail="该患者已在同一研究队列的先前批次中导入，拦截以防患者级数据泄露。",
                )
            )
            continue

        if len(items) < rules.min_slices_per_series:
            excluded_cases.append(
                ExcludedCase(
                    pseudo_id=pseudo_id,
                    series_instance_uid=series_uid,
                    source_path=str(items[0][0].parent),
                    reason_code="ERR_INSUFFICIENT_SLICES",
                    reason_detail=f"序列切片数 {len(items)} 少于最小阈值 {rules.min_slices_per_series}。",
                )
            )
            continue

        if thickness is None:
            excluded_cases.append(
                ExcludedCase(
                    pseudo_id=pseudo_id,
                    series_instance_uid=series_uid,
                    source_path=str(items[0][0].parent),
                    reason_code="ERR_MISSING_SLICE_THICKNESS",
                    reason_detail="缺失 SliceThickness 元数据标签。",
                )
            )
            continue

        if thickness > rules.max_slice_thickness_mm:
            excluded_cases.append(
                ExcludedCase(
                    pseudo_id=pseudo_id,
                    series_instance_uid=series_uid,
                    source_path=str(items[0][0].parent),
                    reason_code="ERR_SLICE_THICKNESS_EXCEEDED",
                    reason_detail=f"层厚 {thickness}mm 超过阈值 {rules.max_slice_thickness_mm}mm。",
                )
            )
            continue

        # Write desensitized DICOM slices
        case_out_dir = out_path / pseudo_id / series_uid
        case_out_dir.mkdir(parents=True, exist_ok=True)
        for idx, (_, ds) in enumerate(items):
            clean_ds = _desensitize_dataset(ds, pseudo_id)
            clean_ds.save_as(str(case_out_dir / f"slice_{idx:04d}.dcm"), enforce_file_format=True)

        raw_pid_to_pseudo[raw_pid] = pseudo_id
        clean_cases.append(
            CleanCase(
                pseudo_id=pseudo_id,
                patient_hash=p_hash,
                series_instance_uid=series_uid,
                desensitized_dir=str(case_out_dir),
                modality=rules.require_modality.upper(),
                manufacturer=manufacturer,
                slice_thickness_mm=thickness,
                convolution_kernel=kernel,
                slice_count=len(items),
            )
        )

    # Batch Effect check across clean cases
    mfr_counts = Counter(c.manufacturer for c in clean_cases)
    kernel_counts = Counter(c.convolution_kernel for c in clean_cases)
    thickness_vals = [c.slice_thickness_mm for c in clean_cases if c.slice_thickness_mm is not None]
    thickness_dist = Counter(f"{t:.2f}mm" for t in thickness_vals)

    be_reasons: list[str] = []
    if len(mfr_counts) > 1:
        be_reasons.append(f"存在多厂商扫描仪混杂: {dict(mfr_counts)}")
    if thickness_vals and (max(thickness_vals) - min(thickness_vals) > rules.batch_effect_thickness_spread_mm):
        be_reasons.append(
            f"层厚差异跨度过大 ({min(thickness_vals):.2f}mm ~ {max(thickness_vals):.2f}mm)"
        )

    batch_effect_report = BatchEffectReport(
        is_high_risk=bool(be_reasons),
        manufacturers=dict(mfr_counts),
        slice_thickness_distribution=dict(thickness_dist),
        convolution_kernels=dict(kernel_counts),
        reasons=be_reasons,
    )

    # CSV alignment
    csv_report = CSVAlignmentReport(csv_provided=csv_path is not None, patient_id_col=patient_id_col, group_col=group_col)
    csv_error_code: ErrorCode | None = None
    csv_error_msg: str | None = None

    if csv_path is not None:
        csv_file = Path(csv_path)
        if not csv_file.exists():
            csv_error_code = ErrorCode.ERR_CSV_ID_MISMATCH
            csv_error_msg = f"临床 CSV 文件不存在: {csv_file}"
        else:
            df = pd.read_csv(csv_file)
            if patient_id_col not in df.columns:
                csv_error_code = ErrorCode.ERR_CSV_ID_MISMATCH
                csv_error_msg = f"CSV 缺少患者 ID 列 `{patient_id_col}`。"
            elif group_col is not None and group_col not in df.columns:
                csv_error_code = ErrorCode.ERR_MISSING_GROUP_LABEL
                csv_error_msg = f"CSV 缺少研究者指定的分组列 `{group_col}`。"
            else:
                df[patient_id_col] = df[patient_id_col].astype(str).str.strip()
                csv_pids = set(df[patient_id_col].tolist())
                matched_raw = [pid for pid in raw_pid_to_pseudo if pid in csv_pids]
                imaging_only = [pseudo for raw, pseudo in raw_pid_to_pseudo.items() if raw not in csv_pids]
                matched_pseudos = [raw_pid_to_pseudo[raw] for raw in matched_raw]
                csv_only_count = len(csv_pids - set(raw_pid_to_pseudo.keys()))

                group_counts: dict[str, int] = {}
                pseudo_to_group: dict[str, str] = {}
                if group_col is not None and matched_raw:
                    matched_df = df[df[patient_id_col].isin(matched_raw)]
                    if matched_df[group_col].isna().any():
                        csv_error_code = ErrorCode.ERR_MISSING_GROUP_LABEL
                        csv_error_msg = f"匹配病例中存在 `{group_col}` 分组标签缺失值。"
                    else:
                        group_counts = {str(k): int(v) for k, v in matched_df[group_col].value_counts().to_dict().items()}
                        for _, row in matched_df.iterrows():
                            raw_id = str(row[patient_id_col]).strip()
                            if raw_id in raw_pid_to_pseudo:
                                pseudo_to_group[raw_pid_to_pseudo[raw_id]] = str(row[group_col]).strip()

                csv_report = CSVAlignmentReport(
                    csv_provided=True,
                    patient_id_col=patient_id_col,
                    group_col=group_col,
                    matched_pseudo_ids=matched_pseudos,
                    imaging_only_pseudo_ids=imaging_only,
                    csv_only_count=csv_only_count,
                    group_counts=group_counts,
                    pseudo_to_group=pseudo_to_group,
                )

                if not matched_pseudos and csv_error_code is None:
                    csv_error_code = ErrorCode.ERR_CSV_ID_MISMATCH
                    csv_error_msg = "影像队列与临床 CSV 的 PatientID 交集为 0。"

    data: dict[str, Any] = {
        "clean_cases": [c.model_dump() for c in clean_cases],
        "excluded_cases": [e.model_dump() for e in excluded_cases],
        "batch_effect_report": batch_effect_report.model_dump(),
        "csv_alignment": csv_report.model_dump(),
    }

    # Priority error reporting for QC_RECOVERY HITL
    if duplicate_found:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_DUPLICATE_PATIENT_ACROSS_BATCH,
            message="检测到跨批次重复患者（已隔离），请研究者确认剔除策略以防患者级数据泄露。",
            data=data,
            warnings=warnings,
        )

    if csv_error_code is not None:
        return ToolResult(
            ok=False,
            error_code=csv_error_code,
            message=csv_error_msg or "临床 CSV 对齐失败。",
            data=data,
            warnings=warnings,
        )

    if not clean_cases:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NO_VALID_CT,
            message=f"所有序列均未通过质控（已剔除 {len(excluded_cases)} 例）。",
            data=data,
            warnings=warnings,
        )

    if batch_effect_report.is_high_risk and not rules.allow_batch_effect_override:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_BATCH_EFFECT_HIGH,
            message="检测到扫描仪或层厚混杂风险（Batch Effect），请研究者确认分层、重采样或剔除方案。",
            data=data,
            warnings=warnings,
        )

    return ToolResult(
        ok=True,
        error_code=None,
        message=f"质控通过：共 {len(clean_cases)} 例有效脱敏 CT 序列入组。",
        data=data,
        warnings=warnings,
    )
