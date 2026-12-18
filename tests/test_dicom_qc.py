"""Unit tests for deterministic DICOM deep desensitization, QC, Batch Effect, and CSV alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from src.core.contracts import ErrorCode, QCRules
from src.tools.dicom_qc import run_dicom_qc


def _create_synthetic_dicom(
    path: Path,
    *,
    patient_id: str,
    patient_name: str = "Zhang^San",
    series_uid: str | None = None,
    modality: str = "CT",
    manufacturer: str = "SIEMENS",
    slice_thickness: float = 1.0,
    kernel: str = "B50f",
    image_type: list[str] | None = None,
    sop_class_uid: str = "1.2.840.10008.5.1.4.1.1.2",  # CT Image Storage
    add_private_tag: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class_uid
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = sop_class_uid
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.PatientID = patient_id
    ds.PatientName = patient_name
    ds.PatientBirthDate = "19750101"
    ds.InstitutionName = "Test Hospital"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = series_uid or generate_uid()
    ds.Modality = modality
    ds.Manufacturer = manufacturer
    ds.SliceThickness = slice_thickness
    ds.ConvolutionKernel = kernel
    ds.ImageType = image_type or ["ORIGINAL", "PRIMARY", "AXIAL"]

    ds.Rows = 16
    ds.Columns = 16
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.PixelData = np.zeros((16, 16), dtype=np.int16).tobytes()

    if add_private_tag:
        ds.add_new((0x0011, 0x0010), "LO", "PRIVATE_CREATOR")
        ds.add_new((0x0011, 0x1001), "LO", "SECRET_HOSPITAL_DATA")

    ds.save_as(str(path), enforce_file_format=True)


def test_normal_ct_desensitization_and_csv_alignment(tmp_path: Path) -> None:
    batch_dir = tmp_path / "batch1"
    out_dir = tmp_path / "out1"
    s_uid_1 = generate_uid()
    s_uid_2 = generate_uid()

    for i in range(4):
        _create_synthetic_dicom(
            batch_dir / "p1" / f"s{i}.dcm",
            patient_id="PAT_001",
            series_uid=s_uid_1,
            manufacturer="SIEMENS",
            slice_thickness=1.0,
        )
        _create_synthetic_dicom(
            batch_dir / "p2" / f"s{i}.dcm",
            patient_id="PAT_002",
            series_uid=s_uid_2,
            manufacturer="SIEMENS",
            slice_thickness=1.0,
        )

    csv_path = tmp_path / "clinical.csv"
    csv_path.write_text("PatientID,Group,Age\nPAT_001,A,62\nPAT_002,B,58\n", encoding="utf-8")

    res = run_dicom_qc(
        batch_dir=batch_dir,
        output_dir=out_dir,
        csv_path=csv_path,
        group_col="Group",
        qc_rules=QCRules(min_slices_per_series=3),
    )

    assert res.ok is True
    assert res.error_code is None
    assert len(res.data["clean_cases"]) == 2
    assert res.data["csv_alignment"]["group_counts"] == {"A": 1, "B": 1}

    # Verify deep desensitization on output DICOM
    first_out_dcm = next(Path(res.data["clean_cases"][0]["desensitized_dir"]).glob("*.dcm"))
    out_ds = pydicom.dcmread(str(first_out_dcm))
    assert str(out_ds.PatientID).startswith("SUBJ_")
    assert str(out_ds.PatientName) == ""
    assert str(out_ds.PatientBirthDate) == ""
    assert str(out_ds.InstitutionName) == ""
    assert (0x0011, 0x1001) not in out_ds


def test_secondary_screenshot_filtered_and_only_secondary_blocked(tmp_path: Path) -> None:
    batch_dir = tmp_path / "sec_only"
    out_dir = tmp_path / "out_sec"
    _create_synthetic_dicom(
        batch_dir / "sc.dcm",
        patient_id="PAT_003",
        image_type=["DERIVED", "SECONDARY"],
        sop_class_uid="1.2.840.10008.5.1.4.1.1.7",
    )

    res = run_dicom_qc(batch_dir=batch_dir, output_dir=out_dir, qc_rules=QCRules(min_slices_per_series=1))
    assert res.ok is False
    assert res.error_code == ErrorCode.ERR_SECONDARY_SCREENSHOT_ONLY


def test_batch_effect_and_cross_batch_duplicate_detected(tmp_path: Path) -> None:
    batch_dir = tmp_path / "mixed"
    out_dir = tmp_path / "out_mixed"
    s_uid_1 = generate_uid()
    s_uid_2 = generate_uid()

    for i in range(3):
        _create_synthetic_dicom(
            batch_dir / "p1" / f"s{i}.dcm",
            patient_id="PAT_010",
            series_uid=s_uid_1,
            manufacturer="SIEMENS",
            slice_thickness=1.0,
        )
        _create_synthetic_dicom(
            batch_dir / "p2" / f"s{i}.dcm",
            patient_id="PAT_011",
            series_uid=s_uid_2,
            manufacturer="GE",
            slice_thickness=2.8,
        )

    res = run_dicom_qc(batch_dir=batch_dir, output_dir=out_dir, qc_rules=QCRules(min_slices_per_series=3))
    assert res.ok is False
    assert res.error_code == ErrorCode.ERR_BATCH_EFFECT_HIGH
    assert res.data["batch_effect_report"]["is_high_risk"] is True

    # Cross-batch duplicate patient check
    existing_hashes = {res.data["clean_cases"][0]["patient_hash"]}
    dup_res = run_dicom_qc(
        batch_dir=batch_dir,
        output_dir=tmp_path / "out_dup",
        existing_patient_hashes=existing_hashes,
        qc_rules=QCRules(min_slices_per_series=3),
    )
    assert dup_res.ok is False
    assert dup_res.error_code == ErrorCode.ERR_DUPLICATE_PATIENT_ACROSS_BATCH


def test_empty_dir_and_missing_csv_group_col(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    res_empty = run_dicom_qc(batch_dir=empty_dir, output_dir=tmp_path / "out_e")
    assert res_empty.ok is False
    assert res_empty.error_code == ErrorCode.ERR_EMPTY_INPUT

    batch_dir = tmp_path / "valid"
    s_uid = generate_uid()
    for i in range(3):
        _create_synthetic_dicom(batch_dir / f"s{i}.dcm", patient_id="PAT_020", series_uid=s_uid)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("PatientID,Age\nPAT_020,55\n", encoding="utf-8")

    res_csv = run_dicom_qc(
        batch_dir=batch_dir,
        output_dir=tmp_path / "out_c",
        csv_path=bad_csv,
        group_col="Group",
        qc_rules=QCRules(min_slices_per_series=3),
    )
    assert res_csv.ok is False
    assert res_csv.error_code == ErrorCode.ERR_MISSING_GROUP_LABEL
