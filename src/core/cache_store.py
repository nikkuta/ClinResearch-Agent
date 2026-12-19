"""SQLite (WAL) metadata/state persistence and Parquet feature cache store."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CacheStore:
    """Persistent store for Cohorts, Batches, Cases, ROIs, Stats Runs, Telemetry, and Parquet features."""

    def __init__(self, work_dir: str | Path) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.work_dir / "clinresearch.db"
        self.parquet_dir = self.work_dir / "features"
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cohorts (
                    cohort_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    model_version_lock TEXT,
                    report_stale INTEGER DEFAULT 0,
                    created_by_role TEXT NOT NULL,
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS batches (
                    batch_id TEXT PRIMARY KEY,
                    cohort_id TEXT NOT NULL,
                    batch_dir TEXT NOT NULL,
                    csv_path TEXT,
                    group_col TEXT,
                    batch_role TEXT NOT NULL DEFAULT 'INTERNAL_TRAIN',
                    center_code TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    qc_result_json TEXT DEFAULT '{}',
                    resumed_from_checkpoint INTEGER DEFAULT 0,
                    created_by_role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
                );

                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    cohort_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    pseudo_id TEXT NOT NULL,
                    patient_hash TEXT NOT NULL,
                    series_instance_uid TEXT NOT NULL,
                    desensitized_dir TEXT NOT NULL,
                    nifti_path TEXT,
                    manufacturer TEXT NOT NULL,
                    slice_thickness_mm REAL,
                    convolution_kernel TEXT NOT NULL,
                    slice_count INTEGER NOT NULL,
                    clinical_group TEXT,
                    imaging_status TEXT NOT NULL,
                    error_code TEXT,
                    error_message TEXT,
                    active INTEGER DEFAULT 1,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id),
                    FOREIGN KEY (batch_id) REFERENCES batches(batch_id)
                );

                CREATE TABLE IF NOT EXISTS rois (
                    roi_id TEXT PRIMARY KEY,
                    cohort_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    pseudo_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    source TEXT NOT NULL,
                    mask_path TEXT NOT NULL,
                    roi_mask_hash TEXT NOT NULL,
                    bbox_json TEXT DEFAULT '[]',
                    volume_mm3 REAL NOT NULL,
                    max_diameter_mm REAL NOT NULL,
                    mean_hu REAL NOT NULL,
                    lobe_label TEXT NOT NULL,
                    lobe_override INTEGER DEFAULT 0,
                    is_target_nodule INTEGER DEFAULT 0,
                    observer_id TEXT NOT NULL DEFAULT 'primary',
                    qa_flags_json TEXT DEFAULT '[]',
                    preview_png TEXT,
                    reviewed_by_role TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id),
                    FOREIGN KEY (batch_id) REFERENCES batches(batch_id)
                );

                CREATE TABLE IF NOT EXISTS stats_runs (
                    run_id TEXT PRIMARY KEY,
                    cohort_id TEXT NOT NULL,
                    filters_json TEXT DEFAULT '{}',
                    result_json TEXT NOT NULL,
                    force_override_json TEXT DEFAULT '{}',
                    audit_tags_json TEXT DEFAULT '[]',
                    stale INTEGER DEFAULT 0,
                    created_by_role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
                );

                CREATE TABLE IF NOT EXISTS icc_runs (
                    run_id TEXT PRIMARY KEY,
                    cohort_id TEXT NOT NULL,
                    observer_a TEXT NOT NULL,
                    observer_b TEXT NOT NULL,
                    icc_threshold REAL NOT NULL,
                    result_json TEXT NOT NULL,
                    created_by_role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
                );

                CREATE TABLE IF NOT EXISTS modeling_runs (
                    run_id TEXT PRIMARY KEY,
                    cohort_id TEXT NOT NULL,
                    config_json TEXT DEFAULT '{}',
                    result_json TEXT NOT NULL,
                    stale INTEGER DEFAULT 0,
                    created_by_role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
                );

                CREATE TABLE IF NOT EXISTS telemetry_events (
                    event_id TEXT PRIMARY KEY,
                    event_name TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    cohort_id TEXT,
                    batch_id TEXT,
                    operator_role TEXT NOT NULL,
                    payload_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS roi_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    roi_id TEXT NOT NULL,
                    cohort_id TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe additive migrations for pre-v1.2 SQLite databases
            batch_cols = {r["name"] for r in conn.execute("PRAGMA table_info(batches)").fetchall()}
            if "batch_role" not in batch_cols:
                conn.execute("ALTER TABLE batches ADD COLUMN batch_role TEXT NOT NULL DEFAULT 'INTERNAL_TRAIN'")
            if "center_code" not in batch_cols:
                conn.execute("ALTER TABLE batches ADD COLUMN center_code TEXT DEFAULT ''")
            roi_cols = {r["name"] for r in conn.execute("PRAGMA table_info(rois)").fetchall()}
            if "observer_id" not in roi_cols:
                conn.execute("ALTER TABLE rois ADD COLUMN observer_id TEXT NOT NULL DEFAULT 'primary'")
            case_cols = {r["name"] for r in conn.execute("PRAGMA table_info(cases)").fetchall()}
            if "lung_mask_path" not in case_cols:
                conn.execute("ALTER TABLE cases ADD COLUMN lung_mask_path TEXT")

    # --- Cohorts ---
    def create_cohort(
        self,
        *,
        name: str,
        description: str,
        status: str,
        created_by_role: str,
        cohort_id: str | None = None,
    ) -> dict[str, Any]:
        cid = cohort_id or f"COH_{uuid.uuid4().hex[:10].upper()}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cohorts (cohort_id, name, description, status, created_by_role, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, name, description, status, created_by_role, now, now),
            )
        return self.get_cohort(cid)  # type: ignore[return-value]

    def get_cohort(self, cohort_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM cohorts WHERE cohort_id = ?", (cohort_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["report_stale"] = bool(d["report_stale"])
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            return d

    def list_cohorts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM cohorts ORDER BY created_at DESC").fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["report_stale"] = bool(d["report_stale"])
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                out.append(d)
            return out

    def update_cohort(
        self,
        cohort_id: str,
        *,
        status: str | None = None,
        model_version_lock: str | None = ...,  # type: ignore[assignment]
        report_stale: bool | None = None,
        metadata_patch: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        existing = self.get_cohort(cohort_id)
        if not existing:
            raise KeyError(f"Cohort not found: {cohort_id}")
        new_status = status if status is not None else existing["status"]
        new_lock = existing["model_version_lock"] if model_version_lock is ... else model_version_lock
        new_stale = existing["report_stale"] if report_stale is None else report_stale
        meta = dict(existing["metadata"])
        if metadata_patch:
            meta.update(metadata_patch)
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE cohorts
                SET status = ?, model_version_lock = ?, report_stale = ?, metadata_json = ?, updated_at = ?
                WHERE cohort_id = ?
                """,
                (new_status, new_lock, int(new_stale), json.dumps(meta, ensure_ascii=False), now, cohort_id),
            )
            if report_stale is True:
                conn.execute("UPDATE stats_runs SET stale = 1 WHERE cohort_id = ?", (cohort_id,))
                conn.execute("UPDATE modeling_runs SET stale = 1 WHERE cohort_id = ?", (cohort_id,))
        return self.get_cohort(cohort_id)  # type: ignore[return-value]

    # --- Batches ---
    def create_batch(
        self,
        *,
        cohort_id: str,
        batch_dir: str,
        csv_path: str | None,
        group_col: str | None,
        status: str,
        created_by_role: str,
        batch_role: str = "INTERNAL_TRAIN",
        center_code: str = "",
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        bid = batch_id or f"BAT_{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO batches (
                    batch_id, cohort_id, batch_dir, csv_path, group_col, batch_role, center_code,
                    status, created_by_role, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (bid, cohort_id, batch_dir, csv_path, group_col, batch_role, center_code, status, created_by_role, now, now),
            )
        return self.get_batch(bid)  # type: ignore[return-value]

    def get_batch_role_map(self, cohort_id: str) -> dict[str, str]:
        return {b["batch_id"]: str(b.get("batch_role") or "INTERNAL_TRAIN") for b in self.list_batches(cohort_id)}

    def check_cross_role_patient_leakage(self, cohort_id: str) -> list[str]:
        """Return sorted list of patient_hash values appearing in BOTH INTERNAL_TRAIN and EXTERNAL_TEST batches."""
        role_map = self.get_batch_role_map(cohort_id)
        train_hashes: set[str] = set()
        ext_hashes: set[str] = set()
        for c in self.list_cases(cohort_id, active_only=True):
            r = role_map.get(c["batch_id"], "INTERNAL_TRAIN")
            if r == "EXTERNAL_TEST":
                ext_hashes.add(str(c["patient_hash"]))
            else:
                train_hashes.add(str(c["patient_hash"]))
        return sorted(train_hashes & ext_hashes)

    def get_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["resumed_from_checkpoint"] = bool(d["resumed_from_checkpoint"])
            d["qc_result"] = json.loads(d.pop("qc_result_json") or "{}")
            return d

    def list_batches(self, cohort_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM batches WHERE cohort_id = ? ORDER BY created_at ASC", (cohort_id,)
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["resumed_from_checkpoint"] = bool(d["resumed_from_checkpoint"])
                d["qc_result"] = json.loads(d.pop("qc_result_json") or "{}")
                out.append(d)
            return out

    def update_batch(
        self,
        batch_id: str,
        *,
        status: str | None = None,
        qc_result: dict[str, Any] | None = None,
        resumed_from_checkpoint: bool | None = None,
    ) -> dict[str, Any]:
        existing = self.get_batch(batch_id)
        if not existing:
            raise KeyError(f"Batch not found: {batch_id}")
        new_status = status if status is not None else existing["status"]
        new_qc = qc_result if qc_result is not None else existing["qc_result"]
        new_resumed = (
            existing["resumed_from_checkpoint"]
            if resumed_from_checkpoint is None
            else resumed_from_checkpoint
        )
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE batches
                SET status = ?, qc_result_json = ?, resumed_from_checkpoint = ?, updated_at = ?
                WHERE batch_id = ?
                """,
                (new_status, json.dumps(new_qc, ensure_ascii=False), int(new_resumed), now, batch_id),
            )
        return self.get_batch(batch_id)  # type: ignore[return-value]

    # --- Cases ---
    def upsert_case(
        self,
        *,
        cohort_id: str,
        batch_id: str,
        pseudo_id: str,
        patient_hash: str,
        series_instance_uid: str,
        desensitized_dir: str,
        manufacturer: str,
        slice_thickness_mm: float | None,
        convolution_kernel: str,
        slice_count: int,
        clinical_group: str | None = None,
        nifti_path: str | None = None,
        imaging_status: str = "PENDING",
        error_code: str | None = None,
        error_message: str | None = None,
        active: bool = True,
    ) -> str:
        case_id = f"{cohort_id}:{batch_id}:{pseudo_id}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cases (
                    case_id, cohort_id, batch_id, pseudo_id, patient_hash, series_instance_uid,
                    desensitized_dir, nifti_path, manufacturer, slice_thickness_mm, convolution_kernel,
                    slice_count, clinical_group, imaging_status, error_code, error_message, active, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    desensitized_dir=excluded.desensitized_dir,
                    nifti_path=COALESCE(excluded.nifti_path, cases.nifti_path),
                    clinical_group=COALESCE(excluded.clinical_group, cases.clinical_group),
                    imaging_status=excluded.imaging_status,
                    error_code=excluded.error_code,
                    error_message=excluded.error_message,
                    active=excluded.active,
                    updated_at=excluded.updated_at
                """,
                (
                    case_id,
                    cohort_id,
                    batch_id,
                    pseudo_id,
                    patient_hash,
                    series_instance_uid,
                    desensitized_dir,
                    nifti_path,
                    manufacturer,
                    slice_thickness_mm,
                    convolution_kernel,
                    slice_count,
                    clinical_group,
                    imaging_status,
                    error_code,
                    error_message,
                    int(active),
                    now,
                ),
            )
        return case_id

    def update_case_status(
        self,
        cohort_id: str,
        batch_id: str,
        pseudo_id: str,
        *,
        imaging_status: str | None = None,
        nifti_path: str | None = None,
        lung_mask_path: str | None = ...,  # type: ignore[assignment]
        error_code: str | None = ...,  # type: ignore[assignment]
        error_message: str | None = ...,  # type: ignore[assignment]
        active: bool | None = None,
    ) -> None:
        case_id = f"{cohort_id}:{batch_id}:{pseudo_id}"
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if not row:
                return
            d = dict(row)
            conn.execute(
                """
                UPDATE cases
                SET imaging_status = ?, nifti_path = ?, lung_mask_path = ?, error_code = ?, error_message = ?, active = ?, updated_at = ?
                WHERE case_id = ?
                """,
                (
                    imaging_status if imaging_status is not None else d["imaging_status"],
                    nifti_path if nifti_path is not None else d["nifti_path"],
                    d.get("lung_mask_path") if lung_mask_path is ... else lung_mask_path,
                    d["error_code"] if error_code is ... else error_code,
                    d["error_message"] if error_message is ... else error_message,
                    d["active"] if active is None else int(active),
                    _utc_now(),
                    case_id,
                ),
            )

    def list_cases(
        self,
        cohort_id: str,
        *,
        batch_id: str | None = None,
        active_only: bool = True,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM cases WHERE cohort_id = ?"
        params: list[Any] = [cohort_id]
        if batch_id is not None:
            query += " AND batch_id = ?"
            params.append(batch_id)
        if active_only:
            query += " AND active = 1"
        query += " ORDER BY pseudo_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["active"] = bool(d["active"])
                out.append(d)
            return out

    def get_existing_patient_hashes(self, cohort_id: str, *, exclude_batch_id: str | None = None) -> set[str]:
        query = "SELECT DISTINCT patient_hash FROM cases WHERE cohort_id = ? AND active = 1"
        params: list[Any] = [cohort_id]
        if exclude_batch_id is not None:
            query += " AND batch_id != ?"
            params.append(exclude_batch_id)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return {str(r["patient_hash"]) for r in rows}

    # --- ROIs ---
    def upsert_roi(
        self,
        *,
        roi_id: str,
        cohort_id: str,
        batch_id: str,
        pseudo_id: str,
        status: str,
        source: str,
        mask_path: str,
        roi_mask_hash: str,
        bbox: list[int],
        volume_mm3: float,
        max_diameter_mm: float,
        mean_hu: float,
        lobe_label: str,
        lobe_override: bool = False,
        is_target_nodule: bool = False,
        observer_id: str = "primary",
        qa_flags: list[str] | None = None,
        preview_png: str | None = None,
        reviewed_by_role: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            if is_target_nodule:
                conn.execute(
                    "UPDATE rois SET is_target_nodule = 0 WHERE cohort_id = ? AND pseudo_id = ? AND observer_id = ?",
                    (cohort_id, pseudo_id, observer_id),
                )
            conn.execute(
                """
                INSERT INTO rois (
                    roi_id, cohort_id, batch_id, pseudo_id, status, source, mask_path, roi_mask_hash,
                    bbox_json, volume_mm3, max_diameter_mm, mean_hu, lobe_label, lobe_override,
                    is_target_nodule, observer_id, qa_flags_json, preview_png, reviewed_by_role, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(roi_id) DO UPDATE SET
                    status=excluded.status,
                    source=excluded.source,
                    mask_path=excluded.mask_path,
                    roi_mask_hash=excluded.roi_mask_hash,
                    bbox_json=excluded.bbox_json,
                    volume_mm3=excluded.volume_mm3,
                    max_diameter_mm=excluded.max_diameter_mm,
                    mean_hu=excluded.mean_hu,
                    lobe_label=excluded.lobe_label,
                    lobe_override=excluded.lobe_override,
                    is_target_nodule=excluded.is_target_nodule,
                    observer_id=excluded.observer_id,
                    qa_flags_json=excluded.qa_flags_json,
                    preview_png=COALESCE(excluded.preview_png, rois.preview_png),
                    reviewed_by_role=COALESCE(excluded.reviewed_by_role, rois.reviewed_by_role),
                    updated_at=excluded.updated_at
                """,
                (
                    roi_id,
                    cohort_id,
                    batch_id,
                    pseudo_id,
                    status,
                    source,
                    mask_path,
                    roi_mask_hash,
                    json.dumps(bbox),
                    volume_mm3,
                    max_diameter_mm,
                    mean_hu,
                    lobe_label,
                    int(lobe_override),
                    int(is_target_nodule),
                    observer_id,
                    json.dumps(qa_flags or []),
                    preview_png,
                    reviewed_by_role,
                    now,
                ),
            )
        return self.get_roi(roi_id)  # type: ignore[return-value]

    def set_cohort_clinical_csv(
        self, cohort_id: str, *, csv_path: str, patient_id_col: str = "PatientID", group_col: str | None = None
    ) -> dict[str, Any]:
        return self.update_cohort(
            cohort_id,
            metadata_patch={
                "cohort_csv_path": csv_path,
                "cohort_patient_id_col": patient_id_col,
                "cohort_group_col": group_col,
            },
        )

    def get_roi(self, roi_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM rois WHERE roi_id = ?", (roi_id,)).fetchone()
            if not row:
                return None
            return self._parse_roi_row(row)

    def list_rois(
        self,
        cohort_id: str,
        *,
        batch_id: str | None = None,
        pseudo_id: str | None = None,
        status: str | None = None,
        observer_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM rois WHERE cohort_id = ?"
        params: list[Any] = [cohort_id]
        if batch_id is not None:
            query += " AND batch_id = ?"
            params.append(batch_id)
        if pseudo_id is not None:
            query += " AND pseudo_id = ?"
            params.append(pseudo_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if observer_id is not None:
            query += " AND observer_id = ?"
            params.append(observer_id)
        query += " ORDER BY pseudo_id ASC, roi_id ASC"
        with self._connect() as conn:
            return [self._parse_roi_row(r) for r in conn.execute(query, params).fetchall()]

    @staticmethod
    def _parse_roi_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["lobe_override"] = bool(d["lobe_override"])
        d["is_target_nodule"] = bool(d.get("is_target_nodule", 0))
        d["observer_id"] = str(d.get("observer_id") or "primary")
        d["bbox"] = json.loads(d.pop("bbox_json") or "[]")
        d["qa_flags"] = json.loads(d.pop("qa_flags_json") or "[]")
        return d

    def push_roi_snapshot(self, roi_id: str, *, max_history: int = 10) -> bool:
        """Persist current ROI state as an undo snapshot before overwriting."""
        current = self.get_roi(roi_id)
        if not current:
            return False
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO roi_snapshots (roi_id, cohort_id, snapshot_json, created_at) VALUES (?, ?, ?, ?)",
                (roi_id, current["cohort_id"], json.dumps(current, ensure_ascii=False), now),
            )
            # Prune older snapshots beyond max_history
            conn.execute(
                """
                DELETE FROM roi_snapshots
                WHERE roi_id = ? AND snapshot_id NOT IN (
                    SELECT snapshot_id FROM roi_snapshots
                    WHERE roi_id = ?
                    ORDER BY snapshot_id DESC
                    LIMIT ?
                )
                """,
                (roi_id, roi_id, int(max_history)),
            )
        return True

    def count_roi_snapshots(self, roi_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM roi_snapshots WHERE roi_id = ?", (roi_id,)).fetchone()
            return int(row["cnt"]) if row else 0

    def pop_roi_snapshot(self, roi_id: str) -> dict[str, Any] | None:
        """Pop the most recent snapshot for roi_id and restore it into the rois table."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT snapshot_id, snapshot_json FROM roi_snapshots WHERE roi_id = ? ORDER BY snapshot_id DESC LIMIT 1",
                (roi_id,),
            ).fetchone()
            if not row:
                return None
            snap_id = int(row["snapshot_id"])
            snap = json.loads(row["snapshot_json"])
            conn.execute("DELETE FROM roi_snapshots WHERE snapshot_id = ?", (snap_id,))
        return snap

    # --- Stats Runs ---
    def save_stats_run(
        self,
        *,
        cohort_id: str,
        filters: dict[str, Any],
        result: dict[str, Any],
        force_override: dict[str, Any],
        audit_tags: list[str],
        created_by_role: str,
    ) -> dict[str, Any]:
        run_id = f"STAT_{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO stats_runs (
                    run_id, cohort_id, filters_json, result_json, force_override_json,
                    audit_tags_json, stale, created_by_role, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    run_id,
                    cohort_id,
                    json.dumps(filters, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    json.dumps(force_override, ensure_ascii=False),
                    json.dumps(audit_tags, ensure_ascii=False),
                    created_by_role,
                    now,
                ),
            )
            conn.execute("UPDATE cohorts SET report_stale = 0, updated_at = ? WHERE cohort_id = ?", (now, cohort_id))
        return self.get_latest_stats_run(cohort_id)  # type: ignore[return-value]

    def get_latest_stats_run(self, cohort_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM stats_runs WHERE cohort_id = ? ORDER BY created_at DESC LIMIT 1",
                (cohort_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["stale"] = bool(d["stale"])
            d["filters"] = json.loads(d.pop("filters_json") or "{}")
            d["result"] = json.loads(d.pop("result_json") or "{}")
            d["force_override"] = json.loads(d.pop("force_override_json") or "{}")
            d["audit_tags"] = json.loads(d.pop("audit_tags_json") or "[]")
            return d

    # --- ICC Runs (v1.2) ---
    def save_icc_run(
        self,
        *,
        cohort_id: str,
        observer_a: str,
        observer_b: str,
        icc_threshold: float,
        result: dict[str, Any],
        created_by_role: str,
    ) -> dict[str, Any]:
        run_id = f"ICC_{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO icc_runs (
                    run_id, cohort_id, observer_a, observer_b, icc_threshold, result_json, created_by_role, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    cohort_id,
                    observer_a,
                    observer_b,
                    float(icc_threshold),
                    json.dumps(result, ensure_ascii=False),
                    created_by_role,
                    now,
                ),
            )
        return self.get_latest_icc_run(cohort_id)  # type: ignore[return-value]

    def get_latest_icc_run(self, cohort_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM icc_runs WHERE cohort_id = ? ORDER BY created_at DESC LIMIT 1",
                (cohort_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["result"] = json.loads(d.pop("result_json") or "{}")
            return d

    # --- Modeling Runs (v1.2) ---
    def save_modeling_run(
        self,
        *,
        cohort_id: str,
        config: dict[str, Any],
        result: dict[str, Any],
        created_by_role: str,
    ) -> dict[str, Any]:
        run_id = f"MOD_{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO modeling_runs (
                    run_id, cohort_id, config_json, result_json, stale, created_by_role, created_at
                ) VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    run_id,
                    cohort_id,
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    created_by_role,
                    now,
                ),
            )
        return self.get_latest_modeling_run(cohort_id)  # type: ignore[return-value]

    def get_latest_modeling_run(self, cohort_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM modeling_runs WHERE cohort_id = ? ORDER BY created_at DESC LIMIT 1",
                (cohort_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["stale"] = bool(d["stale"])
            d["config"] = json.loads(d.pop("config_json") or "{}")
            d["result"] = json.loads(d.pop("result_json") or "{}")
            return d

    # --- Telemetry Events (Zero PII) ---
    def record_event(
        self,
        *,
        event_name: str,
        operator_role: str,
        cohort_id: str | None = None,
        batch_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> str:
        eid = uuid.uuid4().hex
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_events (event_id, event_name, timestamp, cohort_id, batch_id, operator_role, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    event_name,
                    now,
                    cohort_id,
                    batch_id,
                    operator_role,
                    json.dumps(payload or {}, ensure_ascii=False),
                ),
            )
        return eid

    def list_events(self, cohort_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM telemetry_events"
        params: list[Any] = []
        if cohort_id is not None:
            query += " WHERE cohort_id = ?"
            params.append(cohort_id)
        query += " ORDER BY timestamp ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
                out.append(d)
            return out

    # --- Parquet Feature Cache ---
    def feature_parquet_path(self, cohort_id: str) -> Path:
        return self.parquet_dir / f"{cohort_id}_features.parquet"

    def load_features(self, cohort_id: str) -> pd.DataFrame:
        path = self.feature_parquet_path(cohort_id)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    def get_cached_keys(self, cohort_id: str) -> set[str]:
        df = self.load_features(cohort_id)
        if df.empty or "cache_key" not in df.columns:
            return set()
        if "active" in df.columns:
            df = df[df["active"] == True]  # noqa: E712
        return set(df["cache_key"].astype(str).tolist())

    def upsert_features(self, cohort_id: str, new_df: pd.DataFrame) -> Path:
        path = self.feature_parquet_path(cohort_id)
        if new_df.empty:
            return path
        if "active" not in new_df.columns:
            new_df = new_df.copy()
            new_df["active"] = True
        existing = self.load_features(cohort_id)
        if existing.empty:
            merged = new_df
        else:
            # Replace rows sharing the same pseudo_id + roi_id or cache_key
            if "roi_id" in existing.columns and "roi_id" in new_df.columns:
                drop_rois = set(new_df["roi_id"].astype(str).tolist())
                existing = existing[~existing["roi_id"].astype(str).isin(drop_rois)]
            elif "cache_key" in existing.columns and "cache_key" in new_df.columns:
                drop_keys = set(new_df["cache_key"].astype(str).tolist())
                existing = existing[~existing["cache_key"].astype(str).isin(drop_keys)]
            merged = pd.concat([existing, new_df], ignore_index=True)
        merged.to_parquet(path, index=False)
        return path

    def deactivate_case_features(self, cohort_id: str, pseudo_id: str) -> None:
        path = self.feature_parquet_path(cohort_id)
        if not path.exists():
            return
        df = pd.read_parquet(path)
        if df.empty or "pseudo_id" not in df.columns:
            return
        if "active" not in df.columns:
            df["active"] = True
        df.loc[df["pseudo_id"] == pseudo_id, "active"] = False
        df.to_parquet(path, index=False)
