"""Cohort 1:N Batch persistent state machine with RBAC, HITL gates, rollback, and crash recovery."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from src.core.cache_store import CacheStore
from src.core.contracts import (
    BatchEffectReport,
    BatchRole,
    BatchStatus,
    CaseImagingStatus,
    CohortStatus,
    ErrorCode,
    QCRules,
    ROIStatus,
    ToolResult,
    UserRole,
)
from src.tools.dicom_qc import run_dicom_qc


class CohortStateMachine:
    """Deterministic state machine coordinating M1-M6 transitions and cross-module rollback rules."""

    def __init__(self, store: CacheStore) -> None:
        self.store = store

    def _require_pi(self, role: UserRole | str, action: str, cohort_id: str | None = None, batch_id: str | None = None) -> ToolResult | None:
        role_val = UserRole(role)
        if role_val != UserRole.PI:
            self.store.record_event(
                event_name="permission_denied",
                operator_role=role_val.value,
                cohort_id=cohort_id,
                batch_id=batch_id,
                payload={"attempted_action": action, "required_role": UserRole.PI.value},
            )
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_PERMISSION_DENIED,
                message=f"当前角色（{role_val.value}）无权执行「{action}」，请切换为主研究者（PI）审核确认。",
            )
        return None

    def create_cohort(
        self,
        *,
        name: str,
        description: str = "",
        role: UserRole | str = UserRole.PI,
    ) -> ToolResult:
        clean_name = name.strip()
        if len(clean_name) < 2 or len(clean_name) > 80:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_EMPTY_INPUT,
                message="队列名称长度须在 2~80 个字符之间。",
            )
        role_val = UserRole(role)
        cohort = self.store.create_cohort(
            name=clean_name,
            description=description.strip(),
            status=CohortStatus.COHORT_INIT.value,
            created_by_role=role_val.value,
        )
        self.store.record_event(
            event_name="cohort_created",
            operator_role=role_val.value,
            cohort_id=cohort["cohort_id"],
            payload={"study_name_len": len(clean_name)},
        )
        return ToolResult(ok=True, message="研究队列创建成功。", data={"cohort": cohort})

    def ingest_and_qc_batch(
        self,
        *,
        cohort_id: str,
        batch_dir: str | Path,
        output_base_dir: str | Path,
        csv_path: str | Path | None = None,
        patient_id_col: str = "PatientID",
        group_col: str | None = None,
        qc_rules: QCRules | None = None,
        role: UserRole | str = UserRole.ASSISTANT,
        batch_role: BatchRole | str = BatchRole.INTERNAL_TRAIN,
        center_code: str = "",
    ) -> ToolResult:
        cohort = self.store.get_cohort(cohort_id)
        if not cohort:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_EMPTY_INPUT,
                message=f"研究队列不存在: {cohort_id}",
            )
        meta = cohort.get("metadata", {})
        eff_csv = csv_path or meta.get("cohort_csv_path")
        eff_pid_col = patient_id_col or meta.get("cohort_patient_id_col") or "PatientID"
        eff_group_col = group_col if group_col is not None else meta.get("cohort_group_col")
        b_role = BatchRole(batch_role)

        role_val = UserRole(role)
        batch = self.store.create_batch(
            cohort_id=cohort_id,
            batch_dir=str(batch_dir),
            csv_path=str(eff_csv) if eff_csv else None,
            group_col=eff_group_col,
            status=BatchStatus.QC_RUNNING.value,
            created_by_role=role_val.value,
            batch_role=b_role.value,
            center_code=center_code.strip(),
        )
        batch_id = batch["batch_id"]
        self.store.update_cohort(cohort_id, status=CohortStatus.QC_AND_ALIGN.value)
        self.store.record_event(
            event_name="batch_ingested",
            operator_role=role_val.value,
            cohort_id=cohort_id,
            batch_id=batch_id,
            payload={"csv_provided": eff_csv is not None, "batch_role": b_role.value, "center_code": center_code.strip()},
        )

        # Separate same-role duplicate check vs strict cross-role leakage check
        role_map = self.store.get_batch_role_map(cohort_id)
        opposite_role_hashes: set[str] = set()
        same_role_hashes: set[str] = set()
        for c in self.store.list_cases(cohort_id, active_only=True):
            if c["batch_id"] == batch_id:
                continue
            r = role_map.get(c["batch_id"], BatchRole.INTERNAL_TRAIN.value)
            if r != b_role.value:
                opposite_role_hashes.add(str(c["patient_hash"]))
            else:
                same_role_hashes.add(str(c["patient_hash"]))

        out_dir = Path(output_base_dir) / cohort_id / batch_id / "desensitized"

        qc_res = run_dicom_qc(
            batch_dir=batch_dir,
            output_dir=out_dir,
            csv_path=eff_csv,
            patient_id_col=eff_pid_col,
            group_col=eff_group_col,
            existing_patient_hashes=same_role_hashes,
            qc_rules=qc_rules,
        )

        # Strict v1.2 anti-leakage check: reject if ANY case overlaps between INTERNAL_TRAIN and EXTERNAL_TEST
        leaked_cases = [
            c for c in qc_res.data.get("clean_cases", []) if str(c["patient_hash"]) in opposite_role_hashes
        ]
        if leaked_cases:
            leaked_ids = [c["pseudo_id"] for c in leaked_cases]
            self.store.update_batch(
                batch_id,
                status=BatchStatus.QC_BLOCKED.value,
                qc_result={
                    "ok": False,
                    "error_code": ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED.value,
                    "leaked_pseudo_ids": leaked_ids,
                },
            )
            self.store.update_cohort(cohort_id, status=CohortStatus.QC_RECOVERY.value)
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED,
                message=(
                    f"检测到 {len(leaked_ids)} 例患者同时存在于 INTERNAL_TRAIN 与 EXTERNAL_TEST 批次（{leaked_ids[:5]}），"
                    "为防止外部验证集数据泄露已强制阻断导入。"
                ),
                data={"batch_id": batch_id, "batch_role": b_role.value, "leaked_pseudo_ids": leaked_ids},
            )

        # Persist clean cases discovered in this batch
        csv_align = qc_res.data.get("csv_alignment", {})
        pseudo_to_group = csv_align.get("pseudo_to_group", {})
        for c in qc_res.data.get("clean_cases", []):
            self.store.upsert_case(
                cohort_id=cohort_id,
                batch_id=batch_id,
                pseudo_id=c["pseudo_id"],
                patient_hash=c["patient_hash"],
                series_instance_uid=c["series_instance_uid"],
                desensitized_dir=c["desensitized_dir"],
                manufacturer=c["manufacturer"],
                slice_thickness_mm=c["slice_thickness_mm"],
                convolution_kernel=c["convolution_kernel"],
                slice_count=c["slice_count"],
                clinical_group=pseudo_to_group.get(c["pseudo_id"]) or c.get("clinical_group"),
                imaging_status=CaseImagingStatus.PENDING.value,
            )

        if qc_res.ok:
            self.store.update_batch(batch_id, status=BatchStatus.QC_PASSED.value, qc_result=qc_res.model_dump())
            self.store.update_cohort(cohort_id, status=CohortStatus.PLAN_AND_MODEL_CONFIRM.value)
        else:
            self.store.update_batch(batch_id, status=BatchStatus.QC_BLOCKED.value, qc_result=qc_res.model_dump())
            self.store.update_cohort(cohort_id, status=CohortStatus.QC_RECOVERY.value)

        self.store.record_event(
            event_name="qc_completed",
            operator_role=role_val.value,
            cohort_id=cohort_id,
            batch_id=batch_id,
            payload={
                "ok": qc_res.ok,
                "batch_role": b_role.value,
                "error_code": qc_res.error_code.value if qc_res.error_code else None,
                "clean_count": len(qc_res.data.get("clean_cases", [])),
                "excluded_count": len(qc_res.data.get("excluded_cases", [])),
                "batch_effect_high": qc_res.data.get("batch_effect_report", {}).get("is_high_risk", False),
            },
        )
        return ToolResult(
            ok=qc_res.ok,
            error_code=qc_res.error_code,
            message=qc_res.message,
            data={"batch_id": batch_id, "batch_role": b_role.value, **qc_res.data},
            warnings=qc_res.warnings,
        )

    def confirm_qc_recovery(
        self,
        *,
        cohort_id: str,
        batch_id: str,
        role: UserRole | str,
        action_type: str,  # "override_batch_effect" | "exclude_duplicates" | "recheck"
        reason: str = "",
        output_base_dir: str | Path,
        qc_rules: QCRules | None = None,
    ) -> ToolResult:
        """HITL-1: Only PI can finalize QC recovery or override high-risk Batch Effect."""
        denied = self._require_pi(role, "确认 HITL-1 质控修复放行", cohort_id=cohort_id, batch_id=batch_id)
        if denied:
            return denied

        batch = self.store.get_batch(batch_id)
        if not batch or batch["cohort_id"] != cohort_id:
            return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message="批次不存在。")

        rules = qc_rules.model_copy() if qc_rules else QCRules()
        if action_type == "override_batch_effect":
            if not reason.strip():
                return ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_BATCH_EFFECT_HIGH,
                    message="批准高风险 Batch Effect 例外放行必须填写科研说明理由。",
                )
            rules.allow_batch_effect_override = True

        cohort = self.store.get_cohort(cohort_id) or {}
        meta = cohort.get("metadata", {})
        b_role = str(batch.get("batch_role") or BatchRole.INTERNAL_TRAIN.value)
        eff_pid_col = meta.get("cohort_patient_id_col") or "PatientID"

        role_map = self.store.get_batch_role_map(cohort_id)
        opposite_role_hashes: set[str] = set()
        same_role_hashes: set[str] = set()
        for c in self.store.list_cases(cohort_id, active_only=True):
            if c["batch_id"] == batch_id:
                continue
            r = role_map.get(c["batch_id"], BatchRole.INTERNAL_TRAIN.value)
            if r != b_role:
                opposite_role_hashes.add(str(c["patient_hash"]))
            else:
                same_role_hashes.add(str(c["patient_hash"]))

        out_dir = Path(output_base_dir) / cohort_id / batch_id / "desensitized"
        qc_res = run_dicom_qc(
            batch_dir=batch["batch_dir"],
            output_dir=out_dir,
            csv_path=batch["csv_path"],
            patient_id_col=eff_pid_col,
            group_col=batch["group_col"],
            existing_patient_hashes=same_role_hashes,
            qc_rules=rules,
        )

        # Strict v1.2 anti-leakage check cannot be bypassed by confirm_qc_recovery
        leaked_cases = [
            c for c in qc_res.data.get("clean_cases", []) if str(c["patient_hash"]) in opposite_role_hashes
        ]
        if leaked_cases:
            leaked_ids = [c["pseudo_id"] for c in leaked_cases]
            self.store.update_batch(
                batch_id,
                status=BatchStatus.QC_BLOCKED.value,
                qc_result={
                    "ok": False,
                    "error_code": ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED.value,
                    "leaked_pseudo_ids": leaked_ids,
                },
            )
            self.store.update_cohort(cohort_id, status=CohortStatus.QC_RECOVERY.value)
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_PATIENT_LEAKAGE_DETECTED,
                message=(
                    f"检测到 {len(leaked_ids)} 例患者同时存在于 INTERNAL_TRAIN 与 EXTERNAL_TEST 批次（{leaked_ids[:5]}），"
                    "为防止外部验证集数据泄露已强制阻断放行。"
                ),
                data={"batch_id": batch_id, "batch_role": b_role, "leaked_pseudo_ids": leaked_ids},
            )

        # If action_type is exclude_duplicates and clean_cases exist, allow proceeding after same-role duplicates were isolated
        if (
            not qc_res.ok
            and qc_res.error_code == ErrorCode.ERR_DUPLICATE_PATIENT_ACROSS_BATCH
            and action_type == "exclude_duplicates"
            and len(qc_res.data.get("clean_cases", [])) > 0
        ):
            qc_res = ToolResult(
                ok=True,
                error_code=None,
                message=f"PI 已确认隔离同角色跨批次重复患者，剩余 {len(qc_res.data['clean_cases'])} 例有效序列放行。",
                data=qc_res.data,
                warnings=qc_res.warnings + ["已按 PI 指令隔离同角色跨批次重复患者。"],
            )

        # Persist clean cases after QC recovery recheck
        csv_align = qc_res.data.get("csv_alignment", {})
        pseudo_to_group = csv_align.get("pseudo_to_group", {})
        for c in qc_res.data.get("clean_cases", []):
            self.store.upsert_case(
                cohort_id=cohort_id,
                batch_id=batch_id,
                pseudo_id=c["pseudo_id"],
                patient_hash=c["patient_hash"],
                series_instance_uid=c["series_instance_uid"],
                desensitized_dir=c["desensitized_dir"],
                manufacturer=c["manufacturer"],
                slice_thickness_mm=c["slice_thickness_mm"],
                convolution_kernel=c["convolution_kernel"],
                slice_count=c["slice_count"],
                clinical_group=pseudo_to_group.get(c["pseudo_id"]) or c.get("clinical_group"),
                imaging_status=CaseImagingStatus.PENDING.value,
            )

        if qc_res.ok:
            self.store.update_batch(batch_id, status=BatchStatus.QC_PASSED.value, qc_result=qc_res.model_dump())
            self.store.update_cohort(
                cohort_id,
                status=CohortStatus.PLAN_AND_MODEL_CONFIRM.value,
                metadata_patch={
                    "batch_effect_override_by_pi": action_type == "override_batch_effect",
                    "batch_effect_override_reason": reason.strip(),
                },
            )
        else:
            self.store.update_batch(batch_id, status=BatchStatus.QC_BLOCKED.value, qc_result=qc_res.model_dump())
            self.store.update_cohort(cohort_id, status=CohortStatus.QC_RECOVERY.value)

        self.store.record_event(
            event_name="qc_hitl_confirmed",
            operator_role=UserRole.PI.value,
            cohort_id=cohort_id,
            batch_id=batch_id,
            payload={"action_type": action_type, "reason_provided": bool(reason.strip()), "ok": qc_res.ok},
        )
        return qc_res

    def lock_model_version(
        self,
        *,
        cohort_id: str,
        model_version_lock: str,
        role: UserRole | str,
    ) -> ToolResult:
        denied = self._require_pi(role, "锁定队列级模型版本", cohort_id=cohort_id)
        if denied:
            return denied
        cohort = self.store.get_cohort(cohort_id)
        if not cohort:
            return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message="队列不存在。")
        existing_lock = cohort.get("model_version_lock")
        if existing_lock and existing_lock != model_version_lock:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_MODEL_VERSION_CONFLICT,
                message=f"当前队列已锁定影像模型版本 `{existing_lock}`，禁止直接混用 `{model_version_lock}`。请先显式解锁。",
            )
        updated = self.store.update_cohort(cohort_id, model_version_lock=model_version_lock)
        return ToolResult(ok=True, message=f"已锁定队列模型版本 `{model_version_lock}`。", data={"cohort": updated})

    def unlock_model_version(
        self,
        *,
        cohort_id: str,
        role: UserRole | str,
        confirmed: bool = False,
    ) -> ToolResult:
        denied = self._require_pi(role, "解锁队列级模型版本", cohort_id=cohort_id)
        if denied:
            return denied
        if not confirmed:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_MODEL_VERSION_CONFLICT,
                message="解锁模型版本锁需勾选二次确认（已有特征缓存将失效）。",
            )
        updated = self.store.update_cohort(
            cohort_id,
            model_version_lock=None,
            status=CohortStatus.PLAN_AND_MODEL_CONFIRM.value,
            report_stale=True,
        )
        return ToolResult(
            ok=True,
            message="已解锁模型版本锁，历史统计报告已标记为 STALE，请重新确认模型并执行推理。",
            data={"cohort": updated},
        )

    def recover_interrupted_tasks(self, cohort_id: str) -> ToolResult:
        """Crash/restart recovery: convert IMAGING_RUNNING to INTERRUPTED/PENDING_RESUME without losing cached cases."""
        batches = self.store.list_batches(cohort_id)
        recovered_batches: list[str] = []
        recovered_cases = 0
        for b in batches:
            if b["status"] == BatchStatus.IMAGING_RUNNING.value:
                self.store.update_batch(b["batch_id"], status=BatchStatus.INTERRUPTED.value)
                recovered_batches.append(b["batch_id"])
            for c in self.store.list_cases(cohort_id, batch_id=b["batch_id"]):
                if c["imaging_status"] in (
                    CaseImagingStatus.IMAGING_RUNNING.value,
                    CaseImagingStatus.PENDING.value,
                ) and b["status"] in (BatchStatus.IMAGING_RUNNING.value, BatchStatus.INTERRUPTED.value):
                    self.store.update_case_status(
                        cohort_id,
                        b["batch_id"],
                        c["pseudo_id"],
                        imaging_status=CaseImagingStatus.PENDING_RESUME.value,
                    )
                    recovered_cases += 1
        return ToolResult(
            ok=True,
            message=f"断点续传扫描完成：发现 {len(recovered_batches)} 个中断批次，{recovered_cases} 例待续传。",
            data={"recovered_batches": recovered_batches, "recovered_cases": recovered_cases},
        )

    def check_roi_gate_and_rollback(self, *, cohort_id: str, batch_id: str | None = None) -> ToolResult:
        """Enforce M4 rollback rule: 0 approved ROIs blocks transition to BATCH_CACHED/STAT_AND_PLOT and marks report STALE."""
        approved = self.store.list_rois(cohort_id, batch_id=batch_id, status=ROIStatus.APPROVED.value)
        if not approved:
            self.store.update_cohort(cohort_id, status=CohortStatus.ROI_REVIEW.value, report_stale=True)
            if batch_id:
                self.store.update_batch(batch_id, status=BatchStatus.ROI_REVIEW.value)
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_NO_APPROVED_ROI,
                message="当前有效 ROI 病例数为 0，无法提取特征或进入统计。请返回 M4 补漏/恢复 ROI，或返回 M1 导入新批次。",
            )
        return ToolResult(ok=True, message=f"共有 {len(approved)} 个已签批有效 ROI。", data={"approved_count": len(approved)})

    def merge_cohort_qc(
        self,
        *,
        cohort_id: str,
        role: UserRole | str = UserRole.PI,
        allow_batch_effect_override: bool = False,
        override_reason: str = "",
        thickness_spread_limit: float = 1.5,
    ) -> ToolResult:
        """COHORT_MERGE_QC: verify cached batches, cross-batch duplicates, and global Batch Effect."""
        cohort = self.store.get_cohort(cohort_id)
        if not cohort:
            return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message="队列不存在。")

        batches = self.store.list_batches(cohort_id)
        cached_batches = [b for b in batches if b["status"] == BatchStatus.CACHED.value]
        if not cached_batches:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_NO_CACHED_BATCH,
                message="当前队列暂无已完成特征缓存的有效批次，请先完成至少一个批次的质控与 ROI 审核。",
            )

        all_cases: list[dict[str, Any]] = []
        for b in cached_batches:
            all_cases.extend(self.store.list_cases(cohort_id, batch_id=b["batch_id"], active_only=True))

        # 1. Cross-batch duplicate check
        seen_hashes: dict[str, str] = {}
        duplicates: list[str] = []
        for c in all_cases:
            ph = c["patient_hash"]
            if ph in seen_hashes:
                duplicates.append(c["pseudo_id"])
            else:
                seen_hashes[ph] = c["batch_id"]

        if duplicates:
            self.store.update_cohort(cohort_id, status=CohortStatus.QC_RECOVERY.value, report_stale=True)
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_DUPLICATE_PATIENT_ACROSS_BATCH,
                message=f"全队列合并发现 {len(duplicates)} 例跨批次重复患者，已阻断合并并回退至 QC_RECOVERY。",
                data={"duplicate_pseudo_ids": duplicates},
            )

        # 2. Global Batch Effect check
        mfr_counts = Counter(c["manufacturer"] for c in all_cases)
        kernel_counts = Counter(c["convolution_kernel"] for c in all_cases)
        thickness_vals = [c["slice_thickness_mm"] for c in all_cases if c["slice_thickness_mm"] is not None]
        thickness_dist = Counter(f"{t:.2f}mm" for t in thickness_vals)

        be_reasons: list[str] = []
        if len(mfr_counts) > 1:
            be_reasons.append(f"跨批次多厂商扫描仪混杂: {dict(mfr_counts)}")
        if thickness_vals and (max(thickness_vals) - min(thickness_vals) > thickness_spread_limit):
            be_reasons.append(f"跨批次层厚差异过大 ({min(thickness_vals):.2f}mm ~ {max(thickness_vals):.2f}mm)")

        be_report = BatchEffectReport(
            is_high_risk=bool(be_reasons),
            manufacturers=dict(mfr_counts),
            slice_thickness_distribution=dict(thickness_dist),
            convolution_kernels=dict(kernel_counts),
            reasons=be_reasons,
        )

        if be_report.is_high_risk:
            if not allow_batch_effect_override:
                self.store.update_cohort(cohort_id, status=CohortStatus.QC_RECOVERY.value)
                return ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_BATCH_EFFECT_HIGH,
                    message="全队列合并检测到全局 Batch Effect 混杂风险，请主研究者（PI）确认分层或剔除方案。",
                    data={"batch_effect_report": be_report.model_dump()},
                )
            denied = self._require_pi(role, "批准全队列合并 Batch Effect 例外放行", cohort_id=cohort_id)
            if denied:
                return denied
            if not override_reason.strip():
                return ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_BATCH_EFFECT_HIGH,
                    message="批准全局 Batch Effect 例外放行必须填写说明理由。",
                )

        # 3. ROI gate check
        roi_gate = self.check_roi_gate_and_rollback(cohort_id=cohort_id)
        if not roi_gate.ok:
            return roi_gate

        self.store.update_cohort(
            cohort_id,
            status=CohortStatus.STAT_AND_PLOT.value,
            metadata_patch={
                "merged_batch_ids": [b["batch_id"] for b in cached_batches],
                "global_batch_effect_report": be_report.model_dump(),
            },
        )
        return ToolResult(
            ok=True,
            message=f"全队列合并校验通过：共合并 {len(cached_batches)} 个批次、{len(all_cases)} 例有效病例。",
            data={
                "merged_batch_ids": [b["batch_id"] for b in cached_batches],
                "total_cases": len(all_cases),
                "batch_effect_report": be_report.model_dump(),
            },
        )
