"""Thread-safe background job queue for non-blocking large-cohort imaging execution with progress & cancel support."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    """Tracks async batch imaging jobs with live step timeline, progress counts, and safe cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_flags: dict[str, threading.Event] = {}

    def create_job(self, *, cohort_id: str, batch_id: str, total: int, job_type: str = "IMAGING_EXEC") -> str:
        job_id = f"JOB_{uuid.uuid4().hex[:8].upper()}"
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "cohort_id": cohort_id,
                "batch_id": batch_id,
                "job_type": job_type,
                "status": "QUEUED",  # QUEUED | RUNNING | COMPLETED | CANCELLED | FAILED
                "completed": 0,
                "failed": 0,
                "total": total,
                "current_pseudo_id": None,
                "steps": [{"ts": _now(), "msg": f"任务已创建，待处理 {total} 例"}],
                "result": None,
                "error": None,
                "created_at": _now(),
                "updated_at": _now(),
            }
            self._cancel_flags[job_id] = threading.Event()
        return job_id

    def start_async(self, job_id: str, target: Callable[[str], dict[str, Any]]) -> None:
        def _runner() -> None:
            self.update(job_id, status="RUNNING", step_msg="开始按 gpu_mutex 单卡隔离串行执行影像子进程")
            try:
                res = target(job_id)
                if self.is_cancelled(job_id):
                    self.update(job_id, status="CANCELLED", result=res, step_msg="任务已安全取消，已完成病例缓存已保留")
                else:
                    self.update(job_id, status="COMPLETED", result=res, step_msg="异步影像推理批次全部完成")
            except Exception as exc:
                self.update(job_id, status="FAILED", error=str(exc), step_msg=f"任务执行异常: {exc}")

        t = threading.Thread(target=_runner, daemon=True, name=f"clinresearch-{job_id}")
        t.start()

    def update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        completed: int | None = None,
        failed: int | None = None,
        current_pseudo_id: str | None = ...,  # type: ignore[assignment]
        step_msg: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            if status is not None:
                job["status"] = status
            if completed is not None:
                job["completed"] = completed
            if failed is not None:
                job["failed"] = failed
            if current_pseudo_id is not ...:
                job["current_pseudo_id"] = current_pseudo_id
            if step_msg:
                job["steps"].append({"ts": _now(), "msg": step_msg})
                job["steps"] = job["steps"][-50:]
            if result is not None:
                job["result"] = result
            if error is not None:
                job["error"] = error
            job["updated_at"] = _now()

    def request_cancel(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            if not ev:
                return False
            ev.set()
            job = self._jobs[job_id]
            job["steps"].append({"ts": _now(), "msg": "收到取消请求，将在当前病例完成后安全退出并保留缓存"})
            job["updated_at"] = _now()
            return True

    def is_cancelled(self, job_id: str) -> bool:
        ev = self._cancel_flags.get(job_id)
        return bool(ev and ev.is_set())

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list_jobs(self, cohort_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in self._jobs.values() if j["cohort_id"] == cohort_id]
