"""Global single-GPU mutex and isolated subprocess executor (RTX 4060 8GB VRAM safety)."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.core.contracts import ErrorCode, ToolResult

_THREAD_LOCK = threading.Lock()
_ACTIVE_GPU_JOBS = 0
_ACTIVE_GUARD = threading.Lock()


class GPUMutex:
    """Enforces at most 1 GPU workload (local LLM or imaging subprocess) at any time."""

    def __init__(self, lock_file: str | Path | None = None) -> None:
        self.lock_file = Path(lock_file) if lock_file else None
        if self.lock_file:
            self.lock_file.parent.mkdir(parents=True, exist_ok=True)
            self._cleanup_stale_lock()

    def _cleanup_stale_lock(self) -> None:
        if not self.lock_file or not self.lock_file.exists():
            return
        try:
            pid_text = self.lock_file.read_text(encoding="utf-8").strip()
            pid = int(pid_text)
            os.kill(pid, 0)
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            try:
                self.lock_file.unlink(missing_ok=True)
            except OSError:
                pass

    @contextmanager
    def acquire(self, owner: str = "gpu_task") -> Iterator[None]:
        global _ACTIVE_GPU_JOBS
        _THREAD_LOCK.acquire()
        if self.lock_file:
            self._cleanup_stale_lock()
            self.lock_file.write_text(str(os.getpid()), encoding="utf-8")
        with _ACTIVE_GUARD:
            _ACTIVE_GPU_JOBS += 1
        try:
            yield
        finally:
            with _ACTIVE_GUARD:
                _ACTIVE_GPU_JOBS = max(0, _ACTIVE_GPU_JOBS - 1)
            if self.lock_file:
                try:
                    self.lock_file.unlink(missing_ok=True)
                except OSError:
                    pass
            _THREAD_LOCK.release()

    @staticmethod
    def active_count() -> int:
        with _ACTIVE_GUARD:
            return _ACTIVE_GPU_JOBS

    def run_gpu_subprocess(
        self,
        cmd: list[str],
        *,
        timeout_seconds: float = 120.0,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> ToolResult:
        """Run an isolated CLI subprocess under gpu_mutex; process exit guarantees OS-level VRAM release."""
        start = time.perf_counter()
        with self.acquire(owner=cmd[0] if cmd else "subprocess"):
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(cwd) if cwd else None,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_MODEL_TIMEOUT,
                    message=f"影像子进程推理超过超时上限（{timeout_seconds:.0f}s），已强制终止并释放显存。",
                    data={"duration_ms": int((time.perf_counter() - start) * 1000)},
                )
            except OSError as exc:
                return ToolResult(
                    ok=False,
                    error_code=ErrorCode.ERR_MODEL_TIMEOUT,
                    message=f"子进程启动失败: {exc}",
                    data={"duration_ms": int((time.perf_counter() - start) * 1000)},
                )

        duration_ms = int((time.perf_counter() - start) * 1000)
        stderr_lower = (proc.stderr or "").lower()
        if proc.returncode in (137, -9) or "out of memory" in stderr_lower or "cuda oom" in stderr_lower:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_VRAM_OOM,
                message="GPU 显存不足（8GB 限制），子进程已安全退出并释放显存。",
                data={
                    "returncode": proc.returncode,
                    "stderr": proc.stderr[-500:],
                    "duration_ms": duration_ms,
                },
            )

        if proc.returncode != 0:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_RADIOMICS_FAILED,
                message=f"影像子进程执行异常（exit={proc.returncode}）: {(proc.stderr or proc.stdout).strip()[:300]}",
                data={"returncode": proc.returncode, "duration_ms": duration_ms},
            )

        return ToolResult(
            ok=True,
            message="影像子进程执行完成并已释放显存。",
            data={
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "duration_ms": duration_ms,
            },
        )
