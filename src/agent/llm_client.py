"""Unified dual-mode LLM client (DeepSeek API + local Ollama under gpu_mutex) with LOCAL_ONLY privacy hard lock."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from src.core.contracts import ErrorCode
from src.core.gpu_mutex import GPUMutex
from src.core.security import PrivacyMode, get_privacy_mode, is_local_url

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLM_PROFILES = REPO_ROOT / "configs" / "llm_profiles.yaml"


class LLMClient:
    """Routes LLM calls to DeepSeek API (HYBRID_DEV only) or local Ollama (serialized under gpu_mutex)."""

    def __init__(
        self,
        *,
        profile_name: str | None = None,
        profiles_path: Path | str = DEFAULT_LLM_PROFILES,
        gpu_mutex: GPUMutex | None = None,
        offline_mode: bool = False,
        privacy_mode: PrivacyMode | str | None = None,
    ) -> None:
        cfg = yaml.safe_load(Path(profiles_path).read_text(encoding="utf-8")) or {}
        self.profile_name = profile_name or cfg.get("default_profile", "deepseek_api")
        self.profile: dict[str, Any] = cfg.get("profiles", {}).get(self.profile_name, {})
        self.model_name: str = self.profile.get("model_name", "deterministic-fallback")
        self.provider: str = self.profile.get("provider", "offline")
        self.base_url: str = self.profile.get("base_url", "")
        self.uses_local_gpu: bool = bool(self.profile.get("uses_local_gpu", False))
        raw_num_ctx = self.profile.get("num_ctx")
        self.num_ctx: int | None = int(raw_num_ctx) if raw_num_ctx is not None else None
        self.timeout_seconds: float = float(self.profile.get("timeout_seconds", 30.0))
        self.gpu_mutex = gpu_mutex or GPUMutex()
        self.offline_mode = offline_mode
        self.privacy_mode = get_privacy_mode(privacy_mode)

    def _is_blocked_by_privacy_mode(self) -> bool:
        return self.privacy_mode == PrivacyMode.LOCAL_ONLY and not is_local_url(self.base_url)

    def is_live_available(self) -> bool:
        if self.offline_mode or self._is_blocked_by_privacy_mode():
            return False
        if self.provider == "openai_compatible":
            env_var = self.profile.get("api_key_env", "DEEPSEEK_API_KEY")
            return bool(os.environ.get(env_var, "").strip())
        if self.provider == "ollama":
            return bool(self.base_url)
        return False

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        """Return {'ok': bool, 'content': str, 'model_name': str, 'latency_ms': int, 'error': str|None}."""
        t0 = time.perf_counter()
        if self._is_blocked_by_privacy_mode():
            return {
                "ok": False,
                "content": "",
                "model_name": "deterministic-fallback",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "error": ErrorCode.ERR_PRIVACY_MODE_BLOCKED.value,
                "privacy_blocked": True,
            }

        if not self.is_live_available():
            return {
                "ok": False,
                "content": "",
                "model_name": "deterministic-fallback",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "error": "offline_or_no_api_key",
            }

        try:
            if self.provider == "openai_compatible":
                env_var = self.profile.get("api_key_env", "DEEPSEEK_API_KEY")
                api_key = os.environ.get(env_var, "").strip()
                payload: dict[str, Any] = {
                    "model": self.model_name,
                    "temperature": temperature,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(
                        f"{self.base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return {
                        "ok": True,
                        "content": content,
                        "model_name": self.model_name,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                        "error": None,
                    }

            if self.provider == "ollama":
                ollama_options: dict[str, Any] = {"temperature": temperature}
                if self.num_ctx is not None:
                    ollama_options["num_ctx"] = self.num_ctx
                payload = {
                    "model": self.model_name,
                    "stream": False,
                    "options": ollama_options,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if json_mode:
                    payload["format"] = "json"
                with self.gpu_mutex.acquire(owner=f"ollama:{self.model_name}"):
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.post(f"{self.base_url.rstrip('/')}/api/chat", json=payload)
                        resp.raise_for_status()
                        data = resp.json()
                        content = data.get("message", {}).get("content", "")
                return {
                    "ok": True,
                    "content": content,
                    "model_name": self.model_name,
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "error": None,
                }
        except Exception as exc:
            return {
                "ok": False,
                "content": "",
                "model_name": self.model_name,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "error": str(exc),
            }

        return {
            "ok": False,
            "content": "",
            "model_name": "deterministic-fallback",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "error": f"unsupported_provider:{self.provider}",
        }
