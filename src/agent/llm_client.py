"""Unified dual-mode LLM client (DeepSeek API + local Ollama under gpu_mutex) with LOCAL_ONLY privacy hard lock."""

from __future__ import annotations

import os
import re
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

_CLOSED_THINK_RE = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think\b[^>]*>(.*)$", flags=re.IGNORECASE | re.DOTALL)


def strip_think_tags(text: str) -> tuple[str, bool, int]:
    """Deterministically strip closed and truncated <think> blocks from model output.

    Returns (cleaned_text, thinking_stripped, thinking_chars).
    """
    if not text:
        return "", False, 0
    thinking_chars = 0
    stripped = False

    def _replace_closed(match: re.Match[str]) -> str:
        nonlocal thinking_chars, stripped
        stripped = True
        thinking_chars += len(match.group(1))
        return ""

    cleaned = _CLOSED_THINK_RE.sub(_replace_closed, text)

    def _replace_unclosed(match: re.Match[str]) -> str:
        nonlocal thinking_chars, stripped
        stripped = True
        thinking_chars += len(match.group(1))
        return ""

    cleaned = _UNCLOSED_THINK_RE.sub(_replace_unclosed, cleaned)
    return cleaned.strip(), stripped, thinking_chars


def unload_ollama_if_running(
    base_url: str = "http://127.0.0.1:11434",
    model_name: str | None = None,
    *,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """Explicitly release Ollama GPU VRAM by sending keep_alive=0 (safe no-op if Ollama is unreachable)."""
    if not is_local_url(base_url):
        return {"ok": True, "skipped": True, "reason": "non_local_url"}
    target_models: list[str] = [model_name] if model_name else []
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            if not target_models:
                ps_resp = client.get(f"{base_url.rstrip('/')}/api/ps")
                if ps_resp.status_code == 200:
                    for item in ps_resp.json().get("models", []) or []:
                        name = str(item.get("name") or item.get("model") or "").strip()
                        if name:
                            target_models.append(name)
            unloaded: list[str] = []
            for m_name in target_models:
                resp = client.post(
                    f"{base_url.rstrip('/')}/api/generate",
                    json={"model": m_name, "keep_alive": 0},
                )
                if resp.status_code < 400:
                    unloaded.append(m_name)
            return {"ok": True, "skipped": False, "unloaded_models": unloaded}
    except Exception as exc:
        return {"ok": False, "skipped": True, "reason": str(exc), "unloaded_models": []}


class LLMClient:
    """Routes LLM calls to OpenAI-compatible APIs (HYBRID_DEV only) or local Ollama (serialized under gpu_mutex)."""

    def __init__(
        self,
        *,
        profile_name: str | None = None,
        profiles_path: Path | str = DEFAULT_LLM_PROFILES,
        gpu_mutex: GPUMutex | None = None,
        offline_mode: bool = False,
        privacy_mode: PrivacyMode | str | None = None,
        keep_alive: str | int | None = None,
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
        self.keep_alive: str | int | None = keep_alive if keep_alive is not None else self.profile.get("keep_alive")
        self.supports_thinking: bool = bool(self.profile.get("supports_thinking", False))
        self.default_thinking: bool = bool(self.profile.get("default_thinking", False))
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

    def unload_model(self, timeout_seconds: float = 5.0) -> dict[str, Any]:
        """Explicitly release Ollama VRAM (keep_alive=0). Safe no-op for API or offline modes."""
        if self.offline_mode or self.provider != "ollama" or not self.base_url:
            return {"ok": True, "skipped": True, "reason": "not_ollama_or_offline"}
        return unload_ollama_if_running(
            base_url=self.base_url,
            model_name=self.model_name,
            timeout_seconds=timeout_seconds,
        )

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Return {'ok', 'content', 'model_name', 'latency_ms', 'error', 'thinking_enabled', 'thinking_stripped', 'thinking_chars'}."""
        t0 = time.perf_counter()
        use_thinking = (
            self.default_thinking if enable_thinking is None else bool(enable_thinking)
        ) if self.supports_thinking else False

        if self._is_blocked_by_privacy_mode():
            return {
                "ok": False,
                "content": "",
                "model_name": "deterministic-fallback",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "error": ErrorCode.ERR_PRIVACY_MODE_BLOCKED.value,
                "privacy_blocked": True,
                "thinking_enabled": False,
                "thinking_stripped": False,
                "thinking_chars": 0,
            }

        if not self.is_live_available():
            return {
                "ok": False,
                "content": "",
                "model_name": "deterministic-fallback",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "error": "offline_or_no_api_key",
                "thinking_enabled": False,
                "thinking_stripped": False,
                "thinking_chars": 0,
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
                if self.supports_thinking:
                    payload["enable_thinking"] = use_thinking
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(
                        f"{self.base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    raw_content = data["choices"][0]["message"].get("content") or ""
                    cleaned, stripped, thinking_chars = strip_think_tags(raw_content)
                    if stripped and not cleaned:
                        return {
                            "ok": False,
                            "content": "",
                            "model_name": self.model_name,
                            "latency_ms": int((time.perf_counter() - t0) * 1000),
                            "error": "empty_content_after_think_strip",
                            "thinking_enabled": use_thinking,
                            "thinking_stripped": True,
                            "thinking_chars": thinking_chars,
                        }
                    return {
                        "ok": True,
                        "content": cleaned,
                        "model_name": self.model_name,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                        "error": None,
                        "thinking_enabled": use_thinking,
                        "thinking_stripped": stripped,
                        "thinking_chars": thinking_chars,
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
                if self.keep_alive is not None:
                    payload["keep_alive"] = self.keep_alive
                if self.supports_thinking:
                    ollama_think = self.default_thinking if enable_thinking is None else bool(enable_thinking)
                    payload["think"] = ollama_think
                    use_thinking = ollama_think
                with self.gpu_mutex.acquire(owner=f"ollama:{self.model_name}"):
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.post(f"{self.base_url.rstrip('/')}/api/chat", json=payload)
                        resp.raise_for_status()
                        data = resp.json()
                        raw_content = data.get("message", {}).get("content", "") or ""
                cleaned, stripped, thinking_chars = strip_think_tags(raw_content)
                if stripped and not cleaned:
                    return {
                        "ok": False,
                        "content": "",
                        "model_name": self.model_name,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                        "error": "empty_content_after_think_strip",
                        "thinking_enabled": use_thinking,
                        "thinking_stripped": True,
                        "thinking_chars": thinking_chars,
                    }
                return {
                    "ok": True,
                    "content": cleaned,
                    "model_name": self.model_name,
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "error": None,
                    "thinking_enabled": use_thinking,
                    "thinking_stripped": stripped,
                    "thinking_chars": thinking_chars,
                }
        except Exception as exc:
            return {
                "ok": False,
                "content": "",
                "model_name": self.model_name,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "error": str(exc),
                "thinking_enabled": use_thinking,
                "thinking_stripped": False,
                "thinking_chars": 0,
            }

        return {
            "ok": False,
            "content": "",
            "model_name": "deterministic-fallback",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "error": f"unsupported_provider:{self.provider}",
            "thinking_enabled": False,
            "thinking_stripped": False,
            "thinking_chars": 0,
        }
