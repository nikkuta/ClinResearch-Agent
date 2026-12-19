"""Pluggable Skill Registry with LOCAL_ONLY privacy hard lock and runtime toggle support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.core.contracts import ErrorCode, ToolResult
from src.core.security import PrivacyMode, get_privacy_mode

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SKILLS_REGISTRY = REPO_ROOT / "configs" / "skills_registry.yaml"


class SkillRegistry:
    """Manages declarative research skills, toggle states, and LOCAL_ONLY internet locking."""

    def __init__(
        self,
        *,
        registry_path: Path | str = DEFAULT_SKILLS_REGISTRY,
        privacy_mode: PrivacyMode | str | None = None,
    ) -> None:
        self.registry_path = Path(registry_path)
        self.privacy_mode = get_privacy_mode(privacy_mode)
        self._skills: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        raw = yaml.safe_load(self.registry_path.read_text(encoding="utf-8")) or {}
        skills_map = raw.get("skills", {}) or {}
        self._skills = {}
        for skill_id, spec in skills_map.items():
            item = dict(spec or {})
            item["skill_id"] = str(skill_id)
            item["enabled"] = bool(item.get("enabled", False))
            item["requires_internet"] = bool(item.get("requires_internet", False))
            item["uses_local_gpu"] = bool(item.get("uses_local_gpu", False))
            item["preferred_thinking"] = bool(item.get("preferred_thinking", False))
            item["guardrails"] = list(item.get("guardrails") or ["non_diagnostic"])
            self._skills[str(skill_id)] = item

    def _build_view(self, item: dict[str, Any], *, privacy_mode: PrivacyMode | None = None) -> dict[str, Any]:
        pm = privacy_mode or self.privacy_mode
        blocked_by_privacy = bool(item["requires_internet"] and pm == PrivacyMode.LOCAL_ONLY)
        has_runner = bool(item.get("runner"))
        available = (not blocked_by_privacy) and has_runner
        blocked_reason = None
        if blocked_by_privacy:
            blocked_reason = ErrorCode.ERR_PRIVACY_MODE_BLOCKED.value
        elif not has_runner:
            blocked_reason = "skill_runner_not_installed"
        return {
            **item,
            "enabled": False if blocked_by_privacy else bool(item["enabled"]),
            "available": available,
            "blocked_by_privacy": blocked_by_privacy,
            "blocked_reason": blocked_reason,
            "privacy_mode": pm.value,
        }

    def list_skills(
        self,
        *,
        category: str | None = None,
        privacy_mode: PrivacyMode | str | None = None,
    ) -> list[dict[str, Any]]:
        pm = get_privacy_mode(privacy_mode) if privacy_mode is not None else self.privacy_mode
        out: list[dict[str, Any]] = []
        for item in self._skills.values():
            if category and item.get("category") != category:
                continue
            out.append(self._build_view(item, privacy_mode=pm))
        return out

    def get_skill(self, skill_id: str, *, privacy_mode: PrivacyMode | str | None = None) -> dict[str, Any] | None:
        item = self._skills.get(skill_id)
        if item is None:
            return None
        pm = get_privacy_mode(privacy_mode) if privacy_mode is not None else self.privacy_mode
        return self._build_view(item, privacy_mode=pm)

    def set_enabled(
        self,
        skill_id: str,
        enabled: bool,
        *,
        privacy_mode: PrivacyMode | str | None = None,
    ) -> ToolResult:
        item = self._skills.get(skill_id)
        if item is None:
            return ToolResult(ok=False, error_code=ErrorCode.ERR_EMPTY_INPUT, message=f"未找到科研技能: {skill_id}")
        pm = get_privacy_mode(privacy_mode) if privacy_mode is not None else self.privacy_mode
        if enabled and item["requires_internet"] and pm == PrivacyMode.LOCAL_ONLY:
            return ToolResult(
                ok=False,
                error_code=ErrorCode.ERR_PRIVACY_MODE_BLOCKED,
                message=f"当前为 LOCAL_ONLY 纯离线模式，已阻断启用依赖公网的技能「{item['name']}」。",
                data=self._build_view(item, privacy_mode=pm),
            )
        if enabled and not item.get("runner"):
            return ToolResult(
                ok=False,
                message=f"技能「{item['name']}」为预留扩展占位，尚未挂载执行器。",
                data=self._build_view(item, privacy_mode=pm),
            )
        item["enabled"] = bool(enabled)
        return ToolResult(
            ok=True,
            message=f"技能「{item['name']}」已{'启用' if enabled else '停用'}。",
            data=self._build_view(item, privacy_mode=pm),
        )
