"""Security & Privacy controls: dynamic random desensitization salt and LOCAL_ONLY hard lock."""

from __future__ import annotations

import os
import secrets
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SECRET_FILE = REPO_ROOT / ".local_secret"


class PrivacyMode(StrEnum):
    LOCAL_ONLY = "LOCAL_ONLY"
    HYBRID_DEV = "HYBRID_DEV"


def get_privacy_mode(explicit: PrivacyMode | str | None = None) -> PrivacyMode:
    if explicit is not None:
        return PrivacyMode(str(explicit).strip().upper())
    raw = os.environ.get("CLINRESEARCH_PRIVACY_MODE", PrivacyMode.LOCAL_ONLY.value).strip().upper()
    try:
        return PrivacyMode(raw)
    except ValueError:
        return PrivacyMode.LOCAL_ONLY


def is_local_url(url: str) -> bool:
    if not url:
        return True
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "")


def get_or_create_desensitize_salt(secret_file: Path | str | None = None) -> str:
    """Return dynamic salt from CLINRESEARCH_SALT env var or local .local_secret (auto-generated via secrets.token_hex)."""
    env_salt = os.environ.get("CLINRESEARCH_SALT", "").strip()
    if env_salt:
        return env_salt

    path = Path(secret_file) if secret_file else DEFAULT_SECRET_FILE
    if path.exists():
        stored = path.read_text(encoding="utf-8").strip()
        if len(stored) >= 16:
            return stored

    new_salt = secrets.token_hex(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new_salt + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return new_salt
