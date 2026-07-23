"""Local secret loading and operating-system credential storage."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


SOLCAST_ENV_NAME = "SOLCAST_API_KEY"
KEYRING_SERVICE = "FWXVI Strategy"
KEYRING_ACCOUNT = "solcast-api-key"


class SecretStoreError(RuntimeError):
    """Raised when the operating-system credential store is unavailable."""


def development_env_path() -> Path:
    """Return the repository-local development environment file."""
    override = os.environ.get("FWXVI_ENV_FILE")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent.parent / ".env"


def load_solcast_api_key() -> Optional[str]:
    """Load a Solcast key without logging or displaying its value.

    An explicitly exported environment variable wins. The OS credential store
    is next so a GUI-entered key can supersede a development ``.env`` file.
    The ignored repository-local file is the final development fallback.
    """
    exported = os.environ.get(SOLCAST_ENV_NAME, "").strip()
    if exported:
        return exported

    stored = _keyring_get()
    if stored:
        return stored.strip() or None

    return _read_env_value(development_env_path(), SOLCAST_ENV_NAME)


def save_solcast_api_key(api_key: str) -> None:
    """Save a Solcast key in the current user's OS credential store."""
    if not isinstance(api_key, str) or any(
        ord(character) < 32 or ord(character) == 127 for character in api_key
    ):
        raise ValueError("API key contains invalid characters.")
    value = api_key.strip()
    if not value or len(value) > 512:
        raise ValueError("API key must contain between 1 and 512 characters.")
    try:
        import keyring

        keyring.set_password(KEYRING_SERVICE, KEYRING_ACCOUNT, value)
    except Exception as exc:
        raise SecretStoreError(
            "The operating-system credential store is unavailable. "
            "Install the app dependencies and ensure Windows Credential Manager "
            "or your desktop keyring is enabled."
        ) from exc


def delete_solcast_api_key() -> None:
    """Remove the GUI-saved Solcast key, if one exists."""
    try:
        import keyring

        existing = keyring.get_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
        if existing:
            keyring.delete_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
    except Exception as exc:
        raise SecretStoreError(
            "The operating-system credential store is unavailable."
        ) from exc


def _keyring_get() -> Optional[str]:
    try:
        import keyring

        return keyring.get_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
    except Exception:
        return None


def _read_env_value(path: Path, name: str) -> Optional[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, OSError):
        return None

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() != name:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        return value or None
    return None
