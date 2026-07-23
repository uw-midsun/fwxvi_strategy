from pathlib import Path

import pytest

from simulation.config import SimConfig
from simulation import secrets


def test_exported_key_takes_precedence(monkeypatch, tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("SOLCAST_API_KEY=file-value\n", encoding="utf-8")
    monkeypatch.setenv("FWXVI_ENV_FILE", str(env_file))
    monkeypatch.setenv("SOLCAST_API_KEY", "exported-value")
    monkeypatch.setattr(secrets, "_keyring_get", lambda: "stored-value")

    assert secrets.load_solcast_api_key() == "exported-value"


def test_os_store_precedes_development_file(monkeypatch, tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text('SOLCAST_API_KEY="file-value"\n', encoding="utf-8")
    monkeypatch.delenv("SOLCAST_API_KEY", raising=False)
    monkeypatch.setenv("FWXVI_ENV_FILE", str(env_file))
    monkeypatch.setattr(secrets, "_keyring_get", lambda: "stored-value")

    assert secrets.load_solcast_api_key() == "stored-value"


def test_development_file_is_final_fallback(monkeypatch, tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("# local only\nSOLCAST_API_KEY=file-value\n", encoding="utf-8")
    monkeypatch.delenv("SOLCAST_API_KEY", raising=False)
    monkeypatch.setenv("FWXVI_ENV_FILE", str(env_file))
    monkeypatch.setattr(secrets, "_keyring_get", lambda: None)

    assert secrets.load_solcast_api_key() == "file-value"


def test_config_repr_never_displays_api_key(monkeypatch):
    monkeypatch.setenv("SOLCAST_API_KEY", "top-secret-value")

    cfg = SimConfig()

    assert cfg.solcast_api_key == "top-secret-value"
    assert "top-secret-value" not in repr(cfg)


@pytest.mark.parametrize("value", ["", "abc\r\ndef", "x" * 513])
def test_secret_store_rejects_empty_control_or_oversized_keys(value):
    with pytest.raises(ValueError, match="API key"):
        secrets.save_solcast_api_key(value)
