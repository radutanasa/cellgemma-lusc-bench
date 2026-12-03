"""Unit tests for unified Colab CLI + Web UI secret loader, Drive guard, and auto-unassign toggle."""

import os
import sys
import types

from cellgemma_lusc.colab_env import (
    ensure_drive_mounted,
    load_colab_secrets,
    load_dotenv_if_present,
    parse_dotenv_file,
    should_auto_unassign,
)


def test_parse_dotenv_and_no_overwrite(tmp_path, monkeypatch):
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "# comment line\n"
        'GITHUB_TOKEN="ghp_from_dotenv"\n'
        "export HF_TOKEN='hf_from_dotenv'\n"
        "PLAIN_VAL=abc123 # inline comment\n"
        "MALFORMED_LINE_WITHOUT_EQUALS\n",
        encoding="utf-8",
    )

    parsed = parse_dotenv_file(env_file)
    assert parsed == {
        "GITHUB_TOKEN": "ghp_from_dotenv",
        "HF_TOKEN": "hf_from_dotenv",
        "PLAIN_VAL": "abc123",
    }

    # Existing env var must NOT be overwritten when override=False
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_already_set")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("PLAIN_VAL", raising=False)

    loaded_keys = load_dotenv_if_present(env_file, override=False)
    assert set(loaded_keys) == {"HF_TOKEN", "PLAIN_VAL"}
    assert os.environ["GITHUB_TOKEN"] == "ghp_already_set"
    assert os.environ["HF_TOKEN"] == "hf_from_dotenv"
    assert os.environ["PLAIN_VAL"] == "abc123"


def test_load_colab_secrets_precedence_and_userdata_fallback(tmp_path, monkeypatch):
    env_file = tmp_path / "ephemeral.env"
    env_file.write_text("HF_TOKEN=hf_from_file\n", encoding="utf-8")

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_from_env")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("WEB_ONLY_SECRET", raising=False)
    monkeypatch.delenv("MISSING_SECRET", raising=False)

    # Inject a fake google.colab.userdata module simulating Web UI + timeout/missing errors
    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_userdata = types.ModuleType("google.colab.userdata")

    class _FakeTimeoutError(RuntimeError):
        pass

    def _fake_get(key: str):
        if key == "WEB_ONLY_SECRET":
            return "web_secret_val"
        if key == "MISSING_SECRET":
            raise _FakeTimeoutError("timed out in CLI mode")
        return None

    fake_userdata.get = _fake_get  # type: ignore[attr-defined]
    fake_colab.userdata = fake_userdata  # type: ignore[attr-defined]
    fake_google.colab = fake_colab  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", fake_userdata)

    sources = load_colab_secrets(
        keys=("GITHUB_TOKEN", "HF_TOKEN", "WEB_ONLY_SECRET", "MISSING_SECRET"),
        env_path=env_file,
        use_userdata=True,
    )
    assert sources == {
        "GITHUB_TOKEN": "env",
        "HF_TOKEN": "dotenv",
        "WEB_ONLY_SECRET": "colab_userdata",
        "MISSING_SECRET": "unset",
    }
    assert os.environ["GITHUB_TOKEN"] == "ghp_from_env"
    assert os.environ["HF_TOKEN"] == "hf_from_file"
    assert os.environ["WEB_ONLY_SECRET"] == "web_secret_val"
    assert "MISSING_SECRET" not in os.environ


def test_ensure_drive_mounted_skips_when_already_mounted(tmp_path, monkeypatch):
    mount_point = tmp_path / "drive"
    (mount_point / "MyDrive").mkdir(parents=True)

    mount_calls: list[str] = []
    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_drive = types.ModuleType("google.colab.drive")

    def _fake_mount(path: str, force_remount: bool = False):
        mount_calls.append(path)
        (tmp_path / "drive2" / "MyDrive").mkdir(parents=True, exist_ok=True)

    fake_drive.mount = _fake_mount  # type: ignore[attr-defined]
    fake_colab.drive = fake_drive  # type: ignore[attr-defined]
    fake_google.colab = fake_colab  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setitem(sys.modules, "google.colab.drive", fake_drive)

    # Already mounted -> must NOT invoke drive.mount()
    assert ensure_drive_mounted(mount_point=mount_point) is True
    assert mount_calls == []

    # Not yet mounted -> invokes drive.mount() once
    mount_point2 = tmp_path / "drive2"
    assert ensure_drive_mounted(mount_point=mount_point2) is True
    assert mount_calls == [str(mount_point2)]


def test_should_auto_unassign_toggle(monkeypatch):
    monkeypatch.delenv("AUTO_UNASSIGN_RUNTIME", raising=False)
    assert should_auto_unassign(default=False) is False
    assert should_auto_unassign(default=True) is True

    monkeypatch.setenv("AUTO_UNASSIGN_RUNTIME", "1")
    assert should_auto_unassign(default=False) is True

    monkeypatch.setenv("AUTO_UNASSIGN_RUNTIME", "false")
    assert should_auto_unassign(default=True) is False
