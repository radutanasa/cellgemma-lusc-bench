"""Unified Colab CLI + Colab Web UI secret loader and Google Drive mount guard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

DEFAULT_ENV_PATH = Path("/content/.env")
DEFAULT_DRIVE_MOUNT = Path("/content/drive")
DEFAULT_SECRET_KEYS: tuple[str, ...] = ("GITHUB_TOKEN", "HF_TOKEN")


def _strip_quotes(raw_value: str) -> str:
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    # Strip trailing inline comment for unquoted values (e.g. `KEY=val # comment`)
    if " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return value


def parse_dotenv_file(env_path: str | Path) -> dict[str, str]:
    """Parse a `.env` file into key-value pairs without logging or exposing values."""
    path = Path(env_path)
    parsed: dict[str, str] = {}
    if not path.is_file():
        return parsed

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, raw_val = line.split("=", 1)
            key = key.strip()
            if not key or key.startswith("#"):
                continue
            parsed[key] = _strip_quotes(raw_val)
    return parsed


def load_dotenv_if_present(
    env_path: str | Path = DEFAULT_ENV_PATH,
    override: bool = False,
) -> list[str]:
    """Load key-value pairs from `env_path` into `os.environ` without printing values.

    By default `override=False` preserves any environment variable already populated
    (for example via `colab exec --env` or the host shell). Returns only the list of
    variable names that were populated.
    """
    loaded_keys: list[str] = []
    for key, value in parse_dotenv_file(env_path).items():
        if override or not os.environ.get(key):
            os.environ[key] = value
            loaded_keys.append(key)
    return loaded_keys


def _try_get_colab_userdata(key: str) -> str | None:
    """Fetch a secret from Colab Web UI `google.colab.userdata` safely."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        val = userdata.get(key)
    except Exception:
        # Covers TimeoutException (Colab CLI / VS Code), SecretNotFoundError, NotebookAccessError
        return None
    return str(val) if val else None


def load_colab_secrets(
    keys: Sequence[str] = DEFAULT_SECRET_KEYS,
    env_path: str | Path | None = DEFAULT_ENV_PATH,
    use_userdata: bool = True,
) -> dict[str, str]:
    """Populate requested secret keys from `os.environ`, `.env`, or Colab Web UI `userdata`.

    Precedence (never overwrites an existing non-empty `os.environ` value):
      1. Existing `os.environ[key]` (e.g. shell or `colab exec --env`)
      2. Ephemeral `.env` file (e.g. `/content/.env` uploaded via `colab upload`)
      3. Colab Web UI `google.colab.userdata.get(key)` (when `use_userdata=True`)

    Returns a safe audit mapping `{key: source}` where `source` is one of
    `"env"`, `"dotenv"`, `"colab_userdata"`, or `"unset"`. Secret values are never returned.
    """
    sources: dict[str, str] = {}
    dotenv_values: dict[str, str] = (
        parse_dotenv_file(env_path) if env_path is not None else {}
    )

    for key in keys:
        if os.environ.get(key):
            sources[key] = "env"
            continue
        if key in dotenv_values and dotenv_values[key]:
            os.environ[key] = dotenv_values[key]
            sources[key] = "dotenv"
            continue
        if use_userdata:
            ud_val = _try_get_colab_userdata(key)
            if ud_val:
                os.environ[key] = ud_val
                sources[key] = "colab_userdata"
                continue
        sources[key] = "unset"

    return sources


def ensure_drive_mounted(
    mount_point: str | Path = DEFAULT_DRIVE_MOUNT,
    required_subdir: str = "MyDrive",
    force_remount: bool = False,
) -> bool:
    """Ensure Google Drive is mounted without re-triggering auth when already mounted.

    When running via `colab drivemount -s <session>`, `/content/drive/MyDrive` already
    exists and calling `google.colab.drive.mount()` inline would hang waiting for browser
    OAuth. This guard detects an existing mount and returns True immediately.
    """
    mount_path = Path(mount_point)
    target = mount_path / required_subdir if required_subdir else mount_path
    if not force_remount and target.is_dir():
        return True

    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError:
        return False

    drive.mount(str(mount_path), force_remount=force_remount)
    return target.is_dir()


def should_auto_unassign(
    default: bool = False,
    env_var: str = "AUTO_UNASSIGN_RUNTIME",
) -> bool:
    """Check whether `google.colab.runtime.unassign()` should run at script/notebook exit.

    Defaults to `False` so interactive `colab` CLI sessions managed by `colab stop` are
    not torn down unexpectedly. Set `AUTO_UNASSIGN_RUNTIME=1` for unattended Web UI runs.
    """
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return bool(default)
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    return bool(default)
