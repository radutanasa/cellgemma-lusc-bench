"""Resumable JSONL checkpointing, Google Colab Drive/SSD path setup, and safe runtime shutdown."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/cellgemma-lusc-bench"
DEFAULT_EPHEMERAL_HF_CACHE = "/content/hf_cache"


@dataclass(frozen=True)
class ColabPaths:
    """Standard persistent Google Drive and ephemeral Colab SSD paths."""

    drive_root: Path
    raw_dir: Path
    processed_dir: Path
    predictions_dir: Path
    decoders_dir: Path
    metrics_dir: Path
    figures_dir: Path
    hf_cache_dir: Path

    def ensure_dirs(self) -> None:
        for directory in (
            self.drive_root,
            self.raw_dir,
            self.processed_dir,
            self.predictions_dir,
            self.decoders_dir,
            self.metrics_dir,
            self.figures_dir,
            self.hf_cache_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def setup_colab_paths(
    drive_root: str | Path = DEFAULT_DRIVE_ROOT,
    hf_cache_dir: str | Path = DEFAULT_EPHEMERAL_HF_CACHE,
    set_env: bool = True,
    create_dirs: bool = True,
) -> ColabPaths:
    """Configure persistent Drive folders and ephemeral local SSD Hugging Face cache.

    Storing the 15.6 GB google/cellgemma-e4b weights in `/content/hf_cache` keeps
    Google Drive lean while preserving fast NVMe reads within each Colab session.
    """
    root = Path(drive_root)
    hf_cache = Path(hf_cache_dir)
    paths = ColabPaths(
        drive_root=root,
        raw_dir=root / "data" / "raw",
        processed_dir=root / "data" / "processed",
        predictions_dir=root / "results" / "predictions",
        decoders_dir=root / "results" / "decoders",
        metrics_dir=root / "results" / "metrics",
        figures_dir=root / "results" / "figures",
        hf_cache_dir=hf_cache,
    )
    if create_dirs:
        paths.ensure_dirs()
    if set_env:
        os.environ["HF_HOME"] = str(hf_cache)
        os.environ["HF_HUB_CACHE"] = str(hf_cache / "hub")
    return paths


class JsonlCheckpointStore:
    """Atomic append-only JSONL store keyed by unique `prompt_id` for lossless Colab resume."""

    def __init__(self, path: str | Path, key_field: str = "prompt_id") -> None:
        self.path = Path(path)
        self.key_field = key_field
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._completed_ids: set[str] | None = None

    def iter_records(self, ignore_corrupt_tail: bool = True) -> Iterator[dict[str, Any]]:
        """Yield valid JSON records from disk, skipping a partial truncated final line if needed."""
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                is_last = idx == len(lines) - 1
                if ignore_corrupt_tail and is_last:
                    break
                raise
            if not isinstance(record, dict):
                raise ValueError(f"Checkpoint line {idx + 1} in {self.path} is not a JSON object.")
            yield record

    def completed_ids(self, refresh: bool = False) -> set[str]:
        """Return the set of completed `prompt_id` keys currently persisted on disk."""
        if self._completed_ids is None or refresh:
            ids: set[str] = set()
            for rec in self.iter_records():
                key = rec.get(self.key_field)
                if key is not None:
                    ids.add(str(key))
            self._completed_ids = ids
        return set(self._completed_ids)

    def load_by_prompt_id(self) -> dict[str, dict[str, Any]]:
        """Load all checkpointed records keyed by `prompt_id` (latest record wins)."""
        records: dict[str, dict[str, Any]] = {}
        for rec in self.iter_records():
            key = rec.get(self.key_field)
            if key is not None:
                records[str(key)] = rec
        self._completed_ids = set(records.keys())
        return records

    def pending_ids(self, all_ids: Iterable[str]) -> list[str]:
        """Return IDs from `all_ids` that are not yet stored in the checkpoint file."""
        done = self.completed_ids()
        return [pid for pid in all_ids if str(pid) not in done]

    def append(self, record: dict[str, Any]) -> None:
        """Atomically append one JSONL record and fsync to protect against Colab disconnects."""
        if self.key_field not in record:
            raise ValueError(f"Record is missing required checkpoint key '{self.key_field}'.")
        payload = json.dumps(record, ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if self._completed_ids is None:
            self._completed_ids = set()
        self._completed_ids.add(str(record[self.key_field]))

    def __len__(self) -> int:
        return len(self.completed_ids())


def unassign_colab_runtime(enabled: bool = True, delay_seconds: float = 5.0) -> bool:
    """Safely unassign the active Google Colab runtime so idle GPUs never burn compute units.

    Returns True if `google.colab.runtime.unassign()` was invoked, or False when disabled
    or running outside Google Colab.
    """
    if not enabled:
        return False
    try:
        from google.colab import runtime  # type: ignore[import-not-found]
    except ImportError:
        return False

    sys.stdout.flush()
    sys.stderr.flush()
    if delay_seconds > 0:
        time.sleep(delay_seconds)
    runtime.unassign()
    return True
