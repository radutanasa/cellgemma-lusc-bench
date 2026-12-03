"""Unit tests for resumable atomic JSONL checkpointing and Colab helper guards."""

import os

from cellgemma_lusc.checkpoint import (
    JsonlCheckpointStore,
    setup_colab_paths,
    unassign_colab_runtime,
)


def test_jsonl_checkpoint_resume_and_corrupt_tail_recovery(tmp_path):
    ckpt_file = tmp_path / "preds.jsonl"
    store = JsonlCheckpointStore(ckpt_file)

    store.append({"prompt_id": "p1", "generations": ["+TP53"]})
    store.append({"prompt_id": "p2", "generations": ["-MYC"]})
    assert store.completed_ids() == {"p1", "p2"}
    assert store.pending_ids(["p1", "p2", "p3"]) == ["p3"]

    # Simulate abrupt Colab disconnect leaving a half-written JSON line at EOF
    with ckpt_file.open("a", encoding="utf-8") as handle:
        handle.write('{"prompt_id": "p3", "genera')

    reopened = JsonlCheckpointStore(ckpt_file)
    assert reopened.completed_ids() == {"p1", "p2"}
    assert reopened.pending_ids(["p1", "p2", "p3"]) == ["p3"]
    loaded = reopened.load_by_prompt_id()
    assert loaded["p2"]["generations"] == ["-MYC"]


def test_setup_colab_paths_and_safe_unassign(tmp_path, monkeypatch):
    drive_root = tmp_path / "drive_root"
    hf_cache = tmp_path / "hf_cache"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)

    paths = setup_colab_paths(drive_root=drive_root, hf_cache_dir=hf_cache, set_env=True)
    assert paths.processed_dir.is_dir()
    assert paths.predictions_dir.is_dir()
    assert os.environ["HF_HOME"] == str(hf_cache)
    assert os.environ["HF_HUB_CACHE"] == str(hf_cache / "hub")

    # Outside Colab, unassign_colab_runtime returns False harmlessly
    assert unassign_colab_runtime(enabled=False, delay_seconds=0.0) is False
    assert unassign_colab_runtime(enabled=True, delay_seconds=0.0) is False
