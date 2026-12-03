"""Validate nbformat structure and dual-mode guardrails in notebooks/01_week1_smoke_sw900.ipynb."""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "01_week1_smoke_sw900.ipynb"


def test_week1_notebook_valid_nbformat_and_guardrails():
    raw = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 8
    assert raw["metadata"]["colab"]["gpuType"] == "L4"

    import nbformat

    nb = nbformat.reads(NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    assert "/content/hf_cache" in full_source
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    assert 'Path("/content/drive/MyDrive").is_dir()' in full_source
    assert "should_auto_unassign" in full_source
    assert "unassign_colab_runtime" in full_source
    assert "vllm" in full_source.lower()
    assert "evaluate_gate1" in full_source
    assert 'load_pretrained_decoder("tahoe"' in full_source
