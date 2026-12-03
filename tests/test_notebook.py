"""Validate nbformat structure and key guardrails in notebooks/01_week1_smoke_sw900.ipynb."""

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

    # Optional nbformat schema validation if installed
    try:
        import nbformat

        nb = nbformat.reads(NB_PATH.read_text(encoding="utf-8"), as_version=4)
        nbformat.validate(nb)
    except ImportError:
        pass

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    assert "/content/hf_cache" in full_source
    assert "unassign_colab_runtime" in full_source
    assert "AUTO_UNASSIGN = True" in full_source
    assert "vllm" in full_source.lower()
    assert "evaluate_gate1" in full_source
    assert "decoders/tahoe" in full_source or 'load_pretrained_decoder("tahoe"' in full_source
