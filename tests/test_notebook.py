"""Validate nbformat structure and dual-mode guardrails in notebooks/01_week1_smoke_sw900.ipynb."""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "01_week1_smoke_sw900.ipynb"
TIER1_NB_PATH = REPO_ROOT / "notebooks" / "02_tier1_sw900_100drugs.ipynb"
TIER2_NB_PATH = REPO_ROOT / "notebooks" / "03_tier2_geo_lusc_prep.ipynb"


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
    assert "sys.executable" in full_source
    assert "importlib.invalidate_caches()" in full_source
    assert "sys.path.insert(0, src_dir)" in full_source
    assert "model_path=str(local_model_dir)" in full_source
    assert "disable_cutedsl_warmup=True" in full_source
    assert 'os.environ.get("VLLM_ENFORCE_EAGER", "1")' in full_source
    assert "week1_sw900_active_top20_v2.npz" in full_source
    assert "week1_sw900_vllm_bf16_v2.jsonl" in full_source
    assert "extract_sw900_active_subset" in full_source
    assert "chunk_size=5" in full_source
    assert 'os.environ.get("PARITY_N_DRUGS", "3")' in full_source
    assert "vllm_token_stats" in full_source
    assert "vllm_median_latency" in full_source
    assert "Free VRAM after vLLM close" in full_source
    assert "vllm" in full_source.lower()
    assert "evaluate_gate1" in full_source
    assert 'load_pretrained_decoder("tahoe"' in full_source


def test_tier1_notebook_valid_nbformat_and_dual_phase_guardrails():
    raw = json.loads(TIER1_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 12

    import nbformat

    nb = nbformat.reads(TIER1_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    # Phase A (CPU High-RAM, 0 GPU CUs)
    assert "PHASE A" in full_source
    assert "extract_tier1_sw900_full_plates" in full_source
    assert "tier1_sw900_active_top100.npz" in full_source
    assert "tier1_sw900_manifest.csv" in full_source
    assert "summarize_split_half_distribution" in full_source
    # Phase B (L4 GPU)
    assert "PHASE B" in full_source
    assert "/content/hf_cache" in full_source
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    assert 'Path("/content/drive/MyDrive").is_dir()' in full_source
    assert "should_auto_unassign" in full_source
    assert "unassign_colab_runtime" in full_source
    assert "resolve_vllm_cudagraph_only" in full_source
    assert "VLLM_PROBE_CUDAGRAPH_ONLY" in full_source
    assert 'os.environ.get("VLLM_ENFORCE_EAGER", "1")' in full_source
    assert "tier1_sw900_100drugs_vllm_bf16.jsonl" in full_source
    assert "VLLM_CHUNK_SIZE" in full_source
    assert "include_zero_delta=True" in full_source
    assert "summarize_tier1_evaluation" in full_source
    assert "tier1_sw900_100drugs_per_drug.csv" in full_source
    assert "tier1_sw900_100drugs_summary.json" in full_source


def test_tier2_notebook_valid_nbformat_and_cpu_guardrails():
    raw = json.loads(TIER2_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 10
    # CPU High-RAM notebook (0 GPU CUs): must not pin a GPU type
    assert "gpuType" not in raw["metadata"].get("colab", {})

    import nbformat

    nb = nbformat.reads(TIER2_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    assert "/content/drive/MyDrive/cellgemma-lusc-bench" in full_source
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    assert 'Path("/content/drive/MyDrive").is_dir()' in full_source
    assert "should_auto_unassign" in full_source
    assert "unassign_colab_runtime" in full_source
    assert "[bio]" in full_source
    assert "download_tier2_study_files" in full_source
    assert "run_tier2_harmonization" in full_source
    assert "build_l1000_hcc15_audit_bundle" in full_source
    assert "build_tier2_drug_fingerprints" in full_source
    assert "fetch_uniprot_canonical_sequence" in full_source
    assert "extract_esm2_embeddings" in full_source
