"""Verify YAML configuration schemas and completeness."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def test_datasets_yaml_complete():
    cfg = yaml.safe_load((CONFIGS_DIR / "datasets.yaml").read_text(encoding="utf-8"))
    assert cfg["tier1"]["cell_line_id"] == "CVCL_1731"
    assert cfg["tier1"]["library_scale"] == 1543.0
    assert cfg["tier1"]["strip_row0_cls_marker"] is True
    assert cfg["tier1"]["high_dose_plate_shard_ranges"] == {
        "plate3": [3240, 3388],
        "plate6": [446, 705],
        "plate9": [1191, 1389],
        "plate12": [1912, 2274],
        "plate14": [2560, 2781],
    }
    assert cfg["tier1"]["tier1_selection"]["top_n_drugs"] == 100
    assert cfg["tier1"]["tier1_selection"]["min_cells"] == 200
    assert cfg["tier1"]["tier1_selection"]["min_ctrl_cells"] == 500
    assert cfg["tier1"]["tier1_selection"]["min_split_half_r"] == 0.60

    studies = cfg["tier2"]["studies"]
    core_contrasts = [
        c
        for s in studies
        if s["stratum"].startswith("core_in_vitro")
        for c in s["contrasts"]
    ]
    assert len(core_contrasts) == 19

    # Verify audit arms and explicit exclusions
    audit_accs = {a["accession"] for a in cfg["tier2"]["audit_arms"]}
    assert {"GSE162676", "GSE92742"} <= audit_accs

    tier3_accs = {c["accession"] for c in cfg["tier3"]["cohorts"]}
    assert {"GSE207422", "GSE243013", "GSE148071", "GSE176021"} == tier3_accs

    excluded = {e["identifier"] for e in cfg["exclusions"]}
    assert {"NCI-H226", "GSE240468", "GSE239585"} == excluded


def test_inference_yaml_sampling_contract():
    cfg = yaml.safe_load((CONFIGS_DIR / "inference.yaml").read_text(encoding="utf-8"))
    assert cfg["sampling"]["temperature"] == 0.7
    assert cfg["sampling"]["top_p"] == 1.0
    assert cfg["sampling"]["max_new_tokens"] == 8192
    assert cfg["sampling"]["eos_tokens"] == ["<eos>", "<turn|>"]
    assert cfg["turn_wrapper"]["add_special_tokens"] is False
    assert set(cfg["prompts"]["preambles"].keys()) == {
        "mean_global",
        "mean_cell_line",
        "mean_perturbation",
        "unconditioned",
    }
    assert set(cfg["precisions"].keys()) == {"bf16", "int8", "nf4"}
    assert cfg["precisions"]["bf16"]["enforce_eager"] is True
    assert cfg["precisions"]["bf16"]["cudagraph_only"] is False


def test_decoder_cv_yaml():
    cfg = yaml.safe_load((CONFIGS_DIR / "decoder_cv.yaml").read_text(encoding="utf-8"))
    assert cfg["decoder_architecture"]["input_dim"] == 12
    assert cfg["decoder_architecture"]["hidden_dims"] == [32, 32, 32]
    assert cfg["decoder_architecture"]["expected_linear_params"] == 2593
    assert cfg["decoder_architecture"]["expected_total_trainable_params"] == 2619
    assert cfg["training"]["alpha_grid"] == [1, 5, 10, 25, 50]
