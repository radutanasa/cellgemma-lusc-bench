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
    audit_arms = cfg["tier2"]["audit_arms"]
    assert len(studies) + len(audit_arms) == 18

    # 19 original primary core in-vitro contrasts + 2 trajectory timepoints + 2 bonus unseen LUSC = 23
    primary_core_contrasts = [
        c
        for s in studies
        if s["stratum"].startswith("core_in_vitro")
        for c in s["contrasts"]
        if c.get("in_original_plan", True) and c.get("primary_timepoint", True)
    ]
    assert len(primary_core_contrasts) == 19

    all_tier2_contrasts = [c for s in studies + audit_arms for c in s.get("contrasts", [])]
    assert len(all_tier2_contrasts) == 36
    assert sum(1 for c in all_tier2_contrasts if c.get("in_original_plan", True)) == 34
    assert sum(1 for c in all_tier2_contrasts if c.get("bonus_unseen_lusc", False)) == 2
    assert sum(1 for c in all_tier2_contrasts if c.get("ready_for_deseq2", False)) == 23

    # Verify audit arms and explicit exclusions
    audit_accs = {a["accession"] for a in audit_arms}
    assert {"GSE162676", "GSE92742"} <= audit_accs

    tier3_accs = {c["accession"] for c in cfg["tier3"]["cohorts"]}
    assert {"GSE207422", "GSE243013", "GSE148071", "GSE176021"} == tier3_accs

    excluded = {e["identifier"] for e in cfg["exclusions"]}
    assert {"NCI-H226", "GSE240468", "GSE239585"} == excluded


def test_tier2_datasets_yaml_audited_fixes():
    raw_text = (CONFIGS_DIR / "datasets.yaml").read_text(encoding="utf-8")
    # Never use reCAPTCHA-prone www.ncbi.nlm.nih.gov/geo/download/ URLs
    assert "www.ncbi.nlm.nih.gov/geo/download/" not in raw_text

    cfg = yaml.safe_load(raw_text)["tier2"]
    assert cfg["ncbi_grch38_annotation_url"].startswith("https://ftp.ncbi.nlm.nih.gov/geo/")

    by_acc = {s["accession"]: s for s in cfg["studies"] + cfg["audit_arms"]}

    # GSE279133: binary OLE2 .xls, sheet name, literal 'H1703_ Combo_rep2', doses 5/25 uM, 24h
    gse279 = by_acc["GSE279133"]
    assert gse279["format"] == "binary_ole2_biff8_xls.gz"
    assert gse279["sheet_name"] == "invitro_1dtx_count_file"
    combo_c = next(c for c in gse279["contrasts"] if c["perturbation_type"] == "drug_combo")
    assert "H1703_ Combo_rep2" in combo_c["treated_columns"]
    assert combo_c["concentration_um"] == [5.0, 25.0]
    assert combo_c["duration_h"] == 24

    # GSE354488: CDDO-Me + sign_flip=True
    gse354 = by_acc["GSE354488"]
    assert gse354["sign_flip"] is True
    assert gse354["contrasts"][0]["perturbation"] == "CDDO-Me"
    assert gse354["contrasts"][0]["sign_flip"] is True

    # GSE292426: log2_cpm floats, ready_for_deseq2=False, duplicate H2170_Veh_1 fix
    gse292 = by_acc["GSE292426"]
    assert gse292["count_type"] == "log2_cpm"
    assert gse292["is_log2_transformed"] is True
    assert all(c["ready_for_deseq2"] is False for c in gse292["contrasts"])
    assert gse292["duplicate_header_fix"]["duplicate_column"] == "H2170_Veh_1"

    # GSE221430: fixed logCPM filename (no _RNAseq) + HCC-15 and bonus HCC-95
    gse221 = by_acc["GSE221430"]
    assert any(u.endswith("GSE221430_BIRC6_rep_collapsed_logCPM.txt.gz") for u in gse221["download_urls"])
    assert not any("_RNAseq_rep_collapsed_logCPM" in u for u in gse221["download_urls"])
    by_line_221 = {c["cell_line"]: c for c in gse221["contrasts"]}
    assert by_line_221["HCC-15"]["in_original_plan"] is True
    assert by_line_221["HCC-95"]["in_original_plan"] is False
    assert by_line_221["HCC-95"]["bonus_unseen_lusc"] is True

    # GSE180712: LK-2 + bonus RERF-LC-AI
    by_line_180 = {c["cell_line"]: c for c in by_acc["GSE180712"]["contrasts"]}
    assert by_line_180["LK-2"]["in_original_plan"] is True
    assert by_line_180["RERF-LC-AI"]["in_original_plan"] is False
    assert by_line_180["RERF-LC-AI"]["bonus_unseen_lusc"] is True

    # GSE237935: NCBI GRCh38 raw integer counts primary
    gse237 = by_acc["GSE237935"]
    assert gse237["preferred_source"] == "ncbi_grch38_raw_counts"
    assert gse237["contrasts"][0]["ready_for_deseq2"] is True

    # GSE302469 (10 uM / 24h), GSE354489 (bulk_3prime_rna_seq), GSE150300 (n=1 exploratory)
    assert by_acc["GSE302469"]["contrasts"][0]["concentration_um"] == 10.0
    assert by_acc["GSE302469"]["contrasts"][0]["duration_h"] == 24
    assert by_acc["GSE354489"]["assay_type"] == "bulk_3prime_rna_seq"
    assert by_acc["GSE150300"]["contrasts"][0]["ready_for_deseq2"] is False

    # GSE162676: NCI-H226 excluded + partial NCBI matched DMSO baselines
    gse162 = by_acc["GSE162676"]
    assert "NCI-H226" in gse162["excluded_lines"]
    assert set(gse162["matched_ncbi_dmso_gsms"].keys()) == {"EBC-1", "NCI-H520", "SK-MES-1", "SW 900"}

    # GSE92742: quarantined L1000 audit arm + Clue S3 range-slicing endpoint
    gse927 = by_acc["GSE92742"]
    assert gse927["quarantined_audit_arm"] is True
    assert gse927["n_trt_cp"] == 362
    assert gse927["n_dmso_controls"] == 17
    assert "macchiato.clue.io/builds/LINCS2020/level5/level5_beta_trt_cp_n720216x12328.gctx" in (
        gse927["clue_s3_lincs2020"]["level5_trt_cp_gctx"]
    )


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
