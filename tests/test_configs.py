"""Verify YAML configuration schemas and completeness."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def test_datasets_yaml_complete():
    cfg = yaml.safe_load((CONFIGS_DIR / "datasets.yaml").read_text(encoding="utf-8"))
    assert cfg["tier1"]["cell_line_id"] == "CVCL_1731"
    assert cfg["tier1"]["library_scale"] == 1543.0
    assert cfg["tier1"]["smoke_top_n_drugs"] == 20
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
    assert {"GSE207422", "GSE243013", "GSE154826", "GSE176021"} == tier3_accs

    excluded = {e["identifier"] for e in cfg["exclusions"]}
    assert {"NCI-H226", "GSE240468", "GSE239585", "GSE148071"} == excluded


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


def test_tier3_datasets_yaml_audited_fixes():
    raw_text = (CONFIGS_DIR / "datasets.yaml").read_text(encoding="utf-8")
    assert "www.ncbi.nlm.nih.gov/geo/download/" not in raw_text

    cfg = yaml.safe_load(raw_text)
    cohorts = {c["accession"]: c for c in cfg["tier3"]["cohorts"]}

    assert set(cohorts.keys()) == {"GSE207422", "GSE243013", "GSE154826", "GSE176021"}
    assert "GSE148071" not in cohorts

    # GSE207422: Hu et al., Genome Medicine 2023 (PMID 36869384), BD Rhapsody whole TME
    gse207 = cohorts["GSE207422"]
    assert gse207["citation"] == "Hu et al., Genome Medicine 2023"
    assert gse207["pmid"] == "36869384"
    assert gse207["platform"] == "BD Rhapsody"
    assert gse207["n_lusc_scrna_samples"] == 7
    assert gse207["n_lusc_scrna_cells"] == 46922
    assert gse207["overlap_status"] == "confirmed_unseen"
    assert gse207["library_scale"] == 1543.0
    assert gse207["compartments"] == [
        "whole_tme",
        "t_nk",
        "b_plasma",
        "myeloid",
        "epithelial_tumor",
        "stromal",
    ]

    # All Tier 3 cohorts align with TIER3_TARGET_SUM = 1543.0 and canonical compartment names
    for acc in ("GSE243013", "GSE154826"):
        assert cohorts[acc]["library_scale"] == 1543.0
        assert cohorts[acc]["compartments"] == ["t_nk", "b_plasma", "myeloid"]
    assert cohorts["GSE176021"]["library_scale"] == 1543.0

    # GSE243013: 151/180 clean anti-PD-1 + chemo LUSC, 7 chemo-only, 18 targeted excluded, GSE154826 baseline
    gse243 = cohorts["GSE243013"]
    assert gse243["citation"] == "Liu et al., Cell 2025"
    assert gse243["pmid"] == "40147443"
    assert gse243["n_lusc_patients_total"] == 180
    assert gse243["n_lusc_cd45_cells_total"] == 918064
    assert gse243["n_lusc_patients"] == 151
    assert gse243["n_lusc_cd45_cells"] == 742762
    assert gse243["clean_primary_response_breakdown"] == {
        "pcr": 66,
        "mpr": 24,
        "non_mpr": 60,
        "unknown": 1,
    }
    assert gse243["sensitivity_strata"]["chemo_only_comparator"]["n_patients"] == 7
    assert gse243["sensitivity_strata"]["anti_pd1_targeted_no_chemo"]["n_patients"] == 18
    assert gse243["paired_untreated_baselines"] == ["GSE154826", "GSE207422_P01"]
    assert gse243["matrix_orientation"] == "cells_by_genes_transposed"
    assert gse243["metadata_unknown_typo"] == "unknowm"

    # GSE154826: Leader/Grout/Merad Cancer Cell 2021 (PMID 34767762), 5 naive LUSC, 35,679 core immune cells
    gse154 = cohorts["GSE154826"]
    assert gse154["role"] == "tier3b_untreated_lusc_immune_baseline"
    assert gse154["pmid"] == "34767762"
    assert gse154["treatment_naive"] is True
    assert gse154["n_lusc_patients"] == 5
    assert gse154["lusc_patient_ids"] == ["377", "522", "584", "706", "714"]
    assert gse154["n_core_immune_cells"] == 35679
    assert sum(gse154["core_immune_breakdown"].values()) == 35679
    assert len(gse154["amp_batch_ids_all_3prime_v2"]) == 12
    assert len(gse154["amp_batch_ids_balanced_6"]) == 6

    # GSE176021: 4 paired LUSC, 138,759 CD3+ T cells, 2 Adenosquamous & 10 LUAD excluded, T-cell-stratified Delta_leak
    gse176 = cohorts["GSE176021"]
    assert gse176["pmid"] == "34290408"
    assert gse176["overlap_status"] == "confirmed_in_training_set"
    assert gse176["tisch_training_id"] == "NSCLC_GSE176021_aPD1"
    assert gse176["n_lusc_patients"] == 4
    assert gse176["n_paired_lusc_patients"] == 4
    assert gse176["n_lusc_cd3_cells"] == 138759
    assert gse176["n_adenosquamous_excluded"] == 2
    assert gse176["n_luad_excluded"] == 10
    assert gse176["t_cell_only"] is True
    assert gse176["delta_leak_compartment"] == "t_nk"

    # Explicit exclusion record for GSE148071 (replaced by GSE154826 due to TISCH2 leakage)
    exclusions_by_id = {e["identifier"]: e for e in cfg["exclusions"]}
    gse148_excl = exclusions_by_id["GSE148071"]
    assert gse148_excl["tisch_training_id"] == "NSCLC_GSE148071"
    assert gse148_excl["replaced_by"] == "GSE154826"
    assert "TISCH2" in gse148_excl["reason"]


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
