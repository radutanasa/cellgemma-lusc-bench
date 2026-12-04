"""Unit tests for Tier 2 unseen-LUSC Table M.2 prompt construction, strata, and scaling views."""

from __future__ import annotations

import numpy as np
import pytest

from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord, Tier2LUSCBundle
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle
from cellgemma_lusc.prompts.tier2_prompts import (
    QUARANTINED_STRATUM,
    assign_tier2_eval_stratum,
    build_hcc15_l1000_audit_prompt_items,
    build_tier2_prompt_items,
    compute_ctrl_expression_view,
    format_tier2_perturbation_text,
    is_contrast_unseen_cell_line,
    parse_concentration_um_list,
)


def _make_record(
    *,
    cid: str,
    acc: str,
    stratum: str,
    cell_line: str,
    perturbation: str,
    ptype: str,
    dose: str = "1 uM",
    bonus: bool = False,
    n_genes: int = 12,
) -> Tier2ContrastRecord:
    rng = np.random.default_rng(abs(hash(cid)) % (2**32))
    ctrl_cp10k = rng.uniform(0.5, 6.0, size=n_genes).astype(np.float32)
    ctrl_log2 = (ctrl_cp10k * 1.4).astype(np.float32)
    delta = rng.normal(0.0, 0.8, size=n_genes).astype(np.float32)
    return Tier2ContrastRecord(
        contrast_id=cid,
        accession=acc,
        stratum=stratum,
        assay_type="bulk_rna_seq",
        cell_line=cell_line,
        perturbation=perturbation,
        perturbation_type=ptype,
        dose=dose,
        timepoint="24 h",
        n_ctrl=3,
        n_pert=3,
        ready_for_deseq2=True,
        de_method="pydeseq2",
        sign_flipped=False,
        in_original_plan=not bonus,
        bonus_unseen_lusc=bonus,
        ctrl_log1p_cp10k=ctrl_cp10k,
        ctrl_log2_cpm=ctrl_log2,
        pert_log2_cpm=(ctrl_log2 + delta).astype(np.float32),
        delta_lfc=delta,
        padj=np.full(n_genes, 0.01, dtype=np.float32),
        mapped_genes=n_genes,
        gene_coverage_frac=1.0,
        split_half_r=0.82,
        n_degs_fdr05=n_genes,
        n_degs_fdr05_lfc05=6,
        pca_separable=True,
        gate2_pass=True,
        gate2_reason="pass",
    )


def _sample_kg() -> dict[str, str]:
    return {
        "NFE2L2": "NFE2L2 regulates KEAP1 oxidative stress response.",
        "GOLIM4": "GOLIM4 mediates Golgi trafficking.",
        "PPM1G": "PPM1G regulates pre-mRNA splicing.",
        "BIRC6": "BIRC6 inhibits apoptosis via IAP domain.",
        "CREB3L1": "CREB3L1 activates ER stress transcription.",
        "SERPINB5": "SERPINB5 suppresses tumor invasion.",
        "IFNG": "IFNG activates JAK-STAT interferon signaling.",
    }


def _sample_bundle() -> Tier2LUSCBundle:
    genes = [f"GENE{i}" for i in range(12)]
    contrasts = [
        _make_record(
            cid="GSE192870_H520_palbociclib",
            acc="GSE192870",
            stratum="core_in_vitro",
            cell_line="NCI-H520",
            perturbation="Palbociclib",
            ptype="drug",
            dose="1 uM",
        ),
        _make_record(
            cid="GSE192870_H520_blu9931_palbociclib",
            acc="GSE192870",
            stratum="core_in_vitro",
            cell_line="NCI-H520",
            perturbation="BLU9931 + Palbociclib",
            ptype="drug_combo",
            dose="1 uM + 1 uM",
        ),
        _make_record(
            cid="GSE292426_H1703_sapanisertib_eipa",
            acc="GSE292426",
            stratum="in_vivo_xenograft",
            cell_line="NCI-H1703",
            perturbation="Sapanisertib + EIPA",
            ptype="drug_combo",
            dose="1 mg/kg + 0.75 mg/kg in vivo",
        ),
        _make_record(
            cid="GSE247512_Calu1_trametinib_d2",
            acc="GSE247512",
            stratum="core_in_vitro",
            cell_line="Calu-1",
            perturbation="Trametinib",
            ptype="drug",
            dose="0.01 uM",
        ),
        _make_record(
            cid="GSE354489_SKMES1_NFE2L2_sirna",
            acc="GSE354489",
            stratum="core_in_vitro",
            cell_line="SK-MES-1",
            perturbation="NFE2L2",
            ptype="gene_knockdown",
            dose="n/a",
        ),
        _make_record(
            cid="GSE283955_H1703_CREB3L1_oe",
            acc="GSE283955",
            stratum="core_in_vitro",
            cell_line="NCI-H1703",
            perturbation="CREB3L1",
            ptype="gene_activation",
            dose="n/a",
        ),
        _make_record(
            cid="GSE150300_H1703_IFNG",
            acc="GSE150300",
            stratum="core_in_vitro_exploratory_n1",
            cell_line="NCI-H1703",
            perturbation="IFNG",
            ptype="cytokine",
            dose="20 ng/mL",
        ),
        _make_record(
            cid="GSE162676_SW900_gsk3368712",
            acc="GSE162676",
            stratum="audit_arm_cross_line_prmt1i",
            cell_line="SW 900",
            perturbation="GSK3368712",
            ptype="drug",
            dose="2 uM",
        ),
        _make_record(
            cid="GSE221430_HCC95_BIRC6_crispr_ko",
            acc="GSE221430",
            stratum="core_in_vitro",
            cell_line="HCC-95",
            perturbation="BIRC6",
            ptype="gene_knockdown",
            dose="n/a",
            bonus=True,
        ),
    ]
    return Tier2LUSCBundle(genes=genes, contrasts=contrasts)


def test_strata_assignment_and_unseen_flags():
    bundle = _sample_bundle()
    strata = {c.contrast_id: assign_tier2_eval_stratum(c) for c in bundle.contrasts}
    assert strata["GSE192870_H520_palbociclib"] == "in_vitro_chemical"
    assert strata["GSE192870_H520_blu9931_palbociclib"] == "in_vitro_chemical"
    assert strata["GSE292426_H1703_sapanisertib_eipa"] == "xenograft_chemical"
    assert strata["GSE247512_Calu1_trametinib_d2"] == "kras_g12c_calu1"
    assert strata["GSE354489_SKMES1_NFE2L2_sirna"] == "genetic_kd_ko"
    assert strata["GSE283955_H1703_CREB3L1_oe"] == "genetic_oe"
    assert strata["GSE150300_H1703_IFNG"] == "cytokine_exploratory"
    assert strata["GSE162676_SW900_gsk3368712"] == "cross_line_prmt1"
    assert strata["GSE221430_HCC95_BIRC6_crispr_ko"] == "bonus_unseen_lusc"

    unseen = {c.contrast_id: is_contrast_unseen_cell_line(c) for c in bundle.contrasts}
    assert unseen["GSE162676_SW900_gsk3368712"] is False
    assert unseen["GSE192870_H520_palbociclib"] is True


def test_all_five_tier2_modality_prompt_formats():
    bundle = _sample_bundle()
    kg = _sample_kg()
    by_id = {c.contrast_id: c for c in bundle.contrasts}

    # 1. Single drug
    single_txt, meta_s = format_tier2_perturbation_text(by_id["GSE192870_H520_palbociclib"], kg)
    assert single_txt.startswith("Drug name: Palbociclib\nDrug SMILES: ")
    assert single_txt.endswith("\nConcentration: 1 uM")
    assert meta_s["modality_prompt_schema"] == "single_drug"
    assert meta_s["concentration_imputed"] is False

    # 2. Drug combination (two full drug blocks separated by a newline)
    combo_txt, meta_c = format_tier2_perturbation_text(
        by_id["GSE192870_H520_blu9931_palbociclib"], kg
    )
    assert combo_txt.count("Drug name:") == 2
    assert combo_txt.count("Drug SMILES:") == 2
    assert combo_txt.count("Concentration: 1 uM") == 2
    assert meta_c["modality_prompt_schema"] == "drug_combo"

    # Non-molar xenograft combo imputes default concentration cleanly
    xeno_txt, meta_x = format_tier2_perturbation_text(
        by_id["GSE292426_H1703_sapanisertib_eipa"], kg, default_concentration_um=1.0
    )
    assert xeno_txt.count("Drug name:") == 2
    assert meta_x["concentration_imputed"] is True

    # 3. Genetic knockdown/KO
    kd_txt, meta_kd = format_tier2_perturbation_text(by_id["GSE354489_SKMES1_NFE2L2_sirna"], kg)
    assert kd_txt == f"Gene knockdown: {kg['NFE2L2']}"
    assert meta_kd["modality_prompt_schema"] == "gene_knockdown"

    # 4. Genetic OE/activation
    oe_txt, meta_oe = format_tier2_perturbation_text(by_id["GSE283955_H1703_CREB3L1_oe"], kg)
    assert oe_txt == f"Gene activation: {kg['CREB3L1']}"
    assert meta_oe["modality_prompt_schema"] == "gene_activation"

    # 5. Epithelial cytokine
    cyto_txt, meta_cyto = format_tier2_perturbation_text(by_id["GSE150300_H1703_IFNG"], kg)
    assert cyto_txt == f"IFNG\n{kg['IFNG']}"
    assert meta_cyto["modality_prompt_schema"] == "cytokine"


def test_parse_concentration_units():
    assert parse_concentration_um_list("10 nM", 1) == ([0.01], False)
    assert parse_concentration_um_list("5 uM + 25 uM", 2) == ([5.0, 25.0], False)
    assert parse_concentration_um_list("2 mM", 1) == ([2000.0], False)
    assert parse_concentration_um_list("IC50", 1, default_um=1.0) == ([1.0], True)


def test_prior_modes_and_scaling_view_rank_invariance():
    bundle = _sample_bundle()
    kg = _sample_kg()
    mean_global = {g: 0.1 for g in bundle.genes}

    items_mg, base_mg = build_tier2_prompt_items(
        bundle, kg, mean_delta_global=mean_global, prior_mode="mean_global", scaling_view="raw_log2cpm"
    )
    assert len(items_mg) == len(bundle.contrasts)
    assert base_mg.shape == (len(bundle.contrasts), len(bundle.genes))
    assert "Mean Global prediction:" in items_mg[0]["prompt"]

    items_np, _ = build_tier2_prompt_items(
        bundle, kg, prior_mode="no_prior", scaling_view="tahoe_depth_S1543"
    )
    assert len(items_np) == len(bundle.contrasts)
    assert "Mean Global prediction:" not in items_np[0]["prompt"]
    assert "Source:" in items_np[0]["prompt"]

    # mean_pert only keeps contrasts whose drug has a seen-drug prior
    pert_priors = {
        "Palbociclib": {g: 0.25 for g in bundle.genes},
        "Trametinib": {g: -0.25 for g in bundle.genes},
    }
    items_mp, _ = build_tier2_prompt_items(
        bundle, kg, pert_mean_deltas=pert_priors, prior_mode="mean_pert", require_pert_prior=True
    )
    assert {it["perturbation"] for it in items_mp} == {"Palbociclib", "Trametinib"}
    assert all("Mean Perturbation prediction:" in it["prompt"] for it in items_mp)

    # Monotonic depth scaling preserves exact gene rank order
    rec = bundle.contrasts[0]
    v_cp10k = compute_ctrl_expression_view(rec, "log1p_cp10k")
    v_tahoe = compute_ctrl_expression_view(rec, "tahoe_depth_S1543")
    v_repl = compute_ctrl_expression_view(rec, "replogle_depth_S12142")
    assert np.array_equal(np.argsort(-v_cp10k), np.argsort(-v_tahoe))
    assert np.array_equal(np.argsort(-v_cp10k), np.argsort(-v_repl))
    assert float(np.sum(np.expm1(v_tahoe))) == pytest.approx(1543.0, rel=1e-4)
    assert float(np.sum(np.expm1(v_repl))) == pytest.approx(12142.0, rel=1e-4)


def test_hcc15_l1000_audit_prompts_strictly_quarantined():
    genes = [f"GENE{i}" for i in range(10)]
    l1000_bundle = L1000HCC15AuditBundle(
        genes=genes,
        sig_ids=["SIG1", "SIG2", "SIG3"],
        pert_ids=["BRD-1", "BRD-2", "BRD-3"],
        pert_inames=["Palbociclib", "Trametinib", "UnknownBad"],
        pert_doses=["10 uM", "1 uM", "10 uM"],
        pert_times=["6 h", "6 h", "6 h"],
        ctl_vehicle_sig_ids=["CTL1"],
        modz_matrix=np.ones((3, 10), dtype=np.float32),
        landmark_mask=np.ones(10, dtype=bool),
        measured_mask=np.ones(10, dtype=bool),
        n_landmark_mapped=10,
        n_total_mapped=10,
        quarantined_audit_arm=True,
    )
    items, baselines = build_hcc15_l1000_audit_prompt_items(
        l1000_bundle=l1000_bundle,
        ctrl_expr=np.linspace(1.0, 5.0, 10, dtype=np.float32),
        smiles_lookup={"brd-1": "CCO", "trametinib": "CCN", "brd-3": "-666"},
        mean_delta_global={g: 0.05 for g in genes},
        prior_mode="mean_global",
        max_signatures=5,
    )
    assert len(items) == 2  # BRD-3 skipped due to '-666'
    assert baselines.shape == (2, 10)
    assert all(it["quarantined_audit_arm"] is True for it in items)
    assert all(it["eval_stratum"] == QUARANTINED_STRATUM for it in items)
    assert all(it["is_unseen_cell_line"] is False for it in items)
