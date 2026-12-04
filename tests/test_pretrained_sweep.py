"""Unit tests for the 6-decoder naive pretrained sweep and strict HCC15 quarantine isolation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord, Tier2LUSCBundle
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle
from cellgemma_lusc.decoder.expression_decoder import ExpressionDecoder
from cellgemma_lusc.decoder.pretrained_sweep import (
    PRETRAINED_SWEEP_DECODERS,
    sweep_pretrained_decoders,
)
from cellgemma_lusc.prompts.tier2_prompts import QUARANTINED_STRATUM


def _dummy_decoder(seed: int) -> ExpressionDecoder:
    torch.manual_seed(seed)
    dec = ExpressionDecoder()
    dec.eval()
    return dec


def _make_contrast(cid: str, acc: str, stratum: str, cell_line: str, pert: str, ptype: str, bonus: bool = False) -> Tier2ContrastRecord:
    n_genes = 16
    ctrl_cp10k = np.linspace(0.5, 4.0, n_genes, dtype=np.float32)
    ctrl_log2 = ctrl_cp10k * 1.5
    delta = np.linspace(-1.0, 1.0, n_genes, dtype=np.float32)
    return Tier2ContrastRecord(
        contrast_id=cid,
        accession=acc,
        stratum=stratum,
        assay_type="bulk_rna_seq",
        cell_line=cell_line,
        perturbation=pert,
        perturbation_type=ptype,
        dose="1 uM",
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
        pert_log2_cpm=ctrl_log2 + delta,
        delta_lfc=delta,
        padj=np.full(n_genes, 0.01, dtype=np.float32),
        mapped_genes=n_genes,
        gene_coverage_frac=1.0,
        split_half_r=0.85,
        n_degs_fdr05=n_genes,
        n_degs_fdr05_lfc05=8,
        pca_separable=True,
        gate2_pass=True,
        gate2_reason="pass",
    )


def test_six_decoder_sweep_from_jsonl_and_quarantine_isolation(tmp_path):
    genes = [f"G{i}" for i in range(16)]
    contrasts = [
        _make_contrast("C_CHEM", "GSE192870", "core_in_vitro", "NCI-H520", "Palbociclib", "drug"),
        _make_contrast("C_XENO", "GSE292426", "in_vivo_xenograft", "NCI-H1703", "Sapanisertib", "drug"),
        _make_contrast("C_CALU1", "GSE247512", "core_in_vitro", "Calu-1", "Trametinib", "drug"),
        _make_contrast("C_KD", "GSE354489", "core_in_vitro", "SK-MES-1", "NFE2L2", "gene_knockdown"),
        _make_contrast("C_OE", "GSE283955", "core_in_vitro", "NCI-H1703", "CREB3L1", "gene_activation"),
        _make_contrast("C_CYTO", "GSE150300", "core_in_vitro_exploratory_n1", "NCI-H1703", "IFNG", "cytokine"),
        _make_contrast("C_PRMT", "GSE162676", "audit_arm_cross_line_prmt1i", "EBC-1", "GSK3368712", "drug"),
        _make_contrast("C_BONUS", "GSE221430", "core_in_vitro", "HCC-95", "BIRC6", "gene_knockdown", bonus=True),
    ]
    bundle = Tier2LUSCBundle(genes=genes, contrasts=contrasts)

    ckpt_path = tmp_path / "tier2_stage1.jsonl"
    store = JsonlCheckpointStore(ckpt_path)
    for c in contrasts:
        store.append(
            {
                "prompt_id": f"tier2_{c.contrast_id}__mean_global__raw_log2cpm",
                "generations": ["+G14 +G15 -G0 -G1", "+G13 +G15 -G0 -G2"],
                "generated_tokens": [8, 8],
                "is_truncated": [False, False],
                "metadata": {"contrast_id": c.contrast_id, "prior_mode": "mean_global"},
            }
        )

    audit_ckpt = tmp_path / "hcc15_audit.jsonl"
    audit_store = JsonlCheckpointStore(audit_ckpt)
    audit_store.append(
        {
            "prompt_id": "audit_hcc15_l1000_SIG1__mean_global",
            "generations": ["+G14 -G1"],
            "generated_tokens": [4],
            "is_truncated": [False],
            "metadata": {"sig_id": "SIG1", "prior_mode": "mean_global"},
        }
    )
    l1000_bundle = L1000HCC15AuditBundle(
        genes=genes,
        sig_ids=["SIG1"],
        pert_ids=["BRD-1"],
        pert_inames=["Palbociclib"],
        pert_doses=["10 uM"],
        pert_times=["6 h"],
        ctl_vehicle_sig_ids=["CTL1"],
        modz_matrix=np.ones((1, 16), dtype=np.float32),
        landmark_mask=np.ones(16, dtype=bool),
        measured_mask=np.ones(16, dtype=bool),
        n_landmark_mapped=16,
        n_total_mapped=16,
        quarantined_audit_arm=True,
    )

    decoders_override = {
        name: (_dummy_decoder(i + 1), {g: 0.05 * (i + 1) for g in genes})
        for i, name in enumerate(PRETRAINED_SWEEP_DECODERS)
    }

    sweep = sweep_pretrained_decoders(
        bundle=bundle,
        checkpoint_path_or_records=ckpt_path,
        decoder_names=PRETRAINED_SWEEP_DECODERS,
        scaling_views=("raw_log2cpm", "tahoe_depth_S1543", "replogle_depth_S12142"),
        decoders_override=decoders_override,
        hcc15_audit_bundle=l1000_bundle,
        hcc15_ctrl_expr=np.linspace(1.0, 3.0, 16, dtype=np.float32),
        hcc15_checkpoint_path_or_records=audit_ckpt,
        require_all_contrasts=True,
    )

    assert len(sweep["unseen_runs"]) == 6 * 3
    assert set(sweep["audit_arm_runs"].keys()) == set(PRETRAINED_SWEEP_DECODERS)

    sample_run = sweep["unseen_runs"][("tahoe", "tahoe_depth_S1543")]
    assert sample_run.pred_deltas.shape == (8, 16)
    assert sample_run.quarantined_audit_arm is False
    assert set(sample_run.strata) == {
        "in_vitro_chemical",
        "xenograft_chemical",
        "kras_g12c_calu1",
        "genetic_kd_ko",
        "genetic_oe",
        "cytokine_exploratory",
        "cross_line_prmt1",
        "bonus_unseen_lusc",
    }

    audit_run = sweep["audit_arm_runs"]["l1000"]
    assert audit_run.quarantined_audit_arm is True
    assert audit_run.strata == [QUARANTINED_STRATUM]
    with pytest.raises(ValueError, match="Quarantined audit arm"):
        audit_run.assert_not_quarantined()


def test_quarantined_contrast_rejected_inside_unseen_bundle():
    genes = [f"G{i}" for i in range(8)]
    bad_rec = _make_contrast("GSE92742_HCC15", "GSE92742", "audit_arm_l1000_cross_assay", "HCC-15", "Drug", "drug")
    bad_rec.ctrl_log1p_cp10k = np.ones(8, dtype=np.float32)
    bad_rec.ctrl_log2_cpm = np.ones(8, dtype=np.float32)
    bad_rec.pert_log2_cpm = np.ones(8, dtype=np.float32)
    bad_rec.delta_lfc = np.zeros(8, dtype=np.float32)
    bad_rec.padj = np.ones(8, dtype=np.float32)
    bundle = Tier2LUSCBundle(genes=genes, contrasts=[bad_rec])

    with pytest.raises(ValueError, match="Quarantined contrast"):
        sweep_pretrained_decoders(
            bundle=bundle,
            checkpoint_path_or_records={},
            decoder_names=("tahoe",),
            decoders_override={"tahoe": (_dummy_decoder(1), {g: 0.0 for g in genes})},
        )
