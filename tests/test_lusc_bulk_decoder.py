"""Unit and integration tests for Tier 2 Assay-Calibrated LUSC Bulk ExpressionDecoder."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.data.geo_lusc import (
    Tier2ContrastRecord,
    Tier2LUSCBundle,
    save_tier2_bundle,
)
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle, save_l1000_hcc15_audit_bundle
from cellgemma_lusc.decoder import (
    DEFAULT_ALPHA_GRID,
    EXPECTED_SAFETENSORS_KEYS,
    ExpressionDecoder,
    LUSCBulkDecoderConfig,
    count_parameters,
    evaluate_gate4_lusc_bulk_decoder,
    evaluate_lusc_decoder_on_hcc15_audit,
    evaluate_nested_cv_result,
    fit_full_tier2_lusc_bulk_decoder,
    load_lusc_bulk_decoder_artifact,
    load_nested_cv_oof_npz,
    load_pretrained_decoder,
    reconstruct_with_lusc_artifact,
    run_alpha_grid_diagnostic_cv,
    run_nested_lusc_bulk_decoder_cv,
    run_posthoc_calibration_ablation_cv,
    save_lusc_bulk_decoder_artifact,
    save_nested_cv_outputs,
)
from cellgemma_lusc.evaluation.benchmark_eval import evaluate_method_contrasts
from cellgemma_lusc.prompts.tier2_prompts import QUARANTINED_STRATUM

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_assay_shifted_bulk_fixture(
    n_genes: int = 40,
    seed: int = 7,
) -> tuple[Tier2LUSCBundle, dict[str, dict], np.ndarray]:
    """Synthetic multi-study / multi-cell-line bulk LUSC bundle with clear rank-amplitude signal.

    True bulk LFCs have amplitude ~3.0 on top-ranked up/down genes and decay monotonically with
    rank. Stage 1 generations list the top up/down genes in rank order. A naive scRNA-scale
    pretrained decoder outputs ~0.2x shrunk amplitudes (calibration_slope ~ 5.0, high DEG MAE),
    giving an unambiguous testbed for assay-calibrated LUSC bulk decoding.
    """
    rng = np.random.default_rng(seed)
    genes = [f"G{i:03d}" for i in range(n_genes)]

    specs = [
        ("C1_H520_PALB", "GSE192870", "core_in_vitro", "NCI-H520", "Palbociclib", "drug"),
        ("C2_H520_CISP", "GSE289045", "core_in_vitro", "NCI-H520", "Cisplatin", "drug"),
        ("C3_H1703_VORI", "GSE302469", "core_in_vitro", "NCI-H1703", "Vorinostat", "drug"),
        ("C4_H1703_MYCI", "GSE279133", "core_in_vitro", "NCI-H1703", "MYCi975", "drug"),
        ("C5_SKMES1_NRF2", "GSE354489", "core_in_vitro", "SK-MES-1", "NFE2L2", "gene_knockdown"),
        ("C6_H2170_CREB", "GSE283955", "core_in_vitro", "NCI-H2170", "CREB3L1", "gene_activation"),
        ("C7_CALU1_TRAM", "GSE247512", "core_in_vitro", "Calu-1", "Trametinib", "drug"),
        ("C8_LK2_SERP", "GSE180712", "core_in_vitro", "LK-2", "SERPINB5", "gene_activation"),
    ]

    contrasts: list[Tier2ContrastRecord] = []
    records: dict[str, dict] = {}
    naive_preds: list[np.ndarray] = []

    # Shared LUSC bulk perturbation baseline response + mismatched scRNA Tahoe prior
    shared_lusc_shift = rng.normal(0.0, 0.35, size=n_genes).astype(np.float32)
    mismatched_tahoe_prior = rng.normal(0.0, 0.18, size=n_genes).astype(np.float32)

    for cid, acc, stratum, cl, pert, ptype in specs:
        ctrl_log2 = rng.uniform(5.0, 9.0, size=n_genes).astype(np.float32)
        ctrl_cp10k = (ctrl_log2 * 0.65).astype(np.float32)

        # Permute which genes are up vs down per contrast so the decoder must learn rank -> bulk LFC
        perm = rng.permutation(n_genes)
        up_idxs = perm[:10]
        dn_idxs = perm[10:20]

        delta = (shared_lusc_shift + rng.normal(0.0, 0.05, size=n_genes)).astype(np.float32)
        padj = np.full(n_genes, 0.5, dtype=np.float32)
        for rank, g_i in enumerate(up_idxs):
            delta[g_i] = float(shared_lusc_shift[g_i] + 3.2 - 0.22 * rank + rng.normal(0.0, 0.08))
            padj[g_i] = 0.001
        for rank, g_i in enumerate(dn_idxs):
            delta[g_i] = float(shared_lusc_shift[g_i] - (3.0 - 0.20 * rank) + rng.normal(0.0, 0.08))
            padj[g_i] = 0.001

        contrasts.append(
            Tier2ContrastRecord(
                contrast_id=cid,
                accession=acc,
                stratum=stratum,
                assay_type="bulk_rna_seq",
                cell_line=cl,
                perturbation=pert,
                perturbation_type=ptype,
                dose="1 uM",
                timepoint="24 h",
                n_ctrl=3,
                n_pert=3,
                ready_for_deseq2=True,
                de_method="pydeseq2",
                sign_flipped=False,
                in_original_plan=True,
                bonus_unseen_lusc=False,
                ctrl_log1p_cp10k=ctrl_cp10k,
                ctrl_log2_cpm=ctrl_log2,
                pert_log2_cpm=(ctrl_log2 + delta).astype(np.float32),
                delta_lfc=delta,
                padj=padj,
                mapped_genes=n_genes,
                gene_coverage_frac=1.0,
                split_half_r=0.90,
                n_degs_fdr05=20,
                n_degs_fdr05_lfc05=20,
                pca_separable=True,
                gate2_pass=True,
                gate2_reason="pass",
            )
        )

        # Generate M=3 stochastic repeats with slight rank jitter around the true ranking
        gens = []
        for rep in range(3):
            up_order = list(up_idxs)
            dn_order = list(dn_idxs)
            if rep == 1:
                up_order[2], up_order[3] = up_order[3], up_order[2]
            elif rep == 2:
                dn_order[1], dn_order[2] = dn_order[2], dn_order[1]
            toks = [f"+{genes[g]}" for g in up_order] + [f"-{genes[g]}" for g in dn_order]
            gens.append(" ".join(toks))

        pid = f"tier2_{cid}__mean_global__raw_log2cpm"
        records[pid] = {
            "prompt_id": pid,
            "generations": gens,
            "generated_tokens": [len(up_idxs) + len(dn_idxs)] * 3,
            "is_truncated": [False] * 3,
            "metadata": {"contrast_id": cid, "prior_mode": "mean_global"},
        }

        # Simulate a naive scRNA-scale pretrained decoder operating on the SAME Stage 1
        # generated tokens (mismatched scRNA ~0.20x amplitude scale + Tahoe prior offset)
        naive = mismatched_tahoe_prior.copy()
        for rep_text in gens:
            rep_vec = np.zeros(n_genes, dtype=np.float32)
            up_r, dn_r = 0, 0
            for tok in rep_text.split():
                g_idx = int(tok[2:])
                if tok.startswith("+"):
                    rep_vec[g_idx] = 0.20 * max(0.2, 3.0 - 0.22 * up_r)
                    up_r += 1
                else:
                    rep_vec[g_idx] = -0.20 * max(0.2, 2.8 - 0.20 * dn_r)
                    dn_r += 1
            naive += rep_vec / len(gens)
        naive_preds.append(naive)

    return Tier2LUSCBundle(genes=genes, contrasts=contrasts), records, np.stack(naive_preds, axis=0)


def test_nested_loso_and_loco_zero_leakage_canary():
    """Mutating a held-out study's true delta_lfc MUST produce bit-for-bit identical OOF preds for it."""
    bundle, records, _ = _build_assay_shifted_bulk_fixture(n_genes=32, seed=11)
    cfg = LUSCBulkDecoderConfig(
        alpha_grid=(1.0, 10.0, 50.0),
        max_epochs=6,
        batch_size=64,
        inner_max_folds=3,
        inner_max_repeats=2,
        seed=42,
        loso_exclude_same_cell_line=True,
        loco_exclude_same_study=True,
    )

    res_loso = run_nested_lusc_bulk_decoder_cv(bundle, records, cv_scheme="loso", config=cfg)
    assert res_loso.leakage_audit_passed is True
    assert bool(np.all(res_loso.covered_mask))
    assert len(res_loso.fold_logs) == 8
    for fl in res_loso.fold_logs:
        assert fl.selected_alpha in cfg.alpha_grid
        assert fl.inner_n_folds >= 1

    # Canary mutation: radically corrupt GSE302469 (NCI-H1703) delta_lfc
    mutated = copy.deepcopy(bundle)
    target_idx = next(i for i, c in enumerate(mutated.contrasts) if c.accession == "GSE302469")
    mutated.contrasts[target_idx].delta_lfc = np.full_like(
        mutated.contrasts[target_idx].delta_lfc, 99.0
    )

    res_mut = run_nested_lusc_bulk_decoder_cv(mutated, records, cv_scheme="loso", config=cfg)
    # The held-out study's own OOF prediction MUST be bit-for-bit identical!
    np.testing.assert_allclose(
        res_mut.pred_deltas[target_idx], res_loso.pred_deltas[target_idx], atol=0.0, rtol=0.0
    )
    assert res_mut.selected_alphas_per_contrast[target_idx] == res_loso.selected_alphas_per_contrast[target_idx]

    # Also verify LOCO canary on cell line SK-MES-1
    res_loco = run_nested_lusc_bulk_decoder_cv(bundle, records, cv_scheme="loco", config=cfg)
    assert res_loco.leakage_audit_passed is True
    assert bool(np.all(res_loco.covered_mask))
    mutated_line = copy.deepcopy(bundle)
    sk_idx = next(i for i, c in enumerate(mutated_line.contrasts) if c.cell_line == "SK-MES-1")
    mutated_line.contrasts[sk_idx].delta_lfc = np.full_like(
        mutated_line.contrasts[sk_idx].delta_lfc, -77.0
    )
    res_loco_mut = run_nested_lusc_bulk_decoder_cv(
        mutated_line, records, cv_scheme="loco", config=cfg
    )
    np.testing.assert_allclose(
        res_loco_mut.pred_deltas[sk_idx], res_loco.pred_deltas[sk_idx], atol=0.0, rtol=0.0
    )


def test_quarantined_hcc15_rejected_from_cv_and_refit_and_isolated_on_audit():
    """Quarantined GSE92742 HCC15 L1000 MUST be rejected from training/CV and isolated on audit."""
    bundle, records, _ = _build_assay_shifted_bulk_fixture(n_genes=24, seed=5)
    bad = copy.deepcopy(bundle.contrasts[0])
    bad.contrast_id = "GSE92742_HCC15_DRUG"
    bad.accession = "GSE92742"
    bad.stratum = "audit_arm_l1000_cross_assay"
    bad.cell_line = "HCC-15"
    bad_bundle = Tier2LUSCBundle(genes=bundle.genes, contrasts=list(bundle.contrasts) + [bad])

    cfg = LUSCBulkDecoderConfig(alpha_grid=(1.0, 10.0), max_epochs=2, batch_size=64)
    with pytest.raises(ValueError, match="Quarantined contrast"):
        run_nested_lusc_bulk_decoder_cv(bad_bundle, records, cv_scheme="loso", config=cfg)
    with pytest.raises(ValueError, match="Quarantined contrast"):
        run_nested_lusc_bulk_decoder_cv(bad_bundle, records, cv_scheme="loco", config=cfg)
    with pytest.raises(ValueError, match="Quarantined contrast"):
        fit_full_tier2_lusc_bulk_decoder(bad_bundle, records, config=cfg)

    # Fit on clean non-quarantined Tier 2 contrasts, then evaluate in strict isolation on HCC15 L1000
    artifact = fit_full_tier2_lusc_bulk_decoder(bundle, records, config=cfg, selected_alpha=5.0)
    assert artifact.metadata["quarantined_data_excluded"] is True
    assert artifact.metadata["parameter_counts"] == {
        "linear": 2593,
        "batchnorm": 26,
        "total_trainable": 2619,
    }

    l1000_bundle = L1000HCC15AuditBundle(
        genes=bundle.genes,
        sig_ids=["SIG_A", "SIG_B"],
        pert_ids=["BRD-A", "BRD-B"],
        pert_inames=["Palbociclib", "Vorinostat"],
        pert_doses=["10 uM", "10 uM"],
        pert_times=["6 h", "6 h"],
        ctl_vehicle_sig_ids=["CTL_1"],
        modz_matrix=np.linspace(-1.0, 1.0, 2 * len(bundle.genes), dtype=np.float32).reshape(
            2, len(bundle.genes)
        ),
        landmark_mask=np.ones(len(bundle.genes), dtype=bool),
        measured_mask=np.ones(len(bundle.genes), dtype=bool),
        n_landmark_mapped=len(bundle.genes),
        n_total_mapped=len(bundle.genes),
        quarantined_audit_arm=True,
    )
    hcc15_records = {
        "audit_hcc15_l1000_SIG_A__mean_global": {
            "prompt_id": "audit_hcc15_l1000_SIG_A__mean_global",
            "generations": [f"+{bundle.genes[-1]} +{bundle.genes[-2]} -{bundle.genes[0]}"],
            "generated_tokens": [3],
            "is_truncated": [False],
            "metadata": {"sig_id": "SIG_A", "prior_mode": "mean_global"},
        },
        "audit_hcc15_l1000_SIG_B__mean_global": {
            "prompt_id": "audit_hcc15_l1000_SIG_B__mean_global",
            "generations": [f"+{bundle.genes[-3]} -{bundle.genes[1]}"],
            "generated_tokens": [2],
            "is_truncated": [False],
            "metadata": {"sig_id": "SIG_B", "prior_mode": "mean_global"},
        },
    }
    run_pred, audit_rows = evaluate_lusc_decoder_on_hcc15_audit(
        artifact,
        l1000_bundle,
        ctrl_expr=np.full(len(bundle.genes), 5.0, dtype=np.float32),
        hcc15_checkpoint_path_or_records=hcc15_records,
    )
    assert run_pred.quarantined_audit_arm is True
    assert run_pred.strata == [QUARANTINED_STRATUM, QUARANTINED_STRATUM]
    assert len(audit_rows) == 2
    assert all(r["quarantined_audit_arm"] is True for r in audit_rows)


def test_calibration_slope_improvement_and_gate4_pass_on_synthetic_bulk():
    """Assay-calibrated LUSC Bulk decoder must substantially improve slope, MAE & DEG R^2 vs naive."""
    bundle, records, naive_preds = _build_assay_shifted_bulk_fixture(n_genes=40, seed=19)
    cfg = LUSCBulkDecoderConfig(
        alpha_grid=DEFAULT_ALPHA_GRID,
        lr=1e-2,
        batch_size=128,
        max_epochs=25,
        early_stopping_patience=5,
        inner_max_folds=3,
        inner_max_repeats=2,
        seed=42,
    )

    loso_res = run_nested_lusc_bulk_decoder_cv(
        bundle, records, cv_scheme="loso", config=cfg, method_name="cellgemma_lusc_bulk_loso"
    )
    loco_res = run_nested_lusc_bulk_decoder_cv(
        bundle, records, cv_scheme="loco", config=cfg, method_name="cellgemma_lusc_bulk_loco"
    )

    cal_rows = evaluate_nested_cv_result(loso_res) + evaluate_nested_cv_result(loco_res)

    # Naive pretrained decoder rows (scRNA-scale shrunk amplitudes)
    pre_rows = evaluate_method_contrasts(
        method_name="cellgemma_tahoe__raw_log2cpm",
        contrast_ids=bundle.contrast_ids,
        pred_deltas=naive_preds,
        true_deltas=bundle.delta_lfc_matrix(),
        strata=["in_vitro_chemical"] * len(bundle.contrasts),
        padj=bundle.padj_matrix(),
        split_half_r=[c.split_half_r for c in bundle.contrasts],
        accessions=[c.accession for c in bundle.contrasts],
        cell_lines=[c.cell_line for c in bundle.contrasts],
        perturbations=[c.perturbation for c in bundle.contrasts],
        is_unseen_cell_line=[True] * len(bundle.contrasts),
        genes=bundle.genes,
    )

    # Alpha sweep (Figure 3b)
    _, alpha_rows = run_alpha_grid_diagnostic_cv(
        bundle, records, cv_scheme="loso", config=cfg
    )
    assert len(alpha_rows) == 5

    gate4 = evaluate_gate4_lusc_bulk_decoder(
        calibrated_rows=cal_rows,
        calibrated_methods=("cellgemma_lusc_bulk_loso", "cellgemma_lusc_bulk_loco"),
        pretrained_rows=pre_rows,
        alpha_sweep_rows=alpha_rows,
        n_boot=200,
        seed=42,
        leakage_audit_passed=True,
    )
    verdict = gate4["gate4_verdict"]
    assert verdict["verdict"] == "PASS", json.dumps(verdict, indent=2)
    assert verdict["passed"] is True
    assert verdict["best_naive_pretrained"]["best_method"] == "cellgemma_tahoe__raw_log2cpm"

    loso_chk = verdict["scheme_checks"]["cellgemma_lusc_bulk_loso"]
    assert loso_chk["criteria"]["calibration_slope_closer_to_1"] is True
    assert loso_chk["criteria"]["deg_mae_improved"] is True
    assert loso_chk["criteria"]["top50_deg_r2_improved"] is True
    # Confirm calibrated slope moved near 1.0 (from naive ~5.0)
    assert abs(loso_chk["calibrated_metrics"]["calibration_slope"] - 1.0) < 0.75
    assert abs(loso_chk["naive_pretrained_metrics"]["calibration_slope"] - 1.0) > 2.5
    assert "loso" in verdict["alpha_1_vs_50_tradeoff"]


def test_secondary_ablations_prior_modes_target_source_and_posthoc():
    """Verify no_prior, mean_pert, ground_truth_ranked, scaling views & post-hoc comparators."""
    bundle, records, naive_preds = _build_assay_shifted_bulk_fixture(n_genes=32, seed=23)
    base_cfg = LUSCBulkDecoderConfig(
        alpha_grid=(1.0, 10.0),
        lr=1e-2,
        batch_size=64,
        max_epochs=6,
        inner_max_folds=2,
        inner_max_repeats=2,
        seed=42,
    )

    for prior_mode in ("no_prior", "mean_pert"):
        cfg = LUSCBulkDecoderConfig(**{**base_cfg.to_dict(), "alpha_grid": (1.0, 10.0), "prior_mode": prior_mode})
        res = run_nested_lusc_bulk_decoder_cv(bundle, records, cv_scheme="loso", config=cfg)
        assert bool(np.all(res.covered_mask))
        assert res.pred_deltas.shape == (len(bundle.contrasts), len(bundle.genes))

    gt_cfg = LUSCBulkDecoderConfig(
        **{**base_cfg.to_dict(), "alpha_grid": (1.0, 10.0), "target_source": "ground_truth_ranked"}
    )
    gt_res = run_nested_lusc_bulk_decoder_cv(bundle, records, cv_scheme="loso", config=gt_cfg)
    assert bool(np.all(gt_res.covered_mask))

    view_cfg = LUSCBulkDecoderConfig(
        **{**base_cfg.to_dict(), "alpha_grid": (1.0, 10.0), "scaling_view": "tahoe_depth_S1543"}
    )
    view_res = run_nested_lusc_bulk_decoder_cv(bundle, records, cv_scheme="loso", config=view_cfg)
    assert bool(np.all(view_res.covered_mask))

    for ph_method in ("global_scalar_affine", "per_gene_ridge", "pretrained_residual_decoder"):
        out = run_posthoc_calibration_ablation_cv(
            bundle,
            naive_preds,
            method=ph_method,
            cv_scheme="loso",
            config=base_cfg,
            checkpoint_path_or_records=records,
        )
        assert bool(np.all(out["covered_mask"]))
        assert len(out["per_contrast_rows"]) == len(bundle.contrasts)


def test_artifact_and_oof_atomic_roundtrip(tmp_path):
    """Verify full-cohort safetensors artifact + nested-CV OOF NPZ atomic save/reload round-trip."""
    bundle, records, _ = _build_assay_shifted_bulk_fixture(n_genes=24, seed=31)
    cfg = LUSCBulkDecoderConfig(
        alpha_grid=(1.0, 5.0),
        max_epochs=4,
        batch_size=64,
        inner_max_folds=2,
        inner_max_repeats=2,
        seed=42,
    )
    loso_res = run_nested_lusc_bulk_decoder_cv(bundle, records, cv_scheme="loso", config=cfg)
    cv_paths = save_nested_cv_outputs(loso_res, tmp_path / "cv", prefix="lusc_bulk_loso")
    reloaded_oof = load_nested_cv_oof_npz(cv_paths["oof_npz"])
    np.testing.assert_allclose(reloaded_oof["pred_deltas"], loso_res.pred_deltas)
    assert reloaded_oof["contrast_ids"] == loso_res.contrast_ids
    assert reloaded_oof["quarantined_audit_arm"] is False

    artifact = fit_full_tier2_lusc_bulk_decoder(
        bundle, records, config=cfg, nested_cv_results=(loso_res,)
    )
    art_paths = save_lusc_bulk_decoder_artifact(artifact, tmp_path / "lusc_bulk_decoder")

    reloaded_art = load_lusc_bulk_decoder_artifact(art_paths["dir"])
    assert reloaded_art.selected_alpha == artifact.selected_alpha
    assert reloaded_art.genes == artifact.genes
    assert count_parameters(reloaded_art.decoder) == {
        "linear": 2593,
        "batchnorm": 26,
        "total_trainable": 2619,
    }
    assert set(reloaded_art.decoder.state_dict().keys()) == EXPECTED_SAFETENSORS_KEYS

    # Must also load cleanly with standard CellGemma load_pretrained_decoder(..., strict=True)
    dec_std, md_std = load_pretrained_decoder(local_dir=art_paths["dir"])
    assert isinstance(dec_std, ExpressionDecoder)
    assert len(md_std) == len(bundle.genes)

    # Drop-in Tier 3 wrapper produces bit-for-bit identical predictions before & after reload
    ctrl = bundle.contrasts[0].ctrl_log2_cpm
    raw_txt = f"+{bundle.genes[0]} +{bundle.genes[1]} -{bundle.genes[2]}"
    e1, lfc1, r1 = reconstruct_with_lusc_artifact(raw_txt, ctrl, artifact)
    e2, lfc2, r2 = reconstruct_with_lusc_artifact(raw_txt, ctrl, reloaded_art)
    np.testing.assert_allclose(e1, e2, atol=1e-6)
    np.testing.assert_allclose(lfc1, lfc2, atol=1e-6)
    np.testing.assert_allclose(r1, r2, atol=1e-6)
    assert np.all(e2 >= 0.0)


def test_run_tier2_lusc_bulk_decoder_cli_smoke_offline(tmp_path, monkeypatch):
    """End-to-end offline CLI smoke test for scripts/run_tier2_lusc_bulk_decoder.py."""
    mod = _load_script("run_tier2_lusc_bulk_decoder.py")
    drive_root = tmp_path / "drive"
    tier2_dir = drive_root / "tier2"
    bundle, records, naive_preds = _build_assay_shifted_bulk_fixture(n_genes=24, seed=41)
    save_tier2_bundle(bundle, tier2_dir)

    # Write Stage 1 JSONL checkpoint
    pred_dir = drive_root / "results" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = pred_dir / "tier2_lusc_mean_global_vllm_bf16.jsonl"
    store = JsonlCheckpointStore(ckpt_path)
    for rec in records.values():
        store.append(rec)

    # Write Tier 2 pretrained sweep CSV & baselines CSV
    metrics_dir = drive_root / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pre_rows = evaluate_method_contrasts(
        method_name="cellgemma_tahoe__raw_log2cpm",
        contrast_ids=bundle.contrast_ids,
        pred_deltas=naive_preds,
        true_deltas=bundle.delta_lfc_matrix(),
        strata=["in_vitro_chemical"] * len(bundle.contrasts),
        padj=bundle.padj_matrix(),
        split_half_r=[c.split_half_r for c in bundle.contrasts],
        accessions=[c.accession for c in bundle.contrasts],
        cell_lines=[c.cell_line for c in bundle.contrasts],
        perturbations=[c.perturbation for c in bundle.contrasts],
        is_unseen_cell_line=[True] * len(bundle.contrasts),
        genes=bundle.genes,
    )
    pd.DataFrame(pre_rows).to_csv(metrics_dir / "tier2_pretrained_decoder_sweep.csv", index=False)

    base_rows = evaluate_method_contrasts(
        method_name="B1_zero_delta",
        contrast_ids=bundle.contrast_ids,
        pred_deltas=np.zeros_like(naive_preds),
        true_deltas=bundle.delta_lfc_matrix(),
        strata=["in_vitro_chemical"] * len(bundle.contrasts),
        padj=bundle.padj_matrix(),
        split_half_r=[c.split_half_r for c in bundle.contrasts],
        accessions=[c.accession for c in bundle.contrasts],
        cell_lines=[c.cell_line for c in bundle.contrasts],
        perturbations=[c.perturbation for c in bundle.contrasts],
        is_unseen_cell_line=[True] * len(bundle.contrasts),
        genes=bundle.genes,
    )
    pd.DataFrame(base_rows).to_csv(metrics_dir / "tier2_baselines_per_contrast.csv", index=False)

    # Also write quarantined HCC15 L1000 bundle + checkpoint to exercise isolated audit path
    l1k = L1000HCC15AuditBundle(
        genes=bundle.genes,
        sig_ids=["SIG1"],
        pert_ids=["BRD-1"],
        pert_inames=["Palbociclib"],
        pert_doses=["10 uM"],
        pert_times=["6 h"],
        ctl_vehicle_sig_ids=["CTL1"],
        modz_matrix=np.linspace(-1.0, 1.0, len(bundle.genes), dtype=np.float32)[None, :],
        landmark_mask=np.ones(len(bundle.genes), dtype=bool),
        measured_mask=np.ones(len(bundle.genes), dtype=bool),
        n_landmark_mapped=len(bundle.genes),
        n_total_mapped=len(bundle.genes),
        quarantined_audit_arm=True,
    )
    save_l1000_hcc15_audit_bundle(l1k, tier2_dir / "tier2_l1000_hcc15_audit.npz")
    hcc15_ckpt = pred_dir / "tier2_hcc15_l1000_audit_vllm_bf16.jsonl"
    JsonlCheckpointStore(hcc15_ckpt).append(
        {
            "prompt_id": "audit_hcc15_l1000_SIG1__mean_global",
            "generations": [f"+{bundle.genes[-1]} -{bundle.genes[0]}"],
            "generated_tokens": [2],
            "is_truncated": [False],
            "metadata": {"sig_id": "SIG1", "prior_mode": "mean_global"},
        }
    )

    # Mock pretrained decoder loader for post-hoc ablation comparators (100% offline)
    def _fake_load_pre(name, **kwargs):
        torch.manual_seed(7)
        dec = ExpressionDecoder()
        dec.eval()
        return dec, {g: 0.0 for g in bundle.genes}

    monkeypatch.setattr(mod, "load_pretrained_decoder", _fake_load_pre)

    args = mod.build_arg_parser().parse_args(
        [
            "--drive-root",
            str(drive_root),
            "--tier2-dir",
            str(tier2_dir),
            "--hf-cache-dir",
            str(tmp_path / "hf_cache"),
            "--alpha-grid",
            "1,10,50",
            "--max-epochs",
            "3",
            "--batch-size",
            "64",
            "--inner-max-folds",
            "2",
            "--inner-max-repeats",
            "2",
            "--n-boot",
            "100",
            "--no-run-gsea",
        ]
    )
    summary = mod.run_tier2_lusc_bulk_decoder(args)

    out_dir = drive_root / "results" / "week4_lusc_decoder"
    assert (out_dir / "lusc_bulk_loso_oof_predictions.npz").is_file()
    assert (out_dir / "lusc_bulk_loso_nested_cv_summary.json").is_file()
    assert (out_dir / "lusc_bulk_loco_oof_predictions.npz").is_file()
    assert (out_dir / "lusc_bulk_loco_nested_cv_summary.json").is_file()
    assert (out_dir / "week4_alpha_sweep_summary.csv").is_file()
    assert (out_dir / "week4_ablations_per_contrast.csv").is_file()
    assert (out_dir / "week4_per_contrast_metrics.csv").is_file()
    assert (out_dir / "week4_benchmark_by_stratum.csv").is_file()
    assert (out_dir / "week4_paired_stats.csv").is_file()
    assert (out_dir / "week4_gate4_verdict.json").is_file()
    assert (out_dir / "week4_quarantined_hcc15_audit.csv").is_file()
    assert (out_dir / "week4_lusc_decoder_summary.json").is_file()
    assert (out_dir / "lusc_bulk_decoder" / "model.safetensors").is_file()
    assert (drive_root / "results" / "decoders" / "lusc_bulk" / "model.safetensors").is_file()

    assert summary["quarantined_hcc15_audit"]["quarantined_audit_arm"] is True
    assert summary["quarantined_hcc15_audit"]["n_signatures"] == 1
    assert summary["best_naive_pretrained"] == "cellgemma_tahoe__raw_log2cpm"

    # Exercise --only-refresh-ground-truth-ranked: must preserve LOSO/LOCO/other ablations/artifact
    # and recompute ONLY ablation_lusc_bulk_loso__ground_truth_ranked + Gate 4 tables.
    art_mtime_before = (out_dir / "lusc_bulk_decoder" / "model.safetensors").stat().st_mtime_ns
    loso_mtime_before = (out_dir / "lusc_bulk_loso_oof_predictions.npz").stat().st_mtime_ns
    # Poison the existing ground_truth_ranked rows so we prove they get replaced cleanly
    ab_df_before = pd.read_csv(out_dir / "week4_ablations_per_contrast.csv")
    other_methods_before = sorted(
        m
        for m in ab_df_before["method"].astype(str).unique()
        if m != "ablation_lusc_bulk_loso__ground_truth_ranked"
    )
    ab_df_before.loc[
        ab_df_before["method"] == "ablation_lusc_bulk_loso__ground_truth_ranked", "deg_mae"
    ] = 999.0
    ab_df_before.to_csv(out_dir / "week4_ablations_per_contrast.csv", index=False)

    cv_calls: list[str] = []
    orig_nested_cv = mod.run_nested_lusc_bulk_decoder_cv

    def _tracking_nested_cv(*a, **kw):
        cv_calls.append(str(kw.get("method_name", "")))
        return orig_nested_cv(*a, **kw)

    monkeypatch.setattr(mod, "run_nested_lusc_bulk_decoder_cv", _tracking_nested_cv)

    ref_args = mod.build_arg_parser().parse_args(
        [
            "--drive-root",
            str(drive_root),
            "--tier2-dir",
            str(tier2_dir),
            "--hf-cache-dir",
            str(tmp_path / "hf_cache"),
            "--alpha-grid",
            "1,10,50",
            "--max-epochs",
            "3",
            "--batch-size",
            "64",
            "--inner-max-folds",
            "2",
            "--inner-max-repeats",
            "2",
            "--n-boot",
            "100",
            "--no-run-gsea",
            "--only-refresh-ground-truth-ranked",
        ]
    )
    ref_summary = mod.run_tier2_lusc_bulk_decoder(ref_args)
    assert ref_summary["only_refreshed_ground_truth_ranked"] is True
    assert cv_calls == ["ablation_lusc_bulk_loso__ground_truth_ranked"]
    # Exported artifact and LOSO OOF NPZ untouched
    assert (out_dir / "lusc_bulk_decoder" / "model.safetensors").stat().st_mtime_ns == art_mtime_before
    assert (out_dir / "lusc_bulk_loso_oof_predictions.npz").stat().st_mtime_ns == loso_mtime_before
    # Poisoned gt_ranked rows replaced while all other ablations remain intact
    ab_df_after = pd.read_csv(out_dir / "week4_ablations_per_contrast.csv")
    other_methods_after = sorted(
        m
        for m in ab_df_after["method"].astype(str).unique()
        if m != "ablation_lusc_bulk_loso__ground_truth_ranked"
    )
    assert other_methods_after == other_methods_before
    gt_after = ab_df_after[ab_df_after["method"] == "ablation_lusc_bulk_loso__ground_truth_ranked"]
    assert len(gt_after) == len(bundle.contrasts)
    assert float(gt_after["deg_mae"].max()) < 50.0


def test_ground_truth_ranked_matches_stage1_lengths_and_avoids_bn_collapse():
    """On saturated bulk data (>500 up/dn DEGs per contrast), ground_truth_ranked must keep healthy bn0 var."""
    rng = np.random.default_rng(19)
    n_genes = 1400  # >500 up and >500 down genes above 0.25 per contrast!
    genes = [f"G{i:04d}" for i in range(n_genes)]
    specs = [
        ("C1", "GSE1", "NCI-H520"),
        ("C2", "GSE2", "NCI-H1703"),
        ("C3", "GSE3", "SK-MES-1"),
        ("C4", "GSE4", "Calu-1"),
        ("C5", "GSE5", "NCI-H2170"),
        ("C6", "GSE6", "LK-2"),
    ]
    contrasts: list[Tier2ContrastRecord] = []
    records: dict[str, dict] = {}
    for idx, (cid, acc, cl) in enumerate(specs):
        ctrl = rng.uniform(4.0, 9.0, size=n_genes).astype(np.float32)
        delta = np.concatenate(
            [
                rng.uniform(0.5, 3.0, size=700),
                -rng.uniform(0.5, 3.0, size=700),
            ]
        ).astype(np.float32)
        rng.shuffle(delta)
        padj = np.where(np.abs(delta) > 2.0, 0.001, 0.5).astype(np.float32)
        contrasts.append(
            Tier2ContrastRecord(
                contrast_id=cid,
                accession=acc,
                stratum="core_in_vitro",
                assay_type="bulk_rna_seq",
                cell_line=cl,
                perturbation=f"DRUG_{idx}",
                perturbation_type="drug",
                dose="1 uM",
                timepoint="24 h",
                n_ctrl=3,
                n_pert=3,
                ready_for_deseq2=True,
                de_method="pydeseq2",
                sign_flipped=False,
                in_original_plan=True,
                bonus_unseen_lusc=False,
                ctrl_log1p_cp10k=ctrl * 0.6,
                ctrl_log2_cpm=ctrl,
                pert_log2_cpm=(ctrl + delta).astype(np.float32),
                delta_lfc=delta,
                padj=padj,
                mapped_genes=n_genes,
                gene_coverage_frac=1.0,
                split_half_r=0.9,
                n_degs_fdr05=200,
                n_degs_fdr05_lfc05=200,
                pca_separable=True,
                gate2_pass=True,
                gate2_reason="pass",
            )
        )
        # Stage 1 repeat lengths intentionally vary widely (40..320) away from gt_top_k=500
        top_up = np.argsort(-delta)[:400]
        top_dn = np.argsort(delta)[:400]
        gens = []
        for rep in range(3):
            ku = 40 + 45 * idx + 15 * rep
            kd = 50 + 40 * idx + 10 * rep
            toks = [f"+{genes[g]}" for g in top_up[:ku]] + [f"-{genes[g]}" for g in top_dn[:kd]]
            gens.append(" ".join(toks))
        pid = f"tier2_{cid}__mean_global__raw_log2cpm"
        records[pid] = {
            "prompt_id": pid,
            "generations": gens,
            "generated_tokens": [len(g.split()) for g in gens],
            "is_truncated": [False] * 3,
            "metadata": {"contrast_id": cid, "prior_mode": "mean_global"},
        }

    bundle = Tier2LUSCBundle(genes=genes, contrasts=contrasts)
    gt_cfg = LUSCBulkDecoderConfig(
        alpha_grid=(1.0, 10.0),
        max_epochs=4,
        batch_size=512,
        inner_max_folds=2,
        inner_max_repeats=2,
        target_source="ground_truth_ranked",
        gt_top_k_up=500,
        gt_top_k_down=500,
        seed=42,
    )
    artifact = fit_full_tier2_lusc_bulk_decoder(bundle, records, config=gt_cfg, selected_alpha=1.0)
    running_var = artifact.decoder.bn0.running_var.detach().cpu().numpy()
    # Both n_up_eff (idx 2) and n_dn_eff (idx 3) must have healthy non-degenerate variance
    assert running_var[2] > 100.0, f"Degenerate bn0.running_var[2]: {running_var[2]}"
    assert running_var[3] > 100.0, f"Degenerate bn0.running_var[3]: {running_var[3]}"

    cv_res = run_nested_lusc_bulk_decoder_cv(bundle, records, cv_scheme="loso", config=gt_cfg)
    assert bool(np.all(cv_res.covered_mask))
    eval_rows = evaluate_nested_cv_result(cv_res)
    mean_mae = float(np.mean([r["deg_mae"] for r in eval_rows]))
    mean_r2 = float(np.mean([r["top50_deg_r2"] for r in eval_rows]))
    assert mean_mae < 4.0, f"Unbounded deg_mae in ground_truth_ranked: {mean_mae}"
    assert mean_r2 > -10.0, f"Unbounded top50_deg_r2 in ground_truth_ranked: {mean_r2}"
