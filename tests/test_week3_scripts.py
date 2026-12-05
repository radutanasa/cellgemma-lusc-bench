"""Tests for Week 3 CLI scripts (`run_tier2_inference.py` and `run_week3_baselines.py`)."""

from __future__ import annotations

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
from cellgemma_lusc.data.l1000_hcc15 import (
    L1000HCC15AuditBundle,
    save_l1000_hcc15_audit_bundle,
)
from cellgemma_lusc.data.tahoe_sw900 import TahoeSW900SmokeBundle, save_smoke_bundle
from cellgemma_lusc.decoder.expression_decoder import ExpressionDecoder

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_dummy_tier2(out_dir: Path, n_genes: int = 24) -> Tier2LUSCBundle:
    rng = np.random.default_rng(11)
    genes = [f"G{i}" for i in range(n_genes)]
    specs = [
        ("C1", "GSE192870", "core_in_vitro", "NCI-H520", "Palbociclib", "drug"),
        ("C2", "GSE302469", "core_in_vitro", "NCI-H1703", "Vorinostat", "drug"),
        ("C3", "GSE354489", "core_in_vitro", "SK-MES-1", "NFE2L2", "gene_knockdown"),
        ("C4", "GSE283955", "core_in_vitro", "NCI-H2170", "CREB3L1", "gene_activation"),
        ("C5", "GSE247512", "core_in_vitro", "Calu-1", "Trametinib", "drug"),
    ]
    shared = rng.normal(0, 1, size=n_genes).astype(np.float32)
    contrasts = []
    for cid, acc, st, cl, pert, ptype in specs:
        ctrl = rng.uniform(1.0, 5.0, size=n_genes).astype(np.float32)
        delta = (0.7 * shared + rng.normal(0, 0.25, size=n_genes)).astype(np.float32)
        contrasts.append(
            Tier2ContrastRecord(
                contrast_id=cid,
                accession=acc,
                stratum=st,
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
                ctrl_log1p_cp10k=ctrl,
                ctrl_log2_cpm=ctrl * 1.4,
                pert_log2_cpm=ctrl * 1.4 + delta,
                delta_lfc=delta,
                padj=np.full(n_genes, 0.01, dtype=np.float32),
                mapped_genes=n_genes,
                gene_coverage_frac=1.0,
                split_half_r=0.85,
                n_degs_fdr05=n_genes,
                n_degs_fdr05_lfc05=10,
                pca_separable=True,
                gate2_pass=True,
                gate2_reason="pass",
            )
        )
    bundle = Tier2LUSCBundle(genes=genes, contrasts=contrasts)
    save_tier2_bundle(bundle, out_dir)
    return bundle


def test_run_tier2_inference_arg_parser_defaults():
    mod = _load_script("run_tier2_inference.py")
    args = mod.build_arg_parser().parse_args([])
    assert args.num_repeats == 10
    assert args.max_new_tokens == 8192
    assert args.enforce_eager is True
    assert args.prior_modes == "mean_global"
    assert args.scaling_view == "raw_log2cpm"


def test_run_week3_baselines_end_to_end_offline(tmp_path, monkeypatch):
    mod = _load_script("run_week3_baselines.py")
    drive_root = tmp_path / "drive"
    tier2_dir = drive_root / "tier2"
    bundle = _build_dummy_tier2(tier2_dir)

    # Also save a small Tier 1 bundle to exercise Gate 3 parity path
    proc_dir = drive_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    t1_ctrl = rng.uniform(0.5, 3.0, size=(10, 24)).astype(np.float32)
    t1_pert = np.maximum(0.0, t1_ctrl + rng.normal(0.0, 0.5, size=(10, 24))).astype(np.float32)
    t1_bundle = TahoeSW900SmokeBundle(
        genes=bundle.genes,
        drug_names=[f"Drug{i}" for i in range(10)],
        plates=["plate3"] * 10,
        smiles=[f"{'C' * (i + 2)}O" for i in range(10)],
        concentrations_um=[5.0] * 10,
        ctrl_expr=t1_ctrl,
        pert_expr=t1_pert,
        effect_l2=np.ones(10, dtype=np.float32),
        n_pert_cells=np.full(10, 300, dtype=np.int64),
        n_ctrl_cells=np.full(10, 800, dtype=np.int64),
        split_half_r=np.full(10, 0.85, dtype=np.float32),
    )
    save_smoke_bundle(t1_bundle, proc_dir / "tier1_sw900_active_top100.npz")

    # Write a Stage 1 JSONL checkpoint for Tier 2
    pred_dir = drive_root / "results" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt = pred_dir / "tier2_lusc_mean_global_vllm_bf16.jsonl"
    store = JsonlCheckpointStore(ckpt)
    for c in bundle.contrasts:
        store.append(
            {
                "prompt_id": f"tier2_{c.contrast_id}__mean_global__raw_log2cpm",
                "generations": ["+G0 +G1 -G2 -G3", "+G0 +G4 -G2 -G5"],
                "generated_tokens": [8, 8],
                "is_truncated": [False, False],
                "metadata": {"contrast_id": c.contrast_id, "prior_mode": "mean_global"},
            }
        )

    # Mock HF decoder downloads so the test runs 100% offline
    fake_md = {g: 0.05 for g in bundle.genes}
    monkeypatch.setattr(mod, "_load_pretrained_mean_delta", lambda *a, **kw: fake_md)
    import cellgemma_lusc.decoder.pretrained_sweep as ps

    def _fake_load_dec(name, **kwargs):
        torch.manual_seed(abs(hash(name)) % 1000)
        dec = ExpressionDecoder()
        dec.eval()
        return dec, fake_md

    monkeypatch.setattr(ps, "load_pretrained_decoder", _fake_load_dec)

    args = mod.build_arg_parser().parse_args(
        [
            "--drive-root",
            str(drive_root),
            "--tier2-dir",
            str(tier2_dir),
            "--hf-cache-dir",
            str(tmp_path / "hf_cache"),
            "--decoders",
            "tahoe,l1000",
            "--scaling-views",
            "raw_log2cpm,tahoe_depth_S1543",
            "--mlp-epochs",
            "5",
            "--mlp-hidden-dim",
            "32",
            "--mlp-device",
            "cpu",
            "--n-boot",
            "200",
            "--no-run-gsea",
        ]
    )
    summary = mod.run_week3_baselines(args)
    metrics_dir = drive_root / "results" / "metrics"
    assert (metrics_dir / "tier1_gate3_baselines_summary.json").is_file()
    assert (metrics_dir / "tier2_pretrained_decoder_sweep.csv").is_file()
    assert (metrics_dir / "tier2_baselines_per_contrast.csv").is_file()
    assert (metrics_dir / "tier2_benchmark_by_stratum.csv").is_file()
    assert (metrics_dir / "tier2_paired_stats_vs_baselines.csv").is_file()
    assert (metrics_dir / "tier2_week3_summary.json").is_file()
    saved = json.loads((metrics_dir / "tier2_week3_summary.json").read_text(encoding="utf-8"))
    assert saved["reference_method"] == "cellgemma_tahoe__raw_log2cpm"
    assert summary["n_tier2_contrasts"] == 5


def test_run_week3_baselines_b5_cache_refresh_and_empty_guard(tmp_path, monkeypatch):
    """Verify Phase B fails loud on empty L1000 .npz and overwrites stale zero B5 CSVs on refresh."""
    mod = _load_script("run_week3_baselines.py")
    drive_root = tmp_path / "drive"
    tier2_dir = drive_root / "tier2"
    bundle = _build_dummy_tier2(tier2_dir)

    pred_dir = drive_root / "results" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt = pred_dir / "tier2_lusc_mean_global_vllm_bf16.jsonl"
    store = JsonlCheckpointStore(ckpt)
    for c in bundle.contrasts:
        store.append(
            {
                "prompt_id": f"tier2_{c.contrast_id}__mean_global__raw_log2cpm",
                "generations": ["+G0 +G1 -G2 -G3", "+G0 +G4 -G2 -G5"],
                "generated_tokens": [8, 8],
                "is_truncated": [False, False],
                "metadata": {"contrast_id": c.contrast_id, "prior_mode": "mean_global"},
            }
        )

    fake_md = {g: 0.05 for g in bundle.genes}
    monkeypatch.setattr(mod, "_load_pretrained_mean_delta", lambda *a, **kw: fake_md)
    import cellgemma_lusc.decoder.pretrained_sweep as ps

    def _fake_load_dec(name, **kwargs):
        torch.manual_seed(abs(hash(name)) % 1000)
        dec = ExpressionDecoder()
        dec.eval()
        return dec, fake_md

    monkeypatch.setattr(ps, "load_pretrained_decoder", _fake_load_dec)

    # 1. Broken 0-signature L1000 bundle on Drive must fail loudly in Phase B
    empty_l1k = L1000HCC15AuditBundle(
        genes=bundle.genes,
        sig_ids=[],
        pert_ids=[],
        pert_inames=[],
        pert_doses=[],
        pert_times=[],
        ctl_vehicle_sig_ids=["C1"],
        modz_matrix=np.zeros((0, len(bundle.genes)), dtype=np.float32),
        landmark_mask=np.ones(len(bundle.genes), dtype=bool),
        measured_mask=np.ones(len(bundle.genes), dtype=bool),
        n_landmark_mapped=len(bundle.genes),
        n_total_mapped=len(bundle.genes),
        quarantined_audit_arm=True,
    )
    save_l1000_hcc15_audit_bundle(empty_l1k, tier2_dir / "tier2_l1000_hcc15_audit.npz")

    base_cli = [
        "--drive-root",
        str(drive_root),
        "--tier2-dir",
        str(tier2_dir),
        "--hf-cache-dir",
        str(tmp_path / "hf_cache"),
        "--decoders",
        "tahoe",
        "--scaling-views",
        "raw_log2cpm",
        "--mlp-epochs",
        "3",
        "--mlp-hidden-dim",
        "16",
        "--mlp-device",
        "cpu",
        "--n-boot",
        "100",
        "--no-run-gsea",
        "--no-run-tier1-gate3",
    ]
    with pytest.raises(ValueError, match="empty L1000HCC15AuditBundle"):
        mod.run_week3_baselines(mod.build_arg_parser().parse_args(base_cli))

    # 2. Seed stale all-zero B5 CSVs + rebuilt non-empty L1000 bundle -> refresh overwrites all CSVs
    metrics_dir = drive_root / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "method": "B5_lincs_cmap",
                "contrast_id": "C1",
                "stratum": "in_vitro_chemical",
                "pearson_delta": 0.0,
                "top50_dir_match": 0.0,
            }
        ]
    ).to_csv(metrics_dir / "tier2_baselines_per_contrast.csv", index=False)

    rng = np.random.default_rng(99)
    good_l1k = L1000HCC15AuditBundle(
        genes=bundle.genes,
        sig_ids=["CPC006_HCC15_6H:K11", "CPC006_HCC15_6H:E16"],
        pert_ids=["BRD-1", "BRD-2"],
        pert_inames=["Vorinostat", "Palbociclib"],
        pert_doses=["10 uM", "10 uM"],
        pert_times=["6 h", "6 h"],
        ctl_vehicle_sig_ids=["CPC006_HCC15_6H:A17"],
        modz_matrix=rng.normal(0.0, 1.5, size=(2, len(bundle.genes))).astype(np.float32),
        landmark_mask=np.ones(len(bundle.genes), dtype=bool),
        measured_mask=np.ones(len(bundle.genes), dtype=bool),
        n_landmark_mapped=len(bundle.genes),
        n_total_mapped=len(bundle.genes),
        quarantined_audit_arm=True,
    )
    save_l1000_hcc15_audit_bundle(good_l1k, tier2_dir / "tier2_l1000_hcc15_audit.npz")

    # First full Phase B run builds pretrained sweep + fresh B5
    summary1 = mod.run_week3_baselines(mod.build_arg_parser().parse_args(base_cli))
    assert summary1["b5_lincs_cmap"]["n_ref_signatures"] == 2
    df_base = pd.read_csv(metrics_dir / "tier2_baselines_per_contrast.csv")
    b5_chem = df_base[(df_base["method"] == "B5_lincs_cmap") & (df_base["stratum"] == "in_vitro_chemical")]
    assert not b5_chem.empty
    assert (b5_chem["top50_dir_match"] > 0.0).any()

    # Second run with --reuse-pretrained-sweep skips sweep recompute but still overwrites B5 + stats
    sweep_called = {"count": 0}
    orig_sweep = mod.sweep_pretrained_decoders

    def _counting_sweep(*a, **kw):
        sweep_called["count"] += 1
        return orig_sweep(*a, **kw)

    monkeypatch.setattr(mod, "sweep_pretrained_decoders", _counting_sweep)
    # Overwrite baselines CSV with stale zeros again to prove --reuse-pretrained-sweep refreshes it
    pd.DataFrame(
        [{"method": "B5_lincs_cmap", "contrast_id": "C1", "stratum": "in_vitro_chemical", "pearson_delta": 0.0, "top50_dir_match": 0.0}]
    ).to_csv(metrics_dir / "tier2_baselines_per_contrast.csv", index=False)

    summary2 = mod.run_week3_baselines(
        mod.build_arg_parser().parse_args(base_cli + ["--reuse-pretrained-sweep"])
    )
    assert sweep_called["count"] == 0
    assert summary2["reused_pretrained_sweep"] is True
    df_stratum = pd.read_csv(metrics_dir / "tier2_benchmark_by_stratum.csv")
    b5_overall = df_stratum[
        (df_stratum["method"] == "B5_lincs_cmap") & (df_stratum["stratum"] == "overall_unseen_primary")
    ]
    assert len(b5_overall) == 1
    assert float(b5_overall["top50_dir_match_mean"].iloc[0]) > 0.0
    df_paired = pd.read_csv(metrics_dir / "tier2_paired_stats_vs_baselines.csv")
    assert "B5_lincs_cmap" in set(df_paired["comparator_method"])

    # Third run with --reuse-pretrained-sweep --only-refresh-b5 skips B3 MLP & sweep, refreshes B5
    mlp_called = {"count": 0}
    monkeypatch.setattr(
        mod,
        "run_residual_mlp_tier2_cv",
        lambda *a, **kw: mlp_called.__setitem__("count", mlp_called["count"] + 1),
    )
    summary3 = mod.run_week3_baselines(
        mod.build_arg_parser().parse_args(base_cli + ["--reuse-pretrained-sweep", "--only-refresh-b5"])
    )
    assert mlp_called["count"] == 0
    assert summary3["only_refreshed_b5"] is True
    df_base3 = pd.read_csv(metrics_dir / "tier2_baselines_per_contrast.csv")
    assert {"B1_zero_delta", "B3_residual_mlp_loso", "B5_lincs_cmap"} <= set(df_base3["method"])

    # Fourth run: drop one of the 8 B1-B4 methods from cached CSV -> --only-refresh-b5 must fall back to full recompute
    orig_mlp = mod.run_residual_mlp_tier2_cv
    # Restore real MLP runner wrapped with a call counter
    from cellgemma_lusc.baselines.residual_mlp import run_residual_mlp_tier2_cv as real_mlp_cv

    mlp_fallback = {"count": 0}

    def _counting_real_mlp(*a, **kw):
        mlp_fallback["count"] += 1
        return real_mlp_cv(*a, **kw)

    monkeypatch.setattr(mod, "run_residual_mlp_tier2_cv", _counting_real_mlp)
    partial_df = df_base3[df_base3["method"] != "B4_rhaister_loco"]
    partial_df.to_csv(metrics_dir / "tier2_baselines_per_contrast.csv", index=False)

    summary4 = mod.run_week3_baselines(
        mod.build_arg_parser().parse_args(base_cli + ["--reuse-pretrained-sweep", "--only-refresh-b5"])
    )
    assert summary4["only_refreshed_b5"] is False
    assert mlp_fallback["count"] == 2  # LOSO + LOCO recomputed
    df_base4 = pd.read_csv(metrics_dir / "tier2_baselines_per_contrast.csv")
    assert mod.EXPECTED_NON_B5_BASELINES | {"B5_lincs_cmap"} == set(df_base4["method"])
    assert orig_mlp is not None
