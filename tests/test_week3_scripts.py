"""Tests for Week 3 CLI scripts (`run_tier2_inference.py` and `run_week3_baselines.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.data.geo_lusc import (
    Tier2ContrastRecord,
    Tier2LUSCBundle,
    save_tier2_bundle,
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
