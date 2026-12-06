#!/usr/bin/env python3
"""Tier 2 Phase B (Colab CPU High-RAM or T4): Naive 6-Decoder Sweep, Baselines B1-B5 & Stats.

Executes with ZERO new LLM calls:
1. Naive 6-decoder pretrained sweep (`tahoe`, `l1000`, `k562`, `rpe1`, `norman`, `parse`)
   over saved Tier 2 Stage 1 JSONL checkpoints across requested input scaling views.
2. Tier 1 (`SW 900`) Gate 3 baseline parity check (B1 Zero-Delta, B2 Mean-Shift,
   B3 Residual MLP 5-fold drug-disjoint CV, B4 Rhaister, B5 LINCS CMap).
3. Tier 2 unseen-LUSC baselines B1-B5 with strictly leakage-free LOSO and LOCO CV.
4. Full Paper #3 §3.2 evaluation suite + Hallmark/Reactome GSEA + 10,000x bootstrap 95% CIs,
   paired Wilcoxon signed-rank tests, BH-FDR (`p_adj`), Cliff's delta, and win-rate fractions
   (strictly quarantining `HCC15` L1000 and flagging `exploratory` / `bonus_unseen_lusc`).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

for _candidate in (
    Path(__file__).resolve().parents[1] / "src" if "__file__" in globals() else None,
    Path("/content/cellgemma-lusc-bench/src"),
):
    if _candidate is not None and _candidate.is_dir():
        _src_str = str(_candidate)
        if _src_str not in sys.path:
            sys.path.insert(0, _src_str)
            importlib.invalidate_caches()

from cellgemma_lusc.baselines.lincs_cmap import (  # noqa: E402
    LINCSCMapBaseline,
    load_l1000_pert_smiles,
    validate_b5_not_stale_zeros,
)
from cellgemma_lusc.baselines.mean_shift import (  # noqa: E402
    predict_pretrained_mean_shift,
    predict_zero_delta,
    run_tier2_mean_shift_cv,
)
from cellgemma_lusc.baselines.residual_mlp import (  # noqa: E402
    ResidualMLPConfig,
    run_residual_mlp_tier1_cv,
    run_residual_mlp_tier2_cv,
)
from cellgemma_lusc.baselines.rhaister import (  # noqa: E402
    RhaisterConfig,
    run_rhaister_tier1_cv,
    run_rhaister_tier2_cv,
)
from cellgemma_lusc.checkpoint import (  # noqa: E402
    DEFAULT_DRIVE_ROOT,
    DEFAULT_EPHEMERAL_HF_CACHE,
    setup_colab_paths,
    unassign_colab_runtime,
)
from cellgemma_lusc.colab_env import (  # noqa: E402
    DEFAULT_ENV_PATH,
    ensure_drive_mounted,
    load_colab_secrets,
    should_auto_unassign,
)
from cellgemma_lusc.data.geo_lusc import load_tier2_bundle  # noqa: E402
from cellgemma_lusc.data.l1000_hcc15 import load_l1000_hcc15_audit_bundle  # noqa: E402
from cellgemma_lusc.data.tahoe_sw900 import load_smoke_bundle  # noqa: E402
from cellgemma_lusc.decoder.pretrained_sweep import (  # noqa: E402
    PRETRAINED_SWEEP_DECODERS,
    sweep_pretrained_decoders,
)
from cellgemma_lusc.evaluation.benchmark_eval import (  # noqa: E402
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_HALLMARK_LIBRARY,
    DEFAULT_REACTOME_LIBRARY,
    GSEAPrerankCache,
    evaluate_method_contrasts,
    paired_method_comparisons,
    summarize_benchmark_by_stratum,
)
from cellgemma_lusc.evaluation.metrics import pearson_delta  # noqa: E402
from cellgemma_lusc.prompts.tier2_prompts import (  # noqa: E402
    assign_tier2_eval_stratum,
    is_contrast_unseen_cell_line,
)

DEFAULT_TIER2_SUBDIR = "tier2"
DEFAULT_MODEL_ID = "google/cellgemma-e4b"

EXPECTED_NON_B5_BASELINES: frozenset[str] = frozenset(
    {
        "B1_zero_delta",
        "B2_mean_shift_pretrained_tahoe",
        "B2_mean_shift_loso",
        "B2_mean_shift_loco",
        "B3_residual_mlp_loso",
        "B3_residual_mlp_loco",
        "B4_rhaister_loso",
        "B4_rhaister_loco",
    }
)


def _atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, target)


def _env_str(names: str | Sequence[str], default: str) -> str:
    keys = (names,) if isinstance(names, str) else tuple(names)
    for name in keys:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            return raw
    return default


def _env_int(names: str | Sequence[str], default: int) -> int:
    keys = (names,) if isinstance(names, str) else tuple(names)
    for name in keys:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            return int(raw)
    return default


def _env_bool(names: str | Sequence[str], default: bool) -> bool:
    keys = (names,) if isinstance(names, str) else tuple(names)
    for name in keys:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        val = raw.strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
        if val in ("0", "false", "no", "off"):
            return False
    return bool(default)


def _parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    """Create Tier 2 Phase B sweep + baselines + publication evaluation CLI parser."""
    parser = argparse.ArgumentParser(
        description="Run Tier 2 Phase B naive 6-decoder sweep, B1-B5 baselines, and publication eval."
    )
    parser.add_argument("--drive-root", default=os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT))
    parser.add_argument("--tier2-dir", default=os.environ.get("TIER2_OUT_DIR", ""))
    parser.add_argument(
        "--hf-cache-dir", default=os.environ.get("HF_CACHE_DIR", DEFAULT_EPHEMERAL_HF_CACHE)
    )
    parser.add_argument(
        "--model-id", default=os.environ.get("CELLGEMMA_MODEL_ID", DEFAULT_MODEL_ID)
    )
    parser.add_argument(
        "--env-file", default=os.environ.get("CELLGEMMA_ENV_FILE", str(DEFAULT_ENV_PATH))
    )
    parser.add_argument(
        "--tier2-checkpoint",
        default=os.environ.get("TIER2_CHECKPOINT", ""),
        help="Path to Tier 2 Stage 1 JSONL checkpoint (default: <drive>/results/predictions/tier2_lusc_mean_global_vllm_bf16.jsonl).",
    )
    parser.add_argument(
        "--hcc15-checkpoint",
        default=os.environ.get("TIER2_HCC15_CHECKPOINT", ""),
        help="Optional quarantined HCC15 L1000 Stage 1 JSONL checkpoint.",
    )
    parser.add_argument(
        "--decoders",
        default=os.environ.get("TIER2_SWEEP_DECODERS", ",".join(PRETRAINED_SWEEP_DECODERS)),
        help="Comma-separated pretrained decoders to sweep (default: tahoe,l1000,k562,rpe1,norman,parse).",
    )
    parser.add_argument(
        "--scaling-views",
        default=os.environ.get(
            "TIER2_SWEEP_SCALING_VIEWS", "raw_log2cpm,tahoe_depth_S1543,replogle_depth_S12142"
        ),
        help="Comma-separated Stage 2 scaling views to compare.",
    )
    parser.add_argument(
        "--primary-decoder",
        default=os.environ.get("TIER2_PRIMARY_DECODER", "tahoe"),
        help="Reference pretrained decoder for paired statistics vs baselines (default: tahoe).",
    )
    parser.add_argument(
        "--primary-scaling-view",
        default=os.environ.get("TIER2_PRIMARY_SCALING_VIEW", "raw_log2cpm"),
        help="Reference Stage 2 scaling view for paired stats (default: raw_log2cpm).",
    )
    parser.add_argument(
        "--run-tier1-gate3",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_RUN_TIER1_GATE3", "WEEK3_RUN_TIER1_GATE3"), True),
        help="Evaluate B1-B5 on Tier 1 SW 900 bundle (if present) for Gate 3 parity check.",
    )
    parser.add_argument(
        "--run-gsea",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_RUN_GSEA", "WEEK3_RUN_GSEA"), False),
        help="Run Hallmark & Reactome preranked GSEA (requires gseapy or local GMT).",
    )
    parser.add_argument(
        "--reuse-pretrained-sweep",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_REUSE_PRETRAINED_SWEEP", "WEEK3_REUSE_PRETRAINED_SWEEP"), False),
        help=(
            "Opt-in: reuse existing tier2_pretrained_decoder_sweep.csv from Drive (B5-independent) "
            "while still recomputing and overwriting B1-B5 baselines, stratum summary, and paired stats."
        ),
    )
    parser.add_argument(
        "--only-refresh-b5",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_ONLY_REFRESH_B5", "WEEK3_ONLY_REFRESH_B5"), False),
        help=(
            "Opt-in: keep existing B1-B4 rows in tier2_baselines_per_contrast.csv and recompute "
            "only B5_lincs_cmap + all downstream summary/paired-stats CSVs."
        ),
    )
    parser.add_argument("--mlp-epochs", type=int, default=_env_int(("TIER2_MLP_EPOCHS", "WEEK3_MLP_EPOCHS"), 100))
    parser.add_argument("--mlp-hidden-dim", type=int, default=_env_int(("TIER2_MLP_HIDDEN_DIM", "WEEK3_MLP_HIDDEN_DIM"), 1024))
    parser.add_argument("--mlp-device", default=_env_str(("TIER2_MLP_DEVICE", "WEEK3_MLP_DEVICE"), "auto"))
    parser.add_argument("--n-boot", type=int, default=_env_int(("TIER2_N_BOOT", "WEEK3_N_BOOT"), DEFAULT_BOOTSTRAP_N))
    parser.add_argument("--seed", type=int, default=_env_int("SEED", 42))
    parser.add_argument("--auto-unassign", action="store_true")
    return parser


def _load_pretrained_mean_delta(
    model_id: str,
    cache_dir: str | Path,
    decoder_name: str = "tahoe",
    hf_token: str | None = None,
) -> dict[str, float]:
    from huggingface_hub import hf_hub_download

    mean_path = Path(
        hf_hub_download(
            model_id,
            f"decoders/{decoder_name}/mean_delta_global.json",
            cache_dir=str(cache_dir),
            token=hf_token,
        )
    )
    raw = json.loads(mean_path.read_text(encoding="utf-8"))
    return {str(k).upper(): float(v) for k, v in raw.items()}


def run_tier1_gate3_baselines(
    *,
    tier1_bundle_path: Path,
    metrics_dir: Path,
    mean_delta_global: dict[str, float] | None,
    l1000_cmap: LINCSCMapBaseline | None,
    mlp_config: ResidualMLPConfig,
    seed: int = 42,
) -> dict[str, Any]:
    """Run B1-B5 baselines on Tier 1 (`SW 900` 100 drugs) to verify Gate 3 Residual MLP parity."""
    bundle = load_smoke_bundle(tier1_bundle_path)
    true_deltas = (bundle.pert_expr - bundle.ctrl_expr).astype(np.float32)
    n_drugs, n_genes = true_deltas.shape

    method_preds: dict[str, np.ndarray] = {
        "B1_zero_delta": predict_zero_delta(n_drugs, n_genes),
    }
    if mean_delta_global is not None:
        method_preds["B2_mean_shift_pretrained_tahoe"] = predict_pretrained_mean_shift(
            bundle.ctrl_expr, bundle.genes, mean_delta_global
        )

    mlp_res = run_residual_mlp_tier1_cv(
        bundle,
        mean_delta_global=mean_delta_global,
        n_splits=5,
        config=mlp_config,
    )
    method_preds["B3_residual_mlp_5fold"] = mlp_res["pred_deltas"]

    rhaister_res = run_rhaister_tier1_cv(bundle, n_splits=5, seed=seed, config=RhaisterConfig())
    method_preds["B4_rhaister_5fold"] = rhaister_res["pred_deltas"]

    if l1000_cmap is not None and l1000_cmap.genes == [g.upper() for g in bundle.genes]:
        cmap_preds, _ = l1000_cmap.predict_batch(bundle.drug_names, smiles_list=bundle.smiles)
        method_preds["B5_lincs_cmap"] = cmap_preds

    per_drug_rows: list[dict[str, Any]] = []
    summary_by_method: dict[str, dict[str, float]] = {}
    for m_name, preds in method_preds.items():
        r_vals = [pearson_delta(preds[i], true_deltas[i]) for i in range(n_drugs)]
        summary_by_method[m_name] = {
            "mean_pearson_delta": float(np.mean(r_vals)),
            "median_pearson_delta": float(np.median(r_vals)),
            "n_drugs": n_drugs,
        }
        for i, drug in enumerate(bundle.drug_names):
            per_drug_rows.append(
                {
                    "method": m_name,
                    "drug_name": drug,
                    "plate": bundle.plates[i],
                    "pearson_delta": r_vals[i],
                    "split_half_r": (
                        float(bundle.split_half_r[i]) if bundle.split_half_r is not None else float("nan")
                    ),
                }
            )

    mlp_mean_r = summary_by_method["B3_residual_mlp_5fold"]["mean_pearson_delta"]
    gate3_report = {
        "bundle_path": str(tier1_bundle_path),
        "n_drugs": n_drugs,
        "methods": summary_by_method,
        "gate3_residual_mlp_mean_pearson_delta": mlp_mean_r,
        "gate3_residual_mlp_in_expected_range_055_067": bool(0.55 <= mlp_mean_r <= 0.67),
        "mlp_fold_logs": mlp_res["fold_logs"],
    }
    pd.DataFrame(per_drug_rows).to_csv(
        metrics_dir / "tier1_gate3_baselines_per_drug.csv", index=False
    )
    (metrics_dir / "tier1_gate3_baselines_summary.json").write_text(
        json.dumps(gate3_report, indent=2), encoding="utf-8"
    )
    print(
        f"[gate3] Tier 1 SW 900 ({n_drugs} drugs) | "
        + " | ".join(f"{k}={v['mean_pearson_delta']:.4f}" for k, v in summary_by_method.items()),
        flush=True,
    )
    return gate3_report


def run_tier2_baselines(args: argparse.Namespace) -> dict[str, Any]:
    """Run Phase B naive 6-decoder sweep, B1-B5 baselines, and publication statistics."""
    secret_sources = load_colab_secrets(("GITHUB_TOKEN", "HF_TOKEN"), env_path=args.env_file)
    print(f"[secrets] sources={secret_sources}", flush=True)

    if str(args.drive_root).startswith("/content/drive"):
        mounted = ensure_drive_mounted("/content/drive")
        print(f"[drive] mounted={mounted}", flush=True)

    paths = setup_colab_paths(
        drive_root=args.drive_root,
        hf_cache_dir=args.hf_cache_dir,
        set_env=True,
    )
    hf_token = os.environ.get("HF_TOKEN") or None
    tier2_dir = (
        Path(args.tier2_dir)
        if str(args.tier2_dir).strip()
        else paths.drive_root / DEFAULT_TIER2_SUBDIR
    )
    bundle = load_tier2_bundle(tier2_dir)
    n_contrasts = len(bundle.contrasts)
    n_genes = len(bundle.genes)
    true_deltas = bundle.delta_lfc_matrix()
    padj_mat = bundle.padj_matrix()
    strata = [assign_tier2_eval_stratum(c) for c in bundle.contrasts]
    accessions = [c.accession for c in bundle.contrasts]
    cell_lines = [c.cell_line for c in bundle.contrasts]
    perturbations = [c.perturbation for c in bundle.contrasts]
    unseen_flags = [is_contrast_unseen_cell_line(c) for c in bundle.contrasts]
    shr_vec = np.array([float(c.split_half_r) for c in bundle.contrasts], dtype=np.float32)

    hallmark_gs = DEFAULT_HALLMARK_LIBRARY if args.run_gsea else None
    reactome_gs = DEFAULT_REACTOME_LIBRARY if args.run_gsea else None
    gsea_cache = GSEAPrerankCache()

    def _mean_finite(rows_in: Sequence[dict[str, Any]], key: str) -> str:
        vals = [float(r[key]) for r in rows_in if key in r and np.isfinite(float(r[key]))]
        return f"{float(np.mean(vals)):.4f}" if vals else "N/A"

    mlp_cfg = ResidualMLPConfig(
        hidden_dim=args.mlp_hidden_dim,
        max_epochs=args.mlp_epochs,
        seed=args.seed,
        device=args.mlp_device,
    )

    # Optional L1000 HCC15 bundle for CMap baseline & quarantined audit arm
    l1000_bundle = None
    l1000_cmap = None
    l1000_path = tier2_dir / "tier2_l1000_hcc15_audit.npz"
    if l1000_path.is_file():
        l1000_bundle = load_l1000_hcc15_audit_bundle(l1000_path)
        l1000_raw_dir = tier2_dir / "raw" / "GSE92742"
        smi_lookup: dict[str, str] = {}
        for smi_file in (
            l1000_raw_dir / "GSE92742_Broad_LINCS_pert_info.txt.gz",
            l1000_raw_dir / "compoundinfo_beta.txt",
        ):
            if smi_file.is_file():
                smi_lookup.update(load_l1000_pert_smiles(smi_file))
        l1000_cmap = LINCSCMapBaseline.from_l1000_hcc15_bundle(
            l1000_bundle, smiles_lookup=smi_lookup or None, top_k=5
        )
        n_ref_smi = sum(bool(s) for s in l1000_cmap.smiles)
        print(
            f"[b5] Loaded L1000 CMap reference: {len(l1000_cmap.compound_names)} sigs | "
            f"with SMILES={n_ref_smi}/{len(l1000_cmap.compound_names)} | "
            f"fp_backend={l1000_cmap.fp_backend}",
            flush=True,
        )

    tahoe_mean_delta: dict[str, float] | None = None
    try:
        tahoe_mean_delta = _load_pretrained_mean_delta(
            args.model_id, paths.hf_cache_dir, decoder_name="tahoe", hf_token=hf_token
        )
    except Exception as exc:
        print(f"[warn] Could not load pretrained tahoe mean_delta_global.json: {exc}", flush=True)

    # 1. Optional Tier 1 Gate 3 parity check
    gate3_report = None
    tier1_bundle_path = paths.processed_dir / "tier1_sw900_active_top100.npz"
    if args.run_tier1_gate3 and tier1_bundle_path.is_file():
        gate3_report = run_tier1_gate3_baselines(
            tier1_bundle_path=tier1_bundle_path,
            metrics_dir=paths.metrics_dir,
            mean_delta_global=tahoe_mean_delta,
            l1000_cmap=l1000_cmap,
            mlp_config=mlp_cfg,
            seed=args.seed,
        )

    # 2. Naive 6-decoder pretrained sweep (zero new LLM calls)
    ckpt_path = (
        Path(args.tier2_checkpoint)
        if str(args.tier2_checkpoint).strip()
        else paths.predictions_dir / "tier2_lusc_mean_global_vllm_bf16.jsonl"
    )
    hcc15_ckpt_path = (
        Path(args.hcc15_checkpoint)
        if str(args.hcc15_checkpoint).strip()
        else paths.predictions_dir / "tier2_hcc15_l1000_audit_vllm_bf16.jsonl"
    )

    all_per_contrast_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    sweep_csv_path = paths.metrics_dir / "tier2_pretrained_decoder_sweep.csv"

    if args.reuse_pretrained_sweep and sweep_csv_path.is_file() and not hcc15_ckpt_path.is_file():
        sweep_rows = pd.read_csv(sweep_csv_path).to_dict(orient="records")
        all_per_contrast_rows.extend(sweep_rows)
        print(
            f"[sweep] Reused existing B5-independent 6-decoder sweep ({len(sweep_rows)} rows) "
            f"from {sweep_csv_path}",
            flush=True,
        )
    elif ckpt_path.is_file():
        dec_names = _parse_csv(args.decoders)
        views = _parse_csv(args.scaling_views)
        hcc15_ctrl = next(
            (
                c.ctrl_log2_cpm
                for c in bundle.contrasts
                if c.cell_line.strip().upper() in ("HCC-15", "HCC15")
            ),
            np.mean(bundle.ctrl_log2_cpm_matrix(), axis=0),
        )
        sweep = sweep_pretrained_decoders(
            bundle=bundle,
            checkpoint_path_or_records=ckpt_path,
            decoder_names=dec_names,
            scaling_views=views,
            prior_mode="mean_global",
            model_id=args.model_id,
            cache_dir=paths.hf_cache_dir,
            hf_token=hf_token,
            hcc15_audit_bundle=l1000_bundle if hcc15_ckpt_path.is_file() else None,
            hcc15_ctrl_expr=hcc15_ctrl if hcc15_ckpt_path.is_file() else None,
            hcc15_checkpoint_path_or_records=hcc15_ckpt_path if hcc15_ckpt_path.is_file() else None,
        )
        n_unseen_runs = len(sweep["unseen_runs"])
        for run_idx, ((dec_name, view), run_pred) in enumerate(sweep["unseen_runs"].items(), start=1):
            t_eval = time.perf_counter()
            method_label = f"cellgemma_{dec_name}__{view}"
            rows = evaluate_method_contrasts(
                method_name=method_label,
                contrast_ids=run_pred.contrast_ids,
                pred_deltas=run_pred.pred_deltas,
                true_deltas=run_pred.true_deltas,
                strata=run_pred.strata,
                padj=run_pred.padj,
                split_half_r=run_pred.split_half_r,
                accessions=run_pred.accessions,
                cell_lines=run_pred.cell_lines,
                perturbations=run_pred.perturbations,
                is_unseen_cell_line=run_pred.is_unseen_cell_line,
                genes=run_pred.genes,
                hallmark_gene_sets=hallmark_gs,
                reactome_gene_sets=reactome_gs,
                gsea_cache=gsea_cache,
            )
            sweep_rows.extend(rows)
            all_per_contrast_rows.extend(rows)
            dt_eval = time.perf_counter() - t_eval
            g_msg = (
                f" | hallmark_r={_mean_finite(rows, 'hallmark_nes_pearson')}"
                f" | reactome_r={_mean_finite(rows, 'reactome_nes_pearson')}"
                f" | gsea_cache={gsea_cache.stats()}"
                if args.run_gsea
                else ""
            )
            print(
                f"[sweep {run_idx}/{n_unseen_runs}] {method_label} | {dt_eval:.1f}s | "
                f"r={_mean_finite(rows, 'pearson_delta')}{g_msg}",
                flush=True,
            )

        for dec_name, audit_pred in sweep["audit_arm_runs"].items():
            method_label = f"cellgemma_{dec_name}__l1000_audit"
            rows = evaluate_method_contrasts(
                method_name=method_label,
                contrast_ids=audit_pred.contrast_ids,
                pred_deltas=audit_pred.pred_deltas,
                true_deltas=audit_pred.true_deltas,
                strata=audit_pred.strata,
                padj=audit_pred.padj,
                split_half_r=audit_pred.split_half_r,
                accessions=audit_pred.accessions,
                cell_lines=audit_pred.cell_lines,
                perturbations=audit_pred.perturbations,
                is_unseen_cell_line=audit_pred.is_unseen_cell_line,
                gene_mask=audit_pred.measured_mask,
                genes=audit_pred.genes,
                hallmark_gene_sets=None,
                reactome_gene_sets=None,
            )
            sweep_rows.extend(rows)
            all_per_contrast_rows.extend(rows)

        _atomic_write_csv(
            pd.DataFrame(sweep_rows), paths.metrics_dir / "tier2_pretrained_decoder_sweep.csv"
        )
        print(f"[sweep] Evaluated {len(sweep['unseen_runs'])} (decoder, view) runs -> tier2_pretrained_decoder_sweep.csv", flush=True)
    else:
        print(f"[sweep] Stage 1 checkpoint not found at {ckpt_path}; running baselines B1-B5 only.", flush=True)

    # 3. Tier 2 Baselines B1-B5 (strictly leakage-free LOSO & LOCO)
    feat_dir = tier2_dir / "features"
    fp_cache = feat_dir / "tier2_drug_morgan_ecfp4_2048.npz"
    esm2_cache = feat_dir / "tier2_genetic_esm2_embeddings.npz"
    baselines_csv_path = paths.metrics_dir / "tier2_baselines_per_contrast.csv"

    baseline_preds: dict[str, np.ndarray] = {}
    preserved_baseline_rows: list[dict[str, Any]] = []
    did_only_refresh_b5 = False

    if args.only_refresh_b5 and baselines_csv_path.is_file():
        existing_base_df = pd.read_csv(baselines_csv_path)
        non_b5_df = existing_base_df[existing_base_df["method"].astype(str) != "B5_lincs_cmap"]
        expected_non_b5 = set(EXPECTED_NON_B5_BASELINES)
        if tahoe_mean_delta is None:
            expected_non_b5.discard("B2_mean_shift_pretrained_tahoe")
        present_methods = set(non_b5_df["method"].astype(str).unique()) if not non_b5_df.empty else set()
        missing_methods = sorted(expected_non_b5 - present_methods)
        expected_cids = set(bundle.contrast_ids)
        incomplete_methods = sorted(
            m
            for m in (expected_non_b5 & present_methods)
            if not expected_cids.issubset(
                set(non_b5_df.loc[non_b5_df["method"].astype(str) == m, "contrast_id"].astype(str))
            )
        )
        if not missing_methods and not incomplete_methods:
            preserved_baseline_rows = non_b5_df.to_dict(orient="records")
            did_only_refresh_b5 = True
            print(
                f"[baselines] --only-refresh-b5 active: verified all {len(expected_non_b5)} "
                f"B1-B4 methods ({len(preserved_baseline_rows)} rows) in {baselines_csv_path}; "
                "recomputing B5_lincs_cmap only.",
                flush=True,
            )
        else:
            print(
                f"[baselines] --only-refresh-b5 cannot reuse {baselines_csv_path} "
                f"(missing_methods={missing_methods}, incomplete_contrasts={incomplete_methods}); "
                "recomputing full B1-B5 baselines.",
                flush=True,
            )

    if not did_only_refresh_b5:
        baseline_preds.update(
            {
                "B1_zero_delta": predict_zero_delta(n_contrasts, n_genes),
                "B2_mean_shift_loso": run_tier2_mean_shift_cv(bundle, cv_scheme="loso")[
                    "pred_deltas"
                ],
                "B2_mean_shift_loco": run_tier2_mean_shift_cv(bundle, cv_scheme="loco")[
                    "pred_deltas"
                ],
            }
        )
        if tahoe_mean_delta is not None:
            baseline_preds["B2_mean_shift_pretrained_tahoe"] = predict_pretrained_mean_shift(
                bundle.ctrl_log2_cpm_matrix(), bundle.genes, tahoe_mean_delta
            )

        t_b3 = time.perf_counter()
        mlp_loso = run_residual_mlp_tier2_cv(
            bundle,
            cv_scheme="loso",
            drug_fp_cache_path=fp_cache if fp_cache.is_file() else None,
            esm2_cache_path=esm2_cache if esm2_cache.is_file() else None,
            config=mlp_cfg,
        )
        mlp_loco = run_residual_mlp_tier2_cv(
            bundle,
            cv_scheme="loco",
            drug_fp_cache_path=fp_cache if fp_cache.is_file() else None,
            esm2_cache_path=esm2_cache if esm2_cache.is_file() else None,
            config=mlp_cfg,
        )
        baseline_preds["B3_residual_mlp_loso"] = mlp_loso["pred_deltas"]
        baseline_preds["B3_residual_mlp_loco"] = mlp_loco["pred_deltas"]
        print(f"[baselines] B3_residual_mlp LOSO+LOCO finished in {time.perf_counter() - t_b3:.1f}s", flush=True)

        t_b4 = time.perf_counter()
        rh_loso = run_rhaister_tier2_cv(
            bundle,
            cv_scheme="loso",
            drug_fp_cache_path=str(fp_cache) if fp_cache.is_file() else None,
            esm2_cache_path=str(esm2_cache) if esm2_cache.is_file() else None,
            config=RhaisterConfig(),
        )
        rh_loco = run_rhaister_tier2_cv(
            bundle,
            cv_scheme="loco",
            drug_fp_cache_path=str(fp_cache) if fp_cache.is_file() else None,
            esm2_cache_path=str(esm2_cache) if esm2_cache.is_file() else None,
            config=RhaisterConfig(),
        )
        baseline_preds["B4_rhaister_loso"] = rh_loso["pred_deltas"]
        baseline_preds["B4_rhaister_loco"] = rh_loco["pred_deltas"]
        print(f"[baselines] B4_rhaister LOSO+LOCO finished in {time.perf_counter() - t_b4:.1f}s", flush=True)

    b5_diagnostics: dict[str, Any] | None = None
    if l1000_cmap is not None and l1000_cmap.genes == [g.upper() for g in bundle.genes]:
        cmap_preds, cmap_meta = l1000_cmap.predict_batch(
            perturbations,
            perturbation_types=[c.perturbation_type for c in bundle.contrasts],
        )
        baseline_preds["B5_lincs_cmap"] = cmap_preds
        match_counts = dict(sorted(Counter(str(m["match_type"]) for m in cmap_meta).items()))
        b5_diagnostics = {
            "n_ref_signatures": len(l1000_cmap.compound_names),
            "n_ref_with_smiles": sum(bool(s) for s in l1000_cmap.smiles),
            "fp_backend": l1000_cmap.fp_backend,
            "match_type_counts": match_counts,
        }
        print(f"[b5] Tier 2 B5_lincs_cmap match types: {match_counts}", flush=True)

    baseline_rows: list[dict[str, Any]] = list(preserved_baseline_rows)
    all_per_contrast_rows.extend(preserved_baseline_rows)
    n_base_methods = len(baseline_preds)
    for m_idx, (m_name, preds) in enumerate(baseline_preds.items(), start=1):
        t_eval = time.perf_counter()
        rows = evaluate_method_contrasts(
            method_name=m_name,
            contrast_ids=bundle.contrast_ids,
            pred_deltas=preds,
            true_deltas=true_deltas,
            strata=strata,
            padj=padj_mat,
            split_half_r=shr_vec,
            accessions=accessions,
            cell_lines=cell_lines,
            perturbations=perturbations,
            is_unseen_cell_line=unseen_flags,
            genes=bundle.genes,
            hallmark_gene_sets=hallmark_gs,
            reactome_gene_sets=reactome_gs,
            gsea_cache=gsea_cache,
        )
        baseline_rows.extend(rows)
        all_per_contrast_rows.extend(rows)
        dt_eval = time.perf_counter() - t_eval
        g_msg = (
            f" | hallmark_r={_mean_finite(rows, 'hallmark_nes_pearson')}"
            f" | reactome_r={_mean_finite(rows, 'reactome_nes_pearson')}"
            f" | gsea_cache={gsea_cache.stats()}"
            if args.run_gsea
            else ""
        )
        print(
            f"[baselines {m_idx}/{n_base_methods}] {m_name} | {dt_eval:.1f}s | "
            f"r={_mean_finite(rows, 'pearson_delta')}{g_msg}",
            flush=True,
        )

    require_b5 = l1000_path.is_file()
    validate_b5_not_stale_zeros(baseline_rows, require_present=require_b5)
    _atomic_write_csv(pd.DataFrame(baseline_rows), baselines_csv_path)

    # 4. Stratum summary with 10,000x bootstrap 95% CIs + paired Wilcoxon BH-FDR
    validate_b5_not_stale_zeros(all_per_contrast_rows, require_present=require_b5)
    stratum_summary = summarize_benchmark_by_stratum(
        all_per_contrast_rows, n_boot=args.n_boot, seed=args.seed
    )
    _atomic_write_csv(
        pd.DataFrame(stratum_summary), paths.metrics_dir / "tier2_benchmark_by_stratum.csv"
    )

    primary_ref = f"cellgemma_{args.primary_decoder}__{args.primary_scaling_view}"
    available_methods = sorted({str(r["method"]) for r in all_per_contrast_rows})
    if primary_ref not in available_methods:
        primary_ref = "B3_residual_mlp_loso"

    paired_stats = paired_method_comparisons(
        all_per_contrast_rows,
        reference_method=primary_ref,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    _atomic_write_csv(
        pd.DataFrame(paired_stats), paths.metrics_dir / "tier2_paired_stats_vs_baselines.csv"
    )

    tier2_summary = {
        "n_tier2_contrasts": n_contrasts,
        "n_genes": n_genes,
        "reference_method": primary_ref,
        "methods_evaluated": available_methods,
        "n_bootstrap": args.n_boot,
        "run_gsea": bool(args.run_gsea),
        "gsea_cache_stats": gsea_cache.stats() if args.run_gsea else None,
        "reused_pretrained_sweep": bool(
            args.reuse_pretrained_sweep and sweep_csv_path.is_file() and not hcc15_ckpt_path.is_file()
        ),
        "only_refreshed_b5": did_only_refresh_b5,
        "b5_lincs_cmap": b5_diagnostics,
        "gate3_tier1": gate3_report,
        "outputs": {
            "baselines_per_contrast_csv": str(paths.metrics_dir / "tier2_baselines_per_contrast.csv"),
            "benchmark_by_stratum_csv": str(paths.metrics_dir / "tier2_benchmark_by_stratum.csv"),
            "paired_stats_csv": str(paths.metrics_dir / "tier2_paired_stats_vs_baselines.csv"),
        },
    }
    (paths.metrics_dir / "tier2_week3_summary.json").write_text(
        json.dumps(tier2_summary, indent=2), encoding="utf-8"
    )
    print(f"[tier2-baselines] Saved publication benchmark outputs -> {paths.metrics_dir}", flush=True)

    auto_unassign = bool(args.auto_unassign) or should_auto_unassign(default=False)
    if auto_unassign:
        print("[runtime] Auto-unassign enabled; releasing Colab runtime...", flush=True)
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    return tier2_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args, _ = parser.parse_known_args(argv)
    run_tier2_baselines(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
