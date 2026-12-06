#!/usr/bin/env python3
"""Tier 2 Bulk Calibration (Colab CPU High-RAM — 0 GPU CUs): Assay-Calibrated LUSC Bulk ExpressionDecoder.

Consumes saved Tier 2 Stage 1 JSONL checkpoints + `tier2_lusc_contrasts.npz` (+ optional Tier 2
pretrained 6-decoder sweep & B1-B5 baseline CSVs from Drive) and executes with ZERO GPU CUs:
1. Strictly leakage-free nested LOSO and LOCO CV over `alpha in {1, 5, 10, 25, 50}` with hard
   zero-leakage assertions and strict isolation/exclusion of quarantined `GSE92742` `HCC15` L1000.
2. Diagnostic fixed-alpha sweep (Figure 3b) testing the dense-bulk alpha=1 vs alpha=50 hypothesis.
3. Optional secondary ablations: input scaling views, prior modes (`mean_global` vs `no_prior`
   vs `mean_pert`), exposure bias (`cellgemma_generated` vs `ground_truth_ranked`), post-hoc
   calibration (`global_scalar_affine`, `per_gene_ridge`, `pretrained_residual_decoder`), and
   isolated evaluation on quarantined `HCC15` L1000 if present.
4. Full Paper #3 §3.2 evaluation, calibration diagnostics, paired Wilcoxon + BH-FDR & Cliff's
   delta vs best naive pretrained decoder & Tier 2 baselines (B1-B5), and Gate 4 verdict summary.
5. Full-Tier-2-fitted LUSC Bulk `ExpressionDecoder` atomic artifact export ready for Tier 3.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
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

from cellgemma_lusc.checkpoint import (  # noqa: E402
    DEFAULT_DRIVE_ROOT,
    DEFAULT_EPHEMERAL_HF_CACHE,
    JsonlCheckpointStore,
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
from cellgemma_lusc.decoder.expression_decoder import load_pretrained_decoder  # noqa: E402
from cellgemma_lusc.decoder.lusc_bulk_decoder import (  # noqa: E402
    DEFAULT_ALPHA_GRID,
    LUSCBulkDecoderConfig,
    atomic_write_csv,
    atomic_write_json,
    evaluate_gate4_lusc_bulk_decoder,
    evaluate_lusc_decoder_on_hcc15_audit,
    evaluate_nested_cv_result,
    fit_full_tier2_lusc_bulk_decoder,
    load_nested_cv_oof_npz,
    run_alpha_grid_diagnostic_cv,
    run_nested_lusc_bulk_decoder_cv,
    run_posthoc_calibration_ablation_cv,
    save_lusc_bulk_decoder_artifact,
    save_nested_cv_outputs,
    select_best_naive_pretrained_method,
)
from cellgemma_lusc.decoder.pretrained_sweep import (  # noqa: E402
    PRETRAINED_SWEEP_DECODERS,
    reconstruct_single_decoder_tier2,
    sweep_pretrained_decoders,
)
from cellgemma_lusc.evaluation.benchmark_eval import (  # noqa: E402
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_HALLMARK_LIBRARY,
    DEFAULT_REACTOME_LIBRARY,
    evaluate_method_contrasts,
)

DEFAULT_TIER2_SUBDIR = "tier2"
DEFAULT_DECODER_OUT_SUBDIR = "results/week4_lusc_decoder"
DEFAULT_MODEL_ID = "google/cellgemma-e4b"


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


def _env_float(names: str | Sequence[str], default: float) -> float:
    keys = (names,) if isinstance(names, str) else tuple(names)
    for name in keys:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            return float(raw)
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


def _parse_float_csv(raw: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in str(raw).split(",") if x.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    """Create Tier 2 LUSC Bulk ExpressionDecoder CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run Tier 2 assay-calibrated LUSC Bulk ExpressionDecoder nested LOSO/LOCO CV."
    )
    parser.add_argument("--drive-root", default=os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT))
    parser.add_argument("--tier2-dir", default=os.environ.get("TIER2_OUT_DIR", ""))
    parser.add_argument("--output-dir", default=_env_str(("TIER2_DECODER_OUT_DIR", "WEEK4_OUT_DIR"), ""))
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
        help="Tier 2 Stage 1 JSONL checkpoint (default: <drive>/results/predictions/tier2_lusc_mean_global_vllm_bf16.jsonl).",
    )
    parser.add_argument(
        "--no-prior-checkpoint",
        default=os.environ.get("TIER2_NO_PRIOR_CHECKPOINT", ""),
        help="Optional no_prior Stage 1 JSONL checkpoint for prior ablation.",
    )
    parser.add_argument(
        "--mean-pert-checkpoint",
        default=os.environ.get("TIER2_MEAN_PERT_CHECKPOINT", ""),
        help="Optional mean_pert Stage 1 JSONL checkpoint for prior ablation.",
    )
    parser.add_argument(
        "--pert-priors-json",
        default=os.environ.get("TIER2_PERT_PRIORS_JSON", ""),
        help="Optional JSON mapping seen perturbations to gene->delta dicts for mean_pert ablation.",
    )
    parser.add_argument(
        "--hcc15-checkpoint",
        default=os.environ.get("TIER2_HCC15_CHECKPOINT", ""),
        help="Optional quarantined HCC15 L1000 Stage 1 JSONL checkpoint.",
    )
    parser.add_argument(
        "--pretrained-sweep-csv",
        default=_env_str(("TIER2_PRETRAINED_SWEEP_CSV", "WEEK3_PRETRAINED_SWEEP_CSV"), ""),
        help="Optional Tier 2 pretrained 6-decoder sweep CSV (default: <drive>/results/metrics/tier2_pretrained_decoder_sweep.csv).",
    )
    parser.add_argument(
        "--baselines-csv",
        default=_env_str(("TIER2_BASELINES_CSV", "WEEK3_BASELINES_CSV"), ""),
        help="Optional Tier 2 B1-B5 baselines CSV (default: <drive>/results/metrics/tier2_baselines_per_contrast.csv).",
    )
    parser.add_argument(
        "--sweep-pretrained-if-missing",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_DECODER_SWEEP_PRETRAINED_IF_MISSING", "WEEK4_SWEEP_PRETRAINED_IF_MISSING"), True),
        help="If Tier 2 pretrained sweep CSV is absent, compute it directly from HF decoders.",
    )
    parser.add_argument(
        "--alpha-grid",
        default=_env_str(
            ("TIER2_DECODER_ALPHA_GRID", "WEEK4_ALPHA_GRID"),
            ",".join(f"{a:g}" for a in DEFAULT_ALPHA_GRID),
        ),
        help="Comma-separated asymmetric penalty alpha grid (default: 1,5,10,25,50).",
    )
    parser.add_argument(
        "--scaling-view",
        default=_env_str(("TIER2_DECODER_SCALING_VIEW", "WEEK4_SCALING_VIEW"), "raw_log2cpm"),
        choices=("raw_log2cpm", "log1p_cp10k", "tahoe_depth_S1543", "replogle_depth_S12142"),
    )
    parser.add_argument(
        "--prior-mode",
        default=_env_str(("TIER2_DECODER_PRIOR_MODE", "WEEK4_PRIOR_MODE"), "mean_global"),
        choices=("mean_global", "no_prior", "mean_pert"),
    )
    parser.add_argument(
        "--selection-metric",
        default=_env_str(("TIER2_DECODER_SELECTION_METRIC", "WEEK4_SELECTION_METRIC"), "top50_deg_r2"),
        choices=("top50_deg_r2", "deg_mae", "pearson_delta", "calibration_error"),
    )
    parser.add_argument("--lr", type=float, default=_env_float(("TIER2_DECODER_LR", "WEEK4_LR"), 1e-3))
    parser.add_argument("--batch-size", type=int, default=_env_int(("TIER2_DECODER_BATCH_SIZE", "WEEK4_BATCH_SIZE"), 4096))
    parser.add_argument("--max-epochs", type=int, default=_env_int(("TIER2_DECODER_MAX_EPOCHS", "WEEK4_MAX_EPOCHS"), 5))
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=_env_int(("TIER2_DECODER_EARLY_STOPPING_PATIENCE", "WEEK4_EARLY_STOPPING_PATIENCE"), 2),
    )
    parser.add_argument(
        "--inner-max-folds",
        type=int,
        default=_env_int(("TIER2_DECODER_INNER_MAX_FOLDS", "WEEK4_INNER_MAX_FOLDS"), 5),
        help="Max inner CV folds per outer fold (0 = exhaustive inner LOO).",
    )
    parser.add_argument(
        "--inner-max-repeats",
        type=int,
        default=_env_int(("TIER2_DECODER_INNER_MAX_REPEATS", "WEEK4_INNER_MAX_REPEATS"), 3),
        help="Max Stage 1 repeats per contrast inside inner CV (0 = all repeats).",
    )
    parser.add_argument(
        "--loso-exclude-same-cell-line",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_DECODER_LOSO_EXCLUDE_SAME_CELL_LINE", "WEEK4_LOSO_EXCLUDE_SAME_CELL_LINE"), True),
    )
    parser.add_argument(
        "--loco-exclude-same-study",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_DECODER_LOCO_EXCLUDE_SAME_STUDY", "WEEK4_LOCO_EXCLUDE_SAME_STUDY"), True),
    )
    parser.add_argument(
        "--run-alpha-sweep",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_DECODER_RUN_ALPHA_SWEEP", "WEEK4_RUN_ALPHA_SWEEP"), True),
        help="Run diagnostic fixed-alpha outer CV sweep across alpha_grid (Figure 3b).",
    )
    parser.add_argument(
        "--run-ablations",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_DECODER_RUN_ABLATIONS", "WEEK4_RUN_ABLATIONS"), True),
        help="Run secondary scaling-view, prior-mode, exposure-bias, and post-hoc calibration ablations.",
    )
    parser.add_argument(
        "--run-gsea",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_DECODER_RUN_GSEA", "WEEK4_RUN_GSEA"), False),
        help="Run Hallmark & Reactome preranked GSEA (requires gseapy).",
    )
    parser.add_argument(
        "--only-refresh-ground-truth-ranked",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(("TIER2_DECODER_ONLY_REFRESH_GT_RANKED", "WEEK4_ONLY_REFRESH_GT_RANKED"), False),
        help=(
            "Opt-in fast refresh: preserve existing LOSO/LOCO OOF predictions, alpha sweep, "
            "other ablations, and exported full-Tier-2 artifact on Drive; recompute ONLY "
            "ablation_lusc_bulk_loso__ground_truth_ranked and regenerate Gate 4 tables."
        ),
    )
    parser.add_argument("--n-boot", type=int, default=_env_int(("TIER2_DECODER_N_BOOT", "WEEK4_N_BOOT"), DEFAULT_BOOTSTRAP_N))
    parser.add_argument("--seed", type=int, default=_env_int("SEED", 42))
    parser.add_argument("--device", default=_env_str(("TIER2_DECODER_DEVICE", "WEEK4_DEVICE"), "cpu"))
    parser.add_argument("--auto-unassign", action="store_true")
    return parser


def _parse_pretrained_method_label(method_label: str) -> tuple[str, str] | None:
    """Parse `cellgemma_<decoder>__<scaling_view>` -> `(decoder_name, scaling_view)`."""
    if not method_label.startswith("cellgemma_") or "__" not in method_label:
        return None
    rest = method_label[len("cellgemma_") :]
    dec_name, view = rest.split("__", 1)
    if dec_name in PRETRAINED_SWEEP_DECODERS:
        return dec_name, view
    return None


def _load_optional_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def run_tier2_lusc_bulk_decoder(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full Tier 2 LUSC Bulk ExpressionDecoder pipeline on CPU and save atomically."""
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
    out_dir = (
        Path(args.output_dir)
        if str(args.output_dir).strip()
        else paths.drive_root / DEFAULT_DECODER_OUT_SUBDIR
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_tier2_bundle(tier2_dir)
    print(
        f"[tier2-decoder] Loaded Tier 2 bundle: {len(bundle.contrasts)} contrasts x "
        f"{len(bundle.genes):,} genes from {tier2_dir}",
        flush=True,
    )

    ckpt_path = (
        Path(args.tier2_checkpoint)
        if str(args.tier2_checkpoint).strip()
        else paths.predictions_dir / "tier2_lusc_mean_global_vllm_bf16.jsonl"
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Stage 1 JSONL checkpoint not found at {ckpt_path}. "
            "Run Tier 2 Phase A (`notebooks/04_tier2_inference_and_baselines.ipynb`) first."
        )

    alpha_grid = _parse_float_csv(args.alpha_grid)
    inner_max_folds = None if int(args.inner_max_folds) <= 0 else int(args.inner_max_folds)
    inner_max_repeats = None if int(args.inner_max_repeats) <= 0 else int(args.inner_max_repeats)

    primary_cfg = LUSCBulkDecoderConfig(
        alpha_grid=alpha_grid,
        scaling_view=args.scaling_view,
        prior_mode=args.prior_mode,
        target_source="cellgemma_generated",
        selection_metric=args.selection_metric,
        lr=float(args.lr),
        batch_size=int(args.batch_size),
        max_epochs=int(args.max_epochs),
        early_stopping_patience=int(args.early_stopping_patience),
        seed=int(args.seed),
        device=str(args.device),
        loso_exclude_same_cell_line=bool(args.loso_exclude_same_cell_line),
        loco_exclude_same_study=bool(args.loco_exclude_same_study),
        inner_max_folds=inner_max_folds,
        inner_max_repeats=inner_max_repeats,
    )

    pert_priors: dict[str, dict[str, float]] | None = None
    if str(args.pert_priors_json).strip() and Path(args.pert_priors_json).is_file():
        pert_priors = json.loads(Path(args.pert_priors_json).read_text(encoding="utf-8"))

    hallmark_gs = DEFAULT_HALLMARK_LIBRARY if args.run_gsea else None
    reactome_gs = DEFAULT_REACTOME_LIBRARY if args.run_gsea else None

    # Optional fast-refresh path: preserve saved LOSO/LOCO/alpha-sweep/other-ablations/artifact
    # and recompute ONLY `ablation_lusc_bulk_loso__ground_truth_ranked` + Gate 4 tables.
    loso_oof_path = out_dir / "lusc_bulk_loso_oof_predictions.npz"
    loco_oof_path = out_dir / "lusc_bulk_loco_oof_predictions.npz"
    ab_csv_path = out_dir / "week4_ablations_per_contrast.csv"
    alpha_csv_path = out_dir / "week4_alpha_sweep_summary.csv"
    if args.only_refresh_ground_truth_ranked:
        if loso_oof_path.is_file() and loco_oof_path.is_file() and ab_csv_path.is_file():
            existing_ab_df = pd.read_csv(ab_csv_path)
            other_ab_df = existing_ab_df[
                existing_ab_df["method"].astype(str)
                != "ablation_lusc_bulk_loso__ground_truth_ranked"
            ]
            if not other_ab_df.empty:
                print(
                    "[tier2-decoder] --only-refresh-ground-truth-ranked active: reusing saved LOSO/LOCO "
                    f"OOF NPZs and {len(other_ab_df)} existing non-gt_ranked ablation rows; "
                    "recomputing ablation_lusc_bulk_loso__ground_truth_ranked only.",
                    flush=True,
                )
                cal_rows_ref: list[dict[str, Any]] = []
                for sch, npz_p in (("loso", loso_oof_path), ("loco", loco_oof_path)):
                    oof = load_nested_cv_oof_npz(npz_p)
                    cov = np.where(oof["covered_mask"])[0]
                    rows_s = evaluate_method_contrasts(
                        method_name=f"cellgemma_lusc_bulk_{sch}",
                        contrast_ids=[oof["contrast_ids"][int(i)] for i in cov],
                        pred_deltas=oof["pred_deltas"][cov],
                        true_deltas=oof["true_deltas"][cov],
                        strata=[oof["strata"][int(i)] for i in cov],
                        padj=oof["padj"][cov],
                        split_half_r=oof["split_half_r"][cov],
                        accessions=[oof["accessions"][int(i)] for i in cov],
                        cell_lines=[oof["cell_lines"][int(i)] for i in cov],
                        perturbations=[oof["perturbations"][int(i)] for i in cov],
                        is_unseen_cell_line=[oof["is_unseen_cell_line"][int(i)] for i in cov],
                        genes=oof["genes"],
                        hallmark_gene_sets=hallmark_gs,
                        reactome_gene_sets=reactome_gs,
                    )
                    for row, idx in zip(rows_s, cov):
                        row["cv_scheme"] = sch
                        row["selected_alpha"] = float(oof["selected_alphas_per_contrast"][int(idx)])
                    cal_rows_ref.extend(rows_s)

                gt_cfg_ref = LUSCBulkDecoderConfig(
                    **{
                        **primary_cfg.to_dict(),
                        "alpha_grid": alpha_grid,
                        "target_source": "ground_truth_ranked",
                    }
                )
                gt_res_ref = run_nested_lusc_bulk_decoder_cv(
                    bundle,
                    ckpt_path,
                    cv_scheme="loso",
                    config=gt_cfg_ref,
                    method_name="ablation_lusc_bulk_loso__ground_truth_ranked",
                    pert_mean_deltas=pert_priors,
                )
                gt_rows_ref = evaluate_nested_cv_result(
                    gt_res_ref, hallmark_gene_sets=hallmark_gs, reactome_gene_sets=reactome_gs
                )
                ab_rows_ref = other_ab_df.to_dict(orient="records") + gt_rows_ref
                atomic_write_csv(ab_csv_path, ab_rows_ref)

                sweep_csv_ref = (
                    Path(args.pretrained_sweep_csv)
                    if str(args.pretrained_sweep_csv).strip()
                    else paths.metrics_dir / "tier2_pretrained_decoder_sweep.csv"
                )
                baselines_csv_ref = (
                    Path(args.baselines_csv)
                    if str(args.baselines_csv).strip()
                    else paths.metrics_dir / "tier2_baselines_per_contrast.csv"
                )
                pre_rows_ref = _load_optional_csv_rows(sweep_csv_ref)
                base_rows_ref = _load_optional_csv_rows(baselines_csv_ref)
                alpha_rows_ref = _load_optional_csv_rows(alpha_csv_path)

                gate4_ref = evaluate_gate4_lusc_bulk_decoder(
                    calibrated_rows=cal_rows_ref,
                    calibrated_methods=("cellgemma_lusc_bulk_loso", "cellgemma_lusc_bulk_loco"),
                    pretrained_rows=pre_rows_ref,
                    baseline_rows=base_rows_ref,
                    ablation_rows=ab_rows_ref,
                    alpha_sweep_rows=alpha_rows_ref,
                    n_boot=int(args.n_boot),
                    seed=int(args.seed),
                    leakage_audit_passed=bool(gt_res_ref.leakage_audit_passed),
                )
                per_contrast_csv_ref = atomic_write_csv(
                    out_dir / "week4_per_contrast_metrics.csv", gate4_ref["per_contrast_rows"]
                )
                stratum_csv_ref = atomic_write_csv(
                    out_dir / "week4_benchmark_by_stratum.csv", gate4_ref["stratum_summary"]
                )
                paired_csv_ref = atomic_write_csv(
                    out_dir / "week4_paired_stats.csv", gate4_ref["paired_comparisons"]
                )
                gate4_json_ref = atomic_write_json(
                    out_dir / "week4_gate4_verdict.json", gate4_ref["gate4_verdict"]
                )

                summary_path_ref = out_dir / "week4_lusc_decoder_summary.json"
                prior_summary = (
                    json.loads(summary_path_ref.read_text(encoding="utf-8"))
                    if summary_path_ref.is_file()
                    else {}
                )
                prior_summary.update(
                    {
                        "only_refreshed_ground_truth_ranked": True,
                        "gate4_verdict": gate4_ref["gate4_verdict"]["verdict"],
                        "gate4_passed": gate4_ref["gate4_verdict"]["passed"],
                        "best_naive_pretrained": gate4_ref["gate4_verdict"]["best_naive_pretrained"][
                            "best_method"
                        ],
                        "outputs": {
                            "per_contrast_csv": str(per_contrast_csv_ref),
                            "benchmark_by_stratum_csv": str(stratum_csv_ref),
                            "paired_stats_csv": str(paired_csv_ref),
                            "gate4_verdict_json": str(gate4_json_ref),
                        },
                    }
                )
                atomic_write_json(summary_path_ref, prior_summary)
                print(
                    f"[tier2-decoder] Fast ground_truth_ranked refresh done | "
                    f"Gate 4 verdict={prior_summary['gate4_verdict']} | summary -> {summary_path_ref}",
                    flush=True,
                )
                auto_unassign = bool(args.auto_unassign) or should_auto_unassign(default=False)
                if auto_unassign:
                    print("[runtime] Auto-unassign enabled; releasing Colab CPU runtime...", flush=True)
                    unassign_colab_runtime(enabled=True, delay_seconds=5.0)
                return prior_summary
        print(
            "[tier2-decoder] --only-refresh-ground-truth-ranked requested, but prior Tier 2 decoder Drive "
            "outputs are incomplete; running full Tier 2 LUSC bulk decoder pipeline.",
            flush=True,
        )

    # 1. Primary strictly leakage-free nested LOSO & LOCO CV
    print(
        f"[tier2-decoder] Running nested LOSO CV (alpha_grid={alpha_grid}, "
        f"exclude_same_cell_line={primary_cfg.loso_exclude_same_cell_line})...",
        flush=True,
    )
    loso_res = run_nested_lusc_bulk_decoder_cv(
        bundle,
        ckpt_path,
        cv_scheme="loso",
        config=primary_cfg,
        method_name="cellgemma_lusc_bulk_loso",
        pert_mean_deltas=pert_priors,
    )
    loso_files = save_nested_cv_outputs(loso_res, out_dir, prefix="lusc_bulk_loso")

    print(
        f"[tier2-decoder] Running nested LOCO CV (alpha_grid={alpha_grid}, "
        f"exclude_same_study={primary_cfg.loco_exclude_same_study})...",
        flush=True,
    )
    loco_res = run_nested_lusc_bulk_decoder_cv(
        bundle,
        ckpt_path,
        cv_scheme="loco",
        config=primary_cfg,
        method_name="cellgemma_lusc_bulk_loco",
        pert_mean_deltas=pert_priors,
    )
    loco_files = save_nested_cv_outputs(loco_res, out_dir, prefix="lusc_bulk_loco")

    calibrated_rows: list[dict[str, Any]] = []
    calibrated_rows.extend(
        evaluate_nested_cv_result(
            loso_res, hallmark_gene_sets=hallmark_gs, reactome_gene_sets=reactome_gs
        )
    )
    calibrated_rows.extend(
        evaluate_nested_cv_result(
            loco_res, hallmark_gene_sets=hallmark_gs, reactome_gene_sets=reactome_gs
        )
    )

    # 2. Diagnostic fixed-alpha sweep (Figure 3b: alpha in {1, 5, 10, 25, 50})
    alpha_sweep_rows: list[dict[str, Any]] = []
    if args.run_alpha_sweep:
        print("[tier2-decoder] Running diagnostic fixed-alpha sweep (LOSO & LOCO)...", flush=True)
        for sch in ("loso", "loco"):
            _, rows_a = run_alpha_grid_diagnostic_cv(
                bundle,
                ckpt_path,
                cv_scheme=sch,
                config=primary_cfg,
                pert_mean_deltas=pert_priors,
            )
            alpha_sweep_rows.extend(rows_a)
        atomic_write_csv(out_dir / "week4_alpha_sweep_summary.csv", alpha_sweep_rows)

    # 3. Load Tier 2 naive pretrained sweep & B1-B5 baselines (or run sweep if missing)
    sweep_csv = (
        Path(args.pretrained_sweep_csv)
        if str(args.pretrained_sweep_csv).strip()
        else paths.metrics_dir / "tier2_pretrained_decoder_sweep.csv"
    )
    baselines_csv = (
        Path(args.baselines_csv)
        if str(args.baselines_csv).strip()
        else paths.metrics_dir / "tier2_baselines_per_contrast.csv"
    )
    pretrained_rows = _load_optional_csv_rows(sweep_csv)
    baseline_rows = _load_optional_csv_rows(baselines_csv)

    pretrained_runs_cache: dict[tuple[str, str], Any] = {}
    if not pretrained_rows and args.sweep_pretrained_if_missing:
        print(
            "[tier2-decoder] Tier 2 pretrained sweep CSV absent; computing 6-decoder sweep on CPU...",
            flush=True,
        )
        sweep = sweep_pretrained_decoders(
            bundle=bundle,
            checkpoint_path_or_records=ckpt_path,
            decoder_names=PRETRAINED_SWEEP_DECODERS,
            scaling_views=("raw_log2cpm", "tahoe_depth_S1543", "replogle_depth_S12142"),
            prior_mode="mean_global",
            model_id=args.model_id,
            cache_dir=paths.hf_cache_dir,
            hf_token=hf_token,
            device=str(args.device),
        )
        pretrained_runs_cache = sweep["unseen_runs"]
        for (dec_name, view), run_pred in pretrained_runs_cache.items():
            pretrained_rows.extend(
                evaluate_method_contrasts(
                    method_name=f"cellgemma_{dec_name}__{view}",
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
                )
            )

    best_pre_info = select_best_naive_pretrained_method(pretrained_rows)
    best_pre_label = best_pre_info["best_method"]

    # 4. Optional secondary ablations (scaling views, prior modes, target source, post-hoc calibration)
    ablation_rows: list[dict[str, Any]] = []
    ablation_metadata: dict[str, Any] = {}
    if args.run_ablations:
        print("[tier2-decoder] Running secondary ablations under strict LOSO CV...", flush=True)

        # 4a. Scaling-view ablations
        for alt_view in ("tahoe_depth_S1543", "replogle_depth_S12142"):
            if alt_view == primary_cfg.scaling_view:
                continue
            v_cfg = LUSCBulkDecoderConfig(
                **{**primary_cfg.to_dict(), "alpha_grid": alpha_grid, "scaling_view": alt_view}
            )
            v_res = run_nested_lusc_bulk_decoder_cv(
                bundle,
                ckpt_path,
                cv_scheme="loso",
                config=v_cfg,
                method_name=f"ablation_lusc_bulk_loso__{alt_view}",
                pert_mean_deltas=pert_priors,
            )
            ablation_rows.extend(evaluate_nested_cv_result(v_res))

        # 4b. Prior-mode ablations (no_prior & mean_pert)
        no_prior_ckpt = (
            Path(args.no_prior_checkpoint)
            if str(args.no_prior_checkpoint).strip()
            else paths.predictions_dir / "tier2_lusc_no_prior_vllm_bf16.jsonl"
        )
        np_source = no_prior_ckpt if no_prior_ckpt.is_file() else ckpt_path
        np_cfg = LUSCBulkDecoderConfig(
            **{**primary_cfg.to_dict(), "alpha_grid": alpha_grid, "prior_mode": "no_prior"}
        )
        np_res = run_nested_lusc_bulk_decoder_cv(
            bundle,
            np_source,
            cv_scheme="loso",
            config=np_cfg,
            method_name="ablation_lusc_bulk_loso__no_prior",
        )
        ablation_rows.extend(evaluate_nested_cv_result(np_res))

        mean_pert_ckpt = (
            Path(args.mean_pert_checkpoint)
            if str(args.mean_pert_checkpoint).strip()
            else paths.predictions_dir / "tier2_lusc_mean_pert_vllm_bf16.jsonl"
        )
        mp_source = mean_pert_ckpt if mean_pert_ckpt.is_file() else ckpt_path
        mp_cfg = LUSCBulkDecoderConfig(
            **{**primary_cfg.to_dict(), "alpha_grid": alpha_grid, "prior_mode": "mean_pert"}
        )
        mp_res = run_nested_lusc_bulk_decoder_cv(
            bundle,
            mp_source,
            cv_scheme="loso",
            config=mp_cfg,
            method_name="ablation_lusc_bulk_loso__mean_pert",
            pert_mean_deltas=pert_priors,
        )
        ablation_rows.extend(evaluate_nested_cv_result(mp_res))

        # 4c. Exposure-bias ablation: ground_truth_ranked training targets vs Stage 1 generated
        gt_cfg = LUSCBulkDecoderConfig(
            **{
                **primary_cfg.to_dict(),
                "alpha_grid": alpha_grid,
                "target_source": "ground_truth_ranked",
            }
        )
        gt_res = run_nested_lusc_bulk_decoder_cv(
            bundle,
            ckpt_path,
            cv_scheme="loso",
            config=gt_cfg,
            method_name="ablation_lusc_bulk_loso__ground_truth_ranked",
            pert_mean_deltas=pert_priors,
        )
        ablation_rows.extend(evaluate_nested_cv_result(gt_res))

        # 4d. Post-hoc calibration comparators over best naive pretrained decoder
        pre_preds_for_posthoc: np.ndarray | None = None
        parsed_best = _parse_pretrained_method_label(best_pre_label) if best_pre_label else None
        if parsed_best is not None:
            dec_name, view_name = parsed_best
            if (dec_name, view_name) in pretrained_runs_cache:
                run_obj = pretrained_runs_cache[(dec_name, view_name)]
                if run_obj.contrast_ids == bundle.contrast_ids:
                    pre_preds_for_posthoc = run_obj.pred_deltas
            elif args.sweep_pretrained_if_missing:
                try:
                    dec_obj, md_obj = load_pretrained_decoder(
                        dec_name,
                        model_id=args.model_id,
                        cache_dir=str(paths.hf_cache_dir),
                        hf_token=hf_token,
                    )
                    run_obj = reconstruct_single_decoder_tier2(
                        bundle=bundle,
                        records_by_prompt_id=JsonlCheckpointStore(ckpt_path).load_by_prompt_id(),
                        decoder_name=dec_name,
                        decoder=dec_obj,
                        mean_deltas=md_obj,
                        scaling_view=view_name,
                        device=str(args.device),
                    )
                    if run_obj.contrast_ids == bundle.contrast_ids:
                        pre_preds_for_posthoc = run_obj.pred_deltas
                except Exception as exc:
                    print(
                        f"[warn] Skipping post-hoc comparators over {best_pre_label}: {exc}",
                        flush=True,
                    )

        if pre_preds_for_posthoc is not None:
            for posthoc_method in (
                "global_scalar_affine",
                "per_gene_ridge",
                "pretrained_residual_decoder",
            ):
                ph_res = run_posthoc_calibration_ablation_cv(
                    bundle,
                    pre_preds_for_posthoc,
                    method=posthoc_method,
                    cv_scheme="loso",
                    config=primary_cfg,
                    checkpoint_path_or_records=ckpt_path,
                    method_name=f"ablation_{posthoc_method}_loso",
                )
                ablation_rows.extend(ph_res["per_contrast_rows"])
                ablation_metadata[posthoc_method] = {
                    "n_folds": len(ph_res["fold_params"]),
                    "reference_pretrained": best_pre_label,
                }

        if ablation_rows:
            atomic_write_csv(out_dir / "week4_ablations_per_contrast.csv", ablation_rows)

    # 5. Full §3.2 evaluation, paired Wilcoxon + BH-FDR, Cliff's delta & Gate 4 verdict
    gate4_out = evaluate_gate4_lusc_bulk_decoder(
        calibrated_rows=calibrated_rows,
        calibrated_methods=("cellgemma_lusc_bulk_loso", "cellgemma_lusc_bulk_loco"),
        pretrained_rows=pretrained_rows,
        baseline_rows=baseline_rows,
        ablation_rows=ablation_rows,
        alpha_sweep_rows=alpha_sweep_rows,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        leakage_audit_passed=bool(loso_res.leakage_audit_passed and loco_res.leakage_audit_passed),
    )

    per_contrast_csv = atomic_write_csv(
        out_dir / "week4_per_contrast_metrics.csv", gate4_out["per_contrast_rows"]
    )
    stratum_csv = atomic_write_csv(
        out_dir / "week4_benchmark_by_stratum.csv", gate4_out["stratum_summary"]
    )
    paired_csv = atomic_write_csv(
        out_dir / "week4_paired_stats.csv", gate4_out["paired_comparisons"]
    )
    gate4_json = atomic_write_json(out_dir / "week4_gate4_verdict.json", gate4_out["gate4_verdict"])

    # 6. Full-Tier-2-fitted LUSC Bulk ExpressionDecoder artifact (ready for Tier 3)
    print("[tier2-decoder] Fitting full-Tier-2 LUSC Bulk ExpressionDecoder artifact...", flush=True)
    artifact = fit_full_tier2_lusc_bulk_decoder(
        bundle,
        ckpt_path,
        config=primary_cfg,
        nested_cv_results=(loso_res, loco_res),
        pert_mean_deltas=pert_priors,
        extra_metadata={"gate4_verdict": gate4_out["gate4_verdict"]["verdict"]},
    )
    artifact_paths_out = save_lusc_bulk_decoder_artifact(artifact, out_dir / "lusc_bulk_decoder")
    artifact_paths_dec = save_lusc_bulk_decoder_artifact(artifact, paths.decoders_dir / "lusc_bulk")

    # 7. Isolated quarantined HCC15 L1000 audit evaluation (if bundle + checkpoint present)
    hcc15_audit_summary: dict[str, Any] | None = None
    hcc15_npz = tier2_dir / "tier2_l1000_hcc15_audit.npz"
    hcc15_ckpt = (
        Path(args.hcc15_checkpoint)
        if str(args.hcc15_checkpoint).strip()
        else paths.predictions_dir / "tier2_hcc15_l1000_audit_vllm_bf16.jsonl"
    )
    if hcc15_npz.is_file() and hcc15_ckpt.is_file():
        print("[tier2-decoder] Evaluating quarantined HCC15 L1000 audit arm in strict isolation...", flush=True)
        l1000_bundle = load_l1000_hcc15_audit_bundle(hcc15_npz)
        hcc15_ctrl = next(
            (
                c.ctrl_log2_cpm
                for c in bundle.contrasts
                if c.cell_line.strip().upper() in ("HCC-15", "HCC15")
            ),
            np.mean(bundle.ctrl_log2_cpm_matrix(), axis=0),
        )
        _, audit_rows = evaluate_lusc_decoder_on_hcc15_audit(
            artifact,
            l1000_bundle,
            hcc15_ctrl,
            hcc15_ckpt,
            device=str(args.device),
        )
        audit_csv = atomic_write_csv(out_dir / "week4_quarantined_hcc15_audit.csv", audit_rows)
        r_vals = [float(r["pearson_delta"]) for r in audit_rows if np.isfinite(r["pearson_delta"])]
        hcc15_audit_summary = {
            "quarantined_audit_arm": True,
            "n_signatures": len(audit_rows),
            "mean_pearson_delta": float(np.mean(r_vals)) if r_vals else float("nan"),
            "output_csv": str(audit_csv),
        }

    summary = {
        "n_tier2_contrasts": len(bundle.contrasts),
        "n_genes": len(bundle.genes),
        "config": primary_cfg.to_dict(),
        "loso_summary": {
            "n_outer_folds": len(loso_res.fold_logs),
            "n_covered_contrasts": int(np.sum(loso_res.covered_mask)),
            "selected_alpha_counts": loso_res.to_summary_dict()["selected_alpha_counts"],
            "oof_npz": str(loso_files["oof_npz"]),
            "summary_json": str(loso_files["summary_json"]),
        },
        "loco_summary": {
            "n_outer_folds": len(loco_res.fold_logs),
            "n_covered_contrasts": int(np.sum(loco_res.covered_mask)),
            "selected_alpha_counts": loco_res.to_summary_dict()["selected_alpha_counts"],
            "oof_npz": str(loco_files["oof_npz"]),
            "summary_json": str(loco_files["summary_json"]),
        },
        "full_refit_artifact": {
            "selected_alpha": artifact.selected_alpha,
            "parameter_counts": artifact.metadata["parameter_counts"],
            "out_dir": str(artifact_paths_out["dir"]),
            "decoders_dir": str(artifact_paths_dec["dir"]),
        },
        "gate4_verdict": gate4_out["gate4_verdict"]["verdict"],
        "gate4_passed": gate4_out["gate4_verdict"]["passed"],
        "best_naive_pretrained": best_pre_label,
        "ablation_metadata": ablation_metadata,
        "quarantined_hcc15_audit": hcc15_audit_summary,
        "outputs": {
            "per_contrast_csv": str(per_contrast_csv),
            "benchmark_by_stratum_csv": str(stratum_csv),
            "paired_stats_csv": str(paired_csv),
            "gate4_verdict_json": str(gate4_json),
        },
    }
    summary_path = atomic_write_json(out_dir / "week4_lusc_decoder_summary.json", summary)
    print(
        f"[tier2-decoder] Done | Gate 4 verdict={summary['gate4_verdict']} | "
        f"full-refit alpha={artifact.selected_alpha:g} | summary -> {summary_path}",
        flush=True,
    )

    auto_unassign = bool(args.auto_unassign) or should_auto_unassign(default=False)
    if auto_unassign:
        print("[runtime] Auto-unassign enabled; releasing Colab CPU runtime...", flush=True)
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args, _ = parser.parse_known_args(argv)
    run_tier2_lusc_bulk_decoder(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
