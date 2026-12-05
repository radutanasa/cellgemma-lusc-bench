"""Assay-calibrated LUSC Bulk `ExpressionDecoder` with leakage-free nested LOSO/LOCO CV.

Implements Paper #3 Week 4 & Plan §1.4 / §3.2:
- Exact CellGemma Stage 2 `ExpressionDecoder` (12-dim gene features + baseline -> 3x32 ReLU MLP
  with BatchNorm1d(13) & Eq. M.9 non-negative soft-clamp; 2,593 Linear / 2,619 trainable params),
  trained under asymmetric MSE loss L_recon(alpha) (Eq. M.10).
- Strictly leakage-free nested Leave-One-Study-Out (LOSO) and Leave-One-Cell-Line-Out (LOCO) CV
  reusing `cv_splits.py` with hard zero-leakage assertions on every outer AND inner fold,
  fold-internal mean-shift estimation, and strict rejection/isolation of quarantined
  `GSE92742` (`HCC15`) L1000 records.
- Inner CV grid search over `alpha in {1, 5, 10, 25, 50}` logging per-fold selected alpha,
  inner validation scores, and out-of-fold predictions.
- Secondary ablations: input scaling views (`raw_log2cpm`, `tahoe_depth_S1543`,
  `replogle_depth_S12142`), prior modes (`mean_global`, `no_prior`, `mean_pert`), target sources
  (`cellgemma_generated` vs `ground_truth_ranked`), post-hoc calibration comparators
  (`global_scalar_affine`, `per_gene_ridge`, `pretrained_residual_decoder`), and isolated
  evaluation on quarantined `HCC15` L1000.
- Full §3.2 evaluation (`benchmark_eval.py`), calibration diagnostics, paired Wilcoxon + BH-FDR
  and Cliff's delta vs best naive pretrained decoder & Week 3 baselines (B1-B5), explicit Gate 4
  verdict summary, and atomic `.npz`/`.json`/`.safetensors` serialization ready for Week 5 Tier 3.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import safetensors.torch
import torch

from cellgemma_lusc.baselines.cv_splits import (
    CVFold,
    make_tier2_loco_folds,
    make_tier2_loso_folds,
    verify_fold_zero_leakage,
)
from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord, Tier2LUSCBundle
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle
from cellgemma_lusc.decoder.expression_decoder import (
    DEFAULT_INPUT_DIM,
    EXPECTED_SAFETENSORS_KEYS,
    ExpressionDecoder,
    build_decoder_features,
    count_parameters,
    reconstruct_expression,
    train_expression_decoder,
)
from cellgemma_lusc.decoder.pretrained_sweep import (
    PRETRAINED_SWEEP_DECODERS,
    DecoderRunPredictions,
    _index_checkpoint_records,
    _resolve_record_for_contrast,
    reconstruct_single_decoder_hcc15_audit,
)
from cellgemma_lusc.evaluation.benchmark_eval import (
    DEFAULT_BOOTSTRAP_N,
    evaluate_method_contrasts,
    evaluate_single_contrast,
    paired_method_comparisons,
    summarize_benchmark_by_stratum,
)
from cellgemma_lusc.inference.parser import ParsedResidual, parse_residual_genes
from cellgemma_lusc.prompts.tier2_prompts import (
    BONUS_STRATA,
    EXPLORATORY_STRATA,
    QUARANTINED_STRATUM,
    VALID_SCALING_VIEWS,
    assign_tier2_eval_stratum,
    compute_ctrl_expression_view,
    is_contrast_unseen_cell_line,
    normalize_prior_mode,
)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (1.0, 5.0, 10.0, 25.0, 50.0)
DEFAULT_RIDGE_LAMBDA_GRID: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)
VALID_TARGET_SOURCES: frozenset[str] = frozenset({"cellgemma_generated", "ground_truth_ranked"})
VALID_SELECTION_METRICS: frozenset[str] = frozenset(
    {"top50_deg_r2", "deg_mae", "pearson_delta", "calibration_error"}
)
VALID_POSTHOC_METHODS: frozenset[str] = frozenset(
    {"global_scalar_affine", "per_gene_ridge", "pretrained_residual_decoder"}
)

GATE4_COMPARISON_METRICS: tuple[str, ...] = (
    "pearson_delta",
    "top50_deg_r2",
    "de_spearman_lfc",
    "top50_dir_match",
    "pr_auc",
    "calibration_slope",
    "deg_mae",
    "overprediction_rate",
)

ARTIFACT_SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# Atomic File Serialization Helpers
# ---------------------------------------------------------------------------


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Atomically write UTF-8 text via temp file + fsync + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write JSON with NaN/Inf sanitized to `null` for strict JSON consumers."""

    def _sanitize(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, float)):
            val = float(obj)
            return None if not np.isfinite(val) else val
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return _sanitize(obj.tolist())
        return obj

    text = json.dumps(_sanitize(payload), indent=indent) + "\n"
    return atomic_write_text(path, text)


def atomic_write_csv(path: str | Path, rows_or_df: Sequence[Mapping[str, Any]] | pd.DataFrame) -> Path:
    """Atomically write a CSV file via temp file + fsync + `os.replace`."""
    df = rows_or_df if isinstance(rows_or_df, pd.DataFrame) else pd.DataFrame(rows_or_df)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            df.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_save_npz(path: str | Path, **arrays: Any) -> Path:
    """Atomically write a compressed `.npz` archive via temp file + fsync + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


# ---------------------------------------------------------------------------
# Configuration & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LUSCBulkDecoderConfig:
    """Hyperparameters and CV rules for the assay-calibrated LUSC Bulk `ExpressionDecoder`."""

    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID
    scaling_view: str = "raw_log2cpm"
    prior_mode: str = "mean_global"
    target_source: str = "cellgemma_generated"
    selection_metric: str = "top50_deg_r2"
    lr: float = 1e-3
    batch_size: int = 4096
    max_epochs: int = 5
    early_stopping_patience: int = 2
    seed: int = 42
    device: str = "cpu"
    loso_exclude_same_cell_line: bool = True
    loco_exclude_same_study: bool = True
    inner_max_folds: int | None = 5
    inner_max_repeats: int | None = 3
    gt_top_k_up: int = 500
    gt_top_k_down: int = 500
    gt_min_abs_lfc: float = 0.25
    apply_truncation_clamp: bool = False
    clamp_floor: int = 550

    def __post_init__(self) -> None:
        if not self.alpha_grid:
            raise ValueError("alpha_grid must contain at least one positive value.")
        for a in self.alpha_grid:
            if float(a) <= 0.0:
                raise ValueError(f"All alpha values must be > 0, got {a}.")
        if self.scaling_view not in VALID_SCALING_VIEWS:
            raise ValueError(
                f"Unsupported scaling_view {self.scaling_view!r}. "
                f"Expected one of {sorted(VALID_SCALING_VIEWS)}."
            )
        normalize_prior_mode(self.prior_mode)
        if self.target_source not in VALID_TARGET_SOURCES:
            raise ValueError(
                f"Unsupported target_source {self.target_source!r}. "
                f"Expected one of {sorted(VALID_TARGET_SOURCES)}."
            )
        if self.selection_metric not in VALID_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported selection_metric {self.selection_metric!r}. "
                f"Expected one of {sorted(VALID_SELECTION_METRICS)}."
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["alpha_grid"] = [float(a) for a in self.alpha_grid]
        return d


@dataclass
class OuterFoldLog:
    """Audit log for one outer nested-CV fold."""

    fold_id: str
    scheme: str
    held_out_groups: list[str]
    n_train_contrasts: int
    n_test_contrasts: int
    n_train_gene_instances: int
    selected_alpha: float
    selected_epochs: int
    inner_n_folds: int
    inner_alpha_metrics: dict[str, dict[str, float]]
    test_contrast_ids: list[str]
    test_mean_pearson_delta: float
    test_mean_top50_deg_r2: float
    test_mean_deg_mae: float
    test_mean_calibration_slope: float
    test_mean_overprediction_rate: float


@dataclass
class NestedLUSCBulkCVResult:
    """Complete out-of-fold predictions and audit metadata from nested LOSO or LOCO CV."""

    cv_scheme: str
    method_name: str
    config: LUSCBulkDecoderConfig
    genes: list[str]
    contrast_ids: list[str]
    strata: list[str]
    accessions: list[str]
    cell_lines: list[str]
    perturbations: list[str]
    is_unseen_cell_line: list[bool]
    is_bonus: list[bool]
    is_exploratory: list[bool]
    covered_mask: np.ndarray  # (N,) bool
    pred_deltas: np.ndarray  # (N, G) float32
    true_deltas: np.ndarray  # (N, G) float32
    mean_shift_deltas: np.ndarray  # (N, G) float32
    padj: np.ndarray  # (N, G) float32
    split_half_r: np.ndarray  # (N,) float32
    selected_alphas_per_contrast: np.ndarray  # (N,) float32 (NaN if uncovered)
    fold_logs: list[OuterFoldLog]
    repeat_deltas: list[np.ndarray] = field(default_factory=list)
    quarantined_audit_arm: bool = False
    leakage_audit_passed: bool = True

    def to_summary_dict(self) -> dict[str, Any]:
        covered_alphas = [
            float(a) for a in self.selected_alphas_per_contrast if np.isfinite(a)
        ]
        alpha_counts = Counter(str(int(a)) if a.is_integer() else f"{a:g}" for a in covered_alphas)
        return {
            "cv_scheme": self.cv_scheme,
            "method_name": self.method_name,
            "config": self.config.to_dict(),
            "n_total_contrasts": len(self.contrast_ids),
            "n_covered_contrasts": int(np.sum(self.covered_mask)),
            "n_genes": len(self.genes),
            "n_outer_folds": len(self.fold_logs),
            "quarantined_audit_arm": self.quarantined_audit_arm,
            "leakage_audit_passed": self.leakage_audit_passed,
            "selected_alpha_counts": dict(sorted(alpha_counts.items())),
            "selected_alpha_median": float(np.median(covered_alphas)) if covered_alphas else float("nan"),
            "fold_logs": [asdict(f) for f in self.fold_logs],
        }


@dataclass
class LUSCBulkDecoderArtifact:
    """Full-Tier-2-fitted LUSC Bulk `ExpressionDecoder` ready for Week 5 Tier 3 transfer."""

    decoder: ExpressionDecoder
    mean_delta_global: dict[str, float]
    genes: list[str]
    config: LUSCBulkDecoderConfig
    selected_alpha: float
    training_history: dict[str, list[float]]
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal Pre-Parsed Feature Alignment & Fold Helpers
# ---------------------------------------------------------------------------


@dataclass
class _AlignedContrast:
    record: Tier2ContrastRecord
    eval_stratum: str
    ctrl_view: np.ndarray  # (G,) float32
    true_delta: np.ndarray  # (G,) float32
    padj: np.ndarray  # (G,) float32
    parsed_repeats: list[ParsedResidual]
    repeat_feats: list[np.ndarray]  # each (K_r, 12) float32
    repeat_gene_idxs: list[np.ndarray]  # each (K_r,) int64


def _assert_bundle_not_quarantined(contrasts: Sequence[Tier2ContrastRecord]) -> None:
    for rec in contrasts:
        if assign_tier2_eval_stratum(rec) == QUARANTINED_STRATUM:
            raise ValueError(
                f"Quarantined contrast {rec.contrast_id!r} ({rec.accession}) MUST NOT enter "
                "LUSC Bulk ExpressionDecoder training or unseen LOSO/LOCO cross-validation."
            )


def _load_records_mapping(
    checkpoint_path_or_records: str | Path | Mapping[str, Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    if isinstance(checkpoint_path_or_records, (str, Path)):
        return JsonlCheckpointStore(checkpoint_path_or_records).load_by_prompt_id()
    return dict(checkpoint_path_or_records)


def _prepare_aligned_contrasts(
    bundle: Tier2LUSCBundle,
    records_by_prompt_id: Mapping[str, Mapping[str, Any]],
    config: LUSCBulkDecoderConfig,
    *,
    require_all_contrasts: bool = False,
) -> tuple[list[str], dict[str, int], list[_AlignedContrast]]:
    """Validate non-quarantine, align Stage 1 checkpoints, and pre-extract invariant 12-dim features."""
    _assert_bundle_not_quarantined(bundle.contrasts)

    genes = [str(g).upper() for g in bundle.genes]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    builder_pm = normalize_prior_mode(config.prior_mode)

    by_prompt, by_contrast = _index_checkpoint_records(
        records_by_prompt_id, prior_mode=config.prior_mode
    )
    # Fallback index ignoring prior_mode when Stage 1 was only run under mean_global
    # (e.g., when evaluating Stage 2 no_prior / mean_pert decoder ablations on shared Stage 1 outputs)
    _, by_contrast_any = _index_checkpoint_records(records_by_prompt_id, prior_mode=None)

    aligned: list[_AlignedContrast] = []
    for rec in bundle.contrasts:
        eval_stratum = assign_tier2_eval_stratum(rec)
        ckpt_rec = _resolve_record_for_contrast(
            rec, by_prompt, by_contrast, config.prior_mode, config.scaling_view
        )
        if ckpt_rec is None:
            ckpt_rec = by_contrast_any.get(rec.contrast_id)
        if ckpt_rec is None:
            if require_all_contrasts:
                raise KeyError(
                    f"Missing Stage 1 checkpoint record for contrast {rec.contrast_id!r} "
                    f"(prior_mode={config.prior_mode!r}, scaling_view={config.scaling_view!r})."
                )
            continue

        gens = list(ckpt_rec.get("generations", []))
        truncs = [bool(t) for t in ckpt_rec.get("is_truncated", [False] * len(gens))]
        if not gens:
            continue

        ctrl_view = compute_ctrl_expression_view(rec, view=config.scaling_view)
        true_delta = np.asarray(rec.delta_lfc, dtype=np.float32)
        padj = np.asarray(rec.padj, dtype=np.float32)

        parsed_list: list[ParsedResidual] = []
        feats_list: list[np.ndarray] = []
        idxs_list: list[np.ndarray] = []
        dummy_base = np.zeros(len(genes), dtype=np.float32)

        for raw_text, is_trunc in zip(gens, truncs):
            parsed = parse_residual_genes(
                str(raw_text),
                valid_genes=gene_to_idx.keys(),
                is_truncated=is_trunc,
                apply_truncation_clamp=config.apply_truncation_clamp,
                clamp_floor=config.clamp_floor,
            )
            feats, _, idxs = build_decoder_features(
                up_genes=parsed.up_genes,
                down_genes=parsed.down_genes,
                gene_to_idx=gene_to_idx,
                baseline_expr=dummy_base,
                eff_up=parsed.eff_up,
                eff_down=parsed.eff_down,
                prior_mode=builder_pm,
            )
            parsed_list.append(parsed)
            feats_list.append(feats)
            idxs_list.append(np.asarray(idxs, dtype=np.int64))

        aligned.append(
            _AlignedContrast(
                record=rec,
                eval_stratum=eval_stratum,
                ctrl_view=ctrl_view,
                true_delta=true_delta,
                padj=padj,
                parsed_repeats=parsed_list,
                repeat_feats=feats_list,
                repeat_gene_idxs=idxs_list,
            )
        )

    return genes, gene_to_idx, aligned


def _align_prior_mapping(
    genes: Sequence[str],
    delta_source: Mapping[str, float] | np.ndarray,
) -> np.ndarray:
    if isinstance(delta_source, np.ndarray):
        arr = np.asarray(delta_source, dtype=np.float32).ravel()
        if arr.shape[0] != len(genes):
            raise ValueError(
                f"Prior vector length {arr.shape[0]} does not match gene count {len(genes)}."
            )
        return arr
    upper = {str(k).upper(): float(v) for k, v in delta_source.items()}
    return np.array([upper.get(str(g).upper(), 0.0) for g in genes], dtype=np.float32)


def _compute_fold_prior_vectors(
    aligned: Sequence[_AlignedContrast],
    train_idx: np.ndarray,
    genes: Sequence[str],
    builder_prior_mode: str,
    *,
    fixed_mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    pert_mean_deltas: Mapping[str, Mapping[str, float] | np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute strictly fold-internal prior delta vector(s) from `train_idx` only."""
    n_genes = len(genes)
    if builder_prior_mode == "unconditioned":
        return np.zeros(n_genes, dtype=np.float32), {}

    if fixed_mean_delta_global is not None:
        global_vec = _align_prior_mapping(genes, fixed_mean_delta_global)
    else:
        train_deltas = np.stack([aligned[int(i)].true_delta for i in train_idx], axis=0)
        global_vec = np.mean(train_deltas, axis=0).astype(np.float32)

    pert_vecs: dict[str, np.ndarray] = {}
    if builder_prior_mode == "mean_perturbation":
        # External perturbation priors (e.g., seen Tahoe drugs)
        if pert_mean_deltas is not None:
            for k, v in pert_mean_deltas.items():
                pert_vecs[str(k).strip().lower()] = _align_prior_mapping(genes, v)
        # Fold-internal perturbation means from training contrasts only
        by_pert: dict[str, list[np.ndarray]] = {}
        for i in train_idx:
            key = aligned[int(i)].record.perturbation.strip().lower()
            by_pert.setdefault(key, []).append(aligned[int(i)].true_delta)
        for key, mats in by_pert.items():
            if key not in pert_vecs:
                pert_vecs[key] = np.mean(np.stack(mats, axis=0), axis=0).astype(np.float32)

    return global_vec, pert_vecs


def _prior_for_contrast(
    item: _AlignedContrast,
    global_vec: np.ndarray,
    pert_vecs: Mapping[str, np.ndarray],
    builder_prior_mode: str,
) -> np.ndarray:
    if builder_prior_mode == "unconditioned":
        return global_vec
    if builder_prior_mode == "mean_perturbation":
        cid_key = item.record.contrast_id.strip().lower()
        pert_key = item.record.perturbation.strip().lower()
        if cid_key in pert_vecs:
            return pert_vecs[cid_key]
        if pert_key in pert_vecs:
            return pert_vecs[pert_key]
    return global_vec


def _build_training_tensors_for_indices(
    aligned: Sequence[_AlignedContrast],
    indices: np.ndarray,
    genes: Sequence[str],
    gene_to_idx: Mapping[str, int],
    global_vec: np.ndarray,
    pert_vecs: Mapping[str, np.ndarray],
    config: LUSCBulkDecoderConfig,
    *,
    max_repeats: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble gene-level `(features [M, 12], base_expr [M], target_residuals [M])` for `indices`."""
    builder_pm = normalize_prior_mode(config.prior_mode)
    feat_chunks: list[np.ndarray] = []
    base_chunks: list[np.ndarray] = []
    targ_chunks: list[np.ndarray] = []

    for idx in indices:
        item = aligned[int(idx)]
        prior_vec = _prior_for_contrast(item, global_vec, pert_vecs, builder_pm)
        baseline = np.maximum(0.0, item.ctrl_view + prior_vec).astype(np.float32)
        target_expr = np.maximum(0.0, item.ctrl_view + item.true_delta).astype(np.float32)
        target_res = (target_expr - baseline).astype(np.float32)

        if config.target_source == "cellgemma_generated":
            n_reps = len(item.repeat_feats)
            lim = n_reps if max_repeats is None else min(n_reps, int(max_repeats))
            for r in range(lim):
                g_idxs = item.repeat_gene_idxs[r]
                if g_idxs.size == 0:
                    continue
                feat_chunks.append(item.repeat_feats[r])
                base_chunks.append(baseline[g_idxs])
                targ_chunks.append(target_res[g_idxs])
        else:
            # Ground-truth ranked residual list (exposure-bias ablation).
            # Match each Stage 1 repeat's (k_up, k_down, eff_up, eff_down) length distribution
            # so BatchNorm1d running_var[2:4] matches cellgemma_generated and cleanly isolates
            # gene-identity / ranking exposure bias without length-distribution shift.
            thr = float(config.gt_min_abs_lfc)
            pos_strong = np.where(target_res > thr)[0]
            pos_weak = np.where((target_res > 0.0) & (target_res <= thr))[0]
            up_pool = np.concatenate(
                [
                    pos_strong[np.argsort(-target_res[pos_strong], kind="mergesort")]
                    if pos_strong.size > 0
                    else np.array([], dtype=np.int64),
                    pos_weak[np.argsort(-target_res[pos_weak], kind="mergesort")]
                    if pos_weak.size > 0
                    else np.array([], dtype=np.int64),
                ]
            )
            neg_strong = np.where(target_res < -thr)[0]
            neg_weak = np.where((target_res < 0.0) & (target_res >= -thr))[0]
            dn_pool = np.concatenate(
                [
                    neg_strong[np.argsort(target_res[neg_strong], kind="mergesort")]
                    if neg_strong.size > 0
                    else np.array([], dtype=np.int64),
                    neg_weak[np.argsort(target_res[neg_weak], kind="mergesort")]
                    if neg_weak.size > 0
                    else np.array([], dtype=np.int64),
                ]
            )

            n_reps = len(item.parsed_repeats)
            if n_reps > 0:
                lim = n_reps if max_repeats is None else min(n_reps, int(max_repeats))
                repeat_specs: list[tuple[int, int, int | None, int | None]] = [
                    (
                        len(item.parsed_repeats[r].up_genes),
                        len(item.parsed_repeats[r].down_genes),
                        item.parsed_repeats[r].eff_up,
                        item.parsed_repeats[r].eff_down,
                    )
                    for r in range(lim)
                ]
            else:
                repeat_specs = [
                    (
                        min(int(config.gt_top_k_up), int(pos_strong.size)),
                        min(int(config.gt_top_k_down), int(neg_strong.size)),
                        None,
                        None,
                    )
                ]

            for k_up, k_down, eff_up, eff_down in repeat_specs:
                up_order = up_pool[:k_up] if k_up > 0 else np.array([], dtype=np.int64)
                dn_order = dn_pool[:k_down] if k_down > 0 else np.array([], dtype=np.int64)
                up_genes = [genes[int(g)] for g in up_order]
                dn_genes = [genes[int(g)] for g in dn_order]
                feats, base_vals, idxs = build_decoder_features(
                    up_genes=up_genes,
                    down_genes=dn_genes,
                    gene_to_idx=gene_to_idx,
                    baseline_expr=baseline,
                    eff_up=eff_up,
                    eff_down=eff_down,
                    prior_mode=builder_pm,
                )
                if idxs:
                    idx_arr = np.asarray(idxs, dtype=np.int64)
                    feat_chunks.append(feats)
                    base_chunks.append(base_vals)
                    targ_chunks.append(target_res[idx_arr])

    if not feat_chunks:
        return (
            np.zeros((0, DEFAULT_INPUT_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    return (
        np.concatenate(feat_chunks, axis=0).astype(np.float32),
        np.concatenate(base_chunks, axis=0).astype(np.float32),
        np.concatenate(targ_chunks, axis=0).astype(np.float32),
    )


def _predict_with_decoder(
    aligned: Sequence[_AlignedContrast],
    indices: np.ndarray,
    genes: Sequence[str],
    decoder: ExpressionDecoder,
    global_vec: np.ndarray,
    pert_vecs: Mapping[str, np.ndarray],
    config: LUSCBulkDecoderConfig,
    *,
    max_repeats: int | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Reconstruct mean LFC, mean-shift delta, and per-repeat LFC stack for `indices`."""
    builder_pm = normalize_prior_mode(config.prior_mode)
    decoder.eval()

    pred_by_idx: dict[int, np.ndarray] = {}
    ms_by_idx: dict[int, np.ndarray] = {}
    reps_by_idx: dict[int, np.ndarray] = {}

    for idx_val in indices:
        idx = int(idx_val)
        item = aligned[idx]
        prior_vec = _prior_for_contrast(item, global_vec, pert_vecs, builder_pm)
        baseline = np.maximum(0.0, item.ctrl_view + prior_vec).astype(np.float32)
        ms_delta = (baseline - item.ctrl_view).astype(np.float32)

        n_reps = len(item.parsed_repeats)
        lim = n_reps if max_repeats is None else min(n_reps, int(max_repeats))
        rep_lfcs: list[np.ndarray] = []
        for r in range(lim):
            feats = item.repeat_feats[r]
            g_idxs = item.repeat_gene_idxs[r]
            residual_vec = np.zeros(len(genes), dtype=np.float32)
            if g_idxs.size > 0:
                base_vals = baseline[g_idxs]
                with torch.no_grad():
                    deltas = decoder(
                        torch.as_tensor(feats, dtype=torch.float32, device=config.device),
                        torch.as_tensor(base_vals, dtype=torch.float32, device=config.device),
                    )
                residual_vec[g_idxs] = deltas.detach().cpu().numpy().reshape(-1)
            pred_expr = np.maximum(0.0, baseline + residual_vec).astype(np.float32)
            rep_lfcs.append((pred_expr - item.ctrl_view).astype(np.float32))

        rep_stack = np.stack(rep_lfcs, axis=0).astype(np.float32)
        pred_by_idx[idx] = np.mean(rep_stack, axis=0).astype(np.float32)
        ms_by_idx[idx] = ms_delta
        reps_by_idx[idx] = rep_stack

    return pred_by_idx, ms_by_idx, reps_by_idx


def _make_outer_folds(
    contrasts: Sequence[Tier2ContrastRecord],
    cv_scheme: str,
    config: LUSCBulkDecoderConfig,
) -> tuple[list[CVFold], bool, bool]:
    scheme = cv_scheme.strip().lower()
    if scheme == "loso":
        folds = make_tier2_loso_folds(
            contrasts, also_exclude_same_cell_line=config.loso_exclude_same_cell_line
        )
        return folds, True, bool(config.loso_exclude_same_cell_line)
    if scheme == "loco":
        folds = make_tier2_loco_folds(
            contrasts, also_exclude_same_study=config.loco_exclude_same_study
        )
        return folds, bool(config.loco_exclude_same_study), True
    raise ValueError(f"Unsupported cv_scheme {cv_scheme!r} (expected 'loso' or 'loco').")


def _make_inner_folds(
    contrasts: Sequence[Tier2ContrastRecord],
    outer_train_idx: np.ndarray,
    cv_scheme: str,
    config: LUSCBulkDecoderConfig,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct strictly leakage-free inner `(global_train_idx, global_val_idx)` folds.

    Every inner fold is verified disjoint by study (LOSO) or cell line (LOCO), AND verified to be
    a strict subset of `outer_train_idx` with zero overlap with outer test samples.
    When `config.inner_max_folds` is set and the number of unique inner groups exceeds it, groups
    are deterministically bucketed into `inner_max_folds` group-disjoint folds for fast CPU runtime.
    """
    outer_train_list = [int(i) for i in outer_train_idx.tolist()]
    outer_train_set = set(outer_train_list)
    sub_contrasts = [contrasts[i] for i in outer_train_list]
    accessions = [str(c.accession) for c in sub_contrasts]
    cell_lines = [str(c.cell_line) for c in sub_contrasts]
    scheme = cv_scheme.strip().lower()

    if scheme == "loso":
        primary_groups = sorted(set(accessions))
        group_vals = accessions
        check_study = True
        check_line = bool(config.loso_exclude_same_cell_line)
    else:
        primary_groups = sorted(set(cell_lines))
        group_vals = cell_lines
        check_study = bool(config.loco_exclude_same_study)
        check_line = True

    if len(primary_groups) < 2:
        # Degenerate tiny synthetic dataset where outer_train has only 1 group: fall back to
        # contrast-level split only if >= 2 contrasts exist (still strictly inside outer_train).
        if len(outer_train_list) < 2:
            return []
        mid = max(1, len(outer_train_list) // 2)
        tr = np.asarray(outer_train_list[:mid], dtype=np.int64)
        va = np.asarray(outer_train_list[mid:], dtype=np.int64)
        return [(tr, va)]

    if config.inner_max_folds is not None and len(primary_groups) > int(config.inner_max_folds):
        k_buckets = int(config.inner_max_folds)
        group_buckets = [set(primary_groups[b::k_buckets]) for b in range(k_buckets)]
    else:
        group_buckets = [{g} for g in primary_groups]

    def _build_buckets(strict_cross: bool) -> list[tuple[np.ndarray, np.ndarray]]:
        built: list[tuple[np.ndarray, np.ndarray]] = []
        for b_idx, val_groups in enumerate(group_buckets):
            val_local = [j for j, g in enumerate(group_vals) if g in val_groups]
            if not val_local:
                continue
            val_studies = {accessions[j] for j in val_local}
            val_lines = {cell_lines[j] for j in val_local}

            if scheme == "loso":
                tr_local = [
                    j
                    for j in range(len(sub_contrasts))
                    if accessions[j] not in val_studies
                    and (not strict_cross or cell_lines[j] not in val_lines)
                ]
            else:
                tr_local = [
                    j
                    for j in range(len(sub_contrasts))
                    if cell_lines[j] not in val_lines
                    and (not strict_cross or accessions[j] not in val_studies)
                ]
            if not tr_local:
                continue

            local_fold = CVFold(
                fold_id=f"inner_{scheme}_{b_idx}",
                scheme=f"inner_{scheme}",
                train_idx=np.asarray(tr_local, dtype=np.int64),
                test_idx=np.asarray(val_local, dtype=np.int64),
                held_out_groups=tuple(sorted(val_groups)),
            )
            verify_fold_zero_leakage(
                local_fold,
                accessions=accessions,
                cell_lines=cell_lines,
                check_study=True if scheme == "loso" else strict_cross,
                check_cell_line=True if scheme == "loco" else strict_cross,
            )
            tr_global = np.asarray([outer_train_list[j] for j in tr_local], dtype=np.int64)
            va_global = np.asarray([outer_train_list[j] for j in val_local], dtype=np.int64)
            assert set(tr_global.tolist()).issubset(outer_train_set)
            assert set(va_global.tolist()).issubset(outer_train_set)
            assert set(tr_global.tolist()).isdisjoint(set(va_global.tolist()))
            built.append((tr_global, va_global))
        return built

    inner_folds = _build_buckets(strict_cross=(check_line if scheme == "loso" else check_study))
    if not inner_folds:
        # Fallback when small datasets share cell lines across every study in outer_train
        inner_folds = _build_buckets(strict_cross=False)
    return inner_folds


def _score_selection_metric(metrics: Mapping[str, float], selection_metric: str) -> float:
    """Return scalar score to MAXIMIZE during inner-CV alpha selection."""
    if selection_metric == "top50_deg_r2":
        return float(metrics.get("top50_deg_r2", float("nan")))
    if selection_metric == "pearson_delta":
        return float(metrics.get("pearson_delta", float("nan")))
    if selection_metric == "deg_mae":
        val = float(metrics.get("deg_mae", float("nan")))
        return -val if np.isfinite(val) else float("nan")
    if selection_metric == "calibration_error":
        slope = float(metrics.get("calibration_slope", float("nan")))
        mae = float(metrics.get("deg_mae", float("nan")))
        if not (np.isfinite(slope) and np.isfinite(mae)):
            return float("nan")
        return -(abs(slope - 1.0) + mae)
    raise ValueError(f"Unsupported selection_metric {selection_metric!r}.")


def _evaluate_alpha_on_inner_folds(
    aligned: Sequence[_AlignedContrast],
    inner_folds: Sequence[tuple[np.ndarray, np.ndarray]],
    genes: Sequence[str],
    gene_to_idx: Mapping[str, int],
    alpha: float,
    config: LUSCBulkDecoderConfig,
    *,
    fold_seed_offset: int = 0,
    fixed_mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    pert_mean_deltas: Mapping[str, Mapping[str, float] | np.ndarray] | None = None,
) -> tuple[dict[str, float], int]:
    """Run inner CV for one candidate alpha, returning mean validation metrics & median best epoch."""
    builder_pm = normalize_prior_mode(config.prior_mode)
    metric_rows: list[dict[str, float]] = []
    best_epochs: list[int] = []

    for in_idx, (tr_idx, va_idx) in enumerate(inner_folds):
        global_vec, pert_vecs = _compute_fold_prior_vectors(
            aligned,
            tr_idx,
            genes,
            builder_pm,
            fixed_mean_delta_global=fixed_mean_delta_global,
            pert_mean_deltas=pert_mean_deltas,
        )
        x_tr, b_tr, y_tr = _build_training_tensors_for_indices(
            aligned,
            tr_idx,
            genes,
            gene_to_idx,
            global_vec,
            pert_vecs,
            config,
            max_repeats=config.inner_max_repeats,
        )
        if x_tr.shape[0] < 2:
            continue

        x_va, b_va, y_va = _build_training_tensors_for_indices(
            aligned,
            va_idx,
            genes,
            gene_to_idx,
            global_vec,
            pert_vecs,
            config,
            max_repeats=config.inner_max_repeats,
        )
        val_data = (x_va, b_va, y_va) if x_va.shape[0] >= 2 else None

        dec, hist = train_expression_decoder(
            features=x_tr,
            base_expression=b_tr,
            target_residuals=y_tr,
            alpha=float(alpha),
            val_data=val_data,
            lr=config.lr,
            batch_size=config.batch_size,
            max_epochs=config.max_epochs,
            early_stopping_patience=config.early_stopping_patience,
            seed=config.seed + fold_seed_offset + in_idx,
            device=config.device,
        )
        if hist.get("val_loss"):
            best_ep = int(np.argmin(hist["val_loss"])) + 1
        else:
            best_ep = max(1, len(hist.get("train_loss", [])) or config.max_epochs)
        best_epochs.append(best_ep)

        preds, _, _ = _predict_with_decoder(
            aligned,
            va_idx,
            genes,
            dec,
            global_vec,
            pert_vecs,
            config,
            max_repeats=config.inner_max_repeats,
        )
        for v_i in va_idx:
            vi = int(v_i)
            m = evaluate_single_contrast(
                preds[vi],
                aligned[vi].true_delta,
                padj=aligned[vi].padj,
                split_half_r=float(aligned[vi].record.split_half_r),
            )
            metric_rows.append(
                {
                    "pearson_delta": float(m["pearson_delta"]),
                    "top50_deg_r2": float(m["top50_deg_r2"]),
                    "deg_mae": float(m["deg_mae"]),
                    "calibration_slope": float(m["calibration_slope"]),
                    "overprediction_rate": float(m["overprediction_rate"]),
                }
            )

    summary: dict[str, float] = {}
    for key in (
        "pearson_delta",
        "top50_deg_r2",
        "deg_mae",
        "calibration_slope",
        "overprediction_rate",
    ):
        vals = [r[key] for r in metric_rows if np.isfinite(r[key])]
        summary[key] = float(np.mean(vals)) if vals else float("nan")
    summary["selection_score"] = _score_selection_metric(summary, config.selection_metric)
    selected_ep = int(round(float(np.median(best_epochs)))) if best_epochs else int(config.max_epochs)
    return summary, max(1, min(selected_ep, int(config.max_epochs)))


# ---------------------------------------------------------------------------
# Primary Nested LOSO / LOCO Cross-Validation Runner
# ---------------------------------------------------------------------------


def run_nested_lusc_bulk_decoder_cv(
    bundle: Tier2LUSCBundle,
    checkpoint_path_or_records: str | Path | Mapping[str, Mapping[str, Any]],
    *,
    cv_scheme: str = "loso",
    config: LUSCBulkDecoderConfig | None = None,
    method_name: str | None = None,
    fixed_mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    pert_mean_deltas: Mapping[str, Mapping[str, float] | np.ndarray] | None = None,
    require_all_contrasts: bool = False,
) -> NestedLUSCBulkCVResult:
    """Run strictly leakage-free nested LOSO or LOCO CV for the LUSC Bulk `ExpressionDecoder`.

    Inside each outer fold:
    1. Asserts zero index, study, and (when configured) cell-line leakage via `verify_fold_zero_leakage`.
    2. Performs inner CV strictly within `outer_fold.train_idx` over `config.alpha_grid`.
    3. Refits `ExpressionDecoder` on 100% of `outer_fold.train_idx` using the inner-selected alpha
       and fold-internal `mean_delta_global` (fit strictly on `outer_fold.train_idx`).
    4. Reconstructs held-out `outer_fold.test_idx` contrasts across all Stage 1 repeats.
    """
    cfg = config or LUSCBulkDecoderConfig()
    scheme = cv_scheme.strip().lower()
    if scheme not in ("loso", "loco"):
        raise ValueError(f"Unsupported cv_scheme {cv_scheme!r} (expected 'loso' or 'loco').")

    records = _load_records_mapping(checkpoint_path_or_records)
    genes, gene_to_idx, aligned = _prepare_aligned_contrasts(
        bundle, records, cfg, require_all_contrasts=require_all_contrasts
    )
    if len(aligned) < 2:
        raise ValueError(
            f"Need at least 2 aligned Tier 2 contrasts for nested {scheme.upper()} CV, got {len(aligned)}."
        )

    active_contrasts = [a.record for a in aligned]
    accessions = [str(c.accession) for c in active_contrasts]
    cell_lines = [str(c.cell_line) for c in active_contrasts]
    outer_folds, check_study, check_line = _make_outer_folds(active_contrasts, scheme, cfg)
    if not outer_folds:
        raise ValueError(f"No valid outer {scheme.upper()} folds could be constructed.")

    n_contrasts = len(aligned)
    n_genes = len(genes)
    builder_pm = normalize_prior_mode(cfg.prior_mode)

    oof_preds = np.zeros((n_contrasts, n_genes), dtype=np.float32)
    oof_ms = np.zeros((n_contrasts, n_genes), dtype=np.float32)
    covered = np.zeros(n_contrasts, dtype=bool)
    selected_alphas = np.full(n_contrasts, np.nan, dtype=np.float32)
    repeat_deltas: list[np.ndarray] = [
        np.zeros((0, n_genes), dtype=np.float32) for _ in range(n_contrasts)
    ]
    fold_logs: list[OuterFoldLog] = []

    for f_i, fold in enumerate(outer_folds):
        # Hard outer-fold leakage check
        verify_fold_zero_leakage(
            fold,
            accessions=accessions,
            cell_lines=cell_lines,
            check_study=check_study,
            check_cell_line=check_line,
        )
        outer_test_set = set(int(i) for i in fold.test_idx.tolist())
        outer_test_studies = {accessions[i] for i in outer_test_set}
        outer_test_lines = {cell_lines[i] for i in outer_test_set}

        # Inner CV strictly inside outer_fold.train_idx
        inner_folds = _make_inner_folds(active_contrasts, fold.train_idx, scheme, cfg)
        for tr_in, va_in in inner_folds:
            combined_in = set(tr_in.tolist()) | set(va_in.tolist())
            assert combined_in.isdisjoint(outer_test_set), "Outer test index leaked into inner CV!"
            if check_study:
                assert {accessions[i] for i in combined_in}.isdisjoint(outer_test_studies), (
                    "Outer test study leaked into inner CV!"
                )
            if check_line:
                assert {cell_lines[i] for i in combined_in}.isdisjoint(outer_test_lines), (
                    "Outer test cell line leaked into inner CV!"
                )

        inner_alpha_metrics: dict[str, dict[str, float]] = {}
        best_alpha = float(cfg.alpha_grid[0])
        best_score = -float("inf")
        best_epochs = int(cfg.max_epochs)

        if len(cfg.alpha_grid) == 1 or not inner_folds:
            best_alpha = float(cfg.alpha_grid[0])
            inner_alpha_metrics[f"{best_alpha:g}"] = {"selection_score": float("nan")}
        else:
            for alpha in cfg.alpha_grid:
                alpha_f = float(alpha)
                m_sum, ep_rec = _evaluate_alpha_on_inner_folds(
                    aligned,
                    inner_folds,
                    genes,
                    gene_to_idx,
                    alpha_f,
                    cfg,
                    # Common random numbers across candidate alphas inside each outer fold
                    fold_seed_offset=1000 * f_i,
                    fixed_mean_delta_global=fixed_mean_delta_global,
                    pert_mean_deltas=pert_mean_deltas,
                )
                inner_alpha_metrics[f"{alpha_f:g}"] = m_sum
                sc = float(m_sum["selection_score"])
                if np.isfinite(sc) and sc > best_score:
                    best_score = sc
                    best_alpha = alpha_f
                    best_epochs = ep_rec

        # Outer refit on 100% of outer_fold.train_idx (all repeats, zero test data)
        global_vec, pert_vecs = _compute_fold_prior_vectors(
            aligned,
            fold.train_idx,
            genes,
            builder_pm,
            fixed_mean_delta_global=fixed_mean_delta_global,
            pert_mean_deltas=pert_mean_deltas,
        )
        x_tr, b_tr, y_tr = _build_training_tensors_for_indices(
            aligned,
            fold.train_idx,
            genes,
            gene_to_idx,
            global_vec,
            pert_vecs,
            cfg,
            max_repeats=None,
        )
        if x_tr.shape[0] < 2:
            # No parsed gene tokens in training fold: fall back to fold prior baseline
            for t_i in fold.test_idx:
                ti = int(t_i)
                p_vec = _prior_for_contrast(aligned[ti], global_vec, pert_vecs, builder_pm)
                base = np.maximum(0.0, aligned[ti].ctrl_view + p_vec).astype(np.float32)
                delta = (base - aligned[ti].ctrl_view).astype(np.float32)
                oof_preds[ti] = delta
                oof_ms[ti] = delta
                covered[ti] = True
                selected_alphas[ti] = best_alpha
            continue

        outer_dec, _ = train_expression_decoder(
            features=x_tr,
            base_expression=b_tr,
            target_residuals=y_tr,
            alpha=best_alpha,
            val_data=None,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            max_epochs=best_epochs,
            early_stopping_patience=cfg.early_stopping_patience,
            seed=cfg.seed + 10_000 + f_i,
            device=cfg.device,
        )

        test_preds, test_ms, test_reps = _predict_with_decoder(
            aligned,
            fold.test_idx,
            genes,
            outer_dec,
            global_vec,
            pert_vecs,
            cfg,
            max_repeats=None,
        )

        fold_evals: list[dict[str, Any]] = []
        test_cids: list[str] = []
        for t_i in fold.test_idx:
            ti = int(t_i)
            oof_preds[ti] = test_preds[ti]
            oof_ms[ti] = test_ms[ti]
            repeat_deltas[ti] = test_reps[ti]
            covered[ti] = True
            selected_alphas[ti] = best_alpha
            test_cids.append(aligned[ti].record.contrast_id)
            fold_evals.append(
                evaluate_single_contrast(
                    test_preds[ti],
                    aligned[ti].true_delta,
                    padj=aligned[ti].padj,
                    split_half_r=float(aligned[ti].record.split_half_r),
                )
            )

        def _fmean(k: str) -> float:
            vals = [float(e[k]) for e in fold_evals if np.isfinite(e[k])]
            return float(np.mean(vals)) if vals else float("nan")

        fold_logs.append(
            OuterFoldLog(
                fold_id=fold.fold_id,
                scheme=fold.scheme,
                held_out_groups=list(fold.held_out_groups),
                n_train_contrasts=int(fold.train_idx.size),
                n_test_contrasts=int(fold.test_idx.size),
                n_train_gene_instances=int(x_tr.shape[0]),
                selected_alpha=best_alpha,
                selected_epochs=best_epochs,
                inner_n_folds=len(inner_folds),
                inner_alpha_metrics=inner_alpha_metrics,
                test_contrast_ids=test_cids,
                test_mean_pearson_delta=_fmean("pearson_delta"),
                test_mean_top50_deg_r2=_fmean("top50_deg_r2"),
                test_mean_deg_mae=_fmean("deg_mae"),
                test_mean_calibration_slope=_fmean("calibration_slope"),
                test_mean_overprediction_rate=_fmean("overprediction_rate"),
            )
        )

    m_name = method_name or f"cellgemma_lusc_bulk_{scheme}"
    return NestedLUSCBulkCVResult(
        cv_scheme=scheme,
        method_name=m_name,
        config=cfg,
        genes=genes,
        contrast_ids=[a.record.contrast_id for a in aligned],
        strata=[a.eval_stratum for a in aligned],
        accessions=accessions,
        cell_lines=cell_lines,
        perturbations=[a.record.perturbation for a in aligned],
        is_unseen_cell_line=[is_contrast_unseen_cell_line(a.record) for a in aligned],
        is_bonus=[
            bool(a.record.bonus_unseen_lusc) or a.eval_stratum in BONUS_STRATA for a in aligned
        ],
        is_exploratory=[a.eval_stratum in EXPLORATORY_STRATA for a in aligned],
        covered_mask=covered,
        pred_deltas=oof_preds,
        true_deltas=np.stack([a.true_delta for a in aligned], axis=0).astype(np.float32),
        mean_shift_deltas=oof_ms,
        padj=np.stack([a.padj for a in aligned], axis=0).astype(np.float32),
        split_half_r=np.array(
            [float(a.record.split_half_r) for a in aligned], dtype=np.float32
        ),
        selected_alphas_per_contrast=selected_alphas,
        fold_logs=fold_logs,
        repeat_deltas=repeat_deltas,
        quarantined_audit_arm=False,
        leakage_audit_passed=True,
    )


def run_alpha_grid_diagnostic_cv(
    bundle: Tier2LUSCBundle,
    checkpoint_path_or_records: str | Path | Mapping[str, Mapping[str, Any]],
    *,
    cv_scheme: str = "loso",
    config: LUSCBulkDecoderConfig | None = None,
    fixed_mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    pert_mean_deltas: Mapping[str, Mapping[str, float] | np.ndarray] | None = None,
) -> tuple[dict[float, NestedLUSCBulkCVResult], list[dict[str, Any]]]:
    """Evaluate every fixed `alpha` in `config.alpha_grid` under strict outer CV (Figure 3b sweep)."""
    cfg = config or LUSCBulkDecoderConfig()
    results_by_alpha: dict[float, NestedLUSCBulkCVResult] = {}
    summary_rows: list[dict[str, Any]] = []

    for alpha in cfg.alpha_grid:
        alpha_f = float(alpha)
        sub_cfg = LUSCBulkDecoderConfig(
            alpha_grid=(alpha_f,),
            scaling_view=cfg.scaling_view,
            prior_mode=cfg.prior_mode,
            target_source=cfg.target_source,
            selection_metric=cfg.selection_metric,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            max_epochs=cfg.max_epochs,
            early_stopping_patience=cfg.early_stopping_patience,
            seed=cfg.seed,
            device=cfg.device,
            loso_exclude_same_cell_line=cfg.loso_exclude_same_cell_line,
            loco_exclude_same_study=cfg.loco_exclude_same_study,
            inner_max_folds=cfg.inner_max_folds,
            inner_max_repeats=cfg.inner_max_repeats,
            gt_top_k_up=cfg.gt_top_k_up,
            gt_top_k_down=cfg.gt_top_k_down,
            gt_min_abs_lfc=cfg.gt_min_abs_lfc,
            apply_truncation_clamp=cfg.apply_truncation_clamp,
            clamp_floor=cfg.clamp_floor,
        )
        label = f"cellgemma_lusc_bulk_{cv_scheme}_alpha{int(alpha_f) if alpha_f.is_integer() else alpha_f:g}"
        res = run_nested_lusc_bulk_decoder_cv(
            bundle,
            checkpoint_path_or_records,
            cv_scheme=cv_scheme,
            config=sub_cfg,
            method_name=label,
            fixed_mean_delta_global=fixed_mean_delta_global,
            pert_mean_deltas=pert_mean_deltas,
        )
        results_by_alpha[alpha_f] = res
        cov_rows = evaluate_nested_cv_result(res)
        primary_rows = [
            r
            for r in cov_rows
            if r["is_unseen_cell_line"]
            and not r["is_exploratory"]
            and not r["is_bonus"]
            and not r["quarantined_audit_arm"]
        ]
        target_rows = primary_rows if primary_rows else cov_rows

        def _m(k: str) -> float:
            vals = [float(r[k]) for r in target_rows if np.isfinite(r[k])]
            return float(np.mean(vals)) if vals else float("nan")

        summary_rows.append(
            {
                "cv_scheme": cv_scheme,
                "alpha": alpha_f,
                "method": label,
                "n_contrasts": len(target_rows),
                "pearson_delta_mean": _m("pearson_delta"),
                "top50_deg_r2_mean": _m("top50_deg_r2"),
                "de_spearman_lfc_mean": _m("de_spearman_lfc"),
                "calibration_slope_mean": _m("calibration_slope"),
                "calibration_intercept_mean": _m("calibration_intercept"),
                "deg_mae_mean": _m("deg_mae"),
                "deg_rmse_mean": _m("deg_rmse"),
                "overprediction_rate_mean": _m("overprediction_rate"),
            }
        )

    return results_by_alpha, summary_rows


# ---------------------------------------------------------------------------
# Secondary Calibration Ablations (Global Scalar / Per-Gene Ridge / Pretrained Residual)
# ---------------------------------------------------------------------------


def _fit_global_scalar_affine(
    pred_train: np.ndarray,
    true_train: np.ndarray,
    l2_reg: float = 1e-4,
) -> tuple[float, float]:
    """Fit global `true ≈ intercept + slope * pred` across all training `(contrast, gene)` entries."""
    p = np.asarray(pred_train, dtype=np.float64).ravel()
    t = np.asarray(true_train, dtype=np.float64).ravel()
    valid = np.isfinite(p) & np.isfinite(t)
    p = p[valid]
    t = t[valid]
    if p.size < 2:
        return 1.0, 0.0
    p_mean = float(np.mean(p))
    t_mean = float(np.mean(t))
    dp = p - p_mean
    denom = float(np.sum(dp * dp)) + float(l2_reg)
    if denom <= 1e-12:
        return 1.0, 0.0
    slope = float(np.sum(dp * (t - t_mean)) / denom)
    intercept = float(t_mean - slope * p_mean)
    return slope, intercept


def _fit_per_gene_ridge(
    pred_train: np.ndarray,
    true_train: np.ndarray,
    ridge_lambda: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit vectorized per-gene Ridge calibration `true_g ≈ a_g + b_g * pred_g`shrunk toward `(0, 1)`."""
    p = np.asarray(pred_train, dtype=np.float64)
    t = np.asarray(true_train, dtype=np.float64)
    p_mean = np.mean(p, axis=0)
    t_mean = np.mean(t, axis=0)
    dp = p - p_mean[None, :]
    dt = t - t_mean[None, :]
    lam = float(ridge_lambda)
    # Shrink slope toward 1.0 when ridge_lambda is large: argmin sum (dt - b*dp)^2 + lam*(b - 1)^2
    s_xx = np.sum(dp * dp, axis=0)
    s_xy = np.sum(dp * dt, axis=0)
    slopes = (s_xy + lam * 1.0) / np.maximum(s_xx + lam, 1e-12)
    intercepts = (t_mean - slopes * p_mean) * (p.shape[0] / (p.shape[0] + lam))
    return slopes.astype(np.float32), intercepts.astype(np.float32)


def run_posthoc_calibration_ablation_cv(
    bundle: Tier2LUSCBundle,
    pretrained_pred_deltas: np.ndarray,
    *,
    method: str = "global_scalar_affine",
    cv_scheme: str = "loso",
    config: LUSCBulkDecoderConfig | None = None,
    checkpoint_path_or_records: str | Path | Mapping[str, Mapping[str, Any]] | None = None,
    ridge_lambda_grid: Sequence[float] = DEFAULT_RIDGE_LAMBDA_GRID,
    method_name: str | None = None,
) -> dict[str, Any]:
    """Run strictly leakage-free LOSO/LOCO CV for secondary calibration comparators.

    Supported `method` values:
    - `global_scalar_affine`: 2-parameter global OLS rescaling on top of naive pretrained deltas.
    - `per_gene_ridge`: per-gene Ridge affine calibration with inner-CV lambda selection.
    - `pretrained_residual_decoder`: `ExpressionDecoder` trained to predict residual correction
      `true_delta - pretrained_pred_delta` over pretrained baseline `max(0, ctrl + pretrained_pred_delta)`.
    """
    if method not in VALID_POSTHOC_METHODS:
        raise ValueError(
            f"Unsupported post-hoc calibration method {method!r}. "
            f"Expected one of {sorted(VALID_POSTHOC_METHODS)}."
        )
    _assert_bundle_not_quarantined(bundle.contrasts)

    cfg = config or LUSCBulkDecoderConfig()
    scheme = cv_scheme.strip().lower()
    pre_preds = np.asarray(pretrained_pred_deltas, dtype=np.float32)
    true_deltas = bundle.delta_lfc_matrix()
    if pre_preds.shape != true_deltas.shape:
        raise ValueError(
            f"pretrained_pred_deltas shape {pre_preds.shape} != bundle delta shape {true_deltas.shape}."
        )

    contrasts = bundle.contrasts
    accessions = [str(c.accession) for c in contrasts]
    cell_lines = [str(c.cell_line) for c in contrasts]
    outer_folds, check_study, check_line = _make_outer_folds(contrasts, scheme, cfg)
    n_contrasts, n_genes = true_deltas.shape

    oof_preds = np.zeros((n_contrasts, n_genes), dtype=np.float32)
    covered = np.zeros(n_contrasts, dtype=bool)
    fold_params: list[dict[str, Any]] = []

    if method == "pretrained_residual_decoder":
        if checkpoint_path_or_records is None:
            raise ValueError(
                "checkpoint_path_or_records is required for method='pretrained_residual_decoder'."
            )
        records = _load_records_mapping(checkpoint_path_or_records)
        genes, _, aligned = _prepare_aligned_contrasts(
            bundle, records, cfg, require_all_contrasts=True
        )
        builder_pm = normalize_prior_mode(cfg.prior_mode)
    else:
        genes = [str(g).upper() for g in bundle.genes]
        aligned = []
        builder_pm = "mean_global"

    for f_i, fold in enumerate(outer_folds):
        verify_fold_zero_leakage(
            fold,
            accessions=accessions,
            cell_lines=cell_lines,
            check_study=check_study,
            check_cell_line=check_line,
        )

        if method == "global_scalar_affine":
            slope, intercept = _fit_global_scalar_affine(
                pre_preds[fold.train_idx], true_deltas[fold.train_idx]
            )
            oof_preds[fold.test_idx] = (intercept + slope * pre_preds[fold.test_idx]).astype(
                np.float32
            )
            covered[fold.test_idx] = True
            fold_params.append(
                {"fold_id": fold.fold_id, "slope": slope, "intercept": intercept}
            )

        elif method == "per_gene_ridge":
            inner_folds = _make_inner_folds(contrasts, fold.train_idx, scheme, cfg)
            best_lam = float(ridge_lambda_grid[0])
            best_score = -float("inf")
            if len(ridge_lambda_grid) > 1 and inner_folds:
                for lam in ridge_lambda_grid:
                    scores: list[float] = []
                    for tr_in, va_in in inner_folds:
                        sl, ic = _fit_per_gene_ridge(
                            pre_preds[tr_in], true_deltas[tr_in], ridge_lambda=float(lam)
                        )
                        p_va = ic[None, :] + sl[None, :] * pre_preds[va_in]
                        for row_idx, vi in enumerate(va_in):
                            m = evaluate_single_contrast(
                                p_va[row_idx],
                                true_deltas[int(vi)],
                                padj=contrasts[int(vi)].padj,
                            )
                            sc = _score_selection_metric(m, cfg.selection_metric)
                            if np.isfinite(sc):
                                scores.append(sc)
                    mean_sc = float(np.mean(scores)) if scores else -float("inf")
                    if mean_sc > best_score:
                        best_score = mean_sc
                        best_lam = float(lam)

            slopes, intercepts = _fit_per_gene_ridge(
                pre_preds[fold.train_idx], true_deltas[fold.train_idx], ridge_lambda=best_lam
            )
            oof_preds[fold.test_idx] = (
                intercepts[None, :] + slopes[None, :] * pre_preds[fold.test_idx]
            ).astype(np.float32)
            covered[fold.test_idx] = True
            fold_params.append(
                {
                    "fold_id": fold.fold_id,
                    "selected_lambda": best_lam,
                    "mean_slope": float(np.mean(slopes)),
                }
            )

        elif method == "pretrained_residual_decoder":
            # Predict residual correction over pretrained baseline max(0, ctrl + pre_pred)
            feat_chunks: list[np.ndarray] = []
            base_chunks: list[np.ndarray] = []
            targ_chunks: list[np.ndarray] = []
            for tr_i in fold.train_idx:
                idx = int(tr_i)
                item = aligned[idx]
                base = np.maximum(0.0, item.ctrl_view + pre_preds[idx]).astype(np.float32)
                targ_expr = np.maximum(0.0, item.ctrl_view + item.true_delta).astype(np.float32)
                targ_res = (targ_expr - base).astype(np.float32)
                for r in range(len(item.repeat_feats)):
                    g_idxs = item.repeat_gene_idxs[r]
                    if g_idxs.size == 0:
                        continue
                    feat_chunks.append(item.repeat_feats[r])
                    base_chunks.append(base[g_idxs])
                    targ_chunks.append(targ_res[g_idxs])

            if feat_chunks and sum(c.shape[0] for c in feat_chunks) >= 2:
                x_tr = np.concatenate(feat_chunks, axis=0)
                b_tr = np.concatenate(base_chunks, axis=0)
                y_tr = np.concatenate(targ_chunks, axis=0)
                alpha_use = float(cfg.alpha_grid[0])
                dec, _ = train_expression_decoder(
                    features=x_tr,
                    base_expression=b_tr,
                    target_residuals=y_tr,
                    alpha=alpha_use,
                    val_data=None,
                    lr=cfg.lr,
                    batch_size=cfg.batch_size,
                    max_epochs=cfg.max_epochs,
                    seed=cfg.seed + 20_000 + f_i,
                    device=cfg.device,
                )
                dec.eval()
                for t_i in fold.test_idx:
                    idx = int(t_i)
                    item = aligned[idx]
                    base = np.maximum(0.0, item.ctrl_view + pre_preds[idx]).astype(np.float32)
                    rep_lfcs: list[np.ndarray] = []
                    for r in range(len(item.repeat_feats)):
                        g_idxs = item.repeat_gene_idxs[r]
                        res_vec = np.zeros(n_genes, dtype=np.float32)
                        if g_idxs.size > 0:
                            with torch.no_grad():
                                d = dec(
                                    torch.as_tensor(
                                        item.repeat_feats[r], dtype=torch.float32, device=cfg.device
                                    ),
                                    torch.as_tensor(
                                        base[g_idxs], dtype=torch.float32, device=cfg.device
                                    ),
                                )
                            res_vec[g_idxs] = d.detach().cpu().numpy().reshape(-1)
                        pred_expr = np.maximum(0.0, base + res_vec).astype(np.float32)
                        rep_lfcs.append((pred_expr - item.ctrl_view).astype(np.float32))
                    oof_preds[idx] = np.mean(np.stack(rep_lfcs, axis=0), axis=0).astype(np.float32)
                    covered[idx] = True
                fold_params.append(
                    {"fold_id": fold.fold_id, "alpha": alpha_use, "prior_mode": builder_pm}
                )
            else:
                oof_preds[fold.test_idx] = pre_preds[fold.test_idx]
                covered[fold.test_idx] = True
                fold_params.append({"fold_id": fold.fold_id, "fallback": "identity"})

    label = method_name or f"ablation_{method}_{scheme}"
    cov_idx = np.where(covered)[0]
    eval_rows = evaluate_method_contrasts(
        method_name=label,
        contrast_ids=[contrasts[int(i)].contrast_id for i in cov_idx],
        pred_deltas=oof_preds[cov_idx],
        true_deltas=true_deltas[cov_idx],
        strata=[assign_tier2_eval_stratum(contrasts[int(i)]) for i in cov_idx],
        padj=np.stack([contrasts[int(i)].padj for i in cov_idx], axis=0) if cov_idx.size else None,
        split_half_r=[float(contrasts[int(i)].split_half_r) for i in cov_idx],
        accessions=[accessions[int(i)] for i in cov_idx],
        cell_lines=[cell_lines[int(i)] for i in cov_idx],
        perturbations=[contrasts[int(i)].perturbation for i in cov_idx],
        is_unseen_cell_line=[is_contrast_unseen_cell_line(contrasts[int(i)]) for i in cov_idx],
        genes=genes,
    )
    return {
        "method_name": label,
        "ablation_type": method,
        "cv_scheme": scheme,
        "pred_deltas": oof_preds,
        "covered_mask": covered,
        "fold_params": fold_params,
        "per_contrast_rows": eval_rows,
    }


# ---------------------------------------------------------------------------
# Full-Cohort Tier 2 Refit & Isolated Quarantined HCC15 Audit
# ---------------------------------------------------------------------------


def fit_full_tier2_lusc_bulk_decoder(
    bundle: Tier2LUSCBundle,
    checkpoint_path_or_records: str | Path | Mapping[str, Mapping[str, Any]],
    *,
    config: LUSCBulkDecoderConfig | None = None,
    selected_alpha: float | None = None,
    nested_cv_results: Sequence[NestedLUSCBulkCVResult] | None = None,
    fixed_mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    pert_mean_deltas: Mapping[str, Mapping[str, float] | np.ndarray] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> LUSCBulkDecoderArtifact:
    """Fit the final LUSC Bulk `ExpressionDecoder` on all non-quarantined Tier 2 contrasts.

    Ready for Week 5 Tier 3 clinical LUSC transfer and Hugging Face release.
    If `selected_alpha` is omitted, chooses the modal (tie-broken by median) alpha from
    `nested_cv_results`, or runs inner LOSO CV over `bundle` to select alpha cleanly.
    """
    cfg = config or LUSCBulkDecoderConfig()
    records = _load_records_mapping(checkpoint_path_or_records)
    genes, gene_to_idx, aligned = _prepare_aligned_contrasts(
        bundle, records, cfg, require_all_contrasts=False
    )
    if not aligned:
        raise ValueError("No aligned non-quarantined Tier 2 contrasts available for full refit.")

    alpha_source = "explicit"
    if selected_alpha is not None:
        final_alpha = float(selected_alpha)
    elif nested_cv_results:
        pooled_alphas: list[float] = []
        for res in nested_cv_results:
            pooled_alphas.extend(
                float(f.selected_alpha) for f in res.fold_logs if np.isfinite(f.selected_alpha)
            )
        if pooled_alphas:
            counts = Counter(pooled_alphas)
            max_cnt = max(counts.values())
            modes = sorted(a for a, c in counts.items() if c == max_cnt)
            med = float(np.median(pooled_alphas))
            final_alpha = min(modes, key=lambda a: (abs(a - med), a))
            alpha_source = "nested_cv_mode"
        else:
            final_alpha = float(cfg.alpha_grid[0])
            alpha_source = "grid_default"
    else:
        all_idx = np.arange(len(aligned), dtype=np.int64)
        inner_folds = _make_inner_folds([a.record for a in aligned], all_idx, "loso", cfg)
        if len(cfg.alpha_grid) == 1 or not inner_folds:
            final_alpha = float(cfg.alpha_grid[0])
            alpha_source = "grid_default"
        else:
            best_a = float(cfg.alpha_grid[0])
            best_sc = -float("inf")
            for a_cand in cfg.alpha_grid:
                m_sum, _ = _evaluate_alpha_on_inner_folds(
                    aligned,
                    inner_folds,
                    genes,
                    gene_to_idx,
                    float(a_cand),
                    cfg,
                    fold_seed_offset=50_000,
                    fixed_mean_delta_global=fixed_mean_delta_global,
                    pert_mean_deltas=pert_mean_deltas,
                )
                sc = float(m_sum["selection_score"])
                if np.isfinite(sc) and sc > best_sc:
                    best_sc = sc
                    best_a = float(a_cand)
            final_alpha = best_a
            alpha_source = "full_cohort_inner_loso"

    all_idx = np.arange(len(aligned), dtype=np.int64)
    builder_pm = normalize_prior_mode(cfg.prior_mode)
    global_vec, pert_vecs = _compute_fold_prior_vectors(
        aligned,
        all_idx,
        genes,
        builder_pm,
        fixed_mean_delta_global=fixed_mean_delta_global,
        pert_mean_deltas=pert_mean_deltas,
    )
    x_all, b_all, y_all = _build_training_tensors_for_indices(
        aligned,
        all_idx,
        genes,
        gene_to_idx,
        global_vec,
        pert_vecs,
        cfg,
        max_repeats=None,
    )
    if x_all.shape[0] < 2:
        raise ValueError("Full Tier 2 refit has fewer than 2 parsed gene training instances.")

    decoder, history = train_expression_decoder(
        features=x_all,
        base_expression=b_all,
        target_residuals=y_all,
        alpha=final_alpha,
        val_data=None,
        lr=cfg.lr,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        early_stopping_patience=cfg.early_stopping_patience,
        seed=cfg.seed + 99_999,
        device=cfg.device,
    )
    mean_delta_map = {str(g).upper(): float(v) for g, v in zip(genes, global_vec.tolist())}
    param_counts = count_parameters(decoder)

    meta: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_type": "lusc_bulk_expression_decoder",
        "selected_alpha": final_alpha,
        "alpha_selection_source": alpha_source,
        "parameter_counts": param_counts,
        "n_training_contrasts": len(aligned),
        "n_training_gene_instances": int(x_all.shape[0]),
        "n_genes": len(genes),
        "training_contrast_ids": [a.record.contrast_id for a in aligned],
        "training_accessions": sorted({a.record.accession for a in aligned}),
        "training_cell_lines": sorted({a.record.cell_line for a in aligned}),
        "quarantined_data_excluded": True,
        "ready_for_week5_tier3_transfer": True,
    }
    if extra_metadata:
        meta.update(dict(extra_metadata))

    return LUSCBulkDecoderArtifact(
        decoder=decoder,
        mean_delta_global=mean_delta_map,
        genes=genes,
        config=cfg,
        selected_alpha=final_alpha,
        training_history=history,
        metadata=meta,
    )


def evaluate_lusc_decoder_on_hcc15_audit(
    artifact: LUSCBulkDecoderArtifact,
    l1000_bundle: L1000HCC15AuditBundle,
    ctrl_expr: np.ndarray,
    hcc15_checkpoint_path_or_records: str | Path | Mapping[str, Mapping[str, Any]],
    *,
    method_name: str = "cellgemma_lusc_bulk__l1000_audit",
    device: str = "cpu",
) -> tuple[DecoderRunPredictions, list[dict[str, Any]]]:
    """Evaluate a non-quarantined LUSC Bulk decoder in strict isolation on `GSE92742` `HCC15` L1000."""
    if not l1000_bundle.quarantined_audit_arm:
        raise ValueError("Expected strictly quarantined HCC15 L1000 audit bundle.")

    audit_records = _load_records_mapping(hcc15_checkpoint_path_or_records)
    builder_pm = normalize_prior_mode(artifact.config.prior_mode)
    run_pred = reconstruct_single_decoder_hcc15_audit(
        l1000_bundle=l1000_bundle,
        ctrl_expr=ctrl_expr,
        records_by_prompt_id=audit_records,
        decoder_name=method_name,
        decoder=artifact.decoder,
        mean_deltas=artifact.mean_delta_global,
        prior_mode=artifact.config.prior_mode,
        decoder_prior_mode=builder_pm,
        device=device,
    )
    rows = evaluate_method_contrasts(
        method_name=method_name,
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
        gene_mask=run_pred.measured_mask,
        genes=run_pred.genes,
    )
    return run_pred, rows


# ---------------------------------------------------------------------------
# Full §3.2 Evaluation, Paired Stats & Gate 4 Verdict
# ---------------------------------------------------------------------------


def evaluate_nested_cv_result(
    result: NestedLUSCBulkCVResult,
    *,
    hallmark_gene_sets: str | Mapping[str, Sequence[str]] | None = None,
    reactome_gene_sets: str | Mapping[str, Sequence[str]] | None = None,
    prefer_gseapy: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate all covered OOF predictions from `NestedLUSCBulkCVResult` using §3.2 metrics."""
    cov = np.where(result.covered_mask)[0]
    if cov.size == 0:
        return []
    rows = evaluate_method_contrasts(
        method_name=result.method_name,
        contrast_ids=[result.contrast_ids[int(i)] for i in cov],
        pred_deltas=result.pred_deltas[cov],
        true_deltas=result.true_deltas[cov],
        strata=[result.strata[int(i)] for i in cov],
        padj=result.padj[cov],
        split_half_r=result.split_half_r[cov],
        accessions=[result.accessions[int(i)] for i in cov],
        cell_lines=[result.cell_lines[int(i)] for i in cov],
        perturbations=[result.perturbations[int(i)] for i in cov],
        is_unseen_cell_line=[result.is_unseen_cell_line[int(i)] for i in cov],
        genes=result.genes,
        hallmark_gene_sets=hallmark_gene_sets,
        reactome_gene_sets=reactome_gene_sets,
        prefer_gseapy=prefer_gseapy,
    )
    for row, idx in zip(rows, cov):
        row["cv_scheme"] = result.cv_scheme
        row["selected_alpha"] = float(result.selected_alphas_per_contrast[int(idx)])
    return rows


def select_best_naive_pretrained_method(
    per_contrast_rows: Sequence[Mapping[str, Any]],
    *,
    pretrained_decoders: Sequence[str] = PRETRAINED_SWEEP_DECODERS,
    stratum: str = "overall_unseen_primary",
    rank_metric: str = "pearson_delta",
) -> dict[str, Any]:
    """Identify the best naive pretrained decoder (`tahoe`, `l1000`, `k562`, `rpe1`, `norman`, `parse`)."""
    if not per_contrast_rows:
        return {"best_method": None, "candidates": []}

    df = pd.DataFrame(per_contrast_rows)
    valid_prefixes = tuple(f"cellgemma_{d}__" for d in pretrained_decoders)
    cand_methods = sorted(
        m
        for m in df["method"].astype(str).unique().tolist()
        if any(m.startswith(pref) for pref in valid_prefixes) and not m.endswith("__l1000_audit")
    )
    if not cand_methods:
        return {"best_method": None, "candidates": []}

    sub = df[df["method"].isin(cand_methods)].copy()
    sub = sub[
        (~sub["quarantined_audit_arm"].astype(bool))
        & (sub["stratum"].astype(str) != QUARANTINED_STRATUM)
    ]
    if stratum == "overall_unseen_primary":
        prim = sub[
            sub["is_unseen_cell_line"].astype(bool)
            & (~sub["is_exploratory"].astype(bool))
            & (~sub["is_bonus"].astype(bool))
        ]
        if not prim.empty:
            sub = prim
    elif stratum != "overall_unseen_all":
        s_sub = sub[sub["stratum"].astype(str) == stratum]
        if not s_sub.empty:
            sub = s_sub

    candidates: list[dict[str, Any]] = []
    for m_name, mdf in sub.groupby("method", sort=True):
        entry: dict[str, Any] = {"method": str(m_name), "n_contrasts": int(len(mdf))}
        for col in (
            "pearson_delta",
            "top50_deg_r2",
            "deg_mae",
            "calibration_slope",
            "overprediction_rate",
        ):
            if col in mdf.columns:
                vals = mdf[col].to_numpy(dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                entry[col] = float(np.mean(vals)) if vals.size else float("nan")
            else:
                entry[col] = float("nan")
        candidates.append(entry)

    higher_is_better = rank_metric != "deg_mae"

    def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
        val = float(item.get(rank_metric, float("nan")))
        if not np.isfinite(val):
            return (1, 0.0)
        return (0, -val if higher_is_better else val)

    candidates.sort(key=_sort_key)
    best = candidates[0]["method"] if candidates else None

    best_by_r2 = min(
        candidates,
        key=lambda x: (
            0 if np.isfinite(x["top50_deg_r2"]) else 1,
            -x["top50_deg_r2"] if np.isfinite(x["top50_deg_r2"]) else 0.0,
        ),
    )["method"]
    best_by_mae = min(
        candidates,
        key=lambda x: (
            0 if np.isfinite(x["deg_mae"]) else 1,
            x["deg_mae"] if np.isfinite(x["deg_mae"]) else 0.0,
        ),
    )["method"]

    return {
        "best_method": best,
        "rank_metric": rank_metric,
        "best_by_top50_deg_r2": best_by_r2,
        "best_by_deg_mae": best_by_mae,
        "candidates": candidates,
    }


def evaluate_gate4_lusc_bulk_decoder(
    *,
    calibrated_rows: Sequence[Mapping[str, Any]],
    calibrated_methods: Sequence[str],
    pretrained_rows: Sequence[Mapping[str, Any]] = (),
    baseline_rows: Sequence[Mapping[str, Any]] = (),
    ablation_rows: Sequence[Mapping[str, Any]] = (),
    alpha_sweep_rows: Sequence[Mapping[str, Any]] = (),
    n_boot: int = DEFAULT_BOOTSTRAP_N,
    seed: int = 42,
    leakage_audit_passed: bool = True,
) -> dict[str, Any]:
    """Run full §3.2 summaries, paired Wilcoxon + BH-FDR, Cliff's delta, and Gate 4 verdict."""
    all_rows: list[dict[str, Any]] = [
        dict(r)
        for seq in (calibrated_rows, pretrained_rows, baseline_rows, ablation_rows)
        for r in seq
    ]
    if not all_rows:
        raise ValueError("No evaluation rows provided to evaluate_gate4_lusc_bulk_decoder.")

    stratum_summary = summarize_benchmark_by_stratum(all_rows, n_boot=n_boot, seed=seed)
    stratum_df = pd.DataFrame(stratum_summary)

    best_pre = select_best_naive_pretrained_method(
        pretrained_rows if pretrained_rows else all_rows,
        stratum="overall_unseen_primary",
        rank_metric="pearson_delta",
    )
    best_pretrained_method = best_pre["best_method"]

    paired_all: list[dict[str, Any]] = []
    available_methods = sorted({str(r["method"]) for r in all_rows})
    for cal_method in calibrated_methods:
        if cal_method not in available_methods:
            continue
        comparators = [m for m in available_methods if m != cal_method]
        if not comparators:
            continue
        paired_all.extend(
            paired_method_comparisons(
                all_rows,
                reference_method=cal_method,
                comparator_methods=comparators,
                metrics=GATE4_COMPARISON_METRICS,
                n_boot=n_boot,
                seed=seed,
            )
        )

    paired_df = pd.DataFrame(paired_all) if paired_all else pd.DataFrame()

    def _lookup_stratum_metric(method: str, metric: str, target_stratum: str) -> float:
        if stratum_df.empty:
            return float("nan")
        col = f"{metric}_mean"
        if col not in stratum_df.columns:
            return float("nan")
        sub = stratum_df[(stratum_df["method"] == method) & (stratum_df["stratum"] == target_stratum)]
        if sub.empty:
            sub = stratum_df[
                (stratum_df["method"] == method) & (stratum_df["stratum"] == "overall_unseen_all")
            ]
        if sub.empty:
            return float("nan")
        return float(sub[col].iloc[0])

    def _lookup_paired(ref: str, comp: str, metric: str, target_stratum: str) -> dict[str, Any]:
        if paired_df.empty:
            return {}
        sub = paired_df[
            (paired_df["reference_method"] == ref)
            & (paired_df["comparator_method"] == comp)
            & (paired_df["metric"] == metric)
            & (paired_df["stratum"] == target_stratum)
        ]
        if sub.empty:
            sub = paired_df[
                (paired_df["reference_method"] == ref)
                & (paired_df["comparator_method"] == comp)
                & (paired_df["metric"] == metric)
                & (paired_df["stratum"] == "overall_unseen_all")
            ]
        if sub.empty:
            return {}
        r = sub.iloc[0]
        return {
            "mean_diff": float(r["mean_diff"]),
            "cliffs_delta": float(r["cliffs_delta"]),
            "p_value": float(r["p_value"]),
            "p_adj": float(r["p_adj"]),
            "win_fraction": str(r["win_fraction"]),
        }

    # Build explicit Gate 4 checks per calibrated CV method vs best naive pretrained decoder
    scheme_checks: dict[str, dict[str, Any]] = {}
    any_scheme_passes = False
    any_calibration_gain = False

    for cal_method in calibrated_methods:
        if cal_method not in available_methods:
            continue
        eval_st = "overall_unseen_primary"
        cal_slope = _lookup_stratum_metric(cal_method, "calibration_slope", eval_st)
        cal_mae = _lookup_stratum_metric(cal_method, "deg_mae", eval_st)
        cal_r2 = _lookup_stratum_metric(cal_method, "top50_deg_r2", eval_st)
        cal_r = _lookup_stratum_metric(cal_method, "pearson_delta", eval_st)
        cal_over = _lookup_stratum_metric(cal_method, "overprediction_rate", eval_st)

        check: dict[str, Any] = {
            "calibrated_method": cal_method,
            "best_naive_pretrained": best_pretrained_method,
            "calibrated_metrics": {
                "pearson_delta": cal_r,
                "top50_deg_r2": cal_r2,
                "calibration_slope": cal_slope,
                "deg_mae": cal_mae,
                "overprediction_rate": cal_over,
            },
        }

        if best_pretrained_method is not None:
            pre_slope = _lookup_stratum_metric(best_pretrained_method, "calibration_slope", eval_st)
            pre_mae = _lookup_stratum_metric(best_pretrained_method, "deg_mae", eval_st)
            pre_r2 = _lookup_stratum_metric(best_pretrained_method, "top50_deg_r2", eval_st)
            pre_r = _lookup_stratum_metric(best_pretrained_method, "pearson_delta", eval_st)
            pre_over = _lookup_stratum_metric(best_pretrained_method, "overprediction_rate", eval_st)

            slope_improved = bool(
                np.isfinite(cal_slope)
                and np.isfinite(pre_slope)
                and abs(cal_slope - 1.0) < abs(pre_slope - 1.0)
            )
            mae_improved = bool(
                np.isfinite(cal_mae) and np.isfinite(pre_mae) and cal_mae < pre_mae
            )
            r2_improved = bool(
                np.isfinite(cal_r2) and np.isfinite(pre_r2) and cal_r2 > pre_r2
            )
            pearson_non_degraded = bool(
                np.isfinite(cal_r) and np.isfinite(pre_r) and cal_r >= (pre_r - 0.02)
            )
            n_cal_wins = int(slope_improved) + int(mae_improved) + int(r2_improved)
            scheme_pass = bool(leakage_audit_passed and n_cal_wins >= 2 and pearson_non_degraded)
            if scheme_pass:
                any_scheme_passes = True
            if n_cal_wins >= 1:
                any_calibration_gain = True

            check["naive_pretrained_metrics"] = {
                "pearson_delta": pre_r,
                "top50_deg_r2": pre_r2,
                "calibration_slope": pre_slope,
                "deg_mae": pre_mae,
                "overprediction_rate": pre_over,
            }
            check["criteria"] = {
                "calibration_slope_closer_to_1": slope_improved,
                "deg_mae_improved": mae_improved,
                "top50_deg_r2_improved": r2_improved,
                "pearson_delta_non_degraded": pearson_non_degraded,
                "n_calibration_criteria_met": n_cal_wins,
                "scheme_gate4_pass": scheme_pass,
            }
            check["paired_stats_vs_best_pretrained"] = {
                m: _lookup_paired(cal_method, best_pretrained_method, m, eval_st)
                for m in ("pearson_delta", "top50_deg_r2", "deg_mae", "calibration_slope")
            }

        # Also log paired stats against Week 3 baselines (B1-B5) if present
        baseline_names = sorted(
            m for m in available_methods if m.startswith(("B1_", "B2_", "B3_", "B4_", "B5_"))
        )
        if baseline_names:
            check["paired_stats_vs_week3_baselines"] = {
                b_name: {
                    m: _lookup_paired(cal_method, b_name, m, eval_st)
                    for m in ("pearson_delta", "top50_deg_r2", "deg_mae")
                }
                for b_name in baseline_names
            }

        scheme_checks[cal_method] = check

    # Alpha = 1 vs Alpha = 50 trade-off summary (testing Report Fig. A.10 bulk hypothesis)
    alpha_tradeoff: dict[str, Any] = {}
    if alpha_sweep_rows:
        adf = pd.DataFrame(alpha_sweep_rows)
        for sch, sdf in adf.groupby("cv_scheme", sort=True):
            a1 = sdf[np.isclose(sdf["alpha"].astype(float), 1.0)]
            a50 = sdf[np.isclose(sdf["alpha"].astype(float), 50.0)]
            if not a1.empty and not a50.empty:
                r1 = a1.iloc[0]
                r50 = a50.iloc[0]
                alpha_tradeoff[str(sch)] = {
                    "alpha1_pearson_delta": float(r1["pearson_delta_mean"]),
                    "alpha50_pearson_delta": float(r50["pearson_delta_mean"]),
                    "alpha1_top50_deg_r2": float(r1["top50_deg_r2_mean"]),
                    "alpha50_top50_deg_r2": float(r50["top50_deg_r2_mean"]),
                    "alpha1_deg_mae": float(r1["deg_mae_mean"]),
                    "alpha50_deg_mae": float(r50["deg_mae_mean"]),
                    "alpha1_calibration_slope": float(r1["calibration_slope_mean"]),
                    "alpha50_calibration_slope": float(r50["calibration_slope_mean"]),
                    "alpha1_overprediction_rate": float(r1["overprediction_rate_mean"]),
                    "alpha50_overprediction_rate": float(r50["overprediction_rate_mean"]),
                    "smaller_alpha_beats_50_on_deg_r2": bool(
                        np.isfinite(r1["top50_deg_r2_mean"])
                        and np.isfinite(r50["top50_deg_r2_mean"])
                        and float(r1["top50_deg_r2_mean"]) > float(r50["top50_deg_r2_mean"])
                    ),
                    "smaller_alpha_beats_50_on_deg_mae": bool(
                        np.isfinite(r1["deg_mae_mean"])
                        and np.isfinite(r50["deg_mae_mean"])
                        and float(r1["deg_mae_mean"]) < float(r50["deg_mae_mean"])
                    ),
                }

    if not leakage_audit_passed:
        verdict = "FAIL"
        interpretation = "Leakage audit failed; results are invalid until leakage is removed."
    elif best_pretrained_method is None:
        verdict = "INCOMPLETE_NO_PRETRAINED_COMPARATOR"
        interpretation = (
            "Calibrated LUSC Bulk ExpressionDecoder passed leakage-free nested CV, "
            "but no naive pretrained decoder sweep rows were provided for Gate 4 comparison."
        )
    elif any_scheme_passes:
        verdict = "PASS"
        interpretation = (
            f"Assay-calibrated LUSC Bulk ExpressionDecoder improved >=2/3 calibration criteria "
            f"(slope, DEG MAE, top-50 DEG R^2) over best naive pretrained decoder "
            f"({best_pretrained_method}) without degrading Pearson Delta under strict leakage-free CV."
        )
    elif any_calibration_gain:
        verdict = "MIXED"
        interpretation = (
            f"Assay-calibrated LUSC Bulk ExpressionDecoder showed partial calibration improvement "
            f"over {best_pretrained_method}, but did not satisfy >=2/3 criteria with non-degraded "
            "Pearson Delta; report honestly per Gate 4 protocol."
        )
    else:
        verdict = "FAIL"
        interpretation = (
            f"Assay-calibrated LUSC Bulk ExpressionDecoder did not improve calibration over "
            f"{best_pretrained_method} under strict nested LOSO/LOCO CV; report negative result honestly."
        )

    gate4_verdict = {
        "gate": "GATE_4_LUSC_BULK_DECODER_CALIBRATION",
        "verdict": verdict,
        "passed": verdict == "PASS",
        "leakage_audit_passed": bool(leakage_audit_passed),
        "best_naive_pretrained": best_pre,
        "scheme_checks": scheme_checks,
        "alpha_1_vs_50_tradeoff": alpha_tradeoff,
        "honest_interpretation": interpretation,
    }

    return {
        "per_contrast_rows": all_rows,
        "stratum_summary": stratum_summary,
        "paired_comparisons": paired_all,
        "gate4_verdict": gate4_verdict,
    }


# ---------------------------------------------------------------------------
# Atomic Artifact & Nested-CV Serialization / Reloading
# ---------------------------------------------------------------------------


def save_lusc_bulk_decoder_artifact(
    artifact: LUSCBulkDecoderArtifact,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Atomically save a fitted LUSC Bulk `ExpressionDecoder` in CellGemma safetensors format.

    Produces a directory directly loadable by both `load_lusc_bulk_decoder_artifact()` and
    `load_pretrained_decoder(local_dir=output_dir)` (`strict=True`).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg_path = atomic_write_json(
        out / "config.json",
        {
            "input_dim": int(artifact.decoder.input_dim),
            "hidden_dims": [int(h) for h in artifact.decoder.hidden_dims],
        },
    )

    weights_target = out / "model.safetensors"
    fd, tmp_name = tempfile.mkstemp(prefix=".model.safetensors.", suffix=".tmp", dir=out)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tensors = {k: v.detach().clone().cpu() for k, v in artifact.decoder.state_dict().items()}
        assert set(tensors.keys()) == EXPECTED_SAFETENSORS_KEYS
        safetensors.torch.save_file(tensors, str(tmp_path))
        os.replace(tmp_path, weights_target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    mean_path = atomic_write_json(
        out / "mean_delta_global.json",
        {str(k).upper(): float(v) for k, v in artifact.mean_delta_global.items()},
        indent=None,
    )

    meta_payload = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "selected_alpha": float(artifact.selected_alpha),
        "config": artifact.config.to_dict(),
        "genes": [str(g).upper() for g in artifact.genes],
        "training_history": artifact.training_history,
        "metadata": artifact.metadata,
    }
    meta_path = atomic_write_json(out / "artifact_metadata.json", meta_payload)

    return {
        "dir": out,
        "config_json": cfg_path,
        "model_safetensors": weights_target,
        "mean_delta_global_json": mean_path,
        "artifact_metadata_json": meta_path,
    }


def load_lusc_bulk_decoder_artifact(artifact_dir: str | Path) -> LUSCBulkDecoderArtifact:
    """Reload a saved `LUSCBulkDecoderArtifact` with `strict=True` safetensors verification."""
    base = Path(artifact_dir)
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    meta_payload = json.loads((base / "artifact_metadata.json").read_text(encoding="utf-8"))
    mean_raw = json.loads((base / "mean_delta_global.json").read_text(encoding="utf-8"))

    decoder = ExpressionDecoder(
        input_dim=int(cfg["input_dim"]),
        hidden_dims=[int(h) for h in cfg["hidden_dims"]],
    )
    state_dict = safetensors.torch.load_file(str(base / "model.safetensors"))
    decoder.load_state_dict(state_dict, strict=True)
    decoder.eval()

    cfg_dict = dict(meta_payload["config"])
    cfg_dict["alpha_grid"] = tuple(float(a) for a in cfg_dict["alpha_grid"])
    dec_cfg = LUSCBulkDecoderConfig(**cfg_dict)

    return LUSCBulkDecoderArtifact(
        decoder=decoder,
        mean_delta_global={str(k).upper(): float(v) for k, v in mean_raw.items()},
        genes=[str(g).upper() for g in meta_payload["genes"]],
        config=dec_cfg,
        selected_alpha=float(meta_payload["selected_alpha"]),
        training_history=dict(meta_payload.get("training_history", {})),
        metadata=dict(meta_payload.get("metadata", {})),
    )


def save_nested_cv_outputs(
    result: NestedLUSCBulkCVResult,
    output_dir: str | Path,
    *,
    prefix: str | None = None,
) -> dict[str, Path]:
    """Atomically write nested-CV OOF `.npz` predictions and `.json` summary."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = prefix or f"lusc_bulk_{result.cv_scheme}"

    npz_path = atomic_save_npz(
        out / f"{stem}_oof_predictions.npz",
        genes=np.asarray(result.genes, dtype=object),
        contrast_ids=np.asarray(result.contrast_ids, dtype=object),
        strata=np.asarray(result.strata, dtype=object),
        accessions=np.asarray(result.accessions, dtype=object),
        cell_lines=np.asarray(result.cell_lines, dtype=object),
        perturbations=np.asarray(result.perturbations, dtype=object),
        is_unseen_cell_line=np.asarray(result.is_unseen_cell_line, dtype=bool),
        is_bonus=np.asarray(result.is_bonus, dtype=bool),
        is_exploratory=np.asarray(result.is_exploratory, dtype=bool),
        covered_mask=np.asarray(result.covered_mask, dtype=bool),
        pred_deltas=np.asarray(result.pred_deltas, dtype=np.float32),
        true_deltas=np.asarray(result.true_deltas, dtype=np.float32),
        mean_shift_deltas=np.asarray(result.mean_shift_deltas, dtype=np.float32),
        padj=np.asarray(result.padj, dtype=np.float32),
        split_half_r=np.asarray(result.split_half_r, dtype=np.float32),
        selected_alphas_per_contrast=np.asarray(
            result.selected_alphas_per_contrast, dtype=np.float32
        ),
        quarantined_audit_arm=np.asarray([result.quarantined_audit_arm], dtype=bool),
    )
    json_path = atomic_write_json(
        out / f"{stem}_nested_cv_summary.json",
        result.to_summary_dict(),
    )
    return {"oof_npz": npz_path, "summary_json": json_path}


def load_nested_cv_oof_npz(path: str | Path) -> dict[str, Any]:
    """Load saved nested-CV OOF `.npz` predictions back into standard Python/NumPy containers."""
    with np.load(Path(path), allow_pickle=True) as data:
        return {
            "genes": [str(x) for x in data["genes"].tolist()],
            "contrast_ids": [str(x) for x in data["contrast_ids"].tolist()],
            "strata": [str(x) for x in data["strata"].tolist()],
            "accessions": [str(x) for x in data["accessions"].tolist()],
            "cell_lines": [str(x) for x in data["cell_lines"].tolist()],
            "perturbations": [str(x) for x in data["perturbations"].tolist()],
            "is_unseen_cell_line": data["is_unseen_cell_line"].astype(bool).tolist(),
            "is_bonus": data["is_bonus"].astype(bool).tolist(),
            "is_exploratory": data["is_exploratory"].astype(bool).tolist(),
            "covered_mask": data["covered_mask"].astype(bool),
            "pred_deltas": data["pred_deltas"].astype(np.float32),
            "true_deltas": data["true_deltas"].astype(np.float32),
            "mean_shift_deltas": data["mean_shift_deltas"].astype(np.float32),
            "padj": data["padj"].astype(np.float32),
            "split_half_r": data["split_half_r"].astype(np.float32),
            "selected_alphas_per_contrast": data["selected_alphas_per_contrast"].astype(np.float32),
            "quarantined_audit_arm": bool(data["quarantined_audit_arm"][0]),
        }


def reconstruct_with_lusc_artifact(
    raw_text_or_parsed: Any,
    ctrl_expr: np.ndarray,
    artifact: LUSCBulkDecoderArtifact,
    *,
    is_truncated: bool = False,
    apply_truncation_clamp: bool = False,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop-in `reconstruct_lusc()` wrapper for Week 5 Tier 3 transfer & inference."""
    builder_pm = normalize_prior_mode(artifact.config.prior_mode)
    ctrl = np.maximum(np.asarray(ctrl_expr, dtype=np.float32).ravel(), 0.0)
    if ctrl.shape[0] != len(artifact.genes):
        raise ValueError(
            f"ctrl_expr length {ctrl.shape[0]} != artifact genes length {len(artifact.genes)}."
        )
    if builder_pm == "unconditioned":
        baseline = ctrl.copy()
    else:
        mean_vec = np.array(
            [float(artifact.mean_delta_global.get(g, 0.0)) for g in artifact.genes],
            dtype=np.float32,
        )
        baseline = np.maximum(0.0, ctrl + mean_vec).astype(np.float32)

    return reconstruct_expression(
        raw_text_or_parsed=raw_text_or_parsed,
        genes=artifact.genes,
        ctrl_expr=ctrl,
        baseline_expr=baseline,
        decoder=artifact.decoder,
        prior_mode=builder_pm,
        is_truncated=is_truncated,
        apply_truncation_clamp=apply_truncation_clamp,
        device=device,
    )
