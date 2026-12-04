"""Baselines B1 (Zero-Delta / Unperturbed Control) and B2 (Population Mean-Shift)."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from cellgemma_lusc.baselines.cv_splits import (
    CVFold,
    make_tier2_loco_folds,
    make_tier2_loso_folds,
    verify_fold_zero_leakage,
)
from cellgemma_lusc.data.geo_lusc import Tier2LUSCBundle


def predict_zero_delta(n_samples: int, n_genes: int) -> np.ndarray:
    """Baseline B1: Unperturbed control (`delta_hat = 0`), anchoring Normalized Recovery = 0."""
    return np.zeros((int(n_samples), int(n_genes)), dtype=np.float32)


def predict_pretrained_mean_shift(
    ctrl_expr: np.ndarray,
    genes: Sequence[str],
    mean_delta_global: Mapping[str, float] | np.ndarray,
    *,
    clip_nonnegative: bool = True,
) -> np.ndarray:
    """Baseline B2 (Pretrained): Apply `mean_delta_global.json` prior (CellGemma Eq. M.4)."""
    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    if ctrl.ndim == 1:
        ctrl = ctrl[None, :]
    n_samples, n_genes = ctrl.shape
    if n_genes != len(genes):
        raise ValueError(f"ctrl_expr gene dim {n_genes} != len(genes) {len(genes)}.")

    if isinstance(mean_delta_global, np.ndarray):
        mean_vec = np.asarray(mean_delta_global, dtype=np.float32).ravel()
        if mean_vec.shape[0] != n_genes:
            raise ValueError("mean_delta_global vector length mismatch.")
    else:
        upper_map = {str(k).upper(): float(v) for k, v in mean_delta_global.items()}
        mean_vec = np.array([upper_map.get(str(g).upper(), 0.0) for g in genes], dtype=np.float32)

    if clip_nonnegative:
        baseline = np.maximum(0.0, ctrl + mean_vec[None, :])
        return (baseline - ctrl).astype(np.float32)
    return np.broadcast_to(mean_vec[None, :], (n_samples, n_genes)).astype(np.float32).copy()


def predict_cv_mean_shift(
    true_deltas: np.ndarray,
    folds: Sequence[CVFold],
    *,
    accessions: Sequence[str] | None = None,
    cell_lines: Sequence[str] | None = None,
    drugs: Sequence[str] | None = None,
    check_study: bool = False,
    check_cell_line: bool = False,
    check_drug: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Baseline B2 (Cohort CV): Leakage-free fold-internal mean-shift over `folds`.

    Returns `(oof_pred_deltas, covered_mask)` where `covered_mask[i]` is True iff sample `i`
    appeared in a test fold.
    """
    y = np.asarray(true_deltas, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError(f"true_deltas must be 2D (N, G), got {y.shape}.")
    n_samples, n_genes = y.shape
    oof = np.zeros((n_samples, n_genes), dtype=np.float32)
    covered = np.zeros(n_samples, dtype=bool)

    for fold in folds:
        verify_fold_zero_leakage(
            fold,
            accessions=accessions,
            cell_lines=cell_lines,
            drugs=drugs,
            check_study=check_study,
            check_cell_line=check_cell_line,
            check_drug=check_drug,
        )
        fold_mean = np.mean(y[fold.train_idx], axis=0).astype(np.float32)
        oof[fold.test_idx] = fold_mean[None, :]
        covered[fold.test_idx] = True

    return oof, covered


def run_tier2_mean_shift_cv(
    bundle: Tier2LUSCBundle,
    *,
    cv_scheme: str = "loso",
    also_exclude_same_study: bool = True,
    also_exclude_same_cell_line: bool = False,
) -> dict[str, object]:
    """Run strictly leakage-free LOSO or LOCO LUSC cohort mean-shift baseline on Tier 2."""
    scheme = cv_scheme.strip().lower()
    accessions = [c.accession for c in bundle.contrasts]
    cell_lines = [c.cell_line for c in bundle.contrasts]
    true_deltas = bundle.delta_lfc_matrix()

    if scheme == "loso":
        folds = make_tier2_loso_folds(
            bundle.contrasts,
            also_exclude_same_cell_line=also_exclude_same_cell_line,
        )
        oof, covered = predict_cv_mean_shift(
            true_deltas,
            folds,
            accessions=accessions,
            cell_lines=cell_lines,
            check_study=True,
            check_cell_line=also_exclude_same_cell_line,
        )
    elif scheme == "loco":
        folds = make_tier2_loco_folds(
            bundle.contrasts,
            also_exclude_same_study=also_exclude_same_study,
        )
        oof, covered = predict_cv_mean_shift(
            true_deltas,
            folds,
            accessions=accessions,
            cell_lines=cell_lines,
            check_study=also_exclude_same_study,
            check_cell_line=True,
        )
    else:
        raise ValueError(f"Unsupported cv_scheme {cv_scheme!r} (expected 'loso' or 'loco').")

    return {
        "cv_scheme": scheme,
        "pred_deltas": oof,
        "covered_mask": covered,
        "folds": folds,
        "contrast_ids": bundle.contrast_ids,
    }
