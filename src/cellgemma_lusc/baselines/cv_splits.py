"""Strictly leakage-free cross-validation splitters for Tier 1 and Tier 2 LUSC benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord
from cellgemma_lusc.prompts.tier2_prompts import QUARANTINED_STRATUM, assign_tier2_eval_stratum


@dataclass(frozen=True)
class CVFold:
    """Single cross-validation split with explicit leakage-audit metadata."""

    fold_id: str
    scheme: str
    train_idx: np.ndarray  # int64
    test_idx: np.ndarray  # int64
    held_out_groups: tuple[str, ...]


def verify_fold_zero_leakage(
    fold: CVFold,
    *,
    accessions: Sequence[str] | None = None,
    cell_lines: Sequence[str] | None = None,
    drugs: Sequence[str] | None = None,
    check_study: bool = False,
    check_cell_line: bool = False,
    check_drug: bool = False,
) -> None:
    """Raise `AssertionError` if any index or protected group overlaps between train and test."""
    train_set = set(int(i) for i in fold.train_idx.tolist())
    test_set = set(int(i) for i in fold.test_idx.tolist())
    if not train_set.isdisjoint(test_set):
        raise AssertionError(
            f"Fold {fold.fold_id!r} ({fold.scheme}) has overlapping sample indices: "
            f"{sorted(train_set & test_set)}"
        )
    if not test_set:
        raise AssertionError(f"Fold {fold.fold_id!r} ({fold.scheme}) has empty test set.")

    if check_study and accessions is not None:
        tr_studies = {str(accessions[i]) for i in train_set}
        te_studies = {str(accessions[i]) for i in test_set}
        overlap = tr_studies & te_studies
        if overlap:
            raise AssertionError(
                f"STUDY LEAKAGE in fold {fold.fold_id!r} ({fold.scheme}): {sorted(overlap)}"
            )

    if check_cell_line and cell_lines is not None:
        tr_lines = {str(cell_lines[i]) for i in train_set}
        te_lines = {str(cell_lines[i]) for i in test_set}
        overlap = tr_lines & te_lines
        if overlap:
            raise AssertionError(
                f"CELL-LINE LEAKAGE in fold {fold.fold_id!r} ({fold.scheme}): {sorted(overlap)}"
            )

    if check_drug and drugs is not None:
        tr_drugs = {str(drugs[i]).strip().lower() for i in train_set}
        te_drugs = {str(drugs[i]).strip().lower() for i in test_set}
        overlap = tr_drugs & te_drugs
        if overlap:
            raise AssertionError(
                f"DRUG LEAKAGE in fold {fold.fold_id!r} ({fold.scheme}): {sorted(overlap)}"
            )


def make_tier1_drug_disjoint_folds(
    drug_names: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[CVFold]:
    """Create deterministic `n_splits`-fold drug-disjoint CV splits for Tier 1 (`SW 900`)."""
    norm_drugs = [str(d).strip().lower() for d in drug_names]
    unique_drugs = sorted(set(norm_drugs))
    if len(unique_drugs) < 2:
        raise ValueError("Need at least 2 distinct drugs for drug-disjoint CV.")
    k_eff = min(int(n_splits), len(unique_drugs))

    rng = np.random.default_rng(int(seed))
    shuffled = list(unique_drugs)
    rng.shuffle(shuffled)
    drug_buckets = [set(shuffled[i::k_eff]) for i in range(k_eff)]

    folds: list[CVFold] = []
    for f_idx, test_drugs in enumerate(drug_buckets):
        test_idx = np.array(
            [i for i, d in enumerate(norm_drugs) if d in test_drugs], dtype=np.int64
        )
        train_idx = np.array(
            [i for i, d in enumerate(norm_drugs) if d not in test_drugs], dtype=np.int64
        )
        fold = CVFold(
            fold_id=f"tier1_fold_{f_idx}",
            scheme="drug_disjoint_kfold",
            train_idx=train_idx,
            test_idx=test_idx,
            held_out_groups=tuple(sorted(test_drugs)),
        )
        verify_fold_zero_leakage(fold, drugs=drug_names, check_drug=True)
        folds.append(fold)
    return folds


def make_tier2_loso_folds(
    contrasts: Sequence[Tier2ContrastRecord],
    *,
    also_exclude_same_cell_line: bool = False,
) -> list[CVFold]:
    """Create strictly leakage-free Leave-One-Study-Out (LOSO) CV folds over Tier 2 contrasts.

    Rejects any `quarantined_audit_arm` (`GSE92742`) contrast so L1000 audit records can never
    enter unseen LUSC cross-validation.
    """
    for rec in contrasts:
        if assign_tier2_eval_stratum(rec) == QUARANTINED_STRATUM:
            raise ValueError(
                f"Quarantined contrast {rec.contrast_id!r} cannot enter Tier 2 LOSO CV."
            )

    accessions = [str(c.accession) for c in contrasts]
    cell_lines = [str(c.cell_line) for c in contrasts]
    unique_studies = sorted(set(accessions))
    if len(unique_studies) < 2:
        raise ValueError("Need at least 2 distinct GEO studies for LOSO CV.")

    folds: list[CVFold] = []
    for study in unique_studies:
        test_idx = np.array([i for i, a in enumerate(accessions) if a == study], dtype=np.int64)
        test_lines = {cell_lines[int(i)] for i in test_idx}
        if also_exclude_same_cell_line:
            train_idx = np.array(
                [
                    i
                    for i, (a, cl) in enumerate(zip(accessions, cell_lines))
                    if a != study and cl not in test_lines
                ],
                dtype=np.int64,
            )
        else:
            train_idx = np.array(
                [i for i, a in enumerate(accessions) if a != study], dtype=np.int64
            )
        if train_idx.size == 0:
            continue
        fold = CVFold(
            fold_id=f"loso_{study}",
            scheme="loso_strict_line" if also_exclude_same_cell_line else "loso",
            train_idx=train_idx,
            test_idx=test_idx,
            held_out_groups=(study,),
        )
        verify_fold_zero_leakage(
            fold,
            accessions=accessions,
            cell_lines=cell_lines,
            check_study=True,
            check_cell_line=also_exclude_same_cell_line,
        )
        folds.append(fold)
    return folds


def make_tier2_loco_folds(
    contrasts: Sequence[Tier2ContrastRecord],
    *,
    also_exclude_same_study: bool = True,
) -> list[CVFold]:
    """Create strictly leakage-free Leave-One-Cell-Line-Out (LOCO) CV folds over Tier 2 contrasts.

    By default (`also_exclude_same_study=True`), whenever a held-out cell line shares a multi-line
    study (e.g. `GSE283955`, `GSE292426`, `GSE162676`), contrasts from that same study are also
    excluded from training so there is zero test-line AND zero test-study leakage.
    """
    for rec in contrasts:
        if assign_tier2_eval_stratum(rec) == QUARANTINED_STRATUM:
            raise ValueError(
                f"Quarantined contrast {rec.contrast_id!r} cannot enter Tier 2 LOCO CV."
            )

    accessions = [str(c.accession) for c in contrasts]
    cell_lines = [str(c.cell_line) for c in contrasts]
    unique_lines = sorted(set(cell_lines))
    if len(unique_lines) < 2:
        raise ValueError("Need at least 2 distinct LUSC cell lines for LOCO CV.")

    folds: list[CVFold] = []
    for line in unique_lines:
        test_idx = np.array([i for i, cl in enumerate(cell_lines) if cl == line], dtype=np.int64)
        test_studies = {accessions[int(i)] for i in test_idx}
        if also_exclude_same_study:
            train_idx = np.array(
                [
                    i
                    for i, (a, cl) in enumerate(zip(accessions, cell_lines))
                    if cl != line and a not in test_studies
                ],
                dtype=np.int64,
            )
        else:
            train_idx = np.array(
                [i for i, cl in enumerate(cell_lines) if cl != line], dtype=np.int64
            )
        if train_idx.size == 0:
            continue
        fold = CVFold(
            fold_id=f"loco_{line}",
            scheme="loco_strict_study" if also_exclude_same_study else "loco",
            train_idx=train_idx,
            test_idx=test_idx,
            held_out_groups=(line,),
        )
        verify_fold_zero_leakage(
            fold,
            accessions=accessions,
            cell_lines=cell_lines,
            check_study=also_exclude_same_study,
            check_cell_line=True,
        )
        folds.append(fold)
    return folds
