"""Fast PyArrow cross-plate extraction and CellGemma preprocessing for Tahoe-100M SW 900 (CVCL_1731)."""

from __future__ import annotations

import csv
import gc
import json
import os
import re
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from huggingface_hub import hf_hub_download
from scipy.stats import pearsonr

SW900_CELL_LINE_ID = "CVCL_1731"
CONTROL_DRUG_NAME = "DMSO_TF"
DEFAULT_PSEUDOBULK_K = 20
TAHOE_LIBRARY_SCALE = 1543.0
TAHOE_HF_DATASET = "tahoebio/Tahoe-100M"
TAHOE_NUM_SHARDS = 3388

TIER1_DEFAULT_TOP_N_DRUGS = 100
TIER1_DEFAULT_MIN_CELLS = 200
TIER1_DEFAULT_MIN_CTRL_CELLS = 500
TIER1_DEFAULT_MIN_SPLIT_HALF_R = 0.60

# Live-verified exact shard index ranges [start, end) for all 5 high-dose (5.0 uM) plates
# in tahoebio/Tahoe-100M (3,388 shards total, 0-indexed), probed directly from Parquet
# row-group statistics + metadata/sample_metadata.parquet (Dec 3, 2026).
# Each range includes the plate's boundary-spanning shards (total = 1,188 shards, 367 unique drugs);
# full-plate extraction filters rows strictly by `sample_to_plate[sample_id] == plate`.
HIGH_DOSE_PLATES: tuple[str, ...] = ("plate3", "plate6", "plate9", "plate12", "plate14")
HIGH_DOSE_PLATE_SHARD_RANGES: dict[str, tuple[int, int]] = {
    "plate3": (3240, 3388),   # 148 shards (3240 shared w/ plate2; 3241..3387 pure plate3), 92 drugs + 2 DMSO_TF
    "plate6": (446, 705),     # 259 shards (446 shared w/ plate5; 704 shared w/ plate7), 94 drugs + 2 DMSO_TF
    "plate9": (1191, 1389),   # 198 shards (1191 shared w/ plate8; 1388 shared w/ plate10), 93 drugs + 2 DMSO_TF
    "plate12": (1912, 2274),  # 362 shards (1912 shared w/ plate11; 2273 shared w/ plate13), 94 drugs + 2 DMSO_TF
    "plate14": (2560, 2781),  # 221 shards (2560 shared w/ plate13; 2780 shared w/ plate1), 94 drugs + 2 DMSO_TF
}


@dataclass
class PlateSW900Aggregate:
    """Resumable per-plate full-plate SW 900 aggregate saved to Google Drive."""

    plate: str
    genes: list[str]
    ctrl_expr: np.ndarray  # shape: (n_genes,)
    n_ctrl_cells: int
    n_ctrl_pseudobulks: int
    drug_names: list[str]
    smiles: list[str]
    concentrations_um: list[float]
    pert_expr: np.ndarray  # shape: (n_drugs, n_genes)
    effect_l2: np.ndarray  # shape: (n_drugs,)
    n_pert_cells: np.ndarray  # shape: (n_drugs,)
    n_pert_pseudobulks: np.ndarray  # shape: (n_drugs,)
    split_half_r: np.ndarray  # shape: (n_drugs,)
    n_shards_scanned: int


@dataclass
class TahoeSW900SmokeBundle:
    """Compact cached SW 900 micro-pseudobulk bundle for Tier 1 smoke tests & full runs."""

    genes: list[str]
    drug_names: list[str]
    plates: list[str]
    smiles: list[str]
    concentrations_um: list[float]
    ctrl_expr: np.ndarray  # shape: (n_conditions, n_genes)
    pert_expr: np.ndarray  # shape: (n_conditions, n_genes)
    effect_l2: np.ndarray  # shape: (n_conditions,)
    n_pert_cells: np.ndarray  # shape: (n_conditions,)
    n_ctrl_cells: np.ndarray  # shape: (n_conditions,)
    split_half_r: np.ndarray | None = None  # shape: (n_conditions,), raw disjoint split-half Pearson Δ


def strip_cls_marker(
    genes: Sequence[int] | np.ndarray,
    expressions: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strip Tahoe-100M row-0 negative CLS marker token (`expressions[0] < 0`).

    Tahoe-100M sparse expression rows encode a synthetic CLS placeholder at index 0
    with a negative value (typically -2.0). It must be removed before library-size
    normalization or sparse matrix construction.
    """
    gene_arr = np.asarray(genes, dtype=np.int64)
    expr_arr = np.asarray(expressions, dtype=np.float32)
    if gene_arr.shape != expr_arr.shape:
        raise ValueError(
            f"genes shape {gene_arr.shape} does not match expressions shape {expr_arr.shape}."
        )
    if expr_arr.size > 0 and float(expr_arr[0]) < 0.0:
        gene_arr = gene_arr[1:]
        expr_arr = expr_arr[1:]
    if expr_arr.size > 0 and np.any(expr_arr < 0.0):
        valid = expr_arr >= 0.0
        gene_arr = gene_arr[valid]
        expr_arr = expr_arr[valid]
    return gene_arr, expr_arr


def normalize_tahoe_expression(
    counts: np.ndarray,
    target_sum: float = TAHOE_LIBRARY_SCALE,
) -> np.ndarray:
    """Apply Tahoe library-size normalization (`S = 1,543`) followed by `log1p`."""
    arr = np.asarray(counts, dtype=np.float32)
    if arr.ndim == 1:
        total = float(arr.sum())
        if total <= 0.0:
            return np.zeros_like(arr, dtype=np.float32)
        return np.log1p(arr * (np.float32(target_sum) / np.float32(total))).astype(np.float32)
    if arr.ndim == 2:
        totals = arr.sum(axis=1, keepdims=True)
        safe_totals = np.where(totals > 0.0, totals, 1.0)
        scaled = np.where(totals > 0.0, arr * (np.float32(target_sum) / safe_totals), 0.0)
        return np.log1p(scaled).astype(np.float32)
    raise ValueError(f"Expected 1D or 2D count array, got shape {arr.shape}.")


def build_micro_pseudobulks(
    counts_matrix: np.ndarray,
    k: int = DEFAULT_PSEUDOBULK_K,
    target_sum: float = TAHOE_LIBRARY_SCALE,
    max_pseudobulks: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Aggregate raw single-cell UMI counts into disjoint `k`-cell micro-pseudobulks.

    Returns an array of shape `(n_pseudobulks, n_genes)` normalized to `target_sum`
    and `log1p`-transformed. If fewer than `k` cells exist (but >= 1), returns one
    pseudobulk summed over all available cells.
    """
    mat = np.asarray(counts_matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] == 0:
        raise ValueError(f"counts_matrix must be non-empty 2D, got shape {mat.shape}.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    rng = np.random.default_rng(seed)
    n_cells = mat.shape[0]
    perm = rng.permutation(n_cells)

    if n_cells < k:
        summed = mat.sum(axis=0, keepdims=True)
        return normalize_tahoe_expression(summed, target_sum=target_sum)

    n_groups = n_cells // k
    if max_pseudobulks is not None:
        n_groups = min(n_groups, int(max_pseudobulks))
    trimmed = perm[: n_groups * k].reshape(n_groups, k)
    summed = mat[trimmed].sum(axis=1)
    return normalize_tahoe_expression(summed, target_sum=target_sum)


def build_micro_pseudobulks_from_sparse(
    cells: Sequence[tuple[np.ndarray, np.ndarray]],
    n_genes: int,
    k: int = DEFAULT_PSEUDOBULK_K,
    target_sum: float = TAHOE_LIBRARY_SCALE,
    max_pseudobulks: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Aggregate sparse `(col_indices, expr_values)` cells into disjoint `k`-cell micro-pseudobulks.

    Produces the exact same `S = 1,543` + `log1p` micro-pseudobulk matrix as
    `build_micro_pseudobulks` for the same cell ordering and `seed`, while using ~10x less
    RAM during full-plate Tahoe-100M extraction (~1.3 GB instead of ~14 GB for plate12).
    """
    n_cells = len(cells)
    if n_cells == 0:
        raise ValueError("cells must be non-empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_cells)

    if n_cells < k:
        summed = np.zeros((1, int(n_genes)), dtype=np.float32)
        for cols, vals in cells:
            if cols.size > 0:
                np.add.at(summed[0], cols, vals)
        return normalize_tahoe_expression(summed, target_sum=target_sum)

    n_groups = n_cells // k
    if max_pseudobulks is not None:
        n_groups = min(n_groups, int(max_pseudobulks))

    summed = np.zeros((n_groups, int(n_genes)), dtype=np.float32)
    trimmed = perm[: n_groups * k].reshape(n_groups, k)
    for g_idx in range(n_groups):
        row = summed[g_idx]
        for cell_idx in trimmed[g_idx]:
            cols, vals = cells[int(cell_idx)]
            if cols.size > 0:
                np.add.at(row, cols, vals)
    return normalize_tahoe_expression(summed, target_sum=target_sum)


def compute_split_half_ceiling(
    pert_pseudobulks: np.ndarray,
    ctrl_pseudobulks: np.ndarray,
    seed: int = 42,
    spearman_brown: bool = False,
) -> float:
    """Compute disjoint split-half Pearson Δ reliability ceiling between two halves of cells.

    Splits both perturbed and control micro-pseudobulks into two disjoint halves (A, B)
    and computes `pearsonr(mean(pert_A) - mean(ctrl_A), mean(pert_B) - mean(ctrl_B))`.
    Optionally applies Spearman-Brown correction `2r / (1 + r)` when `spearman_brown=True`.
    """
    p = np.asarray(pert_pseudobulks, dtype=np.float64)
    c = np.asarray(ctrl_pseudobulks, dtype=np.float64)
    if p.ndim != 2 or c.ndim != 2 or p.shape[0] < 2 or c.shape[0] < 2:
        return 0.0

    rng = np.random.default_rng(seed)
    p_perm = rng.permutation(p.shape[0])
    c_perm = rng.permutation(c.shape[0])
    p_mid = p.shape[0] // 2
    c_mid = c.shape[0] // 2

    delta_a = p[p_perm[:p_mid]].mean(axis=0) - c[c_perm[:c_mid]].mean(axis=0)
    delta_b = p[p_perm[p_mid : 2 * p_mid]].mean(axis=0) - c[c_perm[c_mid : 2 * c_mid]].mean(axis=0)

    if np.std(delta_a) == 0.0 or np.std(delta_b) == 0.0:
        return 0.0
    r_val, _ = pearsonr(delta_a, delta_b)
    r = float(0.0 if np.isnan(r_val) else r_val)
    if spearman_brown and r > 0.0:
        return float((2.0 * r) / (1.0 + r))
    return r


def select_top_active_drugs(
    drug_profiles: Mapping[tuple[str, str], np.ndarray],
    control_profiles_by_plate: Mapping[str, np.ndarray],
    top_n: int = 20,
    cell_counts: Mapping[tuple[str, str], int] | None = None,
    min_cells: int = DEFAULT_PSEUDOBULK_K,
    ctrl_counts_by_plate: Mapping[str, int] | None = None,
    min_ctrl_cells: int = 0,
    split_half_scores: Mapping[tuple[str, str], float] | None = None,
    min_split_half_r: float = 0.0,
    valid_smiles_drugs: set[str] | None = None,
) -> list[tuple[str, str, float]]:
    """Select the top-`N` transcriptionally active `(plate, drug)` conditions.

    When `split_half_scores` is provided, filters out noisy/inert drugs below
    `min_split_half_r` (and low-cell-count conditions below `min_cells` / `min_ctrl_cells`)
    and ranks active perturbations by signal-weighted magnitude `split_half_r * effect_l2`
    (falling back gracefully to remaining candidates if fewer than `top_n` pass the strict
    `min_split_half_r` threshold). Keeps at most one entry per normalized unique drug name.
    """
    candidates_strict: dict[str, tuple[str, str, float, float]] = {}
    candidates_fallback: dict[str, tuple[str, str, float, float]] = {}

    for (plate, raw_drug), pert_vec in drug_profiles.items():
        drug = str(raw_drug).strip()
        if not drug or drug == CONTROL_DRUG_NAME:
            continue
        if plate not in control_profiles_by_plate:
            continue
        if valid_smiles_drugs is not None and drug not in valid_smiles_drugs:
            continue
        if cell_counts is not None and cell_counts.get((plate, raw_drug), 0) < min_cells:
            continue
        if (
            ctrl_counts_by_plate is not None
            and ctrl_counts_by_plate.get(plate, 0) < min_ctrl_cells
        ):
            continue

        ctrl_vec = np.asarray(control_profiles_by_plate[plate], dtype=np.float32)
        delta = np.asarray(pert_vec, dtype=np.float32) - ctrl_vec
        effect_l2 = float(np.linalg.norm(delta))

        if split_half_scores is not None:
            sh_r = float(split_half_scores.get((plate, raw_drug), 0.0))
            rank_score = max(0.0, sh_r) * effect_l2
            entry = (plate, drug, effect_l2, rank_score)
            if sh_r >= float(min_split_half_r):
                prev = candidates_strict.get(drug)
                if prev is None or rank_score > prev[3]:
                    candidates_strict[drug] = entry
            else:
                prev_fb = candidates_fallback.get(drug)
                if prev_fb is None or rank_score > prev_fb[3]:
                    candidates_fallback[drug] = entry
        else:
            entry = (plate, drug, effect_l2, effect_l2)
            prev = candidates_strict.get(drug)
            if prev is None or effect_l2 > prev[3]:
                candidates_strict[drug] = entry

    ranked_strict = sorted(candidates_strict.values(), key=lambda item: (-item[3], item[1]))
    chosen = list(ranked_strict[:top_n])

    if len(chosen) < top_n and candidates_fallback:
        chosen_drugs = {d for _, d, _, _ in chosen}
        ranked_fb = sorted(
            (v for d, v in candidates_fallback.items() if d not in chosen_drugs),
            key=lambda item: (-item[3], item[1]),
        )
        chosen.extend(ranked_fb[: top_n - len(chosen)])

    return [(plate, drug, effect_l2) for plate, drug, effect_l2, _ in chosen]


def _parse_concentration_um(drugname_drugconc: str) -> float:
    """Parse Tahoe `drugname_drugconc` string (e.g. `[('Trametinib', 5.0, 'uM')]`) to uM."""
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*['\"]?\s*,\s*['\"]?(uM|nM|mM)", drugname_drugconc)
    if not match:
        return 0.5
    val = float(match.group(1))
    unit = match.group(2)
    if unit == "nM":
        return val / 1000.0
    if unit == "mM":
        return val * 1000.0
    return val


def _atomic_savez_compressed(out_path: Path, **arrays: Any) -> Path:
    """Write a compressed `.npz` file atomically via a same-directory temp file + `os.replace`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return out_path


def save_smoke_bundle(bundle: TahoeSW900SmokeBundle, path: str | Path) -> Path:
    """Save a compact `.npz` bundle of SW 900 micro-pseudobulks to Google Drive or local disk."""
    out_path = Path(path)
    metadata = {
        "genes": bundle.genes,
        "drug_names": bundle.drug_names,
        "plates": bundle.plates,
        "smiles": bundle.smiles,
        "concentrations_um": bundle.concentrations_um,
    }
    split_half_arr = (
        np.asarray(bundle.split_half_r, dtype=np.float32)
        if bundle.split_half_r is not None
        else np.full(len(bundle.drug_names), np.nan, dtype=np.float32)
    )
    return _atomic_savez_compressed(
        out_path,
        metadata_json=np.array(json.dumps(metadata)),
        ctrl_expr=bundle.ctrl_expr.astype(np.float32),
        pert_expr=bundle.pert_expr.astype(np.float32),
        effect_l2=bundle.effect_l2.astype(np.float32),
        n_pert_cells=bundle.n_pert_cells.astype(np.int32),
        n_ctrl_cells=bundle.n_ctrl_cells.astype(np.int32),
        split_half_r=split_half_arr,
    )


def save_plate_aggregate(agg: PlateSW900Aggregate, path: str | Path) -> Path:
    """Atomically save a per-plate full-plate SW 900 aggregate checkpoint `.npz` to Drive."""
    out_path = Path(path)
    metadata = {
        "plate": agg.plate,
        "genes": agg.genes,
        "n_ctrl_cells": int(agg.n_ctrl_cells),
        "n_ctrl_pseudobulks": int(agg.n_ctrl_pseudobulks),
        "drug_names": agg.drug_names,
        "smiles": agg.smiles,
        "concentrations_um": [float(x) for x in agg.concentrations_um],
        "n_shards_scanned": int(agg.n_shards_scanned),
    }
    return _atomic_savez_compressed(
        out_path,
        metadata_json=np.array(json.dumps(metadata)),
        ctrl_expr=np.asarray(agg.ctrl_expr, dtype=np.float32),
        pert_expr=np.asarray(agg.pert_expr, dtype=np.float32),
        effect_l2=np.asarray(agg.effect_l2, dtype=np.float32),
        n_pert_cells=np.asarray(agg.n_pert_cells, dtype=np.int32),
        n_pert_pseudobulks=np.asarray(agg.n_pert_pseudobulks, dtype=np.int32),
        split_half_r=np.asarray(agg.split_half_r, dtype=np.float32),
    )


def load_plate_aggregate(path: str | Path) -> PlateSW900Aggregate:
    """Load a previously checkpointed per-plate full-plate SW 900 aggregate `.npz`."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        return PlateSW900Aggregate(
            plate=str(metadata["plate"]),
            genes=list(metadata["genes"]),
            ctrl_expr=np.asarray(data["ctrl_expr"], dtype=np.float32),
            n_ctrl_cells=int(metadata["n_ctrl_cells"]),
            n_ctrl_pseudobulks=int(metadata["n_ctrl_pseudobulks"]),
            drug_names=list(metadata["drug_names"]),
            smiles=list(metadata["smiles"]),
            concentrations_um=[float(x) for x in metadata["concentrations_um"]],
            pert_expr=np.asarray(data["pert_expr"], dtype=np.float32),
            effect_l2=np.asarray(data["effect_l2"], dtype=np.float32),
            n_pert_cells=np.asarray(data["n_pert_cells"], dtype=np.int32),
            n_pert_pseudobulks=np.asarray(data["n_pert_pseudobulks"], dtype=np.int32),
            split_half_r=np.asarray(data["split_half_r"], dtype=np.float32),
            n_shards_scanned=int(metadata["n_shards_scanned"]),
        )


def load_smoke_bundle(path: str | Path) -> TahoeSW900SmokeBundle:
    """Load a previously cached SW 900 `.npz` bundle (backward-compatible with v1 bundles)."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        n_drugs = len(metadata["drug_names"])
        split_half_r = (
            np.asarray(data["split_half_r"], dtype=np.float32)
            if "split_half_r" in data.files
            else np.full(n_drugs, np.nan, dtype=np.float32)
        )
        return TahoeSW900SmokeBundle(
            genes=list(metadata["genes"]),
            drug_names=list(metadata["drug_names"]),
            plates=list(metadata["plates"]),
            smiles=list(metadata["smiles"]),
            concentrations_um=[float(x) for x in metadata["concentrations_um"]],
            ctrl_expr=np.asarray(data["ctrl_expr"], dtype=np.float32),
            pert_expr=np.asarray(data["pert_expr"], dtype=np.float32),
            effect_l2=np.asarray(data["effect_l2"], dtype=np.float32),
            n_pert_cells=np.asarray(data["n_pert_cells"], dtype=np.int32),
            n_ctrl_cells=np.asarray(data["n_ctrl_cells"], dtype=np.int32),
            split_half_r=split_half_r,
        )


def select_plate_shard_indices(
    plates: Sequence[str] = ("plate3", "plate6"),
    shards_per_plate: int = 30,
) -> list[int]:
    """Choose evenly spaced shard indices across the requested high-dose Tahoe plates."""
    indices: list[int] = []
    for plate in plates:
        if plate not in HIGH_DOSE_PLATE_SHARD_RANGES:
            raise ValueError(
                f"Unknown high-dose plate {plate!r}. Expected one of {sorted(HIGH_DOSE_PLATE_SHARD_RANGES)}."
            )
        start, end = HIGH_DOSE_PLATE_SHARD_RANGES[plate]
        span = end - start
        count = min(int(shards_per_plate), span)
        # Take evenly spaced indices across the plate band (always capturing DMSO_TF shards near tail)
        picked = np.linspace(start, end - 1, num=count, dtype=int).tolist()
        indices.extend(picked)
    return sorted(set(indices))


def _load_tahoe_metadata(
    target_genes: Sequence[str],
    hf_token: str | None = None,
) -> tuple[list[str], dict[int, int], dict[str, str], dict[str, str], dict[str, float]]:
    """Download tiny (<2 MB) Tahoe metadata parquets and build normalized lookup tables."""
    import pandas as pd

    gene_meta_path = hf_hub_download(
        TAHOE_HF_DATASET,
        "metadata/gene_metadata.parquet",
        repo_type="dataset",
        token=hf_token,
    )
    drug_meta_path = hf_hub_download(
        TAHOE_HF_DATASET,
        "metadata/drug_metadata.parquet",
        repo_type="dataset",
        token=hf_token,
    )
    sample_meta_path = hf_hub_download(
        TAHOE_HF_DATASET,
        "metadata/sample_metadata.parquet",
        repo_type="dataset",
        token=hf_token,
    )

    gene_df = pd.read_parquet(gene_meta_path)
    drug_df = pd.read_parquet(drug_meta_path)
    sample_df = pd.read_parquet(sample_meta_path)

    genes_upper = [g.upper() for g in target_genes]
    gene_to_col = {g: idx for idx, g in enumerate(genes_upper)}
    token_id_col = "token_id" if "token_id" in gene_df.columns else gene_df.columns[0]
    symbol_col = "gene_symbol" if "gene_symbol" in gene_df.columns else "gene_name"
    token_to_target_idx: dict[int, int] = {}
    for tok_id, sym in zip(gene_df[token_id_col], gene_df[symbol_col]):
        sym_u = str(sym).upper()
        if sym_u in gene_to_col:
            token_to_target_idx[int(tok_id)] = gene_to_col[sym_u]

    drug_to_smiles: dict[str, str] = {}
    if "drug" in drug_df.columns and "canonical_smiles" in drug_df.columns:
        for d_name, smi in zip(drug_df["drug"], drug_df["canonical_smiles"]):
            if pd.notna(d_name) and pd.notna(smi):
                cleaned_drug = str(d_name).strip()
                cleaned_smi = str(smi).strip()
                if cleaned_drug and cleaned_smi:
                    drug_to_smiles[cleaned_drug] = cleaned_smi

    sample_to_plate: dict[str, str] = {}
    sample_to_conc: dict[str, float] = {}
    if "sample" in sample_df.columns and "plate" in sample_df.columns:
        for _, srow in sample_df.iterrows():
            s_id = str(srow["sample"]).strip()
            sample_to_plate[s_id] = str(srow["plate"]).strip()
            if "drugname_drugconc" in sample_df.columns and pd.notna(srow["drugname_drugconc"]):
                sample_to_conc[s_id] = _parse_concentration_um(str(srow["drugname_drugconc"]))

    return genes_upper, token_to_target_idx, drug_to_smiles, sample_to_plate, sample_to_conc


def _fetch_and_filter_shard(
    shard_idx: int,
    tmp_dir: Path,
    hf_token: str | None = None,
    cleanup_shard: bool = True,
) -> list[tuple[str, str, list[int], list[float]]]:
    """Download one Tahoe parquet shard, pushdown-filter `CVCL_1731` via PyArrow, and clean up."""
    import pyarrow.parquet as pq

    rel_path = f"data/train-{shard_idx:05d}-of-{TAHOE_NUM_SHARDS:05d}.parquet"
    local_path = Path(
        hf_hub_download(
            TAHOE_HF_DATASET,
            rel_path,
            repo_type="dataset",
            local_dir=str(tmp_dir),
            token=hf_token,
        )
    )
    try:
        tbl = pq.read_table(
            local_path,
            columns=["genes", "expressions", "drug", "sample", "cell_line_id"],
            filters=[("cell_line_id", "==", SW900_CELL_LINE_ID)],
        )
        rows: list[tuple[str, str, list[int], list[float]]] = []
        if tbl.num_rows > 0:
            samples = tbl["sample"].to_pylist()
            drugs = tbl["drug"].to_pylist()
            genes_col = tbl["genes"].to_pylist()
            exprs_col = tbl["expressions"].to_pylist()
            for sample_id, drug, g_list, e_list in zip(samples, drugs, genes_col, exprs_col):
                drug_clean = str(drug or "").strip()
                if not drug_clean:
                    continue
                rows.append((str(sample_id or "").strip(), drug_clean, g_list, e_list))
        return rows
    finally:
        if cleanup_shard and local_path.exists():
            try:
                local_path.unlink()
            except OSError:
                pass


def extract_sw900_active_subset(
    target_genes: Sequence[str],
    cache_path: str | Path | None = None,
    top_n_drugs: int = 20,
    plates: Sequence[str] = ("plate3", "plate6"),
    shards_per_plate: int = 30,
    shard_indices: Sequence[int] | None = None,
    pseudobulk_k: int = DEFAULT_PSEUDOBULK_K,
    min_cells: int = 100,
    min_ctrl_cells: int = 200,
    min_split_half_r: float = 0.50,
    max_cells_per_condition: int | None = None,
    num_workers: int = 6,
    seed: int = 42,
    hf_token: str | None = None,
) -> TahoeSW900SmokeBundle:
    """Extract high-SNR, cross-plate active `SW 900` (`CVCL_1731`) drugs via PyArrow pushdown.

    Downloads shards across high-dose (`5.0 uM`) Tahoe plates in parallel, filters solely
    `cell_line_id == 'CVCL_1731'` using PyArrow Parquet pushdown, strips the negative row-0
    CLS token, aggregates ALL extracted cells per condition (`max_cells_per_condition=None`)
    into `k=20` micro-pseudobulks (`S = 1,543` + `log1p`), computes each drug's disjoint
    split-half reliability ceiling `split_half_r`, filters out inert/low-cell perturbations,
    and caches the compact `.npz` bundle to `cache_path`.
    """
    if cache_path is not None and Path(cache_path).exists():
        return load_smoke_bundle(cache_path)

    from tqdm.auto import tqdm

    (
        genes_upper,
        token_to_target_idx,
        drug_to_smiles,
        sample_to_plate,
        sample_to_conc,
    ) = _load_tahoe_metadata(target_genes=target_genes, hf_token=hf_token)

    shards = (
        sorted(set(int(i) for i in shard_indices))
        if shard_indices is not None
        else select_plate_shard_indices(plates=plates, shards_per_plate=shards_per_plate)
    )

    n_genes = len(genes_upper)
    cell_buckets: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    conc_by_key: dict[tuple[str, str], float] = {}
    tmp_dir = Path(tempfile.mkdtemp(prefix="tahoe_sw900_shards_"))

    try:
        with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
            futures = {
                pool.submit(_fetch_and_filter_shard, idx, tmp_dir, hf_token, True): idx
                for idx in shards
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Tahoe SW900 shards"):
                shard_rows = fut.result()
                for sample_id, drug_clean, g_list, e_list in shard_rows:
                    plate = sample_to_plate.get(sample_id, "unknown")
                    key = (plate, drug_clean)
                    if (
                        max_cells_per_condition is not None
                        and len(cell_buckets[key]) >= max_cells_per_condition
                    ):
                        continue
                    gene_ids, expr_vals = strip_cls_marker(g_list, e_list)
                    vec = np.zeros(n_genes, dtype=np.float32)
                    for gid, val in zip(gene_ids.tolist(), expr_vals.tolist()):
                        col = token_to_target_idx.get(gid)
                        if col is not None:
                            vec[col] += float(val)
                    cell_buckets[key].append(vec)
                    if key not in conc_by_key and sample_id in sample_to_conc:
                        conc_by_key[key] = sample_to_conc[sample_id]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    ctrl_pbs_by_plate: dict[str, np.ndarray] = {}
    ctrl_by_plate: dict[str, np.ndarray] = {}
    ctrl_counts_by_plate: dict[str, int] = {}
    pert_pbs_by_key: dict[tuple[str, str], np.ndarray] = {}
    pert_by_key: dict[tuple[str, str], np.ndarray] = {}
    cell_counts: dict[tuple[str, str], int] = {}

    for (plate, drug), vecs in cell_buckets.items():
        if len(vecs) < pseudobulk_k:
            continue
        mat = np.stack(vecs, axis=0)
        pbs = build_micro_pseudobulks(mat, k=pseudobulk_k, seed=seed)
        mean_pb = pbs.mean(axis=0)
        if drug == CONTROL_DRUG_NAME:
            ctrl_pbs_by_plate[plate] = pbs
            ctrl_by_plate[plate] = mean_pb
            ctrl_counts_by_plate[plate] = len(vecs)
        else:
            pert_pbs_by_key[(plate, drug)] = pbs
            pert_by_key[(plate, drug)] = mean_pb
            cell_counts[(plate, drug)] = len(vecs)

    split_half_scores: dict[tuple[str, str], float] = {}
    for (plate, drug), pert_pbs in pert_pbs_by_key.items():
        if plate in ctrl_pbs_by_plate:
            split_half_scores[(plate, drug)] = compute_split_half_ceiling(
                pert_pbs, ctrl_pbs_by_plate[plate], seed=seed, spearman_brown=False
            )

    selected = select_top_active_drugs(
        drug_profiles=pert_by_key,
        control_profiles_by_plate=ctrl_by_plate,
        top_n=top_n_drugs,
        cell_counts=cell_counts,
        min_cells=min_cells,
        ctrl_counts_by_plate=ctrl_counts_by_plate,
        min_ctrl_cells=min_ctrl_cells,
        split_half_scores=split_half_scores,
        min_split_half_r=min_split_half_r,
        valid_smiles_drugs=set(drug_to_smiles.keys()),
    )
    if not selected:
        raise RuntimeError(
            f"No SW 900 ({SW900_CELL_LINE_ID}) drug conditions with >= {min_cells} cells and "
            f"plate-matched {CONTROL_DRUG_NAME} (>= {min_ctrl_cells} cells) found across "
            f"{len(shards)} shards. Increase shards_per_plate or lower min_cells."
        )

    drug_names: list[str] = []
    out_plates: list[str] = []
    smiles_list: list[str] = []
    concs: list[float] = []
    ctrl_rows: list[np.ndarray] = []
    pert_rows: list[np.ndarray] = []
    effects: list[float] = []
    n_pert_arr: list[int] = []
    n_ctrl_arr: list[int] = []
    sh_arr: list[float] = []

    for plate, drug, score in selected:
        drug_names.append(drug)
        out_plates.append(plate)
        smiles_list.append(drug_to_smiles.get(drug, ""))
        concs.append(conc_by_key.get((plate, drug), 5.0))
        ctrl_rows.append(ctrl_by_plate[plate])
        pert_rows.append(pert_by_key[(plate, drug)])
        effects.append(score)
        n_pert_arr.append(cell_counts[(plate, drug)])
        n_ctrl_arr.append(ctrl_counts_by_plate[plate])
        sh_arr.append(split_half_scores.get((plate, drug), float("nan")))

    bundle = TahoeSW900SmokeBundle(
        genes=genes_upper,
        drug_names=drug_names,
        plates=out_plates,
        smiles=smiles_list,
        concentrations_um=concs,
        ctrl_expr=np.stack(ctrl_rows, axis=0),
        pert_expr=np.stack(pert_rows, axis=0),
        effect_l2=np.asarray(effects, dtype=np.float32),
        n_pert_cells=np.asarray(n_pert_arr, dtype=np.int32),
        n_ctrl_cells=np.asarray(n_ctrl_arr, dtype=np.int32),
        split_half_r=np.asarray(sh_arr, dtype=np.float32),
    )
    if cache_path is not None:
        save_smoke_bundle(bundle, cache_path)
    return bundle


def stream_sw900_subset(
    target_genes: Sequence[str],
    cache_path: str | Path | None = None,
    top_n_drugs: int = 20,
    pseudobulk_k: int = DEFAULT_PSEUDOBULK_K,
    max_cells_per_condition: int | None = None,
    plates: Sequence[str] = ("plate3", "plate6"),
    shards_per_plate: int = 30,
    min_cells: int = 100,
    min_ctrl_cells: int = 200,
    min_split_half_r: float = 0.50,
    num_workers: int = 6,
    seed: int = 42,
    hf_token: str | None = None,
) -> TahoeSW900SmokeBundle:
    """High-SNR PyArrow entry point for `SW 900` (`CVCL_1731`) extraction (Tier 1 smoke & full)."""
    return extract_sw900_active_subset(
        target_genes=target_genes,
        cache_path=cache_path,
        top_n_drugs=top_n_drugs,
        plates=plates,
        shards_per_plate=shards_per_plate,
        pseudobulk_k=pseudobulk_k,
        min_cells=min_cells,
        min_ctrl_cells=min_ctrl_cells,
        min_split_half_r=min_split_half_r,
        max_cells_per_condition=max_cells_per_condition,
        num_workers=num_workers,
        seed=seed,
        hf_token=hf_token,
    )


def get_full_plate_shard_indices(plate: str) -> list[int]:
    """Return every shard index belonging to a verified 5.0 uM Tahoe plate."""
    if plate not in HIGH_DOSE_PLATE_SHARD_RANGES:
        raise ValueError(
            f"Unknown high-dose plate {plate!r}. Expected one of {sorted(HIGH_DOSE_PLATE_SHARD_RANGES)}."
        )
    start, end = HIGH_DOSE_PLATE_SHARD_RANGES[plate]
    return list(range(int(start), int(end)))


def extract_plate_sw900_aggregate(
    plate: str,
    target_genes: Sequence[str],
    checkpoint_path: str | Path | None = None,
    shard_indices: Sequence[int] | None = None,
    pseudobulk_k: int = DEFAULT_PSEUDOBULK_K,
    num_workers: int = 6,
    seed: int = 42,
    hf_token: str | None = None,
    metadata: tuple[list[str], dict[int, int], dict[str, str], dict[str, str], dict[str, float]]
    | None = None,
    shard_fetcher: Callable[
        [int, Path, str | None, bool], list[tuple[str, str, list[int], list[float]]]
    ]
    | None = None,
) -> PlateSW900Aggregate:
    """Extract ALL `SW 900` (`CVCL_1731`) cells for one full Tahoe plate with Drive checkpointing.

    Designed for Colab CPU High-RAM (0 GPU CUs):
    - Immediately loads and returns `checkpoint_path` if already persisted (lossless resume).
    - Streams shards via PyArrow pushdown and deletes each temp parquet shard immediately
      after reading so ephemeral disk stays well below 2 GB.
    - Filters boundary-spanning shards strictly to `sample_to_plate[sample_id] == plate`.
    - Aggregates ALL available cells per drug and plate-matched `DMSO_TF` control (zero cell cap)
      using sparse per-cell storage into exact `k=20` summed `S = 1,543` `log1p` micro-pseudobulks.
    """
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        return load_plate_aggregate(checkpoint_path)

    from tqdm.auto import tqdm

    if metadata is None:
        metadata = _load_tahoe_metadata(target_genes=target_genes, hf_token=hf_token)
    (
        genes_upper,
        token_to_target_idx,
        drug_to_smiles,
        sample_to_plate,
        sample_to_conc,
    ) = metadata

    shards = (
        sorted(set(int(i) for i in shard_indices))
        if shard_indices is not None
        else get_full_plate_shard_indices(plate)
    )
    fetcher = _fetch_and_filter_shard if shard_fetcher is None else shard_fetcher

    n_genes = len(genes_upper)
    cell_buckets: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    conc_by_drug: dict[str, float] = {}
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"tahoe_sw900_{plate}_"))

    try:
        with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
            futures = {
                pool.submit(fetcher, idx, tmp_dir, hf_token, True): idx for idx in shards
            }
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Tahoe SW900 {plate} ({len(shards)} shards)",
            ):
                shard_rows = fut.result()
                for sample_id, drug_clean, g_list, e_list in shard_rows:
                    if sample_to_plate.get(sample_id, "unknown") != plate:
                        continue
                    gene_ids, expr_vals = strip_cls_marker(g_list, e_list)
                    mapped_cols: list[int] = []
                    mapped_vals: list[float] = []
                    for gid, val in zip(gene_ids.tolist(), expr_vals.tolist()):
                        col = token_to_target_idx.get(gid)
                        if col is not None:
                            mapped_cols.append(col)
                            mapped_vals.append(float(val))
                    cell_buckets[drug_clean].append(
                        (
                            np.asarray(mapped_cols, dtype=np.int32),
                            np.asarray(mapped_vals, dtype=np.float32),
                        )
                    )
                    if drug_clean not in conc_by_drug and sample_id in sample_to_conc:
                        conc_by_drug[drug_clean] = sample_to_conc[sample_id]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    ctrl_cells = cell_buckets.pop(CONTROL_DRUG_NAME, [])
    if len(ctrl_cells) < pseudobulk_k:
        raise RuntimeError(
            f"Plate {plate} yielded only {len(ctrl_cells)} {CONTROL_DRUG_NAME} SW 900 cells "
            f"(need >= {pseudobulk_k}) across {len(shards)} shards."
        )
    ctrl_pbs = build_micro_pseudobulks_from_sparse(
        ctrl_cells, n_genes=n_genes, k=pseudobulk_k, seed=seed
    )
    ctrl_mean = ctrl_pbs.mean(axis=0).astype(np.float32)
    n_ctrl_cells = len(ctrl_cells)
    n_ctrl_pbs = int(ctrl_pbs.shape[0])
    del ctrl_cells

    drug_names: list[str] = []
    smiles_list: list[str] = []
    concs: list[float] = []
    pert_rows: list[np.ndarray] = []
    effects: list[float] = []
    n_pert_cells_list: list[int] = []
    n_pert_pbs_list: list[int] = []
    sh_list: list[float] = []

    for drug in sorted(cell_buckets.keys()):
        cells = cell_buckets[drug]
        if len(cells) < pseudobulk_k:
            continue
        pert_pbs = build_micro_pseudobulks_from_sparse(
            cells, n_genes=n_genes, k=pseudobulk_k, seed=seed
        )
        pert_mean = pert_pbs.mean(axis=0).astype(np.float32)
        effect_l2 = float(np.linalg.norm(pert_mean - ctrl_mean))
        sh_r = compute_split_half_ceiling(pert_pbs, ctrl_pbs, seed=seed, spearman_brown=False)

        drug_names.append(drug)
        smiles_list.append(drug_to_smiles.get(drug, ""))
        concs.append(float(conc_by_drug.get(drug, 5.0)))
        pert_rows.append(pert_mean)
        effects.append(effect_l2)
        n_pert_cells_list.append(len(cells))
        n_pert_pbs_list.append(int(pert_pbs.shape[0]))
        sh_list.append(float(sh_r))

    del cell_buckets
    gc.collect()

    pert_expr_arr = (
        np.stack(pert_rows, axis=0)
        if pert_rows
        else np.zeros((0, n_genes), dtype=np.float32)
    )
    agg = PlateSW900Aggregate(
        plate=plate,
        genes=genes_upper,
        ctrl_expr=ctrl_mean,
        n_ctrl_cells=n_ctrl_cells,
        n_ctrl_pseudobulks=n_ctrl_pbs,
        drug_names=drug_names,
        smiles=smiles_list,
        concentrations_um=concs,
        pert_expr=pert_expr_arr,
        effect_l2=np.asarray(effects, dtype=np.float32),
        n_pert_cells=np.asarray(n_pert_cells_list, dtype=np.int32),
        n_pert_pseudobulks=np.asarray(n_pert_pbs_list, dtype=np.int32),
        split_half_r=np.asarray(sh_list, dtype=np.float32),
        n_shards_scanned=len(shards),
    )
    if checkpoint_path is not None:
        save_plate_aggregate(agg, checkpoint_path)
    return agg


MANIFEST_COLUMNS: tuple[str, ...] = (
    "rank",
    "drug_name",
    "plate",
    "concentration_um",
    "smiles",
    "n_cells",
    "n_ctrl_cells",
    "n_pert_pseudobulks",
    "n_ctrl_pseudobulks",
    "split_half_r",
    "effect_l2",
    "rank_score",
    "selection_tier",
)


def build_tier1_active_bundle_from_plate_aggregates(
    plate_aggregates: Sequence[PlateSW900Aggregate],
    top_n_drugs: int = TIER1_DEFAULT_TOP_N_DRUGS,
    min_cells: int = TIER1_DEFAULT_MIN_CELLS,
    min_ctrl_cells: int = TIER1_DEFAULT_MIN_CTRL_CELLS,
    min_split_half_r: float = TIER1_DEFAULT_MIN_SPLIT_HALF_R,
    valid_smiles_only: bool = True,
) -> tuple[TahoeSW900SmokeBundle, list[dict[str, Any]]]:
    """Select the Top-`N` high-SNR active `SW 900` drugs across full-plate aggregates.

    Primary strict tier requires `n_cells >= min_cells`, `n_ctrl_cells >= min_ctrl_cells`,
    `split_half_r >= min_split_half_r`, and valid non-empty SMILES (when `valid_smiles_only=True`),
    ranked by `split_half_r * effect_l2`. If fewer than `top_n_drugs` pass `min_split_half_r`,
    cleanly backfills from remaining candidates that still satisfy the cell-count and SMILES
    guards, tagging each manifest row with `selection_tier` (`"strict"` or `"fallback"`).
    """
    if not plate_aggregates:
        raise ValueError("plate_aggregates must be non-empty.")

    ref_genes = list(plate_aggregates[0].genes)
    ctrl_by_plate: dict[str, np.ndarray] = {}
    ctrl_counts_by_plate: dict[str, int] = {}
    ctrl_pbs_by_plate: dict[str, int] = {}
    drug_profiles: dict[tuple[str, str], np.ndarray] = {}
    cell_counts: dict[tuple[str, str], int] = {}
    pert_pbs_counts: dict[tuple[str, str], int] = {}
    split_half_scores: dict[tuple[str, str], float] = {}
    smiles_by_key: dict[tuple[str, str], str] = {}
    conc_by_key: dict[tuple[str, str], float] = {}
    valid_smiles_drugs: set[str] = set()

    for agg in plate_aggregates:
        if agg.genes != ref_genes:
            raise ValueError(
                f"Gene ordering mismatch between {plate_aggregates[0].plate} and {agg.plate}."
            )
        ctrl_by_plate[agg.plate] = agg.ctrl_expr
        ctrl_counts_by_plate[agg.plate] = int(agg.n_ctrl_cells)
        ctrl_pbs_by_plate[agg.plate] = int(agg.n_ctrl_pseudobulks)
        for idx, raw_drug in enumerate(agg.drug_names):
            drug = str(raw_drug).strip()
            if not drug or drug == CONTROL_DRUG_NAME:
                continue
            key = (agg.plate, drug)
            drug_profiles[key] = agg.pert_expr[idx]
            cell_counts[key] = int(agg.n_pert_cells[idx])
            pert_pbs_counts[key] = int(agg.n_pert_pseudobulks[idx])
            split_half_scores[key] = float(agg.split_half_r[idx])
            smi = str(agg.smiles[idx]).strip()
            smiles_by_key[key] = smi
            conc_by_key[key] = float(agg.concentrations_um[idx])
            if smi:
                valid_smiles_drugs.add(drug)

    selected = select_top_active_drugs(
        drug_profiles=drug_profiles,
        control_profiles_by_plate=ctrl_by_plate,
        top_n=top_n_drugs,
        cell_counts=cell_counts,
        min_cells=min_cells,
        ctrl_counts_by_plate=ctrl_counts_by_plate,
        min_ctrl_cells=min_ctrl_cells,
        split_half_scores=split_half_scores,
        min_split_half_r=min_split_half_r,
        valid_smiles_drugs=valid_smiles_drugs if valid_smiles_only else None,
    )
    if not selected:
        raise RuntimeError(
            f"No SW 900 drugs passed Tier 1 selection guards (min_cells={min_cells}, "
            f"min_ctrl_cells={min_ctrl_cells}, valid_smiles_only={valid_smiles_only})."
        )

    drug_names: list[str] = []
    out_plates: list[str] = []
    smiles_list: list[str] = []
    concs: list[float] = []
    ctrl_rows: list[np.ndarray] = []
    pert_rows: list[np.ndarray] = []
    effects: list[float] = []
    n_pert_arr: list[int] = []
    n_ctrl_arr: list[int] = []
    sh_arr: list[float] = []
    manifest_rows: list[dict[str, Any]] = []

    for rank, (plate, drug, effect_l2) in enumerate(selected, start=1):
        key = (plate, drug)
        sh_r = float(split_half_scores[key])
        n_cells = int(cell_counts[key])
        n_ctrl = int(ctrl_counts_by_plate[plate])
        n_pert_pb = int(pert_pbs_counts[key])
        n_ctrl_pb = int(ctrl_pbs_by_plate[plate])
        smi = smiles_by_key[key]
        conc = conc_by_key[key]
        rank_score = max(0.0, sh_r) * float(effect_l2)
        selection_tier = "strict" if sh_r >= float(min_split_half_r) else "fallback"

        drug_names.append(drug)
        out_plates.append(plate)
        smiles_list.append(smi)
        concs.append(conc)
        ctrl_rows.append(ctrl_by_plate[plate])
        pert_rows.append(drug_profiles[key])
        effects.append(float(effect_l2))
        n_pert_arr.append(n_cells)
        n_ctrl_arr.append(n_ctrl)
        sh_arr.append(sh_r)
        manifest_rows.append(
            {
                "rank": rank,
                "drug_name": drug,
                "plate": plate,
                "concentration_um": conc,
                "smiles": smi,
                "n_cells": n_cells,
                "n_ctrl_cells": n_ctrl,
                "n_pert_pseudobulks": n_pert_pb,
                "n_ctrl_pseudobulks": n_ctrl_pb,
                "split_half_r": round(sh_r, 6),
                "effect_l2": round(float(effect_l2), 6),
                "rank_score": round(rank_score, 6),
                "selection_tier": selection_tier,
            }
        )

    bundle = TahoeSW900SmokeBundle(
        genes=ref_genes,
        drug_names=drug_names,
        plates=out_plates,
        smiles=smiles_list,
        concentrations_um=concs,
        ctrl_expr=np.stack(ctrl_rows, axis=0),
        pert_expr=np.stack(pert_rows, axis=0),
        effect_l2=np.asarray(effects, dtype=np.float32),
        n_pert_cells=np.asarray(n_pert_arr, dtype=np.int32),
        n_ctrl_cells=np.asarray(n_ctrl_arr, dtype=np.int32),
        split_half_r=np.asarray(sh_arr, dtype=np.float32),
    )
    return bundle, manifest_rows


def write_tier1_manifest_csv(
    manifest_rows: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Atomically write the Tier 1 SW 900 Top-100 manifest CSV to disk or Google Drive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
            writer.writeheader()
            for row in manifest_rows:
                writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return out_path


def load_tier1_manifest_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read a previously saved Tier 1 SW 900 manifest CSV with typed numeric fields."""
    in_path = Path(path)
    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "rank": int(raw["rank"]),
                    "drug_name": str(raw["drug_name"]),
                    "plate": str(raw["plate"]),
                    "concentration_um": float(raw["concentration_um"]),
                    "smiles": str(raw["smiles"]),
                    "n_cells": int(raw["n_cells"]),
                    "n_ctrl_cells": int(raw["n_ctrl_cells"]),
                    "n_pert_pseudobulks": int(raw["n_pert_pseudobulks"]),
                    "n_ctrl_pseudobulks": int(raw["n_ctrl_pseudobulks"]),
                    "split_half_r": float(raw["split_half_r"]),
                    "effect_l2": float(raw["effect_l2"]),
                    "rank_score": float(raw["rank_score"]),
                    "selection_tier": str(raw["selection_tier"]),
                }
            )
    return rows


def summarize_split_half_distribution(
    bundle: TahoeSW900SmokeBundle,
    manifest_rows: Sequence[Mapping[str, Any]] | None = None,
    min_split_half_r: float = TIER1_DEFAULT_MIN_SPLIT_HALF_R,
) -> dict[str, Any]:
    """Summarize Tier 1 `split_half_r`, cell-count, and plate coverage for Phase A QA."""
    sh = (
        np.asarray(bundle.split_half_r, dtype=np.float64)
        if bundle.split_half_r is not None
        else np.array([], dtype=np.float64)
    )
    sh = sh[np.isfinite(sh)]
    plate_counts: dict[str, int] = defaultdict(int)
    for p in bundle.plates:
        plate_counts[str(p)] += 1

    if manifest_rows is not None:
        n_strict = sum(1 for r in manifest_rows if r.get("selection_tier") == "strict")
        n_fallback = sum(1 for r in manifest_rows if r.get("selection_tier") == "fallback")
    else:
        n_strict = int(np.sum(sh >= float(min_split_half_r)))
        n_fallback = int(sh.size - n_strict)

    return {
        "n_drugs": int(len(bundle.drug_names)),
        "n_strict": int(n_strict),
        "n_fallback": int(n_fallback),
        "min_split_half_r_threshold": float(min_split_half_r),
        "split_half_r_min": float(np.min(sh)) if sh.size else float("nan"),
        "split_half_r_p25": float(np.percentile(sh, 25)) if sh.size else float("nan"),
        "split_half_r_median": float(np.median(sh)) if sh.size else float("nan"),
        "split_half_r_mean": float(np.mean(sh)) if sh.size else float("nan"),
        "split_half_r_p75": float(np.percentile(sh, 75)) if sh.size else float("nan"),
        "split_half_r_max": float(np.max(sh)) if sh.size else float("nan"),
        "median_n_pert_cells": float(np.median(bundle.n_pert_cells))
        if bundle.n_pert_cells.size
        else 0.0,
        "min_n_pert_cells": int(np.min(bundle.n_pert_cells))
        if bundle.n_pert_cells.size
        else 0,
        "min_n_ctrl_cells": int(np.min(bundle.n_ctrl_cells))
        if bundle.n_ctrl_cells.size
        else 0,
        "plates": dict(sorted(plate_counts.items())),
    }


def extract_tier1_sw900_full_plates(
    target_genes: Sequence[str],
    bundle_path: str | Path,
    manifest_path: str | Path,
    plate_checkpoint_dir: str | Path,
    plates: Sequence[str] = HIGH_DOSE_PLATES,
    top_n_drugs: int = TIER1_DEFAULT_TOP_N_DRUGS,
    pseudobulk_k: int = DEFAULT_PSEUDOBULK_K,
    min_cells: int = TIER1_DEFAULT_MIN_CELLS,
    min_ctrl_cells: int = TIER1_DEFAULT_MIN_CTRL_CELLS,
    min_split_half_r: float = TIER1_DEFAULT_MIN_SPLIT_HALF_R,
    num_workers: int = 6,
    seed: int = 42,
    hf_token: str | None = None,
    force_reselect: bool = False,
    metadata: tuple[list[str], dict[int, int], dict[str, str], dict[str, str], dict[str, float]]
    | None = None,
    shard_fetcher: Callable[
        [int, Path, str | None, bool], list[tuple[str, str, list[int], list[float]]]
    ]
    | None = None,
) -> tuple[TahoeSW900SmokeBundle, list[dict[str, Any]]]:
    """Run resumable full-plate extraction across high-dose plates and select Tier 1 Top-100 drugs.

    Each plate saves an atomic `.npz` checkpoint under `plate_checkpoint_dir` as soon as it
    finishes so progress survives Colab disconnects. Once all plates complete, selects the
    Top `top_n_drugs` active `SW 900` drugs and writes `bundle_path` (`tier1_sw900_active_top100.npz`)
    and `manifest_path` (`tier1_sw900_manifest.csv`).
    """
    b_path = Path(bundle_path)
    m_path = Path(manifest_path)
    ckpt_dir = Path(plate_checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if not force_reselect and b_path.exists() and m_path.exists():
        return load_smoke_bundle(b_path), load_tier1_manifest_csv(m_path)

    missing_plates = [p for p in plates if not (ckpt_dir / f"sw900_full_{p}.npz").exists()]
    loaded_meta = metadata
    if missing_plates and loaded_meta is None:
        loaded_meta = _load_tahoe_metadata(target_genes=target_genes, hf_token=hf_token)

    plate_aggs: list[PlateSW900Aggregate] = []
    for plate in plates:
        ckpt_path = ckpt_dir / f"sw900_full_{plate}.npz"
        agg = extract_plate_sw900_aggregate(
            plate=plate,
            target_genes=target_genes,
            checkpoint_path=ckpt_path,
            pseudobulk_k=pseudobulk_k,
            num_workers=num_workers,
            seed=seed,
            hf_token=hf_token,
            metadata=loaded_meta,
            shard_fetcher=shard_fetcher,
        )
        plate_aggs.append(agg)
        gc.collect()

    bundle, manifest_rows = build_tier1_active_bundle_from_plate_aggregates(
        plate_aggregates=plate_aggs,
        top_n_drugs=top_n_drugs,
        min_cells=min_cells,
        min_ctrl_cells=min_ctrl_cells,
        min_split_half_r=min_split_half_r,
        valid_smiles_only=True,
    )
    save_smoke_bundle(bundle, b_path)
    write_tier1_manifest_csv(manifest_rows, m_path)
    return bundle, manifest_rows
