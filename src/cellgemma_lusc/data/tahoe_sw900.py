"""Streaming extraction and CellGemma preprocessing for Tahoe-100M SW 900 (CVCL_1731)."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from huggingface_hub import hf_hub_download

SW900_CELL_LINE_ID = "CVCL_1731"
CONTROL_DRUG_NAME = "DMSO_TF"
DEFAULT_PSEUDOBULK_K = 20
TAHOE_LIBRARY_SCALE = 1543.0
TAHOE_HF_DATASET = "tahoebio/Tahoe-100M"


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
    # Guard against any remaining negative sentinel entries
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


def select_top_active_drugs(
    drug_profiles: Mapping[tuple[str, str], np.ndarray],
    control_profiles_by_plate: Mapping[str, np.ndarray],
    top_n: int = 20,
    cell_counts: Mapping[tuple[str, str], int] | None = None,
    min_cells: int = DEFAULT_PSEUDOBULK_K,
) -> list[tuple[str, str, float]]:
    """Select the top-`N` most transcriptionally active `(plate, drug)` conditions.

    Activity is ranked by Euclidean L2 shift `||mean_pert - mean_ctrl||_2` against the
    plate-matched `DMSO_TF` control profile. Returns `(plate, drug, effect_l2)` tuples
    sorted descending by activity, choosing at most one entry per unique drug name
    (the plate/dose with strongest reproducible shift).
    """
    best_per_drug: dict[str, tuple[str, str, float]] = {}
    for (plate, drug), pert_vec in drug_profiles.items():
        if drug == CONTROL_DRUG_NAME:
            continue
        if plate not in control_profiles_by_plate:
            continue
        if cell_counts is not None and cell_counts.get((plate, drug), 0) < min_cells:
            continue
        ctrl_vec = np.asarray(control_profiles_by_plate[plate], dtype=np.float32)
        delta = np.asarray(pert_vec, dtype=np.float32) - ctrl_vec
        score = float(np.linalg.norm(delta))
        prev = best_per_drug.get(drug)
        if prev is None or score > prev[2]:
            best_per_drug[drug] = (plate, drug, score)

    ranked = sorted(best_per_drug.values(), key=lambda item: (-item[2], item[1]))
    return ranked[:top_n]


def _parse_concentration_um(drugname_drugconc: str) -> float:
    """Parse Tahoe `drugname_drugconc` string (e.g. `[('Trametinib', 0.5, 'uM')]`) to uM."""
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


def save_smoke_bundle(bundle: TahoeSW900SmokeBundle, path: str | Path) -> Path:
    """Save a compact `.npz` bundle of SW 900 micro-pseudobulks to Google Drive or local disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "genes": bundle.genes,
        "drug_names": bundle.drug_names,
        "plates": bundle.plates,
        "smiles": bundle.smiles,
        "concentrations_um": bundle.concentrations_um,
    }
    np.savez_compressed(
        out_path,
        metadata_json=np.array(json.dumps(metadata)),
        ctrl_expr=bundle.ctrl_expr.astype(np.float32),
        pert_expr=bundle.pert_expr.astype(np.float32),
        effect_l2=bundle.effect_l2.astype(np.float32),
        n_pert_cells=bundle.n_pert_cells.astype(np.int32),
        n_ctrl_cells=bundle.n_ctrl_cells.astype(np.int32),
    )
    return out_path


def load_smoke_bundle(path: str | Path) -> TahoeSW900SmokeBundle:
    """Load a previously cached SW 900 `.npz` bundle."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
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
        )


def stream_sw900_subset(
    target_genes: Sequence[str],
    cache_path: str | Path | None = None,
    top_n_drugs: int = 20,
    pseudobulk_k: int = DEFAULT_PSEUDOBULK_K,
    max_cells_per_condition: int = 100,
    max_stream_rows: int = 250_000,
    seed: int = 42,
    hf_token: str | None = None,
) -> TahoeSW900SmokeBundle:
    """Stream `SW 900` (`CVCL_1731`) cells from `tahoebio/Tahoe-100M` without downloading 338 GB.

    Downloads Tahoe metadata tables (<2 MB), streams `expression_data` rows matching
    `CVCL_1731`, strictly strips index-0 negative CLS tokens, constructs plate-matched
    `k=20` micro-pseudobulks (`S=1,543` + `log1p`), selects the `top_n_drugs` most active
    compounds, and caches the compact `.npz` bundle to `cache_path` if supplied.
    """
    if cache_path is not None and Path(cache_path).exists():
        return load_smoke_bundle(cache_path)

    import pandas as pd
    from datasets import load_dataset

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
                drug_to_smiles[str(d_name)] = str(smi)

    sample_to_plate: dict[str, str] = {}
    sample_to_conc: dict[str, float] = {}
    if "sample" in sample_df.columns and "plate" in sample_df.columns:
        for _, srow in sample_df.iterrows():
            s_id = str(srow["sample"])
            sample_to_plate[s_id] = str(srow["plate"])
            if "drugname_drugconc" in sample_df.columns and pd.notna(srow["drugname_drugconc"]):
                sample_to_conc[s_id] = _parse_concentration_um(str(srow["drugname_drugconc"]))

    ds = load_dataset(
        TAHOE_HF_DATASET,
        name="expression_data",
        split="train",
        streaming=True,
        token=hf_token,
    )

    n_genes = len(genes_upper)
    cell_buckets: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    conc_by_key: dict[tuple[str, str], float] = {}

    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > max_stream_rows:
            break
        if row.get("cell_line_id") != SW900_CELL_LINE_ID:
            continue
        sample_id = str(row.get("sample", ""))
        plate = str(row.get("plate") or sample_to_plate.get(sample_id, "unknown"))
        drug = str(row.get("drug", ""))
        if not drug:
            continue
        key = (plate, drug)
        if len(cell_buckets[key]) >= max_cells_per_condition:
            continue

        gene_ids, expr_vals = strip_cls_marker(row["genes"], row["expressions"])
        vec = np.zeros(n_genes, dtype=np.float32)
        for gid, val in zip(gene_ids.tolist(), expr_vals.tolist()):
            col = token_to_target_idx.get(gid)
            if col is not None:
                vec[col] += float(val)
        cell_buckets[key].append(vec)
        if key not in conc_by_key and sample_id in sample_to_conc:
            conc_by_key[key] = sample_to_conc[sample_id]

    ctrl_by_plate: dict[str, np.ndarray] = {}
    ctrl_counts_by_plate: dict[str, int] = {}
    pert_by_key: dict[tuple[str, str], np.ndarray] = {}
    cell_counts: dict[tuple[str, str], int] = {}

    for (plate, drug), vecs in cell_buckets.items():
        if len(vecs) < pseudobulk_k:
            continue
        mat = np.stack(vecs, axis=0)
        pbs = build_micro_pseudobulks(mat, k=pseudobulk_k, seed=seed)
        mean_pb = pbs.mean(axis=0)
        if drug == CONTROL_DRUG_NAME:
            ctrl_by_plate[plate] = mean_pb
            ctrl_counts_by_plate[plate] = len(vecs)
        else:
            pert_by_key[(plate, drug)] = mean_pb
            cell_counts[(plate, drug)] = len(vecs)

    selected = select_top_active_drugs(
        drug_profiles=pert_by_key,
        control_profiles_by_plate=ctrl_by_plate,
        top_n=top_n_drugs,
        cell_counts=cell_counts,
        min_cells=pseudobulk_k,
    )
    if not selected:
        raise RuntimeError(
            f"No SW 900 ({SW900_CELL_LINE_ID}) drug conditions with >= {pseudobulk_k} cells and "
            f"plate-matched {CONTROL_DRUG_NAME} controls found within max_stream_rows={max_stream_rows}. "
            "Increase max_stream_rows or use plate-indexed shards."
        )

    drug_names: list[str] = []
    plates: list[str] = []
    smiles_list: list[str] = []
    concs: list[float] = []
    ctrl_rows: list[np.ndarray] = []
    pert_rows: list[np.ndarray] = []
    effects: list[float] = []
    n_pert_arr: list[int] = []
    n_ctrl_arr: list[int] = []

    for plate, drug, score in selected:
        drug_names.append(drug)
        plates.append(plate)
        smiles_list.append(drug_to_smiles.get(drug, ""))
        concs.append(conc_by_key.get((plate, drug), 0.5))
        ctrl_rows.append(ctrl_by_plate[plate])
        pert_rows.append(pert_by_key[(plate, drug)])
        effects.append(score)
        n_pert_arr.append(cell_counts[(plate, drug)])
        n_ctrl_arr.append(ctrl_counts_by_plate[plate])

    bundle = TahoeSW900SmokeBundle(
        genes=genes_upper,
        drug_names=drug_names,
        plates=plates,
        smiles=smiles_list,
        concentrations_um=concs,
        ctrl_expr=np.stack(ctrl_rows, axis=0),
        pert_expr=np.stack(pert_rows, axis=0),
        effect_l2=np.asarray(effects, dtype=np.float32),
        n_pert_cells=np.asarray(n_pert_arr, dtype=np.int32),
        n_ctrl_cells=np.asarray(n_ctrl_arr, dtype=np.int32),
    )
    if cache_path is not None:
        save_smoke_bundle(bundle, cache_path)
    return bundle
