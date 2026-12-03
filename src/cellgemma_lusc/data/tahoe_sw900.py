"""Fast PyArrow cross-plate extraction and CellGemma preprocessing for Tahoe-100M SW 900 (CVCL_1731)."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from huggingface_hub import hf_hub_download
from scipy.stats import pearsonr

SW900_CELL_LINE_ID = "CVCL_1731"
CONTROL_DRUG_NAME = "DMSO_TF"
DEFAULT_PSEUDOBULK_K = 20
TAHOE_LIBRARY_SCALE = 1543.0
TAHOE_HF_DATASET = "tahoebio/Tahoe-100M"
TAHOE_NUM_SHARDS = 3388

# Verified high-dose (5.0 uM) plate shard bands in tahoebio/Tahoe-100M (3,388 shards total).
# Shards within each plate are interleaved across ~60+ samples including plate-matched DMSO_TF,
# so reading 25-40 shards per 5.0 uM plate yields hundreds of SW 900 cells per drug + 1,000+ controls.
HIGH_DOSE_PLATE_SHARD_RANGES: dict[str, tuple[int, int]] = {
    "plate3": (3160, 3388),   # 5.0 uM (Sapanisertib, Trametinib, Panobinostat, Bortezomib, etc.)
    "plate6": (495, 725),     # 5.0 uM
    "plate9": (1225, 1460),   # 5.0 uM
    "plate12": (1970, 2200),  # 5.0 uM
    "plate14": (2695, 2810),  # 5.0 uM
}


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
    split_half_arr = (
        np.asarray(bundle.split_half_r, dtype=np.float32)
        if bundle.split_half_r is not None
        else np.full(len(bundle.drug_names), np.nan, dtype=np.float32)
    )
    np.savez_compressed(
        out_path,
        metadata_json=np.array(json.dumps(metadata)),
        ctrl_expr=bundle.ctrl_expr.astype(np.float32),
        pert_expr=bundle.pert_expr.astype(np.float32),
        effect_l2=bundle.effect_l2.astype(np.float32),
        n_pert_cells=bundle.n_pert_cells.astype(np.int32),
        n_ctrl_cells=bundle.n_ctrl_cells.astype(np.int32),
        split_half_r=split_half_arr,
    )
    return out_path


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
    """High-SNR PyArrow entry point for `SW 900` (`CVCL_1731`) extraction (Week 1 & Tier 1)."""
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
