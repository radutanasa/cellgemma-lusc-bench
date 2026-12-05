"""Quarantined GSE92742 (HCC15 LINCS L1000) cross-assay audit arm with S3 HTTP byte-range slicing.

CRITICAL LEAKAGE POLICY:
`GSE92742` (`HCC15`) is potentially seen in CellGemma's L1000 training corpus. Every artifact
produced by this module is strictly tagged `quarantined_audit_arm=True` so it can NEVER leak
into primary zero-shot OOD LUSC aggregate metrics.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from cellgemma_lusc.data.gene_harmonizer import GeneAnnotationIndex

QUARANTINED_AUDIT_ARM = True
L1000_HCC15_CELL_ID = "HCC15"
L1000_HCC15_CELLOSAURUS_ID = "CVCL_2057"
L1000_EXCLUDED_ADENOSQUAMOUS = ("NCIH596",)
L1000_HCC15_EXPECTED_TRT_CP = 362
L1000_HCC15_EXPECTED_UNIQUE_COMPOUNDS = 356
L1000_HCC15_EXPECTED_CTL_VEHICLE = 17
L1000_LANDMARK_GENE_COUNT = 978
L1000_TOTAL_GENE_COUNT = 12328

GEO_L1000_URLS: dict[str, str] = {
    "sig_info": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_sig_info.txt.gz",
    "gene_info": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_gene_info.txt.gz",
    "pert_info": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_pert_info.txt.gz",
    "cell_info": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_cell_info.txt.gz",
}

CLUE_S3_LINCS2020_URLS: dict[str, str] = {
    "level5_trt_cp_gctx": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level5/level5_beta_trt_cp_n720216x12328.gctx",
    "level5_ctl_gctx": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level5/level5_beta_ctl_n58022x12328.gctx",
    "siginfo": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/siginfo_beta.txt",
    "geneinfo": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/geneinfo_beta.txt",
    "cellinfo": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/cellinfo_beta.txt",
    "compoundinfo": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/compoundinfo_beta.txt",
}


@dataclass
class L1000HCC15AuditBundle:
    """Quarantined HCC15 L1000 Level-5 audit bundle aligned to CellGemma's canonical gene space."""

    genes: list[str]
    sig_ids: list[str]
    pert_ids: list[str]
    pert_inames: list[str]
    pert_doses: list[str]
    pert_times: list[str]
    ctl_vehicle_sig_ids: list[str]
    modz_matrix: np.ndarray  # shape: (n_sigs, n_genes) float32
    landmark_mask: np.ndarray  # shape: (n_genes,) bool
    measured_mask: np.ndarray  # shape: (n_genes,) bool
    n_landmark_mapped: int
    n_total_mapped: int
    cell_id: str = L1000_HCC15_CELL_ID
    quarantined_audit_arm: bool = True
    source_gctx_url: str = CLUE_S3_LINCS2020_URLS["level5_trt_cp_gctx"]

    def __post_init__(self) -> None:
        if self.quarantined_audit_arm is not True:
            raise ValueError(
                "GSE92742 (HCC15 L1000) MUST remain quarantined (quarantined_audit_arm=True) "
                "and must never be mixed into primary zero-shot OOD LUSC aggregates."
            )
        if self.cell_id != L1000_HCC15_CELL_ID:
            raise ValueError(
                f"Expected cell_id={L1000_HCC15_CELL_ID!r}, got {self.cell_id!r}."
            )


def filter_hcc15_sig_info(sig_info_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Filter GEO `GSE92742` or `LINCS2020` `sig_info` strictly to `HCC15` (`trt_cp` 6h + `ctl_vehicle`).

    Explicitly excludes adenosquamous `NCIH596` and all non-HCC15 cell lines.
    """
    df = sig_info_df.copy()
    cell_col = "cell_id" if "cell_id" in df.columns else "cell_iname"
    if cell_col not in df.columns:
        raise KeyError(f"sig_info missing cell line column ('cell_id' or 'cell_iname'): {list(df.columns)}")

    hcc15 = df[df[cell_col].astype(str).str.strip().str.upper() == L1000_HCC15_CELL_ID].copy()
    if hcc15.empty:
        raise ValueError("No HCC15 signatures found in sig_info table.")

    pert_type = hcc15["pert_type"].astype(str).str.strip()
    trt_cp = hcc15[pert_type == "trt_cp"].copy()
    ctl_vehicle = hcc15[pert_type == "ctl_vehicle"].copy()

    time_col = "pert_itime" if "pert_itime" in trt_cp.columns else "pert_time"
    if time_col in trt_cp.columns and not trt_cp.empty:
        time_norm = trt_cp[time_col].astype(str).str.strip().str.lower()
        is_6h = time_norm.isin({"6 h", "6h", "6", "6.0"})
        if is_6h.any():
            trt_cp = trt_cp[is_6h].copy()

    iname_col = "pert_iname" if "pert_iname" in trt_cp.columns else "cmap_name"
    unique_compounds = (
        int(trt_cp[iname_col].astype(str).nunique()) if iname_col in trt_cp.columns else len(trt_cp)
    )

    stats = {
        "cell_id": L1000_HCC15_CELL_ID,
        "quarantined_audit_arm": True,
        "n_trt_cp": int(len(trt_cp)),
        "n_unique_compounds": unique_compounds,
        "n_ctl_vehicle": int(len(ctl_vehicle)),
        "timepoints": sorted(trt_cp[time_col].astype(str).unique().tolist())
        if time_col in trt_cp.columns
        else [],
    }
    return trt_cp.reset_index(drop=True), ctl_vehicle.reset_index(drop=True), stats


def map_l1000_genes_to_canonical(
    gene_info_df: pd.DataFrame,
    target_genes: Sequence[str],
    annotation_index: GeneAnnotationIndex | None = None,
) -> tuple[dict[str, int], np.ndarray, np.ndarray, dict[str, Any]]:
    """Map L1000 978 landmark + 12,328 Level-5 genes (`pr_gene_id` / `pr_gene_symbol`) to `target_genes`.

    Returns:
        `(l1000_gene_id_to_target_idx, landmark_mask, measured_mask, summary_stats)`
    """
    canonical = [str(g).strip().upper() for g in target_genes]
    gene_to_idx = {g: i for i, g in enumerate(canonical)}
    target_vocab = set(gene_to_idx.keys())
    idx_helper = annotation_index if annotation_index is not None else GeneAnnotationIndex()

    col_lower = {c.lower(): c for c in gene_info_df.columns}
    id_col = col_lower.get("pr_gene_id") or col_lower.get("gene_id")
    sym_col = col_lower.get("pr_gene_symbol") or col_lower.get("gene_symbol")
    lm_col = col_lower.get("pr_is_lm") or col_lower.get("feature_space")
    bing_col = col_lower.get("pr_is_bing")

    if id_col is None or sym_col is None:
        raise KeyError(
            f"gene_info missing required L1000 ID/symbol columns (found {list(gene_info_df.columns)})."
        )

    l1000_id_to_target: dict[str, int] = {}
    landmark_mask = np.zeros(len(canonical), dtype=bool)
    measured_mask = np.zeros(len(canonical), dtype=bool)
    n_input_landmark = 0
    n_input_bing = 0

    for _, row in gene_info_df.iterrows():
        raw_gid = str(row[id_col]).strip()
        if raw_gid.endswith(".0"):
            raw_gid = raw_gid[:-2]
        raw_sym = str(row[sym_col]).strip()

        is_lm = False
        if lm_col is not None:
            lm_val = str(row[lm_col]).strip().lower()
            is_lm = lm_val in {"1", "1.0", "true", "landmark"}
        if is_lm:
            n_input_landmark += 1

        if bing_col is not None and str(row[bing_col]).strip().lower() in {"1", "1.0", "true"}:
            n_input_bing += 1

        resolved = idx_helper.resolve_id(
            raw_sym,
            id_type="hgnc_symbol",
            target_vocab=target_vocab,
        )
        if resolved is None and raw_gid:
            resolved = idx_helper.resolve_id(
                raw_gid,
                id_type="entrez_gene_id",
                target_vocab=target_vocab,
            )
        if resolved is None:
            continue

        t_idx = gene_to_idx[resolved]
        l1000_id_to_target[raw_gid] = t_idx
        measured_mask[t_idx] = True
        if is_lm:
            landmark_mask[t_idx] = True

    stats = {
        "n_input_genes": int(len(gene_info_df)),
        "n_input_landmark": int(n_input_landmark),
        "n_input_bing": int(n_input_bing),
        "n_landmark_mapped": int(landmark_mask.sum()),
        "n_total_mapped": int(measured_mask.sum()),
        "n_target_genes": len(canonical),
        "coverage_frac": float(measured_mask.sum() / len(canonical)) if canonical else 0.0,
    }
    return l1000_id_to_target, landmark_mask, measured_mask, stats


def _decode_hdf5_strings(arr: np.ndarray) -> list[str]:
    out: list[str] = []
    for item in arr:
        if isinstance(item, (bytes, np.bytes_)):
            out.append(item.decode("utf-8").strip())
        else:
            out.append(str(item).strip())
    return out


def derive_lincs2020_plate_well_sig_id(sig_id: str, distil_id: str | None = None) -> str | None:
    """Derive a LINCS2020 `<plate>:<well>` column ID from a GEO `GSE92742` `sig_id` + `distil_id`.

    GEO Phase I `GSE92742` encodes compound signatures as `<plate>:<full_pert_id>:<dose>`
    (e.g. `CPC006_HCC15_6H:BRD-A01145011-001-01-4:11.1`), whereas Clue.io S3 `LINCS2020`
    Level-5 GCTX files index `HCC15` columns as `<plate>:<well>` (e.g. `CPC006_HCC15_6H:K11`).
    Extracting the well suffix from the first replicate entry in `distil_id` resolves the
    exact LINCS2020 column ID with zero extra metadata downloads.
    """
    sig_s = str(sig_id or "").strip()
    distil_s = str(distil_id or "").strip()
    if not sig_s or not distil_s or distil_s == "-666":
        return None
    plate_prefix = sig_s.split(":", 1)[0].strip()
    first_inst = next((tok.strip() for tok in distil_s.split("|") if tok.strip()), "")
    if not plate_prefix or ":" not in first_inst:
        return None
    well = first_inst.rsplit(":", 1)[-1].strip()
    if not well or well == "-666":
        return None
    return f"{plate_prefix}:{well}"


def build_lincs2020_fallback_sig_id_map(sig_df: pd.DataFrame) -> dict[str, str]:
    """Build a `{sig_id -> <plate>:<well>}` fallback map from a GEO `sig_info` DataFrame."""
    if "sig_id" not in sig_df.columns or "distil_id" not in sig_df.columns:
        return {}
    mapping: dict[str, str] = {}
    for sid, distil in zip(sig_df["sig_id"].astype(str), sig_df["distil_id"].astype(str)):
        sid_s = sid.strip()
        derived = derive_lincs2020_plate_well_sig_id(sid_s, distil)
        if derived and derived != sid_s:
            mapping[sid_s] = derived
    return mapping


def _is_valid_cached_l1000_bundle(
    bundle: L1000HCC15AuditBundle,
    target_genes: Sequence[str],
) -> bool:
    canonical = [str(g).strip().upper() for g in target_genes]
    if len(bundle.sig_ids) == 0:
        return False
    if bundle.modz_matrix.ndim != 2:
        return False
    if bundle.modz_matrix.shape != (len(bundle.sig_ids), len(canonical)):
        return False
    if bundle.genes != canonical:
        return False
    if int(bundle.n_total_mapped) <= 0:
        return False
    return True


def slice_gctx_columns_http_range(
    gctx_url_or_path: str | Path,
    target_sig_ids: Sequence[str],
    *,
    fallback_sig_ids: Mapping[str, str] | None = None,
    fail_if_empty: bool = True,
    filesystem: Any | None = None,
    block_size: int = 2**20,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Byte-range slice only `target_sig_ids` from an uncompressed HDF5/GCTX via `fsspec` + `h5py`.

    For Broad/Clue.io S3 `LINCS2020/level5/level5_beta_trt_cp_n720216x12328.gctx` (35.5 GB),
    this transfers only the HDF5 metadata index + the requested 361 HCC15 signatures (~18 MB).
    When an exact `sig_id` is absent from `0/META/COL/id` (e.g. GEO `GSE92742` 3-part IDs vs
    `LINCS2020` 2-part `<plate>:<well>` IDs), checks `fallback_sig_ids[sig_id]` while keeping
    the caller's `sig_id` in `matched_sig_ids` for metadata alignment.

    Returns:
        `(matrix_sigs_by_genes, matched_sig_ids, row_gene_ids)` with dtype `float32`.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required for GCTX HDF5 range slicing. Install with `pip install -e '.[bio]'`."
        ) from exc

    target_str = str(gctx_url_or_path)
    is_remote = target_str.startswith(("http://", "https://", "s3://"))

    if filesystem is not None:
        file_ctx = filesystem.open(target_str, "rb")
    elif is_remote:
        try:
            import fsspec
        except ImportError as exc:
            raise ImportError(
                "fsspec + aiohttp are required for HTTP byte-range slicing. "
                "Install with `pip install -e '.[bio]'`."
            ) from exc
        fs = fsspec.filesystem("https", block_size=block_size)
        file_ctx = fs.open(target_str, "rb")
    else:
        file_ctx = open(target_str, "rb")

    with file_ctx as raw_handle:
        with h5py.File(raw_handle, "r") as h5:
            col_ids = _decode_hdf5_strings(h5["0/META/COL/id"][:])
            row_ids = _decode_hdf5_strings(h5["0/META/ROW/id"][:])
            dset = h5["0/DATA/0/matrix"]

            col_lookup = {cid: i for i, cid in enumerate(col_ids)}
            matched_pairs: list[tuple[int, str]] = []
            seen_requested: set[str] = set()
            seen_col_indices: set[int] = set()
            for sid in target_sig_ids:
                sid_s = str(sid).strip()
                if not sid_s or sid_s in seen_requested:
                    continue
                seen_requested.add(sid_s)
                col_idx = col_lookup.get(sid_s)
                if col_idx is None and fallback_sig_ids is not None:
                    alt = str(fallback_sig_ids.get(sid_s, "")).strip()
                    if alt:
                        col_idx = col_lookup.get(alt)
                if col_idx is not None and col_idx not in seen_col_indices:
                    matched_pairs.append((col_idx, sid_s))
                    seen_col_indices.add(col_idx)

            if not matched_pairs:
                if fail_if_empty and len(seen_requested) > 0:
                    req_sample = [str(s).strip() for s in target_sig_ids[:3]]
                    fb_sample = (
                        [fallback_sig_ids.get(s) for s in req_sample]
                        if fallback_sig_ids is not None
                        else []
                    )
                    col_sample = col_ids[:3]
                    raise ValueError(
                        f"Matched 0/{len(seen_requested)} requested sig_ids in GCTX {target_str!r}. "
                        f"Requested sample={req_sample!r}, fallback sample={fb_sample!r}, "
                        f"GCTX 0/META/COL/id sample={col_sample!r}. "
                        "Verify sig_info schema matches the GCTX column ID format "
                        "(e.g. pass fallback_sig_ids for GEO GSE92742 -> LINCS2020 plate:well mapping)."
                    )
                return (
                    np.zeros((0, len(row_ids)), dtype=np.float32),
                    [],
                    row_ids,
                )

            # h5py fancy indexing requires strictly ascending indices
            order_by_idx = sorted(range(len(matched_pairs)), key=lambda k: matched_pairs[k][0])
            sorted_col_indices = [matched_pairs[k][0] for k in order_by_idx]

            # Broad GCTX stores HDF5 matrix as (n_cols, n_rows); handle (n_rows, n_cols) too
            n_cols, n_rows = len(col_ids), len(row_ids)
            if dset.shape == (n_cols, n_rows):
                sliced = np.asarray(dset[sorted_col_indices, :], dtype=np.float32)
            elif dset.shape == (n_rows, n_cols):
                sliced = np.asarray(dset[:, sorted_col_indices], dtype=np.float32).T
            else:
                raise ValueError(
                    f"Unexpected GCTX matrix shape {dset.shape} for {n_cols} cols x {n_rows} rows."
                )

            # Restore caller's requested signature ordering
            inv_order = np.empty(len(order_by_idx), dtype=np.int64)
            for pos, orig_k in enumerate(order_by_idx):
                inv_order[orig_k] = pos
            ordered_matrix = sliced[inv_order]
            matched_sig_ids = [sid for _, sid in matched_pairs]
            return ordered_matrix, matched_sig_ids, row_ids


def align_l1000_matrix_to_canonical(
    raw_matrix: np.ndarray,
    row_gene_ids: Sequence[str],
    l1000_id_to_target: dict[str, int],
    n_target_genes: int,
) -> np.ndarray:
    """Project `(n_sigs, n_l1000_genes)` Level-5 MODZ matrix onto `(n_sigs, n_target_genes)`."""
    n_sigs = raw_matrix.shape[0]
    aligned = np.zeros((n_sigs, n_target_genes), dtype=np.float32)
    counts = np.zeros(n_target_genes, dtype=np.int32)

    for src_col, raw_gid in enumerate(row_gene_ids):
        gid = str(raw_gid).strip()
        if gid.endswith(".0"):
            gid = gid[:-2]
        t_idx = l1000_id_to_target.get(gid)
        if t_idx is None:
            continue
        aligned[:, t_idx] += raw_matrix[:, src_col]
        counts[t_idx] += 1

    multi = counts > 1
    if np.any(multi):
        aligned[:, multi] /= counts[multi][None, :]
    return aligned


def save_l1000_hcc15_audit_bundle(bundle: L1000HCC15AuditBundle, path: str | Path) -> Path:
    """Atomically write the quarantined HCC15 L1000 bundle as `.npz` + sidecar JSON metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "quarantined_audit_arm": True,
        "cell_id": bundle.cell_id,
        "cellosaurus_id": L1000_HCC15_CELLOSAURUS_ID,
        "source_gctx_url": bundle.source_gctx_url,
        "genes": bundle.genes,
        "sig_ids": bundle.sig_ids,
        "pert_ids": bundle.pert_ids,
        "pert_inames": bundle.pert_inames,
        "pert_doses": bundle.pert_doses,
        "pert_times": bundle.pert_times,
        "ctl_vehicle_sig_ids": bundle.ctl_vehicle_sig_ids,
        "n_landmark_mapped": int(bundle.n_landmark_mapped),
        "n_total_mapped": int(bundle.n_total_mapped),
    }

    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), suffix=".npz")
    os.close(fd)
    try:
        np.savez_compressed(
            tmp_name,
            modz_matrix=bundle.modz_matrix.astype(np.float32),
            landmark_mask=bundle.landmark_mask.astype(bool),
            measured_mask=bundle.measured_mask.astype(bool),
            metadata_json=np.array(json.dumps(meta)),
        )
        os.replace(tmp_name, out_path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)

    meta_path = out_path.with_suffix(".meta.json")
    fd_m, tmp_meta = tempfile.mkstemp(dir=str(out_path.parent), suffix=".json")
    os.close(fd_m)
    try:
        summary_meta = {k: v for k, v in meta.items() if k != "genes"}
        summary_meta["n_genes"] = len(bundle.genes)
        summary_meta["n_trt_cp_sigs"] = len(bundle.sig_ids)
        summary_meta["n_ctl_vehicle_sigs"] = len(bundle.ctl_vehicle_sig_ids)
        Path(tmp_meta).write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
    finally:
        if os.path.exists(tmp_meta):
            os.remove(tmp_meta)

    return out_path


def load_l1000_hcc15_audit_bundle(path: str | Path) -> L1000HCC15AuditBundle:
    """Load a cached quarantined HCC15 L1000 audit bundle from disk."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        return L1000HCC15AuditBundle(
            genes=list(meta["genes"]),
            sig_ids=list(meta["sig_ids"]),
            pert_ids=list(meta["pert_ids"]),
            pert_inames=list(meta["pert_inames"]),
            pert_doses=list(meta["pert_doses"]),
            pert_times=list(meta["pert_times"]),
            ctl_vehicle_sig_ids=list(meta["ctl_vehicle_sig_ids"]),
            modz_matrix=np.asarray(data["modz_matrix"], dtype=np.float32),
            landmark_mask=np.asarray(data["landmark_mask"], dtype=bool),
            measured_mask=np.asarray(data["measured_mask"], dtype=bool),
            n_landmark_mapped=int(meta["n_landmark_mapped"]),
            n_total_mapped=int(meta["n_total_mapped"]),
            cell_id=str(meta.get("cell_id", L1000_HCC15_CELL_ID)),
            quarantined_audit_arm=bool(meta.get("quarantined_audit_arm", True)),
            source_gctx_url=str(meta.get("source_gctx_url", CLUE_S3_LINCS2020_URLS["level5_trt_cp_gctx"])),
        )


def _read_tsv_auto(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", errors="replace") as handle:
        return pd.read_csv(handle, sep="\t", dtype=str, keep_default_na=False)


def build_l1000_hcc15_audit_bundle(
    *,
    sig_info_path: str | Path,
    gene_info_path: str | Path,
    gctx_url_or_path: str | Path = CLUE_S3_LINCS2020_URLS["level5_trt_cp_gctx"],
    target_genes: Sequence[str],
    annotation_index: GeneAnnotationIndex | None = None,
    cache_path: str | Path | None = None,
    filesystem: Any | None = None,
    force: bool = False,
) -> L1000HCC15AuditBundle:
    """Build (or resume from cache) the quarantined `GSE92742` `HCC15` L1000 audit bundle.

    Automatically invalidates and rebuilds an existing cached `.npz` if it contains 0 signatures
    or does not match `target_genes` (e.g. a broken cache produced before the GEO -> LINCS2020
    `<plate>:<well>` `sig_id` mapping fix), even when `force=False`.
    """
    if cache_path is not None and not force and Path(cache_path).is_file():
        try:
            cached = load_l1000_hcc15_audit_bundle(cache_path)
            if _is_valid_cached_l1000_bundle(cached, target_genes):
                return cached
            print(
                f"[l1000] Cached bundle at {cache_path} is empty or mismatched "
                f"(n_sigs={len(cached.sig_ids)}, shape={cached.modz_matrix.shape}, "
                f"n_genes={len(cached.genes)} vs expected {len(target_genes)}); "
                "automatically invalidating and rebuilding.",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[l1000] Failed to load cached bundle at {cache_path} ({exc}); rebuilding.",
                flush=True,
            )

    sig_df = _read_tsv_auto(sig_info_path)
    gene_df = _read_tsv_auto(gene_info_path)

    trt_cp_df, ctl_df, _ = filter_hcc15_sig_info(sig_df)
    l1000_map, landmark_mask, measured_mask, gene_stats = map_l1000_genes_to_canonical(
        gene_df, target_genes=target_genes, annotation_index=annotation_index
    )

    sig_col = "sig_id"
    requested_sigs = trt_cp_df[sig_col].astype(str).tolist()
    if not requested_sigs:
        raise ValueError(f"No HCC15 trt_cp signatures found in {sig_info_path!r}.")

    fallback_sig_ids = build_lincs2020_fallback_sig_id_map(trt_cp_df)
    raw_mat, matched_sigs, row_gene_ids = slice_gctx_columns_http_range(
        gctx_url_or_path,
        target_sig_ids=requested_sigs,
        fallback_sig_ids=fallback_sig_ids or None,
        fail_if_empty=True,
        filesystem=filesystem,
    )
    if not matched_sigs or raw_mat.shape[0] == 0:
        raise ValueError(
            f"Refusing to build empty L1000HCC15AuditBundle: matched 0/{len(requested_sigs)} "
            f"HCC15 signatures from {gctx_url_or_path!r}."
        )

    aligned_mat = align_l1000_matrix_to_canonical(
        raw_mat,
        row_gene_ids=row_gene_ids,
        l1000_id_to_target=l1000_map,
        n_target_genes=len(target_genes),
    )

    sig_meta = trt_cp_df.drop_duplicates(subset=[sig_col]).set_index(sig_col)
    iname_col = "pert_iname" if "pert_iname" in trt_cp_df.columns else "cmap_name"
    dose_col = "pert_idose" if "pert_idose" in trt_cp_df.columns else "pert_dose"
    time_col = "pert_itime" if "pert_itime" in trt_cp_df.columns else "pert_time"

    def _col_vals(col_name: str) -> list[str]:
        if col_name not in sig_meta.columns:
            return [""] * len(matched_sigs)
        return [str(sig_meta.loc[s, col_name]) for s in matched_sigs]

    bundle = L1000HCC15AuditBundle(
        genes=[str(g).strip().upper() for g in target_genes],
        sig_ids=matched_sigs,
        pert_ids=_col_vals("pert_id"),
        pert_inames=_col_vals(iname_col),
        pert_doses=_col_vals(dose_col),
        pert_times=_col_vals(time_col),
        ctl_vehicle_sig_ids=ctl_df[sig_col].astype(str).tolist() if sig_col in ctl_df.columns else [],
        modz_matrix=aligned_mat,
        landmark_mask=landmark_mask,
        measured_mask=measured_mask,
        n_landmark_mapped=gene_stats["n_landmark_mapped"],
        n_total_mapped=gene_stats["n_total_mapped"],
        cell_id=L1000_HCC15_CELL_ID,
        quarantined_audit_arm=True,
        source_gctx_url=str(gctx_url_or_path),
    )

    if cache_path is not None:
        save_l1000_hcc15_audit_bundle(bundle, cache_path)
    return bundle
