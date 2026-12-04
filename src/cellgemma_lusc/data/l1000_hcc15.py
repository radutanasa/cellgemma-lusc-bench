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
from typing import Any, Sequence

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
    "siginfo": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/siginfo_beta.txt",
    "geneinfo": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/geneinfo_beta.txt",
    "cellinfo": "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/cellinfo_beta.txt",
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


def slice_gctx_columns_http_range(
    gctx_url_or_path: str | Path,
    target_sig_ids: Sequence[str],
    *,
    filesystem: Any | None = None,
    block_size: int = 2**20,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Byte-range slice only `target_sig_ids` from an uncompressed HDF5/GCTX via `fsspec` + `h5py`.

    For Broad/Clue.io S3 `LINCS2020/level5/level5_beta_trt_cp_n720216x12328.gctx` (35.5 GB),
    this transfers only the HDF5 metadata index + the requested 362 HCC15 signatures (~18 MB).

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
            seen: set[str] = set()
            for sid in target_sig_ids:
                sid_s = str(sid).strip()
                if sid_s in col_lookup and sid_s not in seen:
                    matched_pairs.append((col_lookup[sid_s], sid_s))
                    seen.add(sid_s)

            if not matched_pairs:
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
    """Build (or resume from cache) the quarantined `GSE92742` `HCC15` L1000 audit bundle."""
    if cache_path is not None and not force and Path(cache_path).is_file():
        return load_l1000_hcc15_audit_bundle(cache_path)

    sig_df = _read_tsv_auto(sig_info_path)
    gene_df = _read_tsv_auto(gene_info_path)

    trt_cp_df, ctl_df, _ = filter_hcc15_sig_info(sig_df)
    l1000_map, landmark_mask, measured_mask, gene_stats = map_l1000_genes_to_canonical(
        gene_df, target_genes=target_genes, annotation_index=annotation_index
    )

    sig_col = "sig_id"
    requested_sigs = trt_cp_df[sig_col].astype(str).tolist()
    raw_mat, matched_sigs, row_gene_ids = slice_gctx_columns_http_range(
        gctx_url_or_path,
        target_sig_ids=requested_sigs,
        filesystem=filesystem,
    )

    aligned_mat = align_l1000_matrix_to_canonical(
        raw_mat,
        row_gene_ids=row_gene_ids,
        l1000_id_to_target=l1000_map,
        n_target_genes=len(target_genes),
    )

    sig_meta = trt_cp_df.set_index(sig_col)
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
