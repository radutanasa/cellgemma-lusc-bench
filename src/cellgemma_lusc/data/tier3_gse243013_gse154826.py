"""Tier 3 clinical loaders for GSE243013 (Liu et al., Cell 2025) and GSE154826 (Leader et al., Cancer Cell 2021)."""

from __future__ import annotations

import gzip
import io
import re
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TextIO

import numpy as np
import pandas as pd
from scipy import sparse as sp

from cellgemma_lusc.data.tier3_common import (
    TIER3_MICRO_PSEUDOBULK_CELLS,
    TIER3_TARGET_SUM,
    Tier3CohortBundle,
    Tier3ContrastRecord,
    build_micro_pseudobulks,
    deduplicate_gene_symbols,
    download_ftp_file,
    normalize_cellgemma_log1p,
)

COHORT_ID = "GSE243013_vs_GSE154826"
CORE_IMMUNE_COMPARTMENTS: tuple[str, ...] = ("t_nk", "b_plasma", "myeloid")
_MTX_CHUNK_BYTES, _CSR_FLUSH_NNZ = 16 * 1024 * 1024, 25_000_000
_NO_VALS = frozenset({"", "no", "none", "na", "n/a", "nan", "null", "unknown", "0", "false", "-"})
_TARGETED_KW = ("apatinib", "bevacizumab", "endostar", "anlotinib", "target", "anti_angio", "anti-angio", "vegf", "tki")
_PD1_KW = ("pd1", "pd-1", "pd_1", "tislelizumab", "pembrolizumab", "camrelizumab", "sintilimab", "nivolumab", "toripalimab", "immuno", "ici")
_CHEMO_KW = ("chemo", "platin", "paclitaxel", "abraxane", "gemcitabine", "docetaxel", "pemetrexed", "vinorelbine")
_NON_RNA_RE = re.compile(r"(?:^(?:adt|hto|hashtag|totalseq)[_-]|[_-](?:totalseq|adt|hto|ab)$)", re.IGNORECASE)
_BC_RE = re.compile(r"([ACGTN]{12,}(?:-\d+)?)$", re.IGNORECASE)
_TRIPLET_KEYS = (("barcodes.tsv.gz", "barcodes.tsv"), ("features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv"), ("matrix.mtx.gz", "matrix.mtx"))

_G24 = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243013/suppl/"
GSE243013_FTP_URLS: dict[str, str] = {
    "counts_mtx": f"{_G24}GSE243013_NSCLC_immune_scRNA_counts.mtx.gz",
    "metadata_csv": f"{_G24}GSE243013_NSCLC_immune_scRNA_metadata.csv.gz",
    "barcodes_csv": f"{_G24}GSE243013_barcodes.csv.gz",
    "genes_csv": f"{_G24}GSE243013_genes.csv.gz",
}
GSE243013_EXCLUDED_NONSTANDARD_LUSC_SAMPLES: frozenset[str] = frozenset(
    "P1 P124 P131 P146 P192 P2 P224 P249 P257 P26 P271 P276 P281 P287 P290 P3 P303 P32 P377 P45 P46 P488 P524 P6 P62 P63 P68 P9 P92".split()
)
GSE154826_ANNOTATION_URLS: dict[str, str] = {
    "cell_metadata_csv": "https://raw.githubusercontent.com/effiken/Leader_et_al/master/input_tables/cell_metadata.csv",
    "annots_list_csv": "https://raw.githubusercontent.com/effiken/Leader_et_al/master/input_tables/annots_list.csv",
    "table_s1_csv": "https://raw.githubusercontent.com/effiken/Leader_et_al/master/input_tables/table_s1_sample_table.csv",
    "sample_annots_csv": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE154nnn/GSE154826/suppl/GSE154826_sample_annots.csv.gz",
}


class GSE154826BatchSpec(NamedTuple):
    """Audited 10x 3' V2 primary LUSC tumor batch metadata for GSE154826."""

    patient_id: str
    sample_id: str
    amp_batch_id: str
    hto: str
    size_mib: float
    in_balanced: bool
    url: str


_G15 = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE154nnn/GSE154826/suppl/GSE154826_amp_batch_ID_"
GSE154826_LUSC_BATCHES: tuple[GSE154826BatchSpec, ...] = tuple(
    GSE154826BatchSpec(p, s, b, h, sz, bal, f"{_G15}{b}.tar.gz")
    for p, s, b, h, sz, bal in (
        ("377", "315", "6", "NA", 12.689, True), ("522", "340", "31", "NA", 35.515, True), ("584", "52", "51", "1", 30.719, True),
        ("584", "53", "52", "1", 31.070, True), ("706", "448", "342", "1,2", 108.634, True), ("706", "452", "343", "1,2", 108.584, False),
        ("706", "456", "344", "1,2", 107.578, False), ("706", "460", "345", "1,2", 103.178, False), ("706", "464", "346", "1,2", 110.002, False),
        ("706", "468", "347", "1,2", 107.471, False), ("706", "472", "348", "1,2", 111.624, False), ("714", "398", "292", "NA", 19.293, True),
    )
)


def get_gse154826_batches(mode: str = "balanced") -> tuple[GSE154826BatchSpec, ...]:
    """Return audited GSE154826 LUSC batches (`balanced`: 6 / 238 MiB; `full`: 12 / 886 MiB)."""
    if mode in ("balanced", "full"):
        return tuple(b for b in GSE154826_LUSC_BATCHES if mode == "full" or b.in_balanced)
    raise ValueError(f"Unsupported gse154826_mode={mode!r}; expected 'balanced' or 'full'.")


def _find_col(columns: Sequence[str], exact: Sequence[str], subs: Sequence[str] = ()) -> str | None:
    nmap = {re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_"): str(c) for c in columns}
    return next((nmap[c] for c in exact if c in nmap), next((o for s in subs for n, o in nmap.items() if s in n), None))


def _str_val(value: Any) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def _map_compartment(label: Any) -> str:
    s = _str_val(label).lower()
    if not s or s in ("nan", "na", "unknown") or any(k in s for k in ("mast", "epi", "endo", "fibro", "doublet", "stroma", "tumor", "malignant", "rbc")):
        return "other"
    if s in ("t", "nk", "t/nk", "t_nk", "t cell", "nk cell", "t/nk cell") or any(k in s for k in ("t/nk", "t_nk", "t cell", "nk cell", "cd4", "cd8", "treg", "ilc")):
        return "t_nk"
    if s in ("b", "plasma", "b cell", "b/plasma", "b_plasma", "b&plasma") or any(k in s for k in ("b cell", "b_plasma", "b/plasma", "b&plasma", "plasma")):
        return "b_plasma"
    return "myeloid" if (s in ("mnp", "myeloid", "myeloid cell", "pdc") or any(k in s for k in ("myeloid", "mnp", "macroph", "monocyt", "dc", "dendrit", "momac"))) else "other"


def parse_gse243013_metadata(meta_path: Path) -> pd.DataFrame:
    """Parse GSE243013 metadata, fix `'unknowm'`, map immune compartments, and tag LUSC arms."""
    df = pd.read_csv(Path(meta_path), low_memory=False)
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype("string").str.replace(r"(?i)\bunknowm\b", "unknown", regex=True)
    df["cell_row_idx"] = np.arange(len(df), dtype=np.int64)
    cols = list(df.columns)
    bc_col = _find_col(cols, ("cell_id", "cellid", "barcode", "cell", "cell_barcode", "cellbarcode", "unnamed_0"))
    pat_col = _find_col(cols, ("patient_id", "patientid", "sample_id", "sampleid", "patient", "sample", "orig_ident", "donor_id"))
    hist_col = _find_col(cols, ("cancer_type", "histology", "pathology", "pathological_type", "tumor_type", "subtype", "disease"), ("histol", "cancer_type", "pathol"))
    lin_col = _find_col(cols, ("major_cell_type", "cell_type_major", "major_lineage", "celltype_major", "cell_type", "celltype", "lineage"), ("major_cell", "cell_type", "lineage"))
    resp_col = _find_col(cols, ("pathological_response", "pathologic_response", "response_label", "response", "mpr_status"), ("patholog", "response"))
    pd1_col = _find_col(cols, ("anti_pd1_therapy", "anti_pd1", "anti_pd_1", "pd1_antibody", "pd1", "immunotherapy", "anti_pd1_agent"), ("anti_pd1", "anti_pd_1", "pd1", "immunother"))
    chemo_col = _find_col(cols, ("chemotherapy", "chemo", "chemo_regimen", "chemo_backbone"), ("chemo",))
    tgt_col = _find_col(cols, ("targeted_therapy", "target_therapy", "targeted", "anti_angiogenesis", "anti_angiogenic"), ("target", "angio"))
    reg_col = _find_col(cols, ("treatment", "treatment_arm", "regimen", "therapy", "therapy_type", "treatment_type", "treatment_regimen"))
    if not (pat_col and hist_col and lin_col):
        raise ValueError(
            f"Missing required GSE243013 columns (patient={pat_col}, hist={hist_col}, lineage={lin_col}; "
            f"available_columns={cols})."
        )
    sub = df.loc[df[hist_col].map(lambda v: (lo := _str_val(v).lower()) != "" and "adeno" not in lo and lo not in ("luad", "asc", "sclc", "lcnec") and ("lusc" in lo or "squamous" in lo or lo == "scc"))].copy()
    if sub.empty:
        return pd.DataFrame(columns=["cell_row_idx", "barcode", "patient_id", "compartment", "treatment_arm", "is_primary_chemo_io", "response_label"])

    def _tag(pd1: Any, chemo: Any, tgt: Any, comb: Any) -> tuple[str | None, bool]:
        joined = " ".join(_str_val(v).lower() for v in (pd1, chemo, tgt, comb))
        if "placebo" in joined or "blind" in joined or any(k in joined for k in _TARGETED_KW) or _str_val(tgt).lower() not in _NO_VALS:
            return None, False
        c = _str_val(comb).lower()
        has_pd1 = _str_val(pd1).lower() not in _NO_VALS if pd1 is not None else (any(k in c for k in _PD1_KW) and not any(n in c for n in ("no_anti", "no anti", "without anti", "chemo_only", "chemo only")))
        has_ch = _str_val(chemo).lower() not in _NO_VALS if chemo is not None else (any(k in c for k in _CHEMO_KW) and not any(n in c for n in ("no_chemo", "no chemo", "monotherapy")))
        return ("anti_pd1_chemo", True) if (has_pd1 and has_ch) else (("chemo_only", False) if has_ch else (None, False))

    n = len(sub)
    tags = [_tag(p, c, t, r) for p, c, t, r in zip(sub[pd1_col].tolist() if pd1_col else [None] * n, sub[chemo_col].tolist() if chemo_col else [None] * n, sub[tgt_col].tolist() if tgt_col else [None] * n, sub[reg_col].tolist() if reg_col else [None] * n)]
    sub["treatment_arm"], sub["is_primary_chemo_io"] = [t[0] for t in tags], [t[1] for t in tags]
    sub = sub.loc[sub["treatment_arm"].notna()].copy()
    sub["barcode"] = sub[bc_col].astype(str).str.strip() if bc_col else sub["cell_row_idx"].astype(str)
    sub["patient_id"], sub["compartment"] = sub[pat_col].astype(str).str.strip(), sub[lin_col].map(_map_compartment)
    rmap = {"pcr": "pCR", "mpr (pcr)": "pCR", "pcr (mpr)": "pCR", "mpr": "MPR", "non-mpr": "non-MPR", "non_mpr": "non-MPR", "non mpr": "non-MPR", "nmpr": "non-MPR"}
    sub["response_label"] = sub[resp_col].map(lambda v: rmap.get(lo := _str_val(v).lower().replace("unknowm", "unknown"), "unknown" if lo in _NO_VALS else _str_val(v))) if resp_col else "unknown"
    return sub.reset_index(drop=True)


def _open_text(path: Path) -> TextIO:
    with path.open("rb") as probe:
        is_gz = probe.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt", encoding="ascii", errors="ignore") if is_gz else path.open("r", encoding="ascii", errors="ignore")


def _stream_mtx_text(
    handle: TextIO, *, row_keep_map: Mapping[int, int] | np.ndarray | None = None, col_keep_map: np.ndarray | None = None,
    out_n_rows: int | None = None, out_n_cols: int | None = None, swap_axes: bool = False, expected_n_cols: int | None = None,
) -> sp.csr_matrix:
    """Stream Matrix Market coordinate entries in chunked numpy arrays into float32 CSR (never mmread)."""
    header = handle.readline().strip()
    tokens = header.lower().split()
    if not header.startswith("%%MatrixMarket") or "coordinate" not in tokens:
        raise ValueError(f"Unsupported Matrix Market header: {header!r}")
    is_pat, nf = "pattern" in tokens, (2 if "pattern" in tokens else 3)
    dims = next((ln.strip() for ln in handle if ln.strip() and not ln.lstrip().startswith("%")), "")
    if not dims:
        raise ValueError("Missing Matrix Market dimension line.")
    nr_mtx, nc_mtx = (int(tok) for tok in dims.split()[:2])
    if expected_n_cols is not None and nc_mtx != expected_n_cols:
        raise ValueError(f"Matrix Market ncols={nc_mtx} != expected {expected_n_cols}.")
    if isinstance(row_keep_map, Mapping):
        rmap = np.full(nr_mtx, -1, dtype=np.int32)
        for k, v in row_keep_map.items():
            if k < nr_mtx:
                rmap[k] = v
        out_r = (max(row_keep_map.values()) + 1) if row_keep_map else 0
    else:
        rmap, out_r = row_keep_map, (nr_mtx if out_n_rows is None else out_n_rows)
    out_c = nc_mtx if out_n_cols is None else out_n_cols
    if out_r == 0 or out_c == 0:
        return sp.csr_matrix((out_r, out_c), dtype=np.float32)

    buf_r, buf_c, buf_v, buf_nnz, csr_acc = [], [], [], 0, None

    def _flush() -> None:
        nonlocal buf_nnz, csr_acc
        if buf_r:
            chunk = sp.coo_matrix((np.concatenate(buf_v), (np.concatenate(buf_r), np.concatenate(buf_c))), shape=(out_r, out_c), dtype=np.float32).tocsr()
            buf_r[:], buf_c[:], buf_v[:], buf_nnz = [], [], [], 0
            csr_acc = chunk if csr_acc is None else (csr_acc + chunk).tocsr()

    while lines := handle.readlines(_MTX_CHUNK_BYTES):
        raw = "".join(lines)
        arr = np.fromstring("".join(ln for ln in lines if ln.strip() and not ln.lstrip().startswith("%")) if "%" in raw else raw, sep=" ", dtype=np.float64)
        if arr.size == 0:
            continue
        if arr.size % nf != 0:
            raise ValueError(f"Malformed Matrix Market chunk ({arr.size} tokens, expected multiple of {nf}).")
        tri = arr.reshape(-1, nf)
        r0, c0 = tri[:, 0].astype(np.int32) - 1, tri[:, 1].astype(np.int32) - 1
        ok = (r0 >= 0) & (r0 < nr_mtx) & (c0 >= 0) & (c0 < nc_mtx)
        mr = np.where(ok, rmap[np.clip(r0, 0, nr_mtx - 1)], -1) if rmap is not None else r0
        mc = np.where(ok, col_keep_map[np.clip(c0, 0, nc_mtx - 1)], -1) if col_keep_map is not None else c0
        ok &= (mr >= 0) & (mc >= 0)
        if not np.any(ok):
            continue
        kr, kc = mr[ok].astype(np.int32, copy=False), mc[ok].astype(np.int32, copy=False)
        buf_r.append(kc if swap_axes else kr)
        buf_c.append(kr if swap_axes else kc)
        buf_v.append(np.ones(kr.size, dtype=np.float32) if is_pat else tri[ok, 2].astype(np.float32))
        buf_nnz += int(kr.size)
        if buf_nnz >= _CSR_FLUSH_NNZ:
            _flush()
    _flush()
    return sp.csr_matrix((out_r, out_c), dtype=np.float32) if csr_acc is None else csr_acc


def stream_gse243013_transposed_mtx_gz(
    mtx_gz_path: Path, keep_cell_row_indices: Mapping[int, int] | Sequence[int], *, n_genes: int | None = None,
) -> sp.csr_matrix:
    """Stream transposed GSE243013 `.mtx.gz` (cells x genes), retaining only remapped cell rows."""
    keep_map = {int(k): int(v) for k, v in keep_cell_row_indices.items()} if isinstance(keep_cell_row_indices, Mapping) else {}
    if not isinstance(keep_cell_row_indices, Mapping):
        for orig in keep_cell_row_indices:
            keep_map.setdefault(int(orig), len(keep_map))
    if any(k < 0 or v < 0 for k, v in keep_map.items()):
        raise ValueError("keep_cell_row_indices keys and target indices must be non-negative.")
    with _open_text(Path(mtx_gz_path)) as handle:
        return _stream_mtx_text(handle, row_keep_map=keep_map, expected_n_cols=n_genes)


def _is_rna(ftype: str | None, fid: str, fname: str) -> bool:
    return ftype.strip().lower() == "gene expression" if (ftype is not None and ftype.strip()) else not (_NON_RNA_RE.search(fid) or _NON_RNA_RE.search(fname))


def _strip_bc(bc: str) -> str:
    s = str(bc).strip()
    if "_" not in s and ":" not in s:
        base = s.rsplit("-", 1)[0] if ("-" in s and s.rsplit("-", 1)[1].isdigit()) else s
        return base.upper()
    m = _BC_RE.search(s)
    return re.sub(r"-\d+$", "", m.group(1) if m else s.rsplit("_", 1)[-1].rsplit(":", 1)[-1]).upper()


def _filter_barcodes(barcodes: Sequence[str], valid_barcodes: set[str] | None) -> list[int]:
    if valid_barcodes is None:
        return list(range(len(barcodes)))
    exact = {str(b).strip() for b in valid_barcodes}
    kept = [i for i, b in enumerate(barcodes) if str(b).strip() in exact]
    if kept:
        return kept
    stripped_valid = {_strip_bc(v) for v in valid_barcodes}
    return [i for i, b in enumerate(barcodes) if _strip_bc(b) in stripped_valid]


def _match_triplet_entry(entries: Mapping[str, Any], candidates: Sequence[str]) -> Any | None:
    """Match a 10x triplet file by exact filename first, then suffix (e.g. `*_barcodes.tsv`)."""
    lower_map = {k.lower(): v for k, v in entries.items()}
    for cand in candidates:
        c_low = cand.lower()
        if c_low in lower_map:
            return lower_map[c_low]
    for cand in candidates:
        c_low = cand.lower()
        for name, val in entries.items():
            n_low = name.lower()
            if n_low.endswith(f"_{c_low}") or n_low.endswith(f"-{c_low}") or n_low.endswith(f".{c_low}") or n_low.endswith(c_low):
                return val
    return None


def _load_10x_mtx(bc_fh: TextIO, ft_fh: TextIO, mx_fh: TextIO, valid_barcodes: set[str] | None) -> tuple[list[str], list[str], sp.csr_matrix]:
    all_bcs = [ln.strip().split("\t")[0] for ln in bc_fh if ln.strip()]
    rna_genes, rna_mask = [], []
    for ln in ft_fh:
        parts = ln.rstrip("\r\n").split("\t")
        if parts and parts[0]:
            fid, fname = parts[0].strip(), (parts[1].strip() if len(parts) > 1 and parts[1].strip() else parts[0].strip())
            ok = _is_rna(parts[2].strip() if len(parts) > 2 else None, fid, fname)
            rna_mask.append(ok)
            if ok:
                rna_genes.append(fname)
    kept_cells = _filter_barcodes(all_bcs, valid_barcodes)
    kept_bcs = [all_bcs[i] for i in kept_cells]
    if not kept_cells or not rna_genes:
        return kept_bcs, [], sp.csr_matrix((len(kept_bcs), 0), dtype=np.float32)
    gmap, cmap = np.full(len(rna_mask), -1, dtype=np.int32), np.full(len(all_bcs), -1, dtype=np.int32)
    gmap[np.asarray(rna_mask, dtype=bool)] = np.arange(len(rna_genes), dtype=np.int32)
    cmap[np.asarray(kept_cells, dtype=np.int32)] = np.arange(len(kept_cells), dtype=np.int32)
    counts = _stream_mtx_text(mx_fh, row_keep_map=gmap, col_keep_map=cmap, out_n_rows=len(kept_cells), out_n_cols=len(rna_genes), swap_axes=True)
    unique_genes, dedup = deduplicate_gene_symbols(rna_genes, counts, axis=1, strategy="sum")
    return kept_bcs, unique_genes, dedup


def load_gse154826_10x_batch(batch_path: Path, *, valid_barcodes: set[str] | None = None) -> tuple[list[str], list[str], sp.csr_matrix]:
    """Load GSE154826 10x `.h5`, directory, or `.tar.gz`, stripping ADT/HTO, empty droplets, & duplicates."""
    path = Path(batch_path)
    if path.is_file() and path.suffix.lower() in (".h5", ".hdf5"):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("h5py is required to read 10x .h5 batches (`pip install h5py`).") from exc

        def _dec(vals: Any) -> list[str]:
            return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in vals]

        with h5py.File(path, "r") as fh:
            grp = fh["matrix"] if "matrix" in fh else fh[next(iter(fh.keys()))]
            raw_bcs, fgrp = _dec(grp["barcodes"][:]), (grp["features"] if "features" in grp else None)
            fnames = _dec(fgrp["name"][:]) if fgrp is not None else _dec(grp["gene_names"][:])
            fids = _dec(fgrp["id"][:]) if (fgrp is not None and "id" in fgrp) else fnames
            ftypes: list[str | None] = list(_dec(fgrp["feature_type"][:])) if (fgrp is not None and "feature_type" in fgrp) else [None] * len(fnames)
            n_feat, n_cells = (int(x) for x in grp["shape"][:])
            mat = sp.csr_matrix((np.asarray(grp["data"][:], dtype=np.float32), np.asarray(grp["indices"][:], dtype=np.int32), np.asarray(grp["indptr"][:], dtype=np.int64)), shape=(n_cells, n_feat))
        rna_cols = [i for i, (ft, fi, fn) in enumerate(zip(ftypes, fids, fnames)) if _is_rna(ft, fi, fn)]
        kept_rows = _filter_barcodes(raw_bcs, valid_barcodes)
        unique_genes, dedup = deduplicate_gene_symbols([fnames[i] for i in rna_cols], mat[kept_rows, :][:, rna_cols].tocsr(), axis=1, strategy="sum")
        return [raw_bcs[i] for i in kept_rows], unique_genes, dedup

    if path.is_dir():
        files = {p.name: p for p in path.rglob("*") if p.is_file() and not p.name.startswith("._")}
        bc_p, ft_p, mx_p = (_match_triplet_entry(files, ks) for ks in _TRIPLET_KEYS)
        if not (bc_p and ft_p and mx_p):
            raise FileNotFoundError(
                f"Incomplete 10x MTX directory at {path} (found={sorted(files.keys())[:10]})"
            )
        with _open_text(bc_p) as bfh, _open_text(ft_p) as ffh, _open_text(mx_p) as mfh:
            return _load_10x_mtx(bfh, ffh, mfh, valid_barcodes)
    if path.is_file() and tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as tf:
            members = {Path(m.name).name: m for m in tf.getmembers() if m.isfile() and not Path(m.name).name.startswith("._")}
            bc_m, ft_m, mx_m = (_match_triplet_entry(members, ks) for ks in _TRIPLET_KEYS)
            if not (bc_m and ft_m and mx_m):
                raise FileNotFoundError(
                    f"Incomplete 10x MTX tarball at {path} (found={sorted(members.keys())[:10]})"
                )
            def _wrap(m: tarfile.TarInfo) -> TextIO:
                if (raw := tf.extractfile(m)) is None:
                    raise FileNotFoundError(f"Could not extract {m.name} from {path}")
                return io.TextIOWrapper(gzip.GzipFile(fileobj=raw) if m.name.endswith(".gz") else raw, encoding="ascii", errors="ignore")
            with _wrap(bc_m) as bfh, _wrap(ft_m) as ffh, _wrap(mx_m) as mfh:
                return _load_10x_mtx(bfh, ffh, mfh, valid_barcodes)
    raise FileNotFoundError(f"Unsupported or missing GSE154826 10x batch path: {path}")


def build_patient_balanced_baseline(patient_to_pseudobulks: Mapping[str, np.ndarray]) -> np.ndarray:
    """Equal-weight per-patient aggregation in linear space, returning CellGemma `log1p` baseline."""
    per_patient, n_genes = [], None
    for pid in sorted(patient_to_pseudobulks):
        arr = np.asarray(patient_to_pseudobulks[pid], dtype=np.float64)
        arr = arr.reshape(1, -1) if arr.ndim == 1 else arr
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        if n_genes is None:
            n_genes = int(arr.shape[1])
        elif arr.shape[1] != n_genes:
            raise ValueError(f"Patient {pid!r} gene dim {arr.shape[1]} != {n_genes}.")
        lin = np.expm1(np.maximum(arr, 0.0)).mean(axis=0)
        if (total := float(lin.sum())) > 0.0:
            per_patient.append(lin * (TIER3_TARGET_SUM / total))
    if not per_patient:
        raise ValueError("patient_to_pseudobulks must contain at least one non-empty patient array.")
    return normalize_cellgemma_log1p(np.mean(np.stack(per_patient, axis=0), axis=0), target_sum=TIER3_TARGET_SUM)


def _parse_gse154826_annotations(cell_meta: Path, annots_list: Path | None, batches: Sequence[GSE154826BatchSpec]) -> dict[str, dict[str, str]]:
    meta = pd.read_csv(cell_meta, low_memory=False)
    if annots_list is not None and annots_list.is_file() and _find_col(list(meta.columns), ("lineage", "major_lineage", "compartment")) is None:
        ann = pd.read_csv(annots_list, low_memory=False)
        m_cl = _find_col(list(meta.columns), ("cluster_id", "cluster", "sub_lineage", "mc", "metacell"))
        a_cl = _find_col(list(ann.columns), ("cluster", "cluster_id", "sub_lineage", "mc", "metacell"))
        if m_cl and a_cl:
            meta = meta.copy()
            ann = ann.copy()
            meta["_cluster_join_key"] = meta[m_cl].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            ann["_cluster_join_key"] = ann[a_cl].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            ann_cols = ["_cluster_join_key"] + [c for c in ann.columns if c not in meta.columns and c != "_cluster_join_key"]
            meta = meta.merge(ann[ann_cols].drop_duplicates(subset=["_cluster_join_key"]), on="_cluster_join_key", how="left")
    cols = list(meta.columns)
    bc_col = _find_col(cols, ("cell_id", "cellid", "barcode", "cell_barcode", "cell", "unnamed_0"))
    batch_col = _find_col(cols, ("amp_batch_id", "batch_id", "amp_batch", "batch"), ("amp_batch", "batch"))
    sample_col, tissue_col = _find_col(cols, ("sample_id", "sampleid", "sample"), ("sample_id",)), _find_col(cols, ("tissue", "origin", "site"), ("tissue",))
    lin_col = _find_col(cols, ("lineage", "major_lineage", "compartment", "cell_type", "sub_lineage"), ("lineage", "cell_type", "annot"))
    if not (bc_col and lin_col and (batch_col or sample_col)):
        raise ValueError(
            f"Missing GSE154826 annotation columns (bc={bc_col}, batch={batch_col}, sample={sample_col}, "
            f"lineage={lin_col}; available_columns={cols})."
        )

    sample_to_batch = {str(b.sample_id): str(b.amp_batch_id) for b in batches}
    if batch_col is not None:
        b_ser = meta[batch_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        mask = b_ser.isin({b.amp_batch_id for b in batches}).to_numpy(dtype=bool, copy=True)
        if sample_col is not None:
            allowed = {(b.amp_batch_id, b.sample_id) for b in batches}
            s_ser = meta[sample_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            mask = mask & np.asarray([p in allowed for p in zip(b_ser, s_ser)], dtype=bool)
        elif tissue_col is not None:
            mask = mask & meta[tissue_col].astype(str).str.strip().str.lower().str.contains("tumor", na=False).to_numpy(dtype=bool)
    else:
        assert sample_col is not None
        s_ser = meta[sample_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        b_ser = s_ser.map(sample_to_batch).fillna("")
        mask = s_ser.isin(sample_to_batch).to_numpy(dtype=bool, copy=True)

    out: dict[str, dict[str, str]] = {b.amp_batch_id: {} for b in batches}
    sub = meta.loc[mask]
    for bid, bc, lin in zip(b_ser.loc[mask], sub[bc_col], sub[lin_col]):
        if (comp := _map_compartment(lin)) in CORE_IMMUNE_COMPARTMENTS:
            out[bid][_strip_bc(str(bc))] = comp
    return out


def _resolve(dest: Path, url: str, *, download: bool) -> Path:
    if dest.exists():
        return dest
    if not download:
        raise FileNotFoundError(f"Missing cached file {dest} (download=False).")
    return download_ftp_file(url, dest)


def load_gse243013_gse154826_cohort(
    raw_dir: Path, *, gse154826_mode: str = "balanced", cells_per_pseudobulk: int = TIER3_MICRO_PSEUDOBULK_CELLS,
    max_pseudobulks_per_group: int = 20, seed: int = 42, download: bool = True, include_chemo_only_comparator: bool = True,
) -> Tier3CohortBundle:
    """Assemble cross-cohort Tier 3 bundle: GSE154826 untreated LUSC vs GSE243013 treated LUSC."""
    batches, g24_dir, g15_dir = get_gse154826_batches(gse154826_mode), Path(raw_dir) / "GSE243013", Path(raw_dir) / "GSE154826"
    meta_p = _resolve(g24_dir / "GSE243013_NSCLC_immune_scRNA_metadata.csv.gz", GSE243013_FTP_URLS["metadata_csv"], download=download)
    genes_p = _resolve(g24_dir / "GSE243013_genes.csv.gz", GSE243013_FTP_URLS["genes_csv"], download=download)
    mtx_p = _resolve(g24_dir / "GSE243013_NSCLC_immune_scRNA_counts.mtx.gz", GSE243013_FTP_URLS["counts_mtx"], download=download)
    g15_meta_p = _resolve(g15_dir / "cell_metadata.csv", GSE154826_ANNOTATION_URLS["cell_metadata_csv"], download=download)
    g15_ann_p = _resolve(g15_dir / "annots_list.csv", GSE154826_ANNOTATION_URLS["annots_list_csv"], download=download)

    print(f"[tier3] Loading {COHORT_ID} (gse154826_mode={gse154826_mode}, {len(batches)} baseline batches)...", flush=True)
    g24_meta = parse_gse243013_metadata(meta_p)
    g24_meta = g24_meta.loc[g24_meta["compartment"].isin(CORE_IMMUNE_COMPARTMENTS) & (include_chemo_only_comparator | g24_meta["is_primary_chemo_io"])]
    n_g24_pts = int(g24_meta["patient_id"].nunique()) if not g24_meta.empty else 0
    print(f"[tier3] GSE243013 metadata parsed: {len(g24_meta):,} LUSC immune cells across {n_g24_pts} patients.", flush=True)
    rng, max_cells, keep_map, trt_groups = np.random.default_rng(seed), int(cells_per_pseudobulk) * int(max_pseudobulks_per_group), {}, {}
    for (pid, comp), grp in g24_meta.groupby(["patient_id", "compartment"], sort=True):
        rids = grp["cell_row_idx"].to_numpy(dtype=np.int64)
        sel = rng.choice(rids, size=max_cells, replace=False) if rids.size > max_cells else rids
        trt_groups[(str(pid), str(comp))] = ([keep_map.setdefault(int(r), len(keep_map)) for r in sel.tolist()], int(rids.size), str(grp["treatment_arm"].iloc[0]), bool(grp["is_primary_chemo_io"].iloc[0]), str(grp["response_label"].iloc[0]))

    gdf = pd.read_csv(genes_p)
    if gdf.shape[1] == 1 and len(gdf) == 31830 and re.sub(r"[^a-z0-9]+", "_", str(gdf.columns[0]).strip().lower()).strip("_") not in ("gene", "genes", "gene_name", "genesymbol", "gene_symbol", "symbol", "x", "v1", "feature", "unnamed_0"):
        gdf = pd.read_csv(genes_p, header=None)
    gcol = gdf.columns[0] if gdf.shape[1] == 1 else (_find_col(list(gdf.columns), ("gene", "gene_name", "genesymbol", "gene_symbol", "symbol", "hgnc_symbol", "feature", "x")) or gdf.columns[-1])
    g24_genes_raw = [str(x).strip() for x in gdf[gcol].tolist()]
    print(f"[tier3] Streaming GSE243013 transposed MTX ({len(keep_map):,} sampled cells x {len(g24_genes_raw):,} genes)...", flush=True)
    g24_genes, g24_counts = deduplicate_gene_symbols(g24_genes_raw, stream_gse243013_transposed_mtx_gz(mtx_p, keep_map, n_genes=len(g24_genes_raw)), axis=1, strategy="sum")
    print(f"[tier3] GSE243013 CSR ready: shape={g24_counts.shape}, nnz={g24_counts.nnz:,}", flush=True)

    g15_annots = _parse_gse154826_annotations(g15_meta_p, g15_ann_p, batches)
    loaded: list[tuple[GSE154826BatchSpec, list[str], list[str], sp.csr_matrix]] = []
    for b_idx, spec in enumerate(batches, start=1):
        if not (bc_map := g15_annots.get(spec.amp_batch_id, {})):
            continue
        tar_p = g15_dir / f"GSE154826_amp_batch_ID_{spec.amp_batch_id}.tar.gz"
        bpath = next((p for p in (tar_p, g15_dir / f"GSE154826_amp_batch_ID_{spec.amp_batch_id}.h5", g15_dir / f"amp_batch_ID_{spec.amp_batch_id}") if p.exists()), None)
        bcs, genes, mat = load_gse154826_10x_batch(_resolve(tar_p, spec.url, download=download) if bpath is None else bpath, valid_barcodes=set(bc_map))
        print(f"[tier3] GSE154826 batch {b_idx}/{len(batches)} (amp_batch={spec.amp_batch_id}, pt={spec.patient_id}): {len(bcs):,} immune cells x {len(genes):,} genes", flush=True)
        if bcs and genes:
            loaded.append((spec, bcs, genes, mat))
    if not loaded:
        raise RuntimeError("No annotated GSE154826 LUSC immune cells were loaded.")

    g15_common = set.intersection(*({g.strip().upper() for g in genes} for _, _, genes, _ in loaded))
    shared_genes = [g for g in g24_genes if g.strip().upper() in g15_common]
    if not shared_genes:
        raise RuntimeError("Zero shared genes between GSE243013 and GSE154826.")
    g24_aligned = g24_counts[:, [i for i, g in enumerate(g24_genes) if g.strip().upper() in g15_common]].tocsr()

    ctrl_by_comp: dict[str, dict[str, list[sp.csr_matrix]]] = {c: {} for c in CORE_IMMUNE_COMPARTMENTS}
    for spec, bcs, genes, mat in loaded:
        g_idx = {g.strip().upper(): i for i, g in enumerate(genes)}
        aligned = mat[:, [g_idx[s.strip().upper()] for s in shared_genes]].tocsr()
        bc_map, rows_by_comp = g15_annots[spec.amp_batch_id], {c: [] for c in CORE_IMMUNE_COMPARTMENTS}
        for i, bc in enumerate(bcs):
            if (comp := bc_map.get(_strip_bc(bc))) in rows_by_comp:
                rows_by_comp[comp].append(i)
        for comp, rlist in rows_by_comp.items():
            if rlist:
                ctrl_by_comp[comp].setdefault(spec.patient_id, []).append(aligned[rlist, :])

    ctrl_baselines, ctrl_stats = {}, {}
    for comp in CORE_IMMUNE_COMPARTMENTS:
        pat_pbs, n_cells_c, n_pb_c = {}, 0, 0
        for pid, mats in sorted(ctrl_by_comp[comp].items()):
            pmat = sp.vstack(mats, format="csr") if len(mats) > 1 else mats[0].tocsr()
            pbs = build_micro_pseudobulks(pmat, cells_per_pseudobulk=cells_per_pseudobulk, max_pseudobulks=max_pseudobulks_per_group, seed=seed, target_sum=TIER3_TARGET_SUM)
            if pbs.shape[0] > 0:
                pat_pbs[pid], n_cells_c, n_pb_c = pbs, n_cells_c + int(pmat.shape[0]), n_pb_c + int(pbs.shape[0])
        if pat_pbs:
            ctrl_baselines[comp], ctrl_stats[comp] = build_patient_balanced_baseline(pat_pbs), (n_cells_c, n_pb_c, sorted(pat_pbs))

    ctrl_rows, trt_rows, delta_rows, records = [], [], [], []
    for (pid, comp), (local, n_cells_t, arm, is_prim, resp) in sorted(trt_groups.items()):
        if comp not in ctrl_baselines:
            continue
        pbs = build_micro_pseudobulks(g24_aligned[local, :], cells_per_pseudobulk=cells_per_pseudobulk, max_pseudobulks=max_pseudobulks_per_group, seed=seed, target_sum=TIER3_TARGET_SUM)
        if pbs.shape[0] == 0:
            continue
        c_vec = ctrl_baselines[comp]
        t_vec = normalize_cellgemma_log1p(np.expm1(np.maximum(pbs.astype(np.float64), 0.0)).mean(axis=0), target_sum=TIER3_TARGET_SUM)
        ctrl_rows.append(c_vec)
        trt_rows.append(t_vec)
        delta_rows.append((t_vec - c_vec).astype(np.float32))
        n_cells_c, n_pb_c, c_pids = ctrl_stats[comp]
        flags = [f for cond, f in ((n_cells_t < cells_per_pseudobulk, "low_cell_count"), (resp == "unknown", "unknown_response"), (arm == "chemo_only", "chemo_only_comparator")) if cond]
        records.append(Tier3ContrastRecord(
            contrast_id=f"{COHORT_ID}__{pid}__{comp}", cohort_id=COHORT_ID, patient_id=pid, compartment=comp,
            contrast_type="cross_cohort_unpaired_untreated_vs_post_tx", treatment_arm=arm, response_label=resp,
            platform="10x_chromium_3p_v2_vs_10x_chromium", n_cells_control=n_cells_c, n_cells_treated=n_cells_t,
            n_pseudobulks_control=n_pb_c, n_pseudobulks_treated=int(pbs.shape[0]), is_leakage_control=False,
            is_primary_chemo_io=is_prim, qc_flags=flags, notes=f"gse154826_mode={gse154826_mode}; ctrl_patients={','.join(c_pids)}",
        ))

    empty = np.zeros((0, len(shared_genes)), dtype=np.float32)
    return Tier3CohortBundle(
        cohort_id=COHORT_ID, gene_names=shared_genes,
        control_expr=np.stack(ctrl_rows, axis=0).astype(np.float32) if ctrl_rows else empty.copy(),
        treated_expr=np.stack(trt_rows, axis=0).astype(np.float32) if trt_rows else empty.copy(),
        delta_expr=np.stack(delta_rows, axis=0).astype(np.float32) if delta_rows else empty.copy(),
        records=records,
        metadata={
            "treated_cohort": "GSE243013", "treated_pmid": "40147443", "control_cohort": "GSE154826", "control_pmid": "34767762",
            "gse154826_mode": gse154826_mode, "include_chemo_only_comparator": include_chemo_only_comparator,
            "control_patients_by_compartment": {c: ctrl_stats[c][2] for c in sorted(ctrl_stats)},
            "n_primary_chemo_io_patients": len({r.patient_id for r in records if r.is_primary_chemo_io}),
            "n_chemo_only_patients": len({r.patient_id for r in records if r.treatment_arm == "chemo_only"}),
            "n_shared_genes": len(shared_genes), "cells_per_pseudobulk": cells_per_pseudobulk,
            "max_pseudobulks_per_group": max_pseudobulks_per_group, "target_sum": TIER3_TARGET_SUM, "is_leakage_control": False,
        },
    )
