"""Tier 3 clinical cohort loaders for GSE207422 (Hu et al. 2023) and GSE176021 (Caushi et al. 2021)."""

from __future__ import annotations

import gzip
import re
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import io as sp_io
from scipy import sparse as sp

from cellgemma_lusc.data import tier3_common as tc
from cellgemma_lusc.data.tier3_common import (
    TIER3_MICRO_PSEUDOBULK_CELLS,
    TIER3_TARGET_SUM,
    Tier3CohortBundle,
    Tier3ContrastRecord,
)

# --- GSE207422: Hu et al., Genome Medicine 2023 (PMID 36869384) ---
GSE207422_CITATION = "Hu et al., Genome Medicine 2023 (PMID 36869384)"
GSE207422_URLS: dict[str, str] = {
    "scrna_umi": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE207nnn/GSE207422/suppl/GSE207422_NSCLC_scRNAseq_UMI_matrix.txt.gz",
    "scrna_meta": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE207nnn/GSE207422/suppl/GSE207422_NSCLC_scRNAseq_metadata.xlsx",
    "bulk_log2tpm": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE207nnn/GSE207422/suppl/GSE207422_NSCLC_bulk_RNAseq_log2TPM.txt.gz",
    "bulk_meta": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE207nnn/GSE207422/suppl/GSE207422_NSCLC_bulk_RNAseq_metadata.xlsx",
}
_SC_KEYS = ("gsm", "sample_id", "patient_id", "sampling_time", "stage", "pd1_antibody", "chemotherapy", "pathologic_response", "residual_tumor", "recist", "expected_cells", "note")
GSE207422_LUSC_SCRNA_SAMPLES: tuple[dict[str, Any], ...] = tuple(dict(zip(_SC_KEYS, r)) for r in (
    ("GSM6287372", "BD_immune01", "P01", "Pre-treatment biopsy", "IIIA", "Toripalimab", "Carboplatin+Docetaxel", "NE", "NE", "SD", 4741, "Table S1D NMPR (0.9 residual) despite GEO 'NE'"),
    ("GSM6287374", "BD_immune03", "P03", "Post-treatment surgery", "IIIA", "Toripalimab", "Carboplatin+Gemcitabine", "MPR", "0.05", "PR", 9259, ""),
    ("GSM6287378", "BD_immune07", "P07", "Post-treatment surgery", "IIIA", "Toripalimab", "Carboplatin+Gemcitabine", "NMPR", "0.9", "SD", 9131, "Cross-assay paired with pre-Tx bulk GSM6287388"),
    ("GSM6287380", "BD_immune09", "P09", "Post-treatment surgery", "IIIA", "Sintilimab", "Carboplatin+Gemcitabine", "NMPR", "0.95", "PR", 4849, ""),
    ("GSM6287381", "BD_immune10", "P10", "Post-treatment surgery", "IIIA", "Sintilimab", "Carboplatin+Gemcitabine", "NMPR", "0.7", "PR", 6643, ""),
    ("GSM6287384", "BD_immune13", "P13", "Post-treatment surgery", "IIIA", "Sintilimab", "Carboplatin+Gemcitabine", "NMPR", "0.4", "PR", 6753, "Low residual malignant squamous content"),
    ("GSM6287385", "BD_immune14", "P14", "Post-treatment surgery", "IIIA", "Sintilimab", "Carboplatin+Gemcitabine", "MPR", "0.01", "PR", 5546, "Low residual malignant squamous content"),
))
_BK_KEYS = ("gsm", "sample_id", "patient_id", "sampling_time", "stage", "pd1_antibody_raw", "pd1_antibody", "chemotherapy", "pathologic_response", "residual_tumor")
GSE207422_LUSC_BULK_SAMPLES: tuple[dict[str, str], ...] = tuple(dict(zip(_BK_KEYS, r)) for r in (
    ("GSM6287388", "R20028573LR01", "P07", "Pre_biopsy", "IIIA", "Toripalimab", "Toripalimab", "Carboplatin+Gemcitabine", "NMPR", "0.9"),
    ("GSM6287390", "R20030544LR01", "P16", "Pre-treatment biopsy", "IIIA", "Toripalimab", "Toripalimab", "Carboplatin+Gemcitabine", "MPR (pCR)", "0"),
    ("GSM6287392", "R20035974LR01", "P18", "Pre-treatment biopsy", "IIB", "Toripalimab", "Toripalimab", "Carboplatin+Gemcitabine", "NMPR", "0.9"),
    ("GSM6287393", "R20041445LR01", "P19", "Pre-treatment biopsy", "IIIA", "Toripalimab", "Toripalimab", "Carboplatin+Gemcitabine", "MPR (pCR)", "0"),
    ("GSM6287395", "R20059498LR01", "P21", "Pre-treatment biopsy", "IIIA", "Cremlizumab", "Camrelizumab", "Carboplatin+Gemcitabine", "NMPR", "0.7"),
    ("GSM6287396", "R20059499LR01", "P22", "Pre-treatment biopsy", "IIB", "Cremlizumab", "Camrelizumab", "Carboplatin+Paclitaxel", "NMPR", "0.7"),
    ("GSM6287397", "R20059506LR01", "P23", "Pre-treatment biopsy", "IIIA", "Cremlizumab", "Camrelizumab", "Carboplatin+Gemcitabine", "NMPR", "0.2"),
    ("GSM6287401", "R20073128LR02", "P27", "Pre-treatment biopsy", "IIB", "Cremlizumab", "Camrelizumab", "Carboplatin+Gemcitabine", "MPR (pCR)", "0"),
    ("GSM6287402", "R20073704LR03", "P28", "Pre-treatment biopsy", "IIB", "Cremlizumab", "Camrelizumab", "Carboplatin+Gemcitabine", "NMPR", "0.9"),
    ("GSM6287407", "R21008707LR01", "P33", "Pre-treatment biopsy", "IIIB", "Toripalimab", "Toripalimab", "Carboplatin+Paclitaxel", "MPR", "0.05"),
    ("GSM6287408", "R21017092LR01", "P34", "Pre-treatment biopsy", "IIB", "Cremlizumab", "Camrelizumab", "Carboplatin+Gemcitabine", "NMPR", "0.9"),
    ("GSM6287409", "R21017102LR01", "P35", "Pre-treatment biopsy", "IIIA", "Toripalimab", "Toripalimab", "Carboplatin+Gemcitabine", "NMPR", "0.4"),
))
_GSE207422_COMPARTMENTS = ("whole_tme", "t_nk", "b_plasma", "myeloid", "epithelial_tumor", "stromal")
_LEGEND_RE = re.compile(r"^\s*(recist|mpr|nmpr|pcr)\s*:", re.IGNORECASE)

# --- GSE176021: Caushi et al., Nature 2021 (PMID 34290408) — Leakage Control ---
GSE176021_CITATION = "Caushi et al., Nature 2021 (PMID 34290408)"
GSE176021_LUSC_PATIENTS: tuple[str, ...] = ("MD01-005", "MD043-006", "MD043-008", "NY016-007")
GSE176021_EXCLUDED_HISTOLOGIES = "Excluded from primary LUSC: 2 Adenosquamous and 10 LUAD patients"
GSE176021_ANNOTATION_URLS: dict[str, str] = {
    "cd3_annotations": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176021/suppl/GSE176021_CD3_annotations.rds.gz",
    "cd8_annotations": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176021/suppl/GSE176021_CD8_annotations.rds.gz",
}
GSE176021_LUSC_GSMS: tuple[dict[str, Any], ...] = tuple(
    {
        "gsm": gsm, "patient_id": pid, "source": src, "title": title, "response_status": resp,
        "filename": f"{gsm}_{title}.tar.gz", "size_bytes": sz,
        "direct_ftp_url": f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:7]}nnn/{gsm}/suppl/{gsm}_{title}.tar.gz",
    }
    for gsm, pid, src, title, resp, sz in (
        ("GSM5352923", "NY016-007", "adjacent normal lung", "NY016-007_normal_1", "Non-MPR", 27846667),
        ("GSM5352924", "NY016-007", "tumor", "NY016-007_tumor_1", "Non-MPR", 45239470),
        ("GSM5352925", "NY016-007", "tumor", "NY016-007_tumor_2", "Non-MPR", 24042016),
        ("GSM5352926", "NY016-007", "tumor", "NY016-007_tumor_3", "Non-MPR", 37028790),
        ("GSM5352947", "MD043-008", "tumor", "MD043-008_tumor_1", "MPR", 9462720),
        ("GSM5352948", "MD043-008", "adjacent normal lung", "MD043-008_normal_1", "MPR", 11954824),
        ("GSM5352955", "MD01-005", "adjacent normal lung", "MD01-005_normal_1", "MPR", 13618470),
        ("GSM5352956", "MD01-005", "adjacent normal lung", "MD01-005_normal_2", "MPR", 36354625),
        ("GSM5352957", "MD01-005", "adjacent normal lung", "MD01-005_normal_3", "MPR", 38136099),
        ("GSM5352958", "MD01-005", "adjacent normal lung", "MD01-005_normal_4", "MPR", 35555142),
        ("GSM5352959", "MD01-005", "adjacent normal lung", "MD01-005_normal_5", "MPR", 40385529),
        ("GSM5352960", "MD01-005", "tumor", "MD01-005_tumor_2", "MPR", 49797812),
        ("GSM5352961", "MD01-005", "tumor", "MD01-005_tumor_3", "MPR", 43905355),
        ("GSM5352962", "MD01-005", "tumor", "MD01-005_tumor_4", "MPR", 44842709),
        ("GSM5352963", "MD01-005", "tumor", "MD01-005_tumor_5", "MPR", 49078108),
        ("GSM5352964", "MD01-005", "tumor", "MD01-005_tumor_6", "MPR", 46953119),
        ("GSM5352965", "MD01-005", "tumor", "MD01-005_tumor_7", "MPR", 47868848),
        ("GSM5352966", "MD01-005", "tumor", "MD01-005_tumor_8", "MPR", 46820588),
        ("GSM5352967", "MD01-005", "tumor", "MD01-005_tumor_9", "MPR", 42065169),
        ("GSM5352972", "MD043-006", "adjacent normal lung", "MD043-006_normal_1", "Non-MPR", 45831555),
        ("GSM5352973", "MD043-006", "tumor", "MD043-006_tumor_1", "Non-MPR", 54999642),
    )
)
_APPLEDOUBLE_MAGIC, _GZIP_MAGIC = b"\x00\x05\x16\x07", b"\x1f\x8b"


def _open_text(path: Path) -> Any:
    with path.open("rb") as fh:
        is_gz = fh.read(2) == _GZIP_MAGIC
    return gzip.open(path, "rt", encoding="utf-8") if is_gz else path.open("r", encoding="utf-8")


def _resolve_file(raw_dir: Path, cohort_id: str, filename: str, url: str, download: bool) -> Path:
    root = Path(raw_dir)
    for cand in (root / filename, root / cohort_id / filename):
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    target = (root / filename) if root.name == cohort_id else (root / cohort_id / filename)
    if not download:
        raise FileNotFoundError(f"Missing {cohort_id} file {target} and download=False.")
    return tc.download_ftp_file(url, target)


def _summarize_pbs(csr: sp.csr_matrix, cells_per_pb: int, max_pbs: int, seed: int) -> tuple[np.ndarray, int]:
    """Average micro-pseudobulks in linear space so expm1 sum matches exact 1543.00."""
    pbs = tc.build_micro_pseudobulks(csr, cells_per_pseudobulk=cells_per_pb, max_pseudobulks=max_pbs, seed=seed, target_sum=TIER3_TARGET_SUM)
    n_pb = int(pbs.shape[0])
    if n_pb <= 1:
        return (pbs[0].astype(np.float32, copy=False), 1) if n_pb == 1 else (np.zeros(csr.shape[1], dtype=np.float32), 0)
    return tc.normalize_cellgemma_log1p(np.expm1(pbs.astype(np.float64)).mean(axis=0), target_sum=TIER3_TARGET_SUM), n_pb


def _align_csr_cols(mat: sp.csr_matrix, src_genes: Sequence[str], tgt_genes: Sequence[str]) -> sp.csr_matrix:
    if list(src_genes) == list(tgt_genes):
        return mat.tocsr()
    src_map = {str(g).strip(): i for i, g in enumerate(src_genes)}
    pairs = [(src_map[g], j) for j, g in enumerate(tgt_genes) if g in src_map]
    if not pairs:
        return sp.csr_matrix((mat.shape[0], len(tgt_genes)), dtype=np.float32)
    s_idx, t_idx = zip(*pairs)
    return (mat @ sp.csr_matrix((np.ones(len(pairs), dtype=np.float32), (s_idx, t_idx)), shape=(len(src_genes), len(tgt_genes)))).tocsr()


def _fix_cremlizumab(val: Any) -> Any:
    return re.sub(r"cremlizumab", "Camrelizumab", str(val).strip(), flags=re.IGNORECASE) if pd.notna(val) else val


def parse_gse207422_clinical_xlsx(xlsx_path: Path) -> pd.DataFrame:
    """Parse Hu et al. clinical Excel metadata, stripping trailing legends and fixing Cremlizumab typo."""
    df = pd.read_excel(Path(xlsx_path), dtype=object).dropna(how="all").copy()
    if df.empty:
        return df
    mask_keep = df.apply(lambda row: bool(vals := [str(v).strip() for v in row if pd.notna(v) and str(v).strip()]) and not _LEGEND_RE.match(vals[0]), axis=1)
    df = df.loc[mask_keep].reset_index(drop=True)
    df.columns = [str(c).strip() for c in df.columns]
    cols_low = {c: c.lower() for c in df.columns}

    def _find(keys: tuple[str, ...]) -> str | None:
        return next((c for c, low in cols_low.items() if any(k in low for k in keys)), None)

    reg_col = _find(("regimen", "pd-1", "pd1", "antibody", "therapy", "treatment", "drug"))
    raw_reg = df[reg_col].astype(str).str.strip() if reg_col else pd.Series("", index=df.index)
    df["raw_regimen"] = raw_reg
    for col in df.columns:
        if col != "raw_regimen" and (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            df[col] = df[col].map(_fix_cremlizumab)
    df["regimen"] = raw_reg.map(_fix_cremlizumab)

    s_col, p_col = _find(("sample", "gsm")), _find(("patient", "case"))
    h_col, t_col = _find(("histol", "patholog", "subtype", "cancer", "type")), _find(("time", "sampling", "biopsy", "period"))
    s_vals = df[s_col].astype(str).str.strip() if s_col else pd.Series("", index=df.index)
    p_vals = df[p_col].astype(str).str.strip() if p_col else pd.Series("", index=df.index)
    known_sc = {s["sample_id"] for s in GSE207422_LUSC_SCRNA_SAMPLES} | {s["patient_id"] for s in GSE207422_LUSC_SCRNA_SAMPLES}
    known_bk = {s["sample_id"] for s in GSE207422_LUSC_BULK_SAMPLES} | {s["patient_id"] for s in GSE207422_LUSC_BULK_SAMPLES}
    is_bulk_file = "bulk" in Path(xlsx_path).name.lower()

    rt = df[t_col].astype(str).str.strip().str.lower() if t_col else pd.Series("pre" if is_bulk_file else "unknown", index=df.index)
    df["timepoint"] = np.where(rt.str.contains("pre"), "pre_treatment", np.where(rt.str.contains("post"), "post_treatment", rt))
    if h_col:
        h = df[h_col].astype(str).str.strip().str.lower()
        df["is_lusc"] = (h.str.contains("lusc") | h.str.contains("squamous")) & ~h.str.contains("adenosquamous")
    else:
        df["is_lusc"] = s_vals.isin(known_sc | known_bk) | p_vals.isin(known_sc | known_bk)
    is_sc = s_vals.str.startswith("BD_immune") | ((not is_bulk_file) & s_vals.isin(known_sc))
    is_bk = s_vals.str.match(r"^R\d+LR\d+$") | (is_bulk_file & ~is_sc)
    df["assay"] = np.where(is_sc, "scrna", np.where(is_bk, "bulk", "bulk" if is_bulk_file else "scrna"))
    df["is_lusc_scrna"] = df["is_lusc"] & (df["assay"] == "scrna")
    df["is_lusc_pre_tx_bulk"] = df["is_lusc"] & (df["assay"] == "bulk") & (df["timepoint"] == "pre_treatment")
    return df


def stream_gse207422_tsv_gz_to_csr(
    tsv_gz_path: Path, *, keep_cell_ids: set[str] | None = None
) -> tuple[list[str], list[str], sp.csr_matrix]:
    """Stream dense genes x cells TSV(.gz) directly into float32 CSR (n_cells, n_genes)."""
    with _open_text(Path(tsv_gz_path)) as fh:
        header_line, first_line = fh.readline(), fh.readline()
        if not header_line or not first_line:
            return [], [], sp.csr_matrix((0, 0), dtype=np.float32)
        header = [tok.strip().strip("\"'") for tok in header_line.rstrip("\r\n").split("\t")]
        all_cells = header if len(first_line.rstrip("\r\n").split("\t")) == len(header) + 1 else header[1:]
        sel = None if keep_cell_ids is None else [i for i, cid in enumerate(all_cells) if cid in keep_cell_ids]
        keep_idx = None if sel is None else np.asarray(sel, dtype=np.int64)
        kept_cells = all_cells if sel is None else [all_cells[i] for i in sel]
        n_total, n_kept = len(all_cells), len(kept_cells)
        gene_names, row_chunks, data_chunks, indptr = [], [], [], [0]

        def _ingest(raw_line: str) -> None:
            gene_tok, sep, rest = raw_line.rstrip("\r\n").partition("\t")
            if not sep:
                return
            gene_names.append(gene_tok.strip().strip("\"'"))
            if n_kept == 0:
                indptr.append(indptr[-1])
                return
            vals = np.fromstring(rest, sep="\t", dtype=np.float32)
            if vals.size != n_total:
                vals = np.asarray([float(x.strip().strip("\"'")) for x in rest.split("\t")], dtype=np.float32)
            if keep_idx is not None:
                vals = vals[keep_idx]
            nz = np.flatnonzero(vals)
            if nz.size > 0:
                row_chunks.append(nz.astype(np.int32, copy=False))
                data_chunks.append(vals[nz].astype(np.float32, copy=False))
            indptr.append(indptr[-1] + int(nz.size))

        _ingest(first_line)
        for line in fh:
            _ingest(line)

    n_genes = len(gene_names)
    if n_kept == 0 or n_genes == 0 or not row_chunks:
        return kept_cells, gene_names, sp.csr_matrix((n_kept, n_genes), dtype=np.float32)
    csc = sp.csc_matrix((np.concatenate(data_chunks), np.concatenate(row_chunks), np.asarray(indptr, dtype=np.int64)), shape=(n_kept, n_genes), dtype=np.float32)
    unique_genes, csr = tc.deduplicate_gene_symbols(gene_names, csc.tocsr(), axis=1, strategy="sum")
    return kept_cells, unique_genes, csr.astype(np.float32, copy=False)


def _match_gse207422_patient(cell_id: str) -> str | None:
    for s in GSE207422_LUSC_SCRNA_SAMPLES:
        for tok in (s["sample_id"], s["patient_id"], s["gsm"]):
            if cell_id == tok or cell_id.startswith((f"{tok}_", f"{tok}-", f"{tok}.", f"{tok}:")):
                return str(s["patient_id"])
    return None


def load_gse207422_cohort(
    raw_dir: Path,
    *,
    cells_per_pseudobulk: int = TIER3_MICRO_PSEUDOBULK_CELLS,
    max_pseudobulks_per_group: int = 20,
    seed: int = 42,
    download: bool = True,
    include_bulk: bool = True,
) -> Tier3CohortBundle:
    """Load GSE207422 LUSC scRNA pre-Tx (P01) vs post-Tx chemo-IO contrasts and optional bulk refs."""
    root = Path(raw_dir)
    umi_path = _resolve_file(root, "GSE207422", "GSE207422_NSCLC_scRNAseq_UMI_matrix.txt.gz", GSE207422_URLS["scrna_umi"], download)
    meta_rows = 0
    try:
        meta_rows = int(len(parse_gse207422_clinical_xlsx(_resolve_file(root, "GSE207422", "GSE207422_NSCLC_scRNAseq_metadata.xlsx", GSE207422_URLS["scrna_meta"], download))))
    except FileNotFoundError:
        pass

    print(f"[tier3] Streaming GSE207422 scRNA UMI matrix from {umi_path.name} ...", flush=True)
    with _open_text(umi_path) as fh:
        hdr = [tok.strip().strip("\"'") for tok in fh.readline().rstrip("\r\n").split("\t")]
        first = fh.readline().rstrip("\r\n").split("\t")
    header_cells = hdr if (first and len(first) == len(hdr) + 1) else hdr[1:]
    cell_ids, gene_names, counts_csr = stream_gse207422_tsv_gz_to_csr(umi_path, keep_cell_ids={c for c in header_cells if _match_gse207422_patient(c)})
    print(f"[tier3] GSE207422 LUSC scRNA loaded: {len(cell_ids):,} cells x {len(gene_names):,} genes", flush=True)
    patient_labels = np.asarray([_match_gse207422_patient(c) or "" for c in cell_ids], dtype=object)
    comp_labels = np.asarray(tc.annotate_broad_compartments(counts_csr, gene_names), dtype=object)

    ctrl_mask, ctrl_rows, trt_rows, records = patient_labels == "P01", [], [], []
    for p_idx, s in enumerate(x for x in GSE207422_LUSC_SCRNA_SAMPLES if x["patient_id"] != "P01"):
        pid, trt_mask = str(s["patient_id"]), patient_labels == s["patient_id"]
        for c_idx, comp in enumerate(_GSE207422_COMPARTMENTS):
            idx_c = np.flatnonzero(ctrl_mask if comp == "whole_tme" else (ctrl_mask & (comp_labels == comp)))
            idx_t = np.flatnonzero(trt_mask if comp == "whole_tme" else (trt_mask & (comp_labels == comp)))
            if idx_c.size == 0 or idx_t.size == 0:
                continue
            ctrl_vec, n_pb_c = _summarize_pbs(counts_csr[idx_c], cells_per_pseudobulk, max_pseudobulks_per_group, seed + p_idx * 100 + c_idx * 2)
            trt_vec, n_pb_t = _summarize_pbs(counts_csr[idx_t], cells_per_pseudobulk, max_pseudobulks_per_group, seed + p_idx * 100 + c_idx * 2 + 1)
            flags = (["p01_tb_depleted"] if comp in ("whole_tme", "t_nk", "b_plasma") else []) + (
                ["low_tumor_content"] if (pid in ("P13", "P14") and comp in ("whole_tme", "epithelial_tumor")) else []
            )
            ctrl_rows.append(ctrl_vec)
            trt_rows.append(trt_vec)
            records.append(Tier3ContrastRecord(
                contrast_id=f"GSE207422_{pid}_{comp}_pre_vs_post", cohort_id="GSE207422", patient_id=pid, compartment=comp,
                contrast_type="unpaired_pre_vs_post_chemo_io", treatment_arm=f"{s['pd1_antibody']}+{s['chemotherapy']}",
                response_label=str(s["pathologic_response"]), platform="BD_Rhapsody", n_cells_control=int(idx_c.size),
                n_cells_treated=int(idx_t.size), n_pseudobulks_control=n_pb_c, n_pseudobulks_treated=n_pb_t,
                is_leakage_control=False, is_primary_chemo_io=True, qc_flags=flags,
                notes=f"control=P01(BD_immune01);treated={pid}({s['sample_id']});residual={s['residual_tumor']};recist={s['recist']}" + (f";{s['note']}" if s["note"] else ""),
            ))

    bulk_loaded = False
    if include_bulk:
        try:
            bulk_df = pd.read_csv(_resolve_file(root, "GSE207422", "GSE207422_NSCLC_bulk_RNAseq_log2TPM.txt.gz", GSE207422_URLS["bulk_log2tpm"], download), sep="\t", index_col=0)
            src_genes, col_map = [str(g).strip() for g in bulk_df.index], {str(c).strip(): c for c in bulk_df.columns}
            for s in GSE207422_LUSC_BULK_SAMPLES:
                col = next((col_map[k] for k in (s["sample_id"], s["patient_id"], s["gsm"]) if k in col_map), None)
                if col is None:
                    continue
                tpm = np.maximum(np.power(2.0, pd.to_numeric(bulk_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)) - 1.0, 0.0)
                aligned, _ = tc.align_gene_expression(tpm.astype(np.float32), src_genes, gene_names)
                ctrl_rows.append(tc.normalize_cellgemma_log1p(aligned, target_sum=TIER3_TARGET_SUM))
                trt_rows.append(np.zeros(len(gene_names), dtype=np.float32))
                records.append(Tier3ContrastRecord(
                    contrast_id=f"GSE207422_{s['patient_id']}_bulk_lusc_pre_tx_ref", cohort_id="GSE207422", patient_id=s["patient_id"],
                    compartment="bulk_lusc", contrast_type="pre_tx_bulk_reference", treatment_arm=f"{s['pd1_antibody']}+{s['chemotherapy']}",
                    response_label=s["pathologic_response"], platform="bulk_RNAseq", n_cells_control=1, n_cells_treated=0,
                    n_pseudobulks_control=1, n_pseudobulks_treated=0, is_leakage_control=False, is_primary_chemo_io=False,
                    qc_flags=["pre_tx_bulk_reference_only"] + (["cross_assay_paired_p07"] if s["patient_id"] == "P07" else []),
                    notes=f"sample={s['sample_id']};gsm={s['gsm']};raw_pd1={s['pd1_antibody_raw']};residual={s['residual_tumor']}",
                ))
                bulk_loaded = True
        except FileNotFoundError:
            pass

    n_genes = len(gene_names)
    ctrl_mat = np.vstack(ctrl_rows).astype(np.float32) if ctrl_rows else np.zeros((0, n_genes), dtype=np.float32)
    trt_mat = np.vstack(trt_rows).astype(np.float32) if trt_rows else np.zeros((0, n_genes), dtype=np.float32)
    delta_mat = np.where(np.asarray([r.n_pseudobulks_treated > 0 for r in records])[:, None], trt_mat - ctrl_mat, 0.0).astype(np.float32) if records else np.zeros((0, n_genes), dtype=np.float32)
    return Tier3CohortBundle(
        cohort_id="GSE207422", gene_names=gene_names, control_expr=ctrl_mat, treated_expr=trt_mat, delta_expr=delta_mat, records=records,
        metadata={"citation": GSE207422_CITATION, "n_lusc_scrna_cells": len(cell_ids), "clinical_xlsx_rows": meta_rows, "bulk_loaded": bulk_loaded, "urls": dict(GSE207422_URLS)},
    )


# --- GSE176021 loaders (CellGemma leakage control: NSCLC_GSE176021_aPD1) ---
def extract_tar_skipping_appledouble(tar_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract tar/tar.gz regular files while skipping AppleDouble `._*` and path traversals."""
    dest_root, extracted = Path(dest_dir).resolve(), []
    dest_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(Path(tar_path), "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            posix = PurePosixPath(m.name)
            parts = [p for p in posix.parts if p not in ("", ".")]
            if posix.is_absolute() or not parts or any(p == ".." or p.startswith("._") or p == "__MACOSX" for p in parts):
                continue
            target = (dest_root / Path(*parts)).resolve()
            if not target.is_relative_to(dest_root) or (src := tf.extractfile(m)) is None:
                continue
            with src:
                head = src.read(4)
                if head == _APPLEDOUBLE_MAGIC:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as out:
                    out.write(head)
                    shutil.copyfileobj(src, out)
            extracted.append(target)
    return sorted(extracted)


def _load_rds_matrix(rds_path: Path) -> tuple[list[str], list[str], sp.csr_matrix]:
    raw = rds_path.read_bytes()
    while raw[:2] == _GZIP_MAGIC:
        raw = gzip.decompress(raw)
    obj: Any = None
    try:
        import rdata  # type: ignore[import-not-found]
        obj = rdata.conversion.convert(rdata.parser.parse_data(raw))
    except ImportError:
        try:
            import pyreadr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Loading GSE176021 .rds/.rds.gz files requires 'rdata' or 'pyreadr'. "
                "Install with: pip install rdata  (or: pip install pyreadr)"
            ) from exc
        with tempfile.NamedTemporaryFile(suffix=".rds", delete=False) as tmp:
            tmp.write(raw)
            tmp_p = Path(tmp.name)
        try:
            res = pyreadr.read_r(str(tmp_p))
            obj = next(iter(res.values())) if res else None
        finally:
            tmp_p.unlink(missing_ok=True)

    if isinstance(obj, pd.DataFrame):
        num = obj.select_dtypes(include=[np.number])
        if num.empty:
            raise ValueError("RDS DataFrame has no numeric expression columns (appears to be annotations, not counts).")
        genes, mat = tc.deduplicate_gene_symbols([str(g) for g in num.index], sp.csr_matrix(num.to_numpy(dtype=np.float32).T), axis=1, strategy="sum")
        return [str(c) for c in num.columns], genes, mat.astype(np.float32, copy=False)
    if isinstance(obj, dict) and {"i", "p", "x", "Dim"}.issubset(obj):
        nr, nc = int(obj["Dim"][0]), int(obj["Dim"][1])
        dn = obj.get("Dimnames") or [[], []]
        csc = sp.csc_matrix((np.asarray(obj["x"], dtype=np.float32), np.asarray(obj["i"], dtype=np.int32), np.asarray(obj["p"], dtype=np.int64)), shape=(nr, nc))
        genes, csr = tc.deduplicate_gene_symbols([str(g) for g in (dn[0] or [f"G{k}" for k in range(nr)])], csc.T.tocsr(), axis=1, strategy="sum")
        return [str(c) for c in (dn[1] or [f"C{k}" for k in range(nc)])], genes, csr.astype(np.float32, copy=False)
    raise TypeError(f"Unsupported RDS object type {type(obj).__name__} for expression matrix loading.")


def load_gse176021_sample_matrix(sample_path: Path) -> tuple[list[str], list[str], sp.csr_matrix]:
    """Load one GSE176021 10x MTX dir/tar.gz or double-gzipped .rds/.rds.gz into CSR (n_cells, n_genes)."""
    path = Path(sample_path)
    if path.name.lower().endswith((".rds.gz", ".rds")):
        return _load_rds_matrix(path)
    if path.is_file() and path.name.lower().endswith((".tar.gz", ".tgz", ".tar")):
        with tempfile.TemporaryDirectory(prefix="gse176021_") as tmp_dir:
            extract_tar_skipping_appledouble(path, Path(tmp_dir))
            return load_gse176021_sample_matrix(Path(tmp_dir))

    root = path.parent if path.is_file() else path
    mtx_p = next((p for p in root.rglob("*") if p.is_file() and not p.name.startswith("._") and p.name.endswith((".mtx.gz", ".mtx"))), None)
    if mtx_p is None:
        raise FileNotFoundError(f"No 10x matrix.mtx(.gz) found under {root}.")
    sibs = [p for p in mtx_p.parent.iterdir() if p.is_file() and not p.name.startswith("._")]
    barcodes_p = next((p for p in sibs if "barcode" in p.name.lower()), None)
    features_p = next((p for p in sibs if "feature" in p.name.lower() or "gene" in p.name.lower()), None)
    if barcodes_p is None or features_p is None:
        raise FileNotFoundError(f"Incomplete 10x triplet in {mtx_p.parent}.")

    with _open_text(barcodes_p) as fh:
        barcodes = [line.strip().split("\t")[0] for line in fh if line.strip()]
    gene_symbols, keep_rows, n_feat = [], [], 0
    with _open_text(features_p) as fh:
        for idx, line in enumerate(fh):
            parts = line.rstrip("\r\n").split("\t")
            if not parts or not parts[0]:
                continue
            n_feat += 1
            if len(parts) >= 3 and parts[2].strip() and parts[2].strip() != "Gene Expression":
                continue
            keep_rows.append(idx)
            gene_symbols.append((parts[1] if len(parts) >= 2 and parts[1].strip() else parts[0]).strip())

    raw_mtx = sp_io.mmread(str(mtx_p))
    csr_raw = raw_mtx.tocsr() if sp.issparse(raw_mtx) else sp.csr_matrix(raw_mtx)
    if csr_raw.shape == (n_feat, len(barcodes)):
        mat = (csr_raw[keep_rows, :] if len(keep_rows) < n_feat else csr_raw).T.tocsr()
    elif csr_raw.shape == (len(barcodes), n_feat):
        mat = csr_raw[:, keep_rows] if len(keep_rows) < n_feat else csr_raw
    else:
        mat = csr_raw.T.tocsr()
    unique_genes, dedup = tc.deduplicate_gene_symbols(gene_symbols, mat.astype(np.float32, copy=False), axis=1, strategy="sum")
    return barcodes, unique_genes, dedup.astype(np.float32, copy=False)


def load_gse176021_cohort(
    raw_dir: Path,
    *,
    cells_per_pseudobulk: int = TIER3_MICRO_PSEUDOBULK_CELLS,
    max_pseudobulks_per_group: int = 20,
    seed: int = 42,
    download: bool = True,
) -> Tier3CohortBundle:
    """Load the 4 paired LUSC patients from GSE176021 (CD3+ T-cell leakage control)."""
    root = Path(raw_dir)
    extract_base = (root / "extracted") if root.name == "GSE176021" else (root / "GSE176021" / "extracted")
    per_patient: dict[str, dict[str, list[tuple[list[str], sp.csr_matrix, str]]]] = {pid: {"normal": [], "tumor": []} for pid in GSE176021_LUSC_PATIENTS}
    resp_map, ref_genes = {}, None

    print(f"[tier3] Loading GSE176021 CD3+ T-cell leakage control ({len(GSE176021_LUSC_GSMS)} LUSC GSMs)...", flush=True)
    for g_idx, entry in enumerate(GSE176021_LUSC_GSMS, start=1):
        pid, gsm = str(entry["patient_id"]), str(entry["gsm"])
        resp_map[pid] = str(entry["response_status"])
        sample_dir = extract_base / gsm
        if not (sample_dir.is_dir() and any(sample_dir.rglob("*.mtx*"))):
            extract_tar_skipping_appledouble(_resolve_file(root, "GSE176021", str(entry["filename"]), str(entry["direct_ftp_url"]), download), sample_dir)
        _, genes, mat = load_gse176021_sample_matrix(sample_dir)
        print(f"[tier3] GSE176021 GSM {g_idx}/{len(GSE176021_LUSC_GSMS)} ({gsm}, {pid}, {entry['source']}): {mat.shape[0]:,} cells x {len(genes):,} genes", flush=True)
        ref_genes = genes if ref_genes is None else ref_genes
        per_patient[pid]["normal" if "normal" in str(entry["source"]).lower() else "tumor"].append((genes, mat, gsm))

    gene_names, ctrl_rows, trt_rows, records = ref_genes or [], [], [], []
    for p_idx, pid in enumerate(GSE176021_LUSC_PATIENTS):
        n_parts = [_align_csr_cols(m, g, gene_names) for g, m, _ in per_patient[pid]["normal"]]
        t_parts = [_align_csr_cols(m, g, gene_names) for g, m, _ in per_patient[pid]["tumor"]]
        if not n_parts or not t_parts:
            continue
        norm_csr, tum_csr = sp.vstack(n_parts, format="csr"), sp.vstack(t_parts, format="csr")
        ctrl_vec, n_pb_c = _summarize_pbs(norm_csr, cells_per_pseudobulk, max_pseudobulks_per_group, seed + p_idx * 10)
        trt_vec, n_pb_t = _summarize_pbs(tum_csr, cells_per_pseudobulk, max_pseudobulks_per_group, seed + p_idx * 10 + 1)
        ctrl_rows.append(ctrl_vec)
        trt_rows.append(trt_vec)
        records.append(Tier3ContrastRecord(
            contrast_id=f"GSE176021_{pid}_t_nk_normal_vs_tumor_pd1", cohort_id="GSE176021", patient_id=pid,
            compartment="t_nk", contrast_type="normal_lung_to_tumor_pd1",
            treatment_arm="Nivolumab (neoadjuvant anti-PD-1 monotherapy, 2 doses)", response_label=resp_map[pid],
            platform="10x_Chromium_3p_v3_CD3_sorted", n_cells_control=int(norm_csr.shape[0]), n_cells_treated=int(tum_csr.shape[0]),
            n_pseudobulks_control=n_pb_c, n_pseudobulks_treated=n_pb_t, is_leakage_control=True, is_primary_chemo_io=False,
            qc_flags=["cellgemma_training_leakage_control", "cd3_sorted_t_cells_only", "normal_lung_vs_tumor_pairing"],
            notes=f"NSCLC_GSE176021_aPD1 leakage control; normal_gsms={','.join(x[2] for x in per_patient[pid]['normal'])}; tumor_gsms={','.join(x[2] for x in per_patient[pid]['tumor'])}",
        ))

    n_genes = len(gene_names)
    ctrl_mat = np.vstack(ctrl_rows).astype(np.float32) if ctrl_rows else np.zeros((0, n_genes), dtype=np.float32)
    trt_mat = np.vstack(trt_rows).astype(np.float32) if trt_rows else np.zeros((0, n_genes), dtype=np.float32)
    return Tier3CohortBundle(
        cohort_id="GSE176021", gene_names=gene_names, control_expr=ctrl_mat, treated_expr=trt_mat,
        delta_expr=(trt_mat - ctrl_mat).astype(np.float32), records=records,
        metadata={
            "citation": GSE176021_CITATION, "leakage_control_name": "NSCLC_GSE176021_aPD1",
            "lusc_patients": list(GSE176021_LUSC_PATIENTS), "excluded_histologies": GSE176021_EXCLUDED_HISTOLOGIES,
            "n_gsm_files": len(GSE176021_LUSC_GSMS), "annotation_urls": dict(GSE176021_ANNOTATION_URLS),
        },
    )
