"""Tier 2 external OOD LUSC GEO bulk RNA-seq loader, verified study parsers, DE, and Gate 2 QC.

Implements every live-audited format, column-name quirk, sign-flip correction, and NCBI GRCh38
raw-count rescue across all 17 Tier 2 RNA-seq studies (35 contrasts; GSE92742 L1000 lives in
`l1000_hcc15.py` strictly quarantined).
"""

from __future__ import annotations

import csv
import gzip
import io
import itertools
import json
import os
import re
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from cellgemma_lusc.data.gene_harmonizer import (
    NCBI_GRCH38_ANNOT_URL,
    GeneAnnotationIndex,
    GeneHarmonizationReport,
    harmonize_expression_matrix,
    harmonize_gene_vector,
)

DEFAULT_GEO_USER_AGENT = "cellgemma-lusc-bench/0.1 (non-browser; NCBI-FTP)"
DEFAULT_GATE2_MIN_DEGS = 50
DEFAULT_GATE2_FDR = 0.05
DEFAULT_GATE2_MIN_ABS_LFC = 0.5
DEFAULT_GATE2_MIN_COVERAGE = 0.50
DEFAULT_GATE2_MIN_REPLICATES = 2

BUNDLE_NPZ_FILENAME = "tier2_lusc_contrasts.npz"
MANIFEST_CSV_FILENAME = "tier2_lusc_manifest.csv"
GATE2_QC_JSON_FILENAME = "tier2_gate2_qc_report.json"

GSE279133_SHEET_NAME = "invitro_1dtx_count_file"
GSE279133_COMBO_REP2_COL = "H1703_ Combo_rep2"
GSE354488_NRF2_MARKERS: tuple[str, ...] = ("HMOX1", "NQO1", "SLC7A11", "GCLM")
GSE162676_EXCLUDED_LINES: frozenset[str] = frozenset({"NCI-H226", "NCIH226"})
GSE162676_LUSC_SAMPLE_MAP: dict[str, tuple[str, str, list[str]]] = {
    "LUSC_EBC1_GSK712_DMSO_2000_D5": ("GSE162676_EBC1_gsk3368712", "EBC-1", ["GSM4956678"]),
    "LUSC_LK2_GSK712_DMSO_2000_D5": ("GSE162676_LK2_gsk3368712", "LK-2", []),
    "LUSC_NCIH520_GSK712_DMSO_2000_D5": ("GSE162676_H520_gsk3368712", "NCI-H520", ["GSM4956690"]),
    "LUSC_SKMES1_GSK712_DMSO_2000_D5": (
        "GSE162676_SKMES1_gsk3368712",
        "SK-MES-1",
        ["GSM4956694", "GSM4956695"],
    ),
    "LUSC_SW900_GSK712_DMSO_2000_D5": ("GSE162676_SW900_gsk3368712", "SW 900", ["GSM4956698"]),
}

MANIFEST_COLUMNS: tuple[str, ...] = (
    "contrast_id",
    "accession",
    "stratum",
    "assay_type",
    "cell_line",
    "perturbation",
    "perturbation_type",
    "dose",
    "timepoint",
    "n_ctrl",
    "n_pert",
    "ready_for_deseq2",
    "de_method",
    "sign_flipped",
    "in_original_plan",
    "bonus_unseen_lusc",
    "mapped_genes",
    "gene_coverage_frac",
    "split_half_r",
    "n_degs_fdr05",
    "n_degs_fdr05_lfc05",
    "pca_separable",
    "gate2_pass",
    "gate2_reason",
    "baseline_source",
)


@dataclass
class Tier2ContrastRecord:
    """Standardized single Tier 2 perturbation contrast aligned to CellGemma's canonical gene space."""

    contrast_id: str
    accession: str
    stratum: str
    assay_type: str
    cell_line: str
    perturbation: str
    perturbation_type: str
    dose: str
    timepoint: str
    n_ctrl: int
    n_pert: int
    ready_for_deseq2: bool
    de_method: str
    sign_flipped: bool
    in_original_plan: bool
    bonus_unseen_lusc: bool
    ctrl_log1p_cp10k: np.ndarray  # shape: (n_genes,)
    ctrl_log2_cpm: np.ndarray  # shape: (n_genes,)
    pert_log2_cpm: np.ndarray  # shape: (n_genes,)
    delta_lfc: np.ndarray  # shape: (n_genes,)
    padj: np.ndarray  # shape: (n_genes,)
    mapped_genes: int
    gene_coverage_frac: float
    split_half_r: float
    n_degs_fdr05: int
    n_degs_fdr05_lfc05: int
    pca_separable: bool | None
    gate2_pass: bool
    gate2_reason: str
    baseline_source: str = "study_matched"
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def manifest_row(self) -> dict[str, Any]:
        return {
            "contrast_id": self.contrast_id,
            "accession": self.accession,
            "stratum": self.stratum,
            "assay_type": self.assay_type,
            "cell_line": self.cell_line,
            "perturbation": self.perturbation,
            "perturbation_type": self.perturbation_type,
            "dose": self.dose,
            "timepoint": self.timepoint,
            "n_ctrl": int(self.n_ctrl),
            "n_pert": int(self.n_pert),
            "ready_for_deseq2": bool(self.ready_for_deseq2),
            "de_method": self.de_method,
            "sign_flipped": bool(self.sign_flipped),
            "in_original_plan": bool(self.in_original_plan),
            "bonus_unseen_lusc": bool(self.bonus_unseen_lusc),
            "mapped_genes": int(self.mapped_genes),
            "gene_coverage_frac": round(float(self.gene_coverage_frac), 6),
            "split_half_r": (
                None
                if self.split_half_r is None or not np.isfinite(self.split_half_r)
                else round(float(self.split_half_r), 6)
            ),
            "n_degs_fdr05": int(self.n_degs_fdr05),
            "n_degs_fdr05_lfc05": int(self.n_degs_fdr05_lfc05),
            "pca_separable": self.pca_separable,
            "gate2_pass": bool(self.gate2_pass),
            "gate2_reason": self.gate2_reason,
            "baseline_source": self.baseline_source,
        }


@dataclass
class Tier2LUSCBundle:
    """Bundled standardized Tier 2 contrasts, aligned to CellGemma's canonical gene ordering."""

    genes: list[str]
    contrasts: list[Tier2ContrastRecord]
    gene_reports: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def contrast_ids(self) -> list[str]:
        return [c.contrast_id for c in self.contrasts]

    def ctrl_log1p_cp10k_matrix(self) -> np.ndarray:
        if not self.contrasts:
            return np.zeros((0, len(self.genes)), dtype=np.float32)
        return np.stack([c.ctrl_log1p_cp10k for c in self.contrasts], axis=0).astype(np.float32)

    def ctrl_log2_cpm_matrix(self) -> np.ndarray:
        if not self.contrasts:
            return np.zeros((0, len(self.genes)), dtype=np.float32)
        return np.stack([c.ctrl_log2_cpm for c in self.contrasts], axis=0).astype(np.float32)

    def pert_log2_cpm_matrix(self) -> np.ndarray:
        if not self.contrasts:
            return np.zeros((0, len(self.genes)), dtype=np.float32)
        return np.stack([c.pert_log2_cpm for c in self.contrasts], axis=0).astype(np.float32)

    def delta_lfc_matrix(self) -> np.ndarray:
        if not self.contrasts:
            return np.zeros((0, len(self.genes)), dtype=np.float32)
        return np.stack([c.delta_lfc for c in self.contrasts], axis=0).astype(np.float32)

    def padj_matrix(self) -> np.ndarray:
        if not self.contrasts:
            return np.zeros((0, len(self.genes)), dtype=np.float32)
        return np.stack([c.padj for c in self.contrasts], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Direct NCBI FTP Downloader (avoids www.ncbi.nlm.nih.gov Cloud Armor reCAPTCHA)
# ---------------------------------------------------------------------------


def validate_direct_geo_url(url: str) -> str:
    """Reject `www.ncbi.nlm.nih.gov/geo/download/` URLs that trigger Cloud Armor reCAPTCHA."""
    cleaned = str(url).strip()
    if "www.ncbi.nlm.nih.gov/geo/download/" in cleaned:
        raise ValueError(
            f"Refusing reCAPTCHA-prone URL {cleaned!r}. "
            "Use direct https://ftp.ncbi.nlm.nih.gov/geo/... URLs instead."
        )
    return cleaned


def _looks_like_html_captcha(head_bytes: bytes) -> bool:
    sample = head_bytes[:512].lstrip().lower()
    return (
        sample.startswith(b"<!doctype html")
        or sample.startswith(b"<html")
        or b"recaptcha" in sample
        or b"cloud armor" in sample
    )


def download_geo_file(
    url: str,
    dest_path: str | Path,
    *,
    user_agent: str = DEFAULT_GEO_USER_AGENT,
    retries: int = 4,
    timeout: float = 60.0,
    force: bool = False,
) -> Path:
    """Download a GEO/NCBI FTP file atomically with retries and non-browser User-Agent."""
    valid_url = validate_direct_geo_url(url)
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not force and target.is_file() and target.stat().st_size > 0:
        return target

    last_err: Exception | None = None
    for attempt in range(retries):
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".part")
        os.close(fd)
        try:
            req = urllib.request.Request(valid_url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_name, "wb") as out:
                first_chunk = resp.read(65536)
                if not first_chunk:
                    raise RuntimeError(f"Empty response from {valid_url}")
                if not target.name.lower().endswith((".html", ".htm")) and _looks_like_html_captcha(
                    first_chunk
                ):
                    raise RuntimeError(
                        f"Received HTML/reCAPTCHA error page instead of data file from {valid_url}"
                    )
                out.write(first_chunk)
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp_name, target)
            return target
        except Exception as exc:
            last_err = exc
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            if attempt + 1 < retries:
                time.sleep(2.0 * (2**attempt))

    raise RuntimeError(
        f"Failed to download {valid_url} after {retries} attempts: {last_err}"
    ) from last_err


def download_tier2_study_files(
    study_cfg: Mapping[str, Any],
    raw_dir: str | Path,
    *,
    force: bool = False,
) -> dict[str, Path]:
    """Download all configured FTP files for one Tier 2 study into `raw_dir/<accession>/`."""
    accession = str(study_cfg["accession"])
    study_dir = Path(raw_dir) / accession
    study_dir.mkdir(parents=True, exist_ok=True)

    urls: list[str] = []
    if study_cfg.get("ncbi_grch38_raw_counts_url"):
        urls.append(str(study_cfg["ncbi_grch38_raw_counts_url"]))
    for u in study_cfg.get("download_urls", []):
        if str(u) not in urls:
            urls.append(str(u))
    if study_cfg.get("de_table_url") and str(study_cfg["de_table_url"]) not in urls:
        urls.append(str(study_cfg["de_table_url"]))

    downloaded: dict[str, Path] = {}
    for url in urls:
        filename = url.rstrip("/").split("/")[-1]
        dest = study_dir / filename
        downloaded[filename] = download_geo_file(url, dest, force=force)
    return downloaded


# ---------------------------------------------------------------------------
# Verified Study-Specific Parsers (All Audited Traps Handled Explicitly)
# ---------------------------------------------------------------------------


def parse_delimited_table(
    path: str | Path,
    *,
    sep: str | None = None,
) -> pd.DataFrame:
    """Read a plain or `.gz` delimited expression table preserving quoted fields (e.g. GSE307172)."""
    file_path = Path(path)
    name_lower = file_path.name.lower()
    if sep is None:
        sep = "," if (name_lower.endswith(".csv") or name_lower.endswith(".csv.gz")) else "\t"
    return pd.read_csv(file_path, sep=sep, low_memory=False)


def parse_ncbi_grch38_counts(path: str | Path) -> pd.DataFrame:
    """Parse NCBI GRCh38.p13 raw integer count TSV.gz (`GeneID\\tGSM...`)."""
    df = pd.read_csv(path, sep="\t", dtype={"GeneID": str})
    if "GeneID" not in df.columns:
        raise ValueError(f"Expected 'GeneID' column in NCBI GRCh38 counts {path}; got {list(df.columns)}")
    return df


def parse_gse279133_xls(
    path: str | Path,
    *,
    sheet_name: str = GSE279133_SHEET_NAME,
) -> pd.DataFrame:
    """Parse `GSE279133_raw_count_RNAseq_invitro_1d_tx.xls.gz` (binary OLE2 BIFF8 `.xls`) via `xlrd`.

    Preserves the audited literal column name `'H1703_ Combo_rep2'` without stripping internal spaces.
    """
    try:
        import xlrd
    except ImportError as exc:
        raise ImportError(
            "xlrd>=2.0.1 is required to parse GSE279133 binary OLE2 .xls counts. "
            "Install with `pip install -e '.[bio]'`."
        ) from exc

    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    if file_path.suffix.lower() == ".gz" or raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)

    if raw_bytes[:4] != b"\xd0\xcf\x11\xe0":
        raise ValueError(
            f"Expected binary OLE2 BIFF8 .xls header (d0cf11e0) in {file_path}, "
            f"got {raw_bytes[:4].hex()}."
        )

    book = xlrd.open_workbook(file_contents=raw_bytes)
    if sheet_name in book.sheet_names():
        sheet = book.sheet_by_name(sheet_name)
    else:
        sheet = book.sheet_by_index(0)

    if sheet.nrows < 2:
        raise ValueError(f"GSE279133 sheet {sheet.name!r} has fewer than 2 rows.")

    # Preserve exact header strings (critical for literal 'H1703_ Combo_rep2')
    headers = [str(sheet.cell_value(0, c)) for c in range(sheet.ncols)]
    rows = [
        [sheet.cell_value(r, c) for c in range(sheet.ncols)]
        for r in range(1, sheet.nrows)
    ]
    df = pd.DataFrame(rows, columns=headers)
    id_col = headers[0]
    df[id_col] = df[id_col].astype(str).str.strip()
    for col in headers[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def parse_gse289045_rsem_tar(
    tar_path: str | Path,
    *,
    value_column: str = "expected_count",
) -> pd.DataFrame:
    """Parse `GSE289045_RAW.tar` (6 RSEM `.genes.results.gz` files) into a gene-by-sample matrix."""
    sample_series: dict[str, pd.Series] = {}
    with tarfile.open(tar_path, "r:*") as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if not member.isfile() or not member.name.endswith(".genes.results.gz"):
                continue
            base = Path(member.name).name
            sample_name = base.replace(".genes.results.gz", "")
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            with gzip.open(extracted, "rt", encoding="utf-8") as handle:
                sub = pd.read_csv(handle, sep="\t", usecols=["gene_id", value_column])
            sample_series[sample_name] = sub.set_index("gene_id")[value_column]

    if not sample_series:
        raise ValueError(f"No .genes.results.gz members found in {tar_path}.")

    out = pd.DataFrame(sample_series)
    out.index.name = "gene_id"
    return out.reset_index()


def parse_gse283955_salmon_tar(
    tar_path: str | Path,
    *,
    value_column: str = "NumReads",
) -> pd.DataFrame:
    """Parse `GSE283955_RAW.tar` (12 Salmon `quant.sf.gz` files) keeping pipe-delimited GENCODE `Name`.

    Sample columns are keyed by GSM accession prefix (e.g. `GSM8674840`) so downstream harmonization
    sums transcript `NumReads` cleanly to gene level via `id_type='pipe_gencode'`.
    """
    sample_series: dict[str, pd.Series] = {}
    gsm_re = re.compile(r"(GSM\d+)", re.IGNORECASE)

    with tarfile.open(tar_path, "r:*") as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if not member.isfile() or not (
                member.name.endswith(".sf.gz") or member.name.endswith(".sf")
            ):
                continue
            base = Path(member.name).name
            m = gsm_re.search(base)
            sample_key = m.group(1).upper() if m else base.split(".")[0]
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            if member.name.endswith(".gz"):
                with gzip.open(extracted, "rt", encoding="utf-8") as handle:
                    sub = pd.read_csv(handle, sep="\t", usecols=["Name", value_column])
            else:
                sub = pd.read_csv(io.TextIOWrapper(extracted, encoding="utf-8"), sep="\t", usecols=["Name", value_column])
            sample_series[sample_key] = sub.set_index("Name")[value_column]

    if not sample_series:
        raise ValueError(f"No Salmon quant.sf(.gz) members found in {tar_path}.")

    out = pd.DataFrame(sample_series)
    out.index.name = "Name"
    return out.reset_index()


def parse_gse292426_log2cpm(path: str | Path) -> pd.DataFrame:
    """Parse a `GSE292426` `Normcounts_*.txt.gz` `log2(CPM)` table and fix duplicate `H2170_Veh_1`.

    Specifically handles the live-audited bug in `GSE292426_Normcounts_H2170_Veh_vs_TAK228.txt.gz`
    where columns 1 and 2 are both named `H2170_Veh_1` (renaming positional col 2 -> `H2170_Veh_2`).
    Never re-logs values (negative `log2(CPM)` floats down to `-6.58` are preserved verbatim).
    """
    file_path = Path(path)
    opener = gzip.open if file_path.suffix.lower() == ".gz" else open
    with opener(file_path, "rt", encoding="utf-8", errors="replace") as handle:
        header_line = handle.readline().rstrip("\r\n")
        raw_cols = [c.strip() for c in header_line.split("\t")]
        fixed_cols: list[str] = []
        seen_counts: dict[str, int] = {}
        for pos, col in enumerate(raw_cols):
            if col == "H2170_Veh_1" and seen_counts.get("H2170_Veh_1", 0) == 1:
                fixed_name = "H2170_Veh_2"
            elif col in seen_counts:
                fixed_name = f"{col}_dup{seen_counts[col] + 1}"
            else:
                fixed_name = col
            seen_counts[col] = seen_counts.get(col, 0) + 1
            fixed_cols.append(fixed_name)
        df = pd.read_csv(handle, sep="\t", header=None, names=fixed_cols, low_memory=False)

    id_col = fixed_cols[0]
    df[id_col] = df[id_col].astype(str).str.strip()
    for col in fixed_cols[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def parse_gse354488_cddo_me(
    norm_counts_path: str | Path,
    de_table_path: str | Path,
    *,
    sign_flip: bool = True,
    ctrl_columns: Sequence[str] = ("CALU1-DMSO-1", "CALU1-DMSO-2", "CALU1-DMSO-3"),
    trt_columns: Sequence[str] = ("CALU1-CDDO-1", "CALU1-CDDO-2", "CALU1-CDDO-3"),
    nrf2_markers: Sequence[str] = GSE354488_NRF2_MARKERS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Parse `GSE354488` Calu-1 `CDDO-Me` normalized counts + sign-flipped author DESeq2 table.

    `GSE354488_DESeq2_Treatment_CALU1_vs_CDDO.tsv.gz` computes `log2(DMSO / CDDO-Me)`.
    When `sign_flip=True`, negates `log2FoldChange` and verifies NRF2 positive controls
    (`HMOX1`, `NQO1`, `SLC7A11`, `GCLM`) are positive AND concordant with normalized counts.
    """
    norm_df = parse_delimited_table(norm_counts_path, sep="\t")
    de_df = parse_delimited_table(de_table_path, sep="\t")

    if "log2FoldChange" not in de_df.columns:
        raise KeyError(f"GSE354488 DE table missing 'log2FoldChange': {list(de_df.columns)}")
    de_df = de_df.copy()
    de_df["log2FoldChange"] = pd.to_numeric(de_df["log2FoldChange"], errors="coerce")
    if "padj" in de_df.columns:
        de_df["padj"] = pd.to_numeric(de_df["padj"], errors="coerce")
    else:
        de_df["padj"] = np.nan

    if sign_flip:
        de_df["log2FoldChange"] = -1.0 * de_df["log2FoldChange"]

    # Cross-check NRF2 positive-control markers against normalized counts
    de_gene_col = "gene_id" if "gene_id" in de_df.columns else de_df.columns[-1]
    norm_sym_col = "symbol" if "symbol" in norm_df.columns else norm_df.columns[0]

    de_lookup = (
        de_df.assign(_sym=de_df[de_gene_col].astype(str).str.strip().str.upper())
        .groupby("_sym")["log2FoldChange"]
        .mean()
        .to_dict()
    )
    norm_sub = norm_df.assign(_sym=norm_df[norm_sym_col].astype(str).str.strip().str.upper())

    marker_checks: dict[str, dict[str, float | bool]] = {}
    failed_markers: list[str] = []
    for marker in nrf2_markers:
        m_up = marker.upper()
        de_lfc = de_lookup.get(m_up)
        rows_m = norm_sub[norm_sub["_sym"] == m_up]
        if de_lfc is None or not np.isfinite(de_lfc) or rows_m.empty:
            continue
        ctrl_mean = float(rows_m[list(ctrl_columns)].apply(pd.to_numeric, errors="coerce").to_numpy().mean())
        trt_mean = float(rows_m[list(trt_columns)].apply(pd.to_numeric, errors="coerce").to_numpy().mean())
        norm_lfc = float(np.log2((trt_mean + 1.0) / (ctrl_mean + 1.0)))
        ok = bool(de_lfc > 0.0 and norm_lfc > 0.0)
        marker_checks[m_up] = {
            "de_lfc_corrected": round(float(de_lfc), 4),
            "norm_counts_lfc": round(norm_lfc, 4),
            "ctrl_mean": round(ctrl_mean, 4),
            "trt_mean": round(trt_mean, 4),
            "positive_concordant": ok,
        }
        if not ok:
            failed_markers.append(m_up)

    if marker_checks and failed_markers:
        raise ValueError(
            f"GSE354488 CDDO-Me NRF2 positive-control sign check FAILED for {failed_markers}: "
            f"{marker_checks}. Ensure sign_flip=True on log2(DMSO / CDDO-Me) table."
        )

    sanity_report = {
        "drug": "CDDO-Me",
        "sign_flip_applied": bool(sign_flip),
        "nrf2_markers_checked": len(marker_checks),
        "nrf2_markers": marker_checks,
        "sanity_passed": len(failed_markers) == 0,
    }
    return norm_df, de_df, sanity_report


def parse_gse221430_study(
    de_path: str | Path,
    *,
    logcpm_path: str | Path | None = None,
    tpm_path: str | Path | None = None,
    include_bonus: bool = True,
) -> dict[str, dict[str, Any]]:
    """Parse `GSE221430` `BIRC6` CRISPR KO for `HCC-15` (planned) and bonus unseen `HCC-95`.

    Reads author limma DE (`GSE221430_BIRC6_DE_sgCh2-2_vs_sgBIRC6.txt.gz`), rep-collapsed
    `logCPM` (`GSE221430_BIRC6_rep_collapsed_logCPM.txt.gz` — no `_RNAseq`), and optionally
    lane-averaged gene-summed TPM from `GSE221430_BIRC6_RNAseq.rsem_transcripts_tpm.txt.gz`.
    """
    de_df = parse_delimited_table(de_path, sep="\t")
    logcpm_df = parse_delimited_table(logcpm_path, sep="\t") if logcpm_path is not None else None
    tpm_df = parse_delimited_table(tpm_path, sep="\t") if tpm_path is not None else None

    line_specs = [
        ("HCC15", "HCC-15", "GSE221430_HCC15_BIRC6_crispr_ko", True, False),
    ]
    if include_bonus:
        line_specs.append(("HCC95", "HCC-95", "GSE221430_HCC95_BIRC6_crispr_ko", False, True))

    parsed: dict[str, dict[str, Any]] = {}
    for code, cell_line, contrast_id, in_plan, is_bonus in line_specs:
        sub_de = de_df[de_df["cell_line"].astype(str).str.strip().str.upper() == code].copy()
        ctrl_logcpm_col = f"{code}_sgCh2_2"
        trt_logcpm_cols = [f"{code}_sgBIRC6-1", f"{code}_sgBIRC6-4"]

        lane_tpm_ctrl: pd.DataFrame | None = None
        lane_tpm_trt: pd.DataFrame | None = None
        if tpm_df is not None and "gene_id" in tpm_df.columns:
            # Average across the 4 sequencing lanes {1..4}_{code}_... per biological sample
            ctrl_sample_cols: dict[str, pd.Series] = {}
            trt_sample_cols: dict[str, pd.Series] = {}
            grouped = tpm_df.groupby("gene_id", sort=False)
            for sample_tag in ("sgCh2-2A", "sgCh2-2B"):
                cols = [c for c in tpm_df.columns if f"_{code}_{sample_tag}_" in c]
                if cols:
                    summed = grouped[cols].sum()
                    ctrl_sample_cols[f"{code}_{sample_tag}"] = summed.mean(axis=1)
            for sample_tag in ("sgBIRC6-1A", "sgBIRC6-1B", "sgBIRC6-4A", "sgBIRC6-4B"):
                cols = [c for c in tpm_df.columns if f"_{code}_{sample_tag}_" in c]
                if cols:
                    summed = grouped[cols].sum()
                    trt_sample_cols[f"{code}_{sample_tag}"] = summed.mean(axis=1)
            if ctrl_sample_cols:
                lane_tpm_ctrl = pd.DataFrame(ctrl_sample_cols).reset_index()
            if trt_sample_cols:
                lane_tpm_trt = pd.DataFrame(trt_sample_cols).reset_index()

        parsed[contrast_id] = {
            "contrast_id": contrast_id,
            "cell_line": cell_line,
            "code": code,
            "in_original_plan": in_plan,
            "bonus_unseen_lusc": is_bonus,
            "de_df": sub_de,
            "logcpm_df": logcpm_df,
            "ctrl_logcpm_col": ctrl_logcpm_col,
            "trt_logcpm_cols": trt_logcpm_cols,
            "lane_tpm_ctrl_df": lane_tpm_ctrl,
            "lane_tpm_trt_df": lane_tpm_trt,
        }
    return parsed


def parse_gse150300_xlsx(path: str | Path) -> pd.DataFrame:
    """Fallback parser for `GSE150300_Raw_data_and_Normalized_counts.xlsx` (2 header rows, dup cols).

    Selects `Gene symbol` (col 1) and the Raw RC columns `H1703-ct-Group-1` (col 14) and
    `H1703-IFN-Group-2` (col 15).
    """
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError(
            "openpyxl is required to parse GSE150300 .xlsx fallback. "
            "Install with `pip install -e '.[bio]'`."
        ) from exc

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows_iter = ws.iter_rows(values_only=True)
    _group_row = next(rows_iter)
    col_row = list(next(rows_iter))

    # Locate the second (Raw RC) occurrence of H1703-ct-Group-1 and H1703-IFN-Group-2
    ctrl_indices = [i for i, v in enumerate(col_row) if str(v).strip() == "H1703-ct-Group-1"]
    trt_indices = [i for i, v in enumerate(col_row) if str(v).strip() == "H1703-IFN-Group-2"]
    if not ctrl_indices or not trt_indices:
        raise KeyError(f"Expected H1703 columns in GSE150300 XLSX header: {col_row}")
    ctrl_idx = ctrl_indices[-1]
    trt_idx = trt_indices[-1]
    sym_idx = next(
        (i for i, v in enumerate(col_row) if str(v).strip().lower() in ("gene symbol", "symbol")),
        1,
    )

    records: list[tuple[str, float, float]] = []
    for row in rows_iter:
        if row is None or len(row) <= max(sym_idx, ctrl_idx, trt_idx):
            continue
        sym = row[sym_idx]
        if sym is None or not str(sym).strip():
            continue
        c_val = float(row[ctrl_idx]) if row[ctrl_idx] is not None else 0.0
        t_val = float(row[trt_idx]) if row[trt_idx] is not None else 0.0
        records.append((str(sym).strip(), c_val, t_val))
    wb.close()
    return pd.DataFrame(records, columns=["Gene symbol", "H1703_ctrl_rc", "H1703_ifng_rc"])


def parse_gse162676_prmt1i(
    deseq2_concat_path: str | Path,
    *,
    ncbi_raw_counts_path: str | Path | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None, list[str]]:
    """Parse `GSE162676` PRMT1i DESeq2 LFC table + optional partial NCBI matched DMSO counts.

    Strictly excludes mesothelioma `NCI-H226` (`LUSC_NCIH226_...`) and all non-LUSC LUAD lines.
    Returns `(lfc_tables_by_sample_name, ncbi_counts_df_or_None, excluded_sample_names)`.
    """
    df = parse_delimited_table(deseq2_concat_path, sep="\t")
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    if "sample_name" not in df.columns:
        raise KeyError(f"GSE162676 table missing 'sample_name' column: {list(df.columns)}")

    df["sample_name"] = df["sample_name"].astype(str).str.strip().str.strip('"')
    lfc_tables: dict[str, pd.DataFrame] = {}
    excluded_samples: list[str] = []

    for sname, sub in df.groupby("sample_name", sort=True):
        s_str = str(sname)
        if "NCIH226" in s_str.upper() or "NCI-H226" in s_str.upper():
            excluded_samples.append(s_str)
            continue
        if s_str not in GSE162676_LUSC_SAMPLE_MAP:
            excluded_samples.append(s_str)
            continue
        clean_sub = sub.copy()
        for col in ("geneNames", "HGNC_symbol"):
            if col in clean_sub.columns:
                clean_sub[col] = clean_sub[col].astype(str).str.strip().str.strip('"')
        for num_col in ("Log2FoldChange", "adj.pval", "baseMean", "lfcSE", "stat"):
            if num_col in clean_sub.columns:
                clean_sub[num_col] = pd.to_numeric(clean_sub[num_col], errors="coerce")
        lfc_tables[s_str] = clean_sub.reset_index(drop=True)

    ncbi_df: pd.DataFrame | None = None
    if ncbi_raw_counts_path is not None and Path(ncbi_raw_counts_path).is_file():
        ncbi_df = parse_ncbi_grch38_counts(ncbi_raw_counts_path)
        # Drop mesothelioma GSM4956686 if present so it can never be selected
        if "GSM4956686" in ncbi_df.columns:
            ncbi_df = ncbi_df.drop(columns=["GSM4956686"])

    return lfc_tables, ncbi_df, excluded_samples


# ---------------------------------------------------------------------------
# Normalization, Differential Expression, Replicate Reliability & Gate 2 QC
# ---------------------------------------------------------------------------


def counts_to_log1p_cp10k(counts: np.ndarray, scale: float = 10_000.0) -> np.ndarray:
    """Convert raw/expected count matrix `(n_genes, n_samples)` to `log1p(CP10k)`."""
    arr = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    if arr.ndim == 1:
        total = float(arr.sum())
        if total <= 0.0:
            return np.zeros_like(arr, dtype=np.float32)
        return np.log1p((arr / total) * scale).astype(np.float32)
    lib_sizes = arr.sum(axis=0, keepdims=True)
    safe_lib = np.where(lib_sizes > 0.0, lib_sizes, 1.0)
    cp10k = np.where(lib_sizes > 0.0, (arr / safe_lib) * scale, 0.0)
    return np.log1p(cp10k).astype(np.float32)


def counts_to_log2_cpm(counts: np.ndarray) -> np.ndarray:
    """Convert raw/expected count matrix `(n_genes, n_samples)` to `log2(CPM + 1)`."""
    arr = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    if arr.ndim == 1:
        total = float(arr.sum())
        if total <= 0.0:
            return np.zeros_like(arr, dtype=np.float32)
        return np.log2((arr / total) * 1_000_000.0 + 1.0).astype(np.float32)
    lib_sizes = arr.sum(axis=0, keepdims=True)
    safe_lib = np.where(lib_sizes > 0.0, lib_sizes, 1.0)
    cpm = np.where(lib_sizes > 0.0, (arr / safe_lib) * 1_000_000.0, 0.0)
    return np.log2(cpm + 1.0).astype(np.float32)


def log2_cpm_to_log1p_cp10k(log2_cpm: np.ndarray) -> np.ndarray:
    """Convert `log2(CPM)` values (including negatives from edgeR/limma) to monotonic `log1p(CP10k)`."""
    arr = np.asarray(log2_cpm, dtype=np.float64)
    cpm = np.power(2.0, np.clip(arr, -20.0, 30.0))
    cp10k = cpm / 100.0
    return np.log1p(np.maximum(cp10k, 0.0)).astype(np.float32)


def benjamini_hochberg_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted p-values, preserving NaN entries."""
    p = np.asarray(pvalues, dtype=np.float64)
    padj = np.full_like(p, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return padj.astype(np.float32)

    p_valid = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(p_valid, kind="mergesort")
    ranked_p = p_valid[order]
    ranks = np.arange(1, n_valid + 1, dtype=np.float64)
    bh = ranked_p * (n_valid / ranks)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    bh = np.clip(bh, 0.0, 1.0)

    out_valid = np.empty(n_valid, dtype=np.float64)
    out_valid[order] = bh
    padj[valid] = out_valid
    return padj.astype(np.float32)


def compute_moderated_t_de(
    ctrl_log2: np.ndarray,
    trt_log2: np.ndarray,
    *,
    prior_df: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic empirical-Bayes moderated two-sample t-test on `log2` expression matrices.

    Args:
        ctrl_log2: shape `(n_genes, n_ctrl)`
        trt_log2: shape `(n_genes, n_trt)`

    Returns:
        `(delta_lfc, pvalues, padj)` each of shape `(n_genes,)` and dtype `float32`.
    """
    ctrl = np.asarray(ctrl_log2, dtype=np.float64)
    trt = np.asarray(trt_log2, dtype=np.float64)
    n_genes = ctrl.shape[0]
    n_c = ctrl.shape[1]
    n_t = trt.shape[1]

    delta = np.mean(trt, axis=1) - np.mean(ctrl, axis=1)
    if n_c < 2 or n_t < 2:
        nan_vec = np.full(n_genes, np.nan, dtype=np.float32)
        return delta.astype(np.float32), nan_vec, nan_vec

    df_resid = float(n_c + n_t - 2)
    ss_c = np.sum((ctrl - np.mean(ctrl, axis=1, keepdims=True)) ** 2, axis=1)
    ss_t = np.sum((trt - np.mean(trt, axis=1, keepdims=True)) ** 2, axis=1)
    s2 = (ss_c + ss_t) / df_resid

    # Empirical-Bayes prior variance from positive-variance genes (limma-style moderation)
    pos_var = s2[s2 > 1e-8]
    s0_sq = float(np.median(pos_var)) if pos_var.size > 0 else 1e-4
    s2_post = (prior_df * s0_sq + df_resid * s2) / (prior_df + df_resid)
    se = np.sqrt(s2_post * (1.0 / n_c + 1.0 / n_t))

    # Avoid testing completely silent zero-signal rows
    active = (np.max(np.abs(ctrl), axis=1) > 1e-8) | (np.max(np.abs(trt), axis=1) > 1e-8)
    pvalues = np.full(n_genes, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se > 0.0, delta / se, 0.0)
    df_total = prior_df + df_resid
    p_all = 2.0 * stats.t.sf(np.abs(t_stat), df=df_total)
    pvalues[active] = p_all[active]
    padj = benjamini_hochberg_fdr(pvalues)
    return delta.astype(np.float32), pvalues.astype(np.float32), padj


def compute_pydeseq2_de(
    ctrl_counts: np.ndarray,
    trt_counts: np.ndarray,
    genes: Sequence[str],
    *,
    n_cpus: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Run PyDESeq2 (`DeseqDataSet` + `DeseqStats`) on rounded integer count matrices."""
    from pydeseq2.dds import DeseqDataSet  # type: ignore[import-not-found]
    from pydeseq2.ds import DeseqStats  # type: ignore[import-not-found]

    ctrl_int = np.rint(np.maximum(np.asarray(ctrl_counts, dtype=np.float64), 0.0)).astype(np.int64)
    trt_int = np.rint(np.maximum(np.asarray(trt_counts, dtype=np.float64), 0.0)).astype(np.int64)
    combined = np.concatenate([ctrl_int, trt_int], axis=1)  # (n_genes, n_samples)

    n_genes = len(genes)
    n_c = ctrl_int.shape[1]
    n_t = trt_int.shape[1]
    keep_mask = combined.sum(axis=1) >= 10
    if int(keep_mask.sum()) < 2:
        return np.zeros(n_genes, dtype=np.float32), np.full(n_genes, np.nan, dtype=np.float32)

    kept_genes = [genes[i] for i in range(n_genes) if keep_mask[i]]
    sample_names = [f"ctrl_{i}" for i in range(n_c)] + [f"trt_{i}" for i in range(n_t)]
    counts_df = pd.DataFrame(combined[keep_mask].T, index=sample_names, columns=kept_genes)
    metadata_df = pd.DataFrame(
        {"condition": ["control"] * n_c + ["treated"] * n_t},
        index=sample_names,
    )

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata_df,
        design_factors="condition",
        refit_cooks=True,
        n_cpus=n_cpus,
        quiet=True,
    )
    dds.deseq2()
    stat_res = DeseqStats(
        dds,
        contrast=["condition", "treated", "control"],
        n_cpus=n_cpus,
        quiet=True,
    )
    stat_res.summary()
    res_df = stat_res.results_df

    delta_lfc = np.zeros(n_genes, dtype=np.float32)
    padj = np.full(n_genes, np.nan, dtype=np.float32)
    lfc_vals = pd.to_numeric(res_df["log2FoldChange"], errors="coerce").to_numpy(dtype=np.float32)
    padj_vals = pd.to_numeric(res_df["padj"], errors="coerce").to_numpy(dtype=np.float32)
    lfc_vals = np.where(np.isfinite(lfc_vals), lfc_vals, 0.0)
    delta_lfc[keep_mask] = lfc_vals
    padj[keep_mask] = padj_vals
    return delta_lfc, padj


def compute_contrast_de(
    ctrl_matrix: np.ndarray,
    trt_matrix: np.ndarray,
    genes: Sequence[str],
    *,
    ready_for_deseq2: bool = True,
    is_log2: bool = False,
    precomputed_lfc: np.ndarray | None = None,
    precomputed_padj: np.ndarray | None = None,
    precomputed_method: str = "precomputed_author_de",
    prefer_pydeseq2: bool = True,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute standardized perturbation `delta_lfc` and `padj` with deterministic fallback."""
    n_genes = len(genes)
    if precomputed_lfc is not None:
        lfc_arr = np.asarray(precomputed_lfc, dtype=np.float32)
        lfc_arr = np.where(np.isfinite(lfc_arr), lfc_arr, 0.0).astype(np.float32)
        if precomputed_padj is not None:
            padj_arr = np.asarray(precomputed_padj, dtype=np.float32)
        else:
            padj_arr = np.full(n_genes, np.nan, dtype=np.float32)
        return lfc_arr, padj_arr, precomputed_method

    ctrl_log2 = np.asarray(ctrl_matrix, dtype=np.float32) if is_log2 else counts_to_log2_cpm(ctrl_matrix)
    trt_log2 = np.asarray(trt_matrix, dtype=np.float32) if is_log2 else counts_to_log2_cpm(trt_matrix)

    n_c = ctrl_log2.shape[1]
    n_t = trt_log2.shape[1]
    if n_c < 2 or n_t < 2:
        delta = (np.mean(trt_log2, axis=1) - np.mean(ctrl_log2, axis=1)).astype(np.float32)
        return delta, np.full(n_genes, np.nan, dtype=np.float32), "log2_cpm_delta_n1"

    if ready_for_deseq2 and not is_log2 and prefer_pydeseq2:
        try:
            lfc_d2, padj_d2 = compute_pydeseq2_de(ctrl_matrix, trt_matrix, genes)
            return lfc_d2, padj_d2, "pydeseq2"
        except ImportError:
            pass
        except Exception:
            pass

    lfc_mod, _, padj_mod = compute_moderated_t_de(ctrl_log2, trt_log2)
    method = "moderated_t_log2cpm_direct" if is_log2 else "moderated_t_log2cpm_fallback"
    return lfc_mod, padj_mod, method


def compute_replicate_split_half_r(
    ctrl_log2: np.ndarray,
    trt_log2: np.ndarray,
) -> float:
    """Compute deterministic replicate split-half / leave-one-out delta Pearson `r`.

    For `n_ctrl >= 2` and `n_trt >= 2`, evaluates balanced disjoint replicate bipartitions
    and returns the mean Pearson correlation between half-A delta and half-B delta.
    Returns `np.nan` when either arm has `< 2` replicates.
    """
    ctrl = np.asarray(ctrl_log2, dtype=np.float64)
    trt = np.asarray(trt_log2, dtype=np.float64)
    if ctrl.ndim != 2 or trt.ndim != 2:
        return float("nan")
    n_c, n_t = ctrl.shape[1], trt.shape[1]
    if n_c < 2 or n_t < 2:
        return float("nan")

    def _bipartitions(n: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        half = n // 2
        all_idx = tuple(range(n))
        pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        seen: set[frozenset[tuple[int, ...]]] = set()
        for comb in itertools.combinations(all_idx, half):
            other = tuple(i for i in all_idx if i not in comb)
            key = frozenset((comb, other))
            if key not in seen:
                seen.add(key)
                pairs.append((comb, other))
        return pairs

    c_splits = _bipartitions(n_c)
    t_splits = _bipartitions(n_t)

    corrs: list[float] = []
    for c_a, c_b in c_splits:
        mc_a = ctrl[:, list(c_a)].mean(axis=1)
        mc_b = ctrl[:, list(c_b)].mean(axis=1)
        for t_a, t_b in t_splits:
            d_a = trt[:, list(t_a)].mean(axis=1) - mc_a
            d_b = trt[:, list(t_b)].mean(axis=1) - mc_b
            mask = np.isfinite(d_a) & np.isfinite(d_b)
            if int(mask.sum()) < 3:
                continue
            xa = d_a[mask]
            xb = d_b[mask]
            if float(np.std(xa)) <= 1e-12 or float(np.std(xb)) <= 1e-12:
                continue
            r = float(np.corrcoef(xa, xb)[0, 1])
            if np.isfinite(r):
                corrs.append(r)

    return float(np.mean(corrs)) if corrs else float("nan")


def check_pca_separation(
    ctrl_log2: np.ndarray,
    trt_log2: np.ndarray,
    *,
    top_n_var_genes: int = 1000,
) -> bool | None:
    """Check whether control vs treated replicates separate cleanly in 2D PCA space."""
    ctrl = np.asarray(ctrl_log2, dtype=np.float64)
    trt = np.asarray(trt_log2, dtype=np.float64)
    if ctrl.ndim != 2 or trt.ndim != 2 or ctrl.shape[1] < 2 or trt.shape[1] < 2:
        return None

    mat = np.concatenate([ctrl, trt], axis=1)  # (n_genes, n_samples)
    variances = np.var(mat, axis=1)
    n_keep = min(top_n_var_genes, int(np.sum(variances > 1e-10)))
    if n_keep < 2:
        return False

    top_idx = np.argsort(-variances)[:n_keep]
    x = mat[top_idx].T  # (n_samples, n_keep)
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    n_pcs = min(2, vt.shape[0])
    coords = x @ vt[:n_pcs].T

    n_c = ctrl.shape[1]
    labels = np.array([0] * n_c + [1] * trt.shape[1])
    correct = 0
    for i in range(len(labels)):
        mask_c = (labels == 0) & (np.arange(len(labels)) != i)
        mask_t = (labels == 1) & (np.arange(len(labels)) != i)
        cent_c = coords[mask_c].mean(axis=0)
        cent_t = coords[mask_t].mean(axis=0)
        pred = 0 if np.linalg.norm(coords[i] - cent_c) <= np.linalg.norm(coords[i] - cent_t) else 1
        if pred == labels[i]:
            correct += 1
    return bool(correct / len(labels) >= 0.80)


def evaluate_gate2_qc(
    *,
    delta_lfc: np.ndarray,
    padj: np.ndarray,
    n_ctrl: int,
    n_pert: int,
    gene_coverage_frac: float,
    split_half_r: float,
    pca_separable: bool | None,
    min_degs: int = DEFAULT_GATE2_MIN_DEGS,
    fdr_threshold: float = DEFAULT_GATE2_FDR,
    min_abs_lfc: float = DEFAULT_GATE2_MIN_ABS_LFC,
    min_gene_coverage: float = DEFAULT_GATE2_MIN_COVERAGE,
    min_replicates: int = DEFAULT_GATE2_MIN_REPLICATES,
) -> dict[str, Any]:
    """Compute Gate 2 QC metrics and deterministic pass/fail decision for one Tier 2 contrast."""
    lfc = np.asarray(delta_lfc, dtype=np.float64)
    adj = np.asarray(padj, dtype=np.float64)
    sig_mask = np.isfinite(adj) & (adj < fdr_threshold)
    n_degs_fdr05 = int(np.sum(sig_mask))
    n_degs_fdr05_lfc05 = int(np.sum(sig_mask & (np.abs(lfc) >= min_abs_lfc)))

    if n_ctrl < min_replicates or n_pert < min_replicates:
        gate2_pass = False
        gate2_reason = "exploratory_n1_no_replicates"
    elif gene_coverage_frac < min_gene_coverage:
        gate2_pass = False
        gate2_reason = f"low_gene_coverage_lt_{min_gene_coverage:.2f}"
    elif n_degs_fdr05 < min_degs:
        gate2_pass = False
        gate2_reason = f"weak_perturbation_lt_{min_degs}_degs"
    else:
        gate2_pass = True
        gate2_reason = "pass"

    return {
        "n_degs_fdr05": n_degs_fdr05,
        "n_degs_fdr05_lfc05": n_degs_fdr05_lfc05,
        "gene_coverage_frac": float(gene_coverage_frac),
        "split_half_r": None if not np.isfinite(split_half_r) else float(split_half_r),
        "pca_separable": pca_separable,
        "gate2_pass": gate2_pass,
        "gate2_reason": gate2_reason,
    }


# ---------------------------------------------------------------------------
# Contrast Builder & Per-Study Orchestrator
# ---------------------------------------------------------------------------


def _format_perturbation_label(val: Any) -> str:
    if isinstance(val, (list, tuple)):
        return " + ".join(str(x) for x in val)
    return str(val)


def _format_dose_label(contrast_cfg: Mapping[str, Any]) -> str:
    if "dose" in contrast_cfg and contrast_cfg["dose"] is not None:
        return str(contrast_cfg["dose"])
    if "concentration_um" in contrast_cfg and contrast_cfg["concentration_um"] is not None:
        conc = contrast_cfg["concentration_um"]
        if isinstance(conc, (list, tuple)):
            return " + ".join(f"{c:g} uM" for c in conc)
        return f"{float(conc):g} uM"
    return "n/a"


def _format_timepoint_label(contrast_cfg: Mapping[str, Any]) -> str:
    if "timepoint" in contrast_cfg and contrast_cfg["timepoint"] is not None:
        return str(contrast_cfg["timepoint"])
    if "duration_h" in contrast_cfg and contrast_cfg["duration_h"] is not None:
        return f"{contrast_cfg['duration_h']} h"
    return "n/a"


def build_contrast_from_matrices(
    *,
    contrast_cfg: Mapping[str, Any],
    accession: str,
    stratum: str,
    assay_type: str,
    target_genes: Sequence[str],
    ctrl_matrix: np.ndarray,
    trt_matrix: np.ndarray,
    report: GeneHarmonizationReport,
    is_log2: bool = False,
    precomputed_lfc: np.ndarray | None = None,
    precomputed_padj: np.ndarray | None = None,
    precomputed_method: str = "precomputed_author_de",
    sign_flipped: bool = False,
    baseline_source: str = "study_matched",
    prefer_pydeseq2: bool = True,
    gate2_min_degs: int = DEFAULT_GATE2_MIN_DEGS,
    gate2_min_coverage: float = DEFAULT_GATE2_MIN_COVERAGE,
    extra_metadata: dict[str, Any] | None = None,
) -> Tier2ContrastRecord:
    """Build a standardized `Tier2ContrastRecord` with Gate 2 QC from aligned gene matrices."""
    ctrl_arr = np.asarray(ctrl_matrix, dtype=np.float32)
    trt_arr = np.asarray(trt_matrix, dtype=np.float32)
    if ctrl_arr.ndim == 1:
        ctrl_arr = ctrl_arr[:, None]
    if trt_arr.ndim == 1:
        trt_arr = trt_arr[:, None]

    if is_log2:
        ctrl_log2_mat = ctrl_arr
        trt_log2_mat = trt_arr
        ctrl_log1p_mat = log2_cpm_to_log1p_cp10k(ctrl_arr)
    else:
        ctrl_log2_mat = counts_to_log2_cpm(ctrl_arr)
        trt_log2_mat = counts_to_log2_cpm(trt_arr)
        ctrl_log1p_mat = counts_to_log1p_cp10k(ctrl_arr)

    ready_for_deseq2 = bool(contrast_cfg.get("ready_for_deseq2", False))
    delta_lfc, padj, de_method = compute_contrast_de(
        ctrl_arr,
        trt_arr,
        genes=target_genes,
        ready_for_deseq2=ready_for_deseq2,
        is_log2=is_log2,
        precomputed_lfc=precomputed_lfc,
        precomputed_padj=precomputed_padj,
        precomputed_method=precomputed_method,
        prefer_pydeseq2=prefer_pydeseq2,
    )

    n_ctrl_eff = int(contrast_cfg.get("n_ctrl", ctrl_arr.shape[1]))
    n_pert_eff = int(contrast_cfg.get("n_pert", trt_arr.shape[1]))
    split_half_r = compute_replicate_split_half_r(ctrl_log2_mat, trt_log2_mat)
    pca_sep = check_pca_separation(ctrl_log2_mat, trt_log2_mat)

    qc = evaluate_gate2_qc(
        delta_lfc=delta_lfc,
        padj=padj,
        n_ctrl=n_ctrl_eff,
        n_pert=n_pert_eff,
        gene_coverage_frac=report.coverage_frac,
        split_half_r=split_half_r,
        pca_separable=pca_sep,
        min_degs=gate2_min_degs,
        min_gene_coverage=gate2_min_coverage,
    )

    ctrl_log2_mean = np.mean(ctrl_log2_mat, axis=1).astype(np.float32)
    if trt_log2_mat.shape[1] > 0:
        pert_log2_mean = np.mean(trt_log2_mat, axis=1).astype(np.float32)
    else:
        pert_log2_mean = (ctrl_log2_mean + delta_lfc).astype(np.float32)
    ctrl_log1p_mean = np.mean(ctrl_log1p_mat, axis=1).astype(np.float32)

    return Tier2ContrastRecord(
        contrast_id=str(contrast_cfg["id"]),
        accession=accession,
        stratum=stratum,
        assay_type=assay_type,
        cell_line=str(contrast_cfg["cell_line"]),
        perturbation=_format_perturbation_label(contrast_cfg["perturbation"]),
        perturbation_type=str(contrast_cfg["perturbation_type"]),
        dose=_format_dose_label(contrast_cfg),
        timepoint=_format_timepoint_label(contrast_cfg),
        n_ctrl=n_ctrl_eff,
        n_pert=n_pert_eff,
        ready_for_deseq2=ready_for_deseq2,
        de_method=de_method,
        sign_flipped=sign_flipped,
        in_original_plan=bool(contrast_cfg.get("in_original_plan", True)),
        bonus_unseen_lusc=bool(contrast_cfg.get("bonus_unseen_lusc", False)),
        ctrl_log1p_cp10k=ctrl_log1p_mean,
        ctrl_log2_cpm=ctrl_log2_mean,
        pert_log2_cpm=pert_log2_mean,
        delta_lfc=delta_lfc,
        padj=padj,
        mapped_genes=report.mapped_genes,
        gene_coverage_frac=report.coverage_frac,
        split_half_r=split_half_r,
        n_degs_fdr05=qc["n_degs_fdr05"],
        n_degs_fdr05_lfc05=qc["n_degs_fdr05_lfc05"],
        pca_separable=pca_sep,
        gate2_pass=qc["gate2_pass"],
        gate2_reason=qc["gate2_reason"],
        baseline_source=baseline_source,
        extra_metadata=dict(extra_metadata or {}),
    )


def _find_study_file(study_dir: Path, filename: str) -> Path:
    candidate = study_dir / filename
    if not candidate.is_file():
        raise FileNotFoundError(f"Expected Tier 2 raw file {candidate} (run download stage first).")
    return candidate


def process_tier2_study(
    study_cfg: Mapping[str, Any],
    *,
    raw_dir: str | Path,
    target_genes: Sequence[str],
    annotation_index: GeneAnnotationIndex,
    include_bonus: bool = True,
    prefer_pydeseq2: bool = True,
    external_baselines: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[list[Tier2ContrastRecord], dict[str, dict[str, Any]]]:
    """Parse, harmonize, run DE, and apply Gate 2 QC for one audited Tier 2 RNA-seq study."""
    accession = str(study_cfg["accession"])
    stratum = str(study_cfg.get("stratum", "core_in_vitro"))
    assay_type = str(study_cfg.get("assay_type", "bulk_rna_seq"))
    study_dir = Path(raw_dir) / accession
    contrasts_cfg = [
        c
        for c in study_cfg.get("contrasts", [])
        if include_bonus or not bool(c.get("bonus_unseen_lusc", False))
    ]
    records: list[Tier2ContrastRecord] = []
    reports: dict[str, dict[str, Any]] = {}

    if accession == "GSE279133":
        xls_path = _find_study_file(study_dir, "GSE279133_raw_count_RNAseq_invitro_1d_tx.xls.gz")
        df = parse_gse279133_xls(xls_path, sheet_name=str(study_cfg.get("sheet_name", GSE279133_SHEET_NAME)))
        id_col = df.columns[0]
        for c_cfg in contrasts_cfg:
            ctrl_cols = list(c_cfg["control_columns"])
            trt_cols = list(c_cfg["treated_columns"])
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=ctrl_cols + trt_cols,
                id_column=id_col,
                id_type="ensembl_with_version",
                aggregation="sum",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
            reports[str(c_cfg["id"])] = rep.to_dict()
            records.append(
                build_contrast_from_matrices(
                    contrast_cfg=c_cfg,
                    accession=accession,
                    stratum=stratum,
                    assay_type=assay_type,
                    target_genes=target_genes,
                    ctrl_matrix=mat[:, : len(ctrl_cols)],
                    trt_matrix=mat[:, len(ctrl_cols) :],
                    report=rep,
                    prefer_pydeseq2=prefer_pydeseq2,
                )
            )
        return records, reports

    if accession == "GSE289045":
        tar_path = _find_study_file(study_dir, "GSE289045_RAW.tar")
        df = parse_gse289045_rsem_tar(tar_path)
        for c_cfg in contrasts_cfg:
            ctrl_cols = list(c_cfg["control_columns"])
            trt_cols = list(c_cfg["treated_columns"])
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=ctrl_cols + trt_cols,
                id_column="gene_id",
                id_type="ensembl_no_version",
                aggregation="sum",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
            reports[str(c_cfg["id"])] = rep.to_dict()
            records.append(
                build_contrast_from_matrices(
                    contrast_cfg=c_cfg,
                    accession=accession,
                    stratum=stratum,
                    assay_type=assay_type,
                    target_genes=target_genes,
                    ctrl_matrix=mat[:, : len(ctrl_cols)],
                    trt_matrix=mat[:, len(ctrl_cols) :],
                    report=rep,
                    prefer_pydeseq2=prefer_pydeseq2,
                )
            )
        return records, reports

    if accession == "GSE283955":
        tar_path = _find_study_file(study_dir, "GSE283955_RAW.tar")
        df = parse_gse283955_salmon_tar(tar_path)
        for c_cfg in contrasts_cfg:
            ctrl_cols = list(c_cfg["control_columns"])
            trt_cols = list(c_cfg["treated_columns"])
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=ctrl_cols + trt_cols,
                id_column="Name",
                id_type="pipe_gencode",
                aggregation="sum",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
            reports[str(c_cfg["id"])] = rep.to_dict()
            records.append(
                build_contrast_from_matrices(
                    contrast_cfg=c_cfg,
                    accession=accession,
                    stratum=stratum,
                    assay_type=assay_type,
                    target_genes=target_genes,
                    ctrl_matrix=mat[:, : len(ctrl_cols)],
                    trt_matrix=mat[:, len(ctrl_cols) :],
                    report=rep,
                    prefer_pydeseq2=prefer_pydeseq2,
                )
            )
        return records, reports

    if accession == "GSE292426":
        for c_cfg in contrasts_cfg:
            src_name = str(c_cfg["source_file"])
            df = parse_gse292426_log2cpm(_find_study_file(study_dir, src_name))
            ctrl_cols = list(c_cfg["control_columns"])
            trt_cols = list(c_cfg["treated_columns"])
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=ctrl_cols + trt_cols,
                id_column=df.columns[0],
                id_type="hgnc_symbol",
                aggregation="mean",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
            reports[str(c_cfg["id"])] = rep.to_dict()
            records.append(
                build_contrast_from_matrices(
                    contrast_cfg=c_cfg,
                    accession=accession,
                    stratum=stratum,
                    assay_type=assay_type,
                    target_genes=target_genes,
                    ctrl_matrix=mat[:, : len(ctrl_cols)],
                    trt_matrix=mat[:, len(ctrl_cols) :],
                    report=rep,
                    is_log2=True,
                    prefer_pydeseq2=False,
                )
            )
        return records, reports

    if accession == "GSE354488":
        norm_path = _find_study_file(study_dir, "GSE354488_DESeq2_all_normalized_counts.tsv.gz")
        de_path = _find_study_file(study_dir, "GSE354488_DESeq2_Treatment_CALU1_vs_CDDO.tsv.gz")
        c_cfg = contrasts_cfg[0]
        ctrl_cols = list(c_cfg["control_columns"])
        trt_cols = list(c_cfg["treated_columns"])
        do_flip = bool(c_cfg.get("sign_flip", study_cfg.get("sign_flip", True)))
        norm_df, de_df, sanity = parse_gse354488_cddo_me(
            norm_path,
            de_path,
            sign_flip=do_flip,
            ctrl_columns=ctrl_cols,
            trt_columns=trt_cols,
        )
        mat, rep = harmonize_expression_matrix(
            norm_df,
            target_genes,
            sample_columns=ctrl_cols + trt_cols,
            id_column="gene_id",
            symbol_column="symbol",
            id_type="ensembl_with_version",
            aggregation="sum",
            annotation_index=annotation_index,
            study_id=str(c_cfg["id"]),
        )
        lfc_vec, _ = harmonize_gene_vector(
            de_df,
            target_genes,
            value_column="log2FoldChange",
            id_column="gene_id",
            id_type="hgnc_symbol",
            aggregation="mean",
            annotation_index=annotation_index,
            study_id=str(c_cfg["id"]),
        )
        padj_vec, _ = harmonize_gene_vector(
            de_df,
            target_genes,
            value_column="padj",
            id_column="gene_id",
            id_type="hgnc_symbol",
            aggregation="mean",
            annotation_index=annotation_index,
            study_id=str(c_cfg["id"]),
            fill_value=np.nan,
        )
        reports[str(c_cfg["id"])] = rep.to_dict()
        records.append(
            build_contrast_from_matrices(
                contrast_cfg=c_cfg,
                accession=accession,
                stratum=stratum,
                assay_type=assay_type,
                target_genes=target_genes,
                ctrl_matrix=mat[:, : len(ctrl_cols)],
                trt_matrix=mat[:, len(ctrl_cols) :],
                report=rep,
                precomputed_lfc=lfc_vec,
                precomputed_padj=padj_vec,
                precomputed_method="author_deseq2_sign_flipped",
                sign_flipped=do_flip,
                prefer_pydeseq2=False,
                extra_metadata={"nrf2_sanity": sanity},
            )
        )
        return records, reports

    if accession == "GSE221430":
        de_path = _find_study_file(study_dir, "GSE221430_BIRC6_DE_sgCh2-2_vs_sgBIRC6.txt.gz")
        logcpm_path = study_dir / "GSE221430_BIRC6_rep_collapsed_logCPM.txt.gz"
        tpm_path = study_dir / "GSE221430_BIRC6_RNAseq.rsem_transcripts_tpm.txt.gz"
        parsed = parse_gse221430_study(
            de_path,
            logcpm_path=logcpm_path if logcpm_path.is_file() else None,
            tpm_path=tpm_path if tpm_path.is_file() else None,
            include_bonus=include_bonus,
        )
        for c_cfg in contrasts_cfg:
            cid = str(c_cfg["id"])
            item = parsed[cid]
            sub_de = item["de_df"]
            lfc_vec, de_rep = harmonize_gene_vector(
                sub_de,
                target_genes,
                value_column="logFC",
                id_column="Gene",
                symbol_column="hgnc_symbol",
                id_type="ensembl_with_version",
                aggregation="mean",
                annotation_index=annotation_index,
                study_id=cid,
            )
            padj_vec, _ = harmonize_gene_vector(
                sub_de,
                target_genes,
                value_column="adj.P.Val",
                id_column="Gene",
                symbol_column="hgnc_symbol",
                id_type="ensembl_with_version",
                aggregation="mean",
                annotation_index=annotation_index,
                study_id=cid,
                fill_value=np.nan,
            )
            if item["lane_tpm_ctrl_df"] is not None and item["lane_tpm_trt_df"] is not None:
                c_df = item["lane_tpm_ctrl_df"]
                t_df = item["lane_tpm_trt_df"]
                c_cols = [c for c in c_df.columns if c != "gene_id"]
                t_cols = [c for c in t_df.columns if c != "gene_id"]
                ctrl_mat, rep = harmonize_expression_matrix(
                    c_df,
                    target_genes,
                    sample_columns=c_cols,
                    id_column="gene_id",
                    id_type="ensembl_with_version",
                    aggregation="sum",
                    annotation_index=annotation_index,
                    study_id=cid,
                )
                trt_mat, _ = harmonize_expression_matrix(
                    t_df,
                    target_genes,
                    sample_columns=t_cols,
                    id_column="gene_id",
                    id_type="ensembl_with_version",
                    aggregation="sum",
                    annotation_index=annotation_index,
                    study_id=cid,
                )
                is_log2_base = False
            elif item["logcpm_df"] is not None:
                lc_df = item["logcpm_df"]
                id_col = lc_df.columns[0]
                c_col = item["ctrl_logcpm_col"]
                t_cols = item["trt_logcpm_cols"]
                mat, rep = harmonize_expression_matrix(
                    lc_df,
                    target_genes,
                    sample_columns=[c_col] + t_cols,
                    id_column=id_col,
                    id_type="hgnc_symbol",
                    aggregation="mean",
                    annotation_index=annotation_index,
                    study_id=cid,
                )
                ctrl_mat = mat[:, :1]
                trt_mat = mat[:, 1:]
                is_log2_base = True
            else:
                ctrl_mat = np.zeros((len(target_genes), 1), dtype=np.float32)
                trt_mat = np.zeros((len(target_genes), 1), dtype=np.float32)
                rep = de_rep
                is_log2_base = True

            reports[cid] = rep.to_dict()
            records.append(
                build_contrast_from_matrices(
                    contrast_cfg=c_cfg,
                    accession=accession,
                    stratum=stratum,
                    assay_type=assay_type,
                    target_genes=target_genes,
                    ctrl_matrix=ctrl_mat,
                    trt_matrix=trt_mat,
                    report=rep,
                    is_log2=is_log2_base,
                    precomputed_lfc=lfc_vec,
                    precomputed_padj=padj_vec,
                    precomputed_method="author_limma_de",
                    prefer_pydeseq2=False,
                )
            )
        return records, reports

    if accession == "GSE180712":
        for c_cfg in contrasts_cfg:
            cid = str(c_cfg["id"])
            if c_cfg["cell_line"] == "LK-2":
                df = parse_delimited_table(_find_study_file(study_dir, "GSE180712_ReadCount_gene_LK2.txt.gz"), sep="\t")
                ctrl_cols = list(c_cfg["control_columns"])
                trt_cols = list(c_cfg["treated_columns"])
                mat, rep = harmonize_expression_matrix(
                    df,
                    target_genes,
                    sample_columns=ctrl_cols + trt_cols,
                    id_column="GeneID",
                    symbol_column="GeneSymbol",
                    id_type="entrez_gene_id",
                    aggregation="sum",
                    annotation_index=annotation_index,
                    study_id=cid,
                )
            else:
                ncbi_path = study_dir / "GSE180712_raw_counts_GRCh38.p13_NCBI.tsv.gz"
                if ncbi_path.is_file():
                    df = parse_ncbi_grch38_counts(ncbi_path)
                    ctrl_cols = list(c_cfg["control_gsms"])
                    trt_cols = list(c_cfg["treated_gsms"])
                    mat, rep = harmonize_expression_matrix(
                        df,
                        target_genes,
                        sample_columns=ctrl_cols + trt_cols,
                        id_column="GeneID",
                        id_type="entrez_gene_id",
                        aggregation="sum",
                        annotation_index=annotation_index,
                        study_id=cid,
                    )
                else:
                    df = parse_delimited_table(
                        _find_study_file(study_dir, "GSE180712_ReadCount_gene_RERF-LC-AI.txt.gz"),
                        sep="\t",
                    )
                    ctrl_cols = [
                        "RERF-LC-AI_control_1st_Mapped_Reads",
                        "RERF-LC-AI_control_2nd_Mapped_Reads",
                        "RERF-LC-AI_control_3rd_Mapped_Reads",
                    ]
                    trt_cols = [
                        "RERF-LC-AI_Maspin_1st_Mapped_Reads",
                        "RERF-LC-AI_Maspin_2nd_Mapped_Reads",
                        "RERF-LC-AI_Maspin_3rd_Mapped_Reads",
                    ]
                    mat, rep = harmonize_expression_matrix(
                        df,
                        target_genes,
                        sample_columns=ctrl_cols + trt_cols,
                        id_column="GeneID",
                        symbol_column="GeneSymbol",
                        id_type="entrez_gene_id",
                        aggregation="sum",
                        annotation_index=annotation_index,
                        study_id=cid,
                    )
            reports[cid] = rep.to_dict()
            records.append(
                build_contrast_from_matrices(
                    contrast_cfg=c_cfg,
                    accession=accession,
                    stratum=stratum,
                    assay_type=assay_type,
                    target_genes=target_genes,
                    ctrl_matrix=mat[:, : len(ctrl_cols)],
                    trt_matrix=mat[:, len(ctrl_cols) :],
                    report=rep,
                    prefer_pydeseq2=prefer_pydeseq2,
                )
            )
        return records, reports

    if accession == "GSE237935":
        df = parse_ncbi_grch38_counts(_find_study_file(study_dir, "GSE237935_raw_counts_GRCh38.p13_NCBI.tsv.gz"))
        for c_cfg in contrasts_cfg:
            ctrl_cols = list(c_cfg["control_gsms"])
            trt_cols = list(c_cfg["treated_gsms"])
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=ctrl_cols + trt_cols,
                id_column="GeneID",
                id_type="entrez_gene_id",
                aggregation="sum",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
            reports[str(c_cfg["id"])] = rep.to_dict()
            records.append(
                build_contrast_from_matrices(
                    contrast_cfg=c_cfg,
                    accession=accession,
                    stratum=stratum,
                    assay_type=assay_type,
                    target_genes=target_genes,
                    ctrl_matrix=mat[:, : len(ctrl_cols)],
                    trt_matrix=mat[:, len(ctrl_cols) :],
                    report=rep,
                    prefer_pydeseq2=prefer_pydeseq2,
                )
            )
        return records, reports

    if accession == "GSE150300":
        ncbi_path = study_dir / "GSE150300_raw_counts_GRCh38.p13_NCBI.tsv.gz"
        c_cfg = contrasts_cfg[0]
        if ncbi_path.is_file():
            df = parse_ncbi_grch38_counts(ncbi_path)
            ctrl_cols = list(c_cfg["control_gsms"])
            trt_cols = list(c_cfg["treated_gsms"])
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=ctrl_cols + trt_cols,
                id_column="GeneID",
                id_type="entrez_gene_id",
                aggregation="sum",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
        else:
            df = parse_gse150300_xlsx(_find_study_file(study_dir, "GSE150300_Raw_data_and_Normalized_counts.xlsx"))
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=["H1703_ctrl_rc", "H1703_ifng_rc"],
                id_column="Gene symbol",
                id_type="hgnc_symbol",
                aggregation="sum",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
        reports[str(c_cfg["id"])] = rep.to_dict()
        records.append(
            build_contrast_from_matrices(
                contrast_cfg=c_cfg,
                accession=accession,
                stratum=stratum,
                assay_type=assay_type,
                target_genes=target_genes,
                ctrl_matrix=mat[:, :1],
                trt_matrix=mat[:, 1:2],
                report=rep,
                prefer_pydeseq2=False,
            )
        )
        return records, reports

    if accession == "GSE162676":
        lfc_path = _find_study_file(study_dir, "GSE162676_DESeq2_output.concat.allsamples.txt.gz")
        ncbi_path = study_dir / "GSE162676_raw_counts_GRCh38.p13_NCBI.tsv.gz"
        lfc_tables, ncbi_df, excluded_samples = parse_gse162676_prmt1i(
            lfc_path,
            ncbi_raw_counts_path=ncbi_path if ncbi_path.is_file() else None,
        )
        for c_cfg in contrasts_cfg:
            sname = str(c_cfg["sample_name"])
            if sname not in lfc_tables:
                continue
            sub_df = lfc_tables[sname]
            cid = str(c_cfg["id"])
            lfc_vec, lfc_rep = harmonize_gene_vector(
                sub_df,
                target_genes,
                value_column="Log2FoldChange",
                id_column="geneNames",
                symbol_column="HGNC_symbol",
                id_type="ensembl_no_version",
                aggregation="mean",
                annotation_index=annotation_index,
                study_id=cid,
            )
            padj_vec, _ = harmonize_gene_vector(
                sub_df,
                target_genes,
                value_column="adj.pval",
                id_column="geneNames",
                symbol_column="HGNC_symbol",
                id_type="ensembl_no_version",
                aggregation="mean",
                annotation_index=annotation_index,
                study_id=cid,
                fill_value=np.nan,
            )
            baseline_gsms = [g for g in c_cfg.get("baseline_gsms", []) if ncbi_df is not None and g in ncbi_df.columns]
            if baseline_gsms and ncbi_df is not None:
                base_mat, _ = harmonize_expression_matrix(
                    ncbi_df,
                    target_genes,
                    sample_columns=baseline_gsms,
                    id_column="GeneID",
                    id_type="entrez_gene_id",
                    aggregation="sum",
                    annotation_index=annotation_index,
                    study_id=f"{cid}_baseline",
                )
                ctrl_log1p = np.mean(counts_to_log1p_cp10k(base_mat), axis=1).astype(np.float32)
                ctrl_log2 = np.mean(counts_to_log2_cpm(base_mat), axis=1).astype(np.float32)
                baseline_src = "ncbi_matched_dmso"
            elif external_baselines and str(c_cfg["cell_line"]) in external_baselines:
                ctrl_log1p, ctrl_log2 = external_baselines[str(c_cfg["cell_line"])]
                baseline_src = "external_fallback"
            else:
                ctrl_log1p = np.zeros(len(target_genes), dtype=np.float32)
                ctrl_log2 = np.zeros(len(target_genes), dtype=np.float32)
                baseline_src = "external_fallback_missing"

            reports[cid] = lfc_rep.to_dict()
            rec = build_contrast_from_matrices(
                contrast_cfg=c_cfg,
                accession=accession,
                stratum=stratum,
                assay_type=assay_type,
                target_genes=target_genes,
                ctrl_matrix=ctrl_log2[:, None],
                trt_matrix=(ctrl_log2 + lfc_vec)[:, None],
                report=lfc_rep,
                is_log2=True,
                precomputed_lfc=lfc_vec,
                precomputed_padj=padj_vec,
                precomputed_method="author_deseq2_lfc",
                baseline_source=baseline_src,
                prefer_pydeseq2=False,
                extra_metadata={"excluded_samples": excluded_samples},
            )
            rec.ctrl_log1p_cp10k = ctrl_log1p.astype(np.float32)
            records.append(rec)
        return records, reports

    # Standard tabular raw count studies:
    # GSE192870, GSE227899, GSE302469, GSE247512, GSE354489, GSE307172, GSE352065
    table_specs: dict[str, tuple[str, str | None, str, str | None, str]] = {
        "GSE192870": ("GSE192870_Gene_expression.txt.gz", "\t", "Gene ID", "Gene Name", "ensembl_no_version"),
        "GSE227899": ("GSE227899_read_counts.txt.gz", "\t", "Gene", None, "hgnc_symbol"),
        "GSE302469": ("GSE302469_H1703_SAHA_expression.txt.gz", "\t", "gene_id", "gene_name", "ensembl_no_version"),
        "GSE247512": ("GSE247512_gene_count.csv.gz", ",", "gene_id", None, "mixed_ensembl_pipe_hgnc"),
        "GSE354489": ("GSE354489_SKMES1-expression-matrix.tsv.gz", "\t", "gene_id", "gene_name", "ensembl_no_version"),
        "GSE307172": ("GSE307172_counts_anno.csv.gz", ",", "id", "gene_Dbxref", "hgnc_symbol"),
        "GSE352065": ("GSE352065_Calu1_15samples_gene_counts.tsv.gz", "\t", "gene_id", "GeneSymbol", "ensembl_no_version"),
    }
    if accession not in table_specs:
        raise ValueError(f"Unsupported Tier 2 RNA-seq study accession: {accession!r}")

    fname, sep, id_col, sym_col, id_type = table_specs[accession]
    df = parse_delimited_table(_find_study_file(study_dir, fname), sep=sep)
    for c_cfg in contrasts_cfg:
        ctrl_cols = list(c_cfg["control_columns"])
        trt_cols = list(c_cfg["treated_columns"])
        # For GSE307172, id_col is HGNC symbol ('id') and secondary is Entrez ('gene_Dbxref')
        if accession == "GSE307172":
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=ctrl_cols + trt_cols,
                id_column="gene_Dbxref",
                symbol_column="id",
                id_type="entrez_gene_id",
                aggregation="sum",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
        else:
            mat, rep = harmonize_expression_matrix(
                df,
                target_genes,
                sample_columns=ctrl_cols + trt_cols,
                id_column=id_col,
                symbol_column=sym_col,
                id_type=id_type,
                aggregation="sum",
                annotation_index=annotation_index,
                study_id=str(c_cfg["id"]),
            )
        reports[str(c_cfg["id"])] = rep.to_dict()
        records.append(
            build_contrast_from_matrices(
                contrast_cfg=c_cfg,
                accession=accession,
                stratum=stratum,
                assay_type=assay_type,
                target_genes=target_genes,
                ctrl_matrix=mat[:, : len(ctrl_cols)],
                trt_matrix=mat[:, len(ctrl_cols) :],
                report=rep,
                prefer_pydeseq2=prefer_pydeseq2,
            )
        )
    return records, reports


# ---------------------------------------------------------------------------
# Atomic Bundle & Per-Study Checkpoint Serialization
# ---------------------------------------------------------------------------


def _serialize_contrasts_npz(
    path: Path,
    genes: Sequence[str],
    contrasts: Sequence[Tier2ContrastRecord],
    gene_reports: Mapping[str, dict[str, Any]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "genes": [str(g).upper() for g in genes],
        "contrasts": [
            {
                **c.manifest_row(),
                "extra_metadata": c.extra_metadata,
            }
            for c in contrasts
        ],
        "gene_reports": dict(gene_reports),
    }
    bundle = Tier2LUSCBundle(genes=meta["genes"], contrasts=list(contrasts), gene_reports=dict(gene_reports))

    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".npz")
    os.close(fd)
    try:
        np.savez_compressed(
            tmp_name,
            ctrl_log1p_cp10k=bundle.ctrl_log1p_cp10k_matrix(),
            ctrl_log2_cpm=bundle.ctrl_log2_cpm_matrix(),
            pert_log2_cpm=bundle.pert_log2_cpm_matrix(),
            delta_lfc=bundle.delta_lfc_matrix(),
            padj=bundle.padj_matrix(),
            metadata_json=np.array(json.dumps(meta)),
        )
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
    return path


def _deserialize_contrasts_npz(path: str | Path) -> Tier2LUSCBundle:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        genes = list(meta["genes"])
        ctrl_log1p = np.asarray(data["ctrl_log1p_cp10k"], dtype=np.float32)
        ctrl_log2 = np.asarray(data["ctrl_log2_cpm"], dtype=np.float32)
        pert_log2 = np.asarray(data["pert_log2_cpm"], dtype=np.float32)
        delta_lfc = np.asarray(data["delta_lfc"], dtype=np.float32)
        padj = np.asarray(data["padj"], dtype=np.float32)

        contrasts: list[Tier2ContrastRecord] = []
        for idx, row in enumerate(meta["contrasts"]):
            shr = row.get("split_half_r")
            contrasts.append(
                Tier2ContrastRecord(
                    contrast_id=str(row["contrast_id"]),
                    accession=str(row["accession"]),
                    stratum=str(row["stratum"]),
                    assay_type=str(row["assay_type"]),
                    cell_line=str(row["cell_line"]),
                    perturbation=str(row["perturbation"]),
                    perturbation_type=str(row["perturbation_type"]),
                    dose=str(row["dose"]),
                    timepoint=str(row["timepoint"]),
                    n_ctrl=int(row["n_ctrl"]),
                    n_pert=int(row["n_pert"]),
                    ready_for_deseq2=bool(row["ready_for_deseq2"]),
                    de_method=str(row["de_method"]),
                    sign_flipped=bool(row["sign_flipped"]),
                    in_original_plan=bool(row["in_original_plan"]),
                    bonus_unseen_lusc=bool(row["bonus_unseen_lusc"]),
                    ctrl_log1p_cp10k=ctrl_log1p[idx],
                    ctrl_log2_cpm=ctrl_log2[idx],
                    pert_log2_cpm=pert_log2[idx],
                    delta_lfc=delta_lfc[idx],
                    padj=padj[idx],
                    mapped_genes=int(row["mapped_genes"]),
                    gene_coverage_frac=float(row["gene_coverage_frac"]),
                    split_half_r=float("nan") if shr is None else float(shr),
                    n_degs_fdr05=int(row["n_degs_fdr05"]),
                    n_degs_fdr05_lfc05=int(row["n_degs_fdr05_lfc05"]),
                    pca_separable=row.get("pca_separable"),
                    gate2_pass=bool(row["gate2_pass"]),
                    gate2_reason=str(row["gate2_reason"]),
                    baseline_source=str(row.get("baseline_source", "study_matched")),
                    extra_metadata=dict(row.get("extra_metadata", {})),
                )
            )
        return Tier2LUSCBundle(
            genes=genes,
            contrasts=contrasts,
            gene_reports=dict(meta.get("gene_reports", {})),
        )


def save_tier2_bundle(
    bundle: Tier2LUSCBundle,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Atomically write `tier2_lusc_contrasts.npz`, `tier2_lusc_manifest.csv`, and `tier2_gate2_qc_report.json`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    npz_path = _serialize_contrasts_npz(
        dest / BUNDLE_NPZ_FILENAME,
        genes=bundle.genes,
        contrasts=bundle.contrasts,
        gene_reports=bundle.gene_reports,
    )

    manifest_path = dest / MANIFEST_CSV_FILENAME
    fd_csv, tmp_csv = tempfile.mkstemp(dir=str(dest), suffix=".csv")
    os.close(fd_csv)
    try:
        with open(tmp_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
            writer.writeheader()
            for c in bundle.contrasts:
                writer.writerow(c.manifest_row())
        os.replace(tmp_csv, manifest_path)
    finally:
        if os.path.exists(tmp_csv):
            os.remove(tmp_csv)

    n_pass = sum(1 for c in bundle.contrasts if c.gate2_pass)
    n_bonus = sum(1 for c in bundle.contrasts if c.bonus_unseen_lusc)
    n_deseq2 = sum(1 for c in bundle.contrasts if c.ready_for_deseq2)
    qc_report = {
        "n_genes": len(bundle.genes),
        "n_contrasts": len(bundle.contrasts),
        "n_in_original_plan": sum(1 for c in bundle.contrasts if c.in_original_plan),
        "n_bonus_unseen_lusc": n_bonus,
        "n_deseq2_ready": n_deseq2,
        "n_gate2_pass": n_pass,
        "n_gate2_fail": len(bundle.contrasts) - n_pass,
        "contrasts": [c.manifest_row() for c in bundle.contrasts],
        "gene_harmonization_reports": bundle.gene_reports,
    }
    qc_path = dest / GATE2_QC_JSON_FILENAME
    fd_json, tmp_json = tempfile.mkstemp(dir=str(dest), suffix=".json")
    os.close(fd_json)
    try:
        Path(tmp_json).write_text(json.dumps(qc_report, indent=2), encoding="utf-8")
        os.replace(tmp_json, qc_path)
    finally:
        if os.path.exists(tmp_json):
            os.remove(tmp_json)

    return {
        "bundle_npz": npz_path,
        "manifest_csv": manifest_path,
        "qc_report_json": qc_path,
    }


def load_tier2_bundle(path_or_dir: str | Path) -> Tier2LUSCBundle:
    """Load a cached `Tier2LUSCBundle` from either its directory or `.npz` file path."""
    p = Path(path_or_dir)
    npz_path = p / BUNDLE_NPZ_FILENAME if p.is_dir() else p
    return _deserialize_contrasts_npz(npz_path)


def load_tier2_config(config_path: str | Path) -> dict[str, Any]:
    """Load the `tier2` section from `configs/datasets.yaml`."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if "tier2" not in raw:
        raise KeyError(f"Missing 'tier2' section in {config_path}.")
    return dict(raw["tier2"])


def list_tier2_rnaseq_studies(tier2_cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return all 17 Tier 2 RNA-seq study configs (16 primary studies + GSE162676 audit arm)."""
    studies = [dict(s) for s in tier2_cfg.get("studies", [])]
    for arm in tier2_cfg.get("audit_arms", []):
        if str(arm.get("accession")) == "GSE162676":
            studies.append(dict(arm))
    return studies


def run_tier2_harmonization(
    *,
    tier2_cfg: Mapping[str, Any],
    raw_dir: str | Path,
    out_dir: str | Path,
    target_genes: Sequence[str],
    annotation_index: GeneAnnotationIndex | None = None,
    studies: Sequence[str] | None = None,
    include_bonus: bool = True,
    prefer_pydeseq2: bool = True,
    force: bool = False,
) -> tuple[Tier2LUSCBundle, dict[str, Path]]:
    """Resumable per-study harmonization, DE, Gate 2 QC, and atomic bundle export."""
    raw_root = Path(raw_dir)
    out_root = Path(out_dir)
    ckpt_dir = out_root / "study_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if annotation_index is None:
        annot_path = raw_root / "annot" / "Human.GRCh38.p13.annot.tsv.gz"
        if not annot_path.is_file():
            download_geo_file(
                str(tier2_cfg.get("ncbi_grch38_annotation_url", NCBI_GRCH38_ANNOT_URL)),
                annot_path,
            )
        annotation_index = GeneAnnotationIndex.from_ncbi_annot_tsv(annot_path)

    all_studies = list_tier2_rnaseq_studies(tier2_cfg)
    selected_set = {s.strip().upper() for s in studies} if studies else None
    ordered_studies = [
        s for s in all_studies if selected_set is None or str(s["accession"]).upper() in selected_set
    ]

    # Ensure GSE180712 runs before GSE162676 so its LK-2 control baseline can serve as fallback
    ordered_studies.sort(key=lambda s: (1 if str(s["accession"]) == "GSE162676" else 0))

    all_contrasts: list[Tier2ContrastRecord] = []
    all_reports: dict[str, dict[str, Any]] = {}
    external_baselines: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for study_cfg in ordered_studies:
        acc = str(study_cfg["accession"])
        suffix = "with_bonus" if include_bonus else "in_plan"
        ckpt_path = ckpt_dir / f"{acc}_{suffix}.npz"
        if not force and ckpt_path.is_file():
            cached = _deserialize_contrasts_npz(ckpt_path)
            study_recs = cached.contrasts
            study_reps = cached.gene_reports
        else:
            study_recs, study_reps = process_tier2_study(
                study_cfg,
                raw_dir=raw_root,
                target_genes=target_genes,
                annotation_index=annotation_index,
                include_bonus=include_bonus,
                prefer_pydeseq2=prefer_pydeseq2,
                external_baselines=external_baselines,
            )
            _serialize_contrasts_npz(ckpt_path, target_genes, study_recs, study_reps)

        for rec in study_recs:
            if rec.accession == "GSE180712" and rec.cell_line == "LK-2":
                external_baselines["LK-2"] = (rec.ctrl_log1p_cp10k, rec.ctrl_log2_cpm)
        all_contrasts.extend(study_recs)
        all_reports.update(study_reps)

    bundle = Tier2LUSCBundle(
        genes=[str(g).upper() for g in target_genes],
        contrasts=all_contrasts,
        gene_reports=all_reports,
    )
    written = save_tier2_bundle(bundle, out_root)
    return bundle, written
