"""Gene identifier harmonization onto CellGemma's canonical HGNC protein-coding gene ordering."""

from __future__ import annotations

import gzip
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

NCBI_GRCH38_ANNOT_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/annot/Human.GRCh38.p13.annot.tsv.gz"
)
CANONICAL_TAHOE_GENE_COUNT = 19720

_ENSEMBL_RE = re.compile(r"^(?:gene:)?(ENSG\d+)(?:\.\d+)?$", re.IGNORECASE)
_INT_RE = re.compile(r"^(\d+)(?:\.0+)?$")
_EMPTY_TOKENS = frozenset({"", "NA", "NAN", "NONE", "NULL", "-", "---", "."})


@dataclass
class GeneHarmonizationReport:
    """Per-study gene mapping coverage and duplicate collapse report."""

    study_id: str
    id_type: str
    aggregation_mode: str
    n_input_rows: int
    n_mapped_rows: int
    n_target_genes: int
    mapped_genes: int
    coverage_frac: float
    duplicate_genes_collapsed: int
    unmapped_examples: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def strip_ensembl_version(raw: str) -> str:
    """Strip optional `gene:` prefix and `.version` suffix from an Ensembl gene ID."""
    cleaned = str(raw).strip()
    if cleaned.lower().startswith("gene:"):
        cleaned = cleaned[5:]
    if "." in cleaned and cleaned.upper().startswith("ENSG"):
        cleaned = cleaned.split(".", 1)[0]
    return cleaned.upper()


def parse_gencode_pipe_name(raw: str) -> tuple[str | None, str | None]:
    """Parse GENCODE Salmon `Name` field (`ENST|ENSG|...|...|tx_name|SYMBOL|len|biotype|`).

    Returns `(hgnc_symbol_or_None, unversioned_ensembl_or_None)`.
    """
    parts = [p.strip() for p in str(raw).split("|")]
    symbol: str | None = None
    ensembl: str | None = None
    if len(parts) >= 6:
        cand_sym = parts[5].upper()
        if cand_sym and cand_sym not in _EMPTY_TOKENS:
            symbol = cand_sym
    if len(parts) >= 2:
        m = _ENSEMBL_RE.match(parts[1])
        if m:
            ensembl = m.group(1).upper()
    return symbol, ensembl


def parse_mixed_ensembl_pipe_hgnc(raw: str) -> tuple[str | None, str | None]:
    """Parse GSE247512 mixed `ENSG...|SYMBOL` or bare `ENSG...` identifier.

    Returns `(hgnc_symbol_or_None, unversioned_ensembl_or_None)`.
    """
    text = str(raw).strip()
    if "|" in text:
        left, right = text.split("|", 1)
        left_clean = left.strip()
        right_clean = right.strip().upper()
        m = _ENSEMBL_RE.match(left_clean)
        ensembl = m.group(1).upper() if m else None
        symbol = right_clean if right_clean and right_clean not in _EMPTY_TOKENS else None
        return symbol, ensembl
    m = _ENSEMBL_RE.match(text)
    if m:
        return None, m.group(1).upper()
    upper = text.upper()
    if upper and upper not in _EMPTY_TOKENS:
        return upper, None
    return None, None


class GeneAnnotationIndex:
    """Lookup index mapping Ensembl, Entrez GeneID, and HGNC aliases to canonical symbols."""

    def __init__(
        self,
        entrez_to_symbol: Mapping[str, str] | None = None,
        ensembl_to_symbol: Mapping[str, str] | None = None,
        alias_to_symbol: Mapping[str, str] | None = None,
        canonical_symbols: Sequence[str] | set[str] | None = None,
    ) -> None:
        self.entrez_to_symbol: dict[str, str] = {
            str(k).strip(): str(v).strip().upper()
            for k, v in (entrez_to_symbol or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self.ensembl_to_symbol: dict[str, str] = {
            strip_ensembl_version(str(k)): str(v).strip().upper()
            for k, v in (ensembl_to_symbol or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self.canonical_symbols: set[str] = {
            str(s).strip().upper() for s in (canonical_symbols or ()) if str(s).strip()
        }
        self.canonical_symbols.update(self.entrez_to_symbol.values())
        self.canonical_symbols.update(self.ensembl_to_symbol.values())
        # Never allow an alias to shadow a canonical HGNC symbol
        self.alias_to_symbol: dict[str, str] = {}
        for alias, sym in (alias_to_symbol or {}).items():
            a = str(alias).strip().upper()
            s = str(sym).strip().upper()
            if a and s and a not in self.canonical_symbols:
                self.alias_to_symbol[a] = s

    @classmethod
    def from_mappings(
        cls,
        entrez_to_symbol: Mapping[str, str] | None = None,
        ensembl_to_symbol: Mapping[str, str] | None = None,
        alias_to_symbol: Mapping[str, str] | None = None,
        canonical_symbols: Sequence[str] | set[str] | None = None,
    ) -> GeneAnnotationIndex:
        return cls(
            entrez_to_symbol=entrez_to_symbol,
            ensembl_to_symbol=ensembl_to_symbol,
            alias_to_symbol=alias_to_symbol,
            canonical_symbols=canonical_symbols,
        )

    @classmethod
    def from_ncbi_annot_tsv(cls, path: str | Path) -> GeneAnnotationIndex:
        """Build an index from NCBI `Human.GRCh38.p13.annot.tsv.gz` (or plain TSV)."""
        file_path = Path(path)
        opener = gzip.open if file_path.suffix == ".gz" else open
        with opener(file_path, "rt", encoding="utf-8", errors="replace") as handle:
            df = pd.read_csv(handle, sep="\t", dtype=str, keep_default_na=False)

        col_map = {c.strip().lower(): c for c in df.columns}
        gene_id_col = col_map.get("geneid")
        symbol_col = col_map.get("symbol")
        ensembl_col = col_map.get("ensemblgeneid")
        syn_col = col_map.get("synonyms")

        if symbol_col is None:
            raise ValueError(
                f"NCBI annotation file {file_path} is missing required 'Symbol' column "
                f"(found columns: {list(df.columns)})."
            )

        entrez_map: dict[str, str] = {}
        ensembl_map: dict[str, str] = {}
        canonical: set[str] = set()
        alias_candidates: dict[str, set[str]] = {}

        for row in df.itertuples(index=False):
            sym_raw = getattr(row, symbol_col, "") if symbol_col.isidentifier() else ""
            if not sym_raw:
                sym_raw = str(row[df.columns.get_loc(symbol_col)])
            sym = str(sym_raw).strip().upper()
            if not sym or sym in _EMPTY_TOKENS:
                continue
            canonical.add(sym)

            if gene_id_col is not None:
                gid_raw = str(row[df.columns.get_loc(gene_id_col)]).strip()
                m_int = _INT_RE.match(gid_raw)
                if m_int:
                    entrez_map[m_int.group(1)] = sym

            if ensembl_col is not None:
                ens_raw = str(row[df.columns.get_loc(ensembl_col)]).strip()
                if ens_raw and ens_raw.upper() not in _EMPTY_TOKENS:
                    for token in re.split(r"[|;,\s]+", ens_raw):
                        m_ens = _ENSEMBL_RE.match(token.strip())
                        if m_ens:
                            ensembl_map.setdefault(m_ens.group(1).upper(), sym)

            if syn_col is not None:
                syn_raw = str(row[df.columns.get_loc(syn_col)]).strip()
                if syn_raw and syn_raw.upper() not in _EMPTY_TOKENS:
                    for token in re.split(r"[|;,]+", syn_raw):
                        a = token.strip().upper()
                        if a and a not in _EMPTY_TOKENS:
                            alias_candidates.setdefault(a, set()).add(sym)

        # Keep only unambiguous synonyms that do not collide with canonical HGNC symbols
        unambiguous_aliases = {
            alias: next(iter(syms))
            for alias, syms in alias_candidates.items()
            if len(syms) == 1 and alias not in canonical
        }

        return cls(
            entrez_to_symbol=entrez_map,
            ensembl_to_symbol=ensembl_map,
            alias_to_symbol=unambiguous_aliases,
            canonical_symbols=canonical,
        )

    def _accept(self, symbol: str | None, target_vocab: set[str] | None) -> str | None:
        if not symbol:
            return None
        s = symbol.strip().upper()
        if not s or s in _EMPTY_TOKENS:
            return None
        if target_vocab is None:
            return s
        if s in target_vocab:
            return s
        aliased = self.alias_to_symbol.get(s)
        if aliased and aliased in target_vocab:
            return aliased
        return None

    def resolve_id(
        self,
        raw_id: Any,
        *,
        id_type: str = "auto",
        fallback_symbol: Any = None,
        target_vocab: set[str] | None = None,
    ) -> str | None:
        """Resolve a raw gene/transcript ID (plus optional symbol column) to a canonical HGNC symbol."""
        raw_str = "" if raw_id is None or (isinstance(raw_id, float) and np.isnan(raw_id)) else str(raw_id).strip()
        fb_str = (
            ""
            if fallback_symbol is None
            or (isinstance(fallback_symbol, float) and np.isnan(fallback_symbol))
            else str(fallback_symbol).strip()
        )

        # 1. Fast path: if an explicit HGNC fallback symbol already directly hits target_vocab
        if fb_str and fb_str.upper() not in _EMPTY_TOKENS:
            fb_up = fb_str.upper()
            if target_vocab is not None and fb_up in target_vocab:
                return fb_up

        if not raw_str or raw_str.upper() in _EMPTY_TOKENS:
            return self._accept(fb_str, target_vocab)

        mode = id_type.lower()

        # 2. GENCODE pipe-delimited Salmon transcript header (GSE283955)
        if mode in ("pipe_gencode", "pipe_gencode_enst_ensg_symbol_biotype") or (
            mode == "auto" and raw_str.count("|") >= 5
        ):
            sym, ens = parse_gencode_pipe_name(raw_str)
            hit = self._accept(sym, target_vocab)
            if hit:
                return hit
            if ens:
                hit = self._accept(self.ensembl_to_symbol.get(ens), target_vocab)
                if hit:
                    return hit
            return self._accept(fb_str, target_vocab)

        # 3. Mixed Ensembl | HGNC pipe IDs (GSE247512)
        if mode in ("mixed_ensembl_pipe_hgnc", "mixed_ensembl_no_version_and_pipe_hgnc") or (
            mode == "auto" and "|" in raw_str and raw_str.count("|") == 1
        ):
            sym, ens = parse_mixed_ensembl_pipe_hgnc(raw_str)
            hit = self._accept(sym, target_vocab)
            if hit:
                return hit
            if ens:
                hit = self._accept(self.ensembl_to_symbol.get(ens), target_vocab)
                if hit:
                    return hit
            return self._accept(fb_str, target_vocab)

        # 4. Ensembl (versioned or unversioned)
        m_ens = _ENSEMBL_RE.match(raw_str)
        if m_ens or mode in ("ensembl", "ensembl_with_version", "ensembl_no_version"):
            ens = m_ens.group(1).upper() if m_ens else strip_ensembl_version(raw_str)
            hit = self._accept(self.ensembl_to_symbol.get(ens), target_vocab)
            if hit:
                return hit
            return self._accept(fb_str, target_vocab)

        # 5. Entrez GeneID (numeric)
        m_int = _INT_RE.match(raw_str)
        if m_int and mode in ("auto", "entrez", "entrez_gene_id", "entrez_id"):
            hit = self._accept(self.entrez_to_symbol.get(m_int.group(1)), target_vocab)
            if hit:
                return hit
            return self._accept(fb_str, target_vocab)

        # 6. Direct HGNC symbol (with alias fallback)
        hit = self._accept(raw_str, target_vocab)
        if hit:
            return hit
        if fb_str:
            hit = self._accept(fb_str, target_vocab)
            if hit:
                return hit
        return None


def harmonize_expression_matrix(
    df: pd.DataFrame,
    target_genes: Sequence[str],
    *,
    sample_columns: Sequence[str],
    id_column: str | None = None,
    symbol_column: str | None = None,
    id_type: str = "auto",
    aggregation: str = "sum",
    annotation_index: GeneAnnotationIndex | None = None,
    study_id: str = "",
    fill_value: float = 0.0,
) -> tuple[np.ndarray, GeneHarmonizationReport]:
    """Harmonize a gene-by-sample DataFrame onto `target_genes` in exact canonical order.

    Args:
        df: Input expression DataFrame (rows = genes/transcripts, columns include `sample_columns`).
        target_genes: Canonical target gene ordering (e.g. CellGemma's 19,720 uppercase HGNC symbols).
        sample_columns: Ordered list of numeric sample columns to align.
        id_column: Primary gene/transcript ID column name (uses `df.index` when None).
        symbol_column: Optional secondary HGNC symbol column (e.g. `Gene Name` alongside Ensembl ID).
        id_type: One of `"auto"`, `"ensembl_with_version"`, `"ensembl_no_version"`,
            `"entrez_gene_id"`, `"hgnc_symbol"`, `"pipe_gencode"`, `"mixed_ensembl_pipe_hgnc"`.
        aggregation: Duplicate collapse mode — `"sum"` (counts, expected counts, Salmon NumReads)
            or `"mean"` (log2CPM, gene-level TPM, LFCs).
        annotation_index: Optional `GeneAnnotationIndex` for Ensembl/Entrez/synonym resolution.
        study_id: Study/contrast label recorded on the coverage report.
        fill_value: Value for target genes absent from the input study (default `0.0`).

    Returns:
        `(aligned_matrix, report)` where `aligned_matrix` has shape `(len(target_genes), len(sample_columns))`
        and dtype `float32`.
    """
    if aggregation not in ("sum", "mean"):
        raise ValueError(f"Unsupported aggregation={aggregation!r}; expected 'sum' or 'mean'.")
    missing_cols = [c for c in sample_columns if c not in df.columns]
    if missing_cols:
        raise KeyError(
            f"Missing sample columns in {study_id or 'input DataFrame'}: {missing_cols[:5]}"
        )

    canonical_genes = [str(g).strip().upper() for g in target_genes]
    gene_to_idx = {g: i for i, g in enumerate(canonical_genes)}
    target_vocab = set(gene_to_idx.keys())
    index = annotation_index if annotation_index is not None else GeneAnnotationIndex()

    raw_ids = df[id_column].tolist() if id_column is not None else df.index.tolist()
    fb_symbols = (
        df[symbol_column].tolist()
        if symbol_column is not None and symbol_column in df.columns
        else [None] * len(raw_ids)
    )

    numeric_block = (
        df.loc[:, list(sample_columns)]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )

    n_target = len(canonical_genes)
    n_samples = len(sample_columns)
    accum = np.zeros((n_target, n_samples), dtype=np.float64)
    counts = np.zeros((n_target, n_samples), dtype=np.int64)
    row_hits = np.zeros(n_target, dtype=np.int64)

    n_mapped_rows = 0
    unmapped_examples: list[str] = []
    seen_unmapped: set[str] = set()

    for row_idx, (rid, fb) in enumerate(zip(raw_ids, fb_symbols)):
        resolved = index.resolve_id(
            rid,
            id_type=id_type,
            fallback_symbol=fb,
            target_vocab=target_vocab,
        )
        if resolved is None:
            raw_label = str(rid).strip()
            if raw_label and raw_label not in seen_unmapped and len(unmapped_examples) < 20:
                seen_unmapped.add(raw_label)
                unmapped_examples.append(raw_label)
            continue

        t_idx = gene_to_idx[resolved]
        vals = numeric_block[row_idx]
        finite = np.isfinite(vals)
        if np.any(finite):
            accum[t_idx, finite] += vals[finite]
            counts[t_idx, finite] += 1
        row_hits[t_idx] += 1
        n_mapped_rows += 1

    out = np.full((n_target, n_samples), fill_value, dtype=np.float32)
    if aggregation == "sum":
        has_val = counts > 0
        out[has_val] = accum[has_val].astype(np.float32)
    else:
        has_val = counts > 0
        out[has_val] = (accum[has_val] / counts[has_val]).astype(np.float32)

    mapped_genes = int(np.sum(row_hits > 0))
    duplicate_genes = int(np.sum(row_hits > 1))
    coverage_frac = float(mapped_genes / n_target) if n_target > 0 else 0.0

    report = GeneHarmonizationReport(
        study_id=study_id,
        id_type=id_type,
        aggregation_mode=aggregation,
        n_input_rows=len(raw_ids),
        n_mapped_rows=n_mapped_rows,
        n_target_genes=n_target,
        mapped_genes=mapped_genes,
        coverage_frac=coverage_frac,
        duplicate_genes_collapsed=duplicate_genes,
        unmapped_examples=unmapped_examples,
    )
    return out, report


def harmonize_gene_vector(
    df: pd.DataFrame,
    target_genes: Sequence[str],
    *,
    value_column: str,
    id_column: str | None = None,
    symbol_column: str | None = None,
    id_type: str = "auto",
    aggregation: str = "mean",
    annotation_index: GeneAnnotationIndex | None = None,
    study_id: str = "",
    fill_value: float = 0.0,
) -> tuple[np.ndarray, GeneHarmonizationReport]:
    """Harmonize a single gene-level vector (e.g. LFC or padj) onto `target_genes`."""
    mat, report = harmonize_expression_matrix(
        df,
        target_genes=target_genes,
        sample_columns=[value_column],
        id_column=id_column,
        symbol_column=symbol_column,
        id_type=id_type,
        aggregation=aggregation,
        annotation_index=annotation_index,
        study_id=study_id,
        fill_value=fill_value,
    )
    return mat[:, 0], report
