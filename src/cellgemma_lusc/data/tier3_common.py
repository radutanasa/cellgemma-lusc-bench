"""Shared Tier 3 clinical cohort utilities, CellGemma normalization, persistence, and Gate 5 QC."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy import sparse as sp

TIER3_TARGET_SUM = 1543.0
TIER3_MICRO_PSEUDOBULK_CELLS = 20
CANONICAL_COMPARTMENTS: tuple[str, ...] = (
    "t_nk",
    "b_plasma",
    "myeloid",
    "epithelial_tumor",
    "stromal",
    "other",
)
COMPARTMENT_MARKERS: dict[str, tuple[str, ...]] = {
    "t_nk": ("CD3D", "CD3E", "CD3G", "TRAC", "NKG7", "GNLY", "KLRD1", "CD8A", "CD4"),
    "b_plasma": ("MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGHG1", "SDC1"),
    "myeloid": ("LYZ", "C1QA", "C1QB", "CD68", "CD14", "FCGR3A", "S100A8", "S100A9", "MARCO", "SPP1"),
    "epithelial_tumor": ("EPCAM", "KRT5", "KRT6A", "KRT14", "KRT17", "KRT19", "TP63", "SOX2", "SFN"),
    "stromal": ("COL1A1", "COL1A2", "DCN", "LUM", "PECAM1", "VWF", "CLDN5", "ACTA2", "RGS5"),
}
_DEFAULT_USER_AGENT = "cellgemma-lusc-bench/0.1 (non-browser; NCBI-FTP)"


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


@dataclass
class Tier3ContrastRecord:
    """Metadata for one Tier 3 clinical patient/compartment treatment contrast."""

    contrast_id: str
    cohort_id: str
    patient_id: str
    compartment: str
    contrast_type: str
    treatment_arm: str
    response_label: str
    platform: str
    n_cells_control: int
    n_cells_treated: int
    n_pseudobulks_control: int
    n_pseudobulks_treated: int
    is_leakage_control: bool
    is_primary_chemo_io: bool
    qc_flags: list[str] = field(default_factory=list)
    notes: str = ""

    def to_manifest_row(self) -> dict[str, Any]:
        return {**asdict(self), "qc_flags": json.dumps(list(self.qc_flags))}

    @classmethod
    def from_manifest_row(cls, row: dict[str, str]) -> Tier3ContrastRecord:
        raw_flags = row.get("qc_flags", "").strip()
        flags = (
            [str(x) for x in json.loads(raw_flags)]
            if raw_flags.startswith("[")
            else [tok.strip() for tok in raw_flags.split(";") if tok.strip()]
        )
        return cls(
            contrast_id=str(row["contrast_id"]),
            cohort_id=str(row["cohort_id"]),
            patient_id=str(row["patient_id"]),
            compartment=str(row["compartment"]),
            contrast_type=str(row["contrast_type"]),
            treatment_arm=str(row["treatment_arm"]),
            response_label=str(row["response_label"]),
            platform=str(row["platform"]),
            n_cells_control=int(row["n_cells_control"]),
            n_cells_treated=int(row["n_cells_treated"]),
            n_pseudobulks_control=int(row["n_pseudobulks_control"]),
            n_pseudobulks_treated=int(row["n_pseudobulks_treated"]),
            is_leakage_control=_as_bool(row["is_leakage_control"]),
            is_primary_chemo_io=_as_bool(row["is_primary_chemo_io"]),
            qc_flags=flags,
            notes=str(row.get("notes", "")),
        )


@dataclass
class Tier3CohortBundle:
    """Standardized Tier 3 clinical cohort expression bundle aligned to a common gene space."""

    cohort_id: str
    gene_names: list[str]
    control_expr: np.ndarray
    treated_expr: np.ndarray
    delta_expr: np.ndarray
    records: list[Tier3ContrastRecord]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tier3Gate5QCReport:
    """Structured Gate 5 quality-control report across Tier 3 clinical cohorts."""

    passed: bool
    n_cohorts: int
    n_contrasts: int
    vocab_overlap_tisch: dict[str, float]
    normalization_max_abs_err: float
    cohort_summaries: dict[str, dict[str, Any]]
    warnings: list[str]
    failures: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _atomic_write(path: Path, writer: Callable[[Any], None], *, binary: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        kwargs: dict[str, Any] = {} if binary else {"encoding": "utf-8", "newline": ""}
        with os.fdopen(fd, "wb" if binary else "w", **kwargs) as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def download_ftp_file(
    url: str,
    dest_path: Path,
    *,
    timeout_s: int = 300,
    max_retries: int = 3,
    chunk_size: int = 1 << 20,
    force: bool = False,
) -> Path:
    """Stream-download an NCBI FTP/HTTP file with atomic `.tmp -> replace` caching."""
    cleaned_url = str(url).strip()
    if "www.ncbi.nlm.nih.gov/geo/download/" in cleaned_url:
        raise ValueError(f"Refusing reCAPTCHA-prone URL {cleaned_url!r}; use direct ftp.ncbi.nlm.nih.gov URLs.")
    if max_retries < 1 or chunk_size <= 0:
        raise ValueError("max_retries must be >= 1 and chunk_size must be positive.")

    target = Path(dest_path)
    if not force and target.is_file() and target.stat().st_size > 0:
        return target

    print(f"[tier3-download] Fetching {cleaned_url} -> {target.name} ...", flush=True)
    t_dl = time.perf_counter()
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            def _stream(out: Any) -> None:
                req = urllib.request.Request(cleaned_url, headers={"User-Agent": _DEFAULT_USER_AGENT})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    first = resp.read(min(65536, chunk_size))
                    if not first:
                        raise RuntimeError(f"Empty response from {cleaned_url}")
                    head = first[:512].lstrip().lower()
                    if not target.name.lower().endswith((".html", ".htm")) and (
                        head.startswith((b"<!doctype html", b"<html"))
                        or b"recaptcha" in head
                        or b"cloud armor" in head
                    ):
                        raise RuntimeError(f"Received HTML/reCAPTCHA page from {cleaned_url}")
                    out.write(first)
                    while chunk := resp.read(chunk_size):
                        out.write(chunk)

            saved = _atomic_write(target, _stream, binary=True)
            mb = saved.stat().st_size / (1024 * 1024)
            print(
                f"[tier3-download] Ready {saved.name} ({mb:.1f} MiB in {time.perf_counter() - t_dl:.1f}s)",
                flush=True,
            )
            return saved
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(2.0 * (2**attempt))

    raise RuntimeError(f"Failed to download {cleaned_url} after {max_retries} attempts: {last_err}") from last_err


def deduplicate_gene_symbols(
    gene_names: Sequence[str],
    matrix: sp.csr_matrix,
    *,
    axis: int = 1,
    strategy: str = "sum",
) -> tuple[list[str], sp.csr_matrix]:
    """Deterministically aggregate duplicate HGNC symbols via sparse indicator multiply."""
    if axis not in (0, 1) or strategy not in ("sum", "mean"):
        raise ValueError(f"Invalid axis={axis!r} or strategy={strategy!r}.")
    mat = matrix.tocsr() if sp.issparse(matrix) else sp.csr_matrix(matrix)
    n_orig = len(gene_names)
    if mat.shape[axis] != n_orig:
        raise ValueError(f"len(gene_names)={n_orig} != matrix.shape[{axis}]={mat.shape[axis]}.")
    if n_orig == 0:
        return [], mat

    unique_genes: list[str] = []
    sym_to_idx: dict[str, int] = {}
    orig_to_uniq = np.empty(n_orig, dtype=np.int64)
    counts: list[int] = []
    for i, raw in enumerate(gene_names):
        sym = str(raw).strip()
        if (idx := sym_to_idx.get(sym)) is None:
            idx = len(unique_genes)
            sym_to_idx[sym] = idx
            unique_genes.append(sym)
            counts.append(1)
        else:
            counts[idx] += 1
        orig_to_uniq[i] = idx

    n_uniq = len(unique_genes)
    if n_uniq == n_orig:
        return unique_genes, mat

    orig_idx = np.arange(n_orig, dtype=np.int64)
    if strategy == "sum":
        weights = np.ones(n_orig, dtype=mat.dtype if np.issubdtype(mat.dtype, np.number) else np.float32)
    else:
        dtype = np.float64 if mat.dtype == np.float64 else np.float32
        weights = 1.0 / np.asarray(counts, dtype=dtype)[orig_to_uniq]

    if axis == 1:
        ind = sp.csr_matrix((weights, (orig_idx, orig_to_uniq)), shape=(n_orig, n_uniq))
        return unique_genes, (mat @ ind).tocsr()
    ind = sp.csr_matrix((weights, (orig_to_uniq, orig_idx)), shape=(n_uniq, n_orig))
    return unique_genes, (ind @ mat).tocsr()


def normalize_cellgemma_log1p(
    counts: np.ndarray | sp.csr_matrix,
    *,
    target_sum: float = TIER3_TARGET_SUM,
) -> np.ndarray:
    """Apply exact CellGemma normalization `log1p(x / sum(x) * target_sum)` in float32."""
    if target_sum <= 0.0:
        raise ValueError("target_sum must be positive.")
    scale = float(target_sum)
    if sp.issparse(counts):
        csr = counts.tocsr().astype(np.float64, copy=True)
        if csr.shape[0] == 0:
            return np.zeros(csr.shape, dtype=np.float32)
        if csr.nnz > 0:
            np.maximum(csr.data, 0.0, out=csr.data)
            row_sums = np.asarray(csr.sum(axis=1)).ravel()
            inv = np.where(row_sums > 0.0, scale / np.where(row_sums > 0.0, row_sums, 1.0), 0.0)
            csr.data *= np.repeat(inv, np.diff(csr.indptr))
            np.log1p(csr.data, out=csr.data)
        return csr.toarray().astype(np.float32)

    arr = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    if arr.ndim == 1:
        total = float(arr.sum())
        return np.zeros_like(arr, dtype=np.float32) if total <= 0.0 else np.log1p(arr * (scale / total)).astype(np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == 0:
            return np.zeros(arr.shape, dtype=np.float32)
        totals = arr.sum(axis=1, keepdims=True)
        scaled = np.where(totals > 0.0, arr * (scale / np.where(totals > 0.0, totals, 1.0)), 0.0)
        return np.log1p(scaled).astype(np.float32)
    raise ValueError(f"Expected 1D or 2D count array, got shape {arr.shape}.")


def build_micro_pseudobulks(
    counts_csr: sp.csr_matrix,
    *,
    cells_per_pseudobulk: int = TIER3_MICRO_PSEUDOBULK_CELLS,
    max_pseudobulks: int | None = None,
    seed: int = 42,
    target_sum: float = TIER3_TARGET_SUM,
) -> np.ndarray:
    """Group shuffled sparse cells into disjoint CellGemma-normalized micro-pseudobulks."""
    if cells_per_pseudobulk <= 0:
        raise ValueError("cells_per_pseudobulk must be a positive integer.")
    csr = counts_csr.tocsr() if sp.issparse(counts_csr) else sp.csr_matrix(counts_csr)
    n_cells, n_genes = csr.shape
    if n_cells == 0 or (max_pseudobulks is not None and int(max_pseudobulks) <= 0):
        return np.zeros((0, n_genes), dtype=np.float32)

    perm = np.random.default_rng(seed).permutation(n_cells)
    if n_cells < cells_per_pseudobulk:
        return normalize_cellgemma_log1p(np.asarray(csr.sum(axis=0), dtype=np.float64).reshape(1, n_genes), target_sum=target_sum)

    n_groups = n_cells // cells_per_pseudobulk
    if max_pseudobulks is not None:
        n_groups = min(n_groups, int(max_pseudobulks))
    selected = perm[: n_groups * cells_per_pseudobulk]
    rows = np.repeat(np.arange(n_groups, dtype=np.int64), cells_per_pseudobulk)
    grouper = sp.csr_matrix((np.ones(selected.size, dtype=np.float64), (rows, selected)), shape=(n_groups, n_cells))
    return normalize_cellgemma_log1p((grouper @ csr).tocsr(), target_sum=target_sum)


def annotate_broad_compartments(
    counts_csr: sp.csr_matrix,
    gene_names: Sequence[str],
    *,
    min_score: float = 0.25,
) -> list[str]:
    """Classify cells into canonical LUSC TME compartments via sparse log1p marker-mean scoring."""
    csr = counts_csr.tocsr() if sp.issparse(counts_csr) else sp.csr_matrix(counts_csr)
    n_cells, n_genes = csr.shape
    if n_genes != len(gene_names):
        raise ValueError(f"len(gene_names)={len(gene_names)} != matrix ncols={n_genes}.")
    if n_cells == 0:
        return []

    gene_to_col: dict[str, int] = {}
    for idx, sym in enumerate(gene_names):
        key = str(sym).strip().upper()
        if key and key not in gene_to_col:
            gene_to_col[key] = idx

    scored_comps = [c for c in CANONICAL_COMPARTMENTS if c in COMPARTMENT_MARKERS]
    marker_cols: list[int] = []
    col_to_local: dict[int, int] = {}
    comp_locals: list[list[int]] = []
    for comp in scored_comps:
        locals_i: list[int] = []
        for marker in COMPARTMENT_MARKERS[comp]:
            if (col := gene_to_col.get(marker.upper())) is not None:
                if col not in col_to_local:
                    col_to_local[col] = len(marker_cols)
                    marker_cols.append(col)
                locals_i.append(col_to_local[col])
        comp_locals.append(locals_i)

    if not marker_cols:
        return ["other"] * n_cells

    row_sums = np.asarray(csr.sum(axis=1)).ravel().astype(np.float64)
    sub = csr[:, marker_cols].tocsr().astype(np.float64, copy=True)
    if sub.nnz > 0:
        np.maximum(sub.data, 0.0, out=sub.data)
        inv = np.where(row_sums > 0.0, TIER3_TARGET_SUM / np.where(row_sums > 0.0, row_sums, 1.0), 0.0)
        sub.data *= np.repeat(inv, np.diff(sub.indptr))
        np.log1p(sub.data, out=sub.data)
    sub_dense = sub.toarray()

    scores = np.zeros((n_cells, len(scored_comps)), dtype=np.float64)
    for c_idx, local_idxs in enumerate(comp_locals):
        if local_idxs:
            scores[:, c_idx] = sub_dense[:, local_idxs].mean(axis=1)
    best_idx = np.argmax(scores, axis=1)
    best_scores = scores[np.arange(n_cells), best_idx]
    return [
        scored_comps[int(b)] if (float(s) >= min_score and float(s) > 0.0) else "other"
        for b, s in zip(best_idx, best_scores)
    ]


def align_gene_expression(
    expr: np.ndarray,
    source_genes: Sequence[str],
    target_genes: Sequence[str],
) -> tuple[np.ndarray, float]:
    """Map expression matrix columns onto `target_genes` (0.0 for missing) and return overlap fraction."""
    arr = np.asarray(expr, dtype=np.float32)
    if arr.ndim not in (1, 2) or arr.shape[-1] != len(source_genes):
        raise ValueError(f"expr shape {arr.shape} incompatible with len(source_genes)={len(source_genes)}.")

    src_lookup: dict[str, int] = {}
    for idx, sym in enumerate(source_genes):
        key = str(sym).strip().upper()
        if key and key not in src_lookup:
            src_lookup[key] = idx

    pairs = [(t, s) for t, sym in enumerate(target_genes) if (s := src_lookup.get(str(sym).strip().upper())) is not None]
    n_target = len(target_genes)
    overlap = float(len(pairs) / n_target) if n_target > 0 else 0.0
    tgt_cols, src_cols = [p[0] for p in pairs], [p[1] for p in pairs]

    if arr.ndim == 1:
        aligned = np.zeros(n_target, dtype=np.float32)
        if tgt_cols:
            aligned[tgt_cols] = arr[src_cols]
        return aligned, overlap
    aligned = np.zeros((arr.shape[0], n_target), dtype=np.float32)
    if tgt_cols and arr.shape[0] > 0:
        aligned[:, tgt_cols] = arr[:, src_cols]
    return aligned, overlap


def save_tier3_bundle(
    bundle: Tier3CohortBundle,
    out_dir: Path,
    *,
    prefix: str | None = None,
) -> dict[str, Path]:
    """Atomically persist a `Tier3CohortBundle` as `.npz`, manifest `.csv`, and metadata `.json`."""
    dest, stem = Path(out_dir), (prefix if prefix is not None else bundle.cohort_id)
    ctrl = np.asarray(bundle.control_expr, dtype=np.float32)
    trt = np.asarray(bundle.treated_expr, dtype=np.float32)
    delta = np.asarray(bundle.delta_expr, dtype=np.float32)
    expected = (len(bundle.records), len(bundle.gene_names))
    for name, mat in (("control_expr", ctrl), ("treated_expr", trt), ("delta_expr", delta)):
        if mat.shape != expected:
            raise ValueError(f"{name} shape {mat.shape} != expected {expected}.")

    meta_payload = {
        "cohort_id": bundle.cohort_id,
        "gene_names": list(bundle.gene_names),
        "n_contrasts": len(bundle.records),
        "n_genes": len(bundle.gene_names),
        "metadata": dict(bundle.metadata),
    }
    npz_path = _atomic_write(
        dest / f"{stem}_contrasts.npz",
        lambda fh: np.savez_compressed(
            fh, control_expr=ctrl, treated_expr=trt, delta_expr=delta, metadata_json=np.array(json.dumps(meta_payload))
        ),
        binary=True,
    )
    cols = [f.name for f in fields(Tier3ContrastRecord)]

    def _write_csv(fh: Any) -> None:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rec.to_manifest_row() for rec in bundle.records)

    manifest_path = _atomic_write(dest / f"{stem}_manifest.csv", _write_csv)
    metadata_path = _atomic_write(dest / f"{stem}_metadata.json", lambda fh: fh.write(json.dumps(meta_payload, indent=2)))
    return {"npz": npz_path, "manifest_csv": manifest_path, "metadata_json": metadata_path}


def load_tier3_bundle(npz_path: Path, manifest_csv_path: Path) -> Tier3CohortBundle:
    """Load a persisted `Tier3CohortBundle` from its `.npz` archive and manifest `.csv`."""
    with np.load(Path(npz_path), allow_pickle=False) as data:
        ctrl = np.asarray(data["control_expr"], dtype=np.float32)
        trt = np.asarray(data["treated_expr"], dtype=np.float32)
        delta = np.asarray(data["delta_expr"], dtype=np.float32)
        if "metadata_json" in data.files:
            meta = json.loads(str(data["metadata_json"].item()))
            cohort_id, gene_names, metadata = str(meta.get("cohort_id", "")), [str(g) for g in meta.get("gene_names", [])], dict(meta.get("metadata", {}))
        else:
            cohort_id, metadata = "", {}
            gene_names = [str(g) for g in data["gene_names"].tolist()] if "gene_names" in data.files else []

    with Path(manifest_csv_path).open("r", encoding="utf-8", newline="") as handle:
        records = [Tier3ContrastRecord.from_manifest_row(row) for row in csv.DictReader(handle)]

    if not cohort_id and records:
        cohort_id = records[0].cohort_id
    if ctrl.shape[0] != len(records):
        raise ValueError(f"NPZ contrast count {ctrl.shape[0]} != manifest row count {len(records)}.")
    return Tier3CohortBundle(cohort_id, gene_names, ctrl, trt, delta, records, metadata)


def verify_tier3_gate5_qc(
    bundles: Sequence[Tier3CohortBundle],
    *,
    tisch_vocab: Sequence[str] | None = None,
    min_vocab_overlap: float = 0.80,
    norm_atol: float = 1e-2,
    out_path: Path | None = None,
) -> Tier3Gate5QCReport:
    """Validate Tier 3 cohorts against Gate 5 normalization, vocabulary, and cohort invariants."""
    warnings: list[str] = []
    failures: list[str] = []
    vocab_overlap_tisch: dict[str, float] = {}
    cohort_summaries: dict[str, dict[str, Any]] = {}
    max_norm_err, total_contrasts = 0.0, 0
    has_primary_chemo_io = has_gse176021_tnk_leakage = False
    if not bundles:
        failures.append("No Tier 3 cohort bundles supplied.")
    tisch_set = {str(g).strip().upper() for g in tisch_vocab if str(g).strip()} if tisch_vocab is not None else None

    for bundle in bundles:
        cid, n_c, n_g = bundle.cohort_id, len(bundle.records), len(bundle.gene_names)
        total_contrasts += n_c
        for label, mat in (("control_expr", bundle.control_expr), ("treated_expr", bundle.treated_expr), ("delta_expr", bundle.delta_expr)):
            if mat.shape != (n_c, n_g):
                failures.append(f"{cid}: {label} shape {mat.shape} != expected {(n_c, n_g)}.")
            elif not np.all(np.isfinite(mat)):
                failures.append(f"{cid}: {label} contains non-finite values.")

        cohort_max_err, comp_counts, n_primary, n_leakage, flagged = 0.0, {}, 0, 0, 0
        for idx, rec in enumerate(bundle.records):
            comp_counts[rec.compartment] = comp_counts.get(rec.compartment, 0) + 1
            if rec.compartment not in CANONICAL_COMPARTMENTS:
                warnings.append(f"{cid}/{rec.contrast_id}: non-canonical compartment {rec.compartment!r}.")
            if rec.is_primary_chemo_io:
                has_primary_chemo_io = True
                n_primary += 1
            if rec.is_leakage_control:
                n_leakage += 1
                if "GSE176021" in rec.cohort_id.upper() and rec.compartment == "t_nk":
                    has_gse176021_tnk_leakage = True
            flagged += int(bool(rec.qc_flags))
            if "bulk" in rec.platform.lower():
                continue
            for arm, mat, n_pb in (("control", bundle.control_expr, rec.n_pseudobulks_control), ("treated", bundle.treated_expr, rec.n_pseudobulks_treated)):
                if n_pb <= 0 or idx >= mat.shape[0]:
                    continue
                row = np.asarray(mat[idx], dtype=np.float64)
                if not np.any(row != 0.0):
                    warnings.append(f"{cid}/{rec.contrast_id}: all-zero {arm} pseudobulk row.")
                    continue
                if float(row.min()) < -1e-6:
                    failures.append(f"{cid}/{rec.contrast_id}: negative values in {arm} row.")
                err = abs(float(np.expm1(row).sum()) - TIER3_TARGET_SUM)
                cohort_max_err, max_norm_err = max(cohort_max_err, err), max(max_norm_err, err)
                if err > norm_atol:
                    failures.append(f"{cid}/{rec.contrast_id} ({arm}): |expm1 sum - {TIER3_TARGET_SUM}|={err:.4f} > {norm_atol}.")

        if flagged:
            warnings.append(f"{cid}: {flagged}/{n_c} contrasts carry QC flags.")
        overlap_val: float | None = None
        if tisch_set is not None:
            bundle_genes = {str(g).strip().upper() for g in bundle.gene_names if str(g).strip()}
            overlap_val = float(len(bundle_genes & tisch_set) / len(tisch_set)) if tisch_set else 0.0
            vocab_overlap_tisch[cid] = round(overlap_val, 6)
            if overlap_val < min_vocab_overlap:
                failures.append(f"{cid}: TISCH vocab overlap {overlap_val:.4f} < {min_vocab_overlap:.2f}.")

        cohort_summaries[cid] = {
            "n_contrasts": n_c,
            "n_genes": n_g,
            "compartments": comp_counts,
            "n_primary_chemo_io": n_primary,
            "n_leakage_control": n_leakage,
            "max_norm_abs_err": round(cohort_max_err, 6),
            "vocab_overlap_tisch": None if overlap_val is None else round(overlap_val, 6),
        }

    if bundles and not has_primary_chemo_io:
        failures.append("No primary chemo-IO contrasts found (is_primary_chemo_io=True).")
    if bundles and not has_gse176021_tnk_leakage:
        failures.append("Missing GSE176021 t_nk leakage control (is_leakage_control=True).")

    report = Tier3Gate5QCReport(
        passed=len(failures) == 0,
        n_cohorts=len(bundles),
        n_contrasts=total_contrasts,
        vocab_overlap_tisch=vocab_overlap_tisch,
        normalization_max_abs_err=round(max_norm_err, 6),
        cohort_summaries=cohort_summaries,
        warnings=warnings,
        failures=failures,
    )
    if out_path is not None:
        _atomic_write(Path(out_path), lambda fh: fh.write(json.dumps(report.to_dict(), indent=2)))
    return report
