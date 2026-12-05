"""Tier 3 clinical LUSC data facade and cohort preparation orchestrator."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cellgemma_lusc.data.tier3_common import (
    CANONICAL_COMPARTMENTS,
    COMPARTMENT_MARKERS,
    TIER3_MICRO_PSEUDOBULK_CELLS,
    TIER3_TARGET_SUM,
    Tier3CohortBundle,
    Tier3ContrastRecord,
    Tier3Gate5QCReport,
    align_gene_expression,
    annotate_broad_compartments,
    build_micro_pseudobulks,
    deduplicate_gene_symbols,
    download_ftp_file,
    load_tier3_bundle,
    normalize_cellgemma_log1p,
    save_tier3_bundle,
    verify_tier3_gate5_qc,
)
from cellgemma_lusc.data.tier3_gse207422_gse176021 import (
    GSE176021_ANNOTATION_URLS,
    GSE176021_CITATION,
    GSE176021_EXCLUDED_HISTOLOGIES,
    GSE176021_LUSC_GSMS,
    GSE176021_LUSC_PATIENTS,
    GSE207422_CITATION,
    GSE207422_LUSC_BULK_SAMPLES,
    GSE207422_LUSC_SCRNA_SAMPLES,
    GSE207422_URLS,
    extract_tar_skipping_appledouble,
    load_gse176021_cohort,
    load_gse176021_sample_matrix,
    load_gse207422_cohort,
    parse_gse207422_clinical_xlsx,
    stream_gse207422_tsv_gz_to_csr,
)
from cellgemma_lusc.data.tier3_gse243013_gse154826 import (
    COHORT_ID,
    CORE_IMMUNE_COMPARTMENTS,
    GSE154826_ANNOTATION_URLS,
    GSE154826_LUSC_BATCHES,
    GSE243013_EXCLUDED_NONSTANDARD_LUSC_SAMPLES,
    GSE243013_FTP_URLS,
    GSE154826BatchSpec,
    build_patient_balanced_baseline,
    get_gse154826_batches,
    load_gse154826_10x_batch,
    load_gse243013_gse154826_cohort,
    parse_gse243013_metadata,
    stream_gse243013_transposed_mtx_gz,
)
from cellgemma_lusc.prompts.tier3_prompts import (
    Tier3PromptRecord,
    build_tier3_prompt_records,
    save_tier3_prompts_jsonl,
)

DEFAULT_TIER3_COHORTS: tuple[str, ...] = ("GSE207422", "GSE243013_GSE154826", "GSE176021")

_COHORT_ALIASES: dict[str, str] = {
    "gse207422": "GSE207422",
    "gse243013_gse154826": "GSE243013_GSE154826",
    "gse243013_vs_gse154826": "GSE243013_GSE154826",
    "gse243013+gse154826": "GSE243013_GSE154826",
    "gse243013": "GSE243013_GSE154826",
    "gse176021": "GSE176021",
    "nsclc_gse176021_apd1": "GSE176021",
}


def normalize_tier3_cohort_name(cohort: str) -> str:
    """Normalize Tier 3 cohort aliases to canonical loader keys."""
    key = str(cohort).strip().lower().replace("-", "_")
    if key not in _COHORT_ALIASES:
        supported = ", ".join(DEFAULT_TIER3_COHORTS)
        raise ValueError(f"Unsupported Tier 3 cohort {cohort!r}; expected one of: {supported}.")
    return _COHORT_ALIASES[key]


def prepare_tier3_clinical_cohorts(
    raw_dir: Path,
    out_dir: Path,
    *,
    cohorts: Sequence[str] = DEFAULT_TIER3_COHORTS,
    gse154826_mode: str = "balanced",
    cells_per_pseudobulk: int = TIER3_MICRO_PSEUDOBULK_CELLS,
    max_pseudobulks_per_group: int = 20,
    n_samples_per_contrast: int = 5,
    seed: int = 42,
    download: bool = True,
    tisch_vocab: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load requested Tier 3 cohorts, save atomic bundles & prompts JSONL, and run Gate 5 QC."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ordered_cohorts: list[str] = []
    for name in cohorts:
        canonical = normalize_tier3_cohort_name(name)
        if canonical not in ordered_cohorts:
            ordered_cohorts.append(canonical)
    if not ordered_cohorts:
        raise ValueError("cohorts must specify at least one Tier 3 cohort.")

    bundles: list[Tier3CohortBundle] = []
    bundle_paths: dict[str, dict[str, str]] = {}
    prompt_records: list[Tier3PromptRecord] = []

    for cohort_idx, cohort_key in enumerate(ordered_cohorts, start=1):
        print(f"[tier3-prep] ({cohort_idx}/{len(ordered_cohorts)}) Preparing cohort {cohort_key} ...", flush=True)
        if cohort_key == "GSE207422":
            bundle = load_gse207422_cohort(
                raw_path,
                cells_per_pseudobulk=cells_per_pseudobulk,
                max_pseudobulks_per_group=max_pseudobulks_per_group,
                seed=seed,
                download=download,
            )
        elif cohort_key == "GSE243013_GSE154826":
            bundle = load_gse243013_gse154826_cohort(
                raw_path,
                gse154826_mode=gse154826_mode,
                cells_per_pseudobulk=cells_per_pseudobulk,
                max_pseudobulks_per_group=max_pseudobulks_per_group,
                seed=seed,
                download=download,
            )
        else:
            bundle = load_gse176021_cohort(
                raw_path,
                cells_per_pseudobulk=cells_per_pseudobulk,
                max_pseudobulks_per_group=max_pseudobulks_per_group,
                seed=seed,
                download=download,
            )

        written = save_tier3_bundle(bundle, out_path)
        print(
            f"[tier3-prep] Saved {bundle.cohort_id}: {len(bundle.records)} contrasts x "
            f"{len(bundle.gene_names):,} genes -> {written['npz']}",
            flush=True,
        )
        bundles.append(bundle)
        bundle_paths[bundle.cohort_id] = {k: str(v) for k, v in written.items()}

        if bundle.records:
            prompt_records.extend(
                build_tier3_prompt_records(
                    bundle.records,
                    bundle.control_expr,
                    bundle.gene_names,
                    n_samples_per_contrast=n_samples_per_contrast,
                )
            )

    prompts_path = save_tier3_prompts_jsonl(prompt_records, out_path / "tier3_prompts.jsonl")
    qc_path = out_path / "tier3_gate5_qc_report.json"
    qc_report = verify_tier3_gate5_qc(bundles, tisch_vocab=tisch_vocab, out_path=qc_path)

    return {
        "raw_dir": str(raw_path),
        "out_dir": str(out_path),
        "cohorts": [b.cohort_id for b in bundles],
        "n_contrasts": sum(len(b.records) for b in bundles),
        "n_prompt_records": len(prompt_records),
        "bundle_files": bundle_paths,
        "prompts_jsonl": str(prompts_path),
        "gate5_qc_report_path": str(qc_path),
        "gate5_passed": qc_report.passed,
        "gate5_qc_report": qc_report.to_dict(),
    }


__all__ = [
    "CANONICAL_COMPARTMENTS",
    "COHORT_ID",
    "COMPARTMENT_MARKERS",
    "CORE_IMMUNE_COMPARTMENTS",
    "DEFAULT_TIER3_COHORTS",
    "GSE154826BatchSpec",
    "GSE154826_ANNOTATION_URLS",
    "GSE154826_LUSC_BATCHES",
    "GSE176021_ANNOTATION_URLS",
    "GSE176021_CITATION",
    "GSE176021_EXCLUDED_HISTOLOGIES",
    "GSE176021_LUSC_GSMS",
    "GSE176021_LUSC_PATIENTS",
    "GSE207422_CITATION",
    "GSE207422_LUSC_BULK_SAMPLES",
    "GSE207422_LUSC_SCRNA_SAMPLES",
    "GSE207422_URLS",
    "GSE243013_EXCLUDED_NONSTANDARD_LUSC_SAMPLES",
    "GSE243013_FTP_URLS",
    "TIER3_MICRO_PSEUDOBULK_CELLS",
    "TIER3_TARGET_SUM",
    "Tier3CohortBundle",
    "Tier3ContrastRecord",
    "Tier3Gate5QCReport",
    "align_gene_expression",
    "annotate_broad_compartments",
    "build_micro_pseudobulks",
    "build_patient_balanced_baseline",
    "deduplicate_gene_symbols",
    "download_ftp_file",
    "extract_tar_skipping_appledouble",
    "get_gse154826_batches",
    "load_gse154826_10x_batch",
    "load_gse176021_cohort",
    "load_gse176021_sample_matrix",
    "load_gse207422_cohort",
    "load_gse243013_gse154826_cohort",
    "load_tier3_bundle",
    "normalize_cellgemma_log1p",
    "normalize_tier3_cohort_name",
    "parse_gse207422_clinical_xlsx",
    "parse_gse243013_metadata",
    "prepare_tier3_clinical_cohorts",
    "save_tier3_bundle",
    "stream_gse207422_tsv_gz_to_csr",
    "stream_gse243013_transposed_mtx_gz",
    "verify_tier3_gate5_qc",
]
