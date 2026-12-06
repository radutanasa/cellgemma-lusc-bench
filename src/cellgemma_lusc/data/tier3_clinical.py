"""Tier 3 clinical LUSC data facade and cohort preparation orchestrator."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from cellgemma_lusc.prompts.tier3_prompts import Tier3PromptRecord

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


def rebuild_tier3_prompts_from_bundles(
    out_dir: Path,
    *,
    cohorts: Sequence[str] | None = None,
    n_samples_per_contrast: int = 5,
    include_response_in_prompt: bool = False,
) -> dict[str, Any]:
    """Rebuild `tier3_prompts.jsonl` atomically from already-saved Tier 3 bundles in `out_dir`.

    Skips all raw GEO downloads and scRNA processing; completes in seconds and prints total
    contrasts vs unique SHA-256 deduplicated prompts per cohort.
    """
    from cellgemma_lusc.prompts.tier3_prompts import (
        build_tier3_prompt_records,
        compute_prompt_sha256,
        save_tier3_prompts_jsonl,
    )

    out_path = Path(out_dir)
    allowed: set[str] | None = None
    if cohorts is not None:
        allowed = {normalize_tier3_cohort_name(c) for c in cohorts}

    bundles: list[Tier3CohortBundle] = []
    for npz_path in sorted(out_path.glob("*_contrasts.npz")):
        manifest = npz_path.with_name(npz_path.name.replace("_contrasts.npz", "_manifest.csv"))
        if not manifest.is_file():
            continue
        bundle = load_tier3_bundle(npz_path, manifest)
        if allowed is not None:
            try:
                norm_cid = normalize_tier3_cohort_name(bundle.cohort_id)
            except ValueError:
                norm_cid = bundle.cohort_id
            if norm_cid not in allowed:
                continue
        bundles.append(bundle)

    if not bundles:
        raise FileNotFoundError(
            f"No saved Tier 3 *_contrasts.npz / *_manifest.csv bundles found in {out_path} "
            f"(cohorts={cohorts}). Run Phase A full prep first."
        )

    prompt_records: list[Tier3PromptRecord] = []
    per_cohort_counts: dict[str, dict[str, int]] = {}
    unique_all: set[str] = set()
    unique_scored: set[str] = set()
    total_scored = 0
    total_ref_only = 0

    for bundle in bundles:
        if not bundle.records:
            continue
        recs = build_tier3_prompt_records(
            bundle.records,
            bundle.control_expr,
            bundle.gene_names,
            n_samples_per_contrast=n_samples_per_contrast,
            include_response_in_prompt=include_response_in_prompt,
        )
        prompt_records.extend(recs)
        by_cid = {r.contrast_id: r for r in recs}
        c_all_hashes: set[str] = set()
        c_scored_hashes: set[str] = set()
        c_scored = 0
        c_ref = 0
        for rec in bundle.records:
            p_hash = compute_prompt_sha256(by_cid[rec.contrast_id].prompt_text)
            c_all_hashes.add(p_hash)
            unique_all.add(p_hash)
            if rec.n_pseudobulks_treated > 0 and rec.contrast_type != "pre_tx_bulk_reference":
                c_scored += 1
                total_scored += 1
                c_scored_hashes.add(p_hash)
                unique_scored.add(p_hash)
            else:
                c_ref += 1
                total_ref_only += 1
        per_cohort_counts[bundle.cohort_id] = {
            "n_contrasts_total": len(bundle.records),
            "n_contrasts_scored": c_scored,
            "n_reference_only": c_ref,
            "n_unique_prompts_all": len(c_all_hashes),
            "n_unique_prompts_scored": len(c_scored_hashes),
        }

    prompts_path = save_tier3_prompts_jsonl(prompt_records, out_path / "tier3_prompts.jsonl")
    n_contrasts = sum(len(b.records) for b in bundles)
    print(
        f"[tier3-prompts] Rebuilt {len(prompt_records)} prompt records "
        f"({n_contrasts} contrasts: {total_scored} scored, {total_ref_only} reference-only; "
        f"outcome_blind={not include_response_in_prompt}) -> {prompts_path}",
        flush=True,
    )
    print(
        f"[tier3-prompts] Deduplication summary: {total_scored} scored contrasts -> "
        f"{len(unique_scored)} unique prompts ({len(unique_scored) * n_samples_per_contrast} "
        f"GPU generations vs {total_scored * n_samples_per_contrast} un-deduped)",
        flush=True,
    )
    for cid, stats in per_cohort_counts.items():
        print(
            f"  - {cid}: {stats['n_contrasts_scored']} scored contrasts -> "
            f"{stats['n_unique_prompts_scored']} unique prompts "
            f"(ref-only={stats['n_reference_only']})",
            flush=True,
        )

    return {
        "out_dir": str(out_path),
        "cohorts": [b.cohort_id for b in bundles],
        "n_contrasts": n_contrasts,
        "n_contrasts_scored": total_scored,
        "n_reference_only": total_ref_only,
        "n_prompt_records": len(prompt_records),
        "n_unique_prompts_all": len(unique_all),
        "n_unique_prompts_scored": len(unique_scored),
        "n_samples_per_contrast": int(n_samples_per_contrast),
        "outcome_blind": not bool(include_response_in_prompt),
        "per_cohort_counts": per_cohort_counts,
        "prompts_jsonl": str(prompts_path),
    }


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
    include_response_in_prompt: bool = False,
) -> dict[str, Any]:
    """Load requested Tier 3 cohorts, save atomic bundles & prompts JSONL, and run Gate 5 QC."""
    from cellgemma_lusc.prompts.tier3_prompts import (
        build_tier3_prompt_records,
        save_tier3_prompts_jsonl,
    )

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
                    include_response_in_prompt=include_response_in_prompt,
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
    "rebuild_tier3_prompts_from_bundles",
    "save_tier3_bundle",
    "stream_gse207422_tsv_gz_to_csr",
    "stream_gse243013_transposed_mtx_gz",
    "verify_tier3_gate5_qc",
]
