#!/usr/bin/env python3
"""Week 2 Tier 2 external OOD LUSC GEO perturbation prep CLI runner (Colab CPU High-RAM / local).

Stages (`--stage`):
- `download`  : Downloads NCBI GRCh38.p13 annotation + direct FTP files for selected Tier 2 studies
                (and GEO metadata for quarantined `GSE92742` `HCC15` L1000).
- `harmonize` : Resumable per-study parsing, 19,720-gene harmonization, PyDESeq2 / moderated-t DE,
                replicate split-half reliability, Gate 2 QC, and atomic export of
                `tier2_lusc_contrasts.npz`, `tier2_lusc_manifest.csv`, and `tier2_gate2_qc_report.json`.
- `l1000`     : Quarantined `GSE92742` (`HCC15`) audit arm — filters 362 `trt_cp` 6h + 17 `ctl_vehicle`
                and byte-range slices Clue.io S3 uncompressed LINCS2020 GCTX (~18 MB wire transfer).
- `features`  : Precomputes RDKit Morgan ECFP4 (2048-bit) drug fingerprints, caches UniProt canonical
                FASTA sequences for all 7 Tier 2 genetic targets, and optionally extracts ESM-2 embeddings.
- `all`       : Runs `download` -> `harmonize` -> `l1000` -> `features` sequentially.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

# Ensure local/Colab repo src/ is importable even before PEP 660 .pth reload in running kernels
for _candidate in (
    Path(__file__).resolve().parents[1] / "src" if "__file__" in globals() else None,
    Path("/content/cellgemma-lusc-bench/src"),
):
    if _candidate is not None and _candidate.is_dir():
        _src_str = str(_candidate)
        if _src_str not in sys.path:
            sys.path.insert(0, _src_str)
            importlib.invalidate_caches()

from cellgemma_lusc.checkpoint import (  # noqa: E402
    DEFAULT_DRIVE_ROOT,
    DEFAULT_EPHEMERAL_HF_CACHE,
    setup_colab_paths,
    unassign_colab_runtime,
)
from cellgemma_lusc.colab_env import (  # noqa: E402
    DEFAULT_ENV_PATH,
    ensure_drive_mounted,
    load_colab_secrets,
    should_auto_unassign,
)
from cellgemma_lusc.data.gene_harmonizer import (  # noqa: E402
    NCBI_GRCH38_ANNOT_URL,
    GeneAnnotationIndex,
)
from cellgemma_lusc.data.geo_lusc import (  # noqa: E402
    download_geo_file,
    download_tier2_study_files,
    list_tier2_rnaseq_studies,
    load_tier2_config,
    run_tier2_harmonization,
)
from cellgemma_lusc.data.l1000_hcc15 import (  # noqa: E402
    CLUE_S3_LINCS2020_URLS,
    GEO_L1000_URLS,
    build_l1000_hcc15_audit_bundle,
)
from cellgemma_lusc.features.perturbations import (  # noqa: E402
    DEFAULT_ESM2_MODEL,
    TIER2_GENETIC_TARGETS,
    build_tier2_drug_fingerprints,
    extract_esm2_embeddings,
    fetch_uniprot_canonical_sequence,
)

DEFAULT_TIER2_SUBDIR = "tier2"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "datasets.yaml"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return bool(default)
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _parse_studies(raw: str | None) -> list[str] | None:
    if not raw or not raw.strip():
        return None
    items = [s.strip().upper() for s in raw.split(",") if s.strip()]
    return items or None


def build_arg_parser() -> argparse.ArgumentParser:
    """Create Tier 2 prep CLI parser with env-var fallbacks for `colab exec -f`."""
    parser = argparse.ArgumentParser(
        description="Run Week 2 Tier 2 external OOD LUSC GEO perturbation data prep (CPU High-RAM)."
    )
    parser.add_argument(
        "--stage",
        choices=("download", "harmonize", "l1000", "features", "all"),
        default=os.environ.get("TIER2_STAGE", "all"),
        help="Pipeline stage: download, harmonize, l1000, features, or all.",
    )
    parser.add_argument(
        "--studies",
        default=os.environ.get("TIER2_STUDIES", ""),
        help="Optional comma-separated subset of GEO accessions (e.g. GSE192870,GSE354488).",
    )
    parser.add_argument(
        "--include-bonus",
        dest="include_bonus",
        action="store_true",
        default=_env_bool("TIER2_INCLUDE_BONUS", True),
        help="Include the 2 bonus unseen LUSC contrasts (GSE221430 HCC-95 & GSE180712 RERF-LC-AI).",
    )
    parser.add_argument(
        "--no-bonus",
        "--no-include-bonus",
        dest="include_bonus",
        action="store_false",
        help="Exclude the 2 bonus unseen LUSC contrasts.",
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("TIER2_OUT_DIR", ""),
        help="Output directory for Tier 2 processed bundles/checkpoints (default: <drive-root>/tier2).",
    )
    parser.add_argument(
        "--raw-dir",
        default=os.environ.get("TIER2_RAW_DIR", ""),
        help="Cache directory for raw GEO downloads (default: <out-dir>/raw).",
    )
    parser.add_argument(
        "--drive-root",
        default=os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT),
        help="Persistent Drive root directory.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        default=os.environ.get("HF_CACHE_DIR", DEFAULT_EPHEMERAL_HF_CACHE),
        help="Ephemeral local cache directory for Hugging Face vocabulary JSON.",
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b"),
        help="Hugging Face model repository ID hosting decoders/tahoe/mean_delta_global.json.",
    )
    parser.add_argument(
        "--genes-file",
        default=os.environ.get("TIER2_GENES_FILE", ""),
        help="Optional local JSON/TXT file listing canonical target genes (skips HF download).",
    )
    parser.add_argument(
        "--config-path",
        default=os.environ.get("TIER2_CONFIG_PATH", str(DEFAULT_CONFIG_PATH)),
        help="Path to configs/datasets.yaml.",
    )
    parser.add_argument(
        "--env-file",
        default=os.environ.get("CELLGEMMA_ENV_FILE", str(DEFAULT_ENV_PATH)),
        help="Optional ephemeral .env file path (default: /content/.env).",
    )
    parser.add_argument(
        "--prefer-pydeseq2",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("TIER2_PREFER_PYDESEQ2", True),
        help="Use PyDESeq2 for the 23 DESeq2-ready contrasts when installed (default: True).",
    )
    parser.add_argument(
        "--skip-esm2",
        action="store_true",
        default=_env_bool("TIER2_SKIP_ESM2", True),
        help="Skip ESM-2 forward pass on CPU (still caches UniProt FASTA sequences & Morgan fingerprints).",
    )
    parser.add_argument(
        "--esm2-model",
        default=os.environ.get("TIER2_ESM2_MODEL", DEFAULT_ESM2_MODEL),
        help=f"ESM-2 Hugging Face model ID (default: {DEFAULT_ESM2_MODEL}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation / re-download even when checkpoints exist.",
    )
    parser.add_argument(
        "--auto-unassign",
        action="store_true",
        help="Call google.colab.runtime.unassign() after completion (or set AUTO_UNASSIGN_RUNTIME=1).",
    )
    return parser


def load_canonical_target_genes(
    *,
    genes_file: str | Path | None = None,
    model_id: str = "google/cellgemma-e4b",
    hf_cache_dir: str | Path = DEFAULT_EPHEMERAL_HF_CACHE,
    hf_token: str | None = None,
) -> list[str]:
    """Load CellGemma's canonical 19,720-gene ordering from local file or HF `mean_delta_global.json`."""
    if genes_file and str(genes_file).strip():
        p = Path(genes_file)
        if p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return sorted(str(k).strip().upper() for k in raw.keys())
            return [str(g).strip().upper() for g in raw]
        return [
            ln.strip().upper()
            for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    from huggingface_hub import hf_hub_download

    mean_path = Path(
        hf_hub_download(
            model_id,
            "decoders/tahoe/mean_delta_global.json",
            cache_dir=str(hf_cache_dir),
            token=hf_token,
        )
    )
    raw = json.loads(mean_path.read_text(encoding="utf-8"))
    return sorted(str(k).strip().upper() for k in raw.keys())


def run_stage_download(
    args: argparse.Namespace,
    tier2_cfg: dict[str, Any],
    raw_dir: Path,
) -> dict[str, Any]:
    """Download NCBI GRCh38.p13 annotation and direct FTP files for requested Tier 2 studies."""
    annot_url = str(tier2_cfg.get("ncbi_grch38_annotation_url", NCBI_GRCH38_ANNOT_URL))
    annot_path = raw_dir / "annot" / "Human.GRCh38.p13.annot.tsv.gz"
    download_geo_file(annot_url, annot_path, force=bool(args.force))

    selected = _parse_studies(args.studies)
    studies_cfg = list_tier2_rnaseq_studies(tier2_cfg)
    if selected is not None:
        studies_cfg = [s for s in studies_cfg if str(s["accession"]).upper() in set(selected)]

    downloaded: dict[str, list[str]] = {}
    for study in studies_cfg:
        acc = str(study["accession"])
        files = download_tier2_study_files(study, raw_dir, force=bool(args.force))
        downloaded[acc] = sorted(str(p) for p in files.values())
        print(f"[download] {acc}: {len(files)} file(s) ready", flush=True)

    # Also cache compact GEO metadata for quarantined GSE92742 if selected or running full set
    if selected is None or "GSE92742" in selected:
        l1000_dir = raw_dir / "GSE92742"
        l1000_files: list[str] = []
        for key in ("sig_info", "gene_info", "pert_info", "cell_info"):
            url = GEO_L1000_URLS[key]
            dest = l1000_dir / url.split("/")[-1]
            download_geo_file(url, dest, force=bool(args.force))
            l1000_files.append(str(dest))
        downloaded["GSE92742"] = l1000_files
        print(f"[download] GSE92742 metadata: {len(l1000_files)} file(s) ready", flush=True)

    return {"annot_path": str(annot_path), "studies": downloaded}


def run_stage_harmonize(
    args: argparse.Namespace,
    tier2_cfg: dict[str, Any],
    raw_dir: Path,
    out_dir: Path,
    target_genes: Sequence[str],
) -> dict[str, Any]:
    """Run resumable per-study harmonization, DE, Gate 2 QC, and atomic bundle export."""
    annot_path = raw_dir / "annot" / "Human.GRCh38.p13.annot.tsv.gz"
    annot_index = (
        GeneAnnotationIndex.from_ncbi_annot_tsv(annot_path)
        if annot_path.is_file()
        else None
    )
    selected = _parse_studies(args.studies)
    bundle, written = run_tier2_harmonization(
        tier2_cfg=tier2_cfg,
        raw_dir=raw_dir,
        out_dir=out_dir,
        target_genes=target_genes,
        annotation_index=annot_index,
        studies=selected,
        include_bonus=bool(args.include_bonus),
        prefer_pydeseq2=bool(args.prefer_pydeseq2),
        force=bool(args.force),
    )
    n_pass = sum(1 for c in bundle.contrasts if c.gate2_pass)
    print(
        f"[harmonize] Built {len(bundle.contrasts)} contrasts ({n_pass} Gate-2 pass) "
        f"across {len(bundle.genes):,} canonical genes -> {written['bundle_npz']}",
        flush=True,
    )
    return {
        "n_contrasts": len(bundle.contrasts),
        "n_gate2_pass": n_pass,
        "outputs": {k: str(v) for k, v in written.items()},
    }


def run_stage_l1000(
    args: argparse.Namespace,
    raw_dir: Path,
    out_dir: Path,
    target_genes: Sequence[str],
) -> dict[str, Any]:
    """Slice quarantined GSE92742 (HCC15) Level-5 signatures via Clue.io S3 HTTP range requests."""
    l1000_dir = raw_dir / "GSE92742"
    sig_path = l1000_dir / GEO_L1000_URLS["sig_info"].split("/")[-1]
    gene_path = l1000_dir / GEO_L1000_URLS["gene_info"].split("/")[-1]
    if not sig_path.is_file():
        download_geo_file(GEO_L1000_URLS["sig_info"], sig_path, force=bool(args.force))
    if not gene_path.is_file():
        download_geo_file(GEO_L1000_URLS["gene_info"], gene_path, force=bool(args.force))

    annot_path = raw_dir / "annot" / "Human.GRCh38.p13.annot.tsv.gz"
    annot_index = (
        GeneAnnotationIndex.from_ncbi_annot_tsv(annot_path)
        if annot_path.is_file()
        else None
    )

    cache_path = out_dir / "tier2_l1000_hcc15_audit.npz"
    bundle = build_l1000_hcc15_audit_bundle(
        sig_info_path=sig_path,
        gene_info_path=gene_path,
        gctx_url_or_path=CLUE_S3_LINCS2020_URLS["level5_trt_cp_gctx"],
        target_genes=target_genes,
        annotation_index=annot_index,
        cache_path=cache_path,
        force=bool(args.force),
    )
    if len(bundle.sig_ids) == 0:
        raise RuntimeError(
            f"Built empty quarantined HCC15 L1000 bundle at {cache_path} (0 trt_cp signatures)."
        )
    print(
        f"[l1000] Quarantined HCC15 audit bundle cached -> {cache_path} "
        f"(trt_cp={len(bundle.sig_ids)}, ctl_vehicle={len(bundle.ctl_vehicle_sig_ids)}, "
        f"landmark_mapped={bundle.n_landmark_mapped}, total_mapped={bundle.n_total_mapped})",
        flush=True,
    )
    return {
        "quarantined_audit_arm": bundle.quarantined_audit_arm,
        "cache_path": str(cache_path),
        "n_trt_cp": len(bundle.sig_ids),
        "n_ctl_vehicle": len(bundle.ctl_vehicle_sig_ids),
        "n_landmark_mapped": bundle.n_landmark_mapped,
        "n_total_mapped": bundle.n_total_mapped,
    }


def run_stage_features(
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    """Precompute Morgan ECFP4 drug fingerprints, UniProt sequences, and optional ESM-2 embeddings."""
    feat_dir = out_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}

    fp_path = feat_dir / "tier2_drug_morgan_ecfp4_2048.npz"
    try:
        fp_bundle = build_tier2_drug_fingerprints(
            include_combos=True,
            radius=2,
            n_bits=2048,
            cache_path=fp_path,
            force=bool(args.force),
        )
        result["drug_fingerprints"] = {
            "path": str(fp_path),
            "n_entries": len(fp_bundle["drug_names"]),
            "n_bits": fp_bundle["n_bits"],
        }
        print(
            f"[features] Cached Morgan ECFP4 ({fp_bundle['n_bits']}-bit) for "
            f"{len(fp_bundle['drug_names'])} Tier 2 drugs/combos -> {fp_path}",
            flush=True,
        )
    except ImportError as exc:
        result["drug_fingerprints"] = {"skipped": True, "reason": str(exc)}
        print(f"[features] Skipping RDKit Morgan fingerprints: {exc}", flush=True)

    seq_dir = feat_dir / "uniprot_fasta"
    sequences: dict[str, str] = {}
    for sym, acc in TIER2_GENETIC_TARGETS.items():
        _, seq = fetch_uniprot_canonical_sequence(sym, accession=acc, cache_dir=seq_dir)
        sequences[sym] = seq
    result["uniprot_sequences"] = {k: len(v) for k, v in sequences.items()}
    print(f"[features] Cached {len(sequences)} UniProt canonical sequences -> {seq_dir}", flush=True)

    if not args.skip_esm2:
        esm_path = feat_dir / "tier2_genetic_esm2_embeddings.npz"
        emb = extract_esm2_embeddings(
            sequences,
            model_name=args.esm2_model,
            cache_path=esm_path,
            force=bool(args.force),
        )
        result["esm2_embeddings"] = {
            "path": str(esm_path),
            "model_name": emb["model_name"],
            "n_genes": len(emb["gene_symbols"]),
            "embedding_dim": emb["embedding_dim"],
        }
        print(
            f"[features] Cached ESM-2 embeddings ({emb['embedding_dim']}-dim) -> {esm_path}",
            flush=True,
        )
    else:
        result["esm2_embeddings"] = {"skipped": True, "reason": "skip_esm2=True"}

    return result


def run_tier2_prep(args: argparse.Namespace) -> dict[str, Any]:
    """Dispatch requested Tier 2 prep stage(s) cleanly."""
    secret_sources = load_colab_secrets(("GITHUB_TOKEN", "HF_TOKEN"), env_path=args.env_file)
    print(f"[secrets] sources={secret_sources}", flush=True)

    if str(args.drive_root).startswith("/content/drive"):
        mounted = ensure_drive_mounted("/content/drive")
        print(f"[drive] mounted={mounted}", flush=True)

    paths = setup_colab_paths(
        drive_root=args.drive_root,
        hf_cache_dir=args.hf_cache_dir,
        set_env=True,
        create_dirs=False,
    )
    out_dir = Path(args.out_dir) if str(args.out_dir).strip() else paths.drive_root / DEFAULT_TIER2_SUBDIR
    raw_dir = Path(args.raw_dir) if str(args.raw_dir).strip() else out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    tier2_cfg = load_tier2_config(args.config_path)
    hf_token = os.environ.get("HF_TOKEN") or None

    target_genes: list[str] | None = None
    if args.stage in ("harmonize", "l1000", "all"):
        target_genes = load_canonical_target_genes(
            genes_file=args.genes_file or None,
            model_id=args.model_id,
            hf_cache_dir=args.hf_cache_dir,
            hf_token=hf_token,
        )

    results: dict[str, Any] = {
        "stage": args.stage,
        "out_dir": str(out_dir),
        "raw_dir": str(raw_dir),
    }

    if args.stage in ("download", "all"):
        results["download"] = run_stage_download(args, tier2_cfg, raw_dir)
    if args.stage in ("harmonize", "all"):
        assert target_genes is not None
        results["harmonize"] = run_stage_harmonize(args, tier2_cfg, raw_dir, out_dir, target_genes)
    if args.stage in ("l1000", "all"):
        assert target_genes is not None
        results["l1000"] = run_stage_l1000(args, raw_dir, out_dir, target_genes)
    if args.stage in ("features", "all"):
        results["features"] = run_stage_features(args, out_dir)

    auto_unassign = bool(args.auto_unassign) or should_auto_unassign(default=False)
    if auto_unassign:
        print("[runtime] Auto-unassign enabled; releasing Colab runtime...", flush=True)
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args, _ = parser.parse_known_args(argv)
    run_tier2_prep(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
