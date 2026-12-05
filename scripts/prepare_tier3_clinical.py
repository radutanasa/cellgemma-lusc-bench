#!/usr/bin/env python3
"""Week 5 Phase A (Colab CPU High-RAM / local): Tier 3 clinical cohort prep & Gate 5 QC CLI."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

for _candidate in (
    Path(__file__).resolve().parents[1] / "src" if "__file__" in globals() else None,
    Path("/content/cellgemma-lusc-bench/src"),
):
    if _candidate is not None and _candidate.is_dir():
        _src_str = str(_candidate)
        if _src_str not in sys.path:
            sys.path.insert(0, _src_str)
            importlib.invalidate_caches()

from cellgemma_lusc.data.tier3_clinical import (  # noqa: E402
    DEFAULT_TIER3_COHORTS,
    prepare_tier3_clinical_cohorts,
    rebuild_tier3_prompts_from_bundles,
)


def _load_tisch_vocab(vocab_path: Path | None) -> list[str] | None:
    """Load an optional TISCH gene list from JSON (dict/list) or newline-delimited text."""
    if vocab_path is None:
        return None
    path = Path(vocab_path)
    if not path.is_file():
        raise FileNotFoundError(f"TISCH vocabulary file not found: {path}")
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            if isinstance(payload.get("genes"), list):
                return [str(g).strip() for g in payload["genes"] if str(g).strip()]
            return [str(k).strip() for k in payload.keys() if str(k).strip()]
        if isinstance(payload, list):
            return [str(g).strip() for g in payload if str(g).strip()]
        raise ValueError(f"Unsupported JSON TISCH vocabulary structure in {path}.")
    genes: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        tok = line.strip()
        if tok and not tok.startswith("#"):
            genes.append(tok.split("\t")[0].split(",")[0].strip())
    return genes


def build_arg_parser() -> argparse.ArgumentParser:
    """Build Phase A Tier 3 clinical prep CLI parser (contract shared with Notebook 06)."""
    parser = argparse.ArgumentParser(
        description="Prepare Week 5 Tier 3 clinical LUSC cohorts, prompts JSONL, and Gate 5 QC."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/tier3"),
        help="Directory for raw Tier 3 clinical downloads (default: data/raw/tier3).",
    )
    parser.add_argument(
        "--out-dir",
        "--output-dir",
        dest="out_dir",
        type=Path,
        default=Path("data/processed/tier3"),
        help="Output directory for Tier 3 bundles, prompts JSONL, and Gate 5 QC.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=list(DEFAULT_TIER3_COHORTS),
        help="Tier 3 cohorts to prepare (default: GSE207422 GSE243013_GSE154826 GSE176021).",
    )
    parser.add_argument(
        "--gse154826-mode",
        choices=("balanced", "full"),
        default="balanced",
        help="GSE154826 baseline batch selection: balanced (6 batches) or full (12 batches).",
    )
    parser.add_argument(
        "--cells-per-pseudobulk",
        type=int,
        default=20,
        help="Cells per disjoint micro-pseudobulk (default: 20).",
    )
    parser.add_argument(
        "--max-pseudobulks",
        type=int,
        default=20,
        help="Maximum micro-pseudobulks per patient/compartment group (default: 20).",
    )
    parser.add_argument(
        "--n-samples-per-contrast",
        type=int,
        default=5,
        help="Stochastic sample prompt records per contrast (default: 5).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Require pre-cached raw files under --raw-dir instead of downloading from NCBI FTP.",
    )
    parser.add_argument(
        "--tisch-vocab-path",
        type=Path,
        default=None,
        help="Optional text or JSON TISCH gene list for Gate 5 vocabulary overlap QC.",
    )
    parser.add_argument(
        "--rebuild-prompts-only",
        action="store_true",
        help=(
            "Fast path: load already-saved *_contrasts.npz & *_manifest.csv bundles from "
            "--out-dir and atomically regenerate outcome-blind tier3_prompts.jsonl in seconds."
        ),
    )
    parser.add_argument(
        "--include-response-in-prompt",
        action="store_true",
        default=False,
        help="Opt-in ablation ONLY: embed pathological response_label inside prompt text (default: outcome-blind).",
    )
    return parser


def run_prepare_tier3(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Tier 3 clinical cohort preparation (or fast prompt rebuild) and print summary."""
    if bool(getattr(args, "rebuild_prompts_only", False)):
        print(
            f"[tier3-prep] --rebuild-prompts-only | out_dir={args.out_dir} | cohorts={args.cohorts}",
            flush=True,
        )
        return rebuild_tier3_prompts_from_bundles(
            out_dir=args.out_dir,
            cohorts=args.cohorts,
            n_samples_per_contrast=int(args.n_samples_per_contrast),
            include_response_in_prompt=bool(getattr(args, "include_response_in_prompt", False)),
        )

    tisch_vocab = _load_tisch_vocab(args.tisch_vocab_path)
    print(
        f"[tier3-prep] cohorts={args.cohorts} | gse154826_mode={args.gse154826_mode} "
        f"| raw_dir={args.raw_dir} | out_dir={args.out_dir}",
        flush=True,
    )
    summary = prepare_tier3_clinical_cohorts(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        cohorts=args.cohorts,
        gse154826_mode=args.gse154826_mode,
        cells_per_pseudobulk=int(args.cells_per_pseudobulk),
        max_pseudobulks_per_group=int(args.max_pseudobulks),
        n_samples_per_contrast=int(args.n_samples_per_contrast),
        seed=int(args.seed),
        download=not bool(args.no_download),
        tisch_vocab=tisch_vocab,
        include_response_in_prompt=bool(getattr(args, "include_response_in_prompt", False)),
    )
    qc = summary["gate5_qc_report"]
    status = "PASSED" if summary["gate5_passed"] else "FAILED"
    print(
        f"[tier3-prep] Prepared {summary['n_contrasts']} contrasts across "
        f"{len(summary['cohorts'])} cohorts -> {summary['prompts_jsonl']} "
        f"({summary['n_prompt_records']} prompt records)",
        flush=True,
    )
    print(
        f"[tier3-prep] Gate 5 QC: {status} | max_norm_err={qc['normalization_max_abs_err']:.6f} "
        f"| warnings={len(qc['warnings'])} | failures={len(qc['failures'])} "
        f"-> {summary['gate5_qc_report_path']}",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_prepare_tier3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
