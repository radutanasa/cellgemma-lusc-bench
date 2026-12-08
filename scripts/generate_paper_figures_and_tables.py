#!/usr/bin/env python3
"""Deterministic Paper #3 publication figures (1-5) and tables (1-3) generator CLI.

Supports both Google Drive (`--drive-root /content/drive/MyDrive/cellgemma-lusc-bench`, 0 GPU CUs)
and explicit local/store paths (`--tier3-summary`, `--tier4-dir`, `--datasets-config`, etc.).
Gracefully renders every figure/table whose inputs are available, logs skipped items clearly,
writes `paper_figures_tables_manifest.json`, and optionally packages outputs into a zip archive.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Sequence

for _cand in (
    Path(__file__).resolve().parents[1] / "src" if "__file__" in globals() else None,
    Path("/content/cellgemma-lusc-bench/src"),
):
    if _cand is not None and _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        importlib.invalidate_caches()

from cellgemma_lusc.visualization import (  # noqa: E402
    DEFAULT_EXPORT_FORMATS,
    build_table_1_catalog,
    build_table_2_performance,
    build_table_3_deployment,
    load_paper_artifacts,
    render_figure_1,
    render_figure_2,
    render_figure_3,
    render_figure_4,
    render_figure_5,
    write_table_formats,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render Paper #3 publication figures (1-5) and tables (1-3) deterministically."
    )
    parser.add_argument("--drive-root", type=Path, default=None, help="Google Drive benchmark root directory.")
    parser.add_argument("--datasets-config", type=Path, default=None, help="Path to configs/datasets.yaml.")
    parser.add_argument("--tier1-dir", type=Path, default=None, help="Optional Tier 1 metrics directory.")
    parser.add_argument("--tier2-dir", type=Path, default=None, help="Optional Tier 2 metrics/bundles directory.")
    parser.add_argument("--tier2-calibration-dir", type=Path, default=None, help="Optional Tier 2 calibration (Gate 4) directory.")
    parser.add_argument("--tier3-dir", type=Path, default=None, help="Optional Tier 3 clinical results directory.")
    parser.add_argument("--tier3-summary", type=Path, default=None, help="Explicit path to tier3_eval_summary.json.")
    parser.add_argument("--tier3-delta-leak", type=Path, default=None, help="Explicit path to tier3_tcell_delta_leak.json.")
    parser.add_argument("--tier3-responder", type=Path, default=None, help="Explicit path to tier3_responder_separation.csv.")
    parser.add_argument("--tier4-dir", type=Path, default=None, help="Explicit path to Tier 4 ablation CSVs directory.")
    parser.add_argument("--t4-probe", type=Path, default=None, help="Explicit path to tier4_t4_hardware_probe.json.")
    parser.add_argument("--tier4-probe-manifest", type=Path, default=None, help="Explicit path to tier4_probe_manifest.json.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for figures, tables, and manifest.")
    parser.add_argument("--media-dir", type=Path, default=None, help="Optional directory receiving 300 DPI PNG copies.")
    parser.add_argument("--figures", nargs="+", type=int, default=[1, 2, 3, 4, 5], choices=(1, 2, 3, 4, 5))
    parser.add_argument("--tables", nargs="+", type=int, default=[1, 2, 3], choices=(1, 2, 3))
    parser.add_argument("--formats", nargs="+", default=list(DEFAULT_EXPORT_FORMATS), choices=("png", "pdf", "svg"))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--zip-out", type=Path, default=None, help="Optional zip archive bundling all generated outputs.")
    return parser


def run_generation(args: argparse.Namespace) -> dict[str, Any]:
    artifacts = load_paper_artifacts(
        drive_root=args.drive_root,
        datasets_config=args.datasets_config,
        tier1_dir=args.tier1_dir,
        tier2_dir=args.tier2_dir,
        tier2_calibration_dir=args.tier2_calibration_dir,
        tier3_dir=args.tier3_dir,
        tier3_summary=args.tier3_summary,
        tier3_delta_leak=args.tier3_delta_leak,
        tier3_responder=args.tier3_responder,
        tier4_dir=args.tier4_dir,
        t4_probe=args.t4_probe,
        tier4_probe_manifest=args.tier4_probe_manifest,
    )

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    figure_specs = {
        1: ("figure1_study_design", artifacts.has_figure_1_inputs, render_figure_1, "configs/datasets.yaml"),
        2: ("figure2_tier1_tier2_benchmark", artifacts.has_figure_2_inputs, render_figure_2, "Tier 1 + Tier 2 Drive CSVs"),
        3: ("figure3_lusc_decoder_calibration", artifacts.has_figure_3_inputs, render_figure_3, "Tier 2 Calibration (Gate 4) Drive CSVs"),
        4: ("figure4_tier3_clinical_leakage", artifacts.has_figure_4_inputs, render_figure_4, "Tier 3 eval summary + Delta_leak JSON"),
        5: ("figure5_tier4_deployment", artifacts.has_figure_5_inputs, render_figure_5, "Tier 4 ablation CSVs"),
    }

    rendered_figures: dict[str, dict[str, str]] = {}
    skipped_figures: dict[str, str] = {}
    for fig_num in args.figures:
        name, check_fn, render_fn, req_desc = figure_specs[int(fig_num)]
        if not check_fn():
            skipped_figures[name] = f"Missing required inputs: {req_desc}"
            print(f"[skip] {name}: missing {req_desc}", flush=True)
            continue
        written = render_fn(
            artifacts,
            fig_dir,
            formats=args.formats,
            dpi=int(args.dpi),
            media_png_dir=args.media_dir,
        )
        rendered_figures[name] = {k: str(v) for k, v in written.items()}
        print(f"[ok]   {name} -> {', '.join(f'{k}:{v.name}' for k, v in written.items())}", flush=True)

    table_specs = {
        1: (
            "table1_lusc_benchmark_catalog",
            lambda: artifacts.datasets_config is not None,
            build_table_1_catalog,
            "Table 1. Verified LUSC Perturbation Benchmark Catalog Across Tiers 1–3, Audit Arms, and Exclusions.",
            "tab:lusc_catalog",
            "configs/datasets.yaml",
        ),
        2: (
            "table2_quantitative_performance",
            lambda: (
                artifacts.tier1_per_drug is not None
                and (artifacts.tier2_benchmark_by_stratum is not None or artifacts.cal_benchmark_by_stratum is not None)
                and artifacts.tier3_eval_summary is not None
            ),
            build_table_2_performance,
            "Table 2. Quantitative Perturbation Prediction Performance Across Tiers 1–3 with 95% Bootstrap CIs and BH-FDR Adjusted p-Values.",
            "tab:lusc_performance",
            "Tier 1 + Tier 2 + Tier 3 results",
        ),
        3: (
            "table3_deployment_guide",
            artifacts.has_figure_5_inputs,
            build_table_3_deployment,
            "Table 3. Hardware, Quantization, Canonicalization, and Inference-Budget Deployment Guide for CellGemma.",
            "tab:lusc_deployment",
            "Tier 4 ablation CSVs",
        ),
    }

    rendered_tables: dict[str, dict[str, str]] = {}
    skipped_tables: dict[str, str] = {}
    for tab_num in args.tables:
        stem, check_fn, build_fn, caption, label, req_desc = table_specs[int(tab_num)]
        if not check_fn():
            skipped_tables[stem] = f"Missing required inputs: {req_desc}"
            print(f"[skip] {stem}: missing {req_desc}", flush=True)
            continue
        df_t = build_fn(artifacts)
        written = write_table_formats(df_t, tab_dir, stem, caption=caption, label=label)
        rendered_tables[stem] = {k: str(v) for k, v in written.items()}
        print(f"[ok]   {stem} ({len(df_t)} rows) -> csv, md, tex", flush=True)

    manifest = {
        "schema_version": "1.0",
        "out_dir": str(out_dir),
        "media_dir": str(args.media_dir) if args.media_dir is not None else None,
        "rendered_figures": rendered_figures,
        "skipped_figures": skipped_figures,
        "rendered_tables": rendered_tables,
        "skipped_tables": skipped_tables,
        "resolved_inputs": artifacts.resolved_paths,
    }
    manifest_path = out_dir / "paper_figures_tables_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.zip_out is not None:
        zip_path = Path(args.zip_out)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file() and p.resolve() != zip_path.resolve():
                    zf.write(p, arcname=p.relative_to(out_dir))
        manifest["zip_out"] = str(zip_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[zip]  Packaged outputs -> {zip_path}", flush=True)

    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_generation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
