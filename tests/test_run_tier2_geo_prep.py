"""Smoke tests for scripts/run_tier2_geo_prep.py CLI argument parsing and offline stages."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_tier2_geo_prep.py"


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("run_tier2_geo_prep", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_arg_parser_flags_and_bonus_toggle():
    cli = _load_cli_module()
    parser = cli.build_arg_parser()

    args = parser.parse_args(
        [
            "--stage",
            "harmonize",
            "--studies",
            "GSE192870,GSE354488",
            "--no-bonus",
            "--out-dir",
            "/tmp/t2",
        ]
    )
    assert args.stage == "harmonize"
    assert args.studies == "GSE192870,GSE354488"
    assert args.include_bonus is False
    assert args.out_dir == "/tmp/t2"

    args_bonus = parser.parse_args(["--include-bonus"])
    assert args_bonus.include_bonus is True


def test_cli_harmonize_stage_offline_smoke(tmp_path: Path):
    cli = _load_cli_module()
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "tier2_out"
    (raw_dir / "annot").mkdir(parents=True)
    (raw_dir / "GSE180712").mkdir(parents=True)

    genes = [f"GENE{i}" for i in range(60)]
    genes_file = tmp_path / "canonical_genes.json"
    genes_file.write_text(json.dumps({g: 0.0 for g in genes}), encoding="utf-8")

    # Minimal NCBI GRCh38 annotation
    annot_df = pd.DataFrame(
        {
            "GeneID": [str(5000 + i) for i in range(60)],
            "Symbol": genes,
            "EnsemblGeneID": [f"ENSG{5000 + i:011d}" for i in range(60)],
            "Synonyms": [""] * 60,
        }
    )
    with gzip.open(raw_dir / "annot" / "Human.GRCh38.p13.annot.tsv.gz", "wt", encoding="utf-8") as f:
        annot_df.to_csv(f, sep="\t", index=False)

    # GSE180712 LK-2 (in-plan) + RERF-LC-AI (bonus) raw counts
    lk2_df = pd.DataFrame(
        {
            "GeneID": [str(5000 + i) for i in range(60)],
            "GeneSymbol": genes,
            "LK2-control_1_Mapped_Reads": [100] * 60,
            "LK2-control_2_Mapped_Reads": [102] * 60,
            "LK2-control_3_Mapped_Reads": [98] * 60,
            "LK2-maspin_1_Mapped_Reads": [400 if i < 55 else 100 for i in range(60)],
            "LK2-maspin_2_Mapped_Reads": [410 if i < 55 else 101 for i in range(60)],
            "LK2-maspin_3_Mapped_Reads": [390 if i < 55 else 99 for i in range(60)],
        }
    )
    with gzip.open(raw_dir / "GSE180712" / "GSE180712_ReadCount_gene_LK2.txt.gz", "wt", encoding="utf-8") as f:
        lk2_df.to_csv(f, sep="\t", index=False)

    rerf_df = pd.DataFrame(
        {
            "GeneID": [str(5000 + i) for i in range(60)],
            "GSM5468782": [100] * 60,
            "GSM5468783": [103] * 60,
            "GSM5468784": [97] * 60,
            "GSM5468785": [350 if i < 55 else 100 for i in range(60)],
            "GSM5468786": [360 if i < 55 else 100 for i in range(60)],
            "GSM5468787": [340 if i < 55 else 100 for i in range(60)],
        }
    )
    with gzip.open(
        raw_dir / "GSE180712" / "GSE180712_raw_counts_GRCh38.p13_NCBI.tsv.gz",
        "wt",
        encoding="utf-8",
    ) as f:
        rerf_df.to_csv(f, sep="\t", index=False)

    # Run with --include-bonus -> expects both LK-2 and bonus RERF-LC-AI
    rc = cli.main(
        [
            "--stage",
            "harmonize",
            "--studies",
            "GSE180712",
            "--include-bonus",
            "--no-prefer-pydeseq2",
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--drive-root",
            str(tmp_path / "drive"),
            "--hf-cache-dir",
            str(tmp_path / "hf_cache"),
            "--genes-file",
            str(genes_file),
        ]
    )
    assert rc == 0
    manifest = pd.read_csv(out_dir / "tier2_lusc_manifest.csv")
    assert set(manifest["contrast_id"]) == {
        "GSE180712_LK2_SERPINB5_oe",
        "GSE180712_RERFLCAI_SERPINB5_oe",
    }

    # Run with --no-bonus -> excludes RERF-LC-AI
    out_dir_no_bonus = tmp_path / "tier2_no_bonus"
    rc2 = cli.main(
        [
            "--stage",
            "harmonize",
            "--studies",
            "GSE180712",
            "--no-bonus",
            "--no-prefer-pydeseq2",
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir_no_bonus),
            "--drive-root",
            str(tmp_path / "drive"),
            "--hf-cache-dir",
            str(tmp_path / "hf_cache"),
            "--genes-file",
            str(genes_file),
        ]
    )
    assert rc2 == 0
    manifest_nb = pd.read_csv(out_dir_no_bonus / "tier2_lusc_manifest.csv")
    assert list(manifest_nb["contrast_id"]) == ["GSE180712_LK2_SERPINB5_oe"]
