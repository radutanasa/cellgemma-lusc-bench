"""Unit tests for Tier 2 GEO parsers, every live-audited trap, DE, Gate 2 QC, and atomic bundles."""

from __future__ import annotations

import gzip
import io
import json
import struct
import tarfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpyxl
import pandas as pd
import pytest

from cellgemma_lusc.data.gene_harmonizer import GeneAnnotationIndex
from cellgemma_lusc.data.geo_lusc import (
    BUNDLE_NPZ_FILENAME,
    GATE2_QC_JSON_FILENAME,
    GSE279133_COMBO_REP2_COL,
    GSE279133_SHEET_NAME,
    MANIFEST_CSV_FILENAME,
    benjamini_hochberg_fdr,
    compute_moderated_t_de,
    compute_replicate_split_half_r,
    download_geo_file,
    evaluate_gate2_qc,
    load_tier2_bundle,
    load_tier2_config,
    parse_gse150300_xlsx,
    parse_gse162676_prmt1i,
    parse_gse221430_study,
    parse_gse279133_xls,
    parse_gse283955_salmon_tar,
    parse_gse289045_rsem_tar,
    parse_gse292426_log2cpm,
    parse_gse354488_cddo_me,
    process_tier2_study,
    run_tier2_harmonization,
    validate_direct_geo_url,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_YAML = REPO_ROOT / "configs" / "datasets.yaml"


def _make_minimal_biff8_xls(sheet_name: str, rows: list[list[object]]) -> bytes:
    """Create a genuine binary OLE2 BIFF8 .xls workbook readable by xlrd>=2.0.1."""

    def rec(rec_id: int, payload: bytes) -> bytes:
        return struct.pack("<HH", rec_id, len(payload)) + payload

    def biff_str(text: str, two_byte_len: bool = True) -> bytes:
        enc = text.encode("latin1")
        return (
            struct.pack("<HB", len(enc), 0) if two_byte_len else struct.pack("<BB", len(enc), 0)
        ) + enc

    sst_strings: list[str] = []
    sst_idx: dict[str, int] = {}
    for row in rows:
        for val in row:
            if isinstance(val, str) and val not in sst_idx:
                sst_idx[val] = len(sst_strings)
                sst_strings.append(val)

    sheet_parts = [rec(0x0809, struct.pack("<HHHHHHHH", 0x0600, 0x0010, 0, 0, 0, 0, 0, 0))]
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            if isinstance(val, str):
                sheet_parts.append(rec(0x00FD, struct.pack("<HHHI", r_idx, c_idx, 0, sst_idx[val])))
            else:
                sheet_parts.append(rec(0x0203, struct.pack("<HHHd", r_idx, c_idx, 0, float(val))))
    sheet_parts.append(rec(0x000A, b""))
    sheet_stream = b"".join(sheet_parts)

    bof = rec(0x0809, struct.pack("<HHHHHHHH", 0x0600, 0x0005, 0, 0, 0, 0, 0, 0))
    codepage = rec(0x0042, struct.pack("<H", 1252))
    sst_payload = struct.pack("<II", len(sst_strings), len(sst_strings)) + b"".join(
        biff_str(s, two_byte_len=True) for s in sst_strings
    )
    sst = rec(0x00FC, sst_payload)
    eof = rec(0x000A, b"")

    bs_stub = rec(0x0085, struct.pack("<IH", 0, 0) + biff_str(sheet_name, two_byte_len=False))
    sheet_offset = len(bof) + len(codepage) + len(bs_stub) + len(sst) + len(eof)
    boundsheet = rec(
        0x0085, struct.pack("<IH", sheet_offset, 0) + biff_str(sheet_name, two_byte_len=False)
    )
    wb_stream = bof + codepage + boundsheet + sst + eof + sheet_stream

    if len(wb_stream) < 4096:
        wb_stream += b"\x00" * (4096 - len(wb_stream))
    wb_sectors = (len(wb_stream) + 511) // 512
    wb_padded = wb_stream.ljust(wb_sectors * 512, b"\x00")

    fat_entries = [0xFFFFFFFD, 0xFFFFFFFE]
    for i in range(wb_sectors):
        fat_entries.append(2 + i + 1 if i + 1 < wb_sectors else 0xFFFFFFFE)
    fat_entries.extend([0xFFFFFFFF] * (128 - len(fat_entries)))
    fat_sector = struct.pack("<128I", *fat_entries)

    def dir_entry(
        name: str, obj_type: int, start_sec: int, size: int, child: int = 0xFFFFFFFF
    ) -> bytes:
        u16 = (name + "\x00").encode("utf-16-le")
        return (
            struct.pack(
                "<64sHBBIII16sIQQII",
                u16.ljust(64, b"\x00"),
                len(u16),
                obj_type,
                1,
                0xFFFFFFFF,
                0xFFFFFFFF,
                child,
                b"\x00" * 16,
                0,
                0,
                0,
                start_sec,
                size,
            )
            + b"\x00" * 4
        )

    dir_sector = (
        dir_entry("Root Entry", 5, 0xFFFFFFFE, 0, child=1)
        + dir_entry("Workbook", 2, 2, len(wb_stream))
        + b"\x00" * 256
    )
    difat = [0] + [0xFFFFFFFF] * 108
    header = (
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
        + b"\x00" * 16
        + struct.pack("<HHHHH", 0x003E, 0x0003, 0xFFFE, 9, 6)
        + b"\x00" * 10
        + struct.pack("<IIIIIIII", 1, 1, 0, 4096, 0xFFFFFFFE, 0, 0xFFFFFFFE, 0)
        + struct.pack("<109I", *difat)
    )
    return header + fat_sector + dir_sector + wb_padded


def _sample_annot_index() -> GeneAnnotationIndex:
    return GeneAnnotationIndex.from_mappings(
        entrez_to_symbol={
            "3162": "HMOX1",
            "1728": "NQO1",
            "23657": "SLC7A11",
            "2730": "GCLM",
            "7157": "TP53",
            "6657": "SOX2",
            "57448": "BIRC6",
            "90993": "CREB3L1",
            "5268": "SERPINB5",
            "3458": "IFNG",
        },
        ensembl_to_symbol={
            "ENSG00000100292": "HMOX1",
            "ENSG00000181019": "NQO1",
            "ENSG00000151012": "SLC7A11",
            "ENSG00000023909": "GCLM",
            "ENSG00000141510": "TP53",
            "ENSG00000181449": "SOX2",
            "ENSG00000115760": "BIRC6",
            "ENSG00000157613": "CREB3L1",
            "ENSG00000206075": "SERPINB5",
            "ENSG00000111537": "IFNG",
        },
    )


def test_downloader_rejects_recaptcha_urls_and_html_pages(tmp_path: Path):
    with pytest.raises(ValueError, match="reCAPTCHA-prone"):
        validate_direct_geo_url(
            "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE237935&format=file"
        )

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._buf = io.BytesIO(payload)

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResp(b"<!DOCTYPE html><html>reCAPTCHA challenge</html>"),
    ):
        with pytest.raises(RuntimeError, match="HTML/reCAPTCHA"):
            download_geo_file(
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE192nnn/GSE192870/suppl/test.tsv.gz",
                tmp_path / "test.tsv.gz",
                retries=1,
            )


def test_gse279133_binary_xls_and_combo_rep2_typo(tmp_path: Path):
    rows = [
        [
            "Geneid",
            "H1703_Veh_1",
            "H1703_Veh_2",
            "H1703_Veh_3",
            "H1703_Veh_4",
            "H1703_Combo_1",
            GSE279133_COMBO_REP2_COL,  # literal 'H1703_ Combo_rep2'
            "H1703_Combo_3",
            "H1703_Combo_4",
        ],
        ["ENSG00000141510.18", 100, 110, 95, 105, 400, 420, 390, 410],
        ["ENSG00000181449.4", 500, 520, 480, 510, 120, 115, 125, 118],
    ]
    xls_gz = tmp_path / "GSE279133_raw_count_RNAseq_invitro_1d_tx.xls.gz"
    xls_gz.write_bytes(gzip.compress(_make_minimal_biff8_xls(GSE279133_SHEET_NAME, rows)))

    df = parse_gse279133_xls(xls_gz)
    assert GSE279133_COMBO_REP2_COL in df.columns
    assert list(df["Geneid"]) == ["ENSG00000141510.18", "ENSG00000181449.4"]
    assert df.loc[0, GSE279133_COMBO_REP2_COL] == pytest.approx(420.0)


def test_gse354488_sign_flip_and_nrf2_sanity_check(tmp_path: Path):
    norm_path = tmp_path / "GSE354488_DESeq2_all_normalized_counts.tsv.gz"
    de_path = tmp_path / "GSE354488_DESeq2_Treatment_CALU1_vs_CDDO.tsv.gz"

    norm_df = pd.DataFrame(
        {
            "gene_id": [
                "ENSG00000100292.15",
                "ENSG00000181019.13",
                "ENSG00000151012.14",
                "ENSG00000023909.10",
            ],
            "symbol": ["HMOX1", "NQO1", "SLC7A11", "GCLM"],
            "CALU1-DMSO-1": [20.0, 100.0, 50.0, 80.0],
            "CALU1-DMSO-2": [22.0, 95.0, 48.0, 82.0],
            "CALU1-DMSO-3": [18.0, 105.0, 52.0, 78.0],
            "CALU1-CDDO-1": [420.0, 340.0, 270.0, 410.0],
            "CALU1-CDDO-2": [400.0, 350.0, 280.0, 420.0],
            "CALU1-CDDO-3": [430.0, 330.0, 260.0, 405.0],
        }
    )
    # Inverted author DESeq2 table: log2(DMSO / CDDO-Me) is NEGATIVE for NRF2 targets!
    de_df = pd.DataFrame(
        {
            "baseMean": [200.0, 220.0, 160.0, 240.0],
            "log2FoldChange": [-4.42, -1.77, -2.45, -2.37],
            "lfcSE": [0.15, 0.12, 0.14, 0.13],
            "pvalue": [1e-20, 1e-10, 1e-15, 1e-14],
            "padj": [1e-18, 1e-8, 1e-13, 1e-12],
            "gene_id": ["HMOX1", "NQO1", "SLC7A11", "GCLM"],
        }
    )
    with gzip.open(norm_path, "wt", encoding="utf-8") as f:
        norm_df.to_csv(f, sep="\t", index=False)
    with gzip.open(de_path, "wt", encoding="utf-8") as f:
        de_df.to_csv(f, sep="\t", index=False)

    # With sign_flip=True: NRF2 markers flip positive & sanity passes
    _, fixed_de, sanity = parse_gse354488_cddo_me(norm_path, de_path, sign_flip=True)
    assert sanity["sanity_passed"] is True
    assert sanity["sign_flip_applied"] is True
    hmox1_lfc = float(fixed_de.loc[fixed_de["gene_id"] == "HMOX1", "log2FoldChange"].iloc[0])
    assert hmox1_lfc == pytest.approx(4.42)

    # With sign_flip=False: NRF2 positive-control sanity check MUST catch the inverted sign!
    with pytest.raises(ValueError, match="NRF2 positive-control sign check FAILED"):
        parse_gse354488_cddo_me(norm_path, de_path, sign_flip=False)


def test_gse292426_duplicate_header_fix_and_negative_log2cpm_preserved(tmp_path: Path):
    p = tmp_path / "GSE292426_Normcounts_H2170_Veh_vs_TAK228.txt.gz"
    content = (
        "GeneID\tH2170_Veh_1\tH2170_Veh_1\tH2170_Veh_3\tH2170_TAK228_1\tH2170_TAK228_2\tH2170_TAK228_3\n"
        "TP53\t-6.38\t-4.04\t-6.50\t-1.20\t-1.10\t-1.30\n"
        "SOX2\t8.50\t8.60\t8.40\t6.10\t6.05\t6.15\n"
    )
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write(content)

    df = parse_gse292426_log2cpm(p)
    assert list(df.columns) == [
        "GeneID",
        "H2170_Veh_1",
        "H2170_Veh_2",
        "H2170_Veh_3",
        "H2170_TAK228_1",
        "H2170_TAK228_2",
        "H2170_TAK228_3",
    ]
    # Negative log2(CPM) floats preserved without double-logging or NaN coercion
    assert df.loc[0, "H2170_Veh_1"] == pytest.approx(-6.38)
    assert df.loc[0, "H2170_Veh_2"] == pytest.approx(-4.04)


def test_gse283955_salmon_tar_and_gse289045_rsem_tar(tmp_path: Path):
    # GSE283955 Salmon quant.sf.gz tar with two isoforms per gene
    salmon_tar = tmp_path / "GSE283955_RAW.tar"
    with tarfile.open(salmon_tar, "w") as tf:
        for gsm, mult in [("GSM8674840", 1.0), ("GSM8674842", 4.0)]:
            sf_text = (
                "Name\tLength\tEffectiveLength\tTPM\tNumReads\n"
                f"ENST000001.1|ENSG00000157613.5|-|-|CREB3L1-201|CREB3L1|1500|protein_coding|\t1500\t1300\t10.0\t{10.0 * mult}\n"
                f"ENST000002.1|ENSG00000157613.5|-|-|CREB3L1-202|CREB3L1|1200|protein_coding|\t1200\t1000\t5.0\t{5.5 * mult}\n"
            )
            gz_bytes = gzip.compress(sf_text.encode("utf-8"))
            info = tarfile.TarInfo(name=f"{gsm}_R190001_salmon_quant.sf.gz")
            info.size = len(gz_bytes)
            tf.addfile(info, io.BytesIO(gz_bytes))

    salmon_df = parse_gse283955_salmon_tar(salmon_tar)
    assert list(salmon_df.columns) == ["Name", "GSM8674840", "GSM8674842"]
    from cellgemma_lusc.data.gene_harmonizer import harmonize_expression_matrix

    mat, rep = harmonize_expression_matrix(
        salmon_df,
        target_genes=["CREB3L1", "TP53"],
        sample_columns=["GSM8674840", "GSM8674842"],
        id_column="Name",
        id_type="pipe_gencode",
        aggregation="sum",
        annotation_index=_sample_annot_index(),
    )
    assert mat[0, 0] == pytest.approx(15.5)  # 10.0 + 5.5
    assert mat[0, 1] == pytest.approx(62.0)  # 40.0 + 22.0
    assert rep.duplicate_genes_collapsed == 1

    # GSE289045 RSEM .genes.results.gz tar
    rsem_tar = tmp_path / "GSE289045_RAW.tar"
    with tarfile.open(rsem_tar, "w") as tf:
        for sample, val in [("GSM8782593_H520_PBS_rep1", 675.25), ("GSM8782596_H520_CDDP_rep1", 120.75)]:
            txt = f"gene_id\ttranscript_id(s)\tlength\teffective_length\texpected_count\tTPM\tFPKM\nENSG00000141510\tENST1\t1000\t900\t{val}\t10\t9\n"
            gz_bytes = gzip.compress(txt.encode("utf-8"))
            info = tarfile.TarInfo(name=f"{sample}.genes.results.gz")
            info.size = len(gz_bytes)
            tf.addfile(info, io.BytesIO(gz_bytes))

    rsem_df = parse_gse289045_rsem_tar(rsem_tar)
    assert "GSM8782593_H520_PBS_rep1" in rsem_df.columns
    assert rsem_df.loc[0, "GSM8782593_H520_PBS_rep1"] == pytest.approx(675.25)


def test_gse221430_hcc15_vs_bonus_hcc95_and_gate2_qc(tmp_path: Path):
    study_dir = tmp_path / "GSE221430"
    study_dir.mkdir()
    target_genes = [f"G{i}" for i in range(80)]
    annot = GeneAnnotationIndex.from_mappings(canonical_symbols=target_genes)

    # HCC15: only 2 DEGs (fails Gate 2 >= 50); HCC95 (bonus unseen LUSC): 60 DEGs (passes Gate 2!)
    de_rows = []
    for i, g in enumerate(target_genes):
        de_rows.append(
            {
                "cell_line": "HCC15",
                "Gene": f"ENSG{i:011d}.1",
                "hgnc_symbol": g,
                "logFC": -1.5 if i < 2 else 0.05,
                "AveExpr": 5.0,
                "P.Value": 1e-4 if i < 2 else 0.5,
                "adj.P.Val": 0.01 if i < 2 else 0.8,
            }
        )
        de_rows.append(
            {
                "cell_line": "HCC95",
                "Gene": f"ENSG{i:011d}.1",
                "hgnc_symbol": g,
                "logFC": -1.8 if i < 60 else 0.02,
                "AveExpr": 5.0,
                "P.Value": 1e-5 if i < 60 else 0.6,
                "adj.P.Val": 0.005 if i < 60 else 0.7,
            }
        )
    de_path = study_dir / "GSE221430_BIRC6_DE_sgCh2-2_vs_sgBIRC6.txt.gz"
    with gzip.open(de_path, "wt", encoding="utf-8") as f:
        pd.DataFrame(de_rows).to_csv(f, sep="\t", index=False)

    # Fixed filename (NO '_RNAseq')
    logcpm_path = study_dir / "GSE221430_BIRC6_rep_collapsed_logCPM.txt.gz"
    lc_df = pd.DataFrame(
        {
            "gene ID": target_genes,
            "HCC15_sgCh2_2": [5.0] * len(target_genes),
            "HCC15_sgBIRC6-1": [5.0] * len(target_genes),
            "HCC15_sgBIRC6-4": [5.0] * len(target_genes),
            "HCC95_sgCh2_2": [6.0] * len(target_genes),
            "HCC95_sgBIRC6-1": [4.2 if i < 60 else 6.0 for i in range(len(target_genes))],
            "HCC95_sgBIRC6-4": [4.1 if i < 60 else 6.0 for i in range(len(target_genes))],
        }
    )
    with gzip.open(logcpm_path, "wt", encoding="utf-8") as f:
        lc_df.to_csv(f, sep="\t", index=False)

    parsed = parse_gse221430_study(de_path, logcpm_path=logcpm_path, include_bonus=True)
    assert set(parsed.keys()) == {"GSE221430_HCC15_BIRC6_crispr_ko", "GSE221430_HCC95_BIRC6_crispr_ko"}

    tier2_cfg = load_tier2_config(DATASETS_YAML)
    gse221_cfg = next(s for s in tier2_cfg["studies"] if s["accession"] == "GSE221430")
    recs, _ = process_tier2_study(
        gse221_cfg,
        raw_dir=tmp_path,
        target_genes=target_genes,
        annotation_index=annot,
        include_bonus=True,
        prefer_pydeseq2=False,
    )
    by_id = {r.contrast_id: r for r in recs}
    assert by_id["GSE221430_HCC15_BIRC6_crispr_ko"].gate2_pass is False
    assert "weak_perturbation" in by_id["GSE221430_HCC15_BIRC6_crispr_ko"].gate2_reason
    assert by_id["GSE221430_HCC15_BIRC6_crispr_ko"].in_original_plan is True
    assert by_id["GSE221430_HCC15_BIRC6_crispr_ko"].bonus_unseen_lusc is False

    assert by_id["GSE221430_HCC95_BIRC6_crispr_ko"].gate2_pass is True
    assert by_id["GSE221430_HCC95_BIRC6_crispr_ko"].n_degs_fdr05 == 60
    assert by_id["GSE221430_HCC95_BIRC6_crispr_ko"].in_original_plan is False
    assert by_id["GSE221430_HCC95_BIRC6_crispr_ko"].bonus_unseen_lusc is True


def test_gse162676_excludes_ncih226_and_uses_matched_ncbi_dmso_baselines(tmp_path: Path):
    study_dir = tmp_path / "GSE162676"
    study_dir.mkdir()
    lfc_path = study_dir / "GSE162676_DESeq2_output.concat.allsamples.txt.gz"
    ncbi_path = study_dir / "GSE162676_raw_counts_GRCh38.p13_NCBI.tsv.gz"

    rows = []
    for sname in [
        "LUSC_EBC1_GSK712_DMSO_2000_D5",
        "LUSC_LK2_GSK712_DMSO_2000_D5",
        "LUSC_NCIH226_GSK712_DMSO_2000_D5",  # Mesothelioma -> MUST BE EXCLUDED!
        "LUAD_NCIH1563_GSK712_DMSO_2000_D5",  # LUAD -> MUST BE EXCLUDED!
    ]:
        rows.append(
            {
                "sample_name": sname,
                "geneNames": "ENSG00000141510",
                "HGNC_symbol": "TP53",
                "Log2FoldChange": 1.25,
                "adj.pval": 0.001,
                "Threshold": 1,
                "baseMean": 500.0,
                "lfcSE": 0.2,
                "stat": 5.0,
            }
        )
    with gzip.open(lfc_path, "wt", encoding="utf-8") as f:
        pd.DataFrame(rows).to_csv(f, sep="\t", index=False)

    ncbi_df = pd.DataFrame(
        {
            "GeneID": ["7157"],
            "GSM4956678": [250],  # EBC-1 matched DMSO
            "GSM4956686": [999],  # NCI-H226 mesothelioma -> must be dropped
        }
    )
    with gzip.open(ncbi_path, "wt", encoding="utf-8") as f:
        ncbi_df.to_csv(f, sep="\t", index=False)

    tables, ncbi_parsed, excluded = parse_gse162676_prmt1i(lfc_path, ncbi_raw_counts_path=ncbi_path)
    assert "LUSC_NCIH226_GSK712_DMSO_2000_D5" in excluded
    assert "LUSC_NCIH226_GSK712_DMSO_2000_D5" not in tables
    assert "LUAD_NCIH1563_GSK712_DMSO_2000_D5" not in tables
    assert ncbi_parsed is not None and "GSM4956686" not in ncbi_parsed.columns

    tier2_cfg = load_tier2_config(DATASETS_YAML)
    gse162_cfg = next(a for a in tier2_cfg["audit_arms"] if a["accession"] == "GSE162676")
    ext_lk2 = (np.array([2.5], dtype=np.float32), np.array([6.0], dtype=np.float32))
    recs, _ = process_tier2_study(
        gse162_cfg,
        raw_dir=tmp_path,
        target_genes=["TP53"],
        annotation_index=_sample_annot_index(),
        external_baselines={"LK-2": ext_lk2},
    )
    by_line = {r.cell_line: r for r in recs}
    assert "NCI-H226" not in by_line
    assert by_line["EBC-1"].baseline_source == "ncbi_matched_dmso"
    assert by_line["EBC-1"].ctrl_log1p_cp10k[0] > 0.0
    assert by_line["LK-2"].baseline_source == "external_fallback"
    assert by_line["LK-2"].ctrl_log1p_cp10k[0] == pytest.approx(2.5)


def test_gse150300_xlsx_fallback_and_n1_exploratory_qc(tmp_path: Path):
    xlsx_path = tmp_path / "GSE150300_Raw_data_and_Normalized_counts.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["", "", "Normalized data (log2)", "", "Raw data (RC)", ""])
    ws.append(["ID", "Gene symbol", "H1703-ct-Group-1", "H1703-IFN-Group-2", "H1703-ct-Group-1", "H1703-IFN-Group-2"])
    ws.append([1, "IFNG", 1.2, 5.4, 10, 400])
    ws.append([2, "TP53", 6.0, 6.1, 200, 210])
    wb.save(xlsx_path)

    df = parse_gse150300_xlsx(xlsx_path)
    assert list(df.columns) == ["Gene symbol", "H1703_ctrl_rc", "H1703_ifng_rc"]
    assert df.loc[0, "H1703_ifng_rc"] == pytest.approx(400.0)

    qc = evaluate_gate2_qc(
        delta_lfc=np.array([4.0, 0.1]),
        padj=np.array([np.nan, np.nan]),
        n_ctrl=1,
        n_pert=1,
        gene_coverage_frac=1.0,
        split_half_r=float("nan"),
        pca_separable=None,
    )
    assert qc["gate2_pass"] is False
    assert qc["gate2_reason"] == "exploratory_n1_no_replicates"


def test_moderated_t_split_half_and_resumable_bundle_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(7)
    n_genes = 100
    ctrl = rng.normal(loc=5.0, scale=0.2, size=(n_genes, 3)).astype(np.float32)
    trt = ctrl.copy()
    trt[:60] += 2.5 + rng.normal(0.0, 0.1, size=(60, 3))

    lfc, pvals, padj = compute_moderated_t_de(ctrl, trt)
    assert np.mean(lfc[:60]) > 2.0
    assert int(np.sum(padj < 0.05)) >= 55
    assert np.allclose(benjamini_hochberg_fdr(pvals), padj, equal_nan=True)

    shr = compute_replicate_split_half_r(ctrl, trt)
    assert shr > 0.90

    # End-to-end resumable harmonization across GSE237935 (NCBI GRCh38 primary) -> atomic bundle
    raw_dir = tmp_path / "raw"
    (raw_dir / "GSE237935").mkdir(parents=True)
    genes = [f"GENE{i}" for i in range(60)]
    annot = GeneAnnotationIndex.from_mappings(
        entrez_to_symbol={str(1000 + i): g for i, g in enumerate(genes)}
    )
    counts_df = pd.DataFrame(
        {
            "GeneID": [str(1000 + i) for i in range(60)],
            "GSM7656646": [100] * 60,
            "GSM7656647": [105] * 60,
            "GSM7656648": [95] * 60,
            "GSM7656649": [500 if i < 55 else 100 for i in range(60)],
            "GSM7656650": [520 if i < 55 else 102 for i in range(60)],
            "GSM7656651": [480 if i < 55 else 98 for i in range(60)],
        }
    )
    with gzip.open(
        raw_dir / "GSE237935" / "GSE237935_raw_counts_GRCh38.p13_NCBI.tsv.gz",
        "wt",
        encoding="utf-8",
    ) as f:
        counts_df.to_csv(f, sep="\t", index=False)

    out_dir = tmp_path / "out"
    tier2_cfg = load_tier2_config(DATASETS_YAML)
    bundle, written = run_tier2_harmonization(
        tier2_cfg=tier2_cfg,
        raw_dir=raw_dir,
        out_dir=out_dir,
        target_genes=genes,
        annotation_index=annot,
        studies=["GSE237935"],
        prefer_pydeseq2=False,
    )
    assert written["bundle_npz"].name == BUNDLE_NPZ_FILENAME
    assert written["manifest_csv"].name == MANIFEST_CSV_FILENAME
    assert written["qc_report_json"].name == GATE2_QC_JSON_FILENAME
    assert len(bundle.contrasts) == 1
    assert bundle.contrasts[0].contrast_id == "GSE237935_H520_GOLIM4_sirna"
    assert bundle.contrasts[0].gate2_pass is True

    # Reload atomic bundle + verify JSON report and checkpoint resume
    reloaded = load_tier2_bundle(out_dir)
    assert reloaded.genes == genes
    assert reloaded.contrast_ids == ["GSE237935_H520_GOLIM4_sirna"]
    assert np.allclose(reloaded.delta_lfc_matrix(), bundle.delta_lfc_matrix())

    qc_json = json.loads(written["qc_report_json"].read_text(encoding="utf-8"))
    assert qc_json["n_contrasts"] == 1
    assert qc_json["n_gate2_pass"] == 1
    assert (out_dir / "study_checkpoints" / "GSE237935_with_bonus.npz").is_file()
