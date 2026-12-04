"""Unit tests for canonical 19,720-gene harmonization across all audited Tier 2 ID formats."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cellgemma_lusc.data.gene_harmonizer import (
    GeneAnnotationIndex,
    harmonize_expression_matrix,
    harmonize_gene_vector,
    parse_gencode_pipe_name,
    parse_mixed_ensembl_pipe_hgnc,
    strip_ensembl_version,
)


def _build_test_index(tmp_path: Path) -> GeneAnnotationIndex:
    annot_path = tmp_path / "Human.GRCh38.p13.annot.tsv.gz"
    tsv = (
        "GeneID\tSymbol\tEnsemblGeneID\tSynonyms\n"
        "7157\tTP53\tENSG00000141510\tP53|LFS1\n"
        "4780\tNFE2L2\tENSG00000116044\tNRF2|HEBP1\n"
        "3162\tHMOX1\tENSG00000100292\tHO-1|HSP32\n"
        "1728\tNQO1\tENSG00000181019\tDTD|QR1\n"
        "23657\tSLC7A11\tENSG00000151012\txCT\n"
        "6657\tSOX2\tENSG00000181449\tANOP3\n"
        "84220\tKHDC4\tENSG00000132680\tKIAA0907\n"
    )
    with gzip.open(annot_path, "wt", encoding="utf-8") as handle:
        handle.write(tsv)
    return GeneAnnotationIndex.from_ncbi_annot_tsv(annot_path)


def test_strip_and_pipe_parsers():
    assert strip_ensembl_version("ENSG00000141510.18") == "ENSG00000141510"
    assert strip_ensembl_version("gene:ENSG00000085224") == "ENSG00000085224"

    sym, ens = parse_gencode_pipe_name(
        "ENST00000269305.9|ENSG00000141510.18|OTTHUMG1|OTTHUMT1|TP53-201|TP53|2512|protein_coding|"
    )
    assert sym == "TP53"
    assert ens == "ENSG00000141510"

    sym2, ens2 = parse_mixed_ensembl_pipe_hgnc("ENSG00000132680|KHDC4")
    assert sym2 == "KHDC4"
    assert ens2 == "ENSG00000132680"

    sym3, ens3 = parse_mixed_ensembl_pipe_hgnc("ENSG00000141510")
    assert sym3 is None
    assert ens3 == "ENSG00000141510"


def test_harmonizer_all_id_types_and_duplicate_sum_vs_mean(tmp_path: Path):
    index = _build_test_index(tmp_path)
    target_genes = ["HMOX1", "KHDC4", "NFE2L2", "NQO1", "SLC7A11", "SOX2", "TP53"]

    # Mix Ensembl versioned, unversioned, Entrez, HGNC alias, GENCODE pipe, and GSE247512 mixed pipe
    df = pd.DataFrame(
        {
            "raw_id": [
                "ENSG00000141510.18",  # TP53 versioned
                "ENST00000269305.9|ENSG00000141510.18|-|-|TP53-201|TP53|2512|protein_coding|",  # TP53 dup!
                "4780",  # NFE2L2 Entrez
                "NRF2",  # NFE2L2 synonym dup!
                "ENSG00000100292",  # HMOX1 unversioned
                "ENSG00000132680|KHDC4",  # GSE247512 pipe
                "UNKNOWN_LNCRNA_1",
            ],
            "s1": [10.0, 20.0, 4.0, 6.0, 100.0, 50.0, 999.0],
            "s2": [30.0, 40.0, 8.0, 12.0, 200.0, 70.0, 888.0],
        }
    )

    mat_sum, rep_sum = harmonize_expression_matrix(
        df,
        target_genes=target_genes,
        sample_columns=["s1", "s2"],
        id_column="raw_id",
        id_type="auto",
        aggregation="sum",
        annotation_index=index,
        study_id="TEST_SUM",
    )
    assert mat_sum.shape == (len(target_genes), 2)
    # TP53 at index 6: 10+20=30, 30+40=70
    assert mat_sum[6, 0] == pytest.approx(30.0)
    assert mat_sum[6, 1] == pytest.approx(70.0)
    # NFE2L2 at index 2: 4+6=10, 8+12=20
    assert mat_sum[2, 0] == pytest.approx(10.0)
    assert mat_sum[2, 1] == pytest.approx(20.0)
    # HMOX1 at index 0, KHDC4 at index 1
    assert mat_sum[0, 0] == pytest.approx(100.0)
    assert mat_sum[1, 0] == pytest.approx(50.0)
    # Missing target gene SOX2 (index 5) filled with 0.0
    assert mat_sum[5, 0] == pytest.approx(0.0)
    assert rep_sum.mapped_genes == 4
    assert rep_sum.duplicate_genes_collapsed == 2
    assert rep_sum.coverage_frac == pytest.approx(4 / 7)
    assert rep_sum.unmapped_examples == ["UNKNOWN_LNCRNA_1"]

    mat_mean, rep_mean = harmonize_expression_matrix(
        df,
        target_genes=target_genes,
        sample_columns=["s1", "s2"],
        id_column="raw_id",
        id_type="auto",
        aggregation="mean",
        annotation_index=index,
        study_id="TEST_MEAN",
    )
    # TP53 mean: (10+20)/2 = 15, (30+40)/2 = 35
    assert mat_mean[6, 0] == pytest.approx(15.0)
    assert mat_mean[6, 1] == pytest.approx(35.0)
    assert rep_mean.aggregation_mode == "mean"


def test_harmonize_gene_vector_preserves_nan_fill_for_padj(tmp_path: Path):
    index = _build_test_index(tmp_path)
    target_genes = ["HMOX1", "TP53", "SOX2"]
    df = pd.DataFrame(
        {
            "gene_id": ["ENSG00000100292.5", "ENSG00000141510.18"],
            "padj": [0.001, 0.25],
        }
    )
    vec, rep = harmonize_gene_vector(
        df,
        target_genes=target_genes,
        value_column="padj",
        id_column="gene_id",
        id_type="ensembl_with_version",
        aggregation="mean",
        annotation_index=index,
        fill_value=np.nan,
    )
    assert vec[0] == pytest.approx(0.001)
    assert vec[1] == pytest.approx(0.25)
    assert np.isnan(vec[2])
    assert rep.mapped_genes == 2
