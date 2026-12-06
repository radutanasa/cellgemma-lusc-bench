"""Offline unit tests for Tier 3 clinical cohorts, prompts, multi-decoder eval, and CLI."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import io as sp_io
from scipy import sparse as sp

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.data import tier3_gse207422_gse176021 as t3_hu
from cellgemma_lusc.data.tier3_common import (
    TIER3_TARGET_SUM,
    Tier3CohortBundle,
    Tier3ContrastRecord,
    annotate_broad_compartments,
    build_micro_pseudobulks,
    deduplicate_gene_symbols,
    load_tier3_bundle,
    normalize_cellgemma_log1p,
    save_tier3_bundle,
    verify_tier3_gate5_qc,
)
from cellgemma_lusc.data.tier3_gse207422_gse176021 import (
    extract_tar_skipping_appledouble,
    load_gse176021_cohort,
    load_gse176021_sample_matrix,
    load_gse207422_cohort,
    parse_gse207422_clinical_xlsx,
    stream_gse207422_tsv_gz_to_csr,
)
from cellgemma_lusc.data.tier3_gse243013_gse154826 import (
    _parse_gse154826_annotations,
    build_patient_balanced_baseline,
    get_gse154826_batches,
    load_gse154826_10x_batch,
    parse_gse243013_metadata,
    stream_gse243013_transposed_mtx_gz,
)
from cellgemma_lusc.decoder.expression_decoder import ExpressionDecoder, save_decoder
from cellgemma_lusc.evaluation.tier3_clinical_eval import (
    Tier3ContrastMetrics,
    compute_responder_separation,
    compute_t_cell_delta_leak,
    evaluate_tier3_multi_decoder,
    load_optional_lusc_bulk_decoder,
)
from cellgemma_lusc.prompts.tier3_prompts import (
    build_tier3_prompt_records,
    compute_prompt_sha256,
    is_prompt_record_outcome_blind,
    load_tier3_prompts_jsonl,
    save_tier3_prompts_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _add_tar_bytes(tf: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))


def _make_10x_mtx_bytes(barcodes: list[str], features: list[str], mat_feat_by_cell: sp.coo_matrix) -> tuple[bytes, bytes, bytes]:
    buf = io.BytesIO()
    sp_io.mmwrite(buf, mat_feat_by_cell)
    return (
        gzip.compress(("\n".join(barcodes) + "\n").encode("utf-8")),
        gzip.compress(("\n".join(features) + "\n").encode("utf-8")),
        gzip.compress(buf.getvalue()),
    )


# --- 1. Common core & Gate 5 QC ---


def test_common_normalization_dedup_compartments_and_bundle_roundtrip(tmp_path: Path):
    raw = sp.csr_matrix(np.random.default_rng(7).poisson(lam=3.0, size=(25, 10)).astype(np.float32))
    pbs = build_micro_pseudobulks(raw, cells_per_pseudobulk=5, max_pseudobulks=4, seed=42)
    assert pbs.shape == (4, 10) and pbs.dtype == np.float32
    assert np.all(np.abs(np.expm1(pbs.astype(np.float64)).sum(axis=1) - TIER3_TARGET_SUM) < 1e-2)

    dup_mat = sp.csr_matrix(np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 0.0, 7.0, 2.0]], dtype=np.float32))
    uniq_genes, summed = deduplicate_gene_symbols(["TP53", "CD3D", "TP53", "LYZ"], dup_mat, axis=1, strategy="sum")
    assert uniq_genes == ["TP53", "CD3D", "LYZ"]
    np.testing.assert_allclose(summed.toarray(), [[4.0, 2.0, 4.0], [12.0, 0.0, 2.0]])
    _, averaged = deduplicate_gene_symbols(["TP53", "CD3D", "TP53", "LYZ"], dup_mat, axis=1, strategy="mean")
    np.testing.assert_allclose(averaged.toarray(), [[2.0, 2.0, 4.0], [6.0, 0.0, 2.0]])

    marker_genes = ["CD3D", "CD3E", "MS4A1", "CD79A", "LYZ", "CD68", "EPCAM", "KRT5", "COL1A1", "DCN", "GAPDH"]
    comp_counts = np.zeros((6, len(marker_genes)), dtype=np.float32)
    for row_i, cols in enumerate(([0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10])):
        comp_counts[row_i, cols] = 50.0
    assert annotate_broad_compartments(sp.csr_matrix(comp_counts), marker_genes) == [
        "t_nk", "b_plasma", "myeloid", "epithelial_tumor", "stromal", "other",
    ]

    ctrl = normalize_cellgemma_log1p(np.array([[10.0, 20.0, 30.0]], dtype=np.float32))
    trt = normalize_cellgemma_log1p(np.array([[20.0, 10.0, 30.0]], dtype=np.float32))
    rec = Tier3ContrastRecord(
        "GSE207422_P03_t_nk_pre_vs_post", "GSE207422", "P03", "t_nk", "unpaired_pre_vs_post_chemo_io",
        "Toripalimab+Carboplatin+Gemcitabine", "MPR", "BD_Rhapsody", 40, 50, 2, 2,
        False, True, qc_flags=["p01_tb_depleted"], notes="roundtrip",
    )
    bundle = Tier3CohortBundle("GSE207422", ["CD3D", "LYZ", "KRT5"], ctrl, trt, trt - ctrl, [rec], {"v": 1})
    paths = save_tier3_bundle(bundle, tmp_path / "bundles")
    assert paths["npz"].is_file() and paths["manifest_csv"].is_file() and paths["metadata_json"].is_file()
    reloaded = load_tier3_bundle(paths["npz"], paths["manifest_csv"])
    assert reloaded.cohort_id == "GSE207422" and reloaded.gene_names == ["CD3D", "LYZ", "KRT5"] and reloaded.metadata == {"v": 1}
    assert reloaded.records[0].qc_flags == ["p01_tb_depleted"] and reloaded.records[0].is_primary_chemo_io is True
    np.testing.assert_allclose(reloaded.delta_expr, bundle.delta_expr, atol=1e-6)


def test_gate5_qc_pass_and_fail_assertions(tmp_path: Path):
    genes = [f"G{i}" for i in range(10)]
    ctrl = normalize_cellgemma_log1p(np.arange(1, 11, dtype=np.float32).reshape(1, -1))
    trt = normalize_cellgemma_log1p(np.arange(10, 0, -1, dtype=np.float32).reshape(1, -1))
    prim_rec = Tier3ContrastRecord("C_PRIM", "GSE207422", "P03", "t_nk", "pre_vs_post", "anti_pd1_chemo", "MPR", "BD_Rhapsody", 20, 20, 1, 1, False, True)
    leak_rec = Tier3ContrastRecord("C_LEAK", "GSE176021", "MD01-005", "t_nk", "normal_lung_to_tumor_pd1", "Nivolumab", "MPR", "10x", 20, 20, 1, 1, True, False)
    b_prim = Tier3CohortBundle("GSE207422", genes, ctrl, trt, trt - ctrl, [prim_rec])
    b_leak = Tier3CohortBundle("GSE176021", genes, ctrl, trt, trt - ctrl, [leak_rec])

    qc_path = tmp_path / "gate5_qc.json"
    ok_rep = verify_tier3_gate5_qc([b_prim, b_leak], tisch_vocab=genes[:9], min_vocab_overlap=0.80, out_path=qc_path)
    assert ok_rep.passed is True and ok_rep.failures == [] and ok_rep.normalization_max_abs_err < 1e-2
    assert json.loads(qc_path.read_text(encoding="utf-8"))["passed"] is True

    bad_ctrl = ctrl * 1.5
    b_bad = Tier3CohortBundle("GSE207422", genes, bad_ctrl, trt, trt - bad_ctrl, [prim_rec])
    fail_rep = verify_tier3_gate5_qc([b_bad], tisch_vocab=[f"OTHER{i}" for i in range(10)], min_vocab_overlap=0.80)
    assert fail_rep.passed is False
    joined = " | ".join(fail_rep.failures)
    assert "1543.0" in joined and "TISCH vocab overlap" in joined and "Missing GSE176021 t_nk leakage control" in joined


# --- 2. GSE207422 traps ---


def test_gse207422_xlsx_legend_stripping_and_cremlizumab_fix(tmp_path: Path):
    xlsx_path = tmp_path / "GSE207422_NSCLC_bulk_RNAseq_metadata.xlsx"
    pd.DataFrame([
        {"Sample": "R20059498LR01", "Patient": "P21", "Histology": "LUSC", "Timepoint": "Pre-treatment biopsy", "PD-1": "Cremlizumab", "Response": "NMPR"},
        {"Sample": "R20030544LR01", "Patient": "P16", "Histology": "LUSC", "Timepoint": "Pre-treatment biopsy", "PD-1": "Toripalimab", "Response": "MPR"},
        {"Sample": "R20099999LR01", "Patient": "P99", "Histology": "LUAD", "Timepoint": "Pre-treatment biopsy", "PD-1": "Sintilimab", "Response": "MPR"},
        {"Sample": "RECIST: Response Evaluation Criteria in Solid Tumors", "Patient": None, "Histology": None, "Timepoint": None, "PD-1": None, "Response": None},
        {"Sample": "MPR: major pathologic response", "Patient": None, "Histology": None, "Timepoint": None, "PD-1": None, "Response": None},
        {"Sample": "NMPR: non-major pathologic response", "Patient": None, "Histology": None, "Timepoint": None, "PD-1": None, "Response": None},
        {"Sample": "pCR: pathologic complete response", "Patient": None, "Histology": None, "Timepoint": None, "PD-1": None, "Response": None},
    ]).to_excel(xlsx_path, index=False)

    parsed = parse_gse207422_clinical_xlsx(xlsx_path)
    assert len(parsed) == 3
    assert parsed.loc[0, "raw_regimen"] == "Cremlizumab"
    assert parsed.loc[0, "regimen"] == "Camrelizumab" and parsed.loc[0, "PD-1"] == "Camrelizumab"
    assert parsed["is_lusc"].tolist() == [True, True, False] and parsed["is_lusc_pre_tx_bulk"].tolist() == [True, True, False]


def test_gse207422_tsv_gz_streaming_and_cohort_loader(tmp_path: Path):
    cohort_dir = tmp_path / "GSE207422"
    cohort_dir.mkdir(parents=True)
    genes = ["CD3D", "CD3E", "EPCAM", "KRT5", "CD3D", "LYZ"]
    cells = [
        *(f"{s}_{tag}" for s in ("BD_immune01", "BD_immune03", "BD_immune13", "BD_immune14") for tag in ("t1", "t2", "e1", "e2")),
        "BD_immune02_nonlusc",
    ]
    mat = np.zeros((len(genes), len(cells)), dtype=np.int32)
    for j, cid in enumerate(cells):
        mat[[0, 1, 4, 5] if "_t" in cid else [2, 3, 5], j] = [20, 30, 5, 1] if "_t" in cid else [40, 35, 1]

    umi_path = cohort_dir / "GSE207422_NSCLC_scRNAseq_UMI_matrix.txt.gz"
    lines = ["\t".join(["Gene"] + cells)] + ["\t".join([g] + [str(int(v)) for v in mat[i]]) for i, g in enumerate(genes)]
    with gzip.open(umi_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    kept_cells, uniq_genes, csr = stream_gse207422_tsv_gz_to_csr(umi_path, keep_cell_ids={"BD_immune01_t1", "BD_immune03_e1"})
    assert kept_cells == ["BD_immune01_t1", "BD_immune03_e1"] and uniq_genes == ["CD3D", "CD3E", "EPCAM", "KRT5", "LYZ"]
    assert csr.shape == (2, 5) and csr.dtype == np.float32 and float(csr[0, 0]) == 25.0

    bundle = load_gse207422_cohort(tmp_path, cells_per_pseudobulk=2, max_pseudobulks_per_group=5, download=False, include_bulk=False)
    assert bundle.cohort_id == "GSE207422" and bundle.metadata["n_lusc_scrna_cells"] == 16
    by_key = {(r.patient_id, r.compartment): r for r in bundle.records}
    assert "p01_tb_depleted" in by_key[("P03", "t_nk")].qc_flags and "p01_tb_depleted" in by_key[("P03", "whole_tme")].qc_flags
    assert "low_tumor_content" not in by_key[("P03", "epithelial_tumor")].qc_flags
    assert "low_tumor_content" in by_key[("P13", "epithelial_tumor")].qc_flags
    assert "low_tumor_content" in by_key[("P14", "whole_tme")].qc_flags
    assert all(r.is_primary_chemo_io and not r.is_leakage_control for r in bundle.records)
    assert np.all(np.abs(np.expm1(np.vstack([bundle.control_expr, bundle.treated_expr]).astype(np.float64)).sum(axis=1) - TIER3_TARGET_SUM) < 1e-2)


# --- 3. GSE243013 + GSE154826 traps ---


def test_gse243013_metadata_and_transposed_mtx_streaming(tmp_path: Path):
    meta_path = tmp_path / "GSE243013_NSCLC_immune_scRNA_metadata.csv.gz"
    pd.DataFrame([
        {"cell_id": "C0", "patient_id": "P10", "cancer_type": "LUSC", "major_cell_type": "T/NK", "anti_pd1": "Tislelizumab", "chemotherapy": "Carboplatin", "targeted_therapy": "None", "pathological_response": "unknowm"},
        {"cell_id": "C1", "patient_id": "P11", "cancer_type": "LUSC", "major_cell_type": "Myeloid", "anti_pd1": "None", "chemotherapy": "Carboplatin", "targeted_therapy": "None", "pathological_response": "non-MPR"},
        {"cell_id": "C2", "patient_id": "P12", "cancer_type": "LUSC", "major_cell_type": "T/NK", "anti_pd1": "Sintilimab", "chemotherapy": "Paclitaxel", "targeted_therapy": "Apatinib", "pathological_response": "MPR"},
        {"cell_id": "C3", "patient_id": "P13", "cancer_type": "LUAD", "major_cell_type": "T/NK", "anti_pd1": "Tislelizumab", "chemotherapy": "Carboplatin", "targeted_therapy": "None", "pathological_response": "pCR"},
        {"cell_id": "C4", "patient_id": "P14", "cancer_type": "Adenosquamous", "major_cell_type": "B cell", "anti_pd1": "Tislelizumab", "chemotherapy": "Carboplatin", "targeted_therapy": "None", "pathological_response": "MPR"},
    ]).to_csv(meta_path, index=False, compression="gzip")

    parsed = parse_gse243013_metadata(meta_path)
    assert parsed["patient_id"].tolist() == ["P10", "P11"]
    assert parsed["treatment_arm"].tolist() == ["anti_pd1_chemo", "chemo_only"]
    assert parsed["is_primary_chemo_io"].tolist() == [True, False]
    assert parsed["response_label"].tolist() == ["unknown", "non-MPR"]
    assert parsed["compartment"].tolist() == ["t_nk", "myeloid"]

    mtx_path = tmp_path / "GSE243013_counts.mtx.gz"
    dense = np.array([[1, 0, 3, 0], [0, 4, 0, 2], [9, 9, 9, 9], [8, 0, 0, 8], [7, 7, 0, 0]], dtype=np.float32)
    buf = io.BytesIO()
    sp_io.mmwrite(buf, sp.coo_matrix(dense))
    mtx_path.write_bytes(gzip.compress(buf.getvalue()))

    csr = stream_gse243013_transposed_mtx_gz(mtx_path, {0: 0, 1: 1}, n_genes=4)
    assert csr.shape == (2, 4)
    np.testing.assert_allclose(csr.toarray(), dense[[0, 1]])


def test_gse154826_tarball_appledouble_adt_valid_barcodes_and_balanced_baseline(tmp_path: Path):
    tar_path = tmp_path / "GSE154826_amp_batch_ID_6.tar.gz"
    barcodes = ["AAACCCAAGAAACACT-1", "AAACCCACAAGTAGTA-1", "EMPTYDROPLETAAAA-1"]
    features = [
        "ENSG0001\tCD3D\tGene Expression",
        "ENSG0002\tCD3D\tGene Expression",
        "ENSG0003\tLYZ\tGene Expression",
        "ADT_CD4\tCD4-TotalSeq\tAntibody Capture",
        "HTO_1\tHTO_1\tMultiplexing Capture",
    ]
    mat = sp.coo_matrix(np.array([[5, 1, 99], [2, 3, 99], [10, 0, 99], [50, 60, 1], [80, 90, 1]], dtype=np.float32))
    bc_b, ft_b, mx_b = _make_10x_mtx_bytes(barcodes, features, mat)
    with tarfile.open(tar_path, "w:gz") as tf:
        for ad in ("batch6/._barcodes.tsv.gz", "batch6/._features.tsv.gz", "batch6/._matrix.mtx.gz"):
            _add_tar_bytes(tf, ad, b"\x00\x05\x16\x07junk")
        for nm, pl in (("batch6/barcodes.tsv.gz", bc_b), ("batch6/features.tsv.gz", ft_b), ("batch6/matrix.mtx.gz", mx_b)):
            _add_tar_bytes(tf, nm, pl)

    bcs, genes, csr = load_gse154826_10x_batch(tar_path, valid_barcodes={"AAACCCAAGAAACACT-1", "AAACCCACAAGTAGTA-1"})
    assert bcs == ["AAACCCAAGAAACACT-1", "AAACCCACAAGTAGTA-1"] and genes == ["CD3D", "LYZ"]
    np.testing.assert_allclose(csr.toarray(), [[7.0, 10.0], [4.0, 0.0]])

    # Patient 706 (100 pseudobulks) vs patient 377 (1 pseudobulk) must stay 50/50 balanced
    pb_706 = np.repeat(normalize_cellgemma_log1p(np.array([1000.0, 1.0], dtype=np.float32)).reshape(1, -1), 100, axis=0)
    pb_377 = normalize_cellgemma_log1p(np.array([1.0, 1000.0], dtype=np.float32)).reshape(1, -1)
    lin = np.expm1(build_patient_balanced_baseline({"706": pb_706, "377": pb_377}).astype(np.float64))
    assert abs(float(lin.sum()) - TIER3_TARGET_SUM) < 1e-2 and abs(float(lin[0] - lin[1])) < 1e-3


def test_live_geo_schemas_gse243013_and_gse154826_prefixed_tar(tmp_path: Path):
    """Cover exact live GEO column headers: GSE243013 sampleID/cellID/anti-PD1_therapy and GSE154826 cluster_ID->cluster + prefixed tar."""
    meta_live = tmp_path / "GSE243013_live_schema.csv.gz"
    pd.DataFrame([
        {"sampleID": "P100", "cellID": "P100-AAAC-1", "cancer_type": "LUSC", "major_cell_type": "T/NK cell", "anti-PD1_therapy": "Tislelizumab", "chemotherapy": "Carboplatin + Abraxane", "targeted_therapy": "No", "pathological_response": "pCR"},
        {"sampleID": "P101", "cellID": "P101-AAAG-1", "cancer_type": "LUSC", "major_cell_type": "B cell", "anti-PD1_therapy": "Camrelizumab", "chemotherapy": "Cisplatin + Paclitaxel", "targeted_therapy": "No", "pathological_response": "unknowm"},
        {"sampleID": "P102", "cellID": "P102-AAAT-1", "cancer_type": "LUSC", "major_cell_type": "Myeloid cell", "anti-PD1_therapy": "No", "chemotherapy": "Carboplatin + Abraxane", "targeted_therapy": "No", "pathological_response": "MPR"},
        {"sampleID": "P103", "cellID": "P103-AACC-1", "cancer_type": "LUSC", "major_cell_type": "T/NK cell", "anti-PD1_therapy": "Nivolumab/Placebo", "chemotherapy": "Carboplatin + Abraxane", "targeted_therapy": "No", "pathological_response": "pCR"},
        {"sampleID": "P104", "cellID": "P104-AACG-1", "cancer_type": "LUSC", "major_cell_type": "T/NK cell", "anti-PD1_therapy": "Tislelizumab(C2)", "chemotherapy": "Carboplatin + Abraxane", "targeted_therapy": "Endostar(C1)", "pathological_response": "non-MPR"},
        {"sampleID": "P105", "cellID": "P105-AACT-1", "cancer_type": "LUSC", "major_cell_type": "T/NK cell", "anti-PD1_therapy": "Camrelizumab", "chemotherapy": "No", "targeted_therapy": "Apatinib", "pathological_response": "MPR"},
        {"sampleID": "P106", "cellID": "P106-AAGG-1", "cancer_type": "LUAD", "major_cell_type": "T/NK cell", "anti-PD1_therapy": "Pembrolizumab", "chemotherapy": "Carboplatin + Abraxane", "targeted_therapy": "No", "pathological_response": "pCR"},
    ]).to_csv(meta_live, index=False, compression="gzip")

    parsed = parse_gse243013_metadata(meta_live)
    assert parsed["patient_id"].tolist() == ["P100", "P101", "P102"]
    assert parsed["barcode"].tolist() == ["P100-AAAC-1", "P101-AAAG-1", "P102-AAAT-1"]
    assert parsed["compartment"].tolist() == ["t_nk", "b_plasma", "myeloid"]
    assert parsed["treatment_arm"].tolist() == ["anti_pd1_chemo", "anti_pd1_chemo", "chemo_only"]
    assert parsed["is_primary_chemo_io"].tolist() == [True, True, False]
    assert parsed["response_label"].tolist() == ["pCR", "unknown", "MPR"]

    # Missing-column error must report available_columns for self-diagnosis
    bad_meta = tmp_path / "bad_meta.csv"
    pd.DataFrame([{"foo": 1, "cancer_type": "LUSC", "major_cell_type": "T/NK cell"}]).to_csv(bad_meta, index=False)
    with pytest.raises(ValueError, match="available_columns=.*foo"):
        parse_gse243013_metadata(bad_meta)

    # GSE154826 live GitHub schema: cell_metadata (cell_ID, sample_ID, cluster_ID) + annots_list (cluster, lineage)
    cm_path = tmp_path / "cell_metadata.csv"
    ann_path = tmp_path / "annots_list.csv"
    pd.DataFrame([
        {"cell_ID": "315_AAACCTGAGAAACCAT-1", "sample_ID": "315", "cluster_ID": "1"},
        {"cell_ID": "315_AAACCTGAGAAACCGC-1", "sample_ID": "315", "cluster_ID": "2"},
        {"cell_ID": "315_AAACCTGAGAAACCTA-1", "sample_ID": "315", "cluster_ID": "3"},
        {"cell_ID": "315_AAACCTGAGAAACGAG-1", "sample_ID": "315", "cluster_ID": "4"},
        {"cell_ID": "315_AAACCTGAGAAACGCC-1", "sample_ID": "315", "cluster_ID": "5"},
        {"cell_ID": "999_AAACCTGAGAAACTGT-1", "sample_ID": "999", "cluster_ID": "1"},  # non-LUSC sample
    ]).to_csv(cm_path, index=False)
    pd.DataFrame([
        {"cluster": 1, "lineage": "T", "sub_lineage": "T_GZMK"},
        {"cluster": 2, "lineage": "B&plasma", "sub_lineage": "B_naive"},
        {"cluster": 3, "lineage": "pDC", "sub_lineage": "pDC"},
        {"cluster": 4, "lineage": "mast", "sub_lineage": "mast"},
        {"cluster": 5, "lineage": "epi_endo_fibro_doublet", "sub_lineage": ""},
    ]).to_csv(ann_path, index=False)

    batches = get_gse154826_batches("balanced")
    ann_map = _parse_gse154826_annotations(cm_path, ann_path, batches)
    assert ann_map["6"] == {
        "AAACCTGAGAAACCAT": "t_nk",
        "AAACCTGAGAAACCGC": "b_plasma",
        "AAACCTGAGAAACCTA": "myeloid",
    }

    # Prefixed plain-text tar members matching real GSE154826_amp_batch_ID_6.tar.gz layout
    pref_tar = tmp_path / "GSE154826_amp_batch_ID_6_prefixed.tar.gz"
    bcs_plain = "\n".join(["AAACCTGAGAAACCAT-1", "AAACCTGAGAAACCGC-1", "AAACCTGAGAAACCTA-1", "EMPTYDROPLETAAAA-1"]) + "\n"
    fts_plain = "\n".join(["ENSG1\tCD3D\tGene Expression", "ENSG2\tLYZ\tGene Expression", "ADT1\tCD4\tCustom"]) + "\n"
    mtx_buf = io.BytesIO()
    sp_io.mmwrite(mtx_buf, sp.coo_matrix(np.array([[10, 0, 1, 99], [0, 5, 8, 99], [50, 50, 50, 50]], dtype=np.float32)))
    with tarfile.open(pref_tar, "w:gz") as tf:
        _add_tar_bytes(tf, "6_patient_377-tumor_377_barcodes.tsv", bcs_plain.encode("ascii"))
        _add_tar_bytes(tf, "6_patient_377-tumor_377_features.tsv", fts_plain.encode("ascii"))
        _add_tar_bytes(tf, "6_patient_377-tumor_377_matrix.mtx", mtx_buf.getvalue())

    kept_bcs, kept_genes, csr = load_gse154826_10x_batch(pref_tar, valid_barcodes=set(ann_map["6"]))
    assert kept_bcs == ["AAACCTGAGAAACCAT-1", "AAACCTGAGAAACCGC-1", "AAACCTGAGAAACCTA-1"]
    assert kept_genes == ["CD3D", "LYZ"]
    np.testing.assert_allclose(csr.toarray(), [[10.0, 0.0], [0.0, 5.0], [1.0, 8.0]])


# --- 4. GSE176021 traps ---


def test_gse176021_tar_safety_double_gzip_dedup_and_leakage_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tar_path = tmp_path / "GSM_TEST.tar.gz"
    barcodes = ["AAACCCAAGAAACACT-1", "AAACCCACAAGTAGTA-1", "AAACCCACAGTCAGCC-1", "AAACCCACATAGACTC-1"]
    features = ["ENSG1\tCD3D\tGene Expression", "ENSG2\tCD3D\tGene Expression", "ENSG3\tNKG7\tGene Expression"]
    mat = sp.coo_matrix(np.array([[10, 12, 8, 9], [4, 3, 2, 1], [20, 25, 18, 22]], dtype=np.float32))
    bc_b, ft_b, mx_b = _make_10x_mtx_bytes(barcodes, features, mat)

    with tarfile.open(tar_path, "w:gz") as tf:
        _add_tar_bytes(tf, "sample/._matrix.mtx.gz", b"\x00\x05\x16\x07appledouble")
        _add_tar_bytes(tf, "__MACOSX/sample/features.tsv.gz", b"junk")
        _add_tar_bytes(tf, "sample/hidden_appledouble.bin", b"\x00\x05\x16\x07payload")
        _add_tar_bytes(tf, "../escaped.txt", b"traversal")
        _add_tar_bytes(tf, "/abs_escaped.txt", b"absolute")
        for nm, pl in (("sample/barcodes.tsv.gz", bc_b), ("sample/features.tsv.gz", ft_b), ("sample/matrix.mtx.gz", mx_b)):
            _add_tar_bytes(tf, nm, pl)

    extracted = extract_tar_skipping_appledouble(tar_path, tmp_path / "out_extract")
    assert sorted(p.name for p in extracted) == ["barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"]
    assert not (tmp_path / "escaped.txt").exists()

    bcs, genes, csr = load_gse176021_sample_matrix(tar_path)
    assert len(bcs) == 4 and genes == ["CD3D", "NKG7"]
    np.testing.assert_allclose(csr[:, 0].toarray().ravel(), [14.0, 15.0, 10.0, 10.0])

    # Iterative double-gzip unwrapping in _load_rds_matrix
    captured: dict[str, bytes] = {}
    fake_rdata = types.ModuleType("rdata")
    fake_rdata.parser = types.SimpleNamespace(parse_data=lambda b: captured.setdefault("raw", b))  # type: ignore[attr-defined]
    fake_rdata.conversion = types.SimpleNamespace(  # type: ignore[attr-defined]
        convert=lambda _: pd.DataFrame({"C1": [3.0, 2.0, 5.0]}, index=["CD3D", "CD3D", "NKG7"])
    )
    monkeypatch.setitem(sys.modules, "rdata", fake_rdata)

    rds_path = tmp_path / "double_wrapped.rds.gz"
    rds_path.write_bytes(gzip.compress(gzip.compress(b"PLAIN_RDS_BYTES")))
    r_cells, r_genes, r_csr = load_gse176021_sample_matrix(rds_path)
    assert captured["raw"] == b"PLAIN_RDS_BYTES" and r_cells == ["C1"] and r_genes == ["CD3D", "NKG7"]
    np.testing.assert_allclose(r_csr.toarray(), [[5.0, 5.0]])

    # Cohort loader strict compartment="t_nk" and is_leakage_control=True
    g17_dir = tmp_path / "raw_g17" / "GSE176021"
    g17_dir.mkdir(parents=True)
    for fname in ("GSM_N.tar.gz", "GSM_T.tar.gz"):
        (g17_dir / fname).write_bytes(tar_path.read_bytes())
    monkeypatch.setattr(t3_hu, "GSE176021_LUSC_PATIENTS", ("MD01-005",))
    monkeypatch.setattr(t3_hu, "GSE176021_LUSC_GSMS", (
        {"gsm": "GSM_N", "patient_id": "MD01-005", "source": "adjacent normal lung", "response_status": "MPR", "filename": "GSM_N.tar.gz", "direct_ftp_url": "https://example.invalid/n"},
        {"gsm": "GSM_T", "patient_id": "MD01-005", "source": "tumor", "response_status": "MPR", "filename": "GSM_T.tar.gz", "direct_ftp_url": "https://example.invalid/t"},
    ))
    bundle = load_gse176021_cohort(tmp_path / "raw_g17", cells_per_pseudobulk=2, max_pseudobulks_per_group=2, download=False)
    assert len(bundle.records) == 1
    rec = bundle.records[0]
    assert rec.compartment == "t_nk" and rec.is_leakage_control is True and rec.is_primary_chemo_io is False
    assert abs(float(np.expm1(bundle.control_expr[0].astype(np.float64)).sum()) - TIER3_TARGET_SUM) < 1e-2


# --- 5. Prompts, Multi-Decoder Eval, T-Cell Delta_leak, & run_phase_eval parity ---


def test_tier3_prompts_all_cohorts_chemo_only_turn_tokens_and_jsonl_roundtrip(tmp_path: Path):
    genes = ["CD3D", "NKG7", "LYZ", "KRT5"]
    expr = np.tile(normalize_cellgemma_log1p(np.array([40.0, 30.0, 20.0, 10.0], dtype=np.float32)), (4, 1))
    rows = [
        {"contrast_id": "GSE207422_P03_t_nk", "cohort_id": "GSE207422", "patient_id": "P03", "compartment": "t_nk", "contrast_type": "pre_vs_post", "treatment_arm": "anti_pd1_chemo", "response_label": "MPR"},
        {"contrast_id": "GSE243013_P10_t_nk", "cohort_id": "GSE243013_vs_GSE154826", "patient_id": "P10", "compartment": "t_nk", "contrast_type": "cross_cohort", "treatment_arm": "anti_pd1_chemo", "response_label": "pCR"},
        {"contrast_id": "GSE243013_P11_myeloid", "cohort_id": "GSE243013_vs_GSE154826", "patient_id": "P11", "compartment": "myeloid", "contrast_type": "cross_cohort", "treatment_arm": "chemo_only", "response_label": "non-MPR"},
        {"contrast_id": "GSE176021_MD01_t_nk", "cohort_id": "GSE176021", "patient_id": "MD01-005", "compartment": "t_nk", "contrast_type": "anti_pd1_t_cell", "treatment_arm": "Nivolumab", "response_label": "MPR"},
    ]
    prompts = build_tier3_prompt_records(rows, expr, genes, n_samples_per_contrast=2, top_k_genes=4)
    assert len(prompts) == 8 and [p.prompt_id for p in prompts[:2]] == ["GSE207422_P03_t_nk__s0", "GSE207422_P03_t_nk__s1"]
    for p in prompts:
        assert p.prompt_text.startswith("<bos><|turn>user\n") and p.prompt_text.endswith("<turn|>\n<|turn>model\n") and p.prompt_text.count("<bos>") == 1

    by_cid = {p.contrast_id: p for p in prompts}
    assert "chemotherapy alone" in by_cid["GSE243013_P11_myeloid"].prompt_text.lower() and by_cid["GSE243013_P11_myeloid"].is_primary_chemo_io is False
    assert "NSCLC_GSE176021_aPD1" in by_cid["GSE176021_MD01_t_nk"].prompt_text and by_cid["GSE176021_MD01_t_nk"].is_leakage_control is True

    jsonl_path = save_tier3_prompts_jsonl(prompts, tmp_path / "tier3_prompts.jsonl")
    reloaded = load_tier3_prompts_jsonl(jsonl_path)
    assert [r.prompt_id for r in reloaded] == [r.prompt_id for r in prompts] and reloaded[-1].prompt_text == prompts[-1].prompt_text


def test_load_optional_lusc_bulk_decoder_absent_and_present(tmp_path: Path):
    assert load_optional_lusc_bulk_decoder(None) is None
    assert load_optional_lusc_bulk_decoder(tmp_path / "does_not_exist") is None

    torch.manual_seed(0)
    dec = ExpressionDecoder(input_dim=12, hidden_dims=[16, 16])
    ckpt_dir = save_decoder(dec, tmp_path / "lusc_bulk", mean_delta_global={"CD3D": 0.1})
    loaded = load_optional_lusc_bulk_decoder(ckpt_dir, device="cpu")
    assert loaded is not None and not loaded.training
    for k, v in dec.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], v)


def test_t_cell_delta_leak_strict_compartment_stratification():
    def _mk(cid: str, cohort: str, comp: str, r: float, dir50: float, leak: bool) -> Tier3ContrastMetrics:
        return Tier3ContrastMetrics(
            cid, cohort, cid, comp, "nivolumab" if leak else "anti_pd1_chemo", "MPR",
            leak, not leak, "tisch", r, r, dir50, 0.1, 5, 0.0,
        )

    metrics = [
        _mk("L1", "GSE176021", "t_nk", 0.78, 0.80, True),
        _mk("L2", "GSE176021", "t_nk", 0.82, 0.84, True),
        _mk("U_T1", "GSE243013_vs_GSE154826", "t_nk", 0.48, 0.60, False),
        _mk("U_T2", "GSE243013_vs_GSE154826", "t_nk", 0.52, 0.64, False),
        # Non-T-cell unseen contrasts must NEVER enter delta_leak_pearson
        _mk("U_MY", "GSE243013_vs_GSE154826", "myeloid", -0.95, 0.10, False),
        _mk("U_BP", "GSE243013_vs_GSE154826", "b_plasma", 0.99, 0.99, False),
    ]
    summary = compute_t_cell_delta_leak(metrics, decoder_name="tisch", n_bootstrap=200, seed=42)
    assert summary.compartment == "t_nk" and summary.n_leakage_contrasts == 2 and summary.n_unseen_t_cell_contrasts == 2
    assert summary.leakage_mean_pearson == pytest.approx(0.80, abs=1e-6)
    assert summary.unseen_mean_pearson == pytest.approx(0.50, abs=1e-6)
    assert summary.delta_leak_pearson == pytest.approx(0.30, abs=1e-6)
    assert summary.delta_leak_dir50 == pytest.approx(0.20, abs=1e-6)
    assert summary.delta_leak_ci_low <= summary.delta_leak_pearson <= summary.delta_leak_ci_high
    assert set(summary.non_t_cell_unseen_summary.keys()) == {"myeloid", "b_plasma"}
    assert summary.non_t_cell_unseen_summary["myeloid"]["mean_pearson_delta"] == pytest.approx(-0.95, abs=1e-6)
    assert summary.non_t_cell_unseen_summary["b_plasma"]["mean_pearson_delta"] == pytest.approx(0.99, abs=1e-6)


def test_responder_separation_multi_decoder_and_run_phase_eval_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    genes = [f"G{i}" for i in range(12)]
    sig = np.array([1, 1, 1, 1, 0.5, 0.5, -0.5, -0.5, -1, -1, -1, -1], dtype=np.float32)
    rng = np.random.default_rng(123)
    specs = [
        ("C_R1", "GSE243013_vs_GSE154826", "P1", "t_nk", "anti_pd1_chemo", "pCR", False, True, +1.0),
        ("C_R2", "GSE243013_vs_GSE154826", "P2", "t_nk", "anti_pd1_chemo", "MPR", False, True, +0.9),
        ("C_NR1", "GSE243013_vs_GSE154826", "P3", "t_nk", "anti_pd1_chemo", "NMPR", False, True, -1.0),
        ("C_NR2", "GSE243013_vs_GSE154826", "P4", "t_nk", "anti_pd1_chemo", "non-MPR", False, True, -0.9),
        ("C_CH1", "GSE243013_vs_GSE154826", "P5", "t_nk", "chemo_only", "MPR", False, False, +0.4),
        ("C_CH2", "GSE243013_vs_GSE154826", "P6", "t_nk", "chemo_only", "non-MPR", False, False, -0.4),
        ("C_LK1", "GSE176021", "MD01-005", "t_nk", "nivolumab", "MPR", True, False, +1.2),
        ("C_LK2", "GSE176021", "NY016-007", "t_nk", "nivolumab", "non-MPR", True, False, -1.2),
    ]
    manifest = [
        {"contrast_id": s[0], "cohort_id": s[1], "patient_id": s[2], "compartment": s[3], "treatment_arm": s[4], "response_label": s[5], "is_leakage_control": s[6], "is_primary_chemo_io": s[7]}
        for s in specs
    ]
    obs = np.stack([s[8] * sig + rng.normal(0, 0.05, size=len(genes)).astype(np.float32) for s in specs])
    pred = obs * 0.9 + rng.normal(0, 0.03, size=obs.shape).astype(np.float32)

    out_eval = tmp_path / "direct_eval"
    rep = evaluate_tier3_multi_decoder({"tisch": pred}, obs, manifest, out_dir=out_eval, n_bootstrap=100, seed=42)
    assert rep["gate5_summary"]["passed"] is True
    for fname in ("tier3_contrast_metrics.csv", "tier3_patient_summary.csv", "tier3_t_cell_delta_leak.csv", "tier3_responder_separation.csv", "tier3_multi_decoder_summary.json"):
        assert (out_eval / fname).is_file()

    resp_rows = {r["cohort_id"]: r for r in rep["responder_separation_by_decoder"]["tisch"]}
    assert resp_rows["GSE243013_vs_GSE154826"]["auroc_pred_vs_obs"] >= 0.99
    assert resp_rows["GSE243013_vs_GSE154826"]["cohens_d_response_signature"] > 1.0
    assert resp_rows["GSE243013_vs_GSE154826"]["chemo_only_mean_pearson"] is not None
    assert "GSE243013_vs_GSE154826__chemo_only" in resp_rows
    direct_resp = compute_responder_separation([Tier3ContrastMetrics(**m) for m in rep["per_contrast_metrics"]], pred, obs, manifest, decoder_name="tisch")
    assert any(r.cohort_id == "GSE243013_vs_GSE154826__chemo_only" for r in direct_resp)

    # End-to-end scripts/run_tier3_clinical.py run_phase_eval parity (100% offline)
    run_mod = _load_script("run_tier3_clinical.py")
    tier3_dir, cli_out = tmp_path / "tier3_proc", tmp_path / "cli_out"
    ctrl = np.repeat(normalize_cellgemma_log1p(np.linspace(1.0, 12.0, len(genes), dtype=np.float32)).reshape(1, -1), 4, axis=0)
    g24_recs = [Tier3ContrastRecord(s[0], s[1], s[2], s[3], "cross_cohort", s[4], s[5], "10x", 20, 20, 1, 1, s[6], s[7]) for s in specs[:4]]
    g17_recs = [Tier3ContrastRecord(s[0], s[1], s[2], s[3], "normal_lung_to_tumor_pd1", s[4], s[5], "10x", 20, 20, 1, 1, s[6], s[7]) for s in specs[6:]]
    save_tier3_bundle(Tier3CohortBundle("GSE243013_vs_GSE154826", genes, ctrl, ctrl + obs[:4], obs[:4], g24_recs), tier3_dir)
    save_tier3_bundle(Tier3CohortBundle("GSE176021", genes, ctrl[:2], ctrl[:2] + obs[6:], obs[6:], g17_recs), tier3_dir)

    store = JsonlCheckpointStore(cli_out / "tier3_generations.jsonl")
    for s in (*specs[:4], *specs[6:]):
        gen_txt = "+G0 +G1 +G2 -G9 -G10 -G11" if s[8] > 0 else "+G9 +G10 +G11 -G0 -G1 -G2"
        store.append({"prompt_id": s[0], "contrast_id": s[0], "generations": [gen_txt, gen_txt], "is_truncated": [False, False]})

    torch.manual_seed(1)
    lusc_dir = save_decoder(ExpressionDecoder(), tmp_path / "lusc_ckpt", mean_delta_global={g: 0.02 for g in genes})
    monkeypatch.setattr(run_mod, "load_pretrained_decoder", lambda name, **kw: (ExpressionDecoder().eval(), {g: 0.01 for g in genes}))

    args = run_mod.build_arg_parser().parse_args([
        "--phase", "eval", "--tier3-dir", str(tier3_dir), "--out-dir", str(cli_out),
        "--decoders", "tisch", "mean_global", "lusc_bulk", "--lusc-bulk-decoder-dir", str(lusc_dir), "--seed", "42",
    ])
    cli_rep = run_mod.run_phase_eval(args)
    assert cli_rep["decoders"] == ["tisch", "mean_global", "lusc_bulk"]
    assert (cli_out / "tier3_eval_summary.json").is_file() and (cli_out / "tier3_tcell_delta_leak.json").is_file() and (cli_out / "tier3_responder_separation.csv").is_file()
    assert cli_rep["delta_leak_by_decoder"]["tisch"]["compartment"] == "t_nk"
    assert cli_rep["delta_leak_by_decoder"]["tisch"]["n_leakage_contrasts"] == 2
    assert cli_rep["delta_leak_by_decoder"]["tisch"]["n_unseen_t_cell_contrasts"] == 4


def test_tier3_prompts_outcome_blind_default_and_opt_in_ablation():
    genes = ["CD3D", "NKG7", "LYZ", "KRT5"]
    shared_ctrl = normalize_cellgemma_log1p(np.array([40.0, 30.0, 20.0, 10.0], dtype=np.float32))
    expr = np.stack([shared_ctrl, shared_ctrl], axis=0)
    rows = [
        {"contrast_id": "G24_P1_t_nk", "cohort_id": "GSE243013_vs_GSE154826", "patient_id": "P1", "compartment": "t_nk", "contrast_type": "cross_cohort", "treatment_arm": "anti_pd1_chemo", "response_label": "pCR"},
        {"contrast_id": "G24_P2_t_nk", "cohort_id": "GSE243013_vs_GSE154826", "patient_id": "P2", "compartment": "t_nk", "contrast_type": "cross_cohort", "treatment_arm": "anti_pd1_chemo", "response_label": "non-MPR"},
    ]

    blind = build_tier3_prompt_records(rows, expr, genes, n_samples_per_contrast=2, top_k_genes=4)
    by_cid = {r.contrast_id: r for r in blind}
    assert by_cid["G24_P1_t_nk"].prompt_text == by_cid["G24_P2_t_nk"].prompt_text
    assert by_cid["G24_P1_t_nk"].metadata["prompt_sha256"] == by_cid["G24_P2_t_nk"].metadata["prompt_sha256"]
    assert by_cid["G24_P1_t_nk"].response_label == "pCR"
    assert by_cid["G24_P2_t_nk"].response_label == "non-MPR"
    for r in blind:
        assert r.metadata["outcome_blind"] is True
        assert is_prompt_record_outcome_blind(r) is True
        low = r.prompt_text.lower()
        for forbidden in ("pcr", "mpr", "nmpr", "non-mpr", "in patients with", "responder"):
            assert forbidden not in low

    # Opt-in ablation embeds response_label and marks outcome_blind=False
    cond = build_tier3_prompt_records(
        rows, expr, genes, n_samples_per_contrast=1, top_k_genes=4, include_response_in_prompt=True
    )
    assert cond[0].prompt_text != cond[1].prompt_text
    assert "pCR" in cond[0].prompt_text and "non-MPR" in cond[1].prompt_text
    assert all(r.metadata["outcome_blind"] is False and not is_prompt_record_outcome_blind(r) for r in cond)


def test_responder_separation_zero_variance_guard_vs_varying_preds():
    rng = np.random.default_rng(7)
    sig = np.array([1, 1, 1, 0.5, 0.5, -0.5, -0.5, -1, -1, -1], dtype=np.float32)
    obs = np.stack([1.2 * sig, 0.9 * sig, -1.0 * sig, -0.8 * sig], axis=0)
    manifest = [
        {"contrast_id": "C1", "cohort_id": "GSE243013_vs_GSE154826", "patient_id": "P1", "compartment": "t_nk", "treatment_arm": "anti_pd1_chemo", "response_label": "pCR", "is_leakage_control": False, "is_primary_chemo_io": True},
        {"contrast_id": "C2", "cohort_id": "GSE243013_vs_GSE154826", "patient_id": "P2", "compartment": "t_nk", "treatment_arm": "anti_pd1_chemo", "response_label": "MPR", "is_leakage_control": False, "is_primary_chemo_io": True},
        {"contrast_id": "C3", "cohort_id": "GSE243013_vs_GSE154826", "patient_id": "P3", "compartment": "t_nk", "treatment_arm": "anti_pd1_chemo", "response_label": "non-MPR", "is_leakage_control": False, "is_primary_chemo_io": True},
        {"contrast_id": "C4", "cohort_id": "GSE243013_vs_GSE154826", "patient_id": "P4", "compartment": "t_nk", "treatment_arm": "anti_pd1_chemo", "response_label": "NMPR", "is_leakage_control": False, "is_primary_chemo_io": True},
    ]

    # Identical predicted delta across all 4 patients -> AUROC & Cohen's d MUST be NaN (never spurious!)
    const_pred = np.tile(0.5 * sig, (4, 1))
    ms_const = [
        Tier3ContrastMetrics(m["contrast_id"], m["cohort_id"], m["patient_id"], m["compartment"], m["treatment_arm"], m["response_label"], False, True, "tisch", 0.5 if i < 2 else -0.5, 0.5, 0.8, 0.1, 5, 0.0)
        for i, m in enumerate(manifest)
    ]
    res_const = compute_responder_separation(ms_const, const_pred, obs, manifest, decoder_name="tisch")
    assert len(res_const) == 1
    assert res_const[0].predictions_identical is True
    assert np.isnan(res_const[0].auroc_pred_vs_obs)
    assert np.isnan(res_const[0].cohens_d_response_signature)
    assert res_const[0].mean_pearson_responders == pytest.approx(0.5)
    assert res_const[0].mean_pearson_non_responders == pytest.approx(-0.5)
    assert res_const[0].n_responders == 2 and res_const[0].n_non_responders == 2

    # Varying per-patient predictions -> real finite AUROC & Cohen's d
    var_pred = obs * 0.85 + rng.normal(0.0, 0.08, size=obs.shape).astype(np.float32)
    res_var = compute_responder_separation(ms_const, var_pred, obs, manifest, decoder_name="tisch")
    assert res_var[0].predictions_identical is False
    assert res_var[0].auroc_pred_vs_obs == pytest.approx(1.0)
    assert np.isfinite(res_var[0].cohens_d_response_signature) and res_var[0].cohens_d_response_signature > 1.0


def test_prepare_tier3_rebuild_prompts_only_and_phase_b_sha256_dedup_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prep_mod = _load_script("prepare_tier3_clinical.py")
    run_mod = _load_script("run_tier3_clinical.py")

    tier3_dir = tmp_path / "processed"
    out_dir = tmp_path / "results"
    genes = ["CD3D", "NKG7", "LYZ", "KRT5", "MS4A1", "TP53"]
    ctrl_shared = normalize_cellgemma_log1p(np.array([50, 30, 10, 5, 4, 1], dtype=np.float32))
    ctrl_leak = normalize_cellgemma_log1p(np.array([10, 40, 20, 15, 10, 5], dtype=np.float32))
    ctrl_bulk = normalize_cellgemma_log1p(np.array([5, 5, 10, 60, 10, 10], dtype=np.float32))

    # Save 3 bundles: GSE243013_vs_GSE154826 (3 pts sharing identical baseline), GSE207422 (1 scRNA + 1 bulk_lusc ref-only), GSE176021 (1 pt)
    g24_recs = [
        Tier3ContrastRecord("G24_P1_t_nk", "GSE243013_vs_GSE154826", "P1", "t_nk", "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "pCR", "10x", 100, 100, 5, 5, False, True),
        Tier3ContrastRecord("G24_P2_t_nk", "GSE243013_vs_GSE154826", "P2", "t_nk", "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "non-MPR", "10x", 100, 100, 5, 5, False, True),
        Tier3ContrastRecord("G24_P3_t_nk", "GSE243013_vs_GSE154826", "P3", "t_nk", "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "MPR", "10x", 100, 100, 5, 5, False, True),
    ]
    g24_ctrl = np.tile(ctrl_shared, (3, 1))
    save_tier3_bundle(Tier3CohortBundle("GSE243013_vs_GSE154826", genes, g24_ctrl, g24_ctrl, np.zeros_like(g24_ctrl), g24_recs), tier3_dir)

    g20_recs = [
        Tier3ContrastRecord("GSE207422_P03_t_nk_pre_vs_post", "GSE207422", "P03", "t_nk", "unpaired_pre_vs_post_chemo_io", "Toripalimab+Carboplatin+Gemcitabine", "MPR", "BD_Rhapsody", 40, 50, 2, 2, False, True),
        Tier3ContrastRecord("GSE207422_P07_bulk_lusc_pre_tx_ref", "GSE207422", "P07", "bulk_lusc", "pre_tx_bulk_reference", "Toripalimab+Carboplatin+Gemcitabine", "NMPR", "bulk_RNAseq", 1, 0, 1, 0, False, False, qc_flags=["pre_tx_bulk_reference_only"]),
    ]
    g20_ctrl = np.stack([ctrl_shared, ctrl_bulk], axis=0)
    save_tier3_bundle(Tier3CohortBundle("GSE207422", genes, g20_ctrl, g20_ctrl, np.zeros_like(g20_ctrl), g20_recs), tier3_dir)

    g17_recs = [
        Tier3ContrastRecord("GSE176021_MD01_t_nk", "GSE176021", "MD01-005", "t_nk", "normal_lung_to_tumor_pd1", "Nivolumab", "MPR", "10x", 40, 40, 2, 2, True, False),
    ]
    g17_ctrl = ctrl_leak.reshape(1, -1)
    save_tier3_bundle(Tier3CohortBundle("GSE176021", genes, g17_ctrl, g17_ctrl, np.zeros_like(g17_ctrl), g17_recs), tier3_dir)

    # 1. Seed a stale NON-outcome-blind tier3_prompts.jsonl -> Phase B must refuse loudly!
    stale_prompts = build_tier3_prompt_records(
        g24_recs, g24_ctrl, genes, n_samples_per_contrast=2, include_response_in_prompt=True
    )
    save_tier3_prompts_jsonl(stale_prompts, tier3_dir / "tier3_prompts.jsonl")
    with pytest.raises(ValueError, match="rebuild-prompts-only"):
        run_mod.run_phase_inference(
            run_mod.build_arg_parser().parse_args([
                "--phase", "inference", "--tier3-dir", str(tier3_dir), "--out-dir", str(out_dir),
            ])
        )

    # 2. Run --rebuild-prompts-only -> regenerates outcome-blind prompts in seconds with exact dedup counts
    rebuild_args = prep_mod.build_arg_parser().parse_args([
        "--out-dir", str(tier3_dir), "--n-samples-per-contrast", "2", "--rebuild-prompts-only",
    ])
    rebuild_summary = prep_mod.run_prepare_tier3(rebuild_args)
    assert rebuild_summary["outcome_blind"] is True
    assert rebuild_summary["n_contrasts"] == 6
    assert rebuild_summary["n_contrasts_scored"] == 5
    assert rebuild_summary["n_reference_only"] == 1
    assert rebuild_summary["n_unique_prompts_scored"] == 3  # 1 (G24x3) + 1 (G20 scRNA) + 1 (G17)
    rebuilt_prompts = load_tier3_prompts_jsonl(tier3_dir / "tier3_prompts.jsonl")
    assert all(is_prompt_record_outcome_blind(r) for r in rebuilt_prompts)

    # 3. Mock vLLM runner & snapshot_download -> verify exact SHA-256 dedup, ref-only skip, fan-out & resume
    runner_calls: list[list[dict]] = []

    class _FakeRunner:
        def __init__(self, cfg):
            self.cfg = cfg

        def run(self, items, checkpoint_path):
            runner_calls.append(list(items))
            store = JsonlCheckpointStore(checkpoint_path)
            for it in items:
                meta = {k: v for k, v in it.items() if k not in ("prompt_id", "prompt")}
                store.append({
                    "prompt_id": it["prompt_id"],
                    "generations": [f"+CD3D -KRT5 #{it['prompt_sha256'][:6]}", f"+NKG7 -LYZ #{it['prompt_sha256'][:6]}"],
                    "generated_tokens": [4, 4],
                    "is_truncated": [False, False],
                    "metadata": meta,
                })
            return store.load_by_prompt_id()

        def close(self):
            pass

    monkeypatch.setattr(run_mod, "VLLMCellGemmaRunner", _FakeRunner)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(tmp_path / "fake_model"))

    # Seed a stale generation with wrong SHA-256 to prove leakage-safe resume rejects it
    JsonlCheckpointStore(out_dir / "tier3_generations.jsonl").append({
        "prompt_id": "G24_P1_t_nk", "contrast_id": "G24_P1_t_nk", "prompt_sha256": "deadbeef",
        "generations": ["STALE_LEAK", "STALE_LEAK"], "is_truncated": [False, False],
    })

    infer_args = run_mod.build_arg_parser().parse_args([
        "--phase", "inference", "--tier3-dir", str(tier3_dir), "--out-dir", str(out_dir), "--resume",
    ])
    inf_summary = run_mod.run_phase_inference(infer_args)
    assert len(runner_calls) == 1
    assert len(runner_calls[0]) == 3  # ONLY 3 unique prompts (not 5 scored or 6 total!)
    assert inf_summary["n_reference_only_skipped"] == 1
    assert inf_summary["n_unique_prompts"] == 3
    assert inf_summary["n_completed"] == 5

    # Verify fan-out wrote all 5 scored contrasts with matching SHA-256 and identical generations for P1/P2/P3
    gen_recs = {r["contrast_id"]: r for r in JsonlCheckpointStore(out_dir / "tier3_generations.jsonl").iter_records()}
    assert set(gen_recs.keys()) == {"G24_P1_t_nk", "G24_P2_t_nk", "G24_P3_t_nk", "GSE207422_P03_t_nk_pre_vs_post", "GSE176021_MD01_t_nk"}
    assert "GSE207422_P07_bulk_lusc_pre_tx_ref" not in gen_recs
    assert gen_recs["G24_P1_t_nk"]["generations"] == gen_recs["G24_P2_t_nk"]["generations"] == gen_recs["G24_P3_t_nk"]["generations"]
    assert gen_recs["G24_P1_t_nk"]["generations"][0] != "STALE_LEAK"
    assert gen_recs["G24_P1_t_nk"]["prompt_sha256"] == compute_prompt_sha256(
        next(r.prompt_text for r in rebuilt_prompts if r.contrast_id == "G24_P1_t_nk")
    )

    # 4. Re-running with --resume when all SHA-256 match executes ZERO new vLLM calls
    inf_summary2 = run_mod.run_phase_inference(infer_args)
    assert len(runner_calls) == 1  # unchanged!
    assert inf_summary2["n_unique_pending_run"] == 0
    assert inf_summary2["n_completed"] == 5


def test_tier3_cold_start_subprocess_imports_no_circular_import():
    """Verify fresh Python processes can import Tier 3 modules and CLI scripts in any order."""
    import_checks = [
        "from cellgemma_lusc.prompts.tier3_prompts import is_prompt_record_outcome_blind, load_tier3_prompts_jsonl",
        "import cellgemma_lusc.prompts.tier2_prompts",
        "import cellgemma_lusc.prompts",
        "import cellgemma_lusc.data.tier3_clinical",
        "import cellgemma_lusc.evaluation.tier3_clinical_eval",
    ]
    for stmt in import_checks:
        res = subprocess.run(
            [sys.executable, "-c", stmt],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Cold-start import failed for {stmt!r}:\n{res.stderr}"

    for script_rel in ("scripts/prepare_tier3_clinical.py", "scripts/run_tier3_clinical.py"):
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / script_rel), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"CLI --help failed for {script_rel}:\n{res.stderr}"


def test_tier3_phase_b_real_vllm_runner_encode_no_double_bos_to_phase_c_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Exercise REAL VLLMCellGemmaRunner._encode_no_double_bos + run() -> Phase C run_phase_eval()."""
    prep_mod = _load_script("prepare_tier3_clinical.py")
    run_mod = _load_script("run_tier3_clinical.py")

    tier3_dir, out_dir = tmp_path / "processed", tmp_path / "results"
    genes = ["CD3D", "NKG7", "LYZ", "KRT5", "MS4A1", "TP53"]
    ctrl_shared = normalize_cellgemma_log1p(np.array([50, 30, 10, 5, 4, 1], dtype=np.float32))
    ctrl_leak = normalize_cellgemma_log1p(np.array([10, 40, 20, 15, 10, 5], dtype=np.float32))
    obs_sig = np.array([0.8, 0.5, -0.2, -0.7, 0.1, -0.1], dtype=np.float32)

    g24_recs = [
        Tier3ContrastRecord("G24_P1_t_nk", "GSE243013_vs_GSE154826", "P1", "t_nk", "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "pCR", "10x", 100, 100, 5, 5, False, True),
        Tier3ContrastRecord("G24_P2_t_nk", "GSE243013_vs_GSE154826", "P2", "t_nk", "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "non-MPR", "10x", 100, 100, 5, 5, False, True),
    ]
    g24_ctrl = np.stack([ctrl_shared, ctrl_shared], axis=0)
    g24_obs = np.stack([obs_sig, -0.5 * obs_sig], axis=0)
    save_tier3_bundle(Tier3CohortBundle("GSE243013_vs_GSE154826", genes, g24_ctrl, g24_ctrl + g24_obs, g24_obs, g24_recs), tier3_dir)

    g17_recs = [
        Tier3ContrastRecord("GSE176021_MD01_t_nk", "GSE176021", "MD01-005", "t_nk", "normal_lung_to_tumor_pd1", "Nivolumab", "MPR", "10x", 40, 40, 2, 2, True, False),
    ]
    g17_ctrl = ctrl_leak.reshape(1, -1)
    g17_obs = obs_sig.reshape(1, -1)
    save_tier3_bundle(Tier3CohortBundle("GSE176021", genes, g17_ctrl, g17_ctrl + g17_obs, g17_obs, g17_recs), tier3_dir)

    # 1. Build real wrapped outcome-blind prompts via --rebuild-prompts-only
    prep_mod.run_prepare_tier3(
        prep_mod.build_arg_parser().parse_args([
            "--out-dir", str(tier3_dir), "--n-samples-per-contrast", "2", "--rebuild-prompts-only",
        ])
    )

    # 2. Install fake vllm backend (REAL VLLMCellGemmaRunner._encode_no_double_bos and run() execute!)
    encoded_texts: list[str] = []
    encoded_token_lists: list[list[int]] = []

    class _StrictTokenizer:
        bos_token_id = 2
        eos_token_id = 1

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 107 if tok == "<turn|>" else -1

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            assert add_special_tokens is False
            assert text.startswith("<bos><|turn>user\n") and text.endswith("<turn|>\n<|turn>model\n")
            assert text.count("<bos>") == 1
            encoded_texts.append(text)
            toks = [2] + [10 + (i % 50) for i in range(max(4, len(text.split()) // 4))]
            encoded_token_lists.append(toks)
            return toks

    class _FakeTokensPrompt:
        def __init__(self, prompt_token_ids: list[int]):
            self.prompt_token_ids = prompt_token_ids

    class _FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get_tokenizer(self):
            return _StrictTokenizer()

        def generate(self, prompts, sampling_params):
            n_rep = int(sampling_params.kwargs.get("n", 1))
            outs = []
            for _ in prompts:
                seqs = [
                    types.SimpleNamespace(text="+CD3D +NKG7 -KRT5", token_ids=[11, 12, 13], finish_reason="stop")
                    for _ in range(n_rep)
                ]
                outs.append(types.SimpleNamespace(outputs=seqs))
            return outs

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    fake_vllm.TokensPrompt = _FakeTokensPrompt  # type: ignore[attr-defined]
    fake_vllm_ps = types.ModuleType("vllm.distributed.parallel_state")
    fake_vllm_ps.destroy_model_parallel = lambda: None  # type: ignore[attr-defined]
    fake_vllm_ps.destroy_distributed_environment = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", types.ModuleType("vllm.distributed"))
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", fake_vllm_ps)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(tmp_path / "fake_hf"))

    inf_summary = run_mod.run_phase_inference(
        run_mod.build_arg_parser().parse_args([
            "--phase", "inference", "--tier3-dir", str(tier3_dir), "--out-dir", str(out_dir), "--resume",
        ])
    )
    assert inf_summary["n_unique_prompts"] == 2  # G24 P1+P2 deduped to 1 + G17 = 2
    assert inf_summary["n_completed"] == 3
    assert len(encoded_texts) == 2
    assert all(toks[0] == 2 and toks[1] != 2 for toks in encoded_token_lists)

    # 3. Feed those exact generated records straight into Phase C run_phase_eval()
    torch.manual_seed(3)
    lusc_dir = save_decoder(ExpressionDecoder(), tmp_path / "lusc_ckpt", mean_delta_global={g: -0.05 for g in genes})
    monkeypatch.setattr(run_mod, "load_pretrained_decoder", lambda name, **kw: (ExpressionDecoder().eval(), {g: -0.02 for g in genes}))

    eval_rep = run_mod.run_phase_eval(
        run_mod.build_arg_parser().parse_args([
            "--phase", "eval", "--tier3-dir", str(tier3_dir), "--out-dir", str(out_dir),
            "--decoders", "tisch", "mean_global", "lusc_bulk", "--lusc-bulk-decoder-dir", str(lusc_dir),
        ])
    )
    assert eval_rep["decoders"] == ["tisch", "mean_global", "lusc_bulk"]
    assert eval_rep["delta_leak_by_decoder"]["tisch"]["n_leakage_contrasts"] == 1
    assert eval_rep["delta_leak_by_decoder"]["tisch"]["n_unseen_t_cell_contrasts"] == 2
    g24_resp = next(r for r in eval_rep["responder_separation_by_decoder"]["tisch"] if r["cohort_id"] == "GSE243013_vs_GSE154826")
    assert g24_resp["predictions_identical"] is True
    assert g24_resp["unpaired_shared_donor"] is True
    assert np.isnan(g24_resp["auroc_pred_vs_obs"])


def test_tier3_phase_c_six_decoders_tisch_slot_and_prior_only_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify TISCH_TASK_ONE_HOT uses oh[0], dead-slot bn0 passes, and all 6 Phase C decoders work."""
    from cellgemma_lusc.decoder.expression_decoder import task_one_hot

    run_mod = _load_script("run_tier3_clinical.py")
    assert run_mod.TISCH_TASK_ONE_HOT == task_one_hot("unconditioned") == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert list(run_mod.build_arg_parser().parse_args(["--phase", "eval"]).decoders) == [
        "tisch",
        "tisch_mean_global",
        "tisch_prior_only",
        "tahoe_mean_global",
        "tahoe_prior_only",
        "lusc_bulk",
    ]

    genes = [f"G{i}" for i in range(10)]
    ctrl_base = normalize_cellgemma_log1p(np.linspace(1.0, 10.0, len(genes), dtype=np.float32))
    obs_sig = np.array([0.6, 0.4, 0.2, 0.1, 0.0, 0.0, -0.1, -0.2, -0.4, -0.6], dtype=np.float32)

    tier3_dir, out_a, out_b = tmp_path / "proc", tmp_path / "out_a", tmp_path / "out_b"
    g24_recs = [
        Tier3ContrastRecord("G24_P1_t_nk", "GSE243013_vs_GSE154826", "P1", "t_nk", "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "pCR", "10x", 40, 40, 2, 2, False, True),
        Tier3ContrastRecord("G24_P2_t_nk", "GSE243013_vs_GSE154826", "P2", "t_nk", "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "non-MPR", "10x", 40, 40, 2, 2, False, True),
    ]
    g24_ctrl = np.stack([ctrl_base, ctrl_base], axis=0)
    g24_obs = np.stack([obs_sig, -0.5 * obs_sig], axis=0)
    save_tier3_bundle(Tier3CohortBundle("GSE243013_vs_GSE154826", genes, g24_ctrl, g24_ctrl + g24_obs, g24_obs, g24_recs), tier3_dir)

    g17_recs = [
        Tier3ContrastRecord("G17_M1_t_nk", "GSE176021", "MD01-005", "t_nk", "normal_lung_to_tumor_pd1", "Nivolumab", "MPR", "10x", 40, 40, 2, 2, True, False),
        Tier3ContrastRecord("G17_M2_t_nk", "GSE176021", "NY016-007", "t_nk", "normal_lung_to_tumor_pd1", "Nivolumab", "non-MPR", "10x", 40, 40, 2, 2, True, False),
    ]
    g17_ctrl = np.stack([ctrl_base, ctrl_base * 0.9], axis=0)
    g17_obs = np.stack([obs_sig, -obs_sig], axis=0)
    save_tier3_bundle(Tier3CohortBundle("GSE176021", genes, g17_ctrl, g17_ctrl + g17_obs, g17_obs, g17_recs), tier3_dir)

    # Seed realistic dead oh[4..6] BatchNorm1d slots on mock pretrained tisch/tahoe decoders
    def _make_pretrained(seed: int) -> ExpressionDecoder:
        torch.manual_seed(seed)
        d = ExpressionDecoder().eval()
        with torch.no_grad():
            d.bn0.running_mean.zero_()
            d.bn0.running_var.fill_(1.0)
            for s in (0, 1, 2, 3, 7):
                d.bn0.running_mean[4 + s] = 0.2
                d.bn0.running_var[4 + s] = 0.16
            for dead in (4, 5, 6):
                d.bn0.running_mean[4 + dead] = 0.0
                d.bn0.running_var[4 + dead] = 0.0
        return d

    tisch_prior = {g: float(0.15 * v) for g, v in zip(genes, obs_sig)}
    tahoe_prior = {g: float(0.08 * v) for g, v in zip(genes, obs_sig)}
    lusc_dir = save_decoder(_make_pretrained(9), tmp_path / "lusc_ckpt", mean_delta_global={g: -0.02 for g in genes})

    def _fake_load(name: str, **kw):
        if name == "tisch":
            return _make_pretrained(1), tisch_prior
        if name == "tahoe":
            return _make_pretrained(2), tahoe_prior
        raise AssertionError(f"Unexpected decoder {name!r}")

    monkeypatch.setattr(run_mod, "load_pretrained_decoder", _fake_load)

    # Run A with Stage 1 residuals; Run B with completely opposite Stage 1 residuals -> prior_only must be identical!
    for out_dir, gen_txt in ((out_a, "+G0 +G1 -G8 -G9"), (out_b, "+G8 +G9 -G0 -G1")):
        store = JsonlCheckpointStore(out_dir / "tier3_generations.jsonl")
        for cid in ("G24_P1_t_nk", "G24_P2_t_nk", "G17_M1_t_nk", "G17_M2_t_nk"):
            store.append({"prompt_id": cid, "contrast_id": cid, "generations": [gen_txt, gen_txt], "is_truncated": [False, False]})

    rep_a = run_mod.run_phase_eval(
        run_mod.build_arg_parser().parse_args([
            "--phase", "eval", "--tier3-dir", str(tier3_dir), "--out-dir", str(out_a),
            "--lusc-bulk-decoder-dir", str(lusc_dir), "--seed", "42",
        ])
    )
    rep_b = run_mod.run_phase_eval(
        run_mod.build_arg_parser().parse_args([
            "--phase", "eval", "--tier3-dir", str(tier3_dir), "--out-dir", str(out_b),
            "--decoders", "tisch_prior_only", "tahoe_prior_only", "mean_global", "--seed", "42",
        ])
    )

    assert rep_a["decoders"] == [
        "tisch", "tisch_mean_global", "tisch_prior_only", "tahoe_mean_global", "tahoe_prior_only", "lusc_bulk",
    ]
    for dec in rep_a["decoders"]:
        s = rep_a["decoder_summaries"][dec]
        assert np.isfinite(s["unseen_mean_mse"]) and s["unseen_mean_mse"] >= 0.0

    # Prior-only baselines ignore Stage 1 generations and match exact clamped prior delta
    for prior_dec, prior_map in (("tisch_prior_only", tisch_prior), ("tahoe_prior_only", tahoe_prior)):
        assert rep_a["decoder_summaries"][prior_dec]["unseen_mean_pearson"] == pytest.approx(
            rep_b["decoder_summaries"][prior_dec]["unseen_mean_pearson"], abs=1e-7
        )
        prior_vec = np.asarray([prior_map[g] for g in genes], dtype=np.float32)
        expected_delta = (np.maximum(0.0, ctrl_base + prior_vec) - ctrl_base).astype(np.float32)
        expected_mse = float(np.mean((expected_delta - obs_sig) ** 2))
        row_p1 = next(
            m for m in rep_a["per_contrast_metrics"]
            if m["decoder_name"] == prior_dec and m["contrast_id"] == "G24_P1_t_nk"
        )
        assert row_p1["mse_delta"] == pytest.approx(expected_mse, abs=1e-6)


def test_responder_separation_unpaired_shared_donor_guard_vs_paired_gse176021(tmp_path: Path):
    """Unpaired shared-donor cohorts (e.g. GSE207422 P01) return NaN AUROC even with MC noise; paired GSE176021 stays finite."""
    rng = np.random.default_rng(19)
    sig = np.array([1, 1, 1, 0.5, 0.5, -0.5, -0.5, -1, -1, -1], dtype=np.float32)
    obs = np.stack([
        # GSE207422 unpaired (all share pre-Tx donor P01)
        +1.1 * sig, +0.9 * sig, -1.0 * sig, -0.8 * sig,
        # Explicit control_patient_id shared-donor cohort without "unpaired" in contrast_type
        +1.0 * sig, +0.8 * sig, -0.9 * sig, -1.1 * sig,
        # GSE176021 genuinely paired (distinct patient-matched normal baselines)
        +1.2 * sig, +0.9 * sig, -1.1 * sig, -0.9 * sig,
    ], axis=0)
    # Give every cohort varying predictions (simulating Monte Carlo resampling noise on GSE207422)
    preds = obs * 0.85 + rng.normal(0.0, 0.05, size=obs.shape).astype(np.float32)

    manifest = [
        {"contrast_id": "G20_P03", "cohort_id": "GSE207422", "patient_id": "P03", "compartment": "whole_tme", "contrast_type": "unpaired_pre_vs_post_chemo_io", "treatment_arm": "anti_pd1_chemo", "response_label": "MPR", "is_leakage_control": False, "is_primary_chemo_io": True, "notes": "control=P01(BD_immune01);treated=P03(BD_immune03)"},
        {"contrast_id": "G20_P14", "cohort_id": "GSE207422", "patient_id": "P14", "compartment": "whole_tme", "contrast_type": "unpaired_pre_vs_post_chemo_io", "treatment_arm": "anti_pd1_chemo", "response_label": "MPR", "is_leakage_control": False, "is_primary_chemo_io": True, "notes": "control=P01(BD_immune01);treated=P14(BD_immune14)"},
        {"contrast_id": "G20_P07", "cohort_id": "GSE207422", "patient_id": "P07", "compartment": "whole_tme", "contrast_type": "unpaired_pre_vs_post_chemo_io", "treatment_arm": "anti_pd1_chemo", "response_label": "NMPR", "is_leakage_control": False, "is_primary_chemo_io": True, "notes": "control=P01(BD_immune01);treated=P07(BD_immune07)"},
        {"contrast_id": "G20_P09", "cohort_id": "GSE207422", "patient_id": "P09", "compartment": "whole_tme", "contrast_type": "unpaired_pre_vs_post_chemo_io", "treatment_arm": "anti_pd1_chemo", "response_label": "NMPR", "is_leakage_control": False, "is_primary_chemo_io": True, "notes": "control=P01(BD_immune01);treated=P09(BD_immune09)"},
        {"contrast_id": "SH_1", "cohort_id": "SHARED_CTRL_COHORT", "patient_id": "S1", "compartment": "t_nk", "contrast_type": "pre_vs_post", "treatment_arm": "anti_pd1_chemo", "response_label": "MPR", "is_leakage_control": False, "is_primary_chemo_io": True, "control_patient_id": "P01"},
        {"contrast_id": "SH_2", "cohort_id": "SHARED_CTRL_COHORT", "patient_id": "S2", "compartment": "t_nk", "contrast_type": "pre_vs_post", "treatment_arm": "anti_pd1_chemo", "response_label": "MPR", "is_leakage_control": False, "is_primary_chemo_io": True, "control_patient_id": "P01"},
        {"contrast_id": "SH_3", "cohort_id": "SHARED_CTRL_COHORT", "patient_id": "S3", "compartment": "t_nk", "contrast_type": "pre_vs_post", "treatment_arm": "anti_pd1_chemo", "response_label": "NMPR", "is_leakage_control": False, "is_primary_chemo_io": True, "control_patient_id": "P01"},
        {"contrast_id": "SH_4", "cohort_id": "SHARED_CTRL_COHORT", "patient_id": "S4", "compartment": "t_nk", "contrast_type": "pre_vs_post", "treatment_arm": "anti_pd1_chemo", "response_label": "NMPR", "is_leakage_control": False, "is_primary_chemo_io": True, "control_patient_id": "P01"},
        {"contrast_id": "G17_1", "cohort_id": "GSE176021", "patient_id": "MD01-005", "compartment": "t_nk", "contrast_type": "normal_lung_to_tumor_pd1", "treatment_arm": "Nivolumab", "response_label": "MPR", "is_leakage_control": True, "is_primary_chemo_io": False, "notes": "normal_gsms=GSM1; tumor_gsms=GSM2"},
        {"contrast_id": "G17_2", "cohort_id": "GSE176021", "patient_id": "MD043-008", "compartment": "t_nk", "contrast_type": "normal_lung_to_tumor_pd1", "treatment_arm": "Nivolumab", "response_label": "MPR", "is_leakage_control": True, "is_primary_chemo_io": False, "notes": "normal_gsms=GSM3; tumor_gsms=GSM4"},
        {"contrast_id": "G17_3", "cohort_id": "GSE176021", "patient_id": "MD043-006", "compartment": "t_nk", "contrast_type": "normal_lung_to_tumor_pd1", "treatment_arm": "Nivolumab", "response_label": "Non-MPR", "is_leakage_control": True, "is_primary_chemo_io": False, "notes": "normal_gsms=GSM5; tumor_gsms=GSM6"},
        {"contrast_id": "G17_4", "cohort_id": "GSE176021", "patient_id": "NY016-007", "compartment": "t_nk", "contrast_type": "normal_lung_to_tumor_pd1", "treatment_arm": "Nivolumab", "response_label": "Non-MPR", "is_leakage_control": True, "is_primary_chemo_io": False, "notes": "normal_gsms=GSM7; tumor_gsms=GSM8"},
    ]

    rep = evaluate_tier3_multi_decoder({"tisch": preds}, obs, manifest, out_dir=tmp_path / "eval_out", n_bootstrap=50, seed=42)
    by_cohort = {r["cohort_id"]: r for r in rep["responder_separation_by_decoder"]["tisch"]}

    # GSE207422 & SHARED_CTRL_COHORT: varying preds (predictions_identical=False), but unpaired_shared_donor=True -> NaN AUROC & d
    for cohort_key in ("GSE207422", "SHARED_CTRL_COHORT"):
        row = by_cohort[cohort_key]
        assert row["predictions_identical"] is False
        assert row["unpaired_shared_donor"] is True
        assert np.isnan(row["auroc_pred_vs_obs"])
        assert np.isnan(row["cohens_d_response_signature"])
        assert np.isfinite(row["mean_pearson_responders"])
        assert np.isfinite(row["mean_pearson_non_responders"])

    # GSE176021 genuinely paired: unpaired_shared_donor=False -> finite AUROC & Cohen's d
    g17 = by_cohort["GSE176021"]
    assert g17["predictions_identical"] is False
    assert g17["unpaired_shared_donor"] is False
    assert g17["auroc_pred_vs_obs"] == pytest.approx(1.0)
    assert np.isfinite(g17["cohens_d_response_signature"]) and g17["cohens_d_response_signature"] > 1.0

    # CSV explicitly contains unpaired_shared_donor column
    csv_df = pd.read_csv(tmp_path / "eval_out" / "tier3_responder_separation.csv")
    assert "unpaired_shared_donor" in csv_df.columns

