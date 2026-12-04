"""Unit tests for quarantined GSE92742 (HCC15 L1000) audit arm & S3 GCTX byte-range slicing."""

from __future__ import annotations

import gzip
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from cellgemma_lusc.data.l1000_hcc15 import (
    L1000HCC15AuditBundle,
    build_l1000_hcc15_audit_bundle,
    filter_hcc15_sig_info,
    load_l1000_hcc15_audit_bundle,
    map_l1000_genes_to_canonical,
    slice_gctx_columns_http_range,
)


def _create_mock_gctx(
    path: Path,
    sig_ids: list[str],
    gene_ids: list[str],
    matrix_sigs_by_genes: np.ndarray,
    *,
    transposed_rows_first: bool = False,
) -> Path:
    with h5py.File(path, "w") as h5:
        h5.create_dataset("0/META/COL/id", data=np.asarray(sig_ids, dtype="S"))
        h5.create_dataset("0/META/ROW/id", data=np.asarray(gene_ids, dtype="S"))
        data = matrix_sigs_by_genes.T if transposed_rows_first else matrix_sigs_by_genes
        h5.create_dataset("0/DATA/0/matrix", data=data.astype(np.float32))
    return path


class _MockRangeFilesystem:
    """Minimal fsspec-like filesystem backing a local HDF5 file to verify range-slicing path."""

    def __init__(self, local_path: Path) -> None:
        self.local_path = local_path
        self.opened_urls: list[str] = []

    def open(self, url: str, mode: str = "rb"):
        self.opened_urls.append(url)
        return open(self.local_path, mode)


def test_l1000_bundle_enforces_quarantine():
    with pytest.raises(ValueError, match="quarantined_audit_arm=True"):
        L1000HCC15AuditBundle(
            genes=["TP53"],
            sig_ids=["SIG1"],
            pert_ids=["BRD-1"],
            pert_inames=["vorinostat"],
            pert_doses=["10 uM"],
            pert_times=["6 h"],
            ctl_vehicle_sig_ids=["CTL1"],
            modz_matrix=np.zeros((1, 1), dtype=np.float32),
            landmark_mask=np.array([True]),
            measured_mask=np.array([True]),
            n_landmark_mapped=1,
            n_total_mapped=1,
            quarantined_audit_arm=False,
        )


def test_filter_hcc15_sig_info_excludes_ncih596():
    df = pd.DataFrame(
        {
            "sig_id": ["S1", "S2", "S3", "S4", "S5"],
            "pert_id": ["BRD-A", "BRD-B", "DMSO", "BRD-C", "BRD-D"],
            "pert_iname": ["vorinostat", "palbociclib", "DMSO", "cisplatin", "drugX"],
            "pert_type": ["trt_cp", "trt_cp", "ctl_vehicle", "trt_cp", "trt_cp"],
            "cell_id": ["HCC15", "HCC15", "HCC15", "NCIH596", "A549"],
            "pert_idose": ["10 uM", "10 uM", "0.1 %", "10 uM", "10 uM"],
            "pert_itime": ["6 h", "6 h", "6 h", "6 h", "24 h"],
        }
    )
    trt_cp, ctl, stats = filter_hcc15_sig_info(df)
    assert stats["quarantined_audit_arm"] is True
    assert stats["n_trt_cp"] == 2
    assert stats["n_unique_compounds"] == 2
    assert stats["n_ctl_vehicle"] == 1
    assert set(trt_cp["sig_id"]) == {"S1", "S2"}
    assert set(ctl["sig_id"]) == {"S3"}


def test_map_l1000_genes_and_gctx_range_slice_roundtrip(tmp_path: Path):
    target_genes = ["DDR1", "HMOX1", "NQO1", "TP53", "UNMEASURED"]
    gene_info = pd.DataFrame(
        {
            "pr_gene_id": ["780", "7157", "3162", "999999"],
            "pr_gene_symbol": ["DDR1", "TP53", "HMOX1", "NOT_IN_TARGET"],
            "pr_is_lm": ["1", "1", "0", "0"],
            "pr_is_bing": ["1", "1", "1", "0"],
        }
    )
    id_map, lm_mask, meas_mask, gstats = map_l1000_genes_to_canonical(gene_info, target_genes)
    assert gstats["n_landmark_mapped"] == 2
    assert gstats["n_total_mapped"] == 3
    assert lm_mask.tolist() == [True, False, False, True, False]
    assert meas_mask.tolist() == [True, True, False, True, False]
    assert id_map["780"] == 0
    assert id_map["7157"] == 3

    # Build uncompressed GCTX with extra non-HCC15 signatures interleaved
    all_sigs = ["OTHER_0", "HCC15_SIG2", "OTHER_1", "HCC15_SIG1", "OTHER_2"]
    all_gids = ["780", "7157", "3162", "999999"]
    raw_mat = np.array(
        [
            [9.0, 9.0, 9.0, 9.0],
            [2.5, -1.5, 4.0, 0.5],  # HCC15_SIG2
            [8.0, 8.0, 8.0, 8.0],
            [-3.0, 5.0, 1.25, -0.5],  # HCC15_SIG1
            [7.0, 7.0, 7.0, 7.0],
        ],
        dtype=np.float32,
    )
    gctx_path = _create_mock_gctx(tmp_path / "lincs2020_mock.gctx", all_sigs, all_gids, raw_mat)
    mock_fs = _MockRangeFilesystem(gctx_path)

    # Request in reverse order [HCC15_SIG1, HCC15_SIG2] and verify exact ordering preservation
    sliced, matched, rids = slice_gctx_columns_http_range(
        "https://s3.amazonaws.com/macchiato.clue.io/mock.gctx",
        target_sig_ids=["HCC15_SIG1", "HCC15_SIG2", "MISSING_SIG"],
        filesystem=mock_fs,
    )
    assert matched == ["HCC15_SIG1", "HCC15_SIG2"]
    assert rids == all_gids
    assert np.allclose(sliced[0], raw_mat[3])
    assert np.allclose(sliced[1], raw_mat[1])
    assert mock_fs.opened_urls == ["https://s3.amazonaws.com/macchiato.clue.io/mock.gctx"]

    # End-to-end build + atomic save/load round-trip
    sig_path = tmp_path / "sig_info.txt.gz"
    gene_path = tmp_path / "gene_info.txt.gz"
    sig_df = pd.DataFrame(
        {
            "sig_id": ["HCC15_SIG1", "HCC15_SIG2", "HCC15_CTL1", "NCIH596_BAD"],
            "pert_id": ["BRD-1", "BRD-2", "DMSO", "BRD-3"],
            "pert_iname": ["drug1", "drug2", "DMSO", "drug3"],
            "pert_type": ["trt_cp", "trt_cp", "ctl_vehicle", "trt_cp"],
            "cell_id": ["HCC15", "HCC15", "HCC15", "NCIH596"],
            "pert_idose": ["10 uM", "10 uM", "0.1 %", "10 uM"],
            "pert_itime": ["6 h", "6 h", "6 h", "6 h"],
        }
    )
    with gzip.open(sig_path, "wt", encoding="utf-8") as f:
        sig_df.to_csv(f, sep="\t", index=False)
    with gzip.open(gene_path, "wt", encoding="utf-8") as f:
        gene_info.to_csv(f, sep="\t", index=False)

    cache_npz = tmp_path / "tier2_l1000_hcc15_audit.npz"
    bundle = build_l1000_hcc15_audit_bundle(
        sig_info_path=sig_path,
        gene_info_path=gene_path,
        gctx_url_or_path="https://s3.amazonaws.com/macchiato.clue.io/mock.gctx",
        target_genes=target_genes,
        cache_path=cache_npz,
        filesystem=mock_fs,
    )
    assert bundle.quarantined_audit_arm is True
    assert bundle.sig_ids == ["HCC15_SIG1", "HCC15_SIG2"]
    assert bundle.ctl_vehicle_sig_ids == ["HCC15_CTL1"]
    assert bundle.modz_matrix.shape == (2, 5)
    # Row 0 (HCC15_SIG1): DDR1=-3.0, HMOX1=1.25, NQO1=0.0, TP53=5.0, UNMEASURED=0.0
    assert np.allclose(bundle.modz_matrix[0], [-3.0, 1.25, 0.0, 5.0, 0.0])

    reloaded = load_l1000_hcc15_audit_bundle(cache_npz)
    assert reloaded.quarantined_audit_arm is True
    assert reloaded.sig_ids == bundle.sig_ids
    assert np.allclose(reloaded.modz_matrix, bundle.modz_matrix)
    assert cache_npz.with_suffix(".meta.json").is_file()
