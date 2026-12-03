"""Unit tests for Tahoe-100M SW 900 CLS stripping, micro-pseudobulks, and active drug selection."""

import numpy as np

from cellgemma_lusc.data.tahoe_sw900 import (
    TAHOE_LIBRARY_SCALE,
    TahoeSW900SmokeBundle,
    build_micro_pseudobulks,
    load_smoke_bundle,
    normalize_tahoe_expression,
    save_smoke_bundle,
    select_top_active_drugs,
    strip_cls_marker,
)


def test_strip_cls_marker_removes_row0_negative_token():
    genes, exprs = strip_cls_marker([0, 10, 25, 40], [-2.0, 3.0, 1.0, 5.0])
    assert genes.tolist() == [10, 25, 40]
    assert exprs.tolist() == [3.0, 1.0, 5.0]

    # Rows without negative row-0 marker remain untouched
    g2, e2 = strip_cls_marker([10, 25], [2.0, 4.0])
    assert g2.tolist() == [10, 25]
    assert e2.tolist() == [2.0, 4.0]


def test_normalize_tahoe_expression_scale_1543_and_log1p():
    counts = np.array([10.0, 30.0, 60.0, 0.0], dtype=np.float32)
    norm = normalize_tahoe_expression(counts, target_sum=TAHOE_LIBRARY_SCALE)
    expected = np.log1p(counts * (1543.0 / 100.0))
    np.testing.assert_allclose(norm, expected, rtol=1e-5)

    # Zero-sum row produces zeros cleanly (no NaN)
    zeros = normalize_tahoe_expression(np.zeros((2, 4), dtype=np.float32))
    assert np.all(zeros == 0.0)
    assert not np.any(np.isnan(zeros))


def test_build_micro_pseudobulks_shapes_and_normalization():
    rng = np.random.default_rng(7)
    raw = rng.poisson(lam=2.0, size=(65, 10)).astype(np.float32)
    pbs = build_micro_pseudobulks(raw, k=20, target_sum=1543.0, seed=42)
    assert pbs.shape == (3, 10)  # floor(65 / 20) = 3 disjoint pseudobulks
    # Verify expm1 sums back to S=1543 per pseudobulk
    np.testing.assert_allclose(np.expm1(pbs).sum(axis=1), np.full(3, 1543.0), rtol=1e-4)


def test_select_top_active_drugs_and_bundle_roundtrip(tmp_path):
    ctrl = {"plate1": np.array([1.0, 1.0, 1.0], dtype=np.float32)}
    drugs = {
        ("plate1", "DMSO_TF"): np.array([10.0, 10.0, 10.0], dtype=np.float32),
        ("plate1", "DrugA"): np.array([2.0, 1.0, 1.0], dtype=np.float32),
        ("plate1", "DrugB"): np.array([5.0, 1.0, 1.0], dtype=np.float32),
        ("plate1", "DrugC_few_cells"): np.array([9.0, 1.0, 1.0], dtype=np.float32),
    }
    counts = {
        ("plate1", "DrugA"): 50,
        ("plate1", "DrugB"): 40,
        ("plate1", "DrugC_few_cells"): 5,
    }
    selected = select_top_active_drugs(drugs, ctrl, top_n=2, cell_counts=counts, min_cells=20)
    assert [d for _, d, _ in selected] == ["DrugB", "DrugA"]

    bundle = TahoeSW900SmokeBundle(
        genes=["TP53", "SOX2", "NFE2L2"],
        drug_names=["DrugB", "DrugA"],
        plates=["plate1", "plate1"],
        smiles=["CCO", "CCN"],
        concentrations_um=[0.5, 1.0],
        ctrl_expr=np.ones((2, 3), dtype=np.float32),
        pert_expr=np.full((2, 3), 2.0, dtype=np.float32),
        effect_l2=np.array([4.0, 1.0], dtype=np.float32),
        n_pert_cells=np.array([40, 50], dtype=np.int32),
        n_ctrl_cells=np.array([100, 100], dtype=np.int32),
    )
    out = save_smoke_bundle(bundle, tmp_path / "smoke.npz")
    reloaded = load_smoke_bundle(out)
    assert reloaded.drug_names == bundle.drug_names
    assert reloaded.smiles == bundle.smiles
    np.testing.assert_allclose(reloaded.pert_expr, bundle.pert_expr)
