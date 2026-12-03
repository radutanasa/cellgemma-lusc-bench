"""Unit tests for Tahoe-100M SW 900 CLS stripping, micro-pseudobulks, split-half ceiling, and active drug selection."""

import numpy as np

from cellgemma_lusc.data.tahoe_sw900 import (
    TAHOE_LIBRARY_SCALE,
    TahoeSW900SmokeBundle,
    build_micro_pseudobulks,
    compute_split_half_ceiling,
    load_smoke_bundle,
    normalize_tahoe_expression,
    save_smoke_bundle,
    select_plate_shard_indices,
    select_top_active_drugs,
    strip_cls_marker,
)


def test_strip_cls_marker_removes_row0_negative_token():
    genes, exprs = strip_cls_marker([0, 10, 25, 40], [-2.0, 3.0, 1.0, 5.0])
    assert genes.tolist() == [10, 25, 40]
    assert exprs.tolist() == [3.0, 1.0, 5.0]

    g2, e2 = strip_cls_marker([10, 25], [2.0, 4.0])
    assert g2.tolist() == [10, 25]
    assert e2.tolist() == [2.0, 4.0]


def test_normalize_tahoe_expression_scale_1543_and_log1p():
    counts = np.array([10.0, 30.0, 60.0, 0.0], dtype=np.float32)
    norm = normalize_tahoe_expression(counts, target_sum=TAHOE_LIBRARY_SCALE)
    expected = np.log1p(counts * (1543.0 / 100.0))
    np.testing.assert_allclose(norm, expected, rtol=1e-5)

    zeros = normalize_tahoe_expression(np.zeros((2, 4), dtype=np.float32))
    assert np.all(zeros == 0.0)
    assert not np.any(np.isnan(zeros))


def test_build_micro_pseudobulks_shapes_and_normalization():
    rng = np.random.default_rng(7)
    raw = rng.poisson(lam=2.0, size=(65, 10)).astype(np.float32)
    pbs = build_micro_pseudobulks(raw, k=20, target_sum=1543.0, seed=42)
    assert pbs.shape == (3, 10)
    np.testing.assert_allclose(np.expm1(pbs).sum(axis=1), np.full(3, 1543.0), rtol=1e-4)


def test_compute_split_half_ceiling_separates_signal_from_noise():
    rng = np.random.default_rng(123)
    ctrl_pbs = rng.normal(loc=1.0, scale=0.05, size=(10, 200))
    true_shift = rng.normal(loc=0.0, scale=0.5, size=(1, 200))
    strong_pert = ctrl_pbs + true_shift + rng.normal(scale=0.05, size=(10, 200))
    inert_pert = rng.normal(loc=1.0, scale=0.05, size=(10, 200))

    r_strong = compute_split_half_ceiling(strong_pert, ctrl_pbs, seed=42)
    r_inert = compute_split_half_ceiling(inert_pert, ctrl_pbs, seed=42)
    assert r_strong > 0.90
    assert abs(r_inert) < 0.35

    r_sb = compute_split_half_ceiling(strong_pert, ctrl_pbs, seed=42, spearman_brown=True)
    assert r_sb >= r_strong


def test_select_top_active_drugs_filters_inert_and_strips_whitespace(tmp_path):
    ctrl = {"plate3": np.array([1.0, 1.0, 1.0], dtype=np.float32)}
    ctrl_counts = {"plate3": 500}
    drugs = {
        ("plate3", "DMSO_TF"): np.array([10.0, 10.0, 10.0], dtype=np.float32),
        ("plate3", "NoisyInert"): np.array([9.0, 1.0, 1.0], dtype=np.float32),
        ("plate3", "Trametinib "): np.array([4.0, 1.0, 1.0], dtype=np.float32),
        ("plate3", "Panobinostat"): np.array([5.0, 1.0, 1.0], dtype=np.float32),
        ("plate3", "LowCellDrug"): np.array([8.0, 1.0, 1.0], dtype=np.float32),
    }
    counts = {
        ("plate3", "NoisyInert"): 200,
        ("plate3", "Trametinib "): 250,
        ("plate3", "Panobinostat"): 300,
        ("plate3", "LowCellDrug"): 40,
    }
    split_half = {
        ("plate3", "NoisyInert"): 0.05,
        ("plate3", "Trametinib "): 0.85,
        ("plate3", "Panobinostat"): 0.90,
        ("plate3", "LowCellDrug"): 0.95,
    }
    selected = select_top_active_drugs(
        drugs,
        ctrl,
        top_n=2,
        cell_counts=counts,
        min_cells=100,
        ctrl_counts_by_plate=ctrl_counts,
        min_ctrl_cells=200,
        split_half_scores=split_half,
        min_split_half_r=0.50,
        valid_smiles_drugs={"Trametinib", "Panobinostat", "NoisyInert", "LowCellDrug"},
    )
    assert [d for _, d, _ in selected] == ["Panobinostat", "Trametinib"]

    bundle = TahoeSW900SmokeBundle(
        genes=["TP53", "SOX2", "NFE2L2"],
        drug_names=["Panobinostat", "Trametinib"],
        plates=["plate3", "plate3"],
        smiles=["CCO", "CCN"],
        concentrations_um=[5.0, 5.0],
        ctrl_expr=np.ones((2, 3), dtype=np.float32),
        pert_expr=np.full((2, 3), 2.0, dtype=np.float32),
        effect_l2=np.array([4.0, 3.0], dtype=np.float32),
        n_pert_cells=np.array([300, 250], dtype=np.int32),
        n_ctrl_cells=np.array([500, 500], dtype=np.int32),
        split_half_r=np.array([0.90, 0.85], dtype=np.float32),
    )
    out = save_smoke_bundle(bundle, tmp_path / "smoke_v2.npz")
    reloaded = load_smoke_bundle(out)
    assert reloaded.drug_names == bundle.drug_names
    assert reloaded.split_half_r is not None
    np.testing.assert_allclose(reloaded.split_half_r, bundle.split_half_r)


def test_select_plate_shard_indices():
    shards = select_plate_shard_indices(plates=("plate3", "plate6"), shards_per_plate=10)
    assert len(shards) == 20
    assert min(shards) >= 495 and max(shards) <= 3387
