"""Unit tests for Tahoe-100M SW 900 CLS stripping, micro-pseudobulks, split-half ceiling, and active drug selection."""

import numpy as np

from cellgemma_lusc.data.tahoe_sw900 import (
    HIGH_DOSE_PLATE_SHARD_RANGES,
    HIGH_DOSE_PLATES,
    TAHOE_LIBRARY_SCALE,
    PlateSW900Aggregate,
    TahoeSW900SmokeBundle,
    build_micro_pseudobulks,
    build_micro_pseudobulks_from_sparse,
    build_tier1_active_bundle_from_plate_aggregates,
    compute_split_half_ceiling,
    extract_plate_sw900_aggregate,
    extract_tier1_sw900_full_plates,
    get_full_plate_shard_indices,
    load_plate_aggregate,
    load_smoke_bundle,
    load_tier1_manifest_csv,
    normalize_tahoe_expression,
    save_plate_aggregate,
    save_smoke_bundle,
    select_plate_shard_indices,
    select_top_active_drugs,
    strip_cls_marker,
    summarize_split_half_distribution,
    write_tier1_manifest_csv,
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
    assert min(shards) >= 446 and max(shards) <= 3387

    # Verified live Tahoe-100M 5.0 uM plate ranges
    assert HIGH_DOSE_PLATE_SHARD_RANGES == {
        "plate3": (3240, 3388),
        "plate6": (446, 705),
        "plate9": (1191, 1389),
        "plate12": (1912, 2274),
        "plate14": (2560, 2781),
    }
    total_shards = sum(len(get_full_plate_shard_indices(p)) for p in HIGH_DOSE_PLATES)
    assert total_shards == 1188


def test_build_micro_pseudobulks_from_sparse_matches_dense_exactly():
    rng = np.random.default_rng(17)
    dense = rng.poisson(lam=1.5, size=(65, 32)).astype(np.float32)
    sparse_cells = []
    for row in dense:
        nz = np.nonzero(row)[0].astype(np.int32)
        sparse_cells.append((nz, row[nz].astype(np.float32)))

    pbs_dense = build_micro_pseudobulks(dense, k=20, target_sum=1543.0, seed=42)
    pbs_sparse = build_micro_pseudobulks_from_sparse(
        sparse_cells, n_genes=32, k=20, target_sum=1543.0, seed=42
    )
    assert pbs_sparse.shape == pbs_dense.shape
    np.testing.assert_allclose(pbs_sparse, pbs_dense, rtol=1e-5, atol=1e-6)

    # Fewer than k cells falls back to 1 summed pseudobulk identically
    pbs_dense_small = build_micro_pseudobulks(dense[:7], k=20, target_sum=1543.0, seed=42)
    pbs_sparse_small = build_micro_pseudobulks_from_sparse(
        sparse_cells[:7], n_genes=32, k=20, target_sum=1543.0, seed=42
    )
    np.testing.assert_allclose(pbs_sparse_small, pbs_dense_small, rtol=1e-5, atol=1e-6)


def test_extract_plate_sw900_aggregate_resumable_and_filters_boundary_plate(tmp_path):
    rng = np.random.default_rng(99)
    genes = [f"G{i}" for i in range(12)]
    token_to_idx = {i + 1: i for i in range(12)}
    drug_to_smiles = {"DrugA": "CCO", "DrugB": "CCN"}
    sample_to_plate = {
        "smp_ctrl": "plate3",
        "smp_a": "plate3",
        "smp_other_plate": "plate2",  # Adjacent plate on shared boundary shard 3240
    }
    sample_to_conc = {"smp_ctrl": 0.0, "smp_a": 5.0, "smp_other_plate": 0.5}
    meta = (genes, token_to_idx, drug_to_smiles, sample_to_plate, sample_to_conc)

    fetch_calls: list[int] = []

    def fake_fetcher(shard_idx, tmp_dir, hf_token, cleanup):
        fetch_calls.append(shard_idx)
        rows = []
        # 30 DMSO_TF cells per shard across 2 shards = 60 cells (3 pseudobulks)
        for _ in range(30):
            vals = rng.poisson(lam=4, size=12).astype(float).tolist()
            rows.append(("smp_ctrl", "DMSO_TF", [0] + list(range(1, 13)), [-2.0] + vals))
        # 25 DrugA cells per shard = 50 cells with strong shift on genes 0..3
        for _ in range(25):
            vals = rng.poisson(lam=4, size=12).astype(float)
            vals[:4] += 40.0
            rows.append(("smp_a", "DrugA", [0] + list(range(1, 13)), [-2.0] + vals.tolist()))
        # Adjacent plate2 row must be ignored when extracting plate3
        rows.append(("smp_other_plate", "DrugB", [0, 1], [-2.0, 99.0]))
        return rows

    ckpt_path = tmp_path / "sw900_full_plate3.npz"
    agg = extract_plate_sw900_aggregate(
        plate="plate3",
        target_genes=genes,
        checkpoint_path=ckpt_path,
        shard_indices=[3240, 3241],
        pseudobulk_k=20,
        num_workers=2,
        seed=42,
        metadata=meta,
        shard_fetcher=fake_fetcher,
    )
    assert sorted(fetch_calls) == [3240, 3241]
    assert ckpt_path.exists()
    assert agg.plate == "plate3"
    assert agg.n_ctrl_cells == 60
    assert agg.n_ctrl_pseudobulks == 3
    assert agg.drug_names == ["DrugA"]  # plate2's DrugB strictly filtered out
    assert agg.n_pert_cells.tolist() == [50]
    assert agg.n_pert_pseudobulks.tolist() == [2]
    assert agg.split_half_r[0] > 0.85

    # Roundtrip persistence check
    reloaded = load_plate_aggregate(ckpt_path)
    assert reloaded.drug_names == agg.drug_names
    np.testing.assert_allclose(reloaded.pert_expr, agg.pert_expr)

    # Resume check: calling again must NOT invoke shard_fetcher
    fetch_calls.clear()
    resumed = extract_plate_sw900_aggregate(
        plate="plate3",
        target_genes=genes,
        checkpoint_path=ckpt_path,
        shard_indices=[3240, 3241],
        metadata=meta,
        shard_fetcher=fake_fetcher,
    )
    assert fetch_calls == []
    assert resumed.n_ctrl_cells == 60


def test_tier1_top_selection_strict_and_fallback_plus_manifest_and_resume(tmp_path):
    genes = ["TP53", "SOX2", "NFE2L2", "KRAS"]
    ctrl = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    agg_p3 = PlateSW900Aggregate(
        plate="plate3",
        genes=genes,
        ctrl_expr=ctrl,
        n_ctrl_cells=600,
        n_ctrl_pseudobulks=30,
        drug_names=["StrictHigh", "StrictLowCells", "FallbackMid", "NoSmiles"],
        smiles=["CCO", "CCN", "CCC", ""],
        concentrations_um=[5.0, 5.0, 5.0, 5.0],
        pert_expr=np.array(
            [
                [5.0, 1.0, 1.0, 1.0],  # L2 = 4.0
                [9.0, 1.0, 1.0, 1.0],  # filtered by min_cells=200
                [4.0, 1.0, 1.0, 1.0],  # L2 = 3.0, fallback (sh=0.45 < 0.60)
                [8.0, 1.0, 1.0, 1.0],  # filtered by empty SMILES
            ],
            dtype=np.float32,
        ),
        effect_l2=np.array([4.0, 8.0, 3.0, 7.0], dtype=np.float32),
        n_pert_cells=np.array([400, 150, 350, 500], dtype=np.int32),
        n_pert_pseudobulks=np.array([20, 7, 17, 25], dtype=np.int32),
        split_half_r=np.array([0.85, 0.95, 0.45, 0.90], dtype=np.float32),
        n_shards_scanned=148,
    )
    agg_p6 = PlateSW900Aggregate(
        plate="plate6",
        genes=genes,
        ctrl_expr=ctrl,
        n_ctrl_cells=700,
        n_ctrl_pseudobulks=35,
        drug_names=["StrictMed", "LowCtrlCandidate"],
        smiles=["CC(=O)O", "CCCl"],
        concentrations_um=[5.0, 5.0],
        pert_expr=np.array(
            [
                [3.5, 1.0, 1.0, 1.0],  # L2 = 2.5, strict (sh=0.72)
                [6.0, 1.0, 1.0, 1.0],  # fallback (sh=0.20)
            ],
            dtype=np.float32,
        ),
        effect_l2=np.array([2.5, 5.0], dtype=np.float32),
        n_pert_cells=np.array([260, 220], dtype=np.int32),
        n_pert_pseudobulks=np.array([13, 11], dtype=np.int32),
        split_half_r=np.array([0.72, 0.20], dtype=np.float32),
        n_shards_scanned=259,
    )

    bundle, manifest = build_tier1_active_bundle_from_plate_aggregates(
        [agg_p3, agg_p6],
        top_n_drugs=3,
        min_cells=200,
        min_ctrl_cells=500,
        min_split_half_r=0.60,
        valid_smiles_only=True,
    )
    # Strict tier picks StrictHigh (0.85*4=3.4) and StrictMed (0.72*2.5=1.8),
    # then fallback backfills FallbackMid (0.45*3=1.35) ahead of LowCtrlCandidate (0.20*5=1.0).
    assert bundle.drug_names == ["StrictHigh", "StrictMed", "FallbackMid"]
    assert [m["selection_tier"] for m in manifest] == ["strict", "strict", "fallback"]
    assert [m["rank"] for m in manifest] == [1, 2, 3]

    manifest_path = write_tier1_manifest_csv(manifest, tmp_path / "tier1_sw900_manifest.csv")
    reloaded_manifest = load_tier1_manifest_csv(manifest_path)
    assert reloaded_manifest == manifest

    qa = summarize_split_half_distribution(bundle, manifest_rows=manifest, min_split_half_r=0.60)
    assert qa["n_drugs"] == 3
    assert qa["n_strict"] == 2
    assert qa["n_fallback"] == 1
    assert qa["plates"] == {"plate3": 2, "plate6": 1}

    # Orchestrator resumes directly from pre-existing per-plate checkpoints without HF network calls
    ckpt_dir = tmp_path / "plate_ckpts"
    save_plate_aggregate(agg_p3, ckpt_dir / "sw900_full_plate3.npz")
    save_plate_aggregate(agg_p6, ckpt_dir / "sw900_full_plate6.npz")
    b_path = tmp_path / "tier1_sw900_active_top100.npz"
    m_path = tmp_path / "tier1_manifest_out.csv"

    out_bundle, out_manifest = extract_tier1_sw900_full_plates(
        target_genes=genes,
        bundle_path=b_path,
        manifest_path=m_path,
        plate_checkpoint_dir=ckpt_dir,
        plates=("plate3", "plate6"),
        top_n_drugs=3,
        min_cells=200,
        min_ctrl_cells=500,
        min_split_half_r=0.60,
    )
    assert b_path.exists() and m_path.exists()
    assert out_bundle.drug_names == ["StrictHigh", "StrictMed", "FallbackMid"]
    assert len(out_manifest) == 3
