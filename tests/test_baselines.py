"""Unit tests for mandatory baselines B1-B5 and strict zero-leakage CV invariants."""

from __future__ import annotations

import numpy as np
import pytest

from cellgemma_lusc.baselines.cv_splits import (
    make_tier1_drug_disjoint_folds,
    make_tier2_loco_folds,
    make_tier2_loso_folds,
    verify_fold_zero_leakage,
)
from cellgemma_lusc.baselines.lincs_cmap import (
    LINCSCMapBaseline,
    tanimoto_similarity_batch,
    validate_b5_not_stale_zeros,
)
from cellgemma_lusc.baselines.mean_shift import (
    predict_pretrained_mean_shift,
    predict_zero_delta,
    run_tier2_mean_shift_cv,
)
from cellgemma_lusc.baselines.residual_mlp import (
    ResidualMLP,
    ResidualMLPConfig,
    run_residual_mlp_tier1_cv,
    run_residual_mlp_tier2_cv,
)
from cellgemma_lusc.baselines.rhaister import (
    RhaisterConfig,
    RhaisterModel,
    run_rhaister_hcc15_audit_cv,
    run_rhaister_tier1_cv,
    run_rhaister_tier2_cv,
)
from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord, Tier2LUSCBundle
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle
from cellgemma_lusc.data.tahoe_sw900 import TahoeSW900SmokeBundle
from cellgemma_lusc.evaluation.metrics import pearson_delta


def _make_synthetic_tier2_bundle(n_genes: int = 32) -> Tier2LUSCBundle:
    rng = np.random.default_rng(123)
    genes = [f"G{i}" for i in range(n_genes)]
    # 5 studies across 4 cell lines (including a shared multi-line study GSE283955)
    specs = [
        ("C1", "GSE192870", "core_in_vitro", "NCI-H520", "Palbociclib", "drug"),
        ("C2", "GSE192870", "core_in_vitro", "NCI-H520", "BLU9931 + Palbociclib", "drug_combo"),
        ("C3", "GSE302469", "core_in_vitro", "NCI-H1703", "Vorinostat", "drug"),
        ("C4", "GSE283955", "core_in_vitro", "NCI-H1703", "CREB3L1", "gene_activation"),
        ("C5", "GSE283955", "core_in_vitro", "NCI-H2170", "CREB3L1", "gene_activation"),
        ("C6", "GSE354489", "core_in_vitro", "SK-MES-1", "NFE2L2", "gene_knockdown"),
        ("C7", "GSE247512", "core_in_vitro", "Calu-1", "Trametinib", "drug"),
    ]
    shared_signal = rng.normal(0.0, 1.0, size=n_genes).astype(np.float32)
    contrasts = []
    for cid, acc, st, cl, pert, ptype in specs:
        ctrl = rng.uniform(1.0, 5.0, size=n_genes).astype(np.float32)
        delta = (0.7 * shared_signal + rng.normal(0.0, 0.25, size=n_genes)).astype(np.float32)
        contrasts.append(
            Tier2ContrastRecord(
                contrast_id=cid,
                accession=acc,
                stratum=st,
                assay_type="bulk_rna_seq",
                cell_line=cl,
                perturbation=pert,
                perturbation_type=ptype,
                dose="1 uM",
                timepoint="24 h",
                n_ctrl=3,
                n_pert=3,
                ready_for_deseq2=True,
                de_method="pydeseq2",
                sign_flipped=False,
                in_original_plan=True,
                bonus_unseen_lusc=False,
                ctrl_log1p_cp10k=ctrl,
                ctrl_log2_cpm=ctrl * 1.5,
                pert_log2_cpm=ctrl * 1.5 + delta,
                delta_lfc=delta,
                padj=np.full(n_genes, 0.01, dtype=np.float32),
                mapped_genes=n_genes,
                gene_coverage_frac=1.0,
                split_half_r=0.88,
                n_degs_fdr05=n_genes,
                n_degs_fdr05_lfc05=10,
                pca_separable=True,
                gate2_pass=True,
                gate2_reason="pass",
            )
        )
    return Tier2LUSCBundle(genes=genes, contrasts=contrasts)


def _make_synthetic_tier1_bundle(n_drugs: int = 15, n_genes: int = 32) -> TahoeSW900SmokeBundle:
    rng = np.random.default_rng(7)
    genes = [f"G{i}" for i in range(n_genes)]
    smiles = [f"{'C' * (i + 2)}O" for i in range(n_drugs)]
    ctrl = rng.uniform(0.5, 3.0, size=(n_drugs, n_genes)).astype(np.float32)
    shared = rng.normal(0.0, 1.0, size=n_genes).astype(np.float32)
    deltas = (0.8 * shared[None, :] + rng.normal(0.0, 0.2, size=(n_drugs, n_genes))).astype(np.float32)
    pert = np.maximum(0.0, ctrl + deltas).astype(np.float32)
    return TahoeSW900SmokeBundle(
        genes=genes,
        drug_names=[f"Drug_{i}" for i in range(n_drugs)],
        plates=["plate3"] * n_drugs,
        smiles=smiles,
        concentrations_um=[5.0] * n_drugs,
        ctrl_expr=ctrl,
        pert_expr=pert,
        effect_l2=np.linalg.norm(deltas, axis=1).astype(np.float32),
        n_pert_cells=np.full(n_drugs, 300, dtype=np.int64),
        n_ctrl_cells=np.full(n_drugs, 1000, dtype=np.int64),
        split_half_r=np.full(n_drugs, 0.85, dtype=np.float32),
    )


def test_b1_zero_delta_and_b2_mean_shift_leakage_free():
    bundle = _make_synthetic_tier2_bundle()
    zero = predict_zero_delta(len(bundle.contrasts), len(bundle.genes))
    assert zero.shape == (len(bundle.contrasts), len(bundle.genes))
    assert np.all(zero == 0.0)

    pretrained = predict_pretrained_mean_shift(
        bundle.ctrl_log2_cpm_matrix(),
        bundle.genes,
        {g: 0.2 for g in bundle.genes},
    )
    assert pretrained.shape == zero.shape
    assert np.allclose(pretrained, 0.2, atol=1e-5)

    # Verify exact LOSO & LOCO exclusion: hold out study/line -> predicted delta equals exact train-only mean
    loso = run_tier2_mean_shift_cv(bundle, cv_scheme="loso")
    loco = run_tier2_mean_shift_cv(bundle, cv_scheme="loco", also_exclude_same_study=True)
    assert np.all(loso["covered_mask"])
    assert np.all(loco["covered_mask"])

    true_deltas = bundle.delta_lfc_matrix()
    for fold in loso["folds"]:
        expected = np.mean(true_deltas[fold.train_idx], axis=0)
        assert np.allclose(loso["pred_deltas"][fold.test_idx], expected[None, :], atol=1e-6)
    for fold in loco["folds"]:
        # Verify both cell-line AND shared-study exclusion (e.g. GSE283955 H1703 vs H2170!)
        test_studies = {bundle.contrasts[int(i)].accession for i in fold.test_idx}
        train_studies = {bundle.contrasts[int(i)].accession for i in fold.train_idx}
        test_lines = {bundle.contrasts[int(i)].cell_line for i in fold.test_idx}
        train_lines = {bundle.contrasts[int(i)].cell_line for i in fold.train_idx}
        assert test_studies.isdisjoint(train_studies)
        assert test_lines.isdisjoint(train_lines)


def test_residual_mlp_architecture_and_strict_zero_leakage_loso_loco_and_tier1():
    model = ResidualMLP(n_genes=32, pert_dim=64, hidden_dim=1024)
    linears = [m for m in model.modules() if isinstance(m, type(model.net[0]))]
    assert [(layer.in_features, layer.out_features) for layer in linears] == [
        (96, 1024),
        (1024, 1024),
        (1024, 32),
    ]

    # Tier 1 5-fold drug-disjoint CV
    t1 = _make_synthetic_tier1_bundle()
    t1_cfg = ResidualMLPConfig(hidden_dim=64, max_epochs=15, early_stopping_patience=5, device="cpu")
    t1_res = run_residual_mlp_tier1_cv(t1, pert_dim=64, n_splits=5, config=t1_cfg)
    assert t1_res["pred_deltas"].shape == (15, 32)
    mean_r = float(
        np.mean([pearson_delta(t1_res["pred_deltas"][i], t1_res["true_deltas"][i]) for i in range(15)])
    )
    assert mean_r > 0.70

    # Tier 2 LOSO & LOCO strict zero-leakage assertions
    t2 = _make_synthetic_tier2_bundle()
    t2_cfg = ResidualMLPConfig(hidden_dim=64, max_epochs=10, early_stopping_patience=3, device="cpu")
    res_loso = run_residual_mlp_tier2_cv(t2, cv_scheme="loso", pert_dim=64, config=t2_cfg)
    res_loco = run_residual_mlp_tier2_cv(
        t2, cv_scheme="loco", pert_dim=64, also_exclude_same_study=True, config=t2_cfg
    )
    assert np.all(res_loso["covered_mask"])
    assert np.all(res_loco["covered_mask"])
    for log in res_loso["fold_logs"]:
        assert set(log["train_studies"]).isdisjoint(set(log["test_studies"]))
    for log in res_loco["fold_logs"]:
        assert set(log["train_cell_lines"]).isdisjoint(set(log["test_cell_lines"]))
        assert set(log["train_studies"]).isdisjoint(set(log["test_studies"]))


def test_cv_splitter_rejects_leakage_and_quarantined_contrasts():
    t2 = _make_synthetic_tier2_bundle()
    loso_folds = make_tier2_loso_folds(t2.contrasts)
    loco_folds = make_tier2_loco_folds(t2.contrasts, also_exclude_same_study=True)
    assert len(loso_folds) == 5
    assert len(loco_folds) == 5

    # Inject a quarantined contrast and confirm refusal
    q_rec = t2.contrasts[0]
    bad = Tier2ContrastRecord(**{**q_rec.__dict__, "accession": "GSE92742", "stratum": "audit_arm_l1000_cross_assay"})
    with pytest.raises(ValueError, match="Quarantined"):
        make_tier2_loso_folds(t2.contrasts + [bad])
    with pytest.raises(ValueError, match="Quarantined"):
        make_tier2_loco_folds(t2.contrasts + [bad])

    # Explicit leakage check raises AssertionError when corrupted
    f0 = loso_folds[0]
    leaked = type(f0)(
        fold_id="corrupt",
        scheme="loso",
        train_idx=np.append(f0.train_idx, f0.test_idx[0]),
        test_idx=f0.test_idx,
        held_out_groups=f0.held_out_groups,
    )
    with pytest.raises(AssertionError, match="overlapping sample indices"):
        verify_fold_zero_leakage(leaked)

    t1_folds = make_tier1_drug_disjoint_folds(["A", "A", "B", "C", "D", "E"], n_splits=3)
    for f in t1_folds:
        verify_fold_zero_leakage(f, drugs=["A", "A", "B", "C", "D", "E"], check_drug=True)


def test_b4_rhaister_als_exact_decomposition_and_cv():
    rng = np.random.default_rng(42)
    n_genes = 24
    mu_true = rng.normal(0.0, 0.5, size=n_genes)
    u_true = {f"drug{t}": rng.normal(0.0, 1.0, size=n_genes) for t in range(4)}
    v_true = {f"line{c}": rng.normal(0.0, 0.8, size=n_genes) for c in range(3)}

    cells, perts, ys = [], [], []
    for c in v_true:
        for t in u_true:
            cells.append(c)
            perts.append(t)
            ys.append(mu_true + u_true[t] + v_true[c])
    y_mat = np.stack(ys, axis=0).astype(np.float32)

    model = RhaisterModel(RhaisterConfig(lambda_pert=1e-4, lambda_cell=1e-4, max_als_iters=50)).fit(
        deltas=y_mat, cell_lines=cells, perturbations=perts
    )
    recon = model.predict(cells, perts)
    assert np.allclose(recon, y_mat, atol=1e-3)

    # Tier 1 & Tier 2 CV + HCC15 audit CV
    t1 = _make_synthetic_tier1_bundle()
    rh_t1 = run_rhaister_tier1_cv(t1, pert_dim=64, n_splits=5)
    assert rh_t1["pred_deltas"].shape == (15, 32)

    t2 = _make_synthetic_tier2_bundle()
    rh_t2 = run_rhaister_tier2_cv(t2, cv_scheme="loso", pert_dim=64)
    assert rh_t2["pred_deltas"].shape == (len(t2.contrasts), 32)
    assert np.all(rh_t2["covered_mask"])

    l1k = L1000HCC15AuditBundle(
        genes=[f"G{i}" for i in range(16)],
        sig_ids=[f"S{i}" for i in range(6)],
        pert_ids=[f"P{i}" for i in range(6)],
        pert_inames=[f"Drug{i}" for i in range(6)],
        pert_doses=["10 uM"] * 6,
        pert_times=["6 h"] * 6,
        ctl_vehicle_sig_ids=["C1"],
        modz_matrix=rng.normal(0, 1, size=(6, 16)).astype(np.float32),
        landmark_mask=np.ones(16, dtype=bool),
        measured_mask=np.ones(16, dtype=bool),
        n_landmark_mapped=16,
        n_total_mapped=16,
        quarantined_audit_arm=True,
    )
    rh_audit = run_rhaister_hcc15_audit_cv(l1k, pert_embeddings=rng.normal(0, 1, size=(6, 32)).astype(np.float32), n_splits=3)
    assert rh_audit["quarantined_audit_arm"] is True
    assert rh_audit["pred_deltas"].shape == (6, 16)


def test_b5_lincs_cmap_exact_tanimoto_and_combo():
    genes = [f"G{i}" for i in range(10)]
    sigs = np.array(
        [
            np.full(10, 2.0, dtype=np.float32),  # Palbociclib
            np.full(10, -2.0, dtype=np.float32),  # Trametinib
            np.full(10, 1.0, dtype=np.float32),  # Analog close to ethanol
        ]
    )
    cmap = LINCSCMapBaseline(
        genes=genes,
        compound_names=["Palbociclib", "Trametinib", "EthanolAnalog"],
        signatures=sigs,
        smiles=["CC1=C(C(=O)N(C2=NC(=NC=C12)NC3=NC=C(C=C3)N4CCNCC4)C5CCCC5)C(=O)C", "CCN(CC)CC", "CCCO"],
        top_k=2,
        fp_bits=512,
    )

    # Exact match
    r_exact = cmap.predict_query("Palbociclib")
    assert r_exact.match_type == "exact_name"
    assert r_exact.mean_tanimoto == 1.0
    assert np.allclose(r_exact.pred_delta, 2.0)

    # Exclude-self switches to Tanimoto neighbor consensus
    r_excl = cmap.predict_query("Palbociclib", exclude_self_compound=True)
    assert r_excl.match_type.startswith("tanimoto_top")
    assert "Palbociclib" not in r_excl.neighbor_compounds

    # Unseen chemical neighbor query
    r_unseen = cmap.predict_query("PropanolLike", smiles="CCCCO")
    assert r_unseen.match_type.startswith("tanimoto_top")
    assert r_unseen.neighbor_compounds[0] == "EthanolAnalog"

    # Combo averages component signatures
    r_combo = cmap.predict_query("Palbociclib + Trametinib", perturbation_type="drug_combo")
    assert r_combo.match_type.startswith("combo_")
    assert np.allclose(r_combo.pred_delta, 0.0, atol=1e-5)

    # Non-chemical perturbation returns clean zero vector
    r_gen = cmap.predict_query("NFE2L2", perturbation_type="gene_knockdown")
    assert r_gen.match_type == "not_applicable_non_chemical"
    assert np.all(r_gen.pred_delta == 0.0)

    # Tanimoto batch sanity
    q = np.array([1, 1, 0, 0], dtype=np.float32)
    refs = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 1]], dtype=np.float32)
    sims = tanimoto_similarity_batch(q, refs)
    assert np.allclose(sims, [1.0, 1.0 / 3.0, 0.0])


def test_b5_lincs_cmap_fails_loud_on_empty_bundle_and_stale_zeros():
    empty_bundle = L1000HCC15AuditBundle(
        genes=["G0", "G1"],
        sig_ids=[],
        pert_ids=[],
        pert_inames=[],
        pert_doses=[],
        pert_times=[],
        ctl_vehicle_sig_ids=["C1"],
        modz_matrix=np.zeros((0, 2), dtype=np.float32),
        landmark_mask=np.array([True, True]),
        measured_mask=np.array([True, True]),
        n_landmark_mapped=2,
        n_total_mapped=2,
        quarantined_audit_arm=True,
    )
    with pytest.raises(ValueError, match="empty L1000HCC15AuditBundle"):
        LINCSCMapBaseline.from_l1000_hcc15_bundle(empty_bundle)

    # Stale all-zero B5 rows across chemical strata fail loudly
    stale_rows = [
        {"method": "B5_lincs_cmap", "stratum": "in_vitro_chemical", "pearson_delta": 0.0, "top50_dir_match": 0.0},
        {"method": "B5_lincs_cmap", "stratum": "genetic_kd_ko", "pearson_delta": 0.0, "top50_dir_match": 0.0},
    ]
    with pytest.raises(RuntimeError, match="degenerate all-zero"):
        validate_b5_not_stale_zeros(stale_rows)

    # Real non-zero chemical B5 rows pass even when genetic strata remain zero
    valid_rows = [
        {"method": "B5_lincs_cmap", "stratum": "in_vitro_chemical", "pearson_delta": 0.14, "top50_dir_match": 0.56},
        {"method": "B5_lincs_cmap", "stratum": "genetic_kd_ko", "pearson_delta": 0.0, "top50_dir_match": 0.0},
    ]
    validate_b5_not_stale_zeros(valid_rows, require_present=True)

    # Absent B5 rows: silent when require_present=False, raises ValueError when require_present=True
    no_b5_rows = [
        {"method": "B1_zero_delta", "stratum": "in_vitro_chemical", "pearson_delta": 0.0, "top50_dir_match": 0.0},
    ]
    validate_b5_not_stale_zeros(no_b5_rows, require_present=False)
    with pytest.raises(ValueError, match="found 0 rows"):
        validate_b5_not_stale_zeros(no_b5_rows, require_present=True)
