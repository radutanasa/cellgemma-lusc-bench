"""Unit tests for Paper #3 §3.2 evaluation metrics, GSEA fallback, bootstrap CIs, and Wilcoxon FDR."""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from cellgemma_lusc.evaluation.benchmark_eval import (
    GSEAPrerankCache,
    benjamini_hochberg_adjust,
    binary_pr_auc,
    binary_roc_auc,
    bootstrap_mean_ci,
    clear_gsea_caches,
    cliffs_delta,
    compute_pathway_gsea_metrics,
    evaluate_method_contrasts,
    evaluate_single_contrast,
    jaccard_overlap_at_n,
    ols_lfc_calibration,
    paired_method_comparisons,
    paired_wilcoxon_test,
    summarize_benchmark_by_stratum,
)


def test_single_contrast_all_metric_families_perfect_and_zero():
    rng = np.random.default_rng(42)
    n_genes = 250
    genes = [f"G{i}" for i in range(n_genes)]
    true_delta = rng.normal(0.0, 0.2, size=n_genes).astype(np.float32)
    padj = np.full(n_genes, 0.6, dtype=np.float32)

    # Plant 30 strong DEGs (15 up, 15 down)
    true_delta[:15] = np.linspace(1.5, 4.0, 15)
    true_delta[15:30] = -np.linspace(1.5, 4.0, 15)
    padj[:30] = 0.001

    # 1. Exact prediction
    m_perf = evaluate_single_contrast(
        pred_delta=true_delta,
        true_delta=true_delta,
        padj=padj,
        split_half_r=0.80,
        genes=genes,
    )
    assert m_perf["pearson_delta"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["normalized_recovery"] == pytest.approx(1.25, abs=1e-6)
    assert m_perf["top20_deg_r2"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["top50_deg_r2"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["top100_deg_r2"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["de_spearman_lfc"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["top50_dir_match"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["deg_dir_match"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["roc_auc"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["pr_auc"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["overlap@50"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["overlap@100"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["overlap@200"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["calibration_slope"] == pytest.approx(1.0, abs=1e-5)
    assert m_perf["calibration_intercept"] == pytest.approx(0.0, abs=1e-5)
    assert m_perf["deg_mae"] == pytest.approx(0.0, abs=1e-6)
    assert m_perf["deg_rmse"] == pytest.approx(0.0, abs=1e-6)
    assert m_perf["overprediction_rate"] == pytest.approx(0.0, abs=1e-6)

    # 2. 2x over-scaled prediction -> calibration_slope = 0.5, overprediction_rate = 1.0
    m_over = evaluate_single_contrast(
        pred_delta=2.0 * true_delta,
        true_delta=true_delta,
        padj=padj,
        split_half_r=0.80,
    )
    assert m_over["calibration_slope"] == pytest.approx(0.5, abs=1e-5)
    assert m_over["overprediction_rate"] == pytest.approx(1.0, abs=1e-6)
    assert m_over["deg_mae"] > 1.0

    # 3. Zero-Delta prediction -> overlap@N == 0.0, slope is nan
    m_zero = evaluate_single_contrast(
        pred_delta=np.zeros_like(true_delta),
        true_delta=true_delta,
        padj=padj,
    )
    assert m_zero["pearson_delta"] == 0.0
    assert m_zero["overlap@50"] == 0.0
    assert m_zero["overlap@100"] == 0.0
    assert m_zero["overlap@200"] == 0.0
    assert np.isnan(m_zero["calibration_slope"])


def test_ranking_and_calibration_primitives():
    y_true = np.array([1, 1, 0, 0, 0], dtype=bool)
    y_score = np.array([0.9, 0.8, 0.4, 0.2, 0.1])
    assert binary_roc_auc(y_true, y_score) == pytest.approx(1.0)
    assert binary_pr_auc(y_true, y_score) == pytest.approx(1.0)
    assert binary_roc_auc(y_true, -y_score) == pytest.approx(0.0)

    # Ties
    assert binary_roc_auc(y_true, np.ones(5)) == pytest.approx(0.5)

    p = np.array([1.0, 2.0, 3.0, 4.0])
    t = 0.5 + 2.0 * p
    slope, intercept = ols_lfc_calibration(p, t)
    assert slope == pytest.approx(2.0)
    assert intercept == pytest.approx(0.5)

    assert jaccard_overlap_at_n(np.array([5, 4, 0, 0]), np.array([5, 4, 3, 2]), 2) == pytest.approx(1.0)


def test_pathway_gsea_numpy_fallback_and_unavailable():
    genes = [f"G{i}" for i in range(100)]
    true_delta = np.linspace(3.0, -3.0, 100)
    pred_delta = true_delta + np.random.default_rng(1).normal(0, 0.2, 100)

    hallmark = {
        f"HALLMARK_P{k}": genes[k * 10 : k * 10 + 10]
        for k in range(10)
    }
    reactome = {
        f"REACTOME_R{k}": genes[k * 8 : k * 8 + 8]
        for k in range(10)
    }

    res = compute_pathway_gsea_metrics(
        genes=genes,
        pred_delta=pred_delta,
        true_delta=true_delta,
        hallmark_gene_sets=hallmark,
        reactome_gene_sets=reactome,
        prefer_gseapy=False,
    )
    assert res["hallmark_gsea_backend"] == "numpy_weighted_ks_fallback"
    assert res["reactome_gsea_backend"] == "numpy_weighted_ks_fallback"
    assert res["hallmark_nes_pearson"] > 0.90
    assert res["hallmark_nes_spearman"] > 0.90
    assert res["hallmark_top10_jaccard"] == pytest.approx(1.0)
    assert res["reactome_nes_pearson"] > 0.90

    # When gseapy is absent and a library name string is passed, gracefully returns unavailable/nan
    res_unavail = compute_pathway_gsea_metrics(
        genes=genes,
        pred_delta=pred_delta,
        true_delta=true_delta,
        hallmark_gene_sets="MSigDB_Hallmark_2020",
        prefer_gseapy=False,
    )
    assert res_unavail["hallmark_gsea_backend"] == "unavailable"
    assert np.isnan(res_unavail["hallmark_nes_pearson"])


def test_bootstrap_wilcoxon_bh_cliffs_and_quarantine_isolation():
    rng = np.random.default_rng(99)
    n_genes = 60
    genes = [f"G{i}" for i in range(n_genes)]

    # 8 contrasts: 4 in_vitro_chemical, 1 cytokine_exploratory, 1 bonus_unseen_lusc, 2 quarantined_audit_arm
    cids = ["C1", "C2", "C3", "C4", "C_CYTO", "C_BONUS", "Q_HCC15_1", "Q_HCC15_2"]
    strata = [
        "in_vitro_chemical",
        "in_vitro_chemical",
        "in_vitro_chemical",
        "in_vitro_chemical",
        "cytokine_exploratory",
        "bonus_unseen_lusc",
        "quarantined_audit_arm",
        "quarantined_audit_arm",
    ]
    unseen = [True, True, True, True, True, True, False, False]

    trues = rng.normal(0.0, 1.0, size=(8, n_genes)).astype(np.float32)
    padj = np.full((8, n_genes), 0.01, dtype=np.float32)
    # Model A is strong on unseen, weak on quarantined
    preds_a = trues * 0.9 + rng.normal(0.0, 0.15, size=(8, n_genes)).astype(np.float32)
    preds_a[6:] = -trues[6:]  # Deliberately opposite sign on quarantined arm!
    # Model B is weak on unseen, strong on quarantined
    preds_b = trues * 0.2 + rng.normal(0.0, 0.8, size=(8, n_genes)).astype(np.float32)
    preds_b[6:] = trues[6:]

    rows = []
    rows.extend(
        evaluate_method_contrasts(
            method_name="ModelA",
            contrast_ids=cids,
            pred_deltas=preds_a,
            true_deltas=trues,
            strata=strata,
            padj=padj,
            is_unseen_cell_line=unseen,
            genes=genes,
        )
    )
    rows.extend(
        evaluate_method_contrasts(
            method_name="ModelB",
            contrast_ids=cids,
            pred_deltas=preds_b,
            true_deltas=trues,
            strata=strata,
            padj=padj,
            is_unseen_cell_line=unseen,
            genes=genes,
        )
    )

    summary = summarize_benchmark_by_stratum(rows, n_boot=1000, seed=42)
    by_key = {(r["method"], r["stratum"]): r for r in summary}

    # Verify quarantine isolation: ModelA overall_unseen_primary has n=4 (NOT 8!) and high r (>0.85)
    a_primary = by_key[("ModelA", "overall_unseen_primary")]
    assert a_primary["n_contrasts"] == 4
    assert a_primary["quarantined_audit_arm"] is False
    assert a_primary["pearson_delta_mean"] > 0.85
    assert a_primary["pearson_delta_ci_low"] <= a_primary["pearson_delta_mean"] <= a_primary["pearson_delta_ci_high"]

    # overall_unseen_all includes exploratory + bonus (n=6), NEVER quarantined (2)
    a_all = by_key[("ModelA", "overall_unseen_all")]
    assert a_all["n_contrasts"] == 6
    assert a_all["quarantined_audit_arm"] is False

    # Exploratory and bonus flags preserved
    assert by_key[("ModelA", "cytokine_exploratory")]["is_exploratory"] is True
    assert by_key[("ModelA", "bonus_unseen_lusc")]["is_bonus"] is True
    assert by_key[("ModelA", "quarantined_audit_arm")]["quarantined_audit_arm"] is True
    assert by_key[("ModelA", "quarantined_audit_arm")]["pearson_delta_mean"] < -0.9

    # Paired stats: Wilcoxon, BH-FDR, Cliff's delta, win-rate
    paired = paired_method_comparisons(
        rows,
        reference_method="ModelA",
        comparator_methods=["ModelB"],
        metrics=("pearson_delta", "top50_deg_r2"),
        n_boot=1000,
        seed=42,
    )
    p_by_key = {(r["stratum"], r["metric"]): r for r in paired}
    prim_r = p_by_key[("overall_unseen_primary", "pearson_delta")]
    assert prim_r["n_pairs"] == 4
    assert prim_r["wins"] == 4
    assert prim_r["win_fraction"] == "4/4"
    assert prim_r["cliffs_delta"] == pytest.approx(1.0)
    assert np.isfinite(prim_r["p_adj"]) and 0.0 <= prim_r["p_adj"] <= 1.0

    # Primitive checks
    ci = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=2000, seed=42)
    assert ci["mean"] == pytest.approx(3.0)
    assert ci["ci_low"] < 3.0 < ci["ci_high"]
    stat, pval = paired_wilcoxon_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert stat == 0.0 and pval == 1.0
    assert cliffs_delta([5, 6, 7], [1, 2, 3]) == pytest.approx(1.0)
    adj = benjamini_hochberg_adjust([0.01, 0.04, np.nan, 0.50])
    assert adj[0] <= adj[1] <= adj[3] and np.isnan(adj[2])


def test_gsea_library_cache_nes_reuse_and_constant_zero_short_circuit(monkeypatch):
    """Verify Enrichr library caching, exact-content NES reuse, and zero-pred short-circuit."""
    clear_gsea_caches()
    genes = [f"G{i}" for i in range(80)]
    mock_libraries = {
        "MSigDB_Hallmark_2020": {f"H{k}": genes[k * 8 : k * 8 + 8] for k in range(5)},
        "Reactome_2022": {f"R{k}": genes[k * 8 : k * 8 + 8] for k in range(5)},
    }
    counters = {"get_library": 0, "prerank": 0, "received_dicts": 0}

    fake_gp = types.ModuleType("gseapy")

    def _fake_get_library(name: str, organism: str = "Human"):
        counters["get_library"] += 1
        return {k: list(v) for k, v in mock_libraries[name].items()}

    def _fake_prerank(
        rnk,
        gene_sets,
        min_size=5,
        max_size=500,
        permutation_num=100,
        outdir=None,
        seed=42,
        verbose=False,
        threads=4,
    ):
        counters["prerank"] += 1
        assert isinstance(gene_sets, dict), "Expected pre-resolved gene_sets dict, not raw string"
        counters["received_dicts"] += 1
        rows = []
        for term, members in gene_sets.items():
            sub = rnk.loc[[m for m in members if m in rnk.index]]
            rows.append({"Term": term, "NES": float(sub.mean()) if len(sub) else 0.0})
        return types.SimpleNamespace(res2d=pd.DataFrame(rows))

    fake_gp.get_library = _fake_get_library
    fake_gp.prerank = _fake_prerank
    monkeypatch.setitem(sys.modules, "gseapy", fake_gp)

    rng = np.random.default_rng(7)
    trues = rng.normal(0.0, 1.0, size=(3, 80)).astype(np.float32)
    cids = ["C1", "C2", "C3"]
    strata = ["in_vitro_chemical"] * 3

    cache = GSEAPrerankCache()

    # 1. Constant-zero method (B1_zero_delta): 0 prerank calls (must NOT run true_delta GSEA!)
    rows_zero = evaluate_method_contrasts(
        method_name="B1_zero_delta",
        contrast_ids=cids,
        pred_deltas=np.zeros_like(trues),
        true_deltas=trues,
        strata=strata,
        genes=genes,
        hallmark_gene_sets="MSigDB_Hallmark_2020",
        reactome_gene_sets="Reactome_2022",
        gsea_cache=cache,
    )
    assert counters["prerank"] == 0
    assert counters["get_library"] == 0
    assert all(r["hallmark_gsea_backend"] == "constant_vector" for r in rows_zero)
    assert all(np.isnan(r["hallmark_nes_pearson"]) for r in rows_zero)

    # 2. Method with identical pred_delta across all 3 contrasts (like fold-constant Mean-Shift):
    #    1 unique pred + 3 unique trues = 4 vectors * 2 libs = 8 prerank calls (instead of 12)
    shared_pred = rng.normal(0.0, 1.0, size=80).astype(np.float32)
    preds_shared = np.stack([shared_pred, shared_pred, shared_pred], axis=0)
    rows_m1 = evaluate_method_contrasts(
        method_name="B2_shared",
        contrast_ids=cids,
        pred_deltas=preds_shared,
        true_deltas=trues,
        strata=strata,
        genes=genes,
        hallmark_gene_sets="MSigDB_Hallmark_2020",
        reactome_gene_sets="Reactome_2022",
        gsea_cache=cache,
    )
    assert counters["get_library"] == 2  # Hallmark once + Reactome once
    assert counters["prerank"] == 8  # (1 unique pred + 3 unique trues) * 2 libs
    assert counters["received_dicts"] == 8

    # 3. Second method with 3 new pred_deltas sharing the same 3 true_deltas:
    #    Only 3 new preds * 2 libs = 6 additional prerank calls (true_deltas 100% cached!)
    preds_m2 = (trues * 0.8 + rng.normal(0.0, 0.1, size=trues.shape)).astype(np.float32)
    rows_m2_cached = evaluate_method_contrasts(
        method_name="M2",
        contrast_ids=cids,
        pred_deltas=preds_m2,
        true_deltas=trues,
        strata=strata,
        genes=genes,
        hallmark_gene_sets="MSigDB_Hallmark_2020",
        reactome_gene_sets="Reactome_2022",
        gsea_cache=cache,
    )
    assert counters["get_library"] == 2  # Still 2!
    assert counters["prerank"] == 14  # 8 + 6
    stats = cache.stats()
    assert stats["cached_libraries"] == 2
    assert stats["hits"] >= 10  # 4 pred repeats + 6 true repeats
    assert stats["skipped_constant"] == 6  # 3 contrasts * 2 libs for B1_zero_delta

    # 4. Exact numerical equivalence vs completely fresh uncached evaluation
    clear_gsea_caches()
    rows_m2_fresh = evaluate_method_contrasts(
        method_name="M2",
        contrast_ids=cids,
        pred_deltas=preds_m2,
        true_deltas=trues,
        strata=strata,
        genes=genes,
        hallmark_gene_sets="MSigDB_Hallmark_2020",
        reactome_gene_sets="Reactome_2022",
        gsea_cache=GSEAPrerankCache(),
    )
    for r_c, r_f in zip(rows_m2_cached, rows_m2_fresh):
        assert r_c["hallmark_nes_pearson"] == pytest.approx(r_f["hallmark_nes_pearson"], abs=1e-12)
        assert r_c["reactome_nes_pearson"] == pytest.approx(r_f["reactome_nes_pearson"], abs=1e-12)
        assert r_c["hallmark_top10_jaccard"] == pytest.approx(r_f["hallmark_top10_jaccard"], abs=1e-12)
        assert r_c["reactome_top10_jaccard"] == pytest.approx(r_f["reactome_top10_jaccard"], abs=1e-12)
    assert rows_m1[0]["hallmark_gsea_backend"] == "gseapy"
    clear_gsea_caches()
