"""Unit tests for evaluation metrics and Week 1 Gate 1 Go/No-Go evaluator."""

import numpy as np

from cellgemma_lusc.evaluation.metrics import (
    de_spearman_lfc,
    directional_match,
    evaluate_gate1,
    evaluate_perturbation_predictions,
    pearson_delta,
    replicate_consistency_zscore,
    top_k_deg_r2,
    win_rate,
)


def test_core_metrics_perfect_and_anti_correlated():
    true = np.linspace(-2.0, 2.0, 100)
    assert np.isclose(pearson_delta(true, true), 1.0)
    assert np.isclose(pearson_delta(-true, true), -1.0)
    assert np.isclose(top_k_deg_r2(true, true, k=20), 1.0)
    assert np.isclose(de_spearman_lfc(true, true, k=20), 1.0)
    assert np.isclose(directional_match(true, true, k=20), 1.0)
    assert np.isclose(directional_match(-true, true, k=20), 0.0)


def test_win_rate_and_replicate_consistency():
    wins, total, frac = win_rate([0.8, 0.7, 0.5, 0.9], [0.6, 0.6, 0.6, 0.6])
    assert (wins, total, frac) == (3, 4, 0.75)

    rng = np.random.default_rng(1)
    base = rng.normal(size=200)
    repeats = np.stack([base + rng.normal(scale=0.1, size=200) for _ in range(5)], axis=0)
    stats = replicate_consistency_zscore(repeats)
    assert stats["mean_pairwise_r"] > 0.95
    assert stats["z_score"] > 10.0


def test_gate1_pass_and_fail_conditions():
    vllm = [0.72] * 20
    hf = [0.715] * 20
    ms = [0.55] * 18 + [0.75, 0.75]  # 18/20 wins (90%)

    res_pass = evaluate_gate1(
        vllm, hf, ms, mean_latency_s=1.8, median_latency_s=1.5, split_half_r=[0.85] * 20
    )
    assert res_pass.passed is True
    assert res_pass.median_latency_s == 1.5
    assert np.isclose(res_pass.mean_split_half_r, 0.85)
    summary = res_pass.format_summary()
    assert "PASS" in summary
    assert "Median latency" in summary
    assert "Mean split-half ceiling" in summary

    # Parity violation (> 0.015) triggers FAIL
    res_fail_parity = evaluate_gate1(vllm, [0.68] * 20, ms, mean_latency_s=1.8)
    assert res_fail_parity.passed is False
    assert res_fail_parity.checks["vllm_hf_parity"] is False

    # Latency violation (> 2.5s) triggers FAIL
    res_fail_lat = evaluate_gate1(vllm, hf, ms, mean_latency_s=3.1)
    assert res_fail_lat.passed is False
    assert res_fail_lat.checks["max_latency"] is False

    # Per-perturbation batch evaluation
    true_mat = np.array([[1.0, -1.0, 0.5, -0.5], [2.0, -2.0, 0.1, -0.1]])
    pred_mat = true_mat * 0.95
    ms_mat = np.array([[0.1, 0.2, 0.1, 0.2], [0.1, 0.2, 0.1, 0.2]])
    rows = evaluate_perturbation_predictions(
        ["Drug1", "Drug2"], pred_mat, true_mat, ms_mat, top_k_deg=4, split_half_r=[0.88, 0.91]
    )
    assert len(rows) == 2
    assert all(r["beats_mean_shift"] for r in rows)
    assert rows[0]["split_half_r"] == 0.88
