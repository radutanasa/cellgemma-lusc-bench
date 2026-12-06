"""Unit tests for evaluation metrics and Tier 1 Gate 1 Go/No-Go evaluator."""

import numpy as np

from cellgemma_lusc.evaluation.metrics import (
    compute_truncation_diagnostics,
    de_spearman_lfc,
    directional_match,
    evaluate_gate1,
    evaluate_perturbation_predictions,
    pearson_delta,
    replicate_consistency_zscore,
    summarize_tier1_evaluation,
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


def test_truncation_diagnostics_and_tier1_summary():
    true_a = np.array([2.0, -2.0, 1.5, -1.5, 0.5, -0.5], dtype=np.float64)
    true_b = np.array([-1.0, 2.0, -0.5, 1.5, -2.0, 1.0], dtype=np.float64)
    true_c = np.array([1.0, 1.0, -1.0, -1.0, 0.5, -0.5], dtype=np.float64)

    # Drug A: 4 clean repeats matching true_a + 1 truncated straggler at 8192 with corrupted signs
    straggler_a = np.array([-4.0, 3.5, 4.0, 4.0, -3.5, 3.0], dtype=np.float64)
    reps_a = np.stack([true_a * 0.9, true_a * 1.1, true_a, true_a * 0.95, straggler_a], axis=0)
    toks_a = [1800, 2100, 1950, 2050, 8192]
    trunc_a = [False, False, False, False, True]

    # Drug B: 0 truncated repeats
    reps_b = np.stack([true_b * 0.8, true_b * 0.9, true_b * 1.0], axis=0)
    toks_b = [1400, 1600, 1500]
    trunc_b = [False, False, False]

    # Drug C: ALL repeats truncated -> pearson_delta_no_trunc must be NaN
    reps_c = np.stack([true_c * 0.5, true_c * 0.4], axis=0)
    toks_c = [8192, 8192]
    trunc_c = [True, True]

    diag_a = compute_truncation_diagnostics(reps_a, true_a, toks_a, trunc_a, max_new_tokens=8192)
    assert diag_a["n_truncated"] == 1
    assert diag_a["median_output_tokens"] == 2050.0
    assert diag_a["max_output_tokens"] == 8192
    assert np.isclose(diag_a["pearson_delta_no_trunc"], 1.0)

    diag_c = compute_truncation_diagnostics(reps_c, true_c, toks_c, trunc_c, max_new_tokens=8192)
    assert diag_c["n_truncated"] == 2
    assert np.isnan(diag_c["pearson_delta_no_trunc"])

    pred_mat = np.stack([reps_a.mean(axis=0), reps_b.mean(axis=0), reps_c.mean(axis=0)], axis=0)
    true_mat = np.stack([true_a, true_b, true_c], axis=0)
    ms_mat = np.array(
        [
            [0.2, -0.1, 0.1, -0.2, 0.0, 0.1],
            [-0.2, 0.3, -0.1, 0.2, -0.1, 0.1],
            [0.1, 0.1, -0.1, 0.2, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    rows_base = evaluate_perturbation_predictions(
        ["DrugA", "DrugB", "DrugC"], pred_mat, true_mat, ms_mat, top_k_deg=4
    )
    rows_diag = evaluate_perturbation_predictions(
        ["DrugA", "DrugB", "DrugC"],
        pred_mat,
        true_mat,
        ms_mat,
        top_k_deg=4,
        split_half_r=[0.85, 0.78, 0.72],
        repeat_pred_deltas=[reps_a, reps_b, reps_c],
        generated_tokens_per_item=[toks_a, toks_b, toks_c],
        is_truncated_per_item=[trunc_a, trunc_b, trunc_c],
        max_new_tokens=8192,
        include_zero_delta=True,
    )
    # Primary pearson_delta must be completely unaltered by truncation diagnostics
    for r0, r1 in zip(rows_base, rows_diag):
        assert np.isclose(r0["pearson_delta"], r1["pearson_delta"])
        assert r1["zero_delta_pearson_delta"] == 0.0

    # Drug A's no-trunc score (1.0) strictly exceeds its primary score (contaminated by straggler)
    assert rows_diag[0]["n_truncated"] == 1
    assert rows_diag[0]["pearson_delta_no_trunc"] > rows_diag[0]["pearson_delta"]
    # Drug B has 0 truncations -> no-trunc equals primary
    assert rows_diag[1]["n_truncated"] == 0
    assert np.isclose(rows_diag[1]["pearson_delta_no_trunc"], rows_diag[1]["pearson_delta"])
    # Drug C has all repeats truncated -> NaN
    assert rows_diag[2]["n_truncated"] == 2
    assert np.isnan(rows_diag[2]["pearson_delta_no_trunc"])

    summary = summarize_tier1_evaluation(
        rows_diag, latencies_s=[12.0, 14.0, 16.0], total_repeats=10, top_k_deg=4
    )
    assert summary["n_drugs"] == 3
    assert summary["zero_delta_mean_pearson_delta"] == 0.0
    assert summary["truncation_diagnostics"]["total_truncated_samples"] == 3
    assert summary["truncation_diagnostics"]["drugs_with_any_truncation"] == 2
    assert summary["truncation_diagnostics"]["drugs_with_valid_no_trunc"] == 2
    assert summary["truncation_diagnostics"]["max_output_tokens"] == 8192
    assert np.isclose(summary["mean_latency_s"], 14.0)
    assert np.isclose(summary["median_latency_s"], 14.0)
