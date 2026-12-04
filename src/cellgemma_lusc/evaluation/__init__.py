"""Perturbation prediction evaluation metrics and Gate 1 parity checks."""

from cellgemma_lusc.evaluation.metrics import (
    Gate1Result,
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

__all__ = [
    "Gate1Result",
    "compute_truncation_diagnostics",
    "de_spearman_lfc",
    "directional_match",
    "evaluate_gate1",
    "evaluate_perturbation_predictions",
    "pearson_delta",
    "replicate_consistency_zscore",
    "summarize_tier1_evaluation",
    "top_k_deg_r2",
    "win_rate",
]
