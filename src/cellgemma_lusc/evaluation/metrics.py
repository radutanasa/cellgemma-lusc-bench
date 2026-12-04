"""Perturbation evaluation metrics (Pearson Delta, DEG R^2, Spearman LFC, Dir Match, Gate 1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr


@dataclass(frozen=True)
class Gate1Result:
    """Structured Week 1 Gate 1 Go/No-Go verification report."""

    passed: bool
    vllm_mean_pearson_delta: float
    hf_mean_pearson_delta: float
    vllm_hf_abs_diff: float
    mean_shift_pearson_delta: float
    wins_vs_mean_shift: int
    total_drugs: int
    win_rate_fraction: float
    mean_latency_s: float
    checks: dict[str, bool]
    median_latency_s: float | None = None
    mean_split_half_r: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            f"================ GATE 1 VERDICT: {verdict} ================",
            f"vLLM vs HF parity |diff| : {self.vllm_hf_abs_diff:.4f} (check: {self.checks['vllm_hf_parity']})",
            f"vLLM mean Pearson Delta  : {self.vllm_mean_pearson_delta:.4f} (check: {self.checks['min_pearson_delta']})",
            f"HF mean Pearson Delta    : {self.hf_mean_pearson_delta:.4f}",
            f"Mean-Shift Pearson Delta : {self.mean_shift_pearson_delta:.4f}",
        ]
        if self.mean_split_half_r is not None:
            lines.append(f"Mean split-half ceiling  : {self.mean_split_half_r:.4f}")
        lines.extend(
            [
                f"Win rate vs Mean-Shift   : {self.wins_vs_mean_shift}/{self.total_drugs} ({self.win_rate_fraction:.1%}) (check: {self.checks['min_win_rate']})",
                f"Mean latency / gen (s)   : {self.mean_latency_s:.3f}s (check: {self.checks['max_latency']})",
            ]
        )
        if self.median_latency_s is not None:
            lines.append(f"Median latency / gen (s) : {self.median_latency_s:.3f}s")
        lines.append("=========================================================")
        return "\n".join(lines)


def pearson_delta(pred_delta: np.ndarray, true_delta: np.ndarray) -> float:
    """Compute genome-wide Pearson correlation between predicted and observed expression deltas."""
    p = np.asarray(pred_delta, dtype=np.float64).ravel()
    t = np.asarray(true_delta, dtype=np.float64).ravel()
    if p.shape != t.shape or p.size < 2:
        raise ValueError(f"Mismatched or too-short delta vectors: {p.shape} vs {t.shape}.")
    if np.std(p) == 0.0 or np.std(t) == 0.0:
        return 0.0
    val, _ = pearsonr(p, t)
    return float(0.0 if np.isnan(val) else val)


def _select_deg_indices(
    true_delta: np.ndarray,
    k: int = 50,
    deg_indices: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    t = np.asarray(true_delta, dtype=np.float64).ravel()
    if deg_indices is not None:
        return np.asarray(deg_indices, dtype=np.int64)
    k_eff = min(int(k), t.size)
    return np.argsort(-np.abs(t))[:k_eff]


def top_k_deg_r2(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    k: int = 50,
    deg_indices: Sequence[int] | np.ndarray | None = None,
) -> float:
    """Compute coefficient of determination R^2 across the top-K ground-truth DEGs."""
    p = np.asarray(pred_delta, dtype=np.float64).ravel()
    t = np.asarray(true_delta, dtype=np.float64).ravel()
    idx = _select_deg_indices(t, k=k, deg_indices=deg_indices)
    t_sub = t[idx]
    p_sub = p[idx]
    ss_tot = float(np.sum((t_sub - np.mean(t_sub)) ** 2))
    if ss_tot <= 0.0:
        return 0.0
    ss_res = float(np.sum((t_sub - p_sub) ** 2))
    return float(1.0 - ss_res / ss_tot)


def de_spearman_lfc(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    k: int = 50,
    deg_indices: Sequence[int] | np.ndarray | None = None,
) -> float:
    """Compute Spearman rank correlation on ground-truth differentially expressed genes."""
    p = np.asarray(pred_delta, dtype=np.float64).ravel()
    t = np.asarray(true_delta, dtype=np.float64).ravel()
    idx = _select_deg_indices(t, k=k, deg_indices=deg_indices)
    if idx.size < 2:
        return 0.0
    if np.std(p[idx]) == 0.0 or np.std(t[idx]) == 0.0:
        return 0.0
    val, _ = spearmanr(p[idx], t[idx])
    return float(0.0 if np.isnan(val) else val)


def directional_match(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    k: int = 50,
    deg_indices: Sequence[int] | np.ndarray | None = None,
) -> float:
    """Compute sign-agreement fraction P(sign(pred_delta) == sign(true_delta)) on DEGs."""
    p = np.asarray(pred_delta, dtype=np.float64).ravel()
    t = np.asarray(true_delta, dtype=np.float64).ravel()
    idx = _select_deg_indices(t, k=k, deg_indices=deg_indices)
    nonzero = np.abs(t[idx]) > 0.0
    if not np.any(nonzero):
        return 0.0
    idx_nz = idx[nonzero]
    return float(np.mean(np.sign(p[idx_nz]) == np.sign(t[idx_nz])))


def win_rate(
    model_scores: Sequence[float],
    baseline_scores: Sequence[float],
) -> tuple[int, int, float]:
    """Return `(wins, total, fraction)` where `model_scores > baseline_scores`."""
    m = np.asarray(model_scores, dtype=np.float64)
    b = np.asarray(baseline_scores, dtype=np.float64)
    if m.shape != b.shape or m.size == 0:
        raise ValueError("model_scores and baseline_scores must be non-empty with equal length.")
    wins = int(np.sum(m > b))
    total = int(m.size)
    return wins, total, float(wins / total)


def replicate_consistency_zscore(
    repeat_deltas: np.ndarray,
    null_reference_deltas: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute mean pairwise Pearson consistency across M stochastic repeats & Z-score (Eq. M.15).

    If `null_reference_deltas` (shape `(N_null, G)`) is supplied, computes the Z-score
    relative to off-diagonal pairwise correlations of the null reference bank; otherwise
    uses a Fisher-z / zero-centered standard-error approximation across the repeat pairs.
    """
    mat = np.asarray(repeat_deltas, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError(f"repeat_deltas must have shape (M >= 2, G), got {mat.shape}.")

    m = mat.shape[0]
    pair_corrs: list[float] = []
    for i in range(m):
        for j in range(i + 1, m):
            pair_corrs.append(pearson_delta(mat[i], mat[j]))
    mean_r = float(np.mean(pair_corrs))
    std_r = float(np.std(pair_corrs, ddof=1)) if len(pair_corrs) > 1 else 0.0

    if null_reference_deltas is not None:
        null_mat = np.asarray(null_reference_deltas, dtype=np.float64)
        null_corrs: list[float] = []
        n_null = null_mat.shape[0]
        for i in range(n_null):
            for j in range(i + 1, n_null):
                null_corrs.append(pearson_delta(null_mat[i], null_mat[j]))
        null_mean = float(np.mean(null_corrs)) if null_corrs else 0.0
        null_std = float(np.std(null_corrs, ddof=1)) if len(null_corrs) > 1 else 1e-6
        z_score = float((mean_r - null_mean) / max(null_std, 1e-6))
    else:
        g = mat.shape[1]
        se = 1.0 / max(np.sqrt(max(g - 3, 1)), 1.0)
        z_score = float(mean_r / se)

    return {
        "mean_pairwise_r": mean_r,
        "std_pairwise_r": std_r,
        "z_score": z_score,
        "n_pairs": float(len(pair_corrs)),
    }


def compute_truncation_diagnostics(
    repeat_pred_deltas: np.ndarray,
    true_delta: np.ndarray,
    generated_tokens: Sequence[int] | None = None,
    is_truncated: Sequence[bool] | None = None,
    max_new_tokens: int = 8192,
) -> dict[str, Any]:
    """Compute per-perturbation truncation & straggler diagnostics without altering primary metrics.

    Excludes samples flagged as truncated (or with `generated_tokens >= max_new_tokens`) when
    computing the secondary diagnostic `pearson_delta_no_trunc`. Returns `nan` for
    `pearson_delta_no_trunc` if all repeats for the perturbation were truncated.
    """
    reps = np.asarray(repeat_pred_deltas, dtype=np.float64)
    if reps.ndim != 2 or reps.shape[0] == 0:
        raise ValueError(f"repeat_pred_deltas must have shape (M >= 1, G), got {reps.shape}.")
    n_repeats = int(reps.shape[0])

    tok_arr = (
        np.asarray([int(t) for t in generated_tokens], dtype=np.int64)
        if generated_tokens is not None and len(generated_tokens) > 0
        else None
    )
    if tok_arr is not None and tok_arr.size != n_repeats:
        raise ValueError(
            f"generated_tokens length {tok_arr.size} does not match repeat count {n_repeats}."
        )

    if is_truncated is not None:
        trunc_flags = [bool(flag) for flag in is_truncated]
        if len(trunc_flags) != n_repeats:
            raise ValueError(
                f"is_truncated length {len(trunc_flags)} does not match repeat count {n_repeats}."
            )
    elif tok_arr is not None:
        trunc_flags = [int(t) >= int(max_new_tokens) for t in tok_arr.tolist()]
    else:
        trunc_flags = [False] * n_repeats

    n_truncated = int(sum(trunc_flags))
    keep_indices = [idx for idx, flag in enumerate(trunc_flags) if not flag]
    if keep_indices:
        mean_no_trunc = np.mean(reps[keep_indices], axis=0)
        r_no_trunc = pearson_delta(mean_no_trunc, true_delta)
    else:
        r_no_trunc = float("nan")

    median_tokens = float(np.median(tok_arr)) if tok_arr is not None else float("nan")
    max_tokens = int(np.max(tok_arr)) if tok_arr is not None else 0

    return {
        "n_repeats": n_repeats,
        "n_truncated": n_truncated,
        "median_output_tokens": median_tokens,
        "max_output_tokens": max_tokens,
        "pearson_delta_no_trunc": r_no_trunc,
    }


def evaluate_perturbation_predictions(
    names: Sequence[str],
    pred_deltas: np.ndarray,
    true_deltas: np.ndarray,
    mean_shift_deltas: np.ndarray,
    top_k_deg: int = 50,
    split_half_r: Sequence[float] | np.ndarray | None = None,
    repeat_pred_deltas: Sequence[np.ndarray] | None = None,
    generated_tokens_per_item: Sequence[Sequence[int]] | None = None,
    is_truncated_per_item: Sequence[Sequence[bool]] | None = None,
    max_new_tokens: int = 8192,
    include_zero_delta: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate a batch of perturbations against ground truth and the Mean-Shift baseline.

    Primary `pearson_delta` always uses the full-repeat `pred_deltas`. When repeat-level
    predictions or token/truncation logs are supplied, attaches per-drug `n_truncated`,
    `median_output_tokens`, `max_output_tokens`, and secondary `pearson_delta_no_trunc`
    diagnostics without altering `pearson_delta`.
    """
    preds = np.asarray(pred_deltas, dtype=np.float64)
    trues = np.asarray(true_deltas, dtype=np.float64)
    means = np.asarray(mean_shift_deltas, dtype=np.float64)
    n_items = len(names)
    if not (n_items == preds.shape[0] == trues.shape[0] == means.shape[0]):
        raise ValueError("Input lengths must match across names, pred, true, and mean_shift deltas.")
    if repeat_pred_deltas is not None and len(repeat_pred_deltas) != n_items:
        raise ValueError("repeat_pred_deltas length must match names.")
    if generated_tokens_per_item is not None and len(generated_tokens_per_item) != n_items:
        raise ValueError("generated_tokens_per_item length must match names.")
    if is_truncated_per_item is not None and len(is_truncated_per_item) != n_items:
        raise ValueError("is_truncated_per_item length must match names.")

    sh_arr = None if split_half_r is None else np.asarray(split_half_r, dtype=np.float64).ravel()
    has_trunc_inputs = any(
        x is not None
        for x in (repeat_pred_deltas, generated_tokens_per_item, is_truncated_per_item)
    )

    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(names):
        r_model = pearson_delta(preds[idx], trues[idx])
        r_ms = pearson_delta(means[idx], trues[idx])
        row: dict[str, Any] = {
            "perturbation": str(name),
            "pearson_delta": r_model,
            "mean_shift_pearson_delta": r_ms,
            "delta_over_mean_shift": r_model - r_ms,
            "beats_mean_shift": bool(r_model > r_ms),
            f"top{top_k_deg}_deg_r2": top_k_deg_r2(preds[idx], trues[idx], k=top_k_deg),
            f"top{top_k_deg}_de_spearman": de_spearman_lfc(preds[idx], trues[idx], k=top_k_deg),
            f"top{top_k_deg}_dir_match": directional_match(preds[idx], trues[idx], k=top_k_deg),
        }
        if include_zero_delta:
            r_zero = pearson_delta(np.zeros_like(trues[idx]), trues[idx])
            row["zero_delta_pearson_delta"] = r_zero
            row["beats_zero_delta"] = bool(r_model > r_zero)
        if sh_arr is not None and idx < sh_arr.size:
            row["split_half_r"] = float(sh_arr[idx])

        if has_trunc_inputs:
            gen_toks = (
                None if generated_tokens_per_item is None else generated_tokens_per_item[idx]
            )
            trunc_flags = None if is_truncated_per_item is None else is_truncated_per_item[idx]
            if repeat_pred_deltas is not None:
                diag = compute_truncation_diagnostics(
                    repeat_pred_deltas=repeat_pred_deltas[idx],
                    true_delta=trues[idx],
                    generated_tokens=gen_toks,
                    is_truncated=trunc_flags,
                    max_new_tokens=max_new_tokens,
                )
                row["n_truncated"] = diag["n_truncated"]
                row["median_output_tokens"] = diag["median_output_tokens"]
                row["max_output_tokens"] = diag["max_output_tokens"]
                row["pearson_delta_no_trunc"] = diag["pearson_delta_no_trunc"]
            else:
                tok_list = [int(t) for t in gen_toks] if gen_toks is not None else []
                if trunc_flags is not None:
                    flags = [bool(f) for f in trunc_flags]
                else:
                    flags = [t >= int(max_new_tokens) for t in tok_list]
                n_trunc = int(sum(flags))
                row["n_truncated"] = n_trunc
                row["median_output_tokens"] = (
                    float(np.median(tok_list)) if tok_list else float("nan")
                )
                row["max_output_tokens"] = int(max(tok_list)) if tok_list else 0
                row["pearson_delta_no_trunc"] = r_model if n_trunc == 0 else float("nan")

        rows.append(row)
    return rows


def summarize_tier1_evaluation(
    per_drug_rows: Sequence[Mapping[str, Any]],
    latencies_s: Sequence[float] | None = None,
    total_repeats: int | None = None,
    top_k_deg: int = 50,
) -> dict[str, Any]:
    """Aggregate Tier 1 100-drug per-perturbation metrics into a structured summary dict."""
    if not per_drug_rows:
        raise ValueError("per_drug_rows must be non-empty.")

    model_r = np.asarray([float(r["pearson_delta"]) for r in per_drug_rows], dtype=np.float64)
    ms_r = np.asarray(
        [float(r["mean_shift_pearson_delta"]) for r in per_drug_rows], dtype=np.float64
    )
    zero_r = np.asarray(
        [float(r.get("zero_delta_pearson_delta", 0.0)) for r in per_drug_rows], dtype=np.float64
    )

    wins_ms, total, win_frac_ms = win_rate(model_r, ms_r)
    wins_zero, _, win_frac_zero = win_rate(model_r, zero_r)

    no_trunc_vals = np.asarray(
        [float(r["pearson_delta_no_trunc"]) for r in per_drug_rows if "pearson_delta_no_trunc" in r],
        dtype=np.float64,
    )
    finite_no_trunc = no_trunc_vals[np.isfinite(no_trunc_vals)]

    sh_vals = np.asarray(
        [float(r["split_half_r"]) for r in per_drug_rows if "split_half_r" in r],
        dtype=np.float64,
    )
    finite_sh = sh_vals[np.isfinite(sh_vals)]

    n_trunc_list = [int(r["n_truncated"]) for r in per_drug_rows if "n_truncated" in r]
    med_tok_list = [
        float(r["median_output_tokens"])
        for r in per_drug_rows
        if "median_output_tokens" in r and np.isfinite(float(r["median_output_tokens"]))
    ]
    max_tok_list = [int(r["max_output_tokens"]) for r in per_drug_rows if "max_output_tokens" in r]

    mean_model_r = float(np.mean(model_r))
    mean_ms_r = float(np.mean(ms_r))
    mean_sh = float(np.mean(finite_sh)) if finite_sh.size > 0 else None
    mean_no_trunc = float(np.mean(finite_no_trunc)) if finite_no_trunc.size > 0 else None

    deg_r2_key = f"top{top_k_deg}_deg_r2"
    deg_sp_key = f"top{top_k_deg}_de_spearman"
    deg_dir_key = f"top{top_k_deg}_dir_match"

    summary: dict[str, Any] = {
        "n_drugs": total,
        "cellgemma_mean_pearson_delta": mean_model_r,
        "cellgemma_median_pearson_delta": float(np.median(model_r)),
        "mean_shift_mean_pearson_delta": mean_ms_r,
        "mean_shift_median_pearson_delta": float(np.median(ms_r)),
        "zero_delta_mean_pearson_delta": float(np.mean(zero_r)),
        "lift_ratio_vs_mean_shift": float(mean_model_r / mean_ms_r) if mean_ms_r != 0.0 else None,
        "mean_delta_over_mean_shift": float(mean_model_r - mean_ms_r),
        "wins_vs_mean_shift": wins_ms,
        "win_rate_vs_mean_shift": win_frac_ms,
        "wins_vs_zero_delta": wins_zero,
        "win_rate_vs_zero_delta": win_frac_zero,
        "mean_split_half_r": mean_sh,
        "normalized_recovery_vs_split_half": (
            float(mean_model_r / mean_sh) if mean_sh is not None and mean_sh > 0.0 else None
        ),
        f"mean_{deg_r2_key}": float(np.mean([float(r[deg_r2_key]) for r in per_drug_rows]))
        if deg_r2_key in per_drug_rows[0]
        else None,
        f"mean_{deg_sp_key}": float(np.mean([float(r[deg_sp_key]) for r in per_drug_rows]))
        if deg_sp_key in per_drug_rows[0]
        else None,
        f"mean_{deg_dir_key}": float(np.mean([float(r[deg_dir_key]) for r in per_drug_rows]))
        if deg_dir_key in per_drug_rows[0]
        else None,
        "truncation_diagnostics": {
            "total_truncated_samples": int(sum(n_trunc_list)) if n_trunc_list else 0,
            "total_repeats": int(total_repeats) if total_repeats is not None else None,
            "drugs_with_any_truncation": int(sum(1 for c in n_trunc_list if c > 0)),
            "drugs_with_valid_no_trunc": int(finite_no_trunc.size),
            "mean_pearson_delta_no_trunc": mean_no_trunc,
            "delta_no_trunc_minus_primary": (
                float(mean_no_trunc - mean_model_r) if mean_no_trunc is not None else None
            ),
            "median_of_drug_median_tokens": (
                float(np.median(med_tok_list)) if med_tok_list else None
            ),
            "max_output_tokens": int(max(max_tok_list)) if max_tok_list else 0,
        },
    }
    if latencies_s is not None and len(latencies_s) > 0:
        lat_arr = np.asarray(latencies_s, dtype=np.float64)
        summary["mean_latency_s"] = float(np.mean(lat_arr))
        summary["median_latency_s"] = float(np.median(lat_arr))
    return summary


def evaluate_gate1(
    vllm_pearsons: Sequence[float],
    hf_pearsons: Sequence[float],
    mean_shift_pearsons: Sequence[float],
    mean_latency_s: float,
    max_parity_diff: float = 0.015,
    min_pearson_delta: float = 0.65,
    min_win_fraction: float = 0.80,
    max_latency_s: float = 2.5,
    median_latency_s: float | None = None,
    split_half_r: Sequence[float] | np.ndarray | None = None,
) -> Gate1Result:
    """Evaluate Week 1 Gate 1 Go/No-Go criteria before scaling to Tiers 1-4."""
    vllm_arr = np.asarray(vllm_pearsons, dtype=np.float64)
    hf_arr = np.asarray(hf_pearsons, dtype=np.float64)
    ms_arr = np.asarray(mean_shift_pearsons, dtype=np.float64)

    vllm_mean = float(np.mean(vllm_arr))
    hf_mean = float(np.mean(hf_arr))
    # Compare parity on the overlapping prefix if HF ran on a subset, else full vector
    n_parity = min(vllm_arr.size, hf_arr.size)
    parity_diff = float(abs(np.mean(vllm_arr[:n_parity]) - np.mean(hf_arr[:n_parity])))
    ms_mean = float(np.mean(ms_arr))

    wins, total, win_frac = win_rate(vllm_arr, ms_arr)

    mean_sh: float | None = None
    if split_half_r is not None:
        valid_sh = np.asarray(split_half_r, dtype=np.float64)
        valid_sh = valid_sh[np.isfinite(valid_sh)]
        if valid_sh.size > 0:
            mean_sh = float(np.mean(valid_sh))

    checks = {
        "vllm_hf_parity": parity_diff <= float(max_parity_diff),
        "min_pearson_delta": vllm_mean >= float(min_pearson_delta),
        "min_win_rate": win_frac >= float(min_win_fraction),
        "max_latency": float(mean_latency_s) <= float(max_latency_s),
    }
    return Gate1Result(
        passed=all(checks.values()),
        vllm_mean_pearson_delta=vllm_mean,
        hf_mean_pearson_delta=hf_mean,
        vllm_hf_abs_diff=parity_diff,
        mean_shift_pearson_delta=ms_mean,
        wins_vs_mean_shift=wins,
        total_drugs=total,
        win_rate_fraction=win_frac,
        mean_latency_s=float(mean_latency_s),
        checks=checks,
        median_latency_s=None if median_latency_s is None else float(median_latency_s),
        mean_split_half_r=mean_sh,
    )
