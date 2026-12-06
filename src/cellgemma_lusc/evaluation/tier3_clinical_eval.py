"""Tier 3 clinical multi-decoder evaluation and T-cell-stratified Delta_leak audit."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from cellgemma_lusc.evaluation.benchmark_eval import binary_roc_auc
from cellgemma_lusc.evaluation.metrics import directional_match, pearson_delta

if TYPE_CHECKING:
    from cellgemma_lusc.decoder.expression_decoder import ExpressionDecoder

LEAKAGE_COHORT = "GSE176021"
T_CELL_COMPARTMENT = "t_nk"
CHEMO_ONLY_ARM = "chemo_only"
NON_T_CELL_COMPARTMENTS = ("b_plasma", "myeloid", "epithelial_tumor", "whole_tme", "bulk_lusc")
_RESPONDER_LABELS = frozenset({"pcr", "mpr", "pcr/mpr", "responder", "cr", "pr", "major_pathologic_response"})
_NON_RESPONDER_LABELS = frozenset(
    {"nmpr", "non-mpr", "non_mpr", "non_responder", "non-responder", "nonresponder", "nr", "sd", "pd"}
)


@dataclass
class Tier3ContrastMetrics:
    contrast_id: str
    cohort_id: str
    patient_id: str
    compartment: str
    treatment_arm: str
    response_label: str
    is_leakage_control: bool
    is_primary_chemo_io: bool
    decoder_name: str
    pearson_delta: float
    cosine_delta: float
    top50_deg_dir_acc: float
    mse_delta: float
    n_valid_samples: int
    truncation_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TcellDeltaLeakSummary:
    decoder_name: str
    leakage_cohort: str
    unseen_cohorts: list[str]
    compartment: str
    leakage_mean_pearson: float
    unseen_mean_pearson: float
    delta_leak_pearson: float
    delta_leak_ci_low: float
    delta_leak_ci_high: float
    leakage_mean_dir50: float
    unseen_mean_dir50: float
    delta_leak_dir50: float
    n_leakage_contrasts: int
    n_unseen_t_cell_contrasts: int
    non_t_cell_unseen_summary: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResponderSeparationSummary:
    cohort_id: str
    decoder_name: str
    compartment: str
    n_responders: int
    n_non_responders: int
    auroc_pred_vs_obs: float
    mean_pearson_responders: float
    mean_pearson_non_responders: float
    cohens_d_response_signature: float
    chemo_only_mean_pearson: float | None
    predictions_identical: bool = False
    unpaired_shared_donor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rec_get(record: Mapping[str, Any] | Any, *keys: str, default: Any = None) -> Any:
    for key in keys:
        val = record.get(key) if isinstance(record, Mapping) else getattr(record, key, None)
        if val is not None:
            return val
    return default


def _finite_mean(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _validate_delta_arrays(
    predicted_deltas: np.ndarray,
    observed_deltas: np.ndarray,
    manifest_records: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    preds = np.asarray(predicted_deltas, dtype=np.float64)
    obs = np.asarray(observed_deltas, dtype=np.float64)
    if preds.ndim != 2 or obs.ndim != 2 or preds.shape != obs.shape or preds.shape[0] != len(manifest_records):
        raise ValueError(f"Expected 2D arrays matching manifest length {len(manifest_records)}, got {preds.shape} vs {obs.shape}.")
    return preds, obs


def cosine_delta(pred_delta: np.ndarray, true_delta: np.ndarray) -> float:
    """Compute cosine similarity between predicted and observed expression delta vectors."""
    p, t = np.asarray(pred_delta, dtype=np.float64).ravel(), np.asarray(true_delta, dtype=np.float64).ravel()
    if p.shape != t.shape or p.size == 0:
        raise ValueError(f"Mismatched or empty delta vectors: {p.shape} vs {t.shape}.")
    denom = float(np.linalg.norm(p)) * float(np.linalg.norm(t))
    return 0.0 if denom <= 1e-12 else float(np.dot(p, t) / denom)


def _cohens_d(group_a: Sequence[float], group_b: Sequence[float]) -> float:
    a, b = np.asarray(group_a, dtype=np.float64), np.asarray(group_b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    n_a, n_b = int(a.size), int(b.size)
    if n_a == 0 or n_b == 0 or (n_a + n_b) <= 2:
        return float("nan")
    va, vb = (float(np.var(a, ddof=1)) if n_a > 1 else 0.0), (float(np.var(b, ddof=1)) if n_b > 1 else 0.0)
    sd = float(np.sqrt(max(((n_a - 1) * va + (n_b - 1) * vb) / (n_a + n_b - 2), 0.0)))
    return 0.0 if sd <= 1e-12 else float((float(np.mean(a)) - float(np.mean(b))) / sd)


def _classify_response_label(label: str) -> bool | None:
    norm = str(label).strip().lower().replace(" ", "_")
    return True if norm in _RESPONDER_LABELS else (False if norm in _NON_RESPONDER_LABELS else None)


def _is_leakage_row(metric: Tier3ContrastMetrics) -> bool:
    return bool(metric.is_leakage_control or metric.cohort_id.upper() == LEAKAGE_COHORT)


def _aggregate_metric_rows(rows: Sequence[Tier3ContrastMetrics]) -> dict[str, float]:
    return {
        "n_contrasts": float(len(rows)),
        "mean_pearson_delta": _finite_mean([r.pearson_delta for r in rows]),
        "mean_cosine_delta": _finite_mean([r.cosine_delta for r in rows]),
        "mean_top50_deg_dir_acc": _finite_mean([r.top50_deg_dir_acc for r in rows]),
        "mean_mse_delta": _finite_mean([r.mse_delta for r in rows]),
        "mean_truncation_rate": _finite_mean([r.truncation_rate for r in rows]),
    }


def load_optional_lusc_bulk_decoder(
    checkpoint_dir_or_path: Path | str | None,
    *,
    device: str = "cpu",
) -> ExpressionDecoder | None:
    """Load the Tier 2 calibrated safetensors `ExpressionDecoder` if present, else return `None` cleanly."""
    if checkpoint_dir_or_path is None:
        return None
    target = Path(checkpoint_dir_or_path)
    weights = target / "model.safetensors" if target.is_dir() else target
    if not weights.is_file() or weights.suffix != ".safetensors":
        return None
    cfg_path = weights.parent / "config.json"

    import safetensors.torch

    from cellgemma_lusc.decoder.expression_decoder import DEFAULT_INPUT_DIM, ExpressionDecoder

    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        kwargs: dict[str, Any] = {"input_dim": int(cfg.get("input_dim", DEFAULT_INPUT_DIM))}
        if cfg.get("hidden_dims") is not None:
            kwargs["hidden_dims"] = [int(h) for h in cfg["hidden_dims"]]
        decoder = ExpressionDecoder(**kwargs)
    else:
        decoder = ExpressionDecoder()
    decoder.load_state_dict(safetensors.torch.load_file(str(weights)), strict=True)
    return decoder.to(device).eval()


def score_tier3_predictions(
    predicted_deltas: np.ndarray,
    observed_deltas: np.ndarray,
    manifest_records: Sequence[Mapping[str, Any]],
    *,
    decoder_name: str,
    valid_counts: Sequence[int] | np.ndarray | None = None,
    truncation_rates: Sequence[float] | np.ndarray | None = None,
) -> list[Tier3ContrastMetrics]:
    """Compute per-contrast Tier 3 clinical metrics reusing `evaluation/metrics.py`."""
    preds, obs = _validate_delta_arrays(predicted_deltas, observed_deltas, manifest_records)
    n = len(manifest_records)
    if valid_counts is not None and len(valid_counts) != n:
        raise ValueError(f"valid_counts length {len(valid_counts)} != manifest length {n}.")
    if truncation_rates is not None and len(truncation_rates) != n:
        raise ValueError(f"truncation_rates length {len(truncation_rates)} != manifest length {n}.")

    out: list[Tier3ContrastMetrics] = []
    for i, rec in enumerate(manifest_records):
        cohort = str(_rec_get(rec, "cohort_id", "accession", "cohort", default=""))
        arm = str(_rec_get(rec, "treatment_arm", "arm", "treatment", default="")).strip().lower()
        is_leak = bool(_rec_get(rec, "is_leakage_control", default=(cohort.upper() == LEAKAGE_COHORT)))
        valid = np.isfinite(preds[i]) & np.isfinite(obs[i])
        p_v, t_v = preds[i, valid], obs[i, valid]
        if p_v.size >= 2:
            r_val, cos_val = pearson_delta(p_v, t_v), cosine_delta(p_v, t_v)
            dir50, mse_val = directional_match(p_v, t_v, k=50), float(np.mean((p_v - t_v) ** 2))
        else:
            r_val = cos_val = dir50 = mse_val = float("nan")
        out.append(Tier3ContrastMetrics(
            contrast_id=str(_rec_get(rec, "contrast_id", "id", default=f"contrast_{i}")),
            cohort_id=cohort, patient_id=str(_rec_get(rec, "patient_id", "donor_id", "sample_id", default="")),
            compartment=str(_rec_get(rec, "compartment", "cell_compartment", default="whole_tme")).strip().lower(),
            treatment_arm=arm,
            response_label=str(_rec_get(rec, "response_label", "response", "pathologic_response", default="unknown")).strip(),
            is_leakage_control=is_leak,
            is_primary_chemo_io=bool(_rec_get(rec, "is_primary_chemo_io", default=(not is_leak and arm != CHEMO_ONLY_ARM))),
            decoder_name=str(decoder_name), pearson_delta=r_val, cosine_delta=cos_val,
            top50_deg_dir_acc=dir50, mse_delta=mse_val,
            n_valid_samples=int(valid_counts[i]) if valid_counts is not None else int(_rec_get(rec, "n_valid_samples", "n_repeats", default=1)),
            truncation_rate=float(truncation_rates[i]) if truncation_rates is not None else float(_rec_get(rec, "truncation_rate", default=0.0)),
        ))
    return out


def summarize_tier3_by_compartment(metrics: Sequence[Tier3ContrastMetrics]) -> dict[str, dict[str, float]]:
    """Aggregate Tier 3 contrast metrics by cellular compartment."""
    grouped: dict[str, list[Tier3ContrastMetrics]] = {}
    for m in metrics:
        grouped.setdefault(m.compartment, []).append(m)
    return {comp: _aggregate_metric_rows(rows) for comp, rows in sorted(grouped.items())}


def summarize_tier3_by_patient(metrics: Sequence[Tier3ContrastMetrics]) -> list[dict[str, Any]]:
    """Aggregate Tier 3 contrast metrics to the `(decoder, cohort, patient, arm)` level."""
    grouped: dict[tuple[str, str, str, str, str], list[Tier3ContrastMetrics]] = {}
    for m in metrics:
        grouped.setdefault((m.decoder_name, m.cohort_id, m.patient_id, m.treatment_arm, m.response_label), []).append(m)
    return [
        {
            "decoder_name": dec, "cohort_id": cohort, "patient_id": patient, "treatment_arm": arm,
            "response_label": resp, "compartments": ",".join(sorted({r.compartment for r in items})),
            **_aggregate_metric_rows(items), "n_contrasts": len(items),
        }
        for (dec, cohort, patient, arm, resp), items in sorted(grouped.items())
    ]


def compute_t_cell_delta_leak(
    metrics: Sequence[Tier3ContrastMetrics],
    *,
    decoder_name: str,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> TcellDeltaLeakSummary:
    """Compute strictly `t_nk`-stratified `Delta_leak` (`GSE176021` vs unseen T cells)."""
    if int(n_bootstrap) < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}.")
    dec_rows = [m for m in metrics if m.decoder_name == decoder_name]
    leak_t = [m for m in dec_rows if m.compartment == T_CELL_COMPARTMENT and _is_leakage_row(m)]
    unseen_t = [m for m in dec_rows if m.compartment == T_CELL_COMPARTMENT and not _is_leakage_row(m)]
    non_t = [m for m in dec_rows if m.compartment != T_CELL_COMPARTMENT and not _is_leakage_row(m)]

    leak_p = np.asarray([m.pearson_delta for m in leak_t], dtype=np.float64)
    unseen_p = np.asarray([m.pearson_delta for m in unseen_t], dtype=np.float64)
    leak_p, unseen_p = leak_p[np.isfinite(leak_p)], unseen_p[np.isfinite(unseen_p)]
    leak_mean = float(np.mean(leak_p)) if leak_p.size else float("nan")
    unseen_mean = float(np.mean(unseen_p)) if unseen_p.size else float("nan")
    delta_p = float(leak_mean - unseen_mean) if np.isfinite(leak_mean) and np.isfinite(unseen_mean) else float("nan")

    if leak_p.size and unseen_p.size:
        if leak_p.size == 1 and unseen_p.size == 1:
            ci_lo = ci_hi = delta_p
        else:
            rng = np.random.default_rng(int(seed))
            boot = np.mean(leak_p[rng.integers(0, leak_p.size, (int(n_bootstrap), leak_p.size))], axis=1) - np.mean(
                unseen_p[rng.integers(0, unseen_p.size, (int(n_bootstrap), unseen_p.size))], axis=1
            )
            ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    else:
        ci_lo = ci_hi = float("nan")

    leak_dir, unseen_dir = _finite_mean([m.top50_deg_dir_acc for m in leak_t]), _finite_mean([m.top50_deg_dir_acc for m in unseen_t])
    delta_dir = float(leak_dir - unseen_dir) if np.isfinite(leak_dir) and np.isfinite(unseen_dir) else float("nan")
    return TcellDeltaLeakSummary(
        decoder_name=str(decoder_name), leakage_cohort=LEAKAGE_COHORT,
        unseen_cohorts=sorted({m.cohort_id for m in unseen_t}), compartment=T_CELL_COMPARTMENT,
        leakage_mean_pearson=leak_mean, unseen_mean_pearson=unseen_mean, delta_leak_pearson=delta_p,
        delta_leak_ci_low=ci_lo, delta_leak_ci_high=ci_hi,
        leakage_mean_dir50=leak_dir, unseen_mean_dir50=unseen_dir, delta_leak_dir50=delta_dir,
        n_leakage_contrasts=len(leak_t), n_unseen_t_cell_contrasts=len(unseen_t),
        non_t_cell_unseen_summary=summarize_tier3_by_compartment(non_t),
    )


_NOTES_CONTROL_RE = re.compile(r"(?:^|;\s*)(?:control|ctrl_patients)\s*=\s*([^;]+)", re.IGNORECASE)


def _parse_optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _is_unpaired_shared_donor_group(group_records: Sequence[Mapping[str, Any]]) -> bool:
    """Detect whether a cohort/compartment group lacks patient-paired control baselines.

    Returns True when any contrast is marked unpaired/cross-cohort (`contrast_type`, `paired=False`,
    `unpaired_shared_donor=True`), or when multiple patients share `<= 1` distinct control donor /
    baseline source (from explicit metadata keys or `notes` `control=...` / `ctrl_patients=...`).
    """
    if not group_records:
        return False
    for rec in group_records:
        if _parse_optional_bool(_rec_get(rec, "unpaired_shared_donor")) is True:
            return True
        if _parse_optional_bool(_rec_get(rec, "paired", "is_paired")) is False:
            return True
        ctype = str(_rec_get(rec, "contrast_type", default="")).strip().lower()
        if any(tok in ctype for tok in ("unpaired", "cross_cohort", "shared_baseline")):
            return True

    if len(group_records) >= 2:
        patients = {
            str(_rec_get(rec, "patient_id", "donor_id", "sample_id", default="")).strip()
            for rec in group_records
        }
        patients.discard("")
        if len(patients) >= 2:
            explicit_ctrls = [
                str(
                    _rec_get(
                        rec,
                        "control_patient_id",
                        "control_donor_id",
                        "baseline_patient_id",
                        "baseline_source",
                        default="",
                    )
                ).strip()
                for rec in group_records
            ]
            if all(explicit_ctrls) and len(set(explicit_ctrls)) <= 1:
                return True
            notes_ctrls: list[str] = []
            for rec in group_records:
                m = _NOTES_CONTROL_RE.search(str(_rec_get(rec, "notes", default="")))
                notes_ctrls.append(m.group(1).strip() if m else "")
            if all(notes_ctrls) and len(set(notes_ctrls)) <= 1:
                return True
    return False


def _score_responder_group(
    items: Sequence[tuple[Tier3ContrastMetrics, int]], preds: np.ndarray, obs: np.ndarray, *,
    cohort_id: str, decoder_name: str, compartment: str, chemo_only_mean_pearson: float | None,
    manifest_records: Sequence[Mapping[str, Any]] | None = None,
) -> ResponderSeparationSummary:
    resp = [(m, i) for m, i in items if _classify_response_label(m.response_label) is True]
    non = [(m, i) for m, i in items if _classify_response_label(m.response_label) is False]
    n_r, n_nr = len(resp), len(non)
    predictions_identical = False
    group_recs = (
        [manifest_records[i] for _, i in items]
        if manifest_records is not None
        else []
    )
    unpaired_shared_donor = _is_unpaired_shared_donor_group(group_recs)
    if n_r >= 1 and n_nr >= 1:
        all_idxs = [i for _, i in resp] + [i for _, i in non]
        group_preds = np.nan_to_num(preds[all_idxs], nan=0.0, posinf=0.0, neginf=0.0)
        max_ptp = float(np.max(np.ptp(group_preds, axis=0))) if group_preds.shape[0] >= 2 else 0.0
        if max_ptp <= 1e-12:
            predictions_identical = True
        if predictions_identical or unpaired_shared_donor:
            # Shared-baseline or unpaired shared-donor cohort (e.g., GSE243013_vs_GSE154826 or
            # GSE207422 where all post-Tx patients share single pre-Tx donor P01): predicted
            # variation is either zero or Monte Carlo resampling noise, so report NaN honestly.
            auroc = cohens_d = float("nan")
        else:
            r_obs = np.nan_to_num(obs[[i for _, i in resp]], nan=0.0, posinf=0.0, neginf=0.0)
            nr_obs = np.nan_to_num(obs[[i for _, i in non]], nan=0.0, posinf=0.0, neginf=0.0)
            sum_r, sum_nr = np.sum(r_obs, axis=0), np.sum(nr_obs, axis=0)
            # Leave-one-out observed signature prevents patient i's own delta from entering its scoring axis
            r_sc = [
                cosine_delta(
                    np.nan_to_num(preds[idx], nan=0.0, posinf=0.0, neginf=0.0),
                    ((sum_r - r_obs[k]) / (n_r - 1) if n_r >= 2 else sum_r / n_r) - sum_nr / n_nr,
                ) for k, (_, idx) in enumerate(resp)
            ]
            nr_sc = [
                cosine_delta(
                    np.nan_to_num(preds[idx], nan=0.0, posinf=0.0, neginf=0.0),
                    sum_r / n_r - ((sum_nr - nr_obs[k]) / (n_nr - 1) if n_nr >= 2 else sum_nr / n_nr),
                ) for k, (_, idx) in enumerate(non)
            ]
            auroc = binary_roc_auc(np.array([True] * n_r + [False] * n_nr, dtype=bool), np.array(r_sc + nr_sc))
            cohens_d = _cohens_d(r_sc, nr_sc)
    else:
        auroc = cohens_d = float("nan")
    return ResponderSeparationSummary(
        cohort_id=cohort_id, decoder_name=str(decoder_name), compartment=compartment,
        n_responders=n_r, n_non_responders=n_nr, auroc_pred_vs_obs=auroc,
        mean_pearson_responders=_finite_mean([m.pearson_delta for m, _ in resp]),
        mean_pearson_non_responders=_finite_mean([m.pearson_delta for m, _ in non]),
        cohens_d_response_signature=cohens_d, chemo_only_mean_pearson=chemo_only_mean_pearson,
        predictions_identical=predictions_identical,
        unpaired_shared_donor=unpaired_shared_donor,
    )


def compute_responder_separation(
    metrics: Sequence[Tier3ContrastMetrics],
    predicted_deltas: np.ndarray,
    observed_deltas: np.ndarray,
    manifest_records: Sequence[Mapping[str, Any]],
    *,
    decoder_name: str,
) -> list[ResponderSeparationSummary]:
    """Compute responder (`pCR`/`MPR`) vs non-responder (`NMPR`/`non-MPR`) AUROC and Cohen's d."""
    preds, obs = _validate_delta_arrays(predicted_deltas, observed_deltas, manifest_records)
    cid_to_idx = {str(_rec_get(rec, "contrast_id", "id", default=f"contrast_{i}")): i for i, rec in enumerate(manifest_records)}
    dec_rows = [m for m in metrics if m.decoder_name == decoder_name]
    grouped: dict[tuple[str, str], list[tuple[Tier3ContrastMetrics, int]]] = {}
    for pos, m in enumerate(dec_rows):
        idx = cid_to_idx.get(m.contrast_id, pos if len(dec_rows) == len(manifest_records) else -1)
        if idx < 0:
            raise KeyError(f"contrast_id {m.contrast_id!r} not found in manifest_records.")
        grouped.setdefault((m.cohort_id, m.compartment), []).append((m, idx))

    summaries: list[ResponderSeparationSummary] = []
    for (cohort_id, compartment), items in sorted(grouped.items()):
        chemo = [(m, i) for m, i in items if m.treatment_arm.lower() == CHEMO_ONLY_ARM]
        primary = [(m, i) for m, i in items if m.treatment_arm.lower() != CHEMO_ONLY_ARM]
        chemo_mean = _finite_mean([m.pearson_delta for m, _ in chemo]) if chemo else None
        if primary:
            summaries.append(_score_responder_group(
                primary, preds, obs, cohort_id=cohort_id, decoder_name=decoder_name,
                compartment=compartment, chemo_only_mean_pearson=chemo_mean,
                manifest_records=manifest_records,
            ))
        if chemo:
            summaries.append(_score_responder_group(
                chemo, preds, obs, cohort_id=f"{cohort_id}__{CHEMO_ONLY_ARM}",
                decoder_name=decoder_name, compartment=compartment, chemo_only_mean_pearson=chemo_mean,
                manifest_records=manifest_records,
            ))
    return summaries


def evaluate_tier3_multi_decoder(
    predictions_by_decoder: Mapping[str, np.ndarray],
    observed_deltas: np.ndarray,
    manifest_records: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path | None = None,
    valid_counts_by_decoder: Mapping[str, Sequence[int] | np.ndarray] | None = None,
    truncation_rates_by_decoder: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate Tier 3 metrics, T-cell `Delta_leak`, responder separation, and Gate 5 summary."""
    if not predictions_by_decoder:
        raise ValueError("predictions_by_decoder must contain at least one decoder.")

    all_metrics: list[Tier3ContrastMetrics] = []
    patient_summaries: list[dict[str, Any]] = []
    comp_summaries: dict[str, dict[str, dict[str, float]]] = {}
    delta_leak_map: dict[str, TcellDeltaLeakSummary] = {}
    resp_map: dict[str, list[ResponderSeparationSummary]] = {}
    dec_summaries: dict[str, dict[str, Any]] = {}

    for dec, preds in predictions_by_decoder.items():
        ms = score_tier3_predictions(
            preds, observed_deltas, manifest_records, decoder_name=dec,
            valid_counts=None if valid_counts_by_decoder is None else valid_counts_by_decoder.get(dec),
            truncation_rates=None if truncation_rates_by_decoder is None else truncation_rates_by_decoder.get(dec),
        )
        all_metrics.extend(ms)
        patient_summaries.extend(summarize_tier3_by_patient(ms))
        comp_summaries[dec] = summarize_tier3_by_compartment(ms)
        leak = compute_t_cell_delta_leak(ms, decoder_name=dec, n_bootstrap=n_bootstrap, seed=seed)
        resp = compute_responder_separation(ms, preds, observed_deltas, manifest_records, decoder_name=dec)
        delta_leak_map[dec], resp_map[dec] = leak, resp
        unseen = [m for m in ms if not _is_leakage_row(m)]
        chemo = [m for m in ms if m.treatment_arm.lower() == CHEMO_ONLY_ARM]
        dec_summaries[dec] = {
            "n_contrasts": len(ms), "n_unseen_contrasts": len(unseen),
            "unseen_mean_pearson": _finite_mean([m.pearson_delta for m in unseen]),
            "unseen_mean_dir50": _finite_mean([m.top50_deg_dir_acc for m in unseen]),
            "unseen_mean_mse": _finite_mean([m.mse_delta for m in unseen]),
            "unseen_t_nk_mean_pearson": leak.unseen_mean_pearson,
            "leakage_t_nk_mean_pearson": leak.leakage_mean_pearson,
            "delta_leak_pearson": leak.delta_leak_pearson,
            "delta_leak_ci_low": leak.delta_leak_ci_low, "delta_leak_ci_high": leak.delta_leak_ci_high,
            "mean_responder_auroc": _finite_mean([s.auroc_pred_vs_obs for s in resp if not s.cohort_id.endswith(f"__{CHEMO_ONLY_ARM}")]),
            "chemo_only_mean_pearson": _finite_mean([m.pearson_delta for m in chemo]) if chemo else None,
        }

    def _best(key: str) -> tuple[str | None, float]:
        ranked = [(float(s[key]), k) for k, s in dec_summaries.items() if np.isfinite(float(s[key]))]
        return (None, float("nan")) if not ranked else (max(ranked)[1], max(ranked)[0])

    best_dec, best_r = _best("unseen_mean_pearson")
    best_t_dec, best_t_r = _best("unseen_t_nk_mean_pearson")
    first_leak = next(iter(delta_leak_map.values()))
    checks = {
        "compartment_stratification_enforced": True,
        "has_unseen_t_nk_contrasts": first_leak.n_unseen_t_cell_contrasts > 0,
        "has_leakage_control_contrasts": first_leak.n_leakage_contrasts > 0,
        "best_unseen_pearson_positive": bool(np.isfinite(best_r) and best_r > 0.0),
    }
    report: dict[str, Any] = {
        "decoders": list(predictions_by_decoder.keys()),
        "per_contrast_metrics": [m.to_dict() for m in all_metrics],
        "patient_summaries": patient_summaries,
        "compartment_summaries": comp_summaries,
        "delta_leak_by_decoder": {k: v.to_dict() for k, v in delta_leak_map.items()},
        "responder_separation_by_decoder": {k: [s.to_dict() for s in v] for k, v in resp_map.items()},
        "decoder_summaries": dec_summaries,
        "gate5_summary": {
            "gate": "GATE_5_TIER3_CLINICAL_MULTI_DECODER", "passed": all(checks.values()), "checks": checks,
            "decoders_evaluated": list(predictions_by_decoder.keys()),
            "best_unseen_decoder": best_dec, "best_unseen_mean_pearson": best_r,
            "best_t_nk_unseen_decoder": best_t_dec, "best_t_nk_unseen_pearson": best_t_r,
            "leakage_audit_by_decoder": {
                k: {
                    "delta_leak_pearson": s.delta_leak_pearson, "delta_leak_ci_low": s.delta_leak_ci_low,
                    "delta_leak_ci_high": s.delta_leak_ci_high, "delta_leak_dir50": s.delta_leak_dir50,
                    "significant_positive_leakage_gap": bool(np.isfinite(s.delta_leak_ci_low) and s.delta_leak_ci_low > 0.0),
                } for k, s in delta_leak_map.items()
            },
            "responder_auroc_by_decoder": {k: v["mean_responder_auroc"] for k, v in dec_summaries.items()},
            "chemo_only_comparator_by_decoder": {k: v["chemo_only_mean_pearson"] for k, v in dec_summaries.items()},
        },
    }

    if out_dir is not None:
        from cellgemma_lusc.decoder.lusc_bulk_decoder import atomic_write_csv, atomic_write_json

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        leak_rows = [{k: v for k, v in s.to_dict().items() if k != "non_t_cell_unseen_summary"} for s in delta_leak_map.values()]
        resp_rows = [s.to_dict() for rows in resp_map.values() for s in rows]
        report["written_files"] = {
            k: str(p) for k, p in {
                "contrast_metrics_csv": atomic_write_csv(out_path / "tier3_contrast_metrics.csv", report["per_contrast_metrics"]),
                "patient_summary_csv": atomic_write_csv(out_path / "tier3_patient_summary.csv", patient_summaries),
                "t_cell_delta_leak_csv": atomic_write_csv(out_path / "tier3_t_cell_delta_leak.csv", leak_rows),
                "responder_separation_csv": atomic_write_csv(out_path / "tier3_responder_separation.csv", resp_rows),
                "multi_decoder_summary_json": atomic_write_json(out_path / "tier3_multi_decoder_summary.json", report),
            }.items()
        }
    return report
