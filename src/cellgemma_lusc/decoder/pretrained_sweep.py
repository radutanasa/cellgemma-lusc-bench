"""Naive pretrained 6-decoder Stage 2 sweep over saved Tier 2 Stage 1 JSONL checkpoints.

Reconstructs continuous expression predictions with ZERO new LLM calls across all 6
relevant pretrained `google/cellgemma-e4b` decoders:
`("tahoe", "l1000", "k562", "rpe1", "norman", "parse")`
and optional Stage 2 input scaling views (`raw_log2cpm`, `tahoe_depth_S1543`,
`replogle_depth_S12142`), while strictly enforcing stratification and `HCC15` L1000 quarantine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord, Tier2LUSCBundle
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle
from cellgemma_lusc.decoder.expression_decoder import (
    DEFAULT_MODEL_ID,
    ExpressionDecoder,
    load_pretrained_decoder,
    reconstruct_expression,
)
from cellgemma_lusc.prompts.tier2_prompts import (
    BONUS_STRATA,
    EXPLORATORY_STRATA,
    QUARANTINED_STRATUM,
    VALID_SCALING_VIEWS,
    assign_tier2_eval_stratum,
    compute_ctrl_expression_view,
    is_contrast_unseen_cell_line,
    normalize_prior_mode,
)

PRETRAINED_SWEEP_DECODERS: tuple[str, ...] = (
    "tahoe",
    "l1000",
    "k562",
    "rpe1",
    "norman",
    "parse",
)


@dataclass
class DecoderRunPredictions:
    """Reconstructed Stage 2 predictions for one `(decoder_name, scaling_view)` configuration."""

    decoder_name: str
    scaling_view: str
    prior_mode: str
    genes: list[str]
    contrast_ids: list[str]
    strata: list[str]
    accessions: list[str]
    cell_lines: list[str]
    perturbations: list[str]
    is_unseen_cell_line: list[bool]
    is_bonus: list[bool]
    is_exploratory: list[bool]
    quarantined_audit_arm: bool
    pred_deltas: np.ndarray  # (N, G) float32
    true_deltas: np.ndarray  # (N, G) float32
    mean_shift_deltas: np.ndarray  # (N, G) float32
    padj: np.ndarray  # (N, G) float32
    split_half_r: np.ndarray  # (N,) float32
    repeat_deltas: list[np.ndarray] = field(default_factory=list)
    generated_tokens: list[list[int]] = field(default_factory=list)
    is_truncated: list[list[bool]] = field(default_factory=list)
    measured_mask: np.ndarray | None = None

    def assert_not_quarantined(self) -> None:
        if self.quarantined_audit_arm or any(s == QUARANTINED_STRATUM for s in self.strata):
            raise ValueError(
                "Quarantined audit arm (GSE92742 HCC15 L1000) MUST NOT be mixed into "
                "unseen LUSC aggregate evaluations."
            )


def _index_checkpoint_records(
    records_by_prompt_id: Mapping[str, Mapping[str, Any]],
    prior_mode: str | None = None,
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    """Index JSONL records by both `prompt_id` and `metadata.contrast_id` / `metadata.sig_id`."""
    by_prompt: dict[str, Mapping[str, Any]] = dict(records_by_prompt_id)
    by_contrast: dict[str, Mapping[str, Any]] = {}
    norm_pm = normalize_prior_mode(prior_mode) if prior_mode is not None else None

    for pid, rec in records_by_prompt_id.items():
        meta = rec.get("metadata") or {}
        rec_pm = meta.get("builder_prior_mode") or meta.get("prior_mode")
        if norm_pm is not None and rec_pm is not None:
            try:
                if normalize_prior_mode(str(rec_pm)) != norm_pm:
                    continue
            except ValueError:
                pass
        cid = meta.get("contrast_id") or meta.get("sig_id")
        if cid:
            by_contrast[str(cid)] = rec
        else:
            by_contrast[str(pid)] = rec
    return by_prompt, by_contrast


def _resolve_record_for_contrast(
    rec: Tier2ContrastRecord,
    by_prompt: Mapping[str, Mapping[str, Any]],
    by_contrast: Mapping[str, Mapping[str, Any]],
    prior_mode: str,
    scaling_view: str,
) -> Mapping[str, Any] | None:
    exact_pid = f"tier2_{rec.contrast_id}__{prior_mode}__{scaling_view}"
    if exact_pid in by_prompt:
        return by_prompt[exact_pid]
    return by_contrast.get(rec.contrast_id)


def reconstruct_single_decoder_tier2(
    bundle: Tier2LUSCBundle,
    records_by_prompt_id: Mapping[str, Mapping[str, Any]],
    *,
    decoder_name: str,
    decoder: ExpressionDecoder,
    mean_deltas: Mapping[str, float],
    scaling_view: str = "raw_log2cpm",
    prior_mode: str = "mean_global",
    decoder_prior_mode: str = "mean_global",
    apply_truncation_clamp: bool = False,
    device: str = "cpu",
    require_all_contrasts: bool = False,
) -> DecoderRunPredictions:
    """Reconstruct continuous Stage 2 predictions for one pretrained decoder over Tier 2 contrasts."""
    if scaling_view not in VALID_SCALING_VIEWS:
        raise ValueError(f"Unsupported scaling_view {scaling_view!r}.")
    builder_pm = normalize_prior_mode(prior_mode)
    genes = [str(g).upper() for g in bundle.genes]
    mean_vec = np.array([float(mean_deltas.get(g, 0.0)) for g in genes], dtype=np.float32)

    by_prompt, by_contrast = _index_checkpoint_records(records_by_prompt_id, prior_mode=prior_mode)

    cids: list[str] = []
    strata: list[str] = []
    accessions: list[str] = []
    cell_lines: list[str] = []
    perturbations: list[str] = []
    unseen_flags: list[bool] = []
    bonus_flags: list[bool] = []
    exploratory_flags: list[bool] = []
    pred_rows: list[np.ndarray] = []
    true_rows: list[np.ndarray] = []
    ms_rows: list[np.ndarray] = []
    padj_rows: list[np.ndarray] = []
    shr_vals: list[float] = []
    rep_deltas_all: list[np.ndarray] = []
    gen_toks_all: list[list[int]] = []
    truncs_all: list[list[bool]] = []

    for rec in bundle.contrasts:
        eval_stratum = assign_tier2_eval_stratum(rec)
        if eval_stratum == QUARANTINED_STRATUM:
            raise ValueError(
                f"Quarantined contrast {rec.contrast_id!r} found inside Tier 2 unseen bundle; "
                "use reconstruct_single_decoder_hcc15_audit() instead."
            )
        ckpt_rec = _resolve_record_for_contrast(rec, by_prompt, by_contrast, prior_mode, scaling_view)
        if ckpt_rec is None:
            if require_all_contrasts:
                raise KeyError(
                    f"Missing Stage 1 checkpoint record for contrast {rec.contrast_id!r} "
                    f"(decoder={decoder_name}, prior_mode={prior_mode})."
                )
            continue

        ctrl_view = compute_ctrl_expression_view(rec, view=scaling_view)
        if builder_pm == "unconditioned":
            baseline = ctrl_view.copy()
        else:
            baseline = np.maximum(0.0, ctrl_view + mean_vec).astype(np.float32)
        ms_delta = (baseline - ctrl_view).astype(np.float32)

        gens = list(ckpt_rec.get("generations", []))
        truncs = [bool(t) for t in ckpt_rec.get("is_truncated", [False] * len(gens))]
        toks = [int(t) for t in ckpt_rec.get("generated_tokens", [])]
        if not gens:
            continue

        rep_lfcs: list[np.ndarray] = []
        for raw_text, is_trunc in zip(gens, truncs):
            _, pred_lfc, _ = reconstruct_expression(
                raw_text_or_parsed=raw_text,
                genes=genes,
                ctrl_expr=ctrl_view,
                baseline_expr=baseline,
                decoder=decoder,
                prior_mode=decoder_prior_mode,
                is_truncated=is_trunc,
                apply_truncation_clamp=apply_truncation_clamp,
                device=device,
            )
            rep_lfcs.append(pred_lfc)

        rep_stack = np.stack(rep_lfcs, axis=0).astype(np.float32)
        cids.append(rec.contrast_id)
        strata.append(eval_stratum)
        accessions.append(rec.accession)
        cell_lines.append(rec.cell_line)
        perturbations.append(rec.perturbation)
        unseen_flags.append(is_contrast_unseen_cell_line(rec))
        bonus_flags.append(bool(rec.bonus_unseen_lusc) or eval_stratum in BONUS_STRATA)
        exploratory_flags.append(eval_stratum in EXPLORATORY_STRATA)
        pred_rows.append(np.mean(rep_stack, axis=0).astype(np.float32))
        true_rows.append(np.asarray(rec.delta_lfc, dtype=np.float32))
        ms_rows.append(ms_delta)
        padj_rows.append(np.asarray(rec.padj, dtype=np.float32))
        shr_vals.append(float(rec.split_half_r))
        rep_deltas_all.append(rep_stack)
        gen_toks_all.append(toks)
        truncs_all.append(truncs)

    n = len(cids)
    g_dim = len(genes)
    return DecoderRunPredictions(
        decoder_name=decoder_name,
        scaling_view=scaling_view,
        prior_mode=prior_mode,
        genes=genes,
        contrast_ids=cids,
        strata=strata,
        accessions=accessions,
        cell_lines=cell_lines,
        perturbations=perturbations,
        is_unseen_cell_line=unseen_flags,
        is_bonus=bonus_flags,
        is_exploratory=exploratory_flags,
        quarantined_audit_arm=False,
        pred_deltas=np.stack(pred_rows, axis=0) if n else np.zeros((0, g_dim), dtype=np.float32),
        true_deltas=np.stack(true_rows, axis=0) if n else np.zeros((0, g_dim), dtype=np.float32),
        mean_shift_deltas=np.stack(ms_rows, axis=0) if n else np.zeros((0, g_dim), dtype=np.float32),
        padj=np.stack(padj_rows, axis=0) if n else np.zeros((0, g_dim), dtype=np.float32),
        split_half_r=np.asarray(shr_vals, dtype=np.float32),
        repeat_deltas=rep_deltas_all,
        generated_tokens=gen_toks_all,
        is_truncated=truncs_all,
    )


def reconstruct_single_decoder_hcc15_audit(
    l1000_bundle: L1000HCC15AuditBundle,
    ctrl_expr: np.ndarray,
    records_by_prompt_id: Mapping[str, Mapping[str, Any]],
    *,
    decoder_name: str,
    decoder: ExpressionDecoder,
    mean_deltas: Mapping[str, float],
    prior_mode: str = "mean_global",
    decoder_prior_mode: str = "mean_global",
    device: str = "cpu",
) -> DecoderRunPredictions:
    """Reconstruct strictly quarantined `GSE92742` `HCC15` L1000 audit predictions for one decoder."""
    if not l1000_bundle.quarantined_audit_arm:
        raise ValueError("Expected quarantined HCC15 L1000 audit bundle.")

    builder_pm = normalize_prior_mode(prior_mode)
    genes = [str(g).upper() for g in l1000_bundle.genes]
    ctrl_vec = np.maximum(np.asarray(ctrl_expr, dtype=np.float32).ravel(), 0.0)
    mean_vec = np.array([float(mean_deltas.get(g, 0.0)) for g in genes], dtype=np.float32)
    baseline = (
        ctrl_vec.copy()
        if builder_pm == "unconditioned"
        else np.maximum(0.0, ctrl_vec + mean_vec).astype(np.float32)
    )
    ms_delta = (baseline - ctrl_vec).astype(np.float32)

    by_prompt, by_sig = _index_checkpoint_records(records_by_prompt_id, prior_mode=prior_mode)

    sig_ids: list[str] = []
    perturbations: list[str] = []
    pred_rows: list[np.ndarray] = []
    true_rows: list[np.ndarray] = []
    ms_rows: list[np.ndarray] = []
    rep_deltas_all: list[np.ndarray] = []
    gen_toks_all: list[list[int]] = []
    truncs_all: list[list[bool]] = []

    for idx, (sid, pert_name) in enumerate(zip(l1000_bundle.sig_ids, l1000_bundle.pert_inames)):
        exact_pid = f"audit_hcc15_l1000_{sid}__{prior_mode}"
        ckpt_rec = by_prompt.get(exact_pid) or by_sig.get(sid)
        if ckpt_rec is None:
            continue
        gens = list(ckpt_rec.get("generations", []))
        truncs = [bool(t) for t in ckpt_rec.get("is_truncated", [False] * len(gens))]
        toks = [int(t) for t in ckpt_rec.get("generated_tokens", [])]
        if not gens:
            continue

        rep_lfcs: list[np.ndarray] = []
        for raw_text, is_trunc in zip(gens, truncs):
            _, pred_lfc, _ = reconstruct_expression(
                raw_text_or_parsed=raw_text,
                genes=genes,
                ctrl_expr=ctrl_vec,
                baseline_expr=baseline,
                decoder=decoder,
                prior_mode=decoder_prior_mode,
                is_truncated=is_trunc,
                apply_truncation_clamp=False,
                device=device,
            )
            rep_lfcs.append(pred_lfc)

        rep_stack = np.stack(rep_lfcs, axis=0).astype(np.float32)
        sig_ids.append(str(sid))
        perturbations.append(str(pert_name))
        pred_rows.append(np.mean(rep_stack, axis=0).astype(np.float32))
        true_rows.append(np.asarray(l1000_bundle.modz_matrix[idx], dtype=np.float32))
        ms_rows.append(ms_delta)
        rep_deltas_all.append(rep_stack)
        gen_toks_all.append(toks)
        truncs_all.append(truncs)

    n = len(sig_ids)
    g_dim = len(genes)
    return DecoderRunPredictions(
        decoder_name=decoder_name,
        scaling_view="l1000_audit",
        prior_mode=prior_mode,
        genes=genes,
        contrast_ids=sig_ids,
        strata=[QUARANTINED_STRATUM] * n,
        accessions=["GSE92742"] * n,
        cell_lines=["HCC-15"] * n,
        perturbations=perturbations,
        is_unseen_cell_line=[False] * n,
        is_bonus=[False] * n,
        is_exploratory=[False] * n,
        quarantined_audit_arm=True,
        pred_deltas=np.stack(pred_rows, axis=0) if n else np.zeros((0, g_dim), dtype=np.float32),
        true_deltas=np.stack(true_rows, axis=0) if n else np.zeros((0, g_dim), dtype=np.float32),
        mean_shift_deltas=np.stack(ms_rows, axis=0) if n else np.zeros((0, g_dim), dtype=np.float32),
        padj=np.full((n, g_dim), np.nan, dtype=np.float32),
        split_half_r=np.full((n,), np.nan, dtype=np.float32),
        repeat_deltas=rep_deltas_all,
        generated_tokens=gen_toks_all,
        is_truncated=truncs_all,
        measured_mask=np.asarray(l1000_bundle.measured_mask, dtype=bool),
    )


def sweep_pretrained_decoders(
    bundle: Tier2LUSCBundle,
    checkpoint_path_or_records: str | Path | Mapping[str, Mapping[str, Any]],
    *,
    decoder_names: Sequence[str] = PRETRAINED_SWEEP_DECODERS,
    scaling_views: Sequence[str] = ("raw_log2cpm",),
    prior_mode: str = "mean_global",
    decoder_prior_mode: str = "mean_global",
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: str | Path = "/content/hf_cache",
    hf_token: str | None = None,
    decoders_override: Mapping[str, tuple[ExpressionDecoder, Mapping[str, float]]] | None = None,
    hcc15_audit_bundle: L1000HCC15AuditBundle | None = None,
    hcc15_ctrl_expr: np.ndarray | None = None,
    hcc15_checkpoint_path_or_records: str | Path | Mapping[str, Mapping[str, Any]] | None = None,
    device: str = "cpu",
    require_all_contrasts: bool = False,
) -> dict[str, Any]:
    """Sweep all 6 pretrained `google/cellgemma-e4b` decoders over saved Stage 1 JSONL checkpoints.

    Returns a dict with:
    - `unseen_runs`: `dict[(decoder_name, scaling_view), DecoderRunPredictions]` (strictly non-quarantined)
    - `audit_arm_runs`: `dict[decoder_name, DecoderRunPredictions]` (strictly quarantined `HCC15` L1000)
    """
    if isinstance(checkpoint_path_or_records, (str, Path)):
        records_by_id = JsonlCheckpointStore(checkpoint_path_or_records).load_by_prompt_id()
    else:
        records_by_id = dict(checkpoint_path_or_records)

    audit_records: dict[str, Mapping[str, Any]] | None = None
    if hcc15_checkpoint_path_or_records is not None:
        if isinstance(hcc15_checkpoint_path_or_records, (str, Path)):
            audit_records = JsonlCheckpointStore(hcc15_checkpoint_path_or_records).load_by_prompt_id()
        else:
            audit_records = dict(hcc15_checkpoint_path_or_records)

    unseen_runs: dict[tuple[str, str], DecoderRunPredictions] = {}
    audit_arm_runs: dict[str, DecoderRunPredictions] = {}

    for dec_name in decoder_names:
        if decoders_override is not None and dec_name in decoders_override:
            decoder, mean_deltas = decoders_override[dec_name]
        else:
            decoder, mean_deltas = load_pretrained_decoder(
                dec_name,
                model_id=model_id,
                cache_dir=str(cache_dir),
                hf_token=hf_token,
            )

        for view in scaling_views:
            run_pred = reconstruct_single_decoder_tier2(
                bundle=bundle,
                records_by_prompt_id=records_by_id,
                decoder_name=dec_name,
                decoder=decoder,
                mean_deltas=mean_deltas,
                scaling_view=view,
                prior_mode=prior_mode,
                decoder_prior_mode=decoder_prior_mode,
                device=device,
                require_all_contrasts=require_all_contrasts,
            )
            run_pred.assert_not_quarantined()
            unseen_runs[(dec_name, view)] = run_pred

        if hcc15_audit_bundle is not None and audit_records is not None and hcc15_ctrl_expr is not None:
            audit_arm_runs[dec_name] = reconstruct_single_decoder_hcc15_audit(
                l1000_bundle=hcc15_audit_bundle,
                ctrl_expr=hcc15_ctrl_expr,
                records_by_prompt_id=audit_records,
                decoder_name=dec_name,
                decoder=decoder,
                mean_deltas=mean_deltas,
                prior_mode=prior_mode,
                decoder_prior_mode=decoder_prior_mode,
                device=device,
            )

    return {
        "unseen_runs": unseen_runs,
        "audit_arm_runs": audit_arm_runs,
        "decoder_names": list(decoder_names),
        "scaling_views": list(scaling_views),
        "prior_mode": prior_mode,
    }
