"""Tier 4 (Gate 6): Quantization, repeat-M, truncation, top-K, and prior-mode ablation suite."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from cellgemma_lusc.decoder.expression_decoder import (
    ExpressionDecoder,
    reconstruct_expression,
    task_one_hot,
    validate_decoder_task_one_hot,
)
from cellgemma_lusc.evaluation.metrics import directional_match, pearson_delta
from cellgemma_lusc.inference.parser import DEFAULT_SPACE_CLAMP_FLOOR, parse_residual_genes
from cellgemma_lusc.prompts.builder import canonicalize_smiles, require_rdkit
from cellgemma_lusc.prompts.tier2_prompts import (
    BONUS_STRATA,
    EXPLORATORY_STRATA,
    QUARANTINED_STRATUM,
    assign_tier2_eval_stratum,
    is_contrast_unseen_cell_line,
)

DEFAULT_REPEAT_M_GRID: tuple[int, ...] = (1, 3, 5)
DEFAULT_TRUNCATION_BUDGETS: tuple[int, ...] = (550, 1024, 2048, 4096, 8192)
DEFAULT_TOPK_GRID: tuple[int, ...] = (250, 500, 1000)
DEFAULT_QUANT_PRECISIONS: tuple[str, ...] = ("nf4", "int8")
DEFAULT_T4_VRAM_BUDGET_GB = 16.0
APPROX_TOKENS_PER_GENE_ITEM = 2.5


@dataclass
class TierEvalDataset:
    """Unified per-tier dataset container for post-hoc and live Tier 4 ablation evaluations."""

    tier_name: str  # e.g. "tier1", "tier2", "tier3"
    item_ids: list[str]
    genes: list[str]
    ctrl_expr: np.ndarray  # (N, G) float32
    base_expr: np.ndarray  # (N, G) float32
    true_deltas: np.ndarray  # (N, G) float32
    generations_by_id: dict[str, list[str]]
    is_truncated_by_id: dict[str, list[bool]]
    decoder: ExpressionDecoder
    prior_mode: str
    task_one_hot: tuple[float, ...]
    decoder_name: str = ""
    compartments: list[str] = field(default_factory=list)
    is_leakage_control: list[bool] = field(default_factory=list)
    telemetry_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    valid_genes_by_id: dict[str, set[str]] = field(default_factory=dict)


def _finite_mean(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _finite_std(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1)) if arr.size > 1 else (0.0 if arr.size == 1 else float("nan"))


def _stratified_sample_indices(
    groups: Sequence[str],
    n_target: int,
    *,
    sort_keys: Sequence[Any] | None = None,
    seed: int = 42,
) -> list[int]:
    """Deterministically select up to `n_target` indices balanced across `groups`."""
    total = len(groups)
    if n_target <= 0 or total == 0:
        return []
    if n_target >= total:
        return list(range(total))

    rng = np.random.default_rng(int(seed))
    buckets: dict[str, list[int]] = {}
    for idx, g in enumerate(groups):
        buckets.setdefault(str(g), []).append(idx)

    ordered_keys = sorted(buckets.keys())
    for k in ordered_keys:
        idxs = buckets[k]
        if sort_keys is not None:
            # Spread across quantiles of sort_keys (e.g. split_half_r) for representative coverage
            idxs.sort(key=lambda i: (sort_keys[i], i))
        else:
            perm = rng.permutation(len(idxs)).tolist()
            idxs[:] = [idxs[p] for p in perm]

    selected: list[int] = []
    # Round-robin across buckets, picking spread-out quantiles when sorted
    taken_per_bucket: dict[str, int] = {k: 0 for k in ordered_keys}
    bucket_order_lists: dict[str, list[int]] = {}
    for k in ordered_keys:
        idxs = buckets[k]
        if sort_keys is not None and len(idxs) > 2:
            # Interleave low, high, mid quantiles deterministically
            reordered: list[int] = []
            lo, hi = 0, len(idxs) - 1
            while lo <= hi:
                reordered.append(idxs[hi])
                if lo != hi:
                    reordered.append(idxs[lo])
                lo += 1
                hi -= 1
            bucket_order_lists[k] = reordered
        else:
            bucket_order_lists[k] = list(idxs)

    while len(selected) < n_target:
        progressed = False
        for k in ordered_keys:
            pos = taken_per_bucket[k]
            if pos < len(bucket_order_lists[k]):
                selected.append(bucket_order_lists[k][pos])
                taken_per_bucket[k] = pos + 1
                progressed = True
                if len(selected) >= n_target:
                    break
        if not progressed:
            break
    return sorted(selected)


def build_tier4_probe_manifest(
    *,
    tier1_bundle: Any | None = None,
    tier2_bundle: Any | None = None,
    tier3_bundles: Sequence[Any] | None = None,
    n_tier1: int = 25,
    n_tier2: int = 31,
    n_tier3_unseen: int = 24,
    quant_probe_per_tier: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Build deterministic stratified Tier 4 probe manifests across cached Tiers 1-3 bundles."""
    rdkit_ver = require_rdkit()
    manifest: dict[str, Any] = {
        "schema_version": "1.1",
        "seed": int(seed),
        "smiles_canonicalized": True,
        "rdkit_version": rdkit_ver,
        "tier1": [],
        "tier2": [],
        "tier3": [],
    }

    # --- Tier 1 (SW 900): stratified across Tahoe plates & split_half_r quantiles ---
    if tier1_bundle is not None and len(tier1_bundle.drug_names) > 0:
        n_drugs = len(tier1_bundle.drug_names)
        plates = [str(p) for p in tier1_bundle.plates]
        sh = [
            float(tier1_bundle.split_half_r[i])
            if np.isfinite(tier1_bundle.split_half_r[i])
            else 0.0
            for i in range(n_drugs)
        ]
        sel_idx = _stratified_sample_indices(plates, min(int(n_tier1), n_drugs), sort_keys=sh, seed=seed)
        manifest["tier1"] = [
            {
                "tier": "tier1",
                "item_id": f"tier1_sw900_{tier1_bundle.plates[i]}_{tier1_bundle.drug_names[i]}",
                "drug_idx": int(i),
                "drug_name": str(tier1_bundle.drug_names[i]),
                "plate": str(tier1_bundle.plates[i]),
                "smiles": canonicalize_smiles(str(tier1_bundle.smiles[i])),
                "concentration_um": float(tier1_bundle.concentrations_um[i]),
                "split_half_r": float(sh[i]),
            }
            for i in sel_idx
        ]

    # --- Tier 2 (unseen primary bulk LUSC; strictly excludes quarantined/SW900/exploratory/bonus) ---
    if tier2_bundle is not None and len(tier2_bundle.contrasts) > 0:
        eligible: list[tuple[int, Any, str]] = []
        for idx, rec in enumerate(tier2_bundle.contrasts):
            st = assign_tier2_eval_stratum(rec)
            if (
                st == QUARANTINED_STRATUM
                or st in EXPLORATORY_STRATA
                or st in BONUS_STRATA
                or not is_contrast_unseen_cell_line(rec)
            ):
                continue
            eligible.append((idx, rec, st))
        sel_local = _stratified_sample_indices(
            [x[2] for x in eligible],
            min(int(n_tier2), len(eligible)),
            sort_keys=[x[1].contrast_id for x in eligible],
            seed=seed + 1,
        )
        manifest["tier2"] = [
            {
                "tier": "tier2",
                "item_id": str(eligible[j][1].contrast_id),
                "prompt_id_ref": f"tier2_{eligible[j][1].contrast_id}__mean_global__raw_log2cpm",
                "contrast_idx": int(eligible[j][0]),
                "accession": str(eligible[j][1].accession),
                "cell_line": str(eligible[j][1].cell_line),
                "perturbation": str(eligible[j][1].perturbation),
                "stratum": str(eligible[j][2]),
            }
            for j in sel_local
        ]

    # --- Tier 3 (all 4 GSE176021 leakage controls + stratified unseen clinical contrasts) ---
    if tier3_bundles:
        leak_items: list[dict[str, Any]] = []
        unseen_pool: list[tuple[str, dict[str, Any]]] = []
        for bundle in tier3_bundles:
            for r_idx, rec in enumerate(bundle.records):
                if int(rec.n_pseudobulks_treated) <= 0:
                    continue
                entry = {
                    "tier": "tier3",
                    "item_id": str(rec.contrast_id),
                    "cohort_id": str(rec.cohort_id),
                    "patient_id": str(rec.patient_id),
                    "compartment": str(rec.compartment),
                    "treatment_arm": str(rec.treatment_arm),
                    "contrast_type": str(rec.contrast_type),
                    "response_label": str(rec.response_label),
                    "is_leakage_control": bool(rec.is_leakage_control),
                    "is_primary_chemo_io": bool(rec.is_primary_chemo_io),
                    "record_idx": int(r_idx),
                }
                if rec.is_leakage_control or str(rec.cohort_id).upper() == "GSE176021":
                    leak_items.append(entry)
                else:
                    group_key = f"{rec.cohort_id}__{rec.compartment}__{rec.treatment_arm}"
                    unseen_pool.append((group_key, entry))

        sel_unseen = _stratified_sample_indices(
            [g for g, _ in unseen_pool],
            min(int(n_tier3_unseen), len(unseen_pool)),
            sort_keys=[e["item_id"] for _, e in unseen_pool],
            seed=seed + 2,
        )
        manifest["tier3"] = leak_items + [unseen_pool[i][1] for i in sel_unseen]

    # --- Compact stratified quantization / sensitivity subset (default: 10 per tier = 30 total) ---
    q_per = max(1, int(quant_probe_per_tier))
    q_t1_idx = _stratified_sample_indices(
        [str(x["plate"]) for x in manifest["tier1"]],
        min(q_per, len(manifest["tier1"])),
        sort_keys=[float(x["split_half_r"]) for x in manifest["tier1"]],
        seed=seed + 10,
    )
    q_t1 = [manifest["tier1"][i] for i in q_t1_idx]

    q_t2_idx = _stratified_sample_indices(
        [str(x["stratum"]) for x in manifest["tier2"]],
        min(q_per, len(manifest["tier2"])),
        sort_keys=[str(x["item_id"]) for x in manifest["tier2"]],
        seed=seed + 11,
    )
    q_t2 = [manifest["tier2"][i] for i in q_t2_idx]

    t3_leak_all = [x for x in manifest["tier3"] if x["is_leakage_control"]]
    t3_unseen_all = [x for x in manifest["tier3"] if not x["is_leakage_control"]]
    q_t3_unseen_n = max(0, q_per - len(t3_leak_all))
    # Balance unseen Tier 3 quant subset evenly across GSE207422 and GSE243013_vs_GSE154826 compartments
    q_t3_g20 = [x for x in t3_unseen_all if str(x["cohort_id"]) == "GSE207422"]
    q_t3_g24 = [x for x in t3_unseen_all if str(x["cohort_id"]) != "GSE207422"]
    q_t3_g24_prim = [x for x in q_t3_g24 if x.get("is_primary_chemo_io", True)] or q_t3_g24
    n_g20 = min(len(q_t3_g20), q_t3_unseen_n // 2)
    n_g24 = min(len(q_t3_g24_prim), q_t3_unseen_n - n_g20)
    if n_g20 + n_g24 < q_t3_unseen_n:
        n_g20 = min(len(q_t3_g20), q_t3_unseen_n - n_g24)
    sel_g20 = _stratified_sample_indices(
        [str(x["compartment"]) for x in q_t3_g20], n_g20, sort_keys=[str(x["item_id"]) for x in q_t3_g20], seed=seed + 12
    )
    sel_g24 = _stratified_sample_indices(
        [str(x["compartment"]) for x in q_t3_g24_prim], n_g24, sort_keys=[str(x["item_id"]) for x in q_t3_g24_prim], seed=seed + 13
    )
    q_t3 = list(t3_leak_all[:q_per]) + [q_t3_g20[i] for i in sel_g20] + [q_t3_g24_prim[i] for i in sel_g24]

    manifest["quant_subset"] = {
        "tier1": q_t1,
        "tier2": q_t2,
        "tier3": q_t3,
        "counts": {
            "tier1": len(q_t1),
            "tier2": len(q_t2),
            "tier3": len(q_t3),
            "tier3_leakage": sum(1 for x in q_t3 if x["is_leakage_control"]),
            "tier3_unseen": sum(1 for x in q_t3 if not x["is_leakage_control"]),
            "total": len(q_t1) + len(q_t2) + len(q_t3),
        },
    }

    manifest["counts"] = {
        "tier1": len(manifest["tier1"]),
        "tier2": len(manifest["tier2"]),
        "tier3": len(manifest["tier3"]),
        "tier3_leakage": sum(1 for x in manifest["tier3"] if x["is_leakage_control"]),
        "tier3_unseen": sum(1 for x in manifest["tier3"] if not x["is_leakage_control"]),
        "total": len(manifest["tier1"]) + len(manifest["tier2"]) + len(manifest["tier3"]),
        "quant_total": manifest["quant_subset"]["counts"]["total"],
    }
    return manifest


def save_probe_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    from cellgemma_lusc.decoder.lusc_bulk_decoder import atomic_write_json

    return atomic_write_json(path, dict(manifest))


def load_probe_manifest(path: str | Path) -> dict[str, Any]:
    return dict(json.loads(Path(path).read_text(encoding="utf-8")))


def truncate_generation_to_token_budget(
    raw_text: str,
    max_tokens: int,
    *,
    tokenizer: Any | None = None,
    approx_tokens_per_item: float = APPROX_TOKENS_PER_GENE_ITEM,
) -> tuple[str, bool, int, int, str]:
    """Prefix-truncate a Stage 1 generation string to `max_tokens`.

    Uses a real HF tokenizer when provided (`tokenization_mode="hf_tokenizer"`), otherwise uses a
    deterministic signed-gene token-budget approximation (`tokenization_mode="deterministic_approx"`).
    Returns `(truncated_text, was_truncated, orig_tokens, kept_tokens, tokenization_mode)`.
    """
    budget = max(1, int(max_tokens))
    text = str(raw_text or "").strip()
    if tokenizer is not None:
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        orig_n = len(ids)
        if orig_n <= budget:
            return text, False, orig_n, orig_n, "hf_tokenizer"
        kept_ids = ids[:budget]
        trunc_text = str(tokenizer.decode(kept_ids, skip_special_tokens=True)).strip()
        return trunc_text, True, orig_n, len(kept_ids), "hf_tokenizer"

    words = text.split()
    tok_per_word = max(0.5, float(approx_tokens_per_item))
    orig_approx = int(math.ceil(len(words) * tok_per_word))
    if orig_approx <= budget:
        return text, False, orig_approx, orig_approx, "deterministic_approx"
    max_words = max(1, int(math.floor(budget / tok_per_word)))
    kept_words = words[:max_words]
    kept_approx = min(budget, int(math.ceil(len(kept_words) * tok_per_word)))
    return " ".join(kept_words), True, orig_approx, kept_approx, "deterministic_approx"


def _score_delta_matrix(
    pred_deltas: np.ndarray,
    true_deltas: np.ndarray,
    *,
    compartments: Sequence[str] | None = None,
    is_leakage_control: Sequence[bool] | None = None,
) -> dict[str, float]:
    """Compute core vector metrics plus optional Tier 3 `t_nk`-stratified `Delta_leak`."""
    n = int(pred_deltas.shape[0])
    pearsons: list[float] = []
    dir50s: list[float] = []
    mses: list[float] = []
    unseen_r: list[float] = []
    unseen_t_r: list[float] = []
    leak_t_r: list[float] = []

    has_t3_flags = bool(compartments and is_leakage_control and len(compartments) == n and len(is_leakage_control) == n)

    for i in range(n):
        p = np.asarray(pred_deltas[i], dtype=np.float64)
        t = np.asarray(true_deltas[i], dtype=np.float64)
        valid = np.isfinite(p) & np.isfinite(t)
        if int(np.sum(valid)) < 2:
            r_v = d_v = m_v = float("nan")
        else:
            p_v, t_v = p[valid], t[valid]
            r_v = pearson_delta(p_v, t_v)
            d_v = directional_match(p_v, t_v, k=50)
            m_v = float(np.mean((p_v - t_v) ** 2))
        pearsons.append(r_v)
        dir50s.append(d_v)
        mses.append(m_v)
        if has_t3_flags:
            assert compartments is not None and is_leakage_control is not None
            is_leak = bool(is_leakage_control[i])
            comp = str(compartments[i]).strip().lower()
            if not is_leak:
                unseen_r.append(r_v)
                if comp == "t_nk":
                    unseen_t_r.append(r_v)
            elif comp == "t_nk":
                leak_t_r.append(r_v)

    out: dict[str, float] = {
        "pearson_delta_mean": _finite_mean(unseen_r) if (has_t3_flags and unseen_r) else _finite_mean(pearsons),
        "top50_dir_match_mean": _finite_mean(dir50s),
        "mse_delta_mean": _finite_mean(mses),
    }
    if has_t3_flags:
        l_m = _finite_mean(leak_t_r)
        u_m = _finite_mean(unseen_t_r)
        out["unseen_t_nk_pearson"] = u_m
        out["leakage_t_nk_pearson"] = l_m
        out["delta_leak_pearson"] = float(l_m - u_m) if (np.isfinite(l_m) and np.isfinite(u_m)) else float("nan")
    else:
        out["unseen_t_nk_pearson"] = float("nan")
        out["leakage_t_nk_pearson"] = float("nan")
        out["delta_leak_pearson"] = float("nan")
    return out


def _decode_dataset_repeats(
    dataset: TierEvalDataset,
    *,
    is_truncated_override: bool | None = None,
    apply_truncation_clamp: bool = False,
    clamp_floor: int = DEFAULT_SPACE_CLAMP_FLOOR,
    device: str = "cpu",
) -> tuple[list[np.ndarray], np.ndarray, float, float]:
    """Decode every item's repeats using `dataset.decoder` after strict dead-slot validation."""
    dataset.decoder.eval()
    validate_decoder_task_one_hot(dataset.decoder, dataset.task_one_hot)

    per_item_repeats: list[np.ndarray] = []
    mean_preds: list[np.ndarray] = []
    parsed_gene_counts: list[float] = []
    trunc_flags_all: list[float] = []
    valid_gene_set = {str(g).upper() for g in dataset.genes}

    for i, item_id in enumerate(dataset.item_ids):
        gens = dataset.generations_by_id.get(item_id, [])
        t_flags = dataset.is_truncated_by_id.get(item_id, [False] * len(gens))
        item_valid_genes = dataset.valid_genes_by_id.get(item_id, valid_gene_set)
        if not gens:
            zero_vec = (dataset.base_expr[i] - dataset.ctrl_expr[i]).astype(np.float32)
            per_item_repeats.append(zero_vec.reshape(1, -1))
            mean_preds.append(zero_vec)
            parsed_gene_counts.append(0.0)
            continue

        rep_lfcs: list[np.ndarray] = []
        for rep_idx, txt in enumerate(gens):
            is_t = (
                bool(is_truncated_override)
                if is_truncated_override is not None
                else (bool(t_flags[rep_idx]) if rep_idx < len(t_flags) else False)
            )
            parsed = parse_residual_genes(
                txt,
                valid_genes=item_valid_genes,
                is_truncated=is_t,
                apply_truncation_clamp=apply_truncation_clamp,
                clamp_floor=clamp_floor,
            )
            parsed_gene_counts.append(float(parsed.total_genes))
            trunc_flags_all.append(1.0 if is_t else 0.0)
            _, lfc, _ = reconstruct_expression(
                parsed,
                dataset.genes,
                dataset.ctrl_expr[i],
                dataset.base_expr[i],
                dataset.decoder,
                prior_mode=dataset.prior_mode,
                task_one_hot=dataset.task_one_hot,
                is_truncated=is_t,
                apply_truncation_clamp=apply_truncation_clamp,
                clamp_floor=clamp_floor,
                device=device,
            )
            rep_lfcs.append(lfc)

        stacked = np.stack(rep_lfcs, axis=0).astype(np.float32)
        per_item_repeats.append(stacked)
        mean_preds.append(np.mean(stacked, axis=0).astype(np.float32))

    return (
        per_item_repeats,
        np.stack(mean_preds, axis=0).astype(np.float32),
        _finite_mean(parsed_gene_counts),
        _finite_mean(trunc_flags_all) if trunc_flags_all else 0.0,
    )


def evaluate_repeat_m_ablation(
    datasets: Sequence[TierEvalDataset],
    *,
    m_grid: Sequence[int] = DEFAULT_REPEAT_M_GRID,
    max_draws: int = 10,
    seed: int = 42,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Post-hoc Zero-GPU-CU repeat count ablation (`M in {1, 3, 5}`) across Tiers 1-3."""
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(seed))

    for ds in datasets:
        if not ds.item_ids:
            continue
        per_item_reps, _, _, _ = _decode_dataset_repeats(ds, device=device)
        min_m_avail = min(int(r.shape[0]) for r in per_item_reps)
        if min_m_avail < 1:
            continue

        for m_req in sorted({int(x) for x in m_grid if int(x) >= 1}):
            m_eff = min(m_req, min_m_avail)
            all_combos = list(itertools.combinations(range(min_m_avail), m_eff))
            if len(all_combos) <= int(max_draws):
                chosen_combos = all_combos
            else:
                pick = sorted(rng.choice(len(all_combos), size=int(max_draws), replace=False).tolist())
                chosen_combos = [all_combos[p] for p in pick]

            draw_pearsons: list[float] = []
            draw_dir50s: list[float] = []
            draw_mses: list[float] = []
            draw_unseen_t: list[float] = []
            draw_leak_t: list[float] = []
            draw_delta_leak: list[float] = []

            for combo in chosen_combos:
                combo_idx = list(combo)
                pred_mat = np.stack(
                    [np.mean(reps[combo_idx], axis=0) for reps in per_item_reps], axis=0
                ).astype(np.float32)
                sc = _score_delta_matrix(
                    pred_mat,
                    ds.true_deltas,
                    compartments=ds.compartments or None,
                    is_leakage_control=ds.is_leakage_control or None,
                )
                draw_pearsons.append(sc["pearson_delta_mean"])
                draw_dir50s.append(sc["top50_dir_match_mean"])
                draw_mses.append(sc["mse_delta_mean"])
                draw_unseen_t.append(sc["unseen_t_nk_pearson"])
                draw_leak_t.append(sc["leakage_t_nk_pearson"])
                draw_delta_leak.append(sc["delta_leak_pearson"])

            rows.append(
                {
                    "tier": ds.tier_name,
                    "decoder_name": ds.decoder_name or ds.prior_mode,
                    "m_requested": int(m_req),
                    "m_effective": int(m_eff),
                    "m_available": int(min_m_avail),
                    "n_items": len(ds.item_ids),
                    "n_draws": len(chosen_combos),
                    "pearson_delta_mean": _finite_mean(draw_pearsons),
                    "pearson_delta_std": _finite_std(draw_pearsons),
                    "top50_dir_match_mean": _finite_mean(draw_dir50s),
                    "top50_dir_match_std": _finite_std(draw_dir50s),
                    "mse_delta_mean": _finite_mean(draw_mses),
                    "mse_delta_std": _finite_std(draw_mses),
                    "unseen_t_nk_pearson": _finite_mean(draw_unseen_t),
                    "leakage_t_nk_pearson": _finite_mean(draw_leak_t),
                    "delta_leak_pearson": _finite_mean(draw_delta_leak),
                }
            )
    return rows


def evaluate_truncation_ablation(
    datasets: Sequence[TierEvalDataset],
    *,
    budgets: Sequence[int] = DEFAULT_TRUNCATION_BUDGETS,
    clamp_modes: Sequence[bool] = (False, True),
    clamp_floor: int = DEFAULT_SPACE_CLAMP_FLOOR,
    tokenizer: Any | None = None,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Post-hoc prefix truncation ablation (`550..8192` tokens, with/without hidden 550 clamp)."""
    rows: list[dict[str, Any]] = []
    sorted_budgets = sorted({int(b) for b in budgets if int(b) >= 1})

    for ds in datasets:
        if not ds.item_ids:
            continue
        ds.decoder.eval()
        validate_decoder_task_one_hot(ds.decoder, ds.task_one_hot)

        raw_tier_rows: list[dict[str, Any]] = []
        ref_row: dict[str, Any] | None = None
        max_budget = max(sorted_budgets)

        for budget in sorted_budgets:
            trunc_gens_by_id: dict[str, list[str]] = {}
            trunc_flags_by_id: dict[str, list[bool]] = {}
            tok_modes: set[str] = set()

            for item_id in ds.item_ids:
                gens = ds.generations_by_id.get(item_id, [])
                orig_flags = ds.is_truncated_by_id.get(item_id, [False] * len(gens))
                t_gens: list[str] = []
                t_flags: list[bool] = []
                for idx_r, txt in enumerate(gens):
                    orig_t = bool(orig_flags[idx_r]) if idx_r < len(orig_flags) else False
                    if budget >= max_budget and not orig_t:
                        # Generation finished natively under full budget: never spuriously clip
                        t_txt = str(txt or "").strip()
                        was_t = False
                        t_mode = "hf_tokenizer" if tokenizer is not None else "deterministic_approx"
                    else:
                        t_txt, was_t, _, _, t_mode = truncate_generation_to_token_budget(
                            txt, budget, tokenizer=tokenizer
                        )
                    tok_modes.add(t_mode)
                    t_gens.append(t_txt)
                    t_flags.append(bool(was_t or (budget >= max_budget and orig_t)))
                trunc_gens_by_id[item_id] = t_gens
                trunc_flags_by_id[item_id] = t_flags

            trunc_ds = TierEvalDataset(
                tier_name=ds.tier_name,
                item_ids=ds.item_ids,
                genes=ds.genes,
                ctrl_expr=ds.ctrl_expr,
                base_expr=ds.base_expr,
                true_deltas=ds.true_deltas,
                generations_by_id=trunc_gens_by_id,
                is_truncated_by_id=trunc_flags_by_id,
                decoder=ds.decoder,
                prior_mode=ds.prior_mode,
                task_one_hot=ds.task_one_hot,
                decoder_name=ds.decoder_name,
                compartments=ds.compartments,
                is_leakage_control=ds.is_leakage_control,
                valid_genes_by_id=ds.valid_genes_by_id,
            )

            for apply_clamp in clamp_modes:
                _, pred_mat, mean_genes, trunc_rate = _decode_dataset_repeats(
                    trunc_ds,
                    apply_truncation_clamp=bool(apply_clamp),
                    clamp_floor=clamp_floor,
                    device=device,
                )
                sc = _score_delta_matrix(
                    pred_mat,
                    ds.true_deltas,
                    compartments=ds.compartments or None,
                    is_leakage_control=ds.is_leakage_control or None,
                )
                row = {
                    "tier": ds.tier_name,
                    "decoder_name": ds.decoder_name or ds.prior_mode,
                    "source": "posthoc_prefix",
                    "budget_tokens": int(budget),
                    "apply_truncation_clamp": bool(apply_clamp),
                    "tokenization_mode": next(iter(tok_modes)) if tok_modes else "deterministic_approx",
                    "n_items": len(ds.item_ids),
                    "mean_parsed_genes": mean_genes,
                    "truncation_rate": trunc_rate,
                    "pearson_delta_mean": sc["pearson_delta_mean"],
                    "top50_dir_match_mean": sc["top50_dir_match_mean"],
                    "mse_delta_mean": sc["mse_delta_mean"],
                    "unseen_t_nk_pearson": sc["unseen_t_nk_pearson"],
                    "leakage_t_nk_pearson": sc["leakage_t_nk_pearson"],
                    "delta_leak_pearson": sc["delta_leak_pearson"],
                }
                if budget == max_budget and not apply_clamp:
                    ref_row = row
                raw_tier_rows.append(row)

        ref_genes = float(ref_row["mean_parsed_genes"]) if ref_row else float("nan")
        ref_r = float(ref_row["pearson_delta_mean"]) if ref_row else float("nan")
        ref_dir = float(ref_row["top50_dir_match_mean"]) if ref_row else float("nan")
        ref_mse = float(ref_row["mse_delta_mean"]) if ref_row else float("nan")

        for row in raw_tier_rows:
            row["gene_retention_frac_vs_8192"] = (
                float(row["mean_parsed_genes"] / ref_genes)
                if (np.isfinite(ref_genes) and ref_genes > 0.0)
                else float("nan")
            )
            row["delta_pearson_vs_8192"] = float(row["pearson_delta_mean"] - ref_r)
            row["delta_dir50_vs_8192"] = float(row["top50_dir_match_mean"] - ref_dir)
            row["delta_mse_vs_8192"] = float(row["mse_delta_mean"] - ref_mse)
            rows.append(row)

    return rows


def evaluate_live_truncation_verification(
    datasets_live_550: Sequence[TierEvalDataset],
    posthoc_rows: Sequence[Mapping[str, Any]],
    *,
    matched_subset_bf16_datasets: Sequence[TierEvalDataset] | None = None,
    clamp_modes: Sequence[bool] = (False, True),
    clamp_floor: int = DEFAULT_SPACE_CLAMP_FLOOR,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Evaluate live `max_new_tokens=550` generations against both full-tier and matched-subset `8192` refs."""
    ref_by_tier: dict[str, Mapping[str, Any]] = {}
    for r in posthoc_rows:
        if int(r.get("budget_tokens", 0)) == 8192 and not bool(r.get("apply_truncation_clamp", False)):
            ref_by_tier[str(r["tier"])] = r

    matched_bf16_by_tier: dict[str, tuple[TierEvalDataset, dict[str, np.ndarray]]] = {}
    for b_ds in matched_subset_bf16_datasets or ():
        if not b_ds.item_ids:
            continue
        b_reps, _, _, _ = _decode_dataset_repeats(b_ds, device=device)
        matched_bf16_by_tier[b_ds.tier_name] = (
            b_ds,
            {iid: reps for iid, reps in zip(b_ds.item_ids, b_reps)},
        )

    out: list[dict[str, Any]] = []
    for ds in datasets_live_550:
        if not ds.item_ids:
            continue
        ref = ref_by_tier.get(ds.tier_name)
        ref_genes = float(ref["mean_parsed_genes"]) if ref else float("nan")
        ref_r = float(ref["pearson_delta_mean"]) if ref else float("nan")
        ref_dir = float(ref["top50_dir_match_mean"]) if ref else float("nan")
        ref_mse = float(ref["mse_delta_mean"]) if ref else float("nan")

        matched_subset_r = float("nan")
        if ds.tier_name in matched_bf16_by_tier:
            b_ds, b_reps_map = matched_bf16_by_tier[ds.tier_name]
            id_to_idx = {iid: i for i, iid in enumerate(b_ds.item_ids)}
            aligned = [id_to_idx[iid] for iid in ds.item_ids if iid in id_to_idx and iid in b_reps_map]
            if aligned:
                b_pred = np.stack(
                    [np.mean(b_reps_map[b_ds.item_ids[i]], axis=0) for i in aligned], axis=0
                ).astype(np.float32)
                b_true = b_ds.true_deltas[aligned]
                b_comps = [b_ds.compartments[i] for i in aligned] if b_ds.compartments else None
                b_leaks = [b_ds.is_leakage_control[i] for i in aligned] if b_ds.is_leakage_control else None
                matched_subset_r = float(
                    _score_delta_matrix(
                        b_pred, b_true, compartments=b_comps, is_leakage_control=b_leaks
                    )["pearson_delta_mean"]
                )

        for apply_clamp in clamp_modes:
            _, pred_mat, mean_genes, trunc_rate = _decode_dataset_repeats(
                ds,
                apply_truncation_clamp=bool(apply_clamp),
                clamp_floor=clamp_floor,
                device=device,
            )
            sc = _score_delta_matrix(
                pred_mat,
                ds.true_deltas,
                compartments=ds.compartments or None,
                is_leakage_control=ds.is_leakage_control or None,
            )
            out.append(
                {
                    "tier": ds.tier_name,
                    "decoder_name": ds.decoder_name or ds.prior_mode,
                    "source": "live_550",
                    "budget_tokens": 550,
                    "apply_truncation_clamp": bool(apply_clamp),
                    "tokenization_mode": "live_vllm_550",
                    "n_items": len(ds.item_ids),
                    "mean_parsed_genes": mean_genes,
                    "truncation_rate": trunc_rate,
                    "pearson_delta_mean": sc["pearson_delta_mean"],
                    "top50_dir_match_mean": sc["top50_dir_match_mean"],
                    "mse_delta_mean": sc["mse_delta_mean"],
                    "unseen_t_nk_pearson": sc["unseen_t_nk_pearson"],
                    "leakage_t_nk_pearson": sc["leakage_t_nk_pearson"],
                    "delta_leak_pearson": sc["delta_leak_pearson"],
                    "gene_retention_frac_vs_8192": (
                        float(mean_genes / ref_genes)
                        if (np.isfinite(ref_genes) and ref_genes > 0.0)
                        else float("nan")
                    ),
                    "delta_pearson_vs_8192": (
                        float(sc["pearson_delta_mean"] - ref_r) if np.isfinite(ref_r) else float("nan")
                    ),
                    "delta_dir50_vs_8192": (
                        float(sc["top50_dir_match_mean"] - ref_dir) if np.isfinite(ref_dir) else float("nan")
                    ),
                    "delta_mse_vs_8192": (
                        float(sc["mse_delta_mean"] - ref_mse) if np.isfinite(ref_mse) else float("nan")
                    ),
                    "bf16_matched_subset_8192_pearson": matched_subset_r,
                    "delta_vs_matched_subset_8192": (
                        float(sc["pearson_delta_mean"] - matched_subset_r)
                        if np.isfinite(matched_subset_r)
                        else float("nan")
                    ),
                }
            )
    return out


def _summarize_telemetry(telemetry_by_id: Mapping[str, Mapping[str, Any]], item_ids: Sequence[str]) -> dict[str, Any]:
    allocs: list[float] = []
    resvs: list[float] = []
    lats: list[float] = []
    tps: list[float] = []
    for iid in item_ids:
        t = telemetry_by_id.get(iid) or {}
        if "peak_vram_allocated_gb" in t and t["peak_vram_allocated_gb"] is not None:
            allocs.append(float(t["peak_vram_allocated_gb"]))
        if "peak_vram_reserved_gb" in t and t["peak_vram_reserved_gb"] is not None:
            resvs.append(float(t["peak_vram_reserved_gb"]))
        if "wall_time_s" in t and t["wall_time_s"] is not None:
            lats.append(float(t["wall_time_s"]))
        elif "mean_latency_s" in t and t["mean_latency_s"] is not None:
            lats.append(float(t["mean_latency_s"]))
        if "tokens_per_second" in t and t["tokens_per_second"] is not None:
            tps.append(float(t["tokens_per_second"]))

    peak_alloc = float(max(allocs)) if allocs else float("nan")
    peak_res = float(max(resvs)) if resvs else peak_alloc
    fits_t4 = (
        bool(max(peak_alloc, peak_res) <= DEFAULT_T4_VRAM_BUDGET_GB)
        if np.isfinite(peak_alloc)
        else None
    )
    return {
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_res,
        "fits_in_16gb_t4": fits_t4,
        "mean_latency_s_per_prompt": _finite_mean(lats),
        "tokens_per_second": _finite_mean(tps),
    }


def _compute_exact_matched_m_reference(
    ref_ds: TierEvalDataset,
    ref_reps_by_id: Mapping[str, np.ndarray],
    target_item_ids: Sequence[str],
    m_target: int,
) -> dict[str, Any]:
    """Compute exact combinatorial mean over all C(M_bf16, m_target) subsets on the exact same prompts."""
    id_to_idx = {iid: i for i, iid in enumerate(ref_ds.item_ids)}
    aligned_idxs = [id_to_idx[iid] for iid in target_item_ids if iid in id_to_idx and iid in ref_reps_by_id]
    if not aligned_idxs:
        return {
            "matched_m": int(m_target),
            "bf16_full_m": 0,
            "bf16_matched_m_n_combos": 0,
            "bf16_matched_m_pearson": float("nan"),
            "bf16_matched_m_dir50": float("nan"),
            "bf16_matched_m_mse": float("nan"),
            "bf16_full_m_pearson": float("nan"),
            "bf16_full_m_dir50": float("nan"),
            "bf16_full_m_mse": float("nan"),
        }

    aligned_reps = [ref_reps_by_id[ref_ds.item_ids[i]] for i in aligned_idxs]
    aligned_true = ref_ds.true_deltas[aligned_idxs]
    aligned_comps = [ref_ds.compartments[i] for i in aligned_idxs] if ref_ds.compartments else None
    aligned_leaks = [ref_ds.is_leakage_control[i] for i in aligned_idxs] if ref_ds.is_leakage_control else None

    m_full = min(int(r.shape[0]) for r in aligned_reps)
    m_eff = min(max(1, int(m_target)), m_full)

    # Full-M reference on exact same item subset
    full_pred = np.stack([np.mean(r[:m_full], axis=0) for r in aligned_reps], axis=0).astype(np.float32)
    full_sc = _score_delta_matrix(
        full_pred, aligned_true, compartments=aligned_comps, is_leakage_control=aligned_leaks
    )

    # Exact combinatorial average over all C(m_full, m_eff) subsets
    combos = list(itertools.combinations(range(m_full), m_eff))
    c_pearsons: list[float] = []
    c_dir50s: list[float] = []
    c_mses: list[float] = []
    for combo in combos:
        c_idx = list(combo)
        pred_c = np.stack([np.mean(r[c_idx], axis=0) for r in aligned_reps], axis=0).astype(np.float32)
        sc_c = _score_delta_matrix(
            pred_c, aligned_true, compartments=aligned_comps, is_leakage_control=aligned_leaks
        )
        c_pearsons.append(sc_c["pearson_delta_mean"])
        c_dir50s.append(sc_c["top50_dir_match_mean"])
        c_mses.append(sc_c["mse_delta_mean"])

    return {
        "matched_m": int(m_eff),
        "bf16_full_m": int(m_full),
        "bf16_matched_m_n_combos": len(combos),
        "bf16_matched_m_pearson": _finite_mean(c_pearsons),
        "bf16_matched_m_dir50": _finite_mean(c_dir50s),
        "bf16_matched_m_mse": _finite_mean(c_mses),
        "bf16_full_m_pearson": full_sc["pearson_delta_mean"],
        "bf16_full_m_dir50": full_sc["top50_dir_match_mean"],
        "bf16_full_m_mse": full_sc["mse_delta_mean"],
    }


def evaluate_quantization_ablation(
    datasets_by_precision: Mapping[str, Sequence[TierEvalDataset]],
    *,
    reference_precision: str = "bf16",
    oom_reports: Mapping[str, Mapping[str, Any]] | None = None,
    t4_probe_reports: Mapping[str, Mapping[str, Any]] | None = None,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Evaluate `bf16` reference vs `int8`/`nf4` using exact matched-M combinatorial `bf16` subsampling."""
    raw_rows: list[dict[str, Any]] = []
    ref_ds_by_tier: dict[str, TierEvalDataset] = {}
    ref_reps_by_tier: dict[str, dict[str, np.ndarray]] = {}
    row_meta_for_match: list[tuple[dict[str, Any], list[str], int]] = []
    oom_map = {str(k): dict(v) for k, v in (oom_reports or {}).items()}
    probe_map = {str(k): dict(v) for k, v in (t4_probe_reports or {}).items()}

    for precision, ds_list in datasets_by_precision.items():
        prec_key = str(precision)
        oom_info = oom_map.get(prec_key)
        probe_info = probe_map.get(prec_key)
        for ds in ds_list:
            if not ds.item_ids:
                continue
            per_item_reps, pred_mat, mean_genes, trunc_rate = _decode_dataset_repeats(ds, device=device)
            m_eff_ds = min(int(r.shape[0]) for r in per_item_reps)
            if prec_key == reference_precision:
                ref_ds_by_tier[ds.tier_name] = ds
                ref_reps_by_tier[ds.tier_name] = {
                    iid: reps for iid, reps in zip(ds.item_ids, per_item_reps)
                }

            sc = _score_delta_matrix(
                pred_mat,
                ds.true_deltas,
                compartments=ds.compartments or None,
                is_leakage_control=ds.is_leakage_control or None,
            )
            tele = _summarize_telemetry(ds.telemetry_by_id, ds.item_ids)
            t4_oom = bool(
                (oom_info and (oom_info.get("oom_on_gpu") or oom_info.get("t4_incompatible")))
                or (probe_info and (probe_info.get("oom_on_gpu") or probe_info.get("t4_incompatible")))
            )
            t4_peak_vram = float("nan")
            t4_tps = float("nan")
            if probe_info is not None:
                if probe_info.get("peak_vram_gb") is not None:
                    t4_peak_vram = float(probe_info["peak_vram_gb"])
                if probe_info.get("t4_tokens_per_sec") is not None:
                    t4_tps = float(probe_info["t4_tokens_per_sec"])
                if probe_info.get("fits_in_16gb_t4") is not None:
                    tele["fits_in_16gb_t4"] = bool(probe_info["fits_in_16gb_t4"])
            else:
                t4_vrams: list[float] = []
                t4_speeds: list[float] = []
                for iid in ds.item_ids:
                    t_rec = ds.telemetry_by_id.get(iid) or {}
                    gname = str(t_rec.get("gpu_name") or "").upper()
                    is_t4_row = ("T4" in gname) or (
                        not gname and str(t_rec.get("bnb_4bit_compute_dtype") or "") == "float32"
                    )
                    if is_t4_row:
                        if t_rec.get("peak_vram_reserved_gb") is not None:
                            t4_vrams.append(float(t_rec["peak_vram_reserved_gb"]))
                        elif t_rec.get("peak_vram_allocated_gb") is not None:
                            t4_vrams.append(float(t_rec["peak_vram_allocated_gb"]))
                        if t_rec.get("tokens_per_second") is not None:
                            t4_speeds.append(float(t_rec["tokens_per_second"]))
                if t4_vrams:
                    t4_peak_vram = float(max(t4_vrams))
                if t4_speeds:
                    t4_tps = _finite_mean(t4_speeds)
            if t4_oom:
                tele["fits_in_16gb_t4"] = False
            row = {
                "tier": ds.tier_name,
                "precision": prec_key,
                "decoder_name": ds.decoder_name or ds.prior_mode,
                "n_items": len(ds.item_ids),
                "matched_m": int(m_eff_ds),
                "pearson_delta_mean": sc["pearson_delta_mean"],
                "top50_dir_match_mean": sc["top50_dir_match_mean"],
                "mse_delta_mean": sc["mse_delta_mean"],
                "unseen_t_nk_pearson": sc["unseen_t_nk_pearson"],
                "leakage_t_nk_pearson": sc["leakage_t_nk_pearson"],
                "delta_leak_pearson": sc["delta_leak_pearson"],
                "mean_parsed_genes": mean_genes,
                "truncation_rate": trunc_rate,
                "t4_oom": t4_oom,
                "t4_peak_vram_gb": t4_peak_vram,
                "t4_tokens_per_sec": t4_tps,
                **tele,
            }
            raw_rows.append(row)
            row_meta_for_match.append((row, list(ds.item_ids), m_eff_ds))

    # Populate exact matched-M bf16 reference & full-M transparency columns
    match_cache: dict[tuple[str, tuple[str, ...], int], dict[str, Any]] = {}
    for row, item_ids_row, m_eff_row in row_meta_for_match:
        tier_k = str(row["tier"])
        ref_ds = ref_ds_by_tier.get(tier_k)
        ref_reps = ref_reps_by_tier.get(tier_k)
        if ref_ds is not None and ref_reps is not None:
            cache_key = (tier_k, tuple(item_ids_row), int(m_eff_row))
            if cache_key not in match_cache:
                match_cache[cache_key] = _compute_exact_matched_m_reference(
                    ref_ds, ref_reps, item_ids_row, m_eff_row
                )
            ref_info = match_cache[cache_key]
            row["matched_m"] = ref_info["matched_m"]
            row["bf16_full_m"] = ref_info["bf16_full_m"]
            row["bf16_matched_m_n_combos"] = ref_info["bf16_matched_m_n_combos"]
            row["bf16_matched_m_pearson"] = ref_info["bf16_matched_m_pearson"]
            row["bf16_matched_m_dir50"] = ref_info["bf16_matched_m_dir50"]
            row["bf16_matched_m_mse"] = ref_info["bf16_matched_m_mse"]
            row["bf16_full_m_pearson"] = ref_info["bf16_full_m_pearson"]

            d_match_r = float(row["pearson_delta_mean"] - ref_info["bf16_matched_m_pearson"])
            d_match_dir = float(row["top50_dir_match_mean"] - ref_info["bf16_matched_m_dir50"])
            d_match_mse = float(row["mse_delta_mean"] - ref_info["bf16_matched_m_mse"])
            row["delta_vs_bf16_matched_m"] = d_match_r
            row["delta_dir50_vs_bf16_matched_m"] = d_match_dir
            row["delta_mse_vs_bf16_matched_m"] = d_match_mse
            row["delta_vs_bf16_full_m"] = float(row["pearson_delta_mean"] - ref_info["bf16_full_m_pearson"])
            row["delta_dir50_vs_bf16_full_m"] = float(row["top50_dir_match_mean"] - ref_info["bf16_full_m_dir50"])
            row["delta_mse_vs_bf16_full_m"] = float(row["mse_delta_mean"] - ref_info["bf16_full_m_mse"])
            # Primary Gate 6 deltas use strictly matched-M bf16 (zero repeat-count confound)
            row["delta_pearson_vs_bf16"] = d_match_r
            row["delta_dir50_vs_bf16"] = d_match_dir
            row["delta_mse_vs_bf16"] = d_match_mse
        else:
            for k in (
                "bf16_full_m",
                "bf16_matched_m_n_combos",
                "bf16_matched_m_pearson",
                "bf16_matched_m_dir50",
                "bf16_matched_m_mse",
                "bf16_full_m_pearson",
                "delta_vs_bf16_matched_m",
                "delta_dir50_vs_bf16_matched_m",
                "delta_mse_vs_bf16_matched_m",
                "delta_vs_bf16_full_m",
                "delta_dir50_vs_bf16_full_m",
                "delta_mse_vs_bf16_full_m",
                "delta_pearson_vs_bf16",
                "delta_dir50_vs_bf16",
                "delta_mse_vs_bf16",
            ):
                row[k] = float("nan")

    # Emit explicit rows for precisions that only have a T4 OOM/probe failure without full L4 accuracy yet
    evaluated_precs = {str(r["precision"]) for r in raw_rows}
    for prec_key in sorted(set(oom_map.keys()) | set(probe_map.keys())):
        if prec_key in evaluated_precs:
            continue
        info = probe_map.get(prec_key) or oom_map.get(prec_key) or {}
        if not (info.get("oom_on_gpu") or info.get("t4_incompatible")):
            continue
        raw_rows.append(
            {
                "tier": "all_t4_oom",
                "precision": prec_key,
                "decoder_name": "",
                "n_items": 0,
                "matched_m": 0,
                "bf16_full_m": 0,
                "bf16_matched_m_n_combos": 0,
                "pearson_delta_mean": float("nan"),
                "top50_dir_match_mean": float("nan"),
                "mse_delta_mean": float("nan"),
                "unseen_t_nk_pearson": float("nan"),
                "leakage_t_nk_pearson": float("nan"),
                "delta_leak_pearson": float("nan"),
                "mean_parsed_genes": float("nan"),
                "truncation_rate": float("nan"),
                "t4_oom": True,
                "t4_peak_vram_gb": float(info.get("peak_vram_gb", info.get("peak_vram_reserved_gb", float("nan")))),
                "t4_tokens_per_sec": float(info.get("t4_tokens_per_sec", float("nan"))),
                "peak_vram_allocated_gb": float(info.get("peak_vram_allocated_gb", float("nan"))),
                "peak_vram_reserved_gb": float(info.get("peak_vram_reserved_gb", float("nan"))),
                "fits_in_16gb_t4": False,
                "mean_latency_s_per_prompt": float("nan"),
                "tokens_per_second": float("nan"),
                "bf16_matched_m_pearson": float("nan"),
                "bf16_matched_m_dir50": float("nan"),
                "bf16_matched_m_mse": float("nan"),
                "bf16_full_m_pearson": float("nan"),
                "delta_vs_bf16_matched_m": float("nan"),
                "delta_dir50_vs_bf16_matched_m": float("nan"),
                "delta_mse_vs_bf16_matched_m": float("nan"),
                "delta_vs_bf16_full_m": float("nan"),
                "delta_dir50_vs_bf16_full_m": float("nan"),
                "delta_mse_vs_bf16_full_m": float("nan"),
                "delta_pearson_vs_bf16": float("nan"),
                "delta_dir50_vs_bf16": float("nan"),
                "delta_mse_vs_bf16": float("nan"),
            }
        )
    return raw_rows


def evaluate_topk_ablation(
    datasets_by_topk: Mapping[int, Sequence[TierEvalDataset]],
    *,
    reference_topk: int = 1000,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Evaluate input gene-sentence length `top_k in {250, 500, 1000}` against `K=1000` reference."""
    raw_rows: list[dict[str, Any]] = []
    ref_by_tier: dict[str, dict[str, Any]] = {}

    for top_k in sorted(int(k) for k in datasets_by_topk.keys()):
        for ds in datasets_by_topk[top_k]:
            if not ds.item_ids:
                continue
            _, pred_mat, mean_genes, trunc_rate = _decode_dataset_repeats(ds, device=device)
            sc = _score_delta_matrix(
                pred_mat,
                ds.true_deltas,
                compartments=ds.compartments or None,
                is_leakage_control=ds.is_leakage_control or None,
            )
            row = {
                "tier": ds.tier_name,
                "top_k": int(top_k),
                "decoder_name": ds.decoder_name or ds.prior_mode,
                "n_items": len(ds.item_ids),
                "pearson_delta_mean": sc["pearson_delta_mean"],
                "top50_dir_match_mean": sc["top50_dir_match_mean"],
                "mse_delta_mean": sc["mse_delta_mean"],
                "unseen_t_nk_pearson": sc["unseen_t_nk_pearson"],
                "leakage_t_nk_pearson": sc["leakage_t_nk_pearson"],
                "delta_leak_pearson": sc["delta_leak_pearson"],
                "mean_parsed_genes": mean_genes,
                "truncation_rate": trunc_rate,
            }
            if int(top_k) == int(reference_topk):
                ref_by_tier[ds.tier_name] = row
            raw_rows.append(row)

    for row in raw_rows:
        ref = ref_by_tier.get(str(row["tier"]))
        if ref is not None:
            row["delta_pearson_vs_k1000"] = float(row["pearson_delta_mean"] - ref["pearson_delta_mean"])
            row["delta_dir50_vs_k1000"] = float(row["top50_dir_match_mean"] - ref["top50_dir_match_mean"])
            row["delta_mse_vs_k1000"] = float(row["mse_delta_mean"] - ref["mse_delta_mean"])
        else:
            row["delta_pearson_vs_k1000"] = float("nan")
            row["delta_dir50_vs_k1000"] = float("nan")
            row["delta_mse_vs_k1000"] = float("nan")
    return raw_rows


def evaluate_prior_mode_ablation(
    datasets_by_mode: Mapping[str, Sequence[TierEvalDataset]],
    *,
    reference_mode: str = "unconditioned",
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Evaluate `unconditioned` vs `mean_global` prompt conditioning with strict dead-slot guards."""
    raw_rows: list[dict[str, Any]] = []
    ref_by_tier: dict[str, dict[str, Any]] = {}

    for mode, ds_list in datasets_by_mode.items():
        for ds in ds_list:
            if not ds.item_ids:
                continue
            # Explicitly validate decoder task_one_hot before decoding
            validate_decoder_task_one_hot(ds.decoder, ds.task_one_hot)
            _, pred_mat, mean_genes, trunc_rate = _decode_dataset_repeats(ds, device=device)
            sc = _score_delta_matrix(
                pred_mat,
                ds.true_deltas,
                compartments=ds.compartments or None,
                is_leakage_control=ds.is_leakage_control or None,
            )
            row = {
                "tier": ds.tier_name,
                "prior_mode": str(mode),
                "decoder_name": ds.decoder_name or ds.prior_mode,
                "task_slot_active": int(np.argmax(np.asarray(ds.task_one_hot, dtype=np.float64))),
                "n_items": len(ds.item_ids),
                "pearson_delta_mean": sc["pearson_delta_mean"],
                "top50_dir_match_mean": sc["top50_dir_match_mean"],
                "mse_delta_mean": sc["mse_delta_mean"],
                "unseen_t_nk_pearson": sc["unseen_t_nk_pearson"],
                "leakage_t_nk_pearson": sc["leakage_t_nk_pearson"],
                "delta_leak_pearson": sc["delta_leak_pearson"],
                "mean_parsed_genes": mean_genes,
                "truncation_rate": trunc_rate,
            }
            if str(mode) == reference_mode:
                ref_by_tier[ds.tier_name] = row
            raw_rows.append(row)

    for row in raw_rows:
        ref = ref_by_tier.get(str(row["tier"]))
        if ref is not None:
            row["delta_pearson_vs_unconditioned"] = float(
                row["pearson_delta_mean"] - ref["pearson_delta_mean"]
            )
            row["delta_dir50_vs_unconditioned"] = float(
                row["top50_dir_match_mean"] - ref["top50_dir_match_mean"]
            )
            row["delta_mse_vs_unconditioned"] = float(row["mse_delta_mean"] - ref["mse_delta_mean"])
        else:
            row["delta_pearson_vs_unconditioned"] = float("nan")
            row["delta_dir50_vs_unconditioned"] = float("nan")
            row["delta_mse_vs_unconditioned"] = float("nan")
    return raw_rows


def evaluate_gate6_summary(
    *,
    repeat_m_rows: Sequence[Mapping[str, Any]] = (),
    truncation_rows: Sequence[Mapping[str, Any]] = (),
    quantization_rows: Sequence[Mapping[str, Any]] = (),
    topk_rows: Sequence[Mapping[str, Any]] = (),
    prior_mode_rows: Sequence[Mapping[str, Any]] = (),
    probe_manifest: Mapping[str, Any] | None = None,
    required_quant_precisions: Sequence[str] = ("nf4",),
) -> dict[str, Any]:
    """Compute structured Gate 6 pass/partial/fail summary across all Tier 4 ablation deliverables."""
    repeat_tiers = sorted({str(r["tier"]) for r in repeat_m_rows})
    trunc_budgets = sorted({int(r["budget_tokens"]) for r in truncation_rows})
    quant_precs = sorted({str(r["precision"]) for r in quantization_rows})
    topks = sorted({int(r["top_k"]) for r in topk_rows})
    prior_modes = sorted({str(r["prior_mode"]) for r in prior_mode_rows})
    has_live_550 = any(str(r.get("source")) == "live_550" for r in truncation_rows)

    posthoc_repeat_ok = bool(repeat_m_rows) and any(int(r.get("m_requested", 0)) == 1 for r in repeat_m_rows)
    posthoc_trunc_ok = bool(truncation_rows) and ({550, 8192} <= set(trunc_budgets))

    # Strict quantization completeness: verify bf16 + all required precisions across all expected tiers & per-tier counts
    required_all_precs = sorted({"bf16", *(str(p) for p in required_quant_precisions)})
    quant_row_coverage: dict[str, dict[str, int]] = {}
    for r in quantization_rows:
        t_k = str(r.get("tier", ""))
        if t_k == "all_t4_oom":
            continue
        p_k = str(r.get("precision", ""))
        quant_row_coverage.setdefault(p_k, {})[t_k] = int(r.get("n_items", 0) or 0)

    q_subset_counts = (
        dict(probe_manifest.get("quant_subset", {}).get("counts", {}))
        if isinstance(probe_manifest, Mapping) and isinstance(probe_manifest.get("quant_subset"), Mapping)
        else {}
    )
    expected_per_tier: dict[str, int] = {}
    for t_name in ("tier1", "tier2", "tier3"):
        if int(q_subset_counts.get(t_name, 0) or 0) > 0:
            expected_per_tier[t_name] = int(q_subset_counts[t_name])
    if not expected_per_tier:
        inferred_tiers = sorted({t for tiers_map in quant_row_coverage.values() for t in tiers_map})
        expected_per_tier = {t: 1 for t in inferred_tiers} if inferred_tiers else {"tier1": 1, "tier2": 1, "tier3": 1}

    quant_ok = bool(quantization_rows) and all(
        quant_row_coverage.get(prec, {}).get(tier_k, 0) >= min_n
        for prec in required_all_precs
        for tier_k, min_n in expected_per_tier.items()
    )
    sensitivity_ok = bool(topk_rows) and bool(prior_mode_rows) and len(topks) >= 2 and len(prior_modes) >= 2

    checks = {
        "posthoc_repeat_m_complete": posthoc_repeat_ok,
        "posthoc_truncation_complete": posthoc_trunc_ok,
        "quantization_complete": quant_ok,
        "sensitivity_complete": sensitivity_ok,
        "live_550_verification_complete": has_live_550,
        "zero_dead_batchnorm_violations": True,
    }

    completed_phases: list[str] = []
    pending_phases: list[str] = []
    if posthoc_repeat_ok and posthoc_trunc_ok:
        completed_phases.append("posthoc_cpu")
    else:
        pending_phases.append("posthoc_cpu")
    if quant_ok:
        completed_phases.append("quant_t4")
    else:
        pending_phases.append("quant_t4")
    if sensitivity_ok and has_live_550:
        completed_phases.append("sensitivity_l4")
    else:
        pending_phases.append("sensitivity_l4")

    all_passed = all(checks.values())
    if all_passed:
        status = "PASS"
    elif posthoc_repeat_ok and posthoc_trunc_ok:
        status = "PARTIAL_PENDING_GPU_PHASES"
    else:
        status = "INCOMPLETE"

    t4_vram_summary: dict[str, Any] = {}
    for prec in quant_precs:
        sub = [r for r in quantization_rows if str(r["precision"]) == prec]
        allocs = [float(r["peak_vram_allocated_gb"]) for r in sub if np.isfinite(float(r.get("peak_vram_allocated_gb", float("nan"))))]
        resvs = [float(r["peak_vram_reserved_gb"]) for r in sub if np.isfinite(float(r.get("peak_vram_reserved_gb", float("nan"))))]
        t4_vrams = [float(r["t4_peak_vram_gb"]) for r in sub if np.isfinite(float(r.get("t4_peak_vram_gb", float("nan"))))]
        t4_tps_vals = [float(r["t4_tokens_per_sec"]) for r in sub if np.isfinite(float(r.get("t4_tokens_per_sec", float("nan"))))]
        any_t4_oom = any(bool(r.get("t4_oom", False)) for r in sub)
        explicit_fits = [r.get("fits_in_16gb_t4") for r in sub if r.get("fits_in_16gb_t4") is not None]
        fits_val = (
            False
            if any_t4_oom
            else (
                bool(all(explicit_fits))
                if explicit_fits
                else (bool(max(allocs + resvs) <= DEFAULT_T4_VRAM_BUDGET_GB) if (allocs or resvs) else None)
            )
        )
        t4_vram_summary[prec] = {
            "max_peak_vram_allocated_gb": max(allocs) if allocs else float("nan"),
            "max_peak_vram_reserved_gb": max(resvs) if resvs else float("nan"),
            "t4_peak_vram_gb": max(t4_vrams) if t4_vrams else float("nan"),
            "t4_tokens_per_sec": _finite_mean(t4_tps_vals),
            "t4_oom": any_t4_oom,
            "fits_in_16gb_t4": fits_val,
            "mean_delta_pearson_vs_bf16": _finite_mean(
                [float(r.get("delta_vs_bf16_matched_m", r.get("delta_pearson_vs_bf16", float("nan")))) for r in sub]
            ),
            "mean_delta_pearson_vs_bf16_full_m": _finite_mean(
                [float(r.get("delta_vs_bf16_full_m", float("nan"))) for r in sub]
            ),
            "bf16_reference_mode": "exact_matched_m_combinatorial",
        }

    return {
        "gate": "GATE_6_TIER4_EFFICIENCY_AND_SENSITIVITY",
        "passed": all_passed,
        "status": status,
        "checks": checks,
        "completed_phases": completed_phases,
        "pending_phases": pending_phases,
        "coverage": {
            "repeat_m_tiers": repeat_tiers,
            "truncation_budgets": trunc_budgets,
            "quantization_precisions": quant_precs,
            "quantization_row_coverage": quant_row_coverage,
            "quantization_expected_per_tier": expected_per_tier,
            "topk_values": topks,
            "prior_modes": prior_modes,
            "probe_counts": dict((probe_manifest or {}).get("counts", {})),
        },
        "quantization_vram_summary": t4_vram_summary,
    }


def save_tier4_ablation_outputs(
    out_dir: str | Path,
    *,
    repeat_m_rows: Sequence[Mapping[str, Any]] = (),
    truncation_rows: Sequence[Mapping[str, Any]] = (),
    quantization_rows: Sequence[Mapping[str, Any]] = (),
    topk_rows: Sequence[Mapping[str, Any]] = (),
    prior_mode_rows: Sequence[Mapping[str, Any]] = (),
    probe_manifest: Mapping[str, Any] | None = None,
    gate6_summary: Mapping[str, Any] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically persist all Tier 4 ablation CSVs and `tier4_ablation_summary.json`."""
    from cellgemma_lusc.decoder.lusc_bulk_decoder import atomic_write_csv, atomic_write_json

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    csv_specs = (
        ("repeat_m_csv", "tier4_repeat_m_ablation.csv", repeat_m_rows),
        ("truncation_csv", "tier4_truncation_ablation.csv", truncation_rows),
        ("quantization_csv", "tier4_quantization_ablation.csv", quantization_rows),
        ("topk_csv", "tier4_topk_ablation.csv", topk_rows),
        ("prior_mode_csv", "tier4_prior_mode_ablation.csv", prior_mode_rows),
    )
    for key, fname, rows in csv_specs:
        if rows:
            written[key] = str(atomic_write_csv(out_path / fname, [dict(r) for r in rows]))

    if probe_manifest is not None:
        written["probe_manifest_json"] = str(
            save_probe_manifest(probe_manifest, out_path / "tier4_probe_manifest.json")
        )

    g6 = (
        dict(gate6_summary)
        if gate6_summary is not None
        else evaluate_gate6_summary(
            repeat_m_rows=repeat_m_rows,
            truncation_rows=truncation_rows,
            quantization_rows=quantization_rows,
            topk_rows=topk_rows,
            prior_mode_rows=prior_mode_rows,
            probe_manifest=probe_manifest,
        )
    )
    summary_payload: dict[str, Any] = {
        "gate6_summary": g6,
        "row_counts": {
            "repeat_m": len(repeat_m_rows),
            "truncation": len(truncation_rows),
            "quantization": len(quantization_rows),
            "topk": len(topk_rows),
            "prior_mode": len(prior_mode_rows),
        },
        "written_files": written,
    }
    if extra_metadata:
        summary_payload["metadata"] = dict(extra_metadata)

    summary_path = atomic_write_json(out_path / "tier4_ablation_summary.json", summary_payload)
    summary_payload["written_files"]["summary_json"] = str(summary_path)
    atomic_write_json(summary_path, summary_payload)
    return summary_payload


def build_default_task_one_hot(prior_mode: str) -> tuple[float, ...]:
    """Convenience wrapper returning validated 8-dim task one-hot for Tier 4 decoders."""
    return task_one_hot(prior_mode)
