#!/usr/bin/env python3
"""Tier 4 (Gate 6) split-phase CLI runner: post-hoc CPU, T4/L4 quantization, L4 sensitivity & eval.

Phases (`--phase`):
- `posthoc_cpu`    (Colab CPU High-RAM, 0 GPU CUs): Builds stratified cross-tier probe manifest
                   (including compact 30-prompt `quant_subset`), deduplicated probe prompts, and
                   runs full post-hoc M in {1,3,5} and max_new_tokens in {550..8192} (+/-550 clamp)
                   ablations over ALL cached Tiers 1-3 using strictly zero-leakage pretrained decoders
                   (`tahoe` for Tier 1 & Tier 2; `tisch` oh[0] for Tier 3) and the real Gemma 4 tokenizer.
- `quant_t4`       (Colab T4 16 GB GPU): Runs resumable HF `nf4` / `int8` probes on the compact
                   30-prompt `quant_subset` (M=3, batched num_return_sequences=3, pinned device_map={"": 0},
                   explicit float16 on T4 SM < 8.0), logging peak VRAM, latency, tok/s, and honest T4 OOM.
- `quant_l4`       (Colab L4 24 GB GPU): Optional L4 fallback for `int8` accuracy/VRAM measurement
                   when `int8` OOMs on 16 GB T4 (preserves `quant_int8_t4_oom.json` -> `fits_in_16gb_t4=False`).
- `sensitivity_l4` (Colab L4 24 GB GPU, bf16 vLLM): Reuses one loaded vLLM engine for `top_k in {250, 500}`,
                   `prior_mode` (`unconditioned` vs `mean_global`), live `max_new_tokens=550`, and optional
                   `--run-int8-on-l4` after vLLM closes.
- `eval_cpu`       (Colab CPU High-RAM, 0 GPU CUs): Aggregates all available phases into CSVs +
                   `tier4_ablation_summary.json` with explicit Gate 6 verdict.
- `all`            : Runs posthoc_cpu -> quant_t4 -> sensitivity_l4 -> eval_cpu sequentially.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _cand in (
    Path(__file__).resolve().parents[1] / "src" if "__file__" in globals() else None,
    Path("/content/cellgemma-lusc-bench/src"),
):
    if _cand is not None and _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        importlib.invalidate_caches()

from cellgemma_lusc.checkpoint import (  # noqa: E402
    DEFAULT_DRIVE_ROOT,
    DEFAULT_EPHEMERAL_HF_CACHE,
    JsonlCheckpointStore,
    setup_colab_paths,
    unassign_colab_runtime,
)
from cellgemma_lusc.colab_env import (  # noqa: E402
    DEFAULT_ENV_PATH,
    ensure_drive_mounted,
    load_colab_secrets,
    should_auto_unassign,
)
from cellgemma_lusc.data.geo_lusc import load_tier2_bundle  # noqa: E402
from cellgemma_lusc.data.tahoe_sw900 import load_smoke_bundle  # noqa: E402
from cellgemma_lusc.data.tier3_clinical import load_tier3_bundle  # noqa: E402
from cellgemma_lusc.decoder.expression_decoder import (  # noqa: E402
    ExpressionDecoder,
    load_pretrained_decoder,
    task_one_hot,
    validate_decoder_task_one_hot,
)
from cellgemma_lusc.decoder.lusc_bulk_decoder import atomic_write_json  # noqa: E402
from cellgemma_lusc.evaluation.tier4_ablations import (  # noqa: E402
    DEFAULT_QUANT_PRECISIONS,
    DEFAULT_REPEAT_M_GRID,
    DEFAULT_TOPK_GRID,
    DEFAULT_TRUNCATION_BUDGETS,
    TierEvalDataset,
    build_tier4_probe_manifest,
    evaluate_gate6_summary,
    evaluate_live_truncation_verification,
    evaluate_prior_mode_ablation,
    evaluate_quantization_ablation,
    evaluate_repeat_m_ablation,
    evaluate_topk_ablation,
    evaluate_truncation_ablation,
    load_probe_manifest,
    save_probe_manifest,
    save_tier4_ablation_outputs,
)
from cellgemma_lusc.inference.hf_quant_runner import (  # noqa: E402
    DEFAULT_MODEL_ID,
    HFQuantConfig,
    run_hf_quant_inference,
)
from cellgemma_lusc.inference.vllm_runner import (  # noqa: E402
    VLLMCellGemmaRunner,
    VLLMGenerationConfig,
    build_vllm_sampling_params,
    resolve_vllm_cudagraph_only,
)
from cellgemma_lusc.prompts.builder import (  # noqa: E402
    build_prompt,
    canonicalize_smiles,
    format_drug_perturbation,
    require_rdkit,
)
from cellgemma_lusc.prompts.tier2_prompts import (  # noqa: E402
    BONUS_STRATA,
    EXPLORATORY_STRATA,
    QUARANTINED_STRATUM,
    assign_tier2_eval_stratum,
    build_tier2_prompt_items,
    is_contrast_unseen_cell_line,
    load_kg_sentences,
)
from cellgemma_lusc.prompts.tier3_prompts import (  # noqa: E402
    build_tier3_prompt,
    compute_prompt_sha256,
)

DEFAULT_TIER4_SUBDIR = "results/tier4_ablations"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _atomic_write_jsonl(records: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            for rec in records:
                handle.write(json.dumps(dict(rec), ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _load_jsonl_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return list(JsonlCheckpointStore(path).iter_records())


def _first_existing(candidates: Sequence[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def resolve_drive_artifacts(drive_root: Path, args: argparse.Namespace) -> dict[str, Path | None]:
    """Auto-resolve existing Tiers 1-3 bundles and cached checkpoints on Google Drive."""
    proc = drive_root / "data" / "processed"
    preds = drive_root / "results" / "predictions"

    tier1_bundle = _first_existing(
        [
            Path(args.tier1_bundle) if getattr(args, "tier1_bundle", None) else Path("/nonexistent"),
            proc / "tier1_sw900_active_top100.npz",
            proc / "week1_sw900_active_top20_v2.npz",
        ]
    )
    tier1_ckpt = _first_existing(
        [
            Path(args.tier1_checkpoint) if getattr(args, "tier1_checkpoint", None) else Path("/nonexistent"),
            preds / "tier1_sw900_100drugs_vllm_bf16.jsonl",
            preds / "week1_sw900_vllm_bf16_v2.jsonl",
        ]
    )
    tier2_dir = _first_existing(
        [
            Path(args.tier2_dir) if getattr(args, "tier2_dir", None) else Path("/nonexistent"),
            drive_root / "tier2",
        ]
    )
    tier2_ckpt = _first_existing(
        [
            Path(args.tier2_checkpoint) if getattr(args, "tier2_checkpoint", None) else Path("/nonexistent"),
            preds / "tier2_lusc_mean_global_vllm_bf16.jsonl",
        ]
    )
    lusc_bulk_dir = _first_existing(
        [
            Path(args.lusc_bulk_decoder_dir) if getattr(args, "lusc_bulk_decoder_dir", None) else Path("/nonexistent"),
            drive_root / "results" / "decoders" / "lusc_bulk",
            drive_root / "results" / "week4_lusc_decoder" / "lusc_bulk_decoder",
        ]
    )
    tier3_dir = _first_existing(
        [
            Path(args.tier3_dir) if getattr(args, "tier3_dir", None) else Path("/nonexistent"),
            drive_root / "tier3" / "processed",
        ]
    )
    tier3_ckpt = _first_existing(
        [
            Path(args.tier3_checkpoint) if getattr(args, "tier3_checkpoint", None) else Path("/nonexistent"),
            drive_root / "results" / "tier3_clinical" / "tier3_generations.jsonl",
            (tier3_dir / "tier3_generations.jsonl") if tier3_dir is not None else Path("/nonexistent"),
        ]
    )
    return {
        "tier1_bundle": tier1_bundle,
        "tier1_ckpt": tier1_ckpt,
        "tier2_dir": tier2_dir,
        "tier2_ckpt": tier2_ckpt,
        "lusc_bulk_dir": lusc_bulk_dir,
        "tier3_dir": tier3_dir,
        "tier3_ckpt": tier3_ckpt,
    }


def _load_generations_index(
    path: Path,
    *,
    allowed_hashes: set[str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[bool]], dict[str, dict[str, Any]]]:
    gens: dict[str, list[str]] = {}
    truncs: dict[str, list[bool]] = {}
    teles: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return gens, truncs, teles
    for rec in JsonlCheckpointStore(path).iter_records():
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
        if allowed_hashes is not None:
            rec_hash = str(rec.get("prompt_sha256") or meta.get("prompt_sha256") or "").strip()
            if rec_hash not in allowed_hashes:
                continue
        keys = [
            str(rec.get("prompt_id") or "").strip(),
            str(rec.get("contrast_id") or "").strip(),
            str(meta.get("contrast_id") or "").strip(),
            str(meta.get("item_id") or "").strip(),
            str(meta.get("drug_name") or "").strip(),
        ]
        g_list = [str(x) for x in rec.get("generations", [])] if isinstance(rec.get("generations"), list) else []
        t_raw = rec.get("is_truncated") if isinstance(rec.get("is_truncated"), list) else []
        t_list = [bool(t_raw[i]) if i < len(t_raw) else False for i in range(len(g_list))]
        tele = {
            k: rec.get(k)
            for k in (
                "gpu_name",
                "device_sm",
                "bnb_4bit_compute_dtype",
                "peak_vram_allocated_gb",
                "peak_vram_reserved_gb",
                "wall_time_s",
                "mean_latency_s",
                "tokens_per_second",
                "total_generated_tokens",
            )
            if k in rec
        }
        for k in keys:
            if k:
                gens[k] = g_list
                truncs[k] = t_list
                teles[k] = tele
    return gens, truncs, teles


def _load_tier3_bundles_from_dir(tier3_dir: Path | None) -> list[Any]:
    if tier3_dir is None or not tier3_dir.is_dir():
        return []
    bundles = []
    for npz_p in sorted(tier3_dir.glob("*_contrasts.npz")):
        man_p = npz_p.with_name(npz_p.name.replace("_contrasts.npz", "_manifest.csv"))
        if man_p.is_file():
            bundles.append(load_tier3_bundle(npz_p, man_p))
    return bundles


def _load_pretrained_cpu(
    name: str,
    *,
    model_id: str,
    hf_cache_dir: Path,
    hf_token: str | None,
) -> tuple[ExpressionDecoder, dict[str, float]]:
    dec, md = load_pretrained_decoder(
        name, model_id=model_id, cache_dir=str(hf_cache_dir), hf_token=hf_token
    )
    return dec.to("cpu").eval(), md


def _align_mean_vec(genes: Sequence[str], mean_deltas: Mapping[str, float]) -> np.ndarray:
    return np.asarray([float(mean_deltas.get(str(g).upper(), 0.0)) for g in genes], dtype=np.float32)


def _build_tier1_eval_dataset(
    bundle: Any,
    ckpt_path: Path,
    decoder: ExpressionDecoder,
    mean_deltas: Mapping[str, float],
    *,
    subset_ids: set[str] | None = None,
    allowed_hashes: set[str] | None = None,
    decoder_name: str = "tahoe",
) -> TierEvalDataset | None:
    gens_idx, trunc_idx, tele_idx = _load_generations_index(ckpt_path, allowed_hashes=allowed_hashes)
    mean_vec = _align_mean_vec(bundle.genes, mean_deltas)
    item_ids, ctrl_rows, base_rows, true_rows = [], [], [], []
    gens_map, trunc_map, tele_map = {}, {}, {}

    for idx, drug in enumerate(bundle.drug_names):
        pid = f"tier1_sw900_{bundle.plates[idx]}_{drug}"
        if subset_ids is not None and pid not in subset_ids and str(drug) not in subset_ids:
            continue
        matched_key = pid if pid in gens_idx else (str(drug) if str(drug) in gens_idx else None)
        if matched_key is None or not gens_idx[matched_key]:
            continue
        ctrl = np.asarray(bundle.ctrl_expr[idx], dtype=np.float32)
        base = np.maximum(0.0, ctrl + mean_vec).astype(np.float32)
        true_d = (np.asarray(bundle.pert_expr[idx], dtype=np.float32) - ctrl).astype(np.float32)
        item_ids.append(pid)
        ctrl_rows.append(ctrl)
        base_rows.append(base)
        true_rows.append(true_d)
        gens_map[pid] = gens_idx[matched_key]
        trunc_map[pid] = trunc_idx[matched_key]
        tele_map[pid] = tele_idx.get(matched_key, {})

    if not item_ids:
        return None
    return TierEvalDataset(
        tier_name="tier1",
        item_ids=item_ids,
        genes=[str(g).upper() for g in bundle.genes],
        ctrl_expr=np.stack(ctrl_rows, axis=0),
        base_expr=np.stack(base_rows, axis=0),
        true_deltas=np.stack(true_rows, axis=0),
        generations_by_id=gens_map,
        is_truncated_by_id=trunc_map,
        decoder=decoder,
        prior_mode="mean_global",
        task_one_hot=task_one_hot("mean_global"),
        decoder_name=decoder_name,
        telemetry_by_id=tele_map,
    )


def _build_tier2_eval_dataset(
    bundle: Any,
    ckpt_path: Path,
    decoder: ExpressionDecoder,
    mean_deltas: Mapping[str, float],
    *,
    subset_ids: set[str] | None = None,
    allowed_hashes: set[str] | None = None,
    prior_mode: str = "mean_global",
    decoder_name: str = "tahoe",
) -> TierEvalDataset | None:
    """Build strictly zero-leakage Tier 2 eval dataset using pretrained `tahoe` (never in-sample `lusc_bulk`)."""
    gens_idx, trunc_idx, tele_idx = _load_generations_index(ckpt_path, allowed_hashes=allowed_hashes)
    mean_vec = _align_mean_vec(bundle.genes, mean_deltas)
    is_uncond = prior_mode in ("unconditioned", "no_prior")
    oh = task_one_hot("unconditioned" if is_uncond else "mean_global")
    validate_decoder_task_one_hot(decoder, oh)

    item_ids, ctrl_rows, base_rows, true_rows = [], [], [], []
    gens_map, trunc_map, tele_map = {}, {}, {}

    for rec in bundle.contrasts:
        st = assign_tier2_eval_stratum(rec)
        if (
            st == QUARANTINED_STRATUM
            or st in EXPLORATORY_STRATA
            or st in BONUS_STRATA
            or not is_contrast_unseen_cell_line(rec)
        ):
            continue
        cid = str(rec.contrast_id)
        if subset_ids is not None and cid not in subset_ids:
            continue
        ref_pid = f"tier2_{cid}__{prior_mode}__raw_log2cpm"
        alt_pid = f"tier2_{cid}__mean_global__raw_log2cpm"
        matched_key = next((k for k in (cid, ref_pid, alt_pid) if k in gens_idx and gens_idx[k]), None)
        if matched_key is None:
            continue
        ctrl = np.asarray(rec.ctrl_log2_cpm, dtype=np.float32)
        base = ctrl.copy() if is_uncond else np.maximum(0.0, ctrl + mean_vec).astype(np.float32)
        true_d = np.asarray(rec.delta_lfc, dtype=np.float32)
        item_ids.append(cid)
        ctrl_rows.append(ctrl)
        base_rows.append(base)
        true_rows.append(true_d)
        gens_map[cid] = gens_idx[matched_key]
        trunc_map[cid] = trunc_idx[matched_key]
        tele_map[cid] = tele_idx.get(matched_key, {})

    if not item_ids:
        return None
    return TierEvalDataset(
        tier_name="tier2",
        item_ids=item_ids,
        genes=[str(g).upper() for g in bundle.genes],
        ctrl_expr=np.stack(ctrl_rows, axis=0),
        base_expr=np.stack(base_rows, axis=0),
        true_deltas=np.stack(true_rows, axis=0),
        generations_by_id=gens_map,
        is_truncated_by_id=trunc_map,
        decoder=decoder,
        prior_mode="unconditioned" if is_uncond else "mean_global",
        task_one_hot=oh,
        decoder_name=decoder_name,
        telemetry_by_id=tele_map,
    )


def _build_tier3_eval_dataset(
    bundles: Sequence[Any],
    ckpt_path: Path,
    decoder: ExpressionDecoder,
    mean_deltas: Mapping[str, float],
    *,
    subset_ids: set[str] | None = None,
    allowed_hashes: set[str] | None = None,
    prior_mode: str = "unconditioned",
    decoder_name: str = "tisch",
) -> TierEvalDataset | None:
    gens_idx, trunc_idx, tele_idx = _load_generations_index(ckpt_path, allowed_hashes=allowed_hashes)
    is_uncond = prior_mode in ("unconditioned", "no_prior")
    oh = task_one_hot("unconditioned" if is_uncond else "mean_global")
    validate_decoder_task_one_hot(decoder, oh)

    gene_to_union: dict[str, int] = {}
    col_maps: list[tuple[np.ndarray, np.ndarray]] = []
    bundle_gene_sets: list[set[str]] = []
    for b in bundles:
        upper_g = [str(g).strip().upper() for g in b.gene_names]
        bundle_gene_sets.append(set(upper_g))
        dst = [gene_to_union.setdefault(g, len(gene_to_union)) for g in upper_g]
        col_maps.append((np.arange(len(upper_g), dtype=np.int64), np.asarray(dst, dtype=np.int64)))

    union_genes = list(gene_to_union.keys())
    n_union = len(union_genes)
    if n_union == 0:
        return None
    mean_vec_union = _align_mean_vec(union_genes, mean_deltas)

    item_ids, ctrl_rows, base_rows, true_rows, comps, leaks = [], [], [], [], [], []
    gens_map, trunc_map, tele_map, valid_genes_map = {}, {}, {}, {}

    for b_i, b in enumerate(bundles):
        src_i, dst_i = col_maps[b_i]
        native_genes = bundle_gene_sets[b_i]
        for r_i, rec in enumerate(b.records):
            if int(rec.n_pseudobulks_treated) <= 0:
                continue
            cid = str(rec.contrast_id)
            if subset_ids is not None and cid not in subset_ids:
                continue
            if cid not in gens_idx or not gens_idx[cid]:
                continue
            c_u = np.full(n_union, np.nan, dtype=np.float32)
            t_u = np.full(n_union, np.nan, dtype=np.float32)
            c_u[dst_i] = np.asarray(b.control_expr[r_i, src_i], dtype=np.float32)
            t_u[dst_i] = np.asarray(b.delta_expr[r_i, src_i], dtype=np.float32)
            c_clean = np.nan_to_num(c_u, nan=0.0)
            b_u = c_clean.copy() if is_uncond else np.maximum(0.0, c_clean + mean_vec_union).astype(np.float32)

            item_ids.append(cid)
            ctrl_rows.append(c_clean)
            base_rows.append(b_u)
            true_rows.append(t_u)
            comps.append(str(rec.compartment))
            leaks.append(bool(rec.is_leakage_control or str(rec.cohort_id).upper() == "GSE176021"))
            gens_map[cid] = gens_idx[cid]
            trunc_map[cid] = trunc_idx[cid]
            tele_map[cid] = tele_idx.get(cid, {})
            valid_genes_map[cid] = native_genes

    if not item_ids:
        return None
    return TierEvalDataset(
        tier_name="tier3",
        item_ids=item_ids,
        genes=union_genes,
        ctrl_expr=np.stack(ctrl_rows, axis=0),
        base_expr=np.stack(base_rows, axis=0),
        true_deltas=np.stack(true_rows, axis=0),
        generations_by_id=gens_map,
        is_truncated_by_id=trunc_map,
        decoder=decoder,
        prior_mode="unconditioned" if is_uncond else "mean_global",
        task_one_hot=oh,
        decoder_name=decoder_name,
        compartments=comps,
        is_leakage_control=leaks,
        telemetry_by_id=tele_map,
        valid_genes_by_id=valid_genes_map,
    )


def _build_probe_prompts(
    manifest_slice: Mapping[str, Any],
    *,
    tier1_bundle: Any | None,
    tier2_bundle: Any | None,
    tier3_bundles: Sequence[Any],
    tahoe_mean_deltas: Mapping[str, float],
    tisch_mean_deltas: Mapping[str, float],
    kg_sentences: Mapping[str, str] | None = None,
    top_k: int = 1000,
    tier2_prior_mode: str = "mean_global",
    tier3_prior_mode: str = "unconditioned",
) -> list[dict[str, Any]]:
    """Construct deduplicable cross-tier prompt items for a manifest or `quant_subset` slice."""
    rdkit_ver = require_rdkit()
    items: list[dict[str, Any]] = []

    if tier1_bundle is not None and manifest_slice.get("tier1"):
        t1_mean = _align_mean_vec(tier1_bundle.genes, tahoe_mean_deltas)
        for entry in manifest_slice["tier1"]:
            idx = int(entry["drug_idx"])
            ctrl = np.asarray(tier1_bundle.ctrl_expr[idx], dtype=np.float32)
            base = np.maximum(0.0, ctrl + t1_mean).astype(np.float32)
            pert_txt = format_drug_perturbation(
                drug_name=str(entry["drug_name"]),
                smiles=str(entry["smiles"]),
                concentration_um=float(entry["concentration_um"]),
                canonicalize=True,
            )
            prompt = build_prompt(
                pert_txt,
                tier1_bundle.genes,
                ctrl,
                baseline_expr=base,
                prior_mode="mean_global",
                top_k=int(top_k),
            )
            items.append(
                {
                    "prompt_id": str(entry["item_id"]),
                    "item_id": str(entry["item_id"]),
                    "tier": "tier1",
                    "top_k": int(top_k),
                    "prior_mode": "mean_global",
                    "smiles_canonicalized": True,
                    "rdkit_version": rdkit_ver,
                    "prompt": prompt,
                    "prompt_sha256": _sha256_text(prompt),
                }
            )

    if tier2_bundle is not None and manifest_slice.get("tier2") and kg_sentences is not None:
        t2_ids = {str(e["item_id"]) for e in manifest_slice["tier2"]}
        all_t2_items, _ = build_tier2_prompt_items(
            tier2_bundle,
            kg_sentences,
            mean_delta_global=tahoe_mean_deltas if tier2_prior_mode == "mean_global" else None,
            prior_mode=tier2_prior_mode,
            scaling_view="raw_log2cpm",
            top_k=int(top_k),
            include_bonus=False,
        )
        for it in all_t2_items:
            cid = str(it.get("contrast_id") or "")
            if cid in t2_ids:
                p_txt = str(it["prompt"])
                items.append(
                    {
                        "prompt_id": cid,
                        "item_id": cid,
                        "contrast_id": cid,
                        "tier": "tier2",
                        "top_k": int(top_k),
                        "prior_mode": tier2_prior_mode,
                        "smiles_canonicalized": True,
                        "rdkit_version": rdkit_ver,
                        "prompt": p_txt,
                        "prompt_sha256": _sha256_text(p_txt),
                    }
                )

    if tier3_bundles and manifest_slice.get("tier3"):
        t3_ids = {str(e["item_id"]) for e in manifest_slice["tier3"]}
        for b in tier3_bundles:
            t3_mean = _align_mean_vec(b.gene_names, tisch_mean_deltas)
            for r_i, rec in enumerate(b.records):
                cid = str(rec.contrast_id)
                if cid not in t3_ids:
                    continue
                ctrl = np.asarray(b.control_expr[r_i], dtype=np.float32)
                base = (
                    None
                    if tier3_prior_mode == "unconditioned"
                    else np.maximum(0.0, ctrl + t3_mean).astype(np.float32)
                )
                p_txt = build_tier3_prompt(
                    ctrl,
                    b.gene_names,
                    cohort_id=rec.cohort_id,
                    compartment=rec.compartment,
                    treatment_arm=rec.treatment_arm,
                    response_label=rec.response_label,
                    contrast_type=rec.contrast_type,
                    top_k_genes=int(top_k),
                    prior_mode=tier3_prior_mode,
                    baseline_expr=base,
                    wrap_turn=True,
                    include_response_in_prompt=False,
                )
                items.append(
                    {
                        "prompt_id": cid,
                        "item_id": cid,
                        "contrast_id": cid,
                        "tier": "tier3",
                        "cohort_id": rec.cohort_id,
                        "compartment": rec.compartment,
                        "top_k": int(top_k),
                        "prior_mode": tier3_prior_mode,
                        "smiles_canonicalized": True,
                        "rdkit_version": rdkit_ver,
                        "prompt": p_txt,
                        "prompt_sha256": compute_prompt_sha256(p_txt),
                    }
                )

    return items


def _dedup_and_fanout_run(
    prompt_items: Sequence[dict[str, Any]],
    *,
    run_unique_fn: Any,
    out_jsonl: Path,
    unique_jsonl: Path,
    resume: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Run generation strictly on uncached `prompt_sha256` entries, then fan out cleanly to active items."""
    if not resume:
        for p in (out_jsonl, unique_jsonl):
            if p.exists():
                p.unlink()

    groups: dict[str, list[dict[str, Any]]] = {}
    for it in prompt_items:
        h = str(it.get("prompt_sha256") or _sha256_text(str(it["prompt"])))
        groups.setdefault(h, []).append(it)

    unique_items = [
        {
            **grp[0],
            "prompt_id": f"dedup_{h[:16]}",
            "prompt_sha256": h,
            "dedup_group_size": len(grp),
        }
        for h, grp in groups.items()
    ]
    active_hashes = set(groups.keys())

    # Strict content-hash resume: reuse exact prompt_sha256 matches, never reuse stale hashes
    existing_by_hash: dict[str, dict[str, Any]] = {}
    if resume and unique_jsonl.is_file():
        for rec in JsonlCheckpointStore(unique_jsonl).iter_records():
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            rec_hash = str(rec.get("prompt_sha256") or meta.get("prompt_sha256") or "").strip()
            if rec_hash:
                existing_by_hash[rec_hash] = dict(rec)

    pending_unique = [u for u in unique_items if u["prompt_sha256"] not in existing_by_hash]
    cache_hits = len(unique_items) - len(pending_unique)
    stale_invalidated = sum(1 for h in existing_by_hash if h not in active_hashes)
    print(
        f"[resume] {out_jsonl.name}: cache_hits={cache_hits} (sha256 match) | "
        f"stale_invalidated={stale_invalidated} | to_run={len(pending_unique)}",
        flush=True,
    )
    print(
        f"[tier4] Dedup: {len(prompt_items)} probe items -> {len(unique_items)} unique prompts ({out_jsonl.name})",
        flush=True,
    )

    oom_report: dict[str, Any] | None = None
    by_hash: dict[str, dict[str, Any]] = {
        h: dict(rec) for h, rec in existing_by_hash.items() if h in active_hashes
    }
    if pending_unique:
        raw_res = run_unique_fn(pending_unique, unique_jsonl)
        if isinstance(raw_res, tuple) and len(raw_res) == 2:
            completed_unique, oom_report = raw_res
        else:
            completed_unique, oom_report = raw_res, None
        for rec in completed_unique.values():
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            h = str(rec.get("prompt_sha256") or meta.get("prompt_sha256") or "").strip()
            if h and h in active_hashes:
                by_hash[h] = dict(rec)

    fanned: list[dict[str, Any]] = []
    for it in prompt_items:
        h = str(it.get("prompt_sha256") or _sha256_text(str(it["prompt"])))
        src_rec = by_hash.get(h)
        if src_rec is None:
            continue
        out_rec = {
            **src_rec,
            "prompt_id": str(it["prompt_id"]),
            "prompt_sha256": h,
            "metadata": {
                **{k: v for k, v in it.items() if k != "prompt"},
                "dedup_group_size": len(groups[h]),
            },
        }
        fanned.append(out_rec)

    if fanned:
        _atomic_write_jsonl(fanned, out_jsonl)
    return fanned, oom_report


def _require_gpu(min_vram_gb: float = 14.0, require_bf16: bool = False) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected; attach the required Colab GPU or pass --skip-gpu-check.")
    props = torch.cuda.get_device_properties(0)
    gib = props.total_memory / (1024.0**3)
    if gib < min_vram_gb:
        raise RuntimeError(f"Detected {gib:.1f} GiB VRAM ({props.name}); requires >= {min_vram_gb:.1f} GiB.")
    if require_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"GPU {props.name} lacks native bfloat16 support required for bf16 vLLM.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build Tier 4 (Gate 6) split-phase CLI parser (contract shared with Notebook 07)."""
    parser = argparse.ArgumentParser(
        description="Run Tier 4 (Gate 6) quantization, repeat-M, truncation, top-K, and prior-mode ablations."
    )
    parser.add_argument(
        "--phase",
        choices=("posthoc_cpu", "t4_probe", "quant_t4", "quant_l4", "sensitivity_l4", "l4_all", "eval_cpu", "all"),
        required=True,
        help="Execution phase.",
    )
    parser.add_argument("--drive-root", type=Path, default=Path(os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT)))
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir (default: <drive-root>/results/tier4_ablations).")
    parser.add_argument("--hf-cache-dir", type=Path, default=Path(os.environ.get("HF_CACHE_DIR", DEFAULT_EPHEMERAL_HF_CACHE)))
    parser.add_argument("--model-id", default=os.environ.get("CELLGEMMA_MODEL_ID", DEFAULT_MODEL_ID))
    parser.add_argument("--env-file", default=os.environ.get("CELLGEMMA_ENV_FILE", str(DEFAULT_ENV_PATH)))
    parser.add_argument("--tier1-bundle", type=Path, default=None)
    parser.add_argument("--tier1-checkpoint", type=Path, default=None)
    parser.add_argument("--tier2-dir", type=Path, default=None)
    parser.add_argument("--tier2-checkpoint", type=Path, default=None)
    parser.add_argument("--lusc-bulk-decoder-dir", type=Path, default=None)
    parser.add_argument("--tier3-dir", type=Path, default=None)
    parser.add_argument("--tier3-checkpoint", type=Path, default=None)
    parser.add_argument("--n-tier1-probe", type=int, default=25, help="Stratified Tier 1 SW 900 probe drugs (default: 25).")
    parser.add_argument("--n-tier2-probe", type=int, default=31, help="Tier 2 unseen primary probe contrasts (default: 31).")
    parser.add_argument("--n-tier3-unseen-probe", type=int, default=24, help="Stratified unseen Tier 3 probe contrasts (+4 GSE176021 = 28).")
    parser.add_argument("--quant-probe-per-tier", type=int, default=10, help="Compact stratified quant subset size per tier (default: 10 -> 30 total).")
    parser.add_argument("--repeat-m-grid", type=int, nargs="+", default=list(DEFAULT_REPEAT_M_GRID))
    parser.add_argument("--truncation-budgets", type=int, nargs="+", default=list(DEFAULT_TRUNCATION_BUDGETS))
    parser.add_argument("--precisions", nargs="+", default=list(DEFAULT_QUANT_PRECISIONS), choices=("bf16", "int8", "nf4"))
    parser.add_argument("--topk-grid", type=int, nargs="+", default=list(DEFAULT_TOPK_GRID))
    parser.add_argument("--quant-num-repeats", type=int, default=3, help="Repeats M per prompt in HF quant phase (default: 3).")
    parser.add_argument("--quant-batch-size", type=int, default=3, help="Batched num_return_sequences in HF quant phase (default: 3, auto OOM fallback to 1).")
    parser.add_argument("--quant-prompt-batch-size", type=int, default=0, help="Cross-prompt batch size for HF quant phase (0=auto: 4 on L4 >=20 GiB SM>=8.0, 1 on T4).")
    parser.add_argument("--t4-probe-max-tokens", type=int, default=64, help="Max new tokens for the fast 2-minute T4 hardware fit probe (default: 64).")
    parser.add_argument("--bnb-4bit-compute-dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto", help="NF4 compute dtype (auto: float32 on T4 SM<8.0 to avoid Gemma 4 fp16 overflow, bfloat16 on L4+).")
    parser.add_argument("--int8-backend", choices=("auto", "torchao", "bnb"), default="auto", help="8-bit backend (auto: prefers torchao Int8WeightOnlyConfig in bfloat16 to avoid LLM.int8 fp16 overflow).")
    parser.add_argument("--attn-implementation", choices=("sdpa", "eager"), default="sdpa", help="HF attention backend (default: sdpa; use eager if SM 7.5 SDPA fallback needs override).")
    parser.add_argument("--num-repeats", type=int, default=3, help="Repeats M per prompt in L4 sensitivity phase (default: 3).")
    parser.add_argument("--use-quant-subset-for-sensitivity", action=argparse.BooleanOptionalAction, default=True, help="Run L4 sensitivity on the compact 30-prompt stratified subset (default: True).")
    parser.add_argument("--run-int8-on-l4", action="store_true", default=False, help="After L4 vLLM closes in sensitivity_l4, also run HF int8 quantization on L4 (preserving any T4 OOM record).")
    parser.add_argument("--max-new-tokens", type=int, default=8192, help="Full token budget (default: 8192).")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-hf-tokenizer", action=argparse.BooleanOptionalAction, default=True, help="Auto-load real Gemma 4 tokenizer.json (~40 MB, 0 GPU) for exact post-hoc truncation (default: True).")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--skip-gpu-check", action="store_true", default=False)
    parser.add_argument("--auto-unassign", action="store_true", default=False)
    return parser


def _init_runtime(args: argparse.Namespace) -> tuple[Any, Path, dict[str, Path | None], str | None]:
    load_colab_secrets(("GITHUB_TOKEN", "HF_TOKEN"), env_path=args.env_file)
    if str(args.drive_root).startswith("/content/drive"):
        ensure_drive_mounted("/content/drive")
    paths = setup_colab_paths(drive_root=args.drive_root, hf_cache_dir=args.hf_cache_dir, set_env=True)
    out_dir = Path(args.out_dir) if args.out_dir is not None else (paths.drive_root / DEFAULT_TIER4_SUBDIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = resolve_drive_artifacts(paths.drive_root, args)
    hf_token = os.environ.get("HF_TOKEN") or None
    return paths, out_dir, artifacts, hf_token


def _load_all_bundles(artifacts: Mapping[str, Path | None]) -> tuple[Any | None, Any | None, list[Any]]:
    t1_b = load_smoke_bundle(artifacts["tier1_bundle"]) if artifacts["tier1_bundle"] is not None else None
    t2_b = (
        load_tier2_bundle(artifacts["tier2_dir"])
        if (artifacts["tier2_dir"] is not None and (artifacts["tier2_dir"] / "tier2_lusc_contrasts.npz").is_file())
        else None
    )
    t3_bs = _load_tier3_bundles_from_dir(artifacts["tier3_dir"])
    return t1_b, t2_b, t3_bs


def _load_optional_tokenizer(args: argparse.Namespace, hf_token: str | None) -> Any | None:
    if not getattr(args, "use_hf_tokenizer", True):
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(args.model_id, cache_dir=str(args.hf_cache_dir), token=hf_token)
    except Exception as exc:
        print(f"[tier4] Warning: HF tokenizer unavailable ({exc}); using deterministic approximation.", flush=True)
        return None


def _load_optional_kg(args: argparse.Namespace, hf_token: str | None) -> dict[str, str] | None:
    try:
        return load_kg_sentences(model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
    except Exception:
        return None


def _ensure_probe_manifest_and_prompts(
    args: argparse.Namespace,
    out_dir: Path,
    t1_b: Any | None,
    t2_b: Any | None,
    t3_bs: Sequence[Any],
    tahoe_md: Mapping[str, float],
    tisch_md: Mapping[str, float],
    hf_token: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load or build RDKit-canonical `tier4_probe_manifest.json` (30-prompt `quant_subset`) and prompt JSONLs."""
    rdkit_ver = require_rdkit()
    manifest_path = out_dir / "tier4_probe_manifest.json"
    need_rebuild = True
    prompts_need_rebuild = False
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        loaded = load_probe_manifest(manifest_path)
        if isinstance(loaded.get("quant_subset"), dict) and loaded["quant_subset"].get("counts", {}).get("total", 0) > 0:
            manifest = loaded
            need_rebuild = False

    if need_rebuild:
        manifest = build_tier4_probe_manifest(
            tier1_bundle=t1_b,
            tier2_bundle=t2_b,
            tier3_bundles=t3_bs,
            n_tier1=int(args.n_tier1_probe),
            n_tier2=int(args.n_tier2_probe),
            n_tier3_unseen=int(args.n_tier3_unseen_probe),
            quant_probe_per_tier=int(args.quant_probe_per_tier),
            seed=int(args.seed),
        )
        save_probe_manifest(manifest, manifest_path)
        prompts_need_rebuild = True
    else:
        # Upgrade any pre-RDKit manifest in-place (preserving exact item selection) and force prompt rebuild
        manifest_dirty = (
            manifest.get("smiles_canonicalized") is not True
            or manifest.get("rdkit_version") != rdkit_ver
        )
        for slice_t1 in (
            manifest.get("tier1", []),
            manifest.get("quant_subset", {}).get("tier1", []),
        ):
            for entry in slice_t1:
                raw_smi = str(entry.get("smiles", "")).strip()
                if raw_smi:
                    can_smi = canonicalize_smiles(raw_smi)
                    if can_smi != raw_smi:
                        entry["smiles"] = can_smi
                        manifest_dirty = True
        if manifest_dirty:
            manifest["schema_version"] = "1.1"
            manifest["smiles_canonicalized"] = True
            manifest["rdkit_version"] = rdkit_ver
            save_probe_manifest(manifest, manifest_path)
            prompts_need_rebuild = True
            print(
                f"[tier4] Canonicalized manifest SMILES with rdkit=={rdkit_ver}; rebuilding prompt JSONLs.",
                flush=True,
            )

    def _prompts_valid_canonical(recs: Sequence[Mapping[str, Any]]) -> bool:
        if not recs:
            return False
        return all(
            rec.get("smiles_canonicalized") is True
            and bool(rec.get("rdkit_version"))
            and str(rec.get("prompt_sha256") or "") == _sha256_text(str(rec.get("prompt") or ""))
            for rec in recs
        )

    full_prompts_path = out_dir / "tier4_probe_prompts.jsonl"
    quant_prompts_path = out_dir / "tier4_quant_prompts.jsonl"

    kg: dict[str, str] | None = None
    loaded_full = (
        _load_jsonl_list(full_prompts_path)
        if (full_prompts_path.is_file() and getattr(args, "resume", True) and not prompts_need_rebuild)
        else []
    )
    if _prompts_valid_canonical(loaded_full):
        full_prompts = loaded_full
    else:
        kg = _load_optional_kg(args, hf_token) if t2_b is not None else None
        full_prompts = _build_probe_prompts(
            manifest,
            tier1_bundle=t1_b,
            tier2_bundle=t2_b,
            tier3_bundles=t3_bs,
            tahoe_mean_deltas=tahoe_md,
            tisch_mean_deltas=tisch_md,
            kg_sentences=kg,
            top_k=1000,
        )
        _atomic_write_jsonl(full_prompts, full_prompts_path)

    loaded_quant = (
        _load_jsonl_list(quant_prompts_path)
        if (quant_prompts_path.is_file() and getattr(args, "resume", True) and not prompts_need_rebuild)
        else []
    )
    if _prompts_valid_canonical(loaded_quant):
        quant_prompts = loaded_quant
    else:
        if kg is None and t2_b is not None:
            kg = _load_optional_kg(args, hf_token)
        quant_prompts = _build_probe_prompts(
            manifest["quant_subset"],
            tier1_bundle=t1_b,
            tier2_bundle=t2_b,
            tier3_bundles=t3_bs,
            tahoe_mean_deltas=tahoe_md,
            tisch_mean_deltas=tisch_md,
            kg_sentences=kg,
            top_k=1000,
        )
        _atomic_write_jsonl(quant_prompts, quant_prompts_path)

    return manifest, full_prompts, quant_prompts


def run_phase_posthoc_cpu(args: argparse.Namespace) -> dict[str, Any]:
    """Phase A (CPU High-RAM, 0 GPU CUs): probe manifest + zero-leakage post-hoc M & truncation ablations."""
    _, out_dir, artifacts, hf_token = _init_runtime(args)
    t1_b, t2_b, t3_bs = _load_all_bundles(artifacts)

    tahoe_dec, tahoe_md = _load_pretrained_cpu("tahoe", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    tisch_dec, tisch_md = _load_pretrained_cpu("tisch", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)

    manifest, full_prompts, quant_prompts = _ensure_probe_manifest_and_prompts(
        args, out_dir, t1_b, t2_b, t3_bs, tahoe_md, tisch_md, hf_token
    )
    print(
        f"[tier4-posthoc] Probe counts={manifest['counts']} | full_prompts={len(full_prompts)} | "
        f"quant_subset_prompts={len(quant_prompts)}",
        flush=True,
    )

    full_datasets: list[TierEvalDataset] = []
    if t1_b is not None and artifacts["tier1_ckpt"] is not None:
        ds1 = _build_tier1_eval_dataset(t1_b, artifacts["tier1_ckpt"], tahoe_dec, tahoe_md, decoder_name="tahoe")
        if ds1 is not None:
            full_datasets.append(ds1)
    if t2_b is not None and artifacts["tier2_ckpt"] is not None:
        # Strictly zero-leakage pretrained `tahoe` (never in-sample full-refit `lusc_bulk`)
        ds2 = _build_tier2_eval_dataset(t2_b, artifacts["tier2_ckpt"], tahoe_dec, tahoe_md, decoder_name="tahoe")
        if ds2 is not None:
            full_datasets.append(ds2)
    if t3_bs and artifacts["tier3_ckpt"] is not None:
        ds3 = _build_tier3_eval_dataset(t3_bs, artifacts["tier3_ckpt"], tisch_dec, tisch_md, prior_mode="unconditioned", decoder_name="tisch")
        if ds3 is not None:
            full_datasets.append(ds3)

    if not full_datasets:
        raise FileNotFoundError(f"No cached Tiers 1-3 bundles + generation JSONLs found under {args.drive_root}.")

    tok = _load_optional_tokenizer(args, hf_token)
    repeat_rows = evaluate_repeat_m_ablation(full_datasets, m_grid=args.repeat_m_grid, seed=int(args.seed))
    trunc_rows = evaluate_truncation_ablation(full_datasets, budgets=args.truncation_budgets, tokenizer=tok)

    summary = save_tier4_ablation_outputs(
        out_dir,
        repeat_m_rows=repeat_rows,
        truncation_rows=trunc_rows,
        probe_manifest=manifest,
        extra_metadata={
            "phase": "posthoc_cpu",
            "tiers_evaluated": [d.tier_name for d in full_datasets],
            "tier2_decoder_zero_leakage": "tahoe",
            "tokenizer_mode": "hf_tokenizer" if tok is not None else "deterministic_approx",
        },
    )
    print(
        f"[tier4-posthoc] Saved repeat-M ({len(repeat_rows)} rows) & truncation ({len(trunc_rows)} rows, "
        f"tokenizer={'hf' if tok is not None else 'approx'}) -> {out_dir}",
        flush=True,
    )
    return summary


def _run_quant_precisions(
    args: argparse.Namespace,
    *,
    precisions: Sequence[str],
    out_dir: Path,
    quant_prompts: Sequence[dict[str, Any]],
    hf_token: str | None,
    is_t4_run: bool,
) -> dict[str, Any]:
    per_prec_summary: dict[str, Any] = {}
    for prec in precisions:
        prec_str = str(prec)
        print(
            f"[tier4-quant] Starting precision={prec_str} on {len(quant_prompts)} compact probe items "
            f"(M={args.quant_num_repeats}, batch_size={args.quant_batch_size}, pinned GPU 0)...",
            flush=True,
        )
        q_cfg = HFQuantConfig(
            model_id=args.model_id,
            precision=prec_str,
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            max_new_tokens=int(args.max_new_tokens),
            num_repeats=int(args.quant_num_repeats),
            batch_size=int(args.quant_batch_size),
            prompt_batch_size=1 if is_t4_run else int(getattr(args, "quant_prompt_batch_size", 0)),
            cache_dir=str(args.hf_cache_dir),
            seed=int(args.seed),
            bnb_4bit_compute_dtype=str(getattr(args, "bnb_4bit_compute_dtype", "auto")),
            int8_backend=str(getattr(args, "int8_backend", "auto")),
            attn_implementation=str(getattr(args, "attn_implementation", "sdpa")),
        )
        out_jsonl = out_dir / f"quant_{prec_str}_generations.jsonl"
        uniq_jsonl = out_dir / f"quant_{prec_str}_unique_generations.jsonl"

        fanned, oom_report = _dedup_and_fanout_run(
            quant_prompts,
            run_unique_fn=lambda u_items, u_path, _cfg=q_cfg: run_hf_quant_inference(
                u_items, u_path, _cfg, hf_token=hf_token
            ),
            out_jsonl=out_jsonl,
            unique_jsonl=uniq_jsonl,
            resume=bool(args.resume),
        )

        if oom_report is not None and (oom_report.get("oom_on_gpu") or oom_report.get("t4_incompatible")):
            oom_fname = f"quant_{prec_str}_t4_oom.json" if is_t4_run else f"quant_{prec_str}_oom.json"
            oom_path = atomic_write_json(out_dir / oom_fname, oom_report)
            reason = str(oom_report.get("failure_reason", "cuda_oom"))
            print(
                f"[tier4-quant] T4 failure captured cleanly for precision={prec_str} "
                f"(reason={reason}, fits_in_16gb_t4=False) -> {oom_path}",
                flush=True,
            )
            per_prec_summary[prec_str] = {
                "n_completed": len(fanned),
                "oom_on_gpu": bool(oom_report.get("oom_on_gpu", False)),
                "t4_incompatible": bool(oom_report.get("t4_incompatible", False)),
                "failure_reason": reason,
                "oom_report_json": str(oom_path),
                "fits_in_16gb_t4": False,
                "peak_vram_allocated_gb": float(oom_report.get("peak_vram_allocated_gb", 0.0)),
                "peak_vram_reserved_gb": float(oom_report.get("peak_vram_reserved_gb", 0.0)),
            }
        else:
            vram_alloc = max((float(r.get("peak_vram_allocated_gb", 0.0)) for r in fanned), default=0.0)
            vram_res = max((float(r.get("peak_vram_reserved_gb", 0.0)) for r in fanned), default=0.0)
            t4_oom_exists = (out_dir / f"quant_{prec_str}_t4_oom.json").is_file()
            per_prec_summary[prec_str] = {
                "n_completed": len(fanned),
                "oom_on_gpu": False,
                "generations_jsonl": str(out_jsonl),
                "peak_vram_allocated_gb": vram_alloc,
                "peak_vram_reserved_gb": vram_res,
                "fits_in_16gb_t4": False if t4_oom_exists else bool(max(vram_alloc, vram_res) <= 16.0),
            }
    return per_prec_summary


def run_phase_t4_probe(args: argparse.Namespace) -> dict[str, Any]:
    """Fast ~2-minute T4 (16 GB) hardware fit & tok/s probe (1 prompt x M=1 x 64 tokens per precision)."""
    _, out_dir, artifacts, hf_token = _init_runtime(args)
    if not args.skip_gpu_check:
        _require_gpu(min_vram_gb=14.0, require_bf16=False)

    t1_b, t2_b, t3_bs = _load_all_bundles(artifacts)
    _, tahoe_md = _load_pretrained_cpu("tahoe", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    _, tisch_md = _load_pretrained_cpu("tisch", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    _, _, quant_prompts = _ensure_probe_manifest_and_prompts(
        args, out_dir, t1_b, t2_b, t3_bs, tahoe_md, tisch_md, hf_token
    )
    if not quant_prompts:
        raise ValueError("No Tier 4 quant_subset prompts available for T4 hardware probe.")

    probe_item = {
        **quant_prompts[0],
        "prompt_id": f"t4_probe_{quant_prompts[0]['prompt_id']}",
    }
    max_toks = max(16, int(getattr(args, "t4_probe_max_tokens", 64)))
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="tier4_t4_probe_") as tmp_dir:
        for prec in args.precisions:
            prec_str = str(prec)
            print(
                f"[tier4-t4-probe] Probing precision={prec_str} on 1 prompt (M=1, max_new_tokens={max_toks}, bs=1)...",
                flush=True,
            )
            q_cfg = HFQuantConfig(
                model_id=args.model_id,
                precision=prec_str,
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                max_new_tokens=max_toks,
                num_repeats=1,
                batch_size=1,
                prompt_batch_size=1,
                cache_dir=str(args.hf_cache_dir),
                seed=int(args.seed),
                bnb_4bit_compute_dtype=str(getattr(args, "bnb_4bit_compute_dtype", "auto")),
                int8_backend=str(getattr(args, "int8_backend", "auto")),
                attn_implementation=str(getattr(args, "attn_implementation", "sdpa")),
            )
            probe_ckpt = Path(tmp_dir) / f"probe_{prec_str}.jsonl"
            completed, oom_report = run_hf_quant_inference(
                [probe_item], probe_ckpt, q_cfg, hf_token=hf_token
            )
            if oom_report is not None and (oom_report.get("oom_on_gpu") or oom_report.get("t4_incompatible")):
                atomic_write_json(out_dir / f"quant_{prec_str}_t4_oom.json", oom_report)
                peak_gb = max(
                    float(oom_report.get("peak_vram_allocated_gb", 0.0)),
                    float(oom_report.get("peak_vram_reserved_gb", 0.0)),
                )
                results[prec_str] = {
                    "precision": prec_str,
                    "fits_in_16gb_t4": False,
                    "peak_vram_allocated_gb": float(oom_report.get("peak_vram_allocated_gb", 0.0)),
                    "peak_vram_reserved_gb": float(oom_report.get("peak_vram_reserved_gb", 0.0)),
                    "peak_vram_gb": round(peak_gb, 4),
                    "t4_tokens_per_sec": None,
                    "wall_time_s": None,
                    "generated_tokens": 0,
                    "oom_on_gpu": bool(oom_report.get("oom_on_gpu", False)),
                    "t4_incompatible": bool(oom_report.get("t4_incompatible", False)),
                    "failure_reason": str(oom_report.get("failure_reason", "cuda_oom")),
                    "error": str(oom_report.get("error", "")),
                    "gpu_info": oom_report.get("gpu_info"),
                }
            else:
                rec = next(iter(completed.values()), {})
                alloc_gb = float(rec.get("peak_vram_allocated_gb", 0.0))
                res_gb = float(rec.get("peak_vram_reserved_gb", alloc_gb))
                peak_gb = max(alloc_gb, res_gb)
                results[prec_str] = {
                    "precision": prec_str,
                    "fits_in_16gb_t4": bool(peak_gb <= 16.0),
                    "peak_vram_allocated_gb": alloc_gb,
                    "peak_vram_reserved_gb": res_gb,
                    "peak_vram_gb": round(peak_gb, 4),
                    "t4_tokens_per_sec": float(rec.get("tokens_per_second", 0.0)),
                    "wall_time_s": float(rec.get("wall_time_s", 0.0)),
                    "generated_tokens": int(rec.get("total_generated_tokens", 0)),
                    "oom_on_gpu": False,
                    "t4_incompatible": False,
                    "failure_reason": None,
                    "error": None,
                    "gpu_name": rec.get("gpu_name"),
                    "device_sm": rec.get("device_sm"),
                }

    payload = {
        "phase": "t4_probe",
        "probe_prompt_id": str(quant_prompts[0]["prompt_id"]),
        "max_new_tokens": max_toks,
        "precisions": results,
    }
    probe_path = atomic_write_json(out_dir / "tier4_t4_hardware_probe.json", payload)
    print(f"[tier4-t4-probe] Saved T4 hardware probe -> {probe_path}", flush=True)
    for p_k, r_v in results.items():
        print(
            f"  - {p_k:4s}: fits_16gb_t4={r_v['fits_in_16gb_t4']} | peak_vram={r_v['peak_vram_gb']:.2f} GB | "
            f"t4_tok/s={r_v['t4_tokens_per_sec']} | err={r_v['failure_reason']}",
            flush=True,
        )
    if args.auto_unassign or should_auto_unassign(default=False):
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    return payload


def run_phase_quant_t4(args: argparse.Namespace) -> dict[str, Any]:
    """Phase B (Colab T4 16 GB GPU): Resumable HF `nf4` / `int8` probes on 30-prompt subset with OOM guard."""
    _, out_dir, artifacts, hf_token = _init_runtime(args)
    if not args.skip_gpu_check:
        _require_gpu(min_vram_gb=14.0, require_bf16=False)

    t1_b, t2_b, t3_bs = _load_all_bundles(artifacts)
    _, tahoe_md = _load_pretrained_cpu("tahoe", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    _, tisch_md = _load_pretrained_cpu("tisch", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    manifest, _, quant_prompts = _ensure_probe_manifest_and_prompts(
        args, out_dir, t1_b, t2_b, t3_bs, tahoe_md, tisch_md, hf_token
    )
    if not quant_prompts:
        raise ValueError("No Tier 4 quant_subset prompts available for quantization phase.")

    per_prec = _run_quant_precisions(
        args,
        precisions=args.precisions,
        out_dir=out_dir,
        quant_prompts=quant_prompts,
        hf_token=hf_token,
        is_t4_run=True,
    )
    summary = {"phase": "quant_t4", "quant_subset_counts": manifest["quant_subset"]["counts"], "precisions": per_prec}
    atomic_write_json(out_dir / "tier4_quant_t4_summary.json", summary)
    if args.auto_unassign or should_auto_unassign(default=False):
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    return summary


def run_phase_quant_l4(args: argparse.Namespace) -> dict[str, Any]:
    """Optional L4 GPU (24 GB) quantization phase (e.g., `int8` fallback after T4 OOM)."""
    _, out_dir, artifacts, hf_token = _init_runtime(args)
    if not args.skip_gpu_check:
        _require_gpu(min_vram_gb=22.0, require_bf16=True)

    t1_b, t2_b, t3_bs = _load_all_bundles(artifacts)
    _, tahoe_md = _load_pretrained_cpu("tahoe", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    _, tisch_md = _load_pretrained_cpu("tisch", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    manifest, _, quant_prompts = _ensure_probe_manifest_and_prompts(
        args, out_dir, t1_b, t2_b, t3_bs, tahoe_md, tisch_md, hf_token
    )
    per_prec = _run_quant_precisions(
        args,
        precisions=args.precisions,
        out_dir=out_dir,
        quant_prompts=quant_prompts,
        hf_token=hf_token,
        is_t4_run=False,
    )
    summary = {"phase": "quant_l4", "quant_subset_counts": manifest["quant_subset"]["counts"], "precisions": per_prec}
    atomic_write_json(out_dir / "tier4_quant_l4_summary.json", summary)
    if args.auto_unassign or should_auto_unassign(default=False):
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    return summary


def run_phase_sensitivity_l4(args: argparse.Namespace) -> dict[str, Any]:
    """Phase C (Colab L4 24 GB GPU, bf16 vLLM): top-K, prior-mode, live 550 & optional L4 int8."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    _, out_dir, artifacts, hf_token = _init_runtime(args)
    if not args.skip_gpu_check:
        _require_gpu(min_vram_gb=22.0, require_bf16=True)

    t1_b, t2_b, t3_bs = _load_all_bundles(artifacts)
    _, tahoe_md = _load_pretrained_cpu("tahoe", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    _, tisch_md = _load_pretrained_cpu("tisch", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    kg = _load_optional_kg(args, hf_token) if t2_b is not None else None
    manifest, full_prompts, quant_prompts = _ensure_probe_manifest_and_prompts(
        args, out_dir, t1_b, t2_b, t3_bs, tahoe_md, tisch_md, hf_token
    )
    active_slice = manifest["quant_subset"] if args.use_quant_subset_for_sensitivity else manifest
    base_prompts = quant_prompts if args.use_quant_subset_for_sensitivity else full_prompts

    from huggingface_hub import snapshot_download

    local_model_dir = snapshot_download(
        repo_id=args.model_id, cache_dir=str(args.hf_cache_dir), token=hf_token
    )

    def _make_vllm_cfg(max_toks: int) -> VLLMGenerationConfig:
        return VLLMGenerationConfig(
            model_id=args.model_id,
            model_path=str(local_model_dir),
            dtype="bfloat16",
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            max_new_tokens=int(max_toks),
            num_repeats=int(args.num_repeats),
            enable_prefix_caching=True,
            gpu_memory_utilization=0.90,
            max_model_len=14336,
            max_num_batched_tokens=4096,
            max_num_seqs=16,
            enforce_eager=True,
            cudagraph_only=resolve_vllm_cudagraph_only(default=False),
            disable_cutedsl_warmup=True,
            disable_v1_multiprocessing=True,
            chunk_size=4,
            download_dir=str(args.hf_cache_dir),
            seed=int(args.seed),
        )

    base_v_cfg = _make_vllm_cfg(int(args.max_new_tokens))
    runner = VLLMCellGemmaRunner(base_v_cfg)
    runs_done: dict[str, int] = {}
    try:
        def _run_batch(items: Sequence[dict[str, Any]], out_j: Path, uniq_j: Path, max_toks: int) -> int:
            if int(max_toks) != int(runner.cfg.max_new_tokens):
                cfg_override = _make_vllm_cfg(int(max_toks))
                runner.cfg = cfg_override
                runner.sampling_params = build_vllm_sampling_params(runner.tokenizer, cfg_override)
            fanned, _ = _dedup_and_fanout_run(
                items,
                run_unique_fn=lambda u_items, u_path: runner.run(u_items, u_path),
                out_jsonl=out_j,
                unique_jsonl=uniq_j,
                resume=bool(args.resume),
            )
            return len(fanned)

        # 1. Input top_k in {250, 500} (K=1000 reuses cached bf16 generations)
        for k in sorted({int(x) for x in args.topk_grid if int(x) != 1000}):
            k_prompts = _build_probe_prompts(
                active_slice,
                tier1_bundle=t1_b,
                tier2_bundle=t2_b,
                tier3_bundles=t3_bs,
                tahoe_mean_deltas=tahoe_md,
                tisch_mean_deltas=tisch_md,
                kg_sentences=kg,
                top_k=k,
            )
            runs_done[f"topk_{k}"] = _run_batch(
                k_prompts,
                out_dir / f"tier4_topk_k{k}_generations.jsonl",
                out_dir / f"tier4_topk_k{k}_unique_generations.jsonl",
                int(args.max_new_tokens),
            )

        # 2. Prior-mode conditioning flip (Tier 2 -> unconditioned; Tier 3 -> mean_global)
        prior_flip_prompts = _build_probe_prompts(
            {"tier1": [], "tier2": active_slice.get("tier2", []), "tier3": active_slice.get("tier3", [])},
            tier1_bundle=None,
            tier2_bundle=t2_b,
            tier3_bundles=t3_bs,
            tahoe_mean_deltas=tahoe_md,
            tisch_mean_deltas=tisch_md,
            kg_sentences=kg,
            top_k=1000,
            tier2_prior_mode="unconditioned",
            tier3_prior_mode="mean_global",
        )
        runs_done["prior_mode_flipped"] = _run_batch(
            prior_flip_prompts,
            out_dir / "tier4_prior_mode_flipped_generations.jsonl",
            out_dir / "tier4_prior_mode_flipped_unique_generations.jsonl",
            int(args.max_new_tokens),
        )

        # 3. Live max_new_tokens = 550 verification against post-hoc truncation curve
        runs_done["live_trunc550"] = _run_batch(
            base_prompts,
            out_dir / "tier4_live_trunc550_generations.jsonl",
            out_dir / "tier4_live_trunc550_unique_generations.jsonl",
            550,
        )
    finally:
        runner.close()

    l4_int8_summary: dict[str, Any] | None = None
    if bool(getattr(args, "run_int8_on_l4", False)):
        print("[tier4-sensitivity] vLLM closed cleanly; running HF int8 accuracy/VRAM probe on L4...", flush=True)
        l4_int8_summary = _run_quant_precisions(
            args,
            precisions=("int8",),
            out_dir=out_dir,
            quant_prompts=quant_prompts,
            hf_token=hf_token,
            is_t4_run=False,
        )

    summary = {"phase": "sensitivity_l4", "runs": runs_done, "l4_int8_fallback": l4_int8_summary}
    atomic_write_json(out_dir / "tier4_sensitivity_l4_summary.json", summary)
    if args.auto_unassign or should_auto_unassign(default=False):
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    return summary


def run_phase_eval_cpu(args: argparse.Namespace) -> dict[str, Any]:
    """Phase D (CPU High-RAM, 0 GPU CUs): Zero-leakage Gate 6 aggregation across all available phases."""
    _, out_dir, artifacts, hf_token = _init_runtime(args)
    t1_b, t2_b, t3_bs = _load_all_bundles(artifacts)

    tahoe_dec, tahoe_md = _load_pretrained_cpu("tahoe", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)
    tisch_dec, tisch_md = _load_pretrained_cpu("tisch", model_id=args.model_id, hf_cache_dir=args.hf_cache_dir, hf_token=hf_token)

    manifest, _, quant_prompts = _ensure_probe_manifest_and_prompts(
        args, out_dir, t1_b, t2_b, t3_bs, tahoe_md, tisch_md, hf_token
    )
    active_quant_hashes = {
        str(p.get("prompt_sha256") or "").strip()
        for p in quant_prompts
        if str(p.get("prompt_sha256") or "").strip()
    } or None
    q_slice = manifest["quant_subset"]
    q_t1_ids = {str(x["item_id"]) for x in q_slice.get("tier1", [])}
    q_t2_ids = {str(x["item_id"]) for x in q_slice.get("tier2", [])}
    q_t3_ids = {str(x["item_id"]) for x in q_slice.get("tier3", [])}

    s_slice = q_slice if args.use_quant_subset_for_sensitivity else manifest
    s_t1_ids = {str(x["item_id"]) for x in s_slice.get("tier1", [])}
    s_t2_ids = {str(x["item_id"]) for x in s_slice.get("tier2", [])}
    s_t3_ids = {str(x["item_id"]) for x in s_slice.get("tier3", [])}

    def _build_subset_ds(
        ckpt_t1: Path | None,
        ckpt_t2: Path | None,
        ckpt_t3: Path | None,
        ids_t1: set[str],
        ids_t2: set[str],
        ids_t3: set[str],
        *,
        allowed_hashes: set[str] | None = None,
    ) -> list[TierEvalDataset]:
        ds_list: list[TierEvalDataset] = []
        if t1_b is not None and ckpt_t1 is not None and ckpt_t1.is_file():
            d1 = _build_tier1_eval_dataset(t1_b, ckpt_t1, tahoe_dec, tahoe_md, subset_ids=ids_t1, allowed_hashes=allowed_hashes, decoder_name="tahoe")
            if d1 is not None:
                ds_list.append(d1)
        if t2_b is not None and ckpt_t2 is not None and ckpt_t2.is_file():
            # Strictly zero-leakage pretrained `tahoe` (never in-sample `lusc_bulk`)
            d2 = _build_tier2_eval_dataset(t2_b, ckpt_t2, tahoe_dec, tahoe_md, subset_ids=ids_t2, allowed_hashes=allowed_hashes, decoder_name="tahoe")
            if d2 is not None:
                ds_list.append(d2)
        if t3_bs and ckpt_t3 is not None and ckpt_t3.is_file():
            d3 = _build_tier3_eval_dataset(t3_bs, ckpt_t3, tisch_dec, tisch_md, subset_ids=ids_t3, allowed_hashes=allowed_hashes, prior_mode="unconditioned", decoder_name="tisch")
            if d3 is not None:
                ds_list.append(d3)
        return ds_list

    # 1. Post-hoc repeat-M & truncation (recompute if saved CSV used stale in-sample lusc_bulk or is absent)
    repeat_csv = out_dir / "tier4_repeat_m_ablation.csv"
    trunc_csv = out_dir / "tier4_truncation_ablation.csv"
    reuse_posthoc = False
    if repeat_csv.is_file() and trunc_csv.is_file():
        rep_df = pd.read_csv(repeat_csv)
        tr_df = pd.read_csv(trunc_csv)
        t2_decs = set(rep_df.loc[rep_df["tier"] == "tier2", "decoder_name"].astype(str))
        if "lusc_bulk" not in t2_decs:
            repeat_rows = rep_df.to_dict(orient="records")
            trunc_rows = [r for r in tr_df.to_dict(orient="records") if str(r.get("source")) != "live_550"]
            reuse_posthoc = True

    if not reuse_posthoc:
        full_datasets: list[TierEvalDataset] = []
        if t1_b is not None and artifacts["tier1_ckpt"] is not None:
            d1 = _build_tier1_eval_dataset(t1_b, artifacts["tier1_ckpt"], tahoe_dec, tahoe_md, decoder_name="tahoe")
            if d1 is not None:
                full_datasets.append(d1)
        if t2_b is not None and artifacts["tier2_ckpt"] is not None:
            d2 = _build_tier2_eval_dataset(t2_b, artifacts["tier2_ckpt"], tahoe_dec, tahoe_md, decoder_name="tahoe")
            if d2 is not None:
                full_datasets.append(d2)
        if t3_bs and artifacts["tier3_ckpt"] is not None:
            d3 = _build_tier3_eval_dataset(t3_bs, artifacts["tier3_ckpt"], tisch_dec, tisch_md, prior_mode="unconditioned", decoder_name="tisch")
            if d3 is not None:
                full_datasets.append(d3)
        tok = _load_optional_tokenizer(args, hf_token)
        repeat_rows = evaluate_repeat_m_ablation(full_datasets, m_grid=args.repeat_m_grid, seed=int(args.seed))
        trunc_rows = evaluate_truncation_ablation(full_datasets, budgets=args.truncation_budgets, tokenizer=tok)

    # Pre-build matched-subset bf16 reference for live_550 & sensitivity (n=10 vs n=10 apples-to-apples)
    bf16_sens_ds = _build_subset_ds(artifacts["tier1_ckpt"], artifacts["tier2_ckpt"], artifacts["tier3_ckpt"], s_t1_ids, s_t2_ids, s_t3_ids)

    # 2. Live 550-token truncation verification (matched to sensitivity subset + matched n=10 bf16 8192 ref)
    live550_jsonl = out_dir / "tier4_live_trunc550_generations.jsonl"
    if live550_jsonl.is_file():
        live_ds = _build_subset_ds(
            live550_jsonl,
            live550_jsonl,
            live550_jsonl,
            s_t1_ids,
            s_t2_ids,
            s_t3_ids,
            allowed_hashes=active_quant_hashes if args.use_quant_subset_for_sensitivity else None,
        )
        trunc_rows = list(trunc_rows) + evaluate_live_truncation_verification(
            live_ds, trunc_rows, matched_subset_bf16_datasets=bf16_sens_ds
        )

    # 3. Quantization (bf16 cached reference vs available int8/nf4 on exact quant_subset + T4 probe & OOM reports)
    bf16_quant_ds = _build_subset_ds(artifacts["tier1_ckpt"], artifacts["tier2_ckpt"], artifacts["tier3_ckpt"], q_t1_ids, q_t2_ids, q_t3_ids)
    quant_map: dict[str, list[TierEvalDataset]] = {}
    oom_reports: dict[str, dict[str, Any]] = {}
    t4_probe_reports: dict[str, dict[str, Any]] = {}
    probe_json_p = out_dir / "tier4_t4_hardware_probe.json"
    if probe_json_p.is_file():
        probe_payload = json.loads(probe_json_p.read_text(encoding="utf-8"))
        if isinstance(probe_payload.get("precisions"), Mapping):
            for pk, pv in probe_payload["precisions"].items():
                if isinstance(pv, Mapping):
                    t4_probe_reports[str(pk)] = dict(pv)
    if bf16_quant_ds:
        quant_map["bf16"] = bf16_quant_ds
    for prec in ("int8", "nf4"):
        q_jsonl = out_dir / f"quant_{prec}_generations.jsonl"
        q_uniq_jsonl = out_dir / f"quant_{prec}_unique_generations.jsonl"
        # Use fanned-out generations if present, else fall back to partial unique checkpoint strictly filtered by active canonical hashes
        src_q = q_jsonl if q_jsonl.is_file() else (q_uniq_jsonl if q_uniq_jsonl.is_file() else None)
        if src_q is not None:
            q_ds = _build_subset_ds(
                src_q, src_q, src_q, q_t1_ids, q_t2_ids, q_t3_ids, allowed_hashes=active_quant_hashes
            )
            if q_ds:
                quant_map[prec] = q_ds
        t4_oom_p = out_dir / f"quant_{prec}_t4_oom.json"
        if t4_oom_p.is_file():
            oom_reports[prec] = json.loads(t4_oom_p.read_text(encoding="utf-8"))
    quant_rows = (
        evaluate_quantization_ablation(
            quant_map, oom_reports=oom_reports, t4_probe_reports=t4_probe_reports
        )
        if (len(quant_map) >= 2 or oom_reports or t4_probe_reports)
        else []
    )

    # 4. Top-K sensitivity (K=1000 cached ref vs available K=250, 500 on exact sensitivity subset)
    topk_map: dict[int, list[TierEvalDataset]] = {}
    if bf16_sens_ds:
        topk_map[1000] = bf16_sens_ds
    for k in sorted({int(x) for x in args.topk_grid if int(x) != 1000}):
        k_jsonl = out_dir / f"tier4_topk_k{k}_generations.jsonl"
        if k_jsonl.is_file():
            k_ds = _build_subset_ds(k_jsonl, k_jsonl, k_jsonl, s_t1_ids, s_t2_ids, s_t3_ids)
            if k_ds:
                topk_map[k] = k_ds
    topk_rows = evaluate_topk_ablation(topk_map) if len(topk_map) >= 2 else []

    # 5. Prior-mode conditioning sensitivity (apples-to-apples SAME pretrained decoder per tier!)
    prior_flip_jsonl = out_dir / "tier4_prior_mode_flipped_generations.jsonl"
    prior_rows: list[dict[str, Any]] = []
    if prior_flip_jsonl.is_file():
        mode_map: dict[str, list[TierEvalDataset]] = {"unconditioned": [], "mean_global": []}
        # Tier 2: BOTH mean_global (oh[7]) and unconditioned (oh[0]) decoded with pretrained `tahoe`
        if t2_b is not None and artifacts["tier2_ckpt"] is not None:
            d2_mg = _build_tier2_eval_dataset(t2_b, artifacts["tier2_ckpt"], tahoe_dec, tahoe_md, subset_ids=s_t2_ids, prior_mode="mean_global", decoder_name="tahoe")
            d2_uc = _build_tier2_eval_dataset(t2_b, prior_flip_jsonl, tahoe_dec, tahoe_md, subset_ids=s_t2_ids, prior_mode="unconditioned", decoder_name="tahoe")
            if d2_mg is not None:
                mode_map["mean_global"].append(d2_mg)
            if d2_uc is not None:
                mode_map["unconditioned"].append(d2_uc)
        # Tier 3: BOTH unconditioned (oh[0]) and mean_global (oh[7]) decoded with pretrained `tisch`
        if t3_bs and artifacts["tier3_ckpt"] is not None:
            d3_uc = _build_tier3_eval_dataset(t3_bs, artifacts["tier3_ckpt"], tisch_dec, tisch_md, subset_ids=s_t3_ids, prior_mode="unconditioned", decoder_name="tisch")
            d3_mg = _build_tier3_eval_dataset(t3_bs, prior_flip_jsonl, tisch_dec, tisch_md, subset_ids=s_t3_ids, prior_mode="mean_global", decoder_name="tisch")
            if d3_uc is not None:
                mode_map["unconditioned"].append(d3_uc)
            if d3_mg is not None:
                mode_map["mean_global"].append(d3_mg)
        if mode_map["unconditioned"] and mode_map["mean_global"]:
            prior_rows = evaluate_prior_mode_ablation(mode_map)

    gate6 = evaluate_gate6_summary(
        repeat_m_rows=repeat_rows,
        truncation_rows=trunc_rows,
        quantization_rows=quant_rows,
        topk_rows=topk_rows,
        prior_mode_rows=prior_rows,
        probe_manifest=manifest,
        required_quant_precisions=tuple(args.precisions),
    )
    summary = save_tier4_ablation_outputs(
        out_dir,
        repeat_m_rows=repeat_rows,
        truncation_rows=trunc_rows,
        quantization_rows=quant_rows,
        topk_rows=topk_rows,
        prior_mode_rows=prior_rows,
        probe_manifest=manifest,
        gate6_summary=gate6,
        extra_metadata={
            "phase": "eval_cpu",
            "tier2_decoder_zero_leakage": "tahoe",
            "smiles_canonicalized": True,
            "rdkit_version": str(manifest.get("rdkit_version", "")),
            "t4_oom_reports": oom_reports,
            "t4_hardware_probe": t4_probe_reports,
        },
    )
    print(
        f"[tier4-eval] Gate 6 status={gate6['status']} | passed={gate6['passed']} | "
        f"completed={gate6['completed_phases']} | pending={gate6['pending_phases']}",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args, _ = parser.parse_known_args(argv)
    if args.phase == "posthoc_cpu":
        run_phase_posthoc_cpu(args)
    elif args.phase == "t4_probe":
        run_phase_t4_probe(args)
    elif args.phase == "quant_t4":
        run_phase_quant_t4(args)
    elif args.phase == "quant_l4":
        run_phase_quant_l4(args)
    elif args.phase == "sensitivity_l4":
        run_phase_sensitivity_l4(args)
    elif args.phase == "l4_all":
        # Run fast vLLM sensitivity_l4 (~12-18 min) FIRST, release GPU cleanly, then run batched quant_l4
        orig_unassign = bool(args.auto_unassign)
        args.auto_unassign = False
        run_phase_sensitivity_l4(args)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        args.auto_unassign = orig_unassign
        run_phase_quant_l4(args)
    elif args.phase == "eval_cpu":
        run_phase_eval_cpu(args)
    else:
        run_phase_posthoc_cpu(args)
        run_phase_t4_probe(args)
        run_phase_sensitivity_l4(args)
        gc.collect()
        run_phase_quant_l4(args)
        run_phase_eval_cpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
