#!/usr/bin/env python3
"""Tier 3 clinical CLI runner: Phase B vLLM inference and Phase C multi-decoder eval."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

for _cand in (Path(__file__).resolve().parents[1] / "src" if "__file__" in globals() else None, Path("/content/cellgemma-lusc-bench/src")):
    if _cand is not None and _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        importlib.invalidate_caches()

from cellgemma_lusc.checkpoint import JsonlCheckpointStore  # noqa: E402
from cellgemma_lusc.data.tier3_clinical import (  # noqa: E402
    Tier3CohortBundle,
    load_tier3_bundle,
    normalize_tier3_cohort_name,
)
from cellgemma_lusc.decoder.expression_decoder import (  # noqa: E402
    ExpressionDecoder,
    load_pretrained_decoder,
    reconstruct_expression,
    task_one_hot,
    validate_decoder_task_one_hot,
)
from cellgemma_lusc.decoder.lusc_bulk_decoder import atomic_write_json  # noqa: E402
from cellgemma_lusc.decoder.pretrained_sweep import PRETRAINED_SWEEP_DECODERS  # noqa: E402
from cellgemma_lusc.evaluation.tier3_clinical_eval import (  # noqa: E402
    evaluate_tier3_multi_decoder,
    load_optional_lusc_bulk_decoder,
)
from cellgemma_lusc.inference.vllm_runner import (  # noqa: E402
    DEFAULT_MODEL_ID,
    VLLMCellGemmaRunner,
    VLLMGenerationConfig,
    resolve_vllm_cudagraph_only,
)
from cellgemma_lusc.prompts.tier3_prompts import (  # noqa: E402
    Tier3PromptRecord,
    compute_prompt_sha256,
    is_prompt_record_outcome_blind,
    load_tier3_prompts_jsonl,
)

TISCH_TASK_ONE_HOT: tuple[float, ...] = task_one_hot("unconditioned")
MEAN_GLOBAL_TASK_ONE_HOT: tuple[float, ...] = task_one_hot("mean_global")
DEFAULT_PHASE_C_DECODERS: tuple[str, ...] = (
    "tisch",
    "tisch_mean_global",
    "tisch_prior_only",
    "tahoe_mean_global",
    "tahoe_prior_only",
    "lusc_bulk",
)
_SEED_SUFFIX_RE = re.compile(r"__s\d+$")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build Tier 3 inference/eval CLI parser (contract shared with Notebook 06)."""
    parser = argparse.ArgumentParser(description="Run Tier 3 clinical vLLM inference or multi-decoder eval.")
    parser.add_argument("--phase", choices=("inference", "eval"), required=True, help="Execution phase.")
    parser.add_argument("--tier3-dir", type=Path, default=Path("data/processed/tier3"), help="Prepared Tier 3 dir.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/tier3_clinical"), help="Output results dir.")
    parser.add_argument("--hf-cache-dir", type=Path, default=Path("/content/hf_cache"), help="HF local cache dir.")
    parser.add_argument("--model-id", default=os.environ.get("CELLGEMMA_MODEL_ID", DEFAULT_MODEL_ID), help="HF model ID.")
    parser.add_argument("--cohorts", nargs="+", default=None, help="Optional cohort subset filter.")
    parser.add_argument(
        "--decoders",
        nargs="+",
        default=list(DEFAULT_PHASE_C_DECODERS),
        help=(
            "Eval decoders (default: tisch tisch_mean_global tisch_prior_only "
            "tahoe_mean_global tahoe_prior_only lusc_bulk; legacy alias 'mean_global' -> tahoe_mean_global)."
        ),
    )
    parser.add_argument("--lusc-bulk-decoder-dir", type=Path, default=None, help="Optional Tier 2 calibrated safetensors dir.")
    parser.add_argument("--max-new-tokens", type=int, default=8192, help="Max generated tokens (default: 8192).")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7).")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top-p (default: 1.0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True, help="Resume JSONL checkpoint.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing JSONL checkpoint.")
    parser.add_argument(
        "--allow-non-outcome-blind",
        action="store_true",
        default=False,
        help="Opt-in override to run inference on prompts lacking outcome_blind=True (for explicit ablations only).",
    )
    parser.add_argument(
        "--include-reference-only",
        action="store_true",
        default=False,
        help="Also run GPU inference on reference-only contrasts with n_pseudobulks_treated==0 (skipped by default because Phase C never scores them).",
    )
    return parser


def _resolve_allowed_cohorts(cohorts: Sequence[str] | None) -> set[str] | None:
    return {normalize_tier3_cohort_name(c) for c in cohorts} if cohorts else None


def _cohort_matches(cohort_id: str, allowed: set[str] | None) -> bool:
    if allowed is None:
        return True
    try:
        return normalize_tier3_cohort_name(cohort_id) in allowed
    except ValueError:
        return str(cohort_id).strip().lower() in {c.lower() for c in allowed}


def _is_reference_only_prompt(rec: Tier3PromptRecord) -> bool:
    if str(rec.contrast_type).strip().lower() == "pre_tx_bulk_reference":
        return True
    n_trt = rec.metadata.get("n_pseudobulks_treated")
    if n_trt is not None:
        try:
            if int(n_trt) <= 0:
                return True
        except (TypeError, ValueError):
            pass
    flags = rec.metadata.get("qc_flags")
    if isinstance(flags, list) and "pre_tx_bulk_reference_only" in flags:
        return True
    if isinstance(flags, str) and "pre_tx_bulk_reference_only" in flags:
        return True
    return False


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


def _extract_valid_cached_generations_by_hash(
    paths: Sequence[Path],
    expected_hashes: set[str],
    min_repeats: int,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Load cached generations keyed by exact `prompt_sha256`, rejecting stale/mismatched records."""
    by_hash: dict[str, dict[str, Any]] = {}
    stale_count = 0
    for p in paths:
        if not p.is_file():
            continue
        for rec in JsonlCheckpointStore(p).iter_records():
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            rec_hash = str(rec.get("prompt_sha256") or meta.get("prompt_sha256") or "").strip()
            gens = rec.get("generations")
            if not rec_hash or rec_hash not in expected_hashes:
                stale_count += 1
                continue
            if not isinstance(gens, list) or len(gens) < min_repeats:
                stale_count += 1
                continue
            by_hash.setdefault(rec_hash, dict(rec))
    return by_hash, stale_count


def run_phase_inference(args: argparse.Namespace) -> dict[str, Any]:
    """Phase B (GPU): Run outcome-blind, SHA-256 deduplicated bfloat16 vLLM generation on Tier 3."""
    from huggingface_hub import snapshot_download

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    prompts_path = Path(args.tier3_dir) / "tier3_prompts.jsonl"
    if not prompts_path.is_file():
        raise FileNotFoundError(f"Tier 3 prompts JSONL not found at {prompts_path}.")

    allowed = _resolve_allowed_cohorts(args.cohorts)
    records = [r for r in load_tier3_prompts_jsonl(prompts_path) if _cohort_matches(r.cohort_id, allowed)]
    if not records:
        raise ValueError(f"No Tier 3 prompts matched cohorts={args.cohorts} in {prompts_path}.")

    # Strict outcome-blind verification before burning any GPU CUs
    if not bool(getattr(args, "allow_non_outcome_blind", False)):
        bad_records = [r for r in records if not is_prompt_record_outcome_blind(r)]
        if bad_records:
            raise ValueError(
                f"Refusing Phase B inference: {len(bad_records)}/{len(records)} prompt records in "
                f"{prompts_path} are NOT outcome-blind (missing metadata.outcome_blind=True or "
                f"contain response labels; example={bad_records[0].contrast_id!r}). "
                f"Rebuild outcome-blind prompts first: python scripts/prepare_tier3_clinical.py "
                f"--out-dir {args.tier3_dir} --rebuild-prompts-only "
                "(or pass --allow-non-outcome-blind for an explicit ablation)."
            )

    grouped_all: dict[str, list[Tier3PromptRecord]] = {}
    for rec in records:
        grouped_all.setdefault(rec.contrast_id, []).append(rec)

    include_ref = bool(getattr(args, "include_reference_only", False))
    grouped: dict[str, list[Tier3PromptRecord]] = {}
    skipped_ref_only: list[str] = []
    for cid, grp in grouped_all.items():
        if not include_ref and _is_reference_only_prompt(grp[0]):
            skipped_ref_only.append(cid)
            continue
        grouped[cid] = grp

    if not grouped:
        raise ValueError(
            f"Zero scored contrasts remained after skipping {len(skipped_ref_only)} reference-only "
            f"contrasts in {prompts_path}."
        )

    num_repeats = max(len(g) for g in grouped.values())

    # Exact SHA-256 deduplication by (prompt_text, repeat_count)
    dedup_groups: dict[str, list[str]] = {}
    prompt_hash_by_cid: dict[str, str] = {}
    cohort_scored_counts: dict[str, int] = {}
    cohort_unique_hashes: dict[str, set[str]] = {}
    for cid, grp in grouped.items():
        p_hash = compute_prompt_sha256(grp[0].prompt_text)
        prompt_hash_by_cid[cid] = p_hash
        dedup_groups.setdefault(p_hash, []).append(cid)
        cohort_key = grp[0].cohort_id
        cohort_scored_counts[cohort_key] = cohort_scored_counts.get(cohort_key, 0) + 1
        cohort_unique_hashes.setdefault(cohort_key, set()).add(p_hash)

    n_total_contrasts = len(grouped_all)
    n_scored_contrasts = len(grouped)
    n_unique_prompts = len(dedup_groups)
    print(
        f"[tier3-infer] Pre-inference summary: total={n_total_contrasts} contrasts | "
        f"reference-only skipped={len(skipped_ref_only)} | scored={n_scored_contrasts} | "
        f"unique after SHA-256 dedup={n_unique_prompts}",
        flush=True,
    )
    print(
        f"[tier3-infer] GPU generations: {n_unique_prompts} unique x {num_repeats} = "
        f"{n_unique_prompts * num_repeats} (vs {n_scored_contrasts * num_repeats} un-deduped; "
        f"saved {(n_scored_contrasts - n_unique_prompts) * num_repeats} generations)",
        flush=True,
    )
    for cohort_key in sorted(cohort_scored_counts):
        print(
            f"  - {cohort_key}: {cohort_scored_counts[cohort_key]} scored contrasts -> "
            f"{len(cohort_unique_hashes[cohort_key])} unique prompts",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "tier3_generations.jsonl"
    unique_ckpt_path = out_dir / "tier3_unique_generations.jsonl"
    if not args.resume:
        for p in (ckpt_path, unique_ckpt_path):
            if p.exists():
                p.unlink()

    expected_hashes = set(dedup_groups.keys())
    cached_by_hash: dict[str, dict[str, Any]] = {}
    if args.resume:
        cached_by_hash, stale_count = _extract_valid_cached_generations_by_hash(
            (unique_ckpt_path, ckpt_path),
            expected_hashes=expected_hashes,
            min_repeats=num_repeats,
        )
        if stale_count > 0:
            print(
                f"[tier3-infer] Ignored {stale_count} stale/mismatched cached generation record(s) "
                "(missing or mismatched prompt_sha256).",
                flush=True,
            )
            if unique_ckpt_path.exists():
                valid_unique_rows = [
                    {**rec, "prompt_id": f"dedup_{h[:16]}", "prompt_sha256": h}
                    for h, rec in cached_by_hash.items()
                ]
                _atomic_write_jsonl(valid_unique_rows, unique_ckpt_path)

    pending_unique_items: list[dict[str, Any]] = []
    for p_hash, cids in dedup_groups.items():
        if p_hash in cached_by_hash:
            continue
        rep = grouped[cids[0]][0]
        pending_unique_items.append(
            {
                "prompt_id": f"dedup_{p_hash[:16]}",
                "prompt": rep.prompt_text,
                "prompt_sha256": p_hash,
                "contrast_id": rep.contrast_id,
                "cohort_id": rep.cohort_id,
                "patient_id": rep.patient_id,
                "compartment": rep.compartment,
                "contrast_type": rep.contrast_type,
                "treatment_arm": rep.treatment_arm,
                "is_leakage_control": rep.is_leakage_control,
                "is_primary_chemo_io": rep.is_primary_chemo_io,
                "outcome_blind": is_prompt_record_outcome_blind(rep),
                "dedup_group_size": len(cids),
            }
        )

    if pending_unique_items:
        hf_token = os.environ.get("HF_TOKEN") or None
        local_model_dir = snapshot_download(
            repo_id=args.model_id, cache_dir=str(args.hf_cache_dir), token=hf_token
        )
        vllm_cfg = VLLMGenerationConfig(
            model_id=args.model_id,
            model_path=str(local_model_dir),
            dtype="bfloat16",
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            max_new_tokens=int(args.max_new_tokens),
            num_repeats=int(num_repeats),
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
        print(
            f"[tier3-infer] Running vLLM on {len(pending_unique_items)} pending unique prompts "
            f"(cached={len(cached_by_hash)}/{n_unique_prompts}) x {num_repeats} repeats -> {unique_ckpt_path}",
            flush=True,
        )
        runner = VLLMCellGemmaRunner(vllm_cfg)
        try:
            newly_completed = runner.run(pending_unique_items, checkpoint_path=unique_ckpt_path)
        finally:
            runner.close()
        completed_recs = (
            list(newly_completed.values())
            if isinstance(newly_completed, Mapping)
            else list(newly_completed)
        )
        for rec in completed_recs:
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            h = str(rec.get("prompt_sha256") or meta.get("prompt_sha256") or "").strip()
            if h:
                cached_by_hash[h] = dict(rec)
    else:
        print(
            f"[tier3-infer] All {n_unique_prompts} unique prompts already cached with matching SHA-256; "
            "skipping vLLM and fanning out directly.",
            flush=True,
        )

    # Fan out unique prompt generations to every matching scored contrast_id atomically
    fanned_out: list[dict[str, Any]] = []
    for cid, grp in grouped.items():
        p_hash = prompt_hash_by_cid[cid]
        gen_rec = cached_by_hash.get(p_hash)
        if gen_rec is None:
            continue
        rep = grp[0]
        gens = list(gen_rec.get("generations", []))
        truncs = list(gen_rec.get("is_truncated", [False] * len(gens)))
        toks = list(gen_rec.get("generated_tokens", []))
        group_cids = dedup_groups[p_hash]
        fanned_out.append(
            {
                "prompt_id": cid,
                "contrast_id": cid,
                "prompt_sha256": p_hash,
                "dedup_representative_contrast_id": group_cids[0],
                "generations": gens,
                "generated_tokens": toks,
                "is_truncated": truncs,
                "metadata": {
                    "contrast_id": cid,
                    "cohort_id": rep.cohort_id,
                    "patient_id": rep.patient_id,
                    "compartment": rep.compartment,
                    "contrast_type": rep.contrast_type,
                    "treatment_arm": rep.treatment_arm,
                    "response_label": rep.response_label,
                    "is_leakage_control": rep.is_leakage_control,
                    "is_primary_chemo_io": rep.is_primary_chemo_io,
                    "outcome_blind": is_prompt_record_outcome_blind(rep),
                    "prompt_sha256": p_hash,
                    "dedup_group_size": len(group_cids),
                },
            }
        )
    _atomic_write_jsonl(fanned_out, ckpt_path)

    summary = {
        "phase": "inference",
        "model_id": args.model_id,
        "prompts_jsonl": str(prompts_path),
        "generations_jsonl": str(ckpt_path),
        "unique_generations_jsonl": str(unique_ckpt_path),
        "outcome_blind_enforced": not bool(getattr(args, "allow_non_outcome_blind", False)),
        "n_contrasts_total": n_total_contrasts,
        "n_reference_only_skipped": len(skipped_ref_only),
        "n_contrasts": n_scored_contrasts,
        "n_unique_prompts": n_unique_prompts,
        "n_unique_pending_run": len(pending_unique_items),
        "unique_prompts_by_cohort": {k: len(v) for k, v in sorted(cohort_unique_hashes.items())},
        "num_repeats": num_repeats,
        "n_gpu_generations_total": n_unique_prompts * num_repeats,
        "n_gpu_generations_saved_by_dedup": (n_scored_contrasts - n_unique_prompts) * num_repeats,
        "n_completed": len(fanned_out),
    }
    atomic_write_json(out_dir / "tier3_inference_summary.json", summary)
    print(
        f"[tier3-infer] Fanned out {len(fanned_out)}/{n_scored_contrasts} contrasts "
        f"(from {n_unique_prompts} unique prompts) -> {ckpt_path}",
        flush=True,
    )
    return summary


def _load_generations_by_contrast(path: Path) -> dict[str, list[tuple[str, bool]]]:
    gens: dict[str, list[tuple[str, bool]]] = {}
    for rec in JsonlCheckpointStore(path).iter_records():
        cid = str(rec.get("contrast_id") or "").strip() or _SEED_SUFFIX_RE.sub("", str(rec.get("prompt_id") or "").strip())
        if not cid:
            continue
        if isinstance(rec.get("generations"), list):
            truncs = rec.get("is_truncated") if isinstance(rec.get("is_truncated"), list) else []
            for idx, txt in enumerate(rec["generations"]):
                gens.setdefault(cid, []).append((str(txt), bool(truncs[idx]) if idx < len(truncs) else False))
        elif (txt := rec.get("generation") or rec.get("generated_text") or rec.get("text")) is not None:
            gens.setdefault(cid, []).append((str(txt), bool(rec.get("is_truncated", False))))
    return gens


def _resolve_decoder_spec(
    name: str, args: argparse.Namespace, hf_token: str | None
) -> tuple[ExpressionDecoder | None, Mapping[str, float], str, Sequence[float] | None, bool] | None:
    """Resolve a Phase C decoder spec -> `(decoder, mean_deltas, prior_mode, task_oh, is_prior_only)`."""
    key = str(name).strip().lower()
    if key == "lusc_bulk":
        dec = load_optional_lusc_bulk_decoder(args.lusc_bulk_decoder_dir, device="cpu")
        if dec is None:
            print(f"[tier3-eval] Skipping lusc_bulk (no checkpoint at {args.lusc_bulk_decoder_dir})", flush=True)
            return None
        base_dir = Path(args.lusc_bulk_decoder_dir)
        md_path = (base_dir if base_dir.is_dir() else base_dir.parent) / "mean_delta_global.json"
        md = json.loads(md_path.read_text(encoding="utf-8")) if md_path.is_file() else {}
        validate_decoder_task_one_hot(dec, MEAN_GLOBAL_TASK_ONE_HOT)
        return dec, {str(k).upper(): float(v) for k, v in md.items()}, "mean_global", MEAN_GLOBAL_TASK_ONE_HOT, False
    if key == "tisch":
        try:
            dec, md = load_pretrained_decoder("tisch", model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
        except Exception:
            print("[tier3-eval] decoders/tisch unavailable; falling back to tahoe weights with unconditioned slot 0", flush=True)
            dec, md = load_pretrained_decoder("tahoe", model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
        dec = dec.to("cpu").eval()
        validate_decoder_task_one_hot(dec, TISCH_TASK_ONE_HOT)
        return dec, md, "unconditioned", TISCH_TASK_ONE_HOT, False
    if key == "tisch_mean_global":
        dec, md = load_pretrained_decoder("tisch", model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
        dec = dec.to("cpu").eval()
        validate_decoder_task_one_hot(dec, MEAN_GLOBAL_TASK_ONE_HOT)
        return dec, md, "mean_global", MEAN_GLOBAL_TASK_ONE_HOT, False
    if key == "tisch_prior_only":
        _, md = load_pretrained_decoder("tisch", model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
        return None, md, "prior_only", None, True
    if key in ("tahoe_mean_global", "mean_global"):
        dec, md = load_pretrained_decoder("tahoe", model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
        dec = dec.to("cpu").eval()
        validate_decoder_task_one_hot(dec, MEAN_GLOBAL_TASK_ONE_HOT)
        return dec, md, "mean_global", MEAN_GLOBAL_TASK_ONE_HOT, False
    if key == "tahoe_prior_only":
        _, md = load_pretrained_decoder("tahoe", model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
        return None, md, "prior_only", None, True
    if key not in PRETRAINED_SWEEP_DECODERS:
        raise ValueError(
            f"Unsupported decoder {name!r}; expected one of {DEFAULT_PHASE_C_DECODERS}, "
            f"'mean_global' (alias), or {PRETRAINED_SWEEP_DECODERS}."
        )
    dec, md = load_pretrained_decoder(key, model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
    dec = dec.to("cpu").eval()
    validate_decoder_task_one_hot(dec, MEAN_GLOBAL_TASK_ONE_HOT)
    return dec, md, "mean_global", MEAN_GLOBAL_TASK_ONE_HOT, False


def _load_tier3_bundles(tier3_dir: Path, allowed: set[str] | None) -> list[Tier3CohortBundle]:
    bundles: list[Tier3CohortBundle] = []
    for npz_path in sorted(Path(tier3_dir).glob("*_contrasts.npz")):
        manifest = npz_path.with_name(npz_path.name.replace("_contrasts.npz", "_manifest.csv"))
        if manifest.is_file() and _cohort_matches((b := load_tier3_bundle(npz_path, manifest)).cohort_id, allowed):
            bundles.append(b)
    if not bundles:
        raise FileNotFoundError(f"No Tier 3 contrast bundles found under {tier3_dir} for cohorts={allowed}.")
    return bundles


def run_phase_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Phase C (CPU): Decode Tier 3 generations across decoders and run Gate 5 clinical eval."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_path = next((p for p in (out_dir / "tier3_generations.jsonl", Path(args.tier3_dir) / "tier3_generations.jsonl") if p.is_file()), None)
    if gen_path is None:
        raise FileNotFoundError(f"tier3_generations.jsonl not found in {out_dir} or {args.tier3_dir}.")

    bundles = _load_tier3_bundles(Path(args.tier3_dir), _resolve_allowed_cohorts(args.cohorts))
    gens_by_cid = _load_generations_by_contrast(gen_path)
    gene_to_union: dict[str, int] = {}
    col_maps: list[tuple[np.ndarray, np.ndarray]] = []
    for b in bundles:
        dst = [gene_to_union.setdefault(str(g).strip().upper(), len(gene_to_union)) for g in b.gene_names]
        col_maps.append((np.arange(len(b.gene_names), dtype=np.int64), np.asarray(dst, dtype=np.int64)))

    eval_items = [
        (b_i, r_i, rec, samples)
        for b_i, b in enumerate(bundles)
        for r_i, rec in enumerate(b.records)
        if rec.n_pseudobulks_treated > 0 and (samples := gens_by_cid.get(rec.contrast_id))
    ]
    if not eval_items:
        raise ValueError(f"Zero scored contrasts matched between bundles in {args.tier3_dir} and {gen_path}.")

    n_rows, n_union = len(eval_items), len(gene_to_union)
    obs_deltas = np.full((n_rows, n_union), np.nan, dtype=np.float32)
    manifest_records = [rec.to_manifest_row() for _, _, rec, _ in eval_items]
    for row_i, (b_i, r_i, _, _) in enumerate(eval_items):
        src_i, dst_i = col_maps[b_i]
        obs_deltas[row_i, dst_i] = bundles[b_i].delta_expr[r_i, src_i]

    hf_token = os.environ.get("HF_TOKEN") or None
    preds_by_dec, valid_by_dec, trunc_by_dec = {}, {}, {}
    for dec_name in args.decoders:
        if (spec := _resolve_decoder_spec(dec_name, args, hf_token)) is None:
            continue
        decoder, mean_deltas, prior_mode, task_oh, is_prior_only = spec
        mean_vecs = [np.asarray([float(mean_deltas.get(str(g).strip().upper(), 0.0)) for g in b.gene_names], dtype=np.float32) for b in bundles]
        pred_mat = np.full((n_rows, n_union), np.nan, dtype=np.float32)
        valids, truncs = [], []
        for row_i, (b_i, r_i, _, samples) in enumerate(eval_items):
            b, ctrl = bundles[b_i], bundles[b_i].control_expr[r_i]
            src_i, dst_i = col_maps[b_i]
            if is_prior_only:
                prior_lfc = (np.maximum(0.0, ctrl + mean_vecs[b_i]) - ctrl).astype(np.float32)
                pred_mat[row_i, dst_i] = prior_lfc[src_i]
                valids.append(len(samples))
                truncs.append(float(np.mean([float(t) for _, t in samples])))
                continue
            assert decoder is not None
            base = (
                ctrl
                if prior_mode == "unconditioned"
                else np.maximum(0.0, ctrl + mean_vecs[b_i]).astype(np.float32)
            )
            lfcs = [
                reconstruct_expression(txt, b.gene_names, ctrl, base, decoder, prior_mode=prior_mode, task_one_hot=task_oh, is_truncated=is_t, device="cpu")[1]
                for txt, is_t in samples
            ]
            pred_mat[row_i, dst_i] = np.mean(np.stack(lfcs, axis=0), axis=0)[src_i]
            valids.append(len(lfcs))
            truncs.append(float(np.mean([float(t) for _, t in samples])))
        preds_by_dec[dec_name], valid_by_dec[dec_name], trunc_by_dec[dec_name] = pred_mat, valids, truncs

    report = evaluate_tier3_multi_decoder(
        preds_by_dec, obs_deltas, manifest_records, out_dir=out_dir,
        valid_counts_by_decoder=valid_by_dec, truncation_rates_by_decoder=trunc_by_dec, seed=int(args.seed),
    )
    delta_leak_json = atomic_write_json(out_dir / "tier3_tcell_delta_leak.json", report["delta_leak_by_decoder"])
    eval_summary_path = out_dir / "tier3_eval_summary.json"
    report.setdefault("written_files", {})["tcell_delta_leak_json"] = str(delta_leak_json)
    report["written_files"]["eval_summary_json"] = str(eval_summary_path)
    atomic_write_json(eval_summary_path, report)

    print("\n[tier3-eval] Multi-Decoder Summary", flush=True)
    print(
        f"{'Decoder':<18} {'Unseen r':>9} {'Unseen t_nk':>11} {'Leak 176021':>11} "
        f"{'Delta_leak [95% CI]':>27} {'Unseen MSE':>11}",
        flush=True,
    )
    for dec_name, s in report["decoder_summaries"].items():
        ci_str = f"{s['delta_leak_pearson']:+.4f} [{s['delta_leak_ci_low']:+.4f}, {s['delta_leak_ci_high']:+.4f}]"
        print(
            f"{dec_name:<18} {s['unseen_mean_pearson']:>9.4f} {s['unseen_t_nk_mean_pearson']:>11.4f} "
            f"{s['leakage_t_nk_mean_pearson']:>11.4f} {ci_str:>27} {s['unseen_mean_mse']:>11.5f}",
            flush=True,
        )
    print(f"[tier3-eval] Gate 5 passed={report['gate5_summary']['passed']} -> {eval_summary_path}", flush=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_phase_inference(args) if args.phase == "inference" else run_phase_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
