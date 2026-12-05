#!/usr/bin/env python3
"""Week 5 Tier 3 clinical CLI runner: Phase B vLLM inference and Phase C multi-decoder eval."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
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
    TASK_ONE_HOT,
    ExpressionDecoder,
    load_pretrained_decoder,
    reconstruct_expression,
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
    load_tier3_prompts_jsonl,
)

TISCH_TASK_ONE_HOT: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
MEAN_GLOBAL_TASK_ONE_HOT: tuple[float, ...] = tuple(TASK_ONE_HOT["mean_global"])
_SEED_SUFFIX_RE = re.compile(r"__s\d+$")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build Tier 3 inference/eval CLI parser (contract shared with Notebook 06)."""
    parser = argparse.ArgumentParser(description="Run Week 5 Tier 3 clinical vLLM inference or multi-decoder eval.")
    parser.add_argument("--phase", choices=("inference", "eval"), required=True, help="Execution phase.")
    parser.add_argument("--tier3-dir", type=Path, default=Path("data/processed/tier3"), help="Prepared Tier 3 dir.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/tier3_clinical"), help="Output results dir.")
    parser.add_argument("--hf-cache-dir", type=Path, default=Path("/content/hf_cache"), help="HF local cache dir.")
    parser.add_argument("--model-id", default=os.environ.get("CELLGEMMA_MODEL_ID", DEFAULT_MODEL_ID), help="HF model ID.")
    parser.add_argument("--cohorts", nargs="+", default=None, help="Optional cohort subset filter.")
    parser.add_argument("--decoders", nargs="+", default=["tisch", "mean_global", "lusc_bulk"], help="Eval decoders.")
    parser.add_argument("--lusc-bulk-decoder-dir", type=Path, default=None, help="Optional Week 4 safetensors dir.")
    parser.add_argument("--max-new-tokens", type=int, default=8192, help="Max generated tokens (default: 8192).")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7).")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top-p (default: 1.0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True, help="Resume JSONL checkpoint.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing JSONL checkpoint.")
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


def run_phase_inference(args: argparse.Namespace) -> dict[str, Any]:
    """Phase B (GPU): Run resumable bfloat16 eager vLLM generation on Tier 3 prompts JSONL."""
    from huggingface_hub import snapshot_download

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    prompts_path = Path(args.tier3_dir) / "tier3_prompts.jsonl"
    if not prompts_path.is_file():
        raise FileNotFoundError(f"Tier 3 prompts JSONL not found at {prompts_path}.")

    allowed = _resolve_allowed_cohorts(args.cohorts)
    records = [r for r in load_tier3_prompts_jsonl(prompts_path) if _cohort_matches(r.cohort_id, allowed)]
    if not records:
        raise ValueError(f"No Tier 3 prompts matched cohorts={args.cohorts} in {prompts_path}.")

    grouped: dict[str, list[Tier3PromptRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.contrast_id, []).append(rec)
    num_repeats = max(len(g) for g in grouped.values())
    items = [
        {
            "prompt_id": g[0].contrast_id, "prompt": g[0].prompt_text, "contrast_id": g[0].contrast_id,
            "cohort_id": g[0].cohort_id, "patient_id": g[0].patient_id, "compartment": g[0].compartment,
            "contrast_type": g[0].contrast_type, "treatment_arm": g[0].treatment_arm,
            "response_label": g[0].response_label, "is_leakage_control": g[0].is_leakage_control,
            "is_primary_chemo_io": g[0].is_primary_chemo_io,
        }
        for g in grouped.values()
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "tier3_generations.jsonl"
    if not args.resume and ckpt_path.exists():
        ckpt_path.unlink()

    hf_token = os.environ.get("HF_TOKEN") or None
    local_model_dir = snapshot_download(repo_id=args.model_id, cache_dir=str(args.hf_cache_dir), token=hf_token)
    vllm_cfg = VLLMGenerationConfig(
        model_id=args.model_id, model_path=str(local_model_dir), dtype="bfloat16",
        temperature=float(args.temperature), top_p=float(args.top_p), max_new_tokens=int(args.max_new_tokens),
        num_repeats=int(num_repeats), enable_prefix_caching=True, gpu_memory_utilization=0.90,
        max_model_len=14336, max_num_batched_tokens=4096, max_num_seqs=16, enforce_eager=True,
        cudagraph_only=resolve_vllm_cudagraph_only(default=False), disable_cutedsl_warmup=True,
        disable_v1_multiprocessing=True, chunk_size=4, download_dir=str(args.hf_cache_dir), seed=int(args.seed),
    )
    print(f"[tier3-infer] {len(items)} contrasts x {num_repeats} samples -> {ckpt_path}", flush=True)
    runner = VLLMCellGemmaRunner(vllm_cfg)
    try:
        completed = runner.run(items, checkpoint_path=ckpt_path)
    finally:
        runner.close()

    summary = {
        "phase": "inference", "model_id": args.model_id, "prompts_jsonl": str(prompts_path),
        "generations_jsonl": str(ckpt_path), "n_contrasts": len(items),
        "num_repeats": num_repeats, "n_completed": len(completed),
    }
    atomic_write_json(out_dir / "tier3_inference_summary.json", summary)
    print(f"[tier3-infer] Completed {len(completed)}/{len(items)} contrasts -> {ckpt_path}", flush=True)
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
) -> tuple[ExpressionDecoder, Mapping[str, float], str, Sequence[float]] | None:
    key = str(name).strip().lower()
    if key == "lusc_bulk":
        dec = load_optional_lusc_bulk_decoder(args.lusc_bulk_decoder_dir, device="cpu")
        if dec is None:
            print(f"[tier3-eval] Skipping lusc_bulk (no checkpoint at {args.lusc_bulk_decoder_dir})", flush=True)
            return None
        base_dir = Path(args.lusc_bulk_decoder_dir)
        md_path = (base_dir if base_dir.is_dir() else base_dir.parent) / "mean_delta_global.json"
        md = json.loads(md_path.read_text(encoding="utf-8")) if md_path.is_file() else {}
        return dec, {str(k).upper(): float(v) for k, v in md.items()}, "mean_global", MEAN_GLOBAL_TASK_ONE_HOT
    if key == "tisch":
        try:
            dec, md = load_pretrained_decoder("tisch", model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
        except Exception:
            print("[tier3-eval] decoders/tisch unavailable; falling back to tahoe weights with TISCH slot 6", flush=True)
            dec, md = load_pretrained_decoder("tahoe", model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
        return dec.to("cpu").eval(), md, "unconditioned", TISCH_TASK_ONE_HOT
    hf_name = "tahoe" if key == "mean_global" else key
    if hf_name not in PRETRAINED_SWEEP_DECODERS:
        raise ValueError(f"Unsupported decoder {name!r}; expected tisch, mean_global, lusc_bulk, or {PRETRAINED_SWEEP_DECODERS}.")
    dec, md = load_pretrained_decoder(hf_name, model_id=args.model_id, cache_dir=str(args.hf_cache_dir), hf_token=hf_token)
    return dec.to("cpu").eval(), md, "mean_global", MEAN_GLOBAL_TASK_ONE_HOT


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
        decoder, mean_deltas, prior_mode, task_one_hot = spec
        mean_vecs = [np.asarray([float(mean_deltas.get(str(g).strip().upper(), 0.0)) for g in b.gene_names], dtype=np.float32) for b in bundles]
        pred_mat = np.full((n_rows, n_union), np.nan, dtype=np.float32)
        valids, truncs = [], []
        for row_i, (b_i, r_i, _, samples) in enumerate(eval_items):
            b, ctrl = bundles[b_i], bundles[b_i].control_expr[r_i]
            base = ctrl if prior_mode == "unconditioned" else (ctrl + mean_vecs[b_i])
            lfcs = [
                reconstruct_expression(txt, b.gene_names, ctrl, base, decoder, prior_mode=prior_mode, task_one_hot=task_one_hot, is_truncated=is_t, device="cpu")[1]
                for txt, is_t in samples
            ]
            src_i, dst_i = col_maps[b_i]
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
    print(f"{'Decoder':<14} {'Unseen r':>9} {'Unseen T r':>11} {'Leak T r':>9} {'Delta_leak':>11} {'Resp AUROC':>11}", flush=True)
    for dec_name, s in report["decoder_summaries"].items():
        print(
            f"{dec_name:<14} {s['unseen_mean_pearson']:>9.4f} {s['unseen_t_nk_mean_pearson']:>11.4f} "
            f"{s['leakage_t_nk_mean_pearson']:>9.4f} {s['delta_leak_pearson']:>11.4f} {s['mean_responder_auroc']:>11.4f}",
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
