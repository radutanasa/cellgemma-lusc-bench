#!/usr/bin/env python3
"""Tier 1 SW 900 (CVCL_1731) smoke test & Gate 1 CLI runner for Google Colab L4.

Runnable either via Google Colab CLI (`colab exec -s t1-smoke -f scripts/run_tier1_smoke.py --timeout 0`)
or directly as a Python CLI (`python scripts/run_tier1_smoke.py --parity-n-drugs 20`).
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# Ensure local/Colab repo src/ is importable even before PEP 660 .pth reload in running kernels
for _candidate in (
    Path(__file__).resolve().parents[1] / "src" if "__file__" in globals() else None,
    Path("/content/cellgemma-lusc-bench/src"),
):
    if _candidate is not None and _candidate.is_dir():
        _src_str = str(_candidate)
        if _src_str not in sys.path:
            sys.path.insert(0, _src_str)
            importlib.invalidate_caches()

from cellgemma_lusc.checkpoint import (  # noqa: E402
    DEFAULT_DRIVE_ROOT,
    DEFAULT_EPHEMERAL_HF_CACHE,
    setup_colab_paths,
    unassign_colab_runtime,
)
from cellgemma_lusc.colab_env import (  # noqa: E402
    DEFAULT_ENV_PATH,
    ensure_drive_mounted,
    load_colab_secrets,
    should_auto_unassign,
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create argument parser with environment-variable fallbacks for `colab exec -f`."""
    parser = argparse.ArgumentParser(
        description="Run Tier 1 Tahoe-100M SW 900 smoke test and Gate 1 parity evaluation."
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b"),
        help="Hugging Face model repository ID (default: google/cellgemma-e4b).",
    )
    parser.add_argument(
        "--drive-root",
        default=os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT),
        help="Persistent root directory for processed data, checkpoints, and metrics.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        default=os.environ.get("HF_CACHE_DIR", DEFAULT_EPHEMERAL_HF_CACHE),
        help="Ephemeral local SSD cache directory for 15.6 GB model weights.",
    )
    parser.add_argument(
        "--env-file",
        default=os.environ.get("CELLGEMMA_ENV_FILE", str(DEFAULT_ENV_PATH)),
        help="Optional ephemeral .env file path (default: /content/.env).",
    )
    parser.add_argument(
        "--top-n-drugs",
        type=int,
        default=_env_int("TOP_N_DRUGS", 20),
        help="Number of active SW 900 drugs to evaluate (default: 20).",
    )
    parser.add_argument(
        "--parity-n-drugs",
        type=int,
        default=_env_int("PARITY_N_DRUGS", 3),
        help="Number of drugs for HF generate() parity comparison (default: 3; set 20 for full parity).",
    )
    parser.add_argument(
        "--num-repeats",
        type=int,
        default=_env_int("NUM_REPEATS", 5),
        help="Number of stochastic repeats M per prompt (default: 5).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=_env_int("MAX_NEW_TOKENS", 8192),
        help="Maximum generated tokens per repeat (default: 8192).",
    )
    parser.add_argument(
        "--shards-per-plate",
        type=int,
        default=_env_int("SHARDS_PER_PLATE", 30),
        help="High-dose Tahoe shards per plate to scan via PyArrow pushdown (default: 30).",
    )
    parser.add_argument(
        "--vllm-chunk-size",
        type=int,
        default=_env_int("VLLM_CHUNK_SIZE", 5),
        help="Prompts per vLLM checkpoint chunk (default: 5).",
    )
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("VLLM_ENFORCE_EAGER", "1").strip().lower()
        not in ("0", "false", "no"),
        help=(
            "Keep vLLM in eager mode (default True on 22 GiB L4 because torch.compile peaks at "
            "~5.67 GiB transient activations; pass --no-enforce-eager or VLLM_ENFORCE_EAGER=0 on A100)."
        ),
    )
    parser.add_argument(
        "--hf-batch-size",
        type=int,
        default=_env_int("HF_BATCH_SIZE", 5),
        help="Repeats per HF generate() batch (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_env_int("SEED", 42),
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--skip-gpu-check",
        action="store_true",
        help="Skip the >= 22 GB VRAM + bfloat16 GPU guard (debugging only).",
    )
    parser.add_argument(
        "--skip-hf-parity",
        action="store_true",
        help="Skip HF generate() parity run (vLLM only; parity diff set to 0.0).",
    )
    parser.add_argument(
        "--auto-unassign",
        action="store_true",
        help="Call google.colab.runtime.unassign() after completion (or set AUTO_UNASSIGN_RUNTIME=1).",
    )
    return parser


def _verify_gpu_ready() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Provision a Colab L4 runtime (`colab new -s w1 --gpu L4`)."
        )
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"[gpu] {gpu_name} | VRAM={vram_gb:.1f} GB | bfloat16={bf16_ok}", flush=True)
    if not bf16_ok:
        raise RuntimeError(f"GPU {gpu_name} lacks native bfloat16 support required for Gate 1.")
    if vram_gb < 22.0:
        raise RuntimeError(
            f"Detected {vram_gb:.1f} GB VRAM ({gpu_name}); full bf16 CellGemma requires >= 22 GB (L4/A100)."
        )


def run_tier1_smoke(args: argparse.Namespace) -> dict:
    """Execute the complete Tier 1 SW 900 smoke test and return the Gate 1 summary dict."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from cellgemma_lusc.data.tahoe_sw900 import extract_sw900_active_subset
    from cellgemma_lusc.decoder.expression_decoder import (
        count_parameters,
        load_pretrained_decoder,
        reconstruct_expression,
    )
    from cellgemma_lusc.evaluation.metrics import (
        evaluate_gate1,
        evaluate_perturbation_predictions,
        pearson_delta,
    )
    from cellgemma_lusc.inference.hf_runner import HFGenerationConfig, run_hf_inference
    from cellgemma_lusc.inference.vllm_runner import VLLMCellGemmaRunner, VLLMGenerationConfig
    from cellgemma_lusc.prompts.builder import (
        build_prompt,
        format_drug_perturbation,
        tokenize_for_cellgemma,
    )

    secret_sources = load_colab_secrets(("GITHUB_TOKEN", "HF_TOKEN"), env_path=args.env_file)
    print(f"[secrets] sources={secret_sources}", flush=True)

    if str(args.drive_root).startswith("/content/drive"):
        mounted = ensure_drive_mounted("/content/drive")
        print(f"[drive] mounted={mounted}", flush=True)

    if not args.skip_gpu_check:
        _verify_gpu_ready()

    paths = setup_colab_paths(
        drive_root=args.drive_root,
        hf_cache_dir=args.hf_cache_dir,
        set_env=True,
    )
    hf_token = os.environ.get("HF_TOKEN") or None

    print(f"[model] Downloading {args.model_id} to ephemeral {paths.hf_cache_dir}...", flush=True)
    local_model_dir = snapshot_download(
        repo_id=args.model_id,
        cache_dir=str(paths.hf_cache_dir),
        token=hf_token,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, cache_dir=str(paths.hf_cache_dir), token=hf_token
    )
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot_id is None or int(eot_id) < 0:
        raise RuntimeError("Missing <turn|> special token in CellGemma tokenizer.")
    test_enc = tokenize_for_cellgemma(tokenizer, "Source: TP53\nTarget: ", return_tensors=None)
    ids = test_enc["input_ids"]
    if int(ids[0]) != int(tokenizer.bos_token_id) or int(ids[1]) == int(tokenizer.bos_token_id):
        raise RuntimeError(f"Unexpected BOS tokenization prefix: {ids[:4]}")
    print(
        f"[tokenizer] verified bos={tokenizer.bos_token_id} eos={tokenizer.eos_token_id} <turn|>={eot_id}",
        flush=True,
    )

    tahoe_decoder, mean_deltas = load_pretrained_decoder(
        "tahoe", model_id=args.model_id, cache_dir=str(paths.hf_cache_dir), hf_token=hf_token
    )
    param_stats = count_parameters(tahoe_decoder)
    if param_stats["linear"] != 2593 or param_stats["total_trainable"] != 2619:
        raise RuntimeError(f"Unexpected ExpressionDecoder parameter counts: {param_stats}")
    print(
        f"[decoder] strict load OK: {param_stats} | mean_delta_global genes={len(mean_deltas):,}",
        flush=True,
    )

    smoke_cache_path = paths.processed_dir / f"week1_sw900_active_top{args.top_n_drugs}_v2.npz"
    tahoe_genes = sorted(mean_deltas.keys())
    bundle = extract_sw900_active_subset(
        target_genes=tahoe_genes,
        cache_path=smoke_cache_path,
        top_n_drugs=args.top_n_drugs,
        plates=("plate3", "plate6"),
        shards_per_plate=args.shards_per_plate,
        pseudobulk_k=20,
        min_cells=100,
        min_ctrl_cells=200,
        min_split_half_r=0.50,
        max_cells_per_condition=None,
        num_workers=6,
        seed=args.seed,
        hf_token=hf_token,
    )
    print(
        f"[data] SW 900 bundle ready: {len(bundle.drug_names)} drugs x {len(bundle.genes):,} genes -> {smoke_cache_path}",
        flush=True,
    )

    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in bundle.genes], dtype=np.float32)
    baselines = np.maximum(0.0, bundle.ctrl_expr + mean_vec[None, :])

    prompt_items = []
    for idx, drug in enumerate(bundle.drug_names):
        pert_text = format_drug_perturbation(
            drug_name=drug,
            smiles=bundle.smiles[idx],
            concentration_um=bundle.concentrations_um[idx],
            canonicalize=True,
        )
        prompt = build_prompt(
            perturbation_text=pert_text,
            genes=bundle.genes,
            ctrl_expr=bundle.ctrl_expr[idx],
            baseline_expr=baselines[idx],
            prior_mode="mean_global",
            top_k=1000,
        )
        prompt_items.append(
            {
                "prompt_id": f"sw900_{bundle.plates[idx]}_{drug}",
                "prompt": prompt,
                "drug_idx": idx,
                "drug_name": drug,
                "plate": bundle.plates[idx],
            }
        )

    vllm_ckpt = paths.predictions_dir / "week1_sw900_vllm_bf16_v2.jsonl"
    vllm_cfg = VLLMGenerationConfig(
        model_id=args.model_id,
        model_path=str(local_model_dir),
        dtype="bfloat16",
        temperature=0.7,
        top_p=1.0,
        max_new_tokens=args.max_new_tokens,
        num_repeats=args.num_repeats,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.90,
        max_model_len=14336,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        enforce_eager=bool(args.enforce_eager),
        disable_cutedsl_warmup=True,
        disable_v1_multiprocessing=True,
        chunk_size=args.vllm_chunk_size,
        download_dir=str(paths.hf_cache_dir),
        seed=args.seed,
    )
    print(f"[vllm] Running resumable inference -> {vllm_ckpt}", flush=True)
    vllm_runner = VLLMCellGemmaRunner(vllm_cfg)
    vllm_records = vllm_runner.run(prompt_items, checkpoint_path=vllm_ckpt)
    vllm_runner.close()
    if torch.cuda.is_available():
        free_gb, total_gb = [b / (1024**3) for b in torch.cuda.mem_get_info()]
        print(f"[vllm] Free VRAM after close: {free_gb:.2f} / {total_gb:.2f} GB", flush=True)

    def _reconstruct_mean_lfc(
        records_by_id: dict, items: list[dict]
    ) -> tuple[np.ndarray, float, float]:
        lfc_rows: list[np.ndarray] = []
        latencies: list[float] = []
        for item in items:
            rec = records_by_id[item["prompt_id"]]
            idx = item["drug_idx"]
            repeat_lfcs = []
            for raw_text, trunc in zip(rec["generations"], rec["is_truncated"]):
                _, pred_lfc, _ = reconstruct_expression(
                    raw_text_or_parsed=raw_text,
                    genes=bundle.genes,
                    ctrl_expr=bundle.ctrl_expr[idx],
                    baseline_expr=baselines[idx],
                    decoder=tahoe_decoder,
                    prior_mode="mean_global",
                    is_truncated=bool(trunc),
                    apply_truncation_clamp=False,
                )
                repeat_lfcs.append(pred_lfc)
            lfc_rows.append(np.mean(np.stack(repeat_lfcs, axis=0), axis=0))
            latencies.append(float(rec["mean_latency_s"]))
        return (
            np.stack(lfc_rows, axis=0),
            float(np.mean(latencies)),
            float(np.median(latencies)),
        )

    true_deltas = bundle.pert_expr - bundle.ctrl_expr
    mean_shift_deltas = baselines - bundle.ctrl_expr
    vllm_pred_deltas, vllm_mean_latency, vllm_median_latency = _reconstruct_mean_lfc(
        vllm_records, prompt_items
    )

    per_drug_rows = evaluate_perturbation_predictions(
        names=bundle.drug_names,
        pred_deltas=vllm_pred_deltas,
        true_deltas=true_deltas,
        mean_shift_deltas=mean_shift_deltas,
        top_k_deg=50,
        split_half_r=bundle.split_half_r,
    )
    df_metrics = pd.DataFrame(per_drug_rows)
    vllm_pearsons = df_metrics["pearson_delta"].tolist()
    ms_pearsons = df_metrics["mean_shift_pearson_delta"].tolist()

    parity_n = min(int(args.parity_n_drugs), len(prompt_items))
    hf_mean_latency: float | None = None
    hf_median_latency: float | None = None
    if args.skip_hf_parity or parity_n <= 0:
        hf_pearsons = list(vllm_pearsons)
    else:
        hf_ckpt = paths.predictions_dir / "week1_sw900_hf_bf16_v2.jsonl"
        hf_cfg = HFGenerationConfig(
            model_id=args.model_id,
            precision="bf16",
            temperature=0.7,
            top_p=1.0,
            max_new_tokens=args.max_new_tokens,
            num_repeats=args.num_repeats,
            batch_size=args.hf_batch_size,
            cache_dir=str(paths.hf_cache_dir),
            seed=args.seed,
        )
        print(f"[hf] Running resumable parity ({parity_n} drugs) -> {hf_ckpt}", flush=True)
        hf_records = run_hf_inference(
            items=prompt_items[:parity_n],
            checkpoint_path=hf_ckpt,
            cfg=hf_cfg,
            hf_token=hf_token,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hf_pred_deltas, hf_mean_latency, hf_median_latency = _reconstruct_mean_lfc(
            hf_records, prompt_items[:parity_n]
        )
        hf_pearsons = [pearson_delta(hf_pred_deltas[i], true_deltas[i]) for i in range(parity_n)]

    gate1 = evaluate_gate1(
        vllm_pearsons=vllm_pearsons,
        hf_pearsons=hf_pearsons,
        mean_shift_pearsons=ms_pearsons,
        mean_latency_s=vllm_mean_latency,
        median_latency_s=vllm_median_latency,
        split_half_r=bundle.split_half_r,
    )

    vllm_gen_tokens = [
        int(tok)
        for item in prompt_items
        for tok in vllm_records[item["prompt_id"]].get("generated_tokens", [])
    ]
    vllm_trunc_flags = [
        bool(flag)
        for item in prompt_items
        for flag in vllm_records[item["prompt_id"]].get("is_truncated", [])
    ]
    vllm_token_stats = {
        "min": int(min(vllm_gen_tokens)) if vllm_gen_tokens else 0,
        "median": float(np.median(vllm_gen_tokens)) if vllm_gen_tokens else 0.0,
        "max": int(max(vllm_gen_tokens)) if vllm_gen_tokens else 0,
        "truncated_count": int(sum(vllm_trunc_flags)),
        "total_repeats": int(len(vllm_trunc_flags)),
    }

    metrics_csv = paths.metrics_dir / "week1_sw900_per_drug_v2.csv"
    gate1_json = paths.metrics_dir / "week1_gate1_summary_v2.json"
    df_metrics.to_csv(metrics_csv, index=False)
    summary_payload = {
        **gate1.to_dict(),
        "hf_mean_latency_s": hf_mean_latency,
        "hf_median_latency_s": hf_median_latency,
        "parity_n_drugs": parity_n,
        "skipped_hf_parity": bool(args.skip_hf_parity),
        "vllm_token_stats": vllm_token_stats,
    }
    with gate1_json.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    print(gate1.format_summary(), flush=True)
    print(
        f"[vllm] output tokens (min/median/max): "
        f"{vllm_token_stats['min']} / {vllm_token_stats['median']:.1f} / {vllm_token_stats['max']} "
        f"| truncated: {vllm_token_stats['truncated_count']}/{vllm_token_stats['total_repeats']}",
        flush=True,
    )
    print(f"[done] Saved {metrics_csv} and {gate1_json}", flush=True)

    auto_unassign = bool(args.auto_unassign) or should_auto_unassign(default=False)
    if auto_unassign:
        print("[runtime] Auto-unassign enabled; releasing Colab runtime...", flush=True)
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    else:
        print(
            "[runtime] Left active (stop via `colab stop -s <session>` or pass --auto-unassign).",
            flush=True,
        )

    return summary_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    # Ignore unknown kernel/IPython args when executed via `colab exec -f`
    args, _ = parser.parse_known_args(argv)
    result = run_tier1_smoke(args)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
