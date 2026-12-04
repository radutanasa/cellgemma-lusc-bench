#!/usr/bin/env python3
"""Week 2 Tier 1 SW 900 (100 active drugs) dual-phase CLI runner for Google Colab.

Splits cleanly into:
- `--stage prep`  (Phase A — CPU High-RAM, 0 GPU CUs): resumable per-plate full-plate
  PyArrow extraction across all 5 high-dose (5.0 uM) Tahoe plates -> `tier1_sw900_active_top100.npz`
  and `tier1_sw900_manifest.csv` on Google Drive.
- `--stage infer` (Phase B — L4 GPU): optional 1-drug `VLLM_CUDAGRAPH_ONLY=1` check vs eager
  fallback, plus resumable chunked `vLLM` inference (100 drugs x 5 repeats = 500 gens,
  checkpointed every 5 drugs to Drive JSONL).
- `--stage eval`  (CPU or GPU): Stage 2 `ExpressionDecoder` reconstruction, CellGemma vs
  Mean-Shift vs Zero-Delta evaluation, per-drug truncation diagnostics, and summary JSON/CSV.
- `--stage all`   : runs `prep` -> `infer` -> `eval` sequentially.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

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
from cellgemma_lusc.data.tahoe_sw900 import (  # noqa: E402
    HIGH_DOSE_PLATES,
    TIER1_DEFAULT_MIN_CELLS,
    TIER1_DEFAULT_MIN_CTRL_CELLS,
    TIER1_DEFAULT_MIN_SPLIT_HALF_R,
    TIER1_DEFAULT_TOP_N_DRUGS,
    extract_tier1_sw900_full_plates,
    load_smoke_bundle,
    load_tier1_manifest_csv,
    summarize_split_half_distribution,
)
from cellgemma_lusc.inference.vllm_runner import resolve_vllm_cudagraph_only  # noqa: E402

BUNDLE_FILENAME = "tier1_sw900_active_top100.npz"
MANIFEST_FILENAME = "tier1_sw900_manifest.csv"
PLATE_CKPT_SUBDIR = "tahoe_sw900_plates"
VLLM_CKPT_FILENAME = "tier1_sw900_100drugs_vllm_bf16.jsonl"
PER_DRUG_CSV_FILENAME = "tier1_sw900_100drugs_per_drug.csv"
SUMMARY_JSON_FILENAME = "tier1_sw900_100drugs_summary.json"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return bool(default)
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _parse_plates(raw: str) -> tuple[str, ...]:
    plates = tuple(p.strip() for p in raw.split(",") if p.strip())
    if not plates:
        raise ValueError("At least one high-dose Tahoe plate must be specified.")
    return plates


def build_arg_parser() -> argparse.ArgumentParser:
    """Create Tier 1 argument parser with env-var fallbacks for `colab exec -f`."""
    parser = argparse.ArgumentParser(
        description="Run Week 2 Tier 1 SW 900 (100 active drugs) prep, vLLM inference, and eval."
    )
    parser.add_argument(
        "--stage",
        choices=("prep", "infer", "eval", "all"),
        default=os.environ.get("TIER1_STAGE", "all"),
        help="Pipeline stage to run: prep (CPU High-RAM), infer (L4 GPU), eval, or all.",
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b"),
        help="Hugging Face model repository ID (default: google/cellgemma-e4b).",
    )
    parser.add_argument(
        "--drive-root",
        default=os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT),
        help="Persistent Drive root directory for processed bundles, checkpoints, and metrics.",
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
        "--plates",
        default=os.environ.get("TIER1_PLATES", ",".join(HIGH_DOSE_PLATES)),
        help="Comma-separated high-dose Tahoe plates (default: plate3,plate6,plate9,plate12,plate14).",
    )
    parser.add_argument(
        "--top-n-drugs",
        type=int,
        default=_env_int("TIER1_TOP_N_DRUGS", TIER1_DEFAULT_TOP_N_DRUGS),
        help="Number of active SW 900 drugs to select for Tier 1 (default: 100).",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=_env_int("TIER1_MIN_CELLS", TIER1_DEFAULT_MIN_CELLS),
        help="Minimum SW 900 perturbed cells per drug (default: 200).",
    )
    parser.add_argument(
        "--min-ctrl-cells",
        type=int,
        default=_env_int("TIER1_MIN_CTRL_CELLS", TIER1_DEFAULT_MIN_CTRL_CELLS),
        help="Minimum plate-matched DMSO_TF control cells (default: 500).",
    )
    parser.add_argument(
        "--min-split-half-r",
        type=float,
        default=_env_float("TIER1_MIN_SPLIT_HALF_R", TIER1_DEFAULT_MIN_SPLIT_HALF_R),
        help="Minimum disjoint split-half Pearson Delta threshold for strict tier (default: 0.60).",
    )
    parser.add_argument(
        "--extract-workers",
        type=int,
        default=_env_int("TIER1_EXTRACT_WORKERS", 6),
        help="Parallel PyArrow shard workers during Phase A extraction (default: 6; keeps disk < 2 GB).",
    )
    parser.add_argument(
        "--force-reselect",
        action="store_true",
        help="Re-run Top-N selection and overwrite manifest/bundle from existing per-plate checkpoints.",
    )
    parser.add_argument(
        "--num-repeats",
        type=int,
        default=_env_int("NUM_REPEATS", 5),
        help="Number of stochastic repeats M per drug prompt (default: 5).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=_env_int("MAX_NEW_TOKENS", 8192),
        help="Maximum generated tokens per repeat (default: 8192).",
    )
    parser.add_argument(
        "--vllm-chunk-size",
        type=int,
        default=_env_int("VLLM_CHUNK_SIZE", 5),
        help="Drugs per vLLM checkpoint chunk flushed to Drive JSONL (default: 5).",
    )
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("VLLM_ENFORCE_EAGER", True),
        help="Keep vLLM in eager mode (default True on 22 GiB L4; pass --no-enforce-eager on A100).",
    )
    parser.add_argument(
        "--cudagraph-only",
        action=argparse.BooleanOptionalAction,
        default=resolve_vllm_cudagraph_only(default=False),
        help=(
            "Opt-in (VLLM_CUDAGRAPH_ONLY=1): pass enforce_eager=False with "
            "CompilationConfig(mode=NONE, cudagraph_mode=FULL) to test ~0.09 GiB CUDA graphs "
            "without torch.compile's 5.67 GiB peak on L4."
        ),
    )
    parser.add_argument(
        "--probe-cudagraph-only",
        action="store_true",
        default=_env_bool("VLLM_PROBE_CUDAGRAPH_ONLY", False),
        help=(
            "Before the 100-drug run, test cudagraph_only=True on 1 drug and automatically "
            "fall back to enforce_eager=True if CUDA-graph capture fails or OOMs."
        ),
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
        help="Skip the >= 22 GB VRAM + bfloat16 GPU guard in infer stage (debugging only).",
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
            "CUDA GPU not detected. Provision a Colab L4 runtime (`colab new -s t1 --gpu L4`)."
        )
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"[gpu] {gpu_name} | VRAM={vram_gb:.1f} GB | bfloat16={bf16_ok}", flush=True)
    if not bf16_ok:
        raise RuntimeError(f"GPU {gpu_name} lacks native bfloat16 support required for Tier 1.")
    if vram_gb < 22.0:
        raise RuntimeError(
            f"Detected {vram_gb:.1f} GB VRAM ({gpu_name}); full bf16 CellGemma requires >= 22 GB (L4/A100)."
        )


def _load_tahoe_mean_deltas(
    model_id: str,
    cache_dir: str | Path,
    hf_token: str | None = None,
) -> dict[str, float]:
    """Download only `decoders/tahoe/mean_delta_global.json` (~600 KB) for Phase A CPU prep."""
    from huggingface_hub import hf_hub_download

    mean_path = Path(
        hf_hub_download(
            model_id,
            "decoders/tahoe/mean_delta_global.json",
            cache_dir=str(cache_dir),
            token=hf_token,
        )
    )
    with mean_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {str(k).upper(): float(v) for k, v in raw.items()}


def _build_tier1_prompt_items(
    bundle: Any,
    mean_deltas: dict[str, float],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    from cellgemma_lusc.prompts.builder import build_prompt, format_drug_perturbation

    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in bundle.genes], dtype=np.float32)
    baselines = np.maximum(0.0, bundle.ctrl_expr + mean_vec[None, :])
    prompt_items: list[dict[str, Any]] = []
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
                "prompt_id": f"tier1_sw900_{bundle.plates[idx]}_{drug}",
                "prompt": prompt,
                "drug_idx": idx,
                "drug_name": drug,
                "plate": bundle.plates[idx],
            }
        )
    return prompt_items, baselines


def run_stage_prep(args: argparse.Namespace, paths: Any, hf_token: str | None) -> dict[str, Any]:
    """Phase A (CPU High-RAM, 0 GPU CUs): full-plate extraction & Top-100 active drug selection."""
    plates = _parse_plates(args.plates)
    mean_deltas = _load_tahoe_mean_deltas(args.model_id, paths.hf_cache_dir, hf_token=hf_token)
    tahoe_genes = sorted(mean_deltas.keys())

    bundle_path = paths.processed_dir / BUNDLE_FILENAME
    manifest_path = paths.processed_dir / MANIFEST_FILENAME
    plate_ckpt_dir = paths.processed_dir / PLATE_CKPT_SUBDIR

    print(
        f"[prep] Starting resumable full-plate SW 900 extraction across {list(plates)} "
        f"(checkpoints -> {plate_ckpt_dir})",
        flush=True,
    )
    bundle, manifest_rows = extract_tier1_sw900_full_plates(
        target_genes=tahoe_genes,
        bundle_path=bundle_path,
        manifest_path=manifest_path,
        plate_checkpoint_dir=plate_ckpt_dir,
        plates=plates,
        top_n_drugs=args.top_n_drugs,
        pseudobulk_k=20,
        min_cells=args.min_cells,
        min_ctrl_cells=args.min_ctrl_cells,
        min_split_half_r=args.min_split_half_r,
        num_workers=args.extract_workers,
        seed=args.seed,
        hf_token=hf_token,
        force_reselect=bool(args.force_reselect),
    )
    qa = summarize_split_half_distribution(
        bundle, manifest_rows=manifest_rows, min_split_half_r=args.min_split_half_r
    )
    print(
        f"[prep] Saved {bundle_path} and {manifest_path} | "
        f"drugs={qa['n_drugs']} (strict={qa['n_strict']}, fallback={qa['n_fallback']}) | "
        f"split_half_r min/med/mean/max = "
        f"{qa['split_half_r_min']:.3f} / {qa['split_half_r_median']:.3f} / "
        f"{qa['split_half_r_mean']:.3f} / {qa['split_half_r_max']:.3f}",
        flush=True,
    )
    print(f"[prep] Plate distribution: {qa['plates']}", flush=True)
    return {
        "bundle_path": str(bundle_path),
        "manifest_path": str(manifest_path),
        "plate_checkpoint_dir": str(plate_ckpt_dir),
        "qa": qa,
    }


def run_stage_infer(args: argparse.Namespace, paths: Any, hf_token: str | None) -> dict[str, Any]:
    """Phase B (L4 GPU): optional 1-drug cudagraph_only probe + resumable 100-drug vLLM run."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from cellgemma_lusc.inference.vllm_runner import VLLMCellGemmaRunner, VLLMGenerationConfig
    from cellgemma_lusc.prompts.builder import tokenize_for_cellgemma

    if not args.skip_gpu_check:
        _verify_gpu_ready()

    bundle_path = paths.processed_dir / BUNDLE_FILENAME
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Missing Tier 1 bundle {bundle_path}. Run `--stage prep` on CPU High-RAM first."
        )
    bundle = load_smoke_bundle(bundle_path)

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

    mean_deltas = _load_tahoe_mean_deltas(args.model_id, paths.hf_cache_dir, hf_token=hf_token)
    prompt_items, _ = _build_tier1_prompt_items(bundle, mean_deltas)

    use_cudagraph_only = bool(args.cudagraph_only)
    use_enforce_eager = bool(args.enforce_eager)
    probe_report: dict[str, Any] | None = None

    if args.probe_cudagraph_only and prompt_items:
        print("[probe] Testing 1-drug VLLM_CUDAGRAPH_ONLY=1 before full 100-drug run...", flush=True)
        probe_cfg = VLLMGenerationConfig(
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
            enforce_eager=False,
            cudagraph_only=True,
            disable_cutedsl_warmup=True,
            disable_v1_multiprocessing=True,
            chunk_size=1,
            download_dir=str(paths.hf_cache_dir),
            seed=args.seed,
        )
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="tier1_cg_probe_") as tmp_probe_dir:
            probe_ckpt = Path(tmp_probe_dir) / "probe.jsonl"
            try:
                probe_runner = VLLMCellGemmaRunner(probe_cfg)
                probe_recs = probe_runner.run(prompt_items[:1], checkpoint_path=probe_ckpt)
                probe_runner.close()
                rec0 = probe_recs[prompt_items[0]["prompt_id"]]
                probe_report = {
                    "ok": True,
                    "mean_latency_s": float(rec0["mean_latency_s"]),
                    "wall_s": round(time.perf_counter() - t0, 2),
                }
                use_cudagraph_only = True
                use_enforce_eager = False
                print(
                    f"[probe] cudagraph_only SUCCEEDED ({probe_report['mean_latency_s']:.2f}s/gen); "
                    "using cudagraph_only=True for full Tier 1 run.",
                    flush=True,
                )
            except Exception as exc:
                probe_report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                use_cudagraph_only = False
                use_enforce_eager = True
                print(
                    f"[probe] cudagraph_only FAILED ({probe_report['error']}); "
                    "falling back safely to enforce_eager=True.",
                    flush=True,
                )

    vllm_ckpt = paths.predictions_dir / VLLM_CKPT_FILENAME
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
        enforce_eager=use_enforce_eager,
        cudagraph_only=use_cudagraph_only,
        disable_cutedsl_warmup=True,
        disable_v1_multiprocessing=True,
        chunk_size=args.vllm_chunk_size,
        download_dir=str(paths.hf_cache_dir),
        seed=args.seed,
    )
    print(
        f"[infer] Running resumable vLLM inference ({len(prompt_items)} drugs x {args.num_repeats} repeats, "
        f"chunk_size={args.vllm_chunk_size}, enforce_eager={use_enforce_eager}, "
        f"cudagraph_only={use_cudagraph_only}) -> {vllm_ckpt}",
        flush=True,
    )
    vllm_runner = VLLMCellGemmaRunner(vllm_cfg)
    vllm_records = vllm_runner.run(prompt_items, checkpoint_path=vllm_ckpt)
    vllm_runner.close()
    if torch.cuda.is_available():
        free_gb, total_gb = [b / (1024**3) for b in torch.cuda.mem_get_info()]
        print(f"[infer] Free VRAM after vLLM close: {free_gb:.2f} / {total_gb:.2f} GB", flush=True)

    return {
        "checkpoint_path": str(vllm_ckpt),
        "n_completed": len(vllm_records),
        "n_total": len(prompt_items),
        "enforce_eager": use_enforce_eager,
        "cudagraph_only": use_cudagraph_only,
        "probe_report": probe_report,
    }


def run_stage_eval(args: argparse.Namespace, paths: Any, hf_token: str | None) -> dict[str, Any]:
    """Evaluate Tier 1 100-drug predictions vs Mean-Shift & Zero-Delta + truncation diagnostics."""
    from cellgemma_lusc.decoder.expression_decoder import (
        count_parameters,
        load_pretrained_decoder,
        reconstruct_expression,
    )
    from cellgemma_lusc.evaluation.metrics import (
        evaluate_perturbation_predictions,
        summarize_tier1_evaluation,
    )

    bundle_path = paths.processed_dir / BUNDLE_FILENAME
    manifest_path = paths.processed_dir / MANIFEST_FILENAME
    vllm_ckpt = paths.predictions_dir / VLLM_CKPT_FILENAME

    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing Tier 1 bundle {bundle_path}.")
    if not vllm_ckpt.exists():
        raise FileNotFoundError(f"Missing Tier 1 vLLM checkpoint {vllm_ckpt}.")

    bundle = load_smoke_bundle(bundle_path)
    manifest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if manifest_path.exists():
        for row in load_tier1_manifest_csv(manifest_path):
            manifest_by_key[(row["plate"], row["drug_name"])] = row

    tahoe_decoder, mean_deltas = load_pretrained_decoder(
        "tahoe", model_id=args.model_id, cache_dir=str(paths.hf_cache_dir), hf_token=hf_token
    )
    param_stats = count_parameters(tahoe_decoder)
    if param_stats["linear"] != 2593 or param_stats["total_trainable"] != 2619:
        raise RuntimeError(f"Unexpected ExpressionDecoder parameter counts: {param_stats}")

    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in bundle.genes], dtype=np.float32)
    baselines = np.maximum(0.0, bundle.ctrl_expr + mean_vec[None, :])
    records_by_id = JsonlCheckpointStore(vllm_ckpt).load_by_prompt_id()

    pred_rows: list[np.ndarray] = []
    repeat_deltas_list: list[np.ndarray] = []
    gen_tokens_per_item: list[list[int]] = []
    trunc_per_item: list[list[bool]] = []
    latencies: list[float] = []
    total_repeats = 0

    for idx, drug in enumerate(bundle.drug_names):
        prompt_id = f"tier1_sw900_{bundle.plates[idx]}_{drug}"
        if prompt_id not in records_by_id:
            raise KeyError(
                f"Checkpoint {vllm_ckpt} is incomplete: missing prompt_id {prompt_id!r} "
                f"({len(records_by_id)}/{len(bundle.drug_names)} complete)."
            )
        rec = records_by_id[prompt_id]
        gens = rec["generations"]
        truncs = [bool(t) for t in rec["is_truncated"]]
        toks = [int(t) for t in rec.get("generated_tokens", [])]
        total_repeats += len(gens)

        rep_lfcs = []
        for raw_text, is_trunc in zip(gens, truncs):
            _, pred_lfc, _ = reconstruct_expression(
                raw_text_or_parsed=raw_text,
                genes=bundle.genes,
                ctrl_expr=bundle.ctrl_expr[idx],
                baseline_expr=baselines[idx],
                decoder=tahoe_decoder,
                prior_mode="mean_global",
                is_truncated=is_trunc,
                apply_truncation_clamp=False,
            )
            rep_lfcs.append(pred_lfc)

        rep_stack = np.stack(rep_lfcs, axis=0)
        repeat_deltas_list.append(rep_stack)
        pred_rows.append(np.mean(rep_stack, axis=0))
        gen_tokens_per_item.append(toks)
        trunc_per_item.append(truncs)
        latencies.append(float(rec["mean_latency_s"]))

    true_deltas = bundle.pert_expr - bundle.ctrl_expr
    mean_shift_deltas = baselines - bundle.ctrl_expr
    pred_deltas = np.stack(pred_rows, axis=0)

    per_drug_rows = evaluate_perturbation_predictions(
        names=bundle.drug_names,
        pred_deltas=pred_deltas,
        true_deltas=true_deltas,
        mean_shift_deltas=mean_shift_deltas,
        top_k_deg=50,
        split_half_r=bundle.split_half_r,
        repeat_pred_deltas=repeat_deltas_list,
        generated_tokens_per_item=gen_tokens_per_item,
        is_truncated_per_item=trunc_per_item,
        max_new_tokens=args.max_new_tokens,
        include_zero_delta=True,
    )
    for idx, row in enumerate(per_drug_rows):
        plate = bundle.plates[idx]
        drug = bundle.drug_names[idx]
        row["plate"] = plate
        row["concentration_um"] = float(bundle.concentrations_um[idx])
        row["n_cells"] = int(bundle.n_pert_cells[idx])
        row["n_ctrl_cells"] = int(bundle.n_ctrl_cells[idx])
        mrow = manifest_by_key.get((plate, drug))
        if mrow is not None:
            row["selection_tier"] = mrow["selection_tier"]

    summary = summarize_tier1_evaluation(
        per_drug_rows=per_drug_rows,
        latencies_s=latencies,
        total_repeats=total_repeats,
        top_k_deg=50,
    )
    summary["bundle_path"] = str(bundle_path)
    summary["checkpoint_path"] = str(vllm_ckpt)

    per_drug_csv = paths.metrics_dir / PER_DRUG_CSV_FILENAME
    summary_json = paths.metrics_dir / SUMMARY_JSON_FILENAME
    pd.DataFrame(per_drug_rows).to_csv(per_drug_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    td = summary["truncation_diagnostics"]
    print(
        f"[eval] Tier 1 SW 900 ({summary['n_drugs']} drugs) | "
        f"CellGemma={summary['cellgemma_mean_pearson_delta']:.4f} vs "
        f"Mean-Shift={summary['mean_shift_mean_pearson_delta']:.4f} vs "
        f"Zero-Delta={summary['zero_delta_mean_pearson_delta']:.4f} | "
        f"wins vs MS={summary['wins_vs_mean_shift']}/{summary['n_drugs']} "
        f"({summary['win_rate_vs_mean_shift']:.1%})",
        flush=True,
    )
    print(
        f"[eval] Truncation diagnostics: {td['total_truncated_samples']}/{td['total_repeats']} "
        f"truncated samples across {td['drugs_with_any_truncation']} drugs | "
        f"pearson_delta_no_trunc={td['mean_pearson_delta_no_trunc']}",
        flush=True,
    )
    print(f"[eval] Saved {per_drug_csv} and {summary_json}", flush=True)
    return summary


def run_tier1(args: argparse.Namespace) -> dict[str, Any]:
    """Dispatch the requested Tier 1 stage(s) (`prep`, `infer`, `eval`, or `all`)."""
    secret_sources = load_colab_secrets(("GITHUB_TOKEN", "HF_TOKEN"), env_path=args.env_file)
    print(f"[secrets] sources={secret_sources}", flush=True)

    if str(args.drive_root).startswith("/content/drive"):
        mounted = ensure_drive_mounted("/content/drive")
        print(f"[drive] mounted={mounted}", flush=True)

    paths = setup_colab_paths(
        drive_root=args.drive_root,
        hf_cache_dir=args.hf_cache_dir,
        set_env=True,
    )
    hf_token = os.environ.get("HF_TOKEN") or None

    results: dict[str, Any] = {"stage": args.stage}
    if args.stage in ("prep", "all"):
        results["prep"] = run_stage_prep(args, paths, hf_token)
    if args.stage in ("infer", "all"):
        results["infer"] = run_stage_infer(args, paths, hf_token)
    if args.stage in ("eval", "all"):
        results["eval"] = run_stage_eval(args, paths, hf_token)

    auto_unassign = bool(args.auto_unassign) or should_auto_unassign(default=False)
    if auto_unassign:
        print("[runtime] Auto-unassign enabled; releasing Colab runtime...", flush=True)
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    else:
        print(
            "[runtime] Left active (stop via `colab stop -s <session>` or pass --auto-unassign).",
            flush=True,
        )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args, _ = parser.parse_known_args(argv)
    run_tier1(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
