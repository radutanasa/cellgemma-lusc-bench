#!/usr/bin/env python3
"""Week 3 Phase A (Colab L4 GPU): Resumable Stage 1 vLLM inference for Tier 2 unseen LUSC contrasts.

Loads `tier2_lusc_contrasts.npz` (and optional quarantined `tier2_l1000_hcc15_audit.npz`),
constructs exact Table M.2 prompts across every Tier 2 modality (single drugs, drug combos,
genetic KD/KO, genetic OE/activation, epithelial `IFNG`), and runs prefix-cached `vLLM`
(`bf16`, `M=10`, `temperature=0.7`, `top_p=1.0`, `max_new_tokens=8192`, `enforce_eager=True`,
with existing `cutlass` warmup guard) checkpointing atomically to Google Drive JSONL.

Optionally extracts ESM-2 3B protein embeddings for the 7 Tier 2 genetic targets when
`tier2/features/tier2_genetic_esm2_embeddings.npz` is not yet cached on Drive.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure local/Colab repo src/ is importable even before PEP 660 .pth reload
for _candidate in (
    Path(__file__).resolve().parents[1] / "src" if "__file__" in globals() else None,
    Path("/content/cellgemma-lusc-bench/src"),
):
    if _candidate is not None and _candidate.is_dir():
        _src_str = str(_candidate)
        if _src_str not in sys.path:
            sys.path.insert(0, _src_str)
            importlib.invalidate_caches()

from cellgemma_lusc.baselines.lincs_cmap import load_l1000_pert_smiles  # noqa: E402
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
from cellgemma_lusc.data.geo_lusc import load_tier2_bundle  # noqa: E402
from cellgemma_lusc.data.l1000_hcc15 import load_l1000_hcc15_audit_bundle  # noqa: E402
from cellgemma_lusc.features.perturbations import (  # noqa: E402
    DEFAULT_ESM2_MODEL,
    TIER2_DRUG_SMILES,
    TIER2_GENETIC_TARGETS,
    extract_esm2_embeddings,
    fetch_uniprot_canonical_sequence,
)
from cellgemma_lusc.inference.vllm_runner import resolve_vllm_cudagraph_only  # noqa: E402
from cellgemma_lusc.prompts.tier2_prompts import (  # noqa: E402
    build_hcc15_l1000_audit_prompt_items,
    build_tier2_prompt_items,
    load_kg_sentences,
)

DEFAULT_TIER2_SUBDIR = "tier2"
DEFAULT_MODEL_ID = "google/cellgemma-e4b"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None or not raw.strip() else int(raw)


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


def _parse_csv_list(raw: str) -> list[str]:
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    """Create Week 3 Phase A Tier 2 Stage 1 inference CLI parser."""
    parser = argparse.ArgumentParser(
        description="Run Week 3 Phase A Stage 1 vLLM inference on Tier 2 unseen LUSC contrasts."
    )
    parser.add_argument(
        "--drive-root",
        default=os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT),
        help="Persistent Drive root directory.",
    )
    parser.add_argument(
        "--tier2-dir",
        default=os.environ.get("TIER2_OUT_DIR", ""),
        help="Directory holding tier2_lusc_contrasts.npz (default: <drive-root>/tier2).",
    )
    parser.add_argument(
        "--hf-cache-dir",
        default=os.environ.get("HF_CACHE_DIR", DEFAULT_EPHEMERAL_HF_CACHE),
        help="Ephemeral local SSD cache directory for 15.6 GB CellGemma weights.",
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("CELLGEMMA_MODEL_ID", DEFAULT_MODEL_ID),
        help="Hugging Face model repository ID (default: google/cellgemma-e4b).",
    )
    parser.add_argument(
        "--env-file",
        default=os.environ.get("CELLGEMMA_ENV_FILE", str(DEFAULT_ENV_PATH)),
        help="Optional ephemeral .env file path.",
    )
    parser.add_argument(
        "--prior-modes",
        default=os.environ.get("TIER2_PRIOR_MODES", "mean_global"),
        help="Comma-separated prior modes to run: mean_global, no_prior, mean_pert.",
    )
    parser.add_argument(
        "--scaling-view",
        default=os.environ.get("TIER2_SCALING_VIEW", "raw_log2cpm"),
        choices=("raw_log2cpm", "log1p_cp10k", "tahoe_depth_S1543", "replogle_depth_S12142"),
        help="Input scaling view for Stage 1 prompts (default: raw_log2cpm).",
    )
    parser.add_argument(
        "--pert-priors-json",
        default=os.environ.get("TIER2_PERT_PRIORS_JSON", ""),
        help="Optional JSON mapping seen drug names (Palbociclib/Trametinib/Sapanisertib) to gene->delta dicts.",
    )
    parser.add_argument(
        "--include-bonus",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("TIER2_INCLUDE_BONUS", True),
        help="Include bonus unseen LUSC contrasts (HCC-95, RERF-LC-AI).",
    )
    parser.add_argument(
        "--include-hcc15-audit",
        action="store_true",
        default=_env_bool("TIER2_INCLUDE_HCC15_AUDIT", False),
        help="Also run strictly quarantined HCC15 L1000 audit slice into its own isolated JSONL.",
    )
    parser.add_argument(
        "--max-hcc15-sigs",
        type=int,
        default=_env_int("TIER2_MAX_HCC15_SIGS", 50),
        help="Maximum quarantined HCC15 L1000 audit signatures to run (default: 50).",
    )
    parser.add_argument(
        "--hcc15-pert-info",
        default=os.environ.get("TIER2_HCC15_PERT_INFO", ""),
        help="Optional path to GSE92742_Broad_LINCS_pert_info.txt.gz for L1000 canonical SMILES.",
    )
    parser.add_argument(
        "--extract-esm2-if-missing",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("TIER2_EXTRACT_ESM2_IF_MISSING", False),
        help="Extract ESM-2 3B genetic embeddings before vLLM if cache is absent on Drive.",
    )
    parser.add_argument(
        "--esm2-model",
        default=os.environ.get("TIER2_ESM2_MODEL", DEFAULT_ESM2_MODEL),
        help=f"ESM-2 Hugging Face model ID (default: {DEFAULT_ESM2_MODEL}).",
    )
    parser.add_argument(
        "--num-repeats",
        type=int,
        default=_env_int("TIER2_NUM_REPEATS", 10),
        help="Stochastic repeats M per Tier 2 contrast (default: 10).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=_env_int("MAX_NEW_TOKENS", 8192),
        help="Maximum generated tokens per repeat (default: 8192, untruncated).",
    )
    parser.add_argument(
        "--vllm-chunk-size",
        type=int,
        default=_env_int("VLLM_CHUNK_SIZE", 4),
        help="Prompts flushed per atomic Drive JSONL checkpoint chunk (default: 4).",
    )
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("VLLM_ENFORCE_EAGER", True),
        help="Keep vLLM in eager mode (default True on 22 GiB L4).",
    )
    parser.add_argument(
        "--cudagraph-only",
        action=argparse.BooleanOptionalAction,
        default=resolve_vllm_cudagraph_only(default=False),
        help="Opt-in CUDA graphs without torch.compile (VLLM_CUDAGRAPH_ONLY=1).",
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
        help="Skip >= 22 GB VRAM + bfloat16 GPU guard (debugging/tests only).",
    )
    parser.add_argument(
        "--auto-unassign",
        action="store_true",
        help="Call google.colab.runtime.unassign() after completion (or AUTO_UNASSIGN_RUNTIME=1).",
    )
    return parser


def _verify_gpu_ready() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Provision a Colab L4 runtime (`colab new -s t2-l4 --gpu L4`)."
        )
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"[gpu] {gpu_name} | VRAM={vram_gb:.1f} GB | bfloat16={bf16_ok}", flush=True)
    if not bf16_ok:
        raise RuntimeError(f"GPU {gpu_name} lacks native bfloat16 support.")
    if vram_gb < 22.0:
        raise RuntimeError(
            f"Detected {vram_gb:.1f} GB VRAM ({gpu_name}); full bf16 CellGemma requires >= 22 GB."
        )


def _load_mean_delta_global(
    model_id: str,
    cache_dir: str | Path,
    decoder_name: str = "tahoe",
    hf_token: str | None = None,
) -> dict[str, float]:
    from huggingface_hub import hf_hub_download

    mean_path = Path(
        hf_hub_download(
            model_id,
            f"decoders/{decoder_name}/mean_delta_global.json",
            cache_dir=str(cache_dir),
            token=hf_token,
        )
    )
    raw = json.loads(mean_path.read_text(encoding="utf-8"))
    return {str(k).upper(): float(v) for k, v in raw.items()}


def _maybe_extract_esm2(tier2_dir: Path, esm2_model: str) -> dict[str, Any] | None:
    import torch

    feat_dir = tier2_dir / "features"
    esm_path = feat_dir / "tier2_genetic_esm2_embeddings.npz"
    if esm_path.is_file():
        print(f"[esm2] Using cached ESM-2 embeddings at {esm_path}", flush=True)
        return {"path": str(esm_path), "cached": True}

    seq_dir = feat_dir / "uniprot_fasta"
    sequences: dict[str, str] = {}
    for sym, acc in TIER2_GENETIC_TARGETS.items():
        _, seq = fetch_uniprot_canonical_sequence(sym, accession=acc, cache_dir=seq_dir)
        sequences[sym] = seq

    print(f"[esm2] Extracting {esm2_model} embeddings for {len(sequences)} genetic targets...", flush=True)
    try:
        emb = extract_esm2_embeddings(sequences, model_name=esm2_model, cache_path=esm_path)
        return {
            "path": str(esm_path),
            "cached": False,
            "n_genes": len(emb["gene_symbols"]),
            "embedding_dim": emb["embedding_dim"],
        }
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_tier2_inference(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Phase A resumable Tier 2 Stage 1 vLLM inference and checkpoint to Drive JSONL."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from cellgemma_lusc.inference.vllm_runner import VLLMCellGemmaRunner, VLLMGenerationConfig
    from cellgemma_lusc.prompts.builder import tokenize_for_cellgemma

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
    tier2_dir = (
        Path(args.tier2_dir)
        if str(args.tier2_dir).strip()
        else paths.drive_root / DEFAULT_TIER2_SUBDIR
    )

    if not args.skip_gpu_check:
        _verify_gpu_ready()

    esm2_status = None
    if args.extract_esm2_if_missing:
        esm2_status = _maybe_extract_esm2(tier2_dir, args.esm2_model)

    bundle = load_tier2_bundle(tier2_dir)
    print(
        f"[tier2] Loaded {len(bundle.contrasts)} contrasts x {len(bundle.genes):,} genes from {tier2_dir}",
        flush=True,
    )

    print(f"[model] Pulling {args.model_id} to ephemeral {paths.hf_cache_dir}...", flush=True)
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

    kg_local = Path(local_model_dir) / "kg_sentences.json"
    kg_sentences = load_kg_sentences(
        local_path=kg_local if kg_local.is_file() else None,
        model_id=args.model_id,
        cache_dir=paths.hf_cache_dir,
        hf_token=hf_token,
    )
    mean_deltas = _load_mean_delta_global(
        args.model_id, paths.hf_cache_dir, decoder_name="tahoe", hf_token=hf_token
    )

    pert_priors: dict[str, dict[str, float]] | None = None
    if str(args.pert_priors_json).strip() and Path(args.pert_priors_json).is_file():
        pert_priors = json.loads(Path(args.pert_priors_json).read_text(encoding="utf-8"))

    prior_modes = _parse_csv_list(args.prior_modes)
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
        cudagraph_only=bool(args.cudagraph_only),
        disable_cutedsl_warmup=True,
        disable_v1_multiprocessing=True,
        chunk_size=args.vllm_chunk_size,
        download_dir=str(paths.hf_cache_dir),
        seed=args.seed,
    )

    run_summary: dict[str, Any] = {
        "tier2_dir": str(tier2_dir),
        "scaling_view": args.scaling_view,
        "num_repeats": args.num_repeats,
        "max_new_tokens": args.max_new_tokens,
        "esm2": esm2_status,
        "checkpoints": {},
    }

    runner = VLLMCellGemmaRunner(vllm_cfg)
    try:
        for pm in prior_modes:
            prompt_items, _ = build_tier2_prompt_items(
                bundle=bundle,
                kg_sentences=kg_sentences,
                mean_delta_global=mean_deltas,
                pert_mean_deltas=pert_priors,
                prior_mode=pm,
                scaling_view=args.scaling_view,
                include_bonus=bool(args.include_bonus),
                require_pert_prior=(pm in ("mean_pert", "mean_perturbation")),
            )
            ckpt_path = paths.predictions_dir / f"tier2_lusc_{pm}_vllm_bf16.jsonl"
            print(
                f"[infer] Running Tier 2 ({pm}, {args.scaling_view}): "
                f"{len(prompt_items)} prompts x {args.num_repeats} repeats -> {ckpt_path}",
                flush=True,
            )
            records = runner.run(prompt_items, checkpoint_path=ckpt_path)
            run_summary["checkpoints"][pm] = {
                "path": str(ckpt_path),
                "n_prompts": len(prompt_items),
                "n_completed": len(records),
            }

        if args.include_hcc15_audit:
            l1000_path = tier2_dir / "tier2_l1000_hcc15_audit.npz"
            if l1000_path.is_file():
                l1000_bundle = load_l1000_hcc15_audit_bundle(l1000_path)
                hcc15_ctrl = next(
                    (
                        c.ctrl_log2_cpm
                        for c in bundle.contrasts
                        if c.cell_line.strip().upper() in ("HCC-15", "HCC15")
                    ),
                    np.mean(bundle.ctrl_log2_cpm_matrix(), axis=0),
                )
                smiles_lookup = {k.lower(): v for k, v in TIER2_DRUG_SMILES.items()}
                pert_info_candidate = (
                    Path(args.hcc15_pert_info)
                    if str(args.hcc15_pert_info).strip()
                    else tier2_dir / "raw" / "GSE92742" / "GSE92742_Broad_LINCS_pert_info.txt.gz"
                )
                if pert_info_candidate.is_file():
                    smiles_lookup.update(load_l1000_pert_smiles(pert_info_candidate))

                l1000_mean_deltas = _load_mean_delta_global(
                    args.model_id, paths.hf_cache_dir, decoder_name="l1000", hf_token=hf_token
                )
                audit_items, _ = build_hcc15_l1000_audit_prompt_items(
                    l1000_bundle=l1000_bundle,
                    ctrl_expr=hcc15_ctrl,
                    smiles_lookup=smiles_lookup,
                    mean_delta_global=l1000_mean_deltas,
                    prior_mode="mean_global",
                    max_signatures=args.max_hcc15_sigs,
                )
                audit_ckpt = paths.predictions_dir / "tier2_hcc15_l1000_audit_vllm_bf16.jsonl"
                print(
                    f"[infer] Running QUARANTINED HCC15 L1000 audit: "
                    f"{len(audit_items)} prompts -> {audit_ckpt}",
                    flush=True,
                )
                audit_records = runner.run(audit_items, checkpoint_path=audit_ckpt)
                run_summary["quarantined_hcc15_audit"] = {
                    "quarantined_audit_arm": True,
                    "path": str(audit_ckpt),
                    "n_prompts": len(audit_items),
                    "n_completed": len(audit_records),
                }
            else:
                print(
                    f"[infer] Skipping quarantined HCC15 audit: {l1000_path} not found.",
                    flush=True,
                )
    finally:
        runner.close()
        if torch.cuda.is_available():
            free_gb, total_gb = [b / (1024**3) for b in torch.cuda.mem_get_info()]
            print(f"[infer] Free VRAM after vLLM close: {free_gb:.2f} / {total_gb:.2f} GB", flush=True)

    summary_path = paths.predictions_dir / "tier2_stage1_inference_summary.json"
    summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"[infer] Saved Stage 1 summary -> {summary_path}", flush=True)

    auto_unassign = bool(args.auto_unassign) or should_auto_unassign(default=False)
    if auto_unassign:
        print("[runtime] Auto-unassign enabled; releasing Colab L4 runtime...", flush=True)
        unassign_colab_runtime(enabled=True, delay_seconds=5.0)
    return run_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args, _ = parser.parse_known_args(argv)
    run_tier2_inference(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
