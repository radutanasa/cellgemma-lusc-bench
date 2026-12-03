"""Batched Hugging Face `Gemma4ForCausalLM` runner (`bf16`, `int8`, `nf4`) with JSONL checkpoints."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.inference.parser import detect_truncation
from cellgemma_lusc.prompts.builder import wrap_gemma4_turn

DEFAULT_MODEL_ID = "google/cellgemma-e4b"


@dataclass(frozen=True)
class HFGenerationConfig:
    """Explicit CellGemma Stage 1 sampling overrides (overrides `generation_config.json`)."""

    model_id: str = DEFAULT_MODEL_ID
    precision: str = "bf16"  # "bf16" | "int8" | "nf4"
    temperature: float = 0.7
    top_p: float = 1.0
    max_new_tokens: int = 8192
    num_repeats: int = 5
    batch_size: int = 4
    cache_dir: str | None = "/content/hf_cache"
    seed: int = 42


def load_hf_cellgemma(
    model_id: str = DEFAULT_MODEL_ID,
    precision: str = "bf16",
    cache_dir: str | None = "/content/hf_cache",
    hf_token: str | None = None,
) -> tuple[Any, Any]:
    """Load `google/cellgemma-e4b` tokenizer and model in `bf16`, `int8`, or 4-bit `nf4`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        cache_dir=cache_dir,
        token=hf_token,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs: dict[str, Any] = {
        "cache_dir": cache_dir,
        "token": hf_token,
        "low_cpu_mem_usage": True,
        "device_map": "auto",
    }

    if precision == "bf16":
        load_kwargs["dtype"] = torch.bfloat16
    elif precision == "int8":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        raise ValueError(f"Unsupported precision {precision!r}. Expected 'bf16', 'int8', or 'nf4'.")

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).eval()
    return model, tokenizer


def build_hf_generate_kwargs(
    tokenizer: Any,
    cfg: HFGenerationConfig,
) -> dict[str, Any]:
    """Build strict `model.generate()` kwargs overriding `generation_config.json` defaults."""
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [int(tokenizer.eos_token_id)]
    if eot_id is not None and int(eot_id) >= 0 and int(eot_id) not in eos_ids:
        eos_ids.append(int(eot_id))

    kwargs: dict[str, Any] = {
        "max_new_tokens": int(cfg.max_new_tokens),
        "do_sample": cfg.temperature > 0.0,
        "pad_token_id": int(tokenizer.pad_token_id),
        "eos_token_id": eos_ids,
    }
    if cfg.temperature > 0.0:
        kwargs["temperature"] = float(cfg.temperature)
        kwargs["top_p"] = float(cfg.top_p)
        kwargs["top_k"] = 0  # Explicitly disable generation_config.json default top_k=64
    return kwargs


def run_hf_inference(
    items: Sequence[dict[str, Any]],
    checkpoint_path: str | Path,
    cfg: HFGenerationConfig,
    model: Any | None = None,
    tokenizer: Any | None = None,
    hf_token: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run resumable batched HF `generate()` inference over `(prompt_id, prompt, ...)` items.

    Each item must include `"prompt_id"` and `"prompt"`. Additional keys are preserved
    under `"metadata"` in the JSONL checkpoint. Already-completed `prompt_id` rows are
    skipped automatically on resume.
    """
    import torch

    store = JsonlCheckpointStore(checkpoint_path)
    completed = store.completed_ids()
    pending = [item for item in items if str(item["prompt_id"]) not in completed]
    if not pending:
        return store.load_by_prompt_id()

    if model is None or tokenizer is None:
        model, tokenizer = load_hf_cellgemma(
            model_id=cfg.model_id,
            precision=cfg.precision,
            cache_dir=cfg.cache_dir,
            hf_token=hf_token,
        )

    gen_kwargs = build_hf_generate_kwargs(tokenizer, cfg)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    device = next(model.parameters()).device

    # Expand each pending prompt across M stochastic repeats, batching for throughput
    for item in pending:
        prompt_id = str(item["prompt_id"])
        raw_prompt = str(item["prompt"])
        wrapped = wrap_gemma4_turn(raw_prompt)
        metadata = {k: v for k, v in item.items() if k not in ("prompt_id", "prompt")}

        generations: list[str] = []
        gen_token_counts: list[int] = []
        truncated_flags: list[bool] = []
        latencies_s: list[float] = []

        remaining = int(cfg.num_repeats)
        rep_offset = 0
        while remaining > 0:
            cur_bs = min(remaining, max(1, int(cfg.batch_size)))
            encoded = tokenizer(
                [wrapped] * cur_bs,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"]
            if bos_id is not None and input_ids.shape[1] >= 2:
                first_row = input_ids[0]
                if int(first_row[0]) == int(bos_id) and int(first_row[1]) == int(bos_id):
                    raise AssertionError("Detected double <bos> token in HF CellGemma batch.")

            encoded = {k: v.to(device) for k, v in encoded.items()}
            prompt_len = int(encoded["input_ids"].shape[1])

            torch.manual_seed(int(cfg.seed) + rep_offset)
            t0 = time.perf_counter()
            with torch.no_grad():
                outputs = model.generate(**encoded, **gen_kwargs)
            elapsed = time.perf_counter() - t0
            per_gen_elapsed = elapsed / cur_bs

            for row_idx in range(cur_bs):
                gen_ids = outputs[row_idx, prompt_len:]
                # Strip trailing pad tokens for accurate generated length measurement
                non_pad = gen_ids[gen_ids != int(tokenizer.pad_token_id)]
                n_toks = int(non_pad.numel())
                text = tokenizer.decode(non_pad, skip_special_tokens=True).strip()
                generations.append(text)
                gen_token_counts.append(n_toks)
                truncated_flags.append(detect_truncation(n_toks, cfg.max_new_tokens))
                latencies_s.append(round(per_gen_elapsed, 4))

            remaining -= cur_bs
            rep_offset += cur_bs

        store.append(
            {
                "prompt_id": prompt_id,
                "engine": "hf",
                "precision": cfg.precision,
                "model_id": cfg.model_id,
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "max_new_tokens": cfg.max_new_tokens,
                "num_repeats": cfg.num_repeats,
                "generations": generations,
                "generated_tokens": gen_token_counts,
                "is_truncated": truncated_flags,
                "latencies_s": latencies_s,
                "mean_latency_s": round(sum(latencies_s) / max(1, len(latencies_s)), 4),
                "metadata": metadata,
            }
        )

    return store.load_by_prompt_id()
