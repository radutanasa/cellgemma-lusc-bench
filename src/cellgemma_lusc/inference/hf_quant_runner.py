"""Resumable Hugging Face `Gemma4ForCausalLM` quantized runner (`bf16`, `int8`, `nf4`) with VRAM telemetry."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.inference.parser import detect_truncation
from cellgemma_lusc.prompts.builder import wrap_gemma4_turn

DEFAULT_MODEL_ID = "google/cellgemma-e4b"
VALID_QUANT_PRECISIONS: tuple[str, ...] = ("bf16", "int8", "nf4")
T4_VRAM_LIMIT_GB = 16.0


@dataclass(frozen=True)
class HFQuantConfig:
    """Sampling, quantization, and telemetry config for Tier 4 HF inference."""

    model_id: str = DEFAULT_MODEL_ID
    precision: str = "nf4"  # "bf16" | "int8" | "nf4"
    temperature: float = 0.7
    top_p: float = 1.0
    max_new_tokens: int = 8192
    num_repeats: int = 3
    batch_size: int = 3
    cache_dir: str | None = "/content/hf_cache"
    seed: int = 42
    bnb_4bit_compute_dtype: str = "auto"  # "auto" | "float16" | "bfloat16"

    def __post_init__(self) -> None:
        if self.precision not in VALID_QUANT_PRECISIONS:
            raise ValueError(
                f"Unsupported precision {self.precision!r}; expected one of {VALID_QUANT_PRECISIONS}."
            )
        if int(self.max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}.")
        if int(self.num_repeats) < 1:
            raise ValueError(f"num_repeats must be >= 1, got {self.num_repeats}.")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")


def resolve_nf4_compute_dtype(
    compute_dtype: str = "auto",
    *,
    cuda_capability: tuple[int, int] | None = None,
) -> Any:
    """Resolve compute/embedding dtype (`float16` on T4 / SM < 8.0, `bfloat16` on L4/A100 / SM >= 8.0)."""
    import torch

    choice = str(compute_dtype or "auto").strip().lower()
    if choice in ("float16", "fp16"):
        return torch.float16
    if choice in ("bfloat16", "bf16"):
        return torch.bfloat16
    if choice != "auto":
        raise ValueError(
            f"Unsupported bnb_4bit_compute_dtype {compute_dtype!r}; expected 'auto', 'float16', or 'bfloat16'."
        )

    cap = cuda_capability
    if cap is None and torch.cuda.is_available():
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(0))
    if cap is not None and cap[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _is_cuda_oom_error(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in msg or "cuda error: out of memory" in msg
    )


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def build_quantization_load_kwargs(
    precision: str,
    *,
    cache_dir: str | None = "/content/hf_cache",
    hf_token: str | None = None,
    bnb_4bit_compute_dtype: str = "auto",
    cuda_capability: tuple[int, int] | None = None,
    device_map: Any | None = None,
) -> dict[str, Any]:
    """Build `AutoModelForCausalLM.from_pretrained` kwargs for `bf16`, `int8`, or 4-bit `nf4`.

    Pins `device_map={"": 0}` (never `"auto"`) so `int8` / `nf4` cannot silently spill layers to
    CPU RAM and falsely report fitting inside a 16 GB T4 GPU. Also passes explicit `dtype`
    (`float16` on T4 SM < 8.0, `bfloat16` on L4+ SM >= 8.0) so Gemma 4's 7.52 GB unquantized
    `embed_tokens` + `embed_tokens_per_layer` stay in native hardware precision on T4.
    """
    import torch

    prec = str(precision).strip().lower()
    if prec not in VALID_QUANT_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {VALID_QUANT_PRECISIONS}."
        )

    pinned_map = {"": 0} if device_map is None else device_map
    kwargs: dict[str, Any] = {
        "cache_dir": cache_dir,
        "token": hf_token,
        "low_cpu_mem_usage": True,
        "device_map": pinned_map,
    }
    if prec == "bf16":
        kwargs["dtype"] = torch.bfloat16
        return kwargs

    from transformers import BitsAndBytesConfig

    compute_dt = resolve_nf4_compute_dtype(
        bnb_4bit_compute_dtype, cuda_capability=cuda_capability
    )
    kwargs["dtype"] = compute_dt

    if prec == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dt,
        )
    return kwargs


def _wrap_prompt_no_double_bos(prompt: str) -> str:
    """Wrap raw prompts while preserving already-wrapped Tier 3 prompts without double `<bos>`."""
    if prompt.startswith("<bos><|turn>user\n") and prompt.endswith("<turn|>\n<|turn>model\n"):
        if prompt.count("<bos>") != 1:
            raise ValueError(
                f"Prompt contains {prompt.count('<bos>')} '<bos>' tokens; expected exactly 1."
            )
        return prompt
    return wrap_gemma4_turn(prompt)


def build_hf_quant_generate_kwargs(
    tokenizer: Any,
    cfg: HFQuantConfig,
    *,
    num_return_sequences: int = 1,
) -> dict[str, Any]:
    """Build strict `model.generate()` kwargs overriding `generation_config.json` defaults."""
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    if eot_id is not None and int(eot_id) >= 0 and int(eot_id) not in eos_ids:
        eos_ids.append(int(eot_id))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(cfg.max_new_tokens),
        "do_sample": float(cfg.temperature) > 0.0,
        "pad_token_id": int(pad_id if pad_id is not None else 0),
        "eos_token_id": eos_ids if eos_ids else None,
    }
    if int(num_return_sequences) > 1:
        kwargs["num_return_sequences"] = int(num_return_sequences)
    if float(cfg.temperature) > 0.0:
        kwargs["temperature"] = float(cfg.temperature)
        kwargs["top_p"] = float(cfg.top_p)
        kwargs["top_k"] = 0  # Disable generation_config.json default top_k=64
    return kwargs


def default_cuda_vram_probe() -> dict[str, float]:
    """Return peak CUDA allocated/reserved memory in GB (zeros cleanly when CUDA is absent)."""
    import torch

    if not torch.cuda.is_available():
        return {"peak_vram_allocated_gb": 0.0, "peak_vram_reserved_gb": 0.0}
    gib = 1024.0**3
    return {
        "peak_vram_allocated_gb": round(float(torch.cuda.max_memory_allocated(0)) / gib, 4),
        "peak_vram_reserved_gb": round(float(torch.cuda.max_memory_reserved(0)) / gib, 4),
    }


def get_gpu_hardware_info() -> dict[str, Any]:
    """Return active CUDA GPU name, total GiB, and compute capability (or CPU fallback)."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "gpu_name": "cpu", "total_vram_gb": 0.0, "compute_capability": None}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "gpu_name": str(props.name),
        "total_vram_gb": round(float(props.total_memory) / (1024.0**3), 2),
        "compute_capability": [int(props.major), int(props.minor)],
    }


def load_hf_quant_cellgemma(
    cfg: HFQuantConfig,
    *,
    hf_token: str | None = None,
) -> tuple[Any, Any]:
    """Load `google/cellgemma-e4b` tokenizer and model pinned on GPU 0 (`device_map={'': 0}`)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id,
        cache_dir=cfg.cache_dir,
        token=hf_token,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs = build_quantization_load_kwargs(
        cfg.precision,
        cache_dir=cfg.cache_dir,
        hf_token=hf_token,
        bnb_4bit_compute_dtype=cfg.bnb_4bit_compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **load_kwargs).eval()
    return model, tokenizer


class HFQuantCellGemmaRunner:
    """Resumable HF runner for `bf16`/`int8`/`nf4` with batched repeats, OOM fallback & VRAM telemetry."""

    def __init__(
        self,
        cfg: HFQuantConfig,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        hf_token: str | None = None,
        vram_probe: Callable[[], dict[str, float]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.hf_token = hf_token
        self._vram_probe = vram_probe or default_cuda_vram_probe
        self._owns_model = model is None or tokenizer is None
        self.oom_report: dict[str, Any] | None = None
        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            self.model, self.tokenizer = load_hf_quant_cellgemma(cfg, hf_token=hf_token)

    def _infer_device(self) -> Any:
        try:
            return next(self.model.parameters()).device
        except Exception:
            return getattr(self.model, "device", "cpu")

    def run(
        self,
        items: Sequence[dict[str, Any]],
        checkpoint_path: str | Path,
    ) -> dict[str, dict[str, Any]]:
        """Run resumable generation across `items`, persisting per-prompt JSONL telemetry.

        Uses `num_return_sequences=cur_bs` on a single prompt prefill for batched multi-repeat speed;
        if batched generation hits CUDA OOM, automatically clears cache and retries sequentially at
        `cur_bs=1`. If even `cur_bs=1` hits CUDA OOM, records `self.oom_report` cleanly without crashing.
        """
        import torch

        store = JsonlCheckpointStore(checkpoint_path)
        completed = store.completed_ids()
        pending = [item for item in items if str(item["prompt_id"]) not in completed]
        if not pending:
            return store.load_by_prompt_id()

        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        pad_id = int(
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else (self.tokenizer.eos_token_id or 0)
        )
        device = self._infer_device()
        active_bs = max(1, int(self.cfg.batch_size))

        if torch.cuda.is_available() and self._vram_probe is default_cuda_vram_probe:
            torch.cuda.reset_peak_memory_stats(0)

        for item in pending:
            prompt_id = str(item["prompt_id"])
            wrapped = _wrap_prompt_no_double_bos(str(item["prompt"]))
            metadata = {k: v for k, v in item.items() if k not in ("prompt_id", "prompt")}

            encoded_single = self.tokenizer(
                [wrapped],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = encoded_single["input_ids"]
            if bos_id is not None and input_ids.shape[1] >= 2:
                row0 = input_ids[0]
                if int(row0[0]) == int(bos_id) and int(row0[1]) == int(bos_id):
                    raise AssertionError(
                        "Detected double <bos> token in HF quantized CellGemma batch."
                    )
            encoded_dev = {
                k: (v.to(device) if hasattr(v, "to") else v) for k, v in encoded_single.items()
            }
            prompt_len = int(encoded_dev["input_ids"].shape[1])

            generations: list[str] = []
            gen_token_counts: list[int] = []
            truncated_flags: list[bool] = []
            latencies_s: list[float] = []

            prompt_t0 = time.perf_counter()
            remaining = int(self.cfg.num_repeats)
            rep_offset = 0
            hit_fatal_oom = False

            while remaining > 0:
                cur_bs = min(remaining, active_bs)
                gen_kwargs = build_hf_quant_generate_kwargs(
                    self.tokenizer, self.cfg, num_return_sequences=cur_bs
                )
                torch.manual_seed(int(self.cfg.seed) + rep_offset)
                t0 = time.perf_counter()
                try:
                    with torch.no_grad():
                        outputs = self.model.generate(**encoded_dev, **gen_kwargs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                except Exception as exc:
                    if not _is_cuda_oom_error(exc):
                        raise
                    _clear_cuda_cache()
                    if cur_bs > 1:
                        print(
                            f"[hf-quant] CUDA OOM at num_return_sequences={cur_bs} for {prompt_id}; "
                            "falling back to sequential batch_size=1.",
                            flush=True,
                        )
                        active_bs = 1
                        continue
                    vram_oom = dict(self._vram_probe())
                    self.oom_report = {
                        "precision": self.cfg.precision,
                        "stage": "generate",
                        "prompt_id": prompt_id,
                        "oom_on_gpu": True,
                        "fits_in_16gb_t4": False,
                        "peak_vram_allocated_gb": float(vram_oom.get("peak_vram_allocated_gb", 0.0)),
                        "peak_vram_reserved_gb": float(vram_oom.get("peak_vram_reserved_gb", 0.0)),
                        "gpu_info": get_gpu_hardware_info(),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    hit_fatal_oom = True
                    break

                elapsed = time.perf_counter() - t0
                n_returned = int(outputs.shape[0])
                per_gen_elapsed = elapsed / max(1, n_returned)
                for row_idx in range(n_returned):
                    gen_ids = outputs[row_idx, prompt_len:]
                    non_pad = gen_ids[gen_ids != pad_id]
                    n_toks = int(non_pad.numel())
                    text = self.tokenizer.decode(non_pad, skip_special_tokens=True).strip()
                    generations.append(text)
                    gen_token_counts.append(n_toks)
                    truncated_flags.append(detect_truncation(n_toks, self.cfg.max_new_tokens))
                    latencies_s.append(round(per_gen_elapsed, 4))

                remaining -= n_returned
                rep_offset += n_returned

            if hit_fatal_oom:
                break

            wall_s = max(time.perf_counter() - prompt_t0, 1e-6)
            total_toks = int(sum(gen_token_counts))
            vram = dict(self._vram_probe())
            peak_alloc = float(vram.get("peak_vram_allocated_gb", 0.0))
            peak_res = float(vram.get("peak_vram_reserved_gb", peak_alloc))

            store.append(
                {
                    "prompt_id": prompt_id,
                    "engine": "hf_quant",
                    "precision": self.cfg.precision,
                    "model_id": self.cfg.model_id,
                    "temperature": self.cfg.temperature,
                    "top_p": self.cfg.top_p,
                    "max_new_tokens": self.cfg.max_new_tokens,
                    "num_repeats": self.cfg.num_repeats,
                    "batch_size_used": active_bs,
                    "generations": generations,
                    "generated_tokens": gen_token_counts,
                    "total_generated_tokens": total_toks,
                    "is_truncated": truncated_flags,
                    "latencies_s": latencies_s,
                    "mean_latency_s": round(sum(latencies_s) / max(1, len(latencies_s)), 4),
                    "wall_time_s": round(wall_s, 4),
                    "tokens_per_second": round(total_toks / wall_s, 2),
                    "peak_vram_allocated_gb": round(peak_alloc, 4),
                    "peak_vram_reserved_gb": round(peak_res, 4),
                    "fits_in_16gb_t4": bool(max(peak_alloc, peak_res) <= T4_VRAM_LIMIT_GB),
                    "oom_on_gpu": False,
                    "metadata": metadata,
                }
            )

        return store.load_by_prompt_id()

    def close(self) -> None:
        """Release GPU weights and clear CUDA cache safely."""
        if self._owns_model and hasattr(self, "model"):
            del self.model
        _clear_cuda_cache()


def run_hf_quant_inference(
    items: Sequence[dict[str, Any]],
    checkpoint_path: str | Path,
    cfg: HFQuantConfig,
    *,
    model: Any | None = None,
    tokenizer: Any | None = None,
    hf_token: str | None = None,
    vram_probe: Callable[[], dict[str, float]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Run quantized HF inference with clean OOM catching on BOTH model load and generation.

    Returns `(completed_records_by_prompt_id, oom_report_or_none)`.
    """
    try:
        runner = HFQuantCellGemmaRunner(
            cfg,
            model=model,
            tokenizer=tokenizer,
            hf_token=hf_token,
            vram_probe=vram_probe,
        )
    except Exception as exc:
        if not _is_cuda_oom_error(exc):
            raise
        _clear_cuda_cache()
        vram_oom = dict((vram_probe or default_cuda_vram_probe)())
        oom_report = {
            "precision": cfg.precision,
            "stage": "load",
            "prompt_id": None,
            "oom_on_gpu": True,
            "fits_in_16gb_t4": False,
            "peak_vram_allocated_gb": float(vram_oom.get("peak_vram_allocated_gb", 0.0)),
            "peak_vram_reserved_gb": float(vram_oom.get("peak_vram_reserved_gb", 0.0)),
            "gpu_info": get_gpu_hardware_info(),
            "error": f"{type(exc).__name__}: {exc}",
        }
        return JsonlCheckpointStore(checkpoint_path).load_by_prompt_id(), oom_report

    try:
        completed = runner.run(items, checkpoint_path)
        return completed, runner.oom_report
    finally:
        runner.close()
