"""Resumable Hugging Face `Gemma4ForCausalLM` quantized runner (`bf16`, `int8`, `nf4`) with VRAM telemetry."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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
    prompt_batch_size: int = 0  # 0 = auto (4 on >=20 GiB SM>=8.0 GPU like L4, 1 on T4/CPU)
    cache_dir: str | None = "/content/hf_cache"
    seed: int = 42
    bnb_4bit_compute_dtype: str = "auto"  # "auto" | "float32" | "bfloat16" | "float16"
    int8_backend: str = "auto"  # "auto" (prefers torchao bf16) | "torchao" | "bnb"
    attn_implementation: str = "sdpa"  # "sdpa" | "eager"

    def __post_init__(self) -> None:
        if self.precision not in VALID_QUANT_PRECISIONS:
            raise ValueError(
                f"Unsupported precision {self.precision!r}; expected one of {VALID_QUANT_PRECISIONS}."
            )
        if self.int8_backend not in ("auto", "torchao", "bnb"):
            raise ValueError(
                f"Unsupported int8_backend {self.int8_backend!r}; expected 'auto', 'torchao', or 'bnb'."
            )
        if int(self.max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}.")
        if int(self.num_repeats) < 1:
            raise ValueError(f"num_repeats must be >= 1, got {self.num_repeats}.")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if int(self.prompt_batch_size) < 0:
            raise ValueError(f"prompt_batch_size must be >= 0, got {self.prompt_batch_size}.")


def resolve_prompt_batch_size(
    requested: int = 0,
    *,
    hw_info: Mapping[str, Any] | None = None,
) -> int:
    """Resolve cross-prompt batch size (`4` on >= 20 GiB SM >= 8.0 GPUs like L4, `1` on T4/CPU)."""
    req = int(requested)
    if req >= 1:
        return req
    info = dict(hw_info) if hw_info is not None else get_gpu_hardware_info()
    cap = info.get("compute_capability")
    total_gb = float(info.get("total_vram_gb") or 0.0)
    if bool(info.get("cuda_available")) and total_gb >= 20.0 and cap and int(cap[0]) >= 8:
        return 4
    return 1


def resolve_nf4_compute_dtype(
    compute_dtype: str = "auto",
    *,
    cuda_capability: tuple[int, int] | None = None,
) -> Any:
    """Resolve 4-bit NF4 compute dtype (`float32` on T4 / SM < 8.0, `bfloat16` on L4/A100 / SM >= 8.0).

    Gemma 4 (`google/cellgemma-e4b`) overflows `float16` (max 65,504 -> inf -> NaN logits in
    `torch.multinomial`). On Turing T4 (SM 7.5, no native BF16 Tensor Cores), `float32` compute
    paired with `bfloat16` model storage eliminates both FP16 overflow and Turing BF16 GEMM quirks
    with negligible extra VRAM (layer-by-layer dequantization). On SM >= 8.0 (L4/A100), native
    `bfloat16` Tensor Cores are used.
    """
    import torch

    choice = str(compute_dtype or "auto").strip().lower()
    if choice in ("float32", "fp32"):
        return torch.float32
    if choice in ("bfloat16", "bf16"):
        return torch.bfloat16
    if choice in ("float16", "fp16"):
        return torch.float16
    if choice != "auto":
        raise ValueError(
            f"Unsupported bnb_4bit_compute_dtype {compute_dtype!r}; "
            "expected 'auto', 'float32', 'bfloat16', or 'float16'."
        )

    cap = cuda_capability
    if cap is None and torch.cuda.is_available():
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(0))
    if cap is not None and cap[0] >= 8:
        return torch.bfloat16
    return torch.float32


def _is_cuda_oom_error(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in msg or "cuda error: out of memory" in msg
    )


def _is_recoverable_t4_hardware_error(exc: BaseException) -> bool:
    """Return True for GPU OOM or SM < 8.0 kernel/Triton/numerical incompatibility errors."""
    if _is_cuda_oom_error(exc):
        return True
    msg = str(exc).lower()
    if isinstance(exc, (RuntimeError, NotImplementedError, ValueError)):
        return any(
            tok in msg
            for tok in (
                "not supported",
                "out of resource",
                "shared memory",
                "triton",
                "cublas",
                "cutlass",
                "compute capability",
                "non-finite logits",
                "device-side assert",
                "bfloat16",
            )
        )
    return False


def _record_prompt_sha256(rec: Mapping[str, Any]) -> str:
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
    return str(rec.get("prompt_sha256") or meta.get("prompt_sha256") or "").strip()


def _item_is_completed(
    item: Mapping[str, Any],
    existing_by_id: Mapping[str, Mapping[str, Any]],
    existing_hashes: set[str],
) -> bool:
    """Strict content-hash resume when `prompt_sha256` is present, else legacy `prompt_id` match."""
    item_hash = str(item.get("prompt_sha256") or "").strip()
    if item_hash:
        return item_hash in existing_hashes
    return str(item["prompt_id"]) in existing_by_id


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
    int8_backend: str = "auto",
    attn_implementation: str = "sdpa",
    cuda_capability: tuple[int, int] | None = None,
    device_map: Any | None = None,
) -> dict[str, Any]:
    """Build `AutoModelForCausalLM.from_pretrained` kwargs for `bf16`, `int8`, or 4-bit `nf4`.

    - Always pins `device_map={"": 0}` (never `"auto"`) so `int8` / `nf4` cannot silently spill to
      CPU RAM and falsely report fitting inside a 16 GB T4 GPU.
    - Always keeps unquantized model weights & activations in `torch.bfloat16` (2 bytes/param for
      Gemma 4's 7.52 GB embeddings, full `3.39e38` exponent range to prevent `float16` NaN overflow).
    - For `nf4`: sets `bnb_4bit_compute_dtype=torch.float32` on T4 (SM < 8.0) and `torch.bfloat16`
      on L4/A100 (SM >= 8.0).
    - For `int8`: prefers `TorchAoConfig(quant_type=Int8WeightOnlyConfig())` (A16W8, 100% bfloat16
      activations, zero `LLM.int8()` fp16 outlier overflow) when `torchao` is installed; falls back
      to `BitsAndBytesConfig(load_in_8bit=True)` only if `torchao` is absent or `int8_backend="bnb"`.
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
        "dtype": torch.bfloat16,
        "attn_implementation": str(attn_implementation or "sdpa"),
    }
    if prec == "bf16":
        return kwargs

    if prec == "int8":
        backend = str(int8_backend or "auto").strip().lower()
        if backend in ("auto", "torchao"):
            try:
                from torchao.quantization import Int8WeightOnlyConfig  # type: ignore[import-not-found]
                from transformers import TorchAoConfig

                kwargs["quantization_config"] = TorchAoConfig(quant_type=Int8WeightOnlyConfig())
                return kwargs
            except ImportError:
                if backend == "torchao":
                    raise ImportError(
                        "int8_backend='torchao' requested, but torchao>=0.15.0 is not installed."
                    )
                print(
                    "[hf-quant] Warning: torchao not installed; falling back to bitsandbytes "
                    "LLM.int8() which internally routes outliers to float16 and may overflow on Gemma 4.",
                    flush=True,
                )
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        return kwargs

    from transformers import BitsAndBytesConfig

    compute_dt = resolve_nf4_compute_dtype(
        bnb_4bit_compute_dtype, cuda_capability=cuda_capability
    )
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
        int8_backend=cfg.int8_backend,
        attn_implementation=cfg.attn_implementation,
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
        self.preflight_report: dict[str, Any] | None = None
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

    def run_preflight_check(self, sample_prompt: str) -> dict[str, Any]:
        """Run a fast 1-step forward pass verifying finite logits and logging hardware/VRAM telemetry."""
        import torch

        wrapped = _wrap_prompt_no_double_bos(str(sample_prompt))
        encoded = self.tokenizer(
            [wrapped],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        # Keep preflight fast on up to 64 prefix tokens while still exercising all 42 layers + lm_head
        input_ids = encoded["input_ids"][:, :64]
        device = self._infer_device()
        fwd_inputs: dict[str, Any] = {
            "input_ids": input_ids.to(device) if hasattr(input_ids, "to") else input_ids
        }
        if "attention_mask" in encoded:
            am = encoded["attention_mask"][:, :64]
            fwd_inputs["attention_mask"] = am.to(device) if hasattr(am, "to") else am

        hw = get_gpu_hardware_info()
        vram = dict(self._vram_probe())
        compute_dt_str = (
            str(resolve_nf4_compute_dtype(self.cfg.bnb_4bit_compute_dtype)).replace("torch.", "")
            if self.cfg.precision == "nf4"
            else "bfloat16"
        )

        # Only invoke forward() when the model actually supports it (supports lightweight mock models in tests)
        logits_min = float("nan")
        logits_max = float("nan")
        all_finite = True
        try:
            with torch.no_grad():
                out = self.model(**fwd_inputs, use_cache=False)
            logits = getattr(out, "logits", out[0] if isinstance(out, (tuple, list)) and out else None)
            if logits is not None and hasattr(logits, "detach"):
                last = logits[:, -1, :].detach().float()
                n_nan = int(torch.isnan(last).sum().item())
                n_inf = int(torch.isinf(last).sum().item())
                all_finite = (n_nan == 0 and n_inf == 0)
                if not all_finite:
                    raise RuntimeError(
                        f"Preflight failed: non-finite logits detected (nan={n_nan}, inf={n_inf}) "
                        f"for precision={self.cfg.precision}, model_dtype=bfloat16, compute_dtype={compute_dt_str} "
                        f"on {hw['gpu_name']} (SM={hw['compute_capability']})."
                    )
                logits_min = round(float(last.min().item()), 4)
                logits_max = round(float(last.max().item()), 4)
        except (NotImplementedError, TypeError):
            # Lightweight test doubles implementing only generate() skip forward() preflight cleanly
            pass

        vram = dict(self._vram_probe())
        report = {
            "gpu_name": hw["gpu_name"],
            "compute_capability": hw["compute_capability"],
            "precision": self.cfg.precision,
            "model_dtype": "bfloat16",
            "compute_dtype": compute_dt_str,
            "int8_backend": self.cfg.int8_backend if self.cfg.precision == "int8" else None,
            "attn_implementation": self.cfg.attn_implementation,
            "peak_vram_allocated_gb": float(vram.get("peak_vram_allocated_gb", 0.0)),
            "peak_vram_reserved_gb": float(vram.get("peak_vram_reserved_gb", 0.0)),
            "logits_min": logits_min,
            "logits_max": logits_max,
            "all_finite": all_finite,
        }
        self.preflight_report = report
        print(
            f"[hf-quant] Preflight OK | gpu={report['gpu_name']} SM={report['compute_capability']} | "
            f"precision={report['precision']} model_dtype={report['model_dtype']} "
            f"compute_dtype={report['compute_dtype']} attn={report['attn_implementation']} | "
            f"vram_alloc={report['peak_vram_allocated_gb']:.2f} GB "
            f"vram_res={report['peak_vram_reserved_gb']:.2f} GB | "
            f"logits=[{logits_min}, {logits_max}] finite={all_finite}",
            flush=True,
        )
        return report

    def run(
        self,
        items: Sequence[dict[str, Any]],
        checkpoint_path: str | Path,
    ) -> dict[str, dict[str, Any]]:
        """Run resumable cross-prompt batched generation across `items` with JSONL telemetry.

        Uses left-padded multi-prompt batching (`prompt_batch_size` prompts x `num_return_sequences=M`
        repeats = `B * M` concurrent sequences) to saturate L4 memory bandwidth while preserving
        natural prompt order and exact per-prompt JSONL schema. On CUDA OOM or batched errors,
        automatically halves `prompt_batch_size` (`4 -> 2 -> 1`, persisting for remaining batches),
        then falls back to sequential `num_return_sequences = 1` at `prompt_batch_size = 1`.
        """
        import torch

        store = JsonlCheckpointStore(checkpoint_path)
        existing_by_id = store.load_by_prompt_id()
        existing_hashes = {h for r in store.iter_records() if (h := _record_prompt_sha256(r))}
        total_items = len(items)
        pending = [
            item for item in items if not _item_is_completed(item, existing_by_id, existing_hashes)
        ]
        if not pending:
            print(
                f"[hf-quant] All {total_items}/{total_items} prompts already completed in {Path(checkpoint_path).name}; skipping.",
                flush=True,
            )
            return store.load_by_prompt_id()

        hw_info = get_gpu_hardware_info()
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        if getattr(self.tokenizer, "pad_token_id", None) is None and getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        pad_id = int(
            self.tokenizer.pad_token_id
            if getattr(self.tokenizer, "pad_token_id", None) is not None
            else (getattr(self.tokenizer, "eos_token_id", None) or 0)
        )
        stop_ids: set[int] = {pad_id}
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            stop_ids.add(int(self.tokenizer.eos_token_id))
        eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")
        if eot_id is not None and int(eot_id) >= 0:
            stop_ids.add(int(eot_id))

        device = self._infer_device()
        active_pbs = resolve_prompt_batch_size(self.cfg.prompt_batch_size, hw_info=hw_info)
        active_bs = max(1, int(self.cfg.batch_size))
        n_already_done = total_items - len(pending)
        session_wall_s = 0.0
        session_done = 0

        if torch.cuda.is_available() and self._vram_probe is default_cuda_vram_probe:
            torch.cuda.reset_peak_memory_stats(0)

        has_padding_side = hasattr(self.tokenizer, "padding_side")
        orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
        try:
            if has_padding_side:
                self.tokenizer.padding_side = "left"

            # Fast 1-step preflight check: verify finite logits & log exact GPU/dtype/VRAM before generate()
            try:
                self.run_preflight_check(str(pending[0]["prompt"]))
            except Exception as exc:
                if not _is_recoverable_t4_hardware_error(exc):
                    raise
                _clear_cuda_cache()
                vram_err = dict(self._vram_probe())
                is_oom = _is_cuda_oom_error(exc)
                self.oom_report = {
                    "precision": self.cfg.precision,
                    "stage": "preflight",
                    "prompt_id": str(pending[0]["prompt_id"]),
                    "oom_on_gpu": is_oom,
                    "t4_incompatible": not is_oom,
                    "failure_reason": "cuda_oom" if is_oom else "hardware_or_numerical_incompatibility",
                    "fits_in_16gb_t4": False,
                    "peak_vram_allocated_gb": float(vram_err.get("peak_vram_allocated_gb", 0.0)),
                    "peak_vram_reserved_gb": float(vram_err.get("peak_vram_reserved_gb", 0.0)),
                    "gpu_info": hw_info,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                return store.load_by_prompt_id()

            idx = 0
            while idx < len(pending):
                batch_items = pending[idx : idx + active_pbs]
                b_size = len(batch_items)
                wrapped_batch = [_wrap_prompt_no_double_bos(str(it["prompt"])) for it in batch_items]

                encoded_batch = self.tokenizer(
                    wrapped_batch,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                input_ids = encoded_batch["input_ids"]
                if bos_id is not None and input_ids.shape[1] >= 2:
                    for row_i in range(int(input_ids.shape[0])):
                        row_vals = input_ids[row_i].tolist()
                        non_pad_pos = next((pos for pos, tid in enumerate(row_vals) if int(tid) != pad_id), 0)
                        if non_pad_pos + 1 < len(row_vals):
                            if int(row_vals[non_pad_pos]) == int(bos_id) and int(row_vals[non_pad_pos + 1]) == int(bos_id):
                                raise AssertionError(
                                    "Detected double <bos> token in HF quantized CellGemma batch."
                                )

                encoded_dev = {
                    k: (v.to(device) if hasattr(v, "to") else v) for k, v in encoded_batch.items()
                }
                padded_input_len = int(encoded_dev["input_ids"].shape[1])

                per_prompt_gens: list[list[str]] = [[] for _ in range(b_size)]
                per_prompt_toks: list[list[int]] = [[] for _ in range(b_size)]
                per_prompt_truncs: list[list[bool]] = [[] for _ in range(b_size)]
                per_prompt_lats: list[list[float]] = [[] for _ in range(b_size)]

                batch_t0 = time.perf_counter()
                remaining = int(self.cfg.num_repeats)
                rep_offset = 0
                hit_fatal_oom = False
                retry_with_smaller_pbs = False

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
                        if active_pbs > 1 and (
                            _is_cuda_oom_error(exc) or isinstance(exc, (ValueError, RuntimeError))
                        ):
                            _clear_cuda_cache()
                            next_pbs = max(1, active_pbs // 2)
                            print(
                                f"[hf-quant] Batched generate() failed at prompt_batch_size={active_pbs} "
                                f"(num_return_sequences={cur_bs}, {type(exc).__name__}: {exc}); "
                                f"halving prompt_batch_size -> {next_pbs}.",
                                flush=True,
                            )
                            active_pbs = next_pbs
                            retry_with_smaller_pbs = True
                            break
                        if cur_bs > 1 and (
                            _is_cuda_oom_error(exc) or isinstance(exc, (ValueError, RuntimeError))
                        ):
                            _clear_cuda_cache()
                            print(
                                f"[hf-quant] Batched generate() failed at num_return_sequences={cur_bs} "
                                f"for {batch_items[0]['prompt_id']} ({type(exc).__name__}: {exc}); "
                                "falling back to sequential batch_size=1.",
                                flush=True,
                            )
                            active_bs = 1
                            continue
                        if not _is_recoverable_t4_hardware_error(exc):
                            raise
                        _clear_cuda_cache()
                        vram_oom = dict(self._vram_probe())
                        is_oom = _is_cuda_oom_error(exc)
                        self.oom_report = {
                            "precision": self.cfg.precision,
                            "stage": "generate",
                            "prompt_id": str(batch_items[0]["prompt_id"]),
                            "oom_on_gpu": is_oom,
                            "t4_incompatible": not is_oom,
                            "failure_reason": "cuda_oom" if is_oom else "hardware_or_numerical_incompatibility",
                            "fits_in_16gb_t4": False,
                            "peak_vram_allocated_gb": float(vram_oom.get("peak_vram_allocated_gb", 0.0)),
                            "peak_vram_reserved_gb": float(vram_oom.get("peak_vram_reserved_gb", 0.0)),
                            "gpu_info": hw_info,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        hit_fatal_oom = True
                        break

                    elapsed = time.perf_counter() - t0
                    total_rows = int(outputs.shape[0])
                    n_ret_per_prompt = max(1, total_rows // b_size)
                    per_gen_elapsed = elapsed / max(1, total_rows)
                    for p_i in range(b_size):
                        for rep_j in range(n_ret_per_prompt):
                            row_idx = p_i * n_ret_per_prompt + rep_j
                            gen_ids = outputs[row_idx, padded_input_len:]
                            # Trim at first pad/EOS/<turn|> token so left/right batch padding never inflates tok/s
                            tok_list = gen_ids.detach().cpu().tolist()
                            first_stop = next(
                                (pos for pos, tid in enumerate(tok_list) if int(tid) in stop_ids),
                                len(tok_list),
                            )
                            trimmed = gen_ids[:first_stop]
                            n_toks = int(trimmed.numel())
                            text = self.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                            per_prompt_gens[p_i].append(text)
                            per_prompt_toks[p_i].append(n_toks)
                            per_prompt_truncs[p_i].append(detect_truncation(n_toks, self.cfg.max_new_tokens))
                            per_prompt_lats[p_i].append(round(per_gen_elapsed, 4))

                    remaining -= n_ret_per_prompt
                    rep_offset += n_ret_per_prompt

                if retry_with_smaller_pbs:
                    continue
                if hit_fatal_oom:
                    break

                batch_wall_s = max(time.perf_counter() - batch_t0, 1e-6)
                batch_total_toks = int(sum(sum(t) for t in per_prompt_toks))
                batch_tok_per_s = round(batch_total_toks / batch_wall_s, 2)
                vram = dict(self._vram_probe())
                peak_alloc = float(vram.get("peak_vram_allocated_gb", 0.0))
                peak_res = float(vram.get("peak_vram_reserved_gb", peak_alloc))

                prompt_labels: list[str] = []
                for p_i, item in enumerate(batch_items):
                    prompt_id = str(item["prompt_id"])
                    item_hash = str(item.get("prompt_sha256") or "").strip()
                    metadata = {k: v for k, v in item.items() if k not in ("prompt_id", "prompt")}
                    prompt_labels.append(str(metadata.get("item_id") or prompt_id))
                    p_toks = int(sum(per_prompt_toks[p_i]))
                    amortized_wall = round(batch_wall_s / b_size, 4)
                    record: dict[str, Any] = {
                        "prompt_id": prompt_id,
                        "engine": "hf_quant",
                        "precision": self.cfg.precision,
                        "gpu_name": hw_info["gpu_name"],
                        "device_sm": hw_info["compute_capability"],
                        "model_dtype": "bfloat16",
                        "bnb_4bit_compute_dtype": (
                            str(resolve_nf4_compute_dtype(self.cfg.bnb_4bit_compute_dtype)).replace("torch.", "")
                            if self.cfg.precision == "nf4"
                            else None
                        ),
                        "int8_backend": self.cfg.int8_backend if self.cfg.precision == "int8" else None,
                        "model_id": self.cfg.model_id,
                        "temperature": self.cfg.temperature,
                        "top_p": self.cfg.top_p,
                        "max_new_tokens": self.cfg.max_new_tokens,
                        "num_repeats": self.cfg.num_repeats,
                        "batch_size_used": active_bs,
                        "prompt_batch_size_used": b_size,
                        "generations": per_prompt_gens[p_i],
                        "generated_tokens": per_prompt_toks[p_i],
                        "total_generated_tokens": p_toks,
                        "is_truncated": per_prompt_truncs[p_i],
                        "latencies_s": per_prompt_lats[p_i],
                        "mean_latency_s": round(
                            sum(per_prompt_lats[p_i]) / max(1, len(per_prompt_lats[p_i])), 4
                        ),
                        "wall_time_s": amortized_wall,
                        "tokens_per_second": batch_tok_per_s,
                        "peak_vram_allocated_gb": round(peak_alloc, 4),
                        "peak_vram_reserved_gb": round(peak_res, 4),
                        "fits_in_16gb_t4": bool(max(peak_alloc, peak_res) <= T4_VRAM_LIMIT_GB),
                        "oom_on_gpu": False,
                        "metadata": metadata,
                    }
                    if item_hash:
                        record["prompt_sha256"] = item_hash
                    store.append(record)

                idx += b_size
                session_done += b_size
                session_wall_s += batch_wall_s
                done_total = n_already_done + session_done
                remaining_items = max(0, total_items - done_total)
                eta_min = ((session_wall_s / session_done) * remaining_items) / 60.0
                print(
                    f"[hf-quant] [{done_total}/{total_items}] batch={b_size} ({b_size * int(self.cfg.num_repeats)} seqs) | "
                    f"toks={batch_total_toks} | wall={batch_wall_s:.1f}s | tok/s={batch_tok_per_s:.2f} | "
                    f"vram_peak={max(peak_alloc, peak_res):.2f}GB | eta={eta_min:.1f}m | "
                    f"prompts={','.join(prompt_labels)}",
                    flush=True,
                )
        finally:
            if has_padding_side:
                self.tokenizer.padding_side = orig_padding_side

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
        if not _is_recoverable_t4_hardware_error(exc):
            raise
        _clear_cuda_cache()
        vram_oom = dict((vram_probe or default_cuda_vram_probe)())
        is_oom = _is_cuda_oom_error(exc)
        oom_report = {
            "precision": cfg.precision,
            "stage": "load",
            "prompt_id": None,
            "oom_on_gpu": is_oom,
            "t4_incompatible": not is_oom,
            "failure_reason": "cuda_oom" if is_oom else "hardware_or_numerical_incompatibility",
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
