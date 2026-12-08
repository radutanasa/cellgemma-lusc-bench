"""Fast prefix-cached `vLLM` runner for `google/cellgemma-e4b` with JSONL checkpoints."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import sys
import time
import types
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.inference.parser import detect_truncation
from cellgemma_lusc.prompts.builder import wrap_gemma4_turn

DEFAULT_MODEL_ID = "google/cellgemma-e4b"


def resolve_vllm_cudagraph_only(
    default: bool = False,
    env_var: str = "VLLM_CUDAGRAPH_ONLY",
) -> bool:
    """Resolve opt-in `VLLM_CUDAGRAPH_ONLY` toggle from the environment (default False)."""
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return bool(default)
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    return bool(default)


@dataclass(frozen=True)
class VLLMGenerationConfig:
    """vLLM sampling and engine configuration matching CellGemma's strict contract (L4-safe)."""

    model_id: str = DEFAULT_MODEL_ID
    model_path: str | None = None
    dtype: str = "bfloat16"
    temperature: float = 0.7
    top_p: float = 1.0
    max_new_tokens: int = 8192
    num_repeats: int = 5
    enable_prefix_caching: bool = True
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 14336
    max_num_batched_tokens: int | None = 4096
    max_num_seqs: int | None = 16
    # Default True for 22 GiB Colab L4: torch.compile peaks at ~5.67 GiB transient activations,
    # leaving 0 KV blocks on L4; set False (VLLM_ENFORCE_EAGER=0) on A100.
    enforce_eager: bool = True
    # Opt-in (VLLM_CUDAGRAPH_ONLY=1): passes enforce_eager=False with
    # CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL)
    # when supported by vllm.config to capture ~0.09 GiB CUDA graphs without torch.compile's peak.
    cudagraph_only: bool = False
    disable_cutedsl_warmup: bool = True
    disable_v1_multiprocessing: bool = True
    chunk_size: int = 5
    download_dir: str | None = "/content/hf_cache"
    seed: int = 42


def _build_cudagraph_only_compilation_config() -> Any | None:
    """Build `CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL)`.

    Returns `None` cleanly when the installed `vllm.config` does not expose all three
    symbols or rejects the keyword signature.
    """
    comp_cls = None
    comp_mode_enum = None
    cg_mode_enum = None
    for mod_name in ("vllm.config", "vllm.config.compilation"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        comp_cls = comp_cls or getattr(mod, "CompilationConfig", None)
        comp_mode_enum = comp_mode_enum or getattr(mod, "CompilationMode", None)
        cg_mode_enum = cg_mode_enum or getattr(mod, "CUDAGraphMode", None)
        if comp_cls is not None and comp_mode_enum is not None and cg_mode_enum is not None:
            break

    if comp_cls is None or comp_mode_enum is None or cg_mode_enum is None:
        return None
    mode_none = getattr(comp_mode_enum, "NONE", None)
    cg_full = getattr(cg_mode_enum, "FULL", None)
    if mode_none is None or cg_full is None:
        return None
    try:
        return comp_cls(mode=mode_none, cudagraph_mode=cg_full)
    except (TypeError, ValueError):
        return None


MINIMAX_MSA_WARMUP_MODULE = "vllm.model_executor.warmup.minimax_m3_msa_warmup"


def _kernel_config_supported_fields(kernel_cls: Any) -> set[str] | None:
    """Return accepted keyword field names of `KernelConfig`, or None if unrestricted (`**kwargs`)."""
    fields: set[str] = set()
    dc_fields = getattr(kernel_cls, "__dataclass_fields__", None)
    if isinstance(dc_fields, dict):
        fields.update(dc_fields.keys())
    pyd_fields = getattr(kernel_cls, "model_fields", None)
    if isinstance(pyd_fields, dict):
        fields.update(pyd_fields.keys())
    try:
        sig = inspect.signature(kernel_cls)
        for name, param in sig.parameters.items():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                return None
            if name != "self":
                fields.add(name)
    except (TypeError, ValueError):
        pass
    return fields


def _build_kernel_config(disable_cutedsl_warmup: bool) -> Any | None:
    """Construct `KernelConfig` disabling CuTeDSL / JIT warmup when supported by installed vLLM.

    In vLLM 0.34.0, `KernelConfig` exposes both deprecated `enable_cutedsl_warmup` and
    `enable_jit_warmup` (both default True). Inspects both `vllm.config` and
    `vllm.config.kernel` and sets every supported warmup flag to `False` without silently
    dropping `enable_cutedsl_warmup=False`.
    """
    if not disable_cutedsl_warmup:
        return None
    kernel_cls = None
    for mod_name in ("vllm.config", "vllm.config.kernel"):
        try:
            mod = importlib.import_module(mod_name)
            kernel_cls = getattr(mod, "KernelConfig", None)
            if kernel_cls is not None:
                break
        except ImportError:
            continue
    if kernel_cls is None:
        return None

    supported = _kernel_config_supported_fields(kernel_cls)
    candidate_flags = ("enable_cutedsl_warmup", "enable_jit_warmup")
    if supported is None:
        desired = {flag: False for flag in candidate_flags}
    else:
        desired = {flag: False for flag in candidate_flags if flag in supported}

    if not desired:
        return None

    try:
        return kernel_cls(**desired)
    except TypeError:
        # Retry with enable_cutedsl_warmup alone if enable_jit_warmup was rejected
        if "enable_cutedsl_warmup" in desired and len(desired) > 1:
            try:
                return kernel_cls(enable_cutedsl_warmup=False)
            except TypeError:
                return None
        return None


def _install_missing_cutlass_warmup_guard() -> bool:
    """Install a surgical no-op shim for vLLM 0.34.0's unguarded `minimax_m3_msa_warmup` import.

    Upstream `vllm==0.34.0` (`vllm/model_executor/warmup/kernel_warmup.py:366-372`)
    unconditionally imports `vllm.model_executor.warmup.minimax_m3_msa_warmup` on every CUDA
    GPU regardless of `enable_cutedsl_warmup=False`, `enable_jit_warmup=False`, model type
    (`Gemma4ForCausalLM`), or SM architecture (L4 = SM 8.9). That module has top-level
    imports into `vllm.models.minimax_m3.nvidia.ops.index_decode_score` (`import cutlass`),
    crashing with `ModuleNotFoundError: No module named 'cutlass'` whenever `cutlass` is
    absent, even though `minimax_m3_msa_warmup()` is a no-op for non-MiniMax / non-SM100 runs.

    Returns True if the guard shim was installed, False if `cutlass` is already importable
    or the module is already loaded.
    """
    importlib.invalidate_caches()
    if importlib.util.find_spec("cutlass") is not None:
        return False
    if MINIMAX_MSA_WARMUP_MODULE in sys.modules:
        return False

    shim = types.ModuleType(MINIMAX_MSA_WARMUP_MODULE)

    def minimax_m3_msa_warmup(_worker: Any) -> None:
        return None

    shim.minimax_m3_msa_warmup = minimax_m3_msa_warmup  # type: ignore[attr-defined]
    sys.modules[MINIMAX_MSA_WARMUP_MODULE] = shim
    return True


def build_vllm_llm_kwargs(cfg: VLLMGenerationConfig) -> dict[str, Any]:
    """Assemble L4-safe kwargs for `vllm.LLM(...)`."""
    enforce_eager = bool(cfg.enforce_eager)
    compilation_cfg: Any | None = None

    if cfg.cudagraph_only:
        compilation_cfg = _build_cudagraph_only_compilation_config()
        if compilation_cfg is not None:
            enforce_eager = False
        else:
            warnings.warn(
                "cudagraph_only=True requested, but installed vllm.config lacks "
                "CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL); "
                "falling back safely to enforce_eager=True to avoid torch.compile OOM on L4.",
                RuntimeWarning,
                stacklevel=2,
            )
            enforce_eager = True

    kwargs: dict[str, Any] = {
        "model": cfg.model_path or cfg.model_id,
        "dtype": cfg.dtype,
        "enable_prefix_caching": cfg.enable_prefix_caching,
        "gpu_memory_utilization": cfg.gpu_memory_utilization,
        "max_model_len": cfg.max_model_len,
        "enforce_eager": enforce_eager,
        "download_dir": cfg.download_dir,
        "seed": cfg.seed,
    }
    if compilation_cfg is not None:
        kwargs["compilation_config"] = compilation_cfg
    if cfg.max_num_batched_tokens is not None:
        kwargs["max_num_batched_tokens"] = int(cfg.max_num_batched_tokens)
    if cfg.max_num_seqs is not None:
        kwargs["max_num_seqs"] = int(cfg.max_num_seqs)

    kernel_cfg = _build_kernel_config(cfg.disable_cutedsl_warmup)
    if kernel_cfg is not None:
        kwargs["kernel_config"] = kernel_cfg
    return kwargs


def build_vllm_sampling_params(tokenizer: Any, cfg: VLLMGenerationConfig) -> Any:
    """Create `vllm.SamplingParams` strictly overriding `generation_config.json`."""
    from vllm import SamplingParams  # type: ignore[import-not-found]

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    stop_token_ids = [int(tokenizer.eos_token_id)]
    if eot_id is not None and int(eot_id) >= 0 and int(eot_id) not in stop_token_ids:
        stop_token_ids.append(int(eot_id))

    return SamplingParams(
        n=int(cfg.num_repeats),
        temperature=float(cfg.temperature),
        top_p=float(cfg.top_p),
        top_k=-1,
        max_tokens=int(cfg.max_new_tokens),
        stop_token_ids=stop_token_ids,
        seed=int(cfg.seed),
    )


def _cleanup_vllm_resources() -> None:
    """Best-effort teardown of vLLM distributed state and CUDA cache."""
    import gc

    import torch

    try:
        from vllm.distributed.parallel_state import (  # type: ignore[import-not-found]
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class VLLMCellGemmaRunner:
    """Prefix-cached vLLM runner that checkpoints every completed `prompt_id` to Drive JSONL."""

    def __init__(self, cfg: VLLMGenerationConfig) -> None:
        if cfg.disable_v1_multiprocessing:
            os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        if cfg.disable_cutedsl_warmup:
            _install_missing_cutlass_warmup_guard()

        from vllm import LLM  # type: ignore[import-not-found]

        self.cfg = cfg
        try:
            self.llm = LLM(**build_vllm_llm_kwargs(cfg))
        except Exception:
            _cleanup_vllm_resources()
            raise
        self.tokenizer = self.llm.get_tokenizer()
        self.sampling_params = build_vllm_sampling_params(self.tokenizer, cfg)

    def _encode_no_double_bos(self, prompt: str) -> list[int]:
        if prompt.startswith("<bos><|turn>user\n") and prompt.endswith("<turn|>\n<|turn>model\n"):
            if prompt.count("<bos>") != 1:
                raise ValueError(
                    f"Prompt contains {prompt.count('<bos>')} '<bos>' tokens; expected exactly 1."
                )
            wrapped = prompt
        else:
            wrapped = wrap_gemma4_turn(prompt)
        token_ids: list[int] = self.tokenizer.encode(wrapped, add_special_tokens=False)
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        if bos_id is not None and len(token_ids) >= 2:
            if int(token_ids[0]) == int(bos_id) and int(token_ids[1]) == int(bos_id):
                raise AssertionError("Detected double <bos> token in vLLM CellGemma input!")
        return token_ids

    def run(
        self,
        items: Sequence[dict[str, Any]],
        checkpoint_path: str | Path,
    ) -> dict[str, dict[str, Any]]:
        """Run resumable vLLM generation across `items`, saving each prompt atomically to JSONL."""
        from vllm import TokensPrompt  # type: ignore[import-not-found]

        store = JsonlCheckpointStore(checkpoint_path)
        existing_by_id = store.load_by_prompt_id()
        existing_hashes: set[str] = set()
        for rec in store.iter_records():
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
            h_rec = str(rec.get("prompt_sha256") or meta.get("prompt_sha256") or "").strip()
            if h_rec:
                existing_hashes.add(h_rec)

        def _is_done(it: dict[str, Any]) -> bool:
            h_it = str(it.get("prompt_sha256") or "").strip()
            if h_it:
                return h_it in existing_hashes
            return str(it["prompt_id"]) in existing_by_id

        pending = [item for item in items if not _is_done(item)]
        if not pending:
            return store.load_by_prompt_id()

        chunk_size = max(1, int(self.cfg.chunk_size))
        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            token_prompts = [
                TokensPrompt(prompt_token_ids=self._encode_no_double_bos(str(item["prompt"])))
                for item in chunk
            ]
            t0 = time.perf_counter()
            outputs = self.llm.generate(token_prompts, self.sampling_params)
            chunk_elapsed = time.perf_counter() - t0
            total_gens_in_chunk = max(1, len(chunk) * int(self.cfg.num_repeats))
            amortized_s = chunk_elapsed / total_gens_in_chunk

            for item, req_out in zip(chunk, outputs):
                prompt_id = str(item["prompt_id"])
                metadata = {k: v for k, v in item.items() if k not in ("prompt_id", "prompt")}
                generations: list[str] = []
                gen_token_counts: list[int] = []
                truncated_flags: list[bool] = []
                finish_reasons: list[str] = []

                for seq in req_out.outputs:
                    n_toks = len(seq.token_ids)
                    reason = str(seq.finish_reason or "")
                    generations.append(seq.text.strip())
                    gen_token_counts.append(n_toks)
                    finish_reasons.append(reason)
                    truncated_flags.append(
                        detect_truncation(n_toks, self.cfg.max_new_tokens, finish_reason=reason)
                    )

                item_hash = str(item.get("prompt_sha256") or "").strip()
                record: dict[str, Any] = {
                    "prompt_id": prompt_id,
                    "engine": "vllm",
                    "precision": self.cfg.dtype,
                    "model_id": self.cfg.model_id,
                    "temperature": self.cfg.temperature,
                    "top_p": self.cfg.top_p,
                    "max_new_tokens": self.cfg.max_new_tokens,
                    "num_repeats": self.cfg.num_repeats,
                    "generations": generations,
                    "generated_tokens": gen_token_counts,
                    "finish_reasons": finish_reasons,
                    "is_truncated": truncated_flags,
                    "mean_latency_s": round(amortized_s, 4),
                    "metadata": metadata,
                }
                if item_hash:
                    record["prompt_sha256"] = item_hash
                store.append(record)

        return store.load_by_prompt_id()

    def close(self) -> None:
        """Release vLLM GPU memory and distributed state cleanly before HF parity on L4."""
        if hasattr(self, "llm"):
            del self.llm
        _cleanup_vllm_resources()
