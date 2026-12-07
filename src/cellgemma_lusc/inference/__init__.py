"""Stage 1 CellGemma inference runners (Hugging Face, quantized HF & vLLM) and residual DEG parser."""

from cellgemma_lusc.inference.hf_quant_runner import (
    T4_VRAM_LIMIT_GB,
    VALID_QUANT_PRECISIONS,
    HFQuantCellGemmaRunner,
    HFQuantConfig,
    build_hf_quant_generate_kwargs,
    build_quantization_load_kwargs,
    resolve_nf4_compute_dtype,
    resolve_prompt_batch_size,
    run_hf_quant_inference,
)
from cellgemma_lusc.inference.parser import (
    DEFAULT_SPACE_CLAMP_FLOOR,
    ParsedResidual,
    detect_truncation,
    parse_residual_genes,
)

__all__ = [
    "DEFAULT_SPACE_CLAMP_FLOOR",
    "HFQuantCellGemmaRunner",
    "HFQuantConfig",
    "ParsedResidual",
    "T4_VRAM_LIMIT_GB",
    "VALID_QUANT_PRECISIONS",
    "build_hf_quant_generate_kwargs",
    "build_quantization_load_kwargs",
    "detect_truncation",
    "parse_residual_genes",
    "resolve_nf4_compute_dtype",
    "resolve_prompt_batch_size",
    "run_hf_quant_inference",
]
