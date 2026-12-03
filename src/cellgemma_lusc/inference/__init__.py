"""Stage 1 CellGemma inference runners (Hugging Face & vLLM) and residual DEG parser."""

from cellgemma_lusc.inference.parser import (
    DEFAULT_SPACE_CLAMP_FLOOR,
    ParsedResidual,
    detect_truncation,
    parse_residual_genes,
)

__all__ = [
    "DEFAULT_SPACE_CLAMP_FLOOR",
    "ParsedResidual",
    "detect_truncation",
    "parse_residual_genes",
]
