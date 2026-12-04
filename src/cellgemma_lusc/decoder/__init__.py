"""Stage 2 CellGemma ExpressionDecoder module, loader, asymmetric MSE trainer, and naive sweep."""

from cellgemma_lusc.decoder.expression_decoder import (
    DEFAULT_HIDDEN_DIMS,
    DEFAULT_INPUT_DIM,
    EXPECTED_SAFETENSORS_KEYS,
    TASK_ONE_HOT,
    VERIFIED_PRETRAINED_TASK_MODES,
    ExpressionDecoder,
    asymmetric_mse_loss,
    build_decoder_features,
    count_parameters,
    load_pretrained_decoder,
    reconstruct_expression,
    save_decoder,
    train_expression_decoder,
)
from cellgemma_lusc.decoder.pretrained_sweep import (
    PRETRAINED_SWEEP_DECODERS,
    DecoderRunPredictions,
    reconstruct_single_decoder_hcc15_audit,
    reconstruct_single_decoder_tier2,
    sweep_pretrained_decoders,
)

__all__ = [
    "DEFAULT_HIDDEN_DIMS",
    "DEFAULT_INPUT_DIM",
    "EXPECTED_SAFETENSORS_KEYS",
    "PRETRAINED_SWEEP_DECODERS",
    "TASK_ONE_HOT",
    "VERIFIED_PRETRAINED_TASK_MODES",
    "DecoderRunPredictions",
    "ExpressionDecoder",
    "asymmetric_mse_loss",
    "build_decoder_features",
    "count_parameters",
    "load_pretrained_decoder",
    "reconstruct_expression",
    "reconstruct_single_decoder_hcc15_audit",
    "reconstruct_single_decoder_tier2",
    "save_decoder",
    "sweep_pretrained_decoders",
    "train_expression_decoder",
]
