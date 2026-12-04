"""Mandatory single-GPU / CPU baselines B1-B5 for Paper #3 (CellGemma LUSC Benchmark)."""

from cellgemma_lusc.baselines.cv_splits import (
    CVFold,
    make_tier1_drug_disjoint_folds,
    make_tier2_loco_folds,
    make_tier2_loso_folds,
    verify_fold_zero_leakage,
)
from cellgemma_lusc.baselines.lincs_cmap import (
    DEFAULT_CMAP_FP_BITS,
    DEFAULT_CMAP_TOP_K,
    CMapPredictionRecord,
    LINCSCMapBaseline,
    load_l1000_pert_smiles,
    tanimoto_similarity_batch,
)
from cellgemma_lusc.baselines.mean_shift import (
    predict_cv_mean_shift,
    predict_pretrained_mean_shift,
    predict_zero_delta,
    run_tier2_mean_shift_cv,
)
from cellgemma_lusc.baselines.residual_mlp import (
    DEFAULT_HIDDEN_DIM,
    DEFAULT_PERT_EMBED_DIM,
    ResidualMLP,
    ResidualMLPConfig,
    build_tier1_drug_embeddings,
    build_tier2_perturbation_embeddings,
    deterministic_gene_fallback_embedding,
    fit_residual_mlp,
    predict_residual_mlp,
    run_residual_mlp_tier1_cv,
    run_residual_mlp_tier2_cv,
    smiles_to_fingerprint,
)
from cellgemma_lusc.baselines.rhaister import (
    RhaisterConfig,
    RhaisterModel,
    run_rhaister_hcc15_audit_cv,
    run_rhaister_tier1_cv,
    run_rhaister_tier2_cv,
)

__all__ = [
    "CVFold",
    "CMapPredictionRecord",
    "DEFAULT_CMAP_FP_BITS",
    "DEFAULT_CMAP_TOP_K",
    "DEFAULT_HIDDEN_DIM",
    "DEFAULT_PERT_EMBED_DIM",
    "LINCSCMapBaseline",
    "ResidualMLP",
    "ResidualMLPConfig",
    "RhaisterConfig",
    "RhaisterModel",
    "build_tier1_drug_embeddings",
    "build_tier2_perturbation_embeddings",
    "deterministic_gene_fallback_embedding",
    "fit_residual_mlp",
    "load_l1000_pert_smiles",
    "make_tier1_drug_disjoint_folds",
    "make_tier2_loco_folds",
    "make_tier2_loso_folds",
    "predict_cv_mean_shift",
    "predict_pretrained_mean_shift",
    "predict_residual_mlp",
    "predict_zero_delta",
    "run_residual_mlp_tier1_cv",
    "run_residual_mlp_tier2_cv",
    "run_rhaister_hcc15_audit_cv",
    "run_rhaister_tier1_cv",
    "run_rhaister_tier2_cv",
    "run_tier2_mean_shift_cv",
    "smiles_to_fingerprint",
    "tanimoto_similarity_batch",
    "verify_fold_zero_leakage",
]
