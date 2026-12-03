"""CellGemma Table M.2 prompt builders and strict Gemma 4 turn wrapper."""

from cellgemma_lusc.prompts.builder import (
    PREAMBLES,
    PRIOR_LABELS,
    build_prompt,
    canonicalize_smiles,
    format_clinical_perturbation,
    format_cytokine_perturbation,
    format_drug_combination,
    format_drug_perturbation,
    format_genetic_perturbation,
    tokenize_for_cellgemma,
    top_k_gene_sentence,
    wrap_gemma4_turn,
)

__all__ = [
    "PREAMBLES",
    "PRIOR_LABELS",
    "build_prompt",
    "canonicalize_smiles",
    "format_clinical_perturbation",
    "format_cytokine_perturbation",
    "format_drug_combination",
    "format_drug_perturbation",
    "format_genetic_perturbation",
    "tokenize_for_cellgemma",
    "top_k_gene_sentence",
    "wrap_gemma4_turn",
]
