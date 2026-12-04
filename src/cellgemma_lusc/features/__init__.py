"""Perturbation feature precomputation (RDKit Morgan ECFP4 fingerprints and ESM-2 embeddings)."""

from cellgemma_lusc.features.perturbations import (
    DEFAULT_ESM2_MODEL,
    TIER2_DRUG_ALIASES,
    TIER2_DRUG_COMBOS,
    TIER2_DRUG_SMILES,
    TIER2_GENETIC_TARGETS,
    build_tier2_drug_fingerprints,
    compute_morgan_fingerprint,
    extract_esm2_embeddings,
    fetch_uniprot_canonical_sequence,
    load_cached_embeddings,
    load_cached_fingerprints,
    resolve_drug_smiles,
)

__all__ = [
    "DEFAULT_ESM2_MODEL",
    "TIER2_DRUG_ALIASES",
    "TIER2_DRUG_COMBOS",
    "TIER2_DRUG_SMILES",
    "TIER2_GENETIC_TARGETS",
    "build_tier2_drug_fingerprints",
    "compute_morgan_fingerprint",
    "extract_esm2_embeddings",
    "fetch_uniprot_canonical_sequence",
    "load_cached_embeddings",
    "load_cached_fingerprints",
    "resolve_drug_smiles",
]
