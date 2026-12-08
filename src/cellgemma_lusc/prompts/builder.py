"""Exact Table M.2 CellGemma prompt construction and Gemma 4 turn wrapper."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

PREAMBLES: dict[str, str] = {
    "mean_global": (
        "Examine how the single-cell sample, captured in 'Source:', responds "
        "transcriptionally to the perturbation under the stated experimental "
        "conditions. You are given the dataset-wide average prediction in 'Mean "
        "Global prediction:' and you need to predict the residual from that mean "
        "to the true final expression."
    ),
    "mean_cell_line": (
        "Infer the transcriptional shifts in the single-cell sample, using "
        "'Source:' as a reference, upon treatment with the given perturbation "
        "under the defined conditions. You are given the mean cell line "
        "reactivity prediction in 'Mean Cell Line prediction:' and you need to "
        "predict the residual from that mean to the true final expression."
    ),
    "mean_perturbation": (
        "Infer the transcriptional shifts in the single-cell sample, using "
        "'Source:' as a reference, upon treatment with the given perturbation "
        "under the defined conditions. You are given the mean perturbation "
        "prediction in 'Mean Perturbation prediction:' and you need to predict "
        "the residual."
    ),
    "unconditioned": (
        "Given the stated experimental parameters, estimate the transcriptional "
        "adaptation of the single-cell sample, as represented by the cell "
        "sentence in 'Source:', in response to the perturbation."
    ),
}

PRIOR_LABELS: dict[str, str | None] = {
    "mean_global": "Mean Global prediction",
    "mean_cell_line": "Mean Cell Line prediction",
    "mean_perturbation": "Mean Perturbation prediction",
    "unconditioned": None,
}

# Prior mode alias normalization to builder.py keys
PRIOR_MODE_ALIASES: dict[str, str] = {
    "mean_global": "mean_global",
    "no_prior": "unconditioned",
    "unconditioned": "unconditioned",
    "mean_pert": "mean_perturbation",
    "mean_perturbation": "mean_perturbation",
    "mean_cell_line": "mean_cell_line",
}


def normalize_prior_mode(prior_mode: str) -> str:
    """Normalize user-facing prior aliases (`no_prior`, `mean_pert`) to `builder.py` keys."""
    key = str(prior_mode).strip().lower()
    if key not in PRIOR_MODE_ALIASES:
        raise ValueError(
            f"Unsupported prior_mode {prior_mode!r}. Expected one of {sorted(PRIOR_MODE_ALIASES)}."
        )
    return PRIOR_MODE_ALIASES[key]


def require_rdkit() -> str:
    """Verify `rdkit>=2024.3.1` is importable and return its version, failing loudly if absent."""
    try:
        import rdkit  # type: ignore[import-not-found]
        from rdkit import Chem  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "rdkit>=2024.3.1 is required for canonical CellGemma SMILES (README Best Practice #4). "
            "Install with: pip install 'rdkit>=2024.3.1'"
        ) from exc
    if not hasattr(Chem, "MolFromSmiles") or not hasattr(Chem, "MolToSmiles"):
        raise RuntimeError("Installed rdkit package is missing Chem.MolFromSmiles/MolToSmiles.")
    return str(getattr(rdkit, "__version__", "unknown"))


def canonicalize_smiles(smiles: str, *, allow_fallback: bool = False) -> str:
    """Return RDKit canonical SMILES, failing loudly if `rdkit` is missing unless `allow_fallback=True`."""
    cleaned = smiles.strip()
    if not cleaned:
        raise ValueError("SMILES string must not be empty.")
    try:
        from rdkit import Chem  # type: ignore[import-not-found]
    except ImportError as exc:
        if allow_fallback:
            return cleaned
        raise RuntimeError(
            "rdkit>=2024.3.1 is required to canonicalize drug SMILES for CellGemma prompts "
            "(silent Kekulized fallback is disabled). Install with: pip install 'rdkit>=2024.3.1'"
        ) from exc
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    return str(Chem.MolToSmiles(mol, canonical=True))


def format_drug_perturbation(
    drug_name: str,
    smiles: str,
    concentration_um: float,
    canonicalize: bool = True,
) -> str:
    """Format a small-molecule perturbation block matching CellGemma README Best Practice #4."""
    smi = canonicalize_smiles(smiles) if canonicalize else smiles.strip()
    if not smi:
        raise ValueError("Drug SMILES must not be empty.")
    conc_str = f"{concentration_um:g}"
    return (
        f"Drug name: {drug_name.strip()}\n"
        f"Drug SMILES: {smi}\n"
        f"Concentration: {conc_str} uM"
    )


def format_drug_combination(
    drugs: Sequence[tuple[str, str, float]],
    canonicalize: bool = True,
) -> str:
    """Format a multi-drug combination by concatenating full drug blocks separated by newlines."""
    if not drugs:
        raise ValueError("At least one drug must be provided.")
    blocks = [
        format_drug_perturbation(name, smi, conc, canonicalize=canonicalize)
        for name, smi, conc in drugs
    ]
    return "\n".join(blocks)


def format_genetic_perturbation(
    gene_symbol: str,
    kg_sentences: Mapping[str, str],
    mode: str = "knockdown",
) -> str:
    """Format a genetic knockdown or activation perturbation using `kg_sentences.json`."""
    sym = gene_symbol.strip().upper()
    if sym not in kg_sentences:
        raise KeyError(
            f"Gene symbol {sym!r} is absent from kg_sentences.json (19,881 protein-coding HGNC vocabulary)."
        )
    kg_text = kg_sentences[sym].strip()
    if mode == "knockdown":
        return f"Gene knockdown: {kg_text}"
    if mode == "activation":
        return f"Gene activation: {kg_text}"
    raise ValueError(f"Unsupported genetic perturbation mode: {mode!r} (use 'knockdown' or 'activation').")


def format_cytokine_perturbation(
    cytokine_symbol: str,
    kg_sentences: Mapping[str, str],
) -> str:
    """Format a cytokine stimulation matching CellGemma README Best Practice #4."""
    sym = cytokine_symbol.strip().upper()
    if sym not in kg_sentences:
        raise KeyError(f"Cytokine symbol {sym!r} is absent from kg_sentences.json.")
    return f"{sym}\n{kg_sentences[sym].strip()}"


def format_clinical_perturbation(regimen_text: str) -> str:
    """Format a plain-text clinical regimen matching CellGemma Table A.1 conventions."""
    cleaned = regimen_text.strip()
    if not cleaned:
        raise ValueError("Clinical regimen text must not be empty.")
    return cleaned


def top_k_gene_sentence(
    expression: Sequence[float] | np.ndarray,
    genes: Sequence[str],
    k: int = 1000,
) -> str:
    """Rank strictly positive (`> 0`) expressed genes highest-first into a space-joined sentence."""
    vec = np.asarray(expression, dtype=np.float32)
    if vec.ndim != 1 or vec.shape[0] != len(genes):
        raise ValueError(
            f"Expression vector length {vec.shape} does not match genes length {len(genes)}."
        )
    # Stable descending sort so ties break deterministically by gene order
    order = np.argsort(-vec, kind="mergesort")
    ranked = [genes[int(i)].upper() for i in order if vec[int(i)] > 0.0][:k]
    return " ".join(ranked)


def build_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: Sequence[float] | np.ndarray,
    baseline_expr: Sequence[float] | np.ndarray | None = None,
    prior_mode: str = "mean_global",
    top_k: int = 1000,
) -> str:
    """Build an exact Table M.2 CellGemma prompt without conversational wrappers."""
    if prior_mode not in PREAMBLES:
        raise ValueError(
            f"Unsupported prior_mode {prior_mode!r}. Expected one of {sorted(PREAMBLES)}."
        )
    preamble = PREAMBLES[prior_mode]
    prior_label = PRIOR_LABELS[prior_mode]
    source_sentence = top_k_gene_sentence(ctrl_expr, genes, k=top_k)

    if prior_label is None:
        return (
            f"{preamble}\n\n"
            f"{perturbation_text.strip()}\n\n"
            f"Source: {source_sentence}\n"
            "Target: "
        )

    if baseline_expr is None:
        raise ValueError(f"baseline_expr is required for prior_mode={prior_mode!r}.")
    prior_sentence = top_k_gene_sentence(baseline_expr, genes, k=top_k)
    return (
        f"{preamble}\n\n"
        f"{perturbation_text.strip()}\n\n"
        f"Source: {source_sentence}\n\n"
        f"{prior_label}: {prior_sentence}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Wrap raw CellGemma prompt in exact Gemma 4 turn tokens (for `add_special_tokens=False`)."""
    if prompt.startswith("<bos>"):
        raise ValueError("Prompt already begins with '<bos>'; avoid double-wrapping.")
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def tokenize_for_cellgemma(
    tokenizer: Any,
    prompt: str,
    return_tensors: str | None = "pt",
) -> Any:
    """Wrap and tokenize a CellGemma prompt enforcing `add_special_tokens=False` (no double `<bos>`)."""
    wrapped = wrap_gemma4_turn(prompt)
    kwargs: dict[str, Any] = {"add_special_tokens": False}
    if return_tensors is not None:
        kwargs["return_tensors"] = return_tensors
    encoded = tokenizer(wrapped, **kwargs)
    input_ids = encoded["input_ids"]
    first_seq = input_ids[0] if hasattr(input_ids[0], "__len__") else input_ids
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and len(first_seq) >= 2:
        if int(first_seq[0]) == int(bos_id) and int(first_seq[1]) == int(bos_id):
            raise AssertionError(
                f"Detected double <bos> token (id={bos_id}) in tokenized CellGemma prompt!"
            )
    return encoded
