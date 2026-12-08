"""Unit tests for Table M.2 prompt builders and strict Gemma 4 turn wrapper."""

import numpy as np
import pytest

from cellgemma_lusc.prompts.builder import (
    PREAMBLES,
    build_prompt,
    canonicalize_smiles,
    format_clinical_perturbation,
    format_cytokine_perturbation,
    format_drug_combination,
    format_drug_perturbation,
    format_genetic_perturbation,
    require_rdkit,
    tokenize_for_cellgemma,
    top_k_gene_sentence,
    wrap_gemma4_turn,
)


class _DummyTokenizer:
    bos_token_id = 2

    def __init__(self, inject_double_bos: bool = False):
        self.inject_double_bos = inject_double_bos
        self.last_add_special_tokens = None

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        self.last_add_special_tokens = add_special_tokens
        ids = [2, 10, 20, 30]
        if self.inject_double_bos:
            ids = [2, 2, 10, 20]
        return {"input_ids": [ids] if return_tensors else ids}


def test_top_k_gene_sentence_filters_zeros_and_sorts_descending():
    genes = ["tp53", "sox2", "nfe2l2", "egfr", "myc"]
    expr = np.array([0.0, 2.5, 5.1, 0.0, 1.2], dtype=np.float32)
    assert top_k_gene_sentence(expr, genes, k=10) == "NFE2L2 SOX2 MYC"
    assert top_k_gene_sentence(expr, genes, k=2) == "NFE2L2 SOX2"


@pytest.mark.parametrize(
    "prior_mode,expected_label",
    [
        ("mean_global", "Mean Global prediction:"),
        ("mean_cell_line", "Mean Cell Line prediction:"),
        ("mean_perturbation", "Mean Perturbation prediction:"),
        ("unconditioned", None),
    ],
)
def test_build_prompt_all_table_m2_modes(prior_mode, expected_label):
    genes = ["SOX2", "NFE2L2", "KEAP1"]
    ctrl = np.array([3.0, 1.0, 0.0], dtype=np.float32)
    base = np.array([2.0, 4.0, 0.5], dtype=np.float32)
    pert = format_drug_perturbation("Cisplatin", "N.N.[Cl-].[Cl-].[Pt+2]", 2.0, canonicalize=False)

    prompt = build_prompt(
        perturbation_text=pert,
        genes=genes,
        ctrl_expr=ctrl,
        baseline_expr=None if prior_mode == "unconditioned" else base,
        prior_mode=prior_mode,
        top_k=1000,
    )
    assert prompt.startswith(PREAMBLES[prior_mode])
    assert "Source: SOX2 NFE2L2" in prompt
    assert prompt.endswith("Target: ")
    if expected_label is None:
        assert "Mean " not in prompt
    else:
        assert f"{expected_label} NFE2L2 SOX2 KEAP1" in prompt


def test_perturbation_formatters():
    kg = {"NFE2L2": "NFE2L2 functional KEAP1\n", "IFNG": "IFNG functional IFNGR1\n"}
    assert format_genetic_perturbation("nfe2l2", kg, mode="knockdown") == (
        "Gene knockdown: NFE2L2 functional KEAP1"
    )
    assert format_genetic_perturbation("NFE2L2", kg, mode="activation") == (
        "Gene activation: NFE2L2 functional KEAP1"
    )
    assert format_cytokine_perturbation("IFNG", kg) == "IFNG\nIFNG functional IFNGR1"
    assert format_clinical_perturbation("  Neoadjuvant nivolumab  ") == "Neoadjuvant nivolumab"

    combo = format_drug_combination(
        [("BLU9931", "CCO", 1.0), ("Palbociclib", "CCN", 1.0)], canonicalize=False
    )
    assert combo.count("Drug name:") == 2
    assert "Concentration: 1 uM" in combo


def test_gemma4_wrapper_and_no_double_bos():
    wrapped = wrap_gemma4_turn("Source: TP53\nTarget: ")
    assert wrapped == "<bos><|turn>user\nSource: TP53\nTarget: <turn|>\n<|turn>model\n"
    with pytest.raises(ValueError, match="already begins"):
        wrap_gemma4_turn(wrapped)

    tok_ok = _DummyTokenizer(inject_double_bos=False)
    tokenize_for_cellgemma(tok_ok, "Source: TP53\nTarget: ", return_tensors=None)
    assert tok_ok.last_add_special_tokens is False

    tok_bad = _DummyTokenizer(inject_double_bos=True)
    with pytest.raises(AssertionError, match="double <bos>"):
        tokenize_for_cellgemma(tok_bad, "Source: TP53\nTarget: ", return_tensors=None)


def test_canonicalize_smiles_enforces_rdkit_and_canonicalizes_kekulized(monkeypatch: pytest.MonkeyPatch):
    ver = require_rdkit()
    assert isinstance(ver, str) and len(ver) > 0

    # Kekulized Vorinostat & Panobinostat SMILES must canonicalize to aromatic RDKit SMILES
    raw_vor = "C1=CC=C(C=C1)NC(=O)CCCCCCC(=O)NO"
    can_vor = canonicalize_smiles(raw_vor)
    assert can_vor != raw_vor
    assert "c1ccccc1" in can_vor
    assert canonicalize_smiles(can_vor) == can_vor  # idempotent

    with pytest.raises(ValueError, match="Invalid SMILES"):
        canonicalize_smiles("not_a_valid_smiles_###")

    # Missing rdkit MUST fail loudly by default (zero silent Kekulized fallback!)
    import builtins

    real_import = builtins.__import__

    def _block_rdkit(name, *args, **kwargs):
        if name == "rdkit" or name.startswith("rdkit."):
            raise ImportError("simulated missing rdkit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_rdkit)
    with pytest.raises(RuntimeError, match="rdkit>=2024.3.1 is required"):
        require_rdkit()
    with pytest.raises(RuntimeError, match="rdkit>=2024.3.1 is required"):
        canonicalize_smiles(raw_vor)
    assert canonicalize_smiles(raw_vor, allow_fallback=True) == raw_vor

