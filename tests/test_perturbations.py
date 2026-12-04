"""Unit tests for Tier 2 SMILES registry, RDKit Morgan fingerprints, UniProt & ESM-2 caching."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from cellgemma_lusc.features.perturbations import (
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


def test_tier2_smiles_and_genetic_registries_complete():
    expected_drugs = {
        "Palbociclib",
        "BLU9931",
        "Carfilzomib",
        "Actinomycin D",
        "Cisplatin",
        "Vorinostat",
        "MYCi975",
        "TMP195",
        "Trametinib",
        "Sapanisertib",
        "EIPA",
        "RMC-6291",
        "CDDO-Me",
        "GSK3368712",
    }
    assert expected_drugs <= set(TIER2_DRUG_SMILES.keys())
    for name, smi in TIER2_DRUG_SMILES.items():
        assert isinstance(smi, str) and len(smi) >= 5, f"Invalid SMILES for {name}"

    # Verify aliases and combo resolution
    canon, smis = resolve_drug_smiles("Bardoxolone methyl")
    assert canon == "CDDO-Me"
    assert smis == [TIER2_DRUG_SMILES["CDDO-Me"]]

    canon_saha, _ = resolve_drug_smiles("SAHA")
    assert canon_saha == "Vorinostat"

    canon_combo, combo_smis = resolve_drug_smiles("MYCi975 + TMP195")
    assert canon_combo == "MYCi975 + TMP195"
    assert len(combo_smis) == 2
    assert len(TIER2_DRUG_COMBOS) == 3

    expected_targets = {"NFE2L2", "GOLIM4", "PPM1G", "BIRC6", "CREB3L1", "SERPINB5", "IFNG"}
    assert set(TIER2_GENETIC_TARGETS.keys()) == expected_targets


def test_morgan_fingerprint_missing_rdkit_error_and_mocked_cache(tmp_path: Path):
    # Verify clean ImportError message when rdkit is absent
    with patch.dict("sys.modules", {"rdkit": None}):
        with pytest.raises(ImportError, match="RDKit is required"):
            compute_morgan_fingerprint(TIER2_DRUG_SMILES["Vorinostat"])

    # Verify deterministic fingerprint computation, combo averaging, and atomic .npz caching
    def _fake_fp(smiles: str, *, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
        vec = np.zeros(n_bits, dtype=np.float32)
        idx = abs(hash(smiles)) % n_bits
        vec[idx] = 1.0
        return vec

    cache_path = tmp_path / "tier2_drug_fp.npz"
    with patch("cellgemma_lusc.features.perturbations.compute_morgan_fingerprint", side_effect=_fake_fp):
        res = build_tier2_drug_fingerprints(
            drug_names=["MYCi975", "TMP195", "MYCi975 + TMP195", "CDDO-Me"],
            n_bits=2048,
            cache_path=cache_path,
        )
    assert res["fingerprints"].shape == (4, 2048)
    expected_combo = 0.5 * (res["fingerprints"][0] + res["fingerprints"][1])
    assert np.allclose(res["fingerprints"][2], expected_combo)

    reloaded = load_cached_fingerprints(cache_path)
    assert reloaded["drug_names"] == ["MYCi975", "TMP195", "MYCi975 + TMP195", "CDDO-Me"]
    assert np.allclose(reloaded["fingerprints"], res["fingerprints"])


def test_uniprot_cache_and_esm2_sliding_window_embeddings(tmp_path: Path):
    # Pre-populate local FASTA cache so fetch_uniprot_canonical_sequence runs 100% offline
    seq_dir = tmp_path / "uniprot"
    seq_dir.mkdir()
    (seq_dir / "NFE2L2_Q16236.fasta").write_text(">sp|Q16236|NF2L2_HUMAN\nMMDLELPPPGLPSQQDMDL\n", encoding="utf-8")
    acc, seq = fetch_uniprot_canonical_sequence("NFE2L2", cache_dir=seq_dir)
    assert acc == "Q16236"
    assert seq == "MMDLELPPPGLPSQQDMDL"

    # Inject lightweight deterministic PyTorch tokenizer/model to test BOS/EOS stripping & sliding windows
    embed_dim = 16

    def _dummy_tokenizer(window: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 1024):
        # BOS + residue tokens + EOS
        ids = [0] + [1 + (ord(ch) % 20) for ch in window[: max_length - 2]] + [2]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    class _DummyESM2:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids: torch.Tensor):
            # Constant per-residue feature equal to token_id, with huge sentinel on BOS/EOS
            feats = input_ids.float().unsqueeze(-1).repeat(1, 1, embed_dim)
            feats[:, 0, :] = 9999.0  # BOS sentinel (must be stripped!)
            feats[:, -1, :] = -9999.0  # EOS sentinel (must be stripped!)
            return SimpleNamespace(last_hidden_state=feats)

    emb_cache = tmp_path / "esm2_cache.npz"
    # Include a long BIRC6-like sequence (> max_length=100) to exercise sliding-window pooling
    seqs = {
        "IFNG": "M" * 20,
        "BIRC6": "A" * 150 + "C" * 150,
    }
    out = extract_esm2_embeddings(
        seqs,
        model_name="dummy/esm2",
        max_length=100,
        stride=50,
        device="cpu",
        cache_path=emb_cache,
        tokenizer=_dummy_tokenizer,
        model=_DummyESM2(),
    )
    assert out["embeddings"].shape == (2, embed_dim)
    assert out["gene_symbols"] == ["IFNG", "BIRC6"]
    assert out["seq_lengths"] == [20, 300]
    # BOS/EOS sentinels (+/-9999) were stripped cleanly
    assert np.all(np.abs(out["embeddings"]) < 50.0)

    reloaded = load_cached_embeddings(emb_cache)
    assert reloaded["gene_symbols"] == ["IFNG", "BIRC6"]
    assert np.allclose(reloaded["embeddings"], out["embeddings"])
