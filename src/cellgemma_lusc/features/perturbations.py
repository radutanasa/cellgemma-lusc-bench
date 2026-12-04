"""Baseline perturbation feature precomputation for Tier 2 LUSC drugs and genetic targets.

Provides:
- Canonical PubChem/ChEMBL-verified SMILES registry for all Tier 2 drugs & combinations
- RDKit Morgan ECFP4 (2048-bit default) fingerprint builder with clean optional-dep handling
- UniProt human canonical sequence registry/fetcher for all 7 Tier 2 genetic/cytokine targets
- ESM-2 protein embedding extractor (`facebook/esm2_t36_3B_UR50D` default) with sliding-window
  mean-pooling for long proteins (e.g. BIRC6 at 4,857 aa) and atomic `.npz` caching
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_ESM2_MODEL = "facebook/esm2_t36_3B_UR50D"
DEFAULT_USER_AGENT = "cellgemma-lusc-bench/0.1 (non-browser; UniProt-REST)"

# Live-verified PubChem / ChEMBL canonical SMILES for all 14 Tier 2 LUSC small molecules
TIER2_DRUG_SMILES: dict[str, str] = {
    "Palbociclib": "CC1=C(C(=O)N(C2=NC(=NC=C12)NC3=NC=C(C=C3)N4CCNCC4)C5CCCC5)C(=O)C",
    "BLU9931": "CC1=C(C(=CC=C1)NC(=O)C=C)NC2=NC=C3C=C(C=CC3=N2)C4=C(C(=CC(=C4Cl)OC)OC)Cl",
    "Carfilzomib": "CC(C)CC(C(=O)C1(CO1)C)NC(=O)C(CC2=CC=CC=C2)NC(=O)C(CC(C)C)NC(=O)C(CCC3=CC=CC=C3)NC(=O)CN4CCOCC4",
    "Actinomycin D": "CC1C(C(=O)NC(C(=O)N2CCCC2C(=O)N(CC(=O)N(C(C(=O)O1)C(C)C)C)C)C(C)C)NC(=O)C3=C4C(=C(C=C3)C)OC5=C(C(=O)C(=C(C5=N4)C(=O)NC6C(OC(=O)C(N(C(=O)CN(C(=O)C7CCCN7C(=O)C(NC6=O)C(C)C)C)C)C(C)C)C)N)C",
    "Cisplatin": "N.N.Cl[Pt]Cl",
    "Vorinostat": "C1=CC=C(C=C1)NC(=O)CCCCCCC(=O)NO",
    "MYCi975": "CN1C(=CC(=N1)C(F)(F)F)C2=C(C(=C(C=C2)OCC3=CC=C(C=C3)Cl)C4=CC(=C(C=C4)Cl)C(F)(F)F)O",
    "TMP195": "CC(C)(CNC(=O)C1=CC=CC(=C1)C2=NOC(=N2)C(F)(F)F)C3=COC(=N3)C4=CC=CC=C4",
    "Trametinib": "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5",
    "Sapanisertib": "CC(C)N1C2=NC=NC(=C2C(=N1)C3=CC4=C(C=C3)OC(=N4)N)N",
    "EIPA": "CCN(C1=NC(=C(N=C1Cl)C(=O)N=C(N)N)N)C(C)C",
    "RMC-6291": "CCN1C2=C3C=C(C=C2)N4CCOC(C4)CC(C(=O)N5CCCC(N5)C(=O)OCC(CC3=C1C6=C(N=CC=C6)C(C)OC)(C)C)NC(=O)C(C(C)C)N(C)C(=O)C7(CCN(CC7)C(=O)C#CC(C)(C)N(C)C)F",
    "CDDO-Me": "CC1(CCC2(CCC3(C(C2C1)C(=O)C=C4C3(CCC5C4(C=C(C(=O)C5(C)C)C#N)C)C)C)C(=O)OC)C",
    "GSK3368712": "CNCCN(C)Cc1c[nH]nc1C1CCC2(CC1)CC(C)(C)CO2",
}

# Case-insensitive aliases mapped to canonical TIER2_DRUG_SMILES keys
TIER2_DRUG_ALIASES: dict[str, str] = {
    "saha": "Vorinostat",
    "vorinostat (saha)": "Vorinostat",
    "tak-228": "Sapanisertib",
    "sapanisertib (tak-228)": "Sapanisertib",
    "bardoxolone methyl": "CDDO-Me",
    "cddo-me (bardoxolone methyl)": "CDDO-Me",
    "cddo": "CDDO-Me",
    "dactinomycin": "Actinomycin D",
    "elironrasib": "RMC-6291",
    "gsk712": "GSK3368712",
    "gsk-3368712": "GSK3368712",
}

# Multi-drug combinations audited in Tier 2
TIER2_DRUG_COMBOS: dict[str, tuple[str, ...]] = {
    "BLU9931 + Palbociclib": ("BLU9931", "Palbociclib"),
    "MYCi975 + TMP195": ("MYCi975", "TMP195"),
    "Sapanisertib + EIPA": ("Sapanisertib", "EIPA"),
}

# Live-verified UniProtKB Swiss-Prot canonical human accessions for all 7 Tier 2 genetic/cytokine targets
TIER2_GENETIC_TARGETS: dict[str, str] = {
    "NFE2L2": "Q16236",
    "GOLIM4": "O00461",
    "PPM1G": "O15355",
    "BIRC6": "Q9NR09",
    "CREB3L1": "Q96BA8",
    "SERPINB5": "P36952",
    "IFNG": "P01579",
}


def resolve_drug_smiles(drug_name: str) -> tuple[str, list[str]]:
    """Resolve a drug name, alias, or `A + B` combo string to `(canonical_name, [smiles, ...])`."""
    cleaned = str(drug_name).strip()
    if not cleaned:
        raise ValueError("Drug name must not be empty.")

    if cleaned in TIER2_DRUG_COMBOS:
        components = TIER2_DRUG_COMBOS[cleaned]
        return cleaned, [TIER2_DRUG_SMILES[c] for c in components]

    if " + " in cleaned:
        parts = [p.strip() for p in cleaned.split(" + ") if p.strip()]
        resolved_names: list[str] = []
        resolved_smiles: list[str] = []
        for part in parts:
            cname, smis = resolve_drug_smiles(part)
            resolved_names.append(cname)
            resolved_smiles.extend(smis)
        return " + ".join(resolved_names), resolved_smiles

    # Exact case-insensitive lookup against canonical keys and aliases
    key_lower = cleaned.lower()
    for canon in TIER2_DRUG_SMILES:
        if canon.lower() == key_lower:
            return canon, [TIER2_DRUG_SMILES[canon]]
    if key_lower in TIER2_DRUG_ALIASES:
        canon = TIER2_DRUG_ALIASES[key_lower]
        return canon, [TIER2_DRUG_SMILES[canon]]

    raise KeyError(
        f"Unknown Tier 2 drug {drug_name!r}. Known drugs: {sorted(TIER2_DRUG_SMILES)} "
        f"and combos: {sorted(TIER2_DRUG_COMBOS)}."
    )


def compute_morgan_fingerprint(
    smiles: str,
    *,
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Compute an RDKit Morgan ECFP fingerprint (`float32` array of length `n_bits`).

    Raises a clear `ImportError` with installation instructions when `rdkit` is unavailable.
    """
    try:
        from rdkit import Chem  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "RDKit is required to compute Morgan ECFP4 fingerprints. "
            "Install it with `pip install -e '.[features]'` or `pip install rdkit`."
        ) from exc

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")

    try:
        from rdkit.Chem import rdFingerprintGenerator  # type: ignore[import-not-found]

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fp = gen.GetFingerprintAsNumPy(mol)
        return np.asarray(fp, dtype=np.float32)
    except Exception:
        from rdkit.Chem import AllChem, DataStructs  # type: ignore[import-not-found]

        bitvect = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bitvect, arr)
        return arr


def _atomic_save_npz(path: str | Path, arrays: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), suffix=".npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp_name, **arrays)
        os.replace(tmp_name, out_path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
    return out_path


def build_tier2_drug_fingerprints(
    drug_names: Sequence[str] | None = None,
    *,
    include_combos: bool = True,
    radius: int = 2,
    n_bits: int = 2048,
    cache_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Compute and optionally atomically cache Morgan ECFP4 fingerprints for Tier 2 drugs & combos.

    For drug combinations (`A + B`), component fingerprints are averaged elementwise.
    """
    if cache_path is not None and not force and Path(cache_path).is_file():
        return load_cached_fingerprints(cache_path)

    if drug_names is None:
        names = list(TIER2_DRUG_SMILES.keys())
        if include_combos:
            names.extend(TIER2_DRUG_COMBOS.keys())
    else:
        names = list(drug_names)

    canonical_names: list[str] = []
    smiles_list: list[str] = []
    vectors: list[np.ndarray] = []

    for name in names:
        canon, smis = resolve_drug_smiles(name)
        comp_fps = [compute_morgan_fingerprint(s, radius=radius, n_bits=n_bits) for s in smis]
        fp_vec = np.mean(np.stack(comp_fps, axis=0), axis=0).astype(np.float32)
        canonical_names.append(canon)
        smiles_list.append(" . ".join(smis))
        vectors.append(fp_vec)

    matrix = (
        np.stack(vectors, axis=0).astype(np.float32)
        if vectors
        else np.zeros((0, n_bits), dtype=np.float32)
    )
    meta = {
        "drug_names": canonical_names,
        "smiles": smiles_list,
        "radius": int(radius),
        "n_bits": int(n_bits),
    }

    if cache_path is not None:
        _atomic_save_npz(
            cache_path,
            {
                "fingerprints": matrix,
                "metadata_json": np.array(json.dumps(meta)),
            },
        )
    return {"fingerprints": matrix, **meta}


def load_cached_fingerprints(path: str | Path) -> dict[str, Any]:
    """Load cached Morgan fingerprints from an `.npz` file."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        return {
            "fingerprints": np.asarray(data["fingerprints"], dtype=np.float32),
            "drug_names": list(meta["drug_names"]),
            "smiles": list(meta["smiles"]),
            "radius": int(meta["radius"]),
            "n_bits": int(meta["n_bits"]),
        }


def fetch_uniprot_canonical_sequence(
    gene_symbol: str,
    *,
    accession: str | None = None,
    cache_dir: str | Path | None = None,
    timeout: float = 20.0,
    retries: int = 3,
) -> tuple[str, str]:
    """Fetch (with atomic local FASTA caching) the canonical UniProt human protein sequence.

    Returns `(uniprot_accession, amino_acid_sequence)`.
    """
    sym = str(gene_symbol).strip().upper()
    acc = accession or TIER2_GENETIC_TARGETS.get(sym)
    if not acc:
        raise KeyError(
            f"No UniProt accession registered for {sym!r}. "
            f"Known Tier 2 targets: {sorted(TIER2_GENETIC_TARGETS)}."
        )

    cache_file: Path | None = None
    if cache_dir is not None:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_file = cache_root / f"{sym}_{acc}.fasta"
        if cache_file.is_file():
            lines = [ln.strip() for ln in cache_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            seq = "".join(ln for ln in lines if not ln.startswith(">"))
            if seq:
                return acc, seq

    url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
    last_err: Exception | None = None
    fasta_text = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                fasta_text = resp.read().decode("utf-8")
            break
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
    else:
        raise RuntimeError(f"Failed to fetch UniProt FASTA for {sym} ({acc}): {last_err}") from last_err

    lines = [ln.strip() for ln in fasta_text.splitlines() if ln.strip()]
    seq = "".join(ln for ln in lines if not ln.startswith(">"))
    if not seq:
        raise ValueError(f"Empty UniProt FASTA sequence received for {sym} ({acc}).")

    if cache_file is not None:
        fd, tmp_name = tempfile.mkstemp(dir=str(cache_file.parent), suffix=".fasta")
        os.close(fd)
        try:
            Path(tmp_name).write_text(fasta_text, encoding="utf-8")
            os.replace(tmp_name, cache_file)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)

    return acc, seq


def _chunk_sequence(seq: str, max_length: int = 1022, stride: int = 512) -> list[str]:
    """Split sequences exceeding ESM-2's residue limit (e.g. BIRC6 at 4,857 aa) into overlapping windows."""
    if len(seq) <= max_length:
        return [seq]
    chunks: list[str] = []
    start = 0
    while start < len(seq):
        end = min(start + max_length, len(seq))
        chunks.append(seq[start:end])
        if end == len(seq):
            break
        start += stride
    return chunks


def extract_esm2_embeddings(
    sequences: Mapping[str, str],
    *,
    model_name: str = DEFAULT_ESM2_MODEL,
    max_length: int = 1022,
    stride: int = 512,
    device: str | None = None,
    cache_path: str | Path | None = None,
    force: bool = False,
    tokenizer: Any | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    """Compute residue-mean-pooled ESM-2 embeddings for protein sequences with atomic `.npz` caching.

    Supports dependency-injected `tokenizer`/`model` for fast unit tests, and handles proteins
    longer than `max_length` (such as `BIRC6` = 4,857 aa) via length-weighted sliding-window pooling.
    """
    if cache_path is not None and not force and Path(cache_path).is_file():
        return load_cached_embeddings(cache_path)

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for ESM-2 embedding extraction. "
            "Install with `pip install -e '.[features]'`."
        ) from exc

    if tokenizer is None or model is None:
        try:
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "transformers is required to load ESM-2 models. "
                "Install with `pip install -e '.[features]'`."
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if hasattr(model, "to"):
        model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()

    gene_symbols = [str(k).strip().upper() for k in sequences.keys()]
    seq_lengths: list[int] = []
    emb_list: list[np.ndarray] = []

    with torch.no_grad():
        for raw_key, sym in zip(sequences.keys(), gene_symbols):
            seq = str(sequences[raw_key]).strip().upper()
            if not seq:
                raise ValueError(f"Empty amino acid sequence for gene {sym!r}.")
            seq_lengths.append(len(seq))
            windows = _chunk_sequence(seq, max_length=max_length, stride=stride)

            window_vecs: list[np.ndarray] = []
            window_weights: list[float] = []
            for win in windows:
                enc = tokenizer(win, return_tensors="pt", truncation=True, max_length=max_length + 2)
                enc = {k: v.to(device) if hasattr(v, "to") else v for k, v in enc.items()}
                outputs = model(**enc)
                hidden = outputs.last_hidden_state[0]  # (seq_len_with_specials, dim)
                if hidden.shape[0] >= 3:
                    # Exclude BOS (index 0) and EOS (index -1) special tokens
                    residue_repr = hidden[1:-1]
                else:
                    residue_repr = hidden
                mean_vec = residue_repr.mean(dim=0).detach().cpu().float().numpy()
                window_vecs.append(mean_vec)
                window_weights.append(float(len(win)))

            weights = np.asarray(window_weights, dtype=np.float64)
            weights /= weights.sum()
            pooled = np.average(np.stack(window_vecs, axis=0), axis=0, weights=weights).astype(
                np.float32
            )
            emb_list.append(pooled)

    matrix = np.stack(emb_list, axis=0).astype(np.float32) if emb_list else np.zeros((0, 0), dtype=np.float32)
    meta = {
        "gene_symbols": gene_symbols,
        "seq_lengths": seq_lengths,
        "model_name": model_name,
        "embedding_dim": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
    }

    if cache_path is not None:
        _atomic_save_npz(
            cache_path,
            {
                "embeddings": matrix,
                "metadata_json": np.array(json.dumps(meta)),
            },
        )
    return {"embeddings": matrix, **meta}


def load_cached_embeddings(path: str | Path) -> dict[str, Any]:
    """Load cached ESM-2 protein embeddings from an `.npz` file."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        return {
            "embeddings": np.asarray(data["embeddings"], dtype=np.float32),
            "gene_symbols": list(meta["gene_symbols"]),
            "seq_lengths": list(meta["seq_lengths"]),
            "model_name": str(meta["model_name"]),
            "embedding_dim": int(meta["embedding_dim"]),
        }
