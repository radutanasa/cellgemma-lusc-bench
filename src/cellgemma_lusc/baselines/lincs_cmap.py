"""Baseline B5: LINCS CMap / L1000 Chemical Connectivity Baseline.

Predicts a drug (or drug combination) perturbation signature from an L1000 Level-5 reference
library (such as `GSE92742` `HCC15` or full pan-LINCS Level-5 signatures) using:
1. Exact compound match (canonical drug name, alias, or canonical SMILES), OR
2. Top-k (`k=5` default) Tanimoto Morgan-fingerprint chemical neighbor consensus signature
   (similarity-weighted average over top-k chemical neighbors).
For drug combinations (`A + B`), averages the predicted signatures of each component drug.
Gracefully supports RDKit Morgan fingerprints when installed and deterministic SMILES hashed
fallback fingerprints when offline without RDKit.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from cellgemma_lusc.baselines.residual_mlp import smiles_to_fingerprint
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle
from cellgemma_lusc.features.perturbations import resolve_drug_smiles

DEFAULT_CMAP_TOP_K = 5
DEFAULT_CMAP_FP_BITS = 2048


def tanimoto_similarity_batch(query_fp: np.ndarray, ref_fps: np.ndarray) -> np.ndarray:
    """Compute exact binary Tanimoto similarity between `query_fp` `(D,)` and `ref_fps` `(N, D)`."""
    q = (np.asarray(query_fp, dtype=np.float32).ravel() > 0.0).astype(np.float32)
    r = (np.asarray(ref_fps, dtype=np.float32) > 0.0).astype(np.float32)
    if r.ndim != 2 or r.shape[1] != q.shape[0]:
        raise ValueError(f"Fingerprint dimension mismatch: query {q.shape} vs ref {r.shape}.")
    if r.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    inter = r @ q
    union = np.sum(r, axis=1) + float(np.sum(q)) - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0.0, inter / union, 0.0)
    return sim.astype(np.float32)


def load_l1000_pert_smiles(pert_info_path: str | Path) -> dict[str, str]:
    """Load `pert_id` and `pert_iname` -> `canonical_smiles` map from GEO `pert_info.txt.gz`."""
    p = Path(pert_info_path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", errors="replace") as handle:
        df = pd.read_csv(handle, sep="\t", dtype=str, keep_default_na=False)

    col_lower = {c.lower(): c for c in df.columns}
    smi_col = col_lower.get("canonical_smiles") or col_lower.get("smiles")
    id_col = col_lower.get("pert_id")
    name_col = col_lower.get("pert_iname") or col_lower.get("cmap_name")
    if smi_col is None:
        raise KeyError(f"pert_info missing SMILES column: {list(df.columns)}")

    lookup: dict[str, str] = {}
    for _, row in df.iterrows():
        smi = str(row[smi_col]).strip()
        if not smi or smi.lower() in ("-666", "restricted", "nan", "none"):
            continue
        if id_col and str(row[id_col]).strip():
            lookup[str(row[id_col]).strip().lower()] = smi
        if name_col and str(row[name_col]).strip():
            lookup[str(row[name_col]).strip().lower()] = smi
    return lookup


@dataclass
class CMapPredictionRecord:
    """Single drug / combo prediction with full provenance metadata."""

    query_name: str
    pred_delta: np.ndarray  # (G,) float32
    match_type: str  # 'exact_name', 'exact_smiles', 'tanimoto_top_k', 'combo', 'fallback_mean'
    mean_tanimoto: float
    neighbor_compounds: list[str]


class LINCSCMapBaseline:
    """LINCS CMap / L1000 exact-match + top-k Tanimoto chemical neighbor consensus baseline."""

    def __init__(
        self,
        *,
        genes: Sequence[str],
        compound_names: Sequence[str],
        signatures: np.ndarray,
        smiles: Sequence[str] | None = None,
        fingerprints: np.ndarray | None = None,
        top_k: int = DEFAULT_CMAP_TOP_K,
        fp_bits: int = DEFAULT_CMAP_FP_BITS,
        weighted: bool = True,
        min_tanimoto: float = 0.0,
    ) -> None:
        sig_mat = np.asarray(signatures, dtype=np.float32)
        if sig_mat.ndim != 2:
            raise ValueError(f"signatures must be 2D (N_ref, G), got {sig_mat.shape}.")
        if len(compound_names) != sig_mat.shape[0]:
            raise ValueError("compound_names length must match signatures row count.")
        if len(genes) != sig_mat.shape[1]:
            raise ValueError("genes length must match signatures column count.")

        self.genes = [str(g).upper() for g in genes]
        self.compound_names = [str(c).strip() for c in compound_names]
        self.compound_names_lower = [c.lower() for c in self.compound_names]
        self.signatures = sig_mat
        self.top_k = max(1, int(top_k))
        self.fp_bits = int(fp_bits)
        self.weighted = bool(weighted)
        self.min_tanimoto = float(min_tanimoto)

        self.smiles = (
            [str(s).strip() for s in smiles]
            if smiles is not None
            else [""] * len(self.compound_names)
        )
        if fingerprints is not None:
            self.fingerprints = np.asarray(fingerprints, dtype=np.float32)
            self.fp_bits = int(self.fingerprints.shape[1])
            self.fp_backend = "provided"
        else:
            fps: list[np.ndarray] = []
            backends: set[str] = set()
            for smi in self.smiles:
                fp, b = smiles_to_fingerprint(smi, n_bits=self.fp_bits, radius=2)
                fps.append(fp)
                backends.add(b)
            self.fingerprints = (
                np.stack(fps, axis=0).astype(np.float32)
                if fps
                else np.zeros((0, self.fp_bits), dtype=np.float32)
            )
            self.fp_backend = "+".join(sorted(backends)) if backends else "empty"

        self.global_mean_ = (
            np.mean(self.signatures, axis=0).astype(np.float32)
            if self.signatures.shape[0] > 0
            else np.zeros(len(self.genes), dtype=np.float32)
        )

    @classmethod
    def from_l1000_hcc15_bundle(
        cls,
        bundle: L1000HCC15AuditBundle,
        *,
        smiles_lookup: Mapping[str, str] | None = None,
        top_k: int = DEFAULT_CMAP_TOP_K,
        fp_bits: int = DEFAULT_CMAP_FP_BITS,
        weighted: bool = True,
    ) -> LINCSCMapBaseline:
        """Construct a LINCS CMap baseline directly from a cached `L1000HCC15AuditBundle`."""
        if len(bundle.sig_ids) == 0 or bundle.modz_matrix.shape[0] == 0:
            raise ValueError(
                "Cannot construct LINCSCMapBaseline from an empty L1000HCC15AuditBundle "
                "(0 signatures). Rebuild tier2_l1000_hcc15_audit.npz via Notebook 03 Stage 3 "
                "or `scripts/run_tier2_geo_prep.py --stage l1000 --force`."
            )
        smi_map = (
            {str(k).strip().lower(): str(v).strip() for k, v in smiles_lookup.items()}
            if smiles_lookup is not None
            else {}
        )
        smiles_list: list[str] = []
        for pid, iname in zip(bundle.pert_ids, bundle.pert_inames):
            smi = smi_map.get(str(pid).strip().lower()) or smi_map.get(str(iname).strip().lower())
            if not smi:
                try:
                    _, resolved = resolve_drug_smiles(str(iname))
                    smi = resolved[0]
                except KeyError:
                    smi = ""
            smiles_list.append(smi)

        return cls(
            genes=bundle.genes,
            compound_names=bundle.pert_inames,
            signatures=bundle.modz_matrix,
            smiles=smiles_list,
            top_k=top_k,
            fp_bits=fp_bits,
            weighted=weighted,
        )

    def _predict_single(
        self,
        drug_name: str,
        smiles: str | None = None,
        *,
        exclude_indices: set[int] | None = None,
    ) -> CMapPredictionRecord:
        excl = exclude_indices or set()
        name_clean = str(drug_name).strip()
        name_low = name_clean.lower()
        smi_clean = (smiles or "").strip()

        if not smi_clean:
            try:
                _, smis = resolve_drug_smiles(name_clean)
                smi_clean = smis[0]
            except KeyError:
                smi_clean = ""

        # 1. Exact compound name match
        exact_name_idx = [
            i
            for i, cname in enumerate(self.compound_names_lower)
            if i not in excl and cname == name_low
        ]
        if exact_name_idx:
            vec = np.mean(self.signatures[exact_name_idx], axis=0).astype(np.float32)
            return CMapPredictionRecord(
                query_name=name_clean,
                pred_delta=vec,
                match_type="exact_name",
                mean_tanimoto=1.0,
                neighbor_compounds=[self.compound_names[i] for i in exact_name_idx[: self.top_k]],
            )

        # 2. Exact SMILES match
        if smi_clean:
            exact_smi_idx = [
                i for i, rs in enumerate(self.smiles) if i not in excl and rs and rs == smi_clean
            ]
            if exact_smi_idx:
                vec = np.mean(self.signatures[exact_smi_idx], axis=0).astype(np.float32)
                return CMapPredictionRecord(
                    query_name=name_clean,
                    pred_delta=vec,
                    match_type="exact_smiles",
                    mean_tanimoto=1.0,
                    neighbor_compounds=[self.compound_names[i] for i in exact_smi_idx[: self.top_k]],
                )

        # 3. Top-k Tanimoto chemical neighbor consensus
        if smi_clean and self.fingerprints.shape[0] > 0:
            q_fp, _ = smiles_to_fingerprint(smi_clean, n_bits=self.fp_bits, radius=2)
            sims = tanimoto_similarity_batch(q_fp, self.fingerprints)
            if excl:
                for i in excl:
                    if 0 <= i < sims.shape[0]:
                        sims[i] = -1.0
            valid_idx = np.where(sims > max(0.0, self.min_tanimoto))[0]
            if valid_idx.size > 0:
                order = valid_idx[np.argsort(-sims[valid_idx], kind="mergesort")]
                top_idx = order[: self.top_k]
                top_sims = sims[top_idx].astype(np.float64)
                if self.weighted and float(np.sum(top_sims)) > 0.0:
                    weights = top_sims / float(np.sum(top_sims))
                    vec = np.sum(self.signatures[top_idx] * weights[:, None], axis=0).astype(
                        np.float32
                    )
                else:
                    vec = np.mean(self.signatures[top_idx], axis=0).astype(np.float32)
                return CMapPredictionRecord(
                    query_name=name_clean,
                    pred_delta=vec,
                    match_type=f"tanimoto_top{len(top_idx)}",
                    mean_tanimoto=float(np.mean(top_sims)),
                    neighbor_compounds=[self.compound_names[int(i)] for i in top_idx],
                )

        # 4. Graceful fallback to reference library mean signature
        return CMapPredictionRecord(
            query_name=name_clean,
            pred_delta=self.global_mean_.copy(),
            match_type="fallback_mean",
            mean_tanimoto=0.0,
            neighbor_compounds=[],
        )

    def predict_query(
        self,
        perturbation_name: str,
        smiles: str | Sequence[str] | None = None,
        *,
        perturbation_type: str = "drug",
        exclude_self_compound: bool = False,
    ) -> CMapPredictionRecord:
        """Predict L1000 CMap signature for a single drug or `A + B` drug combination."""
        ptype = str(perturbation_type).strip().lower()
        name_clean = str(perturbation_name).strip()

        if ptype not in ("drug", "drug_combo"):
            return CMapPredictionRecord(
                query_name=name_clean,
                pred_delta=np.zeros(len(self.genes), dtype=np.float32),
                match_type="not_applicable_non_chemical",
                mean_tanimoto=float("nan"),
                neighbor_compounds=[],
            )

        if " + " in name_clean or ptype == "drug_combo":
            parts = [p.strip() for p in name_clean.split(" + ") if p.strip()]
            if isinstance(smiles, (list, tuple)):
                part_smis: list[str | None] = list(smiles) + [None] * max(0, len(parts) - len(smiles))
            else:
                part_smis = [None] * len(parts)
            comp_recs = [
                self._predict_single(
                    part,
                    smi,
                    exclude_indices=(
                        {
                            i
                            for i, c in enumerate(self.compound_names_lower)
                            if c == part.lower()
                        }
                        if exclude_self_compound
                        else None
                    ),
                )
                for part, smi in zip(parts, part_smis)
            ]
            avg_vec = np.mean(np.stack([r.pred_delta for r in comp_recs], axis=0), axis=0).astype(
                np.float32
            )
            neighbors = [n for r in comp_recs for n in r.neighbor_compounds]
            return CMapPredictionRecord(
                query_name=name_clean,
                pred_delta=avg_vec,
                match_type="combo_" + "+".join(r.match_type for r in comp_recs),
                mean_tanimoto=float(np.mean([r.mean_tanimoto for r in comp_recs])),
                neighbor_compounds=neighbors,
            )

        excl: set[int] | None = None
        if exclude_self_compound:
            excl = {i for i, c in enumerate(self.compound_names_lower) if c == name_clean.lower()}
        smi_str = smiles if isinstance(smiles, str) else None
        return self._predict_single(name_clean, smi_str, exclude_indices=excl)

    def predict_batch(
        self,
        perturbation_names: Sequence[str],
        *,
        smiles_list: Sequence[str | Sequence[str] | None] | None = None,
        perturbation_types: Sequence[str] | None = None,
        exclude_self_compound: bool = False,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Predict signatures for a batch of queries, returning `(matrix, metadata_rows)`."""
        n = len(perturbation_names)
        smis = list(smiles_list) if smiles_list is not None else [None] * n
        ptypes = list(perturbation_types) if perturbation_types is not None else ["drug"] * n

        vecs: list[np.ndarray] = []
        meta_rows: list[dict[str, Any]] = []
        for name, smi, pt in zip(perturbation_names, smis, ptypes):
            rec = self.predict_query(
                name,
                smiles=smi,
                perturbation_type=pt,
                exclude_self_compound=exclude_self_compound,
            )
            vecs.append(rec.pred_delta)
            meta_rows.append(
                {
                    "query_name": rec.query_name,
                    "match_type": rec.match_type,
                    "mean_tanimoto": rec.mean_tanimoto,
                    "neighbor_compounds": rec.neighbor_compounds,
                }
            )
        mat = (
            np.stack(vecs, axis=0).astype(np.float32)
            if vecs
            else np.zeros((0, len(self.genes)), dtype=np.float32)
        )
        return mat, meta_rows


_NON_CHEMICAL_STRATA: frozenset[str] = frozenset(
    {
        "genetic_kd_ko",
        "genetic_oe",
        "cytokine_exploratory",
        "bonus_unseen_lusc",
        "quarantined_audit_arm",
    }
)


def validate_b5_not_stale_zeros(
    per_contrast_rows: Sequence[Mapping[str, Any]],
    *,
    method_name: str = "B5_lincs_cmap",
    require_present: bool = False,
) -> None:
    """Fail loudly if `B5_lincs_cmap` rows are missing (when required) or degenerate all-zeros.

    Prevents stale `tier2_baselines_per_contrast.csv` caches produced from an empty 0-signature
    `tier2_l1000_hcc15_audit.npz` bundle—or partial interrupted globals missing B5—from silently
    polluting summary or paired-stats tables.
    """
    b5_rows = [r for r in per_contrast_rows if str(r.get("method")) == method_name]
    if not b5_rows:
        if require_present:
            raise ValueError(
                f"Expected {method_name!r} rows in evaluation results (L1000 bundle is present), "
                "but found 0 rows. Recompute Tier 2 baselines (Notebook 04 Cell 14 / "
                "scripts/run_tier2_baselines.py)."
            )
        return
    chem_rows = [r for r in b5_rows if str(r.get("stratum", "")) not in _NON_CHEMICAL_STRATA]
    if not chem_rows:
        return

    def _is_zero_row(row: Mapping[str, Any]) -> bool:
        r_val = float(row.get("pearson_delta", 0.0))
        d_val = float(row.get("top50_dir_match", 0.0))
        return np.isfinite(r_val) and np.isfinite(d_val) and abs(r_val) <= 1e-12 and abs(d_val) <= 1e-12

    if all(_is_zero_row(r) for r in chem_rows):
        raise RuntimeError(
            f"Detected degenerate all-zero {method_name!r} metrics across all {len(chem_rows)} "
            "chemical contrasts (pearson_delta==0 and top50_dir_match==0). "
            "This indicates a stale tier2_baselines_per_contrast.csv or an empty L1000 bundle. "
            "Rebuild tier2_l1000_hcc15_audit.npz (Notebook 03 Stage 3 / run_tier2_geo_prep.py "
            "--stage l1000) and recompute B1-B5 baselines (Notebook 04 Cell 14 / "
            "run_tier2_baselines.py)."
        )
