"""Tier 2 unseen-LUSC Table M.2 prompt construction, stratification, and scaling views.

Builds exact CellGemma Table M.2 prompts from `Tier2LUSCBundle` (`tier2_lusc_contrasts.npz` /
`tier2_lusc_manifest.csv`) across every audited Tier 2 modality:
- Single small molecules (`Drug name:` / canonical `Drug SMILES:` / `Concentration: <val> uM`)
- Drug combinations (`GSE192870`, `GSE279133`, `GSE292426`: two drug blocks separated by newline)
- Genetic knockdown / KO (`Gene knockdown: {kg_sentences[SYMBOL].strip()}`)
- Genetic OE / activation (`Gene activation: {kg_sentences[SYMBOL].strip()}`)
- Epithelial cytokine (`IFNG\\n{kg_sentences["IFNG"].strip()}`)
- Optional quarantined `GSE92742` (`HCC15`) L1000 audit slice (strictly isolated)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord, Tier2LUSCBundle
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle
from cellgemma_lusc.features.perturbations import resolve_drug_smiles
from cellgemma_lusc.prompts.builder import (
    build_prompt,
    format_cytokine_perturbation,
    format_drug_combination,
    format_drug_perturbation,
    format_genetic_perturbation,
)

# Canonical Paper #3 Tier 2 evaluation strata (strictly separating quarantined HCC15 L1000)
TIER2_EVAL_STRATA: tuple[str, ...] = (
    "in_vitro_chemical",
    "xenograft_chemical",
    "kras_g12c_calu1",
    "genetic_kd_ko",
    "genetic_oe",
    "cytokine_exploratory",
    "cross_line_prmt1",
    "bonus_unseen_lusc",
    "quarantined_audit_arm",
)

QUARANTINED_STRATUM = "quarantined_audit_arm"
EXPLORATORY_STRATA: frozenset[str] = frozenset({"cytokine_exploratory"})
BONUS_STRATA: frozenset[str] = frozenset({"bonus_unseen_lusc"})

# Drugs seen in Tahoe-100M (eligible for optional `mean_pert` prior evaluations)
TIER2_SEEN_TAHOE_DRUGS: frozenset[str] = frozenset(
    {"palbociclib", "trametinib", "sapanisertib"}
)

# Supported Stage 1 / Stage 2 input expression scaling views
VALID_SCALING_VIEWS: frozenset[str] = frozenset(
    {"raw_log2cpm", "log1p_cp10k", "tahoe_depth_S1543", "replogle_depth_S12142"}
)

# Prior mode alias normalization to builder.py keys
PRIOR_MODE_ALIASES: dict[str, str] = {
    "mean_global": "mean_global",
    "no_prior": "unconditioned",
    "unconditioned": "unconditioned",
    "mean_pert": "mean_perturbation",
    "mean_perturbation": "mean_perturbation",
    "mean_cell_line": "mean_cell_line",
}

_CONC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(nm|um|µm|μm|mm)", re.IGNORECASE)


def normalize_prior_mode(prior_mode: str) -> str:
    """Normalize user-facing prior aliases (`no_prior`, `mean_pert`) to `builder.py` keys."""
    key = str(prior_mode).strip().lower()
    if key not in PRIOR_MODE_ALIASES:
        raise ValueError(
            f"Unsupported prior_mode {prior_mode!r}. Expected one of {sorted(PRIOR_MODE_ALIASES)}."
        )
    return PRIOR_MODE_ALIASES[key]


def assign_tier2_eval_stratum(record: Tier2ContrastRecord) -> str:
    """Assign a standardized Paper #3 evaluation stratum to a `Tier2ContrastRecord`."""
    raw_stratum = str(record.stratum).strip().lower()
    acc = str(record.accession).strip().upper()
    ptype = str(record.perturbation_type).strip().lower()
    cell_line = str(record.cell_line).strip().lower()

    if raw_stratum in ("audit_arm_l1000_cross_assay", QUARANTINED_STRATUM) or acc == "GSE92742":
        return QUARANTINED_STRATUM
    if bool(record.bonus_unseen_lusc):
        return "bonus_unseen_lusc"
    if raw_stratum in ("audit_arm_cross_line_prmt1i", "cross_line_prmt1") or acc == "GSE162676":
        return "cross_line_prmt1"
    if raw_stratum in ("in_vivo_xenograft", "xenograft_chemical") or acc == "GSE292426":
        return "xenograft_chemical"
    if ptype == "cytokine" or raw_stratum == "core_in_vitro_exploratory_n1" or acc == "GSE150300":
        return "cytokine_exploratory"
    if ptype in ("gene_knockdown", "sirna", "shrna", "crispr", "genetic_kd", "genetic_ko"):
        return "genetic_kd_ko"
    if ptype in ("gene_activation", "oe", "genetic_oe"):
        return "genetic_oe"
    if raw_stratum == "calu1_2026_extension" or cell_line == "calu-1":
        return "kras_g12c_calu1"
    return "in_vitro_chemical"


def is_contrast_unseen_cell_line(record: Tier2ContrastRecord) -> bool:
    """Return True if the contrast is from a bona fide unseen LUSC cell line (not SW 900 / L1000)."""
    if assign_tier2_eval_stratum(record) == QUARANTINED_STRATUM:
        return False
    return str(record.cell_line).strip().upper() != "SW 900"


def parse_concentration_um_list(
    dose_text: str,
    n_components: int = 1,
    default_um: float = 1.0,
) -> tuple[list[float], bool]:
    """Parse one or more micromolar (`uM`) concentrations from a Tier 2 manifest dose string.

    Converts `nM` -> `uM` (`* 1e-3`) and `mM` -> `uM` (`* 1e3`). When a contrast reports a
    non-molar dose (e.g. `IC50`, `1 mg/kg in vivo`, `n/a`), fills `default_um` and returns
    `imputed=True` so small-molecule blocks still obey CellGemma's strict Table M.2 schema.
    """
    text = str(dose_text or "").strip()
    matches = _CONC_RE.findall(text)
    parsed: list[float] = []
    for val_str, unit in matches:
        val = float(val_str)
        u = unit.lower()
        if u == "nm":
            val *= 1e-3
        elif u == "mm":
            val *= 1e3
        parsed.append(val)

    if len(parsed) >= n_components:
        return parsed[:n_components], False
    if len(parsed) == 1 and n_components > 1:
        return [parsed[0]] * n_components, True
    return [float(default_um)] * n_components, True


def compute_ctrl_expression_view(
    record: Tier2ContrastRecord,
    view: str = "raw_log2cpm",
) -> np.ndarray:
    """Return non-negative control expression vector under the requested input scaling view.

    Supported views:
    - `raw_log2cpm`          : `max(0, ctrl_log2_cpm)` (bulk log2(CPM+1) space)
    - `log1p_cp10k`          : `max(0, ctrl_log1p_cp10k)` (standard 10x scRNA scale)
    - `tahoe_depth_S1543`    : library-depth rescaled to Tahoe (`S = 1,543`) + `log1p`
    - `replogle_depth_S12142`: library-depth rescaled to Replogle (`S = 12,142`) + `log1p`
    """
    if view not in VALID_SCALING_VIEWS:
        raise ValueError(
            f"Unsupported scaling view {view!r}. Expected one of {sorted(VALID_SCALING_VIEWS)}."
        )
    if view == "raw_log2cpm":
        return np.maximum(np.asarray(record.ctrl_log2_cpm, dtype=np.float32), 0.0)
    if view == "log1p_cp10k":
        return np.maximum(np.asarray(record.ctrl_log1p_cp10k, dtype=np.float32), 0.0)

    target_sum = 1543.0 if view == "tahoe_depth_S1543" else 12142.0
    cp10k = np.expm1(np.maximum(np.asarray(record.ctrl_log1p_cp10k, dtype=np.float64), 0.0))
    total = float(np.sum(cp10k))
    if total <= 0.0:
        return np.zeros_like(record.ctrl_log1p_cp10k, dtype=np.float32)
    scaled = (cp10k / total) * target_sum
    return np.log1p(scaled).astype(np.float32)


def format_tier2_perturbation_text(
    record: Tier2ContrastRecord,
    kg_sentences: Mapping[str, str],
    *,
    canonicalize_smiles_flag: bool = True,
    default_concentration_um: float = 1.0,
    extra_drug_smiles: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build the exact Table M.2 perturbation block for any Tier 2 contrast modality."""
    ptype = str(record.perturbation_type).strip().lower()
    pert_raw = str(record.perturbation).strip()

    if ptype in ("drug", "drug_combo"):
        parts = [p.strip() for p in pert_raw.split(" + ") if p.strip()]
        if not parts:
            raise ValueError(f"Empty drug perturbation string in contrast {record.contrast_id!r}.")

        concs, conc_imputed = parse_concentration_um_list(
            record.dose,
            n_components=len(parts),
            default_um=default_concentration_um,
        )
        drug_tuples: list[tuple[str, str, float]] = []
        canon_names: list[str] = []
        for comp_name, conc_um in zip(parts, concs):
            if extra_drug_smiles and comp_name in extra_drug_smiles:
                cname = comp_name
                smi = str(extra_drug_smiles[comp_name])
            else:
                cname, smi_list = resolve_drug_smiles(comp_name)
                smi = smi_list[0]
            drug_tuples.append((cname, smi, conc_um))
            canon_names.append(cname)

        if len(drug_tuples) == 1:
            cname, smi, conc_um = drug_tuples[0]
            text = format_drug_perturbation(
                drug_name=cname,
                smiles=smi,
                concentration_um=conc_um,
                canonicalize=canonicalize_smiles_flag,
            )
        else:
            text = format_drug_combination(
                drug_tuples,
                canonicalize=canonicalize_smiles_flag,
            )

        meta = {
            "modality_prompt_schema": "drug_combo" if len(drug_tuples) > 1 else "single_drug",
            "canonical_drugs": canon_names,
            "concentrations_um": concs,
            "concentration_imputed": conc_imputed,
        }
        return text, meta

    if ptype in ("gene_knockdown", "sirna", "shrna", "crispr", "genetic_kd", "genetic_ko"):
        text = format_genetic_perturbation(pert_raw, kg_sentences, mode="knockdown")
        return text, {
            "modality_prompt_schema": "gene_knockdown",
            "target_symbol": pert_raw.upper(),
        }

    if ptype in ("gene_activation", "oe", "genetic_oe"):
        text = format_genetic_perturbation(pert_raw, kg_sentences, mode="activation")
        return text, {
            "modality_prompt_schema": "gene_activation",
            "target_symbol": pert_raw.upper(),
        }

    if ptype == "cytokine":
        text = format_cytokine_perturbation(pert_raw, kg_sentences)
        return text, {
            "modality_prompt_schema": "cytokine",
            "target_symbol": pert_raw.upper(),
        }

    raise ValueError(
        f"Unsupported Tier 2 perturbation_type {record.perturbation_type!r} "
        f"in contrast {record.contrast_id!r}."
    )


def _align_delta_vector(
    genes: Sequence[str],
    delta_source: Mapping[str, float] | np.ndarray,
) -> np.ndarray:
    if isinstance(delta_source, np.ndarray):
        arr = np.asarray(delta_source, dtype=np.float32).ravel()
        if arr.shape[0] != len(genes):
            raise ValueError(
                f"Prior delta vector length {arr.shape[0]} does not match genes length {len(genes)}."
            )
        return arr
    upper_map = {str(k).upper(): float(v) for k, v in delta_source.items()}
    return np.array([upper_map.get(str(g).upper(), 0.0) for g in genes], dtype=np.float32)


def build_tier2_prompt_items(
    bundle: Tier2LUSCBundle,
    kg_sentences: Mapping[str, str],
    *,
    mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    pert_mean_deltas: Mapping[str, Mapping[str, float] | np.ndarray] | None = None,
    prior_mode: str = "mean_global",
    scaling_view: str = "raw_log2cpm",
    top_k: int = 1000,
    canonicalize_smiles_flag: bool = True,
    default_concentration_um: float = 1.0,
    require_pert_prior: bool = True,
    include_bonus: bool = True,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Construct Table M.2 Stage 1 prompt items and aligned baseline expressions for Tier 2.

    Args:
        bundle: Loaded `Tier2LUSCBundle` from `tier2_lusc_contrasts.npz`.
        kg_sentences: Mapping of uppercase HGNC symbol -> STRING knowledge-graph sentence.
        mean_delta_global: Global prior vector/dict (required for `prior_mode='mean_global'`).
        pert_mean_deltas: Optional mapping of canonical perturbation name (or `contrast_id`) to
            perturbation-specific prior delta vector/dict (for `prior_mode='mean_pert'`, e.g.
            seen drugs `Palbociclib`, `Trametinib`, `Sapanisertib`).
        prior_mode: One of `mean_global`, `no_prior`/`unconditioned`, `mean_pert`/`mean_perturbation`.
        scaling_view: Control expression scaling view (`raw_log2cpm`, `log1p_cp10k`,
            `tahoe_depth_S1543`, `replogle_depth_S12142`).
        top_k: Top-K ranked genes for `Source:` and prior cell sentences (default 1000).
        require_pert_prior: When `prior_mode='mean_pert'`, if True skip contrasts lacking a
            perturbation prior (instead of silently falling back to zero delta).

    Returns:
        `(prompt_items, baselines)` where `baselines` has shape `(len(prompt_items), len(bundle.genes))`.
    """
    builder_prior_mode = normalize_prior_mode(prior_mode)
    genes = [str(g).upper() for g in bundle.genes]

    global_vec: np.ndarray | None = None
    if builder_prior_mode == "mean_global":
        if mean_delta_global is None:
            raise ValueError("mean_delta_global is required when prior_mode='mean_global'.")
        global_vec = _align_delta_vector(genes, mean_delta_global)

    pert_lookup: dict[str, Mapping[str, float] | np.ndarray] = {}
    if pert_mean_deltas is not None:
        for k, v in pert_mean_deltas.items():
            pert_lookup[str(k).strip().lower()] = v

    prompt_items: list[dict[str, Any]] = []
    baselines_list: list[np.ndarray] = []

    for idx, rec in enumerate(bundle.contrasts):
        if not include_bonus and rec.bonus_unseen_lusc:
            continue
        eval_stratum = assign_tier2_eval_stratum(rec)
        ctrl_vec = compute_ctrl_expression_view(rec, view=scaling_view)

        baseline_vec: np.ndarray | None
        prior_source = builder_prior_mode
        if builder_prior_mode == "unconditioned":
            baseline_vec = ctrl_vec.copy()
        elif builder_prior_mode == "mean_global":
            assert global_vec is not None
            baseline_vec = np.maximum(0.0, ctrl_vec + global_vec).astype(np.float32)
        elif builder_prior_mode == "mean_perturbation":
            key_cid = rec.contrast_id.strip().lower()
            key_pert = rec.perturbation.strip().lower()
            matched = pert_lookup.get(key_cid)
            if matched is None:
                matched = pert_lookup.get(key_pert)
            if matched is None:
                if require_pert_prior:
                    continue
                prior_vec = np.zeros(len(genes), dtype=np.float32)
                prior_source = "mean_perturbation_zero_fallback"
            else:
                prior_vec = _align_delta_vector(genes, matched)
            baseline_vec = np.maximum(0.0, ctrl_vec + prior_vec).astype(np.float32)
        else:
            raise ValueError(f"Unsupported normalized prior_mode {builder_prior_mode!r}.")

        pert_text, pert_meta = format_tier2_perturbation_text(
            rec,
            kg_sentences,
            canonicalize_smiles_flag=canonicalize_smiles_flag,
            default_concentration_um=default_concentration_um,
        )

        prompt = build_prompt(
            perturbation_text=pert_text,
            genes=genes,
            ctrl_expr=ctrl_vec,
            baseline_expr=None if builder_prior_mode == "unconditioned" else baseline_vec,
            prior_mode=builder_prior_mode,
            top_k=top_k,
        )

        prompt_id = f"tier2_{rec.contrast_id}__{prior_mode}__{scaling_view}"
        prompt_items.append(
            {
                "prompt_id": prompt_id,
                "prompt": prompt,
                "contrast_idx": idx,
                "contrast_id": rec.contrast_id,
                "accession": rec.accession,
                "cell_line": rec.cell_line,
                "perturbation": rec.perturbation,
                "perturbation_type": rec.perturbation_type,
                "geo_stratum": rec.stratum,
                "eval_stratum": eval_stratum,
                "is_unseen_cell_line": is_contrast_unseen_cell_line(rec),
                "bonus_unseen_lusc": bool(rec.bonus_unseen_lusc),
                "is_exploratory": eval_stratum in EXPLORATORY_STRATA,
                "quarantined_audit_arm": eval_stratum == QUARANTINED_STRATUM,
                "prior_mode": prior_mode,
                "builder_prior_mode": builder_prior_mode,
                "prior_source": prior_source,
                "scaling_view": scaling_view,
                **pert_meta,
            }
        )
        baselines_list.append(baseline_vec)

    baselines = (
        np.stack(baselines_list, axis=0).astype(np.float32)
        if baselines_list
        else np.zeros((0, len(genes)), dtype=np.float32)
    )
    return prompt_items, baselines


def build_hcc15_l1000_audit_prompt_items(
    l1000_bundle: L1000HCC15AuditBundle,
    ctrl_expr: np.ndarray,
    *,
    smiles_lookup: Mapping[str, str],
    mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    prior_mode: str = "mean_global",
    top_k: int = 1000,
    max_signatures: int | None = 50,
    canonicalize_smiles_flag: bool = True,
    default_concentration_um: float = 10.0,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Build strictly quarantined Table M.2 prompt items for the `GSE92742` `HCC15` L1000 audit arm.

    Every returned item carries `eval_stratum='quarantined_audit_arm'` and
    `quarantined_audit_arm=True` so it can NEVER be mixed into unseen LUSC aggregates.
    """
    if not l1000_bundle.quarantined_audit_arm:
        raise ValueError("Refusing to build audit prompts from non-quarantined L1000 bundle.")

    builder_prior_mode = normalize_prior_mode(prior_mode)
    genes = [str(g).upper() for g in l1000_bundle.genes]
    ctrl_vec = np.maximum(np.asarray(ctrl_expr, dtype=np.float32).ravel(), 0.0)
    if ctrl_vec.shape[0] != len(genes):
        raise ValueError(
            f"ctrl_expr length {ctrl_vec.shape[0]} does not match l1000_bundle genes {len(genes)}."
        )

    if builder_prior_mode == "mean_global":
        if mean_delta_global is None:
            raise ValueError("mean_delta_global is required for prior_mode='mean_global'.")
        mean_vec = _align_delta_vector(genes, mean_delta_global)
        baseline_vec = np.maximum(0.0, ctrl_vec + mean_vec).astype(np.float32)
    elif builder_prior_mode == "unconditioned":
        baseline_vec = ctrl_vec.copy()
    else:
        raise ValueError(
            f"Unsupported prior_mode {prior_mode!r} for HCC15 L1000 audit (use mean_global or no_prior)."
        )

    smi_lower = {str(k).strip().lower(): str(v).strip() for k, v in smiles_lookup.items()}

    prompt_items: list[dict[str, Any]] = []
    baselines_list: list[np.ndarray] = []

    for idx, (sig_id, pert_id, pert_iname, dose_str) in enumerate(
        zip(
            l1000_bundle.sig_ids,
            l1000_bundle.pert_ids,
            l1000_bundle.pert_inames,
            l1000_bundle.pert_doses,
        )
    ):
        if max_signatures is not None and len(prompt_items) >= int(max_signatures):
            break
        raw_smi = smi_lower.get(str(pert_id).strip().lower()) or smi_lower.get(
            str(pert_iname).strip().lower()
        )
        if not raw_smi or raw_smi.lower() in ("-666", "restricted", "nan", "none"):
            continue
        concs, conc_imputed = parse_concentration_um_list(
            dose_str, n_components=1, default_um=default_concentration_um
        )
        try:
            pert_text = format_drug_perturbation(
                drug_name=str(pert_iname),
                smiles=raw_smi,
                concentration_um=concs[0],
                canonicalize=canonicalize_smiles_flag,
            )
        except ValueError:
            continue

        prompt = build_prompt(
            perturbation_text=pert_text,
            genes=genes,
            ctrl_expr=ctrl_vec,
            baseline_expr=None if builder_prior_mode == "unconditioned" else baseline_vec,
            prior_mode=builder_prior_mode,
            top_k=top_k,
        )
        prompt_items.append(
            {
                "prompt_id": f"audit_hcc15_l1000_{sig_id}__{prior_mode}",
                "prompt": prompt,
                "sig_idx": idx,
                "sig_id": str(sig_id),
                "pert_id": str(pert_id),
                "perturbation": str(pert_iname),
                "cell_line": "HCC-15",
                "accession": "GSE92742",
                "eval_stratum": QUARANTINED_STRATUM,
                "quarantined_audit_arm": True,
                "is_unseen_cell_line": False,
                "prior_mode": prior_mode,
                "builder_prior_mode": builder_prior_mode,
                "concentration_um": concs[0],
                "concentration_imputed": conc_imputed,
            }
        )
        baselines_list.append(baseline_vec)

    baselines = (
        np.stack(baselines_list, axis=0).astype(np.float32)
        if baselines_list
        else np.zeros((0, len(genes)), dtype=np.float32)
    )
    return prompt_items, baselines


def load_kg_sentences(
    *,
    local_path: str | Path | None = None,
    model_id: str = "google/cellgemma-e4b",
    cache_dir: str | Path = "/content/hf_cache",
    hf_token: str | None = None,
) -> dict[str, str]:
    """Load `kg_sentences.json` (19,881 canonical uppercase HGNC genes) from local path or HF."""
    if local_path is not None and Path(local_path).is_file():
        raw_path = Path(local_path)
    else:
        from huggingface_hub import hf_hub_download

        raw_path = Path(
            hf_hub_download(
                model_id,
                "kg_sentences.json",
                cache_dir=str(cache_dir),
                token=hf_token,
            )
        )
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    return {str(k).strip().upper(): str(v) for k, v in raw.items()}
