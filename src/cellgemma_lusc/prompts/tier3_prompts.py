"""Tier 3 clinical LUSC prompt construction and deterministic JSONL checkpoint I/O.

Builds CellGemma clinical/TISCH prompts for Week 5 clinical evaluation cohorts using
`builder.py` expression serialization and Gemma 4 turn formatting:
- `GSE207422`: neoadjuvant anti-PD-1 + chemotherapy (MPR vs NMPR; whole TME, broad
  compartments, pre-Tx bulk)
- `GSE243013` + `GSE154826`: cross-cohort neoadjuvant anti-PD-1 + platinum chemotherapy
  (151-patient chemo-IO: pCR, MPR, non-MPR; 7-patient chemo-only sensitivity arm)
  across immune compartments (`t_nk`, `b_plasma`, `myeloid`)
- `GSE176021`: neoadjuvant nivolumab (anti-PD-1) CD3+ T-cell training-leakage control
  (`t_nk`, `NSCLC_GSE176021_aPD1`)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from cellgemma_lusc.prompts.builder import (
    build_prompt,
    format_clinical_perturbation,
    wrap_gemma4_turn,
)
from cellgemma_lusc.prompts.tier2_prompts import normalize_prior_mode

TIER3_COHORTS: tuple[str, ...] = ("GSE207422", "GSE243013+GSE154826", "GSE243013", "GSE154826", "GSE176021")
TIER3_IMMUNE_COMPARTMENTS: tuple[str, ...] = ("t_nk", "b_plasma", "myeloid")
LEAKAGE_CONTROL_COHORTS: frozenset[str] = frozenset({"GSE176021", "NSCLC_GSE176021_APD1"})

_COMPARTMENTS: dict[str, str] = {
    "whole_tme": "whole tumor microenvironment", "tme": "whole tumor microenvironment", "all": "whole tumor microenvironment",
    "pre_tx_bulk": "pre-treatment bulk tumor", "bulk": "pre-treatment bulk tumor", "whole_tumor": "pre-treatment bulk tumor",
    "t_nk": "T and NK cell compartment", "t_cell": "T and NK cell compartment", "cd3_t": "CD3+ T-cell compartment",
    "b_plasma": "B and plasma cell compartment", "myeloid": "myeloid compartment",
    "epithelial": "epithelial/tumor compartment", "tumor": "epithelial/tumor compartment",
    "stromal": "stromal/fibroblast compartment", "fibroblast": "stromal/fibroblast compartment",
    "endothelial": "endothelial compartment", "mast": "mast cell compartment",
}
_RESPONSES: dict[str, str] = {
    "pcr": "pathologic complete response (pCR)", "mpr": "major pathologic response (MPR)",
    "nmpr": "non-major pathologic response (NMPR)", "non-mpr": "non-major pathologic response (non-MPR)",
    "non_mpr": "non-major pathologic response (non-MPR)", "responder": "pathologic responder",
    "non_responder": "pathologic non-responder", "non-responder": "pathologic non-responder",
}
_CONTRASTS: dict[str, str] = {
    "pre_vs_post": "paired pre-treatment to post-neoadjuvant treatment transcriptional shift",
    "paired_pre_post": "paired pre-treatment to post-neoadjuvant treatment transcriptional shift",
    "post_vs_pre": "paired pre-treatment to post-neoadjuvant treatment transcriptional shift",
    "cross_cohort": "cross-cohort treatment-naive baseline to post-neoadjuvant resection shift",
    "cross_cohort_pre_post": "cross-cohort treatment-naive baseline to post-neoadjuvant resection shift",
    "treated_vs_naive": "cross-cohort treatment-naive baseline to post-neoadjuvant resection shift",
    "mpr_vs_nmpr": "pathologic response stratification (MPR vs NMPR)",
    "response_stratified": "response-stratified post-neoadjuvant transcriptional shift",
    "pre_tx_bulk": "pre-treatment bulk tumor baseline response to neoadjuvant therapy",
    "bulk_response": "pre-treatment bulk tumor baseline response to neoadjuvant therapy",
    "anti_pd1_t_cell": "neoadjuvant anti-PD-1 CD3+ T-cell transcriptional shift",
    "leakage_control": "neoadjuvant anti-PD-1 CD3+ T-cell transcriptional shift",
}


@dataclass
class Tier3PromptRecord:
    """Single Tier 3 clinical perturbation prompt record for deterministic JSONL resume."""

    prompt_id: str
    contrast_id: str
    cohort_id: str
    patient_id: str
    compartment: str
    contrast_type: str
    treatment_arm: str
    response_label: str
    is_leakage_control: bool
    is_primary_chemo_io: bool
    prompt_text: str
    seed_idx: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["is_leakage_control"] = bool(self.is_leakage_control)
        payload["is_primary_chemo_io"] = bool(self.is_primary_chemo_io)
        payload["seed_idx"] = int(self.seed_idx)
        payload["metadata"] = _sanitize_json(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Tier3PromptRecord:
        return cls(
            prompt_id=str(payload["prompt_id"]), contrast_id=str(payload["contrast_id"]),
            cohort_id=str(payload["cohort_id"]), patient_id=str(payload["patient_id"]),
            compartment=str(payload["compartment"]), contrast_type=str(payload["contrast_type"]),
            treatment_arm=str(payload["treatment_arm"]), response_label=str(payload["response_label"]),
            is_leakage_control=bool(payload["is_leakage_control"]),
            is_primary_chemo_io=bool(payload["is_primary_chemo_io"]),
            prompt_text=str(payload["prompt_text"]), seed_idx=int(payload["seed_idx"]),
            metadata=dict(payload.get("metadata") or {}),
        )


_CORE_KEYS: frozenset[str] = frozenset(Tier3PromptRecord.__dataclass_fields__)


def _norm_key(value: str | None) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def is_leakage_control_cohort(cohort_id: str) -> bool:
    """Return True for the `GSE176021` (`NSCLC_GSE176021_aPD1`) training-leakage control."""
    upper = str(cohort_id or "").strip().upper()
    return upper in LEAKAGE_CONTROL_COHORTS or "GSE176021" in upper


def is_primary_chemo_io_arm(cohort_id: str, treatment_arm: str) -> bool:
    """Return True for primary neoadjuvant anti-PD-1 + chemotherapy arms."""
    if is_leakage_control_cohort(cohort_id):
        return False
    arm = _norm_key(treatment_arm)
    if any(t in arm for t in ("chemo_only", "chemotherapy_only", "monotherapy", "nivolumab")):
        return False
    if arm in ("chemo", "chemotherapy", "platinum_chemo", "io_only", "anti_pd1", "apd1"):
        return False
    return any(t in arm for t in ("chemo_io", "io_chemo", "pd1", "pd-1", "combo", "chemo+io"))


_OUTCOME_LEAK_RE = re.compile(
    r"(?:\bin patients with\b|pathologic(?:al)?\s+(?:complete|major|non-major|non-)?\s*response|"
    r"\b(?:pcr|mpr|nmpr|non-mpr)\b|pathologic\s+(?:non-)?responder)",
    re.IGNORECASE,
)


def compute_prompt_sha256(prompt_text: str) -> str:
    """Return deterministic SHA-256 hex digest of an exact formatted Tier 3 prompt string."""
    return hashlib.sha256(str(prompt_text).encode("utf-8")).hexdigest()


def is_prompt_record_outcome_blind(record: Tier3PromptRecord) -> bool:
    """Return True iff `record` is explicitly tagged `outcome_blind=True` and free of outcome text."""
    if record.metadata.get("outcome_blind") is not True:
        return False
    return _OUTCOME_LEAK_RE.search(str(record.prompt_text)) is None


def format_clinical_perturbation_description(
    cohort_id: str,
    compartment: str,
    treatment_arm: str,
    response_label: str,
    contrast_type: str,
    *,
    include_response_in_prompt: bool = False,
) -> str:
    """Format a concise, biologically accurate clinical perturbation description for CellGemma.

    Strictly outcome-blind by default (`include_response_in_prompt=False`): never embeds
    `response_label` (`pCR`, `MPR`, `non-MPR`, `NMPR`, responder/non-responder wording) in
    the prompt text. Set `include_response_in_prompt=True` only for explicit response-conditioned
    ablations.
    """
    cohort_clean, cohort_upper = str(cohort_id or "").strip(), str(cohort_id or "").strip().upper()
    comp_key, arm_key = _norm_key(compartment), _norm_key(treatment_arm)
    resp_key, contrast_key = _norm_key(response_label), _norm_key(contrast_type)
    comp_default = _COMPARTMENTS.get(comp_key, f"{comp_key.replace('_', ' ')} compartment")

    # Never leak outcome stratification phrasing from contrast_type when outcome-blind
    if not include_response_in_prompt and contrast_key in ("mpr_vs_nmpr", "response_stratified"):
        contrast_key = "pre_vs_post"

    if is_leakage_control_cohort(cohort_clean):
        regimen = "Neoadjuvant nivolumab (anti-PD-1) immunotherapy"
        disease_ctx = "resectable NSCLC/LUSC (NSCLC_GSE176021_aPD1)"
        comp_phrase = "CD3+ T-cell (T and NK) compartment" if comp_key in ("t_nk", "t_cell", "cd3_t", "") else comp_default
        contrast_phrase = _CONTRASTS.get(contrast_key, contrast_key.replace("_", " ") or "post-treatment CD3+ T-cell shift")
    elif "GSE243013" in cohort_upper or "GSE154826" in cohort_upper:
        is_chemo_only = not is_primary_chemo_io_arm(cohort_clean, treatment_arm) and ("chemo" in arm_key or "platinum" in arm_key)
        regimen = "Neoadjuvant platinum-based chemotherapy alone" if is_chemo_only else "Neoadjuvant anti-PD-1 immunotherapy combined with platinum-based chemotherapy"
        disease_ctx, comp_phrase = "lung squamous cell carcinoma (LUSC)", _COMPARTMENTS.get(comp_key, f"{comp_key.replace('_', ' ')} immune compartment")
        contrast_phrase = (
            "cross-cohort treatment-naive baseline (GSE154826) to post-neoadjuvant resection (GSE243013) shift"
            if contrast_key in ("", "cross_cohort", "cross_cohort_pre_post", "treated_vs_naive")
            else _CONTRASTS.get(contrast_key, contrast_key.replace("_", " "))
        )
    elif "GSE207422" in cohort_upper:
        regimen = "Neoadjuvant platinum-based chemotherapy alone" if "chemo_only" in arm_key else "Neoadjuvant anti-PD-1 immunotherapy combined with chemotherapy"
        disease_ctx, comp_phrase = "lung squamous cell carcinoma (LUSC)", comp_default
        contrast_phrase = _CONTRASTS.get(contrast_key, contrast_key.replace("_", " ") or "pre-treatment to post-treatment shift")
    else:
        regimen = str(treatment_arm or "Neoadjuvant clinical therapy").strip()
        disease_ctx, comp_phrase = f"lung squamous cell carcinoma ({cohort_clean or 'LUSC'})", comp_default
        contrast_phrase = _CONTRASTS.get(contrast_key, contrast_key.replace("_", " "))

    resp_phrase: str | None = None
    if include_response_in_prompt:
        resp_phrase = _RESPONSES.get(resp_key)
        if resp_phrase is None and resp_key not in ("", "all", "pooled", "none", "na", "n/a", "unknown"):
            resp_phrase = str(response_label).strip()

    parts = [f"Treatment: {regimen} in {disease_ctx}, {comp_phrase}."]
    if contrast_phrase and resp_phrase:
        parts.append(f"Clinical context: {contrast_phrase} in patients with {resp_phrase}.")
    elif contrast_phrase or resp_phrase:
        parts.append(f"Clinical context: {contrast_phrase or f'patients with {resp_phrase}'}.")
    return format_clinical_perturbation(" ".join(parts))


def build_tier3_prompt(
    control_expr: Sequence[float] | np.ndarray, gene_names: Sequence[str], *,
    cohort_id: str, compartment: str, treatment_arm: str, response_label: str, contrast_type: str,
    top_k_genes: int = 1000, prior_mode: str = "unconditioned",
    baseline_expr: Sequence[float] | np.ndarray | None = None,
    wrap_turn: bool = True, extra_context: str | None = None,
    include_response_in_prompt: bool = False, **kwargs: Any,
) -> str:
    """Build a CellGemma clinical prompt reusing `builder.py` gene-rank serialization and turn tokens."""
    builder_prior_mode = normalize_prior_mode(prior_mode)
    pert_text = format_clinical_perturbation_description(
        cohort_id,
        compartment,
        treatment_arm,
        response_label,
        contrast_type,
        include_response_in_prompt=include_response_in_prompt,
    )
    if extra_context and str(extra_context).strip():
        pert_text = format_clinical_perturbation(f"{pert_text} {str(extra_context).strip()}")
    raw_prompt = build_prompt(
        perturbation_text=pert_text, genes=gene_names,
        ctrl_expr=np.asarray(control_expr, dtype=np.float32),
        baseline_expr=None if (builder_prior_mode == "unconditioned" or baseline_expr is None) else np.asarray(baseline_expr, dtype=np.float32),
        prior_mode=builder_prior_mode, top_k=int(kwargs.get("top_k", top_k_genes)),
    )
    return wrap_gemma4_turn(raw_prompt) if wrap_turn else raw_prompt


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    return None if (isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj))) else (str(obj) if isinstance(obj, Path) else obj)


def _iter_contrast_rows(records_df_or_list: Any) -> list[dict[str, Any]]:
    if hasattr(records_df_or_list, "to_dict") and callable(records_df_or_list.to_dict):
        return [dict(row) for row in records_df_or_list.to_dict(orient="records")]
    rows: list[dict[str, Any]] = []
    for item in records_df_or_list:
        if isinstance(item, Mapping):
            rows.append(dict(item))
        elif is_dataclass(item) and not isinstance(item, type):
            rows.append(asdict(item))
        elif hasattr(item, "__dict__"):
            rows.append(dict(vars(item)))
        else:
            raise TypeError(f"Unsupported contrast record type: {type(item)!r}")
    return rows


def _resolve_expr_vector(expr_source: Any, row_idx: int, contrast_id: str, n_genes: int) -> np.ndarray:
    if isinstance(expr_source, Mapping):
        if contrast_id not in expr_source:
            raise KeyError(f"Expression mapping is missing contrast_id={contrast_id!r}.")
        vec = np.asarray(expr_source[contrast_id], dtype=np.float32)
    else:
        arr = np.asarray(expr_source, dtype=np.float32)
        if arr.ndim not in (1, 2):
            raise ValueError(f"Expected 1D or 2D expression array, got shape {arr.shape}.")
        vec = arr if arr.ndim == 1 else arr[row_idx]
    if vec.ndim != 1 or vec.shape[0] != n_genes:
        raise ValueError(f"Expression vector for {contrast_id!r} has shape {vec.shape}, expected ({n_genes},).")
    return vec


def _opt_bool(value: Any) -> bool | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0", "yes", "no"):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def build_tier3_prompt_records(
    records_df_or_list: Any,
    control_expr: Mapping[str, Sequence[float] | np.ndarray] | Sequence[Any] | np.ndarray,
    gene_names: Sequence[str], *, n_samples_per_contrast: int = 5, top_k_genes: int = 1000,
    prior_mode: str = "unconditioned",
    baseline_expr: Mapping[str, Sequence[float] | np.ndarray] | Sequence[Any] | np.ndarray | None = None,
    wrap_turn: bool = True,
    include_response_in_prompt: bool = False,
    **prompt_kwargs: Any,
) -> list[Tier3PromptRecord]:
    """Expand Tier 3 contrast rows into deterministic `Tier3PromptRecord`s (`{contrast_id}__s{seed_idx}`)."""
    if int(n_samples_per_contrast) < 1:
        raise ValueError(f"n_samples_per_contrast must be >= 1, got {n_samples_per_contrast}.")
    rows, n_genes, seen_ids, records = _iter_contrast_rows(records_df_or_list), len(gene_names), set(), []
    for row_idx, row in enumerate(rows):
        contrast_id = str(row.get("contrast_id") or "").strip()
        if not contrast_id:
            raise ValueError(f"Contrast row at index {row_idx} is missing required 'contrast_id'.")
        cohort_id = str(row.get("cohort_id") or row.get("cohort") or row.get("accession") or "").strip()
        patient_id = str(row.get("patient_id") or row.get("sample_id") or "pooled").strip()
        compartment = str(row.get("compartment") or "whole_tme").strip()
        contrast_type = str(row.get("contrast_type") or "pre_vs_post").strip()
        treatment_arm = str(row.get("treatment_arm") or ("nivolumab" if is_leakage_control_cohort(cohort_id) else "anti_pd1_chemo")).strip()
        response_label = str(row.get("response_label") or "all").strip()
        leakage_ov, primary_ov = _opt_bool(row.get("is_leakage_control")), _opt_bool(row.get("is_primary_chemo_io"))
        is_leakage = leakage_ov if leakage_ov is not None else is_leakage_control_cohort(cohort_id)
        is_primary = primary_ov if primary_ov is not None else is_primary_chemo_io_arm(cohort_id, treatment_arm)

        ctrl_vec = _resolve_expr_vector(control_expr, row_idx, contrast_id, n_genes)
        base_vec = None if baseline_expr is None else _resolve_expr_vector(baseline_expr, row_idx, contrast_id, n_genes)
        prompt_text = build_tier3_prompt(
            ctrl_vec, gene_names, cohort_id=cohort_id, compartment=compartment, treatment_arm=treatment_arm,
            response_label=response_label, contrast_type=contrast_type, top_k_genes=top_k_genes,
            prior_mode=prior_mode, baseline_expr=base_vec, wrap_turn=wrap_turn,
            include_response_in_prompt=include_response_in_prompt, **prompt_kwargs,
        )
        prompt_sha256 = compute_prompt_sha256(prompt_text)
        extra_meta = {k: v for k, v in row.items() if k not in _CORE_KEYS}
        if isinstance(row.get("metadata"), Mapping):
            extra_meta.update(dict(row["metadata"]))
        base_meta = _sanitize_json({
            **extra_meta,
            "prior_mode": prior_mode,
            "top_k_genes": int(top_k_genes),
            "wrap_turn": bool(wrap_turn),
            "n_samples_per_contrast": int(n_samples_per_contrast),
            "outcome_blind": not bool(include_response_in_prompt),
            "include_response_in_prompt": bool(include_response_in_prompt),
            "prompt_sha256": prompt_sha256,
        })
        for seed_idx in range(int(n_samples_per_contrast)):
            prompt_id = f"{contrast_id}__s{seed_idx}"
            if prompt_id in seen_ids:
                raise ValueError(f"Duplicate Tier 3 prompt_id detected: {prompt_id!r}.")
            seen_ids.add(prompt_id)
            records.append(Tier3PromptRecord(
                prompt_id=prompt_id, contrast_id=contrast_id, cohort_id=cohort_id, patient_id=patient_id,
                compartment=compartment, contrast_type=contrast_type, treatment_arm=treatment_arm,
                response_label=response_label, is_leakage_control=is_leakage, is_primary_chemo_io=is_primary,
                prompt_text=prompt_text, seed_idx=seed_idx, metadata=dict(base_meta),
            ))
    return records


def save_tier3_prompts_jsonl(records: Iterable[Tier3PromptRecord], path: str | Path) -> Path:
    """Atomically write `Tier3PromptRecord` items to a UTF-8 JSONL file for Drive checkpoint resume."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            for rec in records:
                payload = rec.to_dict() if isinstance(rec, Tier3PromptRecord) else dict(rec)
                handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_tier3_prompts_jsonl(path: str | Path) -> list[Tier3PromptRecord]:
    """Load `Tier3PromptRecord` items from a JSONL file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return [Tier3PromptRecord.from_dict(json.loads(line)) for line in handle if line.strip()]
