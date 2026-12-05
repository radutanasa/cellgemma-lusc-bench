"""Publication-grade Paper #3 benchmark evaluation, GSEA pathway scoring, and paired statistics.

Implements every metric family from Plan §3.2 on the canonical intersected protein-coding gene space:
- Genome-wide vector fidelity: `pearson_delta`, `normalized_recovery` (vs `split_half_r` ceiling)
- Top-DEG magnitude fidelity: `top20_deg_r2`, `top50_deg_r2`, `top100_deg_r2`
- DE rank & sign fidelity: `de_spearman_lfc`, `top50_dir_match`, `deg_dir_match` (`FDR < 0.05`, `|LFC| > 0.5`)
- Threshold-free gene prioritization: `roc_auc`, `pr_auc`, `overlap@50`, `overlap@100`, `overlap@200`
- Amplitude & calibration diagnostics: OLS `calibration_slope`, `calibration_intercept`,
  `deg_mae`, `deg_rmse`, `overprediction_rate` (`P(|pred| > |obs|)`)
- Pathway-level GSEA: Hallmark (50) & Reactome preranked NES Pearson/Spearman + top-10 Jaccard
  via `gseapy` with clean pure-NumPy weighted-KS fallback when `gseapy` is absent locally
- Paired statistical rigor: 10,000x bootstrap 95% CIs, paired Wilcoxon signed-rank tests,
  Benjamini-Hochberg FDR (`p_adj`), Cliff's delta, and win-rate fractions per stratum
  (strictly quarantining `HCC15` L1000 and flagging `exploratory` / `bonus_unseen_lusc`).
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
from collections import OrderedDict
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr, wilcoxon

from cellgemma_lusc.evaluation.metrics import (
    de_spearman_lfc,
    directional_match,
    pearson_delta,
    top_k_deg_r2,
)
from cellgemma_lusc.prompts.tier2_prompts import (
    BONUS_STRATA,
    EXPLORATORY_STRATA,
    QUARANTINED_STRATUM,
)

DEFAULT_HALLMARK_LIBRARY = "MSigDB_Hallmark_2020"
DEFAULT_REACTOME_LIBRARY = "Reactome_2022"
DEFAULT_BOOTSTRAP_N = 10_000
DEFAULT_DEG_FDR = 0.05
DEFAULT_DEG_MIN_ABS_LFC = 0.5

HEADLINE_METRICS: tuple[str, ...] = (
    "pearson_delta",
    "normalized_recovery",
    "top20_deg_r2",
    "top50_deg_r2",
    "top100_deg_r2",
    "de_spearman_lfc",
    "top50_dir_match",
    "deg_dir_match",
    "roc_auc",
    "pr_auc",
    "overlap@50",
    "overlap@100",
    "overlap@200",
    "calibration_slope",
    "calibration_intercept",
    "deg_mae",
    "deg_rmse",
    "overprediction_rate",
)


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy Exact Ranking & Calibration Primitives
# ---------------------------------------------------------------------------


def binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U with average-rank tie handling (matches scikit-learn)."""
    yt = np.asarray(y_true, dtype=bool).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    if yt.shape != ys.shape or yt.size == 0:
        return float("nan")
    valid = np.isfinite(ys)
    yt = yt[valid]
    ys = ys[valid]
    n_pos = int(np.sum(yt))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(ys, method="average")
    sum_pos_ranks = float(np.sum(ranks[yt]))
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def binary_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision (PR-AUC) with tie grouping (matches scikit-learn)."""
    yt = np.asarray(y_true, dtype=bool).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    if yt.shape != ys.shape or yt.size == 0:
        return float("nan")
    valid = np.isfinite(ys)
    yt = yt[valid]
    ys = ys[valid]
    n_pos = int(np.sum(yt))
    if n_pos == 0 or n_pos == yt.size:
        return float("nan")

    order = np.argsort(-ys, kind="mergesort")
    ys_sorted = ys[order]
    yt_sorted = yt[order].astype(np.float64)

    # Group tied scores at threshold boundaries matching sklearn precision_recall_curve
    distinct_idx = np.where(np.diff(ys_sorted) != 0.0)[0]
    threshold_idxs = np.r_[distinct_idx, yt_sorted.size - 1]
    tps = np.cumsum(yt_sorted)[threshold_idxs]
    fps = (1.0 + threshold_idxs) - tps
    precisions = tps / np.maximum(tps + fps, 1.0)
    recalls = tps / float(n_pos)

    recall_deltas = np.diff(np.r_[0.0, recalls])
    return float(np.sum(recall_deltas * precisions))


def jaccard_overlap_at_n(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    n: int,
) -> float:
    """Compute Jaccard Overlap@N between top-N `|pred_delta|` (>0) and top-N `|true_delta|` (>0)."""
    p = np.abs(np.asarray(pred_delta, dtype=np.float64).ravel())
    t = np.abs(np.asarray(true_delta, dtype=np.float64).ravel())
    if p.shape != t.shape or p.size == 0 or n <= 0:
        return 0.0

    p_nz = np.where(np.isfinite(p) & (p > 0.0))[0]
    t_nz = np.where(np.isfinite(t) & (t > 0.0))[0]
    if p_nz.size == 0 or t_nz.size == 0:
        return 0.0

    k_p = min(int(n), p_nz.size)
    k_t = min(int(n), t_nz.size)
    top_p = set(p_nz[np.argsort(-p[p_nz], kind="mergesort")[:k_p]].tolist())
    top_t = set(t_nz[np.argsort(-t[t_nz], kind="mergesort")[:k_t]].tolist())
    union = len(top_p | top_t)
    return float(len(top_p & top_t) / union) if union > 0 else 0.0


def ols_lfc_calibration(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
) -> tuple[float, float]:
    """Fit OLS regression `true_delta = intercept + slope * pred_delta`.

    Returns `(slope, intercept)`, or `(nan, nan)` when `pred_delta` has zero variance.
    """
    p = np.asarray(pred_delta, dtype=np.float64).ravel()
    t = np.asarray(true_delta, dtype=np.float64).ravel()
    valid = np.isfinite(p) & np.isfinite(t)
    p = p[valid]
    t = t[valid]
    if p.size < 2:
        return float("nan"), float("nan")
    p_mean = float(np.mean(p))
    t_mean = float(np.mean(t))
    dp = p - p_mean
    denom = float(np.sum(dp * dp))
    if denom <= 1e-12:
        return float("nan"), float("nan")
    slope = float(np.sum(dp * (t - t_mean)) / denom)
    intercept = float(t_mean - slope * p_mean)
    return slope, intercept


def calibration_error_metrics(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    deg_indices: np.ndarray,
) -> dict[str, float]:
    """Compute OLS calibration slope/intercept plus DEG MAE, RMSE, and overprediction rate."""
    p = np.asarray(pred_delta, dtype=np.float64).ravel()
    t = np.asarray(true_delta, dtype=np.float64).ravel()
    slope, intercept = ols_lfc_calibration(p, t)

    if deg_indices.size == 0:
        return {
            "calibration_slope": slope,
            "calibration_intercept": intercept,
            "deg_mae": float("nan"),
            "deg_rmse": float("nan"),
            "overprediction_rate": float("nan"),
        }

    p_deg = p[deg_indices]
    t_deg = t[deg_indices]
    err = p_deg - t_deg
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    overpred = float(np.mean(np.abs(p_deg) > np.abs(t_deg)))
    return {
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "deg_mae": mae,
        "deg_rmse": rmse,
        "overprediction_rate": overpred,
    }


# ---------------------------------------------------------------------------
# Pathway-Level GSEA (gseapy primary + clean pure-NumPy weighted-KS fallback)
# ---------------------------------------------------------------------------


class GSEAPrerankCache:
    """In-memory cache for pre-resolved Enrichr gene-set libraries and exact-content prerank NES.

    Caches:
    - `library_cache`: `{library_name -> {term -> [genes...]}}` fetched once via `gp.get_library`.
    - `nes_cache`: bounded LRU `{content_key -> (nes_map, backend)}` keyed by gene list hash,
      library key, vector dtype + SHA-256, permutation count, size bounds, and RNG seed.
      Automatically deduplicates ground-truth `true_delta` NES across methods and repeated
      `pred_delta` vectors (e.g. fold-constant Mean-Shift or repeated-drug LINCS CMap).
    """

    def __init__(self, max_entries: int = 8192) -> None:
        self.max_entries = max(1, int(max_entries))
        self.library_cache: dict[str, dict[str, list[str]]] = {}
        self.nes_cache: OrderedDict[tuple[Any, ...], tuple[dict[str, float], str]] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0
        self.skipped_constant: int = 0

    def get_nes(self, key: tuple[Any, ...]) -> tuple[dict[str, float], str] | None:
        val = self.nes_cache.get(key)
        if val is None:
            return None
        self.nes_cache.move_to_end(key)
        self.hits += 1
        return val

    def put_nes(self, key: tuple[Any, ...], value: tuple[dict[str, float], str]) -> None:
        self.misses += 1
        self.nes_cache[key] = value
        self.nes_cache.move_to_end(key)
        while len(self.nes_cache) > self.max_entries:
            self.nes_cache.popitem(last=False)

    def clear(self) -> None:
        self.library_cache.clear()
        self.nes_cache.clear()
        self.hits = 0
        self.misses = 0
        self.skipped_constant = 0

    def stats(self) -> dict[str, int]:
        return {
            "hits": int(self.hits),
            "misses": int(self.misses),
            "skipped_constant": int(self.skipped_constant),
            "cached_entries": len(self.nes_cache),
            "cached_libraries": len(self.library_cache),
        }


_DEFAULT_GSEA_CACHE = GSEAPrerankCache()


def clear_gsea_caches() -> None:
    """Clear module-level GSEA gene-set library and NES caches (primarily for tests)."""
    _DEFAULT_GSEA_CACHE.clear()


def _hash_gene_sets_mapping(gene_sets: Mapping[str, Sequence[str]]) -> str:
    h = hashlib.sha256()
    for term in sorted(gene_sets.keys()):
        h.update(str(term).encode("utf-8"))
        h.update(b"\x00")
        members = sorted({str(g).upper() for g in gene_sets[term]})
        h.update("\x1f".join(members).encode("utf-8"))
        h.update(b"\n")
    return f"dict:{h.hexdigest()[:24]}"


def resolve_gsea_gene_sets(
    gene_sets: str | Mapping[str, Sequence[str]],
    *,
    organism: str = "Human",
    prefer_gseapy: bool = True,
    gsea_cache: GSEAPrerankCache | None = None,
) -> tuple[dict[str, list[str]] | str, str]:
    """Pre-resolve string Enrichr library names once via `gp.get_library` and cache as a dict.

    Returns `(resolved_gene_sets, library_cache_key)`. When `gene_sets` is already a `Mapping`,
    returns a normalized dict copy and a deterministic content hash. If `gseapy` is absent or
    `gp.get_library` is unavailable (e.g., local GMT path or offline test mock), cleanly falls
    back to returning the raw string so downstream callers stay backward-compatible.
    """
    if isinstance(gene_sets, Mapping):
        resolved_dict = {str(k): [str(g) for g in v] for k, v in gene_sets.items()}
        return resolved_dict, _hash_gene_sets_mapping(resolved_dict)

    lib_name = str(gene_sets).strip()
    cache_obj = gsea_cache if isinstance(gsea_cache, GSEAPrerankCache) else _DEFAULT_GSEA_CACHE
    cache_id = f"{organism}:{lib_name}"

    if cache_id in cache_obj.library_cache:
        return cache_obj.library_cache[cache_id], f"lib:{cache_id}"
    if cache_id in _DEFAULT_GSEA_CACHE.library_cache:
        lib = _DEFAULT_GSEA_CACHE.library_cache[cache_id]
        cache_obj.library_cache[cache_id] = lib
        return lib, f"lib:{cache_id}"

    if prefer_gseapy and not os.path.isfile(lib_name):
        try:
            import gseapy as gp  # type: ignore[import-not-found]

            get_lib = getattr(gp, "get_library", None)
            if callable(get_lib):
                raw_lib = get_lib(name=lib_name, organism=organism)
                if isinstance(raw_lib, Mapping) and len(raw_lib) > 0:
                    resolved = {str(k): [str(g) for g in v] for k, v in raw_lib.items()}
                    cache_obj.library_cache[cache_id] = resolved
                    _DEFAULT_GSEA_CACHE.library_cache[cache_id] = resolved
                    return resolved, f"lib:{cache_id}"
        except Exception:
            pass

    return lib_name, f"str:{lib_name}"


def _weighted_ks_enrichment_scores(
    genes: Sequence[str],
    scores: np.ndarray,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    min_size: int = 5,
    max_size: int = 500,
    weight_p: float = 1.0,
) -> dict[str, float]:
    """Pure-NumPy Subramanian et al. (2005) weighted preranked enrichment scores (NES proxy)."""
    vec = np.asarray(scores, dtype=np.float64).ravel()
    if vec.size != len(genes) or np.std(vec) <= 1e-12:
        return {}

    order = np.argsort(-vec, kind="mergesort")
    ranked_genes = [str(genes[int(i)]).upper() for i in order]
    ranked_weights = np.abs(vec[order]) ** float(weight_p)
    gene_pos = {g: i for i, g in enumerate(ranked_genes)}
    n_total = len(ranked_genes)

    out: dict[str, float] = {}
    for term, members in gene_sets.items():
        hits_idx = sorted({gene_pos[str(m).upper()] for m in members if str(m).upper() in gene_pos})
        n_hit = len(hits_idx)
        if n_hit < min_size or n_hit > max_size or n_hit >= n_total:
            continue

        hit_mask = np.zeros(n_total, dtype=bool)
        hit_mask[hits_idx] = True
        hit_weights = ranked_weights[hits_idx]
        nr = float(np.sum(hit_weights))
        if nr <= 1e-12:
            out[str(term)] = 0.0
            continue

        step = np.full(n_total, -1.0 / (n_total - n_hit), dtype=np.float64)
        step[hits_idx] = hit_weights / nr
        running = np.cumsum(step)
        max_dev = float(np.max(running))
        min_dev = float(np.min(running))
        es = max_dev if abs(max_dev) >= abs(min_dev) else min_dev
        # Normalize by expected random-walk scale sqrt(n_hit / n_total) for comparable NES ranking
        scale = np.sqrt(max(n_hit / float(n_total), 1e-6))
        out[str(term)] = float(es / scale)
    return out


def _gseapy_prerank_supports_threads(prerank_fn: Any) -> bool:
    try:
        sig = inspect.signature(prerank_fn)
    except (TypeError, ValueError):
        return False
    return "threads" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _run_prerank_nes(
    genes: Sequence[str],
    scores: np.ndarray,
    gene_sets: str | Mapping[str, Sequence[str]],
    *,
    min_size: int = 5,
    max_size: int = 500,
    permutation_num: int = 100,
    seed: int = 42,
    prefer_gseapy: bool = True,
    threads: int | None = None,
    gsea_cache: GSEAPrerankCache | dict[Any, Any] | None = None,
) -> tuple[dict[str, float], str]:
    """Run preranked GSEA via `gseapy.prerank` when available, else pure-NumPy weighted-KS.

    Uses pre-resolved Enrichr gene-set dicts and exact-content NES caching so identical
    ground-truth or repeated predicted vectors execute `gp.prerank` only once while preserving
    bit-for-bit identical NES values.
    """
    vec = np.asarray(scores, dtype=np.float64).ravel()
    if vec.size != len(genes) or np.std(vec) <= 1e-12:
        if isinstance(gsea_cache, GSEAPrerankCache):
            gsea_cache.skipped_constant += 1
        elif gsea_cache is None:
            _DEFAULT_GSEA_CACHE.skipped_constant += 1
        return {}, "constant_vector"

    cache_obj = (
        gsea_cache
        if isinstance(gsea_cache, GSEAPrerankCache)
        else (_DEFAULT_GSEA_CACHE if gsea_cache is None else None)
    )
    resolved_sets, lib_key = resolve_gsea_gene_sets(
        gene_sets,
        prefer_gseapy=prefer_gseapy,
        gsea_cache=cache_obj,
    )

    genes_upper = [str(g).upper() for g in genes]
    genes_hash = hashlib.sha256("\n".join(genes_upper).encode("utf-8")).hexdigest()[:24]
    vec_canon = np.ascontiguousarray(vec + 0.0, dtype=np.float64)
    vec_hash = hashlib.sha256(vec_canon.tobytes()).hexdigest()
    cache_key = (
        genes_hash,
        lib_key,
        str(vec_canon.dtype),
        vec_hash,
        int(permutation_num),
        int(min_size),
        int(max_size),
        int(seed),
        bool(prefer_gseapy),
    )

    if cache_obj is not None:
        cached = cache_obj.get_nes(cache_key)
        if cached is not None:
            return cached
    elif isinstance(gsea_cache, dict) and cache_key in gsea_cache:
        return gsea_cache[cache_key]

    result: tuple[dict[str, float], str] | None = None

    if prefer_gseapy:
        try:
            import gseapy as gp  # type: ignore[import-not-found]

            rnk = pd.Series(vec_canon, index=genes_upper).sort_values(ascending=False)
            prerank_kwargs: dict[str, Any] = {
                "rnk": rnk,
                "gene_sets": (
                    resolved_sets if isinstance(resolved_sets, str) else dict(resolved_sets)
                ),
                "min_size": int(min_size),
                "max_size": int(max_size),
                "permutation_num": int(permutation_num),
                "outdir": None,
                "seed": int(seed),
                "verbose": False,
            }
            if _gseapy_prerank_supports_threads(gp.prerank):
                prerank_kwargs["threads"] = max(
                    1, int(threads if threads is not None else (os.cpu_count() or 4))
                )

            # Suppress repetitive per-call gseapy WARNING spam about tied ranks without hiding errors
            prev_disable = logging.root.manager.disable
            logging.disable(logging.WARNING)
            try:
                pre = gp.prerank(**prerank_kwargs)
            finally:
                logging.disable(prev_disable)

            res_df = pre.res2d
            nes_col = "NES" if "NES" in res_df.columns else "nes"
            term_col = "Term" if "Term" in res_df.columns else res_df.columns[0]
            nes_map: dict[str, float] = {}
            for _, row in res_df.iterrows():
                val = pd.to_numeric(row[nes_col], errors="coerce")
                if np.isfinite(val):
                    nes_map[str(row[term_col])] = float(val)
            result = (nes_map, "gseapy")
        except ImportError:
            pass
        except Exception:
            pass

    if result is None:
        if isinstance(resolved_sets, Mapping):
            nes_map = _weighted_ks_enrichment_scores(
                genes=genes_upper,
                scores=vec_canon,
                gene_sets=resolved_sets,
                min_size=min_size,
                max_size=max_size,
            )
            result = (nes_map, "numpy_weighted_ks_fallback")
        else:
            result = ({}, "unavailable")

    if cache_obj is not None:
        cache_obj.put_nes(cache_key, result)
    elif isinstance(gsea_cache, dict):
        gsea_cache[cache_key] = result
    return result


def compute_pathway_gsea_metrics(
    genes: Sequence[str],
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    *,
    hallmark_gene_sets: str | Mapping[str, Sequence[str]] | None = None,
    reactome_gene_sets: str | Mapping[str, Sequence[str]] | None = None,
    top_k_pathways: int = 10,
    min_size: int = 5,
    max_size: int = 500,
    permutation_num: int = 100,
    seed: int = 42,
    prefer_gseapy: bool = True,
    threads: int | None = None,
    gsea_cache: GSEAPrerankCache | dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Compare preranked Hallmark & Reactome NES between predicted and observed LFC vectors."""
    out: dict[str, Any] = {}

    for prefix, gsets in (("hallmark", hallmark_gene_sets), ("reactome", reactome_gene_sets)):
        if gsets is None:
            out[f"{prefix}_nes_pearson"] = float("nan")
            out[f"{prefix}_nes_spearman"] = float("nan")
            out[f"{prefix}_top{top_k_pathways}_jaccard"] = float("nan")
            out[f"{prefix}_n_pathways"] = 0
            out[f"{prefix}_gsea_backend"] = "skipped"
            continue

        pred_nes, b_p = _run_prerank_nes(
            genes,
            pred_delta,
            gsets,
            min_size=min_size,
            max_size=max_size,
            permutation_num=permutation_num,
            seed=seed,
            prefer_gseapy=prefer_gseapy,
            threads=threads,
            gsea_cache=gsea_cache,
        )
        # Short-circuit: if predicted vector is constant/unavailable, shared pathways are empty
        if not pred_nes:
            out[f"{prefix}_gsea_backend"] = b_p
            out[f"{prefix}_n_pathways"] = 0
            out[f"{prefix}_nes_pearson"] = float("nan")
            out[f"{prefix}_nes_spearman"] = float("nan")
            out[f"{prefix}_top{top_k_pathways}_jaccard"] = float("nan")
            continue

        true_nes, b_t = _run_prerank_nes(
            genes,
            true_delta,
            gsets,
            min_size=min_size,
            max_size=max_size,
            permutation_num=permutation_num,
            seed=seed,
            prefer_gseapy=prefer_gseapy,
            threads=threads,
            gsea_cache=gsea_cache,
        )
        shared = sorted(set(pred_nes.keys()) & set(true_nes.keys()))
        out[f"{prefix}_gsea_backend"] = b_p if b_p == b_t else f"{b_p}/{b_t}"
        out[f"{prefix}_n_pathways"] = len(shared)

        if len(shared) < 2:
            out[f"{prefix}_nes_pearson"] = float("nan")
            out[f"{prefix}_nes_spearman"] = float("nan")
            out[f"{prefix}_top{top_k_pathways}_jaccard"] = float("nan")
            continue

        p_arr = np.array([pred_nes[t] for t in shared], dtype=np.float64)
        t_arr = np.array([true_nes[t] for t in shared], dtype=np.float64)
        if np.std(p_arr) <= 1e-12 or np.std(t_arr) <= 1e-12:
            r_p, r_s = 0.0, 0.0
        else:
            r_p_raw, _ = pearsonr(p_arr, t_arr)
            r_s_raw, _ = spearmanr(p_arr, t_arr)
            r_p = float(0.0 if np.isnan(r_p_raw) else r_p_raw)
            r_s = float(0.0 if np.isnan(r_s_raw) else r_s_raw)

        k_eff = min(int(top_k_pathways), len(shared))
        top_p = {shared[int(i)] for i in np.argsort(-np.abs(p_arr), kind="mergesort")[:k_eff]}
        top_t = {shared[int(i)] for i in np.argsort(-np.abs(t_arr), kind="mergesort")[:k_eff]}
        union = len(top_p | top_t)
        jacc = float(len(top_p & top_t) / union) if union > 0 else 0.0

        out[f"{prefix}_nes_pearson"] = r_p
        out[f"{prefix}_nes_spearman"] = r_s
        out[f"{prefix}_top{top_k_pathways}_jaccard"] = jacc

    return out


# ---------------------------------------------------------------------------
# Single-Contrast & Batch Evaluation
# ---------------------------------------------------------------------------


def evaluate_single_contrast(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    *,
    padj: np.ndarray | None = None,
    split_half_r: float | None = None,
    gene_mask: np.ndarray | None = None,
    genes: Sequence[str] | None = None,
    fdr_threshold: float = DEFAULT_DEG_FDR,
    min_abs_lfc: float = DEFAULT_DEG_MIN_ABS_LFC,
    hallmark_gene_sets: str | Mapping[str, Sequence[str]] | None = None,
    reactome_gene_sets: str | Mapping[str, Sequence[str]] | None = None,
    gsea_seed: int = 42,
    prefer_gseapy: bool = True,
    gsea_threads: int | None = None,
    gsea_cache: GSEAPrerankCache | dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Compute every Plan §3.2 metric family for one perturbation contrast."""
    p_full = np.asarray(pred_delta, dtype=np.float64).ravel()
    t_full = np.asarray(true_delta, dtype=np.float64).ravel()
    if p_full.shape != t_full.shape:
        raise ValueError(f"Shape mismatch: pred {p_full.shape} vs true {t_full.shape}.")

    adj_full = (
        np.asarray(padj, dtype=np.float64).ravel()
        if padj is not None
        else np.full_like(t_full, np.nan)
    )
    if gene_mask is not None:
        mask = np.asarray(gene_mask, dtype=bool).ravel()
        p = p_full[mask]
        t = t_full[mask]
        adj = adj_full[mask]
        genes_sub = [genes[i] for i in range(len(genes)) if mask[i]] if genes is not None else None
    else:
        p, t, adj, genes_sub = p_full, t_full, adj_full, genes

    # Clean finite mask across measured genes
    valid = np.isfinite(p) & np.isfinite(t)
    p = p[valid]
    t = t[valid]
    adj = adj[valid]
    if genes_sub is not None:
        genes_sub = [genes_sub[i] for i in range(len(genes_sub)) if valid[i]]

    r_delta = pearson_delta(p, t)
    if split_half_r is not None and np.isfinite(split_half_r) and float(split_half_r) > 0.0:
        norm_rec = float(r_delta / float(split_half_r))
    else:
        norm_rec = float("nan")

    # Identify significant DEGs (FDR < 0.05 & |LFC| > 0.5)
    sig_fdr = np.isfinite(adj) & (adj < float(fdr_threshold))
    sig_deg_mask = sig_fdr & (np.abs(t) > float(min_abs_lfc))
    sig_deg_idx = np.where(sig_deg_mask)[0]
    n_sig_degs = int(sig_deg_idx.size)

    # Top-50 by |LFC| always defined; used as fallback for Spearman/calibration when sig_degs < 2
    top50_idx = np.argsort(-np.abs(t), kind="mergesort")[: min(50, t.size)]
    deg_eval_idx = sig_deg_idx if n_sig_degs >= 2 else top50_idx

    r2_20 = top_k_deg_r2(p, t, k=20)
    r2_50 = top_k_deg_r2(p, t, k=50)
    r2_100 = top_k_deg_r2(p, t, k=100)

    spearman_lfc = de_spearman_lfc(p, t, deg_indices=deg_eval_idx)
    top50_dir = directional_match(p, t, k=50)
    deg_dir = (
        directional_match(p, t, deg_indices=sig_deg_idx) if n_sig_degs >= 1 else float("nan")
    )

    # Binary DEG ground truth for threshold-free ROC-AUC / PR-AUC
    if n_sig_degs >= 1:
        y_bin = sig_deg_mask
    elif int(np.sum(sig_fdr)) >= 1:
        y_bin = sig_fdr
    else:
        # When padj is unavailable (e.g. n=1 exploratory or L1000 MODZ), define top-100 |LFC| binary positives
        y_bin = np.zeros(t.size, dtype=bool)
        if t.size > 100:
            y_bin[np.argsort(-np.abs(t), kind="mergesort")[:100]] = True

    roc = binary_roc_auc(y_bin, np.abs(p))
    pr = binary_pr_auc(y_bin, np.abs(p))

    cal = calibration_error_metrics(p, t, deg_eval_idx)

    metrics: dict[str, Any] = {
        "n_genes_evaluated": int(t.size),
        "n_sig_degs": n_sig_degs,
        "pearson_delta": r_delta,
        "split_half_r": (
            float(split_half_r)
            if split_half_r is not None and np.isfinite(split_half_r)
            else float("nan")
        ),
        "normalized_recovery": norm_rec,
        "top20_deg_r2": r2_20,
        "top50_deg_r2": r2_50,
        "top100_deg_r2": r2_100,
        "de_spearman_lfc": spearman_lfc,
        "top50_dir_match": top50_dir,
        "deg_dir_match": deg_dir,
        "roc_auc": roc,
        "pr_auc": pr,
        "overlap@50": jaccard_overlap_at_n(p, t, 50),
        "overlap@100": jaccard_overlap_at_n(p, t, 100),
        "overlap@200": jaccard_overlap_at_n(p, t, 200),
        **cal,
    }

    if genes_sub is not None and (hallmark_gene_sets is not None or reactome_gene_sets is not None):
        gsea = compute_pathway_gsea_metrics(
            genes=genes_sub,
            pred_delta=p,
            true_delta=t,
            hallmark_gene_sets=hallmark_gene_sets,
            reactome_gene_sets=reactome_gene_sets,
            seed=gsea_seed,
            prefer_gseapy=prefer_gseapy,
            threads=gsea_threads,
            gsea_cache=gsea_cache,
        )
        metrics.update(gsea)

    return metrics


def evaluate_method_contrasts(
    *,
    method_name: str,
    contrast_ids: Sequence[str],
    pred_deltas: np.ndarray,
    true_deltas: np.ndarray,
    strata: Sequence[str],
    padj: np.ndarray | None = None,
    split_half_r: Sequence[float] | np.ndarray | None = None,
    accessions: Sequence[str] | None = None,
    cell_lines: Sequence[str] | None = None,
    perturbations: Sequence[str] | None = None,
    is_unseen_cell_line: Sequence[bool] | None = None,
    gene_mask: np.ndarray | None = None,
    genes: Sequence[str] | None = None,
    hallmark_gene_sets: str | Mapping[str, Sequence[str]] | None = None,
    reactome_gene_sets: str | Mapping[str, Sequence[str]] | None = None,
    prefer_gseapy: bool = True,
    gsea_seed: int = 42,
    gsea_threads: int | None = None,
    gsea_cache: GSEAPrerankCache | dict[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate one method across a batch of contrasts with strict stratum/quarantine tags."""
    preds = np.asarray(pred_deltas, dtype=np.float32)
    trues = np.asarray(true_deltas, dtype=np.float32)
    n = len(contrast_ids)
    if preds.shape[0] != n or trues.shape[0] != n or len(strata) != n:
        raise ValueError("Mismatched contrast counts across predictions, truth, and strata.")

    rows: list[dict[str, Any]] = []
    for i in range(n):
        st = str(strata[i])
        shr = None if split_half_r is None else float(split_half_r[i])
        padj_i = None if padj is None else padj[i]
        m = evaluate_single_contrast(
            preds[i],
            trues[i],
            padj=padj_i,
            split_half_r=shr,
            gene_mask=gene_mask,
            genes=genes,
            hallmark_gene_sets=hallmark_gene_sets,
            reactome_gene_sets=reactome_gene_sets,
            gsea_seed=gsea_seed,
            prefer_gseapy=prefer_gseapy,
            gsea_threads=gsea_threads,
            gsea_cache=gsea_cache,
        )
        row: dict[str, Any] = {
            "method": str(method_name),
            "contrast_id": str(contrast_ids[i]),
            "stratum": st,
            "accession": str(accessions[i]) if accessions is not None else "",
            "cell_line": str(cell_lines[i]) if cell_lines is not None else "",
            "perturbation": str(perturbations[i]) if perturbations is not None else "",
            "is_unseen_cell_line": (
                bool(is_unseen_cell_line[i])
                if is_unseen_cell_line is not None
                else (st != QUARANTINED_STRATUM)
            ),
            "is_exploratory": st in EXPLORATORY_STRATA,
            "is_bonus": st in BONUS_STRATA,
            "quarantined_audit_arm": st == QUARANTINED_STRATUM,
            **m,
        }
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Statistical Rigor: 10,000x Bootstrap CIs, Paired Wilcoxon, BH-FDR, Cliff's Delta
# ---------------------------------------------------------------------------


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_N,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute vectorized `n_boot`-replicate percentile bootstrap CI for the sample mean."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    mean_val = float(np.mean(arr))
    if n == 1:
        return {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val, "n": 1}

    rng = np.random.default_rng(int(seed))
    # Chunked sampling to keep peak memory tiny even at n_boot=10,000
    chunk = 2000
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    for start in range(0, int(n_boot), chunk):
        end = min(start + chunk, int(n_boot))
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = np.mean(arr[idx], axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": mean_val, "ci_low": lo, "ci_high": hi, "n": n}


def paired_wilcoxon_test(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test on finite paired entries `(stat, pvalue)`."""
    xa = np.asarray(a, dtype=np.float64).ravel()
    xb = np.asarray(b, dtype=np.float64).ravel()
    if xa.shape != xb.shape:
        raise ValueError(f"Paired arrays must match shape: {xa.shape} vs {xb.shape}.")
    valid = np.isfinite(xa) & np.isfinite(xb)
    diff = xa[valid] - xb[valid]
    if diff.size < 2:
        return float("nan"), float("nan")
    if np.all(np.abs(diff) <= 1e-15):
        return 0.0, 1.0
    try:
        res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return 0.0, 1.0


def benjamini_hochberg_adjust(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted p-values (`p_adj`), preserving NaNs."""
    p = np.asarray(pvalues, dtype=np.float64).ravel()
    padj = np.full_like(p, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    m = int(np.sum(valid))
    if m == 0:
        return padj
    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    bh = ranked * (m / ranks)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    bh = np.clip(bh, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = bh
    padj[valid] = out
    return padj


def cliffs_delta(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Compute exact non-parametric Cliff's delta effect size in `[-1, 1]`."""
    xa = np.asarray(a, dtype=np.float64).ravel()
    xb = np.asarray(b, dtype=np.float64).ravel()
    xa = xa[np.isfinite(xa)]
    xb = xb[np.isfinite(xb)]
    if xa.size == 0 or xb.size == 0:
        return float("nan")
    diff = xa[:, None] - xb[None, :]
    n_gt = float(np.sum(diff > 0.0))
    n_lt = float(np.sum(diff < 0.0))
    return float((n_gt - n_lt) / (xa.size * xb.size))


def summarize_benchmark_by_stratum(
    per_contrast_rows: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = HEADLINE_METRICS,
    n_boot: int = DEFAULT_BOOTSTRAP_N,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Aggregate per-contrast metrics by `(method, stratum)` plus strictly quarantined unseen rollups.

    Quarantine Policy (strictly enforced):
    - `quarantined_audit_arm` rows (`GSE92742` `HCC15` L1000) are summarized ONLY in their own
      isolated stratum (`quarantined_audit_arm`) and NEVER enter `overall_unseen_primary` or
      `overall_unseen_all`.
    - `overall_unseen_primary` excludes `quarantined_audit_arm`, `cytokine_exploratory`,
      `bonus_unseen_lusc`, and seen `SW 900` (`is_unseen_cell_line == False`).
    - `overall_unseen_all` includes all non-quarantined unseen-cell-line contrasts (including
      `bonus_unseen_lusc` and `cytokine_exploratory`, clearly labeled).
    """
    if not per_contrast_rows:
        return []
    df = pd.DataFrame(per_contrast_rows)
    available_metrics = [m for m in metrics if m in df.columns]

    summary_rows: list[dict[str, Any]] = []
    for method, mdf in df.groupby("method", sort=True):
        # 1. Per-stratum summaries
        for stratum, sdf in mdf.groupby("stratum", sort=True):
            st_str = str(stratum)
            row: dict[str, Any] = {
                "method": str(method),
                "stratum": st_str,
                "n_contrasts": int(len(sdf)),
                "is_exploratory": st_str in EXPLORATORY_STRATA,
                "is_bonus": st_str in BONUS_STRATA,
                "quarantined_audit_arm": st_str == QUARANTINED_STRATUM,
            }
            for metric in available_metrics:
                ci = bootstrap_mean_ci(sdf[metric].to_numpy(dtype=np.float64), n_boot=n_boot, seed=seed)
                row[f"{metric}_mean"] = ci["mean"]
                row[f"{metric}_ci_low"] = ci["ci_low"]
                row[f"{metric}_ci_high"] = ci["ci_high"]
            summary_rows.append(row)

        # 2. Strictly non-quarantined unseen aggregates
        non_q = mdf[
            (~mdf["quarantined_audit_arm"].astype(bool))
            & (mdf["stratum"].astype(str) != QUARANTINED_STRATUM)
        ]
        if "is_unseen_cell_line" in non_q.columns:
            unseen_all = non_q[non_q["is_unseen_cell_line"].astype(bool)]
        else:
            unseen_all = non_q

        unseen_primary = unseen_all[
            (~unseen_all["is_exploratory"].astype(bool)) & (~unseen_all["is_bonus"].astype(bool))
        ]

        for agg_label, adf in (
            ("overall_unseen_primary", unseen_primary),
            ("overall_unseen_all", unseen_all),
        ):
            if adf.empty:
                continue
            # Hard invariant check: zero quarantined rows can ever leak here
            assert not bool(adf["quarantined_audit_arm"].astype(bool).any()), (
                f"QUARANTINE BREACH in {agg_label} for method {method!r}!"
            )
            row = {
                "method": str(method),
                "stratum": agg_label,
                "n_contrasts": int(len(adf)),
                "is_exploratory": False,
                "is_bonus": False,
                "quarantined_audit_arm": False,
            }
            for metric in available_metrics:
                ci = bootstrap_mean_ci(adf[metric].to_numpy(dtype=np.float64), n_boot=n_boot, seed=seed)
                row[f"{metric}_mean"] = ci["mean"]
                row[f"{metric}_ci_low"] = ci["ci_low"]
                row[f"{metric}_ci_high"] = ci["ci_high"]
            summary_rows.append(row)

    return summary_rows


def paired_method_comparisons(
    per_contrast_rows: Sequence[Mapping[str, Any]],
    *,
    reference_method: str,
    comparator_methods: Sequence[str] | None = None,
    metrics: Sequence[str] = ("pearson_delta", "top50_deg_r2", "de_spearman_lfc", "top50_dir_match", "pr_auc"),
    n_boot: int = DEFAULT_BOOTSTRAP_N,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute paired Wilcoxon + BH-FDR (`p_adj`), 10,000x bootstrap diff CIs, Cliff's delta, and win-rates.

    Evaluates each stratum separately PLUS `overall_unseen_primary` and `overall_unseen_all`
    (strictly excluding `quarantined_audit_arm` from unseen rollups).
    """
    if not per_contrast_rows:
        return []
    df = pd.DataFrame(per_contrast_rows)
    all_methods = sorted(df["method"].astype(str).unique().tolist())
    if reference_method not in all_methods:
        raise KeyError(f"reference_method {reference_method!r} not found in {all_methods}.")

    comps = (
        [str(m) for m in comparator_methods if str(m) != reference_method and str(m) in all_methods]
        if comparator_methods is not None
        else [m for m in all_methods if m != reference_method]
    )
    avail_metrics = [m for m in metrics if m in df.columns]

    ref_df = df[df["method"] == reference_method].copy()
    strata_groups: list[tuple[str, pd.DataFrame]] = []
    for st, sdf in ref_df.groupby("stratum", sort=True):
        strata_groups.append((str(st), sdf))

    non_q = ref_df[
        (~ref_df["quarantined_audit_arm"].astype(bool))
        & (ref_df["stratum"].astype(str) != QUARANTINED_STRATUM)
    ]
    unseen_all = non_q[non_q["is_unseen_cell_line"].astype(bool)] if "is_unseen_cell_line" in non_q else non_q
    unseen_primary = unseen_all[
        (~unseen_all["is_exploratory"].astype(bool)) & (~unseen_all["is_bonus"].astype(bool))
    ]
    if not unseen_primary.empty:
        strata_groups.append(("overall_unseen_primary", unseen_primary))
    if not unseen_all.empty:
        strata_groups.append(("overall_unseen_all", unseen_all))

    out_rows: list[dict[str, Any]] = []
    for comp_method in comps:
        comp_df = df[df["method"] == comp_method].set_index("contrast_id")
        for stratum_label, r_sub in strata_groups:
            r_idx = r_sub.set_index("contrast_id")
            shared_cids = [cid for cid in r_idx.index if cid in comp_df.index]
            if not shared_cids:
                continue
            is_q = stratum_label == QUARANTINED_STRATUM
            for metric in avail_metrics:
                a_vals = r_idx.loc[shared_cids, metric].to_numpy(dtype=np.float64)
                b_vals = comp_df.loc[shared_cids, metric].to_numpy(dtype=np.float64)
                valid = np.isfinite(a_vals) & np.isfinite(b_vals)
                a_v = a_vals[valid]
                b_v = b_vals[valid]
                n_pairs = int(a_v.size)
                if n_pairs == 0:
                    continue

                diff = a_v - b_v
                ci_diff = bootstrap_mean_ci(diff, n_boot=n_boot, seed=seed)
                stat, pval = paired_wilcoxon_test(a_v, b_v)
                cd = cliffs_delta(a_v, b_v)
                wins = int(np.sum(a_v > b_v))
                out_rows.append(
                    {
                        "reference_method": reference_method,
                        "comparator_method": comp_method,
                        "stratum": stratum_label,
                        "quarantined_audit_arm": is_q,
                        "is_exploratory": stratum_label in EXPLORATORY_STRATA,
                        "is_bonus": stratum_label in BONUS_STRATA,
                        "metric": metric,
                        "n_pairs": n_pairs,
                        "ref_mean": float(np.mean(a_v)),
                        "comp_mean": float(np.mean(b_v)),
                        "mean_diff": ci_diff["mean"],
                        "diff_ci_low": ci_diff["ci_low"],
                        "diff_ci_high": ci_diff["ci_high"],
                        "wins": wins,
                        "win_rate": float(wins / n_pairs),
                        "win_fraction": f"{wins}/{n_pairs}",
                        "cliffs_delta": cd,
                        "wilcoxon_stat": stat,
                        "p_value": pval,
                        "p_adj": float("nan"),
                    }
                )

    if out_rows:
        # Apply BH-FDR across all paired tests (separately for quarantined vs non-quarantined so
        # quarantined tests never alter unseen FDR adjustments!)
        for q_flag in (False, True):
            idxs = [i for i, r in enumerate(out_rows) if bool(r["quarantined_audit_arm"]) == q_flag]
            if not idxs:
                continue
            pvals = [float(out_rows[i]["p_value"]) for i in idxs]
            padjs = benjamini_hochberg_adjust(pvals)
            for idx_pos, p_adj_val in zip(idxs, padjs):
                out_rows[idx_pos]["p_adj"] = float(p_adj_val)

    return out_rows
