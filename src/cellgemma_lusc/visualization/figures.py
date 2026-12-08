"""Publication-grade figure generators (Figures 1-5) for the Paper #3 LUSC CellGemma benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cellgemma_lusc.visualization.loader import PaperArtifacts
from cellgemma_lusc.visualization.style import (
    DEFAULT_EXPORT_FORMATS,
    OKABE_ITO,
    add_panel_label,
    apply_publication_style,
    save_figure,
    style_axis,
)

# Canonical display labels for Tier 3 6-decoder suite
TIER3_DECODER_ORDER: tuple[str, ...] = (
    "tisch",
    "tisch_mean_global",
    "tisch_prior_only",
    "tahoe_mean_global",
    "tahoe_prior_only",
    "lusc_bulk",
)
TIER3_DECODER_LABELS: dict[str, str] = {
    "tisch": "TISCH\n(oh[0], no prior)",
    "tisch_mean_global": "TISCH\n(mean_global)",
    "tisch_prior_only": "TISCH\n(prior only)",
    "tahoe_mean_global": "Tahoe\n(mean_global)",
    "tahoe_prior_only": "Tahoe\n(prior only)",
    "lusc_bulk": "LUSC Bulk\n(cross-assay)",
}
TIER3_DECODER_SHORT: dict[str, str] = {
    "tisch": "TISCH (oh[0])",
    "tisch_mean_global": "TISCH + global",
    "tisch_prior_only": "TISCH prior-only",
    "tahoe_mean_global": "Tahoe + global",
    "tahoe_prior_only": "Tahoe prior-only",
    "lusc_bulk": "LUSC Bulk",
}

STRATUM_LABELS: dict[str, str] = {
    "in_vitro_chemical": "In vitro\nChemical",
    "kras_g12c_calu1": "Calu-1\nKRAS G12C",
    "genetic_kd_ko": "Genetic\nKD / KO",
    "genetic_oe": "Genetic\nOE",
    "xenograft_chemical": "In vivo\nXenograft",
    "cross_line_prmt1": "Cross-line\nPRMT1i",
}


def _short_method_label(name: str) -> str:
    mapping = {
        "cellgemma_lusc_bulk_loso": "CellGemma + LUSC Bulk (LOSO)",
        "cellgemma_lusc_bulk_loco": "CellGemma + LUSC Bulk (LOCO)",
        "B2_mean_shift_loso": "B2 Mean-Shift (LOSO)",
        "B2_mean_shift_loco": "B2 Mean-Shift (LOCO)",
        "B2_mean_shift_pretrained_tahoe": "B2 Mean-Shift (Tahoe)",
        "B4_rhaister_loco": "B4 Rhaister (LOCO)",
        "B4_rhaister_loso": "B4 Rhaister (LOSO)",
        "B3_residual_mlp_loso": "B3 Residual MLP (LOSO)",
        "B3_residual_mlp_loco": "B3 Residual MLP (LOCO)",
        "B5_lincs_cmap": "B5 LINCS CMap",
        "B1_zero_delta": "B1 Zero-Delta",
        "cellgemma_rpe1__replogle_depth_S12142": "CellGemma + RPE1 (S=12142)",
        "cellgemma_rpe1__raw_log2cpm": "CellGemma + RPE1 (raw)",
        "cellgemma_tahoe__raw_log2cpm": "CellGemma + Tahoe (raw)",
        "cellgemma_tahoe__tahoe_depth_S1543": "CellGemma + Tahoe (S=1543)",
        "cellgemma_l1000__raw_log2cpm": "CellGemma + L1000 (raw)",
        "cellgemma_k562__replogle_depth_S12142": "CellGemma + K562 (S=12142)",
        "cellgemma_norman__replogle_depth_S12142": "CellGemma + Norman (S=12142)",
        "cellgemma_tisch__tahoe_depth_S1543": "CellGemma + TISCH (S=1543)",
        "ablation_lusc_bulk_loso__ground_truth_ranked": "GT-Ranked Exposure Ablation",
        "ablation_lusc_bulk_loso__no_prior": "LUSC Bulk (no_prior)",
        "ablation_lusc_bulk_loso__mean_pert": "LUSC Bulk (mean_pert)",
        "ablation_lusc_bulk_loso__tahoe_depth_S1543": "LUSC Bulk (S=1543 view)",
        "ablation_lusc_bulk_loso__replogle_depth_S12142": "LUSC Bulk (S=12142 view)",
        "ablation_global_scalar_loso": "Global Scalar Affine (LOSO)",
        "ablation_global_scalar_affine_loso": "Global Scalar Affine (LOSO)",
        "ablation_per_gene_ridge_loso": "Per-Gene Ridge (LOSO)",
        "ablation_pretrained_residual_loso": "Pretrained Residual Decoder (LOSO)",
        "ablation_pretrained_residual_decoder_loso": "Pretrained Residual Decoder (LOSO)",
        "ground_truth_ranked": "GT-Ranked Exposure Ablation",
        "cellgemma_generated": "Stage 1 Generated (LOSO)",
    }
    if name in mapping:
        return mapping[name]
    return name.replace("ablation_", "Abl: ").replace("cellgemma_", "CG ").replace("__", " | ").replace("_", " ")


def _compact_tier2_label(name: str) -> str:
    """Concise y-axis labels for Figure 2 Panel B so Panel B clears Panel A comfortably."""
    compact = {
        "cellgemma_lusc_bulk_loso": "LUSC Bulk (LOSO)",
        "cellgemma_lusc_bulk_loco": "LUSC Bulk (LOCO)",
        "cellgemma_rpe1__replogle_depth_S12142": "RPE1 (S=12142)",
        "cellgemma_rpe1__raw_log2cpm": "RPE1 (raw)",
        "cellgemma_rpe1__tahoe_depth_S1543": "RPE1 (S=1543)",
        "cellgemma_tahoe__raw_log2cpm": "Tahoe (raw)",
        "cellgemma_tahoe__tahoe_depth_S1543": "Tahoe (S=1543)",
        "cellgemma_l1000__raw_log2cpm": "L1000 (raw)",
        "cellgemma_k562__replogle_depth_S12142": "K562 (S=12142)",
        "cellgemma_norman__replogle_depth_S12142": "Norman (S=12142)",
    }
    return compact.get(name, _short_method_label(name).replace("CellGemma + ", ""))


def _row_zscore_clipped(mat: np.ndarray, *, clip: float = 2.5) -> np.ndarray:
    """Row-standardize a 2D array safely (zero-variance rows -> 0.0) and clip to [-clip, +clip]."""
    arr = np.asarray(mat, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    for i in range(arr.shape[0]):
        row = arr[i]
        finite = np.isfinite(row)
        if int(np.sum(finite)) < 2:
            continue
        mu = float(np.mean(row[finite]))
        sd = float(np.std(row[finite]))
        if sd > 1e-12:
            z = (row[finite] - mu) / sd
            out[i, finite] = np.clip(z, -float(clip), float(clip))
    return out


def _filter_unseen_primary(df: pd.DataFrame) -> pd.DataFrame:
    """Filter per-contrast DataFrame to non-quarantined unseen primary contrasts when metadata columns exist."""
    out = df.copy()
    if "quarantined_audit_arm" in out.columns:
        out = out[~out["quarantined_audit_arm"].fillna(False).astype(bool)]
    if "stratum" in out.columns:
        out = out[out["stratum"].astype(str) != "quarantined_hcc15_l1000"]
    if "is_unseen_cell_line" in out.columns:
        out = out[out["is_unseen_cell_line"].fillna(True).astype(bool)]
    if "is_exploratory" in out.columns:
        out = out[~out["is_exploratory"].fillna(False).astype(bool)]
    if "is_bonus" in out.columns:
        out = out[~out["is_bonus"].fillna(False).astype(bool)]
    return out


# ---------------------------------------------------------------------------
# FIGURE 1: Study Design, LUSC Domain Gap & Training-Overlap / Leakage Map
# ---------------------------------------------------------------------------


def render_figure_1(
    artifacts: PaperArtifacts,
    out_dir: str | Path,
    *,
    formats: Sequence[str] = DEFAULT_EXPORT_FORMATS,
    dpi: int = 300,
    media_png_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Render Figure 1: Study design, two-stage CellGemma architecture, and leakage-audited LUSC map."""
    if not artifacts.has_figure_1_inputs():
        raise ValueError("Figure 1 requires configs/datasets.yaml metadata.")
    assert artifacts.datasets_config is not None
    cfg = artifacts.datasets_config

    apply_publication_style(font_scale=1.0)
    fig = plt.figure(figsize=(12.2, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.35], width_ratios=[1.08, 1.12], hspace=0.38, wspace=0.28)

    # --- Panel A: Two-Stage CellGemma Architecture & Benchmark Flow ---
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 32)
    ax_a.axis("off")
    add_panel_label(ax_a, "A", x=-0.02, y=1.02)
    ax_a.set_title(
        "Two-Stage CellGemma Inference, Assay-Adapted Decoder Calibration & Leakage-Audited LUSC Benchmark",
        loc="left",
        fontsize=10.5,
        pad=10,
    )

    boxes = [
        (
            0.6,
            6.5,
            22.8,
            19.5,
            OKABE_ITO["pale_blue"],
            OKABE_ITO["blue"],
            "1. Structured Table M.2 Input",
            "• Source: Top-1,000 expressed genes\n"
            "• Prior: Mean Global / Unconditioned\n"
            "• Perturbation: RDKit canonical SMILES,\n"
            "  STRING KG text, or clinical regimen\n"
            "• Outcome-blind & single-<bos> guard",
        ),
        (
            25.6,
            6.5,
            22.8,
            19.5,
            OKABE_ITO["pale_orange"],
            OKABE_ITO["orange"],
            "2. Stage 1 LLM (7.73B)",
            "• google/cellgemma-e4b (Gemma 4)\n"
            "• T=0.7, top_p=1.0, max 8,192 tokens\n"
            "• Stochastic repeats (M=5 / M=10)\n"
            "• Emits ranked +GENE / -GENE\n"
            "  residual list (bf16 / int8 / nf4)",
        ),
        (
            50.6,
            6.5,
            23.2,
            19.5,
            OKABE_ITO["pale_green"],
            OKABE_ITO["green"],
            "3. Stage 2 ExpressionDecoder",
            "• 2,619-param MLP + BatchNorm1d(13)\n"
            "• Pretrained: tahoe/tisch/rpe1/l1000\n"
            "• Assay-Adapted: Nested LOSO/LOCO\n"
            "  LUSC bulk decoder (alpha sweep)\n"
            "• Strict dead-slot BN validation",
        ),
        (
            76.0,
            6.5,
            23.2,
            19.5,
            OKABE_ITO["pale_purple"],
            OKABE_ITO["purple"],
            "4. 4-Tier LUSC Audit",
            "• Tier 1: SW 900 control (100 drugs)\n"
            "• Tier 2: 35 unseen bulk LUSC contrasts\n"
            "• Tier 3: 495 clinical scRNA contrasts\n"
            "  & T-cell Delta_leak (GSE176021)\n"
            "• Tier 4: Quant, trunc, M, top-K, prior",
        ),
    ]
    for bx, by, bw, bh, fc, ec, title, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.5,rounding_size=1.3",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.4,
        )
        ax_a.add_patch(rect)
        ax_a.text(bx + 0.8, by + bh - 2.2, title, fontsize=8.1, fontweight="bold", color=ec, va="top", ha="left")
        ax_a.text(bx + 0.8, by + bh - 5.5, body, fontsize=6.9, color=OKABE_ITO["black"], va="top", ha="left", linespacing=1.36)

    for x_start, x_end in ((23.9, 25.1), (48.9, 50.1), (74.3, 75.5)):
        ax_a.annotate(
            "",
            xy=(x_end, 16.2),
            xytext=(x_start, 16.2),
            arrowprops={"arrowstyle": "-|>", "lw": 1.7, "color": OKABE_ITO["slate"], "mutation_scale": 12},
        )

    ax_a.text(
        50.0,
        1.8,
        "Tahoe-100M Lineage Gap: SW 900 (atypical KRAS G12V) is the sole canonical LUSC line with expression data; Calu-1 has 0 cells; NCI-H596 is adenosquamous.",
        ha="center",
        va="center",
        fontsize=7.8,
        style="italic",
        color=OKABE_ITO["slate"],
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F6F8FA", "edgecolor": "#D5D9DF", "linewidth": 0.8},
    )

    # --- Panel B: Benchmark Scale & Modality Coverage Across Tiers ---
    ax_b = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_b, "B", x=-0.16, y=1.05)

    t2_studies = cfg.get("tier2", {}).get("studies", [])
    n_t2_post25 = sum(1 for s in t2_studies if s.get("post_jan2025_cutoff"))
    n_t2_total_studies = len(t2_studies) + len(cfg.get("tier2", {}).get("audit_arms", []))

    bar_specs = [
        ("Tier 1: SW 900 Control\n(Tahoe-100M, seen)", 100, OKABE_ITO["orange"], "100 drugs · 5 plates"),
        ("Tier 2: Unseen Bulk LUSC\n(17 GEO studies, 7+2 lines)", 35, OKABE_ITO["blue"], f"35 contrasts ({n_t2_post25} post-2025 studies)"),
        ("Tier 2 Audit: HCC-15 L1000\n(GSE92742, quarantined)", 361, OKABE_ITO["grey"], "361 trt_cp · quarantined"),
        ("Tier 3A: Clinical Whole TME\n(GSE207422, BD Rhapsody)", 36, OKABE_ITO["green"], "36 scRNA + 12 bulk refs"),
        ("Tier 3B: Clinical Immune TME\n(GSE243013 + GSE154826)", 455, OKABE_ITO["green"], "455 contrasts · 158 patients"),
        ("Tier 3C: Leakage Control\n(GSE176021, TISCH2-seen)", 4, OKABE_ITO["vermilion"], "4 paired CD3+ T-cell LUSC"),
        ("Tier 4: Efficiency & Sensitivity\n(Stratified compact probe)", 30, OKABE_ITO["purple"], "30 prompts × 3 precisions + post-hoc"),
    ]
    labels_b = [b[0] for b in bar_specs][::-1]
    vals_b = [b[1] for b in bar_specs][::-1]
    cols_b = [b[2] for b in bar_specs][::-1]
    notes_b = [b[3] for b in bar_specs][::-1]
    y_pos = np.arange(len(labels_b))

    ax_b.barh(y_pos, vals_b, color=cols_b, height=0.64, edgecolor="#333333", linewidth=0.6, alpha=0.9)
    ax_b.set_xscale("log")
    ax_b.set_xlim(1, 3500)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels_b, fontsize=7.5)
    ax_b.set_xlabel("Evaluated Contrasts / Perturbations (log scale)")
    ax_b.set_title(f"Benchmark Scale Across {n_t2_total_studies + 5} Audited Sources", loc="left", fontsize=9.5)
    style_axis(ax_b, grid_axis="x")
    for yi, v, note in zip(y_pos, vals_b, notes_b):
        ax_b.text(v * 1.15, yi, note, va="center", ha="left", fontsize=7.0, color=OKABE_ITO["black"])

    # --- Panel C: Training-Overlap, Quarantine & Exclusion Audit Matrix ---
    ax_c = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_c, "C", x=-0.10, y=1.05)

    n_t2_pre25 = len(t2_studies) - n_t2_post25 + 1  # includes GSE162676 cross-line bulk audit arm
    audit_rows = [
        ("Tahoe SW 900 (Tier 1)", "Seen Control", OKABE_ITO["orange"], "In Tahoe-100M training (sole canonical LUSC)"),
        (f"Tier 2 Pre-2025 ({n_t2_pre25} GEO)", "Unseen Line", OKABE_ITO["blue"], "H520, H1703, Calu-1, LK-2, EBC-1, SK-MES-1"),
        (f"Tier 2 Post-2025 ({n_t2_post25} GEO)", "Post-Cutoff", OKABE_ITO["green"], "Released 2025–2026 (strictly post-Gemma 4)"),
        ("GSE92742 HCC-15 L1000", "Quarantined", OKABE_ITO["grey"], "L1000 overlap risk; isolated audit arm only"),
        ("GSE207422 (Tier 3A)", "Unseen TME", OKABE_ITO["blue"], "BD Rhapsody whole TME (7 LUSC, 46.9k cells)"),
        ("GSE243013 + GSE154826", "Post-Cutoff", OKABE_ITO["green"], "2025 Cell 10x CD45+ (158 LUSC) + non-TISCH2"),
        ("GSE176021 (Tier 3C)", "Seen Leakage", OKABE_ITO["vermilion"], "In TISCH2 training; T-cell Delta_leak anchor"),
        ("GSE148071 (Replaced)", "Excluded", "#B03A2E", "In TISCH2 + Singleron mismatch -> GSE154826"),
        ("H226 / GSE240468 / 239585", "Excluded", "#B03A2E", "Mesothelioma / lncRNA / metadata conflict"),
    ]
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.5, len(audit_rows) - 0.1)
    ax_c.axis("off")
    ax_c.set_title("Training-Overlap, Quarantine & Exclusion Audit", loc="left", fontsize=9.5)

    for idx, (cohort, badge, col, desc) in enumerate(reversed(audit_rows)):
        y = float(idx)
        bg = "#F8FAFC" if idx % 2 == 0 else "white"
        ax_c.add_patch(mpatches.Rectangle((0, y - 0.42), 100, 0.84, facecolor=bg, edgecolor="#E8ECF0", linewidth=0.5))
        ax_c.text(1.2, y, cohort, fontsize=7.0, fontweight="bold", color=OKABE_ITO["black"], va="center", ha="left")
        pill = mpatches.FancyBboxPatch(
            (38.8, y - 0.28),
            19.2,
            0.56,
            boxstyle="round,pad=0.05,rounding_size=0.18",
            facecolor=col,
            edgecolor="none",
            alpha=0.92,
        )
        ax_c.add_patch(pill)
        ax_c.text(48.4, y, badge, fontsize=6.6, fontweight="bold", color="white", va="center", ha="center")
        ax_c.text(59.6, y, desc, fontsize=6.6, color=OKABE_ITO["slate"], va="center", ha="left")

    return save_figure(fig, out_dir, "figure1_study_design", formats=formats, dpi=dpi, media_png_dir=media_png_dir)


# ---------------------------------------------------------------------------
# FIGURE 2: Tier 1 (SW 900) & Tier 2 (Unseen Bulk LUSC) Benchmark
# ---------------------------------------------------------------------------


def render_figure_2(
    artifacts: PaperArtifacts,
    out_dir: str | Path,
    *,
    formats: Sequence[str] = DEFAULT_EXPORT_FORMATS,
    dpi: int = 300,
    media_png_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Render Figure 2: Tier 1 SW 900 control and Tier 2 unseen bulk LUSC benchmark vs B1-B5."""
    if not artifacts.has_figure_2_inputs():
        raise ValueError("Figure 2 requires Tier 1 per-drug CSV and Tier 2 stratum summary CSV.")
    assert artifacts.tier1_per_drug is not None

    apply_publication_style(font_scale=1.0)
    fig = plt.figure(figsize=(13.2, 8.6))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.54)

    # --- Panel A: Tier 1 SW 900 (n=100 drugs) Paired Comparison ---
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "A", x=-0.14, y=1.06)
    t1 = artifacts.tier1_per_drug.copy()
    cg_r = pd.to_numeric(t1["pearson_delta"], errors="coerce")
    ms_r = pd.to_numeric(t1["mean_shift_pearson_delta"], errors="coerce")
    valid = cg_r.notna() & ms_r.notna()
    cg_v = cg_r[valid].to_numpy(dtype=float)
    ms_v = ms_r[valid].to_numpy(dtype=float)
    wins = int(np.sum(cg_v > ms_v))

    ax_a.scatter(ms_v, cg_v, c=OKABE_ITO["blue"], alpha=0.72, s=26, edgecolors="white", linewidth=0.4, label="SW 900 drug (n=100)")
    lims = [min(-0.1, float(np.min(ms_v)) - 0.05), 1.0]
    ax_a.plot(lims, lims, "--", color=OKABE_ITO["grey"], linewidth=1.1, label="Parity (y = x)")
    if "split_half_r" in t1.columns:
        sh_mean = float(pd.to_numeric(t1["split_half_r"], errors="coerce").mean())
        ax_a.axhline(sh_mean, linestyle=":", color=OKABE_ITO["green"], linewidth=1.3, label=f"Split-half ceiling ({sh_mean:.3f})")
    ax_a.set_xlim(lims)
    ax_a.set_ylim(lims)
    ax_a.set_xlabel("B2 Mean-Shift Pearson Δ")
    ax_a.set_ylabel("CellGemma (Tahoe) Pearson Δ")
    ax_a.set_title("Tier 1 In-Domain Control: SW 900 (100 Drugs)", loc="left")
    ax_a.text(
        0.04,
        0.95,
        f"CellGemma: {np.mean(cg_v):.4f}\nMean-Shift: {np.mean(ms_v):.4f}\nWins: {wins}/{len(cg_v)} ({100.0 * wins / max(1, len(cg_v)):.0f}%)",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": OKABE_ITO["pale_blue"], "edgecolor": OKABE_ITO["blue"], "linewidth": 0.8},
    )
    ax_a.legend(loc="lower right", fontsize=7.0)
    style_axis(ax_a, grid_axis="both")

    # --- Panel B: Tier 2 Overall Unseen Primary (n=31) Ranked Methods with 95% CIs ---
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "B", x=-0.22, y=1.06)

    strat_frames = [df for df in (artifacts.tier2_benchmark_by_stratum, artifacts.cal_benchmark_by_stratum) if df is not None]
    strat_all = pd.concat(strat_frames, ignore_index=True).drop_duplicates(subset=["method", "stratum"], keep="last")
    prim_all = strat_all[strat_all["stratum"] == "overall_unseen_primary"].copy()
    if prim_all.empty:
        prim_all = strat_all[strat_all["stratum"] == "overall_unseen_all"].copy()
    prim = prim_all[~prim_all["method"].astype(str).str.startswith("ablation_")].copy()
    if prim.empty:
        prim = prim_all.copy()
    prim["pearson_delta_mean"] = pd.to_numeric(prim["pearson_delta_mean"], errors="coerce")
    prim = prim.dropna(subset=["pearson_delta_mean"]).sort_values("pearson_delta_mean", ascending=True).tail(10)

    y_b = np.arange(len(prim))
    bar_cols = []
    for m in prim["method"]:
        ms = str(m)
        if "lusc_bulk" in ms:
            bar_cols.append(OKABE_ITO["green"])
        elif ms.startswith("B"):
            bar_cols.append(OKABE_ITO["blue"])
        else:
            bar_cols.append(OKABE_ITO["orange"])
    means_b = prim["pearson_delta_mean"].to_numpy(dtype=float)
    lo_b = pd.to_numeric(prim.get("pearson_delta_ci_low", prim["pearson_delta_mean"]), errors="coerce").fillna(prim["pearson_delta_mean"]).to_numpy(dtype=float)
    hi_b = pd.to_numeric(prim.get("pearson_delta_ci_high", prim["pearson_delta_mean"]), errors="coerce").fillna(prim["pearson_delta_mean"]).to_numpy(dtype=float)
    xerr_b = np.vstack([np.maximum(0.0, means_b - lo_b), np.maximum(0.0, hi_b - means_b)])

    ax_b.barh(y_b, means_b, xerr=xerr_b, color=bar_cols, height=0.66, capsize=2.5, edgecolor="#333333", linewidth=0.55, error_kw={"lw": 0.9, "color": "#333333"})
    ax_b.axvline(0.0, color="#333333", linewidth=0.8)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([_compact_tier2_label(str(m)) for m in prim["method"]], fontsize=7.3)
    ax_b.set_xlabel("Mean Pearson Δ (95% Bootstrap CI)")
    ax_b.set_title("Tier 2 Unseen Bulk LUSC (n=31 Primary)", loc="left")
    for yi, v, hi_v in zip(y_b, means_b, hi_b):
        ax_b.text(max(v, hi_v) + 0.005, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.0)
    ax_b.set_xlim(min(-0.02, float(np.min(lo_b)) - 0.01), max(0.295, float(np.max(hi_b)) + 0.075))
    handles_b = [
        mpatches.Patch(facecolor=OKABE_ITO["green"], label="Calibrated LUSC Bulk"),
        mpatches.Patch(facecolor=OKABE_ITO["blue"], label="In-domain Baselines"),
        mpatches.Patch(facecolor=OKABE_ITO["orange"], label="Naive Pretrained"),
    ]
    ax_b.legend(handles=handles_b, loc="lower right", fontsize=6.7, framealpha=0.95)
    style_axis(ax_b, grid_axis="x")

    # --- Panel C: Tier 2 Stratified Performance by Biological Modality ---
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "C", x=-0.14, y=1.06)

    target_strata = [s for s in STRATUM_LABELS if s in set(strat_all["stratum"].astype(str))]
    cand_methods = [
        m
        for m in ("cellgemma_lusc_bulk_loso", "B2_mean_shift_loso", "cellgemma_rpe1__replogle_depth_S12142", "cellgemma_tahoe__raw_log2cpm")
        if m in set(strat_all["method"].astype(str))
    ]
    if not cand_methods:
        cand_methods = list(prim["method"].astype(str).tail(3))
    m_colors = [OKABE_ITO["green"], OKABE_ITO["blue"], OKABE_ITO["purple"], OKABE_ITO["orange"]]
    x_c = np.arange(len(target_strata))
    width = 0.78 / max(1, len(cand_methods))

    for m_i, m_name in enumerate(cand_methods):
        sub_m = strat_all[strat_all["method"] == m_name].set_index("stratum")
        vals = [float(sub_m.loc[s, "pearson_delta_mean"]) if s in sub_m.index else 0.0 for s in target_strata]
        offset = (m_i - (len(cand_methods) - 1) / 2.0) * width
        ax_c.bar(x_c + offset, vals, width=width * 0.92, color=m_colors[m_i % len(m_colors)], edgecolor="#333333", linewidth=0.5, label=_short_method_label(m_name))

    ax_c.axhline(0.0, color="#333333", linewidth=0.8)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([STRATUM_LABELS[s] for s in target_strata], fontsize=7.2)
    ax_c.set_ylim(min(-0.11, ax_c.get_ylim()[0] - 0.01), max(0.295, ax_c.get_ylim()[1] + 0.06))
    ax_c.set_ylabel("Mean Pearson Δ")
    ax_c.set_title("Tier 2 Performance Stratified by Biological Modality", loc="left")
    ax_c.legend(loc="upper right", fontsize=6.6, ncol=1, framealpha=0.95)
    style_axis(ax_c, grid_axis="y")

    # --- Panel D: Representative DEG Heatmap (from OOF .npz or contrasts .npz) OR Paired Per-Contrast Scatter ---
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "D", x=-0.14, y=1.06)

    rendered_heatmap = False
    oof_path = artifacts.cal_loso_oof_npz or artifacts.cal_loco_oof_npz
    if oof_path is not None and Path(oof_path).is_file():
        try:
            with np.load(oof_path, allow_pickle=True) as oof_npz:
                pred_mat = np.asarray(oof_npz["pred_deltas"], dtype=np.float32) if "pred_deltas" in oof_npz else None
                obs_mat = np.asarray(oof_npz["true_deltas"], dtype=np.float32) if "true_deltas" in oof_npz else None
                genes: list[str] | None = [str(g) for g in oof_npz["genes"].tolist()] if "genes" in oof_npz else None
                row_mask = np.ones(pred_mat.shape[0], dtype=bool) if pred_mat is not None else None
                if row_mask is not None:
                    if "covered_mask" in oof_npz:
                        row_mask &= np.asarray(oof_npz["covered_mask"], dtype=bool)
                    if "is_unseen_cell_line" in oof_npz:
                        row_mask &= np.asarray(oof_npz["is_unseen_cell_line"], dtype=bool)
                    if "is_bonus" in oof_npz:
                        row_mask &= ~np.asarray(oof_npz["is_bonus"], dtype=bool)
                    if "is_exploratory" in oof_npz:
                        row_mask &= ~np.asarray(oof_npz["is_exploratory"], dtype=bool)

            # Fallback to tier2_lusc_contrasts.npz if OOF NPZ lacks true_deltas or genes
            if (obs_mat is None or genes is None) and artifacts.tier2_contrasts_npz is not None and Path(artifacts.tier2_contrasts_npz).is_file():
                import json

                with np.load(artifacts.tier2_contrasts_npz, allow_pickle=True) as c_npz:
                    if obs_mat is None and "delta_lfc" in c_npz:
                        obs_mat = np.asarray(c_npz["delta_lfc"], dtype=np.float32)
                    if genes is None:
                        if "genes" in c_npz:
                            genes = [str(g) for g in c_npz["genes"].tolist()]
                        elif "metadata_json" in c_npz:
                            meta_c = json.loads(str(c_npz["metadata_json"].item()))
                            genes = [str(g) for g in meta_c.get("genes", [])]

            if (
                obs_mat is not None
                and pred_mat is not None
                and genes is not None
                and obs_mat.ndim == 2
                and pred_mat.ndim == 2
                and obs_mat.shape[1] == pred_mat.shape[1]
                and len(genes) == obs_mat.shape[1]
            ):
                if row_mask is not None and row_mask.shape[0] == pred_mat.shape[0] and int(np.sum(row_mask)) >= 2:
                    if obs_mat.shape[0] == pred_mat.shape[0]:
                        obs_sel = obs_mat[row_mask]
                        pred_sel = pred_mat[row_mask]
                    else:
                        n_show = min(obs_mat.shape[0], pred_mat.shape[0])
                        obs_sel, pred_sel = obs_mat[:n_show], pred_mat[:n_show]
                else:
                    n_show = min(obs_mat.shape[0], pred_mat.shape[0])
                    obs_sel, pred_sel = obs_mat[:n_show], pred_mat[:n_show]

                # Pick up to 6 contrasts with strongest observed DEG dynamic range & top-20 variable DEGs;
                # row-standardize each contrast (z-score clipped to [-2.5, +2.5]) so directional concordance
                # between raw Observed LFC and shrinkage-calibrated OOF LFC is immediately legible.
                k_c = min(6, obs_sel.shape[0])
                c_order = np.argsort(-np.nanstd(obs_sel, axis=1))[:k_c]
                obs_sub = obs_sel[c_order]
                pred_sub = pred_sel[c_order]
                var_rank = np.argsort(-np.nanstd(obs_sub, axis=0))[: min(20, obs_sub.shape[1])]
                z_obs = _row_zscore_clipped(obs_sub[:, var_rank], clip=2.5)
                z_pred = _row_zscore_clipped(pred_sub[:, var_rank], clip=2.5)
                mat = np.vstack([z_obs, z_pred])
                im = ax_d.imshow(mat, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
                ax_d.axhline(k_c - 0.5, color="black", linewidth=1.8)
                ax_d.set_xticks(np.arange(len(var_rank)))
                ax_d.set_xticklabels([genes[g] for g in var_rank], rotation=60, ha="right", fontsize=6.2)
                ax_d.set_yticks([k_c / 2 - 0.5, k_c + k_c / 2 - 0.5])
                ax_d.set_yticklabels(["Observed\nLFC", "Calibrated\nOOF LFC"], fontsize=7.5)
                ax_d.set_title("Top-20 LUSC DEGs (z-scored; raw OOF shrinkage-calibrated)", loc="left", fontsize=8.8)
                cbar = fig.colorbar(im, ax=ax_d, fraction=0.045, pad=0.03)
                cbar.set_label("Normalized LFC (per-contrast z-score)", fontsize=7.2)
                rendered_heatmap = True
        except Exception:
            rendered_heatmap = False

    if not rendered_heatmap:
        pc_frames = [df for df in (artifacts.tier2_decoder_sweep, artifacts.tier2_baselines_per_contrast, artifacts.cal_per_contrast) if df is not None]
        if pc_frames:
            pc_all = _filter_unseen_primary(pd.concat(pc_frames, ignore_index=True))
            if {"method", "contrast_id", "pearson_delta"} <= set(pc_all.columns):
                pc_all = pc_all.drop_duplicates(subset=["method", "contrast_id"], keep="last")
                avail_m = set(pc_all["method"].astype(str))
                m_cal = "cellgemma_lusc_bulk_loso" if "cellgemma_lusc_bulk_loso" in avail_m else str(prim["method"].iloc[-1])
                m_pre = "cellgemma_tahoe__raw_log2cpm" if "cellgemma_tahoe__raw_log2cpm" in avail_m else (
                    "cellgemma_rpe1__replogle_depth_S12142" if "cellgemma_rpe1__replogle_depth_S12142" in avail_m else str(prim["method"].iloc[0])
                )
                sub_cal = pc_all[pc_all["method"].astype(str) == m_cal][["contrast_id", "pearson_delta"]].rename(columns={"pearson_delta": "y_cal"})
                sub_pre = pc_all[pc_all["method"].astype(str) == m_pre][["contrast_id", "pearson_delta"]].rename(columns={"pearson_delta": "x_pre"})
                merged = pd.merge(sub_pre, sub_cal, on="contrast_id", how="inner")
                merged["x_pre"] = pd.to_numeric(merged["x_pre"], errors="coerce")
                merged["y_cal"] = pd.to_numeric(merged["y_cal"], errors="coerce")
                merged = merged.dropna(subset=["x_pre", "y_cal"])
                if not merged.empty:
                    x_p = merged["x_pre"].to_numpy(dtype=float)
                    y_p = merged["y_cal"].to_numpy(dtype=float)
                    ax_d.scatter(x_p, y_p, c=OKABE_ITO["green"], s=34, alpha=0.82, edgecolors="#333333", linewidth=0.45)
                    lo_d = min(float(np.min(x_p)), float(np.min(y_p)), -0.05) - 0.03
                    hi_d = max(float(np.max(x_p)), float(np.max(y_p)), 0.25) + 0.03
                    ax_d.plot([lo_d, hi_d], [lo_d, hi_d], "--", color=OKABE_ITO["grey"], linewidth=1.1)
                    ax_d.set_xlim(lo_d, hi_d)
                    ax_d.set_ylim(lo_d, hi_d)
                    ax_d.set_xlabel(f"{_short_method_label(m_pre)} Pearson Δ")
                    ax_d.set_ylabel(f"{_short_method_label(m_cal)} Pearson Δ")
                    ax_d.set_title("Per-Contrast Lift: Calibrated vs Naive Pretrained", loc="left")
                    n_up = int(np.sum(y_p > x_p))
                    ax_d.text(
                        0.05,
                        0.93,
                        f"Improved: {n_up}/{len(x_p)} contrasts\nMean gain: {np.mean(y_p - x_p):+.4f}",
                        transform=ax_d.transAxes,
                        va="top",
                        fontsize=7.6,
                        bbox={"boxstyle": "round,pad=0.35", "facecolor": OKABE_ITO["pale_green"], "edgecolor": OKABE_ITO["green"], "linewidth": 0.8},
                    )
                    style_axis(ax_d, grid_axis="both")
                else:
                    ax_d.axis("off")
                    ax_d.text(0.5, 0.5, "Per-contrast paired data unavailable", ha="center", va="center")
            else:
                ax_d.axis("off")
                ax_d.text(0.5, 0.5, "Per-contrast paired data unavailable", ha="center", va="center")
        else:
            ax_d.axis("off")
            ax_d.text(0.5, 0.5, "Per-contrast paired data unavailable", ha="center", va="center")

    return save_figure(fig, out_dir, "figure2_tier1_tier2_benchmark", formats=formats, dpi=dpi, media_png_dir=media_png_dir)


# ---------------------------------------------------------------------------
# FIGURE 3: Assay-Adapted LUSC Bulk ExpressionDecoder Calibration
# ---------------------------------------------------------------------------


def render_figure_3(
    artifacts: PaperArtifacts,
    out_dir: str | Path,
    *,
    formats: Sequence[str] = DEFAULT_EXPORT_FORMATS,
    dpi: int = 300,
    media_png_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Render Figure 3: LUSC bulk ExpressionDecoder calibration, alpha sweep, exposure bias & LOSO/LOCO."""
    if not artifacts.has_figure_3_inputs():
        raise ValueError("Figure 3 requires Tier 2 calibration alpha-sweep and benchmark summary CSVs.")
    assert artifacts.cal_alpha_sweep is not None

    apply_publication_style(font_scale=1.0)
    fig = plt.figure(figsize=(12.2, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.32)

    strat = artifacts.cal_benchmark_by_stratum
    if strat is None and artifacts.cal_per_contrast is not None:
        g_cols = [c for c in ("pearson_delta", "calibration_slope", "deg_mae", "overprediction_rate") if c in artifacts.cal_per_contrast.columns]
        strat = artifacts.cal_per_contrast.groupby("method", as_index=False)[g_cols].mean()
        strat = strat.rename(columns={c: f"{c}_mean" for c in g_cols})
        strat["stratum"] = "overall_unseen_primary"
    assert strat is not None

    prim = strat[strat["stratum"] == "overall_unseen_primary"].copy()
    if prim.empty:
        prim = strat.drop_duplicates(subset=["method"]).copy()

    # --- Panel A: Calibration Slope vs Overprediction Rate Pareto ---
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "A", x=-0.14, y=1.06)

    if "calibration_slope_mean" in prim.columns and "overprediction_rate_mean" in prim.columns:
        plot_a = prim.copy()
        plot_a["calibration_slope_mean"] = pd.to_numeric(plot_a["calibration_slope_mean"], errors="coerce")
        plot_a["overprediction_rate_mean"] = pd.to_numeric(plot_a["overprediction_rate_mean"], errors="coerce")
        plot_a = plot_a.dropna(subset=["calibration_slope_mean", "overprediction_rate_mean"])
        # Filter to CellGemma decoders & calibration ablations (exclude zero-delta / non-decoder baselines)
        dec_mask = plot_a["method"].astype(str).str.startswith(("cellgemma_", "ablation_"))
        if dec_mask.any():
            plot_a = plot_a[dec_mask]

        highlight_methods = {
            "cellgemma_lusc_bulk_loso",
            "cellgemma_lusc_bulk_loco",
            "ablation_lusc_bulk_loso__ground_truth_ranked",
            "cellgemma_rpe1__replogle_depth_S12142",
            "cellgemma_tahoe__raw_log2cpm",
            "cellgemma_l1000__raw_log2cpm",
        }
        label_offsets: dict[str, tuple[float, float]] = {
            "cellgemma_lusc_bulk_loso": (10, 12),
            "cellgemma_lusc_bulk_loco": (10, -14),
            "ablation_lusc_bulk_loso__ground_truth_ranked": (10, -4),
            "cellgemma_l1000__raw_log2cpm": (10, 4),
            "cellgemma_tahoe__raw_log2cpm": (-36, 18),
            "cellgemma_rpe1__replogle_depth_S12142": (12, 16),
        }
        for _, row in plot_a.iterrows():
            m = str(row["method"])
            sx = float(row["calibration_slope_mean"])
            sy = float(row["overprediction_rate_mean"])
            is_cal = "lusc_bulk" in m and not m.startswith("ablation_")
            is_gt = "ground_truth_ranked" in m
            is_hi = m in highlight_methods or len(plot_a) <= 8
            col = OKABE_ITO["green"] if is_cal else (OKABE_ITO["vermilion"] if is_gt else OKABE_ITO["orange"])
            mk = "D" if is_cal else ("s" if is_gt else "o")
            ax_a.scatter(
                sx,
                sy,
                color=col,
                marker=mk,
                s=62 if is_hi else 28,
                alpha=0.95 if is_hi else 0.45,
                edgecolors="#333333",
                linewidth=0.6 if is_hi else 0.35,
                zorder=5 if is_hi else 3,
            )
            if is_hi:
                ofs = label_offsets.get(m, (8, 6))
                ax_a.annotate(
                    _short_method_label(m),
                    (sx, sy),
                    xytext=ofs,
                    textcoords="offset points",
                    fontsize=6.3,
                    fontweight="bold" if is_cal or is_gt else "normal",
                    color=OKABE_ITO["black"],
                    arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.65, "shrinkA": 0, "shrinkB": 3},
                )
        ax_a.axvline(1.0, linestyle="--", color=OKABE_ITO["grey"], linewidth=1.0, label="Ideal slope = 1.0")
        y_max_a = max(0.092, float(plot_a["overprediction_rate_mean"].max()) * 1.15)
        ax_a.set_ylim(-0.004, y_max_a)
        ax_a.set_xlabel("OLS Calibration Slope (Ideal = 1.0)")
        ax_a.set_ylabel("Overprediction Rate P(|pred| > |obs|)")
        ax_a.set_title("Calibration Fidelity: Calibrated vs Pretrained", loc="left")
        handles_a = [
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=OKABE_ITO["green"], markeredgecolor="#333333", markersize=6.5, label="Calibrated LUSC Bulk"),
            plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=OKABE_ITO["vermilion"], markeredgecolor="#333333", markersize=6.0, label="GT-Ranked Exposure"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OKABE_ITO["orange"], markeredgecolor="#333333", markersize=6.0, label="Naive Pretrained / Other"),
            plt.Line2D([0], [0], linestyle="--", color=OKABE_ITO["grey"], lw=1.0, label="Ideal slope = 1.0"),
        ]
        ax_a.legend(handles=handles_a, loc="upper right", fontsize=6.4, framealpha=0.95)
        style_axis(ax_a, grid_axis="both")
    else:
        ax_a.axis("off")
        ax_a.text(0.5, 0.5, "Calibration slope/overprediction columns unavailable", ha="center", va="center")

    # --- Panel B: Asymmetric Loss Penalty alpha Sweep ---
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "B", x=-0.14, y=1.06)

    al = artifacts.cal_alpha_sweep.copy()
    al["alpha"] = pd.to_numeric(al["alpha"], errors="coerce")
    al = al.dropna(subset=["alpha"]).sort_values("alpha")
    schemes = list(al["cv_scheme"].astype(str).unique()) if "cv_scheme" in al.columns else ["loso"]
    al_cols = [OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["purple"]]
    al_mks = ["o", "s", "^"]
    ax_b2 = ax_b.twinx()

    for idx, sch in enumerate(schemes):
        sub_s = al[al["cv_scheme"].astype(str) == sch] if "cv_scheme" in al.columns else al
        xs = sub_s["alpha"].to_numpy(dtype=float)
        ys_r = pd.to_numeric(sub_s["pearson_delta_mean"], errors="coerce").to_numpy(dtype=float)
        ax_b.plot(xs, ys_r, marker=al_mks[idx % len(al_mks)], color=al_cols[idx % len(al_cols)], linewidth=1.7, label=f"{sch.upper()} Pearson Δ")
        if "overprediction_rate_mean" in sub_s.columns:
            ys_o = pd.to_numeric(sub_s["overprediction_rate_mean"], errors="coerce").to_numpy(dtype=float)
            ax_b2.plot(xs, ys_o, linestyle="--", marker=al_mks[idx % len(al_mks)], color=OKABE_ITO["vermilion"], alpha=0.8, linewidth=1.3, label=f"{sch.upper()} Overpred")

    ax_b.set_xscale("log")
    ax_b.set_xticks([1, 5, 10, 25, 50])
    ax_b.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    # Add generous top headroom on BOTH y-axes so upper-left legend floats cleanly above all curves
    lo1, hi1 = ax_b.get_ylim()
    span1 = max(hi1 - lo1, 1e-4)
    ax_b.set_ylim(lo1 - 0.04 * span1, hi1 + 0.34 * span1)
    lo2, hi2 = ax_b2.get_ylim()
    span2 = max(hi2 - lo2, 1e-4)
    ax_b2.set_ylim(lo2 - 0.04 * span2, hi2 + 0.38 * span2)
    ax_b.set_xlabel("Asymmetric Penalty α (Eq. M.10)")
    ax_b.set_ylabel("Mean Pearson Δ", color=OKABE_ITO["blue"])
    ax_b2.set_ylabel("Overprediction Rate", color=OKABE_ITO["vermilion"])
    ax_b2.spines["top"].set_visible(False)
    ax_b.set_title("Asymmetric Loss Sweep Across α ∈ {1, 5, 10, 25, 50}", loc="left")
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=6.4, framealpha=0.95)
    style_axis(ax_b, grid_axis="y")

    # --- Panel C: Exposure-Bias & Calibration Ablations ---
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "C", x=-0.16, y=1.06)

    ab_frames: list[pd.DataFrame] = []
    if artifacts.cal_ablations_per_contrast is not None and not artifacts.cal_ablations_per_contrast.empty:
        ab_frames.append(_filter_unseen_primary(artifacts.cal_ablations_per_contrast))
    if artifacts.cal_per_contrast is not None and not artifacts.cal_per_contrast.empty and "method" in artifacts.cal_per_contrast.columns:
        ref_loso = _filter_unseen_primary(artifacts.cal_per_contrast)
        ref_loso = ref_loso[ref_loso["method"].astype(str) == "cellgemma_lusc_bulk_loso"]
        if not ref_loso.empty:
            ab_frames.append(ref_loso)

    if ab_frames:
        ab_df = pd.concat(ab_frames, ignore_index=True)
        grp_col = "ablation" if "ablation" in ab_df.columns else "method"
        if "contrast_id" in ab_df.columns:
            ab_df = ab_df.drop_duplicates(subset=[grp_col, "contrast_id"], keep="last")
        ab_df["pearson_delta"] = pd.to_numeric(ab_df["pearson_delta"], errors="coerce")
        if "calibration_slope" in ab_df.columns:
            ab_df["calibration_slope"] = pd.to_numeric(ab_df["calibration_slope"], errors="coerce")
        if "overprediction_rate" in ab_df.columns:
            ab_df["overprediction_rate"] = pd.to_numeric(ab_df["overprediction_rate"], errors="coerce")
        ab_sum = ab_df.groupby(grp_col, as_index=False).agg(
            pearson=("pearson_delta", "mean"),
            slope=("calibration_slope", "mean") if "calibration_slope" in ab_df.columns else ("pearson_delta", "mean"),
            overpred=("overprediction_rate", "mean") if "overprediction_rate" in ab_df.columns else ("pearson_delta", "mean"),
        ).dropna(subset=["pearson"]).sort_values("pearson", ascending=True)
        y_c = np.arange(len(ab_sum))
        c_bars = [
            OKABE_ITO["vermilion"]
            if "ground_truth" in str(m)
            else (
                OKABE_ITO["green"]
                if (str(m) == "cellgemma_lusc_bulk_loso" or "generated" in str(m))
                else OKABE_ITO["sky"]
            )
            for m in ab_sum[grp_col]
        ]
        ax_c.barh(y_c, ab_sum["pearson"].to_numpy(dtype=float), color=c_bars, height=0.62, edgecolor="#333333", linewidth=0.55)
        ax_c.set_yticks(y_c)
        ax_c.set_yticklabels([_short_method_label(str(m)) for m in ab_sum[grp_col]], fontsize=6.9)
        ax_c.set_xlabel("Mean Pearson Δ")
        ax_c.set_title("Stage 1 Exposure-Bias & Post-Hoc Ablations", loc="left")
        for yi, (_, rr) in enumerate(ab_sum.iterrows()):
            slope_txt = f" | slope={rr['slope']:.2f}" if np.isfinite(rr["slope"]) else ""
            ax_c.text(float(rr["pearson"]) + 0.004, yi, f"r={rr['pearson']:.3f}{slope_txt}", va="center", fontsize=6.6)
        ax_c.set_xlim(min(0.0, float(ab_sum["pearson"].min()) - 0.01), max(0.275, float(ab_sum["pearson"].max()) + 0.115))
        style_axis(ax_c, grid_axis="x")
    else:
        ax_c.axis("off")
        ax_c.text(0.5, 0.5, "Calibration ablation CSV unavailable", ha="center", va="center")

    # --- Panel D: LOSO vs LOCO Generalization & Optional Quarantined HCC15 Cross-Assay Audit ---
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "D", x=-0.14, y=1.06)

    bars_d: list[tuple[str, float, str]] = []
    for m_key, lbl, col in (
        ("cellgemma_lusc_bulk_loso", "LUSC Bulk\n(LOSO)", OKABE_ITO["green"]),
        ("cellgemma_lusc_bulk_loco", "LUSC Bulk\n(LOCO)", OKABE_ITO["blue"]),
        ("cellgemma_rpe1__replogle_depth_S12142", "Best Naive\n(RPE1)", OKABE_ITO["orange"]),
        ("cellgemma_tahoe__raw_log2cpm", "Default\n(Tahoe)", OKABE_ITO["purple"]),
    ):
        sub_m = prim[prim["method"] == m_key]
        if not sub_m.empty:
            bars_d.append((lbl, float(sub_m["pearson_delta_mean"].iloc[0]), col))

    has_hcc15 = False
    hc_r: float | None = None
    if artifacts.cal_hcc15_audit is not None and not artifacts.cal_hcc15_audit.empty and "pearson_delta" in artifacts.cal_hcc15_audit.columns:
        vals_hc = pd.to_numeric(artifacts.cal_hcc15_audit["pearson_delta"], errors="coerce").dropna()
        if not vals_hc.empty:
            hc_r = float(vals_hc.mean())
    elif isinstance((artifacts.cal_summary or {}).get("quarantined_hcc15_audit"), Mapping):
        raw_hc = (artifacts.cal_summary or {})["quarantined_hcc15_audit"].get("mean_pearson_delta")
        if raw_hc is not None and np.isfinite(float(raw_hc)):
            hc_r = float(raw_hc)
    if hc_r is not None:
        bars_d.append(("Quarantined\nHCC15 L1000", hc_r, OKABE_ITO["grey"]))
        has_hcc15 = True

    x_d = np.arange(len(bars_d))
    ax_d.bar(x_d, [b[1] for b in bars_d], color=[b[2] for b in bars_d], width=0.58, edgecolor="#333333", linewidth=0.55)
    ax_d.axhline(0.0, color="#333333", linewidth=0.8)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([b[0] for b in bars_d], fontsize=7.3)
    ax_d.set_ylabel("Mean Pearson Δ")
    ax_d.set_title(
        "LOSO vs LOCO Parity & Quarantined HCC-15 Audit" if has_hcc15 else "LOSO vs LOCO Parity vs Naive Pretrained",
        loc="left",
    )
    for xi, (_, val, _) in enumerate(bars_d):
        ax_d.text(xi, val + (0.005 if val >= 0 else -0.012), f"{val:.4f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=7.2, fontweight="bold")
    ax_d.set_ylim(min(-0.02, min((b[1] for b in bars_d), default=0.0) - 0.02), max(0.20, max((b[1] for b in bars_d), default=0.16) + 0.035))
    style_axis(ax_d, grid_axis="y")

    return save_figure(fig, out_dir, "figure3_lusc_decoder_calibration", formats=formats, dpi=dpi, media_png_dir=media_png_dir)


# ---------------------------------------------------------------------------
# FIGURE 4: Tier 3 Clinical LUSC Therapy Shifts & T-Cell-Stratified Delta_leak
# ---------------------------------------------------------------------------


def render_figure_4(
    artifacts: PaperArtifacts,
    out_dir: str | Path,
    *,
    formats: Sequence[str] = DEFAULT_EXPORT_FORMATS,
    dpi: int = 300,
    media_png_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Render Figure 4: Tier 3 clinical LUSC 6-decoder comparison, Delta_leak & Stage 1 memorization."""
    if not artifacts.has_figure_4_inputs():
        raise ValueError("Figure 4 requires tier3_eval_summary.json and delta_leak_by_decoder.")
    assert artifacts.tier3_eval_summary is not None

    t3 = artifacts.tier3_eval_summary
    dec_sum: Mapping[str, Mapping[str, Any]] = t3["decoder_summaries"]
    dl_map: Mapping[str, Mapping[str, Any]] = artifacts.tier3_delta_leak or t3["delta_leak_by_decoder"]
    decs = [d for d in TIER3_DECODER_ORDER if d in dec_sum]

    apply_publication_style(font_scale=1.0)
    fig = plt.figure(figsize=(13.0, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.22, 1.0], hspace=0.46, wspace=0.30)

    # --- Panel A: Seen GSE176021 vs Unseen t_nk Across All 6 Decoders with Delta_leak [95% CI] ---
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "A", x=-0.12, y=1.07)

    x_a = np.arange(len(decs))
    w = 0.36
    seen_vals = [float(dl_map[d]["leakage_mean_pearson"]) for d in decs]
    unseen_vals = [float(dl_map[d]["unseen_mean_pearson"]) for d in decs]
    deltas = [float(dl_map[d]["delta_leak_pearson"]) for d in decs]
    ci_lo = [float(dl_map[d]["delta_leak_ci_low"]) for d in decs]
    ci_hi = [float(dl_map[d]["delta_leak_ci_high"]) for d in decs]

    ax_a.bar(x_a - w / 2, seen_vals, width=w, color=OKABE_ITO["vermilion"], edgecolor="#333333", linewidth=0.6, label="Seen GSE176021 CD3+ T cells (n=4)")
    ax_a.bar(x_a + w / 2, unseen_vals, width=w, color=OKABE_ITO["blue"], edgecolor="#333333", linewidth=0.6, label="Unseen clinical t_nk (n=164)")
    ax_a.axhline(0.0, color="#333333", linewidth=0.8)

    for xi, sv, dv, lo, hi in zip(x_a, seen_vals, deltas, ci_lo, ci_hi):
        sig = "*" if lo > 0.0 else "n.s."
        tag = f"Δ={dv:+.3f}\n[{lo:+.2f},{hi:+.2f}] {sig}"
        y_txt = max(sv, 0.04) + 0.015
        ax_a.text(xi, y_txt, tag, ha="center", va="bottom", fontsize=6.4, fontweight="bold" if lo > 0.0 else "normal", color=OKABE_ITO["vermilion"] if lo > 0.0 else OKABE_ITO["slate"])

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([TIER3_DECODER_LABELS[d] for d in decs], fontsize=6.6)
    ax_a.set_ylim(-0.03, 0.505)
    ax_a.set_ylabel("Mean Pearson Δ (T/NK Compartment)")
    ax_a.set_title("T-Cell-Stratified Training Leakage Control (Δ_leak)", loc="left")
    ax_a.legend(loc="upper right", fontsize=6.8, framealpha=0.95)
    style_axis(ax_a, grid_axis="y")

    # --- Panel B: Stage 1 Residual vs Global Prior Decomposition ---
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "B", x=-0.14, y=1.07)

    groups_b = ["Seen\nGSE176021 (n=4)", "Unseen\nt_nk (n=164)", "Overall\nUnseen (n=491)"]
    tisch_prior = [
        float(dec_sum["tisch_prior_only"]["leakage_t_nk_mean_pearson"]),
        float(dec_sum["tisch_prior_only"]["unseen_t_nk_mean_pearson"]),
        float(dec_sum["tisch_prior_only"]["unseen_mean_pearson"]),
    ]
    tisch_res = [
        float(dec_sum["tisch_mean_global"]["leakage_t_nk_mean_pearson"]) - tisch_prior[0],
        float(dec_sum["tisch_mean_global"]["unseen_t_nk_mean_pearson"]) - tisch_prior[1],
        float(dec_sum["tisch_mean_global"]["unseen_mean_pearson"]) - tisch_prior[2],
    ]
    tahoe_prior = [
        float(dec_sum["tahoe_prior_only"]["leakage_t_nk_mean_pearson"]),
        float(dec_sum["tahoe_prior_only"]["unseen_t_nk_mean_pearson"]),
        float(dec_sum["tahoe_prior_only"]["unseen_mean_pearson"]),
    ]
    tahoe_res = [
        float(dec_sum["tahoe_mean_global"]["leakage_t_nk_mean_pearson"]) - tahoe_prior[0],
        float(dec_sum["tahoe_mean_global"]["unseen_t_nk_mean_pearson"]) - tahoe_prior[1],
        float(dec_sum["tahoe_mean_global"]["unseen_mean_pearson"]) - tahoe_prior[2],
    ]

    x_b = np.arange(len(groups_b))
    wb = 0.33
    ax_b.bar(x_b - wb / 2, tisch_prior, width=wb, color=OKABE_ITO["sky"], edgecolor="#333333", linewidth=0.55, label="Global prior only (TISCH)")
    ax_b.bar(x_b - wb / 2, tisch_res, bottom=tisch_prior, width=wb, color=OKABE_ITO["blue"], edgecolor="#333333", linewidth=0.55, label="+ Stage 1 residual (TISCH)")
    ax_b.bar(x_b + wb / 2, tahoe_prior, width=wb, color=OKABE_ITO["pale_orange"], edgecolor="#333333", linewidth=0.55, label="Global prior only (Tahoe)")
    ax_b.bar(x_b + wb / 2, tahoe_res, bottom=tahoe_prior, width=wb, color=OKABE_ITO["orange"], edgecolor="#333333", linewidth=0.55, label="+ Stage 1 residual (Tahoe)")
    ax_b.axhline(0.0, color="#333333", linewidth=0.8)

    for xi, tp, tr, hp, hr in zip(x_b, tisch_prior, tisch_res, tahoe_prior, tahoe_res):
        ax_b.text(xi - wb / 2, max(tp, tp + tr) + 0.012, f"{tr:+.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OKABE_ITO["blue"])
        ax_b.text(xi + wb / 2, max(hp, hp + hr) + 0.012, f"{hr:+.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OKABE_ITO["vermilion"])

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(groups_b, fontsize=7.6)
    ax_b.set_ylim(-0.02, 0.42)
    ax_b.set_ylabel("Mean Pearson Δ (Prior + Stage 1 Lift)")
    ax_b.set_title("Stage 1 Residual vs Global Prior Decomposition", loc="left")
    ax_b.legend(loc="upper right", fontsize=6.6, ncol=1)
    style_axis(ax_b, grid_axis="y")

    # --- Panel C: Unseen Per-Compartment & Chemo-Only Heatmap Across All 6 Decoders ---
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "C", x=-0.12, y=1.08)

    comp_order = ["epithelial_tumor", "b_plasma", "whole_tme", "myeloid", "stromal", "t_nk"]
    comp_labels = ["Epithelial\n(n=6)", "B/Plasma\n(n=152)", "Whole TME\n(n=6)", "Myeloid\n(n=157)", "Stromal\n(n=6)", "Unseen T/NK\n(n=164)", "Chemo-Only\n(n=21)"]
    mat_c = np.zeros((len(decs), len(comp_order) + 1), dtype=float)
    for r_i, d in enumerate(decs):
        non_t = dl_map[d].get("non_t_cell_unseen_summary", {})
        for c_i, comp in enumerate(comp_order):
            if comp == "t_nk":
                mat_c[r_i, c_i] = float(dl_map[d]["unseen_mean_pearson"])
            else:
                mat_c[r_i, c_i] = float(non_t.get(comp, {}).get("mean_pearson_delta", float("nan")))
        mat_c[r_i, -1] = float(dec_sum[d].get("chemo_only_mean_pearson", float("nan")))

    im = ax_c.imshow(mat_c, cmap="RdBu_r", vmin=-0.15, vmax=0.15, aspect="auto")
    ax_c.set_xticks(np.arange(len(comp_labels)))
    ax_c.set_xticklabels(comp_labels, fontsize=7.0)
    ax_c.set_yticks(np.arange(len(decs)))
    ax_c.set_yticklabels([TIER3_DECODER_SHORT[d] for d in decs], fontsize=7.4)
    ax_c.set_title("Unseen Clinical Pearson Δ by Compartment & Chemo-Only Arm", loc="left")
    for r_i in range(mat_c.shape[0]):
        for c_i in range(mat_c.shape[1]):
            val = mat_c[r_i, c_i]
            txt_col = "white" if abs(val) > 0.095 else OKABE_ITO["black"]
            ax_c.text(c_i, r_i, f"{val:+.3f}", ha="center", va="center", fontsize=6.9, color=txt_col, fontweight="bold" if abs(val) >= 0.08 else "normal")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.038, pad=0.025)
    cbar.set_label("Mean Pearson Δ", fontsize=7.5)

    # --- Panel D: Cohort-Level Per-Contrast Distributions + Guarded Responder Separation ---
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "D", x=-0.14, y=1.08)

    if artifacts.tier3_per_contrast is not None and not artifacts.tier3_per_contrast.empty:
        pc = artifacts.tier3_per_contrast[artifacts.tier3_per_contrast["decoder_name"] == "tisch_mean_global"].copy()
        pc["pearson_delta"] = pd.to_numeric(pc["pearson_delta"], errors="coerce")
        cohort_groups = [
            ("GSE176021\nSeen T (n=4)", pc[pc["cohort_id"] == "GSE176021"]["pearson_delta"].dropna().to_numpy(), OKABE_ITO["vermilion"]),
            ("GSE207422\nUnseen (n=36)", pc[pc["cohort_id"] == "GSE207422"]["pearson_delta"].dropna().to_numpy(), OKABE_ITO["green"]),
            ("GSE243013\nIO+Chemo", pc[(pc["cohort_id"] == "GSE243013_vs_GSE154826") & (pc["is_primary_chemo_io"].astype(bool))]["pearson_delta"].dropna().to_numpy(), OKABE_ITO["blue"]),
            ("GSE243013\nChemo-only", pc[(pc["cohort_id"] == "GSE243013_vs_GSE154826") & (~pc["is_primary_chemo_io"].astype(bool))]["pearson_delta"].dropna().to_numpy(), OKABE_ITO["grey"]),
        ]
        rng = np.random.default_rng(42)
        positions = np.arange(len(cohort_groups))
        bp = ax_d.boxplot(
            [g[1] for g in cohort_groups],
            positions=positions,
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": OKABE_ITO["black"], "linewidth": 1.4},
            whiskerprops={"color": "#555555", "linewidth": 0.9},
            capprops={"color": "#555555", "linewidth": 0.9},
        )
        for patch, (_, vals, col) in zip(bp["boxes"], cohort_groups):
            patch.set_facecolor(col)
            patch.set_alpha(0.32)
            patch.set_edgecolor(col)
            patch.set_linewidth(1.1)
        for pos, (_, vals, col) in zip(positions, cohort_groups):
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax_d.scatter(pos + jitter, vals, color=col, s=11 if len(vals) > 20 else 30, alpha=0.55 if len(vals) > 20 else 0.92, edgecolors="white", linewidth=0.3)

        ax_d.axhline(0.0, color="#333333", linewidth=0.8)
        ax_d.set_xticks(positions)
        ax_d.set_xticklabels([g[0] for g in cohort_groups], fontsize=7.2)
        ax_d.set_ylabel("Per-Contrast Pearson Δ (TISCH + global)")
        ax_d.set_title("Cohort Distributions & Guarded Responder AUROC", loc="left")

        auroc_val = float(dec_sum["tisch"].get("mean_responder_auroc", 0.5))
        mse_bulk = float(dec_sum["lusc_bulk"]["unseen_mean_mse"])
        mse_tisch = float(dec_sum["tisch"]["unseen_mean_mse"])
        ax_d.text(
            0.97,
            0.96,
            f"Responder AUROC (paired GSE176021):\n  {auroc_val:.2f} (chance across all 6 decoders)\n"
            f"Unpaired shared-donor cohorts:\n  strictly guarded to NaN\n"
            f"Cross-assay LUSC Bulk MSE: {mse_bulk:.4f}\n  vs TISCH MSE: {mse_tisch:.4f} ({mse_bulk / mse_tisch:.1f}×)",
            transform=ax_d.transAxes,
            ha="right",
            va="top",
            fontsize=6.8,
            bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": "#C5CCD6", "linewidth": 0.8},
        )
        style_axis(ax_d, grid_axis="y")
    else:
        ax_d.axis("off")
        ax_d.text(0.5, 0.5, "Per-contrast Tier 3 records unavailable", ha="center", va="center")

    return save_figure(fig, out_dir, "figure4_tier3_clinical_leakage", formats=formats, dpi=dpi, media_png_dir=media_png_dir)


# ---------------------------------------------------------------------------
# FIGURE 5: Tier 4 Deployment Guidelines (Quantization, Truncation, M, K, Prior)
# ---------------------------------------------------------------------------


def render_figure_5(
    artifacts: PaperArtifacts,
    out_dir: str | Path,
    *,
    formats: Sequence[str] = DEFAULT_EXPORT_FORMATS,
    dpi: int = 300,
    media_png_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Render Figure 5: Tier 4 quantization Pareto, truncation +/-550 clamp, repeat-M, top-K & prior."""
    if not artifacts.has_figure_5_inputs():
        raise ValueError("Figure 5 requires all 5 Tier 4 ablation CSVs.")
    assert artifacts.tier4_quantization is not None
    assert artifacts.tier4_truncation is not None
    assert artifacts.tier4_repeat_m is not None
    assert artifacts.tier4_topk is not None
    assert artifacts.tier4_prior_mode is not None

    q_df = artifacts.tier4_quantization.copy()
    tr_df = artifacts.tier4_truncation.copy()
    rm_df = artifacts.tier4_repeat_m.copy()
    tk_df = artifacts.tier4_topk.copy()
    pm_df = artifacts.tier4_prior_mode.copy()

    apply_publication_style(font_scale=1.0)
    fig = plt.figure(figsize=(13.0, 8.8))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.30)

    # --- Panel A: Quantization Accuracy-VRAM Pareto & 16 GB T4 Hardware Fit ---
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "A", x=-0.13, y=1.07)

    t1_q = q_df[q_df["tier"] == "tier1"].set_index("precision")
    bf16_m3 = float(t1_q.loc["int8", "bf16_matched_m_pearson"]) if "int8" in t1_q.index else float(t1_q.loc["bf16", "pearson_delta_mean"])
    int8_r = float(t1_q.loc["int8", "pearson_delta_mean"])
    nf4_r = float(t1_q.loc["nf4", "pearson_delta_mean"])
    int8_vram = float(t1_q.loc["int8", "t4_peak_vram_gb"])
    nf4_vram = float(t1_q.loc["nf4", "t4_peak_vram_gb"])
    int8_tps = float(t1_q.loc["int8", "tokens_per_second"])
    nf4_tps = float(t1_q.loc["nf4", "tokens_per_second"])
    bf16_vram = 18.8

    ax_a.axvspan(0, 16.0, color=OKABE_ITO["pale_green"], alpha=0.45, zorder=0)
    ax_a.axvline(16.0, linestyle="--", color=OKABE_ITO["green"], linewidth=1.3, zorder=1)
    ax_a.text(15.6, 0.475, "16 GB T4\nLimit", ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=OKABE_ITO["green"])

    pts = [
        (nf4_vram, nf4_r, OKABE_ITO["blue"], "o", f"4-bit NF4 (M=3)\nr={nf4_r:.4f} (Δ={nf4_r - bf16_m3:+.4f})\nT4: {nf4_vram:.2f} GB | L4: {nf4_tps:.0f} tok/s", (-28, -46)),
        (int8_vram, int8_r, OKABE_ITO["green"], "s", f"TorchAO INT8 (M=3)\nr={int8_r:.4f} (Δ={int8_r - bf16_m3:+.4f})\nT4: {int8_vram:.2f} GB | L4: {int8_tps:.0f} tok/s", (-58, 14)),
        (bf16_vram, bf16_m3, OKABE_ITO["black"], "D", f"BF16 Ref (matched M=3)\nr={bf16_m3:.4f} (L4 24 GB)", (-92, -32)),
    ]
    for vx, vy, col, mk, txt, ofs in pts:
        ax_a.scatter(vx, vy, color=col, marker=mk, s=90, edgecolors="white", linewidth=0.9, zorder=5)
        ax_a.annotate(
            txt,
            (vx, vy),
            xytext=ofs,
            textcoords="offset points",
            fontsize=6.8,
            fontweight="bold",
            color=col,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": col, "linewidth": 0.7, "alpha": 0.94},
        )

    ax_a.scatter([nf4_vram, int8_vram], [0.5099, 0.5144], color=OKABE_ITO["vermilion"], marker="X", s=65, zorder=4)
    ax_a.annotate(
        "Missing RDKit canonical SMILES\n(Kekulized): r ≈ 0.510–0.514\n(-0.14 drop ≈ 50× NF4 quant loss)",
        (int8_vram, 0.5144),
        xytext=(12, 8),
        textcoords="offset points",
        fontsize=6.7,
        color=OKABE_ITO["vermilion"],
        arrowprops={"arrowstyle": "->", "color": OKABE_ITO["vermilion"], "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": OKABE_ITO["pale_red"], "edgecolor": OKABE_ITO["vermilion"], "linewidth": 0.75},
    )

    ax_a.set_xlim(9.5, 21.2)
    ax_a.set_ylim(0.465, 0.725)
    ax_a.set_xlabel("Peak GPU Memory Footprint (GB; Single-Seq T4 Fit vs L4 BF16)")
    ax_a.set_ylabel("Tier 1 SW 900 Mean Pearson Δ (n=10)")
    ax_a.set_title("Quantization Accuracy–VRAM Pareto & SMILES Guardrail", loc="left")
    style_axis(ax_a, grid_axis="both")

    # --- Panel B: Output Token Budget Truncation & HF Space >=550 Clamp Audit ---
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "B", x=-0.13, y=1.07)

    post = tr_df[tr_df["source"] == "posthoc_prefix"].copy()
    live = tr_df[tr_df["source"] == "live_550"].copy()
    post["budget_tokens"] = pd.to_numeric(post["budget_tokens"], errors="coerce")

    for clamp_flag, ls, mk, lbl_suffix in ((False, "-", "o", "Unclamped"), (True, "--", "^", "HF >=550 Clamp")):
        sub_t1 = post[(post["tier"] == "tier1") & (post["apply_truncation_clamp"].astype(bool) == clamp_flag)].sort_values("budget_tokens")
        sub_t3 = post[(post["tier"] == "tier3") & (post["apply_truncation_clamp"].astype(bool) == clamp_flag)].sort_values("budget_tokens")
        ax_b.plot(sub_t1["budget_tokens"], sub_t1["pearson_delta_mean"], linestyle=ls, marker=mk, color=OKABE_ITO["blue"], linewidth=1.6, label=f"Tier 1 post-hoc ({lbl_suffix})")
        ax_b.plot(sub_t3["budget_tokens"], sub_t3["leakage_t_nk_pearson"], linestyle=ls, marker=mk, color=OKABE_ITO["vermilion"], linewidth=1.6, label=f"Tier 3 GSE176021 ({lbl_suffix})")

    l_t1_u = float(live[(live["tier"] == "tier1") & (~live["apply_truncation_clamp"].astype(bool))]["pearson_delta_mean"].iloc[0])
    l_t1_c = float(live[(live["tier"] == "tier1") & (live["apply_truncation_clamp"].astype(bool))]["pearson_delta_mean"].iloc[0])
    l_t3_u = float(live[(live["tier"] == "tier3") & (~live["apply_truncation_clamp"].astype(bool))]["leakage_t_nk_pearson"].iloc[0])
    l_t3_c = float(live[(live["tier"] == "tier3") & (live["apply_truncation_clamp"].astype(bool))]["leakage_t_nk_pearson"].iloc[0])

    ax_b.scatter([550], [l_t1_u], color=OKABE_ITO["sky"], marker="D", s=58, edgecolors="#333333", linewidth=0.7, zorder=6, label="Live 550 (unclamped / clamped)")
    ax_b.scatter([550], [l_t1_c], color=OKABE_ITO["blue"], marker="D", s=58, edgecolors="#333333", linewidth=0.7, zorder=6)
    ax_b.scatter([550], [l_t3_u], color=OKABE_ITO["orange"], marker="D", s=58, edgecolors="#333333", linewidth=0.7, zorder=6)
    ax_b.scatter([550], [l_t3_c], color=OKABE_ITO["vermilion"], marker="D", s=58, edgecolors="#333333", linewidth=0.7, zorder=6)

    ax_b.annotate(f"Live 550 clamp\n+{l_t1_c - l_t1_u:.3f}", (550, l_t1_c), xytext=(14, 4), textcoords="offset points", fontsize=6.6, fontweight="bold", color=OKABE_ITO["blue"])
    ax_b.annotate(f"Live 550 leak\n+{l_t3_c - l_t3_u:.3f}", (550, l_t3_c), xytext=(14, -22), textcoords="offset points", fontsize=6.6, fontweight="bold", color=OKABE_ITO["vermilion"])

    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks([550, 1024, 2048, 4096, 8192])
    ax_b.set_xticklabels(["550", "1024", "2048", "4096", "8192"])
    ax_b.set_ylim(0.25, 0.67)
    ax_b.set_xlabel("Max Output Token Budget (log2 scale)")
    ax_b.set_ylabel("Mean Pearson Δ (Tier 1 / GSE176021)")
    ax_b.set_title("Token Truncation & HF Space >=550 Clamp Verification", loc="left")
    ax_b.legend(loc="center right", fontsize=6.4)
    style_axis(ax_b, grid_axis="both")

    # --- Panel C: Repeat-M Saturation Across Tiers 1-3 ---
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "C", x=-0.13, y=1.07)

    rm_specs = [
        ("tier1", "pearson_delta_mean", "pearson_delta_std", "Tier 1 SW 900 (n=100)", OKABE_ITO["blue"], "o"),
        ("tier3", "leakage_t_nk_pearson", None, "Tier 3 GSE176021 Leak (n=4)", OKABE_ITO["vermilion"], "s"),
        ("tier3", "pearson_delta_mean", "pearson_delta_std", "Tier 3 Unseen Clinical (n=491)", OKABE_ITO["green"], "^"),
        ("tier2", "pearson_delta_mean", "pearson_delta_std", "Tier 2 Unseen Bulk (n=31)", OKABE_ITO["orange"], "D"),
    ]
    for tier_k, mean_col, std_col, lbl, col, mk in rm_specs:
        sub_r = rm_df[rm_df["tier"] == tier_k].sort_values("m_requested")
        xs = sub_r["m_requested"].to_numpy(dtype=float)
        ys = pd.to_numeric(sub_r[mean_col], errors="coerce").to_numpy(dtype=float)
        yerr = pd.to_numeric(sub_r[std_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) if std_col else None
        ax_c.errorbar(xs, ys, yerr=yerr, marker=mk, color=col, linewidth=1.7, capsize=3.0, label=lbl)

    t1_m3 = float(rm_df[(rm_df["tier"] == "tier1") & (rm_df["m_requested"] == 3)]["pearson_delta_mean"].iloc[0])
    t1_m5 = float(rm_df[(rm_df["tier"] == "tier1") & (rm_df["m_requested"] == 5)]["pearson_delta_mean"].iloc[0])
    ax_c.annotate(
        f"M=3 captures {100.0 * t1_m3 / t1_m5:.1f}% of M=5\n({t1_m3:.4f} vs {t1_m5:.4f}; 40% less compute)",
        (3, t1_m3),
        xytext=(12, -34),
        textcoords="offset points",
        fontsize=6.9,
        fontweight="bold",
        color=OKABE_ITO["blue"],
        arrowprops={"arrowstyle": "->", "color": OKABE_ITO["blue"], "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": OKABE_ITO["pale_blue"], "edgecolor": OKABE_ITO["blue"], "linewidth": 0.75},
    )
    ax_c.set_xticks([1, 3, 5])
    ax_c.set_xlim(0.7, 5.4)
    ax_c.set_ylim(-0.02, 0.65)
    ax_c.set_xlabel("Stochastic Decoding Repeats (M)")
    ax_c.set_ylabel("Mean Pearson Δ (± SD across draws)")
    ax_c.set_title("Stochastic Repeat-M Saturation Across Tiers 1–3", loc="left")
    ax_c.legend(loc="center right", fontsize=6.8)
    style_axis(ax_c, grid_axis="both")

    # --- Panel D: Input Gene-Sentence Top-K & Prior Conditioning Sensitivity ---
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "D", x=-0.13, y=1.07)

    tk_t1 = tk_df[tk_df["tier"] == "tier1"].set_index("top_k")
    pm_t2 = pm_df[pm_df["tier"] == "tier2"].set_index("prior_mode")
    pm_t3 = pm_df[pm_df["tier"] == "tier3"].set_index("prior_mode")

    bars_d = [
        ("Top-K=250\n(T1 r)", float(tk_t1.loc[250, "pearson_delta_mean"]), OKABE_ITO["sky"]),
        ("Top-K=500\n(T1 r)", float(tk_t1.loc[500, "pearson_delta_mean"]), OKABE_ITO["blue"]),
        ("Top-K=1000\n(T1 r)", float(tk_t1.loc[1000, "pearson_delta_mean"]), "#004C78"),
        ("T2 Uncond\n(Dir50)", float(pm_t2.loc["unconditioned", "top50_dir_match_mean"]), OKABE_ITO["pale_orange"]),
        ("T2 Global\n(Dir50)", float(pm_t2.loc["mean_global", "top50_dir_match_mean"]), OKABE_ITO["orange"]),
        ("T3 Uncond\n(Δ_leak)", float(pm_t3.loc["unconditioned", "delta_leak_pearson"]), "#F5B79C"),
        ("T3 Global\n(Δ_leak)", float(pm_t3.loc["mean_global", "delta_leak_pearson"]), OKABE_ITO["vermilion"]),
    ]
    x_d = np.arange(len(bars_d))
    ax_d.bar(x_d, [b[1] for b in bars_d], color=[b[2] for b in bars_d], width=0.64, edgecolor="#333333", linewidth=0.55)
    ax_d.axvline(2.5, linestyle=":", color=OKABE_ITO["grey"], linewidth=1.0)
    ax_d.axvline(4.5, linestyle=":", color=OKABE_ITO["grey"], linewidth=1.0)
    for xi, (_, val, _) in enumerate(bars_d):
        ax_d.text(xi, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax_d.text(1.0, 0.77, "Input Depth (Top-K)", ha="center", fontsize=7.2, fontweight="bold", color=OKABE_ITO["blue"])
    ax_d.text(3.5, 0.77, "Prior -> Dir50", ha="center", fontsize=7.2, fontweight="bold", color=OKABE_ITO["orange"])
    ax_d.text(5.5, 0.77, "Prior -> Leak", ha="center", fontsize=7.2, fontweight="bold", color=OKABE_ITO["vermilion"])

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([b[0] for b in bars_d], fontsize=6.8)
    ax_d.set_ylim(0.0, 0.83)
    ax_d.set_ylabel("Metric Value (Pearson Δ / Top-50 DirMatch)")
    ax_d.set_title("Input Top-K Depth & Prior Conditioning Sensitivity (n=10)", loc="left")
    style_axis(ax_d, grid_axis="y")

    return save_figure(fig, out_dir, "figure5_tier4_deployment", formats=formats, dpi=dpi, media_png_dir=media_png_dir)
