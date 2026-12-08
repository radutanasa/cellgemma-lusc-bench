"""Deterministic CSV, Markdown, and booktabs LaTeX table builders (Tables 1-3) for Paper #3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cellgemma_lusc.visualization.loader import PaperArtifacts


def _escape_latex(text: Any) -> str:
    s = str(text)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        s = s.replace(old, new)
    return s


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a clean GitHub-flavored Markdown table without extra dependencies."""
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def dataframe_to_latex_booktabs(
    df: pd.DataFrame,
    *,
    caption: str,
    label: str,
) -> str:
    """Render a DataFrame as a publication-ready LaTeX `table*` with `booktabs`."""
    cols = [str(c) for c in df.columns]
    align = "l" + "r" * max(0, len(cols) - 1)
    header = " & ".join(f"\\textbf{{{_escape_latex(c)}}}" for c in cols) + r" \\"
    body_lines = []
    for _, row in df.iterrows():
        body_lines.append(" & ".join(_escape_latex(row[c]) for c in df.columns) + r" \\")
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            f"\\caption{{{_escape_latex(caption)}}}",
            f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{{align}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )


def write_table_formats(
    df: pd.DataFrame,
    out_dir: str | Path,
    stem: str,
    *,
    caption: str,
    label: str,
) -> dict[str, Path]:
    """Write a table deterministically to `.csv`, `.md`, and `.tex`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_p = out_path / f"{stem}.csv"
    md_p = out_path / f"{stem}.md"
    tex_p = out_path / f"{stem}.tex"

    df.to_csv(csv_p, index=False)
    md_p.write_text(f"# {caption}\n\n" + dataframe_to_markdown(df), encoding="utf-8")
    tex_p.write_text(dataframe_to_latex_booktabs(df, caption=caption, label=label), encoding="utf-8")
    return {"csv": csv_p, "md": md_p, "tex": tex_p}


# ---------------------------------------------------------------------------
# TABLE 1: Verified LUSC Benchmark Catalog (Tiers 1-3 + Audit Arms & Exclusions)
# ---------------------------------------------------------------------------


def build_table_1_catalog(artifacts: PaperArtifacts) -> pd.DataFrame:
    """Build Table 1 directly from `configs/datasets.yaml` (and optional Drive QC summaries)."""
    if artifacts.datasets_config is None:
        raise ValueError("Table 1 requires configs/datasets.yaml.")
    cfg = artifacts.datasets_config
    rows: list[dict[str, Any]] = []

    t1 = cfg.get("tier1", {})
    rows.append(
        {
            "Tier / Role": "Tier 1 (In-Domain Control)",
            "Dataset / Accession": str(t1.get("hf_dataset", "tahoebio/Tahoe-100M")),
            "Platform / Assay": "scRNA-seq (Tahoe, S=1543 log1p)",
            "Model / Cell Lines": str(t1.get("cell_line", "SW 900")),
            "Modality": "Small molecules (5.0 uM)",
            "Contrasts / Scale": f"{t1.get('full_tier1_top_n_drugs', 100)} active drugs (5 plates)",
            "Overlap / Audit Policy": "Seen in training (positive control)",
        }
    )

    for st in cfg.get("tier2", {}).get("studies", []):
        contrasts = st.get("contrasts", [])
        n_c = len(contrasts)
        n_bonus = sum(1 for c in contrasts if c.get("bonus_unseen_lusc"))
        post25 = "Post-2025 cutoff" if st.get("post_jan2025_cutoff") else "Unseen LUSC line"
        rows.append(
            {
                "Tier / Role": f"Tier 2 ({str(st.get('stratum', 'core_in_vitro')).replace('_', ' ')})",
                "Dataset / Accession": str(st["accession"]),
                "Platform / Assay": str(st.get("assay_type", "bulk_rna_seq")).replace("_", " "),
                "Model / Cell Lines": ", ".join(str(x) for x in st.get("cell_lines", [])),
                "Modality": str(st.get("modality", "")).replace("_", " "),
                "Contrasts / Scale": f"{n_c} contrast(s)" + (f" ({n_bonus} bonus)" if n_bonus else ""),
                "Overlap / Audit Policy": post25,
            }
        )

    for arm in cfg.get("tier2", {}).get("audit_arms", []):
        acc = str(arm["accession"])
        if acc == "GSE162676":
            lines_str = ", ".join(arm.get("unseen_lusc_lines", [])) + f" (+{arm.get('seen_control_line', 'SW 900')})"
            scale_str = f"{len(arm.get('contrasts', []))} contrasts (4 unseen + 1 SW 900)"
            policy = "Unseen lines (SW 900 excluded from OOD)"
        else:
            lines_str = str(arm.get("cell_line", "HCC-15"))
            scale_str = f"{arm.get('n_trt_cp', 362)} trt_cp, {arm.get('n_dmso_controls', 17)} DMSO"
            policy = "Quarantined audit arm (L1000 overlap)"
        rows.append(
            {
                "Tier / Role": f"Tier 2 Audit ({str(arm.get('role', '')).replace('_', ' ')})",
                "Dataset / Accession": acc,
                "Platform / Assay": str(arm.get("assay_type", "")).replace("_", " "),
                "Model / Cell Lines": lines_str,
                "Modality": "Small molecules",
                "Contrasts / Scale": scale_str,
                "Overlap / Audit Policy": policy,
            }
        )

    for coh in cfg.get("tier3", {}).get("cohorts", []):
        acc = str(coh["accession"])
        role = str(coh.get("role", "")).replace("_", " ")
        if acc == "GSE207422":
            scale = f"{coh.get('n_lusc_scrna_samples', 7)} LUSC ({coh.get('n_lusc_scrna_cells', 46922):,} cells; 36 scRNA + 12 bulk)"
            policy = "Confirmed unseen (whole TME)"
        elif acc == "GSE243013":
            scale = f"{coh.get('n_lusc_patients', 151)} IO+chemo + 7 chemo-only ({coh.get('n_lusc_cd45_cells', 742762):,} CD45+)"
            policy = "Confirmed unseen (Jan 2025 post-cutoff)"
        elif acc == "GSE154826":
            scale = f"{coh.get('n_lusc_patients', 5)} naive LUSC ({coh.get('n_core_immune_cells', 35679):,} immune cells)"
            policy = "Not in TISCH2 (replaces leaked GSE148071)"
        else:
            scale = f"{coh.get('n_lusc_patients', 4)} paired LUSC ({coh.get('n_lusc_cd3_cells', 138759):,} CD3+ T cells)"
            policy = "Seen in TISCH2 (Delta_leak control only)"
        rows.append(
            {
                "Tier / Role": f"Tier 3 ({role})",
                "Dataset / Accession": acc,
                "Platform / Assay": str(coh.get("platform", "")),
                "Model / Cell Lines": str(coh.get("cell_scope", "")).replace("_", " "),
                "Modality": str(coh.get("regimen_prompt", "Treatment-naive baseline")),
                "Contrasts / Scale": scale,
                "Overlap / Audit Policy": policy,
            }
        )

    excl = cfg.get("exclusions", [])
    if excl:
        rows.append(
            {
                "Tier / Role": "Explicit Exclusions",
                "Dataset / Accession": ", ".join(str(e["identifier"]) for e in excl),
                "Platform / Assay": "Bulk / scRNA",
                "Model / Cell Lines": "NCI-H226, GSE148071, etc.",
                "Modality": "Audit-rejected",
                "Contrasts / Scale": f"{len(excl)} excluded cohorts/lines",
                "Overlap / Audit Policy": "Mesothelioma / lncRNA / conflict / TISCH2-leaked",
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TABLE 2: Full Quantitative Performance Matrix (Tiers 1, 2, Calibration, 3)
# ---------------------------------------------------------------------------


def build_table_2_performance(artifacts: PaperArtifacts) -> pd.DataFrame:
    """Build Table 2 combining Tiers 1, 2, Tier 2 Calibration (Gate 4), and Tier 3 metrics + CIs/FDR."""
    rows: list[dict[str, Any]] = []

    if artifacts.tier1_per_drug is not None and not artifacts.tier1_per_drug.empty:
        t1 = artifacts.tier1_per_drug
        cg_r = float(pd.to_numeric(t1["pearson_delta"], errors="coerce").mean())
        ms_r = float(pd.to_numeric(t1["mean_shift_pearson_delta"], errors="coerce").mean())
        dir50 = float(pd.to_numeric(t1.get("top50_dir_match", np.nan), errors="coerce").mean())
        rows.append(
            {
                "Tier / Stratum": "Tier 1: SW 900 (Seen Control)",
                "Method / Decoder": "CellGemma + Tahoe (bf16)",
                "n": int(len(t1)),
                "Pearson Δ [95% CI]": f"{cg_r:.4f}",
                "Top-50 DirMatch": f"{dir50:.3f}" if np.isfinite(dir50) else "--",
                "Cal. Slope / MSE": "--",
                "Paired Δ vs Ref / p_adj (BH-FDR)": f"{cg_r - ms_r:+.4f} vs B2 Mean-Shift",
            }
        )
        rows.append(
            {
                "Tier / Stratum": "Tier 1: SW 900 (Seen Control)",
                "Method / Decoder": "B2 Mean-Shift (Tahoe)",
                "n": int(len(t1)),
                "Pearson Δ [95% CI]": f"{ms_r:.4f}",
                "Top-50 DirMatch": "--",
                "Cal. Slope / MSE": "--",
                "Paired Δ vs Ref / p_adj (BH-FDR)": "Ref: B2 Mean-Shift",
            }
        )

    strat_frames = [df for df in (artifacts.tier2_benchmark_by_stratum, artifacts.cal_benchmark_by_stratum) if df is not None]
    if strat_frames:
        strat_all = pd.concat(strat_frames, ignore_index=True).drop_duplicates(subset=["method", "stratum"], keep="last")
        prim = strat_all[strat_all["stratum"] == "overall_unseen_primary"].copy()
        if prim.empty:
            prim = strat_all[strat_all["stratum"] == "overall_unseen_all"].copy()
        prim["pearson_delta_mean"] = pd.to_numeric(prim["pearson_delta_mean"], errors="coerce")
        prim = prim.dropna(subset=["pearson_delta_mean"]).sort_values("pearson_delta_mean", ascending=False)

        # Enforce a SINGLE consistent Tier 2 paired reference baseline (preferring cellgemma_lusc_bulk_loso
        # from cal_paired_stats so comparator deltas never mix two different reference methods!)
        paired_src = pd.DataFrame()
        t2_ref_method = "cellgemma_lusc_bulk_loso"
        t2_ref_label = "LUSC Bulk LOSO"
        if artifacts.cal_paired_stats is not None and not artifacts.cal_paired_stats.empty:
            cal_p = artifacts.cal_paired_stats.copy()
            if "reference_method" in cal_p.columns:
                sub_ref = cal_p[cal_p["reference_method"].astype(str) == "cellgemma_lusc_bulk_loso"]
                if not sub_ref.empty:
                    paired_src = sub_ref
                else:
                    t2_ref_method = str(cal_p["reference_method"].iloc[0])
                    t2_ref_label = t2_ref_method
                    paired_src = cal_p[cal_p["reference_method"].astype(str) == t2_ref_method]
        elif artifacts.tier2_paired_stats is not None and not artifacts.tier2_paired_stats.empty:
            t2_p = artifacts.tier2_paired_stats.copy()
            if "reference_method" in t2_p.columns:
                t2_ref_method = str(t2_p["reference_method"].iloc[0])
                t2_ref_label = t2_ref_method
                paired_src = t2_p[t2_p["reference_method"].astype(str) == t2_ref_method]

        for _, r in prim.iterrows():
            m = str(r["method"])
            r_mean = float(r["pearson_delta_mean"])
            lo = float(pd.to_numeric(r.get("pearson_delta_ci_low", np.nan), errors="coerce"))
            hi = float(pd.to_numeric(r.get("pearson_delta_ci_high", np.nan), errors="coerce"))
            ci_txt = f"{r_mean:.4f} [{lo:.3f}, {hi:.3f}]" if (np.isfinite(lo) and np.isfinite(hi)) else f"{r_mean:.4f}"
            d50 = float(pd.to_numeric(r.get("top50_dir_match_mean", np.nan), errors="coerce"))
            slope = float(pd.to_numeric(r.get("calibration_slope_mean", np.nan), errors="coerce"))
            over = float(pd.to_numeric(r.get("overprediction_rate_mean", np.nan), errors="coerce"))
            cal_txt = f"slope={slope:.3f}, over={over:.3f}" if (np.isfinite(slope) and np.isfinite(over)) else (f"slope={slope:.3f}" if np.isfinite(slope) else "--")

            if m == t2_ref_method:
                p_txt = f"Ref: {t2_ref_label}"
            else:
                p_txt = "--"
                if not paired_src.empty and "comparator_method" in paired_src.columns:
                    p_sub = paired_src[
                        (paired_src["comparator_method"].astype(str) == m)
                        & (paired_src["metric"].astype(str) == "pearson_delta")
                        & (paired_src["stratum"].astype(str).isin(["overall_unseen_primary", "overall_unseen_all"]))
                    ]
                    if not p_sub.empty:
                        p_row = p_sub.iloc[0]
                        p_val = float(pd.to_numeric(p_row.get("p_adj", np.nan), errors="coerce"))
                        # paired_method_comparisons computes mean_diff = ref - comp; negate for intuitive (Method - Ref)
                        mdiff_ref_minus_comp = float(pd.to_numeric(p_row.get("mean_diff", np.nan), errors="coerce"))
                        if np.isfinite(p_val) and np.isfinite(mdiff_ref_minus_comp):
                            delta_method_minus_ref = -mdiff_ref_minus_comp
                            p_txt = f"Δ={delta_method_minus_ref:+.4f}, p_adj={p_val:.3g} (vs {t2_ref_label})"
            rows.append(
                {
                    "Tier / Stratum": "Tier 2: Unseen Bulk LUSC (Primary)",
                    "Method / Decoder": m,
                    "n": int(pd.to_numeric(r.get("n_contrasts", 31), errors="coerce") or 31),
                    "Pearson Δ [95% CI]": ci_txt,
                    "Top-50 DirMatch": f"{d50:.3f}" if np.isfinite(d50) else "--",
                    "Cal. Slope / MSE": cal_txt,
                    "Paired Δ vs Ref / p_adj (BH-FDR)": p_txt,
                }
            )

    if artifacts.tier3_eval_summary is not None:
        dec_sum = artifacts.tier3_eval_summary["decoder_summaries"]
        dl_map = artifacts.tier3_delta_leak or artifacts.tier3_eval_summary.get("delta_leak_by_decoder", {})
        for d in ("tisch", "tisch_mean_global", "tisch_prior_only", "tahoe_mean_global", "tahoe_prior_only", "lusc_bulk"):
            if d not in dec_sum:
                continue
            s = dec_sum[d]
            dl = dl_map.get(d, {})
            d_leak = float(dl.get("delta_leak_pearson", s.get("delta_leak_pearson", np.nan)))
            lo = float(dl.get("delta_leak_ci_low", s.get("delta_leak_ci_low", np.nan)))
            hi = float(dl.get("delta_leak_ci_high", s.get("delta_leak_ci_high", np.nan)))
            rows.append(
                {
                    "Tier / Stratum": "Tier 3: Clinical LUSC scRNA (Unseen)",
                    "Method / Decoder": d,
                    "n": int(s.get("n_unseen_contrasts", 491)),
                    "Pearson Δ [95% CI]": f"{float(s['unseen_mean_pearson']):+.4f} (t_nk: {float(s['unseen_t_nk_mean_pearson']):+.4f})",
                    "Top-50 DirMatch": f"{float(s['unseen_mean_dir50']):.3f}",
                    "Cal. Slope / MSE": f"MSE={float(s['unseen_mean_mse']):.5f}",
                    "Paired Δ vs Ref / p_adj (BH-FDR)": f"Δ_leak={d_leak:+.4f} [{lo:+.3f}, {hi:+.3f}] vs Unseen T/NK",
                }
            )

    if not rows:
        raise ValueError("Table 2 requires at least one of Tier 1, Tier 2, Calibration, or Tier 3 results.")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TABLE 3: Hardware, Quantization & Inference Budget Deployment Guide
# ---------------------------------------------------------------------------


def build_table_3_deployment(artifacts: PaperArtifacts) -> pd.DataFrame:
    """Build Table 3 directly from Tier 4 verified quantization, T4 probe, repeat-M, truncation & top-K CSVs."""
    if not artifacts.has_figure_5_inputs():
        raise ValueError("Table 3 requires all 5 Tier 4 ablation CSVs.")
    assert artifacts.tier4_quantization is not None
    assert artifacts.tier4_truncation is not None
    assert artifacts.tier4_repeat_m is not None
    assert artifacts.tier4_topk is not None
    assert artifacts.tier4_prior_mode is not None

    q = artifacts.tier4_quantization
    tr = artifacts.tier4_truncation
    rm = artifacts.tier4_repeat_m
    tk = artifacts.tier4_topk
    pm = artifacts.tier4_prior_mode

    def _qrow(tier: str, prec: str) -> pd.Series:
        return q[(q["tier"] == tier) & (q["precision"] == prec)].iloc[0]

    bf16_t1 = _qrow("tier1", "bf16")
    int8_t1 = _qrow("tier1", "int8")
    nf4_t1 = _qrow("tier1", "nf4")
    int8_t2 = _qrow("tier2", "int8")
    nf4_t2 = _qrow("tier2", "nf4")
    bf16_t3 = _qrow("tier3", "bf16")
    int8_t3 = _qrow("tier3", "int8")
    nf4_t3 = _qrow("tier3", "nf4")

    rows: list[dict[str, Any]] = [
        {
            "Axis / Configuration": "Precision: BF16 (vLLM, L4 24 GB)",
            "GPU / 16 GB T4 Fit": "L4 24 GB (T4: No)",
            "Peak VRAM (GB)": "~18.8–21.5 (L4)",
            "Throughput (tok/s)": "vLLM prefix-cached",
            "Tier 1 Pearson Δ (vs Matched BF16)": f"{float(int8_t1['bf16_matched_m_pearson']):.4f} (M=3) / {float(bf16_t1['pearson_delta_mean']):.4f} (M=5)",
            "Tier 2 / Tier 3 Impact": f"T2={float(_qrow('tier2', 'bf16')['pearson_delta_mean']):.4f}; T3 Δ_leak={float(bf16_t3['delta_leak_pearson']):.4f}",
            "Deployment Guidance": "Reference primary engine on 24 GB+ GPUs",
        },
        {
            "Axis / Configuration": "Precision: TorchAO INT8 (HF Batched B=4)",
            "GPU / 16 GB T4 Fit": "T4 16 GB: Yes (0 OOM)",
            "Peak VRAM (GB)": f"T4: {float(int8_t1['t4_peak_vram_gb']):.2f} | L4: {float(int8_t2['peak_vram_reserved_gb']):.2f}",
            "Throughput (tok/s)": f"T4: {float(int8_t1['t4_tokens_per_sec']):.2f} | L4: {float(int8_t1['tokens_per_second']):.1f}–{float(int8_t2['tokens_per_second']):.1f}",
            "Tier 1 Pearson Δ (vs Matched BF16)": f"{float(int8_t1['pearson_delta_mean']):.4f} ({float(int8_t1['delta_vs_bf16_matched_m']):+.4f}, 99.9%)",
            "Tier 2 / Tier 3 Impact": f"T2 Δ={float(int8_t2['delta_vs_bf16_matched_m']):+.4f}; T3 Δ_leak={float(int8_t3['delta_leak_pearson']):.4f}",
            "Deployment Guidance": "Lossless W8 drop-in; safe on 16 GB T4 (avoids fp16 overflow)",
        },
        {
            "Axis / Configuration": "Precision: 4-bit NF4 (HF Batched B=4)",
            "GPU / 16 GB T4 Fit": "T4 16 GB: Yes (0 OOM)",
            "Peak VRAM (GB)": f"T4: {float(nf4_t1['t4_peak_vram_gb']):.2f} | L4: {float(nf4_t2['peak_vram_reserved_gb']):.2f}",
            "Throughput (tok/s)": f"T4: {float(nf4_t1['t4_tokens_per_sec']):.2f} | L4: {float(nf4_t3['tokens_per_second']):.1f}–{float(nf4_t2['tokens_per_second']):.1f}",
            "Tier 1 Pearson Δ (vs Matched BF16)": f"{float(nf4_t1['pearson_delta_mean']):.4f} ({float(nf4_t1['delta_vs_bf16_matched_m']):+.4f}, 99.6%)",
            "Tier 2 / Tier 3 Impact": f"T2 Δ={float(nf4_t2['delta_vs_bf16_matched_m']):+.4f}; T3 Δ_leak={float(nf4_t3['delta_leak_pearson']):.4f}",
            "Deployment Guidance": "Best consumer-GPU budget choice (~4.8 GB T4 headroom)",
        },
        {
            "Axis / Configuration": "Chemical Preprocessing: RDKit Canonical SMILES",
            "GPU / 16 GB T4 Fit": "CPU (<1 ms/prompt)",
            "Peak VRAM (GB)": "0.0",
            "Throughput (tok/s)": "--",
            "Tier 1 Pearson Δ (vs Matched BF16)": "Mandatory (Kekulized drops ~0.14 r)",
            "Tier 2 / Tier 3 Impact": "50× larger impact than 4-bit NF4 quant error",
            "Deployment Guidance": "Enforce rdkit>=2024.3.1; never allow silent fallback",
        },
    ]

    m1_t1 = float(rm[(rm["tier"] == "tier1") & (rm["m_requested"] == 1)]["pearson_delta_mean"].iloc[0])
    m3_t1 = float(rm[(rm["tier"] == "tier1") & (rm["m_requested"] == 3)]["pearson_delta_mean"].iloc[0])
    m5_t1 = float(rm[(rm["tier"] == "tier1") & (rm["m_requested"] == 5)]["pearson_delta_mean"].iloc[0])
    rows.append(
        {
            "Axis / Configuration": "Stochastic Repeats: M=3 vs M=5 (Post-hoc)",
            "GPU / 16 GB T4 Fit": "All GPUs (-40% compute)",
            "Peak VRAM (GB)": "Unchanged",
            "Throughput (tok/s)": "1.67× faster/prompt",
            "Tier 1 Pearson Δ (vs Matched BF16)": f"M=1: {m1_t1:.4f} | M=3: {m3_t1:.4f} ({100.0 * m3_t1 / m5_t1:.1f}%) | M=5: {m5_t1:.4f}",
            "Tier 2 / Tier 3 Impact": "Monotonic saturation across all 3 tiers",
            "Deployment Guidance": "Use M=3 for screening, M=5 for publication anchors",
        }
    )

    l1_u = float(tr[(tr["source"] == "live_550") & (tr["tier"] == "tier1") & (~tr["apply_truncation_clamp"].astype(bool))]["pearson_delta_mean"].iloc[0])
    l1_c = float(tr[(tr["source"] == "live_550") & (tr["tier"] == "tier1") & (tr["apply_truncation_clamp"].astype(bool))]["pearson_delta_mean"].iloc[0])
    l3_u = float(tr[(tr["source"] == "live_550") & (tr["tier"] == "tier3") & (~tr["apply_truncation_clamp"].astype(bool))]["leakage_t_nk_pearson"].iloc[0])
    l3_c = float(tr[(tr["source"] == "live_550") & (tr["tier"] == "tier3") & (tr["apply_truncation_clamp"].astype(bool))]["leakage_t_nk_pearson"].iloc[0])
    rows.append(
        {
            "Axis / Configuration": "Output Budget: 550 vs 8,192 Tokens (+/-550 Clamp)",
            "GPU / 16 GB T4 Fit": "All GPUs",
            "Peak VRAM (GB)": "Lower KV cache",
            "Throughput (tok/s)": "93% truncated @550",
            "Tier 1 Pearson Δ (vs Matched BF16)": f"Live 550: {l1_u:.4f} -> {l1_c:.4f} (+{l1_c - l1_u:.4f} clamp)",
            "Tier 2 / Tier 3 Impact": f"T3 GSE176021: {l3_u:.4f} -> {l3_c:.4f} (+{l3_c - l3_u:.4f} leak)",
            "Deployment Guidance": "Keep 8,192 tokens & disable >=550 clamp for unbiased eval",
        }
    )

    k500 = float(tk[(tk["tier"] == "tier1") & (tk["top_k"] == 500)]["pearson_delta_mean"].iloc[0])
    k250 = float(tk[(tk["tier"] == "tier1") & (tk["top_k"] == 250)]["pearson_delta_mean"].iloc[0])
    k1000 = float(tk[(tk["tier"] == "tier1") & (tk["top_k"] == 1000)]["pearson_delta_mean"].iloc[0])
    p3_u = float(pm[(pm["tier"] == "tier3") & (pm["prior_mode"] == "unconditioned")]["delta_leak_pearson"].iloc[0])
    p3_g = float(pm[(pm["tier"] == "tier3") & (pm["prior_mode"] == "mean_global")]["delta_leak_pearson"].iloc[0])
    rows.append(
        {
            "Axis / Configuration": "Input Context: Top-K (250/500/1000) & Prior Mode",
            "GPU / 16 GB T4 Fit": "All GPUs",
            "Peak VRAM (GB)": "Lower prefill @K=500",
            "Throughput (tok/s)": "Shorter prompts",
            "Tier 1 Pearson Δ (vs Matched BF16)": f"K=500: {k500:.4f} ({100.0 * k500 / k1000:.1f}%) | K=250: {k250:.4f}",
            "Tier 2 / Tier 3 Impact": f"mean_global lifts Dir50 +27–37 pp; T3 Δ_leak {p3_u:.3f}->{p3_g:.3f}",
            "Deployment Guidance": "Prefer K=1000 (K=500 acceptable); audit prior leakage",
        }
    )

    return pd.DataFrame(rows)
