"""Offline unit and integration tests for Paper #3 publication figures (1-5), tables (1-3), and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from cellgemma_lusc.visualization import (
    PaperArtifacts,
    build_table_1_catalog,
    build_table_2_performance,
    build_table_3_deployment,
    load_paper_artifacts,
    render_figure_1,
    render_figure_2,
    render_figure_3,
    render_figure_4,
    render_figure_5,
    write_table_formats,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_full_synthetic_artifacts(tmp_path: Path, *, include_npz: bool = True) -> PaperArtifacts:
    base = load_paper_artifacts(datasets_config=REPO_ROOT / "configs" / "datasets.yaml")

    rng = np.random.default_rng(7)
    n_t1 = 25
    t1_per_drug = pd.DataFrame(
        {
            "drug_name": [f"Drug_{i}" for i in range(n_t1)],
            "pearson_delta": rng.uniform(0.45, 0.85, size=n_t1),
            "mean_shift_pearson_delta": rng.uniform(0.15, 0.40, size=n_t1),
            "split_half_r": rng.uniform(0.75, 0.95, size=n_t1),
            "top50_dir_match": rng.uniform(0.82, 0.98, size=n_t1),
        }
    )

    strata = [
        "in_vitro_chemical",
        "kras_g12c_calu1",
        "genetic_kd_ko",
        "genetic_oe",
        "xenograft_chemical",
        "cross_line_prmt1",
        "overall_unseen_primary",
    ]
    methods = [
        ("cellgemma_lusc_bulk_loso", 0.1588, 0.5995, 0.0198),
        ("cellgemma_lusc_bulk_loco", 0.1586, 0.5747, 0.0216),
        ("B2_mean_shift_loso", 0.1661, 0.6200, 0.0150),
        ("B4_rhaister_loco", 0.1518, 0.5800, 0.0250),
        ("cellgemma_rpe1__replogle_depth_S12142", 0.1051, 0.3100, 0.0800),
        ("cellgemma_tahoe__raw_log2cpm", 0.0286, 0.1800, 0.1100),
        ("B5_lincs_cmap", 0.0026, 0.0500, 0.0200),
    ]
    strat_rows = []
    for m, base_r, slope, over in methods:
        for st in strata:
            r_v = base_r + (0.01 if st == "in_vitro_chemical" else -0.005 if st == "genetic_oe" else 0.0)
            strat_rows.append(
                {
                    "method": m,
                    "stratum": st,
                    "n_contrasts": 31 if st == "overall_unseen_primary" else 5,
                    "pearson_delta_mean": r_v,
                    "pearson_delta_ci_low": r_v - 0.02,
                    "pearson_delta_ci_high": r_v + 0.02,
                    "top50_dir_match_mean": 0.55,
                    "calibration_slope_mean": slope,
                    "overprediction_rate_mean": over,
                    "deg_mae_mean": 0.45,
                }
            )
    strat_df = pd.DataFrame(strat_rows)

    pc_rows = []
    for m, base_r, slope, over in methods:
        for c_i in range(10):
            pc_rows.append(
                {
                    "contrast_id": f"C{c_i}",
                    "method": m,
                    "stratum": strata[c_i % 6],
                    "pearson_delta": base_r + rng.normal(0.0, 0.03),
                    "calibration_slope": slope,
                    "overprediction_rate": over,
                    "deg_mae": 0.45,
                }
            )
    pc_df = pd.DataFrame(pc_rows)

    paired_df = pd.DataFrame(
        [
            {
                "reference_method": "cellgemma_lusc_bulk_loso",
                "comparator_method": m,
                "stratum": "overall_unseen_primary",
                "metric": "pearson_delta",
                "mean_diff": 0.1588 - base_r,
                "p_adj": 0.003 if base_r < 0.12 else 0.42,
            }
            for m, base_r, _, _ in methods
        ]
    )

    alpha_df = pd.DataFrame(
        [
            {
                "cv_scheme": sch,
                "alpha": a,
                "pearson_delta_mean": 0.16 - 0.0005 * a,
                "overprediction_rate_mean": 0.025 - 0.0002 * a,
                "calibration_slope_mean": 0.60 - 0.003 * a,
            }
            for sch in ("loso", "loco")
            for a in (1, 5, 10, 25, 50)
        ]
    )
    ab_df = pd.DataFrame(
        [
            {"ablation": "cellgemma_generated", "pearson_delta": 0.1588, "calibration_slope": 0.5995, "overprediction_rate": 0.0198},
            {"ablation": "ground_truth_ranked", "pearson_delta": 0.1243, "calibration_slope": 0.3437, "overprediction_rate": 0.0750},
            {"ablation": "global_affine", "pearson_delta": 0.1410, "calibration_slope": 0.5100, "overprediction_rate": 0.0350},
        ]
    )
    hcc15_df = pd.DataFrame({"contrast_id": [f"H{i}" for i in range(6)], "pearson_delta": rng.uniform(0.05, 0.14, size=6)})

    contrasts_npz = None
    oof_npz = None
    if include_npz:
        contrasts_npz = tmp_path / "tier2_lusc_contrasts.npz"
        oof_npz = tmp_path / "lusc_bulk_loso_oof_predictions.npz"
        genes = np.array([f"GENE{i}" for i in range(30)])
        obs = rng.normal(0.0, 1.2, size=(10, 30)).astype(np.float32)
        pred = (0.6 * obs + rng.normal(0.0, 0.3, size=(10, 30))).astype(np.float32)
        np.savez(contrasts_npz, delta_lfc=obs, genes=genes)
        np.savez(oof_npz, pred_deltas=pred)

    # Tier 3 synthetic summary matching exact schema
    decs = ["tisch", "tisch_mean_global", "tisch_prior_only", "tahoe_mean_global", "tahoe_prior_only", "lusc_bulk"]
    dec_summaries = {}
    dl_by_dec = {}
    t3_pc_rows = []
    for d, ur, ut, lk, dl, lo, hi, mse in (
        ("tisch", 0.0483, 0.0083, 0.3350, 0.3268, 0.1858, 0.4684, 0.00794),
        ("tisch_mean_global", 0.0534, 0.0379, 0.3110, 0.2730, 0.1689, 0.3769, 0.00896),
        ("tisch_prior_only", 0.0151, 0.0389, 0.0721, 0.0332, -0.0589, 0.1244, 0.00862),
        ("tahoe_mean_global", 0.0544, 0.0331, 0.3474, 0.3142, 0.1859, 0.4428, 0.00780),
        ("tahoe_prior_only", 0.0474, 0.0368, 0.1266, 0.0898, 0.0529, 0.1366, 0.00767),
        ("lusc_bulk", 0.0048, 0.0092, 0.0096, 0.0004, -0.0208, 0.0298, 0.03922),
    ):
        dec_summaries[d] = {
            "n_contrasts": 495,
            "n_unseen_contrasts": 491,
            "unseen_mean_pearson": ur,
            "unseen_mean_dir50": 0.50,
            "unseen_mean_mse": mse,
            "unseen_t_nk_mean_pearson": ut,
            "leakage_t_nk_mean_pearson": lk,
            "delta_leak_pearson": dl,
            "delta_leak_ci_low": lo,
            "delta_leak_ci_high": hi,
            "mean_responder_auroc": 0.5,
            "chemo_only_mean_pearson": -0.01,
        }
        dl_by_dec[d] = {
            "leakage_mean_pearson": lk,
            "unseen_mean_pearson": ut,
            "delta_leak_pearson": dl,
            "delta_leak_ci_low": lo,
            "delta_leak_ci_high": hi,
            "non_t_cell_unseen_summary": {
                comp: {"mean_pearson_delta": ur + 0.02 * idx}
                for idx, comp in enumerate(("epithelial_tumor", "b_plasma", "whole_tme", "myeloid", "stromal"))
            },
        }
    for coh, n_c, is_io in (("GSE176021", 4, False), ("GSE207422", 12, True), ("GSE243013_vs_GSE154826", 20, True), ("GSE243013_vs_GSE154826", 6, False)):
        for i in range(n_c):
            t3_pc_rows.append(
                {
                    "cohort_id": coh,
                    "decoder_name": "tisch_mean_global",
                    "is_primary_chemo_io": is_io,
                    "pearson_delta": (0.31 if coh == "GSE176021" else 0.05) + rng.normal(0.0, 0.04),
                }
            )
    t3_sum = {"decoders": decs, "decoder_summaries": dec_summaries, "delta_leak_by_decoder": dl_by_dec, "per_contrast_metrics": t3_pc_rows}

    # Tier 4 synthetic CSVs matching exact schema
    q_rows = []
    for prec, t1r, t2r, t3r, dl, vram_t4, vram_l4, tps_t4, tps_l4 in (
        ("bf16", 0.6597, 0.0325, 0.0541, 0.3232, np.nan, np.nan, np.nan, np.nan),
        ("int8", 0.6514, 0.0232, 0.0924, 0.2739, 12.81, 21.55, 3.38, 26.0),
        ("nf4", 0.6492, 0.0312, 0.0748, 0.2652, 11.21, 21.41, 3.74, 37.4),
    ):
        for tier, r_v, bm3 in (("tier1", t1r, 0.6519), ("tier2", t2r, 0.0279), ("tier3", t3r, 0.0439)):
            q_rows.append(
                {
                    "tier": tier,
                    "precision": prec,
                    "decoder_name": "tisch" if tier == "tier3" else "tahoe",
                    "n_items": 10,
                    "matched_m": 3 if prec != "bf16" else 5,
                    "pearson_delta_mean": r_v,
                    "bf16_matched_m_pearson": bm3,
                    "delta_vs_bf16_matched_m": 0.0 if prec == "bf16" else r_v - bm3,
                    "delta_leak_pearson": dl if tier == "tier3" else np.nan,
                    "t4_peak_vram_gb": vram_t4,
                    "t4_tokens_per_sec": tps_t4,
                    "peak_vram_reserved_gb": vram_l4,
                    "tokens_per_second": tps_l4,
                }
            )
    t4_q = pd.DataFrame(q_rows)

    tr_rows = []
    for tier in ("tier1", "tier2", "tier3"):
        for b in (550, 1024, 2048, 4096, 8192):
            for cl in (False, True):
                r_v = (0.53 + 0.015 * np.log2(b / 550) + (0.04 if cl and b < 2048 else 0.0)) if tier == "tier1" else 0.05
                tr_rows.append(
                    {
                        "tier": tier,
                        "source": "posthoc_prefix",
                        "budget_tokens": b,
                        "apply_truncation_clamp": cl,
                        "pearson_delta_mean": r_v,
                        "leakage_t_nk_pearson": (0.345 + (0.055 if cl and b < 2048 else 0.0)) if tier == "tier3" else np.nan,
                    }
                )
        for cl in (False, True):
            tr_rows.append(
                {
                    "tier": tier,
                    "source": "live_550",
                    "budget_tokens": 550,
                    "apply_truncation_clamp": cl,
                    "pearson_delta_mean": (0.6218 if cl else 0.5547) if tier == "tier1" else 0.022,
                    "leakage_t_nk_pearson": (0.3435 if cl else 0.2926) if tier == "tier3" else np.nan,
                }
            )
    t4_tr = pd.DataFrame(tr_rows)

    rm_rows = []
    for tier, vals in (("tier1", (0.5436, 0.5771, 0.5846)), ("tier2", (0.0248, 0.0315, 0.0339)), ("tier3", (0.0311, 0.0412, 0.0483))):
        for m, v in zip((1, 3, 5), vals):
            rm_rows.append(
                {
                    "tier": tier,
                    "m_requested": m,
                    "pearson_delta_mean": v,
                    "pearson_delta_std": 0.002 if m < 5 else 0.0,
                    "leakage_t_nk_pearson": (0.24 + 0.02 * m) if tier == "tier3" else np.nan,
                }
            )
    t4_rm = pd.DataFrame(rm_rows)

    t4_tk = pd.DataFrame(
        [
            {"tier": "tier1", "top_k": 250, "pearson_delta_mean": 0.5836},
            {"tier": "tier1", "top_k": 500, "pearson_delta_mean": 0.6370},
            {"tier": "tier1", "top_k": 1000, "pearson_delta_mean": 0.6597},
        ]
    )
    t4_pm = pd.DataFrame(
        [
            {"tier": "tier2", "prior_mode": "unconditioned", "top50_dir_match_mean": 0.162, "delta_leak_pearson": np.nan},
            {"tier": "tier2", "prior_mode": "mean_global", "top50_dir_match_mean": 0.528, "delta_leak_pearson": np.nan},
            {"tier": "tier3", "prior_mode": "unconditioned", "top50_dir_match_mean": 0.460, "delta_leak_pearson": 0.3232},
            {"tier": "tier3", "prior_mode": "mean_global", "top50_dir_match_mean": 0.732, "delta_leak_pearson": 0.4328},
        ]
    )

    return PaperArtifacts(
        datasets_config=base.datasets_config,
        tier1_per_drug=t1_per_drug,
        tier2_benchmark_by_stratum=strat_df,
        tier2_paired_stats=paired_df,
        tier2_decoder_sweep=pc_df,
        tier2_contrasts_npz=contrasts_npz,
        cal_per_contrast=pc_df,
        cal_benchmark_by_stratum=strat_df,
        cal_paired_stats=paired_df,
        cal_alpha_sweep=alpha_df,
        cal_ablations_per_contrast=ab_df,
        cal_hcc15_audit=hcc15_df,
        cal_loso_oof_npz=oof_npz,
        tier3_eval_summary=t3_sum,
        tier3_delta_leak=dl_by_dec,
        tier3_per_contrast=pd.DataFrame(t3_pc_rows),
        tier4_quantization=t4_q,
        tier4_truncation=t4_tr,
        tier4_repeat_m=t4_rm,
        tier4_topk=t4_tk,
        tier4_prior_mode=t4_pm,
    )


def test_render_all_five_figures_and_both_figure2_modes(tmp_path: Path):
    art_npz = _make_full_synthetic_artifacts(tmp_path, include_npz=True)
    out_dir = tmp_path / "figs"
    media_dir = tmp_path / "media"

    for render_fn in (render_figure_1, render_figure_2, render_figure_3, render_figure_4, render_figure_5):
        written = render_fn(art_npz, out_dir, dpi=120, media_png_dir=media_dir)
        assert {"png", "pdf", "svg", "media_png"} <= set(written.keys())
        for p in written.values():
            assert p.is_file() and p.stat().st_size > 1000
        with Image.open(written["png"]) as img:
            assert img.width >= 600 and img.height >= 400

    # Verify Figure 2 clean fallback when .npz files are absent
    art_no_npz = _make_full_synthetic_artifacts(tmp_path / "nonpz", include_npz=False)
    w_fb = render_figure_2(art_no_npz, tmp_path / "figs_fb", dpi=120)
    assert w_fb["png"].is_file() and w_fb["pdf"].is_file() and w_fb["svg"].is_file()


def test_build_and_export_all_three_tables_csv_md_latex(tmp_path: Path):
    art = _make_full_synthetic_artifacts(tmp_path, include_npz=False)
    t1 = build_table_1_catalog(art)
    t2 = build_table_2_performance(art)
    t3 = build_table_3_deployment(art)

    assert len(t1) >= 20
    assert len(t2) >= 10
    assert len(t3) == 7

    for stem, df in (("table1", t1), ("table2", t2), ("table3", t3)):
        written = write_table_formats(df, tmp_path / "tables", stem, caption=f"Caption {stem}", label=f"tab:{stem}")
        assert written["csv"].is_file()
        md_txt = written["md"].read_text(encoding="utf-8")
        tex_txt = written["tex"].read_text(encoding="utf-8")
        assert "| --- |" in md_txt
        assert r"\toprule" in tex_txt and r"\midrule" in tex_txt and r"\bottomrule" in tex_txt


def test_generate_paper_figures_and_tables_cli_graceful_skip_and_zip(tmp_path: Path):
    out_dir = tmp_path / "cli_out"
    zip_out = tmp_path / "bundle.zip"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "generate_paper_figures_and_tables.py"),
            "--datasets-config",
            str(REPO_ROOT / "configs" / "datasets.yaml"),
            "--out-dir",
            str(out_dir),
            "--zip-out",
            str(zip_out),
            "--dpi",
            "100",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    manifest = json.loads((out_dir / "paper_figures_tables_manifest.json").read_text(encoding="utf-8"))
    assert "figure1_study_design" in manifest["rendered_figures"]
    assert "table1_lusc_benchmark_catalog" in manifest["rendered_tables"]
    assert {"figure2_tier1_tier2_benchmark", "figure3_lusc_decoder_calibration", "figure4_tier3_clinical_leakage", "figure5_tier4_deployment"} <= set(manifest["skipped_figures"].keys())
    assert zip_out.is_file()
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
        assert "figures/figure1_study_design.png" in names
        assert "tables/table1_lusc_benchmark_catalog.tex" in names


def test_production_drive_schema_regression_duplicates_mismatch_counts_and_real_npz_keys(tmp_path: Path):
    """Regression test matching exact Drive schemas (duplicate methods across CSVs, 35 vs 31 contrasts, real NPZ keys)."""
    art = _make_full_synthetic_artifacts(tmp_path, include_npz=False)
    rng = np.random.default_rng(19)

    # 1. Duplicate method rows across tier2_decoder_sweep (35 contrasts) vs cal_per_contrast (31 unseen + 4 extra + NaN)
    sweep_rows = []
    cal_rows = []
    for i in range(35):
        cid = f"T2_{i:02d}"
        is_unseen = i < 33
        is_bonus = i == 31
        is_exp = i == 32
        is_q = i >= 33
        for m, base_r in (
            ("cellgemma_tahoe__raw_log2cpm", 0.03),
            ("cellgemma_rpe1__replogle_depth_S12142", 0.10),
        ):
            sweep_rows.append(
                {
                    "contrast_id": cid,
                    "method": m,
                    "stratum": "quarantined_hcc15_l1000" if is_q else "in_vitro_chemical",
                    "is_unseen_cell_line": is_unseen,
                    "is_bonus": is_bonus,
                    "is_exploratory": is_exp,
                    "quarantined_audit_arm": is_q,
                    "pearson_delta": float("nan") if i == 0 else base_r + rng.normal(0.0, 0.02),
                    "calibration_slope": 0.25,
                    "overprediction_rate": 0.09,
                }
            )
            # Duplicate the same pretrained method inside cal_per_contrast (exact Drive behavior!)
            if i < 31:
                cal_rows.append(dict(sweep_rows[-1]))
        if i < 31:
            cal_rows.append(
                {
                    "contrast_id": cid,
                    "method": "cellgemma_lusc_bulk_loso",
                    "stratum": "in_vitro_chemical",
                    "is_unseen_cell_line": True,
                    "is_bonus": False,
                    "is_exploratory": False,
                    "quarantined_audit_arm": False,
                    "pearson_delta": 0.16 + rng.normal(0.0, 0.02),
                    "calibration_slope": 0.60,
                    "overprediction_rate": 0.02,
                }
            )

    # Shuffled row order to verify strict contrast_id inner-join alignment
    rng.shuffle(sweep_rows)
    rng.shuffle(cal_rows)
    art.tier2_decoder_sweep = pd.DataFrame(sweep_rows)
    art.cal_per_contrast = pd.DataFrame(cal_rows)

    # Real production ablation CSV uses `method` column (NOT `ablation`) and real `ablation_*` names
    ab_rows = []
    for m_ab, r_ab, sl_ab in (
        ("ablation_lusc_bulk_loso__ground_truth_ranked", 0.1243, 0.3437),
        ("ablation_lusc_bulk_loso__no_prior", 0.1410, 0.5200),
        ("ablation_lusc_bulk_loso__mean_pert", 0.1490, 0.5600),
        ("ablation_global_scalar_loso", 0.1380, 0.4900),
    ):
        for i in range(31):
            ab_rows.append(
                {
                    "contrast_id": f"T2_{i:02d}",
                    "method": m_ab,
                    "is_unseen_cell_line": True,
                    "is_bonus": False,
                    "is_exploratory": False,
                    "quarantined_audit_arm": False,
                    "pearson_delta": r_ab + rng.normal(0.0, 0.01),
                    "calibration_slope": sl_ab,
                    "overprediction_rate": 0.04,
                }
            )
    art.cal_ablations_per_contrast = pd.DataFrame(ab_rows)

    # Add B1_zero_delta with NaN pearson_delta_mean + ablation_* rows into stratum table (exact Drive behavior)
    extra_strat = pd.DataFrame(
        [
            {"method": "B1_zero_delta", "stratum": "overall_unseen_primary", "n_contrasts": 31, "pearson_delta_mean": np.nan, "calibration_slope_mean": np.nan, "overprediction_rate_mean": np.nan},
            {"method": "ablation_lusc_bulk_loso__ground_truth_ranked", "stratum": "overall_unseen_primary", "n_contrasts": 31, "pearson_delta_mean": 0.1243, "calibration_slope_mean": 0.3437, "overprediction_rate_mean": 0.0750},
        ]
    )
    art.cal_benchmark_by_stratum = pd.concat([art.cal_benchmark_by_stratum, extra_strat], ignore_index=True)

    # Must render Figure 2 fallback scatter cleanly without `ValueError: x and y must be the same size`!
    w2_fb = render_figure_2(art, tmp_path / "out_fb", dpi=100)
    assert w2_fb["png"].is_file() and w2_fb["pdf"].is_file()

    # Now test real production NPZ schema: OOF NPZ with `true_deltas`, `pred_deltas`, `genes`, `covered_mask`,
    # paired with tier2_lusc_contrasts.npz storing `genes` inside `metadata_json` (NO top-level `genes` key!)
    oof_p = tmp_path / "lusc_bulk_loso_oof_predictions.npz"
    genes = [f"G{i}" for i in range(25)]
    obs = rng.normal(0.0, 1.0, size=(35, 25)).astype(np.float32)
    pred = (0.55 * obs + rng.normal(0.0, 0.2, size=(35, 25))).astype(np.float32)
    np.savez_compressed(
        oof_p,
        genes=np.asarray(genes, dtype=object),
        contrast_ids=np.asarray([f"T2_{i:02d}" for i in range(35)], dtype=object),
        covered_mask=np.array([i < 33 for i in range(35)], dtype=bool),
        is_unseen_cell_line=np.array([i < 33 for i in range(35)], dtype=bool),
        is_bonus=np.array([i == 31 for i in range(35)], dtype=bool),
        is_exploratory=np.array([i == 32 for i in range(35)], dtype=bool),
        pred_deltas=pred,
        true_deltas=obs,
    )
    c_p = tmp_path / "tier2_lusc_contrasts.npz"
    np.savez_compressed(c_p, delta_lfc=obs, metadata_json=np.array(json.dumps({"genes": genes})))
    art.cal_loso_oof_npz = oof_p
    art.tier2_contrasts_npz = c_p

    w2_hm = render_figure_2(art, tmp_path / "out_hm", dpi=100)
    assert w2_hm["png"].is_file() and w2_hm["svg"].is_file()

    # Must render Figure 3 and Table 2 cleanly on real Drive column/method schemas
    w3 = render_figure_3(art, tmp_path / "out_f3", dpi=100)
    assert w3["png"].is_file() and w3["pdf"].is_file()
    t2_df = build_table_2_performance(art)
    assert not t2_df.empty
    assert "B1_zero_delta" not in set(t2_df["Method / Decoder"])  # NaN pearson cleanly skipped


def test_table2_single_consistent_reference_zscore_zero_var_and_fig3_dynamic_title(tmp_path: Path):
    """Verify Table 2 never mixes paired references, z-score handles zero-var safely, and Fig 3 labels/title work."""
    from cellgemma_lusc.visualization.figures import _row_zscore_clipped, _short_method_label

    # 1. Zero-variance & NaN row safety in Figure 2 Panel D z-scoring
    raw = np.array([[5.0, 5.0, 5.0, 5.0], [1.0, 2.0, np.nan, 100.0], [0.0, -1.0, 1.0, 2.0]], dtype=np.float64)
    z = _row_zscore_clipped(raw, clip=2.5)
    assert np.all(np.isfinite(z))
    assert np.all(z[0] == 0.0)
    assert float(np.max(np.abs(z))) <= 2.5

    # 2. Clean ablation labels in Figure 3 Panel C
    assert _short_method_label("ablation_pretrained_residual_decoder_loso") == "Pretrained Residual Decoder (LOSO)"
    assert _short_method_label("ablation_global_scalar_affine_loso") == "Global Scalar Affine (LOSO)"

    # 3. Table 2 MUST use ONLY cellgemma_lusc_bulk_loso from cal_paired_stats even when tier2_paired_stats has tahoe ref
    art = _make_full_synthetic_artifacts(tmp_path, include_npz=False)
    art.tier2_paired_stats = pd.DataFrame(
        [
            {
                "reference_method": "cellgemma_tahoe__raw_log2cpm",
                "comparator_method": "B2_mean_shift_loso",
                "stratum": "overall_unseen_primary",
                "metric": "pearson_delta",
                "mean_diff": -0.1418,
                "p_adj": 1.36e-05,
            }
        ]
    )
    art.cal_paired_stats = pd.DataFrame(
        [
            {
                "reference_method": "cellgemma_lusc_bulk_loso",
                "comparator_method": "B2_mean_shift_loso",
                "stratum": "overall_unseen_primary",
                "metric": "pearson_delta",
                "mean_diff": -0.0073,  # ref - comp = 0.1588 - 0.1661 -> Method - Ref = +0.0073
                "p_adj": 0.42,
            },
            {
                "reference_method": "cellgemma_lusc_bulk_loso",
                "comparator_method": "cellgemma_tahoe__raw_log2cpm",
                "stratum": "overall_unseen_primary",
                "metric": "pearson_delta",
                "mean_diff": 0.1344,  # ref - comp -> Method - Ref = -0.1344
                "p_adj": 5.61e-06,
            },
        ]
    )
    t2 = build_table_2_performance(art)
    col = "Paired Δ vs Ref / p_adj (BH-FDR)"
    assert col in t2.columns
    by_m = t2.set_index("Method / Decoder")[col].to_dict()
    assert by_m["cellgemma_lusc_bulk_loso"] == "Ref: LUSC Bulk LOSO"
    assert "+0.0073" in by_m["B2_mean_shift_loso"] and "vs LUSC Bulk LOSO" in by_m["B2_mean_shift_loso"]
    assert "-0.1418" not in by_m["B2_mean_shift_loso"]  # tahoe ref must NEVER leak in!
    assert "-0.1344" in by_m["cellgemma_tahoe__raw_log2cpm"]

    # 4. Figure 3 Panel D omits HCC-15 from title when absent, includes it when cal_summary supplies it
    art.cal_hcc15_audit = None
    art.cal_summary = None
    w_no_hc = render_figure_3(art, tmp_path / "f3_no_hc", formats=("svg",), dpi=100)
    svg_no_hc = w_no_hc["svg"].read_text(encoding="utf-8")
    assert "LOSO vs LOCO Parity vs Naive Pretrained" in svg_no_hc
    assert "HCC-15" not in svg_no_hc

    art.cal_summary = {"quarantined_hcc15_audit": {"mean_pearson_delta": 0.091}}
    w_with_hc = render_figure_3(art, tmp_path / "f3_with_hc", formats=("svg",), dpi=100)
    svg_with_hc = w_with_hc["svg"].read_text(encoding="utf-8")
    assert "HCC-15" in svg_with_hc


