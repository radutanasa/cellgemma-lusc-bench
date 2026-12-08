"""Unified loader resolving Tier 1-4 benchmark results from Google Drive or explicit local paths."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml


def _first_existing(candidates: Sequence[Path | None]) -> Path | None:
    for cand in candidates:
        if cand is not None and cand.is_file():
            return cand
    return None


def _read_csv_opt(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.is_file():
        return None
    return pd.read_csv(path)


def _read_json_opt(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _read_yaml_opt(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(data) if isinstance(data, Mapping) else None


@dataclass
class PaperArtifacts:
    """Container of all Tier 1-4 tabular/JSON/config inputs used for Paper #3 figures & tables."""

    datasets_config: dict[str, Any] | None = None

    # Tier 1 (SW 900 in-domain positive control)
    tier1_manifest: pd.DataFrame | None = None
    tier1_per_drug: pd.DataFrame | None = None
    tier1_summary: dict[str, Any] | None = None
    tier1_baselines_per_drug: pd.DataFrame | None = None
    tier1_baselines_summary: dict[str, Any] | None = None

    # Tier 2 (unseen bulk LUSC + 6-decoder sweep + B1-B5 baselines)
    tier2_manifest: pd.DataFrame | None = None
    tier2_gate2_qc: dict[str, Any] | None = None
    tier2_decoder_sweep: pd.DataFrame | None = None
    tier2_baselines_per_contrast: pd.DataFrame | None = None
    tier2_benchmark_by_stratum: pd.DataFrame | None = None
    tier2_paired_stats: pd.DataFrame | None = None
    tier2_summary: dict[str, Any] | None = None
    tier2_contrasts_npz: Path | None = None

    # Tier 2 Calibration (assay-adapted LUSC bulk ExpressionDecoder, Gate 4)
    cal_per_contrast: pd.DataFrame | None = None
    cal_benchmark_by_stratum: pd.DataFrame | None = None
    cal_paired_stats: pd.DataFrame | None = None
    cal_alpha_sweep: pd.DataFrame | None = None
    cal_ablations_per_contrast: pd.DataFrame | None = None
    cal_hcc15_audit: pd.DataFrame | None = None
    cal_gate4_verdict: dict[str, Any] | None = None
    cal_summary: dict[str, Any] | None = None
    cal_loso_oof_npz: Path | None = None
    cal_loco_oof_npz: Path | None = None

    # Tier 3 (clinical LUSC scRNA-seq + T-cell Delta_leak, Gate 5)
    tier3_eval_summary: dict[str, Any] | None = None
    tier3_delta_leak: dict[str, Any] | None = None
    tier3_responder_separation: pd.DataFrame | None = None
    tier3_per_contrast: pd.DataFrame | None = None

    # Tier 4 (quantization, truncation, repeat-M, top-K, prior-mode, Gate 6)
    tier4_summary: dict[str, Any] | None = None
    tier4_quantization: pd.DataFrame | None = None
    tier4_truncation: pd.DataFrame | None = None
    tier4_repeat_m: pd.DataFrame | None = None
    tier4_topk: pd.DataFrame | None = None
    tier4_prior_mode: pd.DataFrame | None = None
    tier4_t4_probe: dict[str, Any] | None = None
    tier4_probe_manifest: dict[str, Any] | None = None

    resolved_paths: dict[str, str] = field(default_factory=dict)

    def has_figure_1_inputs(self) -> bool:
        return self.datasets_config is not None

    def has_figure_2_inputs(self) -> bool:
        return (
            self.tier1_per_drug is not None
            and (self.tier2_benchmark_by_stratum is not None or self.cal_benchmark_by_stratum is not None)
        )

    def has_figure_3_inputs(self) -> bool:
        return (
            self.cal_alpha_sweep is not None
            and (self.cal_benchmark_by_stratum is not None or self.cal_per_contrast is not None)
        )

    def has_figure_4_inputs(self) -> bool:
        return self.tier3_eval_summary is not None and (
            self.tier3_delta_leak is not None
            or isinstance(self.tier3_eval_summary.get("delta_leak_by_decoder"), Mapping)
        )

    def has_figure_5_inputs(self) -> bool:
        return (
            self.tier4_quantization is not None
            and self.tier4_truncation is not None
            and self.tier4_repeat_m is not None
            and self.tier4_topk is not None
            and self.tier4_prior_mode is not None
        )


def _default_datasets_config_path() -> Path | None:
    repo_cand = Path(__file__).resolve().parents[3] / "configs" / "datasets.yaml"
    return repo_cand if repo_cand.is_file() else None


def load_paper_artifacts(
    *,
    drive_root: str | Path | None = None,
    datasets_config: str | Path | None = None,
    tier1_dir: str | Path | None = None,
    tier2_dir: str | Path | None = None,
    tier2_calibration_dir: str | Path | None = None,
    tier3_dir: str | Path | None = None,
    tier3_summary: str | Path | None = None,
    tier3_delta_leak: str | Path | None = None,
    tier3_responder: str | Path | None = None,
    tier4_dir: str | Path | None = None,
    t4_probe: str | Path | None = None,
    tier4_probe_manifest: str | Path | None = None,
) -> PaperArtifacts:
    """Resolve and load all available Tier 1-4 artifacts from Drive and/or explicit local paths."""
    d_root = Path(drive_root) if drive_root is not None else None
    metrics_dir = (d_root / "results" / "metrics") if d_root is not None else None
    proc_dir = (d_root / "data" / "processed") if d_root is not None else None
    t2_root = Path(tier2_dir) if tier2_dir is not None else ((d_root / "tier2") if d_root is not None else None)
    t1_root = Path(tier1_dir) if tier1_dir is not None else metrics_dir
    # Compatibility lookup supports both canonical tier2_lusc_decoder and legacy Drive folder/filenames
    cal_dirs: list[Path] = []
    if tier2_calibration_dir is not None:
        cal_dirs.append(Path(tier2_calibration_dir))
    if d_root is not None:
        cal_dirs.extend(
            [
                d_root / "results" / "tier2_lusc_decoder",
                d_root / "results" / "week4_lusc_decoder",
            ]
        )
    t3_root = Path(tier3_dir) if tier3_dir is not None else ((d_root / "results" / "tier3_clinical") if d_root is not None else None)
    t4_root = Path(tier4_dir) if tier4_dir is not None else ((d_root / "results" / "tier4_ablations") if d_root is not None else None)

    resolved: dict[str, str] = {}

    def _pick(key: str, candidates: Sequence[Path | None]) -> Path | None:
        p = _first_existing(candidates)
        if p is not None:
            resolved[key] = str(p)
        return p

    def _cal_candidates(*names: str) -> list[Path]:
        return [d / n for d in cal_dirs for n in names]

    cfg_p = _pick(
        "datasets_config",
        [Path(datasets_config) if datasets_config is not None else None, _default_datasets_config_path()],
    )

    # Tier 1
    t1_man_p = _pick(
        "tier1_manifest",
        [
            (t1_root / "tier1_sw900_manifest.csv") if t1_root else None,
            (proc_dir / "tier1_sw900_manifest.csv") if proc_dir else None,
        ],
    )
    t1_pd_p = _pick(
        "tier1_per_drug",
        [
            (t1_root / "tier1_sw900_100drugs_per_drug.csv") if t1_root else None,
            (metrics_dir / "tier1_sw900_100drugs_per_drug.csv") if metrics_dir else None,
        ],
    )
    t1_sum_p = _pick(
        "tier1_summary",
        [
            (t1_root / "tier1_sw900_100drugs_summary.json") if t1_root else None,
            (metrics_dir / "tier1_sw900_100drugs_summary.json") if metrics_dir else None,
        ],
    )
    t1_base_pd_p = _pick(
        "tier1_baselines_per_drug",
        [
            (t1_root / "tier1_gate3_baselines_per_drug.csv") if t1_root else None,
            (metrics_dir / "tier1_gate3_baselines_per_drug.csv") if metrics_dir else None,
        ],
    )
    t1_base_sum_p = _pick(
        "tier1_baselines_summary",
        [
            (t1_root / "tier1_gate3_baselines_summary.json") if t1_root else None,
            (metrics_dir / "tier1_gate3_baselines_summary.json") if metrics_dir else None,
        ],
    )

    # Tier 2
    t2_man_p = _pick("tier2_manifest", [(t2_root / "tier2_lusc_manifest.csv") if t2_root else None])
    t2_qc_p = _pick("tier2_gate2_qc", [(t2_root / "tier2_gate2_qc_report.json") if t2_root else None])
    t2_npz_p = _pick("tier2_contrasts_npz", [(t2_root / "tier2_lusc_contrasts.npz") if t2_root else None])
    t2_sweep_p = _pick(
        "tier2_decoder_sweep",
        [
            (t2_root / "tier2_pretrained_decoder_sweep.csv") if t2_root else None,
            (metrics_dir / "tier2_pretrained_decoder_sweep.csv") if metrics_dir else None,
        ],
    )
    t2_base_p = _pick(
        "tier2_baselines_per_contrast",
        [
            (t2_root / "tier2_baselines_per_contrast.csv") if t2_root else None,
            (metrics_dir / "tier2_baselines_per_contrast.csv") if metrics_dir else None,
        ],
    )
    t2_strat_p = _pick(
        "tier2_benchmark_by_stratum",
        [
            (t2_root / "tier2_benchmark_by_stratum.csv") if t2_root else None,
            (metrics_dir / "tier2_benchmark_by_stratum.csv") if metrics_dir else None,
        ],
    )
    t2_stats_p = _pick(
        "tier2_paired_stats",
        [
            (t2_root / "tier2_paired_stats_vs_baselines.csv") if t2_root else None,
            (metrics_dir / "tier2_paired_stats_vs_baselines.csv") if metrics_dir else None,
        ],
    )
    t2_sum_p = _pick(
        "tier2_summary",
        [
            (t2_root / "tier2_baselines_summary.json") if t2_root else None,
            (t2_root / "tier2_week3_summary.json") if t2_root else None,
            (metrics_dir / "tier2_baselines_summary.json") if metrics_dir else None,
            (metrics_dir / "tier2_week3_summary.json") if metrics_dir else None,
        ],
    )

    # Tier 2 Calibration (Gate 4)
    cal_pc_p = _pick("cal_per_contrast", _cal_candidates("tier2_cal_per_contrast_metrics.csv", "week4_per_contrast_metrics.csv"))
    cal_st_p = _pick("cal_benchmark_by_stratum", _cal_candidates("tier2_cal_benchmark_by_stratum.csv", "week4_benchmark_by_stratum.csv"))
    cal_ps_p = _pick("cal_paired_stats", _cal_candidates("tier2_cal_paired_stats.csv", "week4_paired_stats.csv"))
    cal_al_p = _pick("cal_alpha_sweep", _cal_candidates("tier2_cal_alpha_sweep_summary.csv", "week4_alpha_sweep_summary.csv"))
    cal_ab_p = _pick("cal_ablations_per_contrast", _cal_candidates("tier2_cal_ablations_per_contrast.csv", "week4_ablations_per_contrast.csv"))
    cal_hc_p = _pick("cal_hcc15_audit", _cal_candidates("tier2_cal_quarantined_hcc15_audit.csv", "week4_quarantined_hcc15_audit.csv"))
    cal_g4_p = _pick("cal_gate4_verdict", _cal_candidates("tier2_gate4_verdict.json", "week4_gate4_verdict.json"))
    cal_sm_p = _pick("cal_summary", _cal_candidates("tier2_lusc_decoder_summary.json", "week4_lusc_decoder_summary.json"))
    cal_loso_p = _pick("cal_loso_oof_npz", _cal_candidates("lusc_bulk_loso_oof_predictions.npz"))
    cal_loco_p = _pick("cal_loco_oof_npz", _cal_candidates("lusc_bulk_loco_oof_predictions.npz"))

    # Tier 3
    t3_sum_p = _pick(
        "tier3_eval_summary",
        [
            Path(tier3_summary) if tier3_summary is not None else None,
            (t3_root / "tier3_eval_summary.json") if t3_root else None,
        ],
    )
    t3_dl_p = _pick(
        "tier3_delta_leak",
        [
            Path(tier3_delta_leak) if tier3_delta_leak is not None else None,
            (t3_root / "tier3_tcell_delta_leak.json") if t3_root else None,
        ],
    )
    t3_resp_p = _pick(
        "tier3_responder_separation",
        [
            Path(tier3_responder) if tier3_responder is not None else None,
            (t3_root / "tier3_responder_separation.csv") if t3_root else None,
        ],
    )

    t3_sum_obj = _read_json_opt(t3_sum_p)
    t3_dl_obj = _read_json_opt(t3_dl_p)
    if t3_dl_obj is None and t3_sum_obj is not None and isinstance(t3_sum_obj.get("delta_leak_by_decoder"), Mapping):
        t3_dl_obj = dict(t3_sum_obj["delta_leak_by_decoder"])
    t3_pc_df: pd.DataFrame | None = None
    if t3_sum_obj is not None and isinstance(t3_sum_obj.get("per_contrast_metrics"), list) and t3_sum_obj["per_contrast_metrics"]:
        t3_pc_df = pd.DataFrame(t3_sum_obj["per_contrast_metrics"])

    # Tier 4
    t4_sum_p = _pick("tier4_summary", [(t4_root / "tier4_ablation_summary.json") if t4_root else None])
    t4_q_p = _pick("tier4_quantization", [(t4_root / "tier4_quantization_ablation.csv") if t4_root else None])
    t4_tr_p = _pick("tier4_truncation", [(t4_root / "tier4_truncation_ablation.csv") if t4_root else None])
    t4_rm_p = _pick("tier4_repeat_m", [(t4_root / "tier4_repeat_m_ablation.csv") if t4_root else None])
    t4_tk_p = _pick("tier4_topk", [(t4_root / "tier4_topk_ablation.csv") if t4_root else None])
    t4_pm_p = _pick("tier4_prior_mode", [(t4_root / "tier4_prior_mode_ablation.csv") if t4_root else None])
    t4_pr_p = _pick(
        "tier4_t4_probe",
        [
            Path(t4_probe) if t4_probe is not None else None,
            (t4_root / "tier4_t4_hardware_probe.json") if t4_root else None,
        ],
    )
    t4_man_p = _pick(
        "tier4_probe_manifest",
        [
            Path(tier4_probe_manifest) if tier4_probe_manifest is not None else None,
            (t4_root / "tier4_probe_manifest.json") if t4_root else None,
        ],
    )

    t4_sum_obj = _read_json_opt(t4_sum_p)
    t4_probe_obj = _read_json_opt(t4_pr_p)
    if t4_probe_obj is None and t4_sum_obj is not None:
        meta_probe = (t4_sum_obj.get("metadata") or {}).get("t4_hardware_probe")
        if isinstance(meta_probe, Mapping) and meta_probe:
            t4_probe_obj = {"precisions": dict(meta_probe)}

    return PaperArtifacts(
        datasets_config=_read_yaml_opt(cfg_p),
        tier1_manifest=_read_csv_opt(t1_man_p),
        tier1_per_drug=_read_csv_opt(t1_pd_p),
        tier1_summary=_read_json_opt(t1_sum_p),
        tier1_baselines_per_drug=_read_csv_opt(t1_base_pd_p),
        tier1_baselines_summary=_read_json_opt(t1_base_sum_p),
        tier2_manifest=_read_csv_opt(t2_man_p),
        tier2_gate2_qc=_read_json_opt(t2_qc_p),
        tier2_decoder_sweep=_read_csv_opt(t2_sweep_p),
        tier2_baselines_per_contrast=_read_csv_opt(t2_base_p),
        tier2_benchmark_by_stratum=_read_csv_opt(t2_strat_p),
        tier2_paired_stats=_read_csv_opt(t2_stats_p),
        tier2_summary=_read_json_opt(t2_sum_p),
        tier2_contrasts_npz=t2_npz_p,
        cal_per_contrast=_read_csv_opt(cal_pc_p),
        cal_benchmark_by_stratum=_read_csv_opt(cal_st_p),
        cal_paired_stats=_read_csv_opt(cal_ps_p),
        cal_alpha_sweep=_read_csv_opt(cal_al_p),
        cal_ablations_per_contrast=_read_csv_opt(cal_ab_p),
        cal_hcc15_audit=_read_csv_opt(cal_hc_p),
        cal_gate4_verdict=_read_json_opt(cal_g4_p),
        cal_summary=_read_json_opt(cal_sm_p),
        cal_loso_oof_npz=cal_loso_p,
        cal_loco_oof_npz=cal_loco_p,
        tier3_eval_summary=t3_sum_obj,
        tier3_delta_leak=t3_dl_obj,
        tier3_responder_separation=_read_csv_opt(t3_resp_p),
        tier3_per_contrast=t3_pc_df,
        tier4_summary=t4_sum_obj,
        tier4_quantization=_read_csv_opt(t4_q_p),
        tier4_truncation=_read_csv_opt(t4_tr_p),
        tier4_repeat_m=_read_csv_opt(t4_rm_p),
        tier4_topk=_read_csv_opt(t4_tk_p),
        tier4_prior_mode=_read_csv_opt(t4_pm_p),
        tier4_t4_probe=t4_probe_obj,
        tier4_probe_manifest=_read_json_opt(t4_man_p),
        resolved_paths=resolved,
    )
