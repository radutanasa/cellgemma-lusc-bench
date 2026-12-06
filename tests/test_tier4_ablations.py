"""Offline unit and integration tests for Tier 4 (Gate 6) ablations, HF quant runner, and CLI."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cellgemma_lusc.checkpoint import JsonlCheckpointStore
from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord, Tier2LUSCBundle, save_tier2_bundle
from cellgemma_lusc.data.tahoe_sw900 import TahoeSW900SmokeBundle, save_smoke_bundle
from cellgemma_lusc.data.tier3_common import (
    Tier3CohortBundle,
    Tier3ContrastRecord,
    normalize_cellgemma_log1p,
    save_tier3_bundle,
)
from cellgemma_lusc.decoder.expression_decoder import ExpressionDecoder, save_decoder, task_one_hot
from cellgemma_lusc.evaluation.tier4_ablations import (
    TierEvalDataset,
    build_tier4_probe_manifest,
    evaluate_gate6_summary,
    evaluate_live_truncation_verification,
    evaluate_prior_mode_ablation,
    evaluate_quantization_ablation,
    evaluate_repeat_m_ablation,
    evaluate_topk_ablation,
    evaluate_truncation_ablation,
    save_tier4_ablation_outputs,
    truncate_generation_to_token_budget,
)
from cellgemma_lusc.inference.hf_quant_runner import (
    HFQuantCellGemmaRunner,
    HFQuantConfig,
    resolve_nf4_compute_dtype,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_trained_decoder(seed: int = 0) -> ExpressionDecoder:
    torch.manual_seed(seed)
    dec = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32]).eval()
    with torch.no_grad():
        dec.bn0.running_mean.zero_()
        dec.bn0.running_var.fill_(1.0)
        for slot in (0, 1, 2, 3, 7):
            dec.bn0.running_mean[4 + slot] = 0.2
            dec.bn0.running_var[4 + slot] = 0.16
        for dead in (4, 5, 6):
            dec.bn0.running_mean[4 + dead] = 0.0
            dec.bn0.running_var[4 + dead] = 0.0
    return dec


class _MockTokenizer:
    bos_token_id = 2
    eos_token_id = 1
    pad_token_id = 0

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 107 if tok == "<turn|>" else -1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Deterministic word-level encoding (1 token per whitespace-separated word + BOS if present)
        words = text.split()
        ids = [self.bos_token_id] if text.startswith("<bos>") else []
        ids.extend(10 + (abs(hash(w)) % 90) for w in words)
        return ids

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, add_special_tokens: bool = False):
        seqs = []
        for t in texts:
            toks = [self.bos_token_id, 11, 12, 13]
            seqs.append(toks)
        return {"input_ids": torch.tensor(seqs, dtype=torch.long)}

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        n = len(token_ids)
        return " ".join(f"+G{i % 12}" if i % 2 == 0 else f"-G{(i + 6) % 12}" for i in range(max(2, n)))


class _MockModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.generate_calls = 0

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.generate_calls += 1
        bs, prompt_len = input_ids.shape
        n_new = min(6, int(kwargs.get("max_new_tokens", 6)))
        gen = torch.full((bs, n_new), 25, dtype=torch.long)
        return torch.cat([input_ids, gen], dim=1)


def test_hf_quant_compute_dtype_t4_vs_l4_and_config_validation():
    assert resolve_nf4_compute_dtype("auto", cuda_capability=(7, 5)) == torch.float16
    assert resolve_nf4_compute_dtype("auto", cuda_capability=(8, 9)) == torch.bfloat16
    assert resolve_nf4_compute_dtype("float16") == torch.float16
    assert resolve_nf4_compute_dtype("bfloat16") == torch.bfloat16
    with pytest.raises(ValueError, match="Unsupported precision"):
        HFQuantConfig(precision="fp8")


def test_hf_quant_runner_jsonl_resume_vram_telemetry_and_no_double_bos(tmp_path: Path):
    model = _MockModel()
    tok = _MockTokenizer()
    ckpt = tmp_path / "quant_nf4.jsonl"
    cfg = HFQuantConfig(precision="nf4", num_repeats=2, batch_size=2, max_new_tokens=8192, seed=42)
    runner = HFQuantCellGemmaRunner(
        cfg,
        model=model,
        tokenizer=tok,
        vram_probe=lambda: {"peak_vram_allocated_gb": 5.25, "peak_vram_reserved_gb": 6.10},
    )

    items = [
        {"prompt_id": "p1", "prompt": "Source: G0 G1\nTarget: ", "tier": "tier1"},
        {
            "prompt_id": "p2",
            "prompt": "<bos><|turn>user\nSource: G0 G1\nTarget: <turn|>\n<|turn>model\n",
            "tier": "tier3",
        },
    ]
    res1 = runner.run(items, ckpt)
    assert set(res1.keys()) == {"p1", "p2"}
    assert model.generate_calls == 2
    rec1 = res1["p1"]
    assert rec1["precision"] == "nf4"
    assert rec1["peak_vram_allocated_gb"] == pytest.approx(5.25)
    assert rec1["peak_vram_reserved_gb"] == pytest.approx(6.10)
    assert rec1["fits_in_16gb_t4"] is True
    assert rec1["total_generated_tokens"] == 12
    assert rec1["tokens_per_second"] > 0.0
    assert rec1["is_truncated"] == [False, False]

    # Resume with 2 completed + 1 new item -> only 1 new generate() call
    res2 = runner.run(items + [{"prompt_id": "p3", "prompt": "Source: G2\nTarget: ", "tier": "tier2"}], ckpt)
    assert set(res2.keys()) == {"p1", "p2", "p3"}
    assert model.generate_calls == 3


def _build_synthetic_tiers(tmp_path: Path):
    genes = [f"G{i}" for i in range(16)]
    rng = np.random.default_rng(7)

    # Tier 1: 9 drugs across 3 plates
    t1_ctrl = rng.uniform(0.5, 3.0, size=(9, len(genes))).astype(np.float32)
    t1_pert = np.maximum(0.0, t1_ctrl + rng.normal(0.0, 0.4, size=(9, len(genes)))).astype(np.float32)
    t1_bundle = TahoeSW900SmokeBundle(
        genes=genes,
        drug_names=[f"Drug{i}" for i in range(9)],
        plates=["plate3", "plate6", "plate9"] * 3,
        smiles=[f"{'C' * (i + 2)}O" for i in range(9)],
        concentrations_um=[5.0] * 9,
        ctrl_expr=t1_ctrl,
        pert_expr=t1_pert,
        effect_l2=np.ones(9, dtype=np.float32),
        n_pert_cells=np.full(9, 300, dtype=np.int64),
        n_ctrl_cells=np.full(9, 800, dtype=np.int64),
        split_half_r=np.linspace(0.65, 0.95, 9).astype(np.float32),
    )

    # Tier 2: 4 unseen primary + 1 SW 900 + 1 exploratory + 1 bonus (must exclude last 3)
    t2_specs = [
        ("T2_C1", "GSE192870", "core_in_vitro", "NCI-H520", "Palbociclib", "drug", False),
        ("T2_C2", "GSE302469", "core_in_vitro", "NCI-H1703", "Vorinostat", "drug", False),
        ("T2_C3", "GSE354489", "core_in_vitro", "SK-MES-1", "NFE2L2", "gene_knockdown", False),
        ("T2_C4", "GSE283955", "core_in_vitro", "NCI-H2170", "CREB3L1", "gene_activation", False),
        ("T2_SW900", "GSE162676", "audit_arm_cross_line_prmt1i", "SW 900", "GSK3368712", "drug", False),
        ("T2_IFNG", "GSE150300", "core_in_vitro_exploratory_n1", "NCI-H1703", "IFNG", "cytokine", False),
        ("T2_BONUS", "GSE221430", "core_in_vitro", "HCC-95", "BIRC6", "gene_knockdown", True),
    ]
    t2_contrasts = []
    for cid, acc, st, cl, pert, ptype, is_bonus in t2_specs:
        c_vec = rng.uniform(1.0, 5.0, size=len(genes)).astype(np.float32)
        d_vec = rng.normal(0.0, 0.8, size=len(genes)).astype(np.float32)
        t2_contrasts.append(
            Tier2ContrastRecord(
                contrast_id=cid, accession=acc, stratum=st, assay_type="bulk_rna_seq",
                cell_line=cl, perturbation=pert, perturbation_type=ptype, dose="1 uM", timepoint="24 h",
                n_ctrl=3, n_pert=3, ready_for_deseq2=True, de_method="pydeseq2", sign_flipped=False,
                in_original_plan=not is_bonus, bonus_unseen_lusc=is_bonus,
                ctrl_log1p_cp10k=c_vec, ctrl_log2_cpm=c_vec * 1.2, pert_log2_cpm=c_vec * 1.2 + d_vec,
                delta_lfc=d_vec, padj=np.full(len(genes), 0.01, dtype=np.float32),
                mapped_genes=len(genes), gene_coverage_frac=1.0, split_half_r=0.85,
                n_degs_fdr05=len(genes), n_degs_fdr05_lfc05=8, pca_separable=True, gate2_pass=True, gate2_reason="pass",
            )
        )
    t2_bundle = Tier2LUSCBundle(genes=genes, contrasts=t2_contrasts)

    # Tier 3: 4 GSE176021 leakage + 6 unseen + 1 reference-only pre-Tx bulk (n_pb_trt=0)
    base_c = normalize_cellgemma_log1p(np.linspace(1.0, 16.0, len(genes), dtype=np.float32))
    g17_recs = [
        Tier3ContrastRecord(f"G17_P{i}_t_nk", "GSE176021", f"MD0{i}", "t_nk", "normal_lung_to_tumor_pd1", "Nivolumab", "MPR" if i < 2 else "Non-MPR", "10x", 40, 40, 2, 2, True, False)
        for i in range(4)
    ]
    g17_ctrl = np.tile(base_c, (4, 1))
    g17_obs = rng.normal(0.0, 0.5, size=(4, len(genes))).astype(np.float32)
    g17_bundle = Tier3CohortBundle("GSE176021", genes, g17_ctrl, g17_ctrl + g17_obs, g17_obs, g17_recs)

    g24_recs = [
        Tier3ContrastRecord(f"G24_P{i}_{comp}", "GSE243013_vs_GSE154826", f"P{i}", comp, "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "pCR" if i % 2 == 0 else "non-MPR", "10x", 40, 40, 2, 2, False, True)
        for i, comp in enumerate(("t_nk", "t_nk", "b_plasma", "b_plasma", "myeloid", "myeloid"))
    ] + [
        Tier3ContrastRecord("G20_REF_bulk", "GSE207422", "P07", "bulk_lusc", "pre_tx_bulk_reference", "anti_pd1_chemo", "NMPR", "bulk", 1, 0, 1, 0, False, False)
    ]
    g24_ctrl = np.tile(base_c, (len(g24_recs), 1))
    g24_obs = rng.normal(0.0, 0.4, size=(len(g24_recs), len(genes))).astype(np.float32)
    g24_bundle = Tier3CohortBundle("GSE243013_vs_GSE154826", genes, g24_ctrl, g24_ctrl + g24_obs, g24_obs, g24_recs)

    return genes, t1_bundle, t2_bundle, [g17_bundle, g24_bundle]


def test_build_tier4_probe_manifest_stratification_and_exclusions(tmp_path: Path):
    _, t1_b, t2_b, t3_bs = _build_synthetic_tiers(tmp_path)
    m1 = build_tier4_probe_manifest(tier1_bundle=t1_b, tier2_bundle=t2_b, tier3_bundles=t3_bs, n_tier1=6, n_tier2=31, n_tier3_unseen=4, seed=42)
    m2 = build_tier4_probe_manifest(tier1_bundle=t1_b, tier2_bundle=t2_b, tier3_bundles=t3_bs, n_tier1=6, n_tier2=31, n_tier3_unseen=4, seed=42)
    assert m1 == m2  # 100% deterministic
    assert m1["counts"]["tier1"] == 6
    assert len({x["plate"] for x in m1["tier1"]}) == 3  # balanced across all 3 plates
    assert {x["item_id"] for x in m1["tier2"]} == {"T2_C1", "T2_C2", "T2_C3", "T2_C4"}  # SW900/IFNG/bonus excluded
    assert m1["counts"]["tier3_leakage"] == 4
    assert m1["counts"]["tier3_unseen"] == 4
    assert "G20_REF_bulk" not in {x["item_id"] for x in m1["tier3"]}


def test_posthoc_repeat_m_and_truncation_with_clamp_and_tokenizer():
    genes = [f"G{i}" for i in range(16)]
    dec = _make_trained_decoder(3)
    ctrl = np.full((4, 16), 1.5, dtype=np.float32)
    true_d = np.tile(np.linspace(1.0, -1.0, 16, dtype=np.float32), (4, 1))
    long_up = " ".join(f"+G{i}" for i in range(8))
    long_dn = " ".join(f"-G{i}" for i in range(8, 16))
    full_gen = f"{long_up} {long_dn} " + " ".join(f"+X{i}" for i in range(400))

    gens_by_id = {
        f"id{i}": [full_gen, f"+G0 +G1 -G14 -G15 {full_gen}", f"+G2 -G13 {full_gen}", full_gen, f"+G0 -G15 {full_gen}"]
        for i in range(4)
    }
    ds = TierEvalDataset(
        tier_name="tier3",
        item_ids=[f"id{i}" for i in range(4)],
        genes=genes,
        ctrl_expr=ctrl,
        base_expr=ctrl,
        true_deltas=true_d,
        generations_by_id=gens_by_id,
        is_truncated_by_id={f"id{i}": [False] * 5 for i in range(4)},
        decoder=dec,
        prior_mode="unconditioned",
        task_one_hot=task_one_hot("unconditioned"),
        decoder_name="tisch",
        compartments=["t_nk", "t_nk", "t_nk", "t_nk"],
        is_leakage_control=[True, True, False, False],
    )

    rep_rows = evaluate_repeat_m_ablation([ds], m_grid=(1, 3, 5), seed=42)
    by_m = {r["m_requested"]: r for r in rep_rows}
    assert set(by_m.keys()) == {1, 3, 5}
    assert by_m[1]["n_draws"] == 5
    assert by_m[3]["n_draws"] == 10
    assert by_m[5]["n_draws"] == 1 and by_m[5]["pearson_delta_std"] == 0.0
    assert np.isfinite(by_m[5]["delta_leak_pearson"])

    # Prefix truncation: deterministic approx vs mock HF tokenizer
    t_txt, was_t, orig_n, kept_n, mode = truncate_generation_to_token_budget(full_gen, 550)
    assert was_t is True and mode == "deterministic_approx" and kept_n <= 550 < orig_n and len(t_txt.split()) < len(full_gen.split())

    class _SimpleTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text.split())))

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"+G{i % 16}" for i in ids)

    _, was_t2, _, kept_n2, mode2 = truncate_generation_to_token_budget(full_gen, 10, tokenizer=_SimpleTok())
    assert was_t2 is True and kept_n2 == 10 and mode2 == "hf_tokenizer"

    trunc_rows = evaluate_truncation_ablation([ds], budgets=(550, 1024, 8192), clamp_modes=(False, True))
    assert len(trunc_rows) == 6
    r_8192 = next(r for r in trunc_rows if r["budget_tokens"] == 8192 and not r["apply_truncation_clamp"])
    assert r_8192["delta_pearson_vs_8192"] == pytest.approx(0.0)
    assert r_8192["gene_retention_frac_vs_8192"] == pytest.approx(1.0)
    r_550_no = next(r for r in trunc_rows if r["budget_tokens"] == 550 and not r["apply_truncation_clamp"])
    r_550_cl = next(r for r in trunc_rows if r["budget_tokens"] == 550 and r["apply_truncation_clamp"])
    assert r_550_no["truncation_rate"] > 0.0
    assert r_550_cl["apply_truncation_clamp"] is True


def test_quant_topk_prior_mode_dead_slot_guard_and_gate6_verdict(tmp_path: Path):
    genes = [f"G{i}" for i in range(12)]
    dec = _make_trained_decoder(5)
    ctrl = np.full((2, 12), 1.0, dtype=np.float32)
    true_d = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0, -1, -1, -1], [-1, -1, -1, 0, 0, 0, 0, 0, 0, 1, 1, 1]], dtype=np.float32)

    def _mk_ds(gen: str, prec_vram: float | None = None, oh=None, pm="mean_global") -> TierEvalDataset:
        return TierEvalDataset(
            tier_name="tier1",
            item_ids=["d0", "d1"],
            genes=genes,
            ctrl_expr=ctrl,
            base_expr=ctrl,
            true_deltas=true_d,
            generations_by_id={"d0": [gen], "d1": [gen]},
            is_truncated_by_id={"d0": [False], "d1": [False]},
            decoder=dec,
            prior_mode=pm,
            task_one_hot=oh or task_one_hot(pm),
            decoder_name="tahoe",
            telemetry_by_id=(
                {"d0": {"peak_vram_allocated_gb": prec_vram, "peak_vram_reserved_gb": prec_vram + 0.5, "wall_time_s": 2.0, "tokens_per_second": 45.0}}
                if prec_vram is not None
                else {}
            ),
        )

    q_rows = evaluate_quantization_ablation({
        "bf16": [_mk_ds("+G0 +G1 -G10 -G11", 15.8)],
        "int8": [_mk_ds("+G0 +G1 -G10 -G11", 9.2)],
        "nf4": [_mk_ds("+G0 -G11", 5.6)],
    })
    by_p = {r["precision"]: r for r in q_rows}
    assert by_p["bf16"]["delta_pearson_vs_bf16"] == pytest.approx(0.0)
    assert by_p["nf4"]["fits_in_16gb_t4"] is True
    assert by_p["nf4"]["peak_vram_allocated_gb"] == pytest.approx(5.6)

    k_rows = evaluate_topk_ablation({250: [_mk_ds("+G0 -G11")], 500: [_mk_ds("+G0 +G1 -G11")], 1000: [_mk_ds("+G0 +G1 -G10 -G11")]})
    assert next(r for r in k_rows if r["top_k"] == 1000)["delta_pearson_vs_k1000"] == pytest.approx(0.0)

    # Dead BatchNorm1d slot oh[6] MUST raise ValueError in prior-mode ablation
    with pytest.raises(ValueError, match="untrained/dead BatchNorm1d"):
        evaluate_prior_mode_ablation({"unconditioned": [_mk_ds("+G0 -G11", oh=(0, 0, 0, 0, 0, 0, 1, 0), pm="unconditioned")]})

    pm_rows = evaluate_prior_mode_ablation({
        "unconditioned": [_mk_ds("+G0 -G11", pm="unconditioned")],
        "mean_global": [_mk_ds("+G0 +G1 -G10 -G11", pm="mean_global")],
    })
    assert len(pm_rows) == 2

    # Gate 6 partial vs pass
    rep_rows = evaluate_repeat_m_ablation([_mk_ds("+G0 +G1 -G10 -G11")], m_grid=(1, 3, 5))
    tr_rows = evaluate_truncation_ablation([_mk_ds("+G0 +G1 -G10 -G11")], budgets=(550, 8192))
    g6_partial = evaluate_gate6_summary(repeat_m_rows=rep_rows, truncation_rows=tr_rows)
    assert g6_partial["passed"] is False and g6_partial["status"] == "PARTIAL_PENDING_GPU_PHASES"

    tr_with_live = tr_rows + evaluate_live_truncation_verification([_mk_ds("+G0 -G11")], tr_rows)
    g6_pass = evaluate_gate6_summary(
        repeat_m_rows=rep_rows,
        truncation_rows=tr_with_live,
        quantization_rows=q_rows,
        topk_rows=k_rows,
        prior_mode_rows=pm_rows,
        required_quant_precisions=("nf4", "int8"),
    )
    assert g6_pass["passed"] is True and g6_pass["status"] == "PASS"

    saved = save_tier4_ablation_outputs(
        tmp_path / "t4_out",
        repeat_m_rows=rep_rows,
        truncation_rows=tr_with_live,
        quantization_rows=q_rows,
        topk_rows=k_rows,
        prior_mode_rows=pm_rows,
        gate6_summary=g6_pass,
    )
    assert (tmp_path / "t4_out" / "tier4_ablation_summary.json").is_file()
    assert len(saved["written_files"]) >= 6


def test_run_tier4_ablations_cli_end_to_end_offline_and_legacy_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # CLI --help check
    res_help = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_tier4_ablations.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_help.returncode == 0

    mod = _load_script("run_tier4_ablations.py")
    genes, t1_b, t2_b, t3_bs = _build_synthetic_tiers(tmp_path)
    drive = tmp_path / "drive"

    # Seed legacy Tier 1 + Tier 2 + Tier 3 Drive artifacts to verify auto-resolution
    (drive / "data" / "processed").mkdir(parents=True)
    (drive / "results" / "predictions").mkdir(parents=True)
    (drive / "results" / "tier3_clinical").mkdir(parents=True)
    save_smoke_bundle(t1_b, drive / "data" / "processed" / "week1_sw900_active_top20_v2.npz")
    save_tier2_bundle(t2_b, drive / "tier2")
    for b in t3_bs:
        save_tier3_bundle(b, drive / "tier3" / "processed")
    save_decoder(_make_trained_decoder(1), drive / "results" / "week4_lusc_decoder" / "lusc_bulk_decoder", mean_delta_global={g: 0.02 for g in genes})

    # Seed cached bf16 JSONLs
    s1 = JsonlCheckpointStore(drive / "results" / "predictions" / "week1_sw900_vllm_bf16_v2.jsonl")
    for i, d in enumerate(t1_b.drug_names):
        s1.append({"prompt_id": f"tier1_sw900_{t1_b.plates[i]}_{d}", "generations": ["+G0 +G1 -G14 -G15"] * 5, "is_truncated": [False] * 5})
    s2 = JsonlCheckpointStore(drive / "results" / "predictions" / "tier2_lusc_mean_global_vllm_bf16.jsonl")
    for c in t2_b.contrasts:
        s2.append({"prompt_id": f"tier2_{c.contrast_id}__mean_global__raw_log2cpm", "generations": ["+G0 +G2 -G13 -G15"] * 5, "is_truncated": [False] * 5, "metadata": {"contrast_id": c.contrast_id}})
    s3 = JsonlCheckpointStore(drive / "results" / "tier3_clinical" / "tier3_generations.jsonl")
    for b in t3_bs:
        for rec in b.records:
            if rec.n_pseudobulks_treated > 0:
                s3.append({"prompt_id": rec.contrast_id, "contrast_id": rec.contrast_id, "generations": ["+G0 +G1 -G14 -G15"] * 5, "is_truncated": [False] * 5})

    resolved = mod.resolve_drive_artifacts(drive, mod.build_arg_parser().parse_args(["--phase", "eval_cpu"]))
    assert resolved["tier1_bundle"] is not None and resolved["tier1_bundle"].name == "week1_sw900_active_top20_v2.npz"
    assert resolved["lusc_bulk_dir"] is not None and resolved["lusc_bulk_dir"].name == "lusc_bulk_decoder"

    # Mock HF decoder downloads, kg_sentences, HFQuantCellGemmaRunner, snapshot_download & VLLMCellGemmaRunner
    monkeypatch.setattr(mod, "load_pretrained_decoder", lambda name, **kw: (_make_trained_decoder(2), {g: 0.01 for g in genes}))
    monkeypatch.setattr(mod, "load_kg_sentences", lambda **kw: {g: f"{g} KG sentence" for g in genes + ["NFE2L2", "CREB3L1", "IFNG", "BIRC6"]})

    class _FakeQuantRunner:
        def __init__(self, cfg, **kw):
            self.cfg = cfg

        def run(self, items, ckpt_path):
            st = JsonlCheckpointStore(ckpt_path)
            for it in items:
                st.append({
                    "prompt_id": it["prompt_id"],
                    "prompt_sha256": it["prompt_sha256"],
                    "precision": self.cfg.precision,
                    "generations": ["+G0 -G15"] * self.cfg.num_repeats,
                    "generated_tokens": [6] * self.cfg.num_repeats,
                    "is_truncated": [False] * self.cfg.num_repeats,
                    "wall_time_s": 1.2,
                    "tokens_per_second": 30.0,
                    "peak_vram_allocated_gb": 5.5 if self.cfg.precision == "nf4" else 9.0,
                    "peak_vram_reserved_gb": 6.2 if self.cfg.precision == "nf4" else 9.8,
                    "metadata": {k: v for k, v in it.items() if k not in ("prompt_id", "prompt")},
                })
            return st.load_by_prompt_id()

        def close(self):
            pass

    class _FakeVLLMRunner:
        def __init__(self, cfg):
            self.cfg = cfg
            self.tokenizer = _MockTokenizer()
            self.sampling_params = None

        def run(self, items, ckpt_path):
            st = JsonlCheckpointStore(ckpt_path)
            for it in items:
                st.append({
                    "prompt_id": it["prompt_id"],
                    "prompt_sha256": it["prompt_sha256"],
                    "generations": ["+G0 +G1 -G14"] * self.cfg.num_repeats,
                    "generated_tokens": [6] * self.cfg.num_repeats,
                    "is_truncated": [self.cfg.max_new_tokens <= 550] * self.cfg.num_repeats,
                    "metadata": {k: v for k, v in it.items() if k not in ("prompt_id", "prompt")},
                })
            return st.load_by_prompt_id()

        def close(self):
            pass

    monkeypatch.setattr(mod, "HFQuantCellGemmaRunner", _FakeQuantRunner)
    monkeypatch.setattr(mod, "VLLMCellGemmaRunner", _FakeVLLMRunner)
    monkeypatch.setattr(mod, "build_vllm_sampling_params", lambda tok, cfg: {"max_tokens": cfg.max_new_tokens})
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(tmp_path / "fake_hf"))

    base_cli = [
        "--drive-root", str(drive),
        "--hf-cache-dir", str(tmp_path / "hf_cache"),
        "--n-tier1-probe", "3",
        "--n-tier2-probe", "4",
        "--n-tier3-unseen-probe", "4",
        "--num-repeats", "2",
        "--skip-gpu-check",
    ]
    mod.run_phase_posthoc_cpu(mod.build_arg_parser().parse_args(["--phase", "posthoc_cpu", *base_cli]))
    mod.run_phase_quant_t4(mod.build_arg_parser().parse_args(["--phase", "quant_t4", *base_cli]))
    mod.run_phase_sensitivity_l4(mod.build_arg_parser().parse_args(["--phase", "sensitivity_l4", *base_cli]))
    final_sum = mod.run_phase_eval_cpu(mod.build_arg_parser().parse_args(["--phase", "eval_cpu", *base_cli]))

    assert final_sum["gate6_summary"]["passed"] is True
    assert final_sum["gate6_summary"]["status"] == "PASS"
    out_dir = drive / "results" / "tier4_ablations"
    for fname in (
        "tier4_probe_manifest.json",
        "tier4_repeat_m_ablation.csv",
        "tier4_truncation_ablation.csv",
        "tier4_quantization_ablation.csv",
        "tier4_topk_ablation.csv",
        "tier4_prior_mode_ablation.csv",
        "tier4_ablation_summary.json",
    ):
        assert (out_dir / fname).is_file(), f"Missing {fname}"
