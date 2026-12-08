"""Offline unit and integration tests for Tier 4 (Gate 6) ablations, HF quant runner, and CLI."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
    build_quantization_load_kwargs,
    resolve_nf4_compute_dtype,
    resolve_prompt_batch_size,
    run_hf_quant_inference,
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
        words = text.split()
        ids = [self.bos_token_id] if text.startswith("<bos>") else []
        ids.extend(10 + (abs(hash(w)) % 90) for w in words)
        return ids

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, add_special_tokens: bool = False):
        seqs = [[self.bos_token_id, 11, 12, 13] for _ in texts]
        return {"input_ids": torch.tensor(seqs, dtype=torch.long)}

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        n = len(token_ids)
        return " ".join(f"+G{i % 12}" if i % 2 == 0 else f"-G{(i + 6) % 12}" for i in range(max(2, n)))


class _MockModel(torch.nn.Module):
    def __init__(self, *, oom_above_bs: int | None = None, always_oom: bool = False) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.generate_calls = 0
        self.seen_num_return_sequences: list[int] = []
        self.oom_above_bs = oom_above_bs
        self.always_oom = always_oom

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.generate_calls += 1
        n_ret = int(kwargs.get("num_return_sequences", 1))
        self.seen_num_return_sequences.append(n_ret)
        if self.always_oom or (self.oom_above_bs is not None and n_ret > self.oom_above_bs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        n_new = min(6, int(kwargs.get("max_new_tokens", 6)))
        base = input_ids.repeat(n_ret, 1)
        gen = torch.full((n_ret, n_new), 25, dtype=torch.long)
        return torch.cat([base, gen], dim=1)


def test_hf_quant_load_kwargs_gemma4_overflow_safe_bf16_t4_fp32_and_torchao_int8(
    monkeypatch: pytest.MonkeyPatch,
):
    # Gemma 4 overflows float16 (>65504): auto NF4 compute MUST be float32 on T4 (SM 7.5) and bfloat16 on L4 (SM 8.9)
    assert resolve_nf4_compute_dtype("auto", cuda_capability=(7, 5)) == torch.float32
    assert resolve_nf4_compute_dtype("auto", cuda_capability=(8, 9)) == torch.bfloat16
    assert resolve_nf4_compute_dtype("float32") == torch.float32
    assert resolve_nf4_compute_dtype("bfloat16") == torch.bfloat16

    class _FakeBnB:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    class _FakeTorchAoCfg:
        def __init__(self, quant_type: Any = None, **kw: Any) -> None:
            self.quant_type = quant_type
            self.kw = kw

    class _FakeInt8WO:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    fake_tf = types.ModuleType("transformers")
    fake_tf.BitsAndBytesConfig = _FakeBnB  # type: ignore[attr-defined]
    fake_tf.TorchAoConfig = _FakeTorchAoCfg  # type: ignore[attr-defined]
    fake_tao = types.ModuleType("torchao")
    fake_tao_q = types.ModuleType("torchao.quantization")
    fake_tao_q.Int8WeightOnlyConfig = _FakeInt8WO  # type: ignore[attr-defined]
    fake_tao.quantization = fake_tao_q  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "torchao", fake_tao)
    monkeypatch.setitem(sys.modules, "torchao.quantization", fake_tao_q)

    # T4 (SM 7.5) NF4: pinned GPU 0, model dtype=bfloat16 (2B/param, 1e38 range!), compute_dtype=float32 (overflow-proof!)
    kw_t4_nf4 = build_quantization_load_kwargs("nf4", cuda_capability=(7, 5))
    assert kw_t4_nf4["device_map"] == {"": 0}
    assert kw_t4_nf4["dtype"] == torch.bfloat16
    assert kw_t4_nf4["attn_implementation"] == "sdpa"
    assert isinstance(kw_t4_nf4["quantization_config"], _FakeBnB)
    assert kw_t4_nf4["quantization_config"].kw["bnb_4bit_compute_dtype"] == torch.float32
    assert kw_t4_nf4["quantization_config"].kw["bnb_4bit_use_double_quant"] is True

    # L4 (SM 8.9) NF4: pinned GPU 0, model dtype=bfloat16, native BF16 Tensor Core compute_dtype=bfloat16
    kw_l4_nf4 = build_quantization_load_kwargs("nf4", cuda_capability=(8, 9))
    assert kw_l4_nf4["device_map"] == {"": 0}
    assert kw_l4_nf4["dtype"] == torch.bfloat16
    assert kw_l4_nf4["quantization_config"].kw["bnb_4bit_compute_dtype"] == torch.bfloat16

    # int8 (auto): prefers TorchAoConfig(Int8WeightOnlyConfig()) with bfloat16 (avoids LLM.int8 fp16 outlier overflow!)
    kw_int8_auto = build_quantization_load_kwargs("int8", cuda_capability=(8, 9))
    assert kw_int8_auto["device_map"] == {"": 0}
    assert kw_int8_auto["dtype"] == torch.bfloat16
    assert isinstance(kw_int8_auto["quantization_config"], _FakeTorchAoCfg)
    assert isinstance(kw_int8_auto["quantization_config"].quant_type, _FakeInt8WO)

    # int8 explicit bnb opt-in still works with dtype=bfloat16
    kw_int8_bnb = build_quantization_load_kwargs("int8", int8_backend="bnb", cuda_capability=(8, 9))
    assert kw_int8_bnb["dtype"] == torch.bfloat16
    assert isinstance(kw_int8_bnb["quantization_config"], _FakeBnB)
    assert kw_int8_bnb["quantization_config"].kw["load_in_8bit"] is True

    with pytest.raises(ValueError, match="Unsupported precision"):
        HFQuantConfig(precision="fp8")
    with pytest.raises(ValueError, match="Unsupported int8_backend"):
        HFQuantConfig(precision="int8", int8_backend="unknown")


def test_hf_quant_runner_batched_repeats_resume_and_graceful_oom_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    tok = _MockTokenizer()

    # 1. Batched num_return_sequences=3 succeeds in 1 generate() call per prompt + JSONL resume + live progress log
    model_batched = _MockModel()
    ckpt = tmp_path / "quant_nf4.jsonl"
    cfg = HFQuantConfig(precision="nf4", num_repeats=3, batch_size=3, max_new_tokens=8192, seed=42)
    runner = HFQuantCellGemmaRunner(
        cfg,
        model=model_batched,
        tokenizer=tok,
        vram_probe=lambda: {"peak_vram_allocated_gb": 10.6, "peak_vram_reserved_gb": 11.4},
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
    out_logs = capsys.readouterr().out
    assert "[hf-quant] [1/2]" in out_logs and "[hf-quant] [2/2]" in out_logs and "eta=" in out_logs
    assert set(res1.keys()) == {"p1", "p2"}
    assert model_batched.generate_calls == 2
    assert model_batched.seen_num_return_sequences == [3, 3]
    assert len(res1["p1"]["generations"]) == 3
    assert "gpu_name" in res1["p1"] and "device_sm" in res1["p1"]
    assert res1["p1"]["fits_in_16gb_t4"] is True and res1["p1"]["oom_on_gpu"] is False

    # Resume skips p1 & p2, runs only p3
    res2 = runner.run(items + [{"prompt_id": "p3", "prompt": "Source: G2\nTarget: "}], ckpt)
    assert set(res2.keys()) == {"p1", "p2", "p3"}
    assert model_batched.generate_calls == 3

    # 2. Batched OOM (bs=3) automatically falls back to sequential bs=1 and still finishes cleanly
    model_fallback = _MockModel(oom_above_bs=1)
    res_fb, oom_fb = run_hf_quant_inference(
        items[:1],
        tmp_path / "quant_fb.jsonl",
        cfg,
        model=model_fallback,
        tokenizer=tok,
        vram_probe=lambda: {"peak_vram_allocated_gb": 11.2, "peak_vram_reserved_gb": 12.0},
    )
    assert oom_fb is None
    assert "p1" in res_fb and len(res_fb["p1"]["generations"]) == 3
    assert model_fallback.seen_num_return_sequences == [3, 1, 1, 1]

    # 3. Fatal OOM at bs=1 returns clean oom_report with fits_in_16gb_t4=False without raising
    model_oom = _MockModel(always_oom=True)
    _, oom_gen = run_hf_quant_inference(
        items[:1],
        tmp_path / "quant_int8_oom.jsonl",
        HFQuantConfig(precision="int8", num_repeats=3, batch_size=3),
        model=model_oom,
        tokenizer=tok,
        vram_probe=lambda: {"peak_vram_allocated_gb": 14.5, "peak_vram_reserved_gb": 14.7},
    )
    assert oom_gen is not None
    assert oom_gen["oom_on_gpu"] is True
    assert oom_gen["fits_in_16gb_t4"] is False
    assert oom_gen["stage"] == "generate"

    # 4. Model-load OOM returns clean oom_report (stage="load", fits_in_16gb_t4=False)
    import cellgemma_lusc.inference.hf_quant_runner as hqr

    def _boom_load(*a: Any, **kw: Any):
        raise RuntimeError("CUDA out of memory while loading int8 weights")

    monkeypatch.setattr(hqr, "load_hf_quant_cellgemma", _boom_load)
    _, oom_load = run_hf_quant_inference(
        items[:1],
        tmp_path / "quant_load_oom.jsonl",
        HFQuantConfig(precision="int8", num_repeats=3, batch_size=3),
        vram_probe=lambda: {"peak_vram_allocated_gb": 14.6, "peak_vram_reserved_gb": 14.7},
    )
    assert oom_load is not None and oom_load["stage"] == "load" and oom_load["fits_in_16gb_t4"] is False

    # 5. Non-OOM SM 7.5 Triton/kernel RuntimeError on int8 load captured cleanly as t4_incompatible=True
    def _boom_triton(*a: Any, **kw: Any):
        raise RuntimeError("Triton tl.dot bfloat16 kernel requires CUDA compute capability >= 8.0")

    monkeypatch.setattr(hqr, "load_hf_quant_cellgemma", _boom_triton)
    _, incompat_load = run_hf_quant_inference(
        items[:1],
        tmp_path / "quant_incompat.jsonl",
        HFQuantConfig(precision="int8", num_repeats=3, batch_size=3),
        vram_probe=lambda: {"peak_vram_allocated_gb": 12.2, "peak_vram_reserved_gb": 12.8},
    )
    assert incompat_load is not None
    assert incompat_load["t4_incompatible"] is True
    assert incompat_load["oom_on_gpu"] is False
    assert incompat_load["fits_in_16gb_t4"] is False

    # 6. Preflight 1-step forward catches NaN logits BEFORE generate() is ever called
    class _NaNPreflightModel(_MockModel):
        def forward(self, input_ids: torch.Tensor, **kwargs: Any):
            bs, seq = input_ids.shape
            logits = torch.zeros((bs, seq, 16), dtype=torch.float32)
            logits[0, -1, 0] = float("nan")
            return types.SimpleNamespace(logits=logits)

    nan_model = _NaNPreflightModel()
    _, preflight_fail = run_hf_quant_inference(
        items[:1],
        tmp_path / "quant_nan_preflight.jsonl",
        HFQuantConfig(precision="nf4", num_repeats=3, batch_size=3),
        model=nan_model,
        tokenizer=tok,
    )
    assert preflight_fail is not None
    assert preflight_fail["stage"] == "preflight"
    assert preflight_fail["t4_incompatible"] is True
    assert preflight_fail["fits_in_16gb_t4"] is False
    assert nan_model.generate_calls == 0

    # 7. Non-OOM batched ValueError at num_return_sequences=3 falls back cleanly to sequential bs=1
    class _BatchCacheBugModel(_MockModel):
        def forward(self, input_ids: torch.Tensor, **kwargs: Any):
            return types.SimpleNamespace(logits=torch.zeros((input_ids.shape[0], input_ids.shape[1], 16)))

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            if int(kwargs.get("num_return_sequences", 1)) > 1:
                self.seen_num_return_sequences.append(int(kwargs["num_return_sequences"]))
                raise ValueError("shared_kv_states batch size mismatch for num_return_sequences=3")
            return super().generate(input_ids, **kwargs)

    bug_model = _BatchCacheBugModel()
    res_bug, oom_bug = run_hf_quant_inference(
        items[:1],
        tmp_path / "quant_batch_fb.jsonl",
        HFQuantConfig(precision="nf4", num_repeats=3, batch_size=3),
        model=bug_model,
        tokenizer=tok,
    )
    assert oom_bug is None
    assert "p1" in res_bug and len(res_bug["p1"]["generations"]) == 3
    assert bug_model.seen_num_return_sequences == [3, 1, 1, 1]


def test_hf_quant_cross_prompt_batching_left_pad_strip_oom_halving_and_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Verify left-padded cross-prompt batching, pad-stripped token counts, 4->2->1 OOM halving, and resume."""
    assert resolve_prompt_batch_size(0, hw_info={"cuda_available": True, "total_vram_gb": 22.0, "compute_capability": [8, 9]}) == 4
    assert resolve_prompt_batch_size(0, hw_info={"cuda_available": True, "total_vram_gb": 14.7, "compute_capability": [7, 5]}) == 1
    assert resolve_prompt_batch_size(2, hw_info={"cuda_available": False, "total_vram_gb": 0.0, "compute_capability": None}) == 2

    class _VarLenLeftPadTokenizer:
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 107 if tok == "<turn|>" else -1

        def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, add_special_tokens: bool = False):
            # Variable-length prompt encoding using real left-padding when padding_side == "left"
            assert self.padding_side == "left"
            raw_seqs = [[self.bos_token_id] + [20 + (i % 50) for i in range(len(t.split()))] for t in texts]
            max_l = max(len(s) for s in raw_seqs)
            padded = [[self.pad_token_id] * (max_l - len(s)) + s for s in raw_seqs]
            return {"input_ids": torch.tensor(padded, dtype=torch.long)}

        def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
            vals = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
            return " ".join(f"+G{int(v) % 12}" for v in vals if int(v) not in (0, 1, 107))

    class _VarOutBatchModel(torch.nn.Module):
        def __init__(self, *, oom_above_pbs: int | None = None) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.seen_prompt_batch_sizes: list[int] = []
            self.oom_above_pbs = oom_above_pbs

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            b_size = int(input_ids.shape[0])
            n_ret = int(kwargs.get("num_return_sequences", 1))
            self.seen_prompt_batch_sizes.append(b_size)
            if self.oom_above_pbs is not None and b_size > self.oom_above_pbs:
                raise RuntimeError("CUDA out of memory during batched prefill")
            # Emit distinct lengths per prompt & repeat, padded with <turn|>=107 then <pad>=0
            max_gen = 8
            rows = []
            for p_i in range(b_size):
                for r_j in range(n_ret):
                    true_len = 2 + (p_i % 3) + (r_j % 2)  # 2..5 real tokens
                    tok_base = 30 + p_i * 3 + r_j
                    real_toks = [tok_base + k for k in range(true_len)]
                    tail = [107] + [0] * (max_gen - true_len - 1)
                    rows.append(torch.cat([input_ids[p_i], torch.tensor(real_toks + tail, dtype=torch.long)]))
            return torch.stack(rows, dim=0)

    tok = _VarLenLeftPadTokenizer()
    items = [
        {"prompt_id": f"pr{i}", "item_id": f"item_{i}", "prompt": "Source: " + " ".join(f"G{j}" for j in range(i + 2)) + "\nTarget: "}
        for i in range(6)
    ]
    ckpt = tmp_path / "batched_resume.jsonl"
    # Pre-seed 2 already-completed prompts (simulating Radu's saved T4 rows)
    store_seed = JsonlCheckpointStore(ckpt)
    for pre_i in range(2):
        store_seed.append({"prompt_id": f"pr{pre_i}", "generations": ["+G0", "+G1"], "generated_tokens": [1, 1], "is_truncated": [False, False]})

    # Run remaining 4 prompts with prompt_batch_size=4 that OOMs above 2 -> halves 4 -> 2 and persists at 2!
    model = _VarOutBatchModel(oom_above_pbs=2)
    cfg = HFQuantConfig(precision="nf4", num_repeats=2, batch_size=2, prompt_batch_size=4, max_new_tokens=8192)
    runner = HFQuantCellGemmaRunner(
        cfg,
        model=model,
        tokenizer=tok,
        vram_probe=lambda: {"peak_vram_allocated_gb": 16.5, "peak_vram_reserved_gb": 17.2},
    )
    res = runner.run(items, ckpt)
    logs = capsys.readouterr().out

    assert tok.padding_side == "right"  # original padding_side cleanly restored!
    assert set(res.keys()) == {f"pr{i}" for i in range(6)}
    assert model.seen_prompt_batch_sizes == [4, 2, 2]  # 4 OOMed -> halved to 2 -> persisted for both batches!
    assert "batch=2 (4 seqs)" in logs and "prompts=item_2,item_3" in logs
    # Verify exact pad-stripped token counts (prompt 0 in batch has true_len [2, 3]; prompt 1 has [3, 4])
    assert res["pr2"]["generated_tokens"] == [2, 3]
    assert res["pr3"]["generated_tokens"] == [3, 4]
    assert res["pr2"]["prompt_batch_size_used"] == 2
    # Pre-seeded T4 rows untouched
    assert res["pr0"]["generations"] == ["+G0", "+G1"]


def test_quantization_exact_matched_m_bf16_combinatorial_math():
    """Verify exact C(M_bf16, M_quant) matched-M bf16 reference eliminates M=3 vs M=5 repeat confound."""
    import itertools

    genes = [f"G{i}" for i in range(12)]
    dec = _make_trained_decoder(11)
    ctrl = np.full((3, 12), 1.5, dtype=np.float32)
    true_d = np.array([
        [1.0, 0.8, 0.6, 0.2, 0.0, 0.0, 0.0, 0.0, -0.2, -0.6, -0.8, -1.0],
        [0.9, 0.5, 0.4, 0.1, 0.0, 0.0, 0.0, 0.0, -0.1, -0.4, -0.5, -0.9],
        [-0.8, -0.6, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.6, 0.8],
    ], dtype=np.float32)

    # 5 diverse repeats for bf16 (M=5) vs 3 repeats for nf4 (M=3) -> C(5, 3) = 10 exact subsets
    bf16_gens = {
        "d0": ["+G0 +G1 -G10 -G11", "+G0 +G2 -G9 -G11", "+G1 +G3 -G8 -G10", "+G0 -G11", "+G2 +G3 -G8 -G9"],
        "d1": ["+G0 +G1 -G10 -G11", "+G1 +G2 -G9 -G10", "+G0 +G3 -G8 -G11", "+G1 -G10", "+G0 +G2 -G9 -G11"],
        "d2": ["+G10 +G11 -G0 -G1", "+G9 +G11 -G0 -G2", "+G9 +G10 -G1 -G2", "+G11 -G0", "+G9 +G10 -G0 -G2"],
    }
    nf4_gens = {k: v[:3] for k, v in bf16_gens.items()}

    ds_bf16 = TierEvalDataset(
        tier_name="tier1", item_ids=["d0", "d1", "d2"], genes=genes, ctrl_expr=ctrl, base_expr=ctrl,
        true_deltas=true_d, generations_by_id=bf16_gens, is_truncated_by_id={k: [False] * 5 for k in bf16_gens},
        decoder=dec, prior_mode="mean_global", task_one_hot=task_one_hot("mean_global"), decoder_name="tahoe",
    )
    ds_nf4 = TierEvalDataset(
        tier_name="tier1", item_ids=["d0", "d1", "d2"], genes=genes, ctrl_expr=ctrl, base_expr=ctrl,
        true_deltas=true_d, generations_by_id=nf4_gens, is_truncated_by_id={k: [False] * 3 for k in nf4_gens},
        decoder=dec, prior_mode="mean_global", task_one_hot=task_one_hot("mean_global"), decoder_name="tahoe",
    )

    q_rows = evaluate_quantization_ablation({"bf16": [ds_bf16], "nf4": [ds_nf4]})
    nf4_row = next(r for r in q_rows if r["precision"] == "nf4")
    assert nf4_row["matched_m"] == 3
    assert nf4_row["bf16_full_m"] == 5
    assert nf4_row["bf16_matched_m_n_combos"] == 10  # C(5, 3) = 10

    # Cross-check against evaluate_repeat_m_ablation at M=3 (exact same C(5, 3) combinatorial average!)
    rep_rows = evaluate_repeat_m_ablation([ds_bf16], m_grid=(3, 5))
    m3_ref = next(r for r in rep_rows if r["m_requested"] == 3)["pearson_delta_mean"]
    m5_ref = next(r for r in rep_rows if r["m_requested"] == 5)["pearson_delta_mean"]
    assert len(list(itertools.combinations(range(5), 3))) == 10
    assert nf4_row["bf16_matched_m_pearson"] == pytest.approx(m3_ref, abs=1e-7)
    assert nf4_row["bf16_full_m_pearson"] == pytest.approx(m5_ref, abs=1e-7)
    assert nf4_row["delta_vs_bf16_matched_m"] == pytest.approx(nf4_row["pearson_delta_mean"] - m3_ref, abs=1e-7)
    assert nf4_row["delta_vs_bf16_full_m"] == pytest.approx(nf4_row["pearson_delta_mean"] - m5_ref, abs=1e-7)
    assert nf4_row["delta_pearson_vs_bf16"] == pytest.approx(nf4_row["delta_vs_bf16_matched_m"], abs=1e-9)


def _build_synthetic_tiers(tmp_path: Path):
    genes = [f"G{i}" for i in range(16)]
    rng = np.random.default_rng(7)

    # Tier 1: 15 drugs across all 5 Tahoe plates
    t1_plates = ["plate3", "plate6", "plate9", "plate12", "plate14"] * 3
    t1_ctrl = rng.uniform(0.5, 3.0, size=(15, len(genes))).astype(np.float32)
    t1_pert = np.maximum(0.0, t1_ctrl + rng.normal(0.0, 0.4, size=(15, len(genes)))).astype(np.float32)
    t1_bundle = TahoeSW900SmokeBundle(
        genes=genes,
        drug_names=[f"Drug{i}" for i in range(15)],
        plates=t1_plates,
        smiles=[f"{'C' * (i + 2)}O" for i in range(15)],
        concentrations_um=[5.0] * 15,
        ctrl_expr=t1_ctrl,
        pert_expr=t1_pert,
        effect_l2=np.ones(15, dtype=np.float32),
        n_pert_cells=np.full(15, 300, dtype=np.int64),
        n_ctrl_cells=np.full(15, 800, dtype=np.int64),
        split_half_r=np.linspace(0.65, 0.95, 15).astype(np.float32),
    )

    # Tier 2: 12 unseen primary across all 5 strata + SW 900 + IFNG + bonus (last 3 excluded)
    t2_specs = [
        ("T2_C1", "GSE192870", "core_in_vitro", "NCI-H520", "Palbociclib", "drug", False),
        ("T2_C2", "GSE302469", "core_in_vitro", "NCI-H1703", "Vorinostat", "drug", False),
        ("T2_C3", "GSE354489", "core_in_vitro", "SK-MES-1", "NFE2L2", "gene_knockdown", False),
        ("T2_C4", "GSE237935", "core_in_vitro", "NCI-H520", "GOLIM4", "gene_knockdown", False),
        ("T2_C5", "GSE283955", "core_in_vitro", "NCI-H2170", "CREB3L1", "gene_activation", False),
        ("T2_C6", "GSE180712", "core_in_vitro", "LK-2", "SERPINB5", "gene_activation", False),
        ("T2_C7", "GSE292426", "in_vivo_xenograft", "NCI-H1703", "Sapanisertib", "drug", False),
        ("T2_C8", "GSE292426", "in_vivo_xenograft", "NCI-H2170", "Sapanisertib", "drug", False),
        ("T2_C9", "GSE247512", "core_in_vitro", "Calu-1", "Trametinib", "drug", False),
        ("T2_C10", "GSE352065", "calu1_2026_extension", "Calu-1", "RMC-6291", "drug", False),
        ("T2_C11", "GSE162676", "audit_arm_cross_line_prmt1i", "EBC-1", "GSK3368712", "drug", False),
        ("T2_C12", "GSE162676", "audit_arm_cross_line_prmt1i", "LK-2", "GSK3368712", "drug", False),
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

    # Tier 3: 4 GSE176021 + 4 GSE207422 + 4 GSE243013_vs_GSE154826 + 1 ref-only bulk
    base_c = normalize_cellgemma_log1p(np.linspace(1.0, 16.0, len(genes), dtype=np.float32))
    g17_recs = [
        Tier3ContrastRecord(f"G17_P{i}_t_nk", "GSE176021", f"MD0{i}", "t_nk", "normal_lung_to_tumor_pd1", "Nivolumab", "MPR" if i < 2 else "Non-MPR", "10x", 40, 40, 2, 2, True, False)
        for i in range(4)
    ]
    g17_ctrl = np.tile(base_c, (4, 1))
    g17_obs = rng.normal(0.0, 0.5, size=(4, len(genes))).astype(np.float32)
    g17_bundle = Tier3CohortBundle("GSE176021", genes, g17_ctrl, g17_ctrl + g17_obs, g17_obs, g17_recs)

    g20_recs = [
        Tier3ContrastRecord(f"G20_P03_{comp}", "GSE207422", "P03", comp, "unpaired_pre_vs_post_chemo_io", "Toripalimab+Carboplatin+Gemcitabine", "MPR", "BD_Rhapsody", 40, 40, 2, 2, False, True)
        for comp in ("whole_tme", "t_nk", "b_plasma", "myeloid")
    ] + [
        Tier3ContrastRecord("G20_REF_bulk", "GSE207422", "P07", "bulk_lusc", "pre_tx_bulk_reference", "anti_pd1_chemo", "NMPR", "bulk", 1, 0, 1, 0, False, False)
    ]
    g20_ctrl = np.tile(base_c, (len(g20_recs), 1))
    g20_obs = rng.normal(0.0, 0.4, size=(len(g20_recs), len(genes))).astype(np.float32)
    g20_bundle = Tier3CohortBundle("GSE207422", genes, g20_ctrl, g20_ctrl + g20_obs, g20_obs, g20_recs)

    g24_recs = [
        Tier3ContrastRecord(f"G24_P{i}_{comp}", "GSE243013_vs_GSE154826", f"P{i}", comp, "cross_cohort_unpaired_untreated_vs_post_tx", "anti_pd1_chemo", "pCR", "10x", 40, 40, 2, 2, False, True)
        for i, comp in enumerate(("t_nk", "b_plasma", "myeloid", "t_nk"))
    ]
    g24_ctrl = np.tile(base_c, (len(g24_recs), 1))
    g24_obs = rng.normal(0.0, 0.4, size=(len(g24_recs), len(genes))).astype(np.float32)
    g24_bundle = Tier3CohortBundle("GSE243013_vs_GSE154826", genes, g24_ctrl, g24_ctrl + g24_obs, g24_obs, g24_recs)

    return genes, t1_bundle, t2_bundle, [g17_bundle, g20_bundle, g24_bundle]


def test_build_tier4_probe_manifest_30_prompt_quant_subset_and_exclusions(tmp_path: Path):
    _, t1_b, t2_b, t3_bs = _build_synthetic_tiers(tmp_path)
    m1 = build_tier4_probe_manifest(
        tier1_bundle=t1_b, tier2_bundle=t2_b, tier3_bundles=t3_bs,
        n_tier1=15, n_tier2=31, n_tier3_unseen=8, quant_probe_per_tier=10, seed=42,
    )
    m2 = build_tier4_probe_manifest(
        tier1_bundle=t1_b, tier2_bundle=t2_b, tier3_bundles=t3_bs,
        n_tier1=15, n_tier2=31, n_tier3_unseen=8, quant_probe_per_tier=10, seed=42,
    )
    assert m1 == m2
    assert not {"T2_SW900", "T2_IFNG", "T2_BONUS"} & {x["item_id"] for x in m1["tier2"]}
    assert "G20_REF_bulk" not in {x["item_id"] for x in m1["tier3"]}

    qs = m1["quant_subset"]
    assert qs["counts"] == {"tier1": 10, "tier2": 10, "tier3": 10, "tier3_leakage": 4, "tier3_unseen": 6, "total": 30}
    assert len({x["plate"] for x in qs["tier1"]}) == 5  # all 5 Tahoe plates covered (2 each)
    assert len({x["stratum"] for x in qs["tier2"]}) >= 5  # all Tier 2 strata covered
    assert sum(1 for x in qs["tier3"] if x["cohort_id"] == "GSE176021") == 4
    assert sum(1 for x in qs["tier3"] if x["cohort_id"] == "GSE207422") == 3
    assert sum(1 for x in qs["tier3"] if x["cohort_id"] == "GSE243013_vs_GSE154826") == 3


def test_posthoc_repeat_m_and_truncation_exact_8192_non_clipping():
    genes = [f"G{i}" for i in range(16)]
    dec = _make_trained_decoder(3)
    ctrl = np.full((4, 16), 1.5, dtype=np.float32)
    true_d = np.tile(np.linspace(1.0, -1.0, 16, dtype=np.float32), (4, 1))
    long_up = " ".join(f"+G{i}" for i in range(8))
    long_dn = " ".join(f"-G{i}" for i in range(8, 16))
    # Very long non-truncated generation (> 3,500 words -> approx > 8192) must NOT be clipped at 8192 when orig_t=False
    full_gen = f"{long_up} {long_dn} " + " ".join(f"+X{i}" for i in range(3600))

    gens_by_id = {f"id{i}": [full_gen] * 5 for i in range(4)}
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
    r_m5 = next(r for r in rep_rows if r["m_requested"] == 5)["pearson_delta_mean"]

    trunc_rows = evaluate_truncation_ablation([ds], budgets=(550, 1024, 8192), clamp_modes=(False, True))
    r_8192 = next(r for r in trunc_rows if r["budget_tokens"] == 8192 and not r["apply_truncation_clamp"])
    assert r_8192["truncation_rate"] == pytest.approx(0.0)
    assert r_8192["pearson_delta_mean"] == pytest.approx(r_m5, abs=1e-7)
    assert r_8192["delta_pearson_vs_8192"] == pytest.approx(0.0)

    # Mock HF tokenizer mode
    class _SimpleTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text.split())))

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"+G{i % 16}" for i in ids)

    _, was_t2, _, kept_n2, mode2 = truncate_generation_to_token_budget(full_gen, 10, tokenizer=_SimpleTok())
    assert was_t2 is True and kept_n2 == 10 and mode2 == "hf_tokenizer"


def test_quant_t4_oom_propagation_topk_prior_mode_dead_slot_guard_and_gate6(tmp_path: Path):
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

    # Even when int8 accuracy ran on L4 (13.2 GB VRAM), a T4 OOM report MUST force fits_in_16gb_t4=False
    q_rows = evaluate_quantization_ablation(
        {"bf16": [_mk_ds("+G0 +G1 -G10 -G11", 15.8)], "int8": [_mk_ds("+G0 +G1 -G10 -G11", 13.2)], "nf4": [_mk_ds("+G0 -G11", 10.8)]},
        oom_reports={"int8": {"oom_on_gpu": True, "fits_in_16gb_t4": False, "peak_vram_allocated_gb": 14.6}},
    )
    by_p = {r["precision"]: r for r in q_rows}
    assert by_p["nf4"]["fits_in_16gb_t4"] is True and by_p["nf4"]["t4_oom"] is False
    assert by_p["int8"]["fits_in_16gb_t4"] is False and by_p["int8"]["t4_oom"] is True

    k_rows = evaluate_topk_ablation({250: [_mk_ds("+G0 -G11")], 500: [_mk_ds("+G0 +G1 -G11")], 1000: [_mk_ds("+G0 +G1 -G10 -G11")]})
    with pytest.raises(ValueError, match="untrained/dead BatchNorm1d"):
        evaluate_prior_mode_ablation({"unconditioned": [_mk_ds("+G0 -G11", oh=(0, 0, 0, 0, 0, 0, 1, 0), pm="unconditioned")]})
    pm_rows = evaluate_prior_mode_ablation({
        "unconditioned": [_mk_ds("+G0 -G11", pm="unconditioned")],
        "mean_global": [_mk_ds("+G0 +G1 -G10 -G11", pm="mean_global")],
    })

    rep_rows = evaluate_repeat_m_ablation([_mk_ds("+G0 +G1 -G10 -G11")], m_grid=(1, 3, 5))
    tr_rows = evaluate_truncation_ablation([_mk_ds("+G0 +G1 -G10 -G11")], budgets=(550, 8192))
    tr_with_live = tr_rows + evaluate_live_truncation_verification([_mk_ds("+G0 -G11")], tr_rows)
    g6 = evaluate_gate6_summary(
        repeat_m_rows=rep_rows,
        truncation_rows=tr_with_live,
        quantization_rows=q_rows,
        topk_rows=k_rows,
        prior_mode_rows=pm_rows,
        required_quant_precisions=("nf4", "int8"),
    )
    assert g6["passed"] is True and g6["quantization_vram_summary"]["int8"]["fits_in_16gb_t4"] is False
    save_tier4_ablation_outputs(tmp_path / "out", repeat_m_rows=rep_rows, truncation_rows=tr_with_live, quantization_rows=q_rows, topk_rows=k_rows, prior_mode_rows=pm_rows, gate6_summary=g6)


def test_run_tier4_ablations_cli_zero_leakage_tier2_t4_oom_and_l4_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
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

    (drive / "data" / "processed").mkdir(parents=True)
    (drive / "results" / "predictions").mkdir(parents=True)
    (drive / "results" / "tier3_clinical").mkdir(parents=True)
    save_smoke_bundle(t1_b, drive / "data" / "processed" / "week1_sw900_active_top20_v2.npz")
    save_tier2_bundle(t2_b, drive / "tier2")
    for b in t3_bs:
        save_tier3_bundle(b, drive / "tier3" / "processed")
    # Even when lusc_bulk exists on Drive, Tier 4 MUST use strictly zero-leakage pretrained `tahoe` for Tier 2!
    save_decoder(_make_trained_decoder(1), drive / "results" / "decoders" / "lusc_bulk", mean_delta_global={g: 0.99 for g in genes})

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

    monkeypatch.setattr(mod, "load_pretrained_decoder", lambda name, **kw: (_make_trained_decoder(2), {g: 0.01 for g in genes}))
    monkeypatch.setattr(mod, "load_kg_sentences", lambda **kw: {g: f"{g} KG sentence" for g in genes + ["NFE2L2", "GOLIM4", "CREB3L1", "SERPINB5", "IFNG", "BIRC6"]})

    # Simulate NF4 succeeding on T4, int8 OOMing on T4, then int8 succeeding on L4 fallback!
    quant_calls: list[tuple[str, bool]] = []

    def _fake_quant_infer(u_items, u_path, cfg, **kw):
        t4_oom_file = Path(u_path).parent / "quant_int8_t4_oom.json"
        if cfg.precision == "int8" and not t4_oom_file.is_file():
            quant_calls.append(("int8", True))
            return {}, {"precision": "int8", "stage": "load", "oom_on_gpu": True, "fits_in_16gb_t4": False, "peak_vram_allocated_gb": 14.6, "peak_vram_reserved_gb": 14.7}
        quant_calls.append((cfg.precision, False))
        st = JsonlCheckpointStore(u_path)
        for it in u_items:
            st.append({
                "prompt_id": it["prompt_id"],
                "prompt_sha256": it["prompt_sha256"],
                "precision": cfg.precision,
                "generations": ["+G0 -G15"] * cfg.num_repeats,
                "generated_tokens": [6] * cfg.num_repeats,
                "is_truncated": [False] * cfg.num_repeats,
                "wall_time_s": 1.2,
                "tokens_per_second": 30.0,
                "peak_vram_allocated_gb": 10.6 if cfg.precision == "nf4" else 13.1,
                "peak_vram_reserved_gb": 11.4 if cfg.precision == "nf4" else 13.9,
                "metadata": {k: v for k, v in it.items() if k not in ("prompt_id", "prompt")},
            })
        return st.load_by_prompt_id(), None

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

    monkeypatch.setattr(mod, "run_hf_quant_inference", _fake_quant_infer)
    monkeypatch.setattr(mod, "VLLMCellGemmaRunner", _FakeVLLMRunner)
    monkeypatch.setattr(mod, "build_vllm_sampling_params", lambda tok, cfg: {"max_tokens": cfg.max_new_tokens})
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(tmp_path / "fake_hf"))

    base_cli = [
        "--drive-root", str(drive),
        "--hf-cache-dir", str(tmp_path / "hf_cache"),
        "--quant-probe-per-tier", "4",
        "--quant-num-repeats", "2",
        "--num-repeats", "2",
        "--no-use-hf-tokenizer",
        "--skip-gpu-check",
    ]
    mod.run_phase_posthoc_cpu(mod.build_arg_parser().parse_args(["--phase", "posthoc_cpu", *base_cli]))

    # Fast 2-minute T4 hardware probe: nf4 fits T4, int8 OOMs cleanly -> tier4_t4_hardware_probe.json
    probe_res = mod.run_phase_t4_probe(mod.build_arg_parser().parse_args(["--phase", "t4_probe", *base_cli]))
    assert probe_res["precisions"]["nf4"]["fits_in_16gb_t4"] is True
    assert probe_res["precisions"]["nf4"]["t4_tokens_per_sec"] == pytest.approx(30.0)
    assert probe_res["precisions"]["int8"]["fits_in_16gb_t4"] is False
    assert probe_res["precisions"]["int8"]["oom_on_gpu"] is True
    assert (drive / "results" / "tier4_ablations" / "tier4_t4_hardware_probe.json").is_file()

    # L4 combined phase (l4_all) MUST run sensitivity_l4 BEFORE quant_l4 while preserving T4 probe stats
    call_order: list[str] = []
    orig_sens = mod.run_phase_sensitivity_l4
    orig_quant = mod.run_phase_quant_l4

    def _track_sens(a):
        call_order.append("sensitivity_l4")
        return orig_sens(a)

    def _track_quant(a):
        call_order.append("quant_l4")
        return orig_quant(a)

    monkeypatch.setattr(mod, "run_phase_sensitivity_l4", _track_sens)
    monkeypatch.setattr(mod, "run_phase_quant_l4", _track_quant)
    mod.main(["--phase", "l4_all", *base_cli])
    assert call_order == ["sensitivity_l4", "quant_l4"]
    final_sum = mod.run_phase_eval_cpu(mod.build_arg_parser().parse_args(["--phase", "eval_cpu", *base_cli]))

    assert final_sum["gate6_summary"]["passed"] is True
    assert final_sum["gate6_summary"]["quantization_vram_summary"]["nf4"]["fits_in_16gb_t4"] is True
    assert final_sum["gate6_summary"]["quantization_vram_summary"]["nf4"]["t4_tokens_per_sec"] == pytest.approx(30.0)
    assert final_sum["gate6_summary"]["quantization_vram_summary"]["int8"]["fits_in_16gb_t4"] is False
    assert final_sum["gate6_summary"]["quantization_vram_summary"]["int8"]["t4_oom"] is True

    out_dir = drive / "results" / "tier4_ablations"
    # Verify strictly zero-leakage `tahoe` decoder on Tier 2 across repeat_m, truncation, and BOTH prior_mode arms!
    rep_df = pd.read_csv(out_dir / "tier4_repeat_m_ablation.csv")
    assert set(rep_df.loc[rep_df["tier"] == "tier2", "decoder_name"]) == {"tahoe"}
    pm_df = pd.read_csv(out_dir / "tier4_prior_mode_ablation.csv")
    t2_pm = pm_df[pm_df["tier"] == "tier2"]
    assert set(t2_pm["prior_mode"]) == {"unconditioned", "mean_global"}
    assert set(t2_pm["decoder_name"]) == {"tahoe"}  # apples-to-apples zero-leakage decoder!

    # Verify manifest recorded RDKit canonicalization metadata and live_550 has matched-subset bf16 columns
    man_saved = pd.read_json(out_dir / "tier4_probe_manifest.json", typ="series")
    assert man_saved["smiles_canonicalized"] is True and bool(man_saved["rdkit_version"])
    tr_df = pd.read_csv(out_dir / "tier4_truncation_ablation.csv")
    live_rows = tr_df[tr_df["source"] == "live_550"]
    assert len(live_rows) == 6
    assert live_rows["bf16_matched_subset_8192_pearson"].notna().all()
    assert live_rows["delta_vs_matched_subset_8192"].notna().all()


def test_sha256_content_addressed_resume_invalidates_stale_and_reuses_exact_hits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Verify prompt_sha256 resume reuses unchanged prompts (0s GPU) and regenerates stale prompts cleanly."""
    mod = _load_script("run_tier4_ablations.py")
    tok = _MockTokenizer()

    # 1. Direct HFQuantCellGemmaRunner content-hash check (same prompt_id, changed prompt_sha256 -> regenerate!)
    ckpt_direct = tmp_path / "direct_hf.jsonl"
    st_d = JsonlCheckpointStore(ckpt_direct)
    st_d.append({
        "prompt_id": "p_chem",
        "prompt_sha256": "old_kekulized_hash",
        "generations": ["+G0"],
        "generated_tokens": [1],
        "is_truncated": [False],
    })
    st_d.append({
        "prompt_id": "p_t3",
        "prompt_sha256": "exact_t3_hash",
        "generations": ["+G1 -G2"],
        "generated_tokens": [2],
        "is_truncated": [False],
    })
    model_d = _MockModel()
    runner = HFQuantCellGemmaRunner(
        HFQuantConfig(precision="nf4", num_repeats=2, batch_size=2, prompt_batch_size=1),
        model=model_d,
        tokenizer=tok,
    )
    out_d = runner.run(
        [
            {"prompt_id": "p_chem", "prompt_sha256": "new_canonical_hash", "prompt": "Source: G0\nTarget: "},
            {"prompt_id": "p_t3", "prompt_sha256": "exact_t3_hash", "prompt": "Source: G1\nTarget: "},
        ],
        ckpt_direct,
    )
    assert model_d.generate_calls == 1  # ONLY p_chem ran; p_t3 was an exact sha256 cache hit!
    assert out_d["p_chem"]["prompt_sha256"] == "new_canonical_hash"
    assert out_d["p_t3"]["generations"] == ["+G1 -G2"]

    # 2. _dedup_and_fanout_run strictly excludes stale Kekulized hashes from fanned-out JSONL
    uniq_p = tmp_path / "quant_nf4_unique_generations.jsonl"
    out_p = tmp_path / "quant_nf4_generations.jsonl"
    p_unchanged = "Tier 3 clinical prompt (unchanged)"
    h_unchanged = mod._sha256_text(p_unchanged)
    p_old = "Drug SMILES: C1=CC=CC=C1"
    h_old = mod._sha256_text(p_old)
    p_new = "Drug SMILES: c1ccccc1"
    h_new = mod._sha256_text(p_new)

    st_u = JsonlCheckpointStore(uniq_p)
    st_u.append({"prompt_id": f"dedup_{h_unchanged[:16]}", "generations": ["+G1 -G2"], "is_truncated": [False], "metadata": {"prompt_sha256": h_unchanged, "item_id": "t3_item"}})
    st_u.append({"prompt_id": f"dedup_{h_old[:16]}", "generations": ["+STALE"], "is_truncated": [False], "metadata": {"prompt_sha256": h_old, "item_id": "t1_item"}})

    ran_hashes: list[str] = []

    def _fake_run(pending_items, u_path):
        st = JsonlCheckpointStore(u_path)
        for it in pending_items:
            ran_hashes.append(it["prompt_sha256"])
            st.append({"prompt_id": it["prompt_id"], "prompt_sha256": it["prompt_sha256"], "generations": ["+CANON"], "is_truncated": [False], "metadata": {"prompt_sha256": it["prompt_sha256"]}})
        return st.load_by_prompt_id(), None

    fanned, _ = mod._dedup_and_fanout_run(
        [
            {"prompt_id": "t3_item", "item_id": "t3_item", "prompt": p_unchanged, "prompt_sha256": h_unchanged},
            {"prompt_id": "t1_item", "item_id": "t1_item", "prompt": p_new, "prompt_sha256": h_new},
        ],
        run_unique_fn=_fake_run,
        out_jsonl=out_p,
        unique_jsonl=uniq_p,
        resume=True,
    )
    logs = capsys.readouterr().out
    assert "cache_hits=1 (sha256 match) | stale_invalidated=1 | to_run=1" in logs
    assert ran_hashes == [h_new]
    assert len(fanned) == 2
    by_pid = {r["prompt_id"]: r for r in fanned}
    assert by_pid["t3_item"]["generations"] == ["+G1 -G2"]
    assert by_pid["t1_item"]["generations"] == ["+CANON"]
    assert all(r["generations"] != ["+STALE"] for r in JsonlCheckpointStore(out_p).iter_records())


def test_strict_gate6_quantization_coverage_and_live550_matched_subset_math():
    """Verify Gate 6 fails on partial (<10/10/10) coverage, passes at 9/9 x 10, and live_550 matches n=10 bf16."""
    manifest = {
        "counts": {"tier1": 25, "tier2": 31, "tier3": 28, "quant_total": 30},
        "quant_subset": {"counts": {"tier1": 10, "tier2": 10, "tier3": 10, "total": 30}},
    }
    rep = [{"tier": "tier1", "m_requested": 1}]
    tr = [{"tier": "tier1", "budget_tokens": 550, "source": "live_550"}, {"tier": "tier1", "budget_tokens": 8192, "source": "posthoc_prefix"}]
    tk = [{"tier": "tier1", "top_k": 250}, {"tier": "tier1", "top_k": 1000}]
    pm = [{"tier": "tier2", "prior_mode": "unconditioned"}, {"tier": "tier2", "prior_mode": "mean_global"}]

    # Partial coverage (tier2 nf4 has n_items=3 < 10) MUST fail Gate 6 even when all 3 precisions exist!
    q_partial = [
        {"tier": t, "precision": p, "n_items": 3 if (p == "nf4" and t == "tier2") else 10}
        for p in ("bf16", "int8", "nf4")
        for t in ("tier1", "tier2", "tier3")
    ]
    g6_fail = evaluate_gate6_summary(
        repeat_m_rows=rep, truncation_rows=tr, quantization_rows=q_partial,
        topk_rows=tk, prior_mode_rows=pm, probe_manifest=manifest, required_quant_precisions=("nf4", "int8"),
    )
    assert g6_fail["checks"]["quantization_complete"] is False
    assert g6_fail["passed"] is False

    # Full 9/9 x 10/10/10 coverage passes cleanly
    q_full = [
        {"tier": t, "precision": p, "n_items": 10}
        for p in ("bf16", "int8", "nf4")
        for t in ("tier1", "tier2", "tier3")
    ]
    g6_pass = evaluate_gate6_summary(
        repeat_m_rows=rep, truncation_rows=tr, quantization_rows=q_full,
        topk_rows=tk, prior_mode_rows=pm, probe_manifest=manifest, required_quant_precisions=("nf4", "int8"),
    )
    assert g6_pass["checks"]["quantization_complete"] is True
    assert g6_pass["passed"] is True
    assert g6_pass["coverage"]["quantization_row_coverage"]["int8"] == {"tier1": 10, "tier2": 10, "tier3": 10}

    # Matched-subset live_550 comparison math: compare n=2 live_550 against n=2 bf16 (NOT full n=4 posthoc!)
    genes = [f"G{i}" for i in range(12)]
    dec = _make_trained_decoder(9)
    ctrl = np.full((2, 12), 1.0, dtype=np.float32)
    true_d = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0, -1, -1, -1], [0.8, 0.7, 0.5, 0, 0, 0, 0, 0, 0, -0.5, -0.7, -0.8]], dtype=np.float32)
    ds_bf16 = TierEvalDataset(
        tier_name="tier1", item_ids=["d0", "d1"], genes=genes, ctrl_expr=ctrl, base_expr=ctrl, true_deltas=true_d,
        generations_by_id={"d0": ["+G0 +G1 +G2 -G9 -G10 -G11"], "d1": ["+G0 +G1 -G10 -G11"]},
        is_truncated_by_id={"d0": [False], "d1": [False]},
        decoder=dec, prior_mode="mean_global", task_one_hot=task_one_hot("mean_global"), decoder_name="tahoe",
    )
    ds_live = TierEvalDataset(
        tier_name="tier1", item_ids=["d0", "d1"], genes=genes, ctrl_expr=ctrl, base_expr=ctrl, true_deltas=true_d,
        generations_by_id={"d0": ["+G0 -G11"], "d1": ["+G0 -G11"]},
        is_truncated_by_id={"d0": [True], "d1": [True]},
        decoder=dec, prior_mode="mean_global", task_one_hot=task_one_hot("mean_global"), decoder_name="tahoe",
    )
    posthoc_full = [{"tier": "tier1", "budget_tokens": 8192, "apply_truncation_clamp": False, "mean_parsed_genes": 500.0, "pearson_delta_mean": 0.25, "top50_dir_match_mean": 0.8, "mse_delta_mean": 0.01}]
    live_rows = evaluate_live_truncation_verification([ds_live], posthoc_full, matched_subset_bf16_datasets=[ds_bf16])
    r0 = live_rows[0]
    expected_bf16_sub = evaluate_quantization_ablation({"bf16": [ds_bf16]})[0]["pearson_delta_mean"]
    assert r0["bf16_matched_subset_8192_pearson"] == pytest.approx(expected_bf16_sub, abs=1e-7)
    assert r0["delta_vs_matched_subset_8192"] == pytest.approx(r0["pearson_delta_mean"] - expected_bf16_sub, abs=1e-7)
    assert r0["delta_pearson_vs_8192"] == pytest.approx(r0["pearson_delta_mean"] - 0.25, abs=1e-7)

