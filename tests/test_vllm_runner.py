"""Unit tests for L4-safe vLLM runner configuration, KernelConfig guard, and teardown."""

import os
import sys
import types

import pytest

from cellgemma_lusc.inference.vllm_runner import (
    VLLMCellGemmaRunner,
    VLLMGenerationConfig,
    build_vllm_llm_kwargs,
)


def _install_fake_vllm(
    monkeypatch,
    with_kernel_config: bool = True,
    cutedsl_kwarg: bool = True,
    fail_init: bool = False,
):
    captured: dict = {"llm_kwargs": None, "destroyed_mp": False, "destroyed_dist": False}

    fake_vllm = types.ModuleType("vllm")
    fake_vllm_config = types.ModuleType("vllm.config")
    fake_vllm_dist = types.ModuleType("vllm.distributed")
    fake_vllm_ps = types.ModuleType("vllm.distributed.parallel_state")

    if with_kernel_config:
        if cutedsl_kwarg:
            class _KernelConfig:
                def __init__(self, enable_cutedsl_warmup: bool = True):
                    self.enable_cutedsl_warmup = enable_cutedsl_warmup
        else:
            class _KernelConfig:  # type: ignore[no-redef]
                def __init__(self):
                    pass

        fake_vllm_config.KernelConfig = _KernelConfig  # type: ignore[attr-defined]

    class _FakeTokenizer:
        bos_token_id = 2
        eos_token_id = 1

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 107 if tok == "<turn|>" else -1

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [2, 10, 20]

    class _FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeLLM:
        def __init__(self, **kwargs):
            captured["llm_kwargs"] = kwargs
            captured["v1_mp_env"] = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")
            if fail_init:
                raise RuntimeError("Simulated OOM during LLM init")

        def get_tokenizer(self):
            return _FakeTokenizer()

    def _destroy_mp():
        captured["destroyed_mp"] = True

    def _destroy_dist():
        captured["destroyed_dist"] = True

    fake_vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    fake_vllm_ps.destroy_model_parallel = _destroy_mp  # type: ignore[attr-defined]
    fake_vllm_ps.destroy_distributed_environment = _destroy_dist  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", fake_vllm_config)
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_vllm_dist)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", fake_vllm_ps)
    return captured


def test_vllm_runner_l4_safe_kwargs_kernel_config_and_close(monkeypatch):
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    captured = _install_fake_vllm(monkeypatch, with_kernel_config=True, cutedsl_kwarg=True)

    cfg = VLLMGenerationConfig(model_path="/content/hf_cache/models--google--cellgemma-e4b")
    assert cfg.max_model_len == 14336
    assert cfg.max_num_batched_tokens == 4096
    assert cfg.max_num_seqs == 16
    assert cfg.enforce_eager is True
    assert cfg.disable_cutedsl_warmup is True
    assert cfg.disable_v1_multiprocessing is True

    runner = VLLMCellGemmaRunner(cfg)
    assert captured["v1_mp_env"] == "0"
    llm_kwargs = captured["llm_kwargs"]
    assert llm_kwargs["model"] == "/content/hf_cache/models--google--cellgemma-e4b"
    assert llm_kwargs["max_model_len"] == 14336
    assert llm_kwargs["max_num_batched_tokens"] == 4096
    assert llm_kwargs["max_num_seqs"] == 16
    assert llm_kwargs["enforce_eager"] is True
    assert llm_kwargs["kernel_config"].enable_cutedsl_warmup is False

    runner.close()
    assert not hasattr(runner, "llm")
    assert captured["destroyed_mp"] is True
    assert captured["destroyed_dist"] is True


def test_vllm_kwargs_degrade_gracefully_without_kernel_config(monkeypatch):
    _install_fake_vllm(monkeypatch, with_kernel_config=False)
    kwargs = build_vllm_llm_kwargs(VLLMGenerationConfig())
    assert "kernel_config" not in kwargs
    assert kwargs["model"] == "google/cellgemma-e4b"

    _install_fake_vllm(monkeypatch, with_kernel_config=True, cutedsl_kwarg=False)
    kwargs2 = build_vllm_llm_kwargs(VLLMGenerationConfig())
    assert "kernel_config" not in kwargs2


def test_vllm_runner_respects_existing_v1_mp_env(monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    captured = _install_fake_vllm(monkeypatch, with_kernel_config=True, cutedsl_kwarg=True)
    runner = VLLMCellGemmaRunner(VLLMGenerationConfig(disable_cutedsl_warmup=False))
    # setdefault must preserve caller's explicit env override
    assert captured["v1_mp_env"] == "1"
    assert "kernel_config" not in captured["llm_kwargs"]
    runner.close()


def test_vllm_runner_cleans_up_on_init_failure(monkeypatch):
    captured = _install_fake_vllm(monkeypatch, fail_init=True)
    with pytest.raises(RuntimeError, match="Simulated OOM"):
        VLLMCellGemmaRunner(VLLMGenerationConfig())
    assert captured["destroyed_mp"] is True
    assert captured["destroyed_dist"] is True
