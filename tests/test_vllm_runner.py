"""Unit tests for L4-safe vLLM runner configuration, KernelConfig guard, and teardown."""

import os
import sys
import types

import pytest

from cellgemma_lusc.inference.vllm_runner import (
    MINIMAX_MSA_WARMUP_MODULE,
    VLLMCellGemmaRunner,
    VLLMGenerationConfig,
    _install_missing_cutlass_warmup_guard,
    build_vllm_llm_kwargs,
    build_vllm_sampling_params,
    resolve_vllm_cudagraph_only,
)


def _install_fake_vllm(
    monkeypatch,
    with_kernel_config: bool = True,
    cutedsl_kwarg: bool = True,
    with_compilation_config: bool = False,
    compilation_kwarg_error: bool = False,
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

    if with_compilation_config:
        class _CompilationMode:
            NONE = "NONE"

        class _CUDAGraphMode:
            FULL = "FULL"

        if compilation_kwarg_error:
            class _CompilationConfig:
                def __init__(self):
                    pass
        else:
            class _CompilationConfig:  # type: ignore[no-redef]
                def __init__(self, mode=None, cudagraph_mode=None):
                    self.mode = mode
                    self.cudagraph_mode = cudagraph_mode

        fake_vllm_config.CompilationMode = _CompilationMode  # type: ignore[attr-defined]
        fake_vllm_config.CUDAGraphMode = _CUDAGraphMode  # type: ignore[attr-defined]
        fake_vllm_config.CompilationConfig = _CompilationConfig  # type: ignore[attr-defined]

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


def test_vllm_cudagraph_only_wires_compilation_config_and_disables_eager(monkeypatch):
    _install_fake_vllm(monkeypatch, with_kernel_config=True, with_compilation_config=True)

    # Default keeps enforce_eager=True and does not set compilation_config
    default_kwargs = build_vllm_llm_kwargs(VLLMGenerationConfig())
    assert default_kwargs["enforce_eager"] is True
    assert "compilation_config" not in default_kwargs

    # Opt-in cudagraph_only=True switches enforce_eager=False with NONE + FULL CUDA graphs
    cg_kwargs = build_vllm_llm_kwargs(VLLMGenerationConfig(cudagraph_only=True))
    assert cg_kwargs["enforce_eager"] is False
    assert "compilation_config" in cg_kwargs
    assert cg_kwargs["compilation_config"].mode == "NONE"
    assert cg_kwargs["compilation_config"].cudagraph_mode == "FULL"


def test_vllm_cudagraph_only_falls_back_safely_to_eager_when_unsupported(monkeypatch):
    _install_fake_vllm(monkeypatch, with_compilation_config=False)
    with pytest.warns(RuntimeWarning, match="falling back safely to enforce_eager=True"):
        kwargs = build_vllm_llm_kwargs(
            VLLMGenerationConfig(enforce_eager=False, cudagraph_only=True)
        )
    assert kwargs["enforce_eager"] is True
    assert "compilation_config" not in kwargs

    _install_fake_vllm(
        monkeypatch, with_compilation_config=True, compilation_kwarg_error=True
    )
    with pytest.warns(RuntimeWarning, match="falling back safely to enforce_eager=True"):
        kwargs2 = build_vllm_llm_kwargs(VLLMGenerationConfig(cudagraph_only=True))
    assert kwargs2["enforce_eager"] is True
    assert "compilation_config" not in kwargs2


def test_resolve_vllm_cudagraph_only_env_and_sampling_params_unchanged(monkeypatch):
    monkeypatch.delenv("VLLM_CUDAGRAPH_ONLY", raising=False)
    assert resolve_vllm_cudagraph_only(default=False) is False
    monkeypatch.setenv("VLLM_CUDAGRAPH_ONLY", "1")
    assert resolve_vllm_cudagraph_only(default=False) is True
    monkeypatch.setenv("VLLM_CUDAGRAPH_ONLY", "false")
    assert resolve_vllm_cudagraph_only(default=True) is False

    _install_fake_vllm(monkeypatch)
    fake_tok = types.SimpleNamespace(
        eos_token_id=1, convert_tokens_to_ids=lambda tok: 107 if tok == "<turn|>" else -1
    )
    sp = build_vllm_sampling_params(fake_tok, VLLMGenerationConfig())
    assert sp.kwargs["temperature"] == 0.7
    assert sp.kwargs["top_p"] == 1.0
    assert sp.kwargs["top_k"] == -1
    assert sp.kwargs["max_tokens"] == 8192
    assert sp.kwargs["stop_token_ids"] == [1, 107]


def test_vllm_kernel_config_found_in_submodule_and_disables_jit_warmup(monkeypatch):
    """Verify KernelConfig in vllm.config.kernel sets both enable_cutedsl_warmup & enable_jit_warmup=False."""
    fake_vllm = types.ModuleType("vllm")
    fake_vllm_config = types.ModuleType("vllm.config")  # intentionally lacks KernelConfig
    fake_vllm_config_kernel = types.ModuleType("vllm.config.kernel")

    class _KernelConfigV034:
        def __init__(self, enable_cutedsl_warmup: bool = True, enable_jit_warmup: bool = True):
            self.enable_cutedsl_warmup = enable_cutedsl_warmup
            self.enable_jit_warmup = enable_jit_warmup

    fake_vllm_config_kernel.KernelConfig = _KernelConfigV034  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", fake_vllm_config)
    monkeypatch.setitem(sys.modules, "vllm.config.kernel", fake_vllm_config_kernel)

    kwargs = build_vllm_llm_kwargs(VLLMGenerationConfig(disable_cutedsl_warmup=True))
    assert "kernel_config" in kwargs
    assert kwargs["kernel_config"].enable_cutedsl_warmup is False
    assert kwargs["kernel_config"].enable_jit_warmup is False


def test_missing_cutlass_warmup_guard_blocks_vllm034_minimax_m3_import_crash(monkeypatch):
    """Verify VLLMCellGemmaRunner installs the no-op minimax_m3_msa_warmup shim when cutlass is absent."""
    monkeypatch.delitem(sys.modules, MINIMAX_MSA_WARMUP_MODULE, raising=False)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "cutlass" else object())

    # Simulate vLLM 0.34.0 kernel_warmup unconditionally importing minimax_m3_msa_warmup inside LLM init
    captured = _install_fake_vllm(monkeypatch, with_kernel_config=True, cutedsl_kwarg=True)
    orig_llm = sys.modules["vllm"].LLM

    class _WarmupSimLLM(orig_llm):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            mod = __import__(MINIMAX_MSA_WARMUP_MODULE, fromlist=["minimax_m3_msa_warmup"])
            captured["warmup_result"] = mod.minimax_m3_msa_warmup(self)

    sys.modules["vllm"].LLM = _WarmupSimLLM  # type: ignore[attr-defined]

    runner = VLLMCellGemmaRunner(VLLMGenerationConfig(disable_cutedsl_warmup=True))
    assert MINIMAX_MSA_WARMUP_MODULE in sys.modules
    assert captured["warmup_result"] is None
    assert captured["llm_kwargs"]["kernel_config"].enable_cutedsl_warmup is False
    runner.close()

    # When cutlass IS installed, the guard must be a no-op and leave sys.modules untouched
    monkeypatch.delitem(sys.modules, MINIMAX_MSA_WARMUP_MODULE, raising=False)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    assert _install_missing_cutlass_warmup_guard() is False
    assert MINIMAX_MSA_WARMUP_MODULE not in sys.modules
