"""Unit tests for scripts/run_week1_smoke.py CLI argument parsing and env-var defaults."""

import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_week1_smoke.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_week1_smoke", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_week1_smoke_arg_parser_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("TOP_N_DRUGS", raising=False)
    monkeypatch.delenv("PARITY_N_DRUGS", raising=False)
    monkeypatch.delenv("VLLM_ENFORCE_EAGER", raising=False)
    monkeypatch.delenv("DRIVE_ROOT", raising=False)

    mod = _load_script_module()
    parser = mod.build_arg_parser()

    args_default = parser.parse_args([])
    assert args_default.model_id == "google/cellgemma-e4b"
    assert args_default.top_n_drugs == 20
    assert args_default.parity_n_drugs == 3
    assert args_default.vllm_chunk_size == 5
    assert args_default.shards_per_plate == 30
    assert args_default.enforce_eager is True
    assert args_default.num_repeats == 5
    assert args_default.max_new_tokens == 8192
    assert args_default.auto_unassign is False
    assert args_default.env_file == "/content/.env"

    args_custom = parser.parse_args(
        [
            "--top-n-drugs",
            "10",
            "--parity-n-drugs",
            "5",
            "--num-repeats",
            "3",
            "--no-enforce-eager",
            "--skip-gpu-check",
            "--skip-hf-parity",
            "--auto-unassign",
        ]
    )
    assert args_custom.top_n_drugs == 10
    assert args_custom.parity_n_drugs == 5
    assert args_custom.num_repeats == 3
    assert args_custom.enforce_eager is False
    assert args_custom.skip_gpu_check is True
    assert args_custom.skip_hf_parity is True
    assert args_custom.auto_unassign is True


def test_run_week1_smoke_env_var_fallbacks(monkeypatch):
    monkeypatch.setenv("TOP_N_DRUGS", "15")
    monkeypatch.setenv("PARITY_N_DRUGS", "7")
    monkeypatch.setenv("DRIVE_ROOT", "/tmp/custom_drive")

    mod = _load_script_module()
    args = mod.build_arg_parser().parse_args([])
    assert args.top_n_drugs == 15
    assert args.parity_n_drugs == 7
    assert args.drive_root == "/tmp/custom_drive"
