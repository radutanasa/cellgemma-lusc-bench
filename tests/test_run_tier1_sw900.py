"""Unit tests for scripts/run_tier1_sw900.py CLI arg parsing and stage eval."""

import importlib.util
import json
from pathlib import Path

import numpy as np

from cellgemma_lusc.checkpoint import JsonlCheckpointStore, setup_colab_paths
from cellgemma_lusc.data.tahoe_sw900 import (
    TahoeSW900SmokeBundle,
    save_smoke_bundle,
    write_tier1_manifest_csv,
)
from cellgemma_lusc.decoder.expression_decoder import ExpressionDecoder

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_tier1_sw900.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_tier1_sw900", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_tier1_arg_parser_defaults_and_overrides(monkeypatch):
    for key in (
        "TIER1_STAGE",
        "TIER1_TOP_N_DRUGS",
        "TIER1_MIN_CELLS",
        "TIER1_MIN_CTRL_CELLS",
        "TIER1_MIN_SPLIT_HALF_R",
        "VLLM_ENFORCE_EAGER",
        "VLLM_CUDAGRAPH_ONLY",
        "VLLM_PROBE_CUDAGRAPH_ONLY",
        "VLLM_CHUNK_SIZE",
    ):
        monkeypatch.delenv(key, raising=False)

    mod = _load_script_module()
    parser = mod.build_arg_parser()

    args = parser.parse_args([])
    assert args.stage == "all"
    assert args.top_n_drugs == 100
    assert args.min_cells == 200
    assert args.min_ctrl_cells == 500
    assert args.min_split_half_r == 0.60
    assert args.num_repeats == 5
    assert args.max_new_tokens == 8192
    assert args.vllm_chunk_size == 5
    assert args.enforce_eager is True
    assert args.cudagraph_only is False
    assert args.probe_cudagraph_only is False
    assert args.auto_unassign is False

    args_custom = parser.parse_args(
        [
            "--stage",
            "prep",
            "--plates",
            "plate3,plate6",
            "--cudagraph-only",
            "--probe-cudagraph-only",
            "--no-enforce-eager",
            "--auto-unassign",
        ]
    )
    assert args_custom.stage == "prep"
    assert args_custom.plates == "plate3,plate6"
    assert args_custom.cudagraph_only is True
    assert args_custom.probe_cudagraph_only is True
    assert args_custom.enforce_eager is False
    assert args_custom.auto_unassign is True


def test_run_tier1_env_var_fallbacks(monkeypatch):
    monkeypatch.setenv("TIER1_STAGE", "infer")
    monkeypatch.setenv("VLLM_CUDAGRAPH_ONLY", "1")
    monkeypatch.setenv("VLLM_CHUNK_SIZE", "10")

    mod = _load_script_module()
    args = mod.build_arg_parser().parse_args([])
    assert args.stage == "infer"
    assert args.cudagraph_only is True
    assert args.vllm_chunk_size == 10


def test_run_stage_eval_end_to_end_with_truncation_diagnostics(tmp_path, monkeypatch):
    mod = _load_script_module()
    paths = setup_colab_paths(
        drive_root=tmp_path / "drive",
        hf_cache_dir=tmp_path / "hf_cache",
        set_env=False,
    )
    genes = ["TP53", "SOX2", "NFE2L2", "KRAS", "MYC", "EGFR"]
    ctrl = np.full((2, 6), 2.0, dtype=np.float32)
    pert = np.array(
        [
            [3.5, 1.0, 3.0, 1.5, 2.5, 1.0],
            [1.0, 3.5, 1.5, 3.0, 1.2, 2.8],
        ],
        dtype=np.float32,
    )
    bundle = TahoeSW900SmokeBundle(
        genes=genes,
        drug_names=["DrugA", "DrugB"],
        plates=["plate3", "plate6"],
        smiles=["CCO", "CCN"],
        concentrations_um=[5.0, 5.0],
        ctrl_expr=ctrl,
        pert_expr=pert,
        effect_l2=np.array([2.5, 2.3], dtype=np.float32),
        n_pert_cells=np.array([350, 280], dtype=np.int32),
        n_ctrl_cells=np.array([700, 650], dtype=np.int32),
        split_half_r=np.array([0.82, 0.75], dtype=np.float32),
    )
    save_smoke_bundle(bundle, paths.processed_dir / mod.BUNDLE_FILENAME)
    write_tier1_manifest_csv(
        [
            {
                "rank": 1,
                "drug_name": "DrugA",
                "plate": "plate3",
                "concentration_um": 5.0,
                "smiles": "CCO",
                "n_cells": 350,
                "n_ctrl_cells": 700,
                "n_pert_pseudobulks": 17,
                "n_ctrl_pseudobulks": 35,
                "split_half_r": 0.82,
                "effect_l2": 2.5,
                "rank_score": 2.05,
                "selection_tier": "strict",
            },
            {
                "rank": 2,
                "drug_name": "DrugB",
                "plate": "plate6",
                "concentration_um": 5.0,
                "smiles": "CCN",
                "n_cells": 280,
                "n_ctrl_cells": 650,
                "n_pert_pseudobulks": 14,
                "n_ctrl_pseudobulks": 32,
                "split_half_r": 0.75,
                "effect_l2": 2.3,
                "rank_score": 1.725,
                "selection_tier": "strict",
            },
        ],
        paths.processed_dir / mod.MANIFEST_FILENAME,
    )

    store = JsonlCheckpointStore(paths.predictions_dir / mod.VLLM_CKPT_FILENAME)
    store.append(
        {
            "prompt_id": "tier1_sw900_plate3_DrugA",
            "generations": ["+TP53 +NFE2L2 -SOX2 -EGFR", "+TP53 -SOX2"],
            "generated_tokens": [1900, 8192],
            "is_truncated": [False, True],
            "mean_latency_s": 14.5,
        }
    )
    store.append(
        {
            "prompt_id": "tier1_sw900_plate6_DrugB",
            "generations": ["+SOX2 +KRAS -TP53", "+SOX2 +EGFR -TP53"],
            "generated_tokens": [1600, 1750],
            "is_truncated": [False, False],
            "mean_latency_s": 13.5,
        }
    )

    decoder = ExpressionDecoder().eval()
    mean_deltas = {g: 0.05 for g in genes}
    monkeypatch.setattr(
        "cellgemma_lusc.decoder.expression_decoder.load_pretrained_decoder",
        lambda *a, **kw: (decoder, mean_deltas),
    )

    args = mod.build_arg_parser().parse_args(["--stage", "eval", "--drive-root", str(tmp_path / "drive")])
    summary = mod.run_stage_eval(args, paths, hf_token=None)

    assert summary["n_drugs"] == 2
    assert summary["zero_delta_mean_pearson_delta"] == 0.0
    assert summary["truncation_diagnostics"]["total_truncated_samples"] == 1
    assert summary["truncation_diagnostics"]["total_repeats"] == 4
    assert summary["truncation_diagnostics"]["max_output_tokens"] == 8192
    assert (paths.metrics_dir / mod.PER_DRUG_CSV_FILENAME).exists()
    summary_path = paths.metrics_dir / mod.SUMMARY_JSON_FILENAME
    assert summary_path.exists()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["n_drugs"] == 2
