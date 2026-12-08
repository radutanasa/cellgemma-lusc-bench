"""Validate nbformat structure, syntax, undefined names, imports, and guardrails for all notebooks."""

import ast
import importlib
import importlib.util
import inspect
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
NB_PATH = NOTEBOOKS_DIR / "01_tier1_smoke_sw900.ipynb"
TIER1_NB_PATH = NOTEBOOKS_DIR / "02_tier1_sw900_100drugs.ipynb"
TIER2_NB_PATH = NOTEBOOKS_DIR / "03_tier2_geo_lusc_prep.ipynb"
TIER2_INF_NB_PATH = NOTEBOOKS_DIR / "04_tier2_inference_and_baselines.ipynb"
TIER2_DEC_NB_PATH = NOTEBOOKS_DIR / "05_tier2_lusc_bulk_decoder.ipynb"
TIER3_NB_PATH = NOTEBOOKS_DIR / "06_tier3_clinical_lusc.ipynb"
TIER4_NB_PATH = NOTEBOOKS_DIR / "07_tier4_ablations.ipynb"
PAPER_NB_PATH = NOTEBOOKS_DIR / "08_paper_figures_and_tables.ipynb"
ALL_NOTEBOOKS = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))


def _strip_ipython_magics(src: str) -> str:
    """Normalize IPython %/%% magics and ! shell commands (including backslash continuations)."""
    lines = src.splitlines()
    out: list[str] = []
    in_magic_cont = False
    in_cell_magic = False
    for line in lines:
        stripped = line.lstrip()
        if in_cell_magic:
            out.append("pass  # cell magic body")
            continue
        if in_magic_cont:
            out.append("pass  # magic continuation")
            in_magic_cont = line.rstrip().endswith("\\")
            continue
        if stripped.startswith("%%"):
            out.append("pass  # cell magic")
            in_cell_magic = True
            continue
        if stripped.startswith(("%", "!")):
            out.append("pass  # line magic or shell")
            in_magic_cont = line.rstrip().endswith("\\")
            continue
        out.append(line)
    return "\n".join(out)


def _load_code_cells(nb_path: Path) -> list[tuple[int, str]]:
    raw = json.loads(nb_path.read_text(encoding="utf-8"))
    return [
        (idx, "".join(cell.get("source", [])))
        for idx, cell in enumerate(raw["cells"])
        if cell.get("cell_type") == "code"
    ]


def _ruff_executable() -> str:
    venv_ruff = Path(sys.executable).parent / "ruff"
    if venv_ruff.is_file():
        return str(venv_ruff)
    found = shutil.which("ruff")
    if found:
        return found
    raise FileNotFoundError("ruff executable not found in active venv or PATH.")


def _assert_no_ruff_name_errors(code: str, label: str) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(code)
        tmp_path = Path(tf.name)
    try:
        res = subprocess.run(
            [_ruff_executable(), "check", "--select", "E9,F821,F822,F823,F811", str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Ruff syntax/undefined-name errors in {label}:\n{res.stdout}\n{res.stderr}"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_tier1_smoke_notebook_valid_nbformat_and_guardrails():
    raw = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 8
    assert raw["metadata"]["colab"]["gpuType"] == "L4"

    import nbformat

    nb = nbformat.reads(NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    assert "/content/hf_cache" in full_source
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    assert 'Path("/content/drive/MyDrive").is_dir()' in full_source
    assert "should_auto_unassign" in full_source
    assert "unassign_colab_runtime" in full_source
    assert "sys.executable" in full_source
    assert "importlib.invalidate_caches()" in full_source
    assert "sys.path.insert(0, src_dir)" in full_source
    assert "model_path=str(local_model_dir)" in full_source
    assert "disable_cutedsl_warmup=True" in full_source
    assert 'os.environ.get("VLLM_ENFORCE_EAGER", "1")' in full_source
    assert "week1_sw900_active_top20_v2.npz" in full_source
    assert "week1_sw900_vllm_bf16_v2.jsonl" in full_source
    assert "extract_sw900_active_subset" in full_source
    assert "chunk_size=5" in full_source
    assert 'os.environ.get("PARITY_N_DRUGS", "3")' in full_source
    assert "vllm_token_stats" in full_source
    assert "vllm_median_latency" in full_source
    assert "Free VRAM after vLLM close" in full_source
    assert "vllm" in full_source.lower()
    assert "evaluate_gate1" in full_source
    assert 'load_pretrained_decoder("tahoe"' in full_source


def test_tier1_notebook_valid_nbformat_and_dual_phase_guardrails():
    raw = json.loads(TIER1_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 12

    import nbformat

    nb = nbformat.reads(TIER1_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    # Phase A (CPU High-RAM, 0 GPU CUs)
    assert "PHASE A" in full_source
    assert "extract_tier1_sw900_full_plates" in full_source
    assert "tier1_sw900_active_top100.npz" in full_source
    assert "tier1_sw900_manifest.csv" in full_source
    assert "summarize_split_half_distribution" in full_source
    # Phase B (L4 GPU)
    assert "PHASE B" in full_source
    assert "/content/hf_cache" in full_source
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    assert 'Path("/content/drive/MyDrive").is_dir()' in full_source
    assert "should_auto_unassign" in full_source
    assert "unassign_colab_runtime" in full_source
    assert "resolve_vllm_cudagraph_only" in full_source
    assert "VLLM_PROBE_CUDAGRAPH_ONLY" in full_source
    assert 'os.environ.get("VLLM_ENFORCE_EAGER", "1")' in full_source
    assert "tier1_sw900_100drugs_vllm_bf16.jsonl" in full_source
    assert "VLLM_CHUNK_SIZE" in full_source
    assert "include_zero_delta=True" in full_source
    assert "summarize_tier1_evaluation" in full_source
    assert "tier1_sw900_100drugs_per_drug.csv" in full_source
    assert "tier1_sw900_100drugs_summary.json" in full_source


def test_tier2_notebook_valid_nbformat_and_cpu_guardrails():
    raw = json.loads(TIER2_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 10
    # CPU High-RAM notebook (0 GPU CUs): must not pin a GPU type
    assert "gpuType" not in raw["metadata"].get("colab", {})

    import nbformat

    nb = nbformat.reads(TIER2_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    assert "/content/drive/MyDrive/cellgemma-lusc-bench" in full_source
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    assert 'Path("/content/drive/MyDrive").is_dir()' in full_source
    assert "should_auto_unassign" in full_source
    assert "unassign_colab_runtime" in full_source
    assert "[bio]" in full_source
    assert "download_tier2_study_files" in full_source
    assert "run_tier2_harmonization" in full_source
    assert "build_l1000_hcc15_audit_bundle" in full_source
    assert "build_tier2_drug_fingerprints" in full_source
    assert "fetch_uniprot_canonical_sequence" in full_source
    assert "extract_esm2_embeddings" in full_source


@pytest.mark.parametrize("nb_path", ALL_NOTEBOOKS, ids=lambda p: p.name)
def test_all_notebooks_nbformat_ast_ruff_and_imports(nb_path: Path):
    """Verify every notebook validates under nbformat, ast.parse, ruff F821, and live symbol lookup."""
    nb = nbformat.reads(nb_path.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    code_cells = _load_code_cells(nb_path)
    assert code_cells, f"No code cells found in {nb_path.name}"

    cleaned_cells: list[tuple[int, str]] = []
    for idx, src in code_cells:
        cleaned = _strip_ipython_magics(src)
        try:
            ast.parse(cleaned, filename=f"{nb_path.name}:cell_{idx}")
        except SyntaxError as exc:
            pytest.fail(
                f"SyntaxError in {nb_path.name} cell {idx} line {exc.lineno}: {exc.msg}\n"
                f"Offending text: {exc.text!r}"
            )
        cleaned_cells.append((idx, cleaned))

    combined = "\n\n".join(f"# === CELL {idx} ===\n{src}" for idx, src in cleaned_cells)
    _assert_no_ruff_name_errors(combined, label=f"{nb_path.name} (full sequential)")

    # Verify every `from cellgemma_lusc... import ...` resolves to a real attribute and valid kwargs
    tree = ast.parse(combined, filename=nb_path.name)
    imported_symbols: dict[str, tuple[str, object]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("cellgemma_lusc"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(mod, alias.name), (
                    f"{nb_path.name}: missing symbol {alias.name!r} in {node.module!r}"
                )
                asname = alias.asname or alias.name
                imported_symbols[asname] = (f"{node.module}.{alias.name}", getattr(mod, alias.name))

    assert imported_symbols, f"Expected cellgemma_lusc imports in {nb_path.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in imported_symbols:
            fqname, obj = imported_symbols[node.func.id]
            try:
                sig = inspect.signature(obj)
            except (TypeError, ValueError):
                continue
            params = sig.parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            for kw in node.keywords:
                if kw.arg is not None and not has_varkw:
                    assert kw.arg in params, (
                        f"{nb_path.name}: unknown keyword argument {kw.arg!r} in call to {fqname} "
                        f"(valid parameters: {list(params)})"
                    )


def test_tier1_notebook_split_phase_execution_has_no_undefined_names():
    """Verify Setup+Phase A and Setup+Phase B run cleanly in fresh Colab runtimes (no F821)."""
    cells_by_idx = {idx: _strip_ipython_magics(src) for idx, src in _load_code_cells(TIER1_NB_PATH)}

    phase_a_code = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 4, 5, 6, 7))
    _assert_no_ruff_name_errors(phase_a_code, label="02_tier1 Setup + Phase A")

    phase_b_full = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 9, 10, 11, 13, 15, 17, 19))
    _assert_no_ruff_name_errors(phase_b_full, label="02_tier1 Setup + Phase B (full)")

    # User skips optional B.3 probe cell (13) and runs B.4 directly
    phase_b_skip_probe = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 9, 10, 11, 15, 17, 19))
    _assert_no_ruff_name_errors(phase_b_skip_probe, label="02_tier1 Setup + Phase B (skip optional B.3)")

    # User resumes directly at B.5 eval (17) from saved Drive checkpoint without re-running B.3/B.4
    phase_b_resume_eval = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 9, 10, 11, 17, 19))
    _assert_no_ruff_name_errors(phase_b_resume_eval, label="02_tier1 Setup + Phase B (resume B.5 eval)")


def test_tier2_notebook_split_stage_execution_has_no_undefined_names():
    """Verify resumable Tier 2 notebook stages run cleanly after Bootstrap even when earlier stages are skipped."""
    cells_by_idx = {idx: _strip_ipython_magics(src) for idx, src in _load_code_cells(TIER2_NB_PATH)}

    # Skip Stage 1 Download (cell 6) when raw files are already cached on Drive
    skip_download = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 4, 8, 10, 12, 14))
    _assert_no_ruff_name_errors(skip_download, label="03_tier2 Setup + Vocab + Stages 2-6 (skip Download)")

    # Standalone L1000 stage (skip Download + Harmonize)
    l1000_only = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 4, 10))
    _assert_no_ruff_name_errors(l1000_only, label="03_tier2 Setup + Vocab + Stage 3 L1000 only")

    # Standalone Features stage
    features_only = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 12))
    _assert_no_ruff_name_errors(features_only, label="03_tier2 Setup + Stage 4 Features only")

    # Standalone QC summary stage resuming from Drive JSON
    summary_only = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 14))
    _assert_no_ruff_name_errors(summary_only, label="03_tier2 Setup + Stage 6 Summary only")


def test_tier2_inference_and_baselines_notebook_valid_nbformat_and_dual_phase_guardrails():
    raw = json.loads(TIER2_INF_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 14

    nb = nbformat.reads(TIER2_INF_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    # Phase A (Colab L4 GPU)
    assert "PHASE A" in full_source
    assert "/content/hf_cache" in full_source
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    assert 'Path("/content/drive/MyDrive").is_dir()' in full_source
    assert "importlib.invalidate_caches()" in full_source
    assert "build_tier2_prompt_items" in full_source
    assert "build_hcc15_l1000_audit_prompt_items" in full_source
    assert "extract_esm2_embeddings" in full_source
    assert "VLLMCellGemmaRunner" in full_source
    assert "disable_cutedsl_warmup=True" in full_source
    assert "should_auto_unassign" in full_source
    assert "unassign_colab_runtime" in full_source
    # Phase B (Colab CPU High-RAM / T4)
    assert "PHASE B" in full_source
    assert "sweep_pretrained_decoders" in full_source
    assert "PRETRAINED_SWEEP_DECODERS" in full_source
    assert "run_residual_mlp_tier1_cv" in full_source
    assert "run_residual_mlp_tier2_cv" in full_source
    assert "run_rhaister_tier1_cv" in full_source
    assert "run_rhaister_tier2_cv" in full_source
    assert "LINCSCMapBaseline" in full_source
    assert "validate_b5_not_stale_zeros" in full_source
    assert "EXPECTED_NON_B5_METHODS" in full_source
    assert "summarize_benchmark_by_stratum" in full_source
    assert "paired_method_comparisons" in full_source
    assert "tier2_benchmark_by_stratum.csv" in full_source
    assert "tier2_paired_stats_vs_baselines.csv" in full_source

    # Verify atomic global assignment (Cell 12 & 14) and Drive-CSV-first precedence (Cell 15)
    code_cells = dict(_load_code_cells(TIER2_INF_NB_PATH))
    cell12 = code_cells[12]
    assert cell12.index("os.replace(_tmp_sweep, sweep_csv)") < cell12.index("sweep_per_contrast_rows = _sweep_rows")
    cell14 = code_cells[14]
    assert cell14.index("os.replace(_tmp_base, baselines_csv)") < cell14.index("baseline_per_contrast_rows = _baseline_rows")
    assert "require_present=l1000_npz_t2.is_file()" in cell14
    cell15 = code_cells[15]
    assert cell15.index("if sweep_csv_in.is_file():") < cell15.index('elif globals().get("sweep_per_contrast_rows"):')
    assert cell15.index("if baselines_csv_in.is_file():") < cell15.index('elif globals().get("baseline_per_contrast_rows"):')
    assert 'require_present=(TIER2_DIR / "tier2_l1000_hcc15_audit.npz").is_file()' in cell15


def test_tier2_inference_and_baselines_notebook_split_phase_execution_has_no_undefined_names():
    """Verify Setup+Phase A and Setup+Phase B run cleanly in fresh Colab runtimes (no F821)."""
    cells_by_idx = {idx: _strip_ipython_magics(src) for idx, src in _load_code_cells(TIER2_INF_NB_PATH)}

    # Setup + Phase A full (L4 GPU)
    phase_a_full = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 4, 5, 6, 7, 8, 9))
    _assert_no_ruff_name_errors(phase_a_full, label="04_tier2 Setup + Phase A (full)")

    # Setup + Phase A skipping optional ESM-2 extraction cell (7)
    phase_a_skip_esm2 = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 4, 5, 6, 8, 9))
    _assert_no_ruff_name_errors(phase_a_skip_esm2, label="04_tier2 Setup + Phase A (skip ESM-2)")

    # Setup + Phase B full (fresh CPU High-RAM / T4 runtime reading saved Drive JSONL)
    phase_b_full = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 11, 12, 13, 14, 15, 16))
    _assert_no_ruff_name_errors(phase_b_full, label="04_tier2 Setup + Phase B (full)")

    # Setup + Phase B skipping Tier 1 Gate 3 cell (13)
    phase_b_skip_t1 = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 11, 12, 14, 15, 16))
    _assert_no_ruff_name_errors(phase_b_skip_t1, label="04_tier2 Setup + Phase B (skip Tier 1)")

    # Setup + Phase B resuming directly at B.4 publication stats cell (15) from Drive CSVs
    phase_b_resume_stats = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 11, 15, 16))
    _assert_no_ruff_name_errors(phase_b_resume_stats, label="04_tier2 Setup + Phase B (resume B.4 stats)")

    # Setup + Phase B fast B5 refresh (skip 6-decoder sweep cell 12 & Tier 1 cell 13; recompute B1-B5 + stats)
    phase_b_b5_refresh = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 11, 14, 15, 16))
    _assert_no_ruff_name_errors(phase_b_b5_refresh, label="04_tier2 Setup + Phase B (fast B5 refresh)")


def test_tier2_lusc_bulk_decoder_notebook_valid_nbformat_and_cpu_guardrails():
    raw = json.loads(TIER2_DEC_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 12
    # Pure CPU High-RAM notebook (0 GPU CUs): must not pin a GPU type
    assert "gpuType" not in raw["metadata"].get("colab", {})
    assert raw["metadata"]["colab"]["name"] == "05_tier2_lusc_bulk_decoder.ipynb"

    nb = nbformat.reads(TIER2_DEC_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    full_source = "\n".join("".join(cell.get("source", [])) for cell in raw["cells"])
    assert "/content/drive/MyDrive/cellgemma-lusc-bench" in full_source
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    assert 'Path("/content/drive/MyDrive").is_dir()' in full_source
    assert "importlib.invalidate_caches()" in full_source
    assert "sys.path.insert(0, src_dir)" in full_source
    assert "should_auto_unassign" in full_source
    assert "unassign_colab_runtime" in full_source
    assert "run_nested_lusc_bulk_decoder_cv" in full_source
    assert "run_alpha_grid_diagnostic_cv" in full_source
    assert "run_posthoc_calibration_ablation_cv" in full_source
    assert "evaluate_gate4_lusc_bulk_decoder" in full_source
    assert "fit_full_tier2_lusc_bulk_decoder" in full_source
    assert "save_lusc_bulk_decoder_artifact" in full_source
    assert "load_lusc_bulk_decoder_artifact" in full_source
    assert "evaluate_lusc_decoder_on_hcc15_audit" in full_source
    assert "week4_gate4_verdict.json" in full_source
    assert "TIER2_DECODER_ONLY_REFRESH_GT_RANKED" in full_source

    # Verify atomic global assignments (Cells 6 & 8) and Drive-files-first loading (Cell 10)
    code_cells = dict(_load_code_cells(TIER2_DEC_NB_PATH))
    cell6 = code_cells[6]
    assert cell6.index('atomic_write_csv(DECODER_OUT_DIR / "week4_alpha_sweep_summary.csv", _alpha_sweep_rows)') < cell6.index("alpha_sweep_rows_w4 = _alpha_sweep_rows")
    cell8 = code_cells[8]
    assert cell8.index("atomic_write_csv(ab_csv_path, _ablation_rows)") < cell8.index("ablation_per_contrast_rows = _ablation_rows")
    cell10 = code_cells[10]
    assert cell10.index("if npz_p.is_file():") < cell10.index('globals().get("calibrated_per_contrast_rows")')
    assert cell10.index("if ab_csv_g4.is_file()") < cell10.index('globals().get("ablation_per_contrast_rows")')
    assert cell10.index("if alpha_csv_g4.is_file()") < cell10.index('globals().get("alpha_sweep_rows_w4")')


def test_tier2_lusc_bulk_decoder_notebook_split_stage_execution_has_no_undefined_names():
    """Verify resumable Tier 2 bulk decoder CPU notebook stages run cleanly after Bootstrap (no F821/F811)."""
    cells_by_idx = {idx: _strip_ipython_magics(src) for idx, src in _load_code_cells(TIER2_DEC_NB_PATH)}

    # Full sequential execution
    full_seq = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 4, 6, 8, 10, 12))
    _assert_no_ruff_name_errors(full_seq, label="05_tier2_decoder full sequential")

    # Skip optional secondary ablations cell (8)
    skip_ablations = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 4, 6, 10, 12))
    _assert_no_ruff_name_errors(skip_ablations, label="05_tier2_decoder skip ablations")

    # Resume directly at Gate 4 stats + full refit from saved Drive OOF NPZ checkpoints
    resume_gate4 = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 10, 12))
    _assert_no_ruff_name_errors(resume_gate4, label="05_tier2_decoder resume Gate 4 + full refit")

    # Standalone full refit & quarantined HCC15 audit
    refit_only = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 12))
    _assert_no_ruff_name_errors(refit_only, label="05_tier2_decoder standalone full refit")


def _load_script_parser(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_arg_parser()


def _extract_cli_flags_from_code(cell_src: str) -> set[str]:
    tree = ast.parse(_strip_ipython_magics(cell_src))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("--"):
            flags.add(node.value)
    return flags


def test_tier3_notebook_valid_nbformat_tri_phase_guardrails_and_cli_parity():
    raw = json.loads(TIER3_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 12
    # Tri-phase notebook includes CPU High-RAM phases: must not hard-pin a GPU type in metadata
    assert "gpuType" not in raw["metadata"].get("colab", {})

    nb = nbformat.reads(TIER3_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    cell_sources = ["".join(cell.get("source", [])) for cell in raw["cells"]]
    full_source = "\n".join(cell_sources)

    # 4-phase RUN_PHASE split (incl. A2_REBUILD_PROMPTS fast prompt rebuild)
    for token in (
        'VALID_PHASES = ("A_CPU_PREP", "A2_REBUILD_PROMPTS", "B_L4_INFERENCE", "C_CPU_EVAL", "ALL")',
        "TIER3_RUN_PHASE",
        "_phase_enabled",
        '"A_CPU_PREP"',
        '"A2_REBUILD_PROMPTS"',
        '"B_L4_INFERENCE"',
        '"C_CPU_EVAL"',
        "_rebuild_tier3_prompts_streaming",
        "--rebuild-prompts-only",
        "is_prompt_record_outcome_blind",
    ):
        assert token in full_source

    # L4 GPU guard & CPU-phase GPU warning + streaming subprocess helper
    for token in (
        "_require_l4_gpu",
        '"L4" in gpu_name.upper()',
        "total_gib >= 22.0",
        "bf16_ok",
        "_warn_if_gpu_for_cpu_phase",
        "_run_streaming",
        "PYTHONUNBUFFERED",
        "subprocess.Popen",
        "stderr=subprocess.STDOUT",
        "CalledProcessError",
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "/content/hf_cache",
    ):
        assert token in full_source

    code_cells_t3 = dict(_load_code_cells(TIER3_NB_PATH))
    assert "_run_streaming(prep_cmd" in code_cells_t3[5]
    assert "_run_streaming(infer_cmd" in code_cells_t3[9]
    assert "_run_streaming(eval_cmd" in code_cells_t3[11]
    assert "subprocess.run(prep_cmd" not in code_cells_t3[5]
    assert "subprocess.run(infer_cmd" not in code_cells_t3[9]
    assert "subprocess.run(eval_cmd" not in code_cells_t3[11]

    # Runtime-unassign reminder & auto-unassign helpers
    for token in (
        "colab runtime unassign",
        "UNASSIGN / DISCONNECT THE L4 GPU RUNTIME",
        "should_auto_unassign",
        "unassign_colab_runtime",
    ):
        assert token in full_source

    # Zero embedded secrets + safe secret/Drive bootstrap
    assert "/content/.env" in full_source
    assert "load_colab_secrets" in full_source
    assert "ensure_drive_mounted" in full_source
    secret_patterns = (
        r"\bhf_[A-Za-z0-9]{16,}\b",
        r"\bghp_[A-Za-z0-9]{20,}\b",
        r"\bgithub_pat_[A-Za-z0-9_]{20,}\b",
        r"\bsk-[A-Za-z0-9]{20,}\b",
    )
    for pat in secret_patterns:
        assert not re.search(pat, full_source), f"Potential hardcoded secret matched {pat!r} in {TIER3_NB_PATH.name}"

    # Exact CLI flag parity between Notebook 06 code/markdown invocations and script argparse parsers
    prep_parser = _load_script_parser("prepare_tier3_clinical.py")
    run_parser = _load_script_parser("run_tier3_clinical.py")
    prep_opts = {opt for act in prep_parser._actions for opt in act.option_strings}
    run_opts = {opt for act in run_parser._actions for opt in act.option_strings}

    code_cells = dict(_load_code_cells(TIER3_NB_PATH))
    prep_flags = _extract_cli_flags_from_code(code_cells[5])
    infer_flags = _extract_cli_flags_from_code(code_cells[9])
    eval_flags = _extract_cli_flags_from_code(code_cells[11])
    assert prep_flags and prep_flags.issubset(prep_opts), f"Unexpected prep flags: {prep_flags - prep_opts}"
    assert infer_flags and infer_flags.issubset(run_opts), f"Unexpected infer flags: {infer_flags - run_opts}"
    assert eval_flags and eval_flags.issubset(run_opts), f"Unexpected eval flags: {eval_flags - run_opts}"

    # Parse every `colab exec ... -c "..."` CLI equivalent in Cell 0 against the real parsers
    cell0_cmds = re.findall(r'colab exec[^\n]*-c "([^"]+)"', cell_sources[0])
    assert len(cell0_cmds) == 3
    for cmd_str in cell0_cmds:
        tokens = shlex.split(cmd_str)
        script_idx = next(i for i, t in enumerate(tokens) if t.endswith(".py"))
        script_name = Path(tokens[script_idx]).name
        argv = tokens[script_idx + 1 :]
        if script_name == "prepare_tier3_clinical.py":
            parsed = prep_parser.parse_args(argv)
            assert parsed.gse154826_mode == "balanced"
        elif script_name == "run_tier3_clinical.py":
            parsed = run_parser.parse_args(argv)
            assert parsed.phase in ("inference", "eval")
        else:
            pytest.fail(f"Unexpected script referenced in Notebook 06 Cell 0: {script_name}")


def test_tier3_notebook_split_phase_execution_has_no_undefined_names():
    """Verify Setup + each of the 3 RUN_PHASE blocks run cleanly in fresh Colab runtimes (no F821/F811)."""
    cells_by_idx = {idx: _strip_ipython_magics(src) for idx, src in _load_code_cells(TIER3_NB_PATH)}

    phase_a = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 4, 5, 6))
    _assert_no_ruff_name_errors(phase_a, label="06_tier3 Setup + Phase A (CPU prep)")

    phase_b = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 8, 9))
    _assert_no_ruff_name_errors(phase_b, label="06_tier3 Setup + Phase B (L4 inference)")

    phase_c = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 11, 12))
    _assert_no_ruff_name_errors(phase_c, label="06_tier3 Setup + Phase C (CPU eval)")

    resume_qc = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 6))
    _assert_no_ruff_name_errors(resume_qc, label="06_tier3 Setup + Gate 5 QC resume")

    resume_summary = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in (2, 12))
    _assert_no_ruff_name_errors(resume_summary, label="06_tier3 Setup + Phase C summary resume")


def test_tier4_notebook_valid_nbformat_quad_phase_guardrails_and_cli_parity():
    raw = json.loads(TIER4_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 10
    assert "gpuType" not in raw["metadata"].get("colab", {})
    assert raw["metadata"]["colab"]["name"] == "07_tier4_ablations.ipynb"

    nb = nbformat.reads(TIER4_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    cell_sources = ["".join(cell.get("source", [])) for cell in raw["cells"]]
    full_source = "\n".join(cell_sources)

    for token in (
        '"A_POSTHOC_CPU"',
        '"B_T4_PROBE"',
        '"C_L4_ALL"',
        '"C_QUANT_L4"',
        '"C_SENSITIVITY_L4"',
        '"D_EVAL_CPU"',
        "TIER4_RUN_PHASE",
        "_phase_enabled",
        "_warn_if_gpu_for_cpu_phase",
        "_require_t4_gpu",
        "_require_l4_gpu",
        "_run_streaming",
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "/content/hf_cache",
        "/content/.env",
        "load_colab_secrets",
        "ensure_drive_mounted",
        "should_auto_unassign",
        "unassign_colab_runtime",
        "TIER4_QUANT_PROMPT_BATCH_SIZE",
        "--quant-prompt-batch-size",
        "matched-",
    ):
        assert token in full_source

    t4_parser = _load_script_parser("run_tier4_ablations.py")
    t4_opts = {opt for act in t4_parser._actions for opt in act.option_strings}
    code_cells = dict(_load_code_cells(TIER4_NB_PATH))
    for c_idx in (4, 6, 8, 10):
        flags = _extract_cli_flags_from_code(code_cells[c_idx])
        assert flags and flags.issubset(t4_opts), f"Unexpected flags in Cell {c_idx}: {flags - t4_opts}"
        assert "rdkit>=2024.3.1" in code_cells[c_idx], f"Missing rdkit>=2024.3.1 in Notebook 07 Cell {c_idx}"
    assert "--quant-prompt-batch-size" in _extract_cli_flags_from_code(code_cells[8])

    cell0_cmds = re.findall(r'colab exec[^\n]*-c "([^"]+)"', cell_sources[0])
    assert len(cell0_cmds) == 4
    l4_all_checked = False
    for cmd_str in cell0_cmds:
        tokens = shlex.split(cmd_str)
        script_idx = next(i for i, t in enumerate(tokens) if t.endswith(".py"))
        assert Path(tokens[script_idx]).name == "run_tier4_ablations.py"
        parsed = t4_parser.parse_args(tokens[script_idx + 1 :])
        assert parsed.phase in ("posthoc_cpu", "t4_probe", "l4_all", "quant_l4", "sensitivity_l4", "eval_cpu")
        if parsed.phase == "l4_all":
            assert parsed.quant_prompt_batch_size == 4
            l4_all_checked = True
    assert l4_all_checked


def test_tier4_notebook_split_phase_execution_has_no_undefined_names():
    cells_by_idx = {idx: _strip_ipython_magics(src) for idx, src in _load_code_cells(TIER4_NB_PATH)}
    for label, idxs in (
        ("07_tier4 Phase A posthoc_cpu", (2, 4)),
        ("07_tier4 Phase B quant_t4", (2, 6)),
        ("07_tier4 Phase C sensitivity_l4", (2, 8)),
        ("07_tier4 Phase D eval_cpu", (2, 10)),
        ("07_tier4 full sequential", (2, 4, 6, 8, 10)),
    ):
        code = "\n\n".join(f"# CELL {i}\n{cells_by_idx[i]}" for i in idxs)
        _assert_no_ruff_name_errors(code, label=label)


def test_paper_figures_notebook_valid_nbformat_cpu_guardrails_and_cli_parity():
    raw = json.loads(PAPER_NB_PATH.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 5
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 6
    assert "gpuType" not in raw["metadata"].get("colab", {})
    assert raw["metadata"]["colab"]["name"] == "08_paper_figures_and_tables.ipynb"

    nb = nbformat.reads(PAPER_NB_PATH.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(nb)

    cell_sources = ["".join(cell.get("source", [])) for cell in raw["cells"]]
    full_source = "\n".join(cell_sources)
    for token in (
        "matplotlib>=3.9.0",
        "seaborn>=0.13.0",
        "pillow>=10.0.0",
        "_warn_if_gpu_for_cpu_phase",
        "_run_streaming",
        "load_colab_secrets",
        "ensure_drive_mounted",
        "should_auto_unassign",
        "unassign_colab_runtime",
        "paper_figures_tables.zip",
    ):
        assert token in full_source

    gen_parser = _load_script_parser("generate_paper_figures_and_tables.py")
    gen_opts = {opt for act in gen_parser._actions for opt in act.option_strings}
    code_cells = dict(_load_code_cells(PAPER_NB_PATH))
    flags = _extract_cli_flags_from_code(code_cells[4])
    assert flags and flags.issubset(gen_opts), f"Unexpected flags in Notebook 08 Cell 4: {flags - gen_opts}"

    cell0_cmds = re.findall(r'colab exec[^\n]*-c "([^"]+)"', cell_sources[0])
    assert len(cell0_cmds) == 1
    tokens = shlex.split(cell0_cmds[0])
    script_idx = next(i for i, t in enumerate(tokens) if t.endswith(".py"))
    assert Path(tokens[script_idx]).name == "generate_paper_figures_and_tables.py"
    parsed = gen_parser.parse_args(tokens[script_idx + 1 :])
    assert parsed.dpi == 300





