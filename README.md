# `cellgemma-lusc-bench`

Independent, leakage-audited **Lung Squamous Cell Carcinoma (LUSC)** perturbation benchmark and assay-calibrated Stage 2 `ExpressionDecoder` toolkit for [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b).

See [`docs/execution-plan.md`](docs/execution-plan.md) for the complete 4-tier experimental design, leakage audit, baseline suite, and 7-week execution roadmap.

## Google Colab AI Pro+ Workflow (Primary Execution Environment)

The benchmark is designed to run end-to-end under **Google Colab AI Pro+ (200 compute units/month)** at **~60–100 CUs total** (leaving 100–140 CUs headroom for reruns):

| Workload | Colab Runtime | Notes |
| :--- | :--- | :--- |
| **Tiers 1–3 + Tier 4 `bf16`/`int8`** | **L4 (24 GB VRAM, ~53 GB High-RAM)** | Full `bfloat16` `google/cellgemma-e4b` with `vLLM` prefix caching (`enable_prefix_caching=True`) |
| **Tier 4 4-bit NF4 audit** | **T4 (15–16 GB VRAM)** | `bitsandbytes` NF4 quantization (~7.5 GB VRAM) |
| **Non-GPU data prep, CV & stats** | **Colab CPU / High-RAM CPU** (or local Mac) | GEO/Tahoe downloads, one-time `GSE243013` LUSC immune filtering to Drive `.h5ad`, DESeq2/Wilcoxon, Rhaister, CMap, `ExpressionDecoder` LOSO/LOCO/LOPO CV, GSEA, bootstrap CIs, plotting |
| **Optional burst runs** | **A100 (40/80 GB, ~83 GB High-RAM)** | Fast burst sweeps when wall-clock speed matters more than CU conservation |

### Operational Guardrails

1. **Google Drive persistence:** Mount Google Drive at `/content/drive/MyDrive/cellgemma-lusc-bench/` for cached processed datasets (`data/processed/`) and per-prompt resumable JSONL checkpoints (`results/predictions/`).
2. **Ephemeral local SSD for model weights:** Set `HF_HOME=/content/hf_cache` so the 15.6 GB `google/cellgemma-e4b` checkpoint downloads to fast local Colab NVMe SSD per session rather than consuming Google Drive quota.
3. **Ephemeral `.env` / dual-mode secrets:** Keep `GITHUB_TOKEN` and `HF_TOKEN` in a gitignored local `.env` file and upload it only to ephemeral `/content/.env` via `colab upload` (never Google Drive, never raw `--env TOKEN=...` on shell history); in Colab Web UI, `load_colab_secrets()` falls back cleanly to Colab Secrets (`google.colab.userdata`).
4. **Resumable JSONL checkpointing:** Every runner (`vllm_runner.py`, `hf_runner.py`) commits completed `prompt_id` rows atomically (`flush` + `fsync`) and skips completed IDs on resume.
5. **Clean runtime shutdown:** Release CLI sessions via `colab stop -s <session>`; for unattended Colab Web UI runs, set `AUTO_UNASSIGN_RUNTIME=1` so `google.colab.runtime.unassign()` disconnects automatically.

## Quickstart — Week 1 `SW 900` Smoke Test (Colab L4)

### Option A: Google Colab CLI (Recommended Primary Driver, `google-colab-cli >= 0.8.0`)

```bash
# One-time setup & OAuth2 login (also verifies Compute Unit balance)
uv tool install google-colab-cli
colab usage

# Provision an L4 (24 GB VRAM, ~53 GB RAM) session & mount Drive (one browser OAuth click)
colab new -s w1 --gpu L4
colab drivemount -s w1

# Upload gitignored local .env to ephemeral /content/.env (wiped on `colab stop`)
colab upload -s w1 .env /content/.env

# Execute the full Week 1 smoke-test notebook (--timeout 0 prevents 30s idle-output abort)
colab exec -s w1 -f notebooks/01_week1_smoke_sw900.ipynb --timeout 0

# Or, once deps + cellgemma_lusc are installed in session `w1`, run the thin Python runner:
colab exec -s w1 -f scripts/run_week1_smoke.py --timeout 0

# Release the L4 VM cleanly so idle runtimes never burn compute units
colab stop -s w1
```

### Option B: Google Colab Web UI (Browser)

1. Add `GITHUB_TOKEN` (if repo is private) and `HF_TOKEN` in Colab's **Secrets** sidebar (`userdata`).
2. Open `notebooks/01_week1_smoke_sw900.ipynb` in Google Colab and select **Runtime → Change runtime type → L4 GPU (High-RAM)**.
3. Optionally set `os.environ["AUTO_UNASSIGN_RUNTIME"] = "1"` for unattended shutdown, then run all cells top-to-bottom.

## Local Development & Unit Tests (CPU, No 15.6 GB Weight Download)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Repository Layout

```text
cellgemma-lusc-bench/
├── LICENSE
├── README.md
├── pyproject.toml
├── docs/
│   └── execution-plan.md              # Full Paper #3 execution plan & Colab CU budget
├── configs/
│   ├── datasets.yaml                  # Verified Tiers 1-3 accessions, 19 core contrasts, audit arms & exclusions
│   ├── inference.yaml                 # Exact Table M.2 preambles, sampling overrides & precision presets
│   └── decoder_cv.yaml                # Nested LOSO/LOCO/LOPO CV & asymmetric alpha sweep config
├── src/cellgemma_lusc/
│   ├── checkpoint.py                  # Atomic resumable JSONL store, Drive/hf_cache paths & Colab unassign()
│   ├── colab_env.py                   # Unified .env + userdata secret loader, Drive mount guard & unassign toggle
│   ├── data/tahoe_sw900.py            # SW 900 (CVCL_1731) streaming, CLS strip, micro-pseudobulks (S=1543, log1p)
│   ├── prompts/builder.py             # Table M.2 prompt builder & strict Gemma 4 turn wrapper
│   ├── inference/
│   │   ├── parser.py                  # Signed +GENE/-GENE parser, deduplication & truncation clamp
│   │   ├── hf_runner.py               # Batched HF Gemma4ForCausalLM runner (bf16/int8/nf4)
│   │   └── vllm_runner.py             # Prefix-cached vLLM runner
│   ├── decoder/expression_decoder.py  # Exact ExpressionDecoder (2,593 linear / 2,619 total params) + Eq. M.9/M.10
│   └── evaluation/metrics.py          # Pearson Delta, Mean-Shift, Top-K DEG R^2, Spearman LFC, Dir Match & Gate 1
├── scripts/
│   └── run_week1_smoke.py             # Thin CLI runner for `colab exec -f ... --timeout 0` & standalone Python
├── notebooks/
│   └── 01_week1_smoke_sw900.ipynb     # Dual-mode (Colab CLI + Web UI) Week 1 L4 smoke test & Gate 1 evaluator
└── tests/                             # Fast CPU pytest unit tests
```

## License

Licensed under the [Apache License 2.0](LICENSE).
