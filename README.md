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
3. **Resumable JSONL checkpointing:** Every runner (`vllm_runner.py`, `hf_runner.py`) commits completed `prompt_id` rows atomically (`flush` + `fsync`) and skips completed IDs on resume.
4. **Automatic idle shutdown:** Unattended batch notebooks end with a guarded `AUTO_UNASSIGN = True` cell invoking `google.colab.runtime.unassign()`.

## Quickstart — Week 1 `SW 900` Smoke Test (Colab L4)

1. Open `notebooks/01_week1_smoke_sw900.ipynb` in Google Colab and select **Runtime → Change runtime type → L4 GPU (High-RAM)**.
2. Run all cells top-to-bottom:
   - Verifies CUDA `bfloat16` and ≥22 GB VRAM, mounts Google Drive, installs `cellgemma_lusc` (`pip install -e .`) and GPU/bio packages.
   - Pulls `google/cellgemma-e4b` to `/content/hf_cache` and validates the Gemma 4 turn wrapper (`add_special_tokens=False`, no double `<bos>`) and `decoders/tahoe/model.safetensors` (`strict=True`).
   - Streams & caches 20 active `SW 900` (`CVCL_1731`) drugs + plate-matched `DMSO_TF` controls from `tahoebio/Tahoe-100M` (strictly stripping the negative row-0 CLS token, $k=20$ micro-pseudobulks, $S=1{,}543$ + `log1p`).
   - Runs resumable `vLLM` ($M=5$, $T=0.7$, `top_p=1.0`, `max_new_tokens=8192`) and HF `generate()` parity inference, reconstructs expression with `decoders/tahoe`, and prints the **GATE 1 PASS / FAIL** report.
   - Disconnects the runtime cleanly when `AUTO_UNASSIGN = True`.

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
│   ├── data/tahoe_sw900.py            # SW 900 (CVCL_1731) streaming, CLS strip, micro-pseudobulks (S=1543, log1p)
│   ├── prompts/builder.py             # Table M.2 prompt builder & strict Gemma 4 turn wrapper
│   ├── inference/
│   │   ├── parser.py                  # Signed +GENE/-GENE parser, deduplication & truncation clamp
│   │   ├── hf_runner.py               # Batched HF Gemma4ForCausalLM runner (bf16/int8/nf4)
│   │   └── vllm_runner.py             # Prefix-cached vLLM runner
│   ├── decoder/expression_decoder.py  # Exact ExpressionDecoder (2,593 linear / 2,619 total params) + Eq. M.9/M.10
│   └── evaluation/metrics.py          # Pearson Delta, Mean-Shift, Top-K DEG R^2, Spearman LFC, Dir Match & Gate 1
├── notebooks/
│   └── 01_week1_smoke_sw900.ipynb     # Week 1 Colab L4 smoke test & Gate 1 evaluator
└── tests/                             # Fast CPU pytest unit tests
```

## License

Licensed under the [Apache License 2.0](LICENSE).
