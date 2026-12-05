# `cellgemma-lusc-bench`

Independent, leakage-audited **Lung Squamous Cell Carcinoma (LUSC)** perturbation benchmark and assay-calibrated Stage 2 `ExpressionDecoder` toolkit for [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b).

See [`docs/execution-plan.md`](docs/execution-plan.md) for the complete 4-tier experimental design, leakage audit, baseline suite, and 7-week execution roadmap.

## Verified LUSC Benchmark Tiers (`configs/datasets.yaml`)

| Tier | Role | Cohorts / Accessions | Verified LUSC Scale & Audit Status |
| :--- | :--- | :--- | :--- |
| **Tier 1** | In-domain positive control | `tahoebio/Tahoe-100M` (`SW 900` / `CVCL_1731`) | 100 active high-dose (5.0 µM) drugs across 5 plates (1,188 shards); **SEEN in training** (pipeline parity & replication anchor only) |
| **Tier 2** | Unseen LUSC cell-line perturbations | 18 audited GEO studies (`GSE192870`..`GSE354489` + `GSE162676` + quarantined `GSE92742` `HCC15` L1000) | 36 verified contrasts (34 in-plan + 2 bonus unseen LUSC `HCC-95`/`RERF-LC-AI`; 23 DESeq2-ready); excludes `NCI-H226`, `GSE240468`, `GSE239585` |
| **Tier 3A** | Unseen clinical LUSC (Whole TME) | **`GSE207422`** (Hu et al., *Genome Medicine* 2023, PMID `36869384`) | BD Rhapsody whole TME: 7 LUSC scRNA (46,922 cells: 1 pre-Tx `P01`, 6 post-Tx `P03/07/09/10/13/14`, 1 cross-assay pair `P07`) + 12 pre-Tx LUSC bulk; **CONFIRMED UNSEEN** |
| **Tier 3B** | Unseen clinical LUSC (Large Immune TME + 10x Naive Baseline) | **`GSE243013`** (Liu et al., *Cell* 2025, PMID `40147443`) + **`GSE154826`** (Leader, Grout, Merad et al., *Cancer Cell* 2021, PMID `34767762`) | `GSE243013`: **151/180 clean anti-PD-1 + chemo LUSC** (742,762 CD45+ cells: 66 pCR, 24 MPR, 60 non-MPR, 1 unknown; 7 chemo-only comparator; 18 targeted excluded); paired with **`GSE154826`** (5 treatment-naive 10x 3' V2 LUSC patients, **35,679 core immune cells** — replaces `GSE148071`, which was rejected for `NSCLC_GSE148071` TISCH2 leakage, Singleron platform mismatch, 7 unidentified post-failure patients, and T/B scarcity) |
| **Tier 3C** | Empirical leakage-inflation control ($\Delta_{\text{leak}}$) | **`GSE176021`** (Caushi et al., *Nature* 2021, PMID `34290408`) | **CONFIRMED IN TRAINING SET** (`NSCLC_GSE176021_aPD1`): **4 paired LUSC** (21 tumor+normal GSMs, **138,759 CD3+ T cells**; 2 Adenosquamous and 10 LUAD excluded); used exclusively for T-cell-stratified $\Delta_{\text{leak}}$ |

## Google Colab AI Pro+ Workflow (Primary Execution Environment)

The benchmark is designed to run end-to-end under **Google Colab AI Pro+ (200 compute units/month)** at **~60–100 CUs total** (leaving 100–140 CUs headroom for reruns):

| Workload | Colab Runtime | Notes |
| :--- | :--- | :--- |
| **Tiers 1–3 + Tier 4 `bf16`/`int8`** | **L4 (24 GB VRAM, ~53 GB High-RAM)** | Full `bfloat16` `google/cellgemma-e4b` with `vLLM` prefix caching (`enable_prefix_caching=True`, `enforce_eager=True` default on 22 GiB L4) |
| **Tier 4 4-bit NF4 audit** | **T4 (15–16 GB VRAM)** | `bitsandbytes` NF4 quantization (~7.5 GB VRAM) |
| **Non-GPU data prep, CV & stats** | **Colab CPU / High-RAM CPU** (or local Mac) | GEO/Tahoe downloads, line-streamed `GSE243013` transposed MTX filtering + `GSE154826`/`GSE207422`/`GSE176021` Tier 3 prep, DESeq2/Wilcoxon, Rhaister, CMap, `ExpressionDecoder` LOSO/LOCO/LOPO CV, GSEA, bootstrap CIs, plotting |
| **Optional burst runs** | **A100 (40/80 GB, ~83 GB High-RAM)** | Fast burst sweeps when wall-clock speed matters more than CU conservation |

### Operational Guardrails

1. **Google Drive persistence:** Mount Google Drive at `/content/drive/MyDrive/cellgemma-lusc-bench/` for cached processed datasets (`data/processed/`, `tier2/`, `tier3/`) and per-prompt resumable JSONL checkpoints (`results/predictions/`).
2. **Ephemeral local SSD for model weights & large raw archives:** Set `HF_HOME=/content/hf_cache` so the 15.6 GB `google/cellgemma-e4b` checkpoint (and large raw Tier 3 archives like `GSE243013` 6.63 GiB `counts.mtx.gz`) stay on fast local Colab NVMe SSD rather than consuming Google Drive quota.
3. **Ephemeral `.env` / dual-mode secrets:** Keep `GITHUB_TOKEN` and `HF_TOKEN` in a gitignored local `.env` file and upload it only to ephemeral `/content/.env` via `colab upload` (never Google Drive, never raw `--env TOKEN=...` on shell history); in Colab Web UI, `load_colab_secrets()` falls back cleanly to Colab Secrets (`google.colab.userdata`).
4. **Resumable JSONL checkpointing:** Every runner (`vllm_runner.py`, `hf_runner.py`) commits completed `prompt_id` rows atomically (`flush` + `fsync`) and skips completed IDs on resume.
5. **Clean runtime shutdown:** Release CLI sessions via `colab stop -s <session>`; for unattended Colab Web UI runs, set `AUTO_UNASSIGN_RUNTIME=1` so `google.colab.runtime.unassign()` disconnects automatically.

## Quickstart — Google Colab CLI (`google-colab-cli >= 0.8.0`)

```bash
# One-time setup & OAuth2 login (also verifies Compute Unit balance)
uv tool install google-colab-cli
colab usage

# Week 1 smoke test (L4 GPU)
colab new -s w1 --gpu L4
colab drivemount -s w1
colab upload -s w1 .env /content/.env
colab exec -s w1 -f scripts/run_week1_smoke.py --timeout 0
colab stop -s w1

# Week 5 Tier 3 clinical LUSC prep (CPU High-RAM, 0 GPU CUs)
colab new -s t3-cpu --high-mem
colab drivemount -s t3-cpu
colab upload -s t3-cpu .env /content/.env
colab exec -s t3-cpu -f scripts/prepare_tier3_clinical.py --timeout 0
colab stop -s t3-cpu

# Week 5 Tier 3 clinical LUSC inference, calibration & T-cell-stratified Delta_leak (L4 GPU)
colab new -s t3-l4 --gpu L4
colab drivemount -s t3-l4
colab upload -s t3-l4 .env /content/.env
colab exec -s t3-l4 -f scripts/run_tier3_clinical.py --timeout 0
colab stop -s t3-l4
```

### Option B: Google Colab Web UI (Browser)

1. Add `GITHUB_TOKEN` (if repo is private) and `HF_TOKEN` in Colab's **Secrets** sidebar (`userdata`).
2. Open the target notebook in `notebooks/` (e.g. `01_week1_smoke_sw900.ipynb` through `06_tier3_clinical_lusc.ipynb`) and select the matching runtime (**CPU High-RAM** for prep/calibration or **L4 GPU High-RAM** for `vLLM` `bf16` inference).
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
│   └── execution-plan.md                  # Full Paper #3 execution plan & Colab CU budget
├── configs/
│   ├── datasets.yaml                      # Audited Tiers 1-3 accessions, 36 Tier 2 contrasts, GSE154826 baseline & exclusions
│   ├── inference.yaml                     # Exact Table M.2 preambles, sampling overrides & precision presets
│   └── decoder_cv.yaml                    # Nested LOSO/LOCO/LOPO CV & asymmetric alpha sweep config
├── src/cellgemma_lusc/
│   ├── checkpoint.py                      # Atomic resumable JSONL store, Drive/hf_cache paths & Colab unassign()
│   ├── colab_env.py                       # Unified .env + userdata secret loader, Drive mount guard & unassign toggle
│   ├── data/                              # Tahoe SW 900, Tier 2 GEO/L1000, and Tier 3 clinical scRNA loaders
│   ├── features/                          # Morgan ECFP4 drug fingerprints & UniProt/ESM-2 protein embeddings
│   ├── prompts/                           # Table M.2 prompt builder, Gemma 4 turn wrapper & Tier 2/3 prompt formatters
│   ├── inference/                         # Signed +GENE/-GENE parser, HF (bf16/int8/nf4) & prefix-cached vLLM runners
│   ├── decoder/                           # Exact ExpressionDecoder (2,619 params), pretrained sweep & LUSC calibrated decoders
│   ├── baselines/                         # Zero-Delta, Mean-Shift, Residual MLP, Rhaister & LINCS CMap baselines
│   └── evaluation/                        # Tier 1-3 metrics, GSEA, bootstrap CIs, Wilcoxon BH-FDR & Delta_leak audit
├── scripts/
│   ├── run_week1_smoke.py                 # Week 1 SW 900 Gate 1 smoke test runner (L4)
│   ├── run_tier1_sw900.py                 # Week 2 Tier 1 SW 900 100-drug dual-phase runner (CPU prep + L4 infer)
│   ├── run_tier2_geo_prep.py              # Week 2 Tier 2 external GEO + quarantined HCC15 L1000 prep (CPU High-RAM)
│   ├── run_tier2_inference.py             # Week 3 Phase A Tier 2 Stage 1 vLLM inference (L4)
│   ├── run_week3_baselines.py             # Week 3 Phase B 6-decoder sweep, B1-B5 baselines & publication stats (CPU/T4)
│   ├── run_week4_lusc_decoder.py          # Week 4 nested LOSO/LOCO LUSC Bulk ExpressionDecoder calibration (CPU)
│   ├── prepare_tier3_clinical.py          # Week 5 Phase A Tier 3 clinical prep (GSE207422/GSE243013/GSE154826/GSE176021, CPU High-RAM)
│   └── run_tier3_clinical.py              # Week 5 Phase B Tier 3 clinical inference, LOPO/cross-cohort calibration & Delta_leak (L4)
├── notebooks/
│   ├── 01_week1_smoke_sw900.ipynb         # Week 1 L4 smoke test & Gate 1 evaluator
│   ├── 02_tier1_sw900_100drugs.ipynb      # Week 2 Tier 1 SW 900 100-drug dual-phase notebook
│   ├── 03_tier2_geo_lusc_prep.ipynb       # Week 2 Tier 2 external GEO LUSC prep & Gate 2 QC (CPU High-RAM)
│   ├── 04_tier2_inference_and_baselines.ipynb  # Week 3 Tier 2 Stage 1 inference, 6-decoder sweep & B1-B5 baselines
│   ├── 05_week4_lusc_bulk_decoder.ipynb   # Week 4 nested LOSO/LOCO LUSC Bulk ExpressionDecoder calibration (CPU)
│   └── 06_tier3_clinical_lusc.ipynb       # Week 5 Tier 3 clinical LUSC & T-cell-stratified Delta_leak audit (CPU + L4)
└── tests/                                 # Fast CPU pytest unit tests
```

## License

Licensed under the [Apache License 2.0](LICENSE).
