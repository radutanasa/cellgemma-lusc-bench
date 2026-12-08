# `cellgemma-lusc-bench`

Leakage-audited **Lung Squamous Cell Carcinoma (LUSC)** perturbation benchmark and assay-calibrated Stage 2 `ExpressionDecoder` toolkit for [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b).

Documentation: [`docs/execution-plan.md`](docs/execution-plan.md) | [`docs/tier2-geo-audit.md`](docs/tier2-geo-audit.md) | [`docs/tier3-clinical-geo-audit.md`](docs/tier3-clinical-geo-audit.md)

## Benchmark Tiers & Status

| Tier | Scope & Cohorts | Status |
| :--- | :--- | :--- |
| **Tier 1** *(In-domain control)* | Tahoe-100M `SW 900` (`CVCL_1731`, **seen in training**): 100 active 5.0 µM drugs across 5 plates | **Complete — Gate 1 GO** |
| **Tier 2** *(Unseen bulk LUSC)* | 18 GEO studies (`GSE192870`–`GSE354489`, `GSE162676`, quarantined `GSE92742` `HCC15` L1000): 35 RNA-seq contrasts (`n = 31` unseen primary) + 6 pretrained decoders + baselines B1–B5 | **Complete — Gate 2 (32/35 pass), Gate 3 & B1–B5 baselines done** |
| **Tier 2 Calibration** *(LUSC bulk decoder)* | Nested LOSO & LOCO CV for the 2,619-param assay-calibrated LUSC bulk `ExpressionDecoder` + ablations | **Complete — Gate 4 PASS** |
| **Tier 3** *(Clinical LUSC scRNA-seq)* | **3A** `GSE207422` (BD Rhapsody whole TME, 7 LUSC scRNA + 12 pre-Tx bulk); **3B** `GSE243013` (151 clean anti-PD-1+chemo + 7 chemo-only LUSC) paired with untreated 10x `GSE154826` (5 LUSC, 35,679 immune cells; replaces TISCH2-leaked `GSE148071`); **3C** `GSE176021` (4 paired LUSC, CD3+ T-cell $\Delta_{\text{leak}}$ control) | **Complete — Gate 5 PASS** (`495` scored × `6` decoders = `2,970` rows) |
| **Tier 4** *(Efficiency & ablations)* | Quantization (`bf16` / TorchAO `int8` / `nf4`), T4 16 GB fit probe, repeat-$M$, exact-tokenizer & live `550` truncation ($\pm 550$ clamp), top-$K$, and prior-mode ablations | **In progress — Phase A post-hoc & T4 probe verified; re-running 14 canonical-SMILES chemical prompts for final Gate 6 closure** |

## Verified Results Summary

- **Tier 1 (`SW 900`, 100 active drugs — Gate 1 GO):** CellGemma mean Pearson $\Delta$ `0.5846` vs Mean-Shift `0.2793` (`2.09×` lift, `92/100` wins), split-half noise ceiling `0.8492`, `91.3%` Top-50 DEG directional accuracy.
- **Tier 2 (`n = 31` unseen primary bulk LUSC contrasts; Gate 2: `32/35` pass):**
  - In-domain LUSC bulk baselines outperform naive pretrained decoders: `B2_mean_shift_loso = 0.1661`, `B4_rhaister_loco = 0.1518`, `B2_mean_shift_loco = 0.1450`, `B3_residual_mlp_loso = 0.1434`.
  - Naive pretrained decoders: best `cellgemma_rpe1__replogle_depth_S12142 = 0.1051`; default `cellgemma_tahoe = 0.0243–0.0286`; cross-assay `B5_lincs_cmap = 0.0026`.
- **Tier 2 Assay-Calibrated LUSC Bulk `ExpressionDecoder` (Gate 4 PASS):**
  - `cellgemma_lusc_bulk_loso = 0.1588` (calibration slope `0.5995`, overprediction rate `0.0198`).
  - `cellgemma_lusc_bulk_loco = 0.1586` (calibration slope `0.5747`, overprediction rate `0.0216`).
  - vs `ground_truth_ranked` exposure-bias ablation `0.1243` (slope `0.3437`, overprediction `0.0750`): `+0.0345` Pearson $\Delta$ lift and `~3.8×` lower overprediction from training on Stage 1 generated ranks.
- **Tier 3 Clinical LUSC (Complete — Gate 5 PASS, `495` scored contrasts × `6` decoders = `2,970` rows, `0` NaNs; `d14557e7` dead-BatchNorm guard):**

| Decoder | Unseen $r$ (`n=491`) | Unseen `t_nk` $r$ (`n=164`) | Leaked `GSE176021` $r$ (`n=4`) | $\Delta_{\text{leak}}\ r$ `[95% CI]` | Unseen MSE | Chemo-Only $r$ |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **`tisch`** *(oh[0], zero prior)* | `+0.0483` | `+0.0083` | **`+0.3350`** | **`+0.3268`** `[+0.1858, +0.4684]` | `0.00794` | `-0.0277` |
| **`tisch_mean_global`** | `+0.0534` | `+0.0379` | **`+0.3110`** | **`+0.2730`** `[+0.1689, +0.3769]` | `0.00896` | `-0.0160` |
| **`tisch_prior_only`** | `+0.0151` | `+0.0389` | `+0.0721` | `+0.0332` `[-0.0589, +0.1244]` | `0.00862` | `-0.0067` |
| **`tahoe_mean_global`** | **`+0.0544`** | `+0.0331` | **`+0.3474`** | **`+0.3142`** `[+0.1859, +0.4428]` | `0.00780` | `-0.0083` |
| **`tahoe_prior_only`** | `+0.0474` | `+0.0368` | `+0.1266` | `+0.0898` `[+0.0529, +0.1366]` | `0.00767` | `+0.0736` |
| **`lusc_bulk`** *(cross-assay)* | `+0.0048` | `+0.0092` | `+0.0096` | `+0.0004` `[-0.0208, +0.0298]` | `0.03922` | `+0.0019` |

  - **Stage 1 memorization drives TISCH2 leakage:** Pure Stage 1 `tisch` (`+0.3268` $\Delta_{\text{leak}}$) and `tisch_mean_global` (`+0.2730`) show large, significant leakage inflation on training-seen `GSE176021` (`+0.2389` over `tisch_prior_only`), whereas `tisch_prior_only` (`+0.0332`, CI crosses zero) and cross-assay `lusc_bulk` (`+0.0004`) do not.
  - **Modest unseen non-T residual lift & cross-assay failure:** Stage 1 residuals add zero gain on unseen `t_nk` (`-0.0010` / `-0.0036` vs priors), give a modest overall unseen lift (`+0.0384` `tisch_mean_global` vs `tisch_prior_only`, led by `b_plasma` and `GSE207422` `epithelial_tumor`), and confirm bulk-calibrated `lusc_bulk` does not transfer directly to `S=1543 log1p` scRNA-seq (`MSE = 0.03922`).
  - **Guarded responder separation:** Paired `GSE176021` yields chance responder AUROC (`0.50` across all 6 decoders); unpaired shared-donor cohorts (`GSE207422`, `GSE243013_vs_GSE154826`) are guarded to `NaN` (`unpaired_shared_donor=True`, `predictions_identical` flagged).
- **Tier 4 Efficiency & Sensitivity Ablations (In Progress — Phase A & T4 Hardware Probe Verified):**
  - **Phase A Post-Hoc (`0 GPU CUs`, exact Gemma 4 `hf_tokenizer`, zero Tier 2 leakage `tahoe`):** Repeat-$M$ saturation shows $M=3$ retains `98.7%` of Tier 1 $M=5$ Pearson (`0.5771` vs `0.5846`) and `96.1%` of Tier 2 $M=5$ (`0.0315` vs `0.0339`); exact truncation at `550` tokens loses `71%–90%` of predicted genes across Tiers 1–3, while the HF Space `>=550` clamp inflates Tier 1 (`0.5328 -> 0.5965`) and Tier 3 `GSE176021` leakage (`0.3451 -> 0.4045`, $\Delta_{\text{leak}}$ `0.3347 -> 0.3944`).
  - **Tesla T4 16 GB Hardware Probe (`SM 7.5`, pinned `device_map={"": 0}`):** Both 4-bit `nf4` (`10.88` alloc / `11.21 GB` reserved, `3.74 tok/s`, `0` OOM) and TorchAO `int8` (`12.67` alloc / `12.81 GB` reserved, `3.38 tok/s`, `0` OOM) fit cleanly inside a single 16 GB T4 with finite logits.
  - **Canonical SMILES & Content-Hashed Resume Guardrails:** Enforces `rdkit>=2024.3.1` canonical SMILES everywhere with zero silent Kekulized fallback (CellGemma Best Practice #4), strict `prompt_sha256` content-addressed `--resume` (reusing all 16 unchanged Tier 3 + Tier 2 genetic/canonical prompts at `0s` GPU while regenerating only the 14 canonicalized chemical prompts), exact combinatorial $\binom{M_{\text{bf16}}}{M_q}$ matched-$M$ `bf16` evaluation, and matched-subset `live_550` verification prior to final Gate 6 closure.

## Repository Layout

```text
cellgemma-lusc-bench/
├── LICENSE
├── README.md
├── pyproject.toml
├── docs/
│   ├── execution-plan.md                        # Benchmark specification, gates & verified results
│   ├── tier2-geo-audit.md                       # Live NCBI GEO audit of all 18 Tier 2 studies
│   └── tier3-clinical-geo-audit.md              # Live GEO & TISCH2 audit of Tier 3 clinical cohorts
├── configs/
│   ├── datasets.yaml                            # Audited Tiers 1–3 cohorts, exclusions & metadata
│   ├── inference.yaml                           # Table M.2 preambles, sampling & precision configs
│   └── decoder_cv.yaml                          # Nested LOSO/LOCO CV & asymmetric alpha grid
├── src/cellgemma_lusc/
│   ├── checkpoint.py                            # Atomic JSONL store, Drive/hf_cache paths, Colab unassign
│   ├── colab_env.py                             # .env + Colab userdata secrets & Drive mount guard
│   ├── data/                                    # tahoe_sw900, geo_lusc, l1000_hcc15, gene_harmonizer, tier3_*
│   ├── features/perturbations.py                # Morgan ECFP4 drug fingerprints & UniProt/ESM-2 embeddings
│   ├── prompts/                                 # builder (strict RDKit canonical SMILES), tier2_prompts, tier3_prompts (outcome-blind + SHA-256)
│   ├── inference/                               # Signed +/-GENE parser, HF, batched HF quant (nf4/TorchAO int8) & prefix-cached vLLM runners
│   ├── decoder/                                 # ExpressionDecoder (2,619 params), pretrained sweep, lusc_bulk_decoder
│   ├── baselines/                               # B1 Zero-Delta, B2 Mean-Shift, B3 Residual MLP, B4 Rhaister, B5 LINCS CMap
│   └── evaluation/                              # Tier 1–4 metrics, cached GSEA, bootstrap CIs, Wilcoxon BH-FDR, Delta_leak, Gate 6 ablations
├── scripts/
│   ├── run_tier1_smoke.py                       # Tier 1 SW 900 Gate 1 smoke test (L4)
│   ├── run_tier1_sw900.py                       # Tier 1 SW 900 100-drug prep (CPU) + inference (L4)
│   ├── run_tier2_geo_prep.py                    # Tier 2 GEO + quarantined HCC15 L1000 prep (CPU High-RAM)
│   ├── run_tier2_inference.py                   # Tier 2 Stage 1 vLLM inference (L4)
│   ├── run_tier2_baselines.py                   # Tier 2 6-decoder sweep, B1–B5 baselines & stats (CPU)
│   ├── run_tier2_lusc_bulk_decoder.py           # Tier 2 nested LOSO/LOCO LUSC bulk decoder calibration (CPU)
│   ├── prepare_tier3_clinical.py                # Tier 3 Phase A prep, --rebuild-prompts-only & Gate 5 QC (CPU)
│   ├── run_tier3_clinical.py                    # Tier 3 Phase B vLLM inference (L4) & Phase C multi-decoder eval (CPU)
│   └── run_tier4_ablations.py                   # Tier 4 post-hoc CPU, T4 probe, batched L4 quant/sensitivity & Gate 6 eval
├── notebooks/
│   ├── 01_tier1_smoke_sw900.ipynb
│   ├── 02_tier1_sw900_100drugs.ipynb
│   ├── 03_tier2_geo_lusc_prep.ipynb
│   ├── 04_tier2_inference_and_baselines.ipynb
│   ├── 05_tier2_lusc_bulk_decoder.ipynb
│   ├── 06_tier3_clinical_lusc.ipynb
│   └── 07_tier4_ablations.ipynb
└── tests/                                       # 154 offline CPU pytest unit tests
```

## Setup & Execution

### Local Development, Lint & Tests (CPU, No Weight Download)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests scripts
pytest -q --tb=short
```

### Google Colab Workflow (AI Pro+: Web UI & `google-colab-cli`)

- **Runtime split:** Use **Colab L4 (24 GB VRAM, `bf16` vLLM, `enforce_eager=True`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, and cross-prompt batched HF `nf4`/TorchAO `int8`)** for Stage 1 generation, **T4 (16 GB)** for the fast Tier 4 hardware fit probe (`< 2 min`), and **CPU High-RAM (`0 GPU CUs`)** for all data prep, baselines, decoder CV, post-hoc Tier 4 sweeps, and evaluation.
- **Storage & secrets:** Persist processed bundles, decoders, and resumable JSONL checkpoints under `/content/drive/MyDrive/cellgemma-lusc-bench/`. Keep `HF_HOME=/content/hf_cache` on ephemeral local NVMe SSD (`0 GB` Drive for the 15.6 GB model weights). Load `GITHUB_TOKEN` and `HF_TOKEN` from ephemeral `/content/.env` (CLI via `colab upload`) or Colab Secrets (`userdata` in Web UI) — never save tokens to Drive or commit `.env`. Set `AUTO_UNASSIGN_RUNTIME=1` for unattended Web UI teardown.

**Colab CLI (`google-colab-cli >= 0.8.0`) — Tier 3 Example:**

```bash
# Phase A: CPU High-RAM prep & Gate 5 QC (0 GPU CUs; add --rebuild-prompts-only to refresh prompts without re-downloading GEO)
colab new -s t3-cpu --high-mem && colab drivemount -s t3-cpu
colab upload -s t3-cpu .env /content/.env
colab exec -s t3-cpu -c "PYTHONUNBUFFERED=1 python /content/cellgemma-lusc-bench/scripts/prepare_tier3_clinical.py --raw-dir /content/drive/MyDrive/cellgemma-lusc-bench/tier3/raw --out-dir /content/drive/MyDrive/cellgemma-lusc-bench/tier3/processed --cohorts GSE207422 GSE243013_GSE154826 GSE176021 --gse154826-mode balanced --cells-per-pseudobulk 20 --max-pseudobulks 20 --n-samples-per-contrast 5 --seed 42" --timeout 0
colab stop -s t3-cpu

# Phase B: L4 GPU outcome-blind SHA-256 deduplicated vLLM inference
colab new -s t3-l4 --gpu l4 && colab drivemount -s t3-l4
colab upload -s t3-l4 .env /content/.env
colab exec -s t3-l4 -c "VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1 python /content/cellgemma-lusc-bench/scripts/run_tier3_clinical.py --phase inference --tier3-dir /content/drive/MyDrive/cellgemma-lusc-bench/tier3/processed --out-dir /content/drive/MyDrive/cellgemma-lusc-bench/results/tier3_clinical --hf-cache-dir /content/hf_cache --max-new-tokens 8192 --temperature 0.7 --top-p 1.0 --seed 42 --resume" --timeout 0
colab runtime unassign -s t3-l4

# Phase C: CPU High-RAM 6-decoder eval & T-cell-stratified Delta_leak (0 GPU CUs; default 6 decoders: tisch, tisch_mean_global, tisch_prior_only, tahoe_mean_global, tahoe_prior_only, lusc_bulk)
colab new -s t3-eval --high-mem && colab drivemount -s t3-eval
colab upload -s t3-eval .env /content/.env
colab exec -s t3-eval -c "PYTHONUNBUFFERED=1 python /content/cellgemma-lusc-bench/scripts/run_tier3_clinical.py --phase eval --tier3-dir /content/drive/MyDrive/cellgemma-lusc-bench/tier3/processed --out-dir /content/drive/MyDrive/cellgemma-lusc-bench/results/tier3_clinical --lusc-bulk-decoder-dir /content/drive/MyDrive/cellgemma-lusc-bench/results/decoders/lusc_bulk --seed 42" --timeout 0
colab stop -s t3-eval
```

**Colab Web UI:** Open `notebooks/01`–`07` directly from GitHub (`File -> Open notebook -> GitHub -> radutanasa/cellgemma-lusc-bench`), add `HF_TOKEN` (and `GITHUB_TOKEN` if private) in Colab Secrets, select the matching runtime (CPU High-RAM vs T4 vs L4), and run the phase cells (in Notebook 06, select `RUN_PHASE` in `{"A_CPU_PREP", "A2_REBUILD_PROMPTS", "B_L4_INFERENCE", "C_CPU_EVAL", "ALL"}`; in Notebook 07, select `RUN_PHASE` in `{"A_POSTHOC_CPU", "B_T4_PROBE", "C_L4_ALL", "C_QUANT_L4", "C_SENSITIVITY_L4", "D_EVAL_CPU", "ALL"}`).

## References & License

- Model: [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)
- Clinical Tier 3 cohorts: Hu et al., *Genome Medicine* 2023 (`GSE207422`, PMID `36869384`); Liu et al., *Cell* 2025 (`GSE243013`, PMID `40147443`); Leader, Grout, Merad et al., *Cancer Cell* 2021 (`GSE154826`, PMID `34767762`); Caushi et al., *Nature* 2021 (`GSE176021`, PMID `34290408`).
- License: [Apache License 2.0](LICENSE).
