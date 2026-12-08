# Execution Plan & Benchmark Specification — Paper #3

**Working Title:** *Systematic Out-of-Distribution Benchmarking and Assay-Adapted Decoder Calibration of CellGemma for Lung Squamous Cell Carcinoma*

Companion live dataset audits: [`tier2-geo-audit.md`](./tier2-geo-audit.md) | [`tier3-clinical-geo-audit.md`](./tier3-clinical-geo-audit.md)

Every accession, file size, model weight path, decoder contract, and verification metric below is grounded directly in primary sources (Hugging Face API, NCBI GEO FTP, TISCH2 gallery, the CellGemma technical report, and verified live Colab runs across Tiers 1–4).

---

## Executive Summary & Current Status

- **Objective:** Deliver the first independent, leakage-audited, domain-specific **Lung Squamous Cell Carcinoma (LUSC)** perturbation benchmark for [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Apache 2.0), paired with an open-source **Assay-Calibrated LUSC `ExpressionDecoder` & Rank-Harmonization Toolkit** that bridges single-cell CellGemma inference to bulk RNA-seq and clinical 10x scRNA-seq without retraining the 7.73B LLM.
- **100% Computational — Google Colab AI Pro+ Primary:** Executed on **Colab L4 (24 GB VRAM, ~53 GB High-RAM)** for full `bfloat16` `vLLM` Stage 1 generation, **T4 (15–16 GB)** for Tier 4 4-bit NF4 quantization, and **Colab CPU High-RAM (`0 GPU CUs`)** for all data prep, baselines, decoder CV, GSEA, and evaluation.
- **Five Methodological Pillars:**
  1. **True Unseen-LUSC Generalization Audit (Tier 2):** Tahoe-100M profiles only one canonical LUSC line (`SW 900`, atypical *KRAS* G12V) plus adenosquamous `NCI-H596` (`Calu-1` appears only in Tahoe metadata with **0 cells** in `expression_data`). Tier 2 benchmarks **35 bulk RNA-seq contrasts** (`n = 31` unseen primary) across **7 unseen bona fide LUSC lines** (`NCI-H520`, `NCI-H1703`, `NCI-H2170`, `SK-MES-1`, `LK-2`, `Calu-1`, `HCC-15`, plus bonus `HCC-95` and `RERF-LC-AI`), spanning single drugs, drug combos, siRNA/shRNA/CRISPR/OE, and `IFNG` stimulation — including post-Jan-2025/2026 GEO studies strictly after Gemma 4's pretraining cutoff.
  2. **Assay-Adapted Bulk `ExpressionDecoder` Calibration (Tier 2 Calibration):** CellGemma Report Fig. A.10 showed asymmetric penalty $\alpha=50$ helps sparse scRNA-seq (`Tahoe`, `Norman`) but degrades dense bulk RNA-seq (`L1000`). We train leakage-free nested **LOSO** and **LOCO** LUSC bulk `ExpressionDecoder`s sweeping $\alpha \in \{1, 5, 10, 25, 50\}$ and quantifying Stage 1 exposure bias (`cellgemma_generated` vs `ground_truth_ranked`).
  3. **Empirical T-Cell-Stratified Clinical Leakage Control (Tier 3):** Directly quantifies metric inflation ($\Delta_{\text{leak}}$) on CellGemma's training-contaminated NSCLC cohort **`GSE176021`** (`NSCLC_GSE176021_aPD1`; 4 paired LUSC, 138,759 FACS-sorted CD3+ T cells) vs strictly unseen neoadjuvant chemo-immunotherapy cohorts **`GSE207422`** (Hu et al., *Genome Medicine* 2023) and **`GSE243013`** (Liu et al., *Cell* 2025; 151 clean anti-PD-1 + chemo LUSC + 7 chemo-only comparator) paired with untreated 10x primary LUSC immune cells from **`GSE154826`** (Leader, Grout, Merad et al., *Cancer Cell* 2021; replacing TISCH2-leaked `GSE148071`).
  4. **Honest Single-GPU Baseline Suite (B1–B5):** Unperturbed Control, Mean-Shift (pretrained + LOSO/LOCO), **Residual MLP** (which beat CellGemma on TISCH Cross-Study in Report Fig. A.8), **Rhaister** (ALS + diagonal ridge), and **LINCS CMap/L1000** (361 `HCC15` `LINCS2020` signatures).
  5. **Quantization, Truncation & Prompt-Sensitivity Audit (Tier 4, Complete — Gate 6 PASS):** Benchmarks `bf16` vs TorchAO `int8` vs 4-bit `nf4` (with exact combinatorial matched-$M$ `bf16` evaluation + 16 GB T4 hardware fit probe), `max_new_tokens` truncation (`550..8192`, with and without the hidden `>=550` clamp in `engine.py`, plus matched-subset live `550` verification), top-$K$ (`250, 500, 1000`), repeats $M \in \{1, 3, 5\}$, and prior modes (`unconditioned` vs `mean_global`).

### Live Verification Gate & Results Dashboard

| Stage / Gate | Status | Verified Results |
| :--- | :---: | :--- |
| **Tier 1 (`SW 900`, 100 drugs) — Gate 1** | **GO** | CellGemma mean Pearson $\Delta$ **`0.5846`** vs Mean-Shift `0.2793` (**`2.09×` lift**, **`92/100` wins**), split-half noise ceiling `0.8492`, **`91.3%`** Top-50 DEG directional accuracy. |
| **Tier 2 Data Prep — Gate 2** | **PASS** | **`35`** RNA-seq contrasts built (`32/35` Gate 2 pass; 3 documented fails: `GSE221430_HCC15_BIRC6_crispr_ko`, `GSE150300_H1703_IFNG`, `GSE292426_H1703_sapanisertib`); quarantined `GSE92742` `HCC15` L1000 (`361/361` `trt_cp`, `16/16` `ctl_vehicle`, `361/361` SMILES). |
| **Tier 2 Inference, 6-Decoder Sweep & Baselines B1–B5 — Gate 3** | **DONE** | On **`n = 31`** unseen primary bulk LUSC contrasts: in-domain LUSC bulk baselines (**`B2_mean_shift_loso = 0.1661`**, **`B4_rhaister_loco = 0.1518`**, **`B2_mean_shift_loco = 0.1450`**, **`B3_residual_mlp_loso = 0.1434`**) outperform all naive pretrained decoders (best: **`cellgemma_rpe1__replogle_depth_S12142 = 0.1051`**; default **`cellgemma_tahoe = 0.0243–0.0286`**; cross-assay **`B5_lincs_cmap = 0.0026`**). |
| **Tier 2 Bulk `ExpressionDecoder` Calibration — Gate 4** | **PASS** | Nested CV **`cellgemma_lusc_bulk_loso = 0.1588`** (slope `0.5995`, overprediction `0.0198`) and **`cellgemma_lusc_bulk_loco = 0.1586`** (slope `0.5747`, overprediction `0.0216`), vs **`ground_truth_ranked`** exposure-bias ablation **`0.1243`** (slope `0.3437`, overprediction `0.0750`) — **`+0.0345`** Pearson $\Delta$ lift and **`~3.8×`** lower overprediction. Full-Tier-2 `lusc_bulk` decoder saved on Drive (`results/decoders/lusc_bulk`). |
| **Tier 3 Clinical LUSC — Gate 5** | **PASS** | Phase A: **`507`** total contrasts (`495` scored + `12` `GSE207422` pre-Tx bulk refs; max `1543.00` norm err `0.000105`). Phase B/C (`495 × 6 = 2,970` rows, `0` NaNs): strong Stage 1 TISCH2 leakage on `GSE176021` (`tisch` $\Delta_{\text{leak}} = +0.3268$ `[+0.1858, +0.4684]`, `tisch_mean_global` $+0.2730$, `tahoe_mean_global` $+0.3142$) vs non-significant `tisch_prior_only` ($+0.0332$) and zero-leak `lusc_bulk` ($+0.0004$); best unseen $r = +0.0544$ (`tahoe_mean_global`) / $+0.0534$ (`tisch_mean_global`); paired `GSE176021` responder AUROC `0.50` across all 6 decoders (`unpaired_shared_donor` guarded to `NaN`). |
| **Tier 4 Efficiency & Ablations — Gate 6** | **PASS** | All 6 checks `true` (`9/9` quant rows × `10/10/10`, `rdkit==2026.09.3`, `0` NaNs, `0` OOMs): both TorchAO `int8` (`12.81 GB` T4, Tier 1 `0.6515`, $\Delta_{\text{matched}} = -0.0004$) and 4-bit `nf4` (`11.21 GB` T4, Tier 1 `0.6492`, $\Delta_{\text{matched}} = -0.0027$) match exact matched-$M=3$ `bf16` (`0.6519`); Tier 2 flat (`0.023–0.031`); Tier 3 `GSE176021` $\Delta_{\text{leak}}$ persists (`0.265–0.274`); $M=3$ retains `98.7%` of Tier 1 $M=5$; `live_550` confirms `>=550` clamp (`+0.0671` Tier 1, `+0.0509` Tier 3 `GSE176021`); `top_k=500` retains `96.6%` (`0.6370` vs `0.6597`); `mean_global` lifts `Dir50` `+27–37 pp` and widens $\Delta_{\text{leak}}$ (`0.3232 -> 0.4328`). |

### Tier 3 Clinical LUSC Verified 6-Decoder Results (Gate 5 PASS)

| Decoder | Unseen $r$ (`n=491`) | Unseen `t_nk` $r$ (`n=164`) | Leak `GSE176021` $r$ (`n=4`) | $\Delta_{\text{leak}}\ r$ `[95% CI]` | Sig. | $\Delta_{\text{leak}}$ `dir50` | Unseen `dir50` | Unseen MSE | Leak `t_nk` MSE | Chemo-Only $r$ |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`tisch`** *(oh[0], zero prior)* | `+0.0483` | `+0.0083` | **`+0.3350`** | **`+0.3268`** `[+0.1858, +0.4684]` | **Yes** | `+0.7440` | `0.2199` | `0.00794` | `0.00079` | `-0.0277` |
| **`tisch_mean_global`** | `+0.0534` | `+0.0379` | **`+0.3110`** | **`+0.2730`** `[+0.1689, +0.3769]` | **Yes** | `+0.2824` | `0.5722` | `0.00896` | `0.00164` | `-0.0160` |
| **`tisch_prior_only`** | `+0.0151` | `+0.0389` | `+0.0721` | `+0.0332` `[-0.0589, +0.1244]` | No | `+0.1287` | `0.5560` | `0.00862` | `0.00102` | `-0.0067` |
| **`tahoe_mean_global`** | **`+0.0544`** | `+0.0331` | **`+0.3474`** | **`+0.3142`** `[+0.1859, +0.4428]` | **Yes** | `+0.3517` | `0.5125` | `0.00780` | `0.00048` | `-0.0083` |
| **`tahoe_prior_only`** | `+0.0474` | `+0.0368` | `+0.1266` | `+0.0898` `[+0.0529, +0.1366]` | Yes | `+0.1659` | `0.4623` | `0.00767` | `0.00042` | `+0.0736` |
| **`lusc_bulk`** *(cross-assay)* | `+0.0048` | `+0.0092` | `+0.0096` | `+0.0004` `[-0.0208, +0.0298]` | No | `-0.0176` | `0.4665` | `0.03922` | `0.02258` | `+0.0019` |

- **Stage 1 Residual vs Global Prior Decomposition:** Adding Stage 1 residuals over priors (`tisch_mean_global - tisch_prior_only` / `tahoe_mean_global - tahoe_prior_only`) drives **`+0.2389` / `+0.2208`** Pearson lift on training-seen `GSE176021` (and `+0.155` / `+0.190` in `dir50`), but **`-0.0010` / `-0.0036`** on unseen `t_nk`, proving $\Delta_{\text{leak}}$ is overwhelmingly Stage 1 LLM memorization rather than global-prior shift. Overall unseen (`n = 491`), Stage 1 residuals provide a modest **`+0.0384`** lift for `tisch_mean_global` over `tisch_prior_only` (`+0.0534` vs `+0.0151`).
- **Per-Cohort & Per-Compartment Highlights:** On unseen `GSE207422` (`n = 36`), unconditioned `tisch` leads (`r = +0.0828`, `MSE = 0.00435`), with strongest unseen compartment fidelity in `epithelial_tumor` (`tisch_mean_global +0.1300`, `tisch +0.1075`) and `b_plasma` (`n = 152`: `tisch +0.0905`, `tahoe_mean_global +0.0876` vs `tisch_prior_only -0.0271`), and `myeloid` (`n = 157`: `tisch_mean_global +0.0580`). On `GSE243013_vs_GSE154826` (`n = 455`), `tahoe_mean_global` (`+0.0558`) and `tisch_mean_global` (`+0.0543`) lead, while `lusc_bulk` fails cross-assay (`r = +0.0048`, `MSE = 0.03922`).
- **Responder Separation Guard (`78` rows):** Paired `GSE176021` (`2` MPR vs `2` non-MPR) yields chance `auroc_pred_vs_obs = 0.50` across all 6 decoders (`unpaired_shared_donor = False`); unpaired shared-donor cohorts (`GSE207422` sharing single pre-Tx `P01`, `36/36`; `GSE243013_vs_GSE154826`, `36/36`) are strictly guarded to `NaN` (`unpaired_shared_donor = True`) while preserving responder/non-responder and chemo-only Pearson means.
- **Technical Findings Feeding Tier 4:**
  1. **Dead Pretrained `BatchNorm1d` Task Slots:** Live weight inspection of `google/cellgemma-e4b/decoders/{tisch,tahoe}/model.safetensors` revealed untrained zero-variance slots `oh[4..6]` (`bn0.running_mean == 0.0, running_var == 0.0`), where passing `1.0` divides by $\sqrt{10^{-5}}$ (`~316×`), inflating MSE ~460× and inverting `-GENE` signs. Enforced `validate_decoder_task_one_hot()` in `ExpressionDecoder.forward()` and `reconstruct_expression()` (`d14557e7`).
  2. **8,192-Token Truncation on Clinical Prompts:** Because `decoders/tisch` was trained on long residual lists (`bn0` mean `N_up = 2,068` + `N_dn = 5,291` $\approx 7,360$ genes), clinical cohorts hit `max_new_tokens = 8192` at **`31.1%`** (`GSE207422`), **`33.5%`** (`GSE243013_vs_GSE154826`), **`65.0%`** (`GSE176021`), and up to **`76.7%`** (`stromal`) — directly motivating Tier 4's truncation and `>=550` clamp ablation.

---

## 1. CellGemma Technical & Software Contract

### 1.1 Model Repository (`google/cellgemma-e4b`, 51 Files, 15.606 GB, Apache 2.0)

| Artifact / Path | Size | Verified Schema & Key Details |
| :--- | :---: | :--- |
| `model-0000{1..3}-of-00003.safetensors` | 15.461 GB total | Gemma 4 E4B `bfloat16` weights (`Gemma4ForCausalLM`, `gemma4_text`, 42 layers, `hidden_size=2560`, `vocab_size=282240`, `sliding_window=512`, `final_logit_softcapping=30.0`, `max_position_embeddings=131072`) |
| `generation_config.json` | 182 B | Ships `temperature=1.0, top_k=64, top_p=0.95` — **must override** to `temperature=0.7`, `top_p=1.0`, `eos_token_id=[1, convert_tokens_to_ids("<turn|>")]` |
| `tokenizer.json` / `tokenizer_config.json` | 40.63 MB / 822 B | `GemmaTokenizer`, `padding_side="left"`, 262,144 base + 19,881 uppercase HGNC protein-coding gene tokens |
| `kg_sentences.json` | 30.79 MB | **19,881 canonical uppercase HGNC genes** (STRING top-20 PPI triples). Present: `NFE2L2`, `KEAP1`, `SOX2`, `FGFR1`, `NSD3`, `GOLIM4`, `CREB3L1`, `PPM1G`, `BIRC6`, `PRMT1`, `SERPINB5`, `IFNG`, `TGFB1`, `NFYC`. Absent: aliases (`WHSC1L1`) and lncRNAs (`NFYC-AS1`). |
| `controls_sample.json` | 65.19 MB | Contains only `tahoe` (100 cells × 19,720) and `k562` (100 cells × 18,238) — **0 `SW 900` cells**; `SW 900` is streamed directly from `tahoebio/Tahoe-100M`. |
| `decoders/<name>/{config.json, model.safetensors, mean_delta_global.json}` (×13) | 12.1 KB weights + 382–681 KB JSON each | 2,619 trainable `float32` params (2,593 Linear + 26 `BatchNorm1d(13)` affine; 18 safetensors keys). Key vocabularies: `tahoe` (19,720), `tisch` (18,542), `parse` (18,330), `k562`/`rpe1` (18,238), `norman` (18,149), `l1000` (11,923). |

### 1.2 Software Stack & Inference Engine

- **Python / CUDA:** Python `>=3.11`, CUDA `12.4+`, `torch>=2.5.0`, `transformers>=5.20.0`, `accelerate>=1.2.0`, `safetensors>=0.5.0`, `huggingface-hub>=1.0.0`.
- **Fast Batched Inference (`vLLM`):** Native `Gemma4ForCausalLM` support (`vllm>=0.9.0`) with `enable_prefix_caching=True`, `enforce_eager=True` (default on 22 GiB L4), `VLLM_ENABLE_V1_MULTIPROCESSING=0`, and missing-`cutlass` `minimax_m3` warmup guard (`src/cellgemma_lusc/inference/vllm_runner.py`).
- **Fallback / Quantization:** HF `model.generate()` (`padding_side="left"`, cross-prompt `prompt_batch_size=4` on L4 with auto `4 -> 2 -> 1` OOM fallback) + `bitsandbytes>=0.45.0` (4-bit `nf4`, `bfloat16` storage with `float32` compute on T4 SM `< 8.0` and `bfloat16` on L4+) and `torchao>=0.15.0` (`Int8WeightOnlyConfig` in `bfloat16`, avoiding `LLM.int8()` FP16 overflow).
- **Bioinformatics & Eval:** `scipy`, `pandas`, `scikit-learn`, **`rdkit>=2024.3.1` (strictly required — `canonicalize_smiles()` and `require_rdkit()` fail loudly if missing, zero silent Kekulized fallback)**, `gseapy>=1.1.0` (with `GSEAPrerankCache` one-time Enrichr library resolution + exact-content NES caching), `pydeseq2>=0.4.12`, `xlrd>=2.0.1`, `openpyxl>=3.1.0`, `h5py>=3.10.0`, `fsspec`, `aiohttp`, `anndata>=0.10.0`.

### 1.3 Prompt Construction & Sampling Contract

1. **Exact Gemma 4 Turn Wrapper:** `f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"` tokenized with `add_special_tokens=False`. `VLLMCellGemmaRunner._encode_no_double_bos()` accepts both raw prompts and already-wrapped Tier 3 prompts while strictly asserting a single `<bos>` token. Never add a system prompt or `<|think|>`.
2. **Task Preambles & Prior Fields (Table M.2):**
   - `mean_global`: global prior $\bar{\Delta}_{\text{global}}$ (`Mean Global prediction: <top-1000 genes of max(0, x_ctrl + mean_delta_global)>`).
   - `mean_cell_line`: cell-line prior $\bar{\Delta}_{\text{cell}}$ (Tier 1 & Tier 4 ablation).
   - `mean_perturbation`: perturbation prior $\bar{\Delta}_{\text{pert}}$ (Tier 2 seen drugs & Tier 4 ablation).
   - `unconditioned` (`no_prior`): omits prior line (Tier 3 `tisch` & Tier 4 ablation).
3. **Modality Formatting:**
   - **Small molecules / combos:** `Drug name:` / RDKit canonical `Drug SMILES:` / `Concentration: <val> uM` (combos concatenate two blocks).
   - **Genetic KD/KO:** `Gene knockdown: {kg_sentences[SYMBOL]}`.
   - **Genetic OE/activation:** `Gene activation: {kg_sentences[SYMBOL]}`.
   - **Cytokine:** `IFNG\n{kg_sentences["IFNG"]}`.
   - **Clinical Tier 3 (`tier3_prompts.py`):** **Strictly outcome-blind by default (`include_response_in_prompt=False`)** — never embeds `pCR`/`MPR`/`non-MPR`/`NMPR` or responder labels in `prompt_text`; tags `metadata["outcome_blind"]` and `metadata["prompt_sha256"]`.
4. **Sampling:** `do_sample=True`, `temperature=0.7`, `top_p=1.0`, `max_new_tokens=8192` (untruncated), `eos_token_id=[eos, <turn|>]`, $M=5$ (Tiers 1 & 3) and $M=10$ (Tier 2).

### 1.4 `ExpressionDecoder` Architecture, Loss & Calibration

- **Architecture (2,619 trainable params):** Per generated residual gene $g$, input $z_g = [\mathbb{I}_{\text{up}}, r_g, N_{\text{up}}, N_{\text{down}}, \mathbf{e}_{\text{task}}^{(8)}, x_{\text{base},g}] \in \mathbb{R}^{13}$ (`BatchNorm1d(13)` $\to$ `3×(Linear(32)+ReLU)` $\to$ `Linear(1)`) with Eq. M.9 non-negative exponential soft-clamp ensuring $x_{\text{base},g} + \hat{\delta}_{\text{res},g} \ge 0$ (and Eq. M.4 non-negative baseline $x_{\text{base}} = \max(0, x_{\text{ctrl}} + \bar{\Delta})$).
- **Loss (Eq. M.10):** Asymmetric MSE $\mathcal{L}_{\text{recon}}(\alpha)$ weighting overpredictions ($|\hat{\delta}| > |\delta|$) by $\alpha \in \{1, 5, 10, 25, 50\}$.
- **Leakage-Free Nested CV (Tier 2 Calibration):** Strictly nested **LOSO** (excluding same study + same cell line) and **LOCO** (excluding same cell line + same study) with fold-internal $\bar{\Delta}$, inner-CV $\alpha$ selection, and zero-leakage assertions. For `ground_truth_ranked` exposure-bias ablation, training list lengths match each Stage 1 repeat's `(k_up, k_down, eff_up, eff_down)` so `bn0.running_var[2:4]` stays matched to `cellgemma_generated`.

---

## 2. Verified Dataset Catalog (Tiers 1–4)

Detailed per-accession live FTP/header audits live in [`tier2-geo-audit.md`](./tier2-geo-audit.md) and [`tier3-clinical-geo-audit.md`](./tier3-clinical-geo-audit.md); machine-readable manifests are locked in [`configs/datasets.yaml`](../configs/datasets.yaml).

### 2.1 Master Tier Summary

| Tier & Role | Cohorts / Accessions | Verified Scale & Normalization | Overlap / Quarantine Policy |
| :--- | :--- | :--- | :--- |
| **Tier 1** *(In-domain control)* | `tahoebio/Tahoe-100M` (`SW 900` / `CVCL_1731`) | 100 active 5.0 µM drugs across 5 plates (1,188 shards); strip row-0 CLS marker $\to$ $k=20$ micro-pseudobulks, $S=1{,}543$, `log1p` | **SEEN in training** (pipeline parity & replication anchor only) |
| **Tier 2** *(Unseen bulk LUSC)* | 17 bulk RNA-seq GEO studies (`GSE192870`, `GSE227899`, `GSE289045`, `GSE302469`, `GSE279133`, `GSE247512`, `GSE354489`, `GSE237935`, `GSE307172`, `GSE221430`, `GSE283955`, `GSE180712`, `GSE150300`, `GSE292426`, `GSE352065`, `GSE354488`, `GSE162676`) + quarantined `GSE92742` (`HCC15` L1000) | 35 RNA-seq contrasts (`32/35` Gate 2 pass; `n = 31` unseen primary excluding `SW 900`, `cytokine_exploratory`, and 2 bonus contrasts `HCC-95` / `RERF-LC-AI`; 23 DESeq2-ready); `GSE92742` `HCC15` (`361/361` `LINCS2020` `trt_cp`, `361/361` SMILES) via `<plate>:<well>` S3 byte-range slicing | **7 unseen LUSC lines** (plus 2 bonus); `SW 900` (`GSE162676`) excluded from unseen rollups; `GSE92742` strictly `quarantined_audit_arm=True` |
| **Tier 3A** *(Unseen clinical Whole TME)* | **`GSE207422`** (Hu et al., *Genome Medicine* 2023, PMID `36869384`) | BD Rhapsody: 7 LUSC scRNA (46,922 cells: 1 pre-Tx `P01`, 6 post-Tx `P03/07/09/10/13/14`; 36 scRNA contrasts) + 12 pre-Tx LUSC bulk refs (reference-only, skipped in GPU inference & Phase C scoring) | **CONFIRMED UNSEEN** |
| **Tier 3B** *(Unseen clinical Immune TME + 10x Naive Baseline)* | **`GSE243013`** (Liu et al., *Cell* 2025, PMID `40147443`) + **`GSE154826`** (Leader, Grout, Merad et al., *Cancer Cell* 2021, PMID `34767762`) | `GSE243013`: **151 clean anti-PD-1 + chemo LUSC** (742,762 CD45+ cells) + **7 chemo-only comparator** (33,455 cells) = 455 contrasts across `t_nk`, `b_plasma`, `myeloid`; paired with **`GSE154826`** (5 untreated 10x 3' V2 LUSC patients, 35,679 core immune cells; balanced 6-batch mode = 238 MiB). Target-sum normalized to $S=1{,}543$, `log1p`. | **CONFIRMED UNSEEN** (`GSE243013` Jan 2025 post-cutoff; `GSE154826` **not in TISCH2**; disclose LuCA Extended presence) |
| **Tier 3C** *(T-cell leakage control)* | **`GSE176021`** (Caushi et al., *Nature* 2021, PMID `34290408`) | FACS-sorted CD3+ T cells (10x 5'): **4 paired LUSC patients** (21 tumor+normal GSMs, 138,759 cells; 4 `t_nk` contrasts; 2 Adenosquamous & 10 LUAD excluded) | **CONFIRMED IN TRAINING SET** (`NSCLC_GSE176021_aPD1`); strictly isolated for T-cell-stratified $\Delta_{\text{leak}}$ |
| **Tier 4** *(Efficiency & sensitivity ablations)* | Stratified compact 30-prompt subset (`10/10/10` across Tiers 1–3, incl. all 4 `GSE176021` controls) + full Tiers 1–3 post-hoc (`100 / 31 / 495`) | Precision (`bf16` / TorchAO `int8` / `nf4` with exact $\binom{M_{\text{bf16}}}{M_q}$ matched-$M$ `bf16` ref), `max_new_tokens ∈ {550,1024,2048,4096,8192}` ($\pm 550$ clamp + matched-subset `live_550`), `top_k ∈ {250,500,1000}`, $M \in \{1,3,5\}$, prior modes (`unconditioned` vs `mean_global`) | Reuses cached Tiers 1–3 bundles (**0 GB** new downloads); strict `rdkit>=2024.3.1` canonical SMILES & `prompt_sha256` content-addressed resume |

### 2.2 Explicit Exclusions (Logged in `configs/datasets.yaml`)

- **`NCI-H226` (`CVCL_1544`)** (including 4 samples in `GSE162676`): Pleural epithelioid mesothelioma per Cellosaurus/DepMap — excluded.
- **`GSE240468`** (*NFYC-AS1* in `NCI-H520`): Antisense lncRNA absent from CellGemma's 19,881 protein-coding vocabulary — excluded.
- **`GSE239585`** (JQ1): Internal GEO metadata contradiction (Calu-3 vs Calu-1) — excluded.
- **`GSE148071`** (`NSCLC_GSE148071`): Replaced by `GSE154826` after live audit confirmed TISCH2 training overlap, Singleron GEXSCOPE platform mismatch vs 10x `GSE243013`, 7 unidentified post-failure patients, missing per-patient histology, and severe T/B-cell scarcity.
- **`GSE176021`**: Confirmed in TISCH2 training set — never mixed into unseen scores; used exclusively for T-cell-stratified $\Delta_{\text{leak}}$.

---

## 3. Baselines, Evaluation Suite & Scope Firewall

### 3.1 Single-GPU / CPU Baselines (B1–B6)

| # | Baseline | Implementation | Role |
| :-: | :--- | :--- | :--- |
| **B1** | **Zero-Delta** | $\hat{\delta} = 0$ | Lower-bound anchor (Normalized Recovery $= 0$) |
| **B2** | **Mean-Shift** | Pretrained `decoders/tahoe/mean_delta_global.json` + leakage-free LOSO & LOCO cohort means | Isolates value of CellGemma's perturbation residual |
| **B3** | **Residual MLP** | CellGemma Sec. M.3.2 / Fig. A.8 (`[x_ctrl \|\| v_pert] -> 1024 -> 1024 -> G`, AdamW, MSE) with 2,048-bit RDKit Morgan ECFP4 + ESM-2 3B protein embeddings | Strongest neural single-GPU comparator |
| **B4** | **Rhaister / Rhaister-O** | CellGemma Sec. M.3.2 two-way ALS ($Y_{c,t} \approx \mu + u_t + v_c$) + per-gene diagonal ridge & dual kernel ridge | Strongest linear comparator |
| **B5** | **LINCS CMap / L1000** | Exact name/SMILES match or top-5 Tanimoto Morgan consensus over `GSE92742` `HCC15` (`361/361` `LINCS2020` signatures + `361/361` SMILES) | Standard bulk pharmacology baseline (zero on non-chemical contrasts) |
| **B6** | **Empirical Ceiling** | Disjoint split-half correlation (Spearman-Brown corrected for scRNA; replicate split-half for bulk) | Defines Normalized Recovery $= 1.0$ upper bound |

### 3.2 Evaluation Metrics & Statistical Rigor

- **Vector & DEG Fidelity:** Pearson $\Delta$, Normalized Recovery, Top-$K$ DEG $R^2$ ($K \in \{20, 50, 100\}$), DE Spearman LFC, Top-50 & significant-DEG Directional Match, ROC-AUC, PR-AUC, Overlap@$N$ ($N \in \{50, 100, 200\}$).
- **Calibration Diagnostics:** OLS calibration slope & intercept ($\delta = a + b\hat{\delta}$), DEG MAE & RMSE, overprediction rate $\mathbb{P}(|\hat{\delta}_g| > |\delta_g|)$.
- **Pathway GSEA:** Preranked `MSigDB_Hallmark_2020` (50) and `Reactome_2022` (1,787) NES Pearson/Spearman & top-10 Jaccard via `gseapy.prerank` with `GSEAPrerankCache` (bit-for-bit identical `max_abs_NES_diff = 0.0`, one-time library fetch, exact-content NES reuse, constant-zero short-circuit).
- **Clinical Tier 3 Metrics:** Per-compartment Pearson $\Delta$, cosine similarity, Top-50 directional accuracy, MSE; strictly `t_nk`-stratified $\Delta_{\text{leak}}$ with 95% bootstrap CI across the 6-decoder suite (`tisch`, `tisch_mean_global`, `tisch_prior_only`, `tahoe_mean_global`, `tahoe_prior_only`, `lusc_bulk`); responder (`pCR`/`MPR`) vs non-responder (`NMPR`/`non-MPR`) LOO AUROC & Cohen's $d$ guarded against both identical shared-baseline predictions (`max_ptp <= 1e-12`) and unpaired shared-donor cohorts (`unpaired_shared_donor=True` $\to$ `NaN`).
- **Paired Statistics:** 10,000× percentile bootstrap 95% CIs, two-sided paired Wilcoxon signed-rank tests with Benjamini-Hochberg FDR (`p_adj`), Cliff's $\delta$, and win fractions (quarantined rows strictly excluded from unseen rollups and FDR pools).

### 3.3 Paper #3 Scope Boundary

Paper #3 is strictly a **computational benchmark, leakage audit, and open decoder-calibration study** on public retrospective datasets (`SW 900`, 18 Tier 2 GEO studies, Tier 3 clinical `GSE207422`, `GSE243013`, `GSE154826`, `GSE176021`). Prospective therapeutic discovery, healthy-lung selectivity screens (`HLCA`), and wet-lab validation remain strictly out of scope for this repository.

---

## 4. Compute Architecture, Operational Guardrails & Repository Map

### 4.1 Runtime & Storage Split (Google Colab AI Pro+)

- **Colab L4 (24 GB VRAM, ~53 GB High-RAM):** Full `bf16` `vLLM` Stage 1 generation (`enable_prefix_caching=True`, `enforce_eager=True`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`).
- **Colab T4 (15–16 GB VRAM):** Fast `< 2 min` Tier 4 hardware fit & throughput probe (`nf4` `11.21 GB` / `3.74 tok/s`, TorchAO `int8` `12.81 GB` / `3.38 tok/s`, pinned `device_map={"": 0}`, `0` OOM).
- **Colab CPU High-RAM (`0 GPU CUs`):** All data prep, line-streamed `GSE243013` transposed MTX filtering, DESeq2/moderated-t DE, baselines B1–B5, nested LOSO/LOCO `ExpressionDecoder` CV, GSEA, bootstrap stats, Tier 3 Phase C multi-decoder evaluation, and Tier 4 post-hoc & Gate 6 aggregation.
- **Storage & Secret Hygiene:** Persist processed bundles, trained decoders, and atomic JSONL checkpoints under `/content/drive/MyDrive/cellgemma-lusc-bench/`. Keep `HF_HOME=/content/hf_cache` on ephemeral local SSD (`0 GB` Drive for the 15.6 GB weights). Supply `GITHUB_TOKEN` / `HF_TOKEN` via ephemeral `/content/.env` (`colab upload`) or Colab Secrets (`userdata`) — never commit `.env` or copy tokens to Drive.

### 4.2 Repository Layout

```text
cellgemma-lusc-bench/
├── LICENSE
├── README.md
├── pyproject.toml
├── docs/
│   ├── execution-plan.md                        # This benchmark specification & status tracker
│   ├── tier2-geo-audit.md                       # Live NCBI GEO audit of all 18 Tier 2 studies
│   └── tier3-clinical-geo-audit.md              # Live GEO & TISCH2 audit of Tier 3 clinical cohorts
├── configs/
│   ├── datasets.yaml                            # Audited Tiers 1–3 cohorts, exclusions & metadata
│   ├── inference.yaml                           # Table M.2 preambles, sampling & precision presets
│   └── decoder_cv.yaml                          # Nested LOSO/LOCO CV & asymmetric alpha grid
├── src/cellgemma_lusc/
│   ├── checkpoint.py                            # Atomic JSONL store, Drive/hf_cache paths, Colab unassign
│   ├── colab_env.py                             # .env + Colab userdata secrets & Drive mount guard
│   ├── data/                                    # tahoe_sw900, gene_harmonizer, geo_lusc, l1000_hcc15, tier3_{common,clinical,gse207422_gse176021,gse243013_gse154826}
│   ├── features/perturbations.py                # RDKit Morgan ECFP4 fingerprints & UniProt/ESM-2 embeddings
│   ├── prompts/                                 # builder (strict RDKit canonical SMILES, normalize_prior_mode), tier2_prompts, tier3_prompts (outcome-blind + SHA-256)
│   ├── inference/                               # parser, hf_runner, hf_quant_runner (batched nf4/TorchAO int8 + SHA-256 resume), vllm_runner (L4 cutlass guard, SHA-256 resume)
│   ├── decoder/                                 # expression_decoder (2,619 params), pretrained_sweep, lusc_bulk_decoder
│   ├── baselines/                               # cv_splits, mean_shift, residual_mlp, rhaister, lincs_cmap
│   ├── evaluation/                              # metrics, benchmark_eval (GSEAPrerankCache), tier3_clinical_eval, tier4_ablations (matched-M bf16 & strict Gate 6)
│   └── visualization/                           # style (Okabe-Ito), loader (Drive/local), figures (1-5), tables (1-3 CSV/MD/LaTeX)
├── scripts/
│   ├── run_tier1_smoke.py                       # Tier 1 SW 900 Gate 1 smoke test (L4)
│   ├── run_tier1_sw900.py                       # Tier 1 SW 900 100-drug prep (CPU) + inference (L4)
│   ├── run_tier2_geo_prep.py                    # Tier 2 GEO + quarantined HCC15 L1000 prep (CPU High-RAM)
│   ├── run_tier2_inference.py                   # Tier 2 Stage 1 vLLM inference (L4)
│   ├── run_tier2_baselines.py                   # Tier 2 6-decoder sweep, B1–B5 baselines & stats (CPU)
│   ├── run_tier2_lusc_bulk_decoder.py           # Tier 2 nested LOSO/LOCO LUSC bulk decoder calibration (CPU)
│   ├── prepare_tier3_clinical.py                # Tier 3 Phase A prep, --rebuild-prompts-only & Gate 5 QC (CPU)
│   ├── run_tier3_clinical.py                    # Tier 3 Phase B vLLM inference (L4) & Phase C multi-decoder eval (CPU)
│   ├── run_tier4_ablations.py                   # Tier 4 post-hoc CPU, T4 probe, batched L4 quant/sensitivity & Gate 6 eval
│   └── generate_paper_figures_and_tables.py     # Deterministic Figures 1–5 (300 DPI PNG/PDF/SVG) & Tables 1–3 (CSV/MD/LaTeX)
├── notebooks/
│   ├── 01_tier1_smoke_sw900.ipynb               # Tier 1 smoke test & Gate 1
│   ├── 02_tier1_sw900_100drugs.ipynb            # Tier 1 100-drug prep & inference
│   ├── 03_tier2_geo_lusc_prep.ipynb             # Tier 2 GEO + HCC15 L1000 prep & Gate 2 QC
│   ├── 04_tier2_inference_and_baselines.ipynb   # Tier 2 inference, 6-decoder sweep & B1–B5 baselines
│   ├── 05_tier2_lusc_bulk_decoder.ipynb         # Tier 2 bulk ExpressionDecoder nested LOSO/LOCO CV & Gate 4
│   ├── 06_tier3_clinical_lusc.ipynb             # Tier 3 clinical prep, A2 prompt rebuild, L4 inference & CPU eval
│   ├── 07_tier4_ablations.ipynb                 # Tier 4 post-hoc CPU, T4 probe, batched L4 quant/sensitivity & Gate 6 eval
│   └── 08_paper_figures_and_tables.ipynb        # CPU High-RAM generator for Figures 1–5, Tables 1–3 & zip archive
└── tests/                                       # 159 offline CPU pytest unit tests (incl. AST/F821, RDKit SMILES, SHA-256 resume, dead-slot & viz checks)
```

---

## 5. Tier-by-Tier Verification Gates & Planned Deliverables

### Verification Gates (Gates 1–6)

| Gate | Stage | Verification Criteria | Current Outcome |
| :---: | :--- | :--- | :---: |
| **Gate 1** | **Tier 1 (`SW 900`)** | `vLLM` vs HF parity $\le 0.015$, CellGemma beats Mean-Shift on $\ge 80\%$ of active drugs, zero double-`<bos>` bugs, L4 throughput verified. | **GO** (`0.5846` vs `0.2793`, `92/100` wins) |
| **Gate 2** | **Tier 2 Data Hygiene** | Replicate QC & DEG counts logged across 35 RNA-seq contrasts, zero excluded lines (`NCI-H226`/`GSE240468`/`GSE239585`), `GSE92742` `HCC15` quarantined with 361/361 `LINCS2020` signatures. | **PASS** (`32/35` pass; 3 weak/n=1 documented) |
| **Gate 3** | **Tier 2 Baselines & Sweep** | All 6 pretrained decoders + B1–B5 evaluated leakage-free under LOSO & LOCO; non-degenerate `B5_lincs_cmap`; atomic Drive CSVs & paired stats. | **DONE** (`n = 31` unseen primary) |
| **Gate 4** | **Tier 2 Bulk Calibration** | Strict nested LOSO/LOCO LUSC bulk `ExpressionDecoder` improves calibration criteria over best naive pretrained decoder without degrading Pearson $\Delta$; zero leakage assertions pass; full-Tier-2 safetensors exported. | **PASS** (`0.1588` LOSO / `0.1586` LOCO vs `0.1051` best naive) |
| **Gate 5** | **Tier 3 Clinical & $\Delta_{\text{leak}}$** | Phase A: exact `1543.00` normalization error `< 1e-2`, `GSE154826` non-TISCH2 baseline, `GSE176021` `t_nk` leakage arm present. Phase B/C: outcome-blind SHA-256 deduplicated L4 inference + 6-decoder CPU eval (`tisch`, `tisch_mean_global`, `tisch_prior_only`, `tahoe_mean_global`, `tahoe_prior_only`, `lusc_bulk`), dead-slot guard, T-cell-stratified $\Delta_{\text{leak}}$ 95% CI, and unpaired-donor/zero-variance responder AUROC guards. | **PASS** (`2,970` rows, `0` NaNs; `tisch` $\Delta_{\text{leak}} = +0.3268$ vs `tisch_prior_only` $+0.0332$) |
| **Gate 6** | **Tier 4 Ablations & Release** | Full `9/9` quantization rows (`bf16`/TorchAO `int8`/`nf4` × Tiers 1–3, `10/10/10` canonical-SMILES prompts, exact matched-$M$ `bf16`), T4 16 GB fit probe, truncation (`550..8192` $\pm 550$ clamp + matched-subset `live_550`), top-$K$ (`250, 500, 1000`), repeat $M$, and prior ablations complete; deterministic figure/table regeneration; GitHub + Hugging Face `cellgemma-lusc-decoders` + Zenodo archive ready for preprint/submission. | **PASS** *(Tier 1 `int8` `-0.0004`, `nf4` `-0.0027` vs matched `bf16`; T4 `12.81`/`11.21 GB`; `0` NaNs/OOMs)* |

### Planned Main Figures (5) & Tables (3)

- **Figure 1 — Study Design, LUSC Domain Gap & Leakage Map:** Two-stage CellGemma architecture, Tahoe-100M lineage gap (`SW 900` vs unseen LUSC lines), 4-tier benchmark schematic, and training-overlap/exclusion map (`SW 900`, `HCC15`, `GSE148071`, `GSE176021` vs post-2025 studies).
- **Figure 2 — Tier 1 (`SW 900`) & Tier 2 (Unseen Bulk LUSC) Benchmark:** Paired comparisons across CellGemma (raw + calibrated) vs B1–B5 baselines stratified by chemical, genetic KD/KO, genetic OE, xenograft, and cytokine; PR-AUC/ROC-AUC trade-offs; representative LUSC DEG heatmaps.
- **Figure 3 — Assay-Adapted LUSC Bulk `ExpressionDecoder` Calibration:** Calibration slope/MAE vs naive pretrained decoders, asymmetric $\alpha \in \{1, 5, 10, 25, 50\}$ sweep, exposure-bias ablation (`cellgemma_generated` vs `ground_truth_ranked`), and LOSO/LOCO generalization.
- **Figure 4 — Tier 3 Clinical LUSC Therapy Shifts & T-Cell-Stratified $\Delta_{\text{leak}}$:** Seen `GSE176021` (4 paired LUSC CD3+) vs unseen `GSE207422` and `GSE243013`+`GSE154826` T/NK compartments across the 6-decoder suite (`tisch`, `tisch_mean_global`, `tisch_prior_only`, `tahoe_mean_global`, `tahoe_prior_only`, `lusc_bulk`), Stage 1 residual vs prior decomposition, chemo-only comparator, and guarded responder stratification.
- **Figure 5 — Tier 4 Deployment Guidelines:** `bf16` vs `int8` vs `nf4` accuracy-VRAM Pareto curve, `max_new_tokens` truncation ($\pm 550$ clamp), repeat count $M$, top-$K$, and prior-mode ablations.
- **Tables 1–3:** (1) Verified LUSC Benchmark Catalog (Tiers 1–3); (2) Full Quantitative Performance Matrix with 95% bootstrap CIs & Wilcoxon BH-FDR $p_{\text{adj}}$; (3) Hardware/Quantization Deployment Guide.

### Open-Science Release & Target Venues

- **Release artifacts:** Apache 2.0 GitHub repo (`cellgemma-lusc-bench`), Hugging Face calibrated decoders (`lusc_bulk` / clinical `ExpressionDecoder` safetensors), and Zenodo archive of raw Stage 1 JSONL logs + processed open-access tables.
- **Target journals:** *Briefings in Bioinformatics* (1st choice — benchmark + practical calibration/deployment guide), *Genome Biology* (Method / Short Report), *PLOS Computational Biology*, *Bioinformatics*.
