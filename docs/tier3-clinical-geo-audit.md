# Tier 3 Clinical LUSC Single-Cell Studies: Live NCBI GEO / FTP Audit

- **Audit date:** 2026-12-04 (GMT) | **Plan:** [`execution-plan.md`](./execution-plan.md) | **Pipeline outcome:** **Gate 5 PASS** (`507` contrasts built / `495` scored × `6` decoders = `2,970` rows, max `1543.00` norm err `0.000105`; verified at `d14557e7`)
- **Scope:** All **4** planned Tier 3 clinical LUSC single-cell studies (`GSE207422`, `GSE243013`, `GSE148071`, `GSE176021`), **plus** live audit of 10x treatment-naive LUSC immune baseline replacements (`GSE154826`, `LuCA`, `GSE194070`, and 8 screened post-2021 GEO cohorts) and live TISCH2 NSCLC overlap verification.
- **Verdict:** **0 `verified`**, **4 `caveat`**, **0 `needs_replacement`** among the original 4 studies (every accession and supplementary file is live HTTP 200 with `Accept-Ranges: bytes`; **0/4** have NCBI GRCh38 bulk-style counts). **Key Replacement Decision (§5):** Replace `GSE148071` (live-confirmed **IN TISCH2** as `NSCLC_GSE148071`, Singleron GEXSCOPE, 7 unidentified post-failure patients, sparse T/B cells) with **`GSE154826` (Leader, Grout, Merad et al., *Cancer Cell* 2021 — CONFIRMED NOT IN TISCH2, 10x 3' V2, 100% treatment-naive, 5 LUSC patients, 35,679 annotated immune cells)** as the primary untreated 10x LUSC immune baseline paired with `GSE243013`.
- **NCBI Download Rule (Verified Live):** Always fetch from `https://ftp.ncbi.nlm.nih.gov/geo/series/...` or per-sample `https://ftp.ncbi.nlm.nih.gov/geo/samples/{prefix}/{GSM}/suppl/...` with a non-browser `User-Agent` (never `Mozilla/5.0` against `www.ncbi.nlm.nih.gov/geo/download/`, which triggers Google Cloud Armor reCAPTCHA). Per-GSM FTP downloads are verified HTTP 200 for `GSE176021`, slashing download size from **4.05 GiB → 791.8 MB**.

---

## 1. Master Comparison Table (Original 4 Tier 3 Studies)

| GSE | Tier Role | Verdict | Platform & Cell Scope | Total GSMs → LUSC GSMs (Patients) | Pre / Post / Paired LUSC | Author Cell Annotations on GEO | Primary Matrix Scale & Genes (`tisch` Overlap / 18,542) | Overlap Status | Colab Download → Peak RAM |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **`GSE207422`** | Tier 3A: Unseen Whole-TME Neoadjuvant Chemo-IO | **`caveat`** | **BD Rhapsody** (Whole TME: malignant + immune + stroma) + Bulk RNA-seq | 39 total → **7 LUSC scRNA** (46,922 / 92,330 cells) + **12 LUSC bulk** (all pre-Tx) | scRNA: **1 pre** (`P01`) vs **6 post** (0 paired); **1 cross-assay pair** (`P07`) | **No** (sample XLSX only; must cluster/annotate) | Raw integer UMIs, dense TSV.gz; 24,292 HGNC (**15,199 / 82.0%**) | **CONFIRMED UNSEEN** | 180.9 MB → **2.5 GB** (streaming CSR) |
| **`GSE243013`** | Tier 3B: Unseen Large Post-Tx Immune Atlas | **`caveat`** | **10x Chromium** (**CD45+ immune only**; ZERO malignant epithelium) | 243 total → **180 LUSC** (918,064 / 1,254,749 cells); **151 clean anti-PD-1+chemo** (742,762 cells) | **0 pre** / **180 post** (0 paired; needs external untreated baseline) | **Yes** (`major_cell_type` [3] + `sub_cell_type` [51] in `metadata.csv.gz`) | Raw integer UMIs formatted as `%.7e` floats, **TRANSPOSED (`cells × genes`)** MTX (2.01B nnz); 31,831 HGNC (**18,113 / 97.7%**) | **CONFIRMED UNSEEN** (Jan 2025) | 6.68 GiB (skip RAW.tar) → **4–8 GB** (line-streamed; `mmread()` OOMs at 65–90 GB!) |
| **`GSE148071`** | Tier 3B Baseline *(Replaced by `GSE154826`)* | **`caveat`** | **Singleron GEXSCOPE** (Whole TME; 71% cancer, sparse T/B) | 42 total → **18 pathology LUSC** (22 scRNA-reclassified; **missing per-patient labels in GEO & paper!**) | Paper Table S1: **35 pre-Tx, 7 post-failure** (2 TKI, 3 IO, 2 chemo — **patient IDs unpublished!**) | **No** (aggregate per-patient counts in MOESM3 only) | Raw integer UMIs, R shifted-header TSV.gz; 29,527 genes (HGNC + 243 ENSG; **16,383 / 88.4%**) | **IN TISCH2** (`NSCLC_GSE148071`) + LuCA Core (CELLxGENE) | 171.8 MB → **1.5 GB** |
| **`GSE176021`** | Tier 3C: CellGemma Leakage-Inflation Control (`NSCLC_GSE176021_aPD1`) | **`caveat`** | **10x 5' V(D)J + DGE** (**FACS-sorted CD3+ T cells ONLY**; ZERO tumor/B/myeloid) | 110 total (16 pts) → **4 LUSC** (39 GSMs; **21 tumor+normal GSMs** = 138,759 post-QC CD3+ cells), **2 Adenosquamous**, **10 LUAD** | **4/4 LUSC paired** post-nivo tumor TILs vs adjacent normal lung (0 pre-Tx) | **Yes** (double-gzipped `CD3`/`CD8_annotations.rds.gz`: 560,916 CD3+ across 15 T subtypes) | Raw integer UMIs, 10x CellRanger v3.1.0; 33,538 features (33,514 unique HGNC, **24 dup HGNC**; **18,274 / 98.6%**) | **CONFIRMED IN TRAINING SET** (Table A.1) | **791.8 MB** (21 LUSC GSMs via direct FTP; skip 4.05 GiB tar) → **4–6 GB** |

---

## 2. Critical Pipeline Traps Caught Live (Top 10)

1. **`GSE243013` Guaranteed OOM + Transposed MatrixMarket Trap:** `GSE243013_NSCLC_immune_scRNA_counts.mtx.gz` (7.123 GB compressed) has header `%%MatrixMarket matrix coordinate real general` and dimensions **`1254749 31831 2010550708`** (**`cells × genes`**, transposed vs standard 10x `genes × cells`!) with **2.01 billion non-zero entries** (~45 GB uncompressed ASCII). Calling `scipy.io.mmread()` consumes ~65–90 GB peak RAM and **will OOM Colab High-RAM (51 GB)**. Stream `gzip` line-by-line instead, filtering rows in O(1) to the 151 clean LUSC patients (plus 7 chemo-only) for **4–8 GB RAM**.
2. **`GSE243013` Regimen Heterogeneity, CamelCase Columns & `'unknowm'` Typo Trap:** Live `metadata.csv.gz` uses camelCase `sampleID` / `cellID` and `anti-PD1_therapy`, and `genes.csv.gz` uses `geneSymbol`. Of the 180 post-treatment LUSC patients, **only 151 (742,762 cells)** received clean **`anti-PD-1 + chemotherapy`**. The other 29 include **7 chemotherapy-only (`anti-PD1_therapy == "No"`)**, **18 anti-PD-1 + targeted therapy without chemo (16 Apatinib, 2 Bevacizumab)**, **2 anti-PD-1 + chemo + Endostar**, **1 blinded `Nivolumab/Placebo`**, and **1 anti-PD-1 monotherapy**. Six metadata columns spell unknown as **`"unknowm"`** (with an `m`). Also skip `GSE243013_RAW.tar` (541.5 MB) — it holds **only TCR-seq (`*_TCR.tar.gz`)**.
3. **`GSE148071` Missing Histology, Unidentified Post-Failure Patients, Platform Mismatch & T-Cell Scarcity:** GEO SOFT has **only `age` and `gender`**, Table S1 reveals **7 of 42 patients were biopsied AFTER failing systemic therapy** (IDs unpublished), the assay is **Singleron GEXSCOPE** (not 10x Chromium), it is **IN TISCH2** (`NSCLC_GSE148071`), and its 21 marker-inferred LUSC tumors have only **2,638 T cells total (median 41/patient)** and **2,320 B cells**. Replaced by **`GSE154826`**.
4. **`GSE176021` CD3+ T-Cell-Only Scope Constrains $\Delta_{\text{leak}}$:** FACS sorting (`BV421 anti-CD3 clone SK7`) restricted `GSE176021` strictly to **T lymphocytes** (560,916 CD3+ cells; zero malignant, B, or myeloid cells), comparing post-nivolumab tumor TILs vs adjacent normal lung T cells. Therefore, an apples-to-apples $\Delta_{\text{leak}}$ comparison against unseen `GSE207422` and `GSE243013` **must be stratified to the T-cell (`t_nk`) compartment**.
5. **`GSE176021` macOS AppleDouble `._*` Ghost Files:** Sample `.tar.gz` archives contain 178-byte macOS AppleDouble files (`._features.tsv.gz`, `._barcodes.tsv.gz`, `._matrix.mtx.gz`, magic `\x00\x05\x16\x07`) that crash gzip/Scanpy readers unless `basename.startswith("._")` and AppleDouble magic headers are skipped.
6. **`GSE176021` Three Misnamed VDJ Archives:** Inside `GSE176021_RAW.tar`, 3 VDJ tarballs use `.vdt.`/`.tdj.` typos instead of `.vdj.tar.gz`. Exclude any file matching `(\.vdj\.|\.vdt\.|\.tdj\.)`.
7. **`GSE176021` Double-Gzipped `.rds.gz` + Barcode Naming Mismatch + 24 Duplicate HGNC Symbols:** Both `GSE176021_CD3_annotations.rds.gz` and `CD8_annotations.rds.gz` are **double-gzipped** (`gzip.decompress` twice). `features.tsv.gz` has **24 duplicate HGNC gene symbols** (`RGS5`, `SOD2`, `IGF2`, `TBCE`, `MATR3`, etc.) summed before alignment.
8. **`GSE176021` Histology Count Correction:** Missing from GEO SOFT and RDS; live verification of Caushi et al. *Nature* 2021 Supplementary Table 1 (`41586_2021_3752_MOESM8_ESM.xlsx`) establishes **4 LUSC** (`MD01-005`, `MD043-006`, `MD043-008`, `NY016-007` — all 4 paired tumor + normal), **2 Adenosquamous** (`MD01-004`, `NY016-025`), and **10 LUAD**.
9. **`GSE207422` No Author Cell Annotations + $n=1$ Pre-Tx T/B Bottleneck + XLSX Footer Trap:** Live markers confirm **whole TME**, with **zero cell-type annotation file on GEO**. The sole pre-treatment LUSC sample (`P01` / `BD_immune01`, 4,741 cells) has only **238 `CD3D+`** and **66 `MS4A1+`** cells, while post-Tx `P13` and `P14` have almost no residual squamous epithelium (`KRT5+`=16 and 10). Both metadata `.xlsx` files have **4 trailing legend rows** (`RECIST:`, `MPR:`, `NMPR:`, `pCR:`), bulk XLSX misspells Camrelizumab as `"Cremlizumab"`, and the publication venue is ***Genome Medicine* (2023, PMID 36869384)**.
10. **`GSE154826` Schema & Prefixed Tarball Traps:** Merad GitHub `cell_metadata.csv` has only `["cell_ID", "sample_ID", "cluster_ID"]` (no `amp_batch_ID`, no `lineage`), joining `cluster_ID` $\leftrightarrow$ `annots_list.csv`'s `cluster` (`lineage` values include `B&plasma` and `pDC`), and GEO tarballs contain prefixed filenames (e.g. `6_patient_377-tumor_377_barcodes.tsv`) with 737,280 unfiltered droplets and CITE-seq `Custom` rows. All handled in `src/cellgemma_lusc/data/tier3_gse243013_gse154826.py`.

---

## 3. Per-Study Live Audit Dossiers

### 3.1 `GSE207422` — Hu et al., *Genome Medicine* (2023), PMID `36869384` — Verdict: **`caveat`**

- **FTP Base:** `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE207nnn/GSE207422/` (`Public on Mar 21 2023`, `GPL24676`, **BD Rhapsody** scRNA-seq + Bulk RNA-seq).

| File | Exact Bytes | Size (MiB) | Format / Notes |
| :--- | ---: | ---: | :--- |
| `GSE207422_NSCLC_scRNAseq_UMI_matrix.txt.gz` | 184,001,817 | 175.478 | Dense TSV.gz (`24,292 genes × 92,330 cells`), pure raw integer UMIs, HGNC symbols (0 ENSG, 37 `MT-`), 0 dup barcodes |
| `GSE207422_NSCLC_bulk_RNAseq_log2TPM.txt.gz` | 5,629,640 | 5.369 | Dense TSV.gz (`58,387 genes × 24 samples`), `log2(TPM+1)` floats (`0.000–10.856`), HGNC symbols |
| `GSE207422_NSCLC_bulk_RNAseq_metadata.xlsx` | 12,056 | 0.011 | 24 bulk samples + **4 footer legend rows** (`"Cremlizumab"` typo) |
| `GSE207422_NSCLC_scRNAseq_metadata.xlsx` | 11,323 | 0.011 | 15 scRNA samples + **4 footer legend rows** (sample-level only; **NO cell-level annotations**) |

#### Verified LUSC scRNA-seq Cohort (`pathologic_sub == "Squamous"`, 7 GSMs, 46,922 / 92,330 cells)

| GSM | Sample ID | Patient | Timing | Stage | Regimen | GEO Response (Resid.) | Total Cells | `EPCAM+` | `KRT5+` | `TP63+` | `PTPRC+` | `CD3D+` | `CD68+` | `MS4A1+` |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GSM6287372` | `BD_immune01` | `P01` | **Pre-Tx biopsy** | IIIA | Toripalimab + Carbo/Docetaxel | `NE`* (`NMPR` 0.90 in Table S1D) | 4,741 | 657 | 2,088 | 532 | 3,610 | **238** | 724 | **66** |
| `GSM6287374` | `BD_immune03` | `P03` | Post-Tx surgery | IIIA | Toripalimab + Carbo/Gem | `MPR` (0.05) | 9,259 | 1,121 | 2,298 | 1,137 | 6,809 | 3,558 | 210 | 1,065 |
| `GSM6287378` | `BD_immune07` | `P07`† | Post-Tx surgery | IIIA | Toripalimab + Carbo/Gem | `NMPR` (0.90) | 9,131 | 5,488 | 5,432 | 4,567 | 2,986 | 404 | 551 | 79 |
| `GSM6287380` | `BD_immune09` | `P09` | Post-Tx surgery | IIIA | Sintilimab + Carbo/Gem | `NMPR` (0.95) | 4,849 | 271 | 193 | 288 | 4,124 | 2,488 | 357 | 238 |
| `GSM6287381` | `BD_immune10` | `P10` | Post-Tx surgery | IIIA | Sintilimab + Carbo/Gem | `NMPR` (0.70) | 6,643 | 244 | 886 | 202 | 5,505 | 2,782 | 480 | 241 |
| `GSM6287384` | `BD_immune13` | `P13` | Post-Tx surgery | IIIA | Sintilimab + Carbo/Gem | `NMPR` (0.40) | 6,753 | **51** | **16** | **12** | 6,406 | 958 | 1,783 | 179 |
| `GSM6287385` | `BD_immune14` | `P14` | Post-Tx surgery | IIIA | Sintilimab + Carbo/Gem | `MPR` (0.01) | 5,546 | 212 | **10** | **22** | 4,827 | 1,423 | 250 | 2,115 |

*Notes:* †`P07` is cross-assay paired (`GSM6287388` pre-Tx bulk `R20028573LR01` + `GSM6287378` post-Tx scRNA `BD_immune07`). Bulk RNA-seq: **12 LUSC** pre-Tx biopsies (`P07, P16, P18, P19, P21–P23, P27, P28, P33–P35`). `15,199 / 18,542` (82.0%) overlap with CellGemma `tisch` decoder.

---

### 3.2 `GSE243013` — Liu et al., *Cell* (May 2025), PMID `40147443` — Verdict: **`caveat`**

- **FTP Base:** `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243013/` (`Public on Jan 28 2025`, `GPL24676`, **10x Chromium CD45+ immune scRNA + scTCR**).

| File | Exact Bytes | Size (MiB) | Format / Ingestion Action |
| :--- | ---: | ---: | :--- |
| `GSE243013_NSCLC_immune_scRNA_counts.mtx.gz` | 7,123,039,063 | 6,793.059 | **PRIMARY EXPRESSION:** `%%MatrixMarket matrix coordinate real general`, **`1254749 × 31831`** (`cells × genes` **TRANSPOSED**), `2,010,550,708 nnz`, exact integers printed as `%.7e` |
| `GSE243013_NSCLC_immune_scRNA_metadata.csv.gz` | 40,701,210 | 38.816 | **PRIMARY METADATA:** 1,254,749 rows × 23 cols (`sampleID`, `cellID`, `cancer_type`, `anti-PD1_therapy`, `chemotherapy`, `targeted_therapy`, `pathological_response`, `major_cell_type`, `sub_cell_type`) |
| `GSE243013_barcodes.csv.gz` | 6,726,478 | 6.415 | 1,254,749 unique barcodes (`P266-ACACCAAAGGCACATG-1`) |
| `GSE243013_genes.csv.gz` | 114,223 | 0.109 | 31,831 unique HGNC symbols (`geneSymbol`); **18,113 / 18,542 (97.7%)** overlap with `tisch` decoder |
| `GSE243013_RAW.tar` | 541,511,680 | 516.426 | **SKIP!** TCR-seq (`*_TCR.tar.gz`) only |

#### Exact LUSC Regimen × Pathological Response Breakdown (`cancer_type == "LUSC"`, 180 / 243 patients, 918,064 / 1,254,749 cells)

| Regimen Stratum | LUSC Patients | LUSC Cells | `pCR` (pts / cells) | `MPR` (pts / cells) | `non-MPR` (pts / cells) | `unknowm` (pts / cells) | Disposition |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :--- |
| **`anti-PD-1 + chemotherapy`** *(clean primary)* | **151** | **742,762** | 66 / 372,795 | 24 / 120,639 | 60 / 247,739 | 1 / 1,589 | **PRIMARY Tier 3B COHORT** |
| `anti-PD-1 + targeted` (no chemo: 16 Apatinib, 2 Bev) | 18 | 116,196 | 4 / 26,836 | 7 / 49,804 | 7 / 39,556 | — | Excluded from primary |
| `chemotherapy only` (`anti-PD1_therapy == "No"`) | 7 | 33,455 | 2 / 11,910 | 3 / 13,668 | 2 / 7,877 | — | **Chemo-only comparator** |
| `anti-PD-1 + chemo + targeted` (Endostar) | 2 | 14,321 | 1 / 5,989 | — | 1 / 8,332 | — | Excluded from primary |
| `Nivolumab/Placebo` (blinded trial) | 1 | 5,594 | 1 / 5,594 | — | — | — | **Excluded** |
| `anti-PD-1 monotherapy` (no chemo) | 1 | 5,736 | — | 1 / 5,736 | — | — | Excluded from primary |
| **Total LUSC** *(vs 63 LUAD = 336,685 cells)* | **180** | **918,064** | **74 / 423,124** | **35 / 189,847** | **70 / 303,504** | **1 / 1,589** | — |

- **Compartment Depth in Clean 151 `anti-PD-1 + chemo` LUSC Patients:** `T/NK cell`: 450,412 (151/151 ≥ 20); `B cell`: 175,472 (139/151 ≥ 20); `Myeloid cell`: 116,878 (144/151 ≥ 20).

---

### 3.3 `GSE148071` — Wu et al., *Nature Communications* (2021), PMID `33953163` — Verdict: **`Rejected / Replaced by GSE154826`**

- Confirmed **IN TISCH2** (`NSCLC_GSE148071`), Singleron GEXSCOPE platform mismatch vs 10x `GSE243013`, 7/42 unidentified post-failure patients (2 TKI, 3 IO, 2 chemo), missing per-patient histology in GEO SOFT and paper tables, and severe T/B-cell scarcity (2,638 T cells [median 41/pt], 2,320 B cells across 21 marker-inferred LUSC tumors).

---

### 3.4 `GSE176021` — Caushi et al., *Nature* (2021), PMID `34290408` — Verdict: **`caveat` (Leakage-Inflation Control)**

- **FTP Base:** `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176021/` (`Public on Jul 21 2021`, **10x Chromium 5' V(D)J + 5' DGE**, neoadjuvant nivolumab).
- **Training Overlap:** **CONFIRMED IN CELLGEMMA TRAINING SET** (`NSCLC_GSE176021_aPD1`, Table A.1). Used exclusively for T-cell-stratified $\Delta_{\text{leak}}$.

| Histology | Patients (IDs) | Paired Tumor + Normal Pts | Total GSMs (T+N GSMs) | RNA Tar Size (T+N Only) | Post-QC CD3+ Cells (LUSC T / N) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LUSC (Squamous)** | **4** (`MD01-005`, `MD043-006`, `MD043-008`, `NY016-007`) | **4 / 4 (100%)** | 39 (**21**) | 1,460.9 MB (**791.8 MB**) | **96,627 Tumor / 42,132 Normal** (138,759 T+N) |
| **Adenosquamous** | **2** (`MD01-004`, `NY016-025`) | 1 / 2 (`NY016-025`) | 17 (14) | 871.1 MB (772.0 MB) | — |
| **LUAD (Adeno)** | **10** (`MD01-010`, `-019`, `-024`, `MD043-003`, `-011`, `NY016-014`, `-015`, `-016`, `-021`, `-022`) | 6 / 10 | 54 (46) | 1,970.5 MB (1,611.1 MB) | — |
| **Total NSCLC** | **16** | **11 / 16** | **110 (81)** | **4,302.5 MB (3,174.9 MB)** | 560,916 total CD3+ across all tissues |

- **Per-Patient LUSC Paired Tumor vs Normal:** `MD01-005` (MPR: 8 tumor `GSM5352960–67` vs 5 normal `GSM5352955–59`), `MD043-008` (MPR: `GSM5352947` vs `GSM5352948`), `MD043-006` (non-MPR: `GSM5352973` vs `GSM5352972`), `NY016-007` (non-MPR: `GSM5352924–26` vs `GSM5352923`). `18,274 / 18,542` (98.6%) `tisch` overlap after summing 24 duplicate HGNC symbols.

---

## 4. Live Audit of 10x Treatment-Naive Primary LUSC Immune Baseline (`GSE154826`)

### 4.1 Live TISCH2 NSCLC Training-Overlap Verification

All **17** NSCLC datasets hosted in TISCH2 (`http://tisch.comp-genomics.org/gallery/?cancer=NSCLC`, audited 2026-12-04):
`NSCLC_EMTAB6149`, `NSCLC_GSE117570`, `NSCLC_GSE127465`, `NSCLC_GSE127471`, `NSCLC_GSE131907`, `NSCLC_GSE139555`, `NSCLC_GSE143423`, `NSCLC_GSE146100`, **`NSCLC_GSE148071`**, `NSCLC_GSE149655`, `NSCLC_GSE150660`, `NSCLC_GSE151537`, `NSCLC_GSE153935`, `NSCLC_GSE162498`, **`NSCLC_GSE176021_aPD1`**, `NSCLC_GSE179373`, `NSCLC_GSE99254`.

| Candidate / Study | In TISCH2? | In CELLxGENE / LuCA? | Overlap Verdict |
| :--- | :---: | :--- | :--- |
| **`GSE154826`** (Leader et al., *Cancer Cell* 2021) | **NO** | LuCA **Extended** only (`Leader_Merad_2021`) | **PRIMARY SELECTED** — zero TISCH2 overlap (disclose LuCA Extended exposure transparently) |
| **`GSE194070`** (Wang et al., *Clin Transl Med* Aug 2024) | **NO** | **NO** | Blocked by unmapped `2018jz*` tumor/normal column prefixes |
| **`LuCA Core Atlas`** (Salcher et al., *Cancer Cell* 2022) | **YES (5 cohorts)** | **YES** (`12.01 GiB`) | Contaminated with TISCH2 cohorts (`E-MTAB-6149`, `GSE127465`, `GSE131907`, `GSE148071`, `GSE99254`) |
| **`GSE148071`** (Wu et al., *Nat Commun* 2021) | **YES** (`NSCLC_GSE148071`) | **YES** | **Rejected** — replaced by `GSE154826` |
| **`GSE207422`** & **`GSE243013`** | **NO** | **NO** | Confirmed strictly unseen in both TISCH2 and LuCA |

### 4.2 Deep Dossier: `GSE154826` (Primary 10x Treatment-Naive LUSC Immune Baseline)

- **Citation:** Leader AM, Grout JA, Merad M et al., *Cancer Cell* (2021), PMID `34767762` (PMC `8728963`).
- **GEO FTP:** `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE154nnn/GSE154826/suppl/` (`GSE154826_sample_annots.csv.gz` + per-batch `GSE154826_amp_batch_ID_<id>.tar.gz`).
- **Author Metadata:** `https://raw.githubusercontent.com/effiken/Leader_et_al/master/input_tables/{cell_metadata.csv, annots_list.csv, table_s1_sample_table.csv}` (`100.0%` verified barcode match; `17,794 / 18,542 = 96.0%` `tisch` overlap after summing 34 duplicate HGNC symbols).

| Patient ID | LUSC Tumor `sample_ID` (`amp_batch_ID`) | HTO / Prep | Download Size | Total Annotated Cells | `T + NK` | `B & plasma` | `MNP` (Myeloid) | `mast` | `epi/endo/fibro/dbl` *(excl.)* |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`377`** | `315` (`6`) | None (`NA`) / CD45+ beads | 12.7 MiB | 1,998 | **664** | **385** | **769** | 93 | 72 |
| **`522`** | `340` (`31`) | None (`NA`) / CD45+ beads | 35.5 MiB | 5,699 | **2,307** | **897** | **1,747** | 65 | 660 |
| **`584`** | `52, 53` (`51, 52`) | `HTO=1` (Tumor) / CD45+ beads | 61.8 MiB | 5,341 | **2,690** | **559** | **1,837** | 17 | 83 |
| **`706`** | `448, 452, 456, 460, 464, 468, 472` (`342–348`) | `HTO=1,2` (Tumor) / dead-cell depl. | 757.0 MiB *(108.6 MiB for lane `342`)* | 24,409 *(3,498 in `342`)* | **10,668** *(1,459)* | **6,412** *(945)* | **3,913** *(596)* | 352 | 2,752 |
| **`714`** | `398` (`292`) | None (`NA`) / CD45+ beads | 19.3 MiB | 2,938 | **1,128** | **1,158** | **545** | 48 | 58 |
| **Total (5 LUSC pts)** | **12 10x 3' V2 batches** *(6 balanced w/ `342` only)* | Equal patient-balanced micro-pseudobulks | **886.4 MiB** *(**237.9 MiB**)* | **40,385** *(19,474)* | **17,457** *(8,248)* | **9,411** *(3,944)* | **8,811** *(5,494)* | **575** | **3,625** |

### 4.3 Screened & Rejected Backup GEO Cohorts

- **`GSE194070`** (Wang et al., Aug 2024): Unmapped `2018jz*` sample prefixes prevent separating tumor from paired normal.
- **`GSE189357`**, **`GSE253013`**, **`GSE274934`**, **`GSE123904`**: LUAD-only (0 LUSC).
- **`GSE200972`**: Only 1 LUSC patient (3 LUAD).
- **`GSE325414`** (Jun 2026): BD Rhapsody + post-Pulsed Electric Field ablation (not untreated 10x).
- **`GSE316782`** (Jan 2026): Zero histology column in GEO SOFT or `Metadata.csv.gz`.
- **`GSE229353`** (May 2023): Post-neoadjuvant chemo/anti-PD-1 (not treatment-naive).
