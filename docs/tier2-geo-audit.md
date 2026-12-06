# Tier 2 External OOD LUSC Perturbation Studies: Live NCBI GEO Audit

- **Audit date:** 2026-12-03 (GMT) | **Plan:** [`execution-plan.md`](./execution-plan.md)
- **Scope:** All **18** Tier 2 GEO accessions (13 core in-vitro studies incl. `GSE150300`, `GSE292426` xenografts, `GSE352065` & `GSE354488` Calu-1 2026 extensions, plus `GSE162676` & `GSE92742` audit arms).
- **Verdict:** **10 `verified`**, **8 `caveat`**, **0 `needs_replacement`** (every accession is live HTTP 200; zero broken studies).
- **Contrasts:** **36** total verified contrasts (**34** in-plan + **2** bonus unseen LUSC contrasts discovered: `GSE221430` `HCC-95` & `GSE180712` `RERF-LC-AI`; 35 bulk RNA-seq contrasts + quarantined `GSE92742` L1000); **23** directly DESeq2-ready.
- **NCBI GRCh38.p13 raw counts available:** **5 / 17** RNA-seq studies (`GSE192870`, `GSE237935`, `GSE180712` [RERF-LC-AI only], `GSE150300`, `GSE162676` [9/40 GSMs only]). Direct FTP annotation table: `https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/annot/Human.GRCh38.p13.annot.tsv.gz`.

## Critical Pipeline Traps Caught Live (All Implemented in `src/cellgemma_lusc/data/`)

1. **NCBI Download User-Agent / reCAPTCHA:** `www.ncbi.nlm.nih.gov/geo/download/` serves a Google Cloud Armor reCAPTCHA page when sent a `Mozilla/5.0` User-Agent from cloud VMs. Always download directly from `https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/{prefix}/{GSE}_raw_counts_GRCh38.p13_NCBI.tsv.gz` and `https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{GSE}/suppl/...` with a non-browser User-Agent.
2. **`GSE279133` Binary OLE2 `.xls` + Column Typo:** `GSE279133_raw_count_RNAseq_invitro_1d_tx.xls.gz` is a **binary BIFF8 Excel `.xls` file** (`d0cf11e0`, sheet `invitro_1dtx_count_file`), NOT a TSV. Moreover, H1703 combo replicate 2 is literally named `'H1703_ Combo_rep2'` (embedded space + `_rep2`) instead of `H1703_Combo_2`. Exact doses verified: MYCi975 `5 uM`, TMP195 `25 uM`, `24 h`.
3. **`GSE354488` Sign-Flip Trap & Drug Identity:** `GSE354488_DESeq2_Treatment_CALU1_vs_CDDO.tsv.gz` computes **`log2(DMSO / CDDO-Me)`**: NRF2 targets `HMOX1` (-4.42), `SLC7A11` (-2.45), `GCLM` (-2.37), `NQO1` (-1.77) are **negative** even though `CALU1-CDDO` counts are 4x to 20x higher than `CALU1-DMSO`. **Must negate `log2FoldChange`** (or recompute from `DESeq2_all_normalized_counts.tsv.gz`). Sample metadata also specifies **`CDDO-Me`** (bardoxolone methyl), not parent `CDDO`.
4. **`GSE292426` log2(CPM) Floats & Duplicate Header Bug:** All `Normcounts_*.txt.gz` files are **`log2(CPM)` floats** (down to `-6.58`, NOT raw counts; `ready_for_deseq2=False`, use `limma`/moderated t-test without re-logging). Worse, `GSE292426_Normcounts_H2170_Veh_vs_TAK228.txt.gz` names both col 1 and col 2 **`H2170_Veh_1`** (missing `H2170_Veh_2`).
5. **`GSE221430` `HCC15` Weak Signal vs Bonus `HCC95` + Filename Typo:** `HCC15` is BIRC6-nondependent with only **2 DEGs** (`adj.P.Val < 0.05`), failing Gate 2, whereas **`HCC95`** (`CVCL_5137`, bona fide *SOX2*-amplified LUSC, completely unseen in Tahoe & L1000) is in the same study with **102 DEGs**. Actual logCPM file is `GSE221430_BIRC6_rep_collapsed_logCPM.txt.gz` (no `_RNAseq`).
6. **Partial NCBI GRCh38 Coverage (`GSE162676` & `GSE180712`):** `GSE162676` NCBI counts have only **9/40 GSMs**, yet they still supply study-matched DMSO baselines for `EBC-1`, `NCI-H520`, `SK-MES-1`, and `SW 900` (only `LK-2` uses an external `GSE180712` baseline; mesothelioma `NCI-H226` excluded). `GSE180712` NCBI counts cover only the 6 `RERF-LC-AI` samples (bonus unseen LUSC contrast), NOT `LK-2` (use `GSE180712_ReadCount_gene_LK2.txt.gz`).
7. **NCBI Raw Count Rescue (`GSE237935` & `GSE150300`):** `GSE237935` author suppl is RSEM TPM only, but NCBI GRCh38 supplies true raw integer counts for all 6 GSMs (`ready_for_deseq2=True`). `GSE150300` NCBI counts avoid the duplicate-header 2-row XLSX (still `n=1` exploratory).
8. **`GSE192870` Verified Column Map:** Cross-correlation against NCBI raw counts (`r=0.976–0.977`) confirms `A1-A3`=Control, `B1-B3`=BLU9931, `C1-C3`=Palbociclib, `D1-D3`=Combo.
9. **`GSE92742` (`HCC15` L1000) `LINCS2020` S3 Byte-Range Slicing & `sig_id` Mapping:** Verified **362 `trt_cp`** (356 unique compounds, all **6 h**) + **17 `ctl_vehicle`** signatures in GEO `sig_info.txt.gz`. Clue.io S3's uncompressed `LINCS2020` `level5_beta_trt_cp_n720216x12328.gctx` (~18 MB wire transfer via `fsspec` + `h5py`) indexes `HCC15` columns as 2-part `<plate>:<well>` (e.g. `CPC006_HCC15_6H:K11`) rather than GEO Phase I 3-part IDs; deriving `<plate>:<well>` from `distil_id` resolves **361/361 (100%)** of `LINCS2020` `HCC15` `trt_cp` columns and **16/16 (100%)** of `level5_beta_ctl_n58022x12328.gctx` `ctl_vehicle` columns, with **361/361 (100%)** canonical SMILES in `GSE92742_Broad_LINCS_pert_info.txt.gz`.

## Master Verification Table (All 18 Studies)

| GSE | Stratum | Status | Assay | LUSC Line(s) | NCBI GRCh38 Counts | Primary Matrix & Scale | Gene IDs | Contrasts (DESeq2 Ready) | Key Action / Caveat |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| `GSE192870` | core_in_vitro | **verified** | bulk_rna_seq | NCI-H520 | YES | `GSE192870_Gene_expression.txt.gz` (4.777 MB, raw_integer_counts+tpm+fpkm) | `ensembl_no_version+hgnc_symbol` | 3 (3) | Suppl uses anonymous letter IDs A1-D3; cross-verified 1:1 against SOFT descriptions and NCBI GRCh38 raw counts (`r=0.976–0.977`). |
| `GSE227899` | core_in_vitro | **verified** | bulk_rna_seq | NCI-H520 | No (404) | `GSE227899_read_counts.txt.gz` (0.864 MB, raw_integer_counts) | `hgnc_symbol` | 2 (2) | 27 total GSMs include non-LUSC SBC5 (SCLC) and COH2; restrict strictly to H520 (9 GSMs: `GSM7110486-GSM7110494`). |
| `GSE289045` | core_in_vitro | **verified** | bulk_rna_seq | NCI-H520 | No (404) | `GSE289045_RAW.tar` (9.443 MB, rsem_expected_count_float+tpm+fpkm) | `ensembl_no_version` | 1 (1) | RSEM `expected_count` is float (e.g. 675.00); round to integers before DESeq2. |
| `GSE302469` | core_in_vitro | **verified** | bulk_rna_seq | NCI-H1703 | No (404) | `GSE302469_H1703_SAHA_expression.txt.gz` (3.694 MB, raw_integer_counts+fpkm) | `ensembl_no_version+hgnc_symbol` | 1 (1) | 12 total GSMs include non-LUSC NCI-H1299; use only `GSE302469_H1703_SAHA_expression.txt.gz` (10 uM, 24 h). |
| `GSE279133` | core_in_vitro | **caveat** | bulk_rna_seq | NCI-H1703 | No (404) | `GSE279133_raw_count_RNAseq_invitro_1d_tx.xls.gz` (4.83 MB, raw_integer_counts) | `ensembl_with_version` | 3 (3) | Binary OLE2 BIFF8 `.xls` (`xlrd`, sheet `invitro_1dtx_count_file`), not TSV; column typo `'H1703_ Combo_rep2'`. |
| `GSE247512` | core_in_vitro | **verified** | bulk_rna_seq | Calu-1 | No (404) | `GSE247512_gene_count.csv.gz` (2.793 MB, raw_integer_counts) | `mixed_ensembl_no_version_and_pipe_hgnc` | 3 (3) | 48 total GSMs include non-LUSC A549, H23, H460; restrict to 12 Calu-1 GSMs (`GSM7890979-GSM7890990`). |
| `GSE354489` | core_in_vitro | **caveat** | bulk_3prime_rna_seq | SK-MES-1 | No (404) | `GSE354489_SKMES1-expression-matrix.tsv.gz` (6.572 MB, fractional_expected_counts+cpm) | `ensembl_no_version+hgnc_symbol` | 1 (1) | Assay is Plasmidsaurus 3-prime RNA-seq (not full-length bulk RNA-seq); flagged `bulk_3prime_rna_seq`. |
| `GSE237935` | core_in_vitro | **verified** | bulk_rna_seq | NCI-H520 | YES | `GSE237935_pool.rsem.tpm.tsv.gz` (0.557 MB, rsem_tpm) | `hgnc_symbol` | 1 (1) | Author suppl is RSEM TPM only; use NCBI GRCh38 raw integer counts for all 6 GSMs (`ready_for_deseq2=True`). |
| `GSE307172` | core_in_vitro | **verified** | bulk_rna_seq | NCI-H1703 | No (404) | `GSE307172_counts_anno.csv.gz` (2.428 MB, raw_integer_counts) | `hgnc_symbol+entrez_id` | 1 (1) | Series title has minor typo `HCI-H1703`; sample characteristics confirm NCI-H1703 LUSC (`Sh-NC` vs `Sh-PPM1G`). |
| `GSE221430` | core_in_vitro | **caveat** | bulk_rna_seq | HCC-15, HCC-95 | No (404) | `GSE221430_BIRC6_RNAseq.rsem_transcripts_tpm.txt.gz` (18.35 MB, rsem_transcript_tpm_4_lanes_per_sample) | `ensembl_with_version_transcript_and_gene` | 2 (0) | `HCC15` is BIRC6-nondependent (2 DEGs, Gate 2 fail); bonus unseen LUSC `HCC95` in same study has 102 DEGs. Actual logCPM file omits `_RNAseq`. |
| `GSE283955` | core_in_vitro | **verified** | bulk_rna_seq | NCI-H1703, NCI-H2170 | No (404) | `GSE283955_RAW.tar` (75.146 MB, salmon_numreads_float+tpm) | `pipe_gencode_enst_ensg_symbol_biotype` | 2 (2) | 12 Salmon `quant.sf.gz` files (~6.5 MB each); sum transcript `NumReads` to gene level and round before DESeq2. |
| `GSE180712` | core_in_vitro | **verified** | bulk_rna_seq | LK-2, RERF-LC-AI | Partial (RERF only) | `GSE180712_ReadCount_gene_LK2.txt.gz` (3.911 MB, raw_integer_counts+normalized_totalcounts+tmm) | `entrez_id+hgnc_symbol` | 2 (2) | NCBI GRCh38 counts cover only bonus unseen LUSC `RERF-LC-AI` (`GSM5468782-87`); use `GSE180712_ReadCount_gene_LK2.txt.gz` for `LK-2`. |
| `GSE150300` | core_in_vitro_exploratory_n1 | **caveat** | bulk_rna_seq | NCI-H1703 | YES | `GSE150300_Raw_data_and_Normalized_counts.xlsx` (4.115 MB, norm+raw) | `hgnc_symbol` | 1 (0) | `n=1` vs `n=1` (no biological replicates): `ready_for_deseq2=False`; compute `log2(CPM+1)` delta only, strictly exploratory. |
| `GSE292426` | in_vivo_xenograft | **caveat** | bulk_rna_seq | NCI-H1703, NCI-H2170 | No (404) | `GSE292426_Normcounts_H1703_Veh_vs_TAK228.txt.gz` (0.593 MB, log2_cpm_floats_with_negatives) | `hgnc_symbol` | 3 (0) | Not raw counts: `log2(CPM)` floats (`-6.58` to `+14.58`), moderated-t only; `H2170_Veh_vs_TAK228` duplicates `H2170_Veh_1` header. |
| `GSE352065` | calu1_2026_extension | **verified** | bulk_rna_seq | Calu-1 | No (404) | `GSE352065_Calu1_15samples_gene_counts.tsv.gz` (0.985 MB, raw_integer_counts) | `ensembl_no_version+hgnc_symbol_last_col` | 3 (3) | Cleanest 2026 dataset (public Oct 30, 2026): 61,806 rows, pure integers, `GeneSymbol` in last column (col 16). |
| `GSE354488` | calu1_2026_extension | **caveat** | bulk_rna_seq | Calu-1 | No (404) | `GSE354488_DESeq2_all_normalized_counts.tsv.gz` (10.2 MB, deseq2_size_factor_normalized_counts_float) | `ensembl_with_version+hgnc_symbol` | 1 (0) | Author DE table is sign-flipped `log2(DMSO / CDDO-Me)`: LFCs negated and NRF2 positive controls verified. Compound is `CDDO-Me` (bardoxolone methyl). |
| `GSE162676` | audit_arm_cross_line_prmt1i | **caveat** | bulk_rna_seq | EBC-1, LK-2, NCI-H520, SK-MES-1, SW 900 | Partial (9/40) | `GSE162676_DESeq2_output.concat.allsamples.txt.gz` (6.091 MB, precomputed_deseq2) | `ensembl_no_version+hgnc_symbol` | 5 (0) | Partial NCBI raw counts supply study-matched DMSO baselines for 4/5 LUSC lines (`EBC-1`, `NCI-H520`, `SK-MES-1`, `SW 900`); exclude `NCI-H226`. |
| `GSE92742` | audit_arm_l1000_cross_assay | **caveat** | l1000 | HCC-15 | N/A (L1000) | Clue S3 uncompressed GCTX / GEO `sig_info.txt.gz` | Entrez (`pr_gene_id`) + HGNC (`pr_gene_symbol`) | 1 (0) | Potentially seen in CellGemma training: strictly quarantined (`quarantined_audit_arm=True`). |

## Verified Contrasts & DESeq2 Readiness Summary

| Contrast ID | In Plan | Cell Line | Perturbation | Type | Dose / Time | n_ctrl / n_trt | DESeq2 Ready | Preferred Source |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `GSE192870_H520_palbociclib` | Yes | NCI-H520 | Palbociclib | drug | 1 uM / 72 h | 3 / 3 | YES | `ncbi_grch38_raw_counts_or_suppl` |
| `GSE192870_H520_blu9931` | Yes | NCI-H520 | BLU9931 | drug | 1 uM / 72 h | 3 / 3 | YES | `ncbi_grch38_raw_counts_or_suppl` |
| `GSE192870_H520_blu9931_palbociclib` | Yes | NCI-H520 | BLU9931 + Palbociclib | drug_combo | 1 uM + 1 uM / 72 h | 3 / 3 | YES | `ncbi_grch38_raw_counts_or_suppl` |
| `GSE227899_H520_carfilzomib` | Yes | NCI-H520 | Carfilzomib | drug | IC50 / 6 h | 3 / 3 | YES | `suppl_raw_counts` |
| `GSE227899_H520_actinomycin_d` | Yes | NCI-H520 | Actinomycin D | drug | IC50 / 6 h | 3 / 3 | YES | `suppl_raw_counts` |
| `GSE289045_H520_cisplatin` | Yes | NCI-H520 | Cisplatin | drug | 2 uM / 48 h | 3 / 3 | YES | `suppl_rsem_expected_count_rounded` |
| `GSE302469_H1703_vorinostat` | Yes | NCI-H1703 | Vorinostat (SAHA) | drug | 10 uM / 24 h | 3 / 3 | YES | `suppl_raw_counts` |
| `GSE279133_H1703_myci975` | Yes | NCI-H1703 | MYCi975 | drug | 5 uM / 24 h | 4 / 4 | YES | `suppl_xls_raw_counts` |
| `GSE279133_H1703_tmp195` | Yes | NCI-H1703 | TMP195 | drug | 25 uM / 24 h | 4 / 4 | YES | `suppl_xls_raw_counts` |
| `GSE279133_H1703_myci975_tmp195` | Yes | NCI-H1703 | MYCi975 + TMP195 | drug_combo | 5 uM + 25 uM / 24 h | 4 / 4 | YES | `suppl_xls_raw_counts` |
| `GSE247512_Calu1_trametinib_d2` | Yes | Calu-1 | Trametinib | drug | 10 nM (0.01 uM) / 48 h | 3 / 3 | YES | `suppl_csv_raw_counts` |
| `GSE247512_Calu1_trametinib_d5` | Yes | Calu-1 | Trametinib | drug | 10 nM (0.01 uM) / 120 h | 3 / 3 | YES | `suppl_csv_raw_counts` |
| `GSE247512_Calu1_trametinib_d10` | Yes | Calu-1 | Trametinib | drug | 10 nM (0.01 uM) / 240 h | 3 / 3 | YES | `suppl_csv_raw_counts` |
| `GSE354489_SKMES1_NFE2L2_sirna` | Yes | SK-MES-1 | NFE2L2 | sirna | n/a / n/a | 3 / 3 | YES | `suppl_expected_counts_rounded_plus_author_edger_check` |
| `GSE237935_H520_GOLIM4_sirna` | Yes | NCI-H520 | GOLIM4 | sirna | n/a / n/a | 3 / 3 | YES | `ncbi_grch38_raw_counts` |
| `GSE307172_H1703_PPM1G_shrna` | Yes | NCI-H1703 | PPM1G | shrna | n/a / stable_shRNA | 3 / 3 | YES | `suppl_csv_raw_counts` |
| `GSE221430_HCC15_BIRC6_crispr_ko` | Yes | HCC-15 | BIRC6 | crispr | n/a / n/a | 2 / 4 | No | `suppl_limma_de_plus_lane_averaged_gene_tpm` |
| `GSE221430_HCC95_BIRC6_crispr_ko` | Bonus | HCC-95 | BIRC6 | crispr | n/a / n/a | 2 / 4 | No | `suppl_limma_de_plus_lane_averaged_gene_tpm` |
| `GSE283955_H1703_CREB3L1_oe` | Yes | NCI-H1703 | CREB3L1 | oe | n/a / stable_OE | 2 / 4 | YES | `suppl_salmon_numreads_summed_rounded` |
| `GSE283955_H2170_CREB3L1_oe` | Yes | NCI-H2170 | CREB3L1 | oe | n/a / stable_OE | 2 / 4 | YES | `suppl_salmon_numreads_summed_rounded` |
| `GSE180712_LK2_SERPINB5_oe` | Yes | LK-2 | SERPINB5 | oe | n/a / stable_lentiviral_OE | 3 / 3 | YES | `suppl_lk2_mapped_reads` |
| `GSE180712_RERFLCAI_SERPINB5_oe` | Bonus | RERF-LC-AI | SERPINB5 | oe | n/a / stable_lentiviral_OE | 3 / 3 | YES | `ncbi_grch38_raw_counts_or_suppl` |
| `GSE150300_H1703_IFNG` | Yes | NCI-H1703 | IFNG | cytokine | 20 ng/mL / 72 h | 1 / 1 | No | `ncbi_grch38_raw_counts` |
| `GSE292426_H1703_sapanisertib` | Yes | NCI-H1703 | Sapanisertib (TAK-228) | drug | 1 mg/kg in vivo / in_vivo_xenograft | 3 / 3 | No | `suppl_log2cpm_limma` |
| `GSE292426_H1703_sapanisertib_eipa` | Yes | NCI-H1703 | Sapanisertib (TAK-228) + EIPA | drug_combo | 1 mg/kg + 0.75 mg/kg in vivo / in_vivo_xenograft | 3 / 3 | No | `suppl_log2cpm_limma` |
| `GSE292426_H2170_sapanisertib` | Yes | NCI-H2170 | Sapanisertib (TAK-228) | drug | 1 mg/kg in vivo / in_vivo_xenograft | 3 / 3 | No | `suppl_log2cpm_limma` |
| `GSE352065_Calu1_rmc6291_24h` | Yes | Calu-1 | RMC-6291 | drug | 100 nM (0.1 uM) / 24 h | 3 / 3 | YES | `suppl_raw_counts` |
| `GSE352065_Calu1_rmc6291_48h` | Yes | Calu-1 | RMC-6291 | drug | 100 nM (0.1 uM) / 48 h | 3 / 3 | YES | `suppl_raw_counts` |
| `GSE352065_Calu1_rmc6291_72h` | Yes | Calu-1 | RMC-6291 | drug | 100 nM (0.1 uM) / 72 h | 3 / 3 | YES | `suppl_raw_counts` |
| `GSE354488_Calu1_cddo_me` | Yes | Calu-1 | CDDO-Me (Bardoxolone methyl) | drug | not_specified_in_GEO / not_specified_in_GEO | 3 / 3 | No | `suppl_author_deseq2_SIGN_FLIPPED_plus_norm_counts` |
| `GSE162676_EBC1_gsk3368712` | Yes | EBC-1 | GSK3368712 | drug | 2 uM (2000 nM) / 120 h | 2 / 2 | No | `suppl_deseq2_lfc_plus_ncbi_matched_dmso_baseline` |
| `GSE162676_LK2_gsk3368712` | Yes | LK-2 | GSK3368712 | drug | 2 uM (2000 nM) / 120 h | 2 / 2 | No | `suppl_deseq2_lfc_plus_external_baseline` |
| `GSE162676_H520_gsk3368712` | Yes | NCI-H520 | GSK3368712 | drug | 2 uM (2000 nM) / 120 h | 2 / 2 | No | `suppl_deseq2_lfc_plus_ncbi_matched_dmso_baseline` |
| `GSE162676_SKMES1_gsk3368712` | Yes | SK-MES-1 | GSK3368712 | drug | 2 uM (2000 nM) / 120 h | 2 / 2 | No | `suppl_deseq2_lfc_plus_ncbi_matched_dmso_baseline` |
| `GSE162676_SW900_gsk3368712` | Yes | SW 900 | GSK3368712 | drug | 2 uM (2000 nM) / 120 h | 2 / 2 | No | `suppl_deseq2_lfc_plus_ncbi_matched_dmso_baseline` |
| `GSE92742_HCC15_l1000_trt_cp_audit` | Yes | HCC-15 | 356 unique small molecules (361 `LINCS2020` `trt_cp` Level-5 signatures) | drug | predominantly 10 uM (range 100 nM - 100 uM) / 6 h | 16 / 361 | No | `clue_s3_uncompressed_gctx_range_slice` |

## Pipeline Implementation Checklist (Completed)

1. `xlrd>=2.0.1` added to `pyproject.toml` `[bio]` extras; `'H1703_ Combo_rep2'` handled explicitly in `geo_lusc.py`.
2. `GSE237935` NCBI GRCh38 raw counts wired as primary source.
3. `GSE354488` author DESeq2 LFCs negated with NRF2 positive-control sanity checks (`HMOX1`, `NQO1`, `SLC7A11`, `GCLM`) and drug mapped to `CDDO-Me`.
4. Bonus unseen LUSC contrasts `GSE221430` `HCC-95` and `GSE180712` `RERF-LC-AI` included in `configs/datasets.yaml` (tagged `bonus_unseen_lusc=True`, separated from `overall_unseen_primary`).
5. `configs/datasets.yaml` metadata corrected (`GSE279133`, `GSE302469`, `GSE221430`, `GSE292426`, `GSE354488`, `GSE162676`).
6. `GSE92742` `HCC15` S3 `LINCS2020` HTTP byte-range slicing implemented in `l1000_hcc15.py` with `<plate>:<well>` resolution (`361/361` `trt_cp` + `16/16` `ctl_vehicle`, `361/361` SMILES) and fail-loud guards.
