# PhenoCel `v0.2.0` — Scientific Benchmarks & Validation Monograph

> **Research-Use-Only Notice:** PhenoCel outputs are *in silico* computational hypotheses intended exclusively for preclinical and basic research prioritization. They are **NOT** intended for clinical diagnosis, prognosis, or medical decision-making. Experimental wet-lab validation is required.

This monograph provides the complete, auditable validation record for **PhenoCel `v0.2.0`**. Every numerical metric reported here traces **1:1 verbatim** to [`benchmarks/results_v0.2.json`](../benchmarks/results_v0.2.json) (`phenocel==0.2.0`, `offline_mode=True`, generated `2026-12-15`, `121.78 s` CPU runtime on Python `3.12.10` / `numpy 2.5.5` / `scipy 1.18.1` / `pyarrow 26.0.1`) and its consolidated closed gate artifacts (`v2_gate_f.json`, `v2_gate_b3.json`, `v2_gates_a_d_e.json`, `v2_gates_b_c.json`, `s3b_gate5_quantization.json`, `s1b_gates_1_2_3.json`, `results_v0.1.json`).

Following 2026 computational biology standards (Ahlmann-Eltze et al., *Nature Methods* 2025; Virtual Cell Challenge), **global absolute-expression Pearson correlation is strictly prohibited and never reported as a primary metric** (`global_absolute_expression_pearson_prohibited = True`).

---

## 1. Provenance & SHA-256 Trust Anchors (`v0.2.0`)

### 1.1 Official `commercial_safe` Pack `v2` Catalog (`blaasshhh/phenocel-indices`, tag `v0.2`)

Total verified disk footprint across all 4 official packs: **`371.473 MiB`**. `PackRegistry` validates every downloaded pack against `PINNED_MANIFEST_SHA256["v0.2"]` before loading:

| Pack ID (`version`) | Dimensions (`M x G`) | Scope | `EvidenceTier` / `LicenseTier` | Upstream License | Disk (`MiB`) | Pinned `manifest.json` SHA-256 |
| :--- | :---: | :--- | :--- | :--- | ---: | :--- |
| **`tahoe_100m_full`** (`0.2.0`) | `1,137 x 25,321` | `379` drugs × `3` doses (`0.05/0.5/5.0 uM`) × `50` cell lines | `experimental_direct` / `commercial_safe` | `CC0-1.0` + `CC-BY-4.0` + US Public Domain | `237.863` | `4b03ae3f88326ad26d52992dc5a1d6fbe7bf902576c7b94c47cc6df741fd0d99` |
| **`replogle_k562`** (`0.2.0`) | `2,057 x 8,481` | Genome-scale K562 essential CRISPRi Perturb-seq | `experimental_direct` / `commercial_safe` | `CC-BY-4.0` | `42.487` | `1bf11ecc29ba30835608fe6ec54250488e491b0b9bc751a3597e46b652191ccc` |
| **`replogle_rpe1`** (`0.2.0`) | `2,393 x 8,712` | RPE1 non-tumor CRISPRi (`213` `+inf` sanitized to `NaN`) | `experimental_direct` / `commercial_safe` | `CC-BY-4.0` | `50.289` | `5a8a83e47ffd8218c537f4816ea05e854299b04f884c2abc376ae2580b5235b7` |
| **`emeraldbay`** (`0.2.0`) | `91 x 25,321` | `91` treatments (incl. combos) × `52` lines + 5d viability | `experimental_direct` / `commercial_safe` | `CC-BY-4.0` + `CC0-1.0` + US Public Domain | `40.835` | `6da6cf77f77f0c316a2ca6b12c143f327c5ccad62ecc6c4fe616945b77d9fe12` |

### 1.2 Bundled Offline IDs & Functional Collections (`commercial_safe`)

| Bundled Asset | Scope | Size | SHA-256 Digest |
| :--- | :--- | ---: | :--- |
| `src/phenocel/ids/data/hgnc_human_ids_v1.parquet` | `45,632` HGNC genes (`CC0-1.0`) + `512` UniProt kinases (`CC-BY-4.0`: `390` Ser/Thr, `92` Tyr, `30` Atypical) | — | `2cc40ce6bdc3d9166cece658fb760074cee874c720ea42efb94d513b9d86a48f` |
| `src/phenocel/functional/data/core_compact_v1.json.gz` | `50` MSigDB Hallmark (`CC-BY-4.0`) + `14` PROGENy (`Apache-2.0`) + `860` zero-taint `CC-BY-4.0` TF regulons (`416` active `>= 5` genes, `24,764` edges, `0` SA/NC/GPL) | `109,971 B` | `c797579dcaab4ab98a424b8ee88084652063dbb5b64b6ed884674d7d22969072` |
| `src/phenocel/functional/data/reactome_wikipathways_v1.json.gz` | `1,839` Reactome (`CC0-1.0`) + `925` WikiPathways (`CC0-1.0`, lazy-loaded) | `348,686 B` | `2de1dfab2596955b3da2f1296065843232bf8d1bcaf7bad3040d93149824e3fa` |

---

## 2. Benchmark 1 — Same-Data MoA Retrieval, Scaffold-Hopping & Normalization Ablations

> **Labeling Discipline:** `tahoe_100m_full/0.2.0` stores `gene_de.npy` already standardized via `col_then_row_zscore` + pan-line Tukey's Trimean. Accordingly, the live uncalibrated full-genome cosine baseline is labeled strictly **`naive_full_cosine_uncalibrated`** (never `raw_lfc`). Separate `raw_lfc_vs_col_then_row_zscore` (`V2-Gate-F`) and `cell_eval_2k_hvg` (`Gate E`) ablations are presented in dedicated tables below with explicit provenance.

### 2.1 Live Pack `v0.2` Ablation Across Doses (`tahoe_100m_full`, `379` Drugs, `exact_moa_ge2`)

Scaffold-hopping masks any candidate satisfying `ECFP4_Tanimoto >= 0.40 OR identical_murcko_scaffold OR identical_inchikey14` (`448` masked pairs at `5.0 uM`; `377/379` SMILES parsed by RDKit; batched vs `PackScorerV2` max abs diff = `4.44e-16`):

| Dose | Method (`exact_moa_ge2`, `31` classes; `323` std / `322` SH queries) | Standard `Macro AUROC` | Standard `Hit@10` / `R@10` | Standard `MRR` | Scaffold-Hop `Macro AUROC` | Scaffold-Hop `Hit@10` / `R@10` | Scaffold-Hop `MRR` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.05 uM`** | `ecfp4_tanimoto_2d_baseline` *(2D chemistry rival)* | **0.7809** | 0.6874 / 0.3394 | 0.5426 | **0.7706** | 0.5991 / 0.3292 | 0.4190 |
| `0.05 uM` | **`wxsum_pan_genome`** | **0.5988** | **0.3072** / 0.0658 | **0.1439** | **0.6093** | **0.2916** / 0.0725 | **0.1310** |
| `0.05 uM` | `pathway_ulm_offline` | 0.5853 | 0.2907 / **0.0726** | 0.1396 | 0.5847 | 0.2538 / 0.0677 | 0.1151 |
| `0.05 uM` | `wxsum_multiline_consensus` | 0.5807 | 0.2557 / 0.0570 | 0.1247 | 0.5833 | 0.2392 / 0.0635 | 0.1096 |
| `0.05 uM` | `wxcos_multiline_consensus` | 0.5802 | 0.2770 / 0.0680 | 0.1302 | 0.5836 | 0.2553 / **0.0749** | 0.1175 |
| `0.05 uM` | `xsum_binary_multiline` | 0.5788 | 0.2518 / 0.0541 | 0.1242 | 0.5814 | 0.2352 / 0.0621 | 0.1089 |
| `0.05 uM` | `naive_full_cosine_uncalibrated` | 0.5800 | 0.2915 / 0.0530 | 0.1184 | 0.5907 | 0.2642 / 0.0561 | 0.1092 |
| **`0.5 uM`** | **`wxsum_multiline_consensus`** | **0.5949** | 0.3537 / 0.1358 | 0.2195 | 0.5909 | 0.3344 / 0.1412 | 0.1969 |
| `0.5 uM` | **`wxsum_pan_genome`** | 0.5947 | **0.3775** / 0.1347 | **0.2257** | **0.5993** | 0.3413 / 0.1398 | **0.1992** |
| `0.5 uM` | `xsum_binary_multiline` | 0.5939 | 0.3613 / **0.1374** | 0.2114 | 0.5903 | **0.3420** / **0.1414** | 0.1878 |
| `0.5 uM` | `wxcos_multiline_consensus` | 0.5921 | 0.3447 / 0.1204 | 0.1988 | 0.5886 | 0.3162 / 0.1238 | 0.1804 |
| `0.5 uM` | `pathway_ulm_offline` | 0.5438 | 0.3492 / 0.0950 | 0.1889 | 0.5505 | 0.3250 / 0.0928 | 0.1787 |
| `0.5 uM` | `naive_full_cosine_uncalibrated` | 0.5747 | 0.3312 / 0.0811 | 0.2083 | 0.5808 | 0.2938 / 0.0789 | 0.1775 |
| **`5.0 uM`** | **`wxsum_multiline_consensus`** | **0.5877** | **0.4078 / 0.1489** | 0.2014 | **0.5941** | **0.3833 / 0.1587** | 0.1878 |
| `5.0 uM` | `xsum_binary_multiline` | 0.5862 | 0.3973 / 0.1436 | 0.2044 | 0.5923 | 0.3703 / 0.1558 | 0.1884 |
| `5.0 uM` | `wxcos_multiline_consensus` | 0.5850 | 0.3813 / 0.1341 | 0.2034 | 0.5918 | 0.3583 / 0.1465 | 0.1822 |
| `5.0 uM` | `wxsum_pan_genome` | 0.5752 | 0.3618 / 0.1171 | **0.2239** | 0.5882 | 0.3242 / 0.1222 | **0.2062** |
| `5.0 uM` | `pathway_ulm_offline` | 0.5467 | 0.3639 / 0.1030 | 0.2143 | 0.5507 | 0.3321 / 0.1087 | 0.1847 |
| `5.0 uM` | `naive_full_cosine_uncalibrated` | 0.5510 | 0.3839 / 0.1206 | 0.2107 | 0.5647 | 0.3569 / 0.1252 | 0.1947 |

- **Symmetric `ECFP4` Disclosure & Orthogonality (`5.0 uM`, `70,876` global pairs / `900` same-MoA pairs):** 2D chemical similarity (`ECFP4 Tanimoto`) leads pure drug–drug MoA retrieval (`0.7809` standard / `0.7706` SH; `specific_moa_ge2`: `0.7996` / `0.7889`), whereas transcriptomic–chemical Spearman correlation is near zero (`wxsum_multiline_consensus`: **`0.0210`** global, `0.1010` same-MoA; `pathway_ulm_offline`: `0.0203` global, `0.1053` same-MoA). Chemical fingerprints and perturbation transcriptomics are complementary orthogonal modalities.
- **Scaffold Collapse Redundancy (`5.0 uM`):** Enabling `collapse_by="scaffold"` eliminates Top-10 duplicate chemical scaffolds from **`7.77% -> 0.00%`** across all `323` MoA queries (`4.67% -> 0.00%` in the `30`-query `PackScorerV2` audit).
- **Therapeutic Domain Stratification (`5.0 uM`, `exact_moa_ge2`):**
  - `intracellular_oncology` (`n=131`, `16` classes): `wxsum_multiline_consensus` **`0.6510`** (`SH: 0.6500`), `wxsum_pan_genome` `0.6508` (`SH: 0.6648`), vs `naive_full_cosine_uncalibrated` `0.6291` (`SH: 0.6425`).
  - `neuro_cardiovascular` (`n=37`, `30` queries, `4` classes): `pathway_ulm_offline` `0.5475` (`SH: 0.5700`), `wxsum_multiline_consensus` `0.5402` (`SH: 0.5650`), vs `naive_full_cosine_uncalibrated` `0.5061` (`SH: 0.5311`).
  - `other` (`n=211`, `162` queries, `11` classes): `wxsum_multiline_consensus` `0.5130` (`SH: 0.5233`), vs `naive_full_cosine_uncalibrated` `0.4539` (`SH: 0.4638`).

### 2.2 Separate Consolidated Normalization (`V2-Gate-F`) & `cell_eval` 2k-HVG (`Gate E`) Ablations

| Consolidated Ablation (Provenance) | Key Quantitative Finding |
| :--- | :--- |
| **`raw_lfc_vs_col_then_row_zscore`** (`benchmarks/v2_gate_f.json`) | Raw `pdex` LFC exhibits strong inverse basal heteroscedasticity (`Spearman = -0.7152` finite / `-0.5594` pseudocount); `pdex` vs `PyDESeq2` median $\Delta$-Spearman = `0.6514` (`< 0.80`). Across the 4-suite macro (`bench1_sh`, `creeds_7`, `replogle_k562`, `zenodo_4`), `col_then_row_zscore` (`0.5418 / 0.4166 / 0.6119 / 0.5858`) outperforms `row_robust_zscore` (`0.5835 / 0.4582 / 0.5696 / 0.5239`) by **`+0.0052`** macro AUROC (`PyDESeq2` + `col_then_row_zscore` frozen). |
| **`cell_eval_2k_hvg`** (`benchmarks/v2_gates_a_d_e.json`) | Restricting to 2,000 HVGs collapses `CREEDS solid-5` gene coverage **`93.95% -> 21.85%`**, Szalai stress panel **`10/10 -> 1/10`**, and Mode C canonical targets **`8/8 -> 3/8`** (while delta MAD/std correlates with DMSO basal expression at `Spearman = 0.9830 / 0.9709`). |

> **Brief `v0.1.0` Migration Note (not a primary rival):** `v0.1.0` (`benchmarks/results_v0.1.json`) evaluated `2,763` precomputed CellGemma virtual-cell profiles (`tahoe_solid` `0.5853`, `k562_aligned` `0.5625`). `v0.2.0` pivots Layer 1 to real full-genome experimental atlases and isolates CellGemma as an optional Layer 3 plugin.

---

## 3. Benchmark 2 — Mode A Cross-Modality (`Replogle K562 / RPE1 -> tahoe_100m_full`)

### 3.1 Live Multi-Dose Retrieval (`replogle_k562` & `replogle_rpe1` → `tahoe_100m_full`, `10` Panel Genes)

| Query Pack (`M x G`) | Tahoe Dose | `wxsum_multiline` `AUROC / MRR / medRk / Top5%` | `wxsum_pan_genome` `AUROC / MRR / medRk / Top5%` | `wxcos_multiline` `AUROC / MRR / medRk / Top5%` | `naive_full_cosine_uncalibrated` `AUROC / MRR / medRk / Top5%` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`replogle_k562`** (`2,057 x 8,481`) | `0.05 uM` | `0.5731 / 0.2594 / 49.0 / 30%` | **`0.6043 / 0.3100 / 46.0 / 30%`** | `0.5753 / 0.3090 / 51.5 / 30%` | `0.5749 / 0.2626 / 48.0 / 30%` |
| **`replogle_k562`** (`2,057 x 8,481`) | **`0.5 uM`** | **`0.7109` / `0.2765` / `17.0` / `60%`** | `0.6398` / **`0.3290` / `13.0` / `60%`** | `0.6880 / 0.1961 / 23.5 / 40%` | `0.6606 / 0.3282 / 15.5 / 60%` |
| **`replogle_k562`** (`2,057 x 8,481`) | `5.0 uM` | `0.4938 / 0.2618 / 47.0 / 30%` | `0.5293` / **`0.3581`** / `56.5 / 40%` | `0.4892 / 0.2599 / 68.5 / 30%` | `0.5371 / 0.2926 / 43.5 / 40%` |
| **`replogle_rpe1`** (`2,393 x 8,712`) | `0.05 uM` | `0.5991 / 0.3075 / 68.5 / 30%` | **`0.6193`** / `0.2669 / 79.0 / 40%` | `0.5930 / 0.3076 / 67.0 / 30%` | `0.5968 / 0.2887 / 73.5 / 40%` |
| **`replogle_rpe1`** (`2,393 x 8,712`) | **`0.5 uM`** | **`0.6053` / `0.3208` / `21.5` / `40%`** | `0.5754 / 0.3189 / 59.5 / 40%` | `0.6042` / **`0.3247`** / `23.0` / **`50%`** | `0.5416 / 0.3157 / 143.0 / 40%` |
| **`replogle_rpe1`** (`2,393 x 8,712`) | `5.0 uM` | `0.5831 / 0.1988 / 78.0 / 40%` | `0.5287 / 0.3087 / 88.0 / 30%` | **`0.5913`** / `0.2272 / 64.5 / 40%` | `0.5557 / 0.3136 / 94.0 / 40%` |

*(Full all-shared known-target sweep at `5.0 uM` `wxsum_pan_genome`: `replogle_k562` `n=154` genes `AUROC=0.4882`, `MRR=0.1511`, `Top-5% 26.6%`; `replogle_rpe1` `n=165` genes `AUROC=0.4893`, `MRR=0.2140`, `Top-5% 24.9%`.)*

### 3.2 Clean Live Biological Positive Controls & Coverage Honesty (`replogle_k562 -> tahoe_100m_full`)

- **`MTOR` (`0.5 uM` multiline, `high`):** **`#1 AZD-8055`** (`tau = +97.50`, `49/50` lines), **`#3 Rapamycin`** (`+95.63`, `47/50`), **`#10 Temsirolimus`** (`+82.73`, `41/50`). At `5.0 uM` multiline: **`#1 Rapamycin`** (`+98.67`, `48/50`), **`#2 Temsirolimus`** (`+98.16`, `48/50`).
- **`XPO1` (`0.5 uM` & `5.0 uM` multiline, `high`):** **`#1 Selinexor`** (`tau = +98.89`, `45/50` at `0.5 uM`; `tau = +95.39`, `41/50` at `5.0 uM`).
- **`PSMB5` (`0.05/0.5/5.0 uM`):** **`#1 Bortezomib (0.05 uM)`** (`tau = +89.08`, `38/50` multiline; `+98.83` pan), **`#1 Ixazomib citrate (0.5 uM pan)`** (`+97.83`; `#4 Bortezomib`), **`#1 Ixazomib citrate (5.0 uM pan)`** (`+95.07`).
- **`BCR` (`5.0 uM` multiline, `high`):** **`#2 Ponatinib`** (`tau = +93.24`, `36/50` lines).
- **Coverage honesty (`HDAC1`/`HSP90AA1`):** `HDAC1` and `HSP90AA1` are absent from the `K562_essential` knockdown panel (`2,057` genes); `HDAC3` (`abstain`, `#29 Tucidinostat`, `#37 Panobinostat`), `DHFR` (`abstain`, `#23 Pemetrexed`, `#71 Methotrexate`), `AURKB` (`abstain`), and `TOP2A` (`abstain`) are reported transparently without forcing low-signal rankings.

### 3.3 Symmetric Head-to-Head vs `SigCom LINCS` (`K = 225` Strict 1:1 `InChIKey-27` Universe)

| Engine (`K = 225` shared universe, `benchmarks/v2_gate_f.json`) | `Macro AUROC` | `MRR` | `Median Best Rank` | `n_genes_with_positives` | Catalog Breadth & Mitigation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SigCom LINCS`** *(External Leader)* | **0.8344** | **0.6774** | **1.0** | `8` | `33,608+` L1000 compounds (remote bulk lookup) |
| **PhenoCel `tahoe_100m_full` (`5 uM col_then_row_z`)** | `0.6321` | `0.3227` | `7.0` | `9` | `379` Tahoe drugs; mitigate breadth via **`phenocel pack import lincs`** (`local_import_only`) |

---

## 4. Benchmark 3 — Mode B Disease Reversal (`Zenodo-4` Primary + `CREEDS-7` Legacy)

### 4.1 Primary Modern scRNA-seq Suite: `DrugReflector` Zenodo-4 (`CC-BY-4.0`, `10.5281/zenodo.16921906`)

All 4 tumor-to-normal / diseased-to-healthy transition signatures (`ball_pro_b`, `breast_er`, `breast_her2`, `breast_tn`; `69.72%–70.52%` gene coverage on `tahoe_100m_full`, polarity assertions `4/4 PASS`) evaluated live across all `379` Tahoe drugs at `5.0 uM` (using the open-access `CC-BY-4.0` Zenodo signature archive strictly; Cellarity software/weights are excluded):

| Method (`tahoe_100m_full` `5.0 uM`, `379` drugs, macro 4 cohorts) | `AUROC` | `Best Rank` | `Median Rank` | `Hit@25` | `Hit@50` | `Recall@50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`wxcos_multiline_consensus`** | **0.5835** | 18.50 | **119.75** | 0.50 | **1.00** | 0.1190 |
| `xsum_binary_multiline` | 0.5800 | 17.50 | 123.25 | 0.50 | **1.00** | 0.1329 |
| `wxsum_multiline_consensus` | 0.5773 | 18.75 | 122.00 | 0.50 | **1.00** | 0.1190 |
| **`tf_regulons_ccby4_ulm`** *(zero-taint `415` active TFs)* | **0.5576** | **14.75** | 178.75 | **0.75** | **1.00** | 0.1052 |
| `pathway_ulm_offline` *(64 Hallmark+PROGENy)* | 0.5347 | 21.25 | 159.88 | 0.50 | **1.00** | **0.1409** |
| `wxsum_pan_genome` | 0.5331 | 29.75 | 186.75 | **0.75** | 0.75 | 0.1052 |
| `naive_full_cosine_uncalibrated` | 0.5144 | 29.00 | 176.13 | 0.75 | 0.75 | 0.1270 |

Per-cohort `wxcos_multiline_consensus` / `tf_regulons_ccby4_ulm` highlights: `zenodo_ball_pro_b` (`0.6214` `#1` / `0.6594` `#2`), `zenodo_breast_er` (`0.5708` `#3` / `0.5397` `#9`), `zenodo_breast_her2` (`0.6070` `#36` / `0.5228` `#12`), `zenodo_breast_tn` (`0.5348` `#34` / `0.5086` `#36`).

### 4.2 Legacy Microarray Suite: `CREEDS-7` (`CC-BY-4.0`) & Symmetric `SigCom LINCS` Disclosure

- **Full-genome coverage jump:** `tahoe_100m_full` achieves **`93.55%`** mean gene coverage on `CREEDS solid-5` vs **`21.85%`** in `cell_eval` 2k HVGs.
- **`CREEDS solid-5` (`K = 225` shared universe `Tahoe ∩ LINCS`, `5.0 uM`):**

| Method (`CREEDS solid-5`, `K = 225`) | `AUROC` | `Best Rank` | `Hit@25` | `Hit@50` | `Recall@50` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SigCom LINCS`** *(External Leader, `v2_gate_f.json`)* | **0.6446** | **37.80** | 0.60 | 0.60 | — |
| **PhenoCel `pathway_ulm_offline`** | **0.4913** | 55.60 | 0.20 | 0.40 | 0.1651 |
| **PhenoCel `tf_regulons_ccby4_ulm`** | 0.4770 | 50.00 | **0.80** | **0.80** | **0.2416** |
| PhenoCel `xsum_binary_multiline` | 0.4410 | 72.80 | 0.20 | 0.40 | 0.0756 |
| PhenoCel `wxsum_pan_genome` | 0.4032 | 53.60 | 0.20 | 0.60 | 0.1041 |
| PhenoCel `wxcos_multiline_consensus` | 0.3932 | 79.80 | 0.20 | 0.40 | 0.0889 |
| PhenoCel `naive_full_cosine_uncalibrated` | 0.3807 | 60.00 | 0.20 | 0.40 | 0.0622 |

> **Symmetric disclosure & brief `v0.1.0` migration note:** `SigCom LINCS` (`33K+` bulk L1000) leads on legacy microarray `CREEDS solid-5` (`0.6446` vs `0.4913` `pathway_ulm_offline`); PhenoCel mitigates this directly via local `phenocel pack import lincs`. *(Brief `v0.1.0` note: `v0.1.0` virtual-cell baseline sat at `0.5053` shared / `0.5080` native on `solid-5`, motivating the pivot to Experimental-First.)*

---

## 5. Benchmark 4 — Reliability, 2-Column Viability, Tara Proof, Latency & MCP v2 Security

### 5.1 Experimental Viability — 2 Strictly Separated Columns (NEVER Blended)

| Metric / Policy | **Column A: `commercial_safe` Default** (`live_pack_v0.2`) | **Column B: `academic_nc` Opt-In** (`--include-prism-24q2 --allow-non-commercial`, `v2_gate_f.json`) |
| :--- | :--- | :--- |
| **Upstream Source & Legal Tier** | **`EmeraldBay` 5d growth (`CC-BY-4.0`)** + decoupled Szalai (`acute_stress_z`, `prolif_arrest_z`) | **`PRISM 24Q2 + EmeraldBay`** union (`academic_nc`, Broad DepMap Portal Terms April 2, 2026) |
| **Coverage (Tara `not_measured` preserved)** | `emeraldbay`: **`91/91`** measured; `tahoe_100m_full`: **`33/1,137`** (`11/379` drugs) measured + **`1,104`** `not_measured` | **`270/379`** measured (`267` PRISM + `11` EmeraldBay) + **`109`** `not_measured` |
| **Pan-Cytotoxic vs TKI Separation** | Decoupled Szalai orthogonality at `5 uM`: `r = -0.2633` (`4` `acute_stress_z > 3`, `3` `prolif_arrest_z > 3`) | **`ROC-AUC = 1.0000`** (`pan_tox` & `driver_selectivity`) vs Szalai `0.5762` (`acute`) / `0.2619` (`prolif`) |
| **Indication Policy Impact** | `oncology`: **`0`** excluded (**`0.0` recall drop**); `non_oncology`: `4` pan-cytotoxics excluded (**`0` leaks remaining**) | `non_oncology` Top-20 pan-cytotoxic contamination: **`12.86% -> 0.00%`** |

### 5.2 Null Noise Abstention (`100` Queries, Seed `20260402`) & Mode C Live Probes

| Evaluation Axis | Exact Measured Result (`benchmarks/results_v0.2.json`) |
| :--- | :--- |
| **100-Query Gaussian Null Abstention** | `wxsum_pan_genome`: **`100%`** (`100/100`, median `max|tau| = 33.47`, `0` false `|tau|=100`); `wxsum_multiline_consensus`: **`98%`** (`98/100` abstain + `2` `low`, median `60.26`, `0` false `|tau|=100`); `pathway_ulm_offline`: **`95%`** (`95/100` abstain + `5` `moderate`, median `78.07`, `0` false `|tau|=100`, matching nominal BH-FDR `0.05`). |
| **Mode C Live Probes & Gate D1 (`mRNA != TKI`)** | `replogle_k562` `EGFR down` & `GPNMB up`: **`abstain`** (`basal_status="not_measured"`, `n_results=0`). `tahoe_100m_full` `EGFR down` (`basal=6.332`, `#1 Panobinostat`) & `GPNMB up` (`basal=1.391`, `#1 Ponatinib`): `high` with mandatory `mRNA != TKI` notice (`4/4` probes). **Gate D1 refutation (`20` EGFR TKIs):** `AUROC = 0.5183` (`erlotinib #248`, `osimertinib #702`, `gefitinib #1874`). |

### 5.3 Tara Rule (`not_measured != 0.0`) Quantitative Distortion Proof

- **Zero silent zero-imputation across all 4 official packs:** `tahoe_100m_full` (`2,771,379` `NaN` in `gene_de`, `1,104` viability `not_measured`), `emeraldbay` (`299,101` `NaN` in `gene_de`, `149` basal `not_measured`), `replogle_rpe1` (`213` `+inf` sanitized to `NaN` in `ATF3`/`CCL2`), `replogle_k562` (`0` `inf`), with **`0`** silently imputed to `0.0`.
- **Controlled `NaN` vs `0.0`-imputation distortion (`25` Tahoe queries):** Imputing `NaN -> 0.0` inflates denominators by `3.22%`, distorts query $L_2$ norm by `1.64%`, introduces up to **`0.1334`** (`wxsum`) / **`0.0703`** (`wxcos`) raw score error, and **perturbs Top-20 rankings on `12/25` (`48%`) queries** (min Top-20 Jaccard **`0.6667`** in `wxsum`, **`0.8182`** in `wxcos`).

### 5.4 Live CPU Latencies, Air-Gapped Privacy & Hardened MCP v2 Security

| Operational / Security Metric (`benchmarks/results_v0.2.json`) | Measured Value | Target / Budget |
| :--- | :---: | :---: |
| Cold load `tahoe_100m_full` (`237.863 MiB`) | `1,712.23 ms` (`1.71 s`) | `< 5 s` |
| Mode A (`pan_genome` / `50-line consensus`) | **`70.71 ms`** / **`209.11 ms`** | `< 1 s` |
| Mode B (`pan wxsum` / `pathway_ulm` / `50-line wxsum`) | **`40.06 ms`** / **`68.90 ms`** / **`211.64 ms`** | `< 1 s` |
| Mode C (`target`) & $O(1)$ `explain_match` (Modes A / B / C) | **`29.25 ms`** · **`57.52 / 45.69 / 31.53 ms`** | `< 1 s` |
| Air-gapped outbound socket audit (`list_packs`, `search`, `reverse`, `target`, `explain`) | **`0` outbound sockets** | `0` |
| MCP `simulate_perturbation` compact handle payload | **`2,711 bytes`** | `<= 4,096 bytes` |
| `ProvenanceBlockV2` count per screening response | **`1` (root only)** *(vs `26` in `v0.1`)* | `1` |
| `export_report` sandbox adversarial traversal suite (incl. symlinks) | **`18 / 18` (`100%`) rejected, `0` escapes** | `100%` |

---

## 6. Benchmark 5 — Layer 3 `google/cellgemma-e4b` (`virtual_cell_gpu`) Capabilities & Limits

All Layer 3 predictions are isolated behind `PerturbationPredictor` (`Apache-2.0`, `commercial_safe`), always tagged `EvidenceTier="virtual_cell_gpu"`, `wet_lab_equivalent=False`, and capped at `ConfidenceStatus="moderate"` (`$0.00` additional GPU cost in `V2-S8`):

| Gate (Artifact) | Verdict | Exact Key Metrics & Honest Limits |
| :--- | :---: | :--- |
| **`V2-Gate-B3`** (`COMPOUND_001` anonymization, `v2_gate_b3.json`) | **`PASS_STRUCTURAL_GENUINE`** | `300` tasks (`$0.4502 <= $0.50`): `PDS_cos` above-chance retention **`99.60%`**, `DES top-100` **`99.27%`**, $\Delta$-Spearman (`residual_delta`) **`97.25%`**, `Top-50 RBO_0.9` **`98.98%`**; `unseen_in_tahoe_and_l1000 (n=10)`: `89.21%` $\Delta$-Spearman / `98.85%` `RBO_0.9`. |
| **Gate A** (`v2_gates_a_d_e.json`) | **PASS** | Zero catastrophic memorization leakage (`seen 0.5833` vs `unseen 0.5815`); `intracellular_oncology 0.6348` vs `neuro_cardiovascular 0.5387`. |
| **Gate B** (`v2_gates_b_c.json`) | **`PARTIAL`** | `B1` `RPE1` CRISPRi **`PASS`** (`PDS_cos=0.7494`, `p=2.33e-8`, tissue-diff `top300 rho=0.3617`); `B2a` Dual-CRISPRi **`PARTIAL`** (`linear_composition_only`, `rho=0.1393`); `B2b` Dual-Drug **`PASS`** (`rho=0.4422`, `wet_lab_combinatorial_ground_truth_benchmarked=False`). |
| **Gate C** (`v2_gates_b_c.json`) | **`PASS`** | `1.912x` dose contrast (`p=1.82e-12`), oncology fold `5/0.05` Spearman **`0.6406`**, `3x3` diagonal `5.0->5.0 PDS=0.928`. Caveat: `acute_stress_z` plateaus at `5.0 uM` (`2.12` at `0.5 uM` vs `2.07` at `5.0 uM`). |
| **Gate 5** (`s3b_gate5_quantization.json`) | **Split Policy** | Mandatory `BNB_SKIP_MODULES` (`lm_head` + `85` PLE linears in `bf16`): **`nf4`** (`9.02 GB`) default local small-molecule; **`int8`** (`10.78 GB`) recommended for local CRISPRi (`nf4` `k562_crispr` RBO retention `71.16%`: `0.2639` vs `0.3709`); `bf16` (`14.40 GB`) reference. |
| **Gates 1–3** (`s1b_gates_1_2_3.json`) | **PASS** | `vllm` winner (`99.995%` syntax valid, `268.31 tok/s`); K562→Tahoe UMI renorm `12,142.0 -> 1,543.0` over `18,127` shared genes (`99.869%` UMI mass retained). |
