# PhenoCel — Empirical Backtests & Benchmark Traceability (`v0.2`)

> **Traceability Policy:** Every number below is traced 1:1 to **already closed** benchmark artifacts in this repository (`benchmarks/v2_gate_f.json`, `benchmarks/v2_gate_b3.json`, `benchmarks/v2_gates_a_d_e.json`, `benchmarks/v2_gates_b_c.json`, `benchmarks/results_v0.1.json`) and live Pack `v2` verification recorded in `docs/SESSION_LOG.md` (`V2-S4`).
>
> **Important Status Note:** Consolidated release benchmarks (`benchmarks/results_v0.2.json`) are **scheduled for `V2-S8`** (`V2-Gate-H`). No `results_v0.2.json` metrics exist yet and none are extrapolated here.
>
> **Metric Discipline:** Global absolute-expression Pearson correlation is **never** reported as a primary perturbation or quantization metric. All perturbation evaluations use **PDS**, **DES**, **$\Delta$-Spearman**, **Top-50 $\text{RBO}_{0.9}$**, **AUROC**, and **MRR**.

---

## 1. Layer 1 Experimental-First Backtests (`V2-Gate-F`, `$0` CPU)

Source: `benchmarks/v2_gate_f.json` (`25,376` genes across `14/14` Tahoe `pdex` plates × `50` cell lines + `107` `PyDESeq2` shards across `5` pan-organ lines).

| Sub-Gate | Finding & Exact Measured Metrics | Frozen `v0.2` Design Decision |
| :--- | :--- | :--- |
| **Coverage Jump** | Full-genome `pdex`/`PyDESeq2` raises `CREEDS solid-5` overlap from **`21.85%`** (`cell_eval` 2k HVGs) to **`93.95%`**, Szalai stress panel from `1/10` to **`10/10`**, and `Replogle` intersection to **`8,272`** (`K562`) / **`8,547`** (`RPE1`). | Full-genome Pack `v2` (`tahoe_100m_full`, `25,321` canonical genes). |
| **F1 (`pdex` vs `PyDESeq2`)** | Median $\Delta$-Spearman (`pdex` vs `PyDESeq2`) = **`0.6514`** (`< 0.80` interchangeability gate; median Top-50 RBO = `0.1586`) because `pdex` lacks DESeq2 library-size normalization (`+0.30` to `+0.69` positive LFC shift on cytotoxic drugs). (`pdex_finite_masked` led B10 `0.5430` vs `pydeseq2_wald_stat` `0.5329` after `col_then_row_zscore`.) | **`PyDESeq2`** frozen as primary Pack `v2` statistical ETL reference (`V2-S3`). |
| **F2 (Normalization)** | Strong inverse basal heteroscedasticity in `pdex` `log2FC`: Spearman **`-0.7152`** (`n=22,599` finite) / **`-0.5594`** (`n=22,847` pseudocount). | **`col_then_row_zscore`** frozen for Pack `v2`. |
| **F3 (Multi-Line Consensus)** | `Tukey's Trimean × L_k/(L_k+3)` per-line consensus beats pre-collapsed pan matrices: `multiline_trimean_cr_xsum` mean `CREEDS-7 / Zenodo-4` = **`0.5470`** (`0.4879` / `0.6061`); `multiline_trimean_cr_wxcos` = **`0.6141`** on continuous `Zenodo-4` (vs pan-solid `0.5793`). Top-10 scaffold redundancy = `8.0%`. | Per-line `Tukey's Trimean` shrinkage consensus + optional `murcko`/`moa` scaffold collapse. |
| **F4 (Offline Functional Space)** | Pure-NumPy `ULM`/`WMean` on `64` orthogonal commercial-safe pathways (`50` MSigDB Hallmark `CC-BY-4.0` + `14` PROGENy `Apache-2.0`; `0.31 s` for 379 drugs; `frozen_alpha_gene_weight=0.0`) beats `pan_col_row_wxsum` on `CREEDS-7` (**`0.4361`** / `WMean 0.4413` vs `0.4166`) and `Zenodo-4` (**`0.6148`** vs `0.5858`). Zero-taint `CC-BY-4.0` TF regulon subset (`414` active TFs, `24,764` edges, `0` SA/NC/GPL) reaches **`0.6494`** on `Zenodo-4` (exceeding full `CollecTRI` `0.6437`). | Offline `pathway_ulm` shipped as parallel primary space (`parallel_compact_ulm_primary_space`); full `CollecTRI` excluded from `commercial_safe`. |
| **F5 (Viability & Abstention)** | Experimental viability (`Tail-CVaR × Bulk-Sparing` on `PRISM 24Q2 + EmeraldBay` union `270/379`) separates pan-cytotoxics vs driver-selective TKIs at **`ROC-AUC = 1.0000`** vs full-genome Szalai (`acute_stress_z = 0.5762`, `prolif_arrest_z = 0.2619`). Oncology recall drop = **`0.0000`**; `non_oncology` Top-20 pan-cytotoxic contamination drops **`12.86% -> 0.00%`**. Empirical null floor (`min_fdr_bh > 0.25 or max_abs_tau < 80`) abstains on **`100/100` (`100%`)** null noise queries (median `max|tau| = 63.51`). | Experimental viability (`EmeraldBay` 5d default `commercial_safe`; `PRISM 24Q2` `academic_nc` opt-in per `V2-S3`) + indication policy + calibrated abstention. |
| **Mode A (`Replogle K562 -> Tahoe 5 uM`)** | `k562_raw__vs__tahoe_5uM_col_then_row_z` (`8,272` shared genes; `253` `+inf` in `rpe1` sanitized to `NaN`) achieves **`AUROC = 0.6321`**, **`MRR = 0.3227`**, **`med_bestRk = 7.0`** (beating `row_z` `0.5759` / `26.0`). | `col_then_row_zscore` validated for cross-modality Mode A phenocopy retrieval. |

---

## 2. Live Pack `v2` Biological Controls & Latency (`V2-S4`)

Source: `docs/SESSION_LOG.md` (`V2-S4`, live runs on compiled `tahoe_100m_full/0.2.0` [`237.86 MiB`] + `replogle_k562/0.2.0` [`42.48 MiB`]):

- **`replogle_k562_MTOR` → `tahoe_100m_full`:**
  - Pan-genome CPU latency: **`0.125 s`** (`< 1 s`).
  - 50-line consensus CPU latency: **`0.254 s`** (`< 2 s`), recovering **`#1 Rapamycin (5 uM)`** (`tau = 98.7`, `50/50` lines) and **`#2 AZD-8055 (0.5 uM)`** (`tau = 97.5`, `50/50` lines).
  - Offline `rank_metric="pathway_ulm"`: recovers **`#1 Rapamycin (0.05 uM)`** (`tau = 99.81`, `raw = 0.7931`, `confidence.status = "high"`).
- **Gaussian null noise abstention on `tahoe_100m_full`:** **`20/20` (`100%`)** in `wxsum` / multi-line consensus and **`20/20` (`100%`)** on seeds `1000..1019` (`19/20 = 95%` on independent Reviewer #2 seeds `2026..`, matching nominal BH-FDR `0.05`) in `pathway_ulm`.

---

## 3. Symmetric Anti-Hype Baselines (Where External Methods Lead)

PhenoCel explicitly reports where established baselines outperform Tahoe-100M (`379` drugs) or transcriptomics alone:

| Comparison | External Baseline Leads | PhenoCel / Tahoe-100M Metric | Source Artifact | Practical Mitigation in PhenoCel `v0.2` |
| :--- | :--- | :--- | :--- | :--- |
| **Mode B `CREEDS solid-5` (`K=225 ∩ LINCS`)** | **`SigCom LINCS` AUROC = `0.6446`** (`bestRk 37.8`) | Tahoe `multiline_trimean_cr_xsum` AUROC = **`0.4584`** (`bestRk 30.8`, `Hit@50 0.80`) | `benchmarks/v2_gate_f.json` | Run `phenocel pack import lincs` (`local_import_only`, 33K+ compounds) for broad chemical coverage. |
| **Mode A (`Replogle K562 -> Drug`)** | **`SigCom LINCS` AUROC = `0.8344`** (`MRR = 0.6774`) | Tahoe `5 uM col_then_row_z` AUROC = **`0.6321`** (`MRR = 0.3227`, `med_bestRk = 7.0`) | `benchmarks/v2_gate_f.json` | Combine Tahoe depth with local `pack import lincs` or private `pack build`. |
| **Drug–Drug 2D MoA Retrieval (`tahoe_solid`, `n=2,759`)** | **`ECFP4 Tanimoto` AUROC = `0.7536`** (`SH = 0.7091`) | Transcriptomic S1 AUROC = **`0.5833`** (`seen`) / **`0.5815`** (`unseen`; `SH = 0.5442`) | `benchmarks/v2_gates_a_d_e.json` | Chemical-transcriptomic Spearman is near zero (`0.0278` global, `0.1920` same-MoA): use `ECFP4` for 2D analog lookup and PhenoCel for scaffold-hopping / disease reversal / genetic phenocopies. |

---

## 4. Layer 3 `google/cellgemma-e4b` Gates (`V2-Gate-B3`, Gates `A–E`, Gate `5`)

| Gate | Source Artifact | Verdict & Key Measured Metrics |
| :--- | :--- | :--- |
| **`V2-Gate-B3`** (`Drug name -> COMPOUND_001`, 50 drugs × 2 arms × 3 repeats = 300 tasks, Modal `1× L40S`, `$0.4502 <= $0.50`) | `benchmarks/v2_gate_b3.json` | **`PASS_STRUCTURAL_GENUINE`** (`4/4` core strict `i != j` metrics `>= 80%`): `PDS_cos` above-chance retention **`99.60%`** (`named_vs_named 0.9831`, `named_vs_anon 0.9811`, `anon_vs_anon 0.9848`), `DES top-100` **`99.27%`**, $\Delta$-Spearman (`residual_delta`) **`97.25%`** (`LFC 100.09%`), `Top-50 RBO_0.9` **`98.98%`** (`Jaccard 100.29%`). In `unseen_in_tahoe_and_l1000 (n=10)`: `89.21%` $\Delta$-Spearman / `98.85%` `RBO_0.9`. Zero token collapse (`delta_med = 0.0`) or Szalai shift (`acute_stress_z p = 0.9422`, `prolif_arrest_z p = 0.2860`, `0` flips). Tagged `EvidenceTier="virtual_cell_gpu"`, `domain_status="zero_shot_OOD"`, `wet_lab_equivalent=False`. |
| **Gate A** (Leakage & Domain Stratification, `n=2,759`) | `benchmarks/v2_gates_a_d_e.json` | No catastrophic memorization leakage (`seen 0.5833` vs `unseen 0.5815`). Strong domains: `intracellular_oncology` (`0.6348`, `SH=0.5988`), `anti_infective` (`0.6206`); weak domain: `neuro_cardiovascular` (`0.5387`, `SH=0.5104`). |
| **Gate B** (`RPE1` & Dual Perturbations, `699/699` tasks) | `benchmarks/v2_gates_b_c.json` | **`PARTIAL`** (`B1=PASS`, `B1-sec=PASS`, `B2a=PARTIAL`, `B2b=PASS`): `RPE1` CRISPRi `PDS_cos(res)=0.7494`, `AUROC=0.7844`, $\Delta$-Spearman `top150=0.5124`, `DES top100=63.13%`, bidirectional `2×2` lineage specificity (`p=2.33e-8` / `8.49e-5`). Dual-CRISPRi `B2a`: `linear_composition_only` (`active rho=0.1393 < 0.15`). Dual-Drug `B2b`: reproducible OLS residual (`active rho=0.4422`, `p=9.77e-4`, `wet_lab_combinatorial_ground_truth_benchmarked=False`). |
| **Gate C** (Dose-Response `0.05/0.5/5.0 uM` vs Tahoe, `40` drugs) | `benchmarks/v2_gates_b_c.json` | **`PASS`**: `1.912×` dose contrast (`p=1.82e-12`), `"5 uM"` vs `"5.0 uM"` invariant (`1.0049×`, `p=0.492`), fold `5/0.05` Spearman vs real Tahoe **`0.5460`** global / **`0.6406`** oncology, `3×3` diagonal `5.0->5.0 PDS=0.928` (`p=5.81e-7`). Caveat: `acute_stress_z` plateaus at `5.0 uM` (`p=0.154`). |
| **Gate D** (Mode C & Szalai Decoupling) | `benchmarks/v2_gates_a_d_e.json` | Moderated Mode C eliminates inert false `#1` in `GPNMB:up` / `MTOR:down`, but **refutes** single-gene mRNA knockdown as TKI proxy (`20` EGFR Broad Hub: **`AUROC = 0.5183`**, `erlotinib #248`, `osimertinib #702`, `gefitinib #1874`). `acute_stress_z` and `prolif_arrest_z` are orthogonal (`r = -0.080`). |
| **Gate 5** (Local Quantization `bf16` vs `int8` vs `nf4`) | `benchmarks/s3b_gate5_quantization.json` (`v0.1`) | `nf4` (`9.02 GB`, `99.36%` PDS `L1`, `93.73%` RBO) default local small-molecule; `int8` (`10.78 GB`, `99.51%` PDS `L1`, `99.79%` RBO) local CRISPRi; `BNB_SKIP_MODULES` mandatory in `bf16` (`lm_head` + `85/85` PLE). |
