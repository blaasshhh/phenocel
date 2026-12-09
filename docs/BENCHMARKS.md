# PhenoCel v0.1 — Scientific Benchmarks & Validation Monograph

> **Research-Use-Only Notice:** PhenoCel outputs are *in silico* computational hypotheses generated from `google/cellgemma-e4b` (~49% biological signal ceiling across 32 held-out partitions; ~51% of biological perturbation variance remains uncaptured *in silico*). They are intended exclusively for preclinical research hypothesis generation and are **NOT** intended for clinical diagnosis, prognosis, or medical decision-making. Wet-lab experimental validation is required.

This document provides the complete, auditable validation record for **PhenoCel `v0.1`**. Every numerical result reported here traces 1:1 to the frozen JSON artifacts committed under `benchmarks/`—principally [`benchmarks/results_v0.1.json`](../benchmarks/results_v0.1.json) and its companion summaries (`s1b_gates_1_2_3.json`, `s2a_gate4_catalog_summary.json`, `s2b_index_build_summary.json`, `s3a_scoring_latency.json`, `s3b_gate5_quantization.json`, `s3c_mode_b_cohorts_v0.1.json`, and `s4b_mcp_biomcp_e2e.json`). Following 2026 computational biology standards (Ahlmann-Eltze et al., *Nature Methods* 2025; Virtual Cell Challenge), global absolute-expression Pearson correlation is strictly prohibited and never reported as a primary evaluation metric.

---

## 1. Overview, Provenance & Reproducibility Anchors

### 1.1 Frozen Model, Indexing & Lineage Alignment Parameters

All `v0.1` reference indices were generated offline on Modal (`NVIDIA L40S`, 48 GB VRAM) from the open-weight foundation model `google/cellgemma-e4b` under its verified non-conversational residual prompt contract (`docs/SCIENTIFIC_METHODOLOGY.md`):

| Parameter | Frozen `v0.1` Value | Verification Source |
| :--- | :--- | :--- |
| Foundation model | `google/cellgemma-e4b` | Hugging Face (Apache-2.0) |
| Pinned commit revision | `6212145e0131d3744171739ea5232afc6aaa7c76` | `results_v0.1.json` |
| Index serving engine & precision | `vllm==0.34.0`, `bfloat16` (`transformers==5.22.2`, `torch==2.14.0+cu130`) | Gate 1 (`s1b_gates_1_2_3.json`, `s2b_index_build_summary.json`) |
| Sampling parameters | `temperature=0.7`, `top_p=0.95`, `top_k=64`, `max_new_tokens=4096`, `max_model_len=12288` | Gate 3 (`s1b_gates_1_2_3.json`) |
| Replicates per perturbation | `n_repeats = 5` over fixed `control_cell_indices = [0, 1, 2, 3, 4]` | Gate 3 (`s1b_gates_1_2_3.json`) |
| Small-molecule concentration | `0.5 uM` | Gate 2 (`s1b_gates_1_2_3.json`) |
| `tahoe_solid` context | `2,763` drugs x `19,720` genes; native `1,543.0` UMI; decoder `tahoe` | `s2b_index_build_summary.json` |
| `k562_aligned` context | `3,191` perturbations (`2,763` drugs + `428` CRISPRi) x `18,127` shared genes; K562 drug controls renormalized `12,142.0 -> 1,543.0` UMI (`99.869%` mean UMI mass retained; `100/100` cells preserve exact top-1,000 `Source:` rank order); decoders `tahoe` (drugs) and `k562` (CRISPRi) | Gate 2 & Gate 4 (`s2a_gate4_catalog_summary.json`, `s2b_index_build_summary.json`) |
| Empirical null calibration | Directed all-vs-all (`self_pairs_excluded=True`), `Q=301` tail-refined Hazen quantile grid (`float32`), `max |delta_tau| <= 0.0470` (`tahoe_solid`) / `<= 0.0462` (`k562_aligned`) in `|tau| >= 95` tail (`mean <= 0.0016`) | `manifest.json`, `s2b_index_build_summary.json` |
| `k562_aligned` mixed-modality null diagnostic | `all_perturbations_in_context` (`n=3,191`) vs `drugs_only` (`n=2,763`) on `stage1_xsum_n150`: `promiscuity_pearson = 0.9912`, `theta95 = 32.77` vs `33.24` | `k562_aligned/manifest.json` |
| S2B batch generation quality audit | `29,770 / 29,770` generations (`0` errors), `66,800,816` tokens (`1,679.29 tok/s`, `8.98 perts/min` per L40S worker), `head500_malformed_token_rate = 0.0192%` (`99.981%` valid), full-sequence `0.3807%`, `264` late-tail repetition loops cleaned via left-to-right first-occurrence deduplication | `s2b_index_build_summary.json` |
| Catalog curation (Gate 4) | `2,763` drugs (`2,759 core_clinical` [`2,315 Launched` + `444 Phase 3`] + `4 benchmark_anchor` [`JQ1-(+)`, `OTX015`, `NVP-AUY922`, `barasertib`]; `2,548` with MoA; `312` exact / `332` atomic MoA classes `>=2` in `core_clinical`; `67` retained via `qc_incompatible=True` fallback) + `428` CRISPRi genes (`291` Open Targets `MONDO_0004992` `26.09`, `188` Broad clinical targets, `14/14` Benchmark 2) | `s2a_gate4_catalog_summary.json` |

### 1.2 Cryptographic Provenance & SHA-256 Trust Anchors (`v0.1`)

`IndexRegistry` verifies downloaded artifacts against pinned `manifest.json` SHA-256 digests (`PINNED_MANIFEST_SHA256["v0.1"]`) before exposing any index to scoring:

| Artifact Path | Size (Bytes) | SHA-256 Digest |
| :--- | ---: | :--- |
| `v0.1/tahoe_solid/manifest.json` | 273,665 | `187427285eb4da09f7e2d0d49b5f419a9ed72fa64da69e6637cbc53ab0e945b5` |
| `v0.1/tahoe_solid/metadata.parquet` | 282,104 | `4da90bfd25993914be6d27c29dfb5f3d9b5bae503d1b4d7c63ddaeb3b824fe7f` |
| `v0.1/tahoe_solid/stage1_ranks.npz` | 13,227,493 | `e530f478b53b392f6ff15636384c12758adffa949f8252e3e273124d20f9c05a` |
| `v0.1/tahoe_solid/stage2_lfc.npy` | 108,972,848 | `5024258b601921ca58e58af67668bf3c470f8ea92c14fd44dc2ce6e1233255fc` |
| `v0.1/tahoe_solid/null_distributions.npz` | 22,907,687 | `36a455bc0cfd199a02676abb25f189564db68ae4848b86d843227310f35fa8f4` |
| `v0.1/k562_aligned/manifest.json` | 251,405 | `004f87204adfc7a3b01aa6f65fc3f6bed40a76a54c3841759079ca424c1091ec` |
| `v0.1/k562_aligned/metadata.parquet` | 320,597 | `82bcdadb39060db31e16a5f8cb0e7f0c3d86dac496bd435dbdf26996cf9f6b6a` |
| `v0.1/k562_aligned/stage1_ranks.npz` | 51,621,492 | `43ad9211cb47b82e45790949d3f225b60f68f8a4e0629abdc71ada241fad1738` |
| `v0.1/k562_aligned/stage2_lfc.npy` | 115,686,642 | `f49e8c4aebea8893c195756f9fa804b3010bae191e4f8f93524059d0e4cc0ea7` |
| `v0.1/k562_aligned/null_distributions.npz` | 26,705,614 | `83a953cb1f7d463362be190880ef4c76e10098270db72caf21721ac3973a872f` |
| `benchmarks/s3c_mode_b_cohorts_v0.1.json` | 510,656 | `cade6b3f6282e7787fbe663fcfdd486b8d0fd7e7dee85caebf479f6a9904d27e` |
| `google/cellgemma-e4b` `controls_sample.json` | — | `3b8508d709bff931693c7b917a8bee043f42a37cd3e4fe1d0d99ded6516dd935` |
| `benchmarks/results_v0.1.json` | 6,933,889 | `2f754e297c17ed0b7ad1afe3f26a61f69f58d73dab20cc034881da7a81dc7ff7` |

### 1.3 Intrinsic Scientific Limitations

1. **~49% biological signal ceiling:** Across 32 held-out benchmarks reported for `google/cellgemma-e4b`, roughly half of achievable perturbation variance remains uncaptured *in silico*.
2. **OOD generalization decay:** Official Tahoe Pearson $\Delta$ drops from `0.76 +/- 0.01` (*Unseen Pert./Cell*) to `0.56 +/- 0.02` (*Unseen Perturbation*) and `0.56 +/- 0.01` (*Unseen Mechanism*); K562 CRISPRi (Nadig/Replogle) Pearson $\Delta$ is `0.45 +/- 0.02`.
3. **Monoculture context & PK/ADME blindness:** Both contexts model monoculture cancer cell lines without immune microenvironment, clonal heterogeneity, pharmacokinetics/ADME, or direct binding affinities ($K_d$, $\text{IC}_{50}$).
4. **Basal-zero non-negativity floor:** Because Stage 2 `ExpressionDecoder` applies a non-negativity soft-clamp (`predicted_expr >= 0.0`), targets with zero basal expression across all 5 indexed control cells (e.g., `EGFR = 0.000` in K562; `GPNMB = 0.000` in Tahoe control cells `[0..4]`) cannot emit negative Stage 2 LFCs.

---

## 2. Benchmark 1 — MoA Self-Retrieval & A-Priori Biological Stratification

Leave-one-out Mechanism-of-Action (MoA) self-retrieval was evaluated over the Broad Drug Repurposing Hub `core_clinical` cohort (`N = 2,759`: `2,315 Launched` + `444 Phase 3`; `2,544` with MoA annotations and `215` unannotated distractors) under strictly frozen empirical $\tau$-scores (pre-stratum calibration) across both `non_toxic_z_le_2` (viability-controlled) and `all` pools, and under both `exact_moa_ge2` and `atomic_moa_list_ge2` label definitions.

### 2.1 Global `core_clinical` Ablation (`tahoe_solid` & `k562_aligned`)

#### `tahoe_solid` (`tau_background_n = 2,762`)

| Stratum (`n_pool`) | Label Mode (`classes` / `queries`) | Method | Macro AUROC | Micro AUROC | Macro R@10 | Query R@10 | Macro MRR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `non_toxic_z_le_2` (`2,096`) | `exact_moa_ge2` (`252` / `1,561`) | **`stage1_xsum_n150_tau`** | **0.5826** | **0.5358** | **0.0714** | **0.0528** | **0.1144** |
| `non_toxic_z_le_2` (`2,096`) | `exact_moa_ge2` (`252` / `1,561`) | `stage1_xcos_n150_tau` | 0.5848 | 0.5360 | 0.0685 | 0.0505 | 0.1076 |
| `non_toxic_z_le_2` (`2,096`) | `exact_moa_ge2` (`252` / `1,561`) | `stage2_xsum_n150_tau` | 0.5766 | 0.5371 | 0.0664 | 0.0514 | 0.1047 |
| `non_toxic_z_le_2` (`2,096`) | `exact_moa_ge2` (`252` / `1,561`) | `stage2_xsum_n150_raw` | 0.5595 | 0.5279 | 0.0266 | 0.0189 | 0.0454 |
| `non_toxic_z_le_2` (`2,096`) | `exact_moa_ge2` (`252` / `1,561`) | `naive_full_cosine_{raw_lfc,zscore}` | 0.5673 | 0.5286 | 0.0626 | 0.0479 | 0.1072 |
| `non_toxic_z_le_2` (`2,096`) | `atomic_moa_list_ge2` (`281` / `1,734`) | **`stage1_xsum_n150_tau`** | 0.5697 | 0.5299 | 0.0642 | 0.0493 | **0.1162** |
| `non_toxic_z_le_2` (`2,096`) | `atomic_moa_list_ge2` (`281` / `1,734`) | `stage1_xcos_n150_tau` | **0.5723** | **0.5301** | **0.0674** | 0.0492 | 0.1101 |
| `non_toxic_z_le_2` (`2,096`) | `atomic_moa_list_ge2` (`281` / `1,734`) | `stage2_xsum_n150_tau` | 0.5681 | 0.5335 | 0.0655 | 0.0502 | 0.1067 |
| `non_toxic_z_le_2` (`2,096`) | `atomic_moa_list_ge2` (`281` / `1,734`) | `stage2_xsum_n150_raw` | 0.5577 | 0.5208 | 0.0248 | 0.0181 | 0.0470 |
| `non_toxic_z_le_2` (`2,096`) | `atomic_moa_list_ge2` (`281` / `1,734`) | `naive_full_cosine_{raw_lfc,zscore}` | 0.5561 | 0.5209 | 0.0613 | 0.0458 | 0.1080 |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | **`stage1_xsum_n150_tau`** | 0.5853 | 0.5402 | 0.0702 | 0.0488 | **0.1106** |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | `stage1_xcos_n150_tau` | **0.5870** | 0.5417 | 0.0712 | 0.0478 | 0.1025 |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | `stage2_xsum_n150_tau` | 0.5818 | **0.5443** | 0.0713 | **0.0495** | 0.1060 |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | `stage2_xsum_n150_raw` | 0.5611 | 0.5276 | 0.0254 | 0.0196 | 0.0455 |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | `naive_full_cosine_{raw_lfc,zscore}` | 0.5733 | 0.5367 | **0.0720** | 0.0471 | 0.1089 |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | **`stage1_xsum_n150_tau`** | 0.5786 | 0.5349 | 0.0711 | 0.0462 | **0.1176** |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | `stage1_xcos_n150_tau` | **0.5806** | 0.5360 | 0.0734 | 0.0458 | 0.1117 |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | `stage2_xsum_n150_tau` | 0.5735 | **0.5399** | **0.0736** | **0.0473** | 0.1130 |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | `stage2_xsum_n150_raw` | 0.5548 | 0.5235 | 0.0293 | 0.0191 | 0.0466 |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | `naive_full_cosine_{raw_lfc,zscore}` | 0.5642 | 0.5305 | 0.0731 | 0.0445 | 0.1152 |

#### `k562_aligned` Diagnostic (`small_molecule`, `tau_background_n = 3,190`)

| Stratum (`n_pool`) | Label Mode (`classes` / `queries`) | Method | Macro AUROC | Micro AUROC | Macro R@10 | Query R@10 | Macro MRR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `non_toxic_z_le_2` (`2,534`) | `exact_moa_ge2` (`297` / `1,935`) | **`stage1_xsum_n150_tau`** | **0.5613** | **0.5520** | 0.0706 | 0.0471 | 0.1036 |
| `non_toxic_z_le_2` (`2,534`) | `exact_moa_ge2` (`297` / `1,935`) | `stage1_xcos_n150_tau` | 0.5594 | 0.5475 | 0.0643 | 0.0438 | 0.0973 |
| `non_toxic_z_le_2` (`2,534`) | `exact_moa_ge2` (`297` / `1,935`) | `stage2_xsum_n150_tau` | 0.5578 | 0.5479 | **0.0739** | **0.0481** | 0.1037 |
| `non_toxic_z_le_2` (`2,534`) | `exact_moa_ge2` (`297` / `1,935`) | `stage2_xsum_n150_raw` | 0.5467 | 0.5487 | 0.0306 | 0.0223 | 0.0548 |
| `non_toxic_z_le_2` (`2,534`) | `exact_moa_ge2` (`297` / `1,935`) | `naive_full_cosine_{raw_lfc,zscore}` | 0.5562 | 0.5431 | 0.0705 | 0.0452 | **0.1049** |
| `non_toxic_z_le_2` (`2,534`) | `atomic_moa_list_ge2` (`321` / `2,126`) | **`stage1_xsum_n150_tau`** | 0.5664 | **0.5440** | 0.0725 | 0.0451 | 0.1106 |
| `non_toxic_z_le_2` (`2,534`) | `atomic_moa_list_ge2` (`321` / `2,126`) | `stage1_xcos_n150_tau` | 0.5666 | 0.5403 | 0.0659 | 0.0413 | 0.1030 |
| `non_toxic_z_le_2` (`2,534`) | `atomic_moa_list_ge2` (`321` / `2,126`) | `stage2_xsum_n150_tau` | **0.5673** | 0.5412 | **0.0775** | **0.0458** | 0.1096 |
| `non_toxic_z_le_2` (`2,534`) | `atomic_moa_list_ge2` (`321` / `2,126`) | `stage2_xsum_n150_raw` | 0.5483 | 0.5384 | 0.0314 | 0.0217 | 0.0592 |
| `non_toxic_z_le_2` (`2,534`) | `atomic_moa_list_ge2` (`321` / `2,126`) | `naive_full_cosine_{raw_lfc,zscore}` | 0.5568 | 0.5357 | 0.0752 | 0.0438 | **0.1123** |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | **`stage1_xsum_n150_tau`** | **0.5625** | **0.5497** | 0.0640 | 0.0437 | 0.1011 |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | `stage1_xcos_n150_tau` | 0.5604 | 0.5453 | 0.0592 | 0.0412 | 0.0951 |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | `stage2_xsum_n150_tau` | 0.5595 | 0.5461 | **0.0672** | **0.0444** | 0.1006 |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | `stage2_xsum_n150_raw` | 0.5437 | 0.5470 | 0.0267 | 0.0204 | 0.0524 |
| `all` (`2,759`) | `exact_moa_ge2` (`312` / `2,119`) | `naive_full_cosine_{raw_lfc,zscore}` | 0.5569 | 0.5412 | 0.0643 | 0.0420 | **0.1019** |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | **`stage1_xsum_n150_tau`** | 0.5690 | **0.5432** | 0.0691 | 0.0427 | **0.1114** |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | `stage1_xcos_n150_tau` | **0.5693** | 0.5391 | 0.0636 | 0.0398 | 0.1044 |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | `stage2_xsum_n150_tau` | 0.5687 | 0.5413 | **0.0737** | **0.0433** | 0.1088 |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | `stage2_xsum_n150_raw` | 0.5483 | 0.5393 | 0.0293 | 0.0201 | 0.0566 |
| `all` (`2,759`) | `atomic_moa_list_ge2` (`332` / `2,319`) | `naive_full_cosine_{raw_lfc,zscore}` | 0.5589 | 0.5360 | 0.0717 | 0.0413 | 0.1113 |

**Key findings:**
1. In the viability-controlled `tahoe_solid` primary cohort (`non_toxic_z_le_2`, `exact_moa_ge2`), `stage1_xsum_n150_tau` outperforms `naive_full_cosine_{raw_lfc,zscore}` across every primary metric (`+0.0152` Macro AUROC, `+0.0072` Micro AUROC, `+0.0088` Macro R@10, `+0.0049` Query R@10, `+0.0072` Macro MRR).
2. Empirical catalog $\tau$-calibration is essential to prevent score-magnitude collapse in Stage 2 `XSum`: in `tahoe_solid` (`all`, `exact_moa_ge2`), calibrating `stage2_xsum_n150_raw -> stage2_xsum_n150_tau` produces a **2.81x rescue in Macro R@10** (`0.0254 -> 0.0713`) and a **2.33x rescue in Macro MRR** (`0.0455 -> 0.1060`).

### 2.2 A-Priori Biological Stratification (S3C, `core_clinical`, Frozen $\tau$)

Because Broad Hub `core_clinical` (`N = 2,759`) mixes oncology/epigenetic agents with CNS/cardiovascular GPCR drugs and non-human anti-infectives whose targets are absent in monoculture cancer lines, we pre-registered three strictly *a-priori* stratification axes (zero post-hoc score filtering, primary evaluation mode `query_stratum_over_full_cohort_pool` preserving a fixed candidate denominator across strata, `exact_moa_ge2`):

| Context (`non_toxic_z_le_2`) | Stratification Axis & Stratum | `n_drugs` (`classes`) | `stage1_xsum_n150_tau` mAUC | `stage1_xsum_n150_tau` mR10 | `naive_full_cosine_raw_lfc` mAUC | Delta mAUC (`s1 - naive`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `tahoe_solid` (`n_pool=2,096`) | Target expr: `expressed_target` (`mean >= 0.10`) | 485 (`116`) | **0.5910** | **0.0792** | 0.5481 | **+0.0429** |
| `tahoe_solid` (`n_pool=2,096`) | Target expr: `low_or_unexpressed_target` | 892 (`182`) | 0.5624 | 0.0609 | 0.5606 | +0.0018 |
| `tahoe_solid` (`n_pool=2,096`) | Target expr: `no_annotated_human_target` | 719 (`149`) | 0.5738 | 0.0625 | 0.5643 | +0.0094 |
| `tahoe_solid` (`n_pool=2,096`) | Domain: `intracellular_oncology_proliferative_epigenetic` | 365 (`54`) | **0.6353** | **0.1160** | 0.5795 | **+0.0558** |
| `tahoe_solid` (`n_pool=2,096`) | Domain: `neuro_cardiovascular_gpcr_ion_channel` | 724 (`75`) | 0.5323 | 0.0568 | 0.5357 | -0.0034 |
| `tahoe_solid` (`n_pool=2,096`) | Domain: `anti_infective_non_human_target` *(chemical prior)* | 228 (`25`) | 0.6423 | 0.0560 | 0.6413 | +0.0010 |
| `tahoe_solid` (`n_pool=2,096`) | Domain: `other_metabolic_immune_or_unannotated` | 779 (`98`) | 0.5768 | 0.0619 | 0.5661 | +0.0107 |
| `k562_aligned` (`n_pool=2,534`) | Target expr: `expressed_target` (`mean >= 0.10`) | 481 (`140`) | **0.5851** | **0.0823** | 0.5636 | **+0.0216** |
| `k562_aligned` (`n_pool=2,534`) | Target expr: `low_or_unexpressed_target` (`705` zero) | 1,178 (`206`) | 0.5273 | 0.0534 | 0.5292 | -0.0019 |
| `k562_aligned` (`n_pool=2,534`) | Target expr: `no_annotated_human_target` | 875 (`173`) | 0.5725 | 0.0720 | 0.5717 | +0.0008 |
| `k562_aligned` (`n_pool=2,534`) | Domain: `intracellular_oncology_proliferative_epigenetic` | 441 (`61`) | **0.6110** | **0.0804** | 0.5755 | **+0.0355** |
| `k562_aligned` (`n_pool=2,534`) | Domain: `neuro_cardiovascular_gpcr_ion_channel` | 853 (`87`) | 0.5451 | 0.0753 | 0.5445 | +0.0006 |
| `k562_aligned` (`n_pool=2,534`) | Domain: `anti_infective_non_human_target` | 283 (`25`) | 0.6024 | 0.0399 | 0.5802 | +0.0222 |
| `k562_aligned` (`n_pool=2,534`) | Domain: `other_metabolic_immune_or_unannotated` | 957 (`124`) | 0.5399 | 0.0688 | 0.5501 | -0.0102 |

**Critical biological and methodological takeaways:**
- **Active target domain lift:** Restricting to expressed human targets (`>= 0.10`) or intracellular oncology/proliferative/epigenetic pathways yields strong biological separation (`+0.0578` Macro AUROC gap between expressed and unexpressed targets in `k562_aligned`; `mAUC = 0.6353`, `uAUC = 0.5760`, `mR10 = 0.1160`, `+0.0558` over naive cosine in `tahoe_solid` `non_toxic_z_le_2`, and `+0.0696` in `all` [`0.6348` vs `0.5652`, `n = 488`]). Conversely, GPCR/neuro-cardiovascular drugs sit near random (`0.5323`–`0.5451`), reflecting absent receptor signaling in monoculture tumor cells.
- **Anti-infective chemical prior disclosure:** In `tahoe_solid`, `anti_infective_non_human_target` achieves `mAUC = 0.6423`, but naive full-transcriptome cosine scores `0.6413` (`+0.0010`; `-0.0100` in `all` [`0.6206` vs `0.6306`]) with low `mR10 = 0.0560`. Because bacterial/viral targets do not exist in human cells, this clustering reflects a shared SMILES chemical-scaffold prior rather than genuine human target biology.
- **Transcriptional activity (`TAS` analog) & support dilution:** `stage1_mean_directional_stability` suffers severe support-size dilution in `tahoe_solid` `non_toxic_z_le_2` (`Pearson(stability, stage1_nnz) = -0.4607`, `Spearman = -0.4708`). In contrast, `stage2_l2_norm` ($\|\frac{1}{N}\sum_m \Delta_m\|_2$) naturally combines amplitude and replicate directional coherence while remaining nearly orthogonal to cytotoxicity (`Pearson(stage2_l2_norm, viability_stress) = +0.0594` in `tahoe_solid` and `-0.0672` in `k562_aligned`). Across `stage2_l2_norm` quartiles (`Q1 -> Q4`) in `tahoe_solid` `non_toxic_z_le_2`, `stage1_xsum_n150_tau` achieves `mAUC = 0.5547 / 0.5643 / 0.5762 / 0.5669` (`query_over_full`) and rises to `0.6002` (`mR10 = 0.1301`) in `Q4_highest` (`within_stratum_pool`; `0.6148` in `all`).

---

## 3. Benchmark 2 — Lineage-Aligned Positive Controls (`CRISPR -> Drug`), Lineage Misalignment Ablation & Head-to-Head vs `SigCom LINCS`

### 3.1 K562 Aligned Positive Controls (`14` CRISPRi Queries / `11` Biological Axes / `20` Canonical Inhibitors)

All 14 canonical K562 CRISPRi knockdowns were queried against all `2,763` small molecules in `k562_aligned` (`Mode A`, direction `"mimic"`):

#### Dual-Space & Empirical $\tau$ Calibration Ablation (`11` Independent Axes, `N = 2,763` Drugs)

| Scoring Space & Calibration | 11-Axis `MRR_best` | 11-Axis `MRR_mean` | Median Best Rank (`Pct`) | Top-1% (`<=28`) | Top-5% (`<=138`) | Top-10 | `tau > 80` Rate | 13-Row `MRR_best` | 14-Query `MRR_best` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`stage1_xsum_n150` (`tau`)** | **0.1255** | **0.0665** | **234.0 (`8.44%`)** | 18.2% | 27.3% | **18.2%** | **63.6%** | **0.1067** | **0.1008** |
| `stage1_xcos_n150` (`tau`) | 0.1125 | 0.0618 | 349.0 (`12.60%`) | 18.2% | 36.4% | 18.2% | 54.5% | 0.0959 | 0.0902 |
| `stage1_xsum_n100` (`tau`) | 0.0956 | 0.0517 | 253.0 (`9.12%`) | **22.7%** | 31.8% | 18.2% | 59.1% | 0.0815 | 0.0775 |
| `stage1_xcos_n100` (`tau`) | 0.1125 | 0.0609 | 394.0 (`14.23%`) | 18.2% | **40.9%** | 18.2% | 54.5% | 0.0958 | 0.0900 |
| `stage2_xsum_n150` (`tau`) | 0.0094 | 0.0073 | 525.5 (`18.99%`) | 9.1% | 18.2% | 0.0% | 13.6% | 0.0083 | 0.0091 |
| `stage2_xcos_n150` (`tau`) | 0.0113 | 0.0067 | 692.5 (`25.04%`) | 13.6% | 18.2% | 0.0% | 22.7% | 0.0098 | 0.0110 |
| `stage1_xsum_n150` (`raw`) | 0.0116 | 0.0076 | 841.0 (`30.41%`) | 9.1% | 40.9% | 0.0% | 59.1% | 0.0104 | 0.0100 |
| `stage2_xsum_n150` (`raw`) | 0.0077 | 0.0046 | 1,054.0 (`38.12%`) | 9.1% | 27.3% | 0.0% | 13.6% | 0.0069 | 0.0064 |

- **Primary Stage 1 advantage:** `stage1_xsum_n150` (`tau`) achieves **13.4x higher 11-axis MRR** than Stage 2 `stage2_xsum_n150` (`tau`) (`0.1255` vs `0.0094`; median best rank `234.0` vs `525.5`).
- **Empirical $\tau$ calibration advantage:** Calibrating `stage1_xsum_n150` against the real `drug x drug` empirical null matrix yields **10.8x higher 11-axis MRR** than uncalibrated raw `XSum` (`0.1255` vs `0.0116`; median best rank `234.0` vs `841.0`).

#### Per-Query Breakdown (`stage1_xsum_n150` with Empirical $\tau$, `N = 2,763` Drugs)

| CRISPRi Query | Biological Axis | Best Canonical Inhibitor | Rank / `2,763` | Percentile | $\tau$-Score | Viability Stress `Z` (`Severity`) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `MTOR` | MTOR | Sirolimus | **1** | 0.00% | +93.10 | -0.68 (`none`) |
| `PSMB5` | PSMB5 (Proteasome) | Bortezomib *(Carfilzomib `#15`, `#4` under `Z<=3`)* | **3** | 0.07% | +99.32 | +5.37 (`high`; Carfilzomib +2.27 `moderate`) |
| `RRM1` | RRM1/RRM2 | Hydroxyurea | **31** | 1.09% | +43.62 | +0.24 (`none`) |
| `RRM2` | RRM1/RRM2 | Hydroxyurea | **66** | 2.35% | +95.32 | +0.24 (`none`) |
| `AURKB` | AURKB | Barasertib | **160** | 5.76% | +87.60 | +0.84 (`none`) |
| `HDAC1` | HDAC1/HDAC2 | Panobinostat *(Vorinostat `#507`)* | **170** | 6.12% | +89.83 | +0.84 (`none`) |
| `HDAC2` | HDAC1/HDAC2 | Panobinostat *(Vorinostat `#231`)* | **210** | 7.57% | +82.06 | +0.84 (`none`) |
| `TOP2A` | TOP2A | Doxorubicin *(Etoposide `#2,689`)* | **234** | 8.44% | +85.84 | +0.01 (`none`) |
| `HSP90AA1` | HSP90AA1 | Tanespimycin *(Luminespib `#542`)* | **305** | 11.01% | +91.02 | +0.66 (`none`) |
| `ABL1` | BCR-ABL1 | Imatinib *(Dasatinib `#1,935`, Nilotinib `#2,296`)* | **413** | 14.92% | +82.80 | +1.15 (`none`) |
| `DHFR` | DHFR | Methotrexate | 777 | 28.10% | +50.98 | +1.63 (`none`) |
| `XPO1` | XPO1 | Selinexor | 956 | 34.58% | +38.01 | +3.28 (`high`) |
| `MYC` | MYC (BET/BRD4) | Birabresib (`OTX015`) *(JQ1 `#2,484`)* | 1,609 | 58.22% | +30.73 | +3.16 (`high`) |
| `BCR` | BCR-ABL1 | Imatinib | 1,625 | 58.80% | +3.62 | +1.15 (`none`) |

**Proteasome cytotoxicity guardrail audit (`PSMB5`):** Both `crispr_PSMB5` (`Z = +3.26`, `high`) and `Bortezomib` (`Z = +5.37`, `high`) trigger Szalai stress markers (`+ATF3`, `+ATF4`, `+GADD45A`, `+HSPA1A`). Enabling `exclude_high_toxicity=True` (`72` drugs excluded) removes `Bortezomib` and non-proteasome high-stress confounders (`carbenicillin` `#4`, `isoetharine` `#5`), retaining proteasome inhibitors `MLN9708` (ixazomib, `Z = +1.90` `none`) at **#1 (`tau = +99.72`)** and elevating `Carfilzomib` (`Z = +2.27` `moderate`) from **#15 to #4 (`tau = +97.61`)**.

### 3.2 Lineage Misalignment Ablation (`k562_aligned` vs `k562` CRISPRi -> `tahoe_solid`)

Querying the exact same 14 K562 CRISPRi knockdowns against `tahoe_solid` drugs over the strict `shared_18127` gene intersection (zero-padding forbidden) demonstrates severe biological degradation when cellular lineage is mismatched:

| Condition (`stage1_xsum_n150` with Empirical $\tau$) | 11-Axis `MRR_best` | Median Best Rank (`Pct`) | `tau > 80` Rate | 14-Query `MRR_best` | One-Sided Paired Wilcoxon (`best_rank`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`k562_aligned`** (lineage-aligned) | **0.1255** | **234.0 (`8.44%`)** | **63.6%** | **0.1008** | — |
| **`k562` CRISPRi -> `tahoe_solid`** (misaligned) | 0.0073 | 826.0 (`29.87%`) | 0.0% | 0.0060 | 11 axes: **`p = 0.0415`** (`9/11` improved); 13 rows: **`p = 0.0402`** (`10/13`); 14 queries: **`p = 0.0247`** (`11/14`) |
| **Relative degradation** | **17.2x MRR collapse** | **+592.0 worse median rank** | **-63.6 pp** | **16.8x MRR collapse** | Statistically significant (`p < 0.05`) across all three groupings |

### 3.3 Solid-Tumor Lineage & Mode C Smoke Checks (`EGFR` & `GPNMB`)

- **`EGFR` solid-tumor vs K562 negative control:** Basal expression is `0.8947` (`100%` of 100 cells) in `tahoe_solid` vs `0.0000` (`0%`) in `k562_aligned`. In `tahoe_solid`, Mode C `direction="down"` yields `2,753` eligible compounds (`Erlotinib` rank `#202`, `EGFR LFC = -0.1934`, `tau = +92.72`; `Osimertinib` `#693`, `LFC = -0.0871`; `Gefitinib` `#1,833`, `LFC = -0.0390`), and the EGFR inhibitor trio exhibits coherent 14-gene MAPK/PI3K effector concordance (mean pairwise LFC cosine `0.7545`, mean `stage1_xsum_n150` $\tau = +16.91$). In `k562_aligned`, Mode C `EGFR down` returns `0` eligible drugs (soft-clamp non-negativity floor on basal `0.0`), and MAPK concordance collapses (`cosine = 0.4799`, `stage1_xsum_n150` $\tau = -6.98$).
- **`GPNMB` basal-zero soft-clamp behavior (`tahoe_solid`):** Across all 100 `tahoe` control cells, `GPNMB` has mean expression `0.001313` (`4/100` positive cells `[36, 78, 85, 93]`, **`0/5` in the indexed panel `control_cell_indices = [0, 1, 2, 3, 4]`**). Consequently, `stage2_lfc[:, GPNMB]` has `n_pos = 2,763`, `n_neg = 0`, `p50 = +0.000354` (`mean_delta_global` + non-negativity soft-clamp). Mode C `direction="down"` with `strict_sign=True` deterministically returns `0` hits (surfacing an explicit basal-zero warning in MCP/CLI/HTML), whereas `direction="up"` recovers `#1 capecitabine` (`target_specificity = 0.740`, `LFC = +0.0164`, `tau = +100.0`) and `#2 betamethasone-butyrate-propionate` (`spec = 0.166`, `LFC = +0.0039`, `tau = +99.96`).

### 3.4 Symmetric Head-to-Head vs `SigCom LINCS` (`L1000 Consensus 2021`, `K = 1,870`)

We compared PhenoCel (`k562_aligned`) head-to-head against experimental `SigCom LINCS` (`l1000_mean_xpr` [7,502 genes] -> `l1000_mean_cp` [33,608 compounds]) over an auditable strict 1:1 compound bijection (`K = 1,870` unique molecules anchored via `LINCS2020/compoundinfo_beta.txt`: `1,371` InChIKey-27, `471` exact name/alias, `3` merged synonyms, `9` `BRD-K`, `16` unclaimed InChIKey-14; `4` multi-UUID drugs, `15` collision pairs excluded; `20/20` canonical inhibitors matched via exact InChIKey-27). Notably, `BCR` is **absent** from `l1000_mean_xpr` (`13/14` CRISPR genes covered), and `l1000_xpr` contains **`0/14` K562 CRISPR signatures** for this panel.

#### Summary Over `11` Common Biological Axes (`K = 1,870` Shared Molecules)

| Metric / Operational Property | PhenoCel `stage1_xsum_n150_tau` (`common13`) | `SigCom LINCS` `top_150` | `SigCom LINCS` `top_250` | Leader |
| :--- | :---: | :---: | :---: | :--- |
| Axis-level head-to-head wins (`11` axes) | **6 / 11** *(5-5-1 vs `top_250`)* | 5 / 11 | 5 / 11 (1 tie) | **PhenoCel** *(Wilcoxon `p = 0.4746 / 0.4609`)* |
| Mean best percentile (lower is better) | **15.38%** (`mean rank 288.4`) | 17.16% (`321.6`) | 18.15% (`340.2`) | **PhenoCel** |
| `MRR_best` | 0.1430 (`MRR_mean 0.0771`) | **0.2700** (`0.1983`) | **0.3163** (`0.2225`) | **`SigCom LINCS`** |
| Median best rank (`Pct`) | 154.0 (`8.19%`) | **61.0 (`3.21%`)** | **39.0 (`2.03%`)** | **`SigCom LINCS`** |
| `Top-1%` (`<=19`) / `Top-5%` (`<=94`) | 22.7% / 27.3% | **45.5% / 54.5%** | **45.5% / 54.5%** | **`SigCom LINCS`** |
| Panel CRISPR / K562 coverage | **14/14 (`BCR` included; K562 aligned)** | 13/14 (`BCR` absent; `0/14` K562) | 13/14 (`BCR` absent; `0/14` K562) | **PhenoCel** |
| Zero-shot novel SMILES & offline CPU | **Yes** | No (lookup only; online API) | No (lookup only; online API) | **PhenoCel** |
| Query latency (`top_k=25` / `limit=25` per tail) | **`10.42 ms` P50 / `10.99 ms` P95** *(cold `25.81 ms`)* | `676.2 ms` P50 / `910.9 ms` P95 *(server `369.0 ms`; `limit=40000`: `6,476.2 ms`)* | — | **PhenoCel (`64.9x` faster offline)** |

#### Per-Axis Best Rank Comparison (`K = 1,870`)

| Axis | PhenoCel Best Rank (`Pct`) | `SigCom LINCS top_150` (`Pct`) | `SigCom LINCS top_250` (`Pct`) | Winner (`vs top_150` / `vs top_250`) |
| :--- | ---: | ---: | ---: | :--- |
| `MTOR` | **1** (`0.00%`) | 2 (`0.05%`) | **1** (`0.00%`) | **PhenoCel** / Tie |
| `PSMB5` | **2** (`0.05%`) | 3 (`0.11%`) | 3 (`0.11%`) | **PhenoCel** / **PhenoCel** |
| `RRM1/RRM2` | 33 (`1.71%`) | **1** (`0.00%`) | **1** (`0.00%`) | `SigCom LINCS` / `SigCom LINCS` |
| `AURKB` | **115** (`6.10%`) | 736 (`39.33%`) | 720 (`38.47%`) | **PhenoCel** / **PhenoCel** |
| `HDAC1/HDAC2` | **127.5** (`6.77%`) | 881 (`47.08%`) | 893.5 (`47.75%`) | **PhenoCel** / **PhenoCel** |
| `TOP2A` | 154 (`8.19%`) | **9** (`0.43%`) | **9** (`0.43%`) | `SigCom LINCS` / `SigCom LINCS` |
| `HSP90AA1` | **200** (`10.65%`) | 1,019 (`54.47%`) | 1,193 (`63.78%`) | **PhenoCel** / **PhenoCel** |
| `BCR-ABL1` (`ABL1`) | **254** (`13.54%`) | 593 (`31.67%`) | 616 (`32.91%`) | **PhenoCel** / **PhenoCel** |
| `DHFR` | 526 (`28.09%`) | **61** (`3.21%`) | **39** (`2.03%`) | `SigCom LINCS` / `SigCom LINCS` |
| `XPO1` | 674 (`36.01%`) | **1** (`0.00%`) | **1** (`0.00%`) | `SigCom LINCS` / `SigCom LINCS` |
| `MYC` (BET/BRD4) | 1,086 (`58.05%`) | **232** (`12.36%`) | **266** (`14.18%`) | `SigCom LINCS` / `SigCom LINCS` |

---

## 4. Benchmark 3 — Gate 5 Local Quantization (`bf16` vs `int8` vs `nf4`)

Because `google/cellgemma-e4b` (`Gemma4ForCausalLM`) stores its ~19,881 atomic HGNC gene tokens across massive Per-Layer Embedding (PLE) tables (`vocab_size = 282,240`, `tie_word_embeddings = true`), all quantized configurations **mandatorily keep `BNB_SKIP_MODULES` in `bfloat16`**: `lm_head`, `embed_tokens`, `embed_tokens_per_layer`, `per_layer_model_projection`, `per_layer_input_gate`, and `per_layer_projection`. Automated layer audits verified **100% PASS** (`623/623` parameters on `cuda:0`, `2` embeddings + `1` `lm_head` + `85/85` PLE linears preserved in `bfloat16`; `132/132` attention + `126/126` MLP linears quantized).

### 4.1 Experimental Protocol, Hardware Footprint & Chance Baseline

Evaluated on `NVIDIA L40S` (`torch==2.15.0+cu132`, `transformers==5.25.0`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`) across a 50-perturbation stratified panel (`25 tahoe_solid + 15 k562_drugs + 10 k562_crispr`) x `n_repeats = 2` (`400/400` tasks, `0` errors, `1.7905` GPU-hours, `$3.491` gross) at `max_new_tokens = 4096` (`temperature = 0.7`, `top_p = 0.95`, `top_k = 64`, independent seeds per configuration) plus a deterministic 128-token greedy probe (`do_sample = False`):

| Configuration | Model VRAM (`GB`) | Peak VRAM (`bs=25, pad=4914`) | 32-Step Decode Probe (`s/step` / `tok/s`) | Full-Run Throughput (`tok/s`) | PLE/Embedding `bf16` Audit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16` (`ref` / `ceiling`) | 14.40 | 34.27 | `0.0705 s/step` (`354.6 tok/s`, `1.00x`) | `232.6` / `216.3` | PASS (`623/623` `cuda:0`) |
| `int8` (LLM.int8()) | 10.78 | 35.64 | `0.2029 s/step` (`123.2 tok/s`, **`2.88x` slower**) | `84.1` | PASS (`85/85` PLE `bf16`) |
| `nf4` (4-bit NF4, `bf16` compute) | **9.02** | **28.90** | **`0.0614 s/step`** (`407.0 tok/s`, **`1.15x` faster**) | `175.0` | PASS (`85/85` PLE `bf16`) |

**Collapsed zero-residual chance verification:** Primary Perturbation Discrimination Score (PDS) is computed **intra-stratum** on Stage 2 `residual_delta` ($\hat{\mathbf{y}} - \mathbf{b}_{\text{global}}$), ensuring an exact collapsed-model chance baseline of **`PDS L1 = 0.5000` and `PDS 1-cos = 0.5000`** (whereas pooling uncentered predicted LFCs across strata leaks `mean_delta_global` and inflates a collapsed model to `0.6731 / 0.6727`).

### 4.2 Perturbation Fidelity vs `bf16_ref` (`benchmarks/s3b_gate5_quantization.json`)

| Metric (vs `bf16_ref`, `N = 50` Perturbations) | `bf16_ceiling` (Stochastic Roof) | `int8` (`% of Ceiling`) | `nf4` (`% of Ceiling`) |
| :--- | :---: | :---: | :---: |
| Primary intra-stratum `residual_delta` `PDS L1` | 0.9736 | 0.9688 (**99.51%**) | 0.9674 (**99.36%**) |
| Primary intra-stratum `residual_delta` `PDS 1-cos` | 0.9933 | 0.9911 (**99.78%**) | **0.9978 (100.45%)** |
| `residual_delta` $\Delta$-Spearman (emitted DEGs) | 0.6761 | 0.6711 (**99.26%**) | 0.6747 (**99.78%**) |
| `residual_delta` $\Delta$-Pearson (emitted DEGs) | 0.8291 | 0.8257 (`99.59%`) | 0.8282 (`99.89%`) |
| `DES_stage1` (directional DEG recovery) | 0.7546 | 0.7459 (`98.84%`) | 0.7453 (`98.77%`) |
| Stage 1 `Top-50 RBO_0.9` (norm, overall) | 0.4778 | **0.4768 (99.79%)** | 0.4479 (**93.73%**) |
| — `tahoe_solid` (`n=25`) `Top-50 RBO_0.9` | 0.5068 | 0.5141 (`101.4%`) | 0.5152 (`101.7%`) |
| — `k562_drugs` (`n=15`) `Top-50 RBO_0.9` | 0.5010 | 0.5309 (`106.0%`) | 0.4584 (`91.5%`) |
| — `k562_crispr` (`n=10`) `Top-50 RBO_0.9` *(caveat)* | 0.3709 | **0.3026 (`81.6%`)** | **0.2639 (`71.2%`)** |
| Greedy 128-tok probe `Top-50 RBO_0.9` (mean / `ABL1`) | 1.0000 | **0.7686 / `0.8483`** | 0.5219 / **`0.2538`** |
| Downstream `DualSpaceScorer` `tau` Spearman $\rho$ (overall) | 0.9467 | **0.9650** | 0.9408 |
| Downstream `DualSpaceScorer` `Top-25 Jaccard` (overall) | 0.6185 | **0.6419** | 0.6218 |
| Downstream `k562_crispr` (`all` / Mode A `drugs-only`) `tau` $\rho$ | 0.8950 / 0.8765 | **0.9343 / 0.9225** | 0.8599 / 0.8339 |

- **Cross-engine consistency diagnostic:** Comparing Gate 5 `bf16_ref` (`transformers==5.25.0`, `n_repeats=2`) against the production `v0.1` index (`vllm==0.34.0`, `n_repeats=5`) across all 50 perturbations yields stratum-centered LFC `PDS 1-cos = 0.9844`, `PDS L1 = 0.9800`, and downstream `DualSpaceScorer` `tau` Spearman $\rho = 0.9443$ (`Top-25 Jaccard = 0.5828`).
- **Finalized Gate 5 Split Policy (`CLOSED`):** At `temperature = 0.7` and `n_repeats = 2`, the stochastic `bf16_ceiling` itself reaches `Top-50 RBO_0.9 = 0.4778` (`< 0.75` literal threshold, making literal `RBO >= 0.75` mathematically unattainable -> literal gate = `bf16_only`). Under relative stochastic-ceiling retention (`>= 90%` of `bf16_ceiling` on PDS, RBO, and $\Delta$-Spearman), both `int8` and `nf4` pass globally, with a documented CRISPRi ordinal-head dispersion caveat in `nf4` (`k562_crispr` `RBO = 0.2639` [`71.2%`] and greedy `ABL1 RBO = 0.2538` vs `int8` `0.3026` [`81.6%`] / `0.8483`). PhenoCel therefore adopts a **split precision policy**:
  1. **`nf4` (default local small-molecule, 12–16 GB GPU):** `9.02 GB` weights, `1.15x` faster 32-step decode than `bf16`, mandatory `BNB_SKIP_MODULES`, explicit `precision_warning`.
  2. **`int8` (high-fidelity local CRISPRi, 16 GB GPU):** preserves ordinal CRISPRi head (`81.6%` stochastic ceiling, `0.8483` greedy `ABL1`), trading `2.88x` slower decode.
  3. **`bf16` (reference / publication, >= 24 GB GPU):** exact unquantized reference.

---

## 5. Benchmark 4 — Mode B Clinical Disease Reversal (`CREEDS / GEO` + `Open Targets 26.09`) & Cytotoxicity Confounding Audit

### 5.1 Pre-Registered Human Cancer Cohorts & Mathematical Fairness Contract

Seven human tumor-vs-normal transcriptomic cohorts were selected deterministically from `CREEDS disease_signatures-v1.0.json` (Wang et al., *Nature Communications* 2016; ordered by `|Characteristic Direction|` descending; `min(n_ctrl, n_pert) >= 4`, `>= 150` context-mapped genes per polarity) and paired against non-circular small-molecule clinical ground truth from `Open Targets 26.09` (`Disease.drugAndClinicalCandidates`, `drugType == "Small molecule"`, exact primary-name matching prioritized ahead of synonyms to eliminate ChEMBL synonym collisions):

| Cohort | Context | `CREEDS` / `GEO` | `MONDO` | `n_ctrl / n_pert` | Context Coverage | PhenoCel Top-25 Reversal:Aggravation Ratio | Shared-Universe Positives (`APPROVAL` / `Phase 3+`) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `hcc` | `tahoe_solid` | `dz:663` / `GSE39791` | `MONDO_0007256` | `72 / 72` | 89.7% (`276↑ / 262↓`) | **1.78x** (`37.4 vs 21.0`) | `4 / 40` |
| `colorectal` | `tahoe_solid` | `dz:595` / `GSE24514` | `MONDO_0005575` | `15 / 34` | 93.1% (`265↑ / 291↓`) | **1.62x** (`48.7 vs 30.1`) | `9 / 44` |
| `breast` | `tahoe_solid` | `dz:1071` / `GSE61304` | `MONDO_0007254` | `4 / 57` | 88.8% (`265↑ / 266↓`) | **1.38x** (`26.6 vs 19.2`) | `36 / 91` |
| `nsclc` | `tahoe_solid` | `dz:734` / `GSE51852` | `MONDO_0005233` | `4 / 28` | 90.8% (`171↑ / 374↓`) | **2.12x** (`7.1 vs 3.4`) | `16 / 66` |
| `melanoma` | `tahoe_solid` | `dz:117` / `GSE3189` | `MONDO_0005105` | `7 / 45` | 93.0% (`268↑ / 289↓`) | **1.48x** (`51.1 vs 34.6`) | `8 / 23` |
| `cml` | `k562_aligned` | `dz:403` / `GSE11889` | `MONDO_0011996` | `20 / 27` | 84.5% (`318↑ / 189↓`) | **1.33x** (`84.9 vs 64.0`) | `7 / 25` |
| `aml` | `k562_aligned` | `dz:783` / `GSE9476` | `MONDO_0018874` | `10 / 19` | 83.4% (`223↑ / 273↓`) | **2.69x** (`120.1 vs 44.7`) | `11 / 53` |

**Fairness contract:** Full-permutation metrics (`AUROC`, `best_rank`, `median_rank`) are computed over the identical fixed universe (`K = 1,870` shared molecules or full native catalog) with `strict_sign = False`; Szalai-guardrailed variants relegate flagged drugs into a second tier at the bottom of the permutation without dropping compounds or shrinking `|P|`. Actionable short-list metrics (`Hit@25/50`, `Recall@25/50`) use strict-sign reversers (`tau < 0` in PhenoCel, `z-sum < 0` in `SigCom LINCS`) divided by fixed `|P|`.

### 5.2 Clinical Reversal Performance (`K = 1,870` Shared Universe & Native Catalogs)

#### `all_7_cohorts` Macro — `APPROVAL` & `APPROVAL + PHASE_3` (`K = 1,870`)

| Method (`K = 1,870`) | `APPROVAL` AUROC | `APPROVAL` Hit@25 / R@25 | `APPROVAL` Hit@50 / R@50 | `Phase 3+` AUROC | `Phase 3+` Hit@50 / R@50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`PhenoCel` `stage1_xsum_n150` (unfiltered)** | 0.5493 | **57.1%** / 0.0616 | **71.4% / 0.1062** | 0.5276 | **100.0% / 0.0616** |
| `PhenoCel` `stage1_xsum_n150` (`Z <= 3.0`) | 0.4884 | 42.9% / 0.0576 | **71.4%** / 0.0933 | 0.4847 | **100.0%** / 0.0594 |
| `PhenoCel` `stage1_xsum_n150` (`Z <= 2.0`) | 0.4889 | 42.9% / 0.0398 | **71.4%** / 0.0755 | 0.4808 | **100.0%** / 0.0532 |
| `PhenoCel` `stage2_lfc_xsum_n150` (unfiltered) | 0.5071 | 42.9% / 0.0408 | 42.9% / 0.0408 | 0.4931 | 100.0% / 0.0310 |
| `Naive full cosine (raw LFC reversed)` | 0.4942 | 28.6% / 0.0129 | 42.9% / 0.0327 | 0.4668 | 100.0% / 0.0305 |
| **`SigCom LINCS` `top_150`** | **0.5726** | 28.6% / 0.0258 | 57.1% / 0.0958 | 0.5344 | 71.4% / 0.0515 |
| **`SigCom LINCS` `full_signature`** | **0.5699** | 42.9% / **0.0635** | 42.9% / 0.0972 | **0.5412** | 71.4% / 0.0573 |

#### Lineage Sub-Macros (`K = 1,870`, `APPROVAL`) & Native Catalog Comparison (`2,763` vs `33,608`)

| Evaluation Slice (`APPROVAL`) | PhenoCel `stage1_xsum_n150` (unfiltered) | `SigCom LINCS` `top_150` | `SigCom LINCS` `full_signature` | Symmetric Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `myeloid_leukemias_2` (`K = 1,870`) | **AUROC 0.6593**, Hit@25 **50.0%**, Hit@50 50.0% (`AML` **AUROC 0.7192**, best rank **#8**) | AUROC 0.6168, Hit@25 0.0%, Hit@50 50.0% | AUROC 0.6227, Hit@25 0.0%, Hit@50 0.0% | **PhenoCel leads** myeloid AUROC and actionable Top-25 recovery (`k562_aligned`). |
| `solid_tumors_5` (`K = 1,870`) | AUROC 0.5053, Hit@25 **60.0%**, Hit@50 **80.0%** (`melanoma` #3, `breast` #19, `nsclc` #25) | **AUROC 0.5549**, Hit@25 40.0%, Hit@50 60.0% | **AUROC 0.5488**, Hit@25 60.0%, Hit@50 60.0% | **`SigCom LINCS` leads** solid-tumor full-rank AUROC; **PhenoCel leads** Hit@50 (`80%` vs `60%`). |
| **Native catalogs** (`2,763` vs `33,608`, `all_7_cohorts`) | AUROC 0.5497, Hit@50 **57.1%**, **R@50 = 0.0535** | AUROC 0.5786, Hit@50 14.3%, R@50 = 0.0179 | AUROC **0.5815**, Hit@50 14.3%, R@50 = 0.0179 | Curated clinical catalog yields **3.0x higher actionable `R@50`** than `33,608`-compound L1000 pool. |

### 5.3 Transparent Cytotoxicity Confounding Audit (Top-25 Reversers, `K = 1,870`)

To quantify non-specific viability confounding, Top-25 reversers from both engines were audited on two complementary axes: (1) **PhenoCel's shared intrinsic `0.5 uM` Szalai stress (`viability_stress_score`) and `promiscuity_score` scale** *(note: `0.0%` under `Z <= 2.0` holds by construction of the filter; `SigCom LINCS` compounds were historically profiled mostly at `10 uM`, so this shared intrinsic scale measures whether L1000 prioritizes compounds that also induce stress at `0.5 uM`)*, and (2) **external, model-independent Broad Hub cytotoxic MoA annotation (`frac_cytotoxic_moa`)**:

| Top-25 Reverser Policy (`K = 1,870`) | Slice | Intrinsic `Z > 2.0` (`Unindicated`) | Intrinsic `Z > 3.0` (`Unindicated`) | Mean Intrinsic `Z` | Mean Promiscuity | External Broad Hub `frac_cytotoxic_moa` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SigCom LINCS` `full_signature` | `all_7_cohorts` | 21.1% (`18.9%`) | 10.3% (`9.1%`) | +0.44 | 0.039 | 2.9% |
| `SigCom LINCS` `top_150` | `all_7_cohorts` | 20.6% (`19.4%`) | 9.1% (`8.0%`) | +0.52 | 0.048 | 5.1% |
| `PhenoCel` unfiltered (`0.5 uM`) | `all_7_cohorts` | **8.0%** (`6.9%`) | 5.1% (`4.6%`) | -0.64 | 0.006 | 3.4% |
| `PhenoCel` `exclude_high_toxicity` (`Z <= 3.0`) | `all_7_cohorts` | **4.0%** (`3.4%`) | **0.0%** (`0.0%`) | -0.82 | 0.005 | 3.4% |
| `PhenoCel` `non_toxic` (`Z <= 2.0`) | `all_7_cohorts` | **0.0%** *(by construction)* | **0.0%** | -0.90 | 0.006 | 3.4% |
| `SigCom LINCS` `full` / `top_150` | `solid_tumors_5` | 24.0% / 24.8% (`20.8% / 23.2%`) | 12.0% / 11.2% | +0.50 / +0.62 | 0.029 / 0.040 | 3.2% / 5.6% |
| `PhenoCel` unfiltered / `Z <= 3.0` / `Z <= 2.0` | `solid_tumors_5` | **11.2% / 5.6% / 0.0%** | **7.2% / 0.0% / 0.0%** | -0.33 / -0.58 / -0.69 | 0.008 / 0.006 / 0.008 | **1.6% / 1.6% / 1.6%** |

Across `all_7_cohorts`, PhenoCel's `0.5 uM` profile plus transparent Szalai guardrails reduces intrinsic stress alerts in Top-25 reversers from `20.6%–21.1%` (`SigCom LINCS`) down to `8.0%` (unfiltered), `4.0%` (`Z <= 3.0`), and `0.0%` (`Z <= 2.0`) while retaining `Hit@50 = 71.4%` (`APPROVAL`) and `100.0%` (`Phase 3+`). On the external Broad Hub `frac_cytotoxic_moa` label, overall rates are comparable (`3.4%` vs `2.9%` / `5.1%`), with PhenoCel lower in solid tumors (`1.6%` vs `3.2%–5.6%`).

---

## 6. Guardrail Calibration (S3A/S3B), CPU Runtime Footprint & E2E MCP Verification

### 6.1 Empirical Guardrail Threshold Calibration (`benchmarks/results_v0.1.json`)

Default scoring and biological guardrail constants (`DEFAULT_TOP_N = 150`, `DEFAULT_RANK_METRIC = "stage1_xsum"`, `STRESS_ALERT_Z = 2.0`, `STRESS_HIGH_Z = 3.0`, `PROMISCUITY_ALERT_THRESHOLD = 0.15`) were calibrated against Broad Hub canonical cytotoxic MoA drugs (`n = 97`: proteasome, topoisomerase, tubulin, HSP, CDK, RNA polymerase, DNA synthesis) vs benign cardiovascular/metabolic MoA controls (`n = 297`: HMGCR, angiotensin, histamine, adrenergic, calcium channel):

| Guardrail Constant | Context | Flagged Fraction (`Count`) | Cytotoxic vs Benign Contrast | Empirical Justification |
| :--- | :--- | :---: | :--- | :--- |
| **`STRESS_ALERT_Z = 2.0`** (`moderate` or `high`) | `tahoe_solid` | 24.1% (`666` drugs) | Max F1 `0.4615`, Haldane **`OR = 4.48`**, Fisher **`p = 1.20e-8`** (`FPR = 14.48%`, recall `43.3%`) | Maximizes F1 contrast between cytotoxic and benign MoAs. |
| **`STRESS_ALERT_Z = 2.0`** | `k562_aligned` | 8.2% (`227` drugs), 18.2% (`78` CRISPRi) | Haldane `OR = 2.89`, Fisher `p = 3.54e-3` (`FPR = 6.40%`) | Significant enrichment at conservative FPR in K562. |
| **`STRESS_HIGH_Z = 3.0`** (`high`, `exclude_high_toxicity`) | `tahoe_solid` | 10.4% (`287` drugs) | Benign **`FPR = 4.38% (< 5%)`**, precision `70.5%`, Haldane **`OR = 9.98`**, Fisher **`p = 8.25e-12`** | Strict `< 5%` benign false-positive rate for optional filtering. |
| **`STRESS_HIGH_Z = 3.0`** | `k562_aligned` | 2.6% (`72` drugs), 7.7% (`33` CRISPRi) | Benign **`FPR = 2.02%`**, Haldane `OR = 3.19`, Fisher `p = 0.0481` | Preserves non-toxic targeted modulators while removing severe pan-stress hits. |
| **`PROMISCUITY_ALERT_THRESHOLD = 0.15`** | `tahoe_solid` / `k562_aligned` | 11.65% (`322` drugs) / 13.17% (`364` drugs), 2.10% (`9` CRISPRi) | 90th percentile = `0.163` (`tahoe_solid`) / `0.165` (`k562_aligned`) | Flags top ~12–13% pan-transcriptional hubs (e.g., `Dasatinib = 0.294` in `tahoe_solid`). |

**Short-signature `XSum` vs `XCos` calibration asymmetry (`100` sampled queries per context):**
- Under `stage1_xsum_n150`, truncating a query from `150/150` genes to `10/10` genes strictly **attenuates** extreme $|\tau|$ conservatively (`frac(|tau| >= 95)` drops from `4.67% -> 0.0004%` in `tahoe_solid` and `5.31% -> 0.00%` in `k562_aligned`; `mean |tau|` drops `48.4 -> 3.2` and `51.6 -> 1.9`).
- Under `stage1_xcos_n150`, unit-norm cosine variance **inflates** the extreme $|\tau|$ tail ~3–4x (`frac(|tau| >= 95)` jumps `3.98% -> 17.24%` in `tahoe_solid` and `5.73% -> 16.06%` symmetric / `20.93%` asymmetric `10/50` in `k562_aligned`). `DualSpaceScorer` therefore emits differentiated `undersized_warning` guidance whenever a query contains `< top_n` genes per polarity.

### 6.2 Zero-GPU CPU Runtime & Memory Footprint (`benchmarks/s3a_scoring_latency.json`)

Measured in isolated CPython `3.12.10` processes (`numpy 2.5.5`, `top_k = 25` + `MatchResult` serialization, `25` repeats per benchmark; `10` repeats cold; zero PyTorch, zero vector DB):

| Context | Cold Load (`s`) | In-Memory After Load (`MiB`) | Stable Private RAM Delta (`MiB`) | Transient CSR->CSC Peak Delta (`MiB`) | Mode A Warm `s1_xsum_n150` Core / E2E P50 (`P95`, `ms`) | Mode A Cold E2E P50 (`P95`, `ms`) | Mode B Sig `s1_xsum_n150` Core / E2E P50 (`P95`, `ms`) | Mode B Sig `s2_xsum_n150` Core P50 (`P95`, `ms`) | Mode C Single / Multi Core P50 (`P95`, `ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tahoe_solid` (`2,763 x 19,720`) | 0.221 | 21.97 | **59.03** (`<= 150`) | 78.62 | `8.79 / 9.63` (`10.04 / 10.47`) | `23.02` (`24.77`) | `4.37 / 5.15` (`5.21 / 5.84`) | `20.36` (`22.53`) | `2.39 / 2.66` (`2.75 / 2.94`) |
| `k562_aligned` (`3,191 x 18,127`) | 0.738 | 87.13 | **125.89** (`<= 150`) | 210.59 | `11.47 / 12.04` (`14.01 / 13.87`) | `28.66` (`31.87`) | `7.57 / 8.13` (`10.15 / 8.89`) | `28.27` (`30.78`) | `2.76 / 2.82` (`3.09 / 3.00`) |

### 6.3 End-to-End MCP & Composable `BioMCP` Verification (`benchmarks/s4b_mcp_biomcp_e2e.json`)

Offline integration verification (`fastmcp==4.2.6`, `mcp==2.3.0`, `biomcp-python==0.7.3`, `torch_imported = false`, `gpu_cost_usd = 0.0`) confirmed `all_core_passed = true`, `stdio_vs_http_parity.all_exact_match = true` across `mode_a_mtor` (`sirolimus #1`, `tau = +93.100822`), `mode_b_melanoma_gse3189`, `mode_c_egfr_down`, and `mode_c_gpnmb_down` (soft-clamp `0` hits), and `8/8` self-contained HTML reports passing strict offline/LF/SVG/STRING-db audits.

---

## 7. Offline Reproducibility Commands & Third-Party Licenses / Attribution

### 7.1 Offline Reproducibility Commands

**Windows PowerShell (`5.1+`):**
```powershell
# 1. Verify local indices and pinned SHA-256 trust anchors offline (Zero-GPU)
$env:PHENOCEL_OFFLINE = "1"
$env:PHENOCEL_INDEX_ROOT = ".cache/indices"
uv run --no-sync phenocel index status --format json

# 2. Run the Zero-GPU unit and integration test suite
uv run --no-sync pytest -v

# 3. Reproduce Benchmarks 1 & 2 and S3A guardrail calibration offline on CPU
uv run --no-sync python scripts/run_benchmarks.py --indices-root .cache/indices --only b1,b2,calibration

# 4. Reproduce Benchmark 1 stratification & Benchmark 4 Mode B offline from frozen fixture
uv run --no-sync python scripts/run_s3c_external_benchmarks.py --offline

# 5. Re-benchmark CPU latency and RAM footprint in isolated subprocesses
uv run --no-sync python scripts/benchmark_scoring_latency.py --indices-root .cache/indices
```

**POSIX (`bash` / `zsh`):**
```bash
export PHENOCEL_OFFLINE=1
export PHENOCEL_INDEX_ROOT=.cache/indices
uv run --no-sync phenocel index status --format json
uv run --no-sync pytest -v
uv run --no-sync python scripts/run_benchmarks.py --indices-root .cache/indices --only b1,b2,calibration
uv run --no-sync python scripts/run_s3c_external_benchmarks.py --offline
uv run --no-sync python scripts/benchmark_scoring_latency.py --indices-root .cache/indices
```

### 7.2 Third-Party Licenses & Scientific Attribution

| Resource / Method | Reference | License / Access | Role in PhenoCel `v0.1` |
| :--- | :--- | :--- | :--- |
| **`google/cellgemma-e4b`** | Google DeepMind (2026), Hugging Face `google/cellgemma-e4b` (`6212145e...`) | Apache-2.0 | Foundation perturbation model, `controls_sample.json`, `kg_sentences.json`, and Stage 2 `ExpressionDecoder` weights |
| **Broad Drug Repurposing Hub** | Corsello, S. M. et al. (2017), *Nature Medicine* 23(4), 405–408 (`20200324`) | Open academic resource (Broad Institute) | Curated clinical small-molecule catalog, MoA labels (Benchmark 1), and external cytotoxic MoA audit |
| **CREEDS (`disease_signatures-v1.0.json`)** | Wang, Z. et al. (2016), *Nature Communications* 7, 12846 | **CC-BY 4.0** | Quantitative Characteristic Direction (`CD`) human tumor-vs-normal signatures for Benchmark 4 |
| **Open Targets Platform (`26.09`)** | Ochoa, D. et al. (2023), *Nucleic Acids Research* 51(D1), D1353–D1359 | Apache-2.0 / CC0-1.0 | Cancer target catalog (`MONDO_0004992`, Gate 4) and clinical small-molecule ground truth (`drugAndClinicalCandidates`, Benchmark 4) |
| **`SigCom LINCS` / `LINCS2020`** | Evangelista, J. E. et al. (2022), *Nucleic Acids Research* 50(W1), W697–W709 | Open academic API / LINCS consortium | Experimental `L1000 Consensus 2021` external reference in Benchmarks 2 and 4 (`compoundinfo_beta.txt` bijection) |
| **CMap Empirical $\tau$-Score** | Subramanian, A. et al. (2017), *Cell* 171(6), 1437–1452 | Scientific method | Real catalog `drug x drug` empirical $\tau$-calibration (`[-100, +100]`) |
| **Viability/Stress Confounding Signature** | Szalai, B. et al. (2019), *Nucleic Acids Research* 47(19), 10010–10026 | Scientific method | 10-gene apoptosis/ISR vs proliferation `viability_stress_score` guardrail |
| **Truncated Connectivity (`XSum`/`XCos`), RBO & 2026 Perturbation Metrics** | Cheng et al. (*BMC Bioinf.* 2014); Yang et al. (*eLife* 2022); Zhang et al. (*Bioinf.* 2024); Webber et al. (*ACM TOIS* 2010); Ahlmann-Eltze et al. (*Nature Methods* 2025) | Scientific methods | Dual-space Top-$N$ scoring, Top-50 `RBO_0.9`, and `PDS`/`DES`/$\Delta$-Spearman quantization protocol |
