# Changelog

All notable changes to **PhenoCel** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Quantitative benchmarks and empirical decisions referenced below trace 1:1 to `benchmarks/results_v0.2.json`, `benchmarks/results_v0.1.json`, `benchmarks/s4b_mcp_biomcp_e2e.json`, and `docs/SESSION_LOG.md`.

## [0.2.0] - 2026-12-15

Major architectural release pivoting **PhenoCel** to an **Experimental-First, Virtual-Cell-Extended**, Zero-GPU, air-gapped, commercially clean, and model-agnostic inverse pharmacotranscriptomics engine, Python SDK, Typer CLI v2, hardened FastMCP v2 server, and `Agent Plugins 1.0` package (`ADRs 001–008`).

### Added

- **Experimental-First Pack `v2` Storage & 4 Official `commercial_safe` Full-Genome Atlases (`blaasshhh/phenocel-indices`, tag `v0.2`, `371.473 MiB` total):**
  - Modular memory-mapped (`numpy.memmap`) + Parquet Pack `v2` architecture (`phenocel.packs`) with strict SHA-256 trust anchors (`PINNED_MANIFEST_SHA256["v0.2"]`), zero vector-DBs, zero `duckdb`, and zero PyTorch in the core wheel:
    - `tahoe_100m_full/0.2.0` (`237.863 MiB`, `1,137` profiles = `379` drugs × `3` doses [`0.05/0.5/5.0 uM`] × `25,321` genes × `50` cell lines; `CC0-1.0` Tahoe-100M PyDESeq2 + `CC-BY-4.0` EmeraldBay 5d viability + FDA Orange Book + Open Targets `26.09`; manifest SHA-256 `4b03ae3f88326ad26d52992dc5a1d6fbe7bf902576c7b94c47cc6df741fd0d99`).
    - `replogle_k562/0.2.0` (`42.487 MiB`, `2,057` CRISPRi knockdowns × `8,481` genes; `CC-BY-4.0`; manifest SHA-256 `1bf11ecc29ba30835608fe6ec54250488e491b0b9bc751a3597e46b652191ccc`).
    - `replogle_rpe1/0.2.0` (`50.289 MiB`, `2,393` CRISPRi knockdowns × `8,712` genes; `CC-BY-4.0`; `213` non-finite `+inf` entries in `ATF3`/`CCL2` sanitized to IEEE-754 `NaN` [`not_measured`]; manifest SHA-256 `5a8a83e47ffd8218c537f4816ea05e854299b04f884c2abc376ae2580b5235b7`).
    - `emeraldbay/0.2.0` (`40.835 MiB`, `91` treatments incl. combinations × `25,321` genes × `52` cell lines + `91/91` 5-day experimental viability; `CC-BY-4.0`; manifest SHA-256 `6da6cf77f77f0c316a2ca6b12c143f327c5ccad62ecc6c4fe616945b77d9fe12`).
  - **BYO Pack Builder & Local LINCS Importer:** `phenocel pack build` (ingesting `DESeq2`/`edgeR`/`limma`/`.h5ad`/`cell-eval2` DE tables into local Pack `v2` bundles) and `phenocel pack import lincs` (strictly `local_import_only` local compilation from NCBI GEO `GSE92742`/`GSE70138` for 33K+ compounds without redistribution).
- **Strict 3-Tier Evidence & 3-Tier Commercial-Safe Licensing (`ADR-004`, `THIRD_PARTY_LICENSES.md`):**
  - Explicit `EvidenceTier` (`experimental_direct` | `statistical_transfer_cpu` [v0.3 slot] | `virtual_cell_gpu`) and `LicenseTier` (`commercial_safe` | `local_import_only` | `academic_nc`) enforced across `PackRegistry`, `PackStore`, `PackBuilder`, SDK, CLI, MCP, and `ProvenanceBlockV2`.
  - Audited `THIRD_PARTY_LICENSES.md` verifying original upstream licenses (never derived HF cards): excludes `Parse 10M PBMC` (`CC-BY-NC-4.0`), `Broad Hub 20200324` (`RUO/NC`), `DepMap PRISM 24Q2` (Broad DepMap Portal Terms April 2, 2026; opt-in `--include-prism-24q2 --allow-non-commercial`), full OmniPath `CollecTRI` (`AFL 3.0`/`CC-BY-SA`/`LGPLv3`), raw `ChEMBL` dumps (`CC-BY-SA-3.0`), and `AlphaFold Kinome` (`CC BY-NC 4.0`) from `commercial_safe` defaults.
- **Tara Rule (`not_measured != 0.0`), Offline Biological IDs, Bio-I/O & Pure-NumPy Functional Space:**
  - Strict IEEE-754 `NaN` (`missing_encoding="ieee754_nan_not_measured"`) in Pack `v2` matrices and `null` + `measurement_status="not_measured"` in API outputs; zero silent pack/organ/dose/tier substitution.
  - `phenocel.ids`: Bundled offline `commercial_safe` `IdBridge` (`hgnc_human_ids_v1.parquet`, `45,632` HGNC genes + `512` UniProt kinases: `390` Ser/Thr, `92` Tyr, `30` Atypical) mapping HGNC/Ensembl/Entrez/UniProt and exposing `is_alphafold_kinome_ser_thr_eligible`.
  - `phenocel.io`: Zero-pandas CSV/TSV/`DESeq2`/`edgeR`/`limma`/`cell-eval2`/GMT parsers plus lazy optional `h5py` `.h5ad` reader (`[io]`).
  - `phenocel.functional`: Air-gapped pure-NumPy `ULM`/`WMean` activity engine with SHA-256-verified `commercial_safe` bundles (`core_compact_v1.json.gz`: `50` MSigDB Hallmark `CC-BY-4.0` + `14` PROGENy `Apache-2.0` + `860` zero-taint `CC-BY-4.0` TF regulons [`416` active `>= 5` genes, `24,764` edges, `0` SA/NC/GPL]; lazy `reactome_wikipathways_v1.json.gz`: `1,839` Reactome `CC0-1.0` + `925` WikiPathways `CC0-1.0`).
- **Quantitative Scoring v2, Multi-Line Consensus, Indication-Aware Viability & Calibrated Abstention (`phenocel.scoring`):**
  - Tara-masked weighted scoring (`rank_metric`: `wxsum` | `wxcos` | `xsum` | `pathway_ulm`, complemented by offline `tf_regulons_ccby4` `ULM`/`WMean` in `phenocel.functional`), per-line `Tukey's Trimean × L_k/(L_k+3)` consensus (`50` Tahoe / `52` EmeraldBay lines), empirical catalog `tau` + BH-FDR, and optional Murcko/MoA scaffold collapsing (`collapse_by="scaffold"|"moa"`).
  - Indication-aware viability (`indication_context="oncology"|"non_oncology"`) surfacing `EmeraldBay` 5d experimental viability alongside decoupled orthogonal Szalai (`szalai_acute_stress_z`, `szalai_prolif_arrest_z`).
  - Moderated Mode C (`s0 = median(RMS_off)`, `delta_min = 0.05`, Tara basal `float16` checks, mandatory `mRNA != TKI` disclosure) and calibrated `ConfidenceStatus` (`high` | `moderate` | `low` | `abstain`).
- **Model-Agnostic Layer 3 `PerturbationPredictor` Plugin (`phenocel.predictors`):**
  - Isolated `google/cellgemma-e4b` (`Apache-2.0`) behind `PerturbationPredictor` protocol (preserving non-conversational prompt framing, pure-NumPy Stage 2 `ExpressionDecoder` `<1e-5` parity, K562→Tahoe UMI renormalization, and `BNB_SKIP_MODULES`), with a reserved `v0.3` slot for `tahoebio/Rhaister` (`V3-Gate-G`).
- **Ergonomic Python SDK (`import phenocel as pc`), Typer CLI v2, Hardened MCP v2, `Agent Plugins 1.0` & Compact HTML Reports:**
  - Top-level SDK (`pc.list_packs`, `pc.search`, `pc.reverse`, `pc.target`, `pc.explain`, `pc.simulate`, `pc.export_report`, `.to_dataframe()`).
  - Hardened `phenocel-mcp` v2 (`7` tools incl. `list_packs`, `3` static resources + `1` template, `SessionArtifactStore` LRU-32, compact `simulate_perturbation` handle `<= 4 KB`, single root `ProvenanceBlockV2`, $O(1)$ offline `explain_match` across Modes A/B/C, `asyncio.to_thread`, and `PHENOCEL_REPORT_DIR` anti-traversal sandbox).
  - `Agent Plugins 1.0` manifest (`plugin.json`, `.mcp.json`, `skills/phenocel/` including `sample/ground-truth.yaml` and bidirectional `AlphaFold Kinome` Ser/Thr chaining recipe).
  - Streamlined self-contained offline HTML report exporter (`phenocel.reports`, `~598 LOC`, pure Python stdlib, XSS-escaped, zero CDNs).
- **5-Benchmark Reproducible `v0.2.0` Validation Suite (`benchmarks/results_v0.2.json`, `offline_mode=True`):**
  - **Benchmark 1 (`tahoe_100m_full`, `379` drugs):** `5.0 uM` `wxsum_multiline_consensus` `0.5877` (`SH: 0.5941`; `intracellular_oncology 0.6510`) vs `naive_full_cosine_uncalibrated` `0.5510` (`SH: 0.5647`); scaffold collapse reduces Top-10 duplicate scaffolds `7.77% -> 0.00%`; symmetric `ECFP4` disclosure (`0.7809` / `0.7706` SH, global chemical-transcriptomic Spearman `0.0210`).
  - **Benchmark 2 (Mode A `Replogle -> Tahoe`):** `replogle_k562 -> 0.5 uM` `wxsum_multiline_consensus` `0.7109` (`Top-5% 60%`); clean live controls (`MTOR -> #1 AZD-8055 / #1 Rapamycin`, `XPO1 -> #1 Selinexor`, `PSMB5 -> #1 Bortezomib / #1 Ixazomib citrate`, `BCR -> #2 Ponatinib`); symmetric `SigCom LINCS` disclosure (`0.8344` vs `0.6321` on `K=225`).
  - **Benchmark 3 (Mode B `Zenodo-4` + `CREEDS-7`):** Primary modern scRNA-seq `DrugReflector` Zenodo-4 (`CC-BY-4.0`) `wxcos_multiline_consensus` `0.5835` (`Hit@50 1.00`) & `tf_regulons_ccby4_ulm` `0.5576` (`Hit@25 0.75`, `bestRk 14.75`); `CREEDS-7` coverage `93.55%` vs `21.85%` (`2k HVG`), `solid-5 K=225` `pathway_ulm_offline` `0.4913` vs symmetric `SigCom LINCS` `0.6446`.
  - **Benchmark 4 (Reliability, Viability, Tara & MCP v2):** 2-column viability (`commercial_safe` `EmeraldBay` + Szalai: `0.0` oncology recall drop, `0` non-oncology leaks; `academic_nc` opt-in `PRISM 24Q2 + EmeraldBay`: `ROC-AUC = 1.0000`, `12.86% -> 0.00%` Top-20 contamination); 100-query null abstention `100%`/`98%`/`95%` (`0` false `|tau|=100`); Tara zero-imputation perturbs `12/25` Top-20s (min Jaccard `0.6667`); CPU latencies `29.3–211.6 ms` (`<1 s`); `0` outbound sockets; MCP `simulate_perturbation` `2,711 B <= 4,096 B`, `1` root provenance, `18/18` sandbox rejections.
  - **Benchmark 5 (Layer 3 `google/cellgemma-e4b`):** `V2-Gate-B3` `COMPOUND_001` **`PASS_STRUCTURAL_GENUINE`** (`99.60%` PDS, `99.27%` DES, `97.25%` $\Delta$-Spearman, `98.98%` RBO, `$0.4502`), plus Gates `A`, `B` (`PARTIAL`), `C` (`PASS`), `5` (`nf4`/`int8`), and `1–3`.

### Changed

- **Air-Gapped Default:** `explain_match` now defaults to `enrichment_provider="offline"` (`0` outbound HTTP traffic); `enrichr`, `gprofiler`, and `europepmc` are strictly opt-in.
- **`app/` (`PhenoCel Spatial Atlas`) Extracted (`frozen-v0.1`):** Extracted out of `main` into a standalone companion repository (`phenocel-spatial-atlas`, Hugging Face Space pinned on `phenocel==0.1.0`); `v0.2` focuses strictly on the Python SDK, CLI v2, hardened MCP v2 server, `Agent Plugins 1.0`, and compact offline HTML reports.

## [0.1.0] - 2026-12-09

Initial public release of **PhenoCel**, an Apache 2.0 Zero-GPU First inverse pharmacotranscriptomics engine, CLI, FastMCP server, and interactive spatial atlas built on `google/cellgemma-e4b`.

### Added

- **Zero-GPU First Core Engine & Pure-NumPy Stage 2 Decoder:**
  - Lightweight CPU-only core package (`8` core dependencies: `numpy`, `scipy`, `pyarrow`, `pydantic`, `safetensors`, `httpx`, `huggingface-hub`, `typer`; zero PyTorch, zero Docker, zero vector database infrastructure).
  - Strict non-conversational `google/cellgemma-e4b` (`6212145e0131d3744171739ea5232afc6aaa7c76`) prompt construction (`PromptBuilder`) enforcing verbatim preambles, `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` turn framing without `<|think|>` tokens, `kg_sentences.json` for CRISPR/cytokines, and canonical SMILES + nominal concentration for small molecules.
  - Pure-NumPy Stage 2 `ExpressionDecoder` (`NumPyExpressionDecoder` via `safetensors.numpy` over `12.1 KB` decoder weights), verified to `<1e-5` max absolute parity against the official PyTorch oracle (`tahoe = 7.75e-7`, `k562 = 1.19e-6`).
  - In-memory dual-space scoring engine (`DualSpaceScorer`) delivering `<150 MiB` stable private RAM footprint and `<15 ms` P50 scoring latency across Modes A, B, and C (`tahoe_solid`: `59.03 MiB` private RAM delta, `0.221 s` cold load; `k562_aligned`: `125.89 MiB` private RAM delta, `0.738 s` cold load; warm P50 core latencies: `8.79 ms` / `11.47 ms` Mode A `stage1_xsum` `top_n=150`, `4.37 ms` / `7.57 ms` Mode B discrete, `2.39 ms` / `2.76 ms` Mode C single-target).

- **Two Lineage-Aligned `v0.1` Reference Indices (`blaasshhh/phenocel-indices`):**
  - `tahoe_solid` (`2,763 x 19,720`): `2,759` curated clinical small molecules (`2,315` Launched + `444` Phase 3 from Broad Drug Repurposing Hub) plus `4` benchmark anchors at `0.5 uM` (`n_repeats=5`, `max_new_tokens=4096`) on native `tahoe` solid-tumor epithelial control cells (`1,543.0` UMIs).
  - `k562_aligned` (`3,191 x 18,127`): `2,763` small molecules at `0.5 uM` generated on K562 control cells renormalized `12,142.0 -> 1,543.0` UMIs over `18,127` shared genes (`99.87%` UMI mass retained, `100/100` top-1,000 `Source:` ordinal invariance) + `428` CRISPRi knockdowns on native `12,142.0`-UMI K562 control cells.
  - Cryptographic SHA-256 trust anchors (`PINNED_MANIFEST_SHA256`) in `IndexRegistry`, lazy download from Hugging Face Datasets (`blaasshhh/phenocel-indices`), strict offline mode (`PHENOCEL_OFFLINE=1`), and memory-mapped Stage 2 storage (`stage2_lfc.npy`).

- **Empirical Catalog Calibration & Mandatory Scientific Guardrails:**
  - Empirical all-vs-all biological catalog `tau`-score calibration using tail-refined Hazen quantiles (`Q=301`; critical-tail error `|delta_tau| < 0.08` for `|tau| >= 90`), defaulting to `stage1_xsum` (`top_n=150`) with differentiated short-signature warnings (`undersized_signature`: conservative attenuation in `stage1_xsum` vs tail inflation in `stage1_xcos`).
  - Frozen Pydantic v2 schemas (`ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)`) enforcing mandatory guardrails across Python, CLI, MCP, HTML, and web outputs:
    - Szalai cytotoxicity / viability stress guardrail (`viability_stress_score`, `Z > 2.0` moderate / `Z > 3.0` high pan-toxic confounder with `<5%` benign FPR; optional `exclude_high_toxicity=True`).
    - Catalog promiscuity score (`promiscuity_score >= 0.15` alert threshold, ~87th-88th percentile).
    - Mode C basal-zero soft-clamp detection (`target_basal_summaries` flagging targets with `0` negative Stage 2 LFC rows, such as `GPNMB` in `tahoe_solid` and `EGFR` in `k562_aligned`).
    - Complete `ProvenanceBlock` (`model_id`, `model_revision`, `quantization` + automatic `precision_warning`, `context_id`, `decoder_name`, `n_repeats`, `concentration_um`, `domain_status`: `in_distribution` vs `zero_shot_OOD`) and explicit `RESEARCH_USE_ONLY_NOTICE`.

- **Thin Zero-API-Key Biological Enrichment (`phenocel.enrichment`):**
  - Asynchronous `httpx.AsyncClient` client for `Enrichr`, `g:Profiler` (`g_SCS`), and `Europe PMC` (`resultType=lite`, emitting `pmid` strictly when `source == "MED"`), paired with local Broad Drug Repurposing Hub metadata.
  - Local SQLite TTL cache (30 days), per-host rate limiting (`<= 3 req/s`), `THIRD_PARTY_PRIVACY_NOTICE`, and deterministic offline degradation without blocking core screening.

- **Composable FastMCP Server (`phenocel-mcp`) & Typer CLI (`phenocel`):**
  - `phenocel-mcp` (`pip install "phenocel[mcp]"`) supporting `--transport stdio` and `--transport streamable-http`, exposing `6` canonical tools (`search_phenocopies`, `reverse_disease_signature`, `find_target_modulators`, `simulate_perturbation`, `explain_match`, `export_report`), `4` static read-only resources (`phenocel://indices/catalog`, `phenocel://docs/contexts`, `phenocel://docs/interpretation-guardrails`, `phenocel://docs/biomcp-recipes`), and `1` resource template (`phenocel://contexts/{context_id}/metadata`).
  - Verified live end-to-end interoperability with `biomcp-python==0.7.3` (`uvx`-isolated, `6/6` live BioMCP handoffs including direct Europe PMC `source == "MED"` handoff on `PMID 42909030`) and exact `stdio <-> streamable-http` result parity (`benchmarks/s4b_mcp_biomcp_e2e.json`).
  - `phenocel` Typer CLI providing `6` root commands (`search`, `reverse`, `target`, `simulate`, `serve-mcp`, `export-report`) plus the `index` subgroup (`status`, `pull`) with human-readable tables and `--format json`.

- **Optional Zero-Shot Forward Simulation Backends (`phenocel.inference`):**
  - Pluggable Stage 1 backends (`NullBackend` Zero-GPU default with actionable configuration errors, `RemoteHTTPBackend` + serverless Modal ASGI endpoint `scripts/serve_modal_endpoint.py` running Gate 1 verified `vllm==0.34.0` on `NVIDIA L40S` with fail-closed Bearer authentication and `scaledown_window=60`, and `LocalTransformersBackend` under `[inference-local]`), backed by a local SQLite Stage 1 cache (`InferenceCache`).
  - Gate 5 empirically validated local quantization policy (`nf4` `9.02 GB` default for small molecules; `int8` `10.78 GB` recommended for high-fidelity local CRISPRi due to `k562_crispr` RBO retention `81.6%` vs `71.2%` and greedy `ABL1` RBO `0.848` vs `0.254`; `bf16` `14.40 GB` reference) enforcing mandatory `BNB_SKIP_MODULES` keeping `lm_head`, embeddings, and all `85` PLE linears in `bfloat16` with post-load programmatic verification (`audit_quantized_model`).

- **Self-Contained HTML Reports & `PhenoCel Spatial Atlas` Zero-GPU Web App:**
  - 100% Python stdlib self-contained HTML report exporter (`phenocel.reports.html_export`) with zero external CDN or template-engine dependencies, inline accessible SVGs, Szalai/promiscuity badges, Mode C basal soft-clamp panels, STRING-db deep links, full `ProvenanceBlock`, and RUO notice.
  - Stateless Zero-GPU `PhenoCel Spatial Atlas` web application (`app/api.py` FastAPI + `app/web/` React/TypeScript/Three.js *Optical-Plate Monograph* in `Gallery Stone` and `Obsidian` themes + multi-stage `app/Dockerfile`) deployed on Hugging Face Spaces Docker CPU (`blaasshhh/phenocel-spatial-atlas`), using precomputed deterministic CPU 3D embeddings (`tahoe_solid`: `4.950x` kNN-15 MoA enrichment; `k562_aligned`: `intra_modality_centered`, `17.9x` CRISPR-drug mixing lift).

- **4-Benchmark Reproducible Scientific Validation Suite (`benchmarks/results_v0.1.json`):**
  - **Benchmark 1 (MoA Self-Retrieval):** Broad Hub `core_clinical` (`N=2,759`) with a-priori stratification by target basal expression (`>= 0.10`), transcriptional activity (`stage2_l2_norm`), and therapeutic domain (intracellular/oncology/proliferative/epigenetic `mAUC=0.6353` in `tahoe_solid` and `0.6110` in `k562_aligned`, outperforming naive full-transcriptome cosine).
  - **Benchmark 2 (Lineage-Aligned Positive Controls & `SigCom LINCS` Comparison):** `k562_aligned` CRISPR-to-drug panel (`14` genes / `20` inhibitors; `17.2x` MRR collapse under cross-lineage misalignment, Wilcoxon `p=0.0415` across 11 axes / `p=0.0247` across 14 queries), `EGFR` and `GPNMB` solid-tumor smokes, and symmetric head-to-head evaluation against `SigCom LINCS` (`L1000 Consensus 2021`, `K=1,870`).
  - **Benchmark 3 (Gate 5 Quantization):** `bf16` vs `int8` vs `nf4` across `50` stratified perturbations evaluated strictly with `PDS`, `DES` / delta-Spearman on LFC, Stage 1 Top-50 `RBO_0.9`, and downstream `DualSpaceScorer` `tau_rho` (excluding absolute-expression Pearson).
  - **Benchmark 4 (Mode B Disease Signature Reversal):** Quantitative evaluation across `7` real human cancer cohorts (`CREEDS/GEO`, CC-BY-4.0) against `Open Targets 26.09` small-molecule ground truth (`Hit@25=57.1%`, `Hit@50=71.4%` on `APPROVAL`; `Hit@50=100.0%` [`7/7`] on `Phase 3+`; myeloid leukemias `AUROC=0.6593`, AML `0.7192`; Top-25 Szalai `Z > 2.0` stress alerts reduced from `20.6%-21.1%` in `SigCom LINCS` to `8.0%` unfiltered, `4.0%` with `exclude_high_toxicity=True`, and `0.0%` at `Z <= 2.0` on PhenoCel's shared intrinsic `0.5 uM` scale).

### Limitations and Research-Use-Only Disclosure

- **Biological Signal Ceiling (~49%):** `google/cellgemma-e4b` captures approximately `49%` of attainable biological signal across 32 official splits; ~51% of perturbational biology remains unmodeled *in silico*.
- **Single Concentration & Monoculture Scope:** `v0.1` indices evaluate small molecules at a single nominal concentration (`0.5 uM`) across two tumor monoculture contexts (`tahoe_solid` epithelial and `k562_aligned` myeloid), without modeling primary healthy tissue, immune microenvironment, clonal heterogeneity, pharmacokinetics, metabolism, ADMET, or direct binding affinities ($K_d$, $\text{IC}_{50}$).
- **Domain Boundaries & Symmetric Benchmark Disclosure:** Signal is strongest in intracellular, oncology, proliferative, and epigenetic mechanisms with expressed targets (`mean_expr >= 0.10`), and weaker in extracellular GPCR/ion-channel/neuro-cardiovascular classes and non-human anti-infectives. On shared experimental `L1000` universes (`K=1,870`), `SigCom LINCS` leads in Mode A `MRR_best` (`0.2700-0.3163` vs `0.1430`) and Mode B solid-tumor AUROC (`0.5549` vs `0.5053`), whereas PhenoCel provides `~65x` faster offline CPU search (`10.42 ms` vs `676.2 ms`), lineage-aligned K562/`BCR` coverage, lower cytotoxic confounding, and zero-shot SMILES/combination simulation.
- **Research-Use-Only:** PhenoCel outputs are *in silico* computational hypotheses and are **not** intended for clinical diagnosis or medical decision-making. Experimental wet-lab validation is required.

[0.2.0]: https://github.com/blaasshhh/phenocel/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/blaasshhh/phenocel/releases/tag/v0.1.0
