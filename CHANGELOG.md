# Changelog

All notable changes to **PhenoCel** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Quantitative benchmarks and empirical decisions referenced below trace 1:1 to `benchmarks/results_v0.1.json`, `benchmarks/s4b_mcp_biomcp_e2e.json`, and `docs/SESSION_LOG.md`.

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

[0.1.0]: https://github.com/blaasshhh/phenocel/releases/tag/v0.1.0
