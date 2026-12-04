"""Verified read-only Markdown documentation resources exposed by ``phenocel-mcp``.

All quantitative metrics in these resources trace 1:1 to ``benchmarks/results_v0.1.json``
and ``docs/SESSION_LOG.md`` (Gates 1-5 and S3C external benchmarks).
"""

from __future__ import annotations

from typing import Final

from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE

INDICES_CATALOG_URI: Final[str] = "phenocel://indices/catalog"
CONTEXT_METADATA_URI_TEMPLATE: Final[str] = "phenocel://contexts/{context_id}/metadata"

DOCS_CONTEXTS_URI: Final[str] = "phenocel://docs/contexts"
DOCS_GUARDRAILS_URI: Final[str] = "phenocel://docs/interpretation-guardrails"
DOCS_BIOMCP_URI: Final[str] = "phenocel://docs/biomcp-recipes"

DOCS_CONTEXTS_MD: Final[str] = f"""# PhenoCel Cell Contexts (`v0.1`)

> {RESEARCH_USE_ONLY_NOTICE}

PhenoCel `v0.1` provides **two strictly lineage-aligned cellular contexts** built from
`google/cellgemma-e4b` (`n_repeats=5`, `max_new_tokens=4096`, `0.5 uM` for small molecules).

## 1. `tahoe_solid` — Solid-Tumor Epithelial Context
- **Control cells:** 100 native `tahoe` solid-tumor cells (exact UMI sum **`1,543.0`**).
- **Gene vocabulary:** **`19,720`** HGNC coding genes (`EGFR=0.8947`, `GPNMB=0.0013`).
- **Catalog (`M = 2,763`):** 2,763 curated clinical small molecules (`2,315` Launched +
  `444` Phase 3 + `4` benchmark anchors) decoded with the `tahoe` Stage 2 decoder.
- **Recommended modes:**
  - **Mode B (`reverse_disease_signature`):** solid-tumor disease signature reversal.
  - **Mode C (`find_target_modulators`):** solid-tumor target modulation (`EGFR`, `GPNMB`).
  - **Mode A (drug-to-drug):** small-molecule phenocopy / MoA similarity via `perturbation_id`.
- **Restriction:** Contains **zero** CRISPRi profiles; `search_phenocopies(gene_symbol=...)`
  on `tahoe_solid` is intentionally rejected.

## 2. `k562_aligned` — Lineage-Aligned Myeloid / Cross-Modality Context
- **Control cells:** 100 `k562` erythroleukemia cells (`HBG2=2.503`, `MYC=1.364`, `ABL1`,
  `BCR`, `HDAC1`, `MTOR`; `EGFR=0.000`).
- **Gene vocabulary:** **`18,127`** shared HGNC genes (`99.4%` of K562, exact intersection
  of `k562` and `tahoe`).
- **Dual-branch lineage alignment (`12,142.0 -> 1,543.0` UMIs):**
  - **CRISPRi (`428` genes):** native `k562` control cells (`12,142.0` UMIs) + native `k562`
    Stage 2 decoder.
  - **Small molecules (`2,763` drugs @ `0.5 uM`):** the **same `k562` control cells**
    renormalized `12,142.0 -> 1,543.0` UMIs (`expm1 -> scale -> log1p` over `shared_18127`,
    retaining **`99.87%`** UMI mass and **`100/100`** top-1,000 `Source:` ordinal invariance)
    + `tahoe` Stage 2 decoder.
- **Recommended modes:**
  - **Mode A (`search_phenocopies`):** cross-modality `CRISPR -> Drug` phenocopy discovery
    (`ABL1`, `BCR`, `HDAC1`, `MTOR`, `MYC`, `PSMB5`, etc.).
  - **Mode B (`reverse_disease_signature`):** myeloid/hematological signatures (AML, CML).
  - **Mode C (`find_target_modulators`):** myeloid target modulation (`MYC`, `HBG2`).

## Lineage Integrity & Multi-Lineage Confirmation
- **Never compare raw K562 CRISPRi against `tahoe_solid`:** Benchmark 2 ablation proved a
  **`17.2x` MRR collapse** (`0.1255 -> 0.0073`, Wilcoxon `p=0.0415`, `tau > 80` dropping
  `63.6% -> 0.0%`) when lineage alignment is violated.
- **Multi-lineage confirmation:** Before committing wet-lab resources, check whether
  prioritized compounds remain consistent across both `tahoe_solid` and `k562_aligned` when
  the target is expressed in both lineages.
"""

DOCS_GUARDRAILS_MD: Final[str] = f"""# PhenoCel Interpretation Guide & Guardrails (`v0.1`)

> {RESEARCH_USE_ONLY_NOTICE}

## 1. Signal Ceiling & Provenance (`in_distribution` vs `zero_shot_OOD`)
- **`~49%` biological signal ceiling:** `google/cellgemma-e4b` captures ~49% of attainable
  biological signal across 32 official splits (~51% unmodeled biology: tissue
  microenvironment, PK/ADMET, metabolism, isoforms, off-target kinetics).
- **`ProvenanceBlock` is mandatory on every response:** inspect `domain_status`:
  - `in_distribution`: precomputed catalog profile (`v0.1`, `bf16`, `0.5 uM`, `n_repeats=5`).
  - `zero_shot_OOD`: live `simulate_perturbation` output for novel SMILES, unseen
    combinations, or custom doses; treat with extra skepticism until wet-lab validated.

## 2. Empirical `tau_score`, Promiscuity, and Cytotoxicity Guardrails
- **Empirical `tau_score` (`[-100, +100]`):** calibrated against the real all-vs-all
  biological catalog null distribution (`Q=301` tail-refined quantiles), **never** synthetic
  random noise. Default primary metric: `stage1_xsum` with `top_n=150` (validated in S3B).
  - **Mode A (`mimic`):** positive `tau > 0` indicates phenocopying.
  - **Mode B (`reverse`):** negative `tau < 0` indicates reversal; always inspect
    `aggravated_genes_up` / `aggravated_genes_down` alongside reversed `matched_genes_*`.
- **Short-signature asymmetry (`undersized_signature=True`):** when `< 150` up or down genes
  match the vocabulary:
  - `stage1_xsum` conservatively attenuates `|tau|` toward `0` (`|tau| >= 95` -> `0%`).
  - `stage1_xcos` can **inflate** extreme `|tau|` tail rates ~3-4x due to higher cosine
    variance on small gene sets; prefer `stage1_xsum` for short signatures.
- **Szalai Cytotoxicity / Viability Stress (`viability_stress_score`):**
  - `Z <= 2.0`: `severity="none"`, `is_pan_toxic_confounder=False`.
  - `2.0 < Z <= 3.0`: `severity="moderate"`, `is_pan_toxic_confounder=True` (cumulative
    threshold `Z > 2.0` [incl. `Z > 3.0`]: S3B Haldane `OR=4.48`, `p=1.20e-8`, `n=666` in
    `tahoe_solid`).
  - `Z > 3.0`: `severity="high"`, `is_pan_toxic_confounder=True` (benign FPR `4.38% < 5%`,
    Haldane `OR=9.98`, `p=8.25e-12`, `n=287`). Use `exclude_high_toxicity=True` for
    non-cytotoxic reversers.
- **Promiscuity (`promiscuity_score`):** alert threshold **`>= 0.15`** (~87th-88th
  percentile across both contexts); high values flag non-selective hubs.

## 3. Mode C Basal-Zero Soft-Clamp Caveat
- Stage 2 `ExpressionDecoder` applies a non-negative exponential soft-clamp
  (`predicted_expr >= 0`).
- If a target gene has **`0.0` basal expression** in control cells (e.g., `GPNMB` in
  `tahoe_solid` [0/5 control cells], `EGFR` in `k562_aligned` [0/100 cells]), **no compound
  can produce a negative Stage 2 LFC** (`n_negative_lfc_rows == 0`, so `direction="down"`
  returns 0 eligible hits). Always inspect `target_basal_summaries` and `warnings`.

## 4. Validated Biological Domain & Symmetric Benchmark Disclosure (S3B / S3C)
- **Target basal expression (`mean_expr >= 0.10`):** expressed-target compounds achieve
  stronger MoA self-retrieval (`tahoe_solid` non-toxic `Z <= 2`: `mAUC=0.5910`, `+0.0429` vs
  naive cosine vs `0.5624` low/unexpressed; `k562_aligned`: `0.5851` vs `0.5273`).
- **Mechanism-of-action domain:**
  - **Strongest domain:** intracellular, oncology, proliferative, and epigenetic MoAs
    (`mAUC=0.6353`, `mR10=0.1160` in `tahoe_solid`; `mAUC=0.6110` in `k562_aligned`).
  - **Weaker / out-of-domain classes:** extracellular GPCR, ion-channel, and
    neuro-cardiovascular drugs (`mAUC=0.5323` `tahoe_solid`, `0.5451` `k562_aligned`) and
    non-human anti-infectives (`+0.0010` vs naive cosine, chemical prior only).
- **Transcriptional activity axis (TAS analogue):** `stage2_l2_norm` is the clean activity
  proxy (`r(viability)=+0.0594`), whereas `stage1_mean_directional_stability` is diluted by
  signature size (`r(stage1_nnz)=-0.4607`).
- **Cytotoxicity confounder reduction (`0.5 uM` + Szalai vs `SigCom LINCS` L1000 Consensus
  2021, predominantly `10 uM`):** across 7 human cancer cohorts (`CREEDS/GEO` + `Open Targets
  26.09`, `K=1,870`), evaluated on PhenoCel's **shared intrinsic `0.5 uM` Szalai scale** (not
  direct L1000 `10 uM` transcriptomic stress), PhenoCel Top-25 reversers cut Szalai `Z > 2.0`
  stress alerts from **`20.6%-21.1%`** (`SigCom LINCS`) down to **`8.0%`** unfiltered,
  **`4.0%` (`0.0%` `Z > 3.0`)** with `exclude_high_toxicity=True`, and **`0.0%`** at
  `Z <= 2.0`. On the independent external Broad Hub `frac_cytotoxic_moa` annotation: **`3.4%`**
  (`PhenoCel`) vs **`2.9%`** (`LINCS full`) / **`5.1%`** (`LINCS top_150`) overall (**`1.6%`**
  vs **`3.2%-5.6%`** in solid tumors). Across `APPROVAL` labels, PhenoCel achieves
  **`Hit@25=57.1%`** and **`Hit@50=71.4%`**, reaching **`Hit@50=100.0%` (`7/7`) in `Phase 3+`**,
  and leading in myeloid leukemias (`AUROC=0.6593`, AML `0.7192`).
- **Where experimental L1000 (`SigCom LINCS`) leads (symmetric disclosure):** in
  shared-universe Mode A `CRISPR -> Drug` (`K=1,870`), experimental L1000 achieves higher
  `MRR_best` (`0.2700-0.3163` vs `0.1430`) and `Top-5%` (`54.5%` vs `27.3%`), and higher
  Mode B AUROC in solid tumors (`0.5549` vs `0.5053`). PhenoCel complements L1000 with
  **`~62x` faster offline CPU search** (`10.92 ms` vs `676.2 ms`), lineage-aligned
  K562/`BCR` coverage, lower cytotoxic confounding, and zero-shot SMILES/combination simulation.

## 5. Gate 5 Local Quantization Policy (`LocalTransformersBackend`)
- Embeddings (`embed_tokens`, `embed_tokens_per_layer`), `lm_head`, and all 85 PLE linears
  MUST remain in `bfloat16` (`BNB_SKIP_MODULES`).
- **`nf4` (`9.02 GB`, `1.15x` faster than `bf16` on the 32-step decode probe):** default local
  quantization for **small molecules** on 12-16 GB GPUs (`99.4%` `PDS_L1`, `100.5%` `PDS_cos`,
  `93.7%` global RBO retention), with automatic `precision_warning`.
- **`int8` (`10.78 GB`, `2.88x` slower) or `bf16` (`14.40 GB` / Modal Remote HTTP):**
  recommended for **high-fidelity local CRISPRi** (`99.5%` `PDS_L1`, `99.8%` `PDS_cos`;
  `k562_crispr` RBO retention `81.6%` in `int8` vs `71.2%` in `nf4`; greedy `ABL1` RBO `0.848`
  vs `0.254`).
"""

DOCS_BIOMCP_MD: Final[str] = f"""# Composable Agent Recipes: `phenocel-mcp` + BioMCP & Biomni

> {RESEARCH_USE_ONLY_NOTICE}

`phenocel-mcp` is intentionally scoped to **inverse pharmacotranscriptomics, virtual-cell
simulation, and lightweight biological explanation**. It emits normalized uppercase **HGNC**
gene symbols, canonical drug names, canonical **SMILES**, **InChIKeys**, and **PMIDs**
(strictly when Europe PMC `source == "MED"`) so agents can chain directly into **BioMCP**
or **Biomni / ToolUniverse** without custom adapters.

## Scope Boundary (Zero Duplication)
- **PhenoCel owns:** Modes A/B/C calibrated search (`<15 ms` offline CPU), live
  `google/cellgemma-e4b` simulation (`zero_shot_OOD`), leading-edge gene breakdown,
  zero-API-key `Enrichr`/`g:Profiler` + `Europe PMC` quick context, local Broad Hub metadata,
  and self-contained HTML reporting.
- **BioMCP / Biomni own:** `ClinicalTrials.gov`, `ClinVar`, `OncoKB`, `cBioPortal`, full
  PubMed/PMC deep literature synthesis, pharmacovigilance, and clinical workflows.

## Recipe 1 — Solid-Tumor Disease Signature Reversal (`PhenoCel + BioMCP`)
1. Read `phenocel://docs/contexts` and `phenocel://docs/interpretation-guardrails`.
2. Call `phenocel:reverse_disease_signature` with `context_id="tahoe_solid"`,
   `exclude_high_toxicity=True`, `max_promiscuity=0.15`, and
   `clinical_phases=["Launched", "Phase 3"]`.
3. Inspect `diagnostics.query_coverage`, `diagnostics.undersized_signature`,
   `candidate_diagnostics` (`smiles_canonical`, `inchikey`, `aggravated_genes_*`), and
   `results[*].toxicity_alert`.
4. For the top 3 candidates, call `phenocel:explain_match` (`enrichment_provider="enrichr"`,
   `include_literature=True`) to inspect pathways, Broad Hub metadata, and Europe PMC PMIDs.
5. Pass canonical drug names, targets, and PMIDs to **BioMCP** to verify active clinical
   trials, oncology biomarkers, and safety liabilities.
6. Check cross-lineage consistency in `k562_aligned`, then run `phenocel:export_report`.

## Recipe 2 — CAR-T / ADC Surface Antigen Modulation (`PhenoCel + BioMCP`)
1. Call `phenocel:find_target_modulators(target_genes=["GPNMB"], direction="up",`
   `context_id="tahoe_solid", exclude_high_toxicity=True)`.
2. Inspect `target_basal_summaries` (basal expression and `lfc_min`/`lfc_max` range) and
   `candidate_diagnostics[*].target_details`.
3. For novel analogs outside the `v0.1` catalog, run
   `phenocel:simulate_perturbation(spec=..., search_index=True)` (`zero_shot_OOD`).
4. Hand canonical drug names and targets to **BioMCP** for regulatory and trial history.

## Recipe 3 — Cross-Modality CRISPR Phenocopy (`PhenoCel + BioMCP`)
1. Call `phenocel:search_phenocopies(gene_symbol="MTOR", context_id="k562_aligned",`
   `direction="mimic", exclude_high_toxicity=True)`.
2. Call `phenocel:explain_match(candidate_id=..., gene_symbol="MTOR",`
   `context_id="k562_aligned", enrichment_provider="gprofiler")` for pathway confirmation.
3. Hand top candidates (`name`, `smiles_canonical`, `inchikey`, `known_targets`) to
   **BioMCP** for clinical and genetic validation.
"""

__all__ = [
    "CONTEXT_METADATA_URI_TEMPLATE",
    "DOCS_BIOMCP_MD",
    "DOCS_BIOMCP_URI",
    "DOCS_CONTEXTS_MD",
    "DOCS_CONTEXTS_URI",
    "DOCS_GUARDRAILS_MD",
    "DOCS_GUARDRAILS_URI",
    "INDICES_CATALOG_URI",
]
