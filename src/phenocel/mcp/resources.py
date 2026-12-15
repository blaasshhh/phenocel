"""Verified read-only Markdown documentation resources exposed by ``phenocel-mcp``.

All quantitative metrics in these resources trace 1:1 to ``benchmarks/results_v0.1.json``
and ``docs/SESSION_LOG.md`` (Gates 1-5 and S3C external benchmarks).
"""

from __future__ import annotations

from typing import Final

from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE, RESEARCH_USE_ONLY_NOTICE_V2

INDICES_CATALOG_URI: Final[str] = "phenocel://indices/catalog"
CONTEXT_METADATA_URI_TEMPLATE: Final[str] = "phenocel://contexts/{context_id}/metadata"

DOCS_CONTEXTS_URI: Final[str] = "phenocel://docs/contexts"
DOCS_GUARDRAILS_URI: Final[str] = "phenocel://docs/interpretation-guardrails"
DOCS_BIOMCP_URI: Final[str] = "phenocel://docs/biomcp-recipes"

PACKS_CATALOG_URI: Final[str] = "phenocel://packs/catalog"
PACK_METADATA_URI_TEMPLATE: Final[str] = "phenocel://packs/{pack_id}/metadata"
DOCS_TARA_GUARDRAILS_URI: Final[str] = "phenocel://docs/tara-and-guardrails"
DOCS_AGENT_RECIPES_URI: Final[str] = "phenocel://docs/agent-recipes"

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
  PubMed/PMC/PubTator3 deep literature synthesis, OpenFDA pharmacovigilance/labels/approvals,
  NCI trial registries, and clinical workflows.

## Verified `biomcp-python==0.7.3` Runtime Contract (Isolated via `uvx`)
Run BioMCP in its own ephemeral environment — **never** install `biomcp-python` inside
PhenoCel's core venv (`Zero-PyTorch`, lean dependency hygiene):

```bash
uvx --from biomcp-python==0.7.3 biomcp run
```

- **Inventory:** `36` tools and `2` read-only resources (`biomcp://instructions.md`,
  `biomcp://researcher.md`).
- **Interop note (`fastmcp>=4`):** On connect, `fastmcp` probes `server/discover`;
  `biomcp-python==0.7.3` logs a harmless Pydantic warning to `stderr` and proceeds normally.
- **Mandatory first step:** Per `biomcp://instructions.md`, call `biomcp:think` **before**
  any BioMCP search or getter tool in a session:
  `biomcp:think(thought="...", thoughtNumber=1, totalThoughts=1, nextThoughtNeeded=False)`

### Verified Tool Groups & Exact Argument Names (`biomcp-python==0.7.3`)
- **Core / unified (3):** `think(thought, thoughtNumber, totalThoughts, nextThoughtNeeded)`,
  `search`, `fetch`.
- **Literature PubMed / PubTator3 (2):**
  `article_searcher(chemicals, diseases, genes, keywords, variants, include_preprints=True,
  include_cbioportal=True, page=1, page_size=10)`, `article_getter(pmid)`.
- **ClinicalTrials.gov (6):**
  `trial_searcher(conditions, interventions, other_terms, recruiting_status, phase, study_type,
  page=1, page_size=10, ...)`, `trial_getter(nct_id)`, `trial_protocol_getter(nct_id)`,
  `trial_references_getter(nct_id)`, `trial_outcomes_getter(nct_id)`,
  `trial_locations_getter(nct_id)`.
- **Variants / AlphaGenome (3):**
  `variant_searcher(gene, hgvs, hgvsp, hgvsc, rsid, region, significance,
  include_cbioportal=True, include_oncokb=True, page=1, page_size=10, ...)`,
  `variant_getter(variant_id, include_external=True)`,
  `alphagenome_predictor(chromosome, position, reference, alternate, api_key)`
  *(optional `api_key`)*.
- **BioThings + Enrichr (4):** `gene_getter(gene_id_or_symbol)`, `drug_getter(drug_id_or_name)`,
  `disease_getter(disease_id_or_name)`,
  `enrichr_analyzer(genes, database="pathway", species="human")`.
- **NCI Clinical Trials (6, optional `api_key`):** `nci_organization_searcher` /
  `nci_organization_getter`, `nci_intervention_searcher` / `nci_intervention_getter`,
  `nci_biomarker_searcher`, `nci_disease_searcher`.
- **OpenFDA (12, optional `api_key`):**
  `openfda_approval_searcher(drug, application_number, approval_year, limit, page, api_key)` /
  `openfda_approval_getter`,
  `openfda_adverse_searcher(drug, reaction, serious, limit, page, api_key)` /
  `openfda_adverse_getter`,
  `openfda_label_searcher(name, indication, boxed_warning, section, limit, page, api_key)` /
  `openfda_label_getter`, `openfda_device_searcher` / `openfda_device_getter`,
  `openfda_recall_searcher` / `openfda_recall_getter`,
  `openfda_shortage_searcher` / `openfda_shortage_getter`.

## Ready-to-Paste `mcpServers` Client Config
Compatible with `claude_desktop_config.json`, `.cursor/mcp.json`, and T3 Code:

```json
{{
  "mcpServers": {{
    "phenocel": {{
      "command": "phenocel-mcp",
      "args": ["--transport", "stdio"]
    }},
    "biomcp": {{
      "command": "uvx",
      "args": ["--from", "biomcp-python==0.7.3", "biomcp", "run"]
    }}
  }}
}}
```

## Recipe 1 — Mode B Melanoma / Solid-Tumor Signature Reversal (`PhenoCel + BioMCP`)
1. Read `phenocel://docs/contexts` and `phenocel://docs/interpretation-guardrails`.
2. Call `phenocel:reverse_disease_signature(up_genes=..., down_genes=...,
   context_id="tahoe_solid", exclude_high_toxicity=True, max_promiscuity=0.15,
   clinical_phases=["Launched", "Phase 3"], top_k=5)`.
3. Inspect `diagnostics.query_coverage`, `diagnostics.undersized_signature`,
   `candidate_diagnostics[*]` (`smiles_canonical`, `inchikey`, `aggravated_genes_*`), and
   `results[*].toxicity_alert`.
4. Call `phenocel:explain_match(candidate_id=<name>, up_genes=..., down_genes=...,
   context_id="tahoe_solid", enrichment_provider="enrichr", include_literature=True,
   literature_page_size=3)` to collect pathways, Broad Hub `inchikey`/`smiles_canonical`,
   and Europe PMC `source == "MED"` `pmid` values.
5. Start BioMCP reasoning with `biomcp:think(thought=..., thoughtNumber=1, totalThoughts=1,
   nextThoughtNeeded=False)`, then chain PhenoCel's canonical outputs directly:
   - `biomcp:drug_getter(drug_id_or_name=<name>)` *(resolves DrugBank/ChEMBL/PubChem/ChEBI IDs
     from MyChem.info; in `0.7.3`, its Markdown summary omits the literal `InChIKey` string)*
   - `biomcp:trial_searcher(conditions=["melanoma"], interventions=[<name>], page_size=5)`
   - `biomcp:openfda_adverse_searcher(drug=<name>, limit=5)` and
     `biomcp:openfda_label_searcher(name=<name>, boxed_warning=True, limit=3)`
   - `biomcp:article_getter(pmid=<med_pmid>)` *(when `source == "MED"`)* or
     `biomcp:article_searcher(chemicals=[<name>], diseases=["melanoma"], page_size=5)`
6. Verify cross-lineage consistency in `k562_aligned`, then run `phenocel:export_report`
   with `explanation=<explain_match_payload>`.

## Recipe 2 — Mode C CAR-T / ADC Surface Antigen Modulation (`GPNMB` up)
1. Call `phenocel:find_target_modulators(target_genes=["GPNMB"], direction="up",
   context_id="tahoe_solid", exclude_high_toxicity=True, top_k=5)`.
2. Inspect `target_basal_summaries` (basal expression, `lfc_min`/`lfc_max`, and
   `n_negative_lfc_rows` for soft-clamp basal-zero guards) plus
   `candidate_diagnostics[*].target_details`.
3. For novel analogs outside the `v0.1` catalog, run
   `phenocel:simulate_perturbation(spec=..., search_index=True)` (`zero_shot_OOD`).
4. After `biomcp:think(...)`, hand HGNC `GPNMB` and top candidate `name` / `inchikey` to BioMCP:
   - `biomcp:gene_getter(gene_id_or_symbol="GPNMB")`
   - `biomcp:openfda_approval_searcher(drug=<name>, limit=3)`
   - `biomcp:trial_searcher(interventions=[<name>], other_terms=["GPNMB"], page_size=5)`
5. Export the standalone dossier via `phenocel:export_report`.

## Recipe 3 — Mode A Cross-Modality CRISPR Phenocopy (`MTOR`)
1. Call `phenocel:search_phenocopies(gene_symbol="MTOR", context_id="k562_aligned",
   direction="mimic", exclude_high_toxicity=True, top_k=5)`.
2. Call `phenocel:explain_match(candidate_id=<name>, gene_symbol="MTOR",
   context_id="k562_aligned", enrichment_provider="enrichr", include_literature=True,
   literature_page_size=3)` (or `enrichment_provider="gprofiler"`) for pathway and literature
   confirmation plus `broad_hub_metadata` (`smiles_canonical`, `inchikey`, `known_targets`).
3. After `biomcp:think(...)`, hand normalized HGNC `"MTOR"`, canonical drug `name`, `inchikey`,
   and Europe PMC `MED` `pmid` directly to BioMCP:
   - `biomcp:gene_getter(gene_id_or_symbol="MTOR")`
   - `biomcp:drug_getter(drug_id_or_name=<name>)` *(resolves DrugBank/ChEMBL/PubChem/ChEBI IDs;
     `0.7.3` Markdown omits literal `InChIKey` — retain PhenoCel's `inchikey` for chemical joins)*
   - `biomcp:variant_searcher(gene="MTOR", include_cbioportal=True, include_oncokb=True,
     page_size=5)`
   - `biomcp:article_getter(pmid=<med_pmid>)` *(fallback: `biomcp:article_searcher(
     chemicals=[<name>], genes=["MTOR"], page_size=3)`)*
4. Persist the explained HTML dossier with `phenocel:export_report`.
"""

DOCS_TARA_GUARDRAILS_MD: Final[str] = f"""# PhenoCel v0.2 Tara Rules, 3-Tier Evidence & Guardrails

> {RESEARCH_USE_ONLY_NOTICE_V2}

## 1. The Tara Rule (`not_measured != 0.0`) & Zero Silent Substitution
- **`not_measured != 0.0`:** Unmeasured genes, missing cell-line profiles, missing basal
  expression, and missing viability entries are encoded as `NaN` / masked / `None` — **never**
  silently imputed as `0.0` (measured biological stasis).
- **Zero silent substitution:** Always call `list_packs` first to inspect installed packs,
  cell lines, doses, `EvidenceTier`, and `LicenseTier`. Requesting a missing pack, absent cell
  line, or absent dose fails cleanly rather than substituting another pack or tissue.

## 2. Explicit 3-Tier Evidence & 3-Tier Licensing
- **`EvidenceTier` (never silently blended):**
  - `experimental_direct`: primary wet-lab perturbation atlases (`Tahoe-100M`, `Replogle`,
    `EmeraldBay`, user `pack build`, local `LINCS L1000`).
  - `statistical_transfer_cpu`: optional Layer 2 CPU transfer estimators.
  - `virtual_cell_gpu`: optional Layer 3 virtual-cell predictors (`google/cellgemma-e4b`).
- **`LicenseTier` (audited against upstream terms):**
  - `commercial_safe`: default downloads & bundled tables (`CC0-1.0`, `CC-BY-4.0`, `MIT`,
    `Apache-2.0`). Per the **V2-S3 legal audit**, **`EmeraldBay` 5d (`CC-BY-4.0`)** is the
    default `commercial_safe` experimental viability source.
  - `local_import_only`: user-imported local atlases never redistributed by PhenoCel
    (`LINCS L1000` via `phenocel pack import lincs`).
  - `academic_nc`: non-commercial resources gated behind explicit `allow_non_commercial=True`
    (e.g., **`DepMap PRISM 24Q2`**, classified `academic_nc`/`local_import_only` per
    Broad Portal Terms Apr 2026, `Parse 10M PBMC` [`CC-BY-NC-4.0`], and external
    `AlphaFold Kinome` [`CC BY-NC 4.0`]).

## 3. Calibrated Confidence & Honest Abstention (`Abstain / Low Signal`)
- Every screening response emits `confidence.status` (`high` | `moderate` | `low` | `abstain`)
  calibrated against real empirical catalog backgrounds (`BH-FDR` + empirical `tau_score`).
- When signal falls below the null floor, gene overlap is insufficient, or Mode C target
  dynamic range is inert, PhenoCel returns `status="abstain"` with empty `results` instead of
  fabricating `tau = ±100` on noise (pass `allow_low_signal=True` only for exploratory review).

## 4. Indication-Aware Viability & Cytotoxicity Policy
- **`oncology`:** Preserves cytotoxic anti-neoplastics while annotating experimental viability
  (`EmeraldBay` 5d when measured) and decoupled Szalai (`acute_stress_z`, `prolif_arrest_z`).
- **`non_oncology`:** Automatically filters pan-cytotoxic confounders unless explicitly
  overridden (`exclude_pan_cytotoxic=False`).

## 5. Mode C Target Modulation Caveats (`mRNA != TKI`)
- Mode C uses moderated specificity shrinkage (`s0 = median(RMS_off)`), `delta_min`, optional
  `stage1_sign_guard`, and embedded basal expression (`not_measured` vs measured `0.0`).
- **Mandatory disclosure:** *mRNA knockdown ≠ TKI enzymatic inhibition* (Gate D empirical
  benchmark: `EGFR` mRNA downregulation AUROC **`0.5183`** — enzymatic inhibitors frequently
  act post-translationally without lowering target mRNA).

## 6. Layer 3 Virtual-Cell Caveats (`V2-Gate-B3`, Gates B/C)
- **`V2-Gate-B3` (`COMPOUND_001`):** `PASS_STRUCTURAL_GENUINE` — structural SMILES sensitivity
  is genuine, but outputs remain strictly `domain_status="zero_shot_OOD"` and
  `wet_lab_equivalent=False` (never equate virtual-cell predictions with wet-lab replicates).
- **Gates B/C:** `google/cellgemma-e4b` has a ~49% biological signal ceiling (`nf4` default for
  small molecules vs `int8`/`bf16` for CRISPRi). Unmatched lineages (e.g., `RPE1` small
  molecules) emit Stage-1-only Tara artifacts (`stage2_status="not_measured"`, zero imputation).

## 7. Air-Gapped Privacy & Hardened MCP Execution
- `search_phenocopies`, `reverse_disease_signature`, `find_target_modulators`, `explain_match`
  (default `enrichment_provider="offline"`, `include_literature=False`), and `export_report`
  perform **zero outbound network requests** by default.
- `simulate_perturbation` returns compact `<= 4 KB` summaries + bounded session `artifact_id`
  handles (never raw `19,720 x 3` float arrays). `export_report` writes exclusively inside the
  sandboxed `PHENOCEL_REPORT_DIR` using validated HTML filename slugs.
"""

DOCS_AGENT_RECIPES_MD: Final[str] = f"""# PhenoCel v0.2 Composable Agent Recipes (MCP v2)

> {RESEARCH_USE_ONLY_NOTICE_V2}

`phenocel-mcp` v0.2 stays lean and air-gapped by default while emitting canonical **HGNC**,
**UniProt**, **`kinase_family`**, **SMILES**, **InChIKey**, and session **`artifact_id`**
handles for frictionless multi-MCP composition.

## Recipe 1 — Clinical Reversal Workflow (`PhenoCel -> BioMCP`)
Run **BioMCP** isolated in its own ephemeral venv (`uvx --from biomcp-python==0.7.3 biomcp run`):
1. Call `phenocel:list_packs` and read `phenocel://docs/tara-and-guardrails`.
2. Call `phenocel:reverse_disease_signature(pack_id=..., up_genes=..., down_genes=...,
   indication_context="oncology", collapse_by="scaffold", top_k=10)` -> capture `artifact_id`.
3. Call `phenocel:explain_match(candidate_id=..., artifact_id=<scr_id>,
   enrichment_provider="offline")` for O(1) leading-edge genes and offline ULM pathways
   (opt in to `enrichment_provider="enrichr"` / `include_literature=True` only when external
   transmission is approved).
4. Start BioMCP with `biomcp:think(thought=..., thoughtNumber=1, totalThoughts=1,
   nextThoughtNeeded=False)`, then pass PhenoCel's canonical outputs:
   - `biomcp:drug_getter(drug_id_or_name=<name>)`
   - `biomcp:trial_searcher(conditions=[...], interventions=[<name>], page_size=5)`
   - `biomcp:openfda_adverse_searcher(drug=<name>, limit=5)`
   - `biomcp:article_getter(pmid=<med_pmid>)` *(strictly when `source == "MED"`)*
5. Export the standalone HTML dossier into the sandbox via
   `phenocel:export_report(artifact_id=<scr_id>, explanation_artifact_id=<exp_id>,
   filename_slug="clinical_reversal.html")`.

## Recipe 2 — Mode C Surface Antigen / Target Modulation (`GPNMB` / `CD274`)
1. Call `phenocel:find_target_modulators(pack_id=..., target_genes=["CD274"],
   direction="down", indication_context="oncology", top_k=10)`.
2. Inspect `confidence.status` (honest abstention if dynamic range is inert like `GPNMB`),
   `target_basal_summaries` (`basal_status="measured"` vs `"not_measured"`, plus mandatory
   *mRNA knockdown ≠ TKI enzymatic inhibition* notice), and `viability`.
3. Call `phenocel:explain_match(candidate_id=..., artifact_id=<scr_id>)` and chain into
   `biomcp:gene_getter` + `biomcp:trial_searcher` + `phenocel:export_report`.

## Recipe 3 — Bidirectional `AlphaFold Kinome <-> PhenoCel <-> BioMCP` (UniProt Handoff)
**Critical taxonomic & legal distinction (NEVER conflate):**
- **PhenoCel offline `IdBridge` pre-filter (`commercial_safe`):** Derived from `UniProt
  pkinfam.txt` (`CC-BY-4.0`), tagging **`390` canonical Ser/Thr kinases** (`kinase_family ==
  "ser_thr"`), excluding **`92` tyrosine kinases** (`"tyrosine"`), and separating **`30`
  atypical** kinases (`"atypical"`). PhenoCel **never** redistributes AlphaFold Kinome data.
- **External `AlphaFold Kinome` (`CC BY-NC 4.0`, non-commercial only):** Covers **`372`
  Ser/Thr kinases × `211,888` phosphosites** (`https://alphafold.ebi.ac.uk`) and **`0`
  tyrosine kinases**.

### Mandatory Guardrails for AlphaFold Kinome Chaining
1. Check `known_target_kinase_families` and `known_target_uniprot_ids` on `MatchResultV2`
   (or `phenocel.ids.is_alphafold_kinome_ser_thr_eligible(...)`).
2. **Strictly exclude tyrosine kinases** (0 coverage in AlphaFold Kinome): never query
   `EGFR`, `ABL1`, `ALK`, `VEGFR`/`KDR`, `JAK1`, `JAK2`, `JAK3`, `MET`, `BTK`, or `SRC`
   against AlphaFold Kinome.
3. **Verify `CC BY-NC 4.0` eligibility** before calling external AlphaFold Kinome APIs (academic
   / non-commercial workflows only; omit in commercial deployments).
4. **Tara rule on external 404s:** If one of the `390` UniProt Ser/Thr kinases is not among
   the `372` covered by AlphaFold Kinome (HTTP 404 / absent), record it as `not_measured` —
   never impute `0.0`.
5. Chain eligible Ser/Thr hits (e.g., `MTOR` [`P42345`], `AKT1` [`P31749`], `CDK2` [`P24941`],
   `BRAF` [`P15056`], `AURKA` [`O14965`]) into external AlphaFold Kinome phosphosite models and
   then `BioMCP` (`variant_searcher`, `trial_searcher`).

## Recipe 4 — Layer 3 Simulation + Artifact Handoff (`Biomni` / `ToolUniverse` Ready)
1. Call `phenocel:simulate_perturbation(spec=..., predictor_id="cellgemma-e4b",
   search_index=False)` -> returns a compact `<= 4 KB` `SimulationSummaryResponse` with a
   session `artifact_handle.artifact_id` (`sim_...`, `expires_policy="session_lru_32"`).
2. Screen the in-memory `19,720`-gene artifact without round-tripping float arrays:
   `phenocel:reverse_disease_signature(pack_id=..., simulation_artifact_id=<sim_id>, top_k=10)`
   or `phenocel:search_phenocopies(pack_id=..., simulation_artifact_id=<sim_id>, top_k=10)`.
3. Explain a candidate in O(1) preserving `virtual_cell_gpu` provenance:
   `phenocel:explain_match(candidate_id=..., artifact_id=<sim_id>, pack_id=...)`.
4. Export the sandboxed HTML dossier:
   `phenocel:export_report(artifact_id=<sim_id>, filename_slug="simulation_dossier.html")`.
"""

__all__ = [
    "CONTEXT_METADATA_URI_TEMPLATE",
    "DOCS_AGENT_RECIPES_MD",
    "DOCS_AGENT_RECIPES_URI",
    "DOCS_BIOMCP_MD",
    "DOCS_BIOMCP_URI",
    "DOCS_CONTEXTS_MD",
    "DOCS_CONTEXTS_URI",
    "DOCS_GUARDRAILS_MD",
    "DOCS_GUARDRAILS_URI",
    "DOCS_TARA_GUARDRAILS_MD",
    "DOCS_TARA_GUARDRAILS_URI",
    "INDICES_CATALOG_URI",
    "PACKS_CATALOG_URI",
    "PACK_METADATA_URI_TEMPLATE",
]
