# PhenoCel ↔ AlphaFold Kinome ↔ BioMCP Chaining Recipe (`v0.2`)

This recipe connects **structural Ser/Thr kinase–phosphosite specificity** (`AlphaFold Kinome`, Google DeepMind) with **inverse pharmacotranscriptomics** (`PhenoCel`) and **clinical/regulatory/literature evidence** (`BioMCP`), bridged natively by PhenoCel's offline **`UniProt` IDs** and **`kinase_family`** annotations.

---

## 1. Mandatory Dual Guardrails (Non-Negotiable)

Before invoking `AlphaFold Kinome` (`https://alphafold.ebi.ac.uk`), every agent **MUST** enforce both guardrails below:

### Guardrail 1 — Strictly Ser/Thr Kinases Only (`0` Tyrosine Kinases)
Distinguish precisely between PhenoCel's offline pre-filter and the external `AlphaFold Kinome` API coverage:

1. **PhenoCel Offline `IdBridge` Taxonomic Pre-Filter (`commercial_safe`):**
   - Compiled from `UniProt pkinfam.txt` (`CC-BY-4.0`, Release `2026_04`, `512` human kinases): **`390` Ser/Thr kinases** (`is_alphafold_kinome_ser_thr_eligible=True`), **`92` Tyrosine kinases excluded** (`kinase_family="tyrosine"`), and **`30` Atypical kinases** (`kinase_family="atypical"`).
   - Exposed automatically on PhenoCel hits via `known_target_uniprot_ids`, `known_target_kinase_families`, and `IdBridge.is_alphafold_kinome_ser_thr_eligible`.
2. **External `AlphaFold Kinome` REST API (`alphafold.ebi.ac.uk`):**
   - Covers **`372` human Ser/Thr kinases × `211,888` human phosphosites** and **`0` tyrosine kinases**.
   - **Explicitly Excluded Tyrosine Kinases (NEVER query AFK for these):** `EGFR`, `ABL1`, `ALK`, `VEGFR` / `KDR`, `JAK1`, `JAK2`, `JAK3`, `MET`, `BTK`, `SRC` (and all other `kinase_family == "tyrosine"` targets).
   - **Tara Handling for Uncovered Kinases (`390` pre-filter vs `372` API):** Because `18` Ser/Thr kinases in `pkinfam.txt` may not have an entry in the `372`-kinase AFK API, **handle HTTP `404` or missing kinase responses cleanly as `not_measured`** (`null`) — **NEVER impute `0.0`**.

### Guardrail 2 — External `CC BY-NC 4.0` Legal Boundary
- `AlphaFold Kinome` is licensed strictly under **`CC BY-NC 4.0`** (Non-Commercial).
- PhenoCel (`Apache-2.0`) **never** bundles, caches for redistribution, or embeds `AlphaFold Kinome` data inside its `commercial_safe` packs or wheels.
- Chaining to `alphafold.ebi.ac.uk` is **strictly runtime opt-in** for academic/non-commercial research. **Commercial or industrial users must NOT invoke `AlphaFold Kinome` without appropriate commercial licensing** (PhenoCel's offline `UniProt` IDs and `kinase_family` metadata remain `commercial_safe` and usable independently).

---

## 2. Flow 3A — Upstream (`CPTAC` Phosphoproteomics + `AlphaFold Kinome` → `PhenoCel` → `BioMCP`)

Use this flow when starting from tumor/disease phosphoproteomics (e.g., `CPTAC`) to identify drugs that phenocopy kinase loss or reverse the downstream transcriptional program:

1. **Infer Hyperactive Ser/Thr Kinase (`AlphaFold Kinome`, opt-in NC):**
   - Query `AlphaFold Kinome` with differential phosphosites from the phosphoproteomics dataset to prioritize an active **Ser/Thr kinase** and obtain its canonical **`UniProt` ID** and `HGNC` symbol (e.g., `MTOR` / `P42345`, `AURKB` / `Q96GD4`, `PLK1` / `P53350`, `CDK4` / `P11802`, `AKT1` / `P31749`).
   - Confirm the target is a Ser/Thr kinase (not a tyrosine kinase) and that non-commercial use is permitted.
2. **Screen in `PhenoCel` (Layer 1 Experimental-First, Air-Gapped):**
   - Call `list_packs` to confirm coverage (`replogle_k562`, `replogle_rpe1`, `tahoe_100m_full`, or local `lincs`).
   - **Mode A (`search_phenocopies`):** Pass the Ser/Thr kinase gene/UniProt perturbation from `replogle_k562` or `replogle_rpe1` against `tahoe_100m_full` (with `collapse_by="scaffold"` and explicit `indication_context`) to find selective small-molecule phenocopies.
   - **Mode B (`reverse_disease_signature`):** If paired RNA-seq from the same cohort is available, reverse the downstream transcriptional signature in `tahoe_100m_full`.
   - Respect `ConfidenceStatus == "abstain"` (stop if signal is below null floor).
3. **Audit Selectivity & Explain Offline (`explain_match`):**
   - Inspect `consensus` (`n_lines_supporting / n_lines_measured`), `viability` (`emeraldbay_5d` or `not_measured`), decoupled Szalai (`szalai_acute_stress_z`, `szalai_prolif_arrest_z`), and offline `ULM`/`WMean` pathways.
4. **Clinical & Regulatory Validation (`BioMCP`):**
   - Call `biomcp:think` first, then pass PhenoCel's canonical drug names, `InChIKey`, and `HGNC`/`UniProt` target IDs to `drug_getter`, `trial_searcher`, `openfda_approval_searcher`, and `article_searcher`.

---

## 3. Flow 3B — Downstream (`PhenoCel` → `AlphaFold Kinome` Target-Engagement Biomarkers → `BioMCP`)

Use this flow when `PhenoCel` prioritizes a Ser/Thr kinase inhibitor and you need **pharmacodynamic (PD) phosphosite biomarkers** to verify target engagement in wet-lab validation (Western blot / phospho-MS):

1. **Prioritize Candidate in `PhenoCel`:**
   - Run `search_phenocopies` (Mode A) or `reverse_disease_signature` (Mode B) and `explain_match` on the top candidate.
   - Read `known_targets`, `known_target_uniprot_ids`, and `known_target_kinase_families` directly from the `MatchResultV2` payload.
2. **Enforce Ser/Thr Pre-Filter & NC Check:**
   - Check that the annotated target has `kinase_family == "ser_thr"` (`is_alphafold_kinome_ser_thr_eligible == True`) and a non-empty `UniProt` ID.
   - If the target is a tyrosine kinase (e.g., `EGFR`, `ABL1`, `ALK`, `KDR`, `JAK1`, `MET`, `BTK`, `SRC`), **do NOT call `AlphaFold Kinome`**; state clearly that AFK covers `0` tyrosine kinases and proceed directly to `BioMCP`.
   - Confirm non-commercial eligibility (`CC BY-NC 4.0`).
3. **Query `AlphaFold Kinome` for Substrate Phosphosites:**
   - Query `alphafold.ebi.ac.uk` with the target's `UniProt` accession to retrieve high-confidence predicted substrate phosphosites as candidate **target-engagement PD biomarkers** for dosing experiments.
   - If the API returns HTTP `404` (kinase outside the `372` Ser/Thr subset), record `not_measured` (never impute `0.0`).
   - Optionally apply a soft contextual rerank when paired phosphoproteomics is available, **without** removing or altering PhenoCel's calibrated `tau_score` / `fdr_bh` ranking.
4. **Chain into `BioMCP` & Export Dossier:**
   - Validate clinical trials, FDA status, and literature via `BioMCP` (`biomcp:think` first), then call `export_report(artifact_id=..., filename_slug="...")`.
