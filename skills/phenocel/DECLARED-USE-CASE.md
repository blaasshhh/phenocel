# PhenoCel — Declared Use Case & Operational Boundaries (`v0.2`)

> **Software License:** Apache License 2.0 (`Apache-2.0`)  
> **Architecture Paradigm:** Experimental-First, Virtual-Cell-Extended (`ADR-001`–`ADR-008`)

---

## 1. Declared Scope & 3-Layer Evidence Model (`EvidenceTier`)

PhenoCel (`v0.2`) is an open-source, Zero-GPU, air-gapped, commercially clean engine for **inverse pharmacotranscriptomics**: matching disease signatures, genetic perturbations, or target-modulation goals against full-genome perturbation atlases to prioritize candidate compounds and mechanisms for wet-lab follow-up.

Every pack, candidate, and response explicitly declares its `EvidenceTier` and never silently blends tiers:

| Layer | `EvidenceTier` | Status in `v0.2.0` | Concrete Backends & Packs | Intended Use |
| :---: | :--- | :---: | :--- | :--- |
| **Layer 1 (Primary)** | `experimental_direct` | **Active (Default)** | Official `commercial_safe` packs: `tahoe_100m_full` (`CC0-1.0`, 50 lines × 379 drugs × 3 doses, 25,321 genes), `replogle_k562` (`CC-BY-4.0`, 2,057 × 8,481), `replogle_rpe1` (`CC-BY-4.0`, 2,393 × 8,712), `emeraldbay` (`CC-BY-4.0`, 91 treatments incl. 47 combos × 52 lines + 5-day viability). Local breadth via `phenocel pack import lincs` (`33K+` GEO compounds, `local_import_only`) and private lab data via `phenocel pack build` (DESeq2/edgeR/limma/scanpy/`cell-eval2`/`.h5ad`). | Primary hypothesis generation, multi-line consensus reversal, genetic phenocopy discovery, and internal pharma/academic screening. |
| **Layer 2** | `statistical_transfer_cpu` | **Deferred to `v0.3.0`** | Reserved architectural slot (`phenocel.predictors.rhaister`, `Apache-2.0`), gated behind empirical `V3-Gate-G` (`$0` CPU). | Cross-cell-line statistical transfer only if `V3-Gate-G` proves improvement over Layer 1 pan-solid consensus. |
| **Layer 3 (Opt-in)** | `virtual_cell_gpu` | **Active (Opt-in Plugin)** | Isolated `google/cellgemma-e4b` (`Apache-2.0`) plugin via remote Modal HTTP or local GPU (`[inference-local]`). | Strictly for novel SMILES (`COMPOUND_001` verified in `V2-Gate-B3`), unmeasured doses, or on-demand drug combinations absent from Layer 1 atlases. |

---

## 2. Strict 3-Tier Licensing Policy (`LicenseTier`, `ADR-004`)

PhenoCel verifies upstream primary-source terms (never relying solely on derived Hugging Face dataset cards or aggregator query flags) and enforces three tiers in code:

1. **`commercial_safe` (Default, `allow_non_commercial=False`):** Strictly `CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`, or U.S. Public Domain (`17 U.S.C. § 105`). Governs the core Python wheel, bundled offline ID tables (`HGNC` `CC0-1.0`, `UniProt pkinfam.txt` `CC-BY-4.0`), offline functional collections (`Hallmark`, `PROGENy`, `Reactome`, `WikiPathways`, `GO BP`, and the 24-source zero-taint `CC-BY-4.0` TF regulon subset), and all official `v0.2` packs (`tahoe_100m_full`, `replogle_k562`, `replogle_rpe1`, `emeraldbay`, with `FDA Orange Book` + `Open Targets v26.09` metadata and `EmeraldBay` 5-day viability).
2. **`local_import_only`:** Public repositories compiled strictly on the user's machine (`phenocel pack import lincs` from NCBI GEO `GSE92742`/`GSE70138`). PhenoCel **never** hosts, mirrors, or redistributes CLUE bundles.
3. **`academic_nc` (Opt-in `--allow-non-commercial` / `allow_non_commercial=True`):** Non-Commercial, Share-Alike, Academic Free License, or RUO resources (`Broad DepMap PRISM 24Q2`, `Broad Drug Repurposing Hub 20200324`, `Parse 10M PBMC`, full OmniPath `CollecTRI`, `STATE`, `DrugReflector` software/weights, external `AlphaFold Kinome` `CC BY-NC 4.0`). Strictly excluded from `commercial_safe` packs.

---

## 3. Air-Gapped Privacy & Research-Use-Only Boundary

- **Air-Gapped by Default:** Core screening (`search`, `reverse`, `target`), ID bridging (`HGNC`/`Ensembl`/`UniProt`/`Entrez`), offline functional projection (`ULM`/`WMean`), and HTML report generation make **zero outbound HTTP requests** (`enrichment_provider="offline"`, `air_gapped=True`). Patient signatures, proprietary SMILES, and internal DE tables never leave the local machine unless the user explicitly enables an external provider (`enrichr`, `gprofiler`, `europepmc`) or a remote Layer 3 endpoint.
- **Research-Use-Only (RUO):** PhenoCel is a preclinical computational prioritization tool. Outputs must never be used for clinical diagnosis, prognosis, or off-label clinical treatment decisions without independent wet-lab and clinical validation.

---

## 4. Explicit Non-Goals

PhenoCel intentionally **does not** attempt to be:
- A clinical decision support system or diagnostic device.
- A replacement for clinical/regulatory/literature gateways (**BioMCP** handles ClinicalTrials.gov, OpenFDA, PubTator3, MyVariant, and MyChem; PhenoCel hands off canonical names, `InChIKey`, `HGNC`, and `UniProt` IDs).
- A replacement for single-cell preprocessing suites (`scanpy`, `Seurat`) or structural phosphoproteomics platforms (`AlphaFold Kinome`).
- A redistribution mirror for non-commercial or copyleft datasets (`CLUE`, `DepMap PRISM 24Q2`, `Parse 10M PBMC`, raw `ChEMBL` `CC-BY-SA-3.0` dumps, or `AlphaFold Kinome` `CC BY-NC 4.0` tables).
- A vector-database or Docker-heavy server (core runs on local `numpy.memmap` + `pyarrow` Parquet in `<1 s` standard / `2–10 s` deep CPU on a 16 GB laptop, with Zero-PyTorch and Zero-DuckDB in the core install).
