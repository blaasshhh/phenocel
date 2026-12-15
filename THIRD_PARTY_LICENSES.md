# Third-Party Data, Metadata, Functional Collections & Model Licenses (`v0.2`)

> **PhenoCel Core Software License:** [Apache License 2.0](LICENSE) (`Apache-2.0`)  
> **Architecture Decision Record:** `ADR-004` (*Strict 3-Tier Commercial-Safe Licensing*)  
> **Release Sync & Audit Date:** `2026-12-15` (Primary upstream source audit: `2026-12-12`)

PhenoCel (`v0.2`) is open-source software distributed under the **Apache License 2.0** (`LICENSE`). Because pharmacotranscriptomics engines combine software, perturbation atlases, biological identifier mappings, chemical/clinical annotations, pathway/regulon collections, and optional virtual-cell models, PhenoCel enforces an explicit **3-Tier License Policy (`LicenseTier`)** in code (`PackRegistry`, `PackStore`, `PackBuilder`, and `ProvenanceBlock`).

### PhenoCel 3-Tier License Policy (`ADR-004`)

| `LicenseTier` | Permitted Upstream Licenses | Distribution & Runtime Enforcement |
| :--- | :--- | :--- |
| **`commercial_safe`** | Strictly `CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`, or U.S. Public Domain (`17 U.S.C. § 105`). **ZERO** `CC-BY-NC`, `CC-BY-SA`, `GPL`/`LGPL`, `AFL`, or custom non-commercial restrictions. | **Default** for the core Python wheel, all automatic downloads, and all official PhenoCel `v0.2` packs (`allow_non_commercial=False`). |
| **`local_import_only`** | Publicly accessible upstream repositories carrying redistribution, continuity-of-terms, or custom portal constraints. | Compiled strictly on the user's local machine from public upstream endpoints (e.g., `phenocel pack import lincs` from NCBI GEO); **NEVER** hosted, mirrored, or redistributed by PhenoCel. |
| **`academic_nc`** | Non-Commercial, Research-Use-Only, Share-Alike, Academic Free License, or copyleft terms (`CC-BY-NC-4.0`, `CC-BY-SA`, `AFL-3.0`, `LGPLv3`, CLUE RUO, DepMap NC). | Strictly opt-in via `--allow-non-commercial` / `allow_non_commercial=True` (or external opt-in agent recipes); **NEVER** bundled inside `commercial_safe` packs. |

> **Primary-Source Verification Principle:** PhenoCel audits the **original upstream license and portal terms of use** for every dataset, sub-network edge source, and model checkpoint—never relying solely on derived Hugging Face dataset cards or aggregator query flags (as demonstrated by `Parse 10M PBMC`, `Broad DepMap PRISM 24Q2`, and OmniPath `CollecTRI`).

---

## 1. Official `commercial_safe` Perturbation Atlases (Pack `v2`)

| Pack ID(s) | Upstream Dataset | Pinned Revision / Checksum / DOI | Compiled `0.2.0` Pack `v2` `manifest.json` SHA-256 | Upstream SPDX | `LicenseTier` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tahoe_100m_full` | Tahoe-100M (`tahoebio/Tahoe-100M` & `tahoebio/tahoe-de-rhaister`) | Rev `349e2a55f5538a3e73b32a06c6bdd8e9e87011e8` (PyDESeq2); companion rev `c7963cf334bec0683225d41c9586d900ca6303a2` | `4b03ae3f88326ad26d52992dc5a1d6fbe7bf902576c7b94c47cc6df741fd0d99` | `CC0-1.0` | `commercial_safe` |
| `replogle_k562` | Replogle et al. 2022 Genome-Scale Perturb-seq (K562) | DOI `10.25452/figshare.plus.20029387.v1` (MD5 below) | `1bf11ecc29ba30835608fe6ec54250488e491b0b9bc751a3597e46b652191ccc` | `CC-BY-4.0` | `commercial_safe` |
| `replogle_rpe1` | Replogle et al. 2022 Genome-Scale Perturb-seq (RPE1) | DOI `10.25452/figshare.plus.20029387.v1` (MD5 below) | `5a8a83e47ffd8218c537f4816ea05e854299b04f884c2abc376ae2580b5235b7` | `CC-BY-4.0` | `commercial_safe` |
| `emeraldbay` | Tahoe EmeraldBay (+ 5-day experimental viability) | Rev `752eb8f0d68765fe554194b6c003dfb782ad661d` | `6da6cf77f77f0c316a2ca6b12c143f327c5ccad62ecc6c4fe616945b77d9fe12` | `CC-BY-4.0` | `commercial_safe` |

### 1.1 Tahoe-100M (`tahoe_100m_full`)
- **Primary URL:** `https://huggingface.co/datasets/tahoebio/Tahoe-100M`
  - PyDESeq2 differential expression tables: `metadata/pseudobulk_differential_expression` at pinned revision `349e2a55f5538a3e73b32a06c6bdd8e9e87011e8`.
  - Companion differential expression repository: `https://huggingface.co/datasets/tahoebio/tahoe-de-rhaister` at pinned revision `c7963cf334bec0683225d41c9586d900ca6303a2`.
- **Upstream SPDX License:** **`CC0-1.0`** (verified via Hugging Face dataset card metadata and repository `LICENSE.md`).
- **`LicenseTier`:** `commercial_safe`.
- **Attribution:** Tahoe Bio / Vevo Therapeutics (*Tahoe-100M*, Svensson et al., 2025/2026; CC0 1.0 Universal Public Domain Dedication).

### 1.2 Replogle 2022 Perturb-seq (`replogle_k562`, `replogle_rpe1`)
- **Primary URL & DOI:** `https://figshare.com/articles/dataset/20029387` — DOI `10.25452/figshare.plus.20029387.v1`
  - `K562_essential_normalized_bulk_01.h5ad` — MD5: `30496767641cd2e660ee6ecb5baee132`
  - `rpe1_normalized_bulk_01.h5ad` — MD5: `6f1e7d6a09e2f869759e3c4526b7f171`
- **Upstream SPDX License:** **`CC-BY-4.0`** (verified directly via Figshare Plus API `license.name == "CC BY 4.0"`).
- **`LicenseTier`:** `commercial_safe`.
- **Attribution & Modification Notice (CC-BY-4.0 § 3(a)(1)(B)):** Replogle, J. M., Saunders, R. A., Pogson, A. N., Hussmann, J. A., Lenail, A., Guna, A., Mascibroda, L., Wagner, E. J., Adelman, K., Lithwick-Yanai, G., Iremadze, N., Oberstrass, F., Lipson, D., Bonnar, J. L., Jost, M., Norman, T. M., & Weissman, J. S. (2022). *Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq.* Cell, 185(14), 2559–2575. Licensed under Creative Commons Attribution 4.0 International (`CC-BY-4.0`). **Data Sanitization Note:** `213` non-finite `+inf` entries in the compiled `2,393`-perturbation `replogle_rpe1` Pack `v2` (`ATF3: 91`, `CCL2: 122`; `253` total in the raw upstream `.h5ad` prior to non-targeting control and gene filtering) are sanitized to IEEE-754 `NaN` (`not_measured`) during compilation and recorded in `manifest.json["sanitized_nonfinite_audit"]`.

### 1.3 EmeraldBay (`emeraldbay` + 5-Day Experimental Viability)
- **Primary URL:** `https://huggingface.co/datasets/tahoebio/EmeraldBay` (pinned revision `752eb8f0d68765fe554194b6c003dfb782ad661d`).
- **Upstream SPDX License:** **`CC-BY-4.0`** (the dataset card `README.md` declares `license: cc-by-4.0`, whereas the repository `LICENSE.md` text contains `CC0 1.0 Universal`; PhenoCel conservatively applies the stricter **`CC-BY-4.0`** obligation with full attribution).
- **`LicenseTier`:** `commercial_safe`.
- **Attribution:** Tahoe Therapeutics (*EmeraldBay* 1.8M single-cell perturbation & 5-day growth-rate dataset across 52 cell lines × 91 treatments including combinations; licensed under Creative Commons Attribution 4.0 International, `CC-BY-4.0`).

---

## 2. Bundled Offline Biological ID Tables (`src/phenocel/ids/data/`)

PhenoCel bundles a compiled offline human identifier & kinase family table (`hgnc_human_ids_v1.parquet`, SHA-256 `2cc40ce6bdc3d9166cece658fb760074cee874c720ea42efb94d513b9d86a48f`, `license_tier: "commercial_safe"`) built strictly from the two sources below:

| Resource | Upstream Release / Timestamp | Scope in PhenoCel | Upstream SPDX | `LicenseTier` |
| :--- | :--- | :--- | :--- | :--- |
| **HGNC Complete Set** (`hgnc_complete_set.txt`) | `Last-Modified: Tue, 08 Dec 2026 16:14:41 GMT` | 45,632 approved human genes (19,300 protein-coding), HGNC/Ensembl/Entrez/UniProt aliases | `CC0-1.0` | `commercial_safe` |
| **UniProt Human & Mouse Protein Kinases** (`pkinfam.txt`) | `Release: 2026_04 of 04-Nov-2026` | 512 human kinases (`390` Ser/Thr, `92` Tyr, `30` Atypical) | `CC-BY-4.0` | `commercial_safe` |

- **HGNC Complete Set (`hgnc_complete_set.txt`)**
  - **Primary URL:** `https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt` (`Last-Modified: Tue, 08 Dec 2026 16:14:41 GMT`, `45,632` approved human genes).
  - **Upstream SPDX:** **`CC0-1.0`** (Public Domain). **`LicenseTier`:** `commercial_safe`.
  - **Attribution:** HUGO Gene Nomenclature Committee (HGNC), EMBL-EBI (`https://www.genenames.org/`).
- **UniProt Human & Mouse Protein Kinases (`pkinfam.txt`)**
  - **Primary URL:** `https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/docs/pkinfam.txt` (`Release: 2026_04 of 04-Nov-2026`, `512` human kinases: `390` Ser/Thr, `92` Tyr, `30` Atypical).
  - **Upstream SPDX:** **`CC-BY-4.0`**. **`LicenseTier`:** `commercial_safe`.
  - **Attribution:** UniProt Consortium (`https://www.uniprot.org/terms`, Creative Commons Attribution 4.0 International, `CC-BY-4.0`).

---

## 3. Chemical, Clinical & Phenotypic Metadata Sources (`commercial_safe`)

PhenoCel `v0.2` replaces the legacy `v0.1` Broad Drug Repurposing Hub `20200324` metadata with a clean, provenance-tracked three-source `commercial_safe` pipeline:

| Priority | Source | Version / Snapshot | Upstream License / SPDX | `LicenseTier` | Role in PhenoCel |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Tahoe-100M & EmeraldBay Drug Metadata** (`drug_metadata.parquet`) | Pinned HF revisions (Section 1) | `CC0-1.0` / `CC-BY-4.0` | `commercial_safe` | Primary source for canonical SMILES, broad/fine MoA, and annotated targets |
| **2** | **U.S. FDA Orange Book Data Files** (`products.txt`) | Verified snapshot (`48,991` lines in `products.txt`) | **Public Domain** (`17 U.S.C. § 105`) | `commercial_safe` | Primary U.S. FDA approval verification |
| **3** | **Open Targets Platform** | `apiVersion 26.9.0`, `dataVersion 26.09` | `CC0-1.0` (Data) / `Apache-2.0` (Code & GraphQL API) | `commercial_safe` | Secondary clinical stage (`maximumClinicalStage`), target-symbol normalization, and MoA gap-filling |

### 3.1 Tahoe-100M & EmeraldBay Drug Metadata (`drug_metadata.parquet`)
- **Upstream SPDX:** **`CC0-1.0`** (`Tahoe-100M`) and **`CC-BY-4.0`** (`EmeraldBay`).
- **`LicenseTier`:** `commercial_safe`.
- **Scope & Attribution:** Primary source for compound structures (SMILES), broad/fine mechanism-of-action (MoA) labels, and target annotations. Attributed to Tahoe Bio / Vevo Therapeutics / Tahoe Therapeutics (see Section 1).

### 3.2 U.S. FDA Orange Book Data Files (`products.txt`)
- **Primary URLs:** `https://www.fda.gov/drugs/drug-approvals-and-databases/orange-book-data-files` (direct ZIP: `https://www.fda.gov/media/76860/download?attachment`, verified `48,991` lines in `products.txt`).
- **Upstream License:** **Public Domain** (U.S. Government Work under `17 U.S.C. § 105`).
- **`LicenseTier`:** `commercial_safe`.
- **Attribution:** U.S. Food and Drug Administration (FDA), *Approved Drug Products with Therapeutic Equivalence Evaluations (Orange Book)*.

### 3.3 Open Targets Platform (`apiVersion 26.9.0`, `dataVersion 26.09`)
- **Primary URLs:** `https://platform-docs.opentargets.org/licence` and `https://api.platform.opentargets.org/api/v4/graphql`.
- **Upstream SPDX:** **`CC0-1.0`** (Data) / **`Apache-2.0`** (Codebases & GraphQL API).
- **`LicenseTier`:** `commercial_safe`.
- **Explicit Upstream Provenance & Anti-SA-Taint Audit Note:** Open Targets Platform explicitly states on its official Licence page (`https://platform-docs.opentargets.org/licence`):
  > *"Open Targets Platform is marked with CC0 1.0. This dedicates the data to the public domain, allowing downstream users to consume the data without restriction"*
  >
  > *"Please note that all data sources listed in the table, including the ones labeled with 'commercial use for Open Targets', have agreed for their data to be used without restriction by all Open Targets users."*

  Because Open Targets' upstream source table lists `ChEMBL` under `CC-BY-SA-3.0` (whereas `Drugs@FDA via openFDA` is `CC0-1.0`), PhenoCel enforces three defense-in-depth safeguards:
  1. Prioritizes **`Tahoe`** (`CC0-1.0` / `CC-BY-4.0`) and **`FDA Orange Book`** (U.S. Public Domain) first;
  2. Queries Open Targets strictly for secondary clinical-stage (`maximumClinicalStage`), target-symbol normalization, and MoA gap-filling with explicit per-row `metadata_source` tracking; and
  3. **Never** downloads, bundles, or redistributes raw `ChEMBL` database dumps.
- **Attribution:** Ochoa, D. et al. (2023) / Open Targets Platform (`https://platform.opentargets.org/`, `CC0-1.0`).

---

## 4. Offline Functional Space Collections (`phenocel.functional`, `commercial_safe`)

PhenoCel's air-gapped pure-NumPy functional projection engine (`ULM` / `WMean`) ships two SHA-256-verified `commercial_safe` compressed JSON bundles under `src/phenocel/functional/data/` (indexed by `src/phenocel/functional/data/manifest.json`):

- **`core_compact_v1.json.gz`** (`109,971 B`, SHA-256 `c797579dcaab4ab98a424b8ee88084652063dbb5b64b6ed884674d7d22969072`, loaded by default): `50` MSigDB Hallmark (`CC-BY-4.0`), `14` PROGENy (`Apache-2.0`), and `860` zero-taint `CC-BY-4.0` TF regulons (`416` active `>= 5` target genes in the compiled `V2-S4` bundle vs. `414` in the `V2-Gate-F` Tahoe pilot; `24,764` raw / `24,400` unique TF–target edges across the `21` non-empty `CC-BY-4.0` sub-sources out of `24` audited OmniPath commercial-safe sub-sources; `0` SA/NC/GPL/AFL edges).
- **`reactome_wikipathways_v1.json.gz`** (`348,686 B`, SHA-256 `2de1dfab2596955b3da2f1296065843232bf8d1bcaf7bad3040d93149824e3fa`, lazy-loaded on demand): `1,839` Reactome pathways (`CC0-1.0`) and `925` WikiPathways (`CC0-1.0`).
- **External GMT Support (`GO BP`):** `Gene Ontology Biological Process` (`GO BP`, `CC-BY-4.0`) is audited `commercial_safe` and supported via PhenoCel's external GMT loader (`load_gmt_collection`) rather than bundled inside the default wheel to keep wheel size lean.

| Collection | Release / Bundled Scope | Primary Upstream URL | Upstream SPDX | `LicenseTier` | Attribution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MSigDB Hallmark** (`h.all.v2026.1.Hs.symbols.gmt`) | Release `2026.1.Hs` (`50` gene sets in `core_compact_v1.json.gz`) | `https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/h.all.v2026.1.Hs.symbols.gmt` | `CC-BY-4.0` | `commercial_safe` | Liberzon et al. (2015), Broad Institute MSigDB |
| **PROGENy** (14 signaling pathways) | Verified GitHub SPDX + OmniPath `/resources` (`14` pathways in `core_compact_v1.json.gz`) | `https://github.com/saezlab/progeny` | `Apache-2.0` | `commercial_safe` | Schubert et al. (2018), Saez-Rodriguez Lab |
| **Reactome Pathways** | Release `2026.1.Hs` (`1,839` pathways in `reactome_wikipathways_v1.json.gz`, lazy) | `https://reactome.org/download/current/ReactomePathways.gmt.zip` (MSigDB mirror: `c2.cp.reactome.v2026.1.Hs.symbols.gmt`) | `CC0-1.0` | `commercial_safe` | Reactome Consortium (`https://reactome.org/license`) |
| **WikiPathways** | Release `2026.1.Hs` (`925` pathways in `reactome_wikipathways_v1.json.gz`, lazy) | `https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/c2.cp.wikipathways.v2026.1.Hs.symbols.gmt` | `CC0-1.0` | `commercial_safe` | WikiPathways Consortium (`https://wikipathways.org/`) |
| **Gene Ontology Biological Process (`GO BP`)** | Release `2026.1.Hs` (audited `commercial_safe`; external GMT via `load_gmt_collection`, not bundled in wheel) | `https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/c5.go.bp.v2026.1.Hs.symbols.gmt` | `CC-BY-4.0` | `commercial_safe` | Gene Ontology Consortium (`http://geneontology.org/docs/go-citation-policy/`) |
| **Zero-Taint `CC-BY-4.0` TF Regulon Subset** | `860` zero-taint TFs (`416` active `>= 5` genes in compiled `core_compact_v1.json.gz` vs. `414` in `V2-Gate-F` Tahoe pilot; `24,764` raw / `24,400` unique TF–target edges) | Edge-filtered reconstruction from OmniPath `/resources` (`21` non-empty out of `24` audited `CC-BY-4.0` sub-sources) | `CC-BY-4.0` | `commercial_safe` | Müller-Dott et al. (2023) / Saez-Rodriguez Lab & respective `CC-BY-4.0` primary sources (below) |

### Zero-Taint `CC-BY-4.0` TF Regulon Subset Audit Details
- Reconstructed strictly at the edge-source level from the **`24` audited `CC-BY-4.0`** (`purpose="commercial"`, `sharing="free"`) sub-sources in OmniPath `/resources`:
  `ARACNe-GTEx_DoRothEA`, `CytReg_CollecTRI`, `CytReg_CollecTRI2`, `DoRothEA-reviews_DoRothEA`, `ENCODE-distal`, `ENCODE-proximal`, `ExTRI_CollecTRI`, `FANTOM4_DoRothEA`, `GOA_CollecTRI`, `GOA_CollecTRI2`, `HOCOMOCO_DoRothEA`, `IntAct_CollecTRI`, `IntAct_CollecTRI2`, `IntAct_DoRothEA`, `JASPAR_DoRothEA`, `NTNU.Curated_CollecTRI`, `Pavlidis2021_CollecTRI`, `ReMap_DoRothEA`, `SIGNOR`, `SIGNOR_CollecTRI`, `SIGNOR_CollecTRI2`, `TFactS_CollecTRI`, `TFactS_DoRothEA`, and `TRRD_DoRothEA` (`21` of these `24` sub-sources are non-empty in the compiled `V2-S4` snapshot; `DoRothEA-reviews_DoRothEA`, `TFactS_DoRothEA`, and `TRRD_DoRothEA` contributed `0` edges in the OmniPath `CollecTRI` dump).
- Yields **`24,764` raw zero-taint edges** (**`24,400` unique TF–target edges**) across **`860` TFs** (**`416` active TF regulons** with `>= 5` target genes in `core_compact_v1.json.gz`, vs. `414` in the `V2-Gate-F` Tahoe pilot gene intersection), with **`0` edges** touching `AFL 3.0`, `CC-BY-SA`, `LGPLv3`, `NAR Open Access` share-alike, informal, or unknown licenses.
- Full `CollecTRI` (`64,516` edges) is **EXCLUDED** from `commercial_safe` (see Section 7).

---

## 5. Open-Source Models & Tooling Contracts (`commercial_safe`)

| Component | Role in PhenoCel | Primary URL | Upstream SPDX | `LicenseTier` | Attribution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`google/cellgemma-e4b`** | Layer 3 optional GPU virtual-cell predictor plugin (`[inference-local]` / Modal) | `https://huggingface.co/google/cellgemma-e4b` | `Apache-2.0` | `commercial_safe` | Google DeepMind (2026) |
| **`tahoebio/Rhaister`** | Reserved `v0.3` Layer 2 cross-cell-line slot (subject to `V3-Gate-G`) | `https://huggingface.co/tahoebio/Rhaister` / GitHub `tahoebio` | `Apache-2.0` | `commercial_safe` | Tahoe Bio (2026) |
| **`ArcInstitute/cell-eval2`** | Compatible differential-expression evaluation & table contract | `https://github.com/ArcInstitute/cell-eval` | `MIT` | `commercial_safe` | Arc Institute (2026) |

---

## 6. Evaluation & Benchmark Datasets (`commercial_safe`)

The following `commercial_safe` datasets are used strictly in validation and benchmark scripts (`V2-Gate-F` and CI regression suites) and are not bundled inside core runtime wheels:

| Benchmark Resource | File / Identifier | Primary URL / DOI | Upstream SPDX | `LicenseTier` | Attribution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CREEDS v1.0** | `disease_signatures-v1.0.json` | `https://maayanlab.cloud/CREEDS/` | `CC-BY-4.0` | `commercial_safe` | Wang, Z. et al. (2016), *Nature Communications*, 7, 12846 |
| **DrugReflector Public Transition Signatures (Zenodo Archive ONLY)** | `.h5ad` transition signature archive | `https://zenodo.org/records/16921906` (Concept DOI `10.5281/zenodo.16921905`, Version DOI `10.5281/zenodo.16921906`) | `CC-BY-4.0` | `commercial_safe` | Zenodo public signature deposit (`10.5281/zenodo.16921906`, `CC-BY-4.0`) |

> **Critical Legal Distinction (`DrugReflector` Signatures vs. Software/Weights):** `commercial_safe` eligibility applies **strictly** to the open-access `CC-BY-4.0` Zenodo transition signature `.h5ad` archive (`10.5281/zenodo.16921906`). Cellarity's `DrugReflector` software codebase and trained model weights carry a **Non-Commercial** license and are **strictly excluded** from PhenoCel (see Section 7).

---

## 7. Explicitly Excluded / Restricted Resources (`local_import_only` & `academic_nc`)

None of the resources below are included in PhenoCel's source repository, Python wheel, automatic downloads, or official `commercial_safe` packs:

| Resource | Upstream License / Terms | Assigned `LicenseTier` | Why Excluded from `commercial_safe` & PhenoCel Enforcement |
| :--- | :--- | :--- | :--- |
| **Broad Institute DepMap / PRISM Repurposing Public 24Q2** (`10.6084/m9.figshare.25917643.v1`) | Figshare API `license=None`; DepMap Portal Terms (*Last Revised: April 2nd, 2026*) prohibit Commercial Use & require Continuity of Terms | `local_import_only` / `academic_nc` | **Excluded** from official `commercial_safe` packs. Optional local ingestion (`--include-prism-24q2`) strictly requires `--allow-non-commercial` and automatically downgrades the local pack's `license_tier` to `"academic_nc"`. |
| **LINCS L1000** (`GSE92742` / `GSE70138`) | NCBI GEO public records / Broad CLUE distribution terms | `local_import_only` | Compiled locally on the user's machine via `phenocel pack import lincs` directly from NCBI GEO; PhenoCel **never** hosts or redistributes CLUE bundles. |
| **Broad Drug Repurposing Hub `20200324`** | Broad CLUE Non-Commercial / Research-Use-Only terms | `academic_nc` | Replaced in `v0.2` `commercial_safe` packs by Tahoe + FDA Orange Book + Open Targets. Legacy `v0.1` indices require `--allow-non-commercial`. |
| **Parse 10M PBMC** (`tahoebio/parse-de-rhaister` upstream) | `CC-BY-NC-4.0` (original Parse Biosciences upstream license) | `academic_nc` | Upstream `CC-BY-NC-4.0` overrides the derived Hugging Face card's `cc-by-4.0` tag; strictly excluded from `commercial_safe`. |
| **Full OmniPath `CollecTRI`** (`64,516` edges) | Mixed: `AFL 3.0` (`2,907` academic-only edges), `CC-BY-SA` (`13,801` edges), `LGPLv3` (`8,406` edges), plus unknown/informal sources | `academic_nc` | `V2-Gate-F` proved OmniPath `?license=commercial` fails to filter `CollecTRI`. Only the edge-filtered zero-taint `CC-BY-4.0` subset (`24,764` edges; Section 4) is permitted in `commercial_safe`. |
| **Raw `ChEMBL` Bulk Database Dumps** | `CC-BY-SA-3.0` | `academic_nc` / excluded | Share-Alike (`CC-BY-SA-3.0`) copyleft incompatibility with Apache-2.0 / `commercial_safe` pack distribution; never downloaded or bundled. |
| **`AlphaFold Kinome`** (`alphafold.ebi.ac.uk`) | `CC BY-NC 4.0` (Google DeepMind, Dec 2026) | `academic_nc` | Non-Commercial license (`CC BY-NC 4.0`). Supported strictly as an external opt-in agent chaining recipe via bundled UniProt IDs for Ser/Thr kinases (`0` tyrosine kinases); zero data bundled or redistributed. |
| **`ArcInstitute/STATE`, `PIE`, `Stack`, `X-Atlas`, `DrugReflector` model weights, `AlphaGenome 2`** | Restrictive dual, 90-day trial, or `CC-BY-NC` licenses | `academic_nc` | Non-commercial / trial restrictions incompatible with Apache-2.0 commercial-safe deployment; strictly excluded from `commercial_safe`. |

### Detailed Primary-Source Legal Basis for Key Exclusions

1. **Broad Institute DepMap / PRISM Repurposing Public 24Q2**
   - **URLs & DOI:** `https://figshare.com/articles/dataset/Repurposing_Public_24Q2/25917643` (DOI `10.6084/m9.figshare.25917643.v1`); DepMap Portal Terms of Use: `https://depmap.org/portal/terms` (*Last Revised: April 2nd, 2026*).
   - **Verified Audit Finding:** Figshare API v2 returns `license=None` on record `25917643` and `Repurposing_Public_24Q2_Readme.txt` omits an SPDX license block. Broad Institute's governing DepMap Terms of Use (*Last Revised: April 2nd, 2026*) explicitly state:
     > *"The data made available on this website were generated for research purposes and are not intended for clinical or commercial uses, including direct sale, incorporation into a product, or the use of the data to train, develop, or enhance machine learning or AI models other than for internal research use (each a 'Commercial Use')... Commercial Use of the Data is not permitted under these terms"*
     >
     > *"Continuity of Terms of Use: Any rehosting of the Data on Your website requires that You both adhere to, and require any third party users to adhere to, these terms and conditions."*
   - **PhenoCel Policy:** PhenoCel **NEVER** redistributes DepMap PRISM 24Q2 inside official `commercial_safe` packs (`EmeraldBay` `CC-BY-4.0` provides PhenoCel's default `commercial_safe` 5-day experimental viability layer). Users who locally ingest PRISM 24Q2 via `--include-prism-24q2` must explicitly pass `--allow-non-commercial`, which automatically sets the resulting local pack's `license_tier` to `"academic_nc"`.

2. **OmniPath `CollecTRI` Upstream Sub-Source Audit (`V2-Gate-F`)**
   - Querying `https://omnipathdb.org/interactions?datasets=collectri&license=commercial` returns all `64,516` unfiltered edges, retaining `2,907` `GEREDB` (`AFL 3.0`, `purpose=academic`) edges, `13,801` `TRRUST` / `KEGG-MEDICUS` / `TFe` (`CC-BY-SA`) edges, and `8,406` `HTRIdb` / `ORegAnno` / `PAZAR` / `RegNetwork` / `NFIRegulomeDB` (`LGPLv3`) edges. PhenoCel therefore excludes full `CollecTRI` from `commercial_safe` and ships only the independently reconstructed `24`-source `CC-BY-4.0` subset documented in Section 4.

3. **Derived Hugging Face Card Override (`Parse 10M PBMC`)**
   - Although derived Hugging Face repositories such as `tahoebio/parse-de-rhaister` display `cc-by-4.0` in card metadata, the underlying Parse Biosciences 10M PBMC experimental dataset is governed upstream by **`CC-BY-NC-4.0`**. Under `ADR-004`, upstream terms always govern; Parse 10M PBMC is classified as `academic_nc` and excluded from `commercial_safe` packs.

---

## 8. Automated Compliance & Reproducibility Verification

PhenoCel enforces the disclosures in this document programmatically across build, runtime, and CI pipelines:

- **Default Commercial-Safe Gate (`allow_non_commercial=False`):** `PackRegistry`, `PackStore`, `PackBuilder`, SDK entry points, CLI commands, and MCP tools reject any `academic_nc` pack or external non-commercial ingestion flag unless the caller explicitly sets `allow_non_commercial=True` / `--allow-non-commercial`.
- **Mandatory Manifest & Response Provenance:** Every Pack `v2` `manifest.json` and every user-facing `ProvenanceBlock` validates `license_tier` (`"commercial_safe"` | `"local_import_only"` | `"academic_nc"`), `upstream_license`, `attribution`, and pinned upstream revision/checksums via Pydantic v2 schemas.
- **Cryptographic Integrity (`SHA-256`):** All bundled Parquet tables (e.g., `src/phenocel/ids/data/manifest.json`) and Pack `v2` binary/Parquet artifacts record and verify exact `SHA-256` digests on load, preventing silent dataset substitution or unverified artifact tampering.
- **CI Release Gate (`V2-Gate-H`):** Automated test suites scan packaged wheels, bundled data manifests, and default registry catalogs to guarantee zero `academic_nc` or `CC-BY-SA`/`LGPL` artifacts enter `commercial_safe` distributions.
