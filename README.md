# PhenoCel `v0.2.0`

**Experimental-First, Virtual-Cell-Extended, Zero-GPU Inverse Pharmacotranscriptomics Engine, Python SDK, CLI & Hardened MCP v2 Server**

[![Version: 0.2.0](https://img.shields.io/badge/Version-0.2.0-0a7f5a.svg)](https://github.com/blaasshhh/phenocel/releases/tag/v0.2.0)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2d6a4f.svg)](https://github.com/blaasshhh/phenocel/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://pypi.org/project/phenocel/)
[![Zero-PyTorch Core](https://img.shields.io/badge/Core-Zero--PyTorch%20%7C%20CPU-0a7f5a.svg)](https://github.com/blaasshhh/phenocel#architecture-package-extras--footprint)
[![Air-Gapped Default](https://img.shields.io/badge/Privacy-Air--Gapped%20Default-1f2937.svg)](https://github.com/blaasshhh/phenocel#four-verified-pillars-v02)
[![HF Datasets v0.2](https://img.shields.io/badge/HF%20Datasets-phenocel--indices%20v0.2-1f2937.svg)](https://huggingface.co/datasets/blaasshhh/phenocel-indices)
[![PyPI](https://img.shields.io/badge/PyPI-phenocel-0a7f5a.svg)](https://pypi.org/project/phenocel/)
[![HF Space frozen-v0.1](https://img.shields.io/badge/HF%20Space-Spatial%20Atlas%20(frozen--v0.1)-6b7280.svg)](https://huggingface.co/spaces/blaasshhh/phenocel-spatial-atlas)

> **Research-Use-Only (RUO):** PhenoCel is for preclinical and basic research hypothesis prioritization only. It is **not** intended for clinical diagnosis or patient treatment decisions; all candidates require wet-lab experimental validation.

**PhenoCel `v0.2.0`** answers inverse pharmacotranscriptomics questions locally on CPU in `<1 s` with zero PyTorch, zero vector databases, zero `duckdb`, and zero outbound network calls by default: *"Given a genetic knockdown, a patient disease signature, or a therapeutic target gene, which small molecules phenocopy, reverse, or selectively modulate it—with calibrated confidence, experimental viability, and honest abstention when signal is absent?"*

Unlike `v0.1.0` (which relied solely on precomputed virtual-cell profiles), `v0.2.0` pivots to an **Experimental-First, Virtual-Cell-Extended** architecture: **Layer 1** screens directly over full-genome experimental perturbation atlases (`Tahoe-100M`, `Replogle K562/RPE1`, `EmeraldBay`, local `LINCS L1000` via `pack import lincs`, or private `DESeq2`/`.h5ad`/`cell-eval2` screens via `pack build`), while **Layer 3** isolates `google/cellgemma-e4b` (`Apache-2.0`) as an optional on-demand GPU plugin for novel SMILES, custom doses, and unseen combinations.

---

## Four Verified Pillars (`v0.2`)

1. **Experimental-First 3-Tier Evidence (`EvidenceTier`)**
   - **`experimental_direct` (Layer 1 — Default):** Full-genome Pack `v2` atlases (`numpy.memmap` + Parquet, `371.473 MiB` total across 4 official `commercial_safe` packs on Hugging Face Datasets `blaasshhh/phenocel-indices` tag `v0.2`, SHA-256 pinned): `tahoe_100m_full` (`1,137` profiles = `379` drugs × `3` doses × `50` cell lines × `25,321` genes, `CC0-1.0`), `replogle_k562` (`2,057 × 8,481`, `CC-BY-4.0`), `replogle_rpe1` (`2,393 × 8,712`, `CC-BY-4.0`), and `emeraldbay` (`91 × 25,321 × 52` lines + 5-day experimental viability, `CC-BY-4.0`). Extend locally with `phenocel pack import lincs` (33K+ compounds from NCBI GEO, `local_import_only`) or `phenocel pack build` (compatible with `DESeq2`/`edgeR`/`limma`/`.h5ad`/`ArcInstitute/cell-eval2`).
   - **`statistical_transfer_cpu` (Layer 2 — Reserved `v0.3` slot):** Reserved model-agnostic slot for `tahoebio/Rhaister` (`Apache-2.0`, gated by `V3-Gate-G`).
   - **`virtual_cell_gpu` (Layer 3 — Optional on-demand plugin):** Isolated `google/cellgemma-e4b` (`Apache-2.0`) via Modal serverless GPU or local `[inference-local]`, always tagged `EvidenceTier="virtual_cell_gpu"`, `domain_status="zero_shot_OOD"`, `wet_lab_equivalent=False`.
2. **Strict 3-Tier Commercial-Safe Licensing (`LicenseTier`, [`THIRD_PARTY_LICENSES.md`](https://github.com/blaasshhh/phenocel/blob/main/THIRD_PARTY_LICENSES.md))**
   - Default wheels and official downloads are **`100% commercial_safe`** (`CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`, U.S. Public Domain), audited against **original upstream licenses** (never derived HF cards).
   - `LINCS L1000` is strictly `local_import_only` (compiled locally from NCBI GEO; never mirrored or redistributed).
   - Non-commercial or copyleft datasets (`Parse 10M PBMC`, `Broad Hub 20200324`, `DepMap PRISM 24Q2` [Broad DepMap Portal Terms April 2, 2026], full OmniPath `CollecTRI`, raw `ChEMBL` dumps, `AlphaFold Kinome` [`CC BY-NC 4.0`]) are **strictly excluded** from `commercial_safe` packs (`academic_nc` requires explicit `--allow-non-commercial`).
3. **The Tara Rule (`not_measured != 0.0`), Calibrated Abstention & Air-Gapped Functional Space**
   - Missing measurements are stored as IEEE-754 `NaN` and serialized as `null` (`measurement_status="not_measured"`), never silently imputed to `0.0`; zero silent substitution of packs, organs, doses, or evidence tiers.
   - Pure-NumPy air-gapped `ULM`/`WMean` functional engine (`phenocel.functional`) ships `commercial_safe` MSigDB Hallmark (`50`), PROGENy (`14`), zero-taint `CC-BY-4.0` TF regulons (`860` TFs / `416` active `>= 5` genes, `0` SA/NC/GPL edges), Reactome (`1,839`), and WikiPathways (`925`) with **`0` outbound sockets** by default.
   - Every query emits calibrated `ConfidenceStatus` (`high` | `moderate` | `low` | `abstain`), empirical catalog `tau` + BH-FDR, indication-aware viability (`oncology` vs `non_oncology`), decoupled Szalai stress axes, and Mode C `mRNA knockdown != TKI enzymatic inhibition` disclosure.
4. **Hardened MCP v2 & `Agent Plugins 1.0`**
   - Ships [`plugin.json`](https://github.com/blaasshhh/phenocel/blob/main/plugin.json), [`.mcp.json`](https://github.com/blaasshhh/phenocel/blob/main/.mcp.json), and [`skills/phenocel/`](https://github.com/blaasshhh/phenocel/tree/main/skills/phenocel) with `7` hardened MCP tools (`list_packs`, `search_phenocopies`, `reverse_disease_signature`, `find_target_modulators`, `explain_match` [$O(1)$ offline], `simulate_perturbation` [compact `2,711 B <= 4 KB` handle], `export_report` [sandboxed `PHENOCEL_REPORT_DIR`]), `1` root `ProvenanceBlockV2`, and `asyncio.to_thread` non-blocking I/O.

---

## 60-Second Quickstart

### 1. CLI (`phenocel` v2 — Zero-GPU CPU)

```bash
pip install phenocel

# Inspect and pull official commercial_safe Pack v2 atlases (SHA-256 verified)
phenocel pack list
phenocel pack pull tahoe_100m_full
phenocel pack pull replogle_k562

# Mode A: CRISPRi -> Drug phenocopy with 50-line consensus & scaffold collapse
phenocel search --pack tahoe_100m_full --query-pack replogle_k562 --gene MTOR --json

# Mode B: Disease signature reversal (DESeq2 CSV/TSV or .h5ad) with explicit indication policy
phenocel reverse --pack tahoe_100m_full --signature-file deseq2.csv --indication oncology --json

# Mode C: Moderated single-target modulation (with Tara basal check & mRNA != TKI disclosure)
phenocel target --pack tahoe_100m_full --gene GPNMB --direction up --json

# O(1) air-gapped biological explanation & self-contained offline HTML report
phenocel explain --pack tahoe_100m_full --candidate-id tahoe_rapamycin_5uM --signature-file deseq2.csv --json
phenocel export-report --input reverse_out.json --output report.html

# Extend locally: compile your own DESeq2/.h5ad/cell-eval2 screen OR import LINCS L1000 from NCBI GEO
phenocel pack build my_deseq2.csv --pack-id internal_screen
phenocel pack import lincs --accession GSE92742
```

### 2. Python SDK (`import phenocel as pc`)

```python
import phenocel as pc

# 1. Always inspect available packs, evidence tiers, and licensing first
packs = pc.list_packs()
print([(p.pack_id, p.evidence_tier, p.license_tier, p.installed_locally) for p in packs.packs])

# 2. Mode B disease reversal (air-gapped CPU, indication-aware viability, calibrated confidence)
res = pc.reverse(
    "deseq2_tumor_vs_normal.csv",  # DESeq2/edgeR/limma CSV, .h5ad ([io]), or dict[str, float] LFC map
    pack="tahoe_100m_full",
    indication="oncology",
    collapse_by="scaffold",
    top_k=10,
)
print(res.confidence.status, res.confidence.reasons)
arrow_tbl = res.to_arrow()  # zero-pandas pyarrow.Table (or res.to_dataframe() if pandas is installed)

# 3. O(1) offline explanation (pathways via pure-NumPy ULM, viability, decoupled Szalai, UniProt IDs)
if res.results:
    exp = pc.explain(res, candidate_id=res.results[0].perturbation_id)
```

### 3. `Agent Plugins 1.0` & Hardened MCP v2 (`phenocel-mcp` + `BioMCP` + Opt-In `AlphaFold Kinome`)

Install the lightweight MCP extra (`pip install "phenocel[mcp]"`) and pair `phenocel-mcp` with [`biomcp-python==0.7.3`](https://pypi.org/project/biomcp-python/) (isolated via `uvx`):

```json
{
  "mcpServers": {
    "phenocel": {
      "command": "phenocel-mcp",
      "args": ["--transport", "stdio"]
    },
    "biomcp": {
      "command": "uvx",
      "args": ["--from", "biomcp-python==0.7.3", "biomcp", "run"]
    }
  }
}
```

For academic/non-commercial kinase workflows, PhenoCel bundles offline `commercial_safe` `UniProt` IDs and `kinase_family` classifications (`390` Ser/Thr pre-filter in `IdBridge`) that chain opt-in to external **`AlphaFold Kinome`** (`372` Ser/Thr kinases, **`0` tyrosine kinases**, **`CC BY-NC 4.0`** without redistribution). Full setup and recipes are in [`docs/MCP_AND_AGENTS.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/MCP_AND_AGENTS.md) and [`skills/phenocel/SKILL.md`](https://github.com/blaasshhh/phenocel/blob/main/skills/phenocel/SKILL.md).

---

## Empirical Validation Summary (`v0.2.0`)

Every metric below is transcribed **1:1 verbatim** from [`benchmarks/results_v0.2.json`](https://github.com/blaasshhh/phenocel/blob/main/benchmarks/results_v0.2.json) (`phenocel==0.2.0`, `offline_mode=True`). Global absolute-expression Pearson correlation is strictly prohibited and never reported. Full 5-benchmark tables and SHA-256 anchors are in [`docs/BENCHMARKS.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/BENCHMARKS.md).

### Benchmarks 1–3 — Experimental-First Retrieval & Symmetric External Disclosure

| Benchmark & Cohort (`benchmarks/results_v0.2.json`) | PhenoCel `v0.2` (`tahoe_100m_full`, `379` drugs) | Baseline / External Rival (Symmetric Disclosure) | Practical Note & Mitigation |
| :--- | :--- | :--- | :--- |
| **B1 — MoA Self-Retrieval (`5.0 uM`, `exact_moa_ge2`, `323` queries)** | `wxsum_multiline_consensus`: **`0.5877`** (`SH: 0.5941`, `Hit@10: 0.4078`); `intracellular_oncology`: **`0.6510`** (`SH: 0.6500`, `wxsum_pan SH: 0.6648`). `collapse_by="scaffold"` cuts Top-10 duplicate scaffolds **`7.77% -> 0.00%`**. | `naive_full_cosine_uncalibrated`: `0.5510` (`SH: 0.5647`). **`ECFP4 Tanimoto`** leads 2D MoA retrieval (**`0.7809`** / **`0.7706`** SH); global chemical-transcriptomic Spearman is near zero (**`0.0210`**). | Use `ECFP4` for 2D analog lookup; use PhenoCel for scaffold-hopping, genetic phenocopies, and disease reversal. *(Brief `v0.1.0` note: `0.5853` on virtual-cell `tahoe_solid`.)* |
| **B2 — Mode A (`Replogle K562 -> tahoe_100m_full`)** | `0.5 uM` `wxsum_multiline_consensus`: **`0.7109`** (`Top-5% 60%`, `medRk 17.0`). Live controls: `MTOR` → **`#1 AZD-8055`** (`0.5 uM`) & **`#1 Rapamycin`** (`5 uM`), `XPO1` → **`#1 Selinexor`**, `PSMB5` → **`#1 Bortezomib`** / **`#1 Ixazomib citrate`**, `BCR` → **`#2 Ponatinib`**. | On shared `K=225` (`InChIKey-27`), **`SigCom LINCS`** leads (**`0.8344`**, `MRR 0.6774`) vs Tahoe (`0.6321`, `MRR 0.3227`, `medRk 7.0`). `HDAC1`/`HSP90AA1` absent from `K562_essential`. | Run `phenocel pack import lincs` (`local_import_only`) to compile 33K+ local L1000 compounds alongside Tahoe-100M. |
| **B3 — Mode B Primary (`DrugReflector` Zenodo-4 scRNA-seq, `CC-BY-4.0`)** | **`wxcos_multiline_consensus`: `0.5835`** (`Hit@50 1.00`, `bestRk 18.50`); **`tf_regulons_ccby4_ulm`: `0.5576`** (`Hit@25 0.75`, `Hit@50 1.00`, `bestRk 14.75`); `pathway_ulm_offline`: `0.5347`. | `naive_full_cosine_uncalibrated`: `0.5144` (`bestRk 29.00`). | Modern scRNA-seq tumor-to-normal transitions (`69.7%–70.5%` gene coverage on `tahoe_100m_full`). |
| **B3 — Mode B Legacy (`CREEDS-7` microarray, `solid-5 K=225`)** | Full-genome coverage **`93.55%`** vs `21.85%` (`2k HVG`). `pathway_ulm_offline`: **`0.4913`**; `tf_regulons_ccby4_ulm`: `0.4770` (`Hit@25 0.80`); `xsum_binary_multiline`: `0.4410`. | **`SigCom LINCS`** leads legacy microarray `CREEDS solid-5` (**`0.6446`**, `bestRk 37.8`, `Hit@25 0.60`). | Mitigated via `phenocel pack import lincs`. *(Brief `v0.1.0` migration note: `0.5053` shared / `0.5080` native on `solid-5`—why we pivoted to Experimental-First.)* |

### Benchmarks 4–5 — Viability (2 Strictly Separated Columns), Tara Rule, Abstention, MCP v2 & Layer 3

| Verification Axis (`benchmarks/results_v0.2.json`) | Exact Measured Result |
| :--- | :--- |
| **Viability — Column A (`commercial_safe` default)** | **`EmeraldBay` 5d (`CC-BY-4.0`)** (`91/91` measured in `emeraldbay`; `33/1,137` [`11/379` drugs] + `1,104` `not_measured` in `tahoe_100m_full`) + decoupled Szalai (`r = -0.2633` at `5 uM`): `oncology` recall drop = **`0.0`**, `non_oncology` pan-cytotoxic leaks = **`0`**. |
| **Viability — Column B (`academic_nc` opt-in, NEVER blended)** | `--include-prism-24q2 --allow-non-commercial` (Broad DepMap Portal Terms April 2, 2026): `PRISM 24Q2 + EmeraldBay` (`270/379`) separates pan-cytotoxics vs selective TKIs at **`ROC-AUC = 1.0000`** (vs Szalai `0.5762`/`0.2619`), cutting `non_oncology` Top-20 contamination **`12.86% -> 0.00%`**. |
| **Null Abstention & Mode C (`mRNA != TKI`)** | 100 Gaussian null queries: **`100%`** (`wxsum_pan`), **`98%`** (`wxsum_multiline`), **`95%`** (`pathway_ulm`) abstention with **`0`** false `|tau|=100`. Mode C abstains cleanly on unmeasured `EGFR`/`GPNMB` in `replogle_k562` and always emits `mRNA != TKI` disclosure (Gate D1 `EGFR AUROC = 0.5183`). |
| **Tara Rule Quantitative Proof (`25` Tahoe queries)** | `0` silent zero-imputations across `3,070,693` `NaN` entries in all 4 packs; controlled zero-imputation perturbs Top-20 on **`12/25`** queries (min Jaccard **`0.6667`** `wxsum` / **`0.8182`** `wxcos`, max raw delta `0.1334`). |
| **CPU Latency, Air-Gapped Privacy & Hardened MCP v2** | Live CPU latencies: `29.3–70.7 ms` (pan/Mode C/explain), `209.1–211.6 ms` (50-line consensus, `<1 s`); **`0`** outbound socket attempts; `simulate_perturbation` payload **`2,711 B <= 4,096 B`**; **`1`** root `ProvenanceBlockV2` (vs `26` in `v0.1`); **`18/18` (`100%`)** sandbox traversal rejections (`0` escapes). |
| **Layer 3 `google/cellgemma-e4b` (`V2-Gate-B3`)** | `COMPOUND_001` anonymization ablation (`300` tasks, `$0.4502`): **`PASS_STRUCTURAL_GENUINE`** (`99.60%` PDS, `99.27%` DES, `97.25%` $\Delta$-Spearman, `98.98%` `Top-50 RBO_0.9`); tagged `virtual_cell_gpu`, `zero_shot_OOD`, `wet_lab_equivalent=False`. |

---

## Architecture, Package Extras & Footprint

```text
   ┌────────────────────────────────────────────────────────────────────┐
   │  Official Pack v2 Catalog (blaasshhh/phenocel-indices, tag v0.2)   │
   │  tahoe_100m_full | replogle_k562 | replogle_rpe1 | emeraldbay      │
   │  371.473 MiB total · SHA-256 pinned · 100% commercial_safe         │
   │  + Local BYO: `pack build` (DESeq2/.h5ad/cell-eval2) | `pack import lincs` │
   └──────────────────────────────────┬─────────────────────────────────┘
                                      │ numpy.memmap + pyarrow Parquet (Tara NaN != 0.0)
┌─────────────────────────────────────▼─────────────────────────────────────────┐
│                    PhenoCel v0.2 Core (Zero-PyTorch, Zero-DuckDB, Air-Gapped) │
│  schemas -> ids (HGNC/UniProt/512 Kinases) -> packs & io -> functional (ULM)  │
│          -> scoring (Masked WXSum/Consensus/BH-FDR/Viability/Abstention)      │
│          -> reports (~598 LOC pure-stdlib offline HTML)                       │
└───────────────┬──────────────────────┬───────────────────────┬────────────────┘
                │                      │                       │
     ┌──────────▼──────────┐ ┌─────────▼──────────┐ ┌──────────▼──────────┐
     │ Python SDK & CLI v2 │ │ Hardened MCP v2    │ │ Optional Layer 3    │
     │ import phenocel as pc │ │ phenocel-mcp (7) │ │ PerturbationPredictor│
     │ phenocel pack/search│ │ Agent Plugins 1.0  │ │ google/cellgemma-e4b│
     │ reverse/target/...  │ │ + BioMCP / AFK*    │ │ (Modal or local GPU)│
     └─────────────────────┘ └────────────────────┘ └─────────────────────┘
```

### Package Extras

| Install Command | Purpose | Heavy ML Deps |
| :--- | :--- | :---: |
| `pip install phenocel` | Zero-GPU CPU core (`numpy`, `scipy`, `pyarrow`, `pydantic`, `safetensors`, `httpx`, `huggingface-hub`, `typer`), SDK, CLI v2, Pack v2, offline `ULM`/`WMean`, HTML reports | None |
| `pip install "phenocel[io]"` | Optional `.h5ad` reader (`h5py`, lazy-loaded) | None |
| `pip install "phenocel[mcp]"` | Hardened `phenocel-mcp` FastMCP v2 server (`stdio` and `streamable-http`) | None |
| `pip install "phenocel[inference-local]"` | Optional Layer 3 local GPU `CellGemma` (`torch`, `transformers`, `accelerate`, `bitsandbytes`) | GPU / PyTorch |
| `pip install "phenocel[batch]"` | Modal GPU batch/ablation scripts & RDKit ETL (`modal`, `rdkit`, `pandas`, `datasets`) | Batch tooling |
| `pip install "phenocel[dev]"` | Test, lint, and type-check suite (`pytest`, `ruff`, `mypy`, `respx`) | None |

> **Companion Visual Prototype (`PhenoCel Spatial Atlas`, `frozen-v0.1`):** The interactive 3D web application (`app/`) for the `v0.1` CellGemma prototype has been extracted out of this repository into a standalone companion project (`phenocel-spatial-atlas`, Hugging Face Space [`blaasshhh/phenocel-spatial-atlas`](https://huggingface.co/spaces/blaasshhh/phenocel-spatial-atlas) pinned on `phenocel==0.1.0`). All `v0.2.0` features live here in the Python SDK, CLI v2, hardened MCP v2 server, `Agent Plugins 1.0`, and compact offline HTML reports.

---

## Explicit Limitations & Research-Use-Only

- **Research-Use-Only:** All outputs are *in silico* computational hypotheses for preclinical research and require wet-lab validation; never use for clinical diagnosis or treatment decisions.
- **Tahoe-100M Chemical Breadth (`379` drugs):** While `tahoe_100m_full` provides deep 50-cell-line × 3-dose full-genome coverage, its chemical breadth is smaller than L1000 (`33K+` compounds). Run `phenocel pack import lincs` locally for broad screening or `phenocel pack build` for proprietary screens.
- **Mode C (`mRNA knockdown != TKI enzymatic inhibition`):** Single-gene transcriptional modulation does not capture direct enzymatic kinase inhibition (Gate D1 `EGFR AUROC = 0.5183`); prefer Mode A or Mode B for enzymatic inhibitors.
- **Domain & Monoculture Scope:** Signal is strongest in intracellular oncology/proliferative/epigenetic pathways (`0.6510`) and weaker in extracellular GPCR/neuro-cardiovascular classes (`0.5402`); monoculture cell lines do not model tissue microenvironment, immune infiltration, or PK/ADMET.
- **Optional Layer 3 Virtual-Cell Ceiling:** `google/cellgemma-e4b` is isolated as an optional `virtual_cell_gpu` predictor (`wet_lab_equivalent=False`, confidence capped at `"moderate"`, dual-CRISPRi `linear_composition_only`).

---

## Documentation Map

- [**Empirical Benchmarks Monograph (`docs/BENCHMARKS.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/BENCHMARKS.md) — Complete 1:1 `v0.2.0` validation monograph (Benchmarks 1–5, SHA-256 trust anchors, 2-column viability, Tara proof).
- [**MCP v2 Server & Agent Plugins 1.0 Guide (`docs/MCP_AND_AGENTS.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/MCP_AND_AGENTS.md) — `7` tools, `4` resources, security/token budgets, client configs, `BioMCP` & opt-in `AlphaFold Kinome` recipes, Layer 3 GPU setup.
- [**Third-Party Licenses & Audit (`THIRD_PARTY_LICENSES.md`)**](https://github.com/blaasshhh/phenocel/blob/main/THIRD_PARTY_LICENSES.md) — Primary-source 3-tier licensing audit for all datasets, IDs, functional collections, and exclusions.
- [**Agent Skill Entrypoint (`skills/phenocel/SKILL.md`)**](https://github.com/blaasshhh/phenocel/blob/main/skills/phenocel/SKILL.md) — `Agent Plugins 1.0` skill rules, thresholds, backtests, and `sample/ground-truth.yaml`.
- [**Changelog (`CHANGELOG.md`)**](https://github.com/blaasshhh/phenocel/blob/main/CHANGELOG.md) — Release history for `v0.2.0` and `v0.1.0`.
- **Internal Architecture & Methodology Docs (Spanish):** [`docs/DESIGN_DECISIONS_v0.2.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/DESIGN_DECISIONS_v0.2.md), [`docs/FUNCTIONAL_SPEC.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/FUNCTIONAL_SPEC.md), [`docs/ARCHITECTURE.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/ARCHITECTURE.md), [`docs/SCIENTIFIC_METHODOLOGY.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/SCIENTIFIC_METHODOLOGY.md), [`docs/DEVELOPMENT_PLAN.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/DEVELOPMENT_PLAN.md), [`docs/SESSION_LOG.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/SESSION_LOG.md).

---

## Attribution & Citation

PhenoCel core software is licensed under [**Apache-2.0**](https://github.com/blaasshhh/phenocel/blob/main/LICENSE). Complete upstream attributions and license audits (`Tahoe-100M` `CC0-1.0`, `Replogle 2022` `CC-BY-4.0`, `EmeraldBay` `CC-BY-4.0`, `HGNC` `CC0-1.0`, `UniProt` `CC-BY-4.0`, `FDA Orange Book` Public Domain, `Open Targets 26.09` `CC0-1.0`, `MSigDB Hallmark` `CC-BY-4.0`, `PROGENy` `Apache-2.0`, `Reactome` & `WikiPathways` `CC0-1.0`, zero-taint `CC-BY-4.0` TF regulons, `google/cellgemma-e4b` `Apache-2.0`, `CREEDS` `CC-BY-4.0`, `DrugReflector` Zenodo signatures `CC-BY-4.0`) are maintained in [`THIRD_PARTY_LICENSES.md`](https://github.com/blaasshhh/phenocel/blob/main/THIRD_PARTY_LICENSES.md).

Machine-readable citation metadata is provided in [`CITATION.cff`](https://github.com/blaasshhh/phenocel/blob/main/CITATION.cff):

```bibtex
@software{phenocel_2026,
  title   = {PhenoCel: Experimental-First, Virtual-Cell-Extended, Zero-GPU Inverse Pharmacotranscriptomics Engine, Python SDK, CLI, and Hardened MCP Server},
  author  = {Alejandro (blaasshhh)},
  year    = {2026},
  version = {0.2.0},
  license = {Apache-2.0},
  url     = {https://github.com/blaasshhh/phenocel}
}
```
