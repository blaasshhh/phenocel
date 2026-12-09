# PhenoCel

**Zero-GPU Inverse Pharmacotranscriptomics Engine & MCP Server on `google/cellgemma-e4b`**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2d6a4f.svg)](https://github.com/blaasshhh/phenocel/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://pypi.org/project/phenocel/)
[![Zero-PyTorch Core](https://img.shields.io/badge/Core-Zero--PyTorch%20%7C%20CPU-0a7f5a.svg)](https://github.com/blaasshhh/phenocel#compact-architecture-package-extras--measured-footprint)
[![HF Space](https://img.shields.io/badge/HF%20Space-PhenoCel%20Spatial%20Atlas-0f0f10.svg)](https://huggingface.co/spaces/blaasshhh/phenocel-spatial-atlas)
[![HF Datasets](https://img.shields.io/badge/HF%20Datasets-phenocel--indices%20v0.1-1f2937.svg)](https://huggingface.co/datasets/blaasshhh/phenocel-indices)
[![PyPI](https://img.shields.io/badge/PyPI-phenocel-0a7f5a.svg)](https://pypi.org/project/phenocel/)

**[Launch PhenoCel Spatial Atlas — Live Zero-GPU Interactive Demo on Hugging Face Spaces](https://huggingface.co/spaces/blaasshhh/phenocel-spatial-atlas)**

![PhenoCel Spatial Atlas — Mode A MTOR CRISPRi phenocopy screen in Gallery Stone showing Sirolimus #1 (tau +93.1), 3D dual-space atlas, and Monograph Dossier with 2D SmilesDrawer structure](https://raw.githubusercontent.com/blaasshhh/phenocel/main/docs/assets/hero-spatial-atlas-mtor.png)

Forward virtual-cell foundation models such as `google/cellgemma-e4b` answer the forward question: *"Given perturbation X, what transcriptional changes occur in cell state Y?"* **PhenoCel** inverts this workflow into **sub-15 ms Zero-GPU inverse pharmacotranscriptomics**: *"Given a genetic knockdown, a patient disease signature, or a therapeutic target gene, which small molecules phenocopy, reverse, or selectively modulate it?"*

PhenoCel precomputes lineage-aligned, `bfloat16` reference indices over 2,763 curated clinical small molecules (`0.5 uM`, Broad Drug Repurposing Hub `Launched` + `Phase 3`) and 428 K562 CRISPRi knockdowns, calibrates connectivity empirically against the real biological catalog null, enforces mandatory cytotoxicity and promiscuity guardrails, and runs entirely on CPU (`<150 MiB` RAM per context, zero PyTorch in the core package, zero external vector databases).

---

## Three Verified Pillars

1. **Zero-GPU & Zero Vector-DB Core**
   - The core `phenocel` package installs in seconds with 8 pure-CPU dependencies (`numpy`, `scipy`, `pyarrow`, `pydantic`, `safetensors`, `httpx`, `huggingface-hub`, `typer`) — no PyTorch, no `transformers`, no Docker, and no Qdrant/Milvus/Pinecone.
   - CellGemma's Stage 2 `ExpressionDecoder` (`12.1 KB` `.safetensors` MLP) executes in pure NumPy with `<1e-5` numerical parity against the official PyTorch implementation.
   - Precomputed indices store Parquet metadata, CSC sparse Stage 1 ranks, and memory-mapped `float16` Stage 2 log-fold changes, keeping stable private RAM delta at **`59.03 MiB`** (`tahoe_solid`) and **`125.89 MiB`** (`k562_aligned`) with **`2.39–12.04 ms`** P50 CPU search latency across Modes A/B/C.
2. **Lineage-Aligned Dual Space (`tahoe_solid` & `k562_aligned`)**
   - **`tahoe_solid`** (`2,763` drugs × `19,720` HGNC genes): native solid-tumor epithelial control cells (`1,543.0` UMI sum) decoded with the `tahoe` Stage 2 decoder.
   - **`k562_aligned`** (`3,191` perturbations = `2,763` drugs + `428` CRISPRi knockdowns × `18,127` shared HGNC genes, `99.4%` of K562): dual-branch alignment pairing native K562 CRISPRi (`12,142.0` UMI) with small-molecule profiles simulated on the **same K562 control cells** renormalized `12,142 -> 1,543` UMIs (retaining **`99.87%`** UMI mass and **`100/100`** top-1,000 `Source:` ordinal invariance).
   - Violating lineage alignment (querying raw K562 CRISPRi against `tahoe_solid`) causes a **`17.2x` MRR collapse** (`0.1255 -> 0.0073`, Wilcoxon `p = 0.0415`).
3. **Empirical `tau` Calibration & Mandatory Guardrails**
   - Default primary connectivity uses Stage 1 `XSum` (`top_n = 150`) calibrated to **`tau` in `[-100, +100]`** against the real all-vs-all biological catalog matrix (`Q = 301` tail-refined quantiles) — never synthetic Gaussian/random noise.
   - Every response (Python, CLI, MCP, standalone HTML report, and Spatial Atlas web app) carries a frozen **`ProvenanceBlock`**, **Szalai viability-stress `ToxicityAlert`** (`Z > 2.0` moderate, `Z > 3.0` high), **`promiscuity_score`** (`>= 0.15` hub alert), **Mode C basal-zero non-negative soft-clamp checks**, and a **Research-Use-Only** notice.

---

## Core Screening Modes & Zero-Shot Forward Simulation

| Mode / Capability | MCP Tool / CLI Command | Scientific Question | Primary Scoring & Guardrails | Supported Contexts |
| :--- | :--- | :--- | :--- | :--- |
| **Mode A — Phenocopy / Antagonist** | `search_phenocopies` / `phenocel search` | Which clinical drugs mimic (`tau > 0`) or oppose (`tau < 0`) a CRISPRi knockdown or reference drug? | Dual-space Stage 1 `XSum` (`top_n=150`) + empirical `tau` + Stage 2 Spearman verification + Szalai `Z` / promiscuity filters. | `k562_aligned` (CRISPRi + drugs), `tahoe_solid` (drugs) |
| **Mode B — Disease Reversal** | `reverse_disease_signature` / `phenocel reverse` | Which compounds reverse (`tau < 0`) an external up/down gene list or continuous `lfc_map` disease signature? | Calibrated `tau` reversal, vocabulary coverage & short-signature warning, rescued vs. aggravated leading-edge genes, optional cross-lineage check. | `tahoe_solid` (solid tumors), `k562_aligned` (myeloid) |
| **Mode C — Target Modulation** | `find_target_modulators` / `phenocel target` | Which compounds selectively up- or down-regulate 1–20 target genes while minimizing transcriptome-wide off-target perturbation? | Stage 2 `target_specificity_score` (`target_lfc / off_target_l2`), mono-decoder background purity, and basal-zero soft-clamp check (`n_negative_lfc_rows == 0`). | `tahoe_solid`, `k562_aligned` |
| **Zero-Shot Forward Simulation** *(Optional GPU / Modal)* | `simulate_perturbation` / `phenocel simulate` | What transcriptional profile does a novel SMILES, custom concentration, or unseen combination induce? | Live `google/cellgemma-e4b` Stage 1 (`RemoteHTTPBackend` on Modal or local `LocalTransformersBackend`) + CPU NumPy Stage 2, SQLite cache, tagged `domain_status="zero_shot_OOD"`. | `tahoe_solid`, `k562_aligned` |

---

## 60-Second Quickstart

### 1. CLI (Zero-GPU CPU)

```bash
pip install phenocel
phenocel index pull
phenocel search --gene MTOR --context k562_aligned --top-k 5
```

Additional CLI screening and reporting examples:

```bash
# Mode B: reverse a disease signature JSON/TSV excluding pan-toxic confounders (Szalai Z > 3.0)
phenocel reverse --signature-file disease_signature.json --context tahoe_solid --exclude-high-toxicity --top-k 10

# Mode C: selective upregulation of an ADC/CAR-T surface target with basal-zero diagnostics
phenocel target --gene GPNMB --direction up --context tahoe_solid --top-k 5

# Export a self-contained offline HTML monograph report from any JSON screening output
phenocel search --gene MTOR --context k562_aligned --top-k 15 --format json > mtor.json
phenocel export-report --input mtor.json --output mtor_report.html --title "MTOR Phenocopy Screen"
```

### 2. Python SDK

```python
from phenocel.mcp.service import PhenoCelService

with PhenoCelService() as svc:
    res = svc.search_phenocopies(
        gene_symbol="MTOR",
        context_id="k562_aligned",
        exclude_high_toxicity=True,
        top_k=5,
    )
    for hit in res.results:
        print(f"{hit.name:<18} tau={hit.tau_score:+6.2f}  stressZ={hit.viability_stress_score:+.2f}")
    svc.export_report(res, "mtor_report.html", title="MTOR Phenocopy Screen")
```

### 3. Composable Agent Stack (`phenocel-mcp` + `BioMCP 0.7.3`)

Install the lightweight MCP extra (`pip install "phenocel[mcp]"`) and pair `phenocel-mcp` with [`biomcp-python==0.7.3`](https://pypi.org/project/biomcp-python/) in `claude_desktop_config.json`, `.cursor/mcp.json`, or T3 Code. PhenoCel owns inverse pharmacotranscriptomics and virtual-cell simulation; BioMCP owns `ClinicalTrials.gov`, `OpenFDA`, `ClinVar`/`OncoKB`, and deep `PubMed` retrieval.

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

See the full multi-MCP tool inventory and verified end-to-end recipes in [`docs/MCP_AND_AGENTS.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/MCP_AND_AGENTS.md).

---

## Visual Showcase

| Mode A (`Gallery Stone`) — Cross-Modality Atlas & Dossier | Mode B (`Obsidian`) — AML Reversal & Szalai Guardrail |
| :---: | :---: |
| ![Mode A Gallery Stone MTOR Sirolimus](https://raw.githubusercontent.com/blaasshhh/phenocel/main/docs/assets/hero-spatial-atlas-mtor.png)<br>*`MTOR` CRISPRi phenocopy screen in `k562_aligned`: `sirolimus` ranks `#1` (`tau +93.1`, `Stage 2 rho 0.47`, `Z = -0.68`) with client-side 2D `SmilesDrawer` structure and 3D dual-space connectivity arcs.* | ![Mode B Obsidian AML GSE9476](https://raw.githubusercontent.com/blaasshhh/phenocel/main/docs/assets/mode-b-obsidian-aml.png)<br>*Human `AML GSE9476` signature reversal in `Obsidian` theme with 3D Disease Pole projection, antiparallel reversal arcs, and `Safe only Z<=3` toxicity filter active.* |
| **Mode C (`Gallery Stone`) — 3D Decision Cube & Soft-Clamp Wall** | **Standalone Offline HTML Report (`Optical-Plate Monograph`)** |
| ![Mode C 3D Decision Cube GPNMB Soft-Clamp](https://raw.githubusercontent.com/blaasshhh/phenocel/main/docs/assets/mode-c-decision-cube-gpnmb.png)<br>*`GPNMB` downregulation in `tahoe_solid`: GPU morph into the 3D Decision Cube (`LFC x Specificity x Szalai Z`) exposing the red `LFC = 0.0 (Soft-Clamp Wall)` where all `2,763` rows have non-negative LFC.* | ![Standalone Self-Contained HTML Report](https://raw.githubusercontent.com/blaasshhh/phenocel/main/docs/assets/standalone-html-report.png)<br>*Zero-CDN, pure-stdlib single-file HTML monograph with mandatory Research-Use-Only banner, `ProvenanceBlock`, dual-space diagnostics, inline SVG plots, and 1-click STRING-db links.* |

---

## Empirical Validation

All metrics below are transcribed **1:1 verbatim** from [`benchmarks/results_v0.1.json`](https://github.com/blaasshhh/phenocel/blob/main/benchmarks/results_v0.1.json) (`google/cellgemma-e4b`, revision `6212145e01`, `bf16`, `0.5 uM`, `n_repeats = 5`). Global absolute-expression Pearson correlation is never used as a primary metric. Full per-cohort tables and statistical tests are documented in [`docs/BENCHMARKS.md`](https://github.com/blaasshhh/phenocel/blob/main/docs/BENCHMARKS.md).

### Benchmark 1 — MoA Self-Retrieval & Biological Stratification (`tahoe_solid`, `core_clinical`, `non_toxic_z_le_2`)

Evaluated over `n_pool = 2,096` non-toxic clinical compounds (`1,561` queries across `252` exact MoA classes with `>= 2` members):

| Metric / Biological Stratum (`exact_moa_ge2`, full-cohort pool) | `mAUC` | `mR@10` | `mMRR` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`stage1_xsum_n150_tau` (PhenoCel default)** | **0.5826** | **0.0714** | **0.1144** | Empirical catalog `tau` (`Q = 301`) |
| `stage1_xsum_n150_raw` (uncalibrated) | 0.5801 | 0.0582 | 0.0979 | `+22.7%` relative `mR@10` gain from `tau` |
| `stage2_xsum_n150_tau` vs `stage2_xsum_n150_raw` | 0.5766 / 0.5595 | 0.0664 / 0.0266 | 0.1047 / 0.0454 | Empirical `tau` rescues Stage 2 `mR@10` **`2.50x`** (`2.81x` in `all`: `0.0254 -> 0.0713`) |
| `naive_full_cosine_raw_lfc` (baseline) | 0.5673 | 0.0626 | 0.1072 | Uncalibrated full-transcriptome cosine |
| Stratum: **Expressed target** (`mean_expr >= 0.10`, `n = 485`) | **0.5910** | **0.0792** | — | `+0.0429` `mAUC` over naive cosine (`0.5481`) |
| Stratum: **Intracellular / oncology / epigenetic** (`n = 365`) | **0.6353** | **0.1160** | — | Strongest domain (`+0.0558` over naive `0.5795`) |
| Stratum: **GPCR / ion-channel / neuro-cardio** (`n = 724`) | 0.5323 | 0.0568 | — | Weak / out-of-domain in monoculture (`naive = 0.5357`) |

### Benchmark 2 — Lineage-Aligned Controls & Head-to-Head vs `SigCom LINCS` (`K = 1,870`)

- **Lineage-Misalignment Ablation (11 independent CRISPR→drug axes):** Querying K562 CRISPRi against `tahoe_solid` instead of `k562_aligned` causes a **`17.2x` MRR collapse** (`0.1255 -> 0.0073`, one-sided Wilcoxon `p = 0.0415`).
- **Positive Controls & Szalai Guardrail (`k562_aligned`, `stage1_xsum_n150_tau`):** `MTOR` recovers **`sirolimus` at `#1`** (`tau = +93.10`). For `PSMB5`, unfiltered search ranks **`bortezomib` at `#3`** (`Z = 5.37`, `high` stress) and **`carfilzomib` at `#15`** (`Z = 2.27`, `moderate`); enabling `exclude_high_toxicity=True` (`Z <= 3.0`) removes `bortezomib` and elevates **`carfilzomib` to `#4`**.

| Mode A Head-to-Head (`K = 1,870` strict 1:1 shared drugs, 11 axes / 13 common genes) | PhenoCel (`stage1_xsum_n150_tau`) | `SigCom LINCS` (`top_150`) | `SigCom LINCS` (`top_250`) |
| :--- | :---: | :---: | :---: |
| **Axis-level pairwise wins** | **6 / 11** vs `top_150` (`5–5–1` vs `top_250`) | 5 / 11 | 5 / 11 (1 tie) |
| **Mean best percentile** (lower is better) | **15.38%** | 17.16% | 18.15% |
| **MRR (best inhibitor)** | 0.1430 | **0.2700** | **0.3163** |
| **Top-5% hit rate** | 27.3% | **54.5%** | **54.5%** |
| **K562 CRISPRi query coverage** | **14 / 14** (`BCR` included) | 13 / 14 (`BCR` absent; `0/14` K562 XPR) | 13 / 14 |
| **Operational P50 latency** (`top_k=25` vs `limit=25`/tail) | **10.42 ms** (offline CPU, **`~65x` faster**) | 676.24 ms (remote HTTP) | 676.24 ms |

> **Symmetric disclosure (Mode A):** Experimental `L1000` (`SigCom LINCS`) leads in `MRR_best` (`0.2700`–`0.3163` vs `0.1430`), median rank (`61.0`/`39.0` vs `154.0`), and `Top-5%` (`54.5%` vs `27.3%`). PhenoCel complements L1000 with `6/11` axis wins vs `top_150`, `~65x` faster offline CPU search, complete K562/`BCR` coverage, and zero-shot SMILES simulation.

### Benchmark 4 — Mode B Clinical Disease Reversal (`7` Human `CREEDS/GEO` Cohorts + `Open Targets 26.09`)

Evaluated across 5 solid tumors in `tahoe_solid` (`HCC GSE39791`, `Colorectal GSE24514`, `Breast GSE61304`, `NSCLC GSE51852`, `Melanoma GSE3189`) and 2 myeloid leukemias in `k562_aligned` (`CML GSE11889`, `AML GSE9476`):

| Method (`K = 1,870` shared universe unless noted) | All 7 `APPROVAL` `AUROC` | All 7 `APPROVAL` `Hit@25` / `Hit@50` | All 7 `Phase 3+` `Hit@50` | Myeloid (2) `AUROC` | Solid (5) `AUROC` | Top-25 Szalai `Z > 2.0` (`0.5 uM` shared scale) | Top-25 External Broad `frac_cytotoxic_moa` (All / Solid) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PhenoCel (`unfiltered`)** | 0.5493 | **57.1%** / **71.4%** | **100.0%** (7/7) | **0.6593** (`AML 0.7192`) | 0.5053 | **8.0%** | 3.4% / **1.6%** |
| **PhenoCel (`exclude_high_toxicity`, `Z <= 3`)** | 0.4884 | 42.9% / **71.4%** | **100.0%** (7/7) | 0.6036 | 0.4423 | **4.0%** (`0.0%` `Z > 3`) | 3.4% / **1.6%** |
| **PhenoCel (`non_toxic`, `Z <= 2`)** | 0.4889 | 42.9% / **71.4%** | **100.0%** (7/7) | 0.6183 | 0.4371 | **0.0%** (by construction) | 3.4% / **1.6%** |
| `Naive full cosine (reversed)` | 0.4942 | 28.6% / 42.9% | 100.0% | 0.5434 | 0.4745 | — | — |
| `SigCom LINCS (top_150)` | **0.5726** | 28.6% / 57.1% | 71.4% | 0.6168 | **0.5549** | 20.6% (`9.1%` `Z > 3`) | 5.1% / 5.6% |
| `SigCom LINCS (full_signature)` | **0.5699** | 42.9% / 42.9% | 71.4% | 0.6227 | **0.5488** | 21.1% (`10.3%` `Z > 3`) | **2.9%** / 3.2% |

- **Native Catalog Comparison (`2,763` PhenoCel vs `33,608` L1000, `APPROVAL`):** PhenoCel delivers **`3.0x` higher `R@50`** (`0.0535` vs `0.0179`) and `Hit@50 = 57.1%` vs `14.3%`.
- **Symmetric disclosure & cytotoxicity scale note (Mode B):** `SigCom LINCS` leads overall 7-cohort `AUROC` (`0.5726`/`0.5699` vs `0.5493`) and solid-tumor `AUROC` (`0.5549`/`0.5488` vs `0.5053`), whereas PhenoCel leads early-enrichment `Hit@25` (`57.1%`), `Hit@50` (`71.4%` approved / `100.0%` `Phase 3+`), native `R@50` (`3.0x`), and myeloid `AUROC` (`0.6593`, `AML 0.7192`). The Szalai `Z > 2.0` column compares Top-25 compounds on PhenoCel's **shared intrinsic `0.5 uM` Szalai scale** (not direct L1000 `10 uM` transcriptomic stress), paired side-by-side with the independent external Broad Hub `frac_cytotoxic_moa` annotation.

### Benchmark 3 / Gate 5 — Local Quantization (`google/cellgemma-e4b`, `50` Perturbations)

All quantized runs enforce `BNB_SKIP_MODULES` keeping `lm_head`, `embed_tokens`, `embed_tokens_per_layer`, and all **85 PLE linears** in `bfloat16`:

| Precision Config (vs `bf16_ref`) | Primary `PDS_L1` | Primary `PDS_cos` | `Δ-Spearman` (DEGs) | `Top-50 RBO_0.9` (All) | `k562_crispr RBO_0.9` | Model VRAM | 32-Step Decode Probe (`b=25`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` self-consistency ceiling | 0.9736 | 0.9933 | 0.6761 | 0.4778 | 0.3709 | 14.40 GB | 354.6 tok/s (`1.00x`) |
| **`int8`** (`8-bit` + `bf16` PLE/emb) | 0.9688 (`99.5%`) | 0.9911 (`99.8%`) | 0.6711 (`99.3%`) | 0.4768 (`99.8%`) | **0.3026 (`81.6%`)** | 10.78 GB | 123.2 tok/s (`0.35x`) |
| **`nf4`** (`4-bit NF4` + `bf16` PLE/emb) | 0.9674 (`99.4%`) | 0.9978 (`100.5%`) | 0.6747 (`99.8%`) | 0.4479 (`93.7%`) | 0.2639 (`71.2%`) | **9.02 GB** | **407.0 tok/s (`1.15x`)** |

- **Explicit `k562_crispr` `nf4` caveat & split local policy:** While `nf4` preserves `99.4%` `PDS_L1` and `100.5%` `PDS_cos` at `1.15x` probe throughput, `k562_crispr` ordinal retention drops to `71.2%` of the `bf16` ceiling (`0.2639` vs `int8` `0.3026` [`81.6%`]; greedy `ABL1` RBO `0.254` in `nf4` vs `0.848` in `int8`). PhenoCel therefore applies a split policy: **`nf4`** default for local small-molecule simulation (with automatic `precision_warning`), **`int8`** recommended for high-fidelity local CRISPRi, and **`bf16`** reference for precomputed indices and Modal remote HTTP endpoints.

---

## Compact Architecture, Package Extras & Measured Footprint

```text
                       ┌─────────────────────────────────────────────┐
                       │  Hugging Face Datasets (v0.1 SHA-256)       │
                       │  Parquet + CSC .npz + float16 .npy + Null   │
                       └──────────────────────┬──────────────────────┘
                                              │ lazy pull + SHA-256 verify
┌─────────────────────────────────────────────▼──────────────────────────────────────────────┐
│                               PhenoCel Core (Zero-PyTorch CPU)                             │
│  ┌──────────────┐   ┌───────────────────────┐   ┌───────────────────┐   ┌───────────────┐  │
│  │ phenocel     │──▶│ DualSpaceScorer       │──▶│ Guardrails        │──▶│ reports/      │  │
│  │ .index       │   │ Stage 1 XSum/XCos     │   │ Empirical tau     │   │ Pure-stdlib   │  │
│  │ (<150 MiB)   │   │ Stage 2 Robust-Z      │   │ Szalai Z + Prom.  │   │ Offline HTML  │  │
│  └──────────────┘   └───────────────────────┘   └───────────────────┘   └───────────────┘  │
└──────────────┬──────────────────────────────────┬───────────────────────────────┬──────────┘
               │                                  │                               │
    ┌──────────▼──────────┐           ┌───────────▼───────────┐       ┌───────────▼──────────┐
    │ CLI (`phenocel`)    │           │ MCP (`phenocel-mcp`)  │       │ Spatial Atlas (`app/`)│
    │ 6 root cmds + index │           │ 6 tools + 5 resources │       │ FastAPI + React/3D   │
    └─────────────────────┘           │ Composable w/ BioMCP  │       │ HF Spaces Docker CPU │
                                      └───────────┬───────────┘       └──────────────────────┘
                                                  │ optional zero_shot_OOD
                                      ┌───────────▼───────────┐
                                      │ ForwardSimulator      │
                                      │ Modal vLLM HTTP  OR   │
                                      │ Local GPU (nf4/int8)  │
                                      │ + Pure-NumPy Stage 2  │
                                      └───────────────────────┘
```

### Package Extras

| Install Command | Purpose | Heavy ML Deps |
| :--- | :--- | :---: |
| `pip install phenocel` | Core Zero-GPU CPU engine, CLI, pure-NumPy Stage 2 decoder, enrichment client, offline HTML export | None |
| `pip install "phenocel[mcp]"` | `phenocel-mcp` FastMCP server (`stdio` and `streamable-http`) | None |
| `pip install "phenocel[ui]"` | FastAPI + Uvicorn backend for local `PhenoCel Spatial Atlas` | None |
| `pip install "phenocel[inference-local]"` | Local GPU forward simulation (`torch`, `transformers`, `accelerate`, `bitsandbytes`) | GPU / PyTorch |
| `pip install "phenocel[batch]"` | Modal batch indexing & RDKit catalog curation (`modal`, `rdkit`, `pandas`, `datasets`) | Batch tooling |
| `pip install "phenocel[dev]"` | Unit & integration test suite (`pytest`, `ruff`, `mypy`, `respx`) | None |

### Measured CPU Latency & Memory Footprint (`benchmarks/s3a_scoring_latency.json`)

Measured on Windows 11, CPython 3.12.10, `numpy 2.5.5` (`25` warm repeats, `top_k = 25`, `stage1_xsum_n150`):

| Context (`v0.1`) | Dimensions (`M x G`) | Cold Load | Stable Private RAM Delta | Mode A P50 (warm E2E) | Mode B P50 (core / E2E) | Mode C P50 (core / E2E) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tahoe_solid`** | `2,763 x 19,720` | `0.221 s` | **`59.03 MiB`** (`<150 MiB`) | `9.63 ms` | `4.34–4.37 ms` / `5.15–5.77 ms` | `2.39 ms` / `2.88–3.10 ms` |
| **`k562_aligned`** | `3,191 x 18,127` | `0.738 s` | **`125.89 MiB`** (`<150 MiB`) | `12.04 ms` | `7.13–7.57 ms` / `7.79–8.13 ms` | `2.76 ms` / `3.09–3.35 ms` |

---

## Scope, Explicit Limitations & Research-Use-Only

> **Research-Use-Only:** PhenoCel outputs are *in silico* computational hypotheses generated from `google/cellgemma-e4b` (~49% biological signal ceiling) and are **NOT** intended for clinical diagnosis or medical decision-making. Experimental wet-lab validation is required.

Key intrinsic limitations of `v0.1` (disclosed on every surface):

- **`~49%` Biological Signal Ceiling:** Across 32 official CellGemma evaluation splits, `google/cellgemma-e4b` captures roughly 49% of attainable biological signal; ~51% of biological variance remains unmodeled.
- ***In Vitro* Monoculture Only:** `tahoe_solid` (solid-tumor epithelial) and `k562_aligned` (erythroleukemia) do not model tumor microenvironment, immune infiltration, organ crosstalk, or primary patient heterogeneity. Confirm candidate hits across both lineages whenever the target is expressed in both.
- **Single Catalog Dose (`0.5 uM`):** Precomputed drug profiles are indexed at a single moderate concentration (`0.5 uM`) to reduce pan-toxic confounding; dose-response curves require live simulation or future `v0.2` multi-dose indices.
- **No PK / ADMET / Metabolism:** PhenoCel models transcriptomic perturbation signatures only — bioavailability, blood-brain barrier permeability, hepatic metabolism, and clinical toxicology are out of scope.
- **Stage 2 Basal-Zero Non-Negative Soft-Clamp:** Because CellGemma's `ExpressionDecoder` enforces non-negative expression, genes with zero basal expression in control cells (e.g., `GPNMB` in `tahoe_solid` or `EGFR` in `k562_aligned`) cannot yield negative Stage 2 LFCs; Mode C surfaces explicit `target_basal_summaries` and soft-clamp warnings rather than silently returning noisy rankings.

---

## Documentation Map

### Public Guides (English)
- [**Empirical Benchmarks Monograph (`docs/BENCHMARKS.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/BENCHMARKS.md) — Full 1:1 tables for Benchmarks 1–4, Gate 5 quantization, and symmetric `SigCom LINCS` comparisons.
- [**MCP Server & BioMCP Agent Recipes (`docs/MCP_AND_AGENTS.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/MCP_AND_AGENTS.md) — `stdio` / `streamable-http` setup, 6 tools + 5 resources, and live `phenocel-mcp` + `BioMCP 0.7.3` workflows.
- [**Changelog (`CHANGELOG.md`)**](https://github.com/blaasshhh/phenocel/blob/main/CHANGELOG.md) — Release history and verified `v0.1.0` deliverables.

### Engineering & Scientific Specifications (Internal Design Archive, Spanish)
- [**Functional Specification (`docs/FUNCTIONAL_SPEC.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/FUNCTIONAL_SPEC.md) — Product scope, screening modes, editorial UI contract, and mandatory guardrails.
- [**System Architecture (`docs/ARCHITECTURE.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/ARCHITECTURE.md) — Module DAG boundaries, schemas, storage formats, Modal serverless pipeline, and Spatial Atlas topology.
- [**Scientific Methodology (`docs/SCIENTIFIC_METHODOLOGY.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/SCIENTIFIC_METHODOLOGY.md) — `google/cellgemma-e4b` prompt contract, Stage 2 NumPy parity, UMI renormalization math, and `XSum`/`XCos`/`tau`/Szalai formulations.
- [**Development Plan (`docs/DEVELOPMENT_PLAN.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/DEVELOPMENT_PLAN.md) — Phased execution roadmap and Empirical Decision Gates 1–6.
- [**Session Log (`docs/SESSION_LOG.md`)**](https://github.com/blaasshhh/phenocel/blob/main/docs/SESSION_LOG.md) — Chronological audit ledger and closed Empirical Decision Gate measurements.

---

## Attribution & Licenses

PhenoCel source code is released under the [**Apache License 2.0**](https://github.com/blaasshhh/phenocel/blob/main/LICENSE). PhenoCel builds upon and benchmarks against the following open scientific resources:

- **`google/cellgemma-e4b`** (Google DeepMind, **Apache-2.0**) — Base virtual-cell foundation model and Stage 2 `ExpressionDecoder` weights.
- **Broad Drug Repurposing Hub (`20200324`)** — Clinical small-molecule catalog, MoA annotations, and clinical phase metadata (Corsello et al., *Nature Medicine* 2017).
- **CREEDS (`disease_signatures-v1.0.json`)** — Human GEO disease signatures used in Benchmark 4 (Wang et al., *Nature Communications* 2016, **CC-BY 4.0**).
- **Open Targets Platform (`26.09`)** — Clinical drug-indication ground truth (`drugAndClinicalCandidates`) used in Benchmark 4 (Ochoa et al., *Nucleic Acids Research* 2023).
- **SigCom LINCS / LINCS L1000 (`LINCS2020` / `L1000 Consensus 2021`)** — External experimental transcriptomics reference used in Benchmarks 2 and 4 (Evangelista et al., *Nucleic Acids Research* 2022; Subramanian et al., *Cell* 2017).
- **Empirical Connectivity Calibration & Viability-Stress Guardrail** — Subramanian et al., *Cell* 2017 (`tau` rank-percentile calibration); Szalai et al., *Nucleic Acids Research* 2019 (cell-death/viability-stress signature).

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](https://github.com/blaasshhh/phenocel/blob/main/CITATION.cff).

```bibtex
@software{phenocel_2026,
  title   = {PhenoCel: Zero-GPU First Inverse Pharmacotranscriptomics Engine and MCP Server Built on CellGemma},
  author  = {Alejandro (blaasshhh)},
  year    = {2026},
  version = {0.1.0},
  license = {Apache-2.0},
  url     = {https://github.com/blaasshhh/phenocel}
}
```
