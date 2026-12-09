---
title: PhenoCel Spatial Atlas
emoji: 🔬
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
license: apache-2.0
pinned: false
short_description: Zero-GPU inverse pharmacotranscriptomics over CellGemma v0.1
models:
  - google/cellgemma-e4b
datasets:
  - blaasshhh/phenocel-indices
---

# PhenoCel Spatial Atlas

Interactive, stateless **Zero-GPU** web explorer for **PhenoCel `v0.1`** — an open-source inverse pharmacotranscriptomics engine built on `google/cellgemma-e4b`.

Running entirely on CPU (`2 vCPU / 16 GB RAM`, zero PyTorch, zero vector databases), this Space serves the frozen `v0.1` lineage-aligned indices (`tahoe_solid` and `k562_aligned`) downloaded and SHA-256 verified at container startup from [`blaasshhh/phenocel-indices`](https://huggingface.co/datasets/blaasshhh/phenocel-indices).

## Capabilities

- **3D Spatial Atlas (`PLATE 01`):** Dual-space UMAP manifold of 2,763 curated clinical small molecules (`0.5 uM`, Broad Drug Repurposing Hub `Launched` + `Phase 3`) and 428 lineage-aligned K562 CRISPRi knockdowns (`12,142 -> 1,543` UMI renormalization).
- **Three Calibrated Screening Modes:**
  - **Mode A (`search_phenocopies`):** Cross-modality CRISPRi-to-drug and drug-to-drug phenocopy retrieval with empirical catalog-calibrated `tau` scores (`[-100, +100]`).
  - **Mode B (`reverse_disease_signature`):** Disease transcriptomic signature reversal (including 7 curated `CREEDS/GEO` human cancer cohorts and custom gene-list / LFC input) with 3D Disease Pole orientation and cross-lineage confirmation.
  - **Mode C (`find_target_modulators`):** Single- and multi-target Stage 2 modulation morphing directly into the 3D Decision Cube (`Target LFC × Off-Target Specificity × Szalai Stress Z`) with explicit basal-zero non-negative soft-clamp diagnostics.
- **Monograph Dossier & 3D Gene Constellation (`PLATE 02`):** Client-side 2D `SmilesDrawer` rendering, on-demand 3D conformer inspection, leading-edge matched/aggravated gene breakdown, STRING-db deep links, CLI/Python/MCP code snippets, and standalone offline HTML report export.
- **Empirical Benchmarks Monograph (`PLATE 03`):** 1:1 auditable tables and figures directly backed by `benchmarks/results_v0.1.json`, including symmetric disclosure against experimental `SigCom LINCS` (`L1000 Consensus 2021`) and Gate 5 quantization benchmarks.

## Links

- **Source Code & Documentation:** [github.com/blaasshhh/phenocel](https://github.com/blaasshhh/phenocel)
- **Precomputed `v0.1` Indices (HF Datasets):** [huggingface.co/datasets/blaasshhh/phenocel-indices](https://huggingface.co/datasets/blaasshhh/phenocel-indices)
- **Python Package & CLI / MCP Server (PyPI):** [pypi.org/project/phenocel](https://pypi.org/project/phenocel/)

> **Research-Use-Only:** PhenoCel outputs are *in silico* computational hypotheses generated from `google/cellgemma-e4b` (~49% biological signal ceiling across 32 official splits) and are **NOT** intended for clinical diagnosis or medical decision-making. Experimental wet-lab validation is required.
