# PhenoCel `v0.2.0` — Hardened MCP v2 Server & `Agent Plugins 1.0` Guide

> **Research-Use-Only (RUO):** PhenoCel is for preclinical and basic research hypothesis prioritization only. It is **not** intended for clinical diagnosis or patient treatment decisions; experimental wet-lab validation is required.

This guide covers installing and running the hardened **`phenocel-mcp` v2** server, using PhenoCel's **`Agent Plugins 1.0`** bundle (`plugin.json`, `.mcp.json`, `skills/phenocel/`), configuring **Claude Desktop**, **Cursor**, and **T3 Code**, composing PhenoCel with **`BioMCP` (`biomcp-python==0.7.3`)**, opt-in **`AlphaFold Kinome`** (Ser/Thr-only, `CC BY-NC 4.0`), and **Biomni / ToolUniverse**, and enabling optional Layer 3 GPU simulation (`google/cellgemma-e4b`).

---

## 1. Installation, Pack v2 Setup & Transport Modes

### 1.1 Zero-PyTorch Installation & Commercial-Safe Pack Pull

```bash
pip install "phenocel[mcp]"
phenocel pack list
phenocel pack pull tahoe_100m_full
phenocel pack pull replogle_k562
```

All official `v0.2` packs (`tahoe_100m_full`, `replogle_k562`, `replogle_rpe1`, `emeraldbay`; `371.473 MiB` total) are **`100% commercial_safe`** and cryptographically verified against `PINNED_MANIFEST_SHA256["v0.2"]`. See [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md) for the full 3-tier licensing audit.

### 1.2 Transport Modes & Legacy `v0.1` Flag

```bash
# Default: local stdio transport (Claude Desktop, Cursor, T3 Code)
phenocel-mcp --transport stdio
# Equivalent via Typer CLI:
phenocel serve-mcp --transport stdio

# Networked streamable-http transport
phenocel-mcp --transport streamable-http --host 127.0.0.1 --port 8000 --path /mcp

# Strict offline mode pointing to local Pack v2 directory
phenocel-mcp --transport stdio --pack-root /path/to/packs --offline

# Legacy v0.1 server compatibility (frozen v0.1 virtual-cell indices only)
phenocel-mcp --legacy-v01 --index-root /path/to/v01_indices --transport stdio
```

### 1.3 Environment Variables

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PHENOCEL_PACK_ROOT` | `$PHENOCEL_CACHE_DIR/packs` | Local Pack `v2` root directory (`<root>/<pack_id>/<version>/`). |
| `PHENOCEL_REPORT_DIR` | `$PHENOCEL_CACHE_DIR/reports` | Sandboxed directory where `export_report` writes `.html` dossiers (zero path traversal). |
| `PHENOCEL_CACHE_DIR` | `~/.cache/phenocel` | Base local cache root (packs, reports, optional SQLite enrichment/Stage 1 caches). |
| `PHENOCEL_INDEX_REPO_ID` | `blaasshhh/phenocel-indices` | Hugging Face Datasets repo used for explicit `pack pull` downloads. |
| `PHENOCEL_OFFLINE` | `0` | Set to `1` (`true`/`yes`/`on`) to block all remote pack downloads and external APIs (`HF_HUB_OFFLINE=1` also respected). |
| `PHENOCEL_INDEX_ROOT` | `$PHENOCEL_CACHE_DIR/indices` | Legacy `v0.1` indices root (used only with `--legacy-v01` / explicit opt-in). |
| `PHENOCEL_BACKEND` | `null` | Optional Layer 3 Stage 1 backend: `null` (Zero-GPU default), `remote_http`, or `local_transformers`. |
| `PHENOCEL_REMOTE_URL` / `PHENOCEL_REMOTE_TOKEN` | *unset* | Modal serverless Layer 3 HTTP endpoint URL and Bearer token. |
| `PHENOCEL_LOCAL_QUANTIZATION` | `nf4` | Local GPU precision (`nf4` small-molecule default, `int8` CRISPRi, `bf16` reference). |
| `PHENOCEL_LOCAL_DEVICE` / `PHENOCEL_LOCAL_MODEL_PATH` | `cuda:0` / *unset* | Local CUDA device and optional offline `google/cellgemma-e4b` weights directory. |

---

## 2. Hardened MCP v2 Contract (`7` Tools, `3` Static Resources + `1` Template)

### 2.1 Security & Context-Budget Hardening (`benchmarks/results_v0.2.json`)

- **Air-Gapped Privacy by Default:** `enrichment_provider="offline"` and `include_literature=False` by default (`0` outbound socket attempts across `list_packs`, `search`, `reverse`, `target`, and `explain`). External `enrichr`, `gprofiler`, and `europepmc` require explicit opt-in.
- **Compact Handle Pattern (`<= 4 KB`):** `simulate_perturbation` returns a `SimulationSummaryResponse` (**`2,711 bytes <= 4,096 bytes`**) plus a bounded `artifact_id` handle stored in `SessionArtifactStore` (**`session_lru_32`**, max `32` artifacts) — raw `19,720 x 3` float arrays are **never** dumped into LLM chat context.
- **Single Root `ProvenanceBlockV2`:** Emitted **once at response root** (down from `26` per-row copies in `v0.1`), carrying `pack_id`, `evidence_tier`, `license_tier`, `upstream_license`, `scoring_method`, `indication_context`, and `air_gapped`.
- **Sandboxed `export_report`:** Accepts `artifact_id` and a strict `filename_slug` (`^[a-zA-Z0-9._-]{1,80}\.html$`), resolving strictly inside `PHENOCEL_REPORT_DIR` via `Path.resolve().is_relative_to(...)` (**`18/18` (`100%`)** adversarial traversal & symlink escapes rejected, `0` escapes).
- **Non-Blocking Event Loop & $O(1)$ Explanation:** All pack loads, `.h5ad` parsing, scoring, and report writes run via `await asyncio.to_thread(...)`. `explain_match` runs in $O(1)$ across Modes A, B, and C (`31.5–57.5 ms`).

### 2.2 The 7 MCP v2 Tools

| Tool | Role | Key Inputs & Guardrails |
| :--- | :--- | :--- |
| `list_packs` | Inventory local/remote Pack `v2` catalog | Call **first**. Exposes `evidence_tier`, `license_tier`, `n_genes`, `cell_lines`, `doses_um`, `manifest_sha256`. Never silently substitutes packs/organs/doses. |
| `search_phenocopies` | **Mode A** (`Gene/Perturbation -> Drug`, `tau > 0`) | Tara masked scoring, 50-line consensus, BH-FDR, `indication_context`, optional `collapse_by="scaffold"\|"moa"`, `top_k <= 100`. Returns `artifact_id`. |
| `reverse_disease_signature` | **Mode B** (`Disease -> Drug`, `tau < 0`) | `rank_metric` (`wxsum` \| `wxcos` \| `xsum` \| `pathway_ulm`, with `tf_regulons_ccby4` available in `phenocel.functional`), `indication_context`, calibrated `ConfidenceStatus` (`abstain` below null floor). Returns `artifact_id`. |
| `find_target_modulators` | **Mode C** (`Target Gene up/down`) | Moderated shrinkage (`s0`, `delta_min=0.05`), Tara basal check (`measured` `0.0` vs `not_measured`), mandatory `mRNA != TKI` disclosure, `abstain` on unexpressed/inert range. |
| `explain_match` | **$O(1)$ Deep Explanation** (Modes A, B, or C) | `enrichment_provider="offline"` default (pure-NumPy `ULM`/`WMean`), leading-edge genes, `viability` (`emeraldbay_5d` or `not_measured`), decoupled Szalai, `known_target_uniprot_ids`, `known_target_kinase_families`, `smiles_canonical`, `inchikey`. |
| `simulate_perturbation` | **Optional Layer 3 GPU** (`google/cellgemma-e4b`) | Compact `<= 4 KB` `SimulationSummaryResponse` + `artifact_id`; tagged `evidence_tier="virtual_cell_gpu"`, `domain_status="zero_shot_OOD"`, `wet_lab_equivalent=False`, confidence capped at `"moderate"`. |
| `export_report` | **Offline HTML Monograph** (`~598 LOC` stdlib) | Accepts `artifact_id` + safe `filename_slug`; writes strictly inside `PHENOCEL_REPORT_DIR` with zero external CDNs and XSS escaping. |

### 2.3 MCP v2 Resources (`3` Static + `1` Template)

| URI | Kind | MIME Type | Contents |
| :--- | :--- | :--- | :--- |
| `phenocel://packs/catalog` | Static | `application/json` | Live inventory of installed & remote `commercial_safe` packs with coverage and SHA-256 digests. |
| `phenocel://docs/tara-and-guardrails` | Static | `text/markdown` | Tara `not_measured != 0.0` rules, 2-column viability policy, decoupled Szalai, abstention thresholds, and Mode C `mRNA != TKI` disclosure. |
| `phenocel://docs/agent-recipes` | Static | `text/markdown` | Verified composition recipes for `BioMCP`, opt-in `AlphaFold Kinome` (Ser/Thr-only, `CC BY-NC 4.0`), and `Biomni`/`ToolUniverse`. |
| `phenocel://packs/{pack_id}/metadata` | Template | `application/json` | Detailed Pack `v2` manifest, layers, cell lines, doses, and non-finite sanitization audit. |

---

## 3. `Agent Plugins 1.0` & Ready-to-Paste Client Configurations

PhenoCel ships a self-contained **`Agent Plugins 1.0`** package at the repository root:
- [`plugin.json`](../plugin.json) — Plugin manifest (`schema_version: "1.0"`, `version: "0.2.0"`, `Apache-2.0`).
- [`.mcp.json`](../.mcp.json) — Default `stdio` MCP server binding (`phenocel-mcp --transport stdio`).
- [`skills/phenocel/`](../skills/phenocel/) — Agent skill instructions (`SKILL.md`), `DECLARED-USE-CASE.md`, `backtests.md`, `references/{honest-limits,thresholds,alphafold-kinome-recipe}.md`, and machine-verifiable `sample/ground-truth.yaml`.

### Claude Desktop, Cursor & T3 Code (`mcpServers`)

Keep **`biomcp-python==0.7.3`** isolated via `uvx` so PhenoCel retains its Zero-PyTorch footprint:

```json
{
  "mcpServers": {
    "phenocel": {
      "command": "phenocel-mcp",
      "args": ["--transport", "stdio"],
      "env": {
        "PHENOCEL_OFFLINE": "0"
      }
    },
    "biomcp": {
      "command": "uvx",
      "args": ["--from", "biomcp-python==0.7.3", "biomcp", "run"]
    }
  }
}
```

- **Claude Desktop:** Add to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `%APPDATA%\Claude\claude_desktop_config.json` (Windows).
- **Cursor:** Add to `.cursor/mcp.json` (or `"url": "http://127.0.0.1:8000/mcp"` if running `--transport streamable-http`).
- **T3 Code:** Register the same `mcpServers` block in T3 Code's MCP settings (or load the repository plugin directly via `plugin.json`).

---

## 4. Verified Multi-Tool Composition Recipes

### Recipe 1 — Mode A / B Experimental-First Screen (`PhenoCel` → `BioMCP`)

1. Call `phenocel:list_packs` to confirm installed packs, doses, and `license_tier="commercial_safe"`.
2. Run `phenocel:search_phenocopies` (e.g., `MTOR` from `replogle_k562` against `tahoe_100m_full` with `collapse_by="scaffold"`, `indication_context="oncology"`) or `phenocel:reverse_disease_signature`.
3. Inspect `confidence.status` (stop immediately if `"abstain"`), `consensus` (`n_lines_supporting / n_lines_measured`), `fdr_bh`, `viability` (`emeraldbay_5d` or `not_measured`), and decoupled Szalai axes.
4. Call `phenocel:explain_match` ($O(1)$ offline default) to obtain reversed `ULM`/`WMean` pathways, leading-edge genes, `smiles_canonical`, `inchikey`, and `known_target_uniprot_ids`.
5. Call `biomcp:think` first (required by `biomcp-python==0.7.3`), then chain PhenoCel's canonical drug names, `InChIKey` (retain PhenoCel's `inchikey` since `biomcp:drug_getter` `0.7.3` omits it in Markdown), and HGNC/UniProt symbols into `biomcp:drug_getter`, `biomcp:trial_searcher`, `biomcp:openfda_approval_searcher`, and `biomcp:article_searcher`.
6. Call `phenocel:export_report(artifact_id=..., filename_slug="mtor_screen.html")`.

### Recipe 2 — Mode C Target Modulation (`PhenoCel` → `BioMCP` with Abstention & `mRNA != TKI`)

1. Call `phenocel:find_target_modulators(pack_id=..., target_genes=..., direction="up"|"down")`.
2. Verify `confidence.status`: if `"abstain"` (e.g., `target_not_measured` or `target_unexpressed` / `low_dynamic_range` such as `EGFR:down` in `replogle_k562`), **STOP** and report `confidence.reasons` without forcing candidates.
3. Always surface `mrna_vs_enzymatic_notice`: single-gene mRNA modulation does **not** equate to direct enzymatic inhibition (Gate D1 `EGFR AUROC = 0.5183`); switch to Mode A or Mode B for TKIs.
4. For valid hits, chain into `BioMCP` (`biomcp:think` → `gene_getter` → `openfda_approval_searcher` → `trial_searcher`) and `phenocel:export_report`.

### Recipe 3 — Bidirectional `AlphaFold Kinome` ↔ `PhenoCel` ↔ `BioMCP` (Opt-In Academic/NC Only)

> **Mandatory Dual Guardrails for `AlphaFold Kinome` (`https://alphafold.ebi.ac.uk`):**
> 1. **Strictly Ser/Thr Kinases Only (`0` Tyrosine Kinases):** PhenoCel's offline `commercial_safe` `IdBridge` pre-filter (`UniProt pkinfam.txt`, Release `2026_04`, `512` human kinases) flags **`390` Ser/Thr kinases** (`is_alphafold_kinome_ser_thr_eligible=True`), excluding `92` tyrosine kinases (`EGFR`, `ABL1`, `ALK`, `KDR`, `JAK1/2/3`, `MET`, `BTK`, `SRC`, etc.) and `30` atypical kinases. The external `AlphaFold Kinome` REST API covers **`372` human Ser/Thr kinases × `211,888` phosphosites** and **`0` tyrosine kinases**. Handle any HTTP `404` for the `18` kinases outside AFK's `372`-kinase API cleanly as **`not_measured`** (`null`), never `0.0`.
> 2. **External `CC BY-NC 4.0` Non-Commercial Opt-In Only:** `AlphaFold Kinome` is licensed under **`CC BY-NC 4.0`**. PhenoCel never bundles or redistributes AFK data; commercial users must **not** invoke AFK without appropriate licensing.

- **Upstream (`CPTAC` + `AlphaFold Kinome` → `PhenoCel` → `BioMCP`):** Infer a hyperactive Ser/Thr kinase (`UniProt` + `HGNC`, e.g., `MTOR` / `P42345`, `AURKB` / `Q96GD4`) → screen `replogle_k562`/`replogle_rpe1` against `tahoe_100m_full` in Mode A/B → explain offline → validate trials/FDA in `BioMCP`.
- **Downstream (`PhenoCel` → `AlphaFold Kinome` → `BioMCP`):** From `explain_match`, verify `known_target_kinase_families` includes `"ser_thr"` (`is_alphafold_kinome_ser_thr_eligible=True`) → query `alphafold.ebi.ac.uk` by `UniProt` ID for target-engagement phosphosite PD biomarkers (`404 -> not_measured`) → validate in `BioMCP` and export HTML dossier.

Full step-by-step protocol: [`skills/phenocel/references/alphafold-kinome-recipe.md`](../skills/phenocel/references/alphafold-kinome-recipe.md).

### Biomni & ToolUniverse Integration

Register `phenocel-mcp` (`stdio` or `streamable-http`) as a deterministic `<1 s` air-gapped CPU pre-screening node in **Biomni** or **ToolUniverse** to narrow perturbation candidates before dispatching literature synthesis, docking, or clinical-trial steps.

---

## 5. Optional Layer 3 `google/cellgemma-e4b` Setup (`simulate_perturbation`)

By default (`PHENOCEL_BACKEND=null`), all Layer 1 screens, `explain_match`, and `export_report` run on CPU with zero GPU dependencies. To enable on-demand Layer 3 virtual-cell simulation for novel SMILES, custom doses, or unseen combinations:

1. **Option A — Remote Serverless Modal GPU (Recommended; host stays Zero-PyTorch):**
   ```bash
   modal run scripts/smoke_test_modal.py --stage cache
   modal secret create phenocel-endpoint-auth PHENOCEL_REMOTE_TOKEN=<strong-random-token>
   export PHENOCEL_MODAL_SECRET_NAME="phenocel-endpoint-auth"
   modal deploy scripts/serve_modal_endpoint.py
   export PHENOCEL_REMOTE_URL="https://<your-workspace>--phenocel-live-endpoint-cellgemmaendpoint-asgi-app.modal.run"
   export PHENOCEL_REMOTE_TOKEN="<strong-random-token>"
   ```
2. **Option B — Local GPU (`pip install "phenocel[mcp,inference-local]"`):**
   ```bash
   export PHENOCEL_BACKEND="local_transformers"
   export PHENOCEL_LOCAL_QUANTIZATION="nf4"   # nf4 (9.02 GB, small-mol default) | int8 (10.78 GB, CRISPRi) | bf16 (14.40 GB)
   export PHENOCEL_LOCAL_DEVICE="cuda:0"
   ```
   - **Gate 5 Quantization Policy:** `BNB_SKIP_MODULES` keeps `lm_head`, embeddings, and all `85` PLE linears in `bfloat16` (verified on load). Use `nf4` for local small-molecule simulation and `int8` for local CRISPRi (`nf4` `k562_crispr` RBO retention `71.16%` vs `int8` `81.6%`).
   - **`V2-Gate-B3` (`COMPOUND_001`) Structural Verification:** Anonymizing drug names to `COMPOUND_001` retains `99.60%` `PDS_cos`, `99.27%` `DES top-100`, `97.25%` $\Delta$-Spearman, and `98.98%` `Top-50 RBO_0.9` (`PASS_STRUCTURAL_GENUINE`), confirming genuine SMILES conditioning. All simulated outputs remain tagged `EvidenceTier="virtual_cell_gpu"`, `domain_status="zero_shot_OOD"`, `wet_lab_equivalent=False`, with confidence capped at `"moderate"`.
