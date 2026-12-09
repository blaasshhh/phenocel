# PhenoCel MCP Server & Agent Integration Guide (`v0.1`)

> **Research-Use-Only:** PhenoCel outputs are *in silico* computational hypotheses generated from `google/cellgemma-e4b` (~49% biological signal ceiling) and are **not** intended for clinical diagnosis or medical decision-making. Experimental wet-lab validation is required.

This technical reference covers installing and running `phenocel-mcp`, wiring it into agent clients (**Claude Desktop**, **Cursor**, **T3 Code**), composing it with **BioMCP** (`biomcp-python==0.7.3`) and **Biomni / ToolUniverse**, and enabling optional GPU-backed zero-shot forward simulation (`simulate_perturbation`).

---

## 1. Installation, Index Configuration & Transport Modes

### 1.1 Zero-PyTorch Installation

The `[mcp]` extra installs `fastmcp>=2.0`, `uvicorn>=0.30`, and `starlette>=0.37` on top of PhenoCel's 8 lightweight CPU core packages — **no PyTorch, no `transformers`, no CUDA, and no Docker are required**:

```bash
pip install "phenocel[mcp]"
```

Verify local index availability or pre-pull both verified `v0.1` indices (`tahoe_solid` and `k562_aligned`) from Hugging Face Datasets before starting an agent session:

```bash
phenocel index status
phenocel index pull --repo-id blaasshhh/phenocel-indices
```

By default, `v0.1` indices are distributed from Hugging Face Datasets repository **`blaasshhh/phenocel-indices`** and verified against pinned cryptographic SHA-256 manifest trust anchors (`PINNED_MANIFEST_SHA256`) prior to loading.

### 1.2 Transport Modes

`phenocel-mcp` (and the equivalent `phenocel serve-mcp` CLI subcommand) supports both standard MCP transports with verified exact output parity (`benchmarks/s4b_mcp_biomcp_e2e.json`):

```bash
# Default: local stdio transport (for Claude Desktop, Cursor, T3 Code)
phenocel-mcp --transport stdio

# Equivalent via the Typer CLI:
phenocel serve-mcp --transport stdio

# Networked streamable-http transport (ASGI over uvicorn/starlette)
phenocel-mcp --transport streamable-http --host 127.0.0.1 --port 8000 --path /mcp

# Strict offline mode pointing to a pre-fetched local index directory
phenocel-mcp --transport stdio --index-root /path/to/indices --offline
```

Supported CLI options for both `phenocel-mcp` and `phenocel serve-mcp`:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--transport` | `stdio` | MCP transport protocol: `stdio` or `streamable-http`. |
| `--host` | `127.0.0.1` | Bind host when `--transport streamable-http` is selected. |
| `--port` | `8000` | Bind port when `--transport streamable-http` is selected. |
| `--path` | `/mcp` | HTTP endpoint path when `--transport streamable-http` is selected. |
| `--index-root` | *unset* | Override local versioned index root directory (`<root>/v0.1/<context_id>`). |
| `--offline` | `false` | Disable all external network calls (index downloads, Enrichr, g:Profiler, Europe PMC). |
| `--show-banner` | `false` | Print the FastMCP startup banner on `stderr`. |

### 1.3 Environment Variables

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PHENOCEL_INDEX_REPO_ID` | `blaasshhh/phenocel-indices` | Hugging Face Datasets repository used for lazy `v0.1` index downloads. |
| `PHENOCEL_INDEX_ROOT` | `$PHENOCEL_CACHE_DIR/indices` | Local directory storing `<version>/<context_id>/` index artifacts. |
| `PHENOCEL_CACHE_DIR` | `~/.cache/phenocel` | Base local cache root (indices, SQLite enrichment cache, SQLite Stage 1 cache). |
| `PHENOCEL_OFFLINE` | `0` | Set to `1` (`true`/`yes`/`on`) to enforce strictly offline execution (also respects `HF_HUB_OFFLINE=1`). |
| `PHENOCEL_BACKEND` | `null` | Stage 1 forward simulation backend: `null`, `remote_http`, or `local_transformers`. |
| `PHENOCEL_REMOTE_URL` | *unset* | Base URL of a remote Modal Stage 1 HTTP endpoint (auto-selects `remote_http` when `PHENOCEL_BACKEND` is unset). |
| `PHENOCEL_REMOTE_TOKEN` | *unset* | Bearer token sent in `Authorization: Bearer <token>` to the remote Stage 1 endpoint. |
| `PHENOCEL_LOCAL_QUANTIZATION` | `nf4` | Local GPU precision under `local_transformers`: `nf4`, `int8`, or `bf16`. |
| `PHENOCEL_LOCAL_DEVICE` | `cuda:0` | Target CUDA device for `LocalTransformersBackend`. |
| `PHENOCEL_LOCAL_MODEL_PATH` | *unset* | Optional local directory containing `google/cellgemma-e4b` weights. |
| `PHENOCEL_ASSETS_DIR` | `$PHENOCEL_CACHE_DIR/cellgemma_assets` | Local directory for `controls_sample.json` and `decoders/` during forward simulation. |

---

## 2. Ready-to-Paste Client Configurations

Run **BioMCP** (`biomcp-python==0.7.3`) exclusively in its own isolated ephemeral environment via `uvx` — **never** install `biomcp-python` into PhenoCel's core virtual environment so PhenoCel preserves its lean Zero-PyTorch dependency footprint.

### 2.1 Claude Desktop (`claude_desktop_config.json`)

Add both servers to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `%APPDATA%\Claude\claude_desktop_config.json` (Windows):

```json
{
  "mcpServers": {
    "phenocel": {
      "command": "phenocel-mcp",
      "args": ["--transport", "stdio"],
      "env": {
        "PHENOCEL_INDEX_REPO_ID": "blaasshhh/phenocel-indices"
      }
    },
    "biomcp": {
      "command": "uvx",
      "args": ["--from", "biomcp-python==0.7.3", "biomcp", "run"]
    }
  }
}
```

> **Tip:** To enforce strictly offline screening in `phenocel`, add `"PHENOCEL_OFFLINE": "1"` and `"PHENOCEL_INDEX_ROOT": "/path/to/indices"` under `"phenocel"."env"`. To enable remote Modal forward simulation, add `"PHENOCEL_REMOTE_URL"` and `"PHENOCEL_REMOTE_TOKEN"`.

### 2.2 Cursor (`.cursor/mcp.json`)

For local `stdio` operation in a project or user `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "phenocel": {
      "command": "phenocel-mcp",
      "args": ["--transport", "stdio"],
      "env": {
        "PHENOCEL_INDEX_REPO_ID": "blaasshhh/phenocel-indices"
      }
    },
    "biomcp": {
      "command": "uvx",
      "args": ["--from", "biomcp-python==0.7.3", "biomcp", "run"]
    }
  }
}
```

If you prefer running `phenocel-mcp --transport streamable-http --host 127.0.0.1 --port 8000 --path /mcp` as a persistent local service, configure the HTTP endpoint directly in `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "phenocel": {
      "url": "http://127.0.0.1:8000/mcp"
    },
    "biomcp": {
      "command": "uvx",
      "args": ["--from", "biomcp-python==0.7.3", "biomcp", "run"]
    }
  }
}
```

### 2.3 T3 Code

Register `phenocel-mcp` alongside isolated `biomcp` in T3 Code's MCP server configuration:

```json
{
  "mcpServers": {
    "phenocel": {
      "command": "phenocel-mcp",
      "args": ["--transport", "stdio"],
      "env": {
        "PHENOCEL_INDEX_REPO_ID": "blaasshhh/phenocel-indices"
      }
    },
    "biomcp": {
      "command": "uvx",
      "args": ["--from", "biomcp-python==0.7.3", "biomcp", "run"]
    }
  }
}
```

---

## 3. Tool & Resource Contract Reference

All responses are strictly validated frozen Pydantic v2 models (`extra="forbid"`, `allow_inf_nan=False`). Every user-facing tool output includes a complete `provenance` block (`ProvenanceBlock`), Szalai `toxicity_alert` (`viability_stress_score`), `promiscuity_score`, and `research_use_only_notice`. All identifiers are emitted in canonical form — uppercase **HGNC** gene symbols, canonical drug names, canonical **SMILES** (`smiles_canonical`), **InChIKeys** (`inchikey`), and **PMIDs** (`pmid`, populated strictly when Europe PMC `source == "MED"`) — enabling zero-adapter handoffs into BioMCP and Biomni.

### 3.1 Canonical MCP Tools (6)

| Tool | Screening / Workflow Role | Key Inputs | Structured Output | GPU Requirement |
| :--- | :--- | :--- | :--- | :--- |
| `search_phenocopies` | **Mode A** (`CRISPR -> Drug` or `Drug -> Drug` phenocopies/antagonists) | `gene_symbol` *or* `perturbation_id`, `context_id="k562_aligned"`, `direction="mimic"`, `top_k=25`, `rank_metric="stage1_xsum"`, `top_n=150`, `exclude_high_toxicity=False`, `max_promiscuity`, `clinical_phases` | `ScreeningResponse` (`tau > 0` for mimic, `matched_genes_*`, `candidate_diagnostics[*].{smiles_canonical, inchikey}`, `diagnostics`, `provenance`) | None (Zero-GPU CPU, `<15 ms` P50) |
| `reverse_disease_signature` | **Mode B** (`Disease -> Drug` signature reversal) | `up_genes` & `down_genes` *or* `lfc_map`, `context_id="tahoe_solid"`, `direction="reverse"`, `top_k=25`, `rank_metric="stage1_xsum"`, `top_n=150`, `exclude_high_toxicity=False`, `max_promiscuity`, `clinical_phases` | `ScreeningResponse` (`tau < 0` for reversal, `query_coverage`, `undersized_signature`, reversed vs `aggravated_genes_*`, `provenance`) | None (Zero-GPU CPU, `<15 ms` P50) |
| `find_target_modulators` | **Mode C** (specific target gene up/down modulation with off-target $L_2$ control) | `target_genes` (list or `{gene: "up"|"down"}`), `direction="down"`, `context_id="tahoe_solid"`, `top_k=25`, `min_specificity`, `exclude_high_toxicity=False`, `max_promiscuity`, `clinical_phases` | `ScreeningResponse` (`target_specificity_score`, `target_basal_summaries` with soft-clamp guard, `target_details`, `provenance`) | None (Zero-GPU CPU, `<10 ms` P50) |
| `simulate_perturbation` | **On-Demand Forward Simulation** (novel SMILES, CRISPR, cytokine, clinical, or combinatorial) | `spec` (`PerturbationSpec`), `n_repeats=5`, `temperature=0.7`, `max_new_tokens=4096`, `seed`, `use_cache=True`, `domain_status="zero_shot_OOD"`, `search_index=False`, `search_direction="mimic"` | `SimulationResponse` (`prediction` with Stage 1 DEGs + Stage 2 LFC/expr + `toxicity` + `provenance`, optional `search_results`, `cache_hits`/`cache_misses`) | Remote Modal GPU (`PHENOCEL_REMOTE_URL`) or local GPU (`[inference-local]`); raises actionable `ToolError` under `NullBackend` |
| `explain_match` | **Biological Explanation** (leading-edge genes, local Broad Hub, optional cached enrichment & literature) | `candidate_id`, `context_id="tahoe_solid"`, exactly one query source (`gene_symbol`, `perturbation_id`, `up_genes`/`down_genes`, or `lfc_map`), `enrichment_provider="enrichr"|"gprofiler"|"none"`, `include_literature=False`, `literature_page_size=5` | `ExplainMatchResponse` (`leading_edge_*`, `aggravated_genes_*`, `broad_hub_metadata` incl. `smiles_canonical`/`inchikey`, `enrichment`, `literature`, `third_party_privacy_notice`, `provenance`) | None (Zero-GPU CPU; deterministic `status="offline"` when offline) |
| `export_report` | **Self-Contained HTML Dossier** (zero-CDN standalone `.html` with inline SVGs & STRING-db deep links) | `payload` (`ScreeningResponse`, `SimulationResponse`, or `list[MatchResult]`), `output_path`, `title="PhenoCel Screening Report"`, optional `explanation` (`ExplainMatchResponse`) | `ExportReportResponse` (`output_path`, `title`, `n_results`, `context_id`, `provenance_summary`, `warnings`, `research_use_only_notice`) | None (Zero-GPU CPU, 100% Python stdlib) |

### 3.2 Read-Only MCP Resources (4 Static + 1 Template)

Agents should read the guidance resources before interpreting scores or designing multi-MCP workflows.

| URI | Kind | MIME Type | Contents |
| :--- | :--- | :--- | :--- |
| `phenocel://indices/catalog` | Static | `application/json` | Local availability, completeness, file integrity, and pinned SHA-256 trust anchors for `tahoe_solid` and `k562_aligned`. |
| `phenocel://docs/contexts` | Static | `text/markdown` | Lineage contracts (`tahoe_solid` vs `k562_aligned`), `12,142 -> 1,543` UMI renormalization, `17.2x` misalignment collapse, and multi-lineage verification guidance. |
| `phenocel://docs/interpretation-guardrails` | Static | `text/markdown` | `~49%` CellGemma signal ceiling, empirical `tau_score`, Szalai `Z=2.0/3.0` and promiscuity `>= 0.15` thresholds, short-signature asymmetry, Mode C basal-zero soft-clamp, S3C biological domain, and Gate 5 quantization policy. |
| `phenocel://docs/biomcp-recipes` | Static | `text/markdown` | Verified `biomcp-python==0.7.3` tool inventory (`36` tools), `mcpServers` config, and Recipes 1-3 chaining PhenoCel into BioMCP. |
| `phenocel://contexts/{context_id}/metadata` | Template | `application/json` | Detailed manifest metadata for `tahoe_solid` or `k562_aligned`: lineage, UMI scale, decoders, Szalai reference median/scale, and calibrated guardrail thresholds. |

---

## 4. Verified Multi-MCP Composition (`phenocel-mcp` + BioMCP 0.7.3 & Biomni / ToolUniverse)

### 4.1 Scope Boundary (Zero Duplication)

| Responsibility | Owned By |
| :--- | :--- |
| Dual-space calibrated inverse screening (Modes A/B/C, `<15 ms` offline CPU), lineage alignment, Szalai/promiscuity/soft-clamp guardrails, `google/cellgemma-e4b` forward simulation (`zero_shot_OOD`), leading-edge breakdown, thin zero-API-key Enrichr/g:Profiler + Europe PMC context, Broad Hub metadata, self-contained HTML reports | **`phenocel-mcp`** |
| `ClinicalTrials.gov` trials/protocols/outcomes, `ClinVar` / `OncoKB` / `cBioPortal` genomic variants, `MyChem.info` / `MyGene.info` / `MyDisease.info` cross-database resolution, full PubMed / PMC / PubTator3 literature synthesis, OpenFDA approvals/adverse events/labels, NCI trial registries | **`BioMCP` (`biomcp-python==0.7.3`)** |
| Multi-tool autonomous orchestration across wet-lab planning, literature synthesis, structure/docking, and clinical evidence pipelines | **`Biomni` / `ToolUniverse`** |

### 4.2 Verified `biomcp-python==0.7.3` Runtime Notes

Live end-to-end verification (`benchmarks/s4b_mcp_biomcp_e2e.json`, `6` PhenoCel tools + `36` BioMCP tools + `2` BioMCP resources, `6/6` BioMCP steps passed) established four operational details for agents composing both servers:

1. **Mandatory first BioMCP call (`biomcp:think`):** Per `biomcp://instructions.md`, invoke `biomcp:think(thought="...", thoughtNumber=1, totalThoughts=1, nextThoughtNeeded=False)` before calling any BioMCP search or getter tool in a session.
2. **Benign `server/discover` stderr warning (`fastmcp==4.2.6`):** On initial connection, `fastmcp>=4` sends a `server/discover` probe; `biomcp-python==0.7.3` logs a harmless Pydantic validation warning to `stderr` and proceeds normally with all `36` tools operational.
3. **`drug_getter` identifier handoff (`InChIKey` retention):** `biomcp:drug_getter(drug_id_or_name="sirolimus")` resolves DrugBank (`DB00877`), ChEMBL (`CHEMBL413`), PubChem (`5284616`), and ChEBI (`CHEBI:9168`) IDs from MyChem.info, but its Markdown response in `0.7.3` omits the literal `InChIKey` string. Agents should retain PhenoCel's `candidate_diagnostics[*].inchikey` (e.g., `QFJCIRLUMZQUOT-HPLJOQBZSA-N`) as the canonical chemical join key.
4. **Zero-adapter PMID handoff (`source == "MED"`):** PhenoCel populates `literature.hits[*].pmid` strictly when Europe PMC returns `source == "MED"`. Live verification confirmed direct handoff of **`PMID 42909030`** from `phenocel:explain_match` directly into `biomcp:article_getter(pmid="42909030")` (`370.98 ms`) without any adapter or parsing glue.

### 4.3 Verified End-to-End Composition Recipes

#### Recipe 1 — Mode A Cross-Modality CRISPR Phenocopy (`MTOR -> sirolimus`)

1. Read `phenocel://docs/contexts` and `phenocel://docs/interpretation-guardrails`.
2. Call `phenocel:search_phenocopies(gene_symbol="MTOR", context_id="k562_aligned", direction="mimic", exclude_high_toxicity=True, top_k=5)`.
   - Verified `v0.1` top-1 candidate: **`sirolimus`** (`tau_score=+93.10`, `viability_stress_score=-0.68`, `toxicity_alert.severity="none"`, `promiscuity_score=0.0022`, `inchikey="QFJCIRLUMZQUOT-HPLJOQBZSA-N"`).
3. Call `phenocel:explain_match(candidate_id="sirolimus", gene_symbol="MTOR", context_id="k562_aligned", enrichment_provider="enrichr", include_literature=True, literature_page_size=3)` to collect leading-edge genes, enriched pathways, `broad_hub_metadata`, and Europe PMC `MED` PMIDs (live run returned **`PMID 42909030`**).
4. Start BioMCP reasoning with `biomcp:think(...)`, then chain PhenoCel's normalized identifiers directly:
   - `biomcp:gene_getter(gene_id_or_symbol="MTOR")` *(resolved Gene ID `2475`)*
   - `biomcp:drug_getter(drug_id_or_name="sirolimus")` *(resolved `DB00877`, `CHEMBL413`, PubChem `5284616`, `CHEBI:9168`)*
   - `biomcp:variant_searcher(gene="MTOR", include_cbioportal=True, include_oncokb=True, page_size=5)`
   - `biomcp:trial_searcher(conditions=["leukemia"], interventions=["sirolimus"], page_size=3)` *(live run returned `NCT04888741`, `NCT06528301`, `NCT07796620`)*
   - `biomcp:article_getter(pmid="42909030")` *(fallback if no `MED` PMID: `biomcp:article_searcher(chemicals=["sirolimus"], genes=["MTOR"], page_size=3)`)*
5. Export the explained standalone HTML dossier via `phenocel:export_report(..., explanation=<explain_match_payload>)`.

#### Recipe 2 — Mode B Solid-Tumor / Melanoma Signature Reversal (`GSE3189`)

1. Call `phenocel:reverse_disease_signature(up_genes=..., down_genes=..., context_id="tahoe_solid", exclude_high_toxicity=True, max_promiscuity=0.15, clinical_phases=["Launched", "Phase 3"], top_k=5)`.
2. Inspect `diagnostics.query_coverage`, `diagnostics.undersized_signature`, `candidate_diagnostics[*].aggravated_genes_*` (ensuring reversed genes outweigh aggravated genes), and `results[*].toxicity_alert`.
3. Call `phenocel:explain_match(candidate_id=<top_name>, up_genes=..., down_genes=..., context_id="tahoe_solid", enrichment_provider="enrichr", include_literature=True, literature_page_size=3)`.
4. After `biomcp:think(...)`, validate clinical and regulatory context in BioMCP:
   - `biomcp:drug_getter(drug_id_or_name=<top_name>)`
   - `biomcp:trial_searcher(conditions=["melanoma"], interventions=[<top_name>], page_size=5)`
   - `biomcp:openfda_adverse_searcher(drug=<top_name>, limit=5)` and `biomcp:openfda_label_searcher(name=<top_name>, boxed_warning=True, limit=3)`
   - `biomcp:article_getter(pmid=<med_pmid>)` or `biomcp:article_searcher(chemicals=[<top_name>], diseases=["melanoma"], page_size=5)`
5. Cross-check lineage robustness in `k562_aligned` when biologically appropriate, then generate the shareable dossier via `phenocel:export_report`.

#### Recipe 3 — Mode C CAR-T / ADC Surface Antigen Sensitization (`GPNMB` up)

1. Call `phenocel:find_target_modulators(target_genes=["GPNMB"], direction="up", context_id="tahoe_solid", exclude_high_toxicity=True, top_k=5)`.
   - Verified `v0.1` top-1 candidate: **`capecitabine`** (`tau_score=+100.0`, `target_specificity_score=0.7398`, `viability_stress_score=-2.89`, `toxicity_alert.severity="none"`).
2. Always inspect `target_basal_summaries` and `warnings`. Note that in `tahoe_solid`, `GPNMB` has near-zero basal expression in control cells (`0/5` indexed control cells; `n_negative_lfc_rows=0 / 2763`), so `direction="down"` deterministically returns `0` eligible hits with an explicit soft-clamp warning while `direction="up"` identifies selective up-regulators.
3. For novel chemical analogs outside the `v0.1` catalog, invoke `phenocel:simulate_perturbation(spec=..., search_index=True)` and verify `domain_status == "zero_shot_OOD"`.
4. After `biomcp:think(...)`, query BioMCP with HGNC `"GPNMB"` and canonical drug name:
   - `biomcp:gene_getter(gene_id_or_symbol="GPNMB")`
   - `biomcp:openfda_approval_searcher(drug="capecitabine", limit=3)` *(live run returned `12` FDA records including `ANDA211724`)*
   - `biomcp:trial_searcher(interventions=["capecitabine"], other_terms=["GPNMB"], page_size=5)`
5. Export the final report via `phenocel:export_report`.

### 4.4 Composing with Biomni & ToolUniverse

In multi-tool autonomous frameworks such as **Biomni** or **ToolUniverse**, register `phenocel-mcp` (via `stdio` or `streamable-http`) as a fast deterministic pre-screening and virtual-cell simulation node (`<15 ms` offline CPU per Mode A/B/C screen). Use PhenoCel first to narrow thousands of clinical compounds or novel SMILES down to a low-toxicity, low-promiscuity shortlist before dispatching expensive literature synthesis, docking, or clinical-trial agent steps.

---

## 5. Enabling Zero-Shot Forward Simulation (`simulate_perturbation`)

By default, PhenoCel runs with `NullBackend` (Zero-GPU First): all precomputed index screens (Modes A/B/C), `explain_match`, and `export_report` operate offline on CPU, while `simulate_perturbation` returns an actionable `ToolError` explaining how to configure either of the two live Stage 1 backends below. In both options, **Stage 2 `ExpressionDecoder` always runs locally on CPU in pure NumPy**, and repeated prompts are cached locally in SQLite (`InferenceCache`).

### 5.1 Option A — Remote Serverless Modal GPU (Recommended for Laptops & Zero-PyTorch Hosts)

Deploy the verified Gate 1 `vllm==0.34.0` ASGI endpoint (`scripts/serve_modal_endpoint.py`) on Modal (`NVIDIA L40S`, `scaledown_window=60` for zero idle cost, fail-closed Bearer authentication). Your local laptop or MCP host remains 100% Zero-PyTorch.

1. **Ensure model weights exist in Modal Volume `phenocel-hf-cache`** (`/cache/hf/cellgemma-e4b`), if not already populated:
   ```bash
   modal run scripts/smoke_test_modal.py --stage cache
   ```
2. **Create a Modal secret holding your Bearer token** (the endpoint fails closed with HTTP `503` if no token is configured):
   ```bash
   modal secret create phenocel-endpoint-auth PHENOCEL_REMOTE_TOKEN=<strong-random-token>
   ```
3. **Deploy the serverless ASGI endpoint** (exposing `GET /health` and Bearer-protected `POST /v1/generate_stage1`):
   - **macOS / Linux (bash/zsh):**
     ```bash
     export PHENOCEL_MODAL_SECRET_NAME="phenocel-endpoint-auth"
     modal deploy scripts/serve_modal_endpoint.py
     ```
   - **Windows (PowerShell):**
     ```powershell
     $env:PHENOCEL_MODAL_SECRET_NAME = "phenocel-endpoint-auth"
     modal deploy scripts/serve_modal_endpoint.py
     ```
4. **Configure the MCP client or shell** with the deployed Modal endpoint URL and token (setting `PHENOCEL_REMOTE_URL` automatically activates `RemoteHTTPBackend` when `PHENOCEL_BACKEND` is unset):
   ```bash
   export PHENOCEL_REMOTE_URL="https://<your-workspace>--phenocel-live-endpoint-cellgemmaendpoint-asgi-app.modal.run"
   export PHENOCEL_REMOTE_TOKEN="<strong-random-token>"
   ```

### 5.2 Option B — Local GPU (`LocalTransformersBackend`)

Install the optional local GPU extra (`torch>=2.4`, `transformers>=5.18`, `accelerate>=1.0`, `bitsandbytes>=0.45`):

```bash
pip install "phenocel[mcp,inference-local]"
```

Configure the local backend via environment variables:

```bash
export PHENOCEL_BACKEND="local_transformers"
export PHENOCEL_LOCAL_QUANTIZATION="nf4"   # nf4 (default) | int8 | bf16
export PHENOCEL_LOCAL_DEVICE="cuda:0"      # optional
# export PHENOCEL_LOCAL_MODEL_PATH="/path/to/local/cellgemma-e4b"  # optional offline weights
```

#### Gate 5 Verified Local Quantization Policy (`benchmarks/results_v0.1.json`)

In `Gemma4ForCausalLM`, ~19,881 HGNC genes reside in Per-Layer Embedding (PLE) tables (`vocab_size=282240`, `tie_word_embeddings=true`). `LocalTransformersBackend` strictly enforces **`BNB_SKIP_MODULES`** (`lm_head`, `embed_tokens`, `embed_tokens_per_layer`, `per_layer_model_projection`, `per_layer_input_gate`, `per_layer_projection`) so embeddings, the tied `lm_head`, and all **85 PLE linears** remain in `bfloat16`, verified programmatically after model load by `audit_quantized_model()`.

| Precision (`PHENOCEL_LOCAL_QUANTIZATION`) | Model VRAM | Decode Speed vs `bf16` (32-step probe) | `PDS_L1` / `PDS_cos` (% of `bf16` ceiling) | Global `Top-50 RBO_0.9` (% of ceiling) | `k562_crispr` RBO (% of ceiling) / Greedy `ABL1` | Operational Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`nf4`** *(default)* | `9.02 GB` | `1.15x` faster | `99.36%` / `100.45%` | `93.73%` | `71.2%` / `0.254` | Default for local **small-molecule** simulation on 12-16 GB GPUs (`precision_warning` emitted). |
| **`int8`** | `10.78 GB` | `2.88x` slower | `99.51%` / `99.78%` | `99.79%` | `81.6%` / `0.848` | Recommended for **high-fidelity local CRISPRi** simulation on 12-16 GB GPUs (`precision_warning` emitted). |
| **`bf16`** | `14.40 GB` | `1.00x` | `100%` ceiling (`0.9736` / `0.9933`) | `100%` ceiling (`0.4778`) | `100%` ceiling (`0.3709`) / `1.000` | Unquantized reference precision (24 GB+ local GPU or Modal `L40S`). |

### 5.3 Mandatory Provenance Verification for Simulated Outputs

Every response from `simulate_perturbation` sets `prediction.provenance.domain_status == "zero_shot_OOD"` by default and populates `prediction.provenance.precision_warning` whenever quantized (`nf4` or `int8`) inference is used. Agents and analysts must:

- Distinguish `domain_status == "in_distribution"` (catalog lookups) from `domain_status == "zero_shot_OOD"` (novel SMILES, custom doses, unseen combinations).
- Surface `prediction.provenance.precision_warning` and `prediction.toxicity` (`viability_stress_score`, `severity`, `stress_genes_triggered`) whenever reporting simulated profiles.
- Note that when `search_index=True`, the top-level `SimulationResponse` preserves the query's `zero_shot_OOD` provenance while `search_results.provenance` describes the `in_distribution` reference catalog being searched.

---

## 6. Research-Use-Only Notice & Third-Party Privacy Disclosure

- **Research-Use-Only:** All PhenoCel screening, simulation, enrichment, and HTML report outputs carry the verbatim `RESEARCH_USE_ONLY_NOTICE`. `google/cellgemma-e4b` recovers ~49% of attainable biological signal across 32 official splits (~51% unmodeled biology: tissue microenvironment, PK/ADMET, metabolism, binding kinetics). Outputs are strictly for preclinical hypothesis generation and require wet-lab confirmation.
- **Third-Party Enrichment Privacy Notice:** Core screening (`search_phenocopies`, `reverse_disease_signature`, `find_target_modulators`) and `export_report` perform **zero** external API calls once indices are cached locally. Explicitly invoking `explain_match` with `enrichment_provider="enrichr"` or `"gprofiler"`, or `include_literature=True` (`Europe PMC`), transmits queried HGNC gene symbols and/or literature search terms to external public academic services (`THIRD_PARTY_PRIVACY_NOTICE`). In particular, **Enrichr** stores submitted gene lists on its public server (`userListId`/`shortId`).
- **Offline Operation:** When `--offline` or `PHENOCEL_OFFLINE=1` is set, PhenoCel makes zero outbound network requests. All local index queries and HTML exports succeed normally, and `explain_match` returns full leading-edge gene lists and local Broad Hub metadata while deterministically marking external enrichment and literature blocks as `status="offline"`.
