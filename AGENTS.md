# PhenoCel — Project Agent Rules & Engineering Contract (`v0.2`)

> Single source of truth for all coding harnesses (**T3 Code**, **Antigravity**, **Claude Code**, **Codex**, **Cursor**). Provider-specific files (such as `CLAUDE.md`) reference this file rather than duplicating rules.

## 1. Role & Scope

You are working on **PhenoCel**, an Apache 2.0 open-source, **Experimental-First, Virtual-Cell-Extended**, Zero-GPU, local/private, commercially clean, and model-agnostic inverse pharmacotranscriptomics engine, Python SDK, CLI, and MCP server (`v0.2` architecture; `v0.1.0` public baseline frozen at git tag `v0.1.0` / `acd7ff3`).

**Decision Filter (Apply to Every Technical Choice):** *"Does this genuinely improve the biological decisions a scientist or agent can make — or only a technical/aesthetic metric?"*

## 2. Source of Truth (Read First)

Before planning or modifying any file, read the relevant project documentation in `docs/`:

- `docs/DESIGN_DECISIONS_v0.2.md` — Audited `ADR-001`–`ADR-008` tying every `v0.2` architectural pivot 1:1 to empirical Gates `A–E` (`WHY WE PIVOTED`).
- `docs/FUNCTIONAL_SPEC.md` — Product vision, personas, screening modes A/B/C, `pack build`/`pack import`, SDK/CLI/MCP/`SKILL.md` contracts, composable `BioMCP` + `AlphaFold Kinome` recipes, and mandatory guardrails (`WHAT` & `WHY`).
- `docs/ARCHITECTURE.md` — Pack `v2` format (`mmap` + Parquet), module DAG boundaries, Pydantic v2 schemas (`EvidenceTier`, `LicenseTier`, `ConfidenceStatus`, `not_measured`), hardened MCP v2, `Agent Plugins 1.0`, Layer 3 `PerturbationPredictor` plugin isolation, and `frozen-v0.1` `app/` boundary (`HOW`).
- `docs/SCIENTIFIC_METHODOLOGY.md` — Full-genome experimental DE foundations, **Tara `not_measured != 0.0` math**, quantitative weighted scoring + multi-line consensus + BH-FDR, offline pure-NumPy functional space (`ULM`/`WMean`), experimental viability + indication-aware Szalai, moderated Mode C, calibrated abstention, preserved Layer 3 `google/cellgemma-e4b` contract, and modern 2026 validation benchmarks (`SCIENCE & MATH`).
- `docs/DEVELOPMENT_PLAN.md` — Atomic execution plan for `v0.2.0` (`V2-S0`–`V2-S8`), Empirical Decision Gates (`V2-Gate-B3`, `V2-Gate-F`, `V2-Gate-H`, `V3-Gate-G`), CI biological sanity gates, and scoped `v0.3.0` / `v0.4–v1.0` roadmap (`WHEN & GATES`).
- `docs/SESSION_LOG.md` — Live verified state, closed Gates `1–6` and `A–E`, active `v0.2` gates, and session handoff notes (`LIVE STATE`; `v0.1` full archive in `docs/archive/`).

## 3. Workflow Contract (Provider-Agnostic Architect ↔ Executor Loop)

1. **One Atomic Session per Thread:** Work strictly inside one atomic session (`V2-S0`–`V2-S8`) per thread. Never implement features belonging to future sessions or add unapproved Python dependencies.
2. **Plan-First Gate (Mandatory for Executors):** NEVER create or edit source files until an **Implementation Plan** (exact files, verified APIs/versions in the local `uv` environment, schemas/contracts touched, verification commands) has been presented and explicitly approved by the user / Architect thread.
3. **No `git commit` or `git push` by Default:** Leave changes staged or unstaged in the working tree so Alejandro can inspect `git diff --stat --ignore-cr-at-eol` and commit cleanly himself.
4. **Repository, Public-Face & OS Hygiene:** This repository is public (Apache 2.0) — never commit secrets, private tokens, or unverified third-party data. Do **not** alter `v0.1.0` public release docs (`README.md`, `docs/BENCHMARKS.md`, `docs/MCP_AND_AGENTS.md`, `CHANGELOG.md`, `CITATION.cff`) until `V2-S8` when `v0.2.0` exists in verified code/benchmarks. Leave `app/` untouched (`frozen-v0.1`). On Windows/PowerShell, preserve LF line endings per `.gitattributes` (`git config core.autocrlf input`) and ensure verification commands run cleanly on Windows PowerShell.
5. **Nothing Important Stays Only in Chat:** Contract changes go to `docs/ARCHITECTURE.md`; scope/order changes go to `docs/DEVELOPMENT_PLAN.md`; ADRs go to `docs/DESIGN_DECISIONS_v0.2.md`; measured gate numbers, decisions, and follow-ups go to `docs/SESSION_LOG.md`.

## 4. Non-Negotiable Engineering & Scientific Invariants (`v0.2`)

1. **Zero-PyTorch Core & Operational Sweet Spots (Zero Vector-DBs, Zero `duckdb`):**
   - Core `src/phenocel/` MUST NOT import `torch`, `transformers`, `duckdb`, `scanpy`, `anndata`, or `pandas` at module top level.
   - Never add Docker, Qdrant, Milvus, or external vector DB dependencies. Operate on modular on-disk packs (`100–600 MB` each) via `numpy.memmap` (`float16`/`float32`) + `pyarrow` Parquet in `<1 s` standard / `2–10 s` deep CPU queries on a 16 GB laptop (no artificial `<10 ms` or `<150 MB` dogma that sacrifices full-genome biology).
   - `torch`/`transformers` are strictly isolated behind lazy imports inside optional Layer 3 predictor plugins (`[inference-local]`); `h5py` is lazy/optional (`[io]`).
2. **Explicit 3-Tier Evidence & Strict 3-Tier Licensing:**
   - Every pack, candidate, and response MUST declare `EvidenceTier` (`experimental_direct` | `statistical_transfer_cpu` | `virtual_cell_gpu`). Never silently blend experimental and virtual-cell profiles without explicit tier tagging.
   - Every pack MUST declare `LicenseTier` (`commercial_safe` | `local_import_only` | `academic_nc`), `upstream_license`, and `attribution` (audited against upstream, not only HF derived cards).
   - Default downloads and core packs MUST be strictly **`commercial_safe`** (`CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`, Public Domain — **never** include `Parse 10M PBMC` [`CC-BY-NC-4.0`], `Broad Hub 20200324` [`Non-Commercial/RUO`], `STATE`, `AlphaFold Kinome` [`CC BY-NC 4.0`], or `ChEMBL` [`CC-BY-SA-3.0`] dumps in `commercial_safe` packs). `LINCS L1000` is strictly `local_import_only` (`phenocel pack import lincs`); `academic_nc` requires explicit `--allow-non-commercial`.
3. **The Tara Rule (`not_measured` ≠ `0.0`) & No Silent Dataset Substitution:**
   - **Never conflate `'not_measured'` (`NaN` / masked / `None`) with measured `0.0` (no biological change)** across pack storage, scoring intersections, multi-line consensus (`n_lines_measured` vs `n_lines_supporting`), Mode C basal expression, or viability lookups.
   - Always expose `list_packs` with real coverage/licensing, and **never silently substitute** one pack, organ, dose, or evidence tier for another when requested coverage is absent.
4. **Scientific Rigor, Calibration & Honest Abstention:**
   - Never calibrate $\tau$-scores against synthetic random gene permutations; always calibrate against real empirical mono-modality/same-context catalog backgrounds, complemented by empirical BH-FDR and optional Murcko/MoA scaffold collapsing.
   - Never report global absolute-expression Pearson as a primary quantization or perturbation metric; always report **PDS**, **DES / $\Delta$-Pearson & $\Delta$-Spearman on LFC/residual**, and **Top-50 Jaccard/RBO**.
   - Mode C MUST enforce shrinkage $s_0 = \operatorname{median}(\text{RMS}_{\text{off}})$, `delta_min`, sign guard (when Stage 1 applies), embedded basal `float16` (`not_measured` vs `0.0`), and the explicit disclosure *«mRNA knockdown ≠ TKI enzymatic inhibition»*.
   - Viability/cytotoxicity MUST surface real experimental viability (`EmeraldBay` 5d / `DepMap PRISM` when measured) alongside decoupled Szalai (`acute_stress_z`, `prolif_arrest_z`) under explicit indication policy (`oncology` vs `non_oncology`) — never silently drop cytotoxic anti-neoplastics in oncology.
   - Every query MUST emit calibrated `ConfidenceStatus` (`high` | `moderate` | `low` | `abstain`) with structured reasons (`Abstain / Low Signal`) — never return `tau = ±100` on noise or empty dynamic range.
   - Every user-facing output MUST include a root `ProvenanceBlock`, `EvidenceTier`, `LicenseTier`, `ToxicityAlert`/viability metadata, promiscuity metadata, and a Research-Use-Only notice.
5. **Air-Gapped Privacy by Default & Hardened Token-Safe MCP:**
   - Zero silent outbound HTTP calls by default (`enrichment_provider="offline"` using `phenocel.functional` pure-NumPy `ULM`/`WMean`); Enrichr, g:Profiler, and Europe PMC are strictly opt-in.
   - MCP `simulate_perturbation` MUST return compact summaries + bounded `artifact_id` handles (never dump raw `19,720 × 3` arrays); `export_report` MUST accept handles and write strictly inside a sandboxed report directory (zero path traversal); `ProvenanceBlock` appears once at response root; blocking I/O runs via `asyncio.to_thread`; `explain_match` runs in $O(1)$ for Modes A, B, and C.
   - Keep `phenocel.enrichment` thin and composable with **BioMCP**, **Biomni/ToolUniverse**, and the external opt-in **`AlphaFold Kinome`** Ser/Thr kinase chaining recipe (via bundled `UniProt` IDs, strictly warning: Ser/Thr-only [0 tyrosine kinases] and external `CC BY-NC 4.0`).
6. **Isolated Layer 3 `google/cellgemma-e4b` Contract:**
   - Inside `src/phenocel/predictors/cellgemma/`, strictly preserve `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` (`add_special_tokens=False`, verbatim preamble, no system/chat/`<|think|>`, `kg_sentences.json`), pure-NumPy Stage 2 `ExpressionDecoder` (`12.1 KB`, `<1e-5` parity), K562→Tahoe UMI renormalization (`12142.0 -> 1543.0`), and `BNB_SKIP_MODULES` (including `"lm_head"` + `85` PLE linears in `bf16`).
7. **Respect Empirical Decision Gates:**
   - Do not hardcode empirical choices belonging to open gates (`V2-Gate-B3`, `V2-Gate-F`, `V2-Gate-H`, `V3-Gate-G`) until measured and recorded in `docs/SESSION_LOG.md`.

## 5. Strict Module Dependency Boundaries (DAG — `v0.2`)

- `phenocel.schemas` imports nothing internal.
- `phenocel.ids` imports only `schemas`.
- `phenocel.packs` imports only `schemas`, `ids` (never `io`, `functional`, `scoring`, `predictors`, or `mcp`; `PackBuilder` accepts normalized DE tables passed from `io` via `sdk` and exposes injectable `Protocol`/callable hooks for optional derived layers).
- `phenocel.io` imports only `schemas`, `ids` (lazy `h5py` only).
- `phenocel.functional` imports only `schemas` (`numpy`, `scipy`).
- `phenocel.scoring` imports only `schemas`, `functional` (`numpy`, `scipy`; structural `Protocol`s for packs).
- `phenocel.predictors` imports only `schemas` (lazy `torch`/`transformers` strictly inside `predictors/cellgemma/local_hf.py`).
- `phenocel.enrichment` and `phenocel.reports` import only `schemas` (never `predictors`, `scoring`, or `torch`; `reports` never performs network I/O).
- `phenocel.sdk` assembles `schemas`, `ids`, `packs`, `io`, `functional`, `scoring`, `predictors`, `enrichment`, `reports` (never imports `fastmcp` or `typer`).
- Only `phenocel.mcp` and `phenocel.cli` add transport/CLI layers on top of `sdk`/core services.
- `app/` is **`frozen-v0.1`** and never imported by `src/phenocel/`.

## 6. Specialist Subagents & Reusable Skills

### Specialist Roster (`.agents/plugins/phenocel-team/agents/` & `.claude/agents/`)
Route implementation and audit work by exclusive module ownership:
- `phenocel-bio-math` — `src/phenocel/packs/`, `src/phenocel/functional/`, `src/phenocel/scoring/`, ETL/benchmark scripts (`V2-Gate-F`, `V3-Gate-G`, full-genome Tahoe/Replogle/EmeraldBay, `pack build`, `pack import lincs`, biological sanity tests).
- `phenocel-inference-gpu` — `src/phenocel/predictors/` (model-agnostic protocol + `cellgemma/` plugin, `v0.3` `rhaister/` slot), Modal GPU scripts, `V2-Gate-B3` (`COMPOUND_001`) and Layer 3 Gates (`1/3/5/B/C`).
- `phenocel-mcp-platform` — `pyproject.toml`, `schemas.py`, `src/phenocel/ids/`, `src/phenocel/io/`, `src/phenocel/sdk.py`, `src/phenocel/enrichment/`, `src/phenocel/mcp/`, `cli.py`, `skills/phenocel/` (`Agent Plugins 1.0`), GitHub Actions CI, `V2-Gate-H`.
- `phenocel-viz-docs` — `src/phenocel/reports/` (compact modular HTML ~500 LOC), user-facing `SKILL.md` guides/recipes (BioMCP + AlphaFold Kinome), public docs refresh at `V2-S8` (`app/` remains `frozen-v0.1`).
- `phenocel-scientific-reviewer` — Strictly read-only independent "Reviewer #2" auditing scientific rigor, Tara `not_measured != 0.0` integrity, 3-tier licensing, MCP security/token budgets, DAG boundaries, biological sanity gates, and anti-hype claims at every session close.

### Operational Skills (`.agents/skills/` & `.claude/skills/`)
Load on demand according to the task:
- `phenocel-architect` — For **Architect threads** (preparing `V2-S0`–`V2-S8` prompts, auditing Implementation Plans, auditing Closing Reports & `git diff`, maintaining real-world traps).
- `phenocel-executor` — For **Executor threads** (Plan-First delivery, specialist delegation, Reviewer #2 gate, `SESSION_LOG.md` update, structured Closing Report).
- `cellgemma-contract-check` — Verification runbook scoped to **Layer 3 `CellGemma` plugin** (`V2-Gate-B3`, prompt contract, pure-NumPy Stage 2 parity, UMI renorm, quantization metrics).
- `modal-batch-ops` — Safe, cost-controlled Modal GPU runbook for **Layer 3 GPU workloads** (`V2-Gate-B3`, optional live endpoints, Volume caching, budget caps).
- `scientific-release-gate` — Pre-release audit for `v0.2.0` (`V2-Gate-H`): 3-tier licensing + `THIRD_PARTY_LICENSES.md`, Tara rule, MCP security/token audit, `Agent Plugins 1.0`, Zero-PyTorch wheel test, HF Datasets SHA-256 & LF hygiene.

## 7. Verification Before Closing Any Session or Phase

Before marking any session (`V2-S0`–`V2-S8`) complete:
1. Run `uv run pytest`, `uv run ruff check src/ scripts/ tests/`, and `uv run mypy src/` (plus biological sanity gates once added in `V2-S4`).
2. Verify that `python -c "import sys, phenocel; assert 'torch' not in sys.modules and 'duckdb' not in sys.modules"` succeeds cleanly in a Zero-GPU environment.
3. Run an independent audit via `phenocel-scientific-reviewer` on the session's changes and resolve all `BLOCK` findings.
4. Update `docs/SESSION_LOG.md` with files changed, verified commands, and exact measured numbers for any Empirical Decision Gate closed before handing off to the next session.
