# PhenoCel — Project Agent Rules & Engineering Contract

> Single source of truth for all coding harnesses (**T3 Code**, **Antigravity**, **Claude Code**, **Codex**, **Cursor**). Provider-specific files (such as `CLAUDE.md`) reference this file rather than duplicating rules.

## 1. Role & Scope

You are working on **PhenoCel**, an Apache 2.0 open-source, Zero-GPU First inverse pharmacotranscriptomics engine and MCP server built on `google/cellgemma-e4b`.

## 2. Source of Truth (Read First)

Before planning or modifying any file, read the relevant project documentation in `docs/`:

- `docs/FUNCTIONAL_SPEC.md` — Product vision, personas, the 3 core screening modes (A/B/C), CLI/MCP UX contracts, and mandatory scientific guardrails (`WHAT` & `WHY`).
- `docs/ARCHITECTURE.md` — System topology, module DAG boundaries, Pydantic schemas, storage formats, Zero-GPU First design, and Modal infrastructure (`HOW`).
- `docs/SCIENTIFIC_METHODOLOGY.md` — Verified `google/cellgemma-e4b` prompt & Stage 2 `ExpressionDecoder` contract, lineage alignment (`tahoe_solid` & `k562_aligned`), dual-space `XSum`/`XCos`/$\tau$ math, Szalai cytotoxicity guardrail, and 2026 validation benchmarks (`SCIENCE & MATH`).
- `docs/DEVELOPMENT_PLAN.md` — Phased 5-day execution plan, 11 atomic sessions (`S1A`–`S5B`), Definition of Done (DoD), and the 6 Empirical Decision Gates (`WHEN & GATES`).
- `docs/SESSION_LOG.md` — Verified state from prior sessions, closed Empirical Decision Gates with measured numbers, and handoff notes (`LIVE STATE`).

## 3. Workflow Contract (Provider-Agnostic Architect ↔ Executor Loop)

1. **One Atomic Session per Thread:** Work strictly inside one atomic session (`S1A`–`S5B`) per thread. Never implement features belonging to future sessions or add unapproved Python dependencies.
2. **Plan-First Gate (Mandatory for Executors):** NEVER create or edit source files until an **Implementation Plan** (exact files, verified APIs/versions in the local `uv` environment, schemas/contracts touched, verification commands) has been presented and explicitly approved by the user / Architect thread.
3. **No `git commit` or `git push` by Default:** Leave changes staged or unstaged in the working tree so Alejandro can inspect `git diff --stat --ignore-cr-at-eol` and commit cleanly himself.
4. **Repository & OS Hygiene:** This repository is public (Apache 2.0) — never commit secrets, private tokens, or unverified third-party data. On Windows/PowerShell, preserve LF line endings per `.gitattributes` (`git config core.autocrlf input`) and ensure verification commands run cleanly on Windows PowerShell.
5. **Nothing Important Stays Only in Chat:** Contract changes go to `docs/ARCHITECTURE.md`; scope/order changes go to `docs/DEVELOPMENT_PLAN.md`; measured gate numbers, decisions, and follow-ups go to `docs/SESSION_LOG.md`.

## 4. Non-Negotiable Engineering & Scientific Invariants

1. **Zero-PyTorch Core (`Zero-GPU First`):**
   - Core `src/phenocel/` MUST NOT import `torch` or `transformers` at module top level.
   - Stage 2 `ExpressionDecoder` (`decoders/<dataset>/model.safetensors`, 12.1 KB) MUST execute in pure NumPy via `safetensors.numpy`, verified to `<1e-5` parity against the official PyTorch formula.
   - `torch`/`transformers` are strictly isolated behind lazy imports inside `LocalTransformersBackend` (optional extra `[inference-local]`).
2. **Zero Vector-DB Infrastructure:**
   - Never add Docker, Qdrant, Milvus, or external vector DB dependencies. All index math runs in-memory via NumPy/SciPy over Parquet + CSR `.npz` + `float16` `.npy` (<150 MB RAM, <10 ms search).
3. **Strict `google/cellgemma-e4b` Prompt Contract:**
   - Never add system prompts, conversational turns, or `<|think|>` tokens.
   - Always use `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` with `add_special_tokens=False`, exact verbatim preamble, `kg_sentences.json` for CRISPR/cytokines, and `Drug name / Drug SMILES / Concentration` for small molecules.
4. **Scientific Rigor & Mandatory Guardrails:**
   - Never compare raw K562 CRISPRi against `tahoe_solid` (lineage mismatch) or raw Stage 2 LFCs across decoders without renormalization/robust Z-scoring.
   - Never calibrate $\tau$-scores against synthetic random noise; always calibrate against the real empirical `drug × drug` catalog matrix.
   - Never report global absolute-expression Pearson as a primary quantization/perturbation metric; always report **PDS**, **DES / delta-Pearson & delta-Spearman on LFC**, and **Stage 1 Top-50 Jaccard/RBO**.
   - Every user-facing output (Python, CLI, MCP, HTML) MUST include a complete `ProvenanceBlock`, `ToxicityAlert` (`viability_stress_score`), promiscuity metadata, and a Research-Use-Only notice.
5. **Respect Empirical Decision Gates:**
   - Do not hardcode empirical choices belonging to Gates 1–6 in `docs/DEVELOPMENT_PLAN.md` (Modal serving engine, `0.5 uM` vs `1.0 uM`, `n_repeats`, `max_new_tokens`, 4-bit vs 8-bit recommendation) until the corresponding pilot/benchmark has been run and recorded.
6. **Composable MCP Discipline:**
   - Keep `phenocel.enrichment` thin and zero-API-key (`Enrichr`/`g:Profiler`, `Europe PMC`, local Broad Hub). Do not reimplement BioMCP or Biomni gateways.

## 5. Strict Module Dependency Boundaries (DAG)

- `phenocel.schemas` imports nothing internal.
- `phenocel.scoring` imports only `schemas` (`numpy`, `scipy`).
- `phenocel.index` imports only `schemas` (never `inference` or `mcp`).
- `phenocel.enrichment` and `phenocel.reports` import only `schemas` (never `inference` or `torch`).
- Only `phenocel.mcp` and `phenocel.cli` assemble all layers.

## 6. Specialist Subagents & Reusable Skills

### Specialist Roster (`.agents/plugins/phenocel-team/agents/` & `.claude/agents/`)
Route implementation and audit work by exclusive module ownership:
- `phenocel-inference-gpu` — `src/phenocel/inference/`, Modal scripts (`smoke_test_modal.py`, `build_index_modal.py`, `serve_modal_endpoint.py`, `benchmark_quantization.py`), Gates 1/3/5.
- `phenocel-bio-math` — `src/phenocel/index/`, `src/phenocel/scoring/`, `curate_catalogs.py`, `run_benchmarks.py`, Gates 2/4.
- `phenocel-mcp-platform` — `pyproject.toml`, `schemas.py`, `src/phenocel/enrichment/`, `src/phenocel/mcp/`, `cli.py`, Gate 6.
- `phenocel-viz-docs` — `src/phenocel/reports/`, `app/`, `README.md`.
- `phenocel-scientific-reviewer` — Strictly read-only independent "Reviewer #2" auditing scientific rigor, contracts, DAG boundaries, and benchmark evidence at every gate/session close.

### Operational Skills (`.agents/skills/` & `.claude/skills/`)
Load on demand according to the task:
- `phenocel-architect` — For **Architect threads** (preparing session prompts, auditing Implementation Plans, auditing Closing Reports & `git diff`, maintaining real-world traps).
- `phenocel-executor` — For **Executor threads** (Plan-First delivery, specialist delegation, Reviewer #2 gate, `SESSION_LOG.md` update, structured Closing Report).
- `cellgemma-contract-check` — Step-by-step verification of `google/cellgemma-e4b` prompt, pure-NumPy Stage 2 parity, UMI renormalization, and quantization metrics.
- `modal-batch-ops` — Safe, cost-controlled Modal GPU execution, Volume caching, checkpointing, and Gate 1–5 logging.
- `scientific-release-gate` — Pre-release audit for HF Datasets, HF Spaces, and PyPI (`results_v0.1.json` 1:1 traceability, Zero-PyTorch wheel test, CRLF & license hygiene).

## 7. Verification Before Closing Any Session or Phase

Before marking a session (`S1A`–`S5B`) or phase in `docs/DEVELOPMENT_PLAN.md` complete:
1. Run `uv run pytest`, `uv run ruff check .`, and `uv run mypy src/`.
2. Verify that `python -c "import phenocel"` succeeds cleanly in a Zero-GPU environment without `torch` installed.
3. Run an independent audit via `phenocel-scientific-reviewer` on the session's changes.
4. Update `docs/SESSION_LOG.md` with files changed, verified commands, and exact measured numbers for any Empirical Decision Gate closed before handing off to the next session.
