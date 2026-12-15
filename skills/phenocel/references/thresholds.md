# PhenoCel — Quantitative Thresholds, Tara Semantics & Policy Rules (`v0.2`)

This reference defines the exact operational thresholds and invariants enforced by `phenocel.packs`, `phenocel.functional`, `phenocel.scoring`, `phenocel.predictors`, and `phenocel.mcp`.

---

## 1. The Tara Rule (`not_measured != 0.0`) & Zero Silent Substitution

- **Storage & Math:** Unmeasured gene-perturbation entries in Pack `v2` (`layers/gene_de.npy`) are encoded as IEEE-754 **`NaN`** (`missing_encoding="ieee754_nan_not_measured"`), never `0.0`. Any upstream `±inf` (e.g., `253` `+inf` values in `replogle_rpe1`) is sanitized to `NaN` and recorded in `manifest.json["sanitized_nonfinite_audit"]`.
- **API Serialization:** JSON responses serialize unmeasured values strictly as **`null`** paired with `MeasurementStatus = "not_measured"` (never `0.0` or raw `NaN`).
- **Basal Expression (Mode C):** `basal_expr.npz` stores `basal_mean` (`float16`), `basal_expressed_frac` (`float16`), and `basal_measured_mask` (`bool`), cleanly distinguishing:
  - `basal_status = "measured"`, `basal_mean_expr = 0.0` (e.g., `EGFR` measured as unexpressed in `K562`), vs.
  - `basal_status = "not_measured"`, `basal_mean_expr = null` (gene absent from the assay).
- **Zero Silent Substitution:** Requesting an unavailable `pack_id`, `cell_line`, or `dose_um` raises `PackNotAvailableError` / `CoverageError` (never silently falls back to another pack, organ, dose, or evidence tier). Always call `list_packs` first.

---

## 2. Experimental Viability Policy (`V2-S3` Legal Decision) & Decoupled Szalai

### 2.1 Experimental Viability (`commercial_safe` vs `academic_nc`)
- **Default `commercial_safe` Experimental Viability:** **`EmeraldBay` 5-day growth/viability (`CC-BY-4.0`)** is PhenoCel's sole default experimental viability source in official `commercial_safe` packs:
  - `emeraldbay/0.2.0`: **`91/91`** rows measured (`experimental_source="emeraldbay_5d"`).
  - `tahoe_100m_full/0.2.0`: **`33/1,137`** rows measured (`11/379` drugs × `3` doses matched by closest dose without multi-dose pooling); the remaining **`1,104/1,137`** rows are strictly **`viability_status="not_measured"`** (`viability_score=null`).
- **Broad Institute `DepMap / PRISM Repurposing Public 24Q2` (`V2-S3` Legal Classification):**
  - Under the **Broad Institute DepMap Portal Terms of Use (Last Revised: April 2nd, 2026)**, *Commercial Use* is explicitly prohibited and a *Continuity of Terms of Use* clause applies (and Figshare record `25917643` returns `license=None`).
  - Therefore, `DepMap / PRISM 24Q2` is strictly classified as **`local_import_only` / `academic_nc`** and is **excluded by default** from all `commercial_safe` packs.
  - Local ingestion via `--include-prism-24q2` strictly requires `--allow-non-commercial` (`PermissionError` otherwise) and automatically downgrades the compiled local pack's `license_tier` to **`"academic_nc"`**.

### 2.2 Decoupled Szalai Stress & Indication Policy
- `szalai_acute_stress_z` and `szalai_prolif_arrest_z` are always reported separately (orthogonal, `r = -0.080` in Gate D2) and standardized strictly within `small_molecule` rows (marked `not_applicable_no_small_molecules` in CRISPRi-only packs):
  - **`> 2.0`:** `severity = "moderate"`
  - **`> 3.0`:** `severity = "high"`
- **Indication Policy (`indication_context`):**
  - **`oncology`:** Pan-cytotoxic antineoplastics are **retained** (`exclude_pan_cytotoxic=False`, `0.0000` recall drop in `V2-Gate-F`) with transparent viability and Szalai alerts.
  - **`non_oncology`:** Pan-cytotoxic confounders are **excluded by default** (`exclude_pan_cytotoxic=True`, reducing Top-20 pan-cytotoxic contamination from `12.86% -> 0.00%` in `V2-Gate-F`).

---

## 3. Calibrated `ConfidenceStatus` & Abstention Thresholds

Every query emits `confidence.status` (`"high" | "moderate" | "low" | "abstain"`) and structured `confidence.reasons`:

| Trigger / Regime | Exact Rule / Threshold | Resulting `ConfidenceStatus` & Behavior |
| :--- | :--- | :--- |
| **Empirical Null Floor (Modes A & B)** | `max_aligned_tau < 80.0` **AND** `min_fdr_bh > 0.25` (or `max_aligned_tau < 80.0` when `fdr_bh` is unavailable; directional post-filter) | **`"abstain"`** (`reason: "below_null_floor"`, `results = []` unless `allow_low_signal=True`). Abstains on `100/100` null noise queries (`V2-Gate-F`). |
| **Offline `pathway_ulm` Query Gate** | Query-side pathway enrichment must have at least one pathway with **BH-FDR `<= 0.05`** | If no query pathway clears `BH-FDR <= 0.05` (or null floor fails), emits **`"abstain"`**. |
| **Fallback Null Ceiling** | Pack lacking empirical null matrix (`catalog_percentile_fallback`) | Confidence capped at **`"low"`** (never `"moderate"` or `"high"`). |
| **Layer 3 Virtual-Cell Ceiling** | Any `evidence_tier == "virtual_cell_gpu"` prediction | Confidence capped at **`"moderate"`** (never `"high"`); `0` valid Stage 1 tokens -> **`"abstain"`** (`"empty_stage1_generation"`). |
| **Mode C Moderated Shrinkage** | Shrinkage $s_0 = \operatorname{median}(\text{RMS}_{\text{off}})$ (`0.0161` Tahoe / `0.0204` K562), minimum effect **`delta_min = 0.05`**, `stage1_sign_guard = no_contradiction` | Emits **`"abstain"`** (`results = []`) on **`"target_unexpressed"`** (`basal_status == "measured"` and `basal_mean_expr == 0.0`), **`"target_not_measured"`**, or **`"low_dynamic_range"`** (`low_dynamic_range_alert=True`, e.g., `GPNMB:up`). Always attaches `mrna_vs_enzymatic_notice`. |

---

## 4. Multi-Line Consensus, Promiscuity & Scaffold Collapse

- **Multi-Line Consensus (`consensus.py`):** Per-line scores across `CellLineStatsLayer` (`G_sub` = `3,000` Tahoe / `5,000` EmeraldBay) are aggregated via **Tukey's Trimean** $\frac{Q_1 + 2 Q_2 + Q_3}{4}$ shrunk by $\frac{L_k}{L_k + 3}$, where $L_k = \text{n\_lines\_measured}$.
- **Overlap Guard:** Multi-line consensus requires **`>= 15%`** query gene overlap with `G_sub`; otherwise reports unmeasured/insufficient overlap cleanly without pan-line silent substitution when explicit `cell_lines` were requested.
- **Promiscuity Alert:** Flagged when empirical `promiscuity_score >= 0.15` (fraction of null catalog queries exceeding `theta95`).
- **Scaffold / MoA Collapse:** Optional `collapse_by="scaffold"` (RDKit `murcko_scaffold` / `scaffold_cluster_id`) or `collapse_by="moa"` retains the top representative per cluster and reports `cluster_size` to prevent analog series from saturating Top-K.

---

## 5. Hardened MCP v2 Token Budgets & Sandbox Limits

| Guardrail | Enforced Limit |
| :--- | :--- |
| **`simulate_perturbation` payload** | **`<= 4,096` bytes** (`SimulationSummaryResponse` + bounded `artifact_id` handle; raw `19,720 x 3` arrays never serialized to LLM context). |
| **`SessionArtifactStore`** | Bounded LRU cache: **`session_lru_32`** (max `32` in-session artifacts). |
| **Query result caps** | **`top_k <= 100`**, **`max_matched_genes <= 100`**, **`not_measured_genes` preview `<= 200`**. |
| **`ProvenanceBlockV2`** | Emitted **once at response root** (zero per-row duplication). |
| **`export_report` sandbox** | Writes strictly inside **`PHENOCEL_REPORT_DIR`** (default `~/.cache/phenocel/reports/`); `filename_slug` validated against `^[a-zA-Z0-9._-]{1,80}\.html$` + `Path.resolve().is_relative_to(sandbox_root)` (zero `..`, symlinks, or arbitrary absolute paths). |
| **Non-blocking I/O** | All pack loading, `.h5ad` parsing, and NumPy scoring execute via `await asyncio.to_thread(...)`. |
| **Air-gapped default** | `enrichment_provider="offline"` (`0` outbound sockets unless explicitly opted in). |
