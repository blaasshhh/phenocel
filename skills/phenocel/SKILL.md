---
name: phenocel
version: 0.2.0
license: Apache-2.0
description: "Experimental-First, Virtual-Cell-Extended, Zero-GPU, air-gapped, commercially clean inverse pharmacotranscriptomics skill for BioAI agents (Claude Code, Cursor, T3 Code, Antigravity, Biomni, ToolUniverse) over hardened MCP v2 and CLI."
---

# PhenoCel Agent Skill (`v0.2.0`)

**PhenoCel** is an Apache 2.0, **Experimental-First, Virtual-Cell-Extended**, Zero-GPU, air-gapped inverse pharmacotranscriptomics engine. It prioritizes compounds and genetic phenocopies from full-genome experimental perturbation packs (`tahoe_100m_full`, `replogle_k562`, `replogle_rpe1`, `emeraldbay`, local `pack import lincs`, or private `pack build`) with optional Layer 3 virtual-cell simulation (`google/cellgemma-e4b`).

> **Research-Use-Only (RUO):** PhenoCel is for preclinical and basic research hypothesis prioritization only. It is not for clinical diagnosis or patient treatment decisions; all candidates require wet-lab validation.

---

## 1. Hard Decision Rules (Non-Negotiable)

1. **Always call `list_packs` first:** Inspect installed packs, `evidence_tier`, `license_tier`, `doses_um`, `cell_lines`, and `n_genes` before running any query. **Never silently substitute** one pack, cell line, organ, dose, or evidence tier for another.
2. **Respect the Tara Rule (`not_measured != 0.0`):** Treat `null` / `NaN` / `measurement_status == "not_measured"` strictly as unmeasured data—never impute `0.0` and never interpret missing viability or basal expression as zero biological effect.
3. **Obey `ConfidenceStatus == "abstain"`:** If `confidence.status == "abstain"`, **STOP immediately**, report the structured `confidence.reasons` (e.g., `below_null_floor`, `low_dynamic_range`, `target_unexpressed`, `low_gene_overlap`), and **never invent or force candidates**.
4. **Enforce indication policy (`indication_context`):** Always specify `"oncology"` or `"non_oncology"` explicitly. In `oncology`, pan-cytotoxic antineoplastics are retained with transparent viability and Szalai stress alerts; in `non_oncology`, pan-cytotoxic confounders are filtered by default.
5. **Mode C mechanistic disclosure (`mRNA != TKI`):** Single-gene mRNA knockdown is **not** equivalent to direct enzymatic kinase inhibition (e.g., EGFR TKIs). For enzymatic inhibitors, prefer Mode A (`search_phenocopies`) or Mode B (`reverse_disease_signature`) on downstream pathway signatures.
6. **Air-gapped privacy by default:** Keep `enrichment_provider="offline"` (pure-NumPy `ULM`/`WMean` on `commercial_safe` Hallmark/PROGENy/Reactome/WikiPathways/zero-taint TF regulons). Only enable external enrichment (`enrichr`, `gprofiler`, `europepmc`) on explicit user opt-in with a privacy notice.
7. **Token-safe handles & report sandbox:** `simulate_perturbation` returns a compact `SimulationSummaryResponse` (`<= 4 KB`) plus a bounded `artifact_id` handle—never request or dump raw `19,720 x 3` arrays into chat context. Pass `artifact_id` and a safe `filename_slug` (`^[a-zA-Z0-9._-]{1,80}\.html$`) to `export_report`, which writes strictly inside `PHENOCEL_REPORT_DIR` (zero path traversal).
8. **3-Tier License hygiene:** Default operations use strictly `commercial_safe` packs (`allow_non_commercial=False`). Never invoke `academic_nc` packs or external `CC BY-NC 4.0` tools (such as `AlphaFold Kinome`) without explicit user opt-in and non-commercial disclosure.

---

## 2. Hardened MCP v2 Tools & CLI Quick Reference

### 7 MCP v2 Tools (`phenocel-mcp --transport stdio`)

| MCP Tool | Purpose | Key Guardrails |
| :--- | :--- | :--- |
| `list_packs` | Inventory local/remote packs with `evidence_tier`, `license_tier`, coverage, SHA-256 | Call first; zero silent substitution |
| `search_phenocopies` | Mode A (`Gene/Perturbation -> Drug`, `tau > 0`) | Tara masked intersection, multi-line consensus, BH-FDR, optional scaffold/MoA collapse |
| `reverse_disease_signature` | Mode B (`Disease -> Drug`, `tau < 0`) | Quantitative weighted scoring + offline `pathway_ulm`, explicit `indication_context` |
| `find_target_modulators` | Mode C (`Target Gene up/down`) | Moderated `s0`/`delta_min`, Tara basal check, `mRNA != TKI` notice, `abstain` on inert range |
| `explain_match` | $O(1)$ deep explanation for Modes A, B, or C | `enrichment_provider="offline"` default; reports pathways, viability, Szalai, leading-edge genes |
| `simulate_perturbation` | Opt-in Layer 3 GPU simulation (`virtual_cell_gpu`) | Compact `<= 4 KB` summary + `artifact_id` handle; `zero_shot_OOD`, `wet_lab_equivalent=False` |
| `export_report` | Self-contained HTML report from `artifact_id` | Sandboxed strictly to `PHENOCEL_REPORT_DIR` via `filename_slug` |

### Equivalent CLI (`phenocel`)

```bash
# Pack management (commercial_safe default)
phenocel pack list --json
phenocel pack pull tahoe_100m_full
phenocel pack build my_deseq2.csv --pack-id internal_screen
phenocel pack import lincs --accession GSE92742  # or --matrix <gctx> --gene-info <file> --sig-info <file>

# Screening Modes A / B / C, O(1) Explain, Layer 3 Simulate, Report, MCP
phenocel search --pack tahoe_100m_full --query-pack replogle_k562 --gene MTOR --json
phenocel reverse --pack tahoe_100m_full --signature-file deseq2.csv --indication oncology --json
phenocel target --pack tahoe_100m_full --gene GPNMB --direction up --json
phenocel explain --pack tahoe_100m_full --candidate-id <perturbation_id> --signature-file deseq2.csv --json
phenocel simulate --pack tahoe_100m_full --drug-name COMPOUND_001 --smiles "<canonical_smiles>" --concentration-um 0.5 --json
phenocel export-report --input reverse_out.json --output report.html
phenocel serve-mcp --transport stdio
```

---

## 3. Standard Agent Workflow

1. **Discover coverage:** Call `list_packs`. Verify `pack_id`, `evidence_tier`, `license_tier`, `doses_um`, and `cell_lines`.
2. **Run Mode A, B, or C:** Pass explicit `indication_context` (`oncology` or `non_oncology`) and optional `collapse_by="scaffold"` to deduplicate chemical analog series.
3. **Check `confidence`:**
   - If `confidence.status == "abstain"`: stop, report `confidence.reasons`, and suggest valid next steps (e.g., alternative pack, expressed tissue, or `pack import lincs` / `pack build`).
   - Otherwise, inspect `consensus` (`n_lines_supporting / n_lines_measured`), `fdr_bh`, `viability` (`emeraldbay_5d` or `not_measured`), and decoupled Szalai (`szalai_acute_stress_z`, `szalai_prolif_arrest_z`).
4. **Explain top hits ($O(1)$ offline):** Call `explain_match` for top 1–3 candidates to retrieve reversed offline pathways (`ULM`/`WMean`), leading-edge genes, `known_target_uniprot_ids`, `known_target_kinase_families`, `smiles_canonical`, and `inchikey`.
5. **Optional Layer 3 simulation:** Only for novel SMILES or unmeasured doses/combinations, invoke `simulate_perturbation` (tagged `evidence_tier="virtual_cell_gpu"`, `confidence.status` capped at `"moderate"`).
6. **Optional external chaining:**
   - **BioMCP (`biomcp-python==0.7.3`):** Always call `biomcp:think` first, then chain `drug_getter`, `trial_searcher`, `openfda_approval_searcher`, and `article_searcher` using PhenoCel's canonical drug names, `InChIKey`, and `HGNC`/`UniProt` targets.
   - **AlphaFold Kinome (Opt-in `CC BY-NC 4.0`, Ser/Thr-only):** Check `known_target_kinase_families` / `is_alphafold_kinome_ser_thr_eligible` first; never query AFK for tyrosine kinases or commercial workflows without licensing.
7. **Export dossier:** Call `export_report(artifact_id=..., filename_slug="...")` to produce an offline, XSS-safe HTML summary.

---

## 4. Reference Documents

- [`DECLARED-USE-CASE.md`](./DECLARED-USE-CASE.md) — Exact scope, 3-tier evidence and licensing boundaries, and explicit non-goals.
- [`backtests.md`](./backtests.md) — Verified metrics traced 1:1 to `benchmarks/results_v0.2.json` and closed gate artifacts (`V2-Gate-F`, `V2-Gate-B3`, Gates `A–E`, Gate `5`, `v0.1`) with symmetric anti-hype comparisons.
- [`references/honest-limits.md`](./references/honest-limits.md) — Known biological, dataset, and virtual-cell failure modes.
- [`references/thresholds.md`](./references/thresholds.md) — Tara rule, viability policy (`EmeraldBay` default vs `DepMap PRISM 24Q2` `academic_nc`), Szalai cutoffs, abstention rules, and MCP budgets.
- [`references/alphafold-kinome-recipe.md`](./references/alphafold-kinome-recipe.md) — Bidirectional `UniProt` chaining recipe (`AlphaFold Kinome` ↔ `PhenoCel` ↔ `BioMCP`) with strict Ser/Thr-only and `CC BY-NC 4.0` guardrails.
- [`sample/ground-truth.yaml`](./sample/ground-truth.yaml) — Machine-parseable verification cases for Tara, abstention, positive controls, viability policy, AFK guardrails, and licensing.
