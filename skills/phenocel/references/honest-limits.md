# PhenoCel — Honest Scientific & Operational Limits (`v0.2`)

Agents and scientists using PhenoCel **must** account for the following empirically verified biological, dataset, and modeling limitations before recommending wet-lab experiments.

---

## 1. Biological & Assay Limitations

### 1.1 mRNA Knockdown ≠ Direct Enzymatic Inhibition (`Mode C`)
- **Verified Evidence (Gate D1, `benchmarks/v2_gates_a_d_e.json`):** Evaluating 20 EGFR tyrosine kinase inhibitors (TKIs) from Broad Hub (excluding VEGFR-confounded compounds) by single-gene `EGFR:down` mRNA modulation yields **`AUROC = 0.5183`** (essentially random: `erlotinib #248`, `osimertinib #702`, `gefitinib #1874`).
- **Operational Rule:** Mode C (`find_target_modulators`) is appropriate for transcriptional target modulation (e.g., surface antigen upregulation/downregulation or transcriptional repressors/degraders), **not** for discovering direct enzymatic inhibitors. For TKIs or enzymatic inhibitors, use **Mode A** (`search_phenocopies` against genetic perturbation of the target) or **Mode B** (`reverse_disease_signature` on downstream pathway signatures).

### 1.2 *In Vitro* Monoculture Blind Spots
- All Layer 1 experimental atlases (`Tahoe-100M`, `Replogle K562/RPE1`, `EmeraldBay`, local `LINCS L1000`) and Layer 3 virtual-cell models (`CellGemma`) measure **2D *in vitro* cell-line monocultures** over acute exposure windows (24h transcriptomics; 5-day growth in `EmeraldBay`).
- They **cannot** directly predict immune-microenvironment interactions, blood–brain barrier (BBB) penetration, systemic pharmacokinetics/pharmacodynamics (PK/PD), metabolic prodrug activation, or organ-level toxicity.

### 1.3 Weak Biological Domains
- **Neurological & Cardiovascular Indications (`neuro_cardiovascular`):** Empirically weak in cancer-line transcriptomic screens (**`AUROC = 0.5387`**, scaffold-hop **`0.5104`** in Gate A, `benchmarks/v2_gates_a_d_e.json`).
- **GPCRs, Ion Channels & Non-Expressed Receptors:** Compounds acting on cell-surface GPCRs or ion channels not expressed in epithelial/myeloid cell lines produce flat or off-target-only transcriptional responses.
- **Non-Human Anti-Infectives:** Antibacterials, antifungals, and antivirals targeting pathogen-specific enzymes have no native human target in monoculture; any strong human transcriptional signature reflects host off-target stress rather than antimicrobial efficacy.

---

## 2. Dataset Breadth & Coverage Limitations

### 2.1 Tahoe-100M 379-Drug Breadth Gap
- `tahoe_100m_full` provides deep full-genome coverage (`25,321` genes × `50` solid-tumor cell lines × `3` doses), but spans **`379` distinct drugs** (`1,137` drug-dose conditions).
- As demonstrated in `V2-Gate-F`, `SigCom LINCS` leads on broad drug-repurposing recall (`CREEDS solid-5 K=225`: `0.6446 vs 0.4584`; Mode A: `0.8344 vs 0.6321`).
- **Mitigation:** Use `phenocel pack import lincs` (`33K+` compounds from NCBI GEO, `local_import_only`) or compile internal lab screens with `phenocel pack build`. Never assume absence from Tahoe means biological inactivity.

### 2.2 Experimental Viability Coverage (`EmeraldBay` Default)
- Under `V2-S3` legal enforcement, `commercial_safe` `tahoe_100m_full` attaches **`EmeraldBay` 5-day viability (`CC-BY-4.0`)** to `33/1,137` rows (`11/379` drugs × `3` doses), leaving `1,104/1,137` rows explicitly tagged `viability_status="not_measured"` (Tara Rule). `emeraldbay` has `91/91` measured viability.
- `DepMap / PRISM Repurposing Public 24Q2` is excluded from `commercial_safe` packs due to Broad Institute non-commercial terms (see `references/thresholds.md`).

---

## 3. Virtual-Cell (`Layer 3`) Limitations (`google/cellgemma-e4b`)

### 3.1 Virtual Cell Accuracy Ceiling
- Virtual-cell foundation models remain substantially below experimental ground truth: **`google/cellgemma-e4b`** reaches `~49%` perturbation accuracy in published benchmarks, and the 2026 Virtual Cell Challenge (VCC 2026) SOTA remains at **`0.440`**.
- Accordingly, Layer 3 predictions are always capped at `confidence.status <= "moderate"` (never `"high"`) and explicitly tagged `evidence_tier="virtual_cell_gpu"`.

### 3.2 `V2-Gate-B3` `zero_shot_OOD` Boundary
- `V2-Gate-B3` confirmed genuine structural conditioning when masking drug names to `COMPOUND_001` (`PASS_STRUCTURAL_GENUINE`: `99.60%` PDS above chance, `97.25%` $\Delta$-Spearman, `98.98%` Top-50 `RBO_0.9`, `89.21%` $\Delta$-Spearman on unseen drugs).
- However, anonymous/novel SMILES predictions are strictly tagged **`domain_status="zero_shot_OOD"`** and **`wet_lab_equivalent=False`**: structural consistency proves the model reads SMILES chemistry, **not** that an unmeasured compound's prediction equals a wet-lab assay.

### 3.3 High-Dose (`5.0 uM`) Stress Plateau (Gate C)
- While `CellGemma` exhibits genuine dose-response monotonicity across `0.05 / 0.5 / 5.0 uM` (`1.912×`, `p=1.82e-12`), oncology `acute_stress_z` rises from `0.05 -> 0.5 uM` (`p=0.0389`) and **plateaus at `5.0 uM` (`p=0.154`)** due to `max_new_tokens=4096` Stage 1 token saturation. Do not use Layer 3 `5.0 uM` simulations to discriminate fine differences in extreme cytotoxicity.

### 3.4 Combinatorial Predictions (Gate B2a / B2b)
- **Dual-CRISPRi (`K562`, Gate B2a):** Classified as **`linear_composition_only`** (subadditive `alpha + beta = 0.554`; non-additive OLS residual `active rho = 0.1393 < 0.15`). Do not claim genetic epistasis from Layer 3 dual-CRISPRi.
- **Dual-Drug (`Tahoe 0.5 uM`, Gate B2b):** Produces a reproducible non-additive model residual (`active rho = 0.4422`, `p=9.77e-4`), but is explicitly flagged **`wet_lab_combinatorial_ground_truth_benchmarked=False`**. Wet-lab synergy validation is mandatory.

### 3.5 `RPE1` Small-Molecule Stage-1-Only Boundary (Gate B1-sec)
- `google/cellgemma-e4b` ships **no Stage 2 `ExpressionDecoder`** for small molecules in `RPE1` (`rpe1_renorm`). Small-molecule simulations in `RPE1` run strictly Stage-1-only with **`stage2_status="not_measured"`**, `predicted_lfc=None`, `n_genes_measured=0`, and `viability.severity="not_measured"`. PhenoCel **forbids** borrowing `decoders/tahoe` or `tahoe_solid` Szalai scales for `RPE1`.
