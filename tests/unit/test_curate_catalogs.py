"""Unit tests for ``scripts/curate_catalogs.py`` (Gate 4 deterministic catalog curation)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from phenocel.index.alignment import K562_NATIVE_UMI, TAHOE_TARGET_UMI

HAS_RDKIT = importlib.util.find_spec("rdkit") is not None


def _load_curate_module() -> Any:
    """Dynamically import ``scripts/curate_catalogs.py`` without modifying ``sys.path``."""
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "curate_catalogs.py"
    spec = importlib.util.spec_from_file_location("phenocel_curate_catalogs", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CURATE = _load_curate_module()


def _make_log1p_row(weights: list[float], total_umi: float) -> list[float]:
    arr = np.asarray(weights, dtype=np.float64)
    scaled = arr * (total_umi / arr.sum())
    return np.log1p(scaled).astype(np.float32).tolist()


def _build_synthetic_controls(tmp_path: Path) -> Path:
    """Build a synthetic ``controls_sample.json`` with all 14 Benchmark 2 genes + EGFR/GPNMB."""
    bm2_genes = list(CURATE.BENCHMARK2_K562_CRISPR_GENES)
    shared_extra = ["EGFR", "GPNMB", "TP53", "BRCA1", "COSMIC_GENE", "LOW_EXPR_GENE"]
    k562_genes = bm2_genes + shared_extra + ["K562_ONLY_GENE"]
    tahoe_genes = ["TAHOE_ONLY_GENE"] + shared_extra + bm2_genes

    # K562 cells: Benchmark 2 genes, TP53, BRCA1, COSMIC_GENE strongly expressed;
    # EGFR = 0.0, GPNMB = 0.0, LOW_EXPR_GENE expressed in 1/10 cells at tiny level.
    k562_cells = []
    for c_idx in range(10):
        weights = []
        for g in k562_genes:
            if g in ("EGFR", "GPNMB"):
                weights.append(0.0)
            elif g == "LOW_EXPR_GENE":
                weights.append(0.05 if c_idx == 0 else 0.0)
            else:
                weights.append(25.0 + float(c_idx))
        k562_cells.append(
            {"cell_id": f"k562_{c_idx}", "expression": _make_log1p_row(weights, K562_NATIVE_UMI)}
        )

    tahoe_cells = []
    for c_idx in range(10):
        weights = [40.0 if g == "EGFR" else 15.0 + float(c_idx) for g in tahoe_genes]
        tahoe_cells.append(
            {"cell_id": f"tahoe_{c_idx}", "expression": _make_log1p_row(weights, TAHOE_TARGET_UMI)}
        )

    controls_path = tmp_path / "controls_sample.json"
    controls_path.write_text(
        json.dumps(
            {
                "k562": {"genes": k562_genes, "cells": k562_cells},
                "tahoe": {"genes": tahoe_genes, "cells": tahoe_cells},
            }
        ),
        encoding="utf-8",
    )
    return controls_path


# ---------------------------------------------------------------------------
# Non-RDKit Tests (Always Run in Core [dev] Environment)
# ---------------------------------------------------------------------------


def test_parse_broad_tsv_skips_comments_and_audits_malformed_rows(tmp_path: Path) -> None:
    """Broad TSV parser skips ``!``, unwraps RFC-4180 CXSMILES quotes, and audits shifted rows."""
    tsv = tmp_path / "repurposing_samples.txt"
    tsv.write_text(
        "!Broad Repurposing Hub\n"
        "!Version 20200324\n"
        "broad_id\tpert_iname\tqc_incompatible\tsmiles\n"
        'BRD-K001\t5\'-fluorouracil\t0\t"O=c1[nH]c(=O)c(F)cn1 |c:1|"\n'
        "BRD-BAD1\tshifted_row\t0\tCCC\tEXTRA_COL\n"
        "BRD-BAD2\ttruncated_row\t0\n"
        "BRD-K002\timatinib\t0\tCCC\n",
        encoding="utf-8",
    )

    skipped: list[dict[str, Any]] = []
    rows, malformed = CURATE.parse_broad_tsv(
        tsv, entity_type="broad_sample_row", skipped_entries=skipped
    )
    assert len(rows) == 2
    assert malformed == 2
    assert rows[0]["pert_iname"] == "5'-fluorouracil"
    assert rows[0]["smiles"] == "O=c1[nH]c(=O)c(F)cn1 |c:1|"
    assert rows[1]["pert_iname"] == "imatinib"
    assert [e["reason"] for e in skipped] == ["malformed_tsv_row", "malformed_tsv_row"]
    assert all(e["entity_type"] == "broad_sample_row" for e in skipped)


def test_benchmark2_anchor_policy_preserves_phase_and_sets_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """< Phase 3 Benchmark 2 anchors keep real clinical_phase and get benchmark_anchor tier."""
    fake_molecules = {
        "SMILES_IMAT": CURATE.StandardizedMolecule("CCC", "AAAAAAAAAAAAAAAAAAAAAAAAAAA", 493.6, 37),
        "SMILES_JQ1": CURATE.StandardizedMolecule("CCCC", "BBBBBBBBBBBBBBBBBBBBBBBBBBB", 456.9, 31),
        "SMILES_OTX": CURATE.StandardizedMolecule(
            "CCCCC", "CCCCCCCCCCCCCCCCCCCCCCCCCCC", 491.9, 34
        ),
        "SMILES_AUY": CURATE.StandardizedMolecule(
            "CCCCCC", "DDDDDDDDDDDDDDDDDDDDDDDDDDD", 465.5, 34
        ),
        "SMILES_BAR": CURATE.StandardizedMolecule(
            "CCCCCCC", "EEEEEEEEEEEEEEEEEEEEEEEEEEE", 587.5, 41
        ),
        "SMILES_PRE": CURATE.StandardizedMolecule(
            "CCCCCCCC", "FFFFFFFFFFFFFFFFFFFFFFFFFFF", 300.0, 20
        ),
    }

    monkeypatch.setattr(
        CURATE,
        "standardize_smiles_rdkit",
        lambda smi: (
            fake_molecules.get(smi.strip()),
            None if smi.strip() in fake_molecules else "invalid_smiles",
        ),
    )

    drugs_raw = [
        {
            "pert_iname": "imatinib",
            "clinical_phase": "Launched",
            "moa": "Bcr-Abl kinase inhibitor",
            "target": "ABL1|BCR",
            "disease_area": "oncology",
            "indication": "CML",
        },
        {
            "pert_iname": "JQ1-(+)",
            "clinical_phase": "Preclinical",
            "moa": "bromodomain inhibitor",
            "target": "BRD4",
            "disease_area": "",
            "indication": "",
        },
        {
            "pert_iname": "OTX015",
            "clinical_phase": "Phase 1/Phase 2",
            "moa": "bromodomain inhibitor",
            "target": "BRD4",
            "disease_area": "",
            "indication": "",
        },
        {
            "pert_iname": "NVP-AUY922",
            "clinical_phase": "Phase 2",
            "moa": "HSP inhibitor",
            "target": "HSP90AA1",
            "disease_area": "",
            "indication": "",
        },
        {
            "pert_iname": "barasertib",
            "clinical_phase": "Phase 2/Phase 3",
            "moa": "Aurora kinase inhibitor",
            "target": "AURKB",
            "disease_area": "",
            "indication": "",
        },
        {
            "pert_iname": "random-preclinical",
            "clinical_phase": "Preclinical",
            "moa": "other",
            "target": "",
            "disease_area": "",
            "indication": "",
        },
    ]
    samples_raw = [
        {
            "broad_id": "BRD-1",
            "pert_iname": "imatinib",
            "qc_incompatible": "0",
            "smiles": "SMILES_IMAT",
            "pubchem_cid": "5291",
        },
        {
            "broad_id": "BRD-2",
            "pert_iname": "JQ1-(+)",
            "qc_incompatible": "0",
            "smiles": "SMILES_JQ1",
            "pubchem_cid": "",
        },
        {
            "broad_id": "BRD-3",
            "pert_iname": "OTX015",
            "qc_incompatible": "0",
            "smiles": "SMILES_OTX",
            "pubchem_cid": "",
        },
        {
            "broad_id": "BRD-4",
            "pert_iname": "NVP-AUY922",
            "qc_incompatible": "0",
            "smiles": "SMILES_AUY",
            "pubchem_cid": "",
        },
        {
            "broad_id": "BRD-5",
            "pert_iname": "barasertib",
            "qc_incompatible": "0",
            "smiles": "SMILES_BAR",
            "pubchem_cid": "",
        },
        {
            "broad_id": "BRD-6",
            "pert_iname": "random-preclinical",
            "qc_incompatible": "0",
            "smiles": "SMILES_PRE",
            "pubchem_cid": "",
        },
    ]

    skipped: list[dict[str, Any]] = []
    curated, stats = CURATE.curate_drugs(drugs_raw, samples_raw, skipped_entries=skipped)
    by_name = {r["drug_name"]: r for r in curated}

    assert "random-preclinical" not in by_name
    assert stats["retained_core_clinical"] == 1
    assert stats["retained_benchmark_anchors"] == 4
    assert by_name["imatinib"]["inclusion_tier"] == "core_clinical"
    assert by_name["imatinib"]["benchmark_alias"] is None

    assert by_name["JQ1-(+)"]["inclusion_tier"] == "benchmark_anchor"
    assert by_name["JQ1-(+)"]["clinical_phase"] == "Preclinical"
    assert by_name["JQ1-(+)"]["benchmark_alias"] == "JQ1"

    assert by_name["OTX015"]["inclusion_tier"] == "benchmark_anchor"
    assert by_name["OTX015"]["clinical_phase"] == "Phase 1/Phase 2"
    assert by_name["OTX015"]["benchmark_alias"] == "Birabresib"

    assert by_name["NVP-AUY922"]["inclusion_tier"] == "benchmark_anchor"
    assert by_name["NVP-AUY922"]["clinical_phase"] == "Phase 2"
    assert by_name["NVP-AUY922"]["benchmark_alias"] == "Luminespib"

    assert by_name["barasertib"]["inclusion_tier"] == "benchmark_anchor"
    assert by_name["barasertib"]["clinical_phase"] == "Phase 2/Phase 3"
    assert by_name["barasertib"]["benchmark_alias"] == "Barasertib"


def test_crispr_curation_offline_filters_and_cosmic_support(tmp_path: Path) -> None:
    """CRISPR curation enforces kg_sentences validity, shared_18127, K562 thresholds, and COSMIC."""
    controls_path = _build_synthetic_controls(tmp_path)
    from phenocel.index.alignment import load_controls_sample

    k562 = load_controls_sample(controls_path, "k562")
    tahoe = load_controls_sample(controls_path, "tahoe")

    kg_sentences: dict[str, str] = {
        g: f"{g}\nDescriptive functional knowledge-graph text for {g}."
        for g in (
            *CURATE.BENCHMARK2_K562_CRISPR_GENES,
            "EGFR",
            "GPNMB",
            "TP53",
            "COSMIC_GENE",
            "LOW_EXPR_GENE",
            "K562_ONLY_GENE",
        )
    }
    # Bare gene symbol must be rejected (matches prompt_builder._lookup_kg_sentence).
    kg_sentences["BRCA1"] = "BRCA1"
    kg_sentences["BLANK_KG_GENE"] = "   "

    opentargets_targets = [
        {"gene_symbol": "EGFR", "ensembl_id": "ENSG00000146648", "score": 0.95},
        {"gene_symbol": "GPNMB", "ensembl_id": "ENSG00000136235", "score": 0.70},
        {"gene_symbol": "TP53", "ensembl_id": "ENSG00000141510", "score": 0.99},
        {"gene_symbol": "BRCA1", "ensembl_id": "ENSG00000012048", "score": 0.90},
        {"gene_symbol": "MISSING_KG_GENE", "ensembl_id": "ENSG00000000001", "score": 0.85},
        {"gene_symbol": "BLANK_KG_GENE", "ensembl_id": "ENSG00000000002", "score": 0.84},
        {"gene_symbol": "LOW_EXPR_GENE", "ensembl_id": "ENSG00000000003", "score": 0.80},
        {"gene_symbol": "K562_ONLY_GENE", "ensembl_id": "ENSG00000000004", "score": 0.79},
    ]

    # Two core_clinical drugs targeting TP53 -> broad_drug_count == 2.
    retained_drugs = [
        {"inclusion_tier": "core_clinical", "known_targets": ["TP53", "ABL1"]},
        {"inclusion_tier": "core_clinical", "known_targets": ["TP53"]},
    ]

    cosmic_tsv = tmp_path / "cosmic.tsv"
    cosmic_tsv.write_text("Gene Symbol\tTier\nCOSMIC_GENE\t1\n", encoding="utf-8")
    cosmic_genes = CURATE.load_cosmic_genes(cosmic_tsv)

    skipped: list[dict[str, Any]] = []
    rows, stats = CURATE.curate_crispr_genes(
        opentargets_targets=opentargets_targets,
        retained_drugs=retained_drugs,
        kg_sentences=kg_sentences,
        k562_controls=k562,
        tahoe_controls=tahoe,
        skipped_entries=skipped,
        cosmic_genes=cosmic_genes,
        min_k562_mean_expr=0.10,
        min_k562_expressed_frac=0.20,
    )

    kept_genes = {r["gene_symbol"]: r for r in rows}
    skip_by_gene = {e["identifier"]: e["reason"] for e in skipped}

    # All 14 Benchmark 2 genes + TP53 + COSMIC_GENE retained.
    for g in CURATE.BENCHMARK2_K562_CRISPR_GENES:
        assert g in kept_genes
        assert kept_genes[g]["is_benchmark2_positive"] is True
        assert kept_genes[g]["perturbation_id"] == f"crispr_{g}"
    assert "TP53" in kept_genes and kept_genes["TP53"]["broad_drug_count"] == 2
    assert "COSMIC_GENE" in kept_genes and "cosmic_cgc" in kept_genes["COSMIC_GENE"]["sources"]

    # Lineage-absent, low-expression, non-shared, and invalid KG genes properly audited.
    assert skip_by_gene["EGFR"] == "below_k562_expression_threshold"
    assert skip_by_gene["GPNMB"] == "below_k562_expression_threshold"
    assert skip_by_gene["LOW_EXPR_GENE"] == "below_k562_expression_threshold"
    assert skip_by_gene["BRCA1"] == "invalid_kg_sentence"
    assert skip_by_gene["BLANK_KG_GENE"] == "invalid_kg_sentence"
    assert skip_by_gene["MISSING_KG_GENE"] == "missing_kg_sentence"
    assert skip_by_gene["K562_ONLY_GENE"] == "not_in_shared_18127"
    assert stats["retained_total"] == 16


def test_moa_class_stats_exact_and_atomic_and_s2b_projection() -> None:
    """Exact vs atomic ``moa_list`` counting and 3-cohort S2B cost projections are exact."""
    drug_rows = [
        {
            "inclusion_tier": "core_clinical",
            "clinical_phase": "Launched",
            "moa": "A|B",
            "moa_list": ["A", "B"],
            "is_benchmark2_positive": True,
        },
        {
            "inclusion_tier": "core_clinical",
            "clinical_phase": "Launched",
            "moa": "A",
            "moa_list": ["A"],
            "is_benchmark2_positive": False,
        },
        {
            "inclusion_tier": "core_clinical",
            "clinical_phase": "Phase 3",
            "moa": "A",
            "moa_list": ["A"],
            "is_benchmark2_positive": False,
        },
        {
            "inclusion_tier": "core_clinical",
            "clinical_phase": "Phase 3",
            "moa": "A",
            "moa_list": ["A"],
            "is_benchmark2_positive": False,
        },
        {
            "inclusion_tier": "core_clinical",
            "clinical_phase": "Phase 3",
            "moa": "A",
            "moa_list": ["A"],
            "is_benchmark2_positive": False,
        },
        {
            "inclusion_tier": "core_clinical",
            "clinical_phase": "Launched",
            "moa": None,
            "moa_list": [],
            "is_benchmark2_positive": False,
        },
        {
            "inclusion_tier": "benchmark_anchor",
            "clinical_phase": "Preclinical",
            "moa": "B",
            "moa_list": ["B"],
            "is_benchmark2_positive": True,
        },
    ]
    crispr_rows = [{"gene_symbol": f"G{i}"} for i in range(10)]

    moa_stats = CURATE.compute_moa_class_stats(drug_rows)
    core = moa_stats["core_clinical"]
    all_c = moa_stats["all_curated"]

    # In core_clinical: exact "A" has 4 (<5), "A|B" has 1 -> exact classes_ge_5 == 0,
    # whereas atomic "A" has 5 (>=5) -> atomic classes_ge_5 == 1.
    assert core["exact_moa"]["classes_ge_2"] == 1
    assert core["exact_moa"]["classes_ge_5"] == 0
    assert core["atomic_moa_list"]["classes_ge_2"] == 1
    assert core["atomic_moa_list"]["classes_ge_5"] == 1

    # In all_curated: atomic "B" reaches count 2 (from "A|B" + anchor "B").
    assert all_c["atomic_moa_list"]["classes_ge_2"] == 2
    assert all_c["exact_moa"]["classes_ge_2"] == 1

    proj = CURATE.compute_s2b_gpu_projection(drug_rows, crispr_rows, throughput_tok_per_s=837.33)
    assert proj["cohorts"]["all_curated"]["n_drugs"] == 7
    assert proj["cohorts"]["with_moa_only"]["n_drugs"] == 6
    assert (
        proj["cohorts"]["launched_only_plus_anchors"]["n_drugs"] == 4
    )  # 3 Launched + 1 BM2 anchor

    p5 = proj["cohorts"]["all_curated"]["projections"]["n_repeats_5"]
    expected_tokens = 5 * (7 * 2553.0 + 7 * 3481.2 + 10 * 2885.5)
    assert p5["total_generations"] == 5 * (2 * 7 + 10)
    assert p5["estimated_tokens"] == pytest.approx(expected_tokens)
    assert p5["estimated_gpu_hours"] == pytest.approx(expected_tokens / 837.33 / 3600.0, abs=1e-4)
    assert p5["fits_30_usd_starter_credit"] is True


def test_offline_mode_fails_fast_when_cache_missing(tmp_path: Path) -> None:
    """``--offline`` raises ``FileNotFoundError`` without attempting network requests."""
    with pytest.raises(FileNotFoundError, match="Offline mode"):
        CURATE.run_curation_pipeline(
            cache_dir=tmp_path / "empty_cache",
            output_dir=tmp_path / "out",
            summary_output=tmp_path / "summary.json",
            offline=True,
        )


# ---------------------------------------------------------------------------
# RDKit Chemistry & End-to-End Tests (Guarded When [batch] Extra Absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_RDKIT, reason="rdkit optional [batch] extra not installed")
def test_rdkit_desalting_organic_filter_and_allowed_elements() -> None:
    """Desalts Imatinib mesylate, preserves B/P/I/macrolides/small drugs, rejects Pt & OOR."""
    # Desalting Imatinib mesylate -> KTUFNOKKBVMGRW-UHFFFAOYSA-N
    imatinib_salt = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1.CS(=O)(=O)O"
    mol, err = CURATE.standardize_smiles_rdkit(imatinib_salt)
    assert err is None and mol is not None
    assert mol.inchikey == "KTUFNOKKBVMGRW-UHFFFAOYSA-N"

    # Broad Hub CXSMILES extension (after quote unwrapping) parses cleanly to canonical SMILES
    dex_cxsmiles = (
        "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)"
        "[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO |c:11,t:7|"
    )
    dex_mol, dex_err = CURATE.standardize_smiles_rdkit(dex_cxsmiles)
    assert dex_err is None and dex_mol is not None
    assert dex_mol.inchikey == "UREBDLICKHMUKA-CXSFZGCWSA-N"
    assert "|" not in dex_mol.smiles_canonical

    # Preserved diverse medicinal chemistry scaffolds:
    preserved_cases = {
        "Everolimus": (
            "CO[C@H]1C[C@@H]2CC[C@@H](C)[C@@](O)(O2)C(=O)C(=O)N2CCCC[C@H]2C(=O)"
            "O[C@H]([C@H](C)C[C@@H]2CC[C@@H](OCCO)[C@H](OC)C2)CC(=O)[C@H](C)"
            "/C=C(\\C)[C@@H](O)[C@@H](OC)C(=O)[C@H](C)C[C@H](C)/C=C/C=C/C=C/1C"
        ),
        "Sirolimus": (
            "CO[C@H]1C[C@@H]2CC[C@@H](C)[C@@](O)(O2)C(=O)C(=O)N2CCCC[C@H]2C(=O)"
            "O[C@H]([C@H](C)C[C@@H]2CC[C@@H](O)[C@H](OC)C2)CC(=O)[C@H](C)"
            "/C=C(\\C)[C@@H](O)[C@@H](OC)C(=O)[C@H](C)C[C@H](C)/C=C/C=C/C=C/1C"
        ),
        "Bortezomib": "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O",
        "Hydroxyurea": "NC(=O)NO",
        "Barasertib": "CCN(CCOP(=O)(O)O)CCCOc1ccc2ncnc(Nc3cc(CC(=O)Nc4cccc(F)c4)[nH]n3)c2c1",
        "Trametinib": "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
    }
    for name, smi in preserved_cases.items():
        std, reason = CURATE.standardize_smiles_rdkit(smi)
        assert reason is None and std is not None, f"{name} unexpectedly rejected: {reason}"
        assert len(std.inchikey) == 27
        assert "\n" not in std.smiles_canonical

    # Rejected cases:
    mol_pt, err_pt = CURATE.standardize_smiles_rdkit("[Pt](N)(N)(Cl)Cl")
    assert mol_pt is None and err_pt == "inorganic_no_carbon"

    mol_organopt, err_organopt = CURATE.standardize_smiles_rdkit("C[Pt](C)(Cl)Cl")
    assert (
        mol_organopt is None
        and err_organopt is not None
        and err_organopt.startswith("disallowed_element:Pt")
    )

    mol_small, err_small = CURATE.standardize_smiles_rdkit("CCO")  # MW 46.07 < 50
    assert mol_small is None and err_small == "mw_out_of_range"

    mol_few, err_few = CURATE.standardize_smiles_rdkit("CC(=O)O")  # MW 60.05, 4 heavy atoms < 5
    assert mol_few is None and err_few == "too_few_heavy_atoms"

    mol_bad, err_bad = CURATE.standardize_smiles_rdkit("NOT_A_VALID_SMILES(((")
    assert mol_bad is None and err_bad == "invalid_smiles"


@pytest.mark.skipif(not HAS_RDKIT, reason="rdkit optional [batch] extra not installed")
def test_rdkit_stereoisomer_perturbation_id_uniqueness() -> None:
    """Stereoisomers sharing the 14-char InChIKey block keep distinct 27-char perturbation_ids."""
    dexamethasone_smi = (
        "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO"
    )
    betamethasone_smi = (
        "C[C@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO"
    )

    drugs_raw = [
        {
            "pert_iname": "dexamethasone",
            "clinical_phase": "Launched",
            "moa": "glucocorticoid receptor agonist",
            "target": "NR3C1",
            "disease_area": "",
            "indication": "",
        },
        {
            "pert_iname": "betamethasone",
            "clinical_phase": "Launched",
            "moa": "glucocorticoid receptor agonist",
            "target": "NR3C1",
            "disease_area": "",
            "indication": "",
        },
    ]
    samples_raw = [
        {
            "broad_id": "BRD-DEX",
            "pert_iname": "dexamethasone",
            "qc_incompatible": "0",
            "smiles": dexamethasone_smi,
            "pubchem_cid": "5743",
        },
        {
            "broad_id": "BRD-BET",
            "pert_iname": "betamethasone",
            "qc_incompatible": "0",
            "smiles": betamethasone_smi,
            "pubchem_cid": "9782",
        },
    ]

    skipped: list[dict[str, Any]] = []
    curated, _ = CURATE.curate_drugs(drugs_raw, samples_raw, skipped_entries=skipped)
    assert len(curated) == 2
    assert len({r["perturbation_id"] for r in curated}) == 2

    by_name = {r["drug_name"]: r for r in curated}
    dex_ik = by_name["dexamethasone"]["inchikey"]
    bet_ik = by_name["betamethasone"]["inchikey"]
    assert dex_ik[:14] == bet_ik[:14] == "UREBDLICKHMUKA"
    assert dex_ik != bet_ik
    assert by_name["dexamethasone"]["perturbation_id"] == f"drug_{dex_ik}"
    assert by_name["betamethasone"]["perturbation_id"] == f"drug_{bet_ik}"


@pytest.mark.skipif(not HAS_RDKIT, reason="rdkit optional [batch] extra not installed")
def test_rdkit_sample_fallback_and_inchikey_dedup_tiebreaker() -> None:
    """Broken SMILES falls back to next sample; identical InChIKey dedups deterministically."""
    imatinib_free = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
    imatinib_mesylate = f"{imatinib_free}.CS(=O)(=O)O"
    vorinostat_smi = "O=C(CCCCCCC(=O)Nc1ccccc1)NO"

    drugs_raw = [
        {
            "pert_iname": "imatinib",
            "clinical_phase": "Launched",
            "moa": "Bcr-Abl kinase inhibitor",
            "target": "ABL1|BCR",
            "disease_area": "",
            "indication": "",
        },
        {
            "pert_iname": "gleevec-synonym",
            "clinical_phase": "Phase 3",
            "moa": "",
            "target": "",
            "disease_area": "",
            "indication": "",
        },
        {
            "pert_iname": "vorinostat",
            "clinical_phase": "Launched",
            "moa": "HDAC inhibitor",
            "target": "HDAC1",
            "disease_area": "",
            "indication": "",
        },
        {
            "pert_iname": "all-bad-drug",
            "clinical_phase": "Launched",
            "moa": "other",
            "target": "",
            "disease_area": "",
            "indication": "",
        },
    ]
    samples_raw = [
        # imatinib: qc_incompatible=0 has broken SMILES -> fall back to qc_incompatible=1 sample.
        {
            "broad_id": "BRD-A01",
            "pert_iname": "imatinib",
            "qc_incompatible": "0",
            "smiles": "BROKEN(((SMILES",
            "pubchem_cid": "",
        },
        {
            "broad_id": "BRD-A02",
            "pert_iname": "imatinib",
            "qc_incompatible": "1",
            "smiles": imatinib_mesylate,
            "pubchem_cid": "5291",
        },
        # gleevec-synonym: same desalted InChIKey as imatinib -> loser merged into merged_synonyms.
        {
            "broad_id": "BRD-B01",
            "pert_iname": "gleevec-synonym",
            "qc_incompatible": "0",
            "smiles": imatinib_free,
            "pubchem_cid": "5291",
        },
        # vorinostat: qc_incompatible=0 empty SMILES -> fall back to next qc_incompatible=0 sample.
        {
            "broad_id": "BRD-V01",
            "pert_iname": "vorinostat",
            "qc_incompatible": "0",
            "smiles": "",
            "pubchem_cid": "",
        },
        {
            "broad_id": "BRD-V02",
            "pert_iname": "vorinostat",
            "qc_incompatible": "0",
            "smiles": vorinostat_smi,
            "pubchem_cid": "5311",
        },
        # all-bad-drug: every sample fails -> compound-level skip.
        {
            "broad_id": "BRD-X01",
            "pert_iname": "all-bad-drug",
            "qc_incompatible": "0",
            "smiles": "BAD_1((",
            "pubchem_cid": "",
        },
        {
            "broad_id": "BRD-X02",
            "pert_iname": "all-bad-drug",
            "qc_incompatible": "1",
            "smiles": "",
            "pubchem_cid": "",
        },
    ]

    skipped: list[dict[str, Any]] = []
    curated, stats = CURATE.curate_drugs(drugs_raw, samples_raw, skipped_entries=skipped)
    by_name = {r["drug_name"]: r for r in curated}

    assert set(by_name.keys()) == {"imatinib", "vorinostat"}
    assert by_name["imatinib"]["qc_incompatible"] is True
    assert by_name["imatinib"]["broad_id"] == "BRD-A02"
    assert by_name["imatinib"]["merged_synonyms"] == ["gleevec-synonym"]
    assert by_name["vorinostat"]["qc_incompatible"] is False
    assert stats["qc_incompatible_retained_count"] == 1

    skip_map = {e["identifier"]: e for e in skipped}
    assert skip_map["gleevec-synonym"]["reason"] == "duplicate_inchikey"
    assert (
        skip_map["gleevec-synonym"]["kept_perturbation_id"]
        == by_name["imatinib"]["perturbation_id"]
    )
    assert skip_map["all-bad-drug"]["reason"] == "invalid_smiles"
    assert skip_map["all-bad-drug"]["n_samples_tried"] == 2


@pytest.mark.skipif(not HAS_RDKIT, reason="rdkit optional [batch] extra not installed")
def test_end_to_end_offline_pipeline_deterministic_sha256(tmp_path: Path) -> None:
    """End-to-end synthetic offline pipeline yields valid Parquet schemas and identical SHA-256."""
    controls_path = _build_synthetic_controls(tmp_path)

    kg_sentences = {
        g: f"{g}\nFunctional KG description for {g}."
        for g in (*CURATE.BENCHMARK2_K562_CRISPR_GENES, "TP53", "EGFR")
    }
    kg_path = tmp_path / "kg_sentences.json"
    kg_path.write_text(json.dumps(kg_sentences), encoding="utf-8")

    ot_path = tmp_path / "opentargets.json"
    ot_path.write_text(
        json.dumps(
            {
                "opentargets_version": "25.09",
                "disease_id": "MONDO_0004992",
                "targets": [
                    {
                        "gene_symbol": "TP53",
                        "ensembl_id": "ENSG00000141510",
                        "score": 0.99,
                        "biotype": "protein_coding",
                    },
                    {
                        "gene_symbol": "EGFR",
                        "ensembl_id": "ENSG00000146648",
                        "score": 0.95,
                        "biotype": "protein_coding",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    drugs_tsv = tmp_path / "drugs.txt"
    drugs_tsv.write_text(
        "!Broad drugs\n"
        "pert_iname\tclinical_phase\tmoa\ttarget\tdisease_area\tindication\n"
        "imatinib\tLaunched\tBcr-Abl kinase inhibitor\tABL1|BCR\toncology\tCML\n"
        "vorinostat\tLaunched\tHDAC inhibitor\tHDAC1|HDAC2\toncology\tCTCL\n"
        "JQ1-(+)\tPreclinical\tbromodomain inhibitor\tBRD4\t\t\n"
        "cisplatin\tLaunched\tDNA alkylating agent\t\toncology\t\n",
        encoding="utf-8",
    )

    samples_tsv = tmp_path / "samples.txt"
    samples_tsv.write_text(
        "!Broad samples\n"
        "broad_id\tpert_iname\tqc_incompatible\tsmiles\tpubchem_cid\n"
        "BRD-1\timatinib\t0\tCc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1.CS(=O)(=O)O\t5291\n"
        "BRD-2\tvorinostat\t0\tO=C(CCCCCCC(=O)Nc1ccccc1)NO\t5311\n"
        "BRD-3\tJQ1-(+)\t0\tCc1sc2c(c1C)C(c1ccc(Cl)cc1)=N[C@@H](CC(=O)OC(C)(C)C)c1nnc(C)n1-2\t46907787\n"
        "BRD-4\tcisplatin\t0\t[Pt](N)(N)(Cl)Cl\t441203\n"
        "BRD-BAD\tmalformed_row\t0\tCCC\tEXTRA\tSHIFTED\n",
        encoding="utf-8",
    )

    out1 = tmp_path / "run1"
    sum1 = tmp_path / "summary1.json"
    res1 = CURATE.run_curation_pipeline(
        broad_drugs_file=drugs_tsv,
        broad_samples_file=samples_tsv,
        opentargets_file=ot_path,
        controls_file=controls_path,
        kg_sentences_file=kg_path,
        output_dir=out1,
        summary_output=sum1,
        s1b_benchmark_file=None,
        offline=True,
        alignment_top_k=10,
    )

    out2 = tmp_path / "run2"
    sum2 = tmp_path / "summary2.json"
    res2 = CURATE.run_curation_pipeline(
        broad_drugs_file=drugs_tsv,
        broad_samples_file=samples_tsv,
        opentargets_file=ot_path,
        controls_file=controls_path,
        kg_sentences_file=kg_path,
        output_dir=out2,
        summary_output=sum2,
        s1b_benchmark_file=None,
        offline=True,
        alignment_top_k=10,
    )

    # Byte-identical SHA-256 across repeat runs for all 3 artifacts!
    for key in (
        "catalog_drugs_v0.1.parquet",
        "catalog_crispr_v0.1.parquet",
        "skipped_entries.jsonl",
    ):
        assert res1["artifacts"][key]["sha256"] == res2["artifacts"][key]["sha256"]
        assert res1["artifacts"][key]["size_bytes"] == res2["artifacts"][key]["size_bytes"]

    # Validate exact Parquet schema column sets and row counts.
    drugs_table = pq.read_table(out1 / "catalog_drugs_v0.1.parquet")
    crispr_table = pq.read_table(out1 / "catalog_crispr_v0.1.parquet")
    assert drugs_table.column_names == [f.name for f in CURATE.DRUGS_PARQUET_SCHEMA]
    assert crispr_table.column_names == [f.name for f in CURATE.CRISPR_PARQUET_SCHEMA]
    assert drugs_table.num_rows == 3  # imatinib, vorinostat, JQ1-(+); cisplatin rejected
    assert crispr_table.num_rows == 15  # 14 BM2 + TP53; EGFR excluded in K562
    assert res1["alignment_verification"]["all_passed"] is True
    assert res1["alignment_verification"]["n_cells_checked"] == 10
    assert res1["alignment_verification"]["n_cells_passed"] == 10
    assert res1["drug_curation_stats"]["broad_malformed_rows_skipped"] == 1
