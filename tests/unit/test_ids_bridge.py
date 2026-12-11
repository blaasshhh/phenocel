"""Unit tests for the 100% offline commercial-safe ``phenocel.ids`` bridge."""

from __future__ import annotations

import pytest

from phenocel.ids import (
    classify_kinase_family,
    get_default_id_bridge,
    is_alphafold_kinome_ser_thr_eligible,
    map_to_uniprot,
    resolve_gene_id,
    resolve_gene_ids,
    verify_bundled_ids_integrity,
)


def test_bundled_ids_table_integrity_and_commercial_safe_manifest() -> None:
    assert verify_bundled_ids_integrity() is True
    bridge = get_default_id_bridge()
    assert bridge.n_genes >= 45_000

    manifest = bridge.manifest
    assert manifest["license_tier"] == "commercial_safe"
    spdx_licenses = {src["spdx_license"] for src in manifest["upstream_sources"]}
    assert spdx_licenses == {"CC0-1.0", "CC-BY-4.0"}
    assert manifest["parquet_size_bytes"] < 2_500_000


@pytest.mark.parametrize(
    ("query", "expected_symbol", "expected_status"),
    [
        ("EGFR", "EGFR", "resolved_exact"),
        ("egfr", "EGFR", "resolved_exact"),
        ("HGNC:3236", "EGFR", "resolved_exact"),
        ("PDL1", "CD274", "resolved_alias"),
        ("PD-L1", "CD274", "resolved_alias"),
        ("MLL", "KMT2A", "resolved_prev_symbol"),
        ("H3F3A", "H3-3A", "resolved_prev_symbol"),
        ("VEGFR2", "KDR", "resolved_alias"),
        ("HER2", "ERBB2", "resolved_alias"),
        ("ERBB1", "EGFR", "resolved_alias"),
        ("ENSG00000146648", "EGFR", "resolved_ensembl"),
        ("ENSG00000146648.19", "EGFR", "resolved_ensembl"),
        ("ENSG00000198793.13", "MTOR", "resolved_ensembl"),
        ("P00533", "EGFR", "resolved_uniprot"),
        ("P42345", "MTOR", "resolved_uniprot"),
        ("P42345-1", "MTOR", "resolved_uniprot"),
        ("1956", "EGFR", "resolved_entrez"),
        (1956, "EGFR", "resolved_entrez"),
        ("ENTREZ:2475", "MTOR", "resolved_entrez"),
        ("NCBIGENE:7157", "TP53", "resolved_entrez"),
    ],
)
def test_id_resolution_across_namespaces(
    query: str | int,
    expected_symbol: str,
    expected_status: str,
) -> None:
    entry = resolve_gene_id(query)
    assert entry.hgnc_symbol == expected_symbol
    assert entry.status == expected_status


def test_map_to_uniprot_and_batch_report_accounting() -> None:
    assert "P42345" in map_to_uniprot("MTOR")
    assert "Q96GD4" in map_to_uniprot("AURKB")
    assert "P53350" in map_to_uniprot("PLK1")
    assert "P00533" in map_to_uniprot("ENSG00000146648.19")
    assert map_to_uniprot("NOT_A_REAL_GENE_XYZ") == []

    entries, report = resolve_gene_ids(
        ["EGFR", "ERBB1", "ENSG00000146648.19", "MLL", "PDL1", "P42345", "7157", "ASP", "FAKE999"]
    )
    assert len(entries) == 9
    assert report.n_input == 9
    assert report.n_resolved_exact == 1
    assert report.n_resolved_prev_symbol == 1
    assert report.n_resolved_alias == 2
    assert report.n_resolved_ensembl == 1
    assert report.n_resolved_uniprot == 1
    assert report.n_resolved_entrez == 1
    assert report.n_ambiguous == 1
    assert report.n_unresolved == 1
    assert "ASP" in report.ambiguous_ids
    assert len(report.ambiguous_ids["ASP"]) >= 2
    assert report.unresolved_ids == ["FAKE999"]
    assert report.duplicate_genes_collapsed == {"EGFR": 3}


def test_ambiguity_policies_and_blank_or_bool_inputs() -> None:
    # Default Tara-honest policy marks ambiguous aliases instead of guessing.
    amb_default = resolve_gene_id("ASP")
    assert amb_default.status == "ambiguous"
    assert amb_default.hgnc_symbol is None
    assert len(amb_default.candidates) >= 2

    # First-lexicographic opt-in resolves deterministically.
    amb_lex = resolve_gene_id("ASP", ambiguity_policy="first_lexicographic")
    assert amb_lex.status == "resolved_alias"
    assert amb_lex.hgnc_symbol == amb_default.candidates[0]

    # prefer_protein_coding resolves when uniquely 1 protein-coding gene exists (e.g. M-ABC2).
    amb_mabc2 = resolve_gene_id("M-ABC2", ambiguity_policy="mark_ambiguous")
    assert amb_mabc2.status == "ambiguous"
    pc_mabc2 = resolve_gene_id("M-ABC2", ambiguity_policy="prefer_protein_coding")
    assert pc_mabc2.status == "resolved_alias"
    assert pc_mabc2.hgnc_symbol == "ABCB10"

    # Blank returns unresolved safely; bool raises TypeError.
    assert resolve_gene_id("   ").status == "unresolved"
    with pytest.raises(TypeError):
        resolve_gene_id(True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "tyrosine_kinase",
    [
        "EGFR",
        "ABL1",
        "ALK",
        "KDR",
        "JAK1",
        "JAK2",
        "MET",
        "BTK",
        "SRC",
        "ERBB2",
        "FLT3",
        "KIT",
        "WEE1",
    ],
)
def test_kinase_family_blocks_tyrosine_kinases_for_alphafold_kinome(
    tyrosine_kinase: str,
) -> None:
    assert classify_kinase_family(tyrosine_kinase) == "tyrosine"
    eligible, reason = is_alphafold_kinome_ser_thr_eligible(tyrosine_kinase)
    assert eligible is False
    assert "tyrosine" in reason.lower()
    assert "CC BY-NC 4.0" in reason


@pytest.mark.parametrize(
    "ser_thr_kinase",
    [
        "MTOR",
        "AURKB",
        "PLK1",
        "CDK4",
        "CDK6",
        "AKT1",
        "BRAF",
        "MAP2K1",
        "MAPK1",
        "GSK3B",
        "ATM",
        "ATR",
        "PRKDC",
        "EIF2AK2",
        "MAP3K11",
    ],
)
def test_kinase_family_accepts_ser_thr_kinases_and_preserves_pikk_taxonomy(
    ser_thr_kinase: str,
) -> None:
    assert classify_kinase_family(ser_thr_kinase) == "ser_thr"
    eligible, reason = is_alphafold_kinome_ser_thr_eligible(ser_thr_kinase)
    assert eligible is True
    assert "pre-filter" in reason
    assert "CC BY-NC 4.0" in reason
    assert "pkinfam.txt" in reason

    if ser_thr_kinase in ("MTOR", "ATM", "ATR", "PRKDC"):
        rec = get_default_id_bridge().get_by_symbol(ser_thr_kinase)
        assert rec is not None
        assert rec.uniprot_kinase_group == "Atypical: PI3/PI4-kinase family"


@pytest.mark.parametrize(
    "atypical_kinase",
    ["PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "PDK1", "EEF2K", "GUCY2C"],
)
def test_kinase_family_classifies_lipid_and_atypical_kinases_as_atypical(
    atypical_kinase: str,
) -> None:
    assert classify_kinase_family(atypical_kinase) == "atypical"
    eligible, reason = is_alphafold_kinome_ser_thr_eligible(atypical_kinase)
    assert eligible is False
    assert "atypical" in reason


@pytest.mark.parametrize("non_kinase", ["TP53", "CD274", "KMT2A", "H3-3A"])
def test_kinase_family_non_kinases(non_kinase: str) -> None:
    assert classify_kinase_family(non_kinase) == "non_kinase"
    eligible, _ = is_alphafold_kinome_ser_thr_eligible(non_kinase)
    assert eligible is False
