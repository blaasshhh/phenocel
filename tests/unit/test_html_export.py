"""Exhaustive unit tests for self-contained HTML report export (``phenocel.reports``)."""

from __future__ import annotations

import ast
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

import phenocel.reports as reports_pkg
import phenocel.reports.html_export as html_export
from phenocel.mcp.service import ReportRenderer
from phenocel.reports import (
    STRINGDB_MAX_GENES,
    STRINGDB_SPECIES_HUMAN,
    build_html_report,
    build_stringdb_url,
    render_html_report,
)
from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE,
    CandidateDiagnostic,
    ExplainMatchResponse,
    MatchResult,
    PerturbationPrediction,
    PerturbationSpec,
    ProvenanceBlock,
    ScreeningResponse,
    SearchDiagnosticsModel,
    SimulationResponse,
    TargetBasalSummary,
    TargetDetailModel,
    ToxicityAlert,
)
from phenocel.scoring import guardrails

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "src" / "phenocel" / "reports"
SAMPLE_SHA256 = "a1b2c3d4" * 8
FIXED_TS = datetime(2026, 4, 15, 12, 30, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Test data builders
# ---------------------------------------------------------------------------


def _make_provenance(
    *,
    context_id: str = "k562_aligned",
    decoder_name: str = "tahoe",
    backend_type: str = "null",
    quantization: str = "bf16",
    precision_warning: str | None = None,
    domain_status: str = "in_distribution",
    prompt_sha256: str | None = None,
    index_version: str | None = "v0.1.0",
    concentration_um: float | None = 0.5,
    n_repeats: int = 5,
    cache_hit: bool = False,
) -> ProvenanceBlock:
    return ProvenanceBlock(
        model_id="google/cellgemma-e4b",
        model_revision="rev-2026-04-01",
        context_id=context_id,  # type: ignore[arg-type]
        decoder_name=decoder_name,  # type: ignore[arg-type]
        backend_type=backend_type,  # type: ignore[arg-type]
        quantization=quantization,  # type: ignore[arg-type]
        precision_warning=precision_warning,
        domain_status=domain_status,  # type: ignore[arg-type]
        prompt_sha256=prompt_sha256,
        index_version=index_version,
        concentration_um=concentration_um,
        n_repeats=n_repeats,
        cache_hit=cache_hit,
        timestamp_utc=FIXED_TS,
    )


def _make_toxicity(
    z: float,
    *,
    markers: list[str] | None = None,
    advisory_note: str | None = None,
) -> ToxicityAlert:
    if z <= 2.0:
        sev = "none"
        pan = False
        note = advisory_note or f"No elevated viability/stress confounder detected (Z={z:.2f})."
    elif z <= 3.0:
        sev = "moderate"
        pan = True
        note = advisory_note or f"Moderate cellular stress confounder alert (Z={z:.2f})."
    else:
        sev = "high"
        pan = True
        note = advisory_note or f"High pan-toxic cytotoxicity confounder alert (Z={z:.2f})."
    return ToxicityAlert(
        viability_stress_score=z,
        severity=sev,  # type: ignore[arg-type]
        is_pan_toxic_confounder=pan,
        stress_genes_triggered=markers or [],
        advisory_note=note,
    )


def _make_match(
    *,
    pert_id: str = "drug_everolimus",
    name: str = "Everolimus",
    modality: str = "small_molecule",
    context_id: str = "k562_aligned",
    concentration_um: float | None = 0.5,
    tau_score: float = 92.4,
    promiscuity_score: float = 0.04,
    stress_z: float = 0.45,
    stress_markers: list[str] | None = None,
    advisory_note: str | None = None,
    stage1_xsum: float | None = 4.21,
    stage1_xcos: float | None = 0.312,
    stage2_xsum: float | None = 3.15,
    stage2_xcos: float | None = 0.244,
    stage2_spearman: float | None = 0.198,
    target_specificity_score: float | None = None,
    moa: str | None = "mTOR inhibitor",
    clinical_phase: str | None = "Launched",
    known_targets: list[str] | None = None,
    matched_up: list[str] | None = None,
    matched_down: list[str] | None = None,
    provenance: ProvenanceBlock | None = None,
) -> MatchResult:
    prov = provenance or _make_provenance(context_id=context_id)
    tox = _make_toxicity(stress_z, markers=stress_markers, advisory_note=advisory_note)
    return MatchResult(
        perturbation_id=pert_id,
        name=name,
        modality=modality,  # type: ignore[arg-type]
        context_id=context_id,  # type: ignore[arg-type]
        concentration_um=concentration_um,
        stage1_xsum=stage1_xsum,
        stage1_xcos=stage1_xcos,
        stage2_xsum=stage2_xsum,
        stage2_xcos=stage2_xcos,
        stage2_spearman=stage2_spearman,
        tau_score=tau_score,
        promiscuity_score=promiscuity_score,
        viability_stress_score=stress_z,
        target_specificity_score=target_specificity_score,
        toxicity_alert=tox,
        moa=moa,
        clinical_phase=clinical_phase,
        known_targets=known_targets if known_targets is not None else ["MTOR", "FKBP1A"],
        matched_genes_up=matched_up if matched_up is not None else ["DDIT4", "SESN2", "ULK1"],
        matched_genes_down=matched_down if matched_down is not None else ["MYC", "EIF4EBP1"],
        provenance=prov,
    )


def _make_mode_a_response() -> ScreeningResponse:
    prov = _make_provenance(context_id="k562_aligned", decoder_name="tahoe")
    r1 = _make_match(
        pert_id="BRD-K001",
        name="Everolimus",
        tau_score=94.6,
        promiscuity_score=0.03,
        stress_z=0.30,
        clinical_phase="Launched",
        matched_up=["DDIT4", "SESN2", "ULK1"],
        matched_down=["MYC", "RPTOR"],
        provenance=prov,
    )
    r2 = _make_match(
        pert_id="BRD-K002",
        name="Torin-1",
        tau_score=84.2,
        promiscuity_score=0.18,
        stress_z=2.45,
        stress_markers=["CDKN1A", "ATF3"],
        clinical_phase="Phase 3",
        moa="ATP-competitive mTOR inhibitor",
        known_targets=["MTOR"],
        matched_up=["DDIT4", "TSC2"],
        matched_down=["MYC", "MLST8"],
        provenance=prov,
    )
    r3 = _make_match(
        pert_id="BRD-K003",
        name="Bortezomib",
        tau_score=61.0,
        promiscuity_score=0.22,
        stress_z=4.10,
        stress_markers=["HSPA1A", "DDIT3", "PMAIP1"],
        clinical_phase="Launched",
        moa="proteasome inhibitor",
        known_targets=["PSMB5"],
        matched_up=["DDIT4"],
        matched_down=["MYC"],
        provenance=prov,
    )
    diags = [
        CandidateDiagnostic(
            perturbation_id="BRD-K001",
            promiscuity_alert=False,
            smiles_canonical="CO[C@@H]1CC2CCC(C)C(O)(O2)C(=O)C(=O)N2CCCCC2",
            inchikey="HKVAMNSJSNDCOG-GZTJUZNOSA-N",
        ),
        CandidateDiagnostic(
            perturbation_id="BRD-K002",
            promiscuity_alert=True,
            smiles_canonical="CCC(=O)N1CCN(CC1)c1ccc(cc1)C(F)(F)F",
            inchikey="AKNNEGZIBPJZJG-UHFFFAOYSA-N",
        ),
        CandidateDiagnostic(
            perturbation_id="BRD-K003",
            promiscuity_alert=True,
            smiles_canonical="CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)c1cnccn1)B(O)O",
            inchikey="GXJABQQUPOEJTQ-IOSLPCCCSA-N",
        ),
    ]
    search_diag = SearchDiagnosticsModel(
        context_id="k562_aligned",
        index_version="v0.1.0",
        mode="search",
        query_origin="catalog_indexed",
        direction="mimic",
        rank_metric="stage1_xsum",
        top_n=150,
        tau_calibration_method="null_quantiles_all_vs_all",
        strict_sign=True,
        max_promiscuity_filter=None,
        clinical_phases_filter=["Launched", "Phase 3"],
        modalities_filter=["small_molecule"],
        exclude_high_toxicity=False,
        n_candidates_total=3191,
        n_candidates_eligible=2763,
        n_returned=3,
        n_query_genes_input=300,
        n_query_genes_matched=300,
        query_coverage=1.0,
        n_up_selected=150,
        n_down_selected=150,
        undersized_signature=False,
        background_policy="all_catalog_rows_excluding_self",
        background_n=3190,
        mixed_modality_background_diagnostic={"n_drugs": 2763, "n_crispr": 428},
        decoder_background_n={"tahoe": 2763, "k562": 428},
    )
    return ScreeningResponse(
        mode="mode_a_phenocopy",
        query_summary="CRISPRi knockdown MTOR (k562_aligned, mimic)",
        results=[r1, r2, r3],
        candidate_diagnostics=diags,
        diagnostics=search_diag,
        warnings=["Cross-modality screening executed on lineage-aligned shared_18127 space."],
        provenance=prov,
    )


def _make_mode_b_response() -> ScreeningResponse:
    prov = _make_provenance(context_id="tahoe_solid", decoder_name="tahoe")
    r_strong = _make_match(
        pert_id="BRD-REV1",
        name="Trametinib",
        context_id="tahoe_solid",
        tau_score=-96.2,
        promiscuity_score=0.05,
        stress_z=0.72,
        stage1_xsum=-5.12,
        stage1_xcos=-0.41,
        stage2_xsum=-4.03,
        stage2_xcos=-0.33,
        stage2_spearman=-0.29,
        moa="MEK inhibitor",
        known_targets=["MAP2K1", "MAP2K2"],
        matched_up=["FOXO3", "CDKN1B"],
        matched_down=["CCND1", "MYC", "DUSP6"],
        provenance=prov,
    )
    r_weak = _make_match(
        pert_id="BRD-REV2",
        name="MildReverser",
        context_id="tahoe_solid",
        tau_score=-41.5,
        promiscuity_score=0.02,
        stress_z=-0.10,
        stage1_xsum=-1.22,
        stage1_xcos=-0.12,
        moa="kinase modulator",
        known_targets=["CDK4"],
        matched_up=["FOXO3"],
        matched_down=["CCND1"],
        provenance=prov,
    )
    diags = [
        CandidateDiagnostic(
            perturbation_id="BRD-REV1",
            promiscuity_alert=False,
            smiles_canonical="CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
            inchikey="LIRYPHYGHXZJBZ-UHFFFAOYSA-N",
            aggravated_genes_up=["IL6", "VEGFA"],
            aggravated_genes_down=["TP53INP1"],
        ),
        CandidateDiagnostic(
            perturbation_id="BRD-REV2",
            promiscuity_alert=False,
            aggravated_genes_up=["IL6"],
            aggravated_genes_down=[],
        ),
    ]
    search_diag = SearchDiagnosticsModel(
        context_id="tahoe_solid",
        index_version="v0.1.0",
        mode="search",
        query_origin="external_signature",
        direction="reverse",
        rank_metric="stage1_xsum",
        top_n=150,
        tau_calibration_method="null_quantiles_all_vs_all",
        strict_sign=True,
        exclude_high_toxicity=True,
        max_promiscuity_filter=0.15,
        n_candidates_total=2763,
        n_candidates_eligible=2100,
        n_returned=2,
        n_query_genes_input=40,
        n_query_genes_matched=34,
        query_coverage=0.85,
        n_up_selected=18,
        n_down_selected=16,
        missing_genes=["FAKEGENE1", "LOC999999"],
        conflicting_genes=["AMBIG1"],
        undersized_signature=True,
        undersized_warning=(
            "Short signature (<150 genes/side): stage1_xsum attenuates |tau| toward 0."
        ),
        background_policy="all_catalog_rows",
        background_n=2763,
    )
    return ScreeningResponse(
        mode="mode_b_reversal",
        query_summary="NSCLC tumor vs normal signature reversal (CREEDS GSE51852)",
        results=[r_strong, r_weak],
        candidate_diagnostics=diags,
        diagnostics=search_diag,
        warnings=["Undersized query signature detected."],
        provenance=prov,
    )


def _make_mode_c_response(*, empty_soft_clamp: bool = False) -> ScreeningResponse:
    prov = _make_provenance(context_id="tahoe_solid", decoder_name="tahoe")
    if empty_soft_clamp:
        basal = [
            TargetBasalSummary(
                gene="GPNMB",
                desired_direction="down",
                basal_mean_expr=0.0013,
                basal_expressed_frac=0.0,
                basal_expr_source="controls_sample",
                n_catalog_rows_checked=2763,
                n_negative_lfc_rows=0,
                n_positive_lfc_rows=412,
                lfc_min=0.0,
                lfc_median=0.0,
                lfc_max=1.84,
                warning="Target basal expression is ~0; soft-clamp prevents negative LFC.",
            )
        ]
        results: list[MatchResult] = []
        cdiags: list[CandidateDiagnostic] = []
        warnings = ["No compound produced negative Stage 2 LFC for GPNMB in tahoe_solid."]
        summary = "Target modulation: GPNMB down (tahoe_solid)"
    else:
        basal = [
            TargetBasalSummary(
                gene="GPNMB",
                desired_direction="up",
                basal_mean_expr=0.0013,
                basal_expressed_frac=0.02,
                basal_expr_source="controls_sample",
                n_catalog_rows_checked=2763,
                n_negative_lfc_rows=0,
                n_positive_lfc_rows=412,
                lfc_min=0.0,
                lfc_median=0.0,
                lfc_max=1.84,
                warning="Low basal mean_expr=0.0013 in tahoe_solid controls.",
            )
        ]
        results = [
            _make_match(
                pert_id="BRD-MC1",
                name="Trametinib",
                context_id="tahoe_solid",
                tau_score=99.4,
                target_specificity_score=6.42,
                stage1_xsum=None,
                stage1_xcos=None,
                stage2_xsum=1.84,
                stage2_xcos=None,
                stage2_spearman=None,
                moa="MEK inhibitor",
                known_targets=["MAP2K1", "MAP2K2"],
                matched_up=["GPNMB"],
                matched_down=[],
                provenance=prov,
            )
        ]
        cdiags = [
            CandidateDiagnostic(
                perturbation_id="BRD-MC1",
                promiscuity_alert=False,
                target_details=[
                    TargetDetailModel(
                        gene="GPNMB",
                        desired_sign=1,
                        stage2_lfc=1.84,
                        stage1_weight=0.73,
                    )
                ],
            )
        ]
        warnings = []
        summary = "Target modulation: GPNMB up (tahoe_solid)"

    sdiag = SearchDiagnosticsModel(
        context_id="tahoe_solid",
        index_version="v0.1.0",
        mode="target_modulators",
        query_origin="target_modulation",
        direction=None,
        rank_metric="target_specificity",
        top_n=None,
        tau_calibration_method="same_decoder_catalog_percentile",
        strict_sign=True,
        modalities_filter=["small_molecule"],
        exclude_high_toxicity=True,
        n_candidates_total=2763,
        n_candidates_eligible=0 if empty_soft_clamp else 412,
        n_returned=len(results),
        n_query_genes_input=1,
        n_query_genes_matched=1,
        query_coverage=1.0,
        n_up_selected=0 if empty_soft_clamp else 1,
        n_down_selected=1 if empty_soft_clamp else 0,
        undersized_signature=False,
        background_policy="same_decoder_catalog_percentile",
        background_n=2762,
        decoder_background_n={"tahoe": 2762},
    )
    return ScreeningResponse(
        mode="mode_c_target_modulation",
        query_summary=summary,
        results=results,
        candidate_diagnostics=cdiags,
        diagnostics=sdiag,
        target_basal_summaries=basal,
        warnings=warnings,
        provenance=prov,
    )


def _make_simulation_response(*, with_search: bool = False) -> SimulationResponse:
    combo_spec = PerturbationSpec(
        modality="combinatorial",
        context_id="k562_aligned",
        decoder_name="tahoe",
        components=[
            PerturbationSpec(
                modality="small_molecule",
                context_id="k562_aligned",
                decoder_name="tahoe",
                drug_name="NovelAnalog-42",
                smiles="CC(=O)Oc1ccccc1C(=O)O",
                concentration_um=1.0,
            ),
            PerturbationSpec(
                modality="crispr_knockdown",
                context_id="k562_aligned",
                decoder_name="tahoe",
                gene_symbol="MTOR",
            ),
        ],
    )
    sim_prov = _make_provenance(
        context_id="k562_aligned",
        decoder_name="tahoe",
        backend_type="local_transformers",
        quantization="nf4",
        domain_status="zero_shot_OOD",
        prompt_sha256=SAMPLE_SHA256,
        index_version=None,
        concentration_um=1.0,
        n_repeats=5,
        cache_hit=False,
    )
    genes = [f"GENE{i}" for i in range(25)]
    lfcs = [(i - 12) * 0.21 for i in range(25)]
    exprs = [max(0.0, 1.5 + val) for val in lfcs]
    pred = PerturbationPrediction(
        spec=combo_spec,
        stage1_up=["GENE24", "GENE23", "DDIT4"],
        stage1_down=["GENE0", "GENE1", "MYC"],
        genes=genes,
        predicted_lfc=lfcs,
        predicted_expr=exprs,
        n_repeats=5,
        provenance=sim_prov,
        toxicity=_make_toxicity(2.65, markers=["CDKN1A", "DDIT3"]),
    )
    return SimulationResponse(
        prediction=pred,
        search_results=_make_mode_a_response() if with_search else None,
        cache_hits=2,
        cache_misses=3,
        warnings=[
            "Live combinatorial simulation is zero_shot_OOD.",
            "Live combinatorial simulation is zero_shot_OOD.",  # intentional dup
        ],
    )


def _make_explanation(
    *,
    context_id: str = "k562_aligned",
    pert_id: str = "BRD-K001",
    name: str = "Everolimus",
    enrichment: dict[str, Any] | None = None,
    literature: dict[str, Any] | None = None,
    privacy_notice: str | None = (
        "Third-Party Network Notice: gene symbols sent to Enrichr and Europe PMC."
    ),
) -> ExplainMatchResponse:
    prov = _make_provenance(context_id=context_id, decoder_name="tahoe")
    cand = _make_match(
        pert_id=pert_id,
        name=name,
        context_id=context_id,
        tau_score=94.6,
        provenance=prov,
    )
    cdiag = CandidateDiagnostic(
        perturbation_id=pert_id,
        promiscuity_alert=False,
        smiles_canonical="CO[C@@H]1CC2CCC(C)C(O)(O2)",
        inchikey="HKVAMNSJSNDCOG-GZTJUZNOSA-N",
        aggravated_genes_up=["FOS"],
        aggravated_genes_down=[],
    )
    return ExplainMatchResponse(
        context_id=context_id,  # type: ignore[arg-type]
        query_label="MTOR CRISPRi knockdown",
        candidate=cand,
        candidate_diagnostic=cdiag,
        leading_edge_up=["DDIT4", "SESN2", "ULK1"],
        leading_edge_down=["MYC", "RPTOR"],
        aggravated_genes_up=["FOS"],
        aggravated_genes_down=[],
        broad_hub_metadata={
            "perturbation_id": pert_id,
            "name": name,
            "modality": "small_molecule",
            "smiles_canonical": "CO[C@@H]1CC2CCC(C)C(O)(O2)",
            "inchikey": "HKVAMNSJSNDCOG-GZTJUZNOSA-N",
            "concentration_um": 0.5,
            "moa": "mTOR inhibitor",
            "clinical_phase": "Launched",
            "inclusion_tier": "core_clinical",
            "known_targets": ["MTOR", "FKBP1A"],
            "merged_synonyms": ["RAD001", "Afinitor"],
            "benchmark_alias": "everolimus",
            "stage2_l2_norm": 14.327,
        },
        enrichment=enrichment,
        literature=literature,
        toxicity_alert=cand.toxicity_alert,
        provenance=prov,
        third_party_privacy_notice=privacy_notice,
    )


# ---------------------------------------------------------------------------
# 1. DAG boundary, zero-network & ReportRenderer Protocol contract
# ---------------------------------------------------------------------------


def test_reports_dag_and_zero_network_imports() -> None:
    """``src/phenocel/reports/`` imports ONLY approved stdlib modules and ``phenocel.schemas``."""
    allowed_stdlib = {
        "__future__",
        "collections.abc",
        "datetime",
        "html",
        "json",
        "math",
        "pathlib",
        "re",
        "typing",
        "urllib.parse",
    }
    forbidden_network = {
        "socket",
        "http",
        "urllib.request",
        "ssl",
        "subprocess",
        "ftplib",
        "smtplib",
        "asyncio",
        "webbrowser",
        "httpx",
        "requests",
    }
    py_files = sorted(REPORTS_DIR.glob("*.py"))
    assert {p.name for p in py_files} == {"__init__.py", "html_export.py"}

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name in allowed_stdlib, f"Disallowed import: {alias.name}"
                    assert alias.name.split(".", 1)[0] not in forbidden_network
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                allowed_internal = {"phenocel.schemas"}
                if py_file.name == "__init__.py":
                    allowed_internal.add("phenocel.reports.html_export")
                assert mod in allowed_stdlib or mod in allowed_internal, (
                    f"Disallowed from-import in {py_file.name}: {mod}"
                )


def test_report_renderer_protocol_parity() -> None:
    """``render_html_report`` satisfies ``ReportRenderer`` at runtime and statically."""
    renderer: ReportRenderer = render_html_report
    assert isinstance(render_html_report, ReportRenderer)
    assert callable(renderer)
    assert set(reports_pkg.__all__) == {
        "STRINGDB_MAX_GENES",
        "STRINGDB_SPECIES_HUMAN",
        "build_html_report",
        "build_stringdb_url",
        "render_html_report",
    }
    assert STRINGDB_SPECIES_HUMAN == 9606
    assert STRINGDB_MAX_GENES == 20


# ---------------------------------------------------------------------------
# 2. Mode A ScreeningResponse
# ---------------------------------------------------------------------------


def test_mode_a_screening_report() -> None:
    resp = _make_mode_a_response()
    doc = build_html_report(resp, title="MTOR Phenocopy Screen")

    assert doc.startswith("<!DOCTYPE html>\n")
    assert "MTOR Phenocopy Screen" in doc
    assert RESEARCH_USE_ONLY_NOTICE in doc
    assert "k562_aligned" in doc
    assert "in_distribution" in doc
    assert "Everolimus" in doc
    assert "Torin-1" in doc
    assert "Bortezomib" in doc
    assert "HKVAMNSJSNDCOG-GZTJUZNOSA-N" in doc
    assert "CO[C@@H]1CC2CCC(C)C(O)(O2)C(=O)C(=O)N2CCCCC2" in doc
    # Dual-space scores & badges across all 3 toxicity levels
    assert 'data-tox-severity="none"' in doc
    assert 'data-tox-severity="moderate"' in doc
    assert 'data-tox-severity="high"' in doc
    assert 'data-promiscuity-alert="true"' in doc
    assert 'data-promiscuity-alert="false"' in doc
    assert "stage1_xsum" in doc
    assert "stage2_spearman" in doc
    assert "Concordant ↑" in doc
    assert "Concordant ↓" in doc
    assert "Mimic strength (highest τ first)" in doc
    assert '<svg class="chart-svg" role="img"' in doc
    assert "https://string-db.org/cgi/network?identifiers=" in doc
    assert "species=9606" in doc
    assert "caller_identity=phenocel" in doc
    # Provenance & S3C methodological footnote metrics
    assert "rev-2026-04-01" in doc
    assert "~49%" in doc
    assert "17.2&times; MRR collapse" in doc
    assert "0.1255" in doc and "0.0073" in doc and "p=0.0415" in doc
    assert "0.5910" in doc and "0.6353" in doc and "0.5323" in doc
    assert "0.0535" in doc and "0.0179" in doc
    assert "0.2700" in doc and "0.3163" in doc and "0.1430" in doc
    assert "0.5549" in doc and "0.5053" in doc
    assert "10.92 ms" in doc and "676.2 ms" in doc
    assert "shared intrinsic" in doc and "frac_cytotoxic_moa" in doc


# ---------------------------------------------------------------------------
# 3. Mode B ScreeningResponse (Architect Refinement #1: negative tau = potency)
# ---------------------------------------------------------------------------


def test_mode_b_reversal_directional_semantics() -> None:
    resp = _make_mode_b_response()
    doc = build_html_report(resp, title="NSCLC Reversal")

    assert 'data-direction="reverse"' in doc
    assert "Reversal strength (most negative τ first)" in doc
    assert "Strongest Reversal τ" in doc
    assert "-96.20" in doc
    assert "Strong reversal" in doc
    assert "Weak reversal" in doc
    assert "← −100 Stronger reversal potency" in doc
    # Reversed vs aggravated gene labels
    assert "Therapeutically reversed genes" in doc
    assert "Rescued ↑" in doc
    assert "Suppressed ↓" in doc
    assert "Aggravated disease genes" in doc
    assert "Aggravated ↑" in doc
    assert "Aggravated ↓" in doc
    assert "IL6" in doc and "VEGFA" in doc and "TP53INP1" in doc
    # Undersized signature & gene hygiene
    assert "undersized_signature=True" in doc
    assert "attenuates |tau| toward 0" in doc
    assert "FAKEGENE1" in doc
    assert "AMBIG1" in doc


# ---------------------------------------------------------------------------
# 4. Mode C ScreeningResponse (populated + empty soft-clamp)
# ---------------------------------------------------------------------------


def test_mode_c_populated_and_empty_soft_clamp() -> None:
    pop = _make_mode_c_response(empty_soft_clamp=False)
    doc_pop = build_html_report(pop, title="GPNMB Up")
    assert "Mode C Target Basal Expression" in doc_pop
    assert "GPNMB" in doc_pop
    assert "6.42" in doc_pop
    assert "target_details" in doc_pop
    assert "Target modulation ↑" in doc_pop
    assert "Mode C Per-Candidate Target Stage 2 LFC" in doc_pop
    assert "Soft-Clamp / Low-Basal Expression Alert" in doc_pop
    assert "callout-warn" in doc_pop
    assert '<span class="badge badge-tox-mod">Soft-Clamp (0 neg LFC)</span>' in doc_pop
    assert "0.0013" in doc_pop

    empty = _make_mode_c_response(empty_soft_clamp=True)
    doc_empty = build_html_report(empty, title="GPNMB Down")
    assert "No eligible candidates returned (0 rows)" in doc_empty
    assert "callout-danger" in doc_empty
    assert '<span class="badge badge-tox-high">Soft-Clamp (0 neg LFC)</span>' in doc_empty
    assert "Soft-Clamp (0 neg LFC)" in doc_empty
    assert "LOW (&lt;0.10)" in doc_empty
    assert "soft-clamp prevents negative LFC" in doc_empty
    assert "if (!a.hasSpec)" in doc_pop
    assert RESEARCH_USE_ONLY_NOTICE in doc_empty
    assert "Primary Screening Provenance" in doc_empty
    assert "Methodological Limitations" in doc_empty


# ---------------------------------------------------------------------------
# 5. SimulationResponse standalone & combined (NOTE-7 zero_shot_OOD preservation)
# ---------------------------------------------------------------------------


def test_simulation_standalone_combinatorial_and_nf4_warning() -> None:
    sim = _make_simulation_response(with_search=False)
    doc = build_html_report(sim, title="Combo OOD Simulation")

    assert 'data-domain-status="zero_shot_OOD"' in doc
    assert "NovelAnalog-42" in doc
    assert "CC(=O)Oc1ccccc1C(=O)O" in doc
    assert "Combinatorial Components (2 atomic)" in doc
    assert "nf4 (quantized)" in doc
    assert "Quantized Precision Notice (nf4)" in doc
    assert "fidelity loss relative to bf16" in doc
    assert SAMPLE_SHA256 in doc
    assert "2 hits / 3 misses" in doc
    assert "local_transformers" in doc
    assert "Predicted Cytotoxicity / Viability Stress" in doc
    assert "CDKN1A" in doc and "DDIT3" in doc
    assert "Inspect Stage 1 genes in STRING-db" in doc
    assert "Top-20 Simulated Stage 2 |LFC| Genes" in doc
    # Deduplicated SimulationResponse.warnings (appears once in warning list)
    assert doc.count("<li>Live combinatorial simulation is zero_shot_OOD.</li>") == 1
    assert "Catalog Search Results for Simulated Query" not in doc


def test_simulation_combined_preserves_zero_shot_ood_note7() -> None:
    sim = _make_simulation_response(with_search=True)
    doc = build_html_report(sim, title="Combo OOD + Catalog")

    idx_header_ood = doc.index('data-domain-status="zero_shot_OOD"')
    idx_sim_sec = doc.index('id="simulation"')
    idx_cat_sec = doc.index('id="sim-catalog"')
    assert idx_header_ood < idx_sim_sec < idx_cat_sec
    assert "Catalog Search Results for Simulated Query" in doc
    assert "Query: zero_shot_OOD" in doc
    assert "Catalog: in_distribution" in doc
    # Both provenance blocks explicitly rendered
    assert "Primary Simulated Query Provenance (prediction.provenance)" in doc
    assert "Secondary Reference Catalog Provenance (search_results.provenance)" in doc
    assert "Everolimus" in doc


# ---------------------------------------------------------------------------
# 6. Sequence[MatchResult] (populated, tuple, mixed context, Architect #3, empty)
# ---------------------------------------------------------------------------


def test_promiscuity_threshold_parity_with_guardrails() -> None:
    """Architect Refinement #3: local threshold mirrors ``guardrails`` exactly."""
    assert html_export._PROMISCUITY_ALERT_THRESHOLD == guardrails.PROMISCUITY_ALERT_THRESHOLD
    assert guardrails.promiscuity_alert(0.15) is True
    assert guardrails.promiscuity_alert(0.1499) is False

    r_exact = _make_match(
        pert_id="P-EXACT",
        name="BoundaryHit",
        context_id="k562_aligned",
        tau_score=75.0,
        promiscuity_score=0.15,
    )
    r_below = _make_match(
        pert_id="P-BELOW",
        name="SelectiveHit",
        context_id="tahoe_solid",
        tau_score=-62.5,
        promiscuity_score=0.1499,
        provenance=_make_provenance(context_id="tahoe_solid"),
    )
    # Pass as tuple (arbitrary Sequence[MatchResult]) with mixed contexts
    doc = build_html_report((r_exact, r_below), title="Raw Mixed List")

    assert "Mixed Context / Provenance List Notice" in doc
    assert "Provenance Record #1" in doc
    assert "Provenance Record #2" in doc
    assert 'data-direction="neutral"' in doc
    assert "+ mimic / − reverse" in doc
    assert 'data-prom="0.150000" data-prom-alert="1"' in doc
    assert 'data-prom="0.149900" data-prom-alert="0"' in doc
    assert "0.150 · ALERT" in doc
    assert "0.150" in doc


def test_empty_match_list_report() -> None:
    doc = build_html_report([], title="Empty List Report")
    assert "empty_result_list" in doc
    assert "No eligible candidates returned (0 rows)" in doc
    assert RESEARCH_USE_ONLY_NOTICE in doc
    assert "Methodological Limitations" in doc


# ---------------------------------------------------------------------------
# 7. ExplainMatchResponse dossier & Architect Refinement #2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status",
    ["offline", "skipped_empty", "timeout", "rate_limited", "http_error", "invalid_response"],
)
def test_explanation_degraded_statuses(status: str) -> None:
    resp = _make_mode_a_response()
    exp = _make_explanation(
        enrichment={
            "provider": "enrichr",
            "status": status,
            "query_genes": ["DDIT4", "MYC"],
            "terms": [],
            "library_or_sources": ["MSigDB_Hallmark_2020"],
            "error_message": f"Simulated {status} failure",
        },
        literature={
            "provider": "europe_pmc",
            "status": status,
            "query_terms": ["Everolimus", "MTOR"],
            "query_string": '"Everolimus" AND "MTOR"',
            "hits": [],
            "hit_count": 0,
            "error_message": f"Simulated {status} lit failure",
        },
    )
    doc = build_html_report(resp, explanation=exp)
    assert f"Degraded / Skipped Enrichment ({status})" in doc
    assert f"Degraded / Skipped Literature ({status})" in doc
    assert f"Simulated {status} failure" in doc
    assert "Third-Party Network &amp; Privacy Notice" in doc


def test_explanation_ok_links_and_cross_context_note() -> None:
    # Primary payload is tahoe_solid (BRD-REV1, BRD-REV2); dossier is k562_aligned (BRD-K001)
    resp = _make_mode_b_response()
    exp = _make_explanation(
        context_id="k562_aligned",
        pert_id="BRD-K001",
        name="Everolimus",
        enrichment={
            "provider": "gprofiler",
            "status": "ok",
            "query_genes": ["DDIT4", "SESN2", "MYC"],
            "library_or_sources": ["GO:BP", "REAC"],
            "source_version": "e111_eg58_p18",
            "background_scope": "annotated",
            "terms": [
                {
                    "source": "REAC",
                    "term_id": "REAC:R-HSA-165159",
                    "term_name": "MTOR signalling",
                    "p_value": 1.2e-6,
                    "adjusted_p_value": 3.4e-4,
                    "odds_ratio": 18.5,
                    "combined_score": 214.2,
                    "intersection_size": 3,
                    "term_size": 41,
                    "significant": True,
                    "overlapping_genes": ["DDIT4", "SESN2", "MYC"],
                }
            ],
        },
        literature={
            "provider": "europe_pmc",
            "status": "ok",
            "query_terms": ["Everolimus", "MTOR"],
            "query_string": '"Everolimus" AND "MTOR"',
            "hit_count": 2,
            "source_version": "6.9",
            "hits": [
                {
                    "record_id": "28418020",
                    "source": "MED",
                    "pmid": "28418020",
                    "title": "Everolimus inhibits mTORC1 in myeloid cells",
                    "author_string": "Doe J, Roe A",
                    "journal_title": "Blood",
                    "pub_year": 2024,
                    "doi": "http://dx.doi.org/10.1038/nm.4306",
                },
                {
                    "record_id": "PPR123456",
                    "source": "PPR",
                    "pmid": "99999999",  # MUST NOT get PubMed link when source != MED
                    "title": "Preprint record without MED source",
                    "doi": "doi:10.1101/2026.01.01.000001",
                },
            ],
        },
    )
    doc = build_html_report(resp, explanation=exp)
    # Architect Refinement #2: always shows explanation.context_id & provenance + clean notes
    assert "Explanation Dossier Provenance" in doc
    assert "context: k562_aligned" in doc
    assert "Cross-context dossier" in doc
    assert "Cross-candidate dossier" in doc
    # Enrichment & Broad Hub metadata
    assert "MTOR signalling" in doc
    assert "REAC:R-HSA-165159" in doc
    assert "1.20e-06" in doc
    assert "RAD001" in doc and "Afinitor" in doc and "14.3270" in doc
    # Validated outgoing links
    assert 'href="https://pubmed.ncbi.nlm.nih.gov/28418020/"' in doc
    assert "pubmed.ncbi.nlm.nih.gov/99999999" not in doc
    assert 'href="https://europepmc.org/article/MED/28418020"' in doc
    assert 'href="https://europepmc.org/article/PPR/PPR123456"' in doc
    assert 'href="https://doi.org/10.1038/nm.4306"' in doc
    assert 'href="https://doi.org/10.1101/2026.01.01.000001"' in doc
    assert 'rel="noopener noreferrer"' in doc


# ---------------------------------------------------------------------------
# 8. build_stringdb_url
# ---------------------------------------------------------------------------


def test_build_stringdb_url_contract() -> None:
    url = build_stringdb_url(["mtor", " RPTOR ", "MTOR", "", "   ", "mlst8"])
    assert url == (
        "https://string-db.org/cgi/network"
        "?identifiers=MTOR%0dRPTOR%0dMLST8&species=9606&caller_identity=phenocel"
    )

    capped = build_stringdb_url([f"G{i}" for i in range(30)], max_genes=3)
    assert capped is not None
    assert "identifiers=G0%0dG1%0dG2&" in capped

    encoded = build_stringdb_url(["HLA-A", "GENE/1", "A&B=C"], caller_identity="my app/1")
    assert encoded is not None
    assert "HLA-A%0dGENE%2F1%0dA%26B%3DC" in encoded
    assert "caller_identity=my%20app%2F1" in encoded

    assert build_stringdb_url([]) is None
    assert build_stringdb_url(["", "   "]) is None

    with pytest.raises(ValueError, match="max_genes"):
        build_stringdb_url(["MTOR"], max_genes=0)
    with pytest.raises(ValueError, match="species"):
        build_stringdb_url(["MTOR"], species=0)
    with pytest.raises(ValueError, match="species"):
        build_stringdb_url(["MTOR"], species=True)
    with pytest.raises(TypeError, match="sequence"):
        build_stringdb_url("MTOR")


# ---------------------------------------------------------------------------
# 9. Offline self-containment
# ---------------------------------------------------------------------------


def test_offline_self_containment_zero_external_assets() -> None:
    docs = [
        build_html_report(_make_mode_a_response()),
        build_html_report(_make_mode_b_response()),
        build_html_report(_make_mode_c_response(empty_soft_clamp=False)),
        build_html_report(_make_simulation_response(with_search=True)),
        build_html_report([]),
    ]
    for doc in docs:
        assert not re.search(r"<script[^>]+src\s*=", doc, re.IGNORECASE)
        assert not re.search(
            r"<link[^>]+href\s*=\s*['\"]?https?://", doc, re.IGNORECASE
        )
        assert not re.search(
            r"<img[^>]+src\s*=\s*['\"]?https?://", doc, re.IGNORECASE
        )
        assert not re.search(r"@import\b", doc, re.IGNORECASE)
        assert not re.search(r"url\(\s*['\"]?https?://", doc, re.IGNORECASE)
        # Ensure inline <script> has zero innerHTML or raw HTML injection APIs
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", doc, re.DOTALL | re.IGNORECASE)
        assert len(scripts) == 1
        js = scripts[0]
        assert "innerHTML" not in js
        assert "outerHTML" not in js
        assert "document.write" not in js
        assert "insertAdjacentHTML" not in js
        # Zero http:// strings anywhere in document
        assert "http://" not in doc


# ---------------------------------------------------------------------------
# 10. Anti-XSS & malicious URL safety
# ---------------------------------------------------------------------------


def test_anti_xss_and_malicious_url_sanitization() -> None:
    xss_script = '<script>alert("xss")</script>'
    xss_img = '"><img src=x onerror=alert(1)>'
    xss_break = "</script><svg onload=alert(1)>"
    js_url = "javascript:alert(1)"

    prov = _make_provenance(context_id="tahoe_solid")
    evil_match = _make_match(
        pert_id=f"ID-{xss_img}",
        name=f"Drug {xss_script}",
        context_id="tahoe_solid",
        moa=f"MoA {xss_break}",
        clinical_phase=f"Phase {xss_img}",
        advisory_note=f"Note {xss_script}",
        stress_z=3.5,
        stress_markers=[xss_img],
        known_targets=[xss_script],
        matched_up=[xss_break],
        matched_down=[xss_img],
        provenance=prov,
    )
    evil_diag = CandidateDiagnostic(
        perturbation_id=evil_match.perturbation_id,
        promiscuity_alert=True,
        smiles_canonical=f"CCC{xss_img}",
        inchikey=f"IK-{xss_script}",
        aggravated_genes_up=[xss_script],
        aggravated_genes_down=[xss_break],
    )
    sdiag = SearchDiagnosticsModel(
        context_id="tahoe_solid",
        index_version="v0.1.0",
        mode="search",
        query_origin="external_signature",
        direction="reverse",
        rank_metric="stage1_xsum",
        top_n=150,
        tau_calibration_method="null_quantiles_all_vs_all",
        strict_sign=True,
        exclude_high_toxicity=False,
        n_candidates_total=10,
        n_candidates_eligible=1,
        n_returned=1,
        n_query_genes_input=2,
        n_query_genes_matched=2,
        query_coverage=1.0,
        n_up_selected=1,
        n_down_selected=1,
        missing_genes=[xss_script],
        conflicting_genes=[xss_img],
        undersized_signature=True,
        undersized_warning=f"Warn {xss_break}",
        background_policy="all_catalog_rows",
        background_n=10,
    )
    resp = ScreeningResponse(
        mode="mode_b_reversal",
        query_summary=f"Summary {xss_script} {xss_img}",
        results=[evil_match],
        candidate_diagnostics=[evil_diag],
        diagnostics=sdiag,
        warnings=[f"Warning {xss_script}", js_url],
        provenance=prov,
    )
    exp = _make_explanation(
        context_id="tahoe_solid",
        pert_id=evil_match.perturbation_id,
        name=evil_match.name,
        enrichment={
            "provider": "enrichr",
            "status": "ok",
            "query_genes": [xss_script],
            "terms": [
                {
                    "source": xss_img,
                    "term_id": xss_break,
                    "term_name": f"Pathway {xss_script}",
                    "p_value": 0.001,
                    "overlapping_genes": [xss_img],
                }
            ],
        },
        literature={
            "provider": "europe_pmc",
            "status": "ok",
            "query_terms": [xss_script],
            "query_string": xss_break,
            "hit_count": 3,
            "hits": [
                {
                    "record_id": js_url,
                    "source": "MED",
                    "pmid": js_url,
                    "title": f"Paper {xss_script} {xss_img}",
                    "doi": js_url,
                },
                {
                    "record_id": "../evil",
                    "source": "MED",
                    "pmid": "12345 onclick=alert(1)",
                    "title": f"Paper2 {xss_break}",
                    "doi": "data:text/html,<script>alert(1)</script>",
                },
                {
                    "record_id": "ok123",
                    "source": "MED",
                    "pmid": "123456",
                    "title": "Paper with space in DOI",
                    "doi": "10.1000/bad doi",
                },
            ],
        },
    )
    doc = build_html_report(resp, title=f"Title {xss_script} {xss_img}", explanation=exp)

    assert xss_script not in doc
    assert "<img src=x" not in doc
    assert "<svg onload=" not in doc
    assert 'href="javascript:' not in doc.lower()
    assert 'href="data:' not in doc.lower()
    assert "doi.org/10.1000/bad" not in doc
    # Verify escaped forms were actually rendered as inert text (not live tags/attrs)
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in doc
    assert "&quot;&gt;&lt;img src=x onerror=alert(1)&gt;" in doc
    # Still only the single static <script> tag pair
    assert doc.count("<script>") == 1
    assert doc.count("</script>") == 1

    # Strict HTMLParser audit across every tag and attribute in the document
    class _SafetyAuditParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=False)
            self.script_count = 0
            self.img_count = 0
            self.event_attrs: list[tuple[str, str]] = []
            self.unsafe_hrefs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            low_tag = tag.lower()
            if low_tag == "script":
                self.script_count += 1
            elif low_tag == "img":
                self.img_count += 1
            for attr_name, attr_val in attrs:
                low_attr = attr_name.lower()
                if low_attr.startswith("on"):
                    self.event_attrs.append((low_tag, low_attr))
                if low_attr == "href" and attr_val is not None:
                    val = attr_val.strip()
                    if not (val.startswith("https://") or val.startswith("#")):
                        self.unsafe_hrefs.append(val)

    parser = _SafetyAuditParser()
    parser.feed(doc)
    parser.close()
    assert parser.script_count == 1
    assert parser.img_count == 0
    assert parser.event_attrs == []
    assert parser.unsafe_hrefs == []


def test_url_edge_cases_and_all_simulation_modalities() -> None:
    assert html_export._build_epmc_url("MED", ".") is None
    assert html_export._build_epmc_url("MED", "..") is None
    assert html_export._build_epmc_url("..", "12345") is None
    assert html_export._build_pubmed_url("MED", "1234567890123") is None
    assert html_export._build_pubmed_url("MED", "123456789012") == (
        "https://pubmed.ncbi.nlm.nih.gov/123456789012/"
    )
    assert html_export._build_doi_url("https://doi.org/10.1000/xyz_1") == (
        "https://doi.org/10.1000/xyz_1"
    )
    assert html_export._build_doi_url("http://evil.example/10.1000/xyz") is None

    # All atomic PerturbationSpec modalities + int8 quantization warning
    specs = [
        PerturbationSpec(
            modality="small_molecule",
            context_id="tahoe_solid",
            decoder_name="tahoe",
            drug_name="TestDrug",
            smiles="CCO",
            concentration_um=0.5,
        ),
        PerturbationSpec(
            modality="crispr_knockdown",
            context_id="k562_aligned",
            decoder_name="k562",
            gene_symbol="ABL1",
        ),
        PerturbationSpec(
            modality="cytokine",
            context_id="k562_aligned",
            decoder_name="parse",
            gene_symbol="IFNG",
        ),
        PerturbationSpec(
            modality="clinical",
            context_id="tahoe_solid",
            decoder_name="tisch",
            treatment_name="Anti-PD1",
        ),
    ]
    for spec in specs:
        prov = _make_provenance(
            context_id=spec.context_id,
            decoder_name=spec.decoder_name,
            backend_type="remote_http",
            quantization="int8",
            domain_status="zero_shot_OOD",
            prompt_sha256=SAMPLE_SHA256,
        )
        pred = PerturbationPrediction(
            spec=spec,
            stage1_up=["STAT1"],
            stage1_down=["MYC"],
            genes=["STAT1", "MYC"],
            predicted_lfc=[1.2, -0.8],
            predicted_expr=[2.4, 0.4],
            n_repeats=5,
            provenance=prov,
            toxicity=_make_toxicity(0.2),
        )
        sim = SimulationResponse(prediction=pred, cache_hits=1, cache_misses=0)
        doc = build_html_report(sim, title=f"Sim {spec.modality}")
        assert spec.modality in doc
        assert "Quantized Precision Notice (int8)" in doc
        assert 'data-domain-status="zero_shot_OOD"' in doc

    # Mode A antagonist (direction="reverse") must also use reversal sign semantics
    mode_a_rev = _make_mode_a_response().model_copy(
        update={
            "diagnostics": _make_mode_a_response().diagnostics.model_copy(
                update={"direction": "reverse"}
            )
        }
    )
    doc_ant = build_html_report(mode_a_rev)
    assert 'data-direction="reverse"' in doc_ant
    assert "Reversal strength (most negative τ first)" in doc_ant

    # Explanation with None enrichment/literature and empty cached results
    exp_none = _make_explanation(enrichment=None, literature=None, privacy_notice=None)
    doc_none = build_html_report(_make_mode_a_response(), explanation=exp_none)
    assert "enrichment_provider='none'" in doc_none
    assert "include_literature=False" in doc_none
    assert "Third-Party Network &amp; Privacy Notice" not in doc_none

    exp_empty = _make_explanation(
        enrichment={"provider": "enrichr", "status": "cached", "terms": [], "from_cache": True},
        literature={"provider": "europe_pmc", "status": "ok", "hits": [], "hit_count": 0},
    )
    doc_empty = build_html_report(_make_mode_a_response(), explanation=exp_empty)
    assert "0 pathway terms returned" in doc_empty
    assert "0 matching literature records" in doc_empty


def test_cr_normalization_and_balanced_svg_titles(tmp_path: Path) -> None:
    resp = _make_mode_a_response().model_copy(
        update={"warnings": ["Line one\r\nLine two\rLine three"]}
    )
    out = render_html_report(resp, tmp_path / "crlf_guard.html")
    raw = out.read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    # Every inline SVG has role="img", <title>, and <desc>
    svgs = re.findall(r"<svg\b.*?</svg>", text, re.DOTALL)
    assert len(svgs) >= 2
    for svg in svgs:
        assert 'role="img"' in svg
        assert "<title " in svg
        assert "<desc " in svg


# ---------------------------------------------------------------------------
# 11. render_html_report I/O, LF line endings & invalid input handling
# ---------------------------------------------------------------------------


def test_render_html_report_writes_nested_utf8_lf_and_validates(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "dir" / "report.html"
    resp = _make_mode_a_response()

    written = render_html_report(resp, str(target), title="  Trimmed Title  ")
    assert isinstance(written, Path)
    assert written == target
    assert written.is_file()

    raw_bytes = written.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert b"\r" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert "<title>Trimmed Title</title>" in text
    assert text.endswith("</html>\n")

    with pytest.raises(ValueError, match="title"):
        build_html_report(resp, title="   ")
    with pytest.raises(ValueError, match="output_path"):
        render_html_report(resp, "   ")
    with pytest.raises(TypeError, match="payload"):
        build_html_report("not a payload")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="payload"):
        build_html_report(b"bytes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MatchResult"):
        build_html_report(["bad_item"])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="explanation"):
        build_html_report(resp, explanation={"not": "model"})  # type: ignore[arg-type]
