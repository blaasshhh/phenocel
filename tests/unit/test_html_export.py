"""Unit tests for PhenoCel v0.2 compact self-contained HTML5 report generator."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

from phenocel.mcp.service import ReportRenderer
from phenocel.reports import (
    STRINGDB_MAX_GENES,
    STRINGDB_SPECIES_HUMAN,
    build_html_report,
    build_opentargets_url,
    build_stringdb_url,
    render_html_report,
)
from phenocel.schemas import (
    MRNA_VS_ENZYMATIC_NOTICE,
    RESEARCH_USE_ONLY_NOTICE,
    RESEARCH_USE_ONLY_NOTICE_V2,
    ArtifactHandle,
    CandidateDiagnostic,
    ExplainMatchResponse,
    ExplainMatchResponseV2,
    FunctionalPathwayResult,
    MatchResult,
    MatchResultV2,
    MultiLineConsensus,
    PerturbationPrediction,
    PerturbationSpec,
    PerturbationSpecV2,
    ProvenanceBlock,
    ProvenanceBlockV2,
    QueryConfidence,
    ScreeningResponse,
    ScreeningResponseV2,
    SearchDiagnosticsModel,
    SimulationResponse,
    SimulationSummaryResponse,
    TargetBasalSummary,
    TargetBasalSummaryV2,
    ToxicityAlert,
    ViabilityAssessment,
)

REPORTS_DIR = Path(__file__).resolve().parents[2] / "src" / "phenocel" / "reports"
ALLOWED_STDLIB = frozenset({
    "__future__", "collections", "collections.abc", "datetime", "html",
    "json", "math", "pathlib", "re", "typing", "urllib", "urllib.parse",
})
FORBIDDEN_IMPORTS = frozenset({
    "socket", "http", "urllib.request", "httpx", "requests", "subprocess", "asyncio",
    "numpy", "scipy", "pyarrow", "pandas", "torch", "transformers", "jinja2",
})


# ---------------------------------------------------------------------------
# Fixtures / Factories
# ---------------------------------------------------------------------------


def _prov_v2(
    *,
    evidence_tier: str = "experimental_direct",
    license_tier: str = "commercial_safe",
    air_gapped: bool = True,
    domain_status: str = "in_distribution",
    quantization: str = "n/a",
    predictor_id: str | None = None,
) -> ProvenanceBlockV2:
    return ProvenanceBlockV2(
        pack_id="tahoe_100m_v2",
        pack_version="2.0.0",
        evidence_tier=evidence_tier,  # type: ignore[arg-type]
        license_tier=license_tier,  # type: ignore[arg-type]
        upstream_license="CC-BY-4.0",
        cell_lines_scope=["A549", "HCT116", "MCF7"],
        dose_um=1.0,
        predictor_id=predictor_id,
        quantization=quantization,  # type: ignore[arg-type]
        domain_status=domain_status,  # type: ignore[arg-type]
        scoring_method="weighted_xsum_consensus",
        indication_context="oncology",
        air_gapped=air_gapped,
    )


def _match_v2(
    *,
    name: str = "Trametinib",
    tau: float = -92.4,
    measured_viab: bool = True,
    with_consensus: bool = True,
    cluster_size: int = 3,
) -> MatchResultV2:
    viab = (
        ViabilityAssessment(
            viability_status="measured",
            experimental_source="emeraldbay_5d",
            viability_score=0.42,
            selectivity_index=1.85,
            szalai_acute_stress_z=1.1,
            szalai_prolif_arrest_z=-2.4,
            severity="moderate",
            indication_context="oncology",
            advisory_note="Selective anti-proliferative effect in MAPK-driven lines.",
        )
        if measured_viab
        else ViabilityAssessment(
            viability_status="not_measured",
            szalai_acute_stress_z=None,
            szalai_prolif_arrest_z=None,
            severity="not_measured",
            indication_context="oncology",
            advisory_note="Viability not measured in EmeraldBay/PRISM.",
        )
    )
    cons = (
        MultiLineConsensus(
            n_lines_measured=12,
            n_lines_supporting=10,
            support_fraction=10 / 12,
            sign_agreement=0.92,
            organ_scope="solid_tumor_panel",
        )
        if with_consensus
        else None
    )
    return MatchResultV2(
        perturbation_id=f"comp_{name.lower().replace(' ', '_')}",
        name=name,
        modality="small_molecule",
        evidence_tier="experimental_direct",
        dose_um=0.5,
        tau_score=tau,
        raw_score=-4.2,
        fdr_bh=0.0012 if measured_viab else None,
        promiscuity_score=0.08,
        consensus=cons,
        viability=viab,
        scaffold_cluster_id="murcko_001",
        cluster_size=cluster_size,
        moa="MEK inhibitor",
        clinical_phase="Launched",
        known_targets=["MAP2K1", "MAP2K2"],
        known_target_uniprot_ids={"MAP2K1": ["Q02750"], "MAP2K2": ["P36507"]},
        known_target_kinase_families={"MAP2K1": "ser_thr", "MAP2K2": "ser_thr"},
        n_genes_measured=18500,
        matched_genes_up=["DUSP6", "SPRY2"],
        matched_genes_down=["MYC", "CCND1"],
        aggravated_genes_up=["CDKN1A"],
    )


def _prov_v1() -> ProvenanceBlock:
    return ProvenanceBlock(
        model_id="google/cellgemma-e4b",
        model_revision="abc1234",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        backend_type="null",
        quantization="bf16",
        domain_status="in_distribution",
        n_repeats=1,
    )


def _match_v1(name: str = "Sirolimus") -> MatchResult:
    prov = _prov_v1()
    return MatchResult(
        perturbation_id="drug_sirolimus",
        name=name,
        modality="small_molecule",
        context_id="tahoe_solid",
        concentration_um=1.0,
        stage2_xsum=-3.1,
        tau_score=-88.5,
        promiscuity_score=0.04,
        viability_stress_score=0.6,
        toxicity_alert=ToxicityAlert(
            viability_stress_score=0.6,
            severity="none",
            is_pan_toxic_confounder=False,
            advisory_note="Low stress signature.",
        ),
        moa="mTOR inhibitor",
        clinical_phase="Launched",
        known_targets=["MTOR"],
        matched_genes_up=["DDIT4"],
        matched_genes_down=["MYC", "EIF4EBP1"],
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# 1. Architecture: DAG AST, LOC budget, and ReportRenderer protocol parity
# ---------------------------------------------------------------------------


def test_reports_strict_dag_ast_imports() -> None:
    """``src/phenocel/reports/`` imports ONLY approved stdlib + ``phenocel.schemas``."""
    py_files = sorted(REPORTS_DIR.glob("*.py"))
    assert py_files
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert alias.name not in FORBIDDEN_IMPORTS
                    assert root not in FORBIDDEN_IMPORTS
                    assert root in ALLOWED_STDLIB or alias.name.startswith("phenocel.schemas")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".", 1)[0]
                assert mod not in FORBIDDEN_IMPORTS
                assert root not in FORBIDDEN_IMPORTS
                if mod == "phenocel":
                    for alias in node.names:
                        assert alias.name in {"schemas", "reports"}
                elif mod.startswith("phenocel."):
                    assert mod.startswith(("phenocel.schemas", "phenocel.reports"))
                else:
                    assert root in ALLOWED_STDLIB and root in sys.stdlib_module_names


def test_reports_loc_budget_under_600() -> None:
    """Total LOC across all ``src/phenocel/reports/*.py`` MUST stay <= 600 LOC."""
    total_loc = sum(
        len(p.read_text(encoding="utf-8").splitlines()) for p in REPORTS_DIR.glob("*.py")
    )
    assert total_loc <= 600, f"Reports LOC budget exceeded: {total_loc} > 600"


def test_render_html_report_satisfies_report_renderer_protocol() -> None:
    assert isinstance(render_html_report, ReportRenderer)


# ---------------------------------------------------------------------------
# 2. ScreeningResponseV2 (Modes A, B, C + Tara + Abstain)
# ---------------------------------------------------------------------------


def test_screening_v2_mode_b_full_scientific_content() -> None:
    resp = ScreeningResponseV2(
        mode="mode_b_reversal",
        query_summary="KRAS-mutant LUAD reversal",
        results=[
            _match_v2(name="Trametinib", tau=-94.5, measured_viab=True, with_consensus=True),
            _match_v2(name="NovelCmpd", tau=-78.0, measured_viab=False, with_consensus=False,
                      cluster_size=1),
        ],
        confidence=QueryConfidence(
            status="high",
            reasons=[],
            advisory_note="Strong multi-line consensus and clean dynamic range.",
        ),
        n_genes_input=200,
        n_genes_measured=185,
        query_coverage=185 / 200,
        functional_pathways=[
            FunctionalPathwayResult(
                pathway_id="MAPK",
                pathway_name="MAPK signaling",
                collection="PROGENy",
                method="ulm",
                status="measured",
                score=-4.82,
                p_value=1e-5,
                fdr_bh=0.0004,
                n_genes_measured=95,
                n_genes_total=100,
            ),
            FunctionalPathwayResult(
                pathway_id="WNT",
                pathway_name="WNT signaling",
                collection="PROGENy",
                method="wmean",
                status="not_measured",
                score=None,
                p_value=None,
                fdr_bh=None,
                n_genes_measured=0,
                n_genes_total=80,
            ),
        ],
        provenance=_prov_v2(),
    )
    doc = build_html_report(resp, title="LUAD Reversal Report")
    assert RESEARCH_USE_ONLY_NOTICE_V2 in doc
    assert "Evidence: experimental_direct" in doc
    assert "License: commercial_safe" in doc
    assert "Air-Gapped Offline" in doc
    assert "Confidence: HIGH" in doc
    assert "10/12" in doc
    assert "solid_tumor_panel" in doc
    assert "emeraldbay_5d" in doc
    assert "0.42" in doc
    assert "sel 1.85" in doc
    assert "Not measured" in doc
    assert "cluster ×3" in doc
    assert "Q02750" in doc
    assert "[ser_thr]" in doc
    assert "MAPK" in doc and "Repressed" in doc
    assert "https://string-db.org/cgi/network?" in doc
    assert "https://platform.opentargets.org/search?q=" in doc
    assert "<svg" in doc
    assert "tahoe_100m_v2 (2.0.0)" in doc


def test_screening_v2_mode_a_and_mode_c_abstain_and_tara() -> None:
    resp_a = ScreeningResponseV2(
        mode="mode_a_phenocopy",
        query_summary="MAP2K1 knockdown phenocopy",
        results=[_match_v2(name="Selumetinib", tau=91.2)],
        confidence=QueryConfidence(status="moderate", advisory_note="Moderate overlap."),
        n_genes_input=50,
        n_genes_measured=45,
        query_coverage=0.9,
        provenance=_prov_v2(evidence_tier="statistical_transfer_cpu",
                            license_tier="local_import_only"),
    )
    doc_a = build_html_report(resp_a, title="Mode A Phenocopy")
    assert "Mode A · Phenocopy / Similarity" in doc_a
    assert "Evidence: statistical_transfer_cpu" in doc_a
    assert "License: local_import_only" in doc_a

    resp_c = ScreeningResponseV2(
        mode="mode_c_target_modulation",
        query_summary="EGFR down-modulation",
        results=[],
        confidence=QueryConfidence(
            status="abstain",
            reasons=["target_not_measured", "low_dynamic_range"],
            advisory_note="Target unmeasured in requested pack; abstaining.",
        ),
        n_genes_input=1,
        n_genes_measured=0,
        query_coverage=0.0,
        target_basal_summaries=[
            TargetBasalSummaryV2(
                gene="EGFR",
                uniprot_id="P00533",
                kinase_family="tyrosine",
                desired_direction="down",
                basal_status="not_measured",
                basal_mean_expr=None,
                basal_expressed_frac=None,
                n_catalog_measured=0,
                lfc_min=None,
                lfc_max=None,
                low_dynamic_range_alert=True,
            ),
            TargetBasalSummaryV2(
                gene="MTOR",
                uniprot_id="P42345",
                kinase_family="atypical",
                desired_direction="down",
                basal_status="measured",
                basal_mean_expr=1.456,
                basal_expressed_frac=0.82,
                n_catalog_measured=450,
                lfc_min=-1.2,
                lfc_max=0.4,
                low_dynamic_range_alert=False,
            ),
        ],
        provenance=_prov_v2(),
    )
    doc_c = build_html_report(resp_c, title="Mode C Abstain")
    assert "Abstain / Low Signal" in doc_c
    assert "target_not_measured" in doc_c
    assert "low_dynamic_range" in doc_c
    assert MRNA_VS_ENZYMATIC_NOTICE in doc_c
    assert "not_measured" in doc_c
    assert "1.456" in doc_c
    assert "[-1.20, +0.40]" in doc_c
    assert "P00533" in doc_c


# ---------------------------------------------------------------------------
# 3. SimulationSummaryResponse & ExplainMatchResponseV2
# ---------------------------------------------------------------------------


def test_simulation_summary_response_virtual_cell_ood_and_quant_warning() -> None:
    sim = SimulationSummaryResponse(
        artifact_handle=ArtifactHandle(
            artifact_id="sim_001",
            kind="simulation",
            n_genes_measured=19720,
            top_up=["CDKN1A", "GDF15"],
            top_down=["MYC", "MKI67"],
            expires_policy="session",
            evidence_tier="virtual_cell_gpu",
        ),
        spec=PerturbationSpecV2(
            modality="small_molecule",
            pack_id="cellgemma_tahoe",
            cell_line="A549",
            drug_name="COMPOUND_001",
            smiles="CCO",
            concentration_um=10.0,
        ),
        confidence=QueryConfidence(status="low", reasons=["few_lines_measured"],
                                   advisory_note="Zero-shot OOD prediction."),
        viability=ViabilityAssessment(
            viability_status="not_measured",
            szalai_acute_stress_z=2.1,
            szalai_prolif_arrest_z=-1.8,
            severity="not_measured",
            advisory_note="Transcriptional proxy only.",
        ),
        cache_hits=1,
        cache_misses=0,
        warnings=["Zero-shot OOD compound; validate experimentally."],
        provenance=_prov_v2(
            evidence_tier="virtual_cell_gpu",
            license_tier="academic_nc",
            domain_status="zero_shot_OOD",
            quantization="nf4",
            predictor_id="google/cellgemma-e4b",
        ),
    )
    doc = build_html_report(sim, title="Layer 3 Simulation")
    assert "Evidence: virtual_cell_gpu" in doc
    assert "License: academic_nc" in doc
    assert "zero_shot_OOD" in doc
    assert "Quant: nf4" in doc
    assert "Quantized inference (nf4) active" in doc
    assert "COMPOUND_001" in doc
    assert "CDKN1A" in doc and "MYC" in doc
    assert "https://string-db.org/cgi/network?" in doc


def test_explain_match_v2_offline_and_opt_in_privacy_notice() -> None:
    exp = ExplainMatchResponseV2(
        mode="mode_b_reversal",
        query_label="Fibrosis reversal",
        candidate=_match_v2(name="Nintedanib", tau=-85.0),
        confidence=QueryConfidence(status="high", advisory_note="Strong pathway match."),
        leading_edge_up=["BMP7"],
        leading_edge_down=["COL1A1", "ACTA2"],
        aggravated_genes_up=["IL6"],
        compound_metadata={"inchikey": "XZXGASNJBKTWPS-UHFFFAOYSA-N"},
        enrichment_external={"provider": "Enrichr", "link": "https://europepmc.org/article/MED/123"},
        third_party_privacy_notice="Gene list transmitted to Enrichr (external opt-in).",
        provenance=_prov_v2(air_gapped=False),
    )
    doc = build_html_report(exp, title="Explain Nintedanib")
    assert "External Enrichment Opt-In" in doc
    assert "Gene list transmitted to Enrichr" in doc
    assert "https://europepmc.org/article/MED/123" in doc
    assert "COL1A1" in doc and "Nintedanib" in doc


# ---------------------------------------------------------------------------
# 4. Backward Compatibility (v0.1 schemas & sequences)
# ---------------------------------------------------------------------------


def test_v01_backward_compatibility_all_payloads() -> None:
    m1 = _match_v1()
    prov1 = _prov_v1()
    diag = SearchDiagnosticsModel(
        context_id="tahoe_solid",
        index_version="v0.1.0",
        mode="search",
        query_origin="external_signature",
        direction="reverse",
        rank_metric="stage2_xsum",
        tau_calibration_method="null_quantiles_all_vs_all",
        strict_sign=True,
        exclude_high_toxicity=False,
        n_candidates_total=100,
        n_candidates_eligible=100,
        n_returned=1,
        n_query_genes_input=20,
        n_query_genes_matched=18,
        query_coverage=0.9,
        n_up_selected=10,
        n_down_selected=8,
        undersized_signature=False,
        background_policy="mono_modality",
        background_n=100,
    )
    cand_diag = CandidateDiagnostic(perturbation_id=m1.perturbation_id, promiscuity_alert=False)
    scr = ScreeningResponse(
        mode="mode_b_reversal",
        query_summary="v0.1 query",
        results=[m1],
        candidate_diagnostics=[cand_diag],
        diagnostics=diag,
        target_basal_summaries=[
            TargetBasalSummary(
                gene="MTOR",
                desired_direction="down",
                basal_mean_expr=None,
                basal_expressed_frac=None,
                basal_expr_source="unavailable_in_v0.1_index",
                n_catalog_rows_checked=50,
                n_negative_lfc_rows=20,
                n_positive_lfc_rows=30,
                lfc_min=-0.8,
                lfc_max=0.5,
                lfc_median=0.0,
            )
        ],
        provenance=prov1,
    )
    exp1 = ExplainMatchResponse(
        context_id="tahoe_solid",
        query_label="v0.1 query",
        candidate=m1,
        candidate_diagnostic=cand_diag,
        leading_edge_up=["DDIT4"],
        leading_edge_down=["MYC"],
        broad_hub_metadata={"moa": "mTOR inhibitor"},
        toxicity_alert=m1.toxicity_alert,
        provenance=prov1,
    )
    sim1 = SimulationResponse(
        prediction=PerturbationPrediction(
            spec=PerturbationSpec(
                modality="small_molecule",
                context_id="tahoe_solid",
                decoder_name="tahoe",
                drug_name="Sirolimus",
                smiles="CCO",
                concentration_um=1.0,
            ),
            stage1_up=["DDIT4"],
            stage1_down=["MYC"],
            genes=["DDIT4", "MYC"],
            predicted_lfc=[1.2, -1.5],
            predicted_expr=[2.0, 0.5],
            n_repeats=1,
            provenance=prov1,
            toxicity=m1.toxicity_alert,
        ),
        search_results=scr,
        cache_hits=0,
        cache_misses=1,
    )

    for payload in (scr, sim1, [m1], [_match_v2()], []):
        doc = build_html_report(payload, title="Compat Report", explanation=exp1)
        assert "<!DOCTYPE html>" in doc
        assert "Research-Use-Only" in doc
        assert "</html>\n" in doc
    assert RESEARCH_USE_ONLY_NOTICE in build_html_report(scr, title="v0.1 RUO")


# ---------------------------------------------------------------------------
# 5. Anti-XSS, URL Safety, Self-Containment, Pure LF & I/O
# ---------------------------------------------------------------------------


def test_xss_escaping_and_malicious_url_blocking() -> None:
    xss_title = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
    exp = ExplainMatchResponseV2(
        mode="mode_b_reversal",
        query_label='"><script>evil()</script>',
        candidate=_match_v2(name='<img src=x onerror="alert(2)">'),
        confidence=QueryConfidence(status="high", advisory_note="Safe."),
        enrichment_external={
            "js": "javascript:alert(1)",
            "data": "data:text/html,<script>alert(1)</script>",
            "http": "http://string-db.org/cgi/network",
            "trav": "https://string-db.org/../../etc/passwd",
            "evil_host": "https://evil.example.com/payload",
            "ok": "https://doi.org/10.1000/xyz123",
        },
        provenance=_prov_v2(),
    )
    doc = build_html_report(exp, title=xss_title)
    assert "<script>" not in doc
    assert "<img " not in doc
    assert 'href="javascript:' not in doc
    assert 'href="data:' not in doc
    assert 'href="http://' not in doc
    assert "evil.example.com" not in re.findall(r'href="([^"]+)"', doc)
    assert "https://doi.org/10.1000/xyz123" in re.findall(r'href="([^"]+)"', doc)
    assert "&lt;script&gt;" in doc
    assert "innerHTML" not in doc
    assert "@import" not in doc


def test_url_builders_and_render_pure_lf(tmp_path: Path) -> None:
    url = build_stringdb_url([" mtor ", "MYC", "mtor", ""], species=STRINGDB_SPECIES_HUMAN)
    assert url == (
        "https://string-db.org/cgi/network?identifiers=MTOR%0dMYC"
        "&species=9606&caller_identity=phenocel"
    )
    capped = build_stringdb_url([f"G{i}" for i in range(30)], max_genes=STRINGDB_MAX_GENES)
    assert capped is not None and capped.count("%0d") == STRINGDB_MAX_GENES - 1
    assert build_stringdb_url([]) is None

    assert build_opentargets_url("EGFR") == "https://platform.opentargets.org/search?q=EGFR"
    assert (
        build_opentargets_url("ENSG00000146648", kind="target")
        == "https://platform.opentargets.org/target/ENSG00000146648"
    )
    assert build_opentargets_url("../etc/passwd") is None
    assert build_opentargets_url("   ") is None

    with pytest.raises(ValueError):
        build_opentargets_url("EGFR", kind="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_stringdb_url(["MTOR"], species=0)
    with pytest.raises(TypeError):
        build_stringdb_url("MTOR")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_html_report([], title="   ")
    with pytest.raises(TypeError):
        build_html_report("bad_payload")  # type: ignore[arg-type]

    out = render_html_report([_match_v2()], tmp_path / "nested" / "report.html", title="LF Check")
    assert out.is_file()
    raw = out.read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    assert text.endswith("</html>\n")
    assert not re.search(r"<(script|link|img)\b", text, re.IGNORECASE)
