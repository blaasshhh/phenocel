"""Unit tests for PhenoCel v0.2 canonical Pydantic schemas, Tara invariants, and v0.1 parity."""

from __future__ import annotations

import json
import math

import pytest
from pydantic import ValidationError

from phenocel.schemas import (
    MRNA_VS_ENZYMATIC_NOTICE,
    RESEARCH_USE_ONLY_NOTICE_V2,
    ArtifactHandle,
    ExplainMatchResponseV2,
    ExportReportResponseV2,
    FunctionalPathwayResult,
    IdMappingEntry,
    IdMappingReport,
    MatchResultV2,
    MultiLineConsensus,
    PackListResponse,
    PackSummary,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QueryConfidence,
    ScreeningResponseV2,
    SimulationSummaryResponse,
    TargetBasalSummaryV2,
    ViabilityAssessment,
)


def _sample_provenance_v2(**overrides: object) -> ProvenanceBlockV2:
    defaults: dict[str, object] = {
        "pack_id": "tahoe_100m_full",
        "pack_version": "0.2.0",
        "evidence_tier": "experimental_direct",
        "license_tier": "commercial_safe",
        "upstream_license": "CC0-1.0",
        "cell_lines_scope": ["A549", "HT-29", "HepG2"],
        "dose_um": 5.0,
        "scoring_method": "multiline_trimean_cr_wxcos",
        "indication_context": "oncology",
        "air_gapped": True,
    }
    defaults.update(overrides)
    return ProvenanceBlockV2(**defaults)  # type: ignore[arg-type]


def _sample_viability_measured() -> ViabilityAssessment:
    return ViabilityAssessment(
        viability_status="measured",
        experimental_source="depmap_prism",
        viability_score=-1.45,
        selectivity_index=0.82,
        szalai_acute_stress_z=1.1,
        szalai_prolif_arrest_z=-0.8,
        severity="moderate",
        indication_context="oncology",
        advisory_note="Driver-selective viability profile in PRISM 24Q2.",
    )


def _sample_viability_not_measured() -> ViabilityAssessment:
    return ViabilityAssessment(
        viability_status="not_measured",
        experimental_source=None,
        viability_score=None,
        selectivity_index=None,
        szalai_acute_stress_z=0.35,
        szalai_prolif_arrest_z=-0.12,
        severity="not_measured",
        indication_context="non_oncology",
        advisory_note="Experimental viability not measured; falling back to Szalai proxy.",
    )


def _sample_match_v2(**overrides: object) -> MatchResultV2:
    defaults: dict[str, object] = {
        "perturbation_id": "tahoe_everolimus_5uM",
        "name": "Everolimus",
        "modality": "small_molecule",
        "evidence_tier": "experimental_direct",
        "dose_um": 5.0,
        "tau_score": 96.4,
        "raw_score": 0.42,
        "fdr_bh": 0.008,
        "promiscuity_score": 0.06,
        "consensus": MultiLineConsensus(
            n_lines_measured=48,
            n_lines_supporting=39,
            support_fraction=39 / 48,
            sign_agreement=0.88,
            organ_scope="pan_solid",
        ),
        "viability": _sample_viability_measured(),
        "scaffold_cluster_id": "scaf_rapalog_01",
        "cluster_size": 3,
        "moa": "mTOR inhibitor",
        "clinical_phase": "Launched",
        "known_targets": ["MTOR"],
        "known_target_uniprot_ids": {"MTOR": ["P42345"]},
        "known_target_kinase_families": {"MTOR": "ser_thr"},
        "smiles_canonical": "CO[C@@H]1...",
        "inchikey": "HKVAMNSJSNDNOD-GJLOTZQRSA-N",
        "n_genes_measured": 18200,
        "matched_genes_up": ["DDIT4", "SESN2"],
        "matched_genes_down": ["MKI67", "TOP2A"],
    }
    defaults.update(overrides)
    return MatchResultV2(**defaults)  # type: ignore[arg-type]


def test_provenance_v2_root_only_and_layer3_guardrails() -> None:
    prov = _sample_provenance_v2()
    assert prov.air_gapped is True
    assert prov.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE_V2
    assert prov.precision_warning is None

    # Quantized Layer 3 auto-populates precision_warning and requires predictor_id.
    prov_gpu = _sample_provenance_v2(
        evidence_tier="virtual_cell_gpu",
        predictor_id="google/cellgemma-e4b",
        quantization="nf4",
        domain_status="zero_shot_OOD",
    )
    assert prov_gpu.precision_warning is not None
    assert "nf4" in prov_gpu.precision_warning

    with pytest.raises(ValidationError, match="predictor_id"):
        _sample_provenance_v2(evidence_tier="virtual_cell_gpu", predictor_id=None)

    # MatchResultV2 strictly forbids per-row provenance (root-only ProvenanceBlockV2).
    with pytest.raises(ValidationError):
        _sample_match_v2(provenance=prov)


def test_tara_rule_viability_consensus_pathway_and_target_basal() -> None:
    v_nm = _sample_viability_not_measured()
    assert v_nm.viability_score is None
    assert v_nm.experimental_source is None

    # Tara violation: not_measured cannot carry numeric 0.0 viability_score.
    with pytest.raises(ValidationError, match="Tara"):
        ViabilityAssessment(
            viability_status="not_measured",
            viability_score=0.0,
            severity="not_measured",
            advisory_note="invalid zero for unmeasured",
        )
    with pytest.raises(ValidationError):
        ViabilityAssessment(
            viability_status="measured",
            experimental_source=None,
            viability_score=-0.5,
            severity="moderate",
            advisory_note="missing source",
        )

    # MultiLineConsensus Tara rule: n_lines_measured == 0 requires None fractions.
    c_zero = MultiLineConsensus(
        n_lines_measured=0,
        n_lines_supporting=0,
        support_fraction=None,
        sign_agreement=None,
        organ_scope="brain",
    )
    assert c_zero.support_fraction is None
    with pytest.raises(ValidationError, match="Tara"):
        MultiLineConsensus(
            n_lines_measured=0,
            n_lines_supporting=0,
            support_fraction=0.0,
            organ_scope="brain",
        )
    with pytest.raises(ValidationError):
        MultiLineConsensus(
            n_lines_measured=3,
            n_lines_supporting=4,
            organ_scope="lung",
        )

    # FunctionalPathwayResult Tara rule.
    pw_nm = FunctionalPathwayResult(
        pathway_id="HALLMARK_MTORC1",
        pathway_name="mTORC1 Signaling",
        collection="msigdb_hallmark",
        method="ulm",
        status="not_measured",
        n_genes_measured=2,
        n_genes_total=200,
    )
    assert pw_nm.score is None
    with pytest.raises(ValidationError, match="Tara"):
        FunctionalPathwayResult(
            pathway_id="HALLMARK_MTORC1",
            pathway_name="mTORC1 Signaling",
            collection="msigdb_hallmark",
            method="ulm",
            status="not_measured",
            score=0.0,
            n_genes_measured=2,
            n_genes_total=200,
        )
    with pytest.raises(ValidationError, match="Tara"):
        FunctionalPathwayResult(
            pathway_id="HALLMARK_MTORC1",
            pathway_name="mTORC1 Signaling",
            collection="msigdb_hallmark",
            method="ulm",
            status="measured",
            score=1.5,
            n_genes_measured=0,
            n_genes_total=200,
        )

    # TargetBasalSummaryV2 distinguishes measured 0.0 (EGFR in K562) vs not_measured (None).
    egfr_k562 = TargetBasalSummaryV2(
        gene="egfr",
        uniprot_id="P00533",
        kinase_family="tyrosine",
        desired_direction="down",
        basal_status="measured",
        basal_mean_expr=0.0,
        basal_expressed_frac=0.0,
        n_catalog_measured=379,
        lfc_min=-0.02,
        lfc_max=0.01,
        low_dynamic_range_alert=True,
    )
    assert egfr_k562.gene == "EGFR"
    assert egfr_k562.basal_mean_expr == 0.0
    assert egfr_k562.mrna_vs_enzymatic_notice == MRNA_VS_ENZYMATIC_NOTICE

    unmeasured_target = TargetBasalSummaryV2(
        gene="GPNMB",
        desired_direction="up",
        basal_status="not_measured",
        n_catalog_measured=0,
    )
    assert unmeasured_target.basal_mean_expr is None
    assert unmeasured_target.lfc_min is None
    with pytest.raises(ValidationError, match="Tara"):
        TargetBasalSummaryV2(
            gene="GPNMB",
            desired_direction="up",
            basal_status="not_measured",
            basal_mean_expr=0.0,
            n_catalog_measured=0,
        )
    with pytest.raises(ValidationError, match="Tara"):
        TargetBasalSummaryV2(
            gene="GPNMB",
            desired_direction="up",
            basal_status="not_measured",
            n_catalog_measured=0,
            lfc_min=0.0,
            lfc_max=0.0,
        )


def test_screening_response_v2_abstain_validator_and_allow_low_signal() -> None:
    prov = _sample_provenance_v2()
    match = _sample_match_v2()
    abstain_conf = QueryConfidence(
        status="abstain",
        reasons=["low_dynamic_range", "below_null_floor"],
        advisory_note="No candidate exceeded the empirical null floor.",
    )

    # Abstain without reasons is rejected.
    with pytest.raises(ValidationError, match="reason"):
        QueryConfidence(status="abstain", reasons=[], advisory_note="Missing reason.")

    # Abstain with non-empty results and allow_low_signal=False MUST be rejected.
    with pytest.raises(ValidationError, match="empty results"):
        ScreeningResponseV2(
            mode="mode_c_target_modulation",
            query_summary="GPNMB:up",
            results=[match],
            confidence=abstain_conf,
            allow_low_signal=False,
            n_genes_input=1,
            n_genes_measured=1,
            query_coverage=1.0,
            provenance=prov,
        )

    # Abstain with empty results succeeds.
    resp_abstain = ScreeningResponseV2(
        mode="mode_c_target_modulation",
        query_summary="GPNMB:up",
        results=[],
        confidence=abstain_conf,
        n_genes_input=1,
        n_genes_measured=1,
        query_coverage=1.0,
        provenance=prov,
    )
    assert resp_abstain.results == []

    # Abstain with explicit allow_low_signal=True allows exploratory candidates.
    resp_exploratory = ScreeningResponseV2(
        mode="mode_c_target_modulation",
        query_summary="GPNMB:up",
        results=[match],
        confidence=abstain_conf,
        allow_low_signal=True,
        n_genes_input=1,
        n_genes_measured=1,
        query_coverage=1.0,
        provenance=prov,
    )
    assert len(resp_exploratory.results) == 1

    # Tara rule on query_coverage when n_genes_input == 0, and n_genes_measured <= n_genes_input.
    with pytest.raises(ValidationError, match="Tara"):
        ScreeningResponseV2(
            mode="mode_b_reversal",
            query_summary="empty",
            results=[],
            confidence=abstain_conf,
            n_genes_input=0,
            n_genes_measured=0,
            query_coverage=0.0,
            provenance=prov,
        )
    with pytest.raises(ValidationError, match="n_genes_measured"):
        ScreeningResponseV2(
            mode="mode_b_reversal",
            query_summary="empty",
            results=[],
            confidence=abstain_conf,
            n_genes_input=0,
            n_genes_measured=1,
            query_coverage=None,
            provenance=prov,
        )


def test_perturbation_spec_v2_and_compact_simulation_summary_envelopes() -> None:
    spec_rpe1 = PerturbationSpecV2(
        modality="crispr_knockdown",
        pack_id="replogle_rpe1",
        cell_line="RPE1",
        decoder_name="rpe1",
        gene_symbol="mtor",
    )
    assert spec_rpe1.gene_symbol == "MTOR"
    assert spec_rpe1.pack_id == "replogle_rpe1"

    spec_byo = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="byo_internal_hepatocyte_v1",
        cell_line="PHH_donor42",
        drug_name="COMPOUND_001",
        smiles="CCO",
        concentration_um=1.0,
    )
    handle = ArtifactHandle(
        artifact_id="sim_01hxyz987654",
        kind="simulation",
        n_genes_measured=19720,
        top_up=["DDIT4", "CDKN1A"],
        top_down=["MKI67", "TOP2A"],
        expires_policy="session_lru_32",
        evidence_tier="virtual_cell_gpu",
    )
    sim_resp = SimulationSummaryResponse(
        artifact_handle=handle,
        spec=spec_byo,
        confidence=QueryConfidence(
            status="moderate",
            reasons=["domain_weak_neuro_cardio"],
            advisory_note="Zero-shot OOD Layer 3 virtual-cell prediction.",
        ),
        viability=_sample_viability_not_measured(),
        cache_hits=0,
        cache_misses=1,
        provenance=_sample_provenance_v2(
            pack_id="byo_internal_hepatocyte_v1",
            evidence_tier="virtual_cell_gpu",
            predictor_id="google/cellgemma-e4b",
            quantization="bf16",
            domain_status="zero_shot_OOD",
        ),
    )
    serialized = sim_resp.model_dump_json()
    assert len(serialized.encode("utf-8")) < 4096
    parsed = json.loads(serialized)
    assert parsed["artifact_handle"]["artifact_id"] == "sim_01hxyz987654"

    # Combinatorial pack_id mismatch rejected.
    with pytest.raises(ValidationError, match="pack_id"):
        PerturbationSpecV2(
            modality="combinatorial",
            pack_id="replogle_rpe1",
            cell_line="RPE1",
            components=[spec_rpe1, spec_byo],
        )


def test_pack_summary_id_mapping_explain_and_export_v2_envelopes() -> None:
    pack = PackSummary(
        pack_id="tahoe_100m_full",
        version="0.2.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="Tahoe Bio Tahoe-100M (CC0-1.0)",
        n_perturbations=1137,
        n_genes=25376,
        cell_lines=["A549", "HT-29"],
        doses_um=[0.05, 0.5, 5.0],
        layers_available=["gene_de", "cell_line_stats", "pathway_activity"],
        installed_locally=True,
        disk_mb=285.4,
        manifest_sha256="a" * 64,
    )
    pack_list = PackListResponse(packs=[pack])
    assert len(pack_list.packs) == 1

    with pytest.raises(ValidationError, match="positive"):
        PackSummary(**{**pack.model_dump(), "doses_um": [0.0]})
    with pytest.raises(ValidationError, match="SHA-256"):
        PackSummary(**{**pack.model_dump(), "manifest_sha256": "short"})

    entry = IdMappingEntry(
        query_id="PDL1",
        hgnc_symbol="CD274",
        status="resolved_alias",
        uniprot_ids=["Q9NZQ7"],
        kinase_family="non_kinase",
    )
    assert entry.hgnc_symbol == "CD274"
    report = IdMappingReport(
        input_namespace="auto",
        n_input=4,
        n_resolved_exact=1,
        n_resolved_alias=1,
        n_ambiguous=1,
        n_unresolved=1,
        ambiguous_ids={"ASP": ["A1CF", "ASIP"]},
        unresolved_ids=["FAKEGENE999"],
    )
    assert report.n_resolved == 2
    with pytest.raises(ValidationError, match="accounting mismatch"):
        IdMappingReport(n_input=5, n_resolved_exact=2)

    prov = _sample_provenance_v2()
    conf = QueryConfidence(status="high", reasons=[], advisory_note="Strong consensus.")
    exp = ExplainMatchResponseV2(
        mode="mode_a_phenocopy",
        query_label="MTOR_CRISPRi",
        candidate=_sample_match_v2(),
        confidence=conf,
        leading_edge_up=["DDIT4"],
        leading_edge_down=["MKI67"],
        id_mapping_report=report,
        provenance=prov,
    )
    assert exp.provenance.air_gapped is True

    rep = ExportReportResponseV2(
        output_path="reports/everolimus_mtor.html",
        title="MTOR Phenocopy Dossier",
        n_results=10,
        artifact_id="scr_01abc",
        confidence=conf,
        provenance=prov,
    )
    assert rep.n_results == 10

    # Strict allow_inf_nan=False enforced across v0.2 models.
    with pytest.raises(ValidationError):
        _sample_match_v2(raw_score=math.nan)
    with pytest.raises(ValidationError):
        _sample_match_v2(raw_score=math.inf)
