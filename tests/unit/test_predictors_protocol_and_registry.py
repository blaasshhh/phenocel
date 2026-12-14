"""Unit tests for PerturbationPredictor, PredictionArtifact Tara rules, Registry & Rhaister."""

from __future__ import annotations

import numpy as np
import pytest

from phenocel.predictors import (
    CELLGEMMA_PREDICTOR_ID,
    RHAISTER_GATE_ID,
    RHAISTER_PREDICTOR_ID,
    CellGemmaPredictor,
    PerturbationPredictor,
    PredictionArtifact,
    PredictionRequest,
    PredictorInfo,
    PredictorUnavailableError,
    RhaisterPredictor,
    create_default_predictor_registry,
)
from phenocel.schemas import (
    EvidenceTier,
    LicenseTier,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QueryConfidence,
    ViabilityAssessment,
)


def _sample_spec(pack_id: str = "tahoe_100m_full") -> PerturbationSpecV2:
    return PerturbationSpecV2(
        modality="small_molecule",
        pack_id=pack_id,
        drug_name="COMPOUND_001",
        smiles="CCO",
        concentration_um=0.5,
    )


def _sample_provenance(pack_id: str = "tahoe_100m_full") -> ProvenanceBlockV2:
    return ProvenanceBlockV2(
        pack_id=pack_id,
        pack_version="virtual_cell_on_demand",
        evidence_tier="virtual_cell_gpu",
        license_tier="commercial_safe",
        upstream_license="Apache-2.0",
        predictor_id="cellgemma-e4b",
        domain_status="zero_shot_OOD",
        scoring_method="cellgemma_stage1_stage2",
        air_gapped=True,
    )


def _sample_viability() -> ViabilityAssessment:
    return ViabilityAssessment(
        viability_status="not_measured",
        szalai_acute_stress_z=0.5,
        szalai_prolif_arrest_z=-0.2,
        severity="none",
        advisory_note="Experimental viability not measured; Szalai proxy nominal.",
    )


def _sample_confidence() -> QueryConfidence:
    return QueryConfidence(
        status="low",
        reasons=["zero_shot_ood_virtual_cell"],
        advisory_note="Low-confidence virtual-cell hypothesis.",
    )


def test_prediction_request_validation() -> None:
    spec = _sample_spec()
    req = PredictionRequest(spec=spec, n_repeats=3, temperature=0.7, max_new_tokens=512, seed=42)
    assert req.domain_status == "zero_shot_OOD"
    assert req.indication_context == "unspecified"
    assert req.use_cache is True

    with pytest.raises(ValueError, match="n_repeats"):
        PredictionRequest(spec=spec, n_repeats=0)
    with pytest.raises(ValueError, match="temperature"):
        PredictionRequest(spec=spec, temperature=-0.1)
    with pytest.raises(ValueError, match="max_new_tokens"):
        PredictionRequest(spec=spec, max_new_tokens=0)
    with pytest.raises(ValueError, match="seed"):
        PredictionRequest(spec=spec, seed=-1)


def test_prediction_artifact_tara_invariants_measured_and_stage1_only() -> None:
    genes = ("EGFR", "MYC", "TP53", "CDK1")
    lfc = np.array([1.25, np.nan, -0.8, 0.0], dtype=np.float32)
    mask = np.array([True, False, True, True], dtype=np.bool_)

    art = PredictionArtifact(
        predictor_id="cellgemma-e4b",
        spec=_sample_spec(),
        evidence_tier="virtual_cell_gpu",
        license_tier="commercial_safe",
        upstream_license="Apache-2.0",
        domain_status="zero_shot_OOD",
        stage2_status="measured",
        genes=genes,
        predicted_lfc=lfc,
        measured_mask=mask,
        viability=_sample_viability(),
        confidence=_sample_confidence(),
        provenance=_sample_provenance(),
    )
    assert art.n_genes_measured == 3  # MYC is NaN (not_measured); CDK1=0.0 IS measured
    handle = art.to_artifact_handle("art_001", top_k=2)
    assert handle.kind == "simulation"
    assert handle.n_genes_measured == 3
    assert handle.top_up == ["EGFR"]
    assert handle.top_down == ["TP53"]

    summary = art.to_summary_response("art_001")
    assert len(summary.model_dump_json().encode("utf-8")) <= 4096

    # Reject +/-inf in predicted_lfc (Tara rule: only NaN encodes not_measured)
    with pytest.raises(ValueError, match="Tara rule violation"):
        PredictionArtifact(
            predictor_id="cellgemma-e4b",
            spec=_sample_spec(),
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            domain_status="zero_shot_OOD",
            stage2_status="measured",
            genes=genes,
            predicted_lfc=np.array([1.0, np.inf, -0.5, 0.0], dtype=np.float32),
            measured_mask=np.array([True, False, True, True], dtype=np.bool_),
            viability=_sample_viability(),
            confidence=_sample_confidence(),
            provenance=_sample_provenance(),
        )

    # Reject mismatched measured_mask vs np.isfinite(predicted_lfc)
    with pytest.raises(ValueError, match="measured_mask must match"):
        PredictionArtifact(
            predictor_id="cellgemma-e4b",
            spec=_sample_spec(),
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            domain_status="zero_shot_OOD",
            stage2_status="measured",
            genes=genes,
            predicted_lfc=lfc,
            measured_mask=np.ones(4, dtype=np.bool_),
            viability=_sample_viability(),
            confidence=_sample_confidence(),
            provenance=_sample_provenance(),
        )

    # Reject stage2_status='measured' with 0 measured genes (all-NaN predicted_lfc)
    with pytest.raises(ValueError, match="at least one finite measured gene"):
        PredictionArtifact(
            predictor_id="cellgemma-e4b",
            spec=_sample_spec(),
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            domain_status="zero_shot_OOD",
            stage2_status="measured",
            genes=genes,
            predicted_lfc=np.full(4, np.nan, dtype=np.float32),
            measured_mask=np.zeros(4, dtype=np.bool_),
            viability=_sample_viability(),
            confidence=_sample_confidence(),
            provenance=_sample_provenance(),
        )

    # Stage-1-only (Tara not_measured): predicted_lfc=None, measured_mask all False
    s1_art = PredictionArtifact(
        predictor_id="cellgemma-e4b",
        spec=_sample_spec("replogle_rpe1"),
        evidence_tier="virtual_cell_gpu",
        license_tier="commercial_safe",
        upstream_license="Apache-2.0",
        domain_status="zero_shot_OOD",
        stage2_status="not_measured",
        genes=genes,
        predicted_lfc=None,
        measured_mask=np.zeros(4, dtype=np.bool_),
        stage1_weights=np.array([1.0, 0.0, -0.63, 0.0], dtype=np.float64),
        stage1_up=("EGFR",),
        stage1_down=("TP53",),
        viability=_sample_viability(),
        confidence=_sample_confidence(),
        provenance=_sample_provenance("replogle_rpe1"),
    )
    assert s1_art.n_genes_measured == 0
    assert s1_art.n_stage1_genes == 2
    s1_handle = s1_art.to_artifact_handle("art_rpe1")
    assert s1_handle.kind == "simulation"
    assert s1_handle.n_genes_measured == 0
    assert s1_handle.top_up == ["EGFR"]
    assert s1_handle.top_down == ["TP53"]
    assert len(s1_art.to_summary_response("art_rpe1").model_dump_json().encode("utf-8")) <= 4096

    # Reject non-empty measured_mask when stage2_status='not_measured'
    with pytest.raises(ValueError, match="all-False"):
        PredictionArtifact(
            predictor_id="cellgemma-e4b",
            spec=_sample_spec("replogle_rpe1"),
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            domain_status="zero_shot_OOD",
            stage2_status="not_measured",
            genes=genes,
            predicted_lfc=None,
            measured_mask=np.array([True, False, False, False], dtype=np.bool_),
            viability=_sample_viability(),
            confidence=_sample_confidence(),
            provenance=_sample_provenance("replogle_rpe1"),
        )


class _DummyNCPredictor:
    @property
    def predictor_id(self) -> str:
        return "academic-nc-mock"

    @property
    def evidence_tier(self) -> EvidenceTier:
        return "virtual_cell_gpu"

    @property
    def license_tier(self) -> LicenseTier:
        return "academic_nc"

    @property
    def upstream_license(self) -> str:
        return "CC-BY-NC-4.0"

    async def predict(self, request: PredictionRequest) -> PredictionArtifact:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


def test_predictor_registry_license_tier_and_no_silent_substitution() -> None:
    registry = create_default_predictor_registry()
    commercial = registry.list_predictors()
    ids = [p.predictor_id for p in commercial]
    assert CELLGEMMA_PREDICTOR_ID in ids
    assert RHAISTER_PREDICTOR_ID in ids

    cg = registry.create(CELLGEMMA_PREDICTOR_ID)
    assert isinstance(cg, CellGemmaPredictor)
    assert isinstance(cg, PerturbationPredictor)

    # Rhaister slot is registered as unavailable (gated by V3-Gate-G)
    with pytest.raises(PredictorUnavailableError, match=RHAISTER_GATE_ID):
        registry.create(RHAISTER_PREDICTOR_ID)

    # Unknown predictor raises KeyError (no silent substitution)
    with pytest.raises(KeyError, match="nonexistent"):
        registry.create("nonexistent")

    # Register an academic_nc predictor -> hidden & blocked by default
    nc_pred = _DummyNCPredictor()
    assert isinstance(nc_pred, PerturbationPredictor)
    registry.register_instance(nc_pred, description="Non-commercial academic model")

    assert all(p.predictor_id != "academic-nc-mock" for p in registry.list_predictors())
    with pytest.raises(PermissionError, match="allow_non_commercial=True"):
        registry.create("academic-nc-mock")

    allowed = registry.list_predictors(allow_non_commercial=True)
    assert any(p.predictor_id == "academic-nc-mock" for p in allowed)
    created_nc = registry.create("academic-nc-mock", allow_non_commercial=True)
    assert created_nc.predictor_id == "academic-nc-mock"

    # Whitespace-padded predictor_id is normalized cleanly in PredictorInfo (NIT #1)
    padded_info = PredictorInfo(
        predictor_id="  padded-pred  ",
        evidence_tier="virtual_cell_gpu",
        license_tier="commercial_safe",
        upstream_license="  Apache-2.0 ",
        available=True,
        description="  padded description  ",
    )
    assert padded_info.predictor_id == "padded-pred"
    registry.register(padded_info, CellGemmaPredictor)
    assert isinstance(registry.create("padded-pred"), CellGemmaPredictor)

    # Duplicate registration blocked unless overwrite=True
    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            PredictorInfo(
                predictor_id="academic-nc-mock",
                evidence_tier="virtual_cell_gpu",
                license_tier="academic_nc",
                upstream_license="CC-BY-NC-4.0",
                available=True,
                description="dup",
            ),
            _DummyNCPredictor,
        )


@pytest.mark.asyncio
async def test_rhaister_slot_protocol_and_v3_gate_g_guard() -> None:
    rhaister = RhaisterPredictor()
    assert isinstance(rhaister, PerturbationPredictor)
    assert rhaister.predictor_id == RHAISTER_PREDICTOR_ID
    assert rhaister.evidence_tier == "statistical_transfer_cpu"
    assert rhaister.license_tier == "commercial_safe"
    assert rhaister.upstream_license == "Apache-2.0"

    with pytest.raises(PredictorUnavailableError, match=RHAISTER_GATE_ID):
        await rhaister.predict(PredictionRequest(spec=_sample_spec()))

    await rhaister.aclose()
