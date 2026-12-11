"""PhenoCel: Zero-GPU First inverse pharmacotranscriptomics engine on google/cellgemma-e4b.

Core package imports MUST remain strictly Zero-PyTorch and Zero-FastMCP.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from phenocel.schemas import (
    CONTEXT_LINEAGE_MAP,
    MRNA_VS_ENZYMATIC_NOTICE,
    QUANTIZED_PRECISION_WARNING_TEMPLATE,
    RESEARCH_USE_ONLY_NOTICE,
    RESEARCH_USE_ONLY_NOTICE_V2,
    ArtifactHandle,
    ArtifactKind,
    BackendType,
    BasalExprSource,
    CandidateDiagnostic,
    ConfidenceReason,
    ConfidenceStatus,
    ContextId,
    DecoderName,
    DomainStatus,
    EvidenceTier,
    ExplainMatchResponse,
    ExplainMatchResponseV2,
    ExportReportResponse,
    ExportReportResponseV2,
    FunctionalMethod,
    FunctionalPathwayResult,
    IdMappingEntry,
    IdMappingReport,
    IdResolutionStatus,
    IndicationContext,
    KinaseFamily,
    LicenseTier,
    MatchResult,
    MatchResultV2,
    MeasurementStatus,
    Modality,
    MultiLineConsensus,
    PackListResponse,
    PackSummary,
    PerturbationPrediction,
    PerturbationSpec,
    PerturbationSpecV2,
    ProvenanceBlock,
    ProvenanceBlockV2,
    QuantizationType,
    QueryConfidence,
    ScreeningMode,
    ScreeningResponse,
    ScreeningResponseV2,
    SearchDiagnosticsModel,
    SimulationResponse,
    SimulationSummaryResponse,
    TargetBasalSummary,
    TargetBasalSummaryV2,
    TargetDetailModel,
    ToxicityAlert,
    ToxicitySeverity,
    ViabilityAssessment,
    ViabilityExperimentalSource,
    ViabilitySeverity,
)

if TYPE_CHECKING:
    from phenocel.inference.decoder_numpy import NumPyExpressionDecoder
    from phenocel.inference.prompt_builder import PromptBuilder, parse_stage1_genes

__version__ = "0.1.0"

_LAZY_INFERENCE_EXPORTS: dict[str, str] = {
    "NumPyExpressionDecoder": "phenocel.inference.decoder_numpy",
    "PromptBuilder": "phenocel.inference.prompt_builder",
    "parse_stage1_genes": "phenocel.inference.prompt_builder",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve Stage 1/2 inference helpers so submodule imports stay isolated."""
    mod_name = _LAZY_INFERENCE_EXPORTS.get(name)
    if mod_name is not None:
        module = importlib.import_module(mod_name)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "ArtifactHandle",
    "ArtifactKind",
    "BackendType",
    "BasalExprSource",
    "CONTEXT_LINEAGE_MAP",
    "CandidateDiagnostic",
    "ConfidenceReason",
    "ConfidenceStatus",
    "ContextId",
    "DecoderName",
    "DomainStatus",
    "EvidenceTier",
    "ExplainMatchResponse",
    "ExplainMatchResponseV2",
    "ExportReportResponse",
    "ExportReportResponseV2",
    "FunctionalMethod",
    "FunctionalPathwayResult",
    "IdMappingEntry",
    "IdMappingReport",
    "IdResolutionStatus",
    "IndicationContext",
    "KinaseFamily",
    "LicenseTier",
    "MRNA_VS_ENZYMATIC_NOTICE",
    "MatchResult",
    "MatchResultV2",
    "MeasurementStatus",
    "Modality",
    "MultiLineConsensus",
    "NumPyExpressionDecoder",
    "PackListResponse",
    "PackSummary",
    "PerturbationPrediction",
    "PerturbationSpec",
    "PerturbationSpecV2",
    "PromptBuilder",
    "ProvenanceBlock",
    "ProvenanceBlockV2",
    "QUANTIZED_PRECISION_WARNING_TEMPLATE",
    "QuantizationType",
    "QueryConfidence",
    "RESEARCH_USE_ONLY_NOTICE",
    "RESEARCH_USE_ONLY_NOTICE_V2",
    "ScreeningMode",
    "ScreeningResponse",
    "ScreeningResponseV2",
    "SearchDiagnosticsModel",
    "SimulationResponse",
    "SimulationSummaryResponse",
    "TargetBasalSummary",
    "TargetBasalSummaryV2",
    "TargetDetailModel",
    "ToxicityAlert",
    "ToxicitySeverity",
    "ViabilityAssessment",
    "ViabilityExperimentalSource",
    "ViabilitySeverity",
    "parse_stage1_genes",
]
