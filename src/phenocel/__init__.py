"""PhenoCel: Experimental-First, Virtual-Cell-Extended, Zero-GPU pharmacotranscriptomics engine.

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
    from phenocel.sdk import (
        PackListResult,
        PhenoCel,
        PhenoCelSDK,
        ScreeningResultV2,
        build_pack,
        explain,
        export_report,
        import_lincs,
        inspect_pack,
        list_packs,
        pull_pack,
        reverse,
        search,
        simulate,
        target,
    )

__version__ = "0.2.0"

_LAZY_INFERENCE_EXPORTS: dict[str, str] = {
    "NumPyExpressionDecoder": "phenocel.inference.decoder_numpy",
    "PromptBuilder": "phenocel.inference.prompt_builder",
    "parse_stage1_genes": "phenocel.inference.prompt_builder",
}

_LAZY_SDK_EXPORTS: dict[str, str] = {
    "PackListResult": "phenocel.sdk",
    "PhenoCel": "phenocel.sdk",
    "PhenoCelSDK": "phenocel.sdk",
    "ScreeningResultV2": "phenocel.sdk",
    "build_pack": "phenocel.sdk",
    "explain": "phenocel.sdk",
    "export_report": "phenocel.sdk",
    "import_lincs": "phenocel.sdk",
    "inspect_pack": "phenocel.sdk",
    "list_packs": "phenocel.sdk",
    "pull_pack": "phenocel.sdk",
    "reverse": "phenocel.sdk",
    "search": "phenocel.sdk",
    "simulate": "phenocel.sdk",
    "target": "phenocel.sdk",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve SDK and Stage 1/2 inference helpers so submodule imports stay isolated."""
    mod_name = _LAZY_SDK_EXPORTS.get(name) or _LAZY_INFERENCE_EXPORTS.get(name)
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
    "PackListResult",
    "PackSummary",
    "PerturbationPrediction",
    "PerturbationSpec",
    "PerturbationSpecV2",
    "PhenoCel",
    "PhenoCelSDK",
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
    "ScreeningResultV2",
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
    "build_pack",
    "explain",
    "export_report",
    "import_lincs",
    "inspect_pack",
    "list_packs",
    "parse_stage1_genes",
    "pull_pack",
    "reverse",
    "search",
    "simulate",
    "target",
]
