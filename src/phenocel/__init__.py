"""PhenoCel: Zero-GPU First inverse pharmacotranscriptomics engine on google/cellgemma-e4b.

Core package imports MUST remain strictly Zero-PyTorch and Zero-FastMCP.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from phenocel.schemas import (
    CONTEXT_LINEAGE_MAP,
    QUANTIZED_PRECISION_WARNING_TEMPLATE,
    RESEARCH_USE_ONLY_NOTICE,
    BackendType,
    BasalExprSource,
    CandidateDiagnostic,
    ContextId,
    DecoderName,
    DomainStatus,
    ExplainMatchResponse,
    ExportReportResponse,
    MatchResult,
    Modality,
    PerturbationPrediction,
    PerturbationSpec,
    ProvenanceBlock,
    QuantizationType,
    ScreeningMode,
    ScreeningResponse,
    SearchDiagnosticsModel,
    SimulationResponse,
    TargetBasalSummary,
    TargetDetailModel,
    ToxicityAlert,
    ToxicitySeverity,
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
    "BackendType",
    "BasalExprSource",
    "CONTEXT_LINEAGE_MAP",
    "CandidateDiagnostic",
    "ContextId",
    "DecoderName",
    "DomainStatus",
    "ExplainMatchResponse",
    "ExportReportResponse",
    "MatchResult",
    "Modality",
    "NumPyExpressionDecoder",
    "PerturbationPrediction",
    "PerturbationSpec",
    "PromptBuilder",
    "ProvenanceBlock",
    "QUANTIZED_PRECISION_WARNING_TEMPLATE",
    "QuantizationType",
    "RESEARCH_USE_ONLY_NOTICE",
    "ScreeningMode",
    "ScreeningResponse",
    "SearchDiagnosticsModel",
    "SimulationResponse",
    "TargetBasalSummary",
    "TargetDetailModel",
    "ToxicityAlert",
    "ToxicitySeverity",
    "parse_stage1_genes",
]
