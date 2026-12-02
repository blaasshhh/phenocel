"""PhenoCel: Zero-GPU First inverse pharmacotranscriptomics engine on google/cellgemma-e4b.

Core package imports MUST remain strictly Zero-PyTorch.
"""

from phenocel.inference import (
    NumPyExpressionDecoder,
    PromptBuilder,
    parse_stage1_genes,
)
from phenocel.schemas import (
    CONTEXT_LINEAGE_MAP,
    QUANTIZED_PRECISION_WARNING_TEMPLATE,
    RESEARCH_USE_ONLY_NOTICE,
    BackendType,
    ContextId,
    DecoderName,
    DomainStatus,
    MatchResult,
    Modality,
    PerturbationPrediction,
    PerturbationSpec,
    ProvenanceBlock,
    QuantizationType,
    ToxicityAlert,
    ToxicitySeverity,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BackendType",
    "CONTEXT_LINEAGE_MAP",
    "ContextId",
    "DecoderName",
    "DomainStatus",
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
    "ToxicityAlert",
    "ToxicitySeverity",
    "parse_stage1_genes",
]
