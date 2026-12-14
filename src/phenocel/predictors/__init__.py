"""Model-agnostic Layer 2/3 perturbation predictor plugins for PhenoCel v0.2.

Strict DAG & Zero-PyTorch invariants:
- Imports ONLY ``phenocel.schemas`` internally (never ``packs``, ``scoring``,
  ``functional``, ``io``, ``ids``, ``enrichment``, ``reports``, ``sdk``, ``mcp``,
  ``cli``, ``index``, or ``inference``).
- ``torch``, ``transformers``, ``accelerate``, and ``bitsandbytes`` remain strictly
  lazy inside ``phenocel.predictors.cellgemma.local_hf``.
"""

from __future__ import annotations

from phenocel.predictors.cellgemma import (
    CELLGEMMA_EVIDENCE_TIER,
    CELLGEMMA_LICENSE_TIER,
    CELLGEMMA_PREDICTOR_ID,
    CELLGEMMA_UPSTREAM_LICENSE,
    CellGemmaPredictor,
    CellGemmaRoute,
    Stage1OnlyContextAssets,
    resolve_cellgemma_route,
)
from phenocel.predictors.protocol import (
    PerturbationPredictor,
    PredictionArtifact,
    PredictionRequest,
    PredictorError,
    PredictorUnavailableError,
)
from phenocel.predictors.registry import PredictorInfo, PredictorRegistry
from phenocel.predictors.rhaister import (
    RHAISTER_EVIDENCE_TIER,
    RHAISTER_GATE_ID,
    RHAISTER_LICENSE_TIER,
    RHAISTER_PREDICTOR_ID,
    RHAISTER_UPSTREAM_LICENSE,
    RhaisterPredictor,
)


def create_default_predictor_registry() -> PredictorRegistry:
    """Create a ``PredictorRegistry`` pre-populated with official v0.2/v0.3 slots."""
    registry = PredictorRegistry()
    registry.register(
        PredictorInfo(
            predictor_id=CELLGEMMA_PREDICTOR_ID,
            evidence_tier=CELLGEMMA_EVIDENCE_TIER,
            license_tier=CELLGEMMA_LICENSE_TIER,
            upstream_license=CELLGEMMA_UPSTREAM_LICENSE,
            available=True,
            description=(
                "Optional Layer 3 google/cellgemma-e4b (Apache-2.0) virtual-cell plugin "
                "for novel SMILES, unmeasured doses, and combinations."
            ),
        ),
        CellGemmaPredictor,
    )
    registry.register(
        PredictorInfo(
            predictor_id=RHAISTER_PREDICTOR_ID,
            evidence_tier=RHAISTER_EVIDENCE_TIER,
            license_tier=RHAISTER_LICENSE_TIER,
            upstream_license=RHAISTER_UPSTREAM_LICENSE,
            available=False,
            description=(
                f"Reserved v0.3 Layer 2 CPU statistical transfer slot gated behind "
                f"{RHAISTER_GATE_ID}."
            ),
        ),
        RhaisterPredictor,
    )
    return registry


__all__ = [
    "CELLGEMMA_EVIDENCE_TIER",
    "CELLGEMMA_LICENSE_TIER",
    "CELLGEMMA_PREDICTOR_ID",
    "CELLGEMMA_UPSTREAM_LICENSE",
    "CellGemmaPredictor",
    "CellGemmaRoute",
    "PerturbationPredictor",
    "PredictionArtifact",
    "PredictionRequest",
    "PredictorError",
    "PredictorInfo",
    "PredictorRegistry",
    "PredictorUnavailableError",
    "RHAISTER_EVIDENCE_TIER",
    "RHAISTER_GATE_ID",
    "RHAISTER_LICENSE_TIER",
    "RHAISTER_PREDICTOR_ID",
    "RHAISTER_UPSTREAM_LICENSE",
    "RhaisterPredictor",
    "Stage1OnlyContextAssets",
    "create_default_predictor_registry",
    "resolve_cellgemma_route",
]
