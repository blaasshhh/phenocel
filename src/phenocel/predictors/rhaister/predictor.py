"""Reserved v0.3 Layer 2 slot for ``tahoebio/Rhaister`` CPU statistical transfer.

Gated strictly behind empirical decision gate ``V3-Gate-G`` (see ``docs/DEVELOPMENT_PLAN.md``
and ``docs/DESIGN_DECISIONS_v0.2.md`` ADR-001). No ALS/Ridge transfer math is implemented
in PhenoCel v0.2.
"""

from __future__ import annotations

from typing import Final

from phenocel.predictors.protocol import (
    PredictionArtifact,
    PredictionRequest,
    PredictorUnavailableError,
)
from phenocel.schemas import EvidenceTier, LicenseTier

RHAISTER_PREDICTOR_ID: Final[str] = "rhaister-cpu"
RHAISTER_EVIDENCE_TIER: Final[EvidenceTier] = "statistical_transfer_cpu"
RHAISTER_LICENSE_TIER: Final[LicenseTier] = "commercial_safe"
RHAISTER_UPSTREAM_LICENSE: Final[str] = "Apache-2.0"
RHAISTER_GATE_ID: Final[str] = "V3-Gate-G"


class RhaisterPredictor:
    """Reserved Layer 2 ``PerturbationPredictor`` slot blocked until ``V3-Gate-G`` closes."""

    @property
    def predictor_id(self) -> str:
        return RHAISTER_PREDICTOR_ID

    @property
    def evidence_tier(self) -> EvidenceTier:
        return RHAISTER_EVIDENCE_TIER

    @property
    def license_tier(self) -> LicenseTier:
        return RHAISTER_LICENSE_TIER

    @property
    def upstream_license(self) -> str:
        return RHAISTER_UPSTREAM_LICENSE

    async def predict(self, request: PredictionRequest) -> PredictionArtifact:
        """Reject execution cleanly until ``V3-Gate-G`` validates Layer 2 CPU transfer."""
        _ = request
        raise PredictorUnavailableError(
            f"Layer 2 predictor {RHAISTER_PREDICTOR_ID!r} (evidence_tier="
            f"{RHAISTER_EVIDENCE_TIER!r}, {RHAISTER_UPSTREAM_LICENSE}) is a reserved v0.3.0 "
            f"architectural slot gated behind {RHAISTER_GATE_ID}. It will only be enabled "
            "after V3-Gate-G proves held-out improvement over Layer 1 pan-solid consensus."
        )

    async def aclose(self) -> None:
        """No-op cleanup hook for ``PerturbationPredictor`` protocol parity."""
        return None


__all__ = [
    "RHAISTER_EVIDENCE_TIER",
    "RHAISTER_GATE_ID",
    "RHAISTER_LICENSE_TIER",
    "RHAISTER_PREDICTOR_ID",
    "RHAISTER_UPSTREAM_LICENSE",
    "RhaisterPredictor",
]
