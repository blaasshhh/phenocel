"""License-aware registry for pluggable Layer 2/3 perturbation predictors.

Strict DAG & 3-Tier Licensing invariants:
- Imports ONLY Python standard library, ``phenocel.schemas``, and
  ``phenocel.predictors.protocol``.
- Filters to ``commercial_safe`` predictors by default; ``academic_nc`` predictors
  require explicit ``allow_non_commercial=True``.
- Never silently substitutes one predictor for another when a requested
  ``predictor_id`` is unknown or disallowed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from phenocel.predictors.protocol import PerturbationPredictor, PredictorUnavailableError
from phenocel.schemas import EvidenceTier, LicenseTier


@dataclass(frozen=True)
class PredictorInfo:
    """Declarative inventory entry for a registered ``PerturbationPredictor``."""

    predictor_id: str
    evidence_tier: EvidenceTier
    license_tier: LicenseTier
    upstream_license: str
    available: bool
    description: str

    def __post_init__(self) -> None:
        if not self.predictor_id.strip():
            raise ValueError("predictor_id must be non-blank")
        if not self.upstream_license.strip():
            raise ValueError("upstream_license must be non-blank")
        if not self.description.strip():
            raise ValueError("description must be non-blank")
        object.__setattr__(self, "predictor_id", self.predictor_id.strip())
        object.__setattr__(self, "upstream_license", self.upstream_license.strip())
        object.__setattr__(self, "description", self.description.strip())


@dataclass(frozen=True)
class _RegisteredPredictor:
    info: PredictorInfo
    factory: Callable[[], PerturbationPredictor]


class PredictorRegistry:
    """Registry mapping ``predictor_id`` -> ``PerturbationPredictor`` with license guards."""

    def __init__(self) -> None:
        self._entries: dict[str, _RegisteredPredictor] = {}

    def register(
        self,
        info: PredictorInfo,
        factory: Callable[[], PerturbationPredictor],
        *,
        overwrite: bool = False,
    ) -> None:
        """Register a predictor factory under ``info.predictor_id``."""
        key = info.predictor_id.strip()
        if not overwrite and key in self._entries:
            raise ValueError(f"Predictor {key!r} is already registered")
        self._entries[key] = _RegisteredPredictor(info=info, factory=factory)

    def register_instance(
        self,
        predictor: PerturbationPredictor,
        *,
        available: bool = True,
        description: str = "Registered perturbation predictor",
        overwrite: bool = False,
    ) -> None:
        """Register a pre-constructed ``PerturbationPredictor`` instance."""
        info = PredictorInfo(
            predictor_id=predictor.predictor_id,
            evidence_tier=predictor.evidence_tier,
            license_tier=predictor.license_tier,
            upstream_license=predictor.upstream_license,
            available=available,
            description=description,
        )
        self.register(info, lambda: predictor, overwrite=overwrite)

    def list_predictors(
        self,
        *,
        allow_non_commercial: bool = False,
        evidence_tier: EvidenceTier | None = None,
    ) -> list[PredictorInfo]:
        """List registered predictors, excluding ``academic_nc`` unless explicitly opted in."""
        out: list[PredictorInfo] = []
        for key in sorted(self._entries):
            info = self._entries[key].info
            if info.license_tier == "academic_nc" and not allow_non_commercial:
                continue
            if evidence_tier is not None and info.evidence_tier != evidence_tier:
                continue
            out.append(info)
        return out

    def get_info(
        self,
        predictor_id: str,
        *,
        allow_non_commercial: bool = False,
    ) -> PredictorInfo:
        """Return ``PredictorInfo`` for ``predictor_id`` enforcing 3-tier license policy."""
        key = predictor_id.strip()
        if key not in self._entries:
            raise KeyError(
                f"Unknown predictor_id {predictor_id!r}; registered: {sorted(self._entries)}"
            )
        info = self._entries[key].info
        if info.license_tier == "academic_nc" and not allow_non_commercial:
            raise PermissionError(
                f"Predictor {key!r} has license_tier='academic_nc' ({info.upstream_license}) "
                "and requires explicit allow_non_commercial=True."
            )
        return info

    def create(
        self,
        predictor_id: str,
        *,
        allow_non_commercial: bool = False,
    ) -> PerturbationPredictor:
        """Instantiate a registered predictor without silent fallback or license bypass."""
        info = self.get_info(predictor_id, allow_non_commercial=allow_non_commercial)
        if not info.available:
            raise PredictorUnavailableError(
                f"Predictor {info.predictor_id!r} ({info.evidence_tier}) is currently "
                f"unavailable: {info.description}"
            )
        return self._entries[info.predictor_id].factory()


__all__ = [
    "PredictorInfo",
    "PredictorRegistry",
]
