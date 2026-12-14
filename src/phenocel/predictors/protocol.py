"""Model-agnostic Layer 2/3 predictor protocol, request, and Tara-compliant artifact contracts.

Strict DAG & Zero-PyTorch invariants:
- Imports ONLY Python standard library, ``numpy``, and ``phenocel.schemas``.
- Never imports ``packs``, ``scoring``, ``functional``, ``io``, ``ids``, ``enrichment``,
  ``reports``, ``sdk``, ``mcp``, ``cli``, ``index``, ``inference``, or ``torch``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from phenocel.schemas import (
    ArtifactHandle,
    DomainStatus,
    EvidenceTier,
    IndicationContext,
    LicenseTier,
    MeasurementStatus,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QueryConfidence,
    ScreeningResponseV2,
    SimulationSummaryResponse,
    ViabilityAssessment,
)


class PredictorError(RuntimeError):
    """Base error raised by pluggable Layer 2/3 perturbation predictors."""


class PredictorUnavailableError(PredictorError):
    """Raised when a predictor is disabled, unconfigured, or gated behind a pending gate."""


@dataclass(frozen=True)
class PredictionRequest:
    """Model-agnostic perturbation prediction request targeting ``PerturbationPredictor``."""

    spec: PerturbationSpecV2
    domain_status: DomainStatus = "zero_shot_OOD"
    indication_context: IndicationContext = "unspecified"
    use_cache: bool = True
    n_repeats: int | None = None
    temperature: float | None = None
    max_new_tokens: int | None = None
    seed: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_repeats is not None and (
            isinstance(self.n_repeats, bool)
            or not isinstance(self.n_repeats, int)
            or self.n_repeats < 1
        ):
            raise ValueError(f"n_repeats must be None or an integer >= 1 (got {self.n_repeats!r})")
        if self.temperature is not None:
            if isinstance(self.temperature, bool) or not isinstance(
                self.temperature, (int, float)
            ):
                raise ValueError(
                    f"temperature must be None or a finite number (got {self.temperature!r})"
                )
            temp = float(self.temperature)
            if not math.isfinite(temp) or temp < 0.0:
                raise ValueError(
                    f"temperature must be finite and >= 0.0 (got {self.temperature!r})"
                )
            object.__setattr__(self, "temperature", temp)
        if self.max_new_tokens is not None and (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens < 1
        ):
            raise ValueError(
                f"max_new_tokens must be None or an integer >= 1 (got {self.max_new_tokens!r})"
            )
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0
        ):
            raise ValueError(
                f"seed must be None or a non-negative integer (got {self.seed!r})"
            )
        object.__setattr__(self, "extra", dict(self.extra))


@dataclass(frozen=True, kw_only=True)
class PredictionArtifact:
    """Model-agnostic continuous DE prediction artifact honoring Tara ``not_measured != 0.0``.

    In Stage-1-only mode (e.g., ``RPE1`` small-molecule simulation where transferring
    ``decoders/tahoe`` is forbidden), ``stage2_status == "not_measured"``,
    ``predicted_lfc is None``, ``predicted_expr is None``, and ``measured_mask`` is
    strictly all-``False`` (zero silent ``0.0`` imputation).
    """

    predictor_id: str
    spec: PerturbationSpecV2
    evidence_tier: EvidenceTier
    license_tier: LicenseTier
    upstream_license: str
    domain_status: DomainStatus
    stage2_status: MeasurementStatus
    genes: tuple[str, ...]
    predicted_lfc: NDArray[np.float32] | None
    measured_mask: NDArray[np.bool_]
    viability: ViabilityAssessment
    confidence: QueryConfidence
    provenance: ProvenanceBlockV2
    predicted_expr: NDArray[np.float32] | None = None
    stage1_weights: NDArray[np.float64] | None = None
    stage1_up: tuple[str, ...] = ()
    stage1_down: tuple[str, ...] = ()
    cache_hits: int = 0
    cache_misses: int = 0
    warnings: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.predictor_id, str) or not self.predictor_id.strip():
            raise ValueError("predictor_id must be a non-empty string")
        if not isinstance(self.upstream_license, str) or not self.upstream_license.strip():
            raise ValueError("upstream_license must be a non-empty string")

        genes_norm = tuple(str(g).strip().upper() for g in self.genes)
        if not genes_norm or any(not g for g in genes_norm):
            raise ValueError("genes must be a non-empty sequence of non-blank symbols")
        if len(set(genes_norm)) != len(genes_norm):
            raise ValueError("genes must not contain duplicate symbols")
        n_genes = len(genes_norm)
        object.__setattr__(self, "genes", genes_norm)

        mask_arr = np.asarray(self.measured_mask, dtype=np.bool_).copy()
        if mask_arr.ndim != 1 or mask_arr.shape[0] != n_genes:
            raise ValueError(
                f"measured_mask must have shape ({n_genes},) (got {mask_arr.shape})"
            )

        if self.stage2_status == "not_measured":
            if self.predicted_lfc is not None or self.predicted_expr is not None:
                raise ValueError(
                    "Tara rule violation: stage2_status='not_measured' requires "
                    "predicted_lfc=None and predicted_expr=None"
                )
            if bool(np.any(mask_arr)):
                raise ValueError(
                    "Tara rule violation: stage2_status='not_measured' requires "
                    "measured_mask to be all-False"
                )
        else:
            if self.predicted_lfc is None:
                raise ValueError("stage2_status='measured' requires a 1D predicted_lfc array")
            lfc_arr = np.asarray(self.predicted_lfc, dtype=np.float32).copy()
            if lfc_arr.ndim != 1 or lfc_arr.shape[0] != n_genes:
                raise ValueError(
                    f"predicted_lfc must have shape ({n_genes},) (got {lfc_arr.shape})"
                )
            if bool(np.any(np.isinf(lfc_arr))):
                raise ValueError(
                    "Tara rule violation: predicted_lfc must encode missing values as NaN, "
                    "never +/-inf"
                )
            finite_mask = np.isfinite(lfc_arr)
            if not bool(np.array_equal(mask_arr, finite_mask)):
                raise ValueError(
                    "Tara rule violation: measured_mask must match np.isfinite(predicted_lfc)"
                )
            if not bool(np.any(mask_arr)):
                raise ValueError(
                    "Tara rule violation: stage2_status='measured' requires at least one finite "
                    "measured gene (use stage2_status='not_measured' with predicted_lfc=None)"
                )
            lfc_arr.flags.writeable = False
            object.__setattr__(self, "predicted_lfc", lfc_arr)

            if self.predicted_expr is not None:
                expr_arr = np.asarray(self.predicted_expr, dtype=np.float32).copy()
                if expr_arr.ndim != 1 or expr_arr.shape[0] != n_genes:
                    raise ValueError(
                        f"predicted_expr must have shape ({n_genes},) (got {expr_arr.shape})"
                    )
                if bool(np.any(np.isinf(expr_arr))):
                    raise ValueError("predicted_expr must not contain +/-inf")
                expr_arr.flags.writeable = False
                object.__setattr__(self, "predicted_expr", expr_arr)

        mask_arr.flags.writeable = False
        object.__setattr__(self, "measured_mask", mask_arr)

        if self.stage1_weights is not None:
            s1_arr = np.asarray(self.stage1_weights, dtype=np.float64).copy()
            if s1_arr.ndim != 1 or s1_arr.shape[0] != n_genes:
                raise ValueError(
                    f"stage1_weights must have shape ({n_genes},) (got {s1_arr.shape})"
                )
            if not bool(np.all(np.isfinite(s1_arr))):
                raise ValueError("stage1_weights must contain only finite values")
            s1_arr.flags.writeable = False
            object.__setattr__(self, "stage1_weights", s1_arr)

        if self.cache_hits < 0 or self.cache_misses < 0:
            raise ValueError("cache_hits and cache_misses must be >= 0")

        object.__setattr__(self, "stage1_up", tuple(str(g).upper() for g in self.stage1_up))
        object.__setattr__(self, "stage1_down", tuple(str(g).upper() for g in self.stage1_down))
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings if str(w).strip()))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def n_genes_measured(self) -> int:
        """Number of genes with measured continuous Stage 2 DE values (Tara rule)."""
        return int(np.count_nonzero(self.measured_mask))

    @property
    def n_stage1_genes(self) -> int:
        """Number of genes with non-zero Stage 1 directional weights."""
        if self.stage1_weights is not None:
            return int(np.count_nonzero(self.stage1_weights != 0.0))
        return len(self.stage1_up) + len(self.stage1_down)

    def top_genes(self, top_k: int = 25) -> tuple[list[str], list[str]]:
        """Extract up to ``top_k`` up-regulated and down-regulated gene symbols."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be an integer >= 1 (got {top_k!r})")

        if self.stage1_up or self.stage1_down:
            return list(self.stage1_up[:top_k]), list(self.stage1_down[:top_k])

        if self.stage1_weights is not None:
            s1 = self.stage1_weights
            pos_cols = [col for col in range(len(self.genes)) if float(s1[col]) > 0.0]
            pos_cols.sort(key=lambda col: (-float(s1[col]), col))
            neg_cols = [col for col in range(len(self.genes)) if float(s1[col]) < 0.0]
            neg_cols.sort(key=lambda col: (float(s1[col]), col))
            return (
                [self.genes[col] for col in pos_cols[:top_k]],
                [self.genes[col] for col in neg_cols[:top_k]],
            )

        if self.predicted_lfc is not None:
            lfc = self.predicted_lfc
            valid_idx = np.flatnonzero(self.measured_mask)
            if valid_idx.size == 0:
                return [], []
            vals = lfc[valid_idx]
            pos_local = valid_idx[vals > np.float32(0.0)]
            neg_local = valid_idx[vals < np.float32(0.0)]
            pos_sorted = sorted(
                (int(i) for i in pos_local.tolist()),
                key=lambda col: (-float(lfc[col]), col),
            )
            neg_sorted = sorted(
                (int(i) for i in neg_local.tolist()),
                key=lambda col: (float(lfc[col]), col),
            )
            return (
                [self.genes[col] for col in pos_sorted[:top_k]],
                [self.genes[col] for col in neg_sorted[:top_k]],
            )

        return [], []

    def to_artifact_handle(
        self,
        artifact_id: str,
        *,
        top_k: int = 25,
        expires_policy: str = "session_lru_32",
    ) -> ArtifactHandle:
        """Build a compact MCP v2 ``ArtifactHandle`` (``kind='simulation'``)."""
        top_up, top_down = self.top_genes(top_k=top_k)
        return ArtifactHandle(
            artifact_id=artifact_id,
            kind="simulation",
            n_genes_measured=self.n_genes_measured,
            top_up=top_up,
            top_down=top_down,
            expires_policy=expires_policy,
            evidence_tier=self.evidence_tier,
        )

    def to_summary_response(
        self,
        artifact_id: str,
        *,
        top_k: int = 25,
        expires_policy: str = "session_lru_32",
        search_summary: ScreeningResponseV2 | None = None,
    ) -> SimulationSummaryResponse:
        """Build a compact ``SimulationSummaryResponse`` (target <= 4 KB without search)."""
        handle = self.to_artifact_handle(
            artifact_id=artifact_id,
            top_k=top_k,
            expires_policy=expires_policy,
        )
        return SimulationSummaryResponse(
            artifact_handle=handle,
            spec=self.spec,
            confidence=self.confidence,
            viability=self.viability,
            search_summary=search_summary,
            cache_hits=self.cache_hits,
            cache_misses=self.cache_misses,
            warnings=list(self.warnings),
            provenance=self.provenance,
        )


@runtime_checkable
class PerturbationPredictor(Protocol):
    """Model-agnostic protocol for Layer 2 (CPU transfer) and Layer 3 (virtual cell) plugins."""

    @property
    def predictor_id(self) -> str: ...

    @property
    def evidence_tier(self) -> EvidenceTier: ...

    @property
    def license_tier(self) -> LicenseTier: ...

    @property
    def upstream_license(self) -> str: ...

    async def predict(self, request: PredictionRequest) -> PredictionArtifact: ...

    async def aclose(self) -> None: ...


__all__ = [
    "PerturbationPredictor",
    "PredictionArtifact",
    "PredictionRequest",
    "PredictorError",
    "PredictorUnavailableError",
]
