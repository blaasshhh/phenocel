"""Structural protocols and immutable result types for ``phenocel.scoring``.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy.sparse``, and
``phenocel.schemas``. NEVER imports ``phenocel.index``, ``pyarrow``,
``huggingface_hub``, ``httpx``, ``phenocel.inference``, ``phenocel.enrichment``,
``phenocel.mcp``, ``phenocel.reports``, ``torch``, ``transformers``, or ``pandas``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sparse
from numpy.typing import NDArray

from phenocel.schemas import ContextId, DecoderName, Modality, ToxicityAlert

RankMetric = Literal["stage1_xsum", "stage1_xcos", "stage2_xsum", "stage2_xcos"]
Direction = Literal["mimic", "reverse"]
QueryOrigin = Literal["catalog_indexed", "external_signature", "external_lfc"]
TargetDirection = Literal["up", "down"]
TauCalibrationMethod = Literal[
    "null_quantiles_all_vs_all",
    "same_decoder_catalog_percentile",
]


@runtime_checkable
class CandidateTable(Protocol):
    """Structural read-only protocol satisfied by ``phenocel.index.CandidateMetadata``."""

    @property
    def perturbation_id(self) -> tuple[str, ...]: ...

    @property
    def name(self) -> tuple[str, ...]: ...

    @property
    def modality(self) -> tuple[Modality, ...]: ...

    @property
    def concentration_um(self) -> tuple[float | None, ...]: ...

    @property
    def gene_target(self) -> tuple[str | None, ...]: ...

    @property
    def moa(self) -> tuple[str | None, ...]: ...

    @property
    def moa_list(self) -> tuple[tuple[str, ...], ...]: ...

    @property
    def clinical_phase(self) -> tuple[str | None, ...]: ...

    @property
    def known_targets(self) -> tuple[tuple[str, ...], ...]: ...

    @property
    def decoder_used(self) -> tuple[DecoderName, ...]: ...

    @property
    def benchmark_alias(self) -> tuple[str | None, ...]: ...

    @property
    def merged_synonyms(self) -> tuple[tuple[str, ...], ...]: ...

    @property
    def inclusion_tier(self) -> tuple[str, ...]: ...

    @property
    def n_valid_repeats(self) -> NDArray[np.int32]: ...

    @property
    def promiscuity_score(self) -> NDArray[np.float32]: ...

    @property
    def viability_stress_score(self) -> NDArray[np.float32]: ...

    @property
    def stress_genes_triggered(self) -> tuple[tuple[str, ...], ...]: ...

    @property
    def stage2_l2_norm(self) -> NDArray[np.float32]: ...


@runtime_checkable
class ScoringIndex(Protocol):
    """Structural read-only protocol satisfied by ``phenocel.index.ContextIndex``."""

    @property
    def context_id(self) -> ContextId: ...

    @property
    def index_version(self) -> str: ...

    @property
    def manifest(self) -> Mapping[str, Any]: ...

    @property
    def n_perturbations(self) -> int: ...

    @property
    def n_genes(self) -> int: ...

    @property
    def gene_vocab(self) -> tuple[str, ...]: ...

    @property
    def gene_to_col(self) -> Mapping[str, int]: ...

    @property
    def metadata(self) -> CandidateTable: ...

    @property
    def stage1_csc(self) -> sparse.csc_matrix: ...

    @property
    def stage2_lfc(self) -> NDArray[np.float16]: ...

    @property
    def quantile_grid(self) -> NDArray[np.float64]: ...

    @property
    def background_n(self) -> int: ...

    def stage1_row(self, row: int) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...

    def null_quantiles(self, metric_key: str) -> NDArray[np.float32]: ...

    def null_promiscuity(self, metric_key: str) -> NDArray[np.float32]: ...

    def null_theta95(self, metric_key: str) -> float: ...


@dataclass(frozen=True)
class QuerySignature:
    """Normalized dual-space query representation aligned to a context vocabulary."""

    origin: QueryOrigin
    stage1_cols: NDArray[np.int64]
    stage1_vals: NDArray[np.float64]
    stage2_cols: NDArray[np.int64]
    stage2_vals: NDArray[np.float64]
    exclude_row: int | None = None
    n_input_genes: int = 0
    n_matched_genes: int = 0
    missing_genes: tuple[str, ...] = ()
    conflicting_genes: tuple[str, ...] = ()
    label: str | None = None


@dataclass(frozen=True)
class TargetDetail:
    """Per-target Stage 2 LFC and Stage 1 weight evidence returned in Mode C."""

    gene: str
    desired_sign: Literal[1, -1]
    stage2_lfc: float
    stage1_weight: float


@dataclass(frozen=True)
class ScoredCandidate:
    """Internal scored candidate record prior to Pydantic ``MatchResult`` serialization."""

    row_index: int
    perturbation_id: str
    name: str
    modality: Modality
    context_id: ContextId
    concentration_um: float | None
    stage1_xsum: float | None
    stage1_xcos: float | None
    stage2_xsum: float | None
    stage2_xcos: float | None
    stage2_spearman: float | None
    tau_score: float
    promiscuity_score: float
    promiscuity_alert: bool
    viability_stress_score: float
    target_specificity_score: float | None
    toxicity_alert: ToxicityAlert
    moa: str | None
    clinical_phase: str | None
    known_targets: tuple[str, ...]
    matched_genes_up: tuple[str, ...]
    matched_genes_down: tuple[str, ...]
    aggravated_genes_up: tuple[str, ...] = ()
    aggravated_genes_down: tuple[str, ...] = ()
    target_details: tuple[TargetDetail, ...] = ()


@dataclass(frozen=True)
class SearchDiagnostics:
    """Transparent scientific and statistical diagnostics for every search query."""

    context_id: ContextId
    index_version: str
    mode: Literal["search", "target_modulators"]
    query_origin: QueryOrigin | Literal["target_modulation"]
    direction: Direction | None
    rank_metric: RankMetric | Literal["target_specificity"]
    top_n: int | None
    tau_calibration_method: TauCalibrationMethod
    strict_sign: bool
    max_promiscuity_filter: float | None
    clinical_phases_filter: tuple[str, ...] | None
    modalities_filter: tuple[Modality, ...] | None
    exclude_high_toxicity: bool
    n_candidates_total: int
    n_candidates_eligible: int
    n_returned: int
    n_query_genes_input: int
    n_query_genes_matched: int
    query_coverage: float
    n_up_selected: int
    n_down_selected: int
    missing_genes: tuple[str, ...]
    conflicting_genes: tuple[str, ...]
    undersized_signature: bool
    undersized_warning: str | None
    background_policy: str
    background_n: int
    mixed_modality_background_diagnostic: Mapping[str, Any] | None
    decoder_background_n: Mapping[str, int] | None = None
    targets_missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    """Paired ranked candidates and statistical diagnostics returned by ``DualSpaceScorer``."""

    candidates: tuple[ScoredCandidate, ...]
    diagnostics: SearchDiagnostics


__all__ = [
    "CandidateTable",
    "Direction",
    "QueryOrigin",
    "QuerySignature",
    "RankMetric",
    "ScoredCandidate",
    "ScoringIndex",
    "SearchDiagnostics",
    "SearchResult",
    "TargetDetail",
    "TargetDirection",
    "TauCalibrationMethod",
]
