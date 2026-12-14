"""Structural Pack v2 protocols and ``CoverageError`` for ``phenocel.scoring``.

Decouples the v0.2 scoring engine from ``phenocel.packs`` so ``scoring/`` satisfies
the strict module DAG (imports ONLY Python stdlib, ``numpy``, ``scipy.sparse``, and
``phenocel.schemas``; ZERO imports from ``phenocel.packs`` or ``pyarrow``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sparse
from numpy.typing import NDArray

from phenocel.schemas import (
    EvidenceTier,
    KinaseFamily,
    LicenseTier,
    MeasurementStatus,
    Modality,
    ViabilityExperimentalSource,
)


class CoverageError(KeyError):
    """Raised on missing requested cell lines, dose, or layer (zero silent substitution)."""


@runtime_checkable
class GeneMetadataLike(Protocol):
    """Structural protocol matching ``phenocel.packs.types.GeneMetadataTable``."""

    @property
    def col_idx(self) -> NDArray[np.int32]: ...

    @property
    def hgnc_symbol(self) -> tuple[str, ...]: ...

    @property
    def ensembl_id(self) -> tuple[str | None, ...]: ...

    @property
    def uniprot_ids(self) -> tuple[tuple[str, ...], ...]: ...

    @property
    def entrez_id(self) -> tuple[int | None, ...]: ...

    @property
    def aliases(self) -> tuple[tuple[str, ...], ...]: ...

    @property
    def kinase_family(self) -> tuple[KinaseFamily, ...]: ...

    @property
    def gene_to_col(self) -> Mapping[str, int]: ...

    def __len__(self) -> int: ...


@runtime_checkable
class PerturbationMetadataLike(Protocol):
    """Structural protocol matching ``phenocel.packs.types.PackPerturbationMetadata``."""

    @property
    def row_index(self) -> NDArray[np.int32]: ...

    @property
    def perturbation_id(self) -> tuple[str, ...]: ...

    @property
    def name(self) -> tuple[str, ...]: ...

    @property
    def modality(self) -> tuple[Modality, ...]: ...

    @property
    def dose_um(self) -> tuple[float | None, ...]: ...

    @property
    def cell_line_scope(self) -> tuple[str | None, ...]: ...

    @property
    def smiles_canonical(self) -> tuple[str | None, ...]: ...

    @property
    def inchikey(self) -> tuple[str | None, ...]: ...

    @property
    def murcko_scaffold(self) -> tuple[str | None, ...]: ...

    @property
    def scaffold_cluster_id(self) -> tuple[str | None, ...]: ...

    @property
    def moa(self) -> tuple[str | None, ...]: ...

    @property
    def clinical_phase(self) -> tuple[str | None, ...]: ...

    @property
    def known_targets(self) -> tuple[tuple[str, ...], ...]: ...

    @property
    def metadata_source(self) -> tuple[str | None, ...]: ...

    @property
    def n_genes_measured(self) -> NDArray[np.int32]: ...

    @property
    def n_lines_measured(self) -> NDArray[np.int32]: ...

    @property
    def promiscuity_score(self) -> NDArray[np.float32]: ...

    @property
    def szalai_acute_stress_z(self) -> NDArray[np.float32]: ...

    @property
    def szalai_prolif_arrest_z(self) -> NDArray[np.float32]: ...

    @property
    def l2_offtarget_norm(self) -> NDArray[np.float32]: ...

    def __len__(self) -> int: ...


@runtime_checkable
class BasalExprLike(Protocol):
    """Structural protocol matching ``phenocel.packs.types.BasalExprData``."""

    @property
    def basal_mean(self) -> NDArray[np.float16]: ...

    @property
    def basal_expressed_frac(self) -> NDArray[np.float16]: ...

    @property
    def basal_measured_mask(self) -> NDArray[np.bool_]: ...

    def __len__(self) -> int: ...

    def gene_basal_by_col(
        self, col_idx: int
    ) -> tuple[MeasurementStatus, float | None, float | None]: ...


@runtime_checkable
class CellLineStatsLike(Protocol):
    """Structural protocol matching ``phenocel.packs.types.CellLineStatsLayer``."""

    @property
    def cell_lines(self) -> tuple[str, ...]: ...

    @property
    def perturbation_line_measured(self) -> NDArray[np.bool_]: ...

    @property
    def pair_perturbation_idx(self) -> NDArray[np.int32]: ...

    @property
    def pair_line_idx(self) -> NDArray[np.int32]: ...

    @property
    def pair_de(self) -> NDArray[np.float16]: ...

    @property
    def line_gene_indices(self) -> NDArray[np.int32] | None: ...

    @property
    def n_lines(self) -> int: ...

    @property
    def n_pairs(self) -> int: ...

    def measured_lines_for_row(self, row_idx: int) -> tuple[str, ...]: ...

    def n_lines_measured_for_row(self, row_idx: int) -> int: ...

    def pair_de_for(
        self, row_idx: int, line_idx: int
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]] | None: ...


@runtime_checkable
class PathwayActivityLike(Protocol):
    """Structural protocol matching ``phenocel.packs.types.PathwayActivityLayer``."""

    @property
    def pathway_ids(self) -> tuple[str, ...]: ...

    @property
    def scores(self) -> NDArray[np.float16]: ...

    @property
    def metadata(self) -> Mapping[str, Any]: ...

    def row_activities(self, row_idx: int) -> tuple[NDArray[np.float32], NDArray[np.bool_]]: ...


@runtime_checkable
class ViabilityLayerLike(Protocol):
    """Structural protocol matching ``phenocel.packs.types.ViabilityLayer``."""

    @property
    def viability_status(self) -> tuple[MeasurementStatus, ...]: ...

    @property
    def experimental_source(self) -> tuple[ViabilityExperimentalSource | None, ...]: ...

    @property
    def viability_score(self) -> tuple[float | None, ...]: ...

    @property
    def selectivity_index(self) -> tuple[float | None, ...]: ...

    def __len__(self) -> int: ...

    def for_row(
        self, row_idx: int
    ) -> tuple[
        MeasurementStatus, ViabilityExperimentalSource | None, float | None, float | None
    ]: ...


@runtime_checkable
class PackLike(Protocol):
    """Structural protocol matching ``phenocel.packs.store.LoadedPack``."""

    @property
    def pack_id(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def evidence_tier(self) -> EvidenceTier: ...

    @property
    def license_tier(self) -> LicenseTier: ...

    @property
    def upstream_license(self) -> str: ...

    @property
    def cell_lines(self) -> tuple[str, ...]: ...

    @property
    def doses_um(self) -> tuple[float, ...]: ...

    @property
    def layers_available(self) -> tuple[str, ...]: ...

    @property
    def raw_manifest(self) -> Mapping[str, Any]: ...

    @property
    def n_perturbations(self) -> int: ...

    @property
    def n_genes(self) -> int: ...

    @property
    def gene_metadata(self) -> GeneMetadataLike: ...

    @property
    def metadata(self) -> PerturbationMetadataLike: ...

    @property
    def basal_expr(self) -> BasalExprLike: ...

    @property
    def gene_de(self) -> NDArray[np.float16] | NDArray[np.float32]: ...

    @property
    def cell_line_stats(self) -> CellLineStatsLike | None: ...

    @property
    def pathway_activity(self) -> PathwayActivityLike | None: ...

    @property
    def viability(self) -> ViabilityLayerLike | None: ...

    @property
    def stage1_csc(self) -> sparse.csc_matrix | None: ...

    @property
    def quantile_grid(self) -> NDArray[np.float64]: ...

    @property
    def background_n(self) -> int: ...

    def gene_de_row(self, row_idx: int) -> tuple[NDArray[np.float32], NDArray[np.bool_]]: ...

    def gene_de_column(
        self, gene_symbol: str
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]: ...

    def gene_basal(
        self, gene_symbol: str
    ) -> tuple[MeasurementStatus, float | None, float | None]: ...

    def viability_for_row(
        self, row_idx: int
    ) -> tuple[
        MeasurementStatus, ViabilityExperimentalSource | None, float | None, float | None
    ]: ...

    def cell_line_coverage(self, row_idx: int) -> tuple[int, tuple[str, ...]]: ...

    def row_of(self, perturbation_id: str) -> int: ...

    def stage1_row(self, row_idx: int) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...

    def null_quantiles(self, metric_key: str) -> NDArray[np.float32]: ...

    def null_promiscuity(self, metric_key: str) -> NDArray[np.float32]: ...

    def null_theta95(self, metric_key: str) -> float: ...

    def require_cell_line(self, cell_line: str) -> None: ...

    def require_dose(self, dose_um: float, *, rtol: float = ...) -> None: ...

    def require_layer(self, layer_name: str) -> None: ...


def require_cell_line_or_raise(pack: PackLike, cell_line: str) -> None:
    """Enforce cell-line coverage and normalize any missing-coverage KeyError to CoverageError."""
    try:
        pack.require_cell_line(cell_line)
    except CoverageError:
        raise
    except KeyError as exc:
        raise CoverageError(str(exc)) from exc


def require_dose_or_raise(pack: PackLike, dose_um: float) -> None:
    """Enforce dose coverage and normalize any missing-coverage KeyError to CoverageError."""
    try:
        pack.require_dose(dose_um)
    except CoverageError:
        raise
    except KeyError as exc:
        raise CoverageError(str(exc)) from exc


def require_layer_or_raise(pack: PackLike, layer_name: str) -> None:
    """Enforce layer presence and normalize any missing-coverage KeyError to CoverageError."""
    try:
        pack.require_layer(layer_name)
    except CoverageError:
        raise
    except KeyError as exc:
        raise CoverageError(str(exc)) from exc


__all__ = [
    "BasalExprLike",
    "CellLineStatsLike",
    "CoverageError",
    "GeneMetadataLike",
    "PackLike",
    "PathwayActivityLike",
    "PerturbationMetadataLike",
    "ViabilityLayerLike",
    "require_cell_line_or_raise",
    "require_dose_or_raise",
    "require_layer_or_raise",
]
