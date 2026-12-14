"""Typed Pack v2 in-memory containers, Tara accessors, and structural builder protocols.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``phenocel.schemas``,
and ``phenocel.packs.manifest``. Zero imports from ``phenocel.io``,
``phenocel.scoring``, ``phenocel.functional``, or ``phenocel.index``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from phenocel.packs.manifest import PackManifest
from phenocel.schemas import (
    IdMappingReport,
    KinaseFamily,
    MeasurementStatus,
    Modality,
    ViabilityExperimentalSource,
)

PackFormatVersion = Literal["2.0", "1.0_compat"]


@dataclass(frozen=True)
class GeneMetadataTable:
    """Columnar gene metadata aligned ``0..G-1`` from ``gene_metadata.parquet``."""

    col_idx: NDArray[np.int32]
    hgnc_symbol: tuple[str, ...]
    ensembl_id: tuple[str | None, ...]
    uniprot_ids: tuple[tuple[str, ...], ...]
    entrez_id: tuple[int | None, ...]
    aliases: tuple[tuple[str, ...], ...]
    kinase_family: tuple[KinaseFamily, ...]
    gene_to_col: Mapping[str, int] = field(init=False)

    def __post_init__(self) -> None:
        lookup = {sym: idx for idx, sym in enumerate(self.hgnc_symbol)}
        object.__setattr__(self, "gene_to_col", MappingProxyType(lookup))

    def __len__(self) -> int:
        return len(self.hgnc_symbol)


@dataclass(frozen=True)
class PackPerturbationMetadata:
    """Columnar perturbation metadata aligned ``0..M-1`` from ``metadata.parquet``.

    Tara invariant: unmeasured scalar statistics (``promiscuity_score``,
    ``szalai_acute_stress_z``, ``szalai_prolif_arrest_z``, ``l2_offtarget_norm``)
    are stored as ``np.nan`` (NEVER ``0.0``).
    """

    row_index: NDArray[np.int32]
    perturbation_id: tuple[str, ...]
    name: tuple[str, ...]
    modality: tuple[Modality, ...]
    dose_um: tuple[float | None, ...]
    cell_line_scope: tuple[str | None, ...]
    smiles_canonical: tuple[str | None, ...]
    inchikey: tuple[str | None, ...]
    murcko_scaffold: tuple[str | None, ...]
    scaffold_cluster_id: tuple[str | None, ...]
    moa: tuple[str | None, ...]
    clinical_phase: tuple[str | None, ...]
    known_targets: tuple[tuple[str, ...], ...]
    metadata_source: tuple[str | None, ...]
    n_genes_measured: NDArray[np.int32]
    n_lines_measured: NDArray[np.int32]
    promiscuity_score: NDArray[np.float32]
    szalai_acute_stress_z: NDArray[np.float32]
    szalai_prolif_arrest_z: NDArray[np.float32]
    l2_offtarget_norm: NDArray[np.float32]

    def __len__(self) -> int:
        return len(self.perturbation_id)


@dataclass(frozen=True)
class BasalExprData:
    """Embedded ``basal_expr.npz`` honoring Tara ``not_measured != 0.0``."""

    basal_mean: NDArray[np.float16]
    basal_expressed_frac: NDArray[np.float16]
    basal_measured_mask: NDArray[np.bool_]

    def __len__(self) -> int:
        return int(self.basal_measured_mask.shape[0])

    def gene_basal_by_col(
        self, col_idx: int
    ) -> tuple[MeasurementStatus, float | None, float | None]:
        """Return ``(basal_status, basal_mean, basal_expressed_frac)`` for column ``col_idx``.

        Distinguishes ``('not_measured', None, None)`` from ``('measured', 0.0, 0.0)``.
        """
        if col_idx < 0 or col_idx >= len(self):
            raise IndexError(f"col_idx {col_idx} out of bounds for {len(self)} genes")
        if not bool(self.basal_measured_mask[col_idx]):
            return ("not_measured", None, None)
        mean_val = float(self.basal_mean[col_idx])
        if not math.isfinite(mean_val):
            return ("not_measured", None, None)
        frac_val = float(self.basal_expressed_frac[col_idx])
        frac_out: float | None = frac_val if math.isfinite(frac_val) else None
        return ("measured", mean_val, frac_out)


@dataclass(frozen=True)
class CellLineStatsLayer:
    """Compact Tara-pure multi-cell-line stats layer (no dense ``(L, M, G)`` tensor).

    Stores only measured ``(perturbation_idx, line_idx)`` pairs in ``pair_de``
    (shape ``(N_pairs, G_sub)``, ``float16``, with ``NaN`` encoding genes not
    measured in that line) alongside the boolean observation matrix
    ``perturbation_line_measured`` of shape ``(M, L)``.
    """

    cell_lines: tuple[str, ...]
    perturbation_line_measured: NDArray[np.bool_]
    pair_perturbation_idx: NDArray[np.int32]
    pair_line_idx: NDArray[np.int32]
    pair_de: NDArray[np.float16]
    line_gene_indices: NDArray[np.int32] | None = None
    _pair_lookup: Mapping[tuple[int, int], int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        lookup: dict[tuple[int, int], int] = {}
        for pos in range(int(self.pair_perturbation_idx.shape[0])):
            key = (int(self.pair_perturbation_idx[pos]), int(self.pair_line_idx[pos]))
            lookup[key] = pos
        object.__setattr__(self, "_pair_lookup", MappingProxyType(lookup))

    @property
    def n_lines(self) -> int:
        return len(self.cell_lines)

    @property
    def n_pairs(self) -> int:
        return int(self.pair_perturbation_idx.shape[0])

    def measured_lines_for_row(self, row_idx: int) -> tuple[str, ...]:
        """Return the exact cell lines measured for perturbation ``row_idx``."""
        mask_row = self.perturbation_line_measured[row_idx]
        return tuple(self.cell_lines[idx] for idx in np.flatnonzero(mask_row).tolist())

    def n_lines_measured_for_row(self, row_idx: int) -> int:
        """Return ``n_lines_measured`` for perturbation ``row_idx``."""
        return int(np.sum(self.perturbation_line_measured[row_idx]))

    def pair_de_for(
        self, row_idx: int, line_idx: int
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]] | None:
        """Return ``(values_f32, measured_mask)`` for measured ``(row_idx, line_idx)``, or None."""
        pos = self._pair_lookup.get((row_idx, line_idx))
        if pos is None:
            return None
        vals = np.asarray(self.pair_de[pos], dtype=np.float32)
        mask = np.isfinite(vals)
        return vals, mask


@dataclass(frozen=True)
class PathwayActivityLayer:
    """Optional offline pathway activity layer ``(M, P)`` with ``NaN`` = ``not_measured``."""

    pathway_ids: tuple[str, ...]
    scores: NDArray[np.float16]
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def row_activities(self, row_idx: int) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        vals = np.asarray(self.scores[row_idx], dtype=np.float32)
        return vals, np.isfinite(vals)


@dataclass(frozen=True)
class ViabilityLayer:
    """Optional experimental viability layer aligned ``0..M-1`` (Tara ``not_measured != 0.0``)."""

    viability_status: tuple[MeasurementStatus, ...]
    experimental_source: tuple[ViabilityExperimentalSource | None, ...]
    viability_score: tuple[float | None, ...]
    selectivity_index: tuple[float | None, ...]

    def __len__(self) -> int:
        return len(self.viability_status)

    def for_row(
        self, row_idx: int
    ) -> tuple[MeasurementStatus, ViabilityExperimentalSource | None, float | None, float | None]:
        return (
            self.viability_status[row_idx],
            self.experimental_source[row_idx],
            self.viability_score[row_idx],
            self.selectivity_index[row_idx],
        )


@dataclass(frozen=True, slots=True)
class PackPerturbationInput:
    """Metadata row supplied to ``PackBuilder`` for each perturbation ``0..M-1``."""

    perturbation_id: str
    name: str
    modality: Modality = "small_molecule"
    dose_um: float | None = None
    cell_line_scope: str | None = None
    smiles_canonical: str | None = None
    inchikey: str | None = None
    murcko_scaffold: str | None = None
    scaffold_cluster_id: str | None = None
    moa: str | None = None
    clinical_phase: str | None = None
    known_targets: tuple[str, ...] = ()
    metadata_source: str | None = None
    n_lines_measured: int | None = None


@dataclass(frozen=True, slots=True)
class ViabilityRowInput:
    """Per-perturbation experimental viability row supplied to ``PackBuilder``."""

    viability_status: MeasurementStatus
    experimental_source: ViabilityExperimentalSource | None = None
    viability_score: float | None = None
    selectivity_index: float | None = None


@dataclass(frozen=True)
class SzalaiHookResult:
    """Output returned by an injectable ``SzalaiHook``."""

    acute_stress_z: NDArray[np.float32]
    prolif_arrest_z: NDArray[np.float32]
    szalai_panel: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NullBuilderHookResult:
    """Output returned by an injectable ``NullBuilderHook``."""

    arrays: Mapping[str, NDArray[Any]]
    promiscuity_score: NDArray[np.float32] | None = None
    null_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PathwayActivityHookResult:
    """Output returned by an injectable ``PathwayActivityHook``."""

    pathway_ids: tuple[str, ...]
    scores: NDArray[np.float16]
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SzalaiHookResultLike(Protocol):
    """Structural protocol satisfied by ``SzalaiHookResult`` and ``phenocel.scoring`` outputs."""

    @property
    def acute_stress_z(self) -> NDArray[np.float32]: ...

    @property
    def prolif_arrest_z(self) -> NDArray[np.float32]: ...

    @property
    def szalai_panel(self) -> Mapping[str, Any]: ...


@runtime_checkable
class NullBuilderHookResultLike(Protocol):
    """Structural protocol satisfied by ``NullBuilderHookResult`` and scoring outputs."""

    @property
    def arrays(self) -> Mapping[str, NDArray[Any]]: ...

    @property
    def promiscuity_score(self) -> NDArray[np.float32] | None: ...

    @property
    def null_config(self) -> Mapping[str, Any]: ...


@runtime_checkable
class PathwayActivityHookResultLike(Protocol):
    """Structural protocol satisfied by ``PathwayActivityHookResult`` and ``functional`` outputs."""

    @property
    def pathway_ids(self) -> tuple[str, ...]: ...

    @property
    def scores(self) -> NDArray[np.float16]: ...

    @property
    def metadata(self) -> Mapping[str, Any]: ...


@runtime_checkable
class SzalaiHook(Protocol):
    """Injectable hook computing decoupled Szalai stress/proliferation proxies."""

    def __call__(
        self,
        gene_de: NDArray[np.float32],
        genes: tuple[str, ...],
        modalities: tuple[Modality, ...],
    ) -> SzalaiHookResultLike: ...


@runtime_checkable
class NullBuilderHook(Protocol):
    """Injectable hook computing empirical mono-modality null distributions."""

    def __call__(
        self,
        gene_de: NDArray[np.float32],
        modalities: tuple[Modality, ...],
    ) -> NullBuilderHookResultLike: ...


@runtime_checkable
class PathwayActivityHook(Protocol):
    """Injectable hook computing offline functional pathway activity matrices."""

    def __call__(
        self,
        gene_de: NDArray[np.float32],
        genes: tuple[str, ...],
    ) -> PathwayActivityHookResultLike: ...


@runtime_checkable
class NormalizedDETableLike(Protocol):
    """Structural protocol matching ``phenocel.io.types.LoadedDETable`` without importing ``io``."""

    @property
    def perturbations(self) -> tuple[str, ...]: ...

    @property
    def genes(self) -> tuple[str, ...]: ...

    @property
    def lfc_matrix(self) -> NDArray[np.float32]: ...

    @property
    def measured_mask(self) -> NDArray[np.bool_]: ...


@runtime_checkable
class NormalizedH5ADLike(Protocol):
    """Structural protocol matching ``phenocel.io.types.LoadedH5AD`` without importing ``io``."""

    @property
    def obs_names(self) -> tuple[str, ...]: ...

    @property
    def var_genes(self) -> tuple[str, ...]: ...

    @property
    def matrix(self) -> NDArray[np.float32]: ...

    @property
    def measured_mask(self) -> NDArray[np.bool_]: ...

    @property
    def obs_columns(self) -> dict[str, list[Any]]: ...


@dataclass(frozen=True)
class PackBuildResult:
    """Result emitted by ``PackBuilder.build*`` upon atomic pack finalization."""

    pack_dir: Path
    manifest: PackManifest
    manifest_sha256: str
    id_mapping_report: IdMappingReport


__all__ = [
    "BasalExprData",
    "CellLineStatsLayer",
    "GeneMetadataTable",
    "NormalizedDETableLike",
    "NormalizedH5ADLike",
    "NullBuilderHook",
    "NullBuilderHookResult",
    "NullBuilderHookResultLike",
    "PackBuildResult",
    "PackFormatVersion",
    "PackPerturbationInput",
    "PackPerturbationMetadata",
    "PathwayActivityHook",
    "PathwayActivityHookResult",
    "PathwayActivityHookResultLike",
    "PathwayActivityLayer",
    "SzalaiHook",
    "SzalaiHookResult",
    "SzalaiHookResultLike",
    "ViabilityLayer",
    "ViabilityRowInput",
]
