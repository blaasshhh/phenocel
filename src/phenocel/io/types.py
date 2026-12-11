"""Typed containers for PhenoCel v0.2 bioinformatic I/O with strict Tara semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from phenocel.schemas import IdMappingReport

DEFormat = Literal["deseq2", "edger", "limma", "scanpy", "cell_eval2", "generic"]
SignatureSourceFormat = Literal[
    "discrete",
    "deseq2",
    "edger",
    "limma",
    "scanpy",
    "cell_eval2",
    "generic",
    "h5ad",
]
DuplicatePolicy = Literal["max_abs_stat", "mean", "first", "error"]
H5ADEncoding = Literal["modern", "legacy_v010"]


@dataclass(frozen=True, slots=True)
class NonFiniteAudit:
    """Explicit Tara audit of non-finite entries reclassified to ``not_measured``."""

    n_total_entries: int
    n_nan: int
    n_pos_inf: int
    n_neg_inf: int
    n_reclassified_to_not_measured: int
    affected_genes: dict[str, int]


@dataclass(frozen=True, slots=True)
class LoadedSignature:
    """Single-contrast transcriptional query signature (discrete or quantitative)."""

    source_format: SignatureSourceFormat
    is_quantitative: bool
    genes: tuple[str, ...]
    up_genes: tuple[str, ...]
    down_genes: tuple[str, ...]
    lfc: dict[str, float]
    stat: dict[str, float]
    padj: dict[str, float]
    not_measured_genes: tuple[str, ...]
    id_mapping_report: IdMappingReport
    nonfinite_audit: NonFiniteAudit
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LoadedDETable:
    """Normalized differential-expression table ready for scoring or ``PackBuilder``.

    Tara invariant: ``lfc_matrix`` encodes unmeasured or non-finite entries strictly
    as ``np.nan`` (with ``measured_mask == False``), NEVER as ``0.0``.
    """

    source_format: DEFormat
    perturbation_column: str | None
    perturbations: tuple[str, ...]
    genes: tuple[str, ...]
    lfc_matrix: NDArray[np.float32]
    stat_matrix: NDArray[np.float32] | None
    padj_matrix: NDArray[np.float32] | None
    measured_mask: NDArray[np.bool_]
    id_mapping_report: IdMappingReport
    nonfinite_audit: NonFiniteAudit
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LoadedH5AD:
    """Normalized AnnData ``.h5ad`` matrix loaded via strictly lazy ``h5py``.

    Tara invariant: ``matrix`` encodes unmeasured or sanitized non-finite entries
    strictly as ``np.nan`` (with ``measured_mask == False``), NEVER as ``0.0``.
    """

    matrix: NDArray[np.float32]
    measured_mask: NDArray[np.bool_]
    layer_name: str
    obs_names: tuple[str, ...]
    var_names_raw: tuple[str, ...]
    var_genes: tuple[str, ...]
    obs_columns: dict[str, list[Any]]
    var_columns: dict[str, list[Any]]
    anndata_encoding: H5ADEncoding
    was_sparse: bool
    id_mapping_report: IdMappingReport
    nonfinite_audit: NonFiniteAudit
    warnings: tuple[str, ...]


__all__ = [
    "DEFormat",
    "DuplicatePolicy",
    "H5ADEncoding",
    "LoadedDETable",
    "LoadedH5AD",
    "LoadedSignature",
    "NonFiniteAudit",
    "SignatureSourceFormat",
]
