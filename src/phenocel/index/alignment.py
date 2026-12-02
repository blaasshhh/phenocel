"""Lineage and UMI-scale alignment utilities for ``tahoe_solid`` and ``k562_aligned``.

This module implements the exact mathematical transformation defined in
``docs/SCIENTIFIC_METHODOLOGY.md`` Section 2.1 to project K562 control cells
(12,142.0 UMIs over 18,238 genes) onto the Tahoe gene vocabulary (19,720 genes,
18,127 shared genes) at the native Tahoe UMI library scale (1,543.0 UMIs), while
verifying strict ordinal invariance of the ``Source:`` top-1,000 gene ranking.

DAG invariant: this module imports ONLY Python stdlib, ``numpy``, and
``phenocel.schemas``. Zero PyTorch, Transformers, RDKit, Pandas, or
``phenocel.inference`` imports are permitted here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from phenocel.schemas import ContextId

MODEL_ID: Final[str] = "google/cellgemma-e4b"
MODEL_REVISION: Final[str] = "6212145e0131d3744171739ea5232afc6aaa7c76"

TAHOE_TARGET_UMI: Final[float] = 1543.0
K562_NATIVE_UMI: Final[float] = 12142.0

TAHOE_GENE_COUNT: Final[int] = 19720
K562_GENE_COUNT: Final[int] = 18238
SHARED_GENE_COUNT: Final[int] = 18127

DEFAULT_UMI_TOLERANCE: Final[float] = 0.05

CONTEXT_TARGET_UMI: Final[dict[ContextId, float]] = {
    "tahoe_solid": TAHOE_TARGET_UMI,
    "k562_aligned": TAHOE_TARGET_UMI,
}

_DATASET_DEFAULT_UMI: Final[dict[Literal["tahoe", "k562"], float]] = {
    "tahoe": TAHOE_TARGET_UMI,
    "k562": K562_NATIVE_UMI,
}


@dataclass(frozen=True)
class GeneAlignmentMap:
    """Deterministic index mapping between source and destination gene vocabularies."""

    src_genes: tuple[str, ...]
    dst_genes: tuple[str, ...]
    shared_genes: tuple[str, ...]
    src_indices: NDArray[np.int64]
    dst_indices: NDArray[np.int64]

    @property
    def n_shared(self) -> int:
        """Number of overlapping HGNC gene symbols between source and destination."""
        return len(self.shared_genes)


@dataclass(frozen=True)
class ControlsDataset:
    """Validated reference control expression matrix loaded from ``controls_sample.json``."""

    dataset_name: str
    genes: tuple[str, ...]
    cell_ids: tuple[str, ...]
    expression_matrix: NDArray[np.float32]
    umi_sums: NDArray[np.float64]

    @property
    def n_cells(self) -> int:
        """Number of reference control cells in the dataset."""
        return len(self.cell_ids)

    @property
    def n_genes(self) -> int:
        """Number of HGNC gene symbols in the dataset vocabulary."""
        return len(self.genes)


@dataclass(frozen=True)
class GeneBasalStats:
    """Per-gene basal expression summary across reference control cells."""

    genes: tuple[str, ...]
    mean_expr: NDArray[np.float32]
    expressed_frac: NDArray[np.float32]
    max_expr: NDArray[np.float32]

    def as_dict(self) -> dict[str, dict[str, float]]:
        """Return a mapping from HGNC symbol to basal expression statistics."""
        return {
            gene: {
                "mean_expr": float(self.mean_expr[idx]),
                "expressed_frac": float(self.expressed_frac[idx]),
                "max_expr": float(self.max_expr[idx]),
            }
            for idx, gene in enumerate(self.genes)
        }

    def get(self, gene_symbol: str) -> dict[str, float] | None:
        """Look up basal expression statistics for a single HGNC gene symbol."""
        target = gene_symbol.strip().upper()
        for idx, gene in enumerate(self.genes):
            if gene == target:
                return {
                    "mean_expr": float(self.mean_expr[idx]),
                    "expressed_frac": float(self.expressed_frac[idx]),
                    "max_expr": float(self.max_expr[idx]),
                }
        return None


def normalize_gene_vocab(genes: Sequence[str], *, label: str = "genes") -> tuple[str, ...]:
    """Strip and uppercase HGNC gene symbols while enforcing uniqueness and cleanliness."""
    if len(genes) == 0:
        raise ValueError(f"{label} must be a non-empty sequence of gene symbols")

    normalized: list[str] = []
    seen: set[str] = set()
    for idx, raw_gene in enumerate(genes):
        if not isinstance(raw_gene, str):
            raise ValueError(f"{label}[{idx}] must be a str (got {type(raw_gene).__name__})")
        if "\n" in raw_gene or "\r" in raw_gene:
            raise ValueError(f"{label}[{idx}] must be single-line (no newlines): {raw_gene!r}")
        cleaned = raw_gene.strip().upper()
        if not cleaned:
            raise ValueError(f"{label}[{idx}] must not be blank")
        if cleaned in seen:
            raise ValueError(
                f"{label} contains duplicate gene symbol (case-insensitive): {cleaned!r}"
            )
        seen.add(cleaned)
        normalized.append(cleaned)

    return tuple(normalized)


def build_gene_alignment_map(
    src_genes: Sequence[str],
    dst_genes: Sequence[str],
) -> GeneAlignmentMap:
    """Build a deterministic intersection map ordered by ``src_genes``."""
    src_norm = normalize_gene_vocab(src_genes, label="src_genes")
    dst_norm = normalize_gene_vocab(dst_genes, label="dst_genes")

    dst_lookup: dict[str, int] = {gene: idx for idx, gene in enumerate(dst_norm)}
    shared_genes: list[str] = []
    src_indices: list[int] = []
    dst_indices: list[int] = []

    for s_idx, gene in enumerate(src_norm):
        d_idx = dst_lookup.get(gene)
        if d_idx is not None:
            shared_genes.append(gene)
            src_indices.append(s_idx)
            dst_indices.append(d_idx)

    if not shared_genes:
        raise ValueError("src_genes and dst_genes share zero overlapping genes")

    return GeneAlignmentMap(
        src_genes=src_norm,
        dst_genes=dst_norm,
        shared_genes=tuple(shared_genes),
        src_indices=np.asarray(src_indices, dtype=np.int64),
        dst_indices=np.asarray(dst_indices, dtype=np.int64),
    )


def _resolve_alignment(
    src_genes: Sequence[str],
    dst_genes: Sequence[str],
    alignment: GeneAlignmentMap | None,
) -> GeneAlignmentMap:
    """Build or validate a precomputed ``GeneAlignmentMap``."""
    if alignment is None:
        return build_gene_alignment_map(src_genes, dst_genes)

    if len(src_genes) != len(alignment.src_genes):
        raise ValueError(
            f"src_genes length ({len(src_genes)}) does not match precomputed alignment "
            f"src_genes length ({len(alignment.src_genes)})"
        )
    if len(dst_genes) != len(alignment.dst_genes):
        raise ValueError(
            f"dst_genes length ({len(dst_genes)}) does not match precomputed alignment "
            f"dst_genes length ({len(alignment.dst_genes)})"
        )
    if alignment.n_shared == 0:
        raise ValueError("Precomputed alignment contains zero overlapping genes")
    return alignment


def renormalize_expression_to_umi(
    src_expr: NDArray[Any] | Sequence[Any],
    src_genes: Sequence[str],
    dst_genes: Sequence[str],
    target_umi: float = TAHOE_TARGET_UMI,
    *,
    alignment: GeneAlignmentMap | None = None,
) -> NDArray[np.float32]:
    """Project 1D or 2D ``log1p`` expression onto ``dst_genes`` and rescale UMI sum.

    Performs ``expm1 -> scale to target_umi -> log1p`` in ``float64`` over the
    exact shared gene intersection, writing ``float32`` outputs into ``dst_genes``
    slots and filling ``0.0`` for genes in ``dst_genes \\ src_genes``.
    """
    if isinstance(target_umi, bool) or not math.isfinite(target_umi) or target_umi <= 0.0:
        raise ValueError(
            f"target_umi must be finite and strictly positive (got {target_umi!r})"
        )

    resolved = _resolve_alignment(src_genes, dst_genes, alignment)

    src = np.asarray(src_expr, dtype=np.float64)
    if src.ndim not in (1, 2):
        raise ValueError(f"src_expr must be 1D or 2D (got shape {src.shape})")

    n_src_genes = len(resolved.src_genes)
    n_dst_genes = len(resolved.dst_genes)

    if src.ndim == 1:
        if src.shape[0] != n_src_genes:
            raise ValueError(
                f"src_expr length ({src.shape[0]}) must match src_genes length ({n_src_genes})"
            )
    else:
        if src.shape[0] == 0:
            raise ValueError("src_expr 2D matrix must contain at least 1 cell")
        if src.shape[1] != n_src_genes:
            raise ValueError(
                f"src_expr column count ({src.shape[1]}) must match src_genes length "
                f"({n_src_genes})"
            )

    if not np.all(np.isfinite(src)):
        raise ValueError("src_expr must contain only finite values")
    if np.any(src < 0.0):
        raise ValueError("src_expr must be non-negative (log1p UMI scale)")

    target = float(target_umi)
    if src.ndim == 1:
        umi = np.expm1(src[resolved.src_indices])
        umi_sum = float(umi.sum())
        if not math.isfinite(umi_sum) or umi_sum <= 0.0:
            raise ValueError(
                f"Shared-gene UMI sum must be finite and strictly positive (got {umi_sum!r})"
            )
        umi_scaled = umi * (target / umi_sum)
        out: NDArray[np.float32] = np.zeros(n_dst_genes, dtype=np.float32)
        out[resolved.dst_indices] = np.log1p(umi_scaled).astype(np.float32)
    else:
        umi_mat = np.expm1(src[:, resolved.src_indices])
        umi_sums = umi_mat.sum(axis=1, keepdims=True)
        if not np.all(np.isfinite(umi_sums)) or np.any(umi_sums <= 0.0):
            bad_rows = np.flatnonzero(~np.isfinite(umi_sums[:, 0]) | (umi_sums[:, 0] <= 0.0))
            raise ValueError(
                "Shared-gene UMI sum must be finite and strictly positive for all cells "
                f"(invalid row indices: {bad_rows.tolist()[:10]})"
            )
        umi_scaled_mat = umi_mat * (target / umi_sums)
        out = np.zeros((src.shape[0], n_dst_genes), dtype=np.float32)
        out[:, resolved.dst_indices] = np.log1p(umi_scaled_mat).astype(np.float32)

    if not np.all(np.isfinite(out)) or np.any(out < np.float32(0.0)):
        raise ValueError("Renormalized expression contains non-finite or negative values")
    return out


def renormalize_k562_to_tahoe(
    k562_expr: NDArray[Any] | Sequence[Any],
    k562_genes: Sequence[str],
    tahoe_genes: Sequence[str],
    *,
    alignment: GeneAlignmentMap | None = None,
) -> NDArray[np.float32]:
    """Renormalize 1D or 2D K562 control expression from 12,142.0 to 1,543.0 UMIs."""
    return renormalize_expression_to_umi(
        k562_expr,
        k562_genes,
        tahoe_genes,
        target_umi=TAHOE_TARGET_UMI,
        alignment=alignment,
    )


def rank_top_expressed_genes(
    expr: NDArray[Any] | Sequence[float],
    genes: Sequence[str],
    k: int = 1000,
) -> list[str]:
    """Return the top-``k`` strictly positive expressed genes in descending order.

    Pure-NumPy implementation strictly matching
    ``phenocel.inference.prompt_builder.format_top_genes`` without importing
    ``phenocel.inference``.
    """
    arr = np.asarray(expr)
    if arr.ndim != 1:
        raise ValueError(f"expr must be 1D (got shape {arr.shape})")
    if arr.shape[0] != len(genes):
        raise ValueError(f"expr length ({arr.shape[0]}) must match genes length ({len(genes)})")
    if not np.all(np.isfinite(arr)):
        raise ValueError("expr must contain only finite values")
    if isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be >= 1 (got {k})")

    ranked = [genes[int(i)].upper() for i in np.argsort(arr)[::-1] if arr[int(i)] > 0]
    return ranked[:k]


def verify_source_ordinal_invariance(
    src_expr: NDArray[Any] | Sequence[float],
    src_genes: Sequence[str],
    renorm_expr: NDArray[Any] | Sequence[float],
    dst_genes: Sequence[str],
    top_k: int = 1000,
    *,
    alignment: GeneAlignmentMap | None = None,
) -> bool:
    """Verify exact ``Source:`` top-``k`` ordinal invariance after UMI renormalization.

    Checks BOTH:
    1. Exact ``rank_top_expressed_genes`` equality on ``dst_genes`` between
       ``src_expr`` projected onto ``dst_genes`` (as ``float32``) and ``renorm_expr``.
    2. Exact descending value-rank profile equality against positive shared source
       values (zero rank inversions, zero float32 tie collisions, zero non-shared
       genes entering top-``k``).
    """
    if isinstance(top_k, bool) or top_k < 1:
        raise ValueError(f"top_k must be >= 1 (got {top_k})")

    resolved = _resolve_alignment(src_genes, dst_genes, alignment)

    src = np.asarray(src_expr, dtype=np.float64)
    renorm = np.asarray(renorm_expr, dtype=np.float32)
    if src.ndim != 1 or src.shape[0] != len(resolved.src_genes):
        raise ValueError(
            f"src_expr must be 1D with length {len(resolved.src_genes)} (got shape {src.shape})"
        )
    if renorm.ndim != 1 or renorm.shape[0] != len(resolved.dst_genes):
        raise ValueError(
            f"renorm_expr must be 1D with length {len(resolved.dst_genes)} "
            f"(got shape {renorm.shape})"
        )
    if not np.all(np.isfinite(src)) or np.any(src < 0.0):
        raise ValueError("src_expr must contain only finite non-negative values")
    if not np.all(np.isfinite(renorm)) or np.any(renorm < np.float32(0.0)):
        raise ValueError("renorm_expr must contain only finite non-negative values")

    src_in_dst = np.zeros(len(resolved.dst_genes), dtype=np.float32)
    src_in_dst[resolved.dst_indices] = src[resolved.src_indices].astype(np.float32)

    top_src_dst = rank_top_expressed_genes(src_in_dst, resolved.dst_genes, k=top_k)
    top_renorm = rank_top_expressed_genes(renorm, resolved.dst_genes, k=top_k)
    if top_src_dst != top_renorm:
        return False

    shared_lookup: dict[str, float] = {}
    shared_src_vals: list[float] = []
    for gene, s_idx in zip(resolved.shared_genes, resolved.src_indices.tolist(), strict=True):
        val = float(src[s_idx])
        shared_lookup[gene] = val
        if val > 0.0:
            shared_src_vals.append(val)

    if any(gene not in shared_lookup for gene in top_renorm):
        return False

    expected_vals = sorted(shared_src_vals, reverse=True)[:top_k]
    observed_vals = [shared_lookup[gene] for gene in top_renorm]
    return observed_vals == expected_vals


def verify_batch_source_ordinal_invariance(
    src_matrix: NDArray[Any] | Sequence[Sequence[float]],
    src_genes: Sequence[str],
    renorm_matrix: NDArray[Any] | Sequence[Sequence[float]],
    dst_genes: Sequence[str],
    top_k: int = 1000,
    *,
    alignment: GeneAlignmentMap | None = None,
) -> tuple[int, int]:
    """Verify ``Source:`` top-``k`` ordinal invariance across all cells in a 2D matrix."""
    resolved = _resolve_alignment(src_genes, dst_genes, alignment)

    src = np.asarray(src_matrix, dtype=np.float64)
    renorm = np.asarray(renorm_matrix, dtype=np.float32)
    if src.ndim != 2 or src.shape[0] == 0 or src.shape[1] != len(resolved.src_genes):
        raise ValueError(
            f"src_matrix must be 2D (N_cells >= 1, {len(resolved.src_genes)}) "
            f"(got shape {src.shape})"
        )
    if renorm.ndim != 2 or renorm.shape[0] != src.shape[0] or renorm.shape[1] != len(
        resolved.dst_genes
    ):
        raise ValueError(
            f"renorm_matrix must be 2D ({src.shape[0]}, {len(resolved.dst_genes)}) "
            f"(got shape {renorm.shape})"
        )

    n_passed = 0
    for idx in range(src.shape[0]):
        if verify_source_ordinal_invariance(
            src[idx],
            resolved.src_genes,
            renorm[idx],
            resolved.dst_genes,
            top_k=top_k,
            alignment=resolved,
        ):
            n_passed += 1
    return n_passed, int(src.shape[0])


def load_controls_sample(
    path: str | Path,
    dataset: Literal["tahoe", "k562"],
    *,
    expected_umi: float | None = None,
    umi_atol: float = DEFAULT_UMI_TOLERANCE,
) -> ControlsDataset:
    """Deterministically load and validate a dataset from ``controls_sample.json``."""
    if dataset not in _DATASET_DEFAULT_UMI:
        raise ValueError(f"Unsupported controls dataset {dataset!r}; expected 'tahoe' or 'k562'")
    if isinstance(umi_atol, bool) or not math.isfinite(umi_atol) or umi_atol < 0.0:
        raise ValueError(f"umi_atol must be finite and >= 0.0 (got {umi_atol!r})")

    target_umi = _DATASET_DEFAULT_UMI[dataset] if expected_umi is None else float(expected_umi)
    if isinstance(expected_umi, bool) or not math.isfinite(target_umi) or target_umi <= 0.0:
        raise ValueError(f"expected_umi must be finite and > 0.0 (got {expected_umi!r})")

    controls_path = Path(path)
    with controls_path.open("r", encoding="utf-8") as handle:
        payload: Any = json.load(handle)

    if not isinstance(payload, Mapping) or dataset not in payload:
        raise KeyError(f"Dataset {dataset!r} not found in {controls_path}")

    entry = payload[dataset]
    if not isinstance(entry, Mapping) or "genes" not in entry or "cells" not in entry:
        raise ValueError(f"Dataset {dataset!r} in {controls_path} must contain 'genes' and 'cells'")

    genes = normalize_gene_vocab(entry["genes"], label=f"{dataset}.genes")
    raw_cells = entry["cells"]
    if not isinstance(raw_cells, Sequence) or isinstance(raw_cells, (str, bytes)) or not raw_cells:
        raise ValueError(f"Dataset {dataset!r} in {controls_path} must contain a non-empty 'cells'")

    n_cells = len(raw_cells)
    n_genes = len(genes)
    matrix = np.empty((n_cells, n_genes), dtype=np.float32)
    cell_ids: list[str] = []

    for idx, cell in enumerate(raw_cells):
        if isinstance(cell, Mapping):
            if "expression" not in cell:
                raise ValueError(f"{dataset}.cells[{idx}] dict is missing 'expression'")
            raw_id = cell.get("cell_id")
            if raw_id is None:
                cell_id = f"{dataset}_cell_{idx}"
            else:
                cell_id = str(raw_id).strip()
                if not cell_id:
                    raise ValueError(f"{dataset}.cells[{idx}] has blank 'cell_id'")
            raw_expr = cell["expression"]
        else:
            cell_id = f"{dataset}_cell_{idx}"
            raw_expr = cell

        vec = np.asarray(raw_expr, dtype=np.float64)
        if vec.ndim != 1 or vec.shape[0] != n_genes:
            raise ValueError(
                f"{dataset}.cells[{idx}] expression shape {vec.shape} does not match "
                f"gene vocabulary size ({n_genes})"
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"{dataset}.cells[{idx}] contains non-finite expression values")
        if np.any(vec < 0.0):
            raise ValueError(f"{dataset}.cells[{idx}] contains negative expression values")

        matrix[idx] = vec.astype(np.float32)
        cell_ids.append(cell_id)

    umi_sums = np.expm1(matrix.astype(np.float64)).sum(axis=1)
    deviations = np.abs(umi_sums - target_umi)
    if np.any(deviations > umi_atol):
        max_dev = float(deviations.max())
        raise ValueError(
            f"{dataset} UMI sums deviate from expected {target_umi:.1f} by up to {max_dev:.6f} "
            f"(tolerance={umi_atol}, observed range=[{float(umi_sums.min()):.4f}, "
            f"{float(umi_sums.max()):.4f}])"
        )

    return ControlsDataset(
        dataset_name=dataset,
        genes=genes,
        cell_ids=tuple(cell_ids),
        expression_matrix=matrix,
        umi_sums=umi_sums,
    )


def compute_gene_basal_stats(dataset: ControlsDataset) -> GeneBasalStats:
    """Compute per-gene basal mean expression, expressed fraction, and max expression."""
    mat = dataset.expression_matrix
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] != dataset.n_genes:
        raise ValueError(
            f"ControlsDataset expression_matrix shape {mat.shape} is invalid for "
            f"{dataset.n_genes} genes"
        )

    mean_expr = mat.mean(axis=0, dtype=np.float64).astype(np.float32)
    expressed_frac = (mat > np.float32(0.0)).mean(axis=0, dtype=np.float64).astype(np.float32)
    max_expr = mat.max(axis=0).astype(np.float32)

    return GeneBasalStats(
        genes=dataset.genes,
        mean_expr=mean_expr,
        expressed_frac=expressed_frac,
        max_expr=max_expr,
    )


def select_control_cell_indices(
    dataset: ControlsDataset,
    n_cells: int,
    *,
    strategy: Literal["head", "stratified_expressed"] = "head",
) -> tuple[int, ...]:
    """Deterministically select control cell indices for multi-repeat Stage 1 generation."""
    if isinstance(n_cells, bool) or n_cells < 1 or n_cells > dataset.n_cells:
        raise ValueError(
            f"n_cells must satisfy 1 <= n_cells <= {dataset.n_cells} (got {n_cells!r})"
        )

    if strategy == "head":
        return tuple(range(n_cells))

    if strategy == "stratified_expressed":
        n_expressed = np.count_nonzero(dataset.expression_matrix > np.float32(0.0), axis=1)
        ordered = sorted(
            range(dataset.n_cells),
            key=lambda idx: (int(n_expressed[idx]), dataset.cell_ids[idx], idx),
        )
        if n_cells == 1:
            return (ordered[len(ordered) // 2],)
        if n_cells == dataset.n_cells:
            return tuple(ordered)

        positions = np.linspace(0, dataset.n_cells - 1, num=n_cells)
        selected = [ordered[int(round(float(pos)))] for pos in positions]
        return tuple(selected)

    raise ValueError(
        f"Unsupported cell selection strategy {strategy!r}; "
        "expected 'head' or 'stratified_expressed'"
    )


__all__ = [
    "CONTEXT_TARGET_UMI",
    "ControlsDataset",
    "DEFAULT_UMI_TOLERANCE",
    "GeneAlignmentMap",
    "GeneBasalStats",
    "K562_GENE_COUNT",
    "K562_NATIVE_UMI",
    "MODEL_ID",
    "MODEL_REVISION",
    "SHARED_GENE_COUNT",
    "TAHOE_GENE_COUNT",
    "TAHOE_TARGET_UMI",
    "build_gene_alignment_map",
    "compute_gene_basal_stats",
    "load_controls_sample",
    "normalize_gene_vocab",
    "rank_top_expressed_genes",
    "renormalize_expression_to_umi",
    "renormalize_k562_to_tahoe",
    "select_control_cell_indices",
    "verify_batch_source_ordinal_invariance",
    "verify_source_ordinal_invariance",
]
