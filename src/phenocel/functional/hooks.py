"""Concrete injectable ``PackBuilder`` hook for offline functional pathway activity.

Satisfies ``phenocel.packs.types.PathwayActivityHook`` and
``PathwayActivityHookResultLike`` structurally without importing ``phenocel.packs``.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``phenocel.schemas``, and
sibling modules inside ``phenocel.functional``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from phenocel.functional.collections import (
    FunctionalCollection,
    build_weight_matrix,
    bundled_manifest_sha256,
    load_bundled_collection,
)
from phenocel.functional.engine import (
    DEFAULT_MIN_MEASURED_GENES,
    DEFAULT_MIN_PATHWAY_FRACTION,
    DEFAULT_MIN_PATHWAY_GENES,
    compute_ulm_and_wmean_batch,
)
from phenocel.schemas import FunctionalMethod

_FLOAT16_SAFE_CLAMP: Final[float] = 65000.0


@dataclass(frozen=True)
class PathwayActivityComputationResult:
    """Output returned by ``make_pathway_activity_hook`` (``PathwayActivityHookResultLike``)."""

    pathway_ids: tuple[str, ...]
    scores: NDArray[np.float16]
    metadata: dict[str, Any] = field(default_factory=dict)


def make_pathway_activity_hook(
    *,
    collection: str | FunctionalCollection = "compact_primary",
    method: FunctionalMethod = "ulm",
    min_measured_genes: int = DEFAULT_MIN_MEASURED_GENES,
    min_pathway_genes: int = DEFAULT_MIN_PATHWAY_GENES,
    min_pathway_fraction: float = DEFAULT_MIN_PATHWAY_FRACTION,
) -> Callable[[NDArray[np.float32], tuple[str, ...]], PathwayActivityComputationResult]:
    """Return a concrete ``PathwayActivityHook`` computing ``(M, P)`` ``float16`` activities.

    Defaults to ``collection="compact_primary"`` (64 orthogonal pathways: 50 MSigDB
    Hallmark CC-BY-4.0 + 14 PROGENy Apache-2.0) and ``method="ulm"`` as frozen in
    ``V2-Gate-F`` (F4). Unmeasured pathways are encoded strictly as IEEE-754 ``NaN``.
    """
    if method not in ("ulm", "wmean"):
        raise ValueError(f"Unsupported functional method {method!r}; expected 'ulm' or 'wmean'")

    col_obj = (
        collection
        if isinstance(collection, FunctionalCollection)
        else load_bundled_collection(collection)
    )
    manifest_sha: str | None = (
        None if isinstance(collection, FunctionalCollection) else bundled_manifest_sha256()
    )

    def _hook(
        gene_de: NDArray[np.float32],
        genes: tuple[str, ...],
    ) -> PathwayActivityComputationResult:
        w_csc, total_sizes = build_weight_matrix(col_obj, genes)
        ulm_t, wmean = compute_ulm_and_wmean_batch(
            gene_de,
            w_csc,
            total_sizes,
            min_measured_genes=min_measured_genes,
            min_pathway_genes=min_pathway_genes,
            min_pathway_fraction=min_pathway_fraction,
        )
        raw = ulm_t if method == "ulm" else wmean
        finite = np.isfinite(raw)
        sanitized = np.full(raw.shape, np.nan, dtype=np.float64)
        if bool(np.any(finite)):
            sanitized[finite] = np.clip(
                raw[finite], -_FLOAT16_SAFE_CLAMP, _FLOAT16_SAFE_CLAMP
            )
        scores_f16 = sanitized.astype(np.float16)

        metadata: dict[str, Any] = {
            "collection": col_obj.collection_id,
            "method": method,
            "license_tier": col_obj.license_tier,
            "upstream_license": col_obj.upstream_license,
            "attribution": col_obj.attribution,
            "n_pathways": len(col_obj.pathway_ids),
            "min_measured_genes": int(min_measured_genes),
            "min_pathway_genes": int(min_pathway_genes),
            "min_pathway_fraction": float(min_pathway_fraction),
            "manifest_sha256": manifest_sha,
        }
        return PathwayActivityComputationResult(
            pathway_ids=col_obj.pathway_ids,
            scores=scores_f16,
            metadata=metadata,
        )

    return _hook


__all__ = [
    "PathwayActivityComputationResult",
    "make_pathway_activity_hook",
]
