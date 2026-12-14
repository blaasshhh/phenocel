"""100% offline pure-NumPy functional space engine (ULM/WMean) & commercial-safe collections."""

from __future__ import annotations

from phenocel.functional.collections import (
    BUNDLED_COLLECTION_NAMES,
    BUNDLED_DATA_DIR,
    BUNDLED_MANIFEST_PATH,
    COMPOSITE_COLLECTION_ALIASES,
    FunctionalCollection,
    build_weight_matrix,
    bundled_manifest_sha256,
    load_bundled_collection,
    load_bundled_manifest,
    load_gmt_collection,
    load_weighted_tsv_collection,
    verify_bundled_collections_integrity,
)
from phenocel.functional.engine import (
    DEFAULT_MIN_MEASURED_GENES,
    DEFAULT_MIN_PATHWAY_FRACTION,
    DEFAULT_MIN_PATHWAY_GENES,
    FUNC_EPS,
    compute_ulm_and_wmean,
    compute_ulm_and_wmean_batch,
    explain_pathway_concordance,
    infer_pathway_activities,
    score_pathway_space_cosine,
)
from phenocel.functional.hooks import (
    PathwayActivityComputationResult,
    make_pathway_activity_hook,
)

__all__ = [
    "BUNDLED_COLLECTION_NAMES",
    "BUNDLED_DATA_DIR",
    "BUNDLED_MANIFEST_PATH",
    "COMPOSITE_COLLECTION_ALIASES",
    "DEFAULT_MIN_MEASURED_GENES",
    "DEFAULT_MIN_PATHWAY_FRACTION",
    "DEFAULT_MIN_PATHWAY_GENES",
    "FUNC_EPS",
    "FunctionalCollection",
    "PathwayActivityComputationResult",
    "build_weight_matrix",
    "bundled_manifest_sha256",
    "compute_ulm_and_wmean",
    "compute_ulm_and_wmean_batch",
    "explain_pathway_concordance",
    "infer_pathway_activities",
    "load_bundled_collection",
    "load_bundled_manifest",
    "load_gmt_collection",
    "load_weighted_tsv_collection",
    "make_pathway_activity_hook",
    "score_pathway_space_cosine",
    "verify_bundled_collections_integrity",
]
