"""Thin, cached, zero-API-key biological enrichment connectors for PhenoCel.

Provides offline-resilient access to Enrichr, g:Profiler, and Europe PMC with a
30-day Windows-safe SQLite TTL cache. Core screening never calls these APIs
automatically; network requests occur only upon explicit invocation.
"""

from __future__ import annotations

from phenocel.enrichment.cache import (
    DEFAULT_TTL_SECONDS,
    ENV_CACHE_DIR,
    EnrichmentCache,
    default_cache_dir,
)
from phenocel.enrichment.client import (
    DEFAULT_ENRICHMENT_PROVIDER,
    DEFAULT_ENRICHR_LIBRARY,
    DEFAULT_GPROFILER_ORGANISM,
    DEFAULT_GPROFILER_SOURCES,
    DEFAULT_MIN_INTERVAL_S,
    DEFAULT_TIMEOUT,
    ENRICHR_ADD_LIST_URL,
    ENRICHR_ENRICH_URL,
    EUROPE_PMC_SEARCH_URL,
    GPROFILER_PROFILE_URL,
    THIRD_PARTY_PRIVACY_NOTICE,
    USER_AGENT,
    EnrichmentClient,
    EnrichmentProvider,
    EnrichmentResult,
    EnrichmentStatus,
    EnrichmentTerm,
    LiteratureHit,
    LiteratureResult,
    is_external_provider,
    validate_enrichment_provider,
)

__all__ = [
    "DEFAULT_ENRICHR_LIBRARY",
    "DEFAULT_ENRICHMENT_PROVIDER",
    "DEFAULT_GPROFILER_ORGANISM",
    "DEFAULT_GPROFILER_SOURCES",
    "DEFAULT_MIN_INTERVAL_S",
    "DEFAULT_TIMEOUT",
    "DEFAULT_TTL_SECONDS",
    "ENRICHR_ADD_LIST_URL",
    "ENRICHR_ENRICH_URL",
    "ENV_CACHE_DIR",
    "EUROPE_PMC_SEARCH_URL",
    "GPROFILER_PROFILE_URL",
    "THIRD_PARTY_PRIVACY_NOTICE",
    "USER_AGENT",
    "EnrichmentCache",
    "EnrichmentClient",
    "EnrichmentProvider",
    "EnrichmentResult",
    "EnrichmentStatus",
    "EnrichmentTerm",
    "LiteratureHit",
    "LiteratureResult",
    "default_cache_dir",
    "is_external_provider",
    "validate_enrichment_provider",
]
