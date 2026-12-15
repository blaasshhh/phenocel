"""Thin, zero-API-key, offline-resilient biological enrichment client for PhenoCel.

Supports three public biological context APIs without duplicating BioMCP:
1. Enrichr (Ma'ayan Lab) — pathway over-representation analysis.
2. g:Profiler (ELIXIR Estonia) — GO/KEGG/Reactome/WikiPathways enrichment.
3. Europe PMC (EMBL-EBI) — lightweight open literature co-mention search.

DAG invariant: this module imports ONLY Python stdlib, ``httpx``, and
``phenocel.enrichment.cache``. External calls are never performed automatically
during core screening; they execute only upon explicit invocation, are cached
in SQLite (30-day TTL) only on ``status == "ok"``, and degrade gracefully to
structured error statuses without raising network/HTTP/JSON exceptions.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final, Literal, NoReturn
from urllib.parse import urlsplit

import httpx

from phenocel.enrichment.cache import EnrichmentCache

EnrichmentStatus = Literal[
    "ok",
    "cached",
    "skipped_empty",
    "offline",
    "timeout",
    "rate_limited",
    "http_error",
    "invalid_response",
]
EnrichmentProvider = Literal["offline", "enrichr", "gprofiler", "none"]
DEFAULT_ENRICHMENT_PROVIDER: Final[EnrichmentProvider] = "offline"
_VALID_ENRICHMENT_PROVIDERS: Final[frozenset[str]] = frozenset(
    {"offline", "enrichr", "gprofiler", "none"}
)
_OFFLINE_SKIP_MESSAGE: Final[str] = (
    "Air-gapped offline mode active; external enrichment skipped."
)


def validate_enrichment_provider(provider: str) -> EnrichmentProvider:
    """Validate and normalize an enrichment provider identifier."""
    if not isinstance(provider, str):
        raise ValueError(
            f"Unsupported enrichment_provider {provider!r}; expected one of "
            f"{sorted(_VALID_ENRICHMENT_PROVIDERS)}"
        )
    cleaned = provider.strip().lower()
    if cleaned == "offline":
        return "offline"
    if cleaned == "enrichr":
        return "enrichr"
    if cleaned == "gprofiler":
        return "gprofiler"
    if cleaned == "none":
        return "none"
    raise ValueError(
        f"Unsupported enrichment_provider {provider!r}; expected one of "
        f"{sorted(_VALID_ENRICHMENT_PROVIDERS)}"
    )


def is_external_provider(provider: EnrichmentProvider) -> bool:
    """Return True if ``provider`` performs outbound third-party HTTP calls."""
    return provider in ("enrichr", "gprofiler")

ENRICHR_ADD_LIST_URL: Final[str] = "https://maayanlab.cloud/Enrichr/addList"
ENRICHR_ENRICH_URL: Final[str] = "https://maayanlab.cloud/Enrichr/enrich"
GPROFILER_PROFILE_URL: Final[str] = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
EUROPE_PMC_SEARCH_URL: Final[str] = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

DEFAULT_ENRICHR_LIBRARY: Final[str] = "MSigDB_Hallmark_2020"
DEFAULT_GPROFILER_SOURCES: Final[tuple[str, ...]] = ("GO:BP", "KEGG", "REAC", "WP")
DEFAULT_GPROFILER_ORGANISM: Final[str] = "hsapiens"
DEFAULT_TIMEOUT: Final[httpx.Timeout] = httpx.Timeout(10.0, connect=5.0)
DEFAULT_MIN_INTERVAL_S: Final[float] = 0.34

THIRD_PARTY_PRIVACY_NOTICE: Final[str] = (
    "Third-Party Network Notice: Invoking phenocel.enrichment methods transmits "
    "queried HGNC gene symbols and/or literature search terms to external public "
    "services (Enrichr, g:Profiler, Europe PMC). In particular, Enrichr stores "
    "submitted gene lists on its public server (userListId/shortId). External "
    "requests are never made automatically during core offline screening and "
    "occur only upon explicit invocation."
)


def _package_version() -> str:
    """Resolve installed PhenoCel version via stdlib metadata without importing root."""
    try:
        return importlib.metadata.version("phenocel")
    except importlib.metadata.PackageNotFoundError:
        return "0.2.0"


USER_AGENT: Final[str] = (
    f"phenocel/{_package_version()} (research-use-only; python-httpx/{httpx.__version__})"
)


class _InvalidPayloadError(ValueError):
    """Internal sentinel for malformed or non-finite external API responses."""


def _reject_non_finite_json(token: str) -> NoReturn:
    """Reject JSON NaN/Infinity/-Infinity literals during parsing."""
    raise _InvalidPayloadError(f"Non-finite JSON constant rejected: {token!r}")


def _loads_strict_json(text: str) -> Any:
    """Parse JSON text strictly, rejecting NaN/Infinity constants."""
    try:
        return json.loads(text, parse_constant=_reject_non_finite_json)
    except ValueError as exc:
        raise _InvalidPayloadError(f"Invalid JSON payload: {exc}") from exc


def _require_finite_float(value: Any, field: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _InvalidPayloadError(f"Field {field!r} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval):
        raise _InvalidPayloadError(f"Field {field!r} must be finite")
    if non_negative and fval < 0.0:
        raise _InvalidPayloadError(f"Field {field!r} must be >= 0.0")
    return fval


def _require_int(value: Any, field: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _InvalidPayloadError(f"Field {field!r} must be an integer")
    if min_value is not None and value < min_value:
        raise _InvalidPayloadError(f"Field {field!r} must be >= {min_value}")
    return value


def _require_non_empty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _InvalidPayloadError(f"Field {field!r} must be a non-empty string")
    return value.strip()


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def _normalize_genes(genes: Sequence[str]) -> tuple[str, ...]:
    """Strip, uppercase, drop blanks, deduplicate, and sort gene symbols."""
    return tuple(sorted({gene.strip().upper() for gene in genes if gene.strip()}))


def _normalize_terms(terms: Sequence[str]) -> tuple[str, ...]:
    """Strip, drop blanks, and deduplicate literature terms case-insensitively."""
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in terms:
        cleaned = raw.strip()
        if not cleaned:
            continue
        folded = cleaned.casefold()
        if folded not in seen:
            seen.add(folded)
            normalized.append(cleaned)
    return tuple(normalized)


def _format_europe_pmc_query(terms: Sequence[str]) -> str:
    """Build a deterministic AND-joined Europe PMC query string."""
    parts: list[str] = []
    for term in terms:
        sanitized = term.replace('"', "").strip()
        if not sanitized:
            continue
        if any(ch.isspace() for ch in sanitized):
            parts.append(f'"{sanitized}"')
        else:
            parts.append(sanitized)
    return " AND ".join(parts)


def _validate_positive_int_arg(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


@dataclass(frozen=True, slots=True)
class EnrichmentTerm:
    """Single enriched pathway or ontology term from Enrichr or g:Profiler."""

    source: str
    term_name: str
    p_value: float
    adjusted_p_value: float | None = None
    term_id: str | None = None
    odds_ratio: float | None = None
    combined_score: float | None = None
    rank: int | None = None
    overlapping_genes: tuple[str, ...] = ()
    intersection_size: int | None = None
    term_size: int | None = None
    query_size: int | None = None
    significant: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize term into a JSON-compatible dictionary."""
        return {
            "source": self.source,
            "term_name": self.term_name,
            "p_value": self.p_value,
            "adjusted_p_value": self.adjusted_p_value,
            "term_id": self.term_id,
            "odds_ratio": self.odds_ratio,
            "combined_score": self.combined_score,
            "rank": self.rank,
            "overlapping_genes": list(self.overlapping_genes),
            "intersection_size": self.intersection_size,
            "term_size": self.term_size,
            "query_size": self.query_size,
            "significant": self.significant,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnrichmentTerm:
        """Reconstruct an ``EnrichmentTerm`` from cached JSON data."""
        raw_genes = data.get("overlapping_genes", [])
        if not isinstance(raw_genes, list) or not all(isinstance(g, str) for g in raw_genes):
            raise _InvalidPayloadError("Cached overlapping_genes must be a list of strings")

        raw_adj = data.get("adjusted_p_value")
        raw_odds = data.get("odds_ratio")
        raw_combined = data.get("combined_score")
        raw_rank = data.get("rank")
        raw_inter = data.get("intersection_size")
        raw_term_size = data.get("term_size")
        raw_query_size = data.get("query_size")
        raw_sig = data.get("significant")
        if raw_sig is not None and not isinstance(raw_sig, bool):
            raise _InvalidPayloadError("Cached significant must be bool or None")

        return cls(
            source=_require_non_empty_str(data.get("source"), "source"),
            term_name=_require_non_empty_str(data.get("term_name"), "term_name"),
            p_value=_require_finite_float(data.get("p_value"), "p_value", non_negative=True),
            adjusted_p_value=(
                None
                if raw_adj is None
                else _require_finite_float(raw_adj, "adjusted_p_value", non_negative=True)
            ),
            term_id=_optional_str(data.get("term_id")),
            odds_ratio=(
                None if raw_odds is None else _require_finite_float(raw_odds, "odds_ratio")
            ),
            combined_score=(
                None
                if raw_combined is None
                else _require_finite_float(raw_combined, "combined_score")
            ),
            rank=None if raw_rank is None else _require_int(raw_rank, "rank", min_value=1),
            overlapping_genes=tuple(g.strip().upper() for g in raw_genes if g.strip()),
            intersection_size=(
                None
                if raw_inter is None
                else _require_int(raw_inter, "intersection_size", min_value=0)
            ),
            term_size=(
                None
                if raw_term_size is None
                else _require_int(raw_term_size, "term_size", min_value=0)
            ),
            query_size=(
                None
                if raw_query_size is None
                else _require_int(raw_query_size, "query_size", min_value=0)
            ),
            significant=raw_sig,
        )


@dataclass(frozen=True, slots=True)
class EnrichmentResult:
    """Structured result of an Enrichr or g:Profiler pathway enrichment call."""

    provider: Literal["enrichr", "gprofiler"]
    status: EnrichmentStatus
    query_genes: tuple[str, ...]
    terms: tuple[EnrichmentTerm, ...] = ()
    from_cache: bool = False
    source_version: str | None = None
    background_scope: str | None = None
    library_or_sources: tuple[str, ...] = ()
    http_status: int | None = None
    error_message: str | None = None
    privacy_notice: str = THIRD_PARTY_PRIVACY_NOTICE

    def to_dict(self) -> dict[str, Any]:
        """Serialize result into a JSON-compatible dictionary."""
        return {
            "provider": self.provider,
            "status": self.status,
            "query_genes": list(self.query_genes),
            "terms": [term.to_dict() for term in self.terms],
            "from_cache": self.from_cache,
            "source_version": self.source_version,
            "background_scope": self.background_scope,
            "library_or_sources": list(self.library_or_sources),
            "http_status": self.http_status,
            "error_message": self.error_message,
            "privacy_notice": self.privacy_notice,
        }


@dataclass(frozen=True, slots=True)
class LiteratureHit:
    """Single literature record returned by Europe PMC (``resultType=lite``)."""

    record_id: str
    source: str
    title: str
    pmid: str | None = None
    pub_year: int | None = None
    doi: str | None = None
    journal_title: str | None = None
    author_string: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize literature hit into a JSON-compatible dictionary."""
        return {
            "record_id": self.record_id,
            "source": self.source,
            "title": self.title,
            "pmid": self.pmid,
            "pub_year": self.pub_year,
            "doi": self.doi,
            "journal_title": self.journal_title,
            "author_string": self.author_string,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LiteratureHit:
        """Reconstruct a ``LiteratureHit`` from cached JSON data."""
        source = _require_non_empty_str(data.get("source"), "source")
        pmid = _optional_str(data.get("pmid")) if source == "MED" else None
        return cls(
            record_id=_require_non_empty_str(data.get("record_id"), "record_id"),
            source=source,
            title=_require_non_empty_str(data.get("title"), "title"),
            pmid=pmid,
            pub_year=_optional_int(data.get("pub_year")),
            doi=_optional_str(data.get("doi")),
            journal_title=_optional_str(data.get("journal_title")),
            author_string=_optional_str(data.get("author_string")),
        )


@dataclass(frozen=True, slots=True)
class LiteratureResult:
    """Structured result of a Europe PMC literature search."""

    provider: Literal["europe_pmc"]
    status: EnrichmentStatus
    query_terms: tuple[str, ...]
    query_string: str
    hits: tuple[LiteratureHit, ...] = ()
    hit_count: int = 0
    from_cache: bool = False
    source_version: str | None = None
    http_status: int | None = None
    error_message: str | None = None
    privacy_notice: str = THIRD_PARTY_PRIVACY_NOTICE

    def to_dict(self) -> dict[str, Any]:
        """Serialize literature result into a JSON-compatible dictionary."""
        return {
            "provider": self.provider,
            "status": self.status,
            "query_terms": list(self.query_terms),
            "query_string": self.query_string,
            "hits": [hit.to_dict() for hit in self.hits],
            "hit_count": self.hit_count,
            "from_cache": self.from_cache,
            "source_version": self.source_version,
            "http_status": self.http_status,
            "error_message": self.error_message,
            "privacy_notice": self.privacy_notice,
        }


def _parse_enrichr_rows(
    data: Any,
    *,
    library: str,
    query_size: int,
    top_n: int,
) -> tuple[EnrichmentTerm, ...]:
    if not isinstance(data, dict) or library not in data:
        raise _InvalidPayloadError(f"Enrichr response missing library key {library!r}")
    rows = data[library]
    if not isinstance(rows, list):
        raise _InvalidPayloadError(f"Enrichr library {library!r} payload must be a list")

    terms: list[EnrichmentTerm] = []
    for row in rows[:top_n]:
        if not isinstance(row, list) or len(row) < 9:
            raise _InvalidPayloadError("Each Enrichr row must be a 9-element list")
        rank = _require_int(row[0], "rank", min_value=1)
        term_name = _require_non_empty_str(row[1], "term")
        p_val = _require_finite_float(row[2], "p_val", non_negative=True)
        odds_ratio = _require_finite_float(row[3], "odds_ratio")
        combined_score = _require_finite_float(row[4], "combined_score")
        raw_overlap = row[5]
        if not isinstance(raw_overlap, list) or not all(isinstance(g, str) for g in raw_overlap):
            raise _InvalidPayloadError("Enrichr overlapping_genes must be a list of strings")
        adj_p_val = _require_finite_float(row[6], "adj_p_val", non_negative=True)
        # Validate legacy Enrichr columns (indices 7 and 8) for finite numeric values as well.
        _require_finite_float(row[7], "old_p", non_negative=True)
        _require_finite_float(row[8], "old_adj_p", non_negative=True)

        overlapping = tuple(g.strip().upper() for g in raw_overlap if g.strip())
        terms.append(
            EnrichmentTerm(
                source=library,
                term_name=term_name,
                p_value=p_val,
                adjusted_p_value=adj_p_val,
                term_id=None,
                odds_ratio=odds_ratio,
                combined_score=combined_score,
                rank=rank,
                overlapping_genes=overlapping,
                intersection_size=len(overlapping),
                term_size=None,
                query_size=query_size,
                significant=adj_p_val < 0.05,
            )
        )
    return tuple(terms)


def _extract_gprofiler_intersections(
    raw_intersections: Any,
    meta_query_genes: Sequence[str] | None,
) -> tuple[str, ...]:
    if raw_intersections is None:
        return ()
    if not isinstance(raw_intersections, list):
        raise _InvalidPayloadError("g:Profiler intersections must be a list when provided")
    if not raw_intersections:
        return ()
    if all(isinstance(item, str) for item in raw_intersections):
        return tuple(item.strip().upper() for item in raw_intersections if item.strip())
    if all(isinstance(item, list) for item in raw_intersections):
        if meta_query_genes is None or len(meta_query_genes) != len(raw_intersections):
            return ()
        return tuple(
            gene.strip().upper()
            for gene, evidences in zip(meta_query_genes, raw_intersections, strict=True)
            if evidences and gene.strip()
        )
    raise _InvalidPayloadError("g:Profiler intersections has unsupported element types")


def _extract_gprofiler_meta_query_genes(meta: Mapping[str, Any]) -> list[str] | None:
    query_meta = meta.get("query_metadata")
    if not isinstance(query_meta, Mapping):
        return None
    queries = query_meta.get("queries")
    if not isinstance(queries, Mapping) or len(queries) != 1:
        return None
    only_query = next(iter(queries.values()))
    if isinstance(only_query, list) and all(isinstance(g, str) for g in only_query):
        return only_query
    return None


def _parse_gprofiler_response(
    data: Any,
    *,
    top_n: int,
) -> tuple[tuple[EnrichmentTerm, ...], str | None]:
    if not isinstance(data, dict):
        raise _InvalidPayloadError("g:Profiler response must be a JSON object")
    raw_results = data.get("result")
    if not isinstance(raw_results, list):
        raise _InvalidPayloadError("g:Profiler response missing 'result' list")
    raw_meta = data.get("meta")
    if raw_meta is not None and not isinstance(raw_meta, dict):
        raise _InvalidPayloadError("g:Profiler 'meta' must be an object when provided")

    meta_dict: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    source_version = _optional_str(meta_dict.get("version"))
    meta_query_genes = _extract_gprofiler_meta_query_genes(meta_dict)

    parsed_rows: list[EnrichmentTerm] = []
    for item in raw_results:
        if not isinstance(item, dict):
            raise _InvalidPayloadError("Each g:Profiler result entry must be an object")
        native = _require_non_empty_str(item.get("native"), "native")
        name = _require_non_empty_str(item.get("name"), "name")
        source = _require_non_empty_str(item.get("source"), "source")
        p_val = _require_finite_float(item.get("p_value"), "p_value", non_negative=True)
        intersection_size = _require_int(
            item.get("intersection_size"), "intersection_size", min_value=0
        )
        term_size = _require_int(item.get("term_size"), "term_size", min_value=0)
        query_size = _require_int(item.get("query_size"), "query_size", min_value=0)
        significant = item.get("significant")
        if not isinstance(significant, bool):
            raise _InvalidPayloadError("g:Profiler 'significant' must be a boolean")

        overlapping = _extract_gprofiler_intersections(
            item.get("intersections"), meta_query_genes
        )
        parsed_rows.append(
            EnrichmentTerm(
                source=source,
                term_name=name,
                p_value=p_val,
                adjusted_p_value=p_val,
                term_id=native,
                odds_ratio=None,
                combined_score=None,
                rank=None,
                overlapping_genes=overlapping,
                intersection_size=intersection_size,
                term_size=term_size,
                query_size=query_size,
                significant=significant,
            )
        )

    parsed_rows.sort(key=lambda term: term.p_value)
    ranked_terms = tuple(
        EnrichmentTerm(
            source=term.source,
            term_name=term.term_name,
            p_value=term.p_value,
            adjusted_p_value=term.adjusted_p_value,
            term_id=term.term_id,
            odds_ratio=term.odds_ratio,
            combined_score=term.combined_score,
            rank=idx,
            overlapping_genes=term.overlapping_genes,
            intersection_size=term.intersection_size,
            term_size=term.term_size,
            query_size=term.query_size,
            significant=term.significant,
        )
        for idx, term in enumerate(parsed_rows[:top_n], start=1)
    )
    return ranked_terms, source_version


def _parse_europe_pmc_response(
    data: Any,
    *,
    page_size: int,
) -> tuple[tuple[LiteratureHit, ...], int, str | None]:
    if not isinstance(data, dict):
        raise _InvalidPayloadError("Europe PMC response must be a JSON object")
    hit_count = _require_int(data.get("hitCount"), "hitCount", min_value=0)
    source_version = _optional_str(data.get("version"))

    result_list = data.get("resultList")
    if not isinstance(result_list, dict):
        raise _InvalidPayloadError("Europe PMC response missing 'resultList' object")
    raw_hits = result_list.get("result")
    if not isinstance(raw_hits, list):
        raise _InvalidPayloadError("Europe PMC 'resultList' missing 'result' list")

    hits: list[LiteratureHit] = []
    for item in raw_hits[:page_size]:
        if not isinstance(item, dict):
            raise _InvalidPayloadError("Each Europe PMC hit must be an object")
        record_id = _require_non_empty_str(item.get("id"), "id")
        source_code = _require_non_empty_str(item.get("source"), "source")
        title = _require_non_empty_str(item.get("title"), "title")

        # Europe PMC contract: PMID is strictly defined only when source == "MED".
        pmid: str | None = None
        if source_code == "MED":
            raw_pmid = item.get("pmid")
            if isinstance(raw_pmid, str) and raw_pmid.strip():
                pmid = raw_pmid.strip()
            elif isinstance(raw_pmid, int) and not isinstance(raw_pmid, bool):
                pmid = str(raw_pmid)
            else:
                pmid = record_id

        hits.append(
            LiteratureHit(
                record_id=record_id,
                source=source_code,
                title=title,
                pmid=pmid,
                pub_year=_optional_int(item.get("pubYear")),
                doi=_optional_str(item.get("doi")),
                journal_title=_optional_str(item.get("journalTitle")),
                author_string=_optional_str(item.get("authorString")),
            )
        )
    return tuple(hits), hit_count, source_version


class EnrichmentClient:
    """Async, zero-API-key client for Enrichr, g:Profiler, and Europe PMC.

    - Enforces a per-host minimum request spacing (``min_interval_s``).
    - Caches ONLY ``status == "ok"`` responses in ``EnrichmentCache``.
    - Never raises on network, timeout, HTTP status, or malformed JSON errors.
    - Never performs automatic retries.
    """

    def __init__(
        self,
        *,
        cache: EnrichmentCache | None = None,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
        client: httpx.AsyncClient | None = None,
        min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
        offline: bool = False,
    ) -> None:
        if isinstance(min_interval_s, bool) or not isinstance(min_interval_s, (int, float)):
            raise ValueError("min_interval_s must be a finite number >= 0.0")
        interval_val = float(min_interval_s)
        if not math.isfinite(interval_val) or interval_val < 0.0:
            raise ValueError("min_interval_s must be a finite number >= 0.0")

        self._cache: EnrichmentCache = cache if cache is not None else EnrichmentCache()
        self._timeout: httpx.Timeout = timeout
        self._owns_client: bool = client is None
        self._client: httpx.AsyncClient | None = client
        self._min_interval_s: float = interval_val
        self._offline: bool = bool(offline)
        self._host_locks: dict[str, asyncio.Lock] = {}
        self._host_last_request: dict[str, float] = {}

    @property
    def offline(self) -> bool:
        """Return True when air-gapped offline mode is active."""
        return self._offline

    @property
    def cache(self) -> EnrichmentCache:
        """Underlying SQLite TTL cache instance."""
        return self._cache

    async def aclose(self) -> None:
        """Close the underlying ``httpx.AsyncClient`` if owned by this instance."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> EnrichmentClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                headers={"User-Agent": USER_AGENT},
                follow_redirects=True,
            )
        return self._client

    async def _wait_for_host_slot(self, url: str) -> None:
        host = (urlsplit(url).hostname or "").lower()
        lock = self._host_locks.setdefault(host, asyncio.Lock())
        async with lock:
            if self._min_interval_s > 0.0 and host in self._host_last_request:
                while True:
                    elapsed = time.perf_counter() - self._host_last_request[host]
                    remaining = self._min_interval_s - elapsed
                    if remaining <= 0.0:
                        break
                    await asyncio.sleep(remaining)
            self._host_last_request[host] = time.perf_counter()

    async def _request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        json_body: Mapping[str, Any] | None = None,
        files: Mapping[str, tuple[None, str]] | None = None,
    ) -> tuple[httpx.Response | None, EnrichmentStatus | None, int | None, str | None]:
        """Execute a single non-retried HTTP request with per-host rate limiting."""
        client = self._get_http_client()
        await self._wait_for_host_slot(url)
        try:
            response = await client.request(
                method,
                url,
                params=params,
                json=json_body,
                files=files,
                headers={"User-Agent": USER_AGENT},
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            return None, "timeout", None, f"Request timed out: {exc}"
        except httpx.TransportError as exc:
            return None, "offline", None, f"Network transport error: {exc}"
        except httpx.DecodingError as exc:
            return None, "invalid_response", None, f"Response decoding error: {exc}"
        except httpx.HTTPError as exc:
            return None, "http_error", None, f"HTTP client error: {exc}"

        if response.status_code == 429:
            return None, "rate_limited", 429, "Rate limited by upstream service (HTTP 429)"
        if response.status_code != 200:
            return (
                None,
                "http_error",
                response.status_code,
                f"Upstream service returned HTTP {response.status_code}",
            )
        return response, None, response.status_code, None

    async def enrichr(
        self,
        genes: Sequence[str],
        *,
        library: str = DEFAULT_ENRICHR_LIBRARY,
        top_n: int = 10,
    ) -> EnrichmentResult:
        """Run pathway over-representation via Enrichr (no API key required).

        Empty normalized gene lists short-circuit with ``status="skipped_empty"``
        without issuing HTTP requests or touching the SQLite cache.
        """
        norm_library = library.strip()
        if not norm_library:
            raise ValueError("library must be a non-empty string")
        _validate_positive_int_arg(top_n, "top_n")

        norm_genes = _normalize_genes(genes)
        if not norm_genes:
            return EnrichmentResult(
                provider="enrichr",
                status="skipped_empty",
                query_genes=(),
                library_or_sources=(norm_library,),
            )

        if self._offline:
            return EnrichmentResult(
                provider="enrichr",
                status="offline",
                query_genes=norm_genes,
                library_or_sources=(norm_library,),
                error_message=_OFFLINE_SKIP_MESSAGE,
            )

        cache_key = EnrichmentCache.make_key(
            "enrichr",
            norm_genes,
            {"library": norm_library, "top_n": top_n},
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            reconstructed = self._enrichment_from_cache(
                cached,
                provider="enrichr",
                query_genes=norm_genes,
                library_or_sources=(norm_library,),
                default_background_scope=None,
            )
            if reconstructed is not None:
                return reconstructed

        add_resp, add_err, add_status, add_msg = await self._request(
            "POST",
            ENRICHR_ADD_LIST_URL,
            files={
                "list": (None, "\n".join(norm_genes)),
                "description": (None, "phenocel_query"),
            },
        )
        if add_err is not None or add_resp is None:
            return EnrichmentResult(
                provider="enrichr",
                status=add_err or "http_error",
                query_genes=norm_genes,
                library_or_sources=(norm_library,),
                http_status=add_status,
                error_message=add_msg,
            )

        # Verified Enrichr quirk: addList returns HTTP 200 with Content-Type: text/html
        # and a JSON body. Always parse resp.text directly.
        try:
            add_data = _loads_strict_json(add_resp.text)
            if not isinstance(add_data, dict) or "userListId" not in add_data:
                raise _InvalidPayloadError("Enrichr addList response missing 'userListId'")
            raw_list_id = add_data["userListId"]
            if isinstance(raw_list_id, bool):
                raise _InvalidPayloadError("Enrichr 'userListId' cannot be boolean")
            if isinstance(raw_list_id, int):
                user_list_id = str(raw_list_id)
            elif isinstance(raw_list_id, str) and raw_list_id.strip():
                user_list_id = raw_list_id.strip()
            else:
                raise _InvalidPayloadError("Enrichr 'userListId' must be int or non-empty str")
        except _InvalidPayloadError as exc:
            return EnrichmentResult(
                provider="enrichr",
                status="invalid_response",
                query_genes=norm_genes,
                library_or_sources=(norm_library,),
                http_status=add_resp.status_code,
                error_message=str(exc),
            )

        enrich_resp, enrich_err, enrich_status, enrich_msg = await self._request(
            "GET",
            ENRICHR_ENRICH_URL,
            params={"userListId": user_list_id, "backgroundType": norm_library},
        )
        if enrich_err is not None or enrich_resp is None:
            return EnrichmentResult(
                provider="enrichr",
                status=enrich_err or "http_error",
                query_genes=norm_genes,
                library_or_sources=(norm_library,),
                http_status=enrich_status,
                error_message=enrich_msg,
            )

        try:
            enrich_data = _loads_strict_json(enrich_resp.text)
            terms = _parse_enrichr_rows(
                enrich_data,
                library=norm_library,
                query_size=len(norm_genes),
                top_n=top_n,
            )
        except _InvalidPayloadError as exc:
            return EnrichmentResult(
                provider="enrichr",
                status="invalid_response",
                query_genes=norm_genes,
                library_or_sources=(norm_library,),
                http_status=enrich_resp.status_code,
                error_message=str(exc),
            )

        result = EnrichmentResult(
            provider="enrichr",
            status="ok",
            query_genes=norm_genes,
            terms=terms,
            from_cache=False,
            source_version=None,
            background_scope=None,
            library_or_sources=(norm_library,),
            http_status=enrich_resp.status_code,
            error_message=None,
        )
        self._cache.set(
            cache_key,
            "enrichr",
            {
                "terms": [term.to_dict() for term in terms],
                "source_version": result.source_version,
                "background_scope": result.background_scope,
            },
        )
        return result

    async def gprofiler(
        self,
        genes: Sequence[str],
        *,
        sources: Sequence[str] = DEFAULT_GPROFILER_SOURCES,
        organism: str = DEFAULT_GPROFILER_ORGANISM,
        top_n: int = 10,
        user_threshold: float = 0.05,
        background: Sequence[str] | None = None,
    ) -> EnrichmentResult:
        """Run functional enrichment via g:Profiler g:GOSt (no API key required).

        Empty normalized gene lists short-circuit with ``status="skipped_empty"``
        without issuing HTTP requests or touching the SQLite cache.
        """
        norm_organism = organism.strip()
        if not norm_organism:
            raise ValueError("organism must be a non-empty string")
        _validate_positive_int_arg(top_n, "top_n")
        if isinstance(user_threshold, bool) or not isinstance(user_threshold, (int, float)):
            raise ValueError("user_threshold must be a finite float in (0.0, 1.0]")
        threshold_val = float(user_threshold)
        if not math.isfinite(threshold_val) or threshold_val <= 0.0 or threshold_val > 1.0:
            raise ValueError("user_threshold must be a finite float in (0.0, 1.0]")

        norm_sources = tuple(dict.fromkeys(s.strip() for s in sources if s.strip()))
        if not norm_sources:
            raise ValueError("sources must contain at least one non-empty data source")

        norm_background: tuple[str, ...] | None = None
        if background is not None:
            norm_background = _normalize_genes(background)
            if not norm_background:
                raise ValueError(
                    "background must contain at least one non-empty gene symbol when provided"
                )
        background_scope = "custom" if norm_background is not None else "annotated"

        norm_genes = _normalize_genes(genes)
        if not norm_genes:
            return EnrichmentResult(
                provider="gprofiler",
                status="skipped_empty",
                query_genes=(),
                background_scope=background_scope,
                library_or_sources=norm_sources,
            )

        if self._offline:
            return EnrichmentResult(
                provider="gprofiler",
                status="offline",
                query_genes=norm_genes,
                background_scope=background_scope,
                library_or_sources=norm_sources,
                error_message=_OFFLINE_SKIP_MESSAGE,
            )

        cache_params: dict[str, Any] = {
            "organism": norm_organism,
            "sources": sorted(norm_sources),
            "top_n": top_n,
            "user_threshold": threshold_val,
            "background_scope": background_scope,
        }
        if norm_background is not None:
            cache_params["background"] = list(norm_background)

        cache_key = EnrichmentCache.make_key("gprofiler", norm_genes, cache_params)
        cached = self._cache.get(cache_key)
        if cached is not None:
            reconstructed = self._enrichment_from_cache(
                cached,
                provider="gprofiler",
                query_genes=norm_genes,
                library_or_sources=norm_sources,
                default_background_scope=background_scope,
            )
            if reconstructed is not None:
                return reconstructed

        request_body: dict[str, Any] = {
            "organism": norm_organism,
            "query": list(norm_genes),
            "sources": list(norm_sources),
            "user_threshold": threshold_val,
            "significance_threshold_method": "g_SCS",
            "no_evidences": True,
            "domain_scope": background_scope,
        }
        if norm_background is not None:
            request_body["background"] = list(norm_background)

        resp, err, http_status, err_msg = await self._request(
            "POST",
            GPROFILER_PROFILE_URL,
            json_body=request_body,
        )
        if err is not None or resp is None:
            return EnrichmentResult(
                provider="gprofiler",
                status=err or "http_error",
                query_genes=norm_genes,
                background_scope=background_scope,
                library_or_sources=norm_sources,
                http_status=http_status,
                error_message=err_msg,
            )

        try:
            data = _loads_strict_json(resp.text)
            terms, source_version = _parse_gprofiler_response(data, top_n=top_n)
        except _InvalidPayloadError as exc:
            return EnrichmentResult(
                provider="gprofiler",
                status="invalid_response",
                query_genes=norm_genes,
                background_scope=background_scope,
                library_or_sources=norm_sources,
                http_status=resp.status_code,
                error_message=str(exc),
            )

        result = EnrichmentResult(
            provider="gprofiler",
            status="ok",
            query_genes=norm_genes,
            terms=terms,
            from_cache=False,
            source_version=source_version,
            background_scope=background_scope,
            library_or_sources=norm_sources,
            http_status=resp.status_code,
            error_message=None,
        )
        self._cache.set(
            cache_key,
            "gprofiler",
            {
                "terms": [term.to_dict() for term in terms],
                "source_version": source_version,
                "background_scope": background_scope,
            },
        )
        return result

    async def europe_pmc(
        self,
        terms: Sequence[str],
        *,
        page_size: int = 5,
    ) -> LiteratureResult:
        """Query Europe PMC open literature co-mentions (``resultType=lite``).

        Empty normalized term lists short-circuit with ``status="skipped_empty"``
        without issuing HTTP requests or touching the SQLite cache.
        """
        _validate_positive_int_arg(page_size, "page_size")
        if page_size > 1000:
            raise ValueError("page_size must be <= 1000")

        norm_terms = _normalize_terms(terms)
        query_str = _format_europe_pmc_query(norm_terms)
        if not norm_terms or not query_str:
            return LiteratureResult(
                provider="europe_pmc",
                status="skipped_empty",
                query_terms=(),
                query_string="",
            )

        if self._offline:
            return LiteratureResult(
                provider="europe_pmc",
                status="offline",
                query_terms=norm_terms,
                query_string=query_str,
                error_message=_OFFLINE_SKIP_MESSAGE,
            )

        cache_key = EnrichmentCache.make_key(
            "europe_pmc",
            None,
            {
                "terms": sorted({term.casefold() for term in norm_terms}),
                "page_size": page_size,
            },
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            reconstructed = self._literature_from_cache(
                cached,
                query_terms=norm_terms,
                query_string=query_str,
            )
            if reconstructed is not None:
                return reconstructed

        resp, err, http_status, err_msg = await self._request(
            "GET",
            EUROPE_PMC_SEARCH_URL,
            params={
                "query": query_str,
                "format": "json",
                "pageSize": str(page_size),
                "resultType": "lite",
            },
        )
        if err is not None or resp is None:
            return LiteratureResult(
                provider="europe_pmc",
                status=err or "http_error",
                query_terms=norm_terms,
                query_string=query_str,
                http_status=http_status,
                error_message=err_msg,
            )

        try:
            data = _loads_strict_json(resp.text)
            hits, hit_count, source_version = _parse_europe_pmc_response(
                data, page_size=page_size
            )
        except _InvalidPayloadError as exc:
            return LiteratureResult(
                provider="europe_pmc",
                status="invalid_response",
                query_terms=norm_terms,
                query_string=query_str,
                http_status=resp.status_code,
                error_message=str(exc),
            )

        result = LiteratureResult(
            provider="europe_pmc",
            status="ok",
            query_terms=norm_terms,
            query_string=query_str,
            hits=hits,
            hit_count=hit_count,
            from_cache=False,
            source_version=source_version,
            http_status=resp.status_code,
            error_message=None,
        )
        self._cache.set(
            cache_key,
            "europe_pmc",
            {
                "hits": [hit.to_dict() for hit in hits],
                "hit_count": hit_count,
                "source_version": source_version,
            },
        )
        return result

    @staticmethod
    def _enrichment_from_cache(
        payload: Mapping[str, Any],
        *,
        provider: Literal["enrichr", "gprofiler"],
        query_genes: tuple[str, ...],
        library_or_sources: tuple[str, ...],
        default_background_scope: str | None,
    ) -> EnrichmentResult | None:
        raw_terms = payload.get("terms")
        if not isinstance(raw_terms, list):
            return None
        try:
            terms = tuple(
                EnrichmentTerm.from_dict(item)
                for item in raw_terms
                if isinstance(item, Mapping)
            )
            if len(terms) != len(raw_terms):
                return None
        except _InvalidPayloadError:
            return None

        bg_scope = _optional_str(payload.get("background_scope")) or default_background_scope
        return EnrichmentResult(
            provider=provider,
            status="cached",
            query_genes=query_genes,
            terms=terms,
            from_cache=True,
            source_version=_optional_str(payload.get("source_version")),
            background_scope=bg_scope,
            library_or_sources=library_or_sources,
            http_status=None,
            error_message=None,
        )

    @staticmethod
    def _literature_from_cache(
        payload: Mapping[str, Any],
        *,
        query_terms: tuple[str, ...],
        query_string: str,
    ) -> LiteratureResult | None:
        raw_hits = payload.get("hits")
        if not isinstance(raw_hits, list):
            return None
        try:
            hit_count = _require_int(payload.get("hit_count"), "hit_count", min_value=0)
            hits = tuple(
                LiteratureHit.from_dict(item)
                for item in raw_hits
                if isinstance(item, Mapping)
            )
            if len(hits) != len(raw_hits):
                return None
        except _InvalidPayloadError:
            return None

        return LiteratureResult(
            provider="europe_pmc",
            status="cached",
            query_terms=query_terms,
            query_string=query_string,
            hits=hits,
            hit_count=hit_count,
            from_cache=True,
            source_version=_optional_str(payload.get("source_version")),
            http_status=None,
            error_message=None,
        )


__all__ = [
    "DEFAULT_ENRICHR_LIBRARY",
    "DEFAULT_ENRICHMENT_PROVIDER",
    "DEFAULT_GPROFILER_ORGANISM",
    "DEFAULT_GPROFILER_SOURCES",
    "DEFAULT_MIN_INTERVAL_S",
    "DEFAULT_TIMEOUT",
    "ENRICHR_ADD_LIST_URL",
    "ENRICHR_ENRICH_URL",
    "EUROPE_PMC_SEARCH_URL",
    "GPROFILER_PROFILE_URL",
    "THIRD_PARTY_PRIVACY_NOTICE",
    "USER_AGENT",
    "EnrichmentClient",
    "EnrichmentProvider",
    "EnrichmentResult",
    "EnrichmentStatus",
    "EnrichmentTerm",
    "LiteratureHit",
    "LiteratureResult",
    "is_external_provider",
    "validate_enrichment_provider",
]
