"""Unit tests for ``phenocel.enrichment`` (100% offline via ``respx``).

Covers DAG/Zero-PyTorch boundaries, Windows-safe lazy SQLite TTL cache hygiene,
Enrichr (including ``text/html`` JSON quirk), g:Profiler (annotated & custom
background + ``meta.version``), Europe PMC (``pmid`` strictly MED-only),
graceful degradation without caching failures, ``skipped_empty`` short-circuit,
canonical cache keys, generic ``User-Agent``, and per-host rate limiting.
"""

from __future__ import annotations

import ast
import asyncio
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from phenocel.enrichment import (
    DEFAULT_TTL_SECONDS,
    ENRICHR_ADD_LIST_URL,
    ENRICHR_ENRICH_URL,
    ENV_CACHE_DIR,
    EUROPE_PMC_SEARCH_URL,
    GPROFILER_PROFILE_URL,
    THIRD_PARTY_PRIVACY_NOTICE,
    USER_AGENT,
    EnrichmentCache,
    EnrichmentClient,
    default_cache_dir,
)

FORBIDDEN_ENRICHMENT_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel",
        "phenocel.index",
        "phenocel.scoring",
        "phenocel.inference",
        "phenocel.mcp",
        "phenocel.reports",
        "phenocel.cli",
        "torch",
        "transformers",
        "numpy",
        "scipy",
        "pyarrow",
        "pandas",
        "huggingface_hub",
    }
)

_ALLOWED_INTERNAL_PREFIXES: tuple[str, ...] = (
    "phenocel.enrichment",
    "phenocel.schemas",
)


def _sample_enrichr_rows(library: str = "MSigDB_Hallmark_2020") -> dict[str, Any]:
    return {
        library: [
            [
                1,
                "Apoptosis",
                1.2e-6,
                14.5,
                197.4,
                ["tp53", "bax", "cdkn1a"],
                3.6e-5,
                1.5e-6,
                4.0e-5,
            ],
            [
                2,
                "p53 Pathway",
                4.8e-5,
                9.2,
                91.5,
                ["TP53", "MDM2"],
                7.2e-4,
                5.0e-5,
                8.0e-4,
            ],
            [
                3,
                "Myc Targets V1",
                0.08,
                2.1,
                5.3,
                ["MYC"],
                0.15,
                0.09,
                0.16,
            ],
        ]
    }


def _sample_gprofiler_payload(*, include_intersections: bool = False) -> dict[str, Any]:
    first_item: dict[str, Any] = {
        "native": "GO:0006915",
        "name": "apoptotic process",
        "source": "GO:BP",
        "p_value": 2.4e-5,
        "intersection_size": 2,
        "term_size": 150,
        "query_size": 3,
        "significant": True,
    }
    second_item: dict[str, Any] = {
        "native": "KEGG:04115",
        "name": "p53 signaling pathway",
        "source": "KEGG",
        "p_value": 1.1e-6,
        "intersection_size": 2,
        "term_size": 72,
        "query_size": 3,
        "significant": True,
    }
    if include_intersections:
        first_item["intersections"] = [["IDA"], [], ["TAS"]]
        second_item["intersections"] = ["tp53", "mdm2"]
    return {
        "result": [first_item, second_item],
        "meta": {
            "version": "e111_eg58_p18_f463989d",
            "query_metadata": {
                "queries": {"query_1": ["BAX", "MYC", "TP53"]},
            },
        },
    }


def _sample_europe_pmc_payload() -> dict[str, Any]:
    return {
        "hitCount": 42,
        "version": "6.9",
        "resultList": {
            "result": [
                {
                    "id": "34567890",
                    "source": "MED",
                    "pmid": "34567890",
                    "title": "Imatinib targets BCR-ABL1 signaling in K562 cells",
                    "pubYear": "2022",
                    "doi": "10.1038/s41586-022-00001-1",
                    "journalTitle": "Nature",
                    "authorString": "Doe J, Smith A.",
                },
                {
                    "id": "PPR998877",
                    "source": "PPR",
                    "title": "Preprint profiling of ABL1 kinase inhibition",
                    "pubYear": "2025",
                    "doi": "10.1101/2025.01.01.000001",
                    "authorString": "Roe B.",
                },
                {
                    "id": "PMC1234567",
                    "source": "PMC",
                    "pmid": "should-be-ignored-for-non-MED",
                    "title": "Full-text PMC record without MED source",
                    "pubYear": "2023",
                },
            ]
        },
    }


def test_enrichment_package_dag_ast_forbids_disallowed_imports() -> None:
    """``src/phenocel/enrichment/`` must only import stdlib, ``httpx``, and internal cache."""
    enrichment_dir = Path(__file__).resolve().parents[2] / "src" / "phenocel" / "enrichment"
    py_files = sorted(enrichment_dir.rglob("*.py"))
    assert py_files, f"No Python files found under {enrichment_dir}"

    violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name.startswith(_ALLOWED_INTERNAL_PREFIXES):
                        continue
                    for forbidden in FORBIDDEN_ENRICHMENT_IMPORTS:
                        if name == forbidden or name.startswith(f"{forbidden}."):
                            violations.append(f"{py_file.name}:{node.lineno}: import {name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level > 0:
                    forbidden_siblings = {
                        "index",
                        "scoring",
                        "inference",
                        "mcp",
                        "reports",
                        "cli",
                    }
                    rel_root = module.split(".", 1)[0] if module else ""
                    if node.level >= 2 and (not module or rel_root in forbidden_siblings):
                        violations.append(
                            f"{py_file.name}:{node.lineno}: relative import level={node.level} "
                            f"module={module!r}"
                        )
                    if not module:
                        for alias in node.names:
                            if alias.name in forbidden_siblings:
                                violations.append(
                                    f"{py_file.name}:{node.lineno}: relative import {alias.name}"
                                )
                    continue

                if module.startswith(_ALLOWED_INTERNAL_PREFIXES):
                    continue
                for forbidden in FORBIDDEN_ENRICHMENT_IMPORTS:
                    if module == forbidden or module.startswith(f"{forbidden}."):
                        violations.append(f"{py_file.name}:{node.lineno}: from {module} import ...")

    assert not violations, f"Forbidden imports in src/phenocel/enrichment/: {violations}"


def test_default_cache_dir_and_lazy_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``default_cache_dir`` respects ``PHENOCEL_CACHE_DIR`` and init touches zero files."""
    custom_dir = tmp_path / "env_cache"
    monkeypatch.setenv(ENV_CACHE_DIR, str(custom_dir))
    assert default_cache_dir() == custom_dir

    cache = EnrichmentCache()
    assert cache.path == custom_dir / "enrichment_cache.sqlite"
    assert cache.ttl_seconds == DEFAULT_TTL_SECONDS
    # Lazy invariant: neither parent dir nor sqlite file exists after init/get/purge.
    assert not custom_dir.exists()
    assert cache.get("nonexistent_key") is None
    assert cache.purge_expired() == 0
    assert not custom_dir.exists()
    assert not cache.path.exists()

    monkeypatch.setenv(ENV_CACHE_DIR, "   ")
    assert default_cache_dir() == Path.home() / ".cache" / "phenocel"

    for bad_ttl in (0, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="ttl_seconds"):
            EnrichmentCache(tmp_path / "bad.sqlite", ttl_seconds=bad_ttl)  # type: ignore[arg-type]


def test_cache_make_key_canonical_and_ttl_with_clock_and_windows_rmtree(
    tmp_path: Path,
) -> None:
    """Cache keys are order/case/duplicate invariant, honor TTL, and release Windows locks."""
    key_a = EnrichmentCache.make_key(
        "  Enrichr ",
        ["tp53", "  MYC ", "TP53", "", "abl1"],
        {"top_n": 10, "library": "MSigDB_Hallmark_2020"},
    )
    key_b = EnrichmentCache.make_key(
        "enrichr",
        ["ABL1", "MYC", "TP53"],
        {"library": "MSigDB_Hallmark_2020", "top_n": 10},
    )
    assert key_a == key_b
    assert re.fullmatch(r"[0-9a-f]{64}", key_a) is not None

    key_none_genes = EnrichmentCache.make_key("europe_pmc", None, {"terms": ["abl1"]})
    key_empty_genes = EnrichmentCache.make_key("europe_pmc", [], {"terms": ["abl1"]})
    assert key_none_genes != key_empty_genes

    now = [1_000.0]
    cache_root = tmp_path / "win_sqlite_dir"
    db_path = cache_root / "nested" / "enrichment_cache.sqlite"
    cache = EnrichmentCache(db_path, ttl_seconds=60.0, clock=lambda: now[0])

    assert not cache_root.exists()
    cache.set(key_a, "enrichr", {"value": 1})
    assert db_path.exists()

    now[0] = 1_059.9
    assert cache.get(key_a) == {"value": 1}

    # Second entry inserted later so it remains unexpired when key_a expires.
    now[0] = 1_050.0
    cache.set(key_none_genes, "europe_pmc", {"value": 2})

    # Exact expiry boundary: clock() == expires_at -> expired.
    now[0] = 1_060.0
    assert cache.get(key_a) is None
    assert cache.get(key_none_genes) == {"value": 2}
    assert cache.purge_expired() == 1
    assert cache.get(key_none_genes) == {"value": 2}

    # Upsert refreshes TTL cleanly.
    cache.set(key_none_genes, "europe_pmc", {"value": 3})
    assert cache.get(key_none_genes) == {"value": 3}

    now[0] = 1_200.0
    assert cache.purge_expired() == 1
    assert cache.purge_expired() == 0

    # Verify DELETE journal mode leaves no -wal/-shm sidecars and rmtree passes on Windows.
    assert not db_path.with_name(db_path.name + "-wal").exists()
    assert not db_path.with_name(db_path.name + "-shm").exists()
    shutil.rmtree(cache_root)
    assert not cache_root.exists()


@pytest.mark.asyncio
async def test_enrichr_ok_handles_text_html_and_caches_canonically(tmp_path: Path) -> None:
    """Enrichr parses ``text/html`` JSON from ``addList`` and serves canonical cache hits."""
    cache = EnrichmentCache(tmp_path / "enrichr.sqlite")

    with respx.mock(assert_all_called=True) as mock_router:
        add_route = mock_router.post(ENRICHR_ADD_LIST_URL).mock(
            return_value=httpx.Response(
                200,
                text=json.dumps({"shortId": "xyz123", "userListId": 554433}),
                headers={"content-type": "text/html; charset=utf-8"},
            )
        )
        enrich_route = mock_router.get(ENRICHR_ENRICH_URL).mock(
            return_value=httpx.Response(200, json=_sample_enrichr_rows())
        )

        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            res = await client.enrichr(["tp53", "BAX", "cdkn1a", "TP53"], top_n=2)

    assert add_route.call_count == 1
    assert enrich_route.call_count == 1
    add_req = add_route.calls[0].request
    body_text = add_req.content.decode("utf-8", errors="replace")
    assert "phenocel_query" in body_text
    assert "BAX\nCDKN1A\nTP53" in body_text
    assert enrich_route.calls[0].request.url.params["userListId"] == "554433"
    assert enrich_route.calls[0].request.url.params["backgroundType"] == "MSigDB_Hallmark_2020"

    assert res.provider == "enrichr"
    assert res.status == "ok"
    assert res.from_cache is False
    assert res.query_genes == ("BAX", "CDKN1A", "TP53")
    assert res.privacy_notice == THIRD_PARTY_PRIVACY_NOTICE
    assert len(res.terms) == 2
    assert res.terms[0].term_name == "Apoptosis"
    assert res.terms[0].rank == 1
    assert res.terms[0].overlapping_genes == ("TP53", "BAX", "CDKN1A")
    assert res.terms[0].adjusted_p_value == pytest.approx(3.6e-5)
    assert res.terms[0].significant is True

    # Second call with different order/casing/duplicates must hit cache with 0 HTTP calls.
    with respx.mock(assert_all_called=False) as second_router:
        add_route_2 = second_router.post(ENRICHR_ADD_LIST_URL).mock(
            return_value=httpx.Response(500)
        )
        enrich_route_2 = second_router.get(ENRICHR_ENRICH_URL).mock(
            return_value=httpx.Response(500)
        )
        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            cached_res = await client.enrichr(["CDKN1A", "  tp53", "bax", "BAX"], top_n=2)

    assert add_route_2.call_count == 0
    assert enrich_route_2.call_count == 0
    assert cached_res.status == "cached"
    assert cached_res.from_cache is True
    assert cached_res.terms == res.terms


@pytest.mark.asyncio
async def test_gprofiler_ok_annotated_and_custom_background(tmp_path: Path) -> None:
    """g:Profiler captures ``meta.version``, ``background_scope``, and custom backgrounds."""
    cache = EnrichmentCache(tmp_path / "gprofiler.sqlite")

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(GPROFILER_PROFILE_URL).mock(
            side_effect=[
                httpx.Response(200, json=_sample_gprofiler_payload(include_intersections=False)),
                httpx.Response(200, json=_sample_gprofiler_payload(include_intersections=True)),
            ]
        )

        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            res_annotated = await client.gprofiler(["tp53", "bax", "myc"], top_n=5)
            res_custom = await client.gprofiler(
                ["tp53", "bax", "myc"],
                sources=("GO:BP", "KEGG"),
                top_n=5,
                background=["tp53", "bax", "myc", "egfr", "abl1"],
            )

    assert route.call_count == 2
    req_annotated = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert req_annotated == {
        "organism": "hsapiens",
        "query": ["BAX", "MYC", "TP53"],
        "sources": ["GO:BP", "KEGG", "REAC", "WP"],
        "user_threshold": 0.05,
        "significance_threshold_method": "g_SCS",
        "no_evidences": True,
        "domain_scope": "annotated",
    }

    req_custom = json.loads(route.calls[1].request.content.decode("utf-8"))
    assert req_custom["domain_scope"] == "custom"
    assert req_custom["background"] == ["ABL1", "BAX", "EGFR", "MYC", "TP53"]

    assert res_annotated.status == "ok"
    assert res_annotated.from_cache is False
    assert res_annotated.source_version == "e111_eg58_p18_f463989d"
    assert res_annotated.background_scope == "annotated"
    # Sorted by p_value ascending: KEGG:04115 (1.1e-6) before GO:0006915 (2.4e-5).
    assert [t.term_id for t in res_annotated.terms] == ["KEGG:04115", "GO:0006915"]
    assert res_annotated.terms[0].rank == 1
    assert res_annotated.terms[0].intersection_size == 2
    assert res_annotated.terms[0].term_size == 72
    assert res_annotated.terms[0].query_size == 3
    assert res_annotated.terms[0].significant is True

    assert res_custom.status == "ok"
    assert res_custom.background_scope == "custom"
    assert res_custom.source_version == "e111_eg58_p18_f463989d"
    assert res_custom.terms[0].overlapping_genes == ("TP53", "MDM2")
    assert res_custom.terms[1].overlapping_genes == ("BAX", "TP53")

    # Cache hit on reordered query + reordered custom background.
    with respx.mock(assert_all_called=False) as second_router:
        route_2 = second_router.post(GPROFILER_PROFILE_URL).mock(
            return_value=httpx.Response(500)
        )
        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            cached = await client.gprofiler(
                ["MYC", "TP53", "bax"],
                sources=("KEGG", "GO:BP"),
                top_n=5,
                background=["ABL1", "EGFR", "MYC", "BAX", "TP53"],
            )
    assert route_2.call_count == 0
    assert cached.status == "cached"
    assert cached.from_cache is True
    assert cached.background_scope == "custom"
    assert cached.source_version == "e111_eg58_p18_f463989d"


@pytest.mark.asyncio
async def test_europe_pmc_ok_pmid_only_for_med_and_cache_hit(tmp_path: Path) -> None:
    """Europe PMC captures ``version``/``hitCount`` and exposes ``pmid`` strictly for ``MED``."""
    cache = EnrichmentCache(tmp_path / "epmc.sqlite")

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(EUROPE_PMC_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=_sample_europe_pmc_payload())
        )
        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            res = await client.europe_pmc(["Imatinib", "chronic myeloid leukemia"], page_size=5)

    assert route.call_count == 1
    params = route.calls[0].request.url.params
    assert params["query"] == 'Imatinib AND "chronic myeloid leukemia"'
    assert params["format"] == "json"
    assert params["pageSize"] == "5"
    assert params["resultType"] == "lite"

    assert res.provider == "europe_pmc"
    assert res.status == "ok"
    assert res.from_cache is False
    assert res.hit_count == 42
    assert res.source_version == "6.9"
    assert len(res.hits) == 3

    med_hit, ppr_hit, pmc_hit = res.hits
    assert med_hit.source == "MED"
    assert med_hit.pmid == "34567890"
    assert med_hit.pub_year == 2022
    assert med_hit.doi == "10.1038/s41586-022-00001-1"
    assert med_hit.journal_title == "Nature"
    assert med_hit.author_string == "Doe J, Smith A."

    assert ppr_hit.source == "PPR"
    assert ppr_hit.pmid is None
    assert ppr_hit.pub_year == 2025

    assert pmc_hit.source == "PMC"
    assert pmc_hit.pmid is None

    # Cache hit regardless of term order, case, or duplicates.
    with respx.mock(assert_all_called=False) as second_router:
        route_2 = second_router.get(EUROPE_PMC_SEARCH_URL).mock(
            return_value=httpx.Response(500)
        )
        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            cached = await client.europe_pmc(
                ["CHRONIC MYELOID LEUKEMIA", "imatinib", "Imatinib"], page_size=5
            )
    assert route_2.call_count == 0
    assert cached.status == "cached"
    assert cached.from_cache is True
    assert cached.hit_count == 42
    assert cached.hits == res.hits


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mock_effect", "expected_status", "expected_http_status"),
    [
        (httpx.ReadTimeout("timed out"), "timeout", None),
        (httpx.ConnectError("network unreachable"), "offline", None),
        (httpx.Response(429, text="Too Many Requests"), "rate_limited", 429),
        (httpx.Response(500, text="Internal Server Error"), "http_error", 500),
        (httpx.Response(200, text="{broken json"), "invalid_response", 200),
        (
            httpx.Response(200, text='{"result": [{"p_value": NaN}], "meta": {}}'),
            "invalid_response",
            200,
        ),
        (httpx.Response(200, json={"unexpected": []}), "invalid_response", 200),
    ],
)
async def test_graceful_degradation_never_raises_and_never_caches_errors(
    tmp_path: Path,
    mock_effect: Any,
    expected_status: str,
    expected_http_status: int | None,
) -> None:
    """Network/HTTP/JSON failures return structured statuses, do 0 retries, and skip caching."""
    db_path = tmp_path / "errors.sqlite"
    cache = EnrichmentCache(db_path)

    with respx.mock(assert_all_called=True) as mock_router:
        gp_route = mock_router.post(GPROFILER_PROFILE_URL).mock(side_effect=mock_effect)
        epmc_route = mock_router.get(EUROPE_PMC_SEARCH_URL).mock(side_effect=mock_effect)
        enr_route = mock_router.post(ENRICHR_ADD_LIST_URL).mock(side_effect=mock_effect)

        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            gp_res = await client.gprofiler(["TP53", "MDM2"])
            epmc_res = await client.europe_pmc(["Imatinib", "ABL1"])
            enr_res = await client.enrichr(["TP53", "MDM2"])

    assert gp_route.call_count == 1
    assert epmc_route.call_count == 1
    assert enr_route.call_count == 1

    for res in (gp_res, epmc_res, enr_res):
        assert res.status == expected_status
        assert res.from_cache is False
        assert res.http_status == expected_http_status
        assert res.error_message is not None

    # Critical invariant: failed responses must NEVER be written to SQLite.
    assert not db_path.exists()


@pytest.mark.asyncio
async def test_enrichr_second_step_failure_not_cached(tmp_path: Path) -> None:
    """If Enrichr ``addList`` succeeds but ``enrich`` returns invalid data, nothing is cached."""
    db_path = tmp_path / "enrichr_step2_fail.sqlite"
    cache = EnrichmentCache(db_path)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(ENRICHR_ADD_LIST_URL).mock(
            return_value=httpx.Response(
                200,
                text='{"userListId": 101, "shortId": "aa"}',
                headers={"content-type": "text/html"},
            )
        )
        # Truncated 3-element row instead of 9-element row.
        mock_router.get(ENRICHR_ENRICH_URL).mock(
            return_value=httpx.Response(
                200,
                json={"MSigDB_Hallmark_2020": [[1, "Apoptosis", 0.01]]},
            )
        )
        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            res = await client.enrichr(["TP53"])

    assert res.status == "invalid_response"
    assert not db_path.exists()


@pytest.mark.asyncio
async def test_empty_inputs_short_circuit_without_http_or_sqlite(tmp_path: Path) -> None:
    """Blank/empty inputs return ``skipped_empty`` with 0 HTTP calls and zero disk writes."""
    cache_dir = tmp_path / "never_created"
    db_path = cache_dir / "enrichment_cache.sqlite"
    cache = EnrichmentCache(db_path)

    with respx.mock(assert_all_called=False) as mock_router:
        enr_route = mock_router.post(ENRICHR_ADD_LIST_URL).mock(
            return_value=httpx.Response(200)
        )
        gp_route = mock_router.post(GPROFILER_PROFILE_URL).mock(
            return_value=httpx.Response(200)
        )
        epmc_route = mock_router.get(EUROPE_PMC_SEARCH_URL).mock(
            return_value=httpx.Response(200)
        )

        async with EnrichmentClient(cache=cache, min_interval_s=0.0) as client:
            r1 = await client.enrichr([])
            r2 = await client.enrichr(["   ", "\t"])
            r3 = await client.gprofiler([])
            r4 = await client.gprofiler(["  "])
            r5 = await client.europe_pmc([])
            r6 = await client.europe_pmc(["   ", '""'])

    assert enr_route.call_count == 0
    assert gp_route.call_count == 0
    assert epmc_route.call_count == 0
    for res in (r1, r2, r3, r4, r5, r6):
        assert res.status == "skipped_empty"
        assert res.from_cache is False
    assert not db_path.exists()
    assert not cache_dir.exists()


@pytest.mark.asyncio
async def test_generic_user_agent_has_no_personal_data_and_injected_client_preserved(
    tmp_path: Path,
) -> None:
    """All outgoing requests send the generic RUO User-Agent and never close injected clients."""
    assert re.fullmatch(
        r"phenocel/[^\s]+ \(research-use-only; python-httpx/[^\s]+\)", USER_AGENT
    )
    lowered_ua = USER_AGENT.lower()
    assert "@" not in USER_AGENT
    assert "mailto" not in lowered_ua
    assert "api_key" not in lowered_ua
    assert "token" not in lowered_ua

    cache = EnrichmentCache(tmp_path / "ua.sqlite")
    seen_uas: list[str] = []

    with respx.mock(assert_all_called=True) as mock_router:
        r_add = mock_router.post(ENRICHR_ADD_LIST_URL).mock(
            return_value=httpx.Response(
                200,
                text='{"userListId": 7, "shortId": "s"}',
                headers={"content-type": "text/html"},
            )
        )
        r_enr = mock_router.get(ENRICHR_ENRICH_URL).mock(
            return_value=httpx.Response(200, json=_sample_enrichr_rows())
        )
        r_gp = mock_router.post(GPROFILER_PROFILE_URL).mock(
            return_value=httpx.Response(200, json=_sample_gprofiler_payload())
        )
        r_epmc = mock_router.get(EUROPE_PMC_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=_sample_europe_pmc_payload())
        )

        external_http = httpx.AsyncClient()
        try:
            async with EnrichmentClient(
                cache=cache, client=external_http, min_interval_s=0.0
            ) as client:
                await client.enrichr(["TP53"])
                await client.gprofiler(["TP53"])
                await client.europe_pmc(["Imatinib"])
            # Caller-injected AsyncClient must stay open after EnrichmentClient exits.
            assert not external_http.is_closed
        finally:
            await external_http.aclose()

        for route in (r_add, r_enr, r_gp, r_epmc):
            seen_uas.append(route.calls[0].request.headers["user-agent"])

    assert seen_uas == [USER_AGENT] * 4


@pytest.mark.asyncio
async def test_per_host_rate_limiting_enforces_min_interval(tmp_path: Path) -> None:
    """Concurrent requests to the same host are spaced by at least ``min_interval_s``."""
    cache = EnrichmentCache(tmp_path / "ratelimit.sqlite")
    interval_s = 0.08
    epmc_timestamps: list[float] = []
    gp_timestamps: list[float] = []

    def _epmc_callback(request: httpx.Request) -> httpx.Response:
        epmc_timestamps.append(time.perf_counter())
        return httpx.Response(200, json=_sample_europe_pmc_payload())

    def _gp_callback(request: httpx.Request) -> httpx.Response:
        gp_timestamps.append(time.perf_counter())
        return httpx.Response(200, json=_sample_gprofiler_payload())

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(EUROPE_PMC_SEARCH_URL).mock(side_effect=_epmc_callback)
        mock_router.post(GPROFILER_PROFILE_URL).mock(side_effect=_gp_callback)

        async with EnrichmentClient(cache=cache, min_interval_s=interval_s) as client:
            res_a, res_b, res_gp = await asyncio.gather(
                client.europe_pmc(["Imatinib", "ABL1"]),
                client.europe_pmc(["Vorinostat", "HDAC1"]),
                client.gprofiler(["TP53", "MDM2"]),
            )

    assert res_a.status == "ok"
    assert res_b.status == "ok"
    assert res_gp.status == "ok"
    assert len(epmc_timestamps) == 2
    assert len(gp_timestamps) == 1
    # Same-host calls must be strictly spaced by >= min_interval_s, while a
    # distinct host (g:Profiler) does not wait on Europe PMC's rate-limit lock.
    gap = epmc_timestamps[1] - epmc_timestamps[0]
    assert gap >= interval_s - 0.005
    assert abs(gp_timestamps[0] - epmc_timestamps[0]) < interval_s
