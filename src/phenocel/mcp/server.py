"""FastMCP server exposing PhenoCel's 6 canonical tools and read-only MCP resources.

Strict Zero-FastMCP core invariant: ``fastmcp``, ``mcp``, ``uvicorn``, and
``starlette`` are NEVER imported at module top level. They are resolved lazily
inside ``_import_fastmcp()`` so importing ``phenocel`` or ``phenocel.mcp`` works
cleanly even when the optional ``[mcp]`` extra is not installed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import json
import sys
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Literal

from phenocel.enrichment import DEFAULT_ENRICHR_LIBRARY
from phenocel.index import IndexIntegrityError, IndexNotAvailableError, IndexRegistry
from phenocel.inference import BackendUnavailableError, RemoteHTTPError
from phenocel.mcp.artifacts import DEFAULT_MAX_ARTIFACTS, SessionArtifactStore
from phenocel.mcp.resources import (
    CONTEXT_METADATA_URI_TEMPLATE,
    DOCS_BIOMCP_MD,
    DOCS_BIOMCP_URI,
    DOCS_CONTEXTS_MD,
    DOCS_CONTEXTS_URI,
    DOCS_GUARDRAILS_MD,
    DOCS_GUARDRAILS_URI,
    INDICES_CATALOG_URI,
)
from phenocel.mcp.server_v2 import create_mcp_server_v2
from phenocel.mcp.service import PhenoCelService
from phenocel.schemas import (
    ContextId,
    DomainStatus,
    ExplainMatchResponse,
    ExportReportResponse,
    Modality,
    PerturbationSpec,
    ScreeningResponse,
    SimulationResponse,
)
from phenocel.scoring import DEFAULT_RANK_METRIC, DEFAULT_TOP_N, Direction, RankMetric
from phenocel.sdk import PhenoCel

_MCP_INSTALL_ERROR = (
    'FastMCP is not installed. Install MCP support with: pip install "phenocel[mcp]"'
)

_SERVER_INSTRUCTIONS = (
    "PhenoCel is a Zero-GPU First inverse pharmacotranscriptomics engine built on "
    "google/cellgemma-e4b (~49% biological signal ceiling, Research-Use-Only). "
    "Read phenocel://docs/contexts and phenocel://docs/interpretation-guardrails "
    "before interpreting tau_score, Szalai cytotoxicity alerts, or Mode C target "
    "modulation. Compose with BioMCP for clinical trials, variants, and deep literature."
)


def _import_fastmcp() -> tuple[Any, type[Exception], type[Exception]]:
    """Lazily import ``fastmcp`` and its exception classes with an actionable install error."""
    try:
        fastmcp_mod = importlib.import_module("fastmcp")
        exc_mod = importlib.import_module("fastmcp.exceptions")
    except ImportError as exc:
        raise ImportError(_MCP_INSTALL_ERROR) from exc
    return fastmcp_mod.FastMCP, exc_mod.ToolError, exc_mod.ResourceError


def create_mcp_server(
    service: PhenoCelService | PhenoCel | None = None,
    *,
    artifact_store: SessionArtifactStore | None = None,
    report_dir: str | Path | None = None,
    predictor: Any | None = None,
    name: str = "phenocel-mcp",
    mask_error_details: bool = False,
) -> Any:
    """Create and configure ``phenocel-mcp`` (v0.2 Pack Engine default; v0.1 when passed service).

    - Passing a legacy v0.1 ``PhenoCelService`` constructs the frozen 6-tool v0.1 server.
    - Passing ``None`` or a v0.2 ``PhenoCel`` SDK delegates to the hardened 7-tool MCP v2 server.
    """
    if isinstance(service, PhenoCelService):
        return _create_mcp_server_v01(
            service,
            name=name,
            mask_error_details=mask_error_details,
        )
    return create_mcp_server_v2(
        sdk=service,
        artifact_store=artifact_store,
        report_dir=report_dir,
        predictor=predictor,
        name=name,
        mask_error_details=mask_error_details,
    )


def _create_mcp_server_v01(
    service: PhenoCelService | None = None,
    *,
    name: str = "phenocel-mcp",
    mask_error_details: bool = False,
) -> Any:
    """Create and configure the frozen v0.1 ``phenocel-mcp`` FastMCP server instance."""
    fastmcp_cls, tool_error_cls, resource_error_cls = _import_fastmcp()

    owns_service = service is None
    svc = PhenoCelService() if service is None else service

    lifespan: Any = None
    if owns_service:

        @contextlib.asynccontextmanager
        async def _service_lifespan(_server: Any) -> AsyncIterator[dict[str, Any]]:
            try:
                yield {}
            finally:
                await svc.aclose()

        lifespan = _service_lifespan

    server = fastmcp_cls(
        name=name,
        instructions=_SERVER_INSTRUCTIONS,
        version="0.1.0",
        mask_error_details=mask_error_details,
        lifespan=lifespan,
    )

    _handled_tool_errors = (
        ValueError,
        KeyError,
        IndexNotAvailableError,
        IndexIntegrityError,
        BackendUnavailableError,
        RemoteHTTPError,
        NotImplementedError,
    )

    async def search_phenocopies(
        gene_symbol: str | None = None,
        perturbation_id: str | None = None,
        context_id: ContextId = "k562_aligned",
        direction: Direction = "mimic",
        top_k: int = 25,
        rank_metric: RankMetric = DEFAULT_RANK_METRIC,
        top_n: int = DEFAULT_TOP_N,
        strict_sign: bool = True,
        max_promiscuity: float | None = None,
        modalities: list[Modality] | None = None,
        clinical_phases: list[str] | None = None,
        exclude_high_toxicity: bool = False,
        max_matched_genes: int = 50,
    ) -> ScreeningResponse:
        """Mode A: Find small-molecule phenocopies or antagonists of a CRISPR/drug query.

        Provide exactly one of ``gene_symbol`` (CRISPRi in ``k562_aligned``) or
        ``perturbation_id`` (any perturbation ID, canonical name, or alias).
        Defaults to returning ``small_molecule`` candidates when ``modalities`` is omitted.
        """
        eff_modalities: list[Modality] | None = (
            ["small_molecule"] if modalities is None else modalities
        )
        try:
            return svc.search_phenocopies(
                gene_symbol=gene_symbol,
                perturbation_id=perturbation_id,
                context_id=context_id,
                direction=direction,
                top_k=top_k,
                rank_metric=rank_metric,
                top_n=top_n,
                strict_sign=strict_sign,
                max_promiscuity=max_promiscuity,
                modalities=eff_modalities,
                clinical_phases=clinical_phases,
                exclude_high_toxicity=exclude_high_toxicity,
                max_matched_genes=max_matched_genes,
            )
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="search_phenocopies")(search_phenocopies)

    async def reverse_disease_signature(
        up_genes: list[str] | None = None,
        down_genes: list[str] | None = None,
        lfc_map: dict[str, float] | None = None,
        context_id: ContextId = "tahoe_solid",
        direction: Direction = "reverse",
        top_k: int = 25,
        rank_metric: RankMetric = DEFAULT_RANK_METRIC,
        top_n: int = DEFAULT_TOP_N,
        strict_sign: bool = True,
        max_promiscuity: float | None = None,
        modalities: list[Modality] | None = None,
        clinical_phases: list[str] | None = None,
        exclude_high_toxicity: bool = False,
        max_matched_genes: int = 50,
    ) -> ScreeningResponse:
        """Mode B: Screen compounds that reverse (tau < 0) an external disease signature.

        Accepts either discrete HGNC gene lists (``up_genes`` / ``down_genes``) or a
        quantitative log-fold-change mapping (``lfc_map``). Returns calibrated tau scores,
        coverage diagnostics, reversed vs aggravated genes, cytotoxicity alerts, and provenance.
        """
        eff_modalities: list[Modality] | None = (
            ["small_molecule"] if modalities is None else modalities
        )
        try:
            return svc.reverse_disease_signature(
                up_genes=up_genes,
                down_genes=down_genes,
                lfc_map=lfc_map,
                context_id=context_id,
                direction=direction,
                top_k=top_k,
                rank_metric=rank_metric,
                top_n=top_n,
                strict_sign=strict_sign,
                max_promiscuity=max_promiscuity,
                modalities=eff_modalities,
                clinical_phases=clinical_phases,
                exclude_high_toxicity=exclude_high_toxicity,
                max_matched_genes=max_matched_genes,
            )
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="reverse_disease_signature")(reverse_disease_signature)

    async def find_target_modulators(
        target_genes: list[str] | dict[str, Literal["up", "down", 1, -1]],
        direction: Literal["up", "down"] = "down",
        context_id: ContextId = "tahoe_solid",
        top_k: int = 25,
        strict_sign: bool = True,
        min_specificity: float | None = None,
        max_promiscuity: float | None = None,
        modalities: list[Modality] | None = None,
        clinical_phases: list[str] | None = None,
        exclude_high_toxicity: bool = False,
    ) -> ScreeningResponse:
        """Mode C: Find compounds modulating target gene(s) with off-target L2 specificity.

        Always reports Zero-GPU catalog LFC range diagnostics and basal-expression
        warnings (``target_basal_summaries``) to catch soft-clamp basal-zero targets.
        """
        eff_modalities: list[Modality] | None = (
            ["small_molecule"] if modalities is None else modalities
        )
        try:
            return svc.find_target_modulators(
                target_genes,
                direction=direction,
                context_id=context_id,
                top_k=top_k,
                strict_sign=strict_sign,
                min_specificity=min_specificity,
                max_promiscuity=max_promiscuity,
                modalities=eff_modalities,
                clinical_phases=clinical_phases,
                exclude_high_toxicity=exclude_high_toxicity,
            )
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="find_target_modulators")(find_target_modulators)

    async def simulate_perturbation(
        spec: PerturbationSpec,
        n_repeats: int = 5,
        temperature: float = 0.7,
        max_new_tokens: int = 4096,
        seed: int | None = None,
        use_cache: bool = True,
        domain_status: DomainStatus = "zero_shot_OOD",
        search_index: bool = False,
        search_direction: Direction = "mimic",
        top_k: int = 25,
        rank_metric: RankMetric = DEFAULT_RANK_METRIC,
        top_n: int = DEFAULT_TOP_N,
        strict_sign: bool = True,
        max_promiscuity: float | None = None,
        modalities: list[Modality] | None = None,
        clinical_phases: list[str] | None = None,
        exclude_high_toxicity: bool = False,
    ) -> SimulationResponse:
        """Run on-demand Stage 1 + Stage 2 forward simulation (SMILES, CRISPR, or combination).

        Requires a configured remote Modal HTTP endpoint (``PHENOCEL_REMOTE_URL``) or
        local GPU backend (``phenocel[inference-local]``). Set ``search_index=True`` to
        immediately screen the simulated transcriptional profile against the context catalog.
        """
        eff_modalities: list[Modality] | None = (
            ["small_molecule"] if modalities is None else modalities
        )
        try:
            return await svc.simulate_perturbation(
                spec,
                n_repeats=n_repeats,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                use_cache=use_cache,
                domain_status=domain_status,
                search_index=search_index,
                search_direction=search_direction,
                top_k=top_k,
                rank_metric=rank_metric,
                top_n=top_n,
                strict_sign=strict_sign,
                max_promiscuity=max_promiscuity,
                modalities=eff_modalities,
                clinical_phases=clinical_phases,
                exclude_high_toxicity=exclude_high_toxicity,
            )
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="simulate_perturbation")(simulate_perturbation)

    async def explain_match(
        candidate_id: str,
        context_id: ContextId = "tahoe_solid",
        gene_symbol: str | None = None,
        perturbation_id: str | None = None,
        up_genes: list[str] | None = None,
        down_genes: list[str] | None = None,
        lfc_map: dict[str, float] | None = None,
        direction: Direction | None = None,
        rank_metric: RankMetric = DEFAULT_RANK_METRIC,
        top_n: int = DEFAULT_TOP_N,
        enrichment_provider: Literal["enrichr", "gprofiler", "none"] = "enrichr",
        enrichr_library: str = DEFAULT_ENRICHR_LIBRARY,
        enrichment_top_n: int = 10,
        include_literature: bool = False,
        literature_page_size: int = 5,
        max_leading_edge: int = 50,
    ) -> ExplainMatchResponse:
        """Explain a query-candidate match with leading-edge genes, Broad Hub, and enrichment.

        Includes canonical SMILES/InChIKey in local Broad Hub metadata and optional cached
        Enrichr/g:Profiler + Europe PMC context. Provide exactly one query source:
        ``gene_symbol``, ``perturbation_id``, ``up_genes``/``down_genes``, or ``lfc_map``.
        In offline mode, external APIs are skipped deterministically without network traffic.
        """
        try:
            return await svc.explain_match(
                candidate_id=candidate_id,
                context_id=context_id,
                gene_symbol=gene_symbol,
                perturbation_id=perturbation_id,
                up_genes=up_genes,
                down_genes=down_genes,
                lfc_map=lfc_map,
                direction=direction,
                rank_metric=rank_metric,
                top_n=top_n,
                enrichment_provider=enrichment_provider,
                enrichr_library=enrichr_library,
                enrichment_top_n=enrichment_top_n,
                include_literature=include_literature,
                literature_page_size=literature_page_size,
                max_leading_edge=max_leading_edge,
            )
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="explain_match")(explain_match)

    async def export_report(
        payload: dict[str, Any] | list[dict[str, Any]],
        output_path: str,
        title: str = "PhenoCel Screening Report",
        explanation: dict[str, Any] | None = None,
    ) -> ExportReportResponse:
        """Export a self-contained HTML report from a screening or simulation response payload."""
        try:
            return svc.export_report(
                payload,
                output_path,
                title=title,
                explanation=explanation,
            )
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="export_report")(export_report)

    # ------------------------------------------------------------------
    # Static Read-Only Resources (4) & Resource Template (1)
    # ------------------------------------------------------------------

    def read_indices_catalog() -> str:
        return json.dumps(svc.get_indices_catalog(), indent=2, sort_keys=False)

    server.resource(
        INDICES_CATALOG_URI,
        name="indices_catalog",
        description=(
            "Inventory of PhenoCel v0.1 indices (tahoe_solid, k562_aligned), local cache "
            "completeness, pinned SHA-256 trust anchors, and basic integrity status."
        ),
        mime_type="application/json",
    )(read_indices_catalog)

    def read_context_metadata(context_id: str) -> str:
        try:
            data = svc.get_context_metadata(context_id)
        except (ValueError, IndexNotAvailableError, IndexIntegrityError) as exc:
            raise resource_error_cls(str(exc)) from exc
        return json.dumps(data, indent=2, sort_keys=False)

    server.resource(
        CONTEXT_METADATA_URI_TEMPLATE,
        name="context_metadata",
        description=(
            "Technical metadata for a specific PhenoCel cell context (tahoe_solid or "
            "k562_aligned): lineage, UMI normalization scale, decoder contracts, Szalai "
            "panel parameters, and empirically calibrated guardrail thresholds."
        ),
        mime_type="application/json",
    )(read_context_metadata)

    def read_docs_contexts() -> str:
        return DOCS_CONTEXTS_MD

    server.resource(
        DOCS_CONTEXTS_URI,
        name="docs_contexts",
        description=(
            "Guide to PhenoCel v0.1 lineage-aligned contexts (tahoe_solid vs k562_aligned), "
            "12142->1543 UMI renormalization, and multi-lineage verification."
        ),
        mime_type="text/markdown",
    )(read_docs_contexts)

    def read_docs_guardrails() -> str:
        return DOCS_GUARDRAILS_MD

    server.resource(
        DOCS_GUARDRAILS_URI,
        name="docs_interpretation_guardrails",
        description=(
            "Scientific interpretation guide: ~49% CellGemma signal ceiling, tau_score, "
            "Szalai cytotoxicity & promiscuity guardrails, short-signature asymmetry, "
            "Mode C basal-zero soft-clamp, Gate 5 quantization, and S3C validated domain."
        ),
        mime_type="text/markdown",
    )(read_docs_guardrails)

    def read_docs_biomcp() -> str:
        return DOCS_BIOMCP_MD

    server.resource(
        DOCS_BIOMCP_URI,
        name="docs_biomcp_recipes",
        description=(
            "Composable multi-MCP recipes chaining phenocel-mcp with BioMCP and "
            "Biomni / ToolUniverse."
        ),
        mime_type="text/markdown",
    )(read_docs_biomcp)

    return server


def create_http_app(
    service: PhenoCelService | PhenoCel | None = None,
    *,
    artifact_store: SessionArtifactStore | None = None,
    report_dir: str | Path | None = None,
    predictor: Any | None = None,
    path: str = "/mcp",
    stateless_http: bool = False,
) -> Any:
    """Create a Starlette ASGI application serving ``phenocel-mcp`` via ``streamable-http``."""
    if artifact_store is None and report_dir is None and predictor is None:
        server = create_mcp_server(service)
    else:
        server = create_mcp_server(
            service,
            artifact_store=artifact_store,
            report_dir=report_dir,
            predictor=predictor,
        )
    return server.http_app(
        transport="streamable-http",
        path=path,
        stateless_http=stateless_http,
    )


def run_server(
    *,
    transport: Literal["stdio", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
    path: str = "/mcp",
    show_banner: bool = False,
    service: PhenoCelService | PhenoCel | None = None,
    artifact_store: SessionArtifactStore | None = None,
    report_dir: str | Path | None = None,
    predictor: Any | None = None,
) -> None:
    """Run the ``phenocel-mcp`` server over ``stdio`` or ``streamable-http``."""
    if transport not in ("stdio", "streamable-http"):
        raise ValueError(
            f"Unsupported MCP transport {transport!r}; expected 'stdio' or 'streamable-http'"
        )
    if artifact_store is None and report_dir is None and predictor is None:
        server = create_mcp_server(service)
    else:
        server = create_mcp_server(
            service,
            artifact_store=artifact_store,
            report_dir=report_dir,
            predictor=predictor,
        )
    if transport == "stdio":
        server.run(transport="stdio", show_banner=show_banner)
    else:
        server.run(
            transport="streamable-http",
            host=host,
            port=port,
            path=path,
            show_banner=show_banner,
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phenocel-mcp",
        description=(
            "PhenoCel FastMCP server (v0.2 Pack Engine default; pass --legacy-v01 or "
            "--index-root for frozen v0.1 indices)."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for streamable-http transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for streamable-http transport (default: 8000).",
    )
    parser.add_argument(
        "--path",
        default="/mcp",
        help="HTTP endpoint path for streamable-http transport (default: /mcp).",
    )
    parser.add_argument(
        "--pack-root",
        default=None,
        help="Optional local PhenoCel Pack v2 root directory (MCP v2).",
    )
    parser.add_argument(
        "--report-dir",
        default=None,
        help="Optional sandboxed HTML report directory (overrides PHENOCEL_REPORT_DIR; MCP v2).",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Opt in to academic_nc packs and predictors (MCP v2).",
    )
    parser.add_argument(
        "--max-artifacts",
        type=int,
        default=None,
        help=(
            f"Maximum session artifacts retained in LRU cache "
            f"(default: {DEFAULT_MAX_ARTIFACTS}; MCP v2)."
        ),
    )
    parser.add_argument(
        "--legacy-v01",
        action="store_true",
        help="Serve the frozen v0.1 6-tool MCP server instead of MCP v2.",
    )
    parser.add_argument(
        "--index-root",
        default=None,
        help="Optional local legacy v0.1 PhenoCel index root directory (implies --legacy-v01).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable external network requests (packs/indices & enrichment).",
    )
    parser.add_argument(
        "--show-banner",
        action="store_true",
        help="Display FastMCP startup banner on stderr.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for ``phenocel-mcp``."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    use_legacy = bool(args.legacy_v01 or args.index_root is not None)
    has_v2_opts = bool(
        args.pack_root is not None
        or args.report_dir is not None
        or args.allow_non_commercial
        or args.max_artifacts is not None
    )
    if use_legacy and has_v2_opts:
        print(
            "Error: Cannot combine legacy v0.1 options (--legacy-v01 / --index-root) with "
            "MCP v2 options (--pack-root / --report-dir / --allow-non-commercial / "
            "--max-artifacts).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    offline_flag: bool | None = True if args.offline else None

    if use_legacy:
        registry = IndexRegistry(root=args.index_root, offline=offline_flag)
        service = PhenoCelService(registry=registry, offline=offline_flag)
        try:
            run_server(
                transport=args.transport,
                host=args.host,
                port=args.port,
                path=args.path,
                show_banner=args.show_banner,
                service=service,
            )
        except ImportError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(2) from exc
        finally:
            try:
                asyncio.run(service.aclose())
            except RuntimeError:
                service.close()
        return

    max_entries = (
        DEFAULT_MAX_ARTIFACTS if args.max_artifacts is None else int(args.max_artifacts)
    )
    try:
        store = SessionArtifactStore(max_entries=max_entries)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    sdk = PhenoCel(
        pack_root=args.pack_root,
        offline=offline_flag,
        allow_non_commercial=bool(args.allow_non_commercial),
    )
    try:
        run_server(
            transport=args.transport,
            host=args.host,
            port=args.port,
            path=args.path,
            show_banner=args.show_banner,
            service=sdk,
            artifact_store=store,
            report_dir=args.report_dir,
        )
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
    finally:
        try:
            asyncio.run(sdk.aclose())
        except RuntimeError:
            sdk.close()


__all__ = [
    "create_http_app",
    "create_mcp_server",
    "main",
    "run_server",
]

if __name__ == "__main__":
    main()
