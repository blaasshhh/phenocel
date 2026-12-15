"""Hardened FastMCP v2 server exposing PhenoCel's 7 canonical tools and 4 MCP resources.

Strict Zero-FastMCP, Zero-PyTorch & Lazy-Import invariants:
- ``fastmcp``, ``mcp``, ``uvicorn``, ``starlette``, ``torch``, ``transformers``,
  ``duckdb``, ``scanpy``, ``anndata``, ``pandas``, and ``h5py`` are NEVER imported
  at module top level.
- ``phenocel.reports``, ``phenocel.enrichment``, and ``phenocel.predictors`` are
  imported strictly lazily when invoked.
- All blocking pack loads, scoring calls, and report writes are offloaded via
  ``asyncio.to_thread(...)`` so the asyncio event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Final, Literal, cast

from pydantic import ValidationError

from phenocel.mcp.artifacts import (
    SessionArtifactStore,
    SimulationQueryContext,
    resolve_sandboxed_report_path,
)
from phenocel.mcp.resources import (
    DOCS_AGENT_RECIPES_MD,
    DOCS_AGENT_RECIPES_URI,
    DOCS_TARA_GUARDRAILS_MD,
    DOCS_TARA_GUARDRAILS_URI,
    PACK_METADATA_URI_TEMPLATE,
    PACKS_CATALOG_URI,
)
from phenocel.packs import PackError
from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE_V2,
    DomainStatus,
    EvidenceTier,
    ExplainMatchResponseV2,
    ExportReportResponseV2,
    IndicationContext,
    LicenseTier,
    Modality,
    PackListResponse,
    PerturbationSpecV2,
    ScreeningMode,
    ScreeningResponseV2,
    SimulationSummaryResponse,
)
from phenocel.scoring import (
    DEFAULT_MODE_C_DELTA_MIN,
    PROMISCUITY_ALERT_THRESHOLD,
    STRESS_ALERT_Z,
    STRESS_HIGH_Z,
    CollapseBy,
    CoverageError,
    RankMetricV2,
    Stage1SignGuard,
)
from phenocel.sdk import PhenoCel, ScreeningResultV2

_MCP_INSTALL_ERROR: Final[str] = (
    'FastMCP is not installed. Install MCP support with: pip install "phenocel[mcp]"'
)

_MAX_TOP_K: Final[int] = 100
_MAX_MATCHED_GENES: Final[int] = 100
_MAX_ENRICHMENT_TOP_N: Final[int] = 100
_MAX_LITERATURE_PAGE_SIZE: Final[int] = 50
_VALID_ENRICHMENT_PROVIDERS: Final[frozenset[str]] = frozenset(
    {"offline", "enrichr", "gprofiler", "none"}
)

_SERVER_V2_INSTRUCTIONS: Final[str] = (
    "PhenoCel v0.2 is an Experimental-First, Virtual-Cell-Extended, Zero-GPU inverse "
    "pharmacotranscriptomics engine (Research-Use-Only). Always call list_packs first and read "
    "phenocel://docs/tara-and-guardrails before interpreting tau_score, BH-FDR, Tara "
    "not_measured != 0.0 semantics, indication-aware viability, or Mode C mRNA != TKI caveats. "
    "Tools are air-gapped by default (enrichment_provider='offline', include_literature=False). "
    "Pass artifact_id handles between simulate_perturbation, screening tools, explain_match, "
    "and export_report (sandboxed filename_slug only)."
)


def _import_fastmcp() -> tuple[Any, type[Exception], type[Exception]]:
    """Lazily import ``fastmcp`` and its exception classes with an actionable install error."""
    try:
        fastmcp_mod = importlib.import_module("fastmcp")
        exc_mod = importlib.import_module("fastmcp.exceptions")
    except ImportError as exc:
        raise ImportError(_MCP_INSTALL_ERROR) from exc
    return fastmcp_mod.FastMCP, exc_mod.ToolError, exc_mod.ResourceError


def _validate_bounded_int(value: int, name: str, *, min_val: int = 1, max_val: int = 100) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (min_val <= value <= max_val):
        raise ValueError(
            f"{name} must be an integer between {min_val} and {max_val} (got {value!r})"
        )
    return value


def _validate_provider(provider: str) -> Literal["offline", "enrichr", "gprofiler", "none"]:
    cleaned = provider.strip().lower()
    if cleaned not in _VALID_ENRICHMENT_PROVIDERS:
        raise ValueError(
            f"Unsupported enrichment_provider {provider!r}; expected one of "
            f"{sorted(_VALID_ENRICHMENT_PROVIDERS)}"
        )
    return cast(Literal["offline", "enrichr", "gprofiler", "none"], cleaned)


def _to_pure_screening_response(
    resp: ScreeningResponseV2,
    *,
    artifact_id: str,
) -> ScreeningResponseV2:
    """Convert a ``ScreeningResultV2`` or response into a pure ``ScreeningResponseV2``."""
    return ScreeningResponseV2.model_construct(
        mode=resp.mode,
        query_summary=resp.query_summary,
        results=resp.results,
        confidence=resp.confidence,
        allow_low_signal=resp.allow_low_signal,
        n_genes_input=resp.n_genes_input,
        n_genes_measured=resp.n_genes_measured,
        query_coverage=resp.query_coverage,
        not_measured_genes=resp.not_measured_genes,
        id_mapping_report=resp.id_mapping_report,
        functional_pathways=resp.functional_pathways,
        target_basal_summaries=resp.target_basal_summaries,
        artifact_id=artifact_id,
        warnings=resp.warnings,
        provenance=resp.provenance,
        research_use_only_notice=resp.research_use_only_notice,
    )


def _to_pure_pack_list_response(resp: PackListResponse) -> PackListResponse:
    return PackListResponse(
        packs=list(resp.packs),
        allow_non_commercial=resp.allow_non_commercial,
        research_use_only_notice=resp.research_use_only_notice,
    )


def create_mcp_server_v2(
    sdk: PhenoCel | None = None,
    *,
    artifact_store: SessionArtifactStore | None = None,
    report_dir: str | Path | None = None,
    predictor: Any | None = None,
    name: str = "phenocel-mcp",
    version: str = "0.2.0-dev",
    mask_error_details: bool = False,
) -> Any:
    """Create and configure the hardened PhenoCel v0.2 FastMCP server instance.

    Exposes 7 canonical tools (``list_packs``, ``search_phenocopies``,
    ``reverse_disease_signature``, ``find_target_modulators``, ``explain_match``,
    ``simulate_perturbation``, ``export_report``), 3 static read-only resources,
    and 1 resource template (``phenocel://packs/{pack_id}/metadata``).
    """
    fastmcp_cls, tool_error_cls, resource_error_cls = _import_fastmcp()

    owns_sdk = sdk is None
    client = PhenoCel() if sdk is None else sdk
    store = SessionArtifactStore() if artifact_store is None else artifact_store

    lifespan: Any = None
    if owns_sdk:

        @contextlib.asynccontextmanager
        async def _sdk_lifespan(_server: Any) -> AsyncIterator[dict[str, Any]]:
            try:
                yield {}
            finally:
                await client.aclose()

        lifespan = _sdk_lifespan

    server = fastmcp_cls(
        name=name,
        instructions=_SERVER_V2_INSTRUCTIONS,
        version=version,
        mask_error_details=mask_error_details,
        lifespan=lifespan,
    )

    _handled_tool_errors = (
        ValueError,
        KeyError,
        PermissionError,
        FileNotFoundError,
        NotImplementedError,
        PackError,
        CoverageError,
        ValidationError,
    )

    def _effective_nc(allow_non_commercial: bool) -> bool:
        return bool(allow_non_commercial or client.allow_non_commercial)

    # ------------------------------------------------------------------
    # Tool 1: list_packs
    # ------------------------------------------------------------------

    async def list_packs(
        allow_non_commercial: bool = False,
        include_local_imports: bool = True,
        include_remote: bool = True,
        include_v01: bool = False,
        evidence_tiers: list[EvidenceTier] | None = None,
        license_tiers: list[LicenseTier] | None = None,
    ) -> PackListResponse:
        """List available PhenoCel Pack v2 datasets with coverage, EvidenceTier, and LicenseTier.

        Call this tool first before screening. ``academic_nc`` packs are hidden unless
        ``allow_non_commercial=True`` is explicitly set. Emits zero local filesystem paths.
        """
        try:
            res = await asyncio.to_thread(
                client.list_packs,
                allow_non_commercial=_effective_nc(allow_non_commercial),
                include_local_imports=include_local_imports,
                include_remote=include_remote,
                include_v01=include_v01,
                evidence_tiers=evidence_tiers,
                license_tiers=license_tiers,
            )
            return _to_pure_pack_list_response(res)
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="list_packs")(list_packs)

    # ------------------------------------------------------------------
    # Tool 2: Mode A — search_phenocopies
    # ------------------------------------------------------------------

    async def search_phenocopies(
        pack_id: str,
        gene_symbol: str | None = None,
        perturbation_id: str | None = None,
        query_pack_id: str | None = None,
        simulation_artifact_id: str | None = None,
        pack_version: str | None = None,
        query_pack_version: str | None = None,
        direction: Literal["mimic", "reverse"] = "mimic",
        top_k: int = 25,
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        top_n: int | None = None,
        strict_sign: bool = True,
        cell_lines: list[str] | None = None,
        organ_scope: str | None = None,
        dose_um: float | None = None,
        modalities: list[Modality] | None = None,
        clinical_phases: list[str] | None = None,
        max_promiscuity: float | None = None,
        indication_context: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        allow_non_commercial: bool = False,
        max_matched_genes: int = 15,
    ) -> ScreeningResponseV2:
        """Mode A: Find phenocopies or antagonists of a CRISPR, compound, or simulated profile.

        Supply ``gene_symbol``, ``perturbation_id`` (optionally from ``query_pack_id``), OR a
        ``simulation_artifact_id`` returned by ``simulate_perturbation``. Returns root-only
        ``ProvenanceBlockV2`` and a session ``artifact_id`` for O(1) ``explain_match`` and
        sandboxed ``export_report``.
        """
        try:
            _validate_bounded_int(top_k, "top_k", min_val=1, max_val=_MAX_TOP_K)
            _validate_bounded_int(
                max_matched_genes,
                "max_matched_genes",
                min_val=1,
                max_val=_MAX_MATCHED_GENES,
            )
            eff_nc = _effective_nc(allow_non_commercial)

            if simulation_artifact_id is not None:
                if (
                    gene_symbol is not None
                    or perturbation_id is not None
                    or query_pack_id is not None
                ):
                    raise ValueError(
                        "Cannot combine simulation_artifact_id with gene_symbol, "
                        "perturbation_id, or query_pack_id."
                    )
                sim_entry = store.get(simulation_artifact_id)
                if sim_entry.kind != "simulation" or sim_entry.prediction_artifact is None:
                    raise ValueError(
                        f"Artifact {simulation_artifact_id!r} is not a simulation artifact "
                        f"(kind={sim_entry.kind!r})."
                    )
                screen_resp, _ = await asyncio.to_thread(
                    client.score_prediction_artifact,
                    sim_entry.prediction_artifact,
                    search_pack=pack_id,
                    search_pack_version=pack_version,
                    search_direction=direction,
                    top_k=top_k,
                    rank_metric=rank_metric,
                    use_multiline_consensus=use_multiline_consensus,
                    use_pathway_space=use_pathway_space,
                    strict_sign=strict_sign,
                    top_n=top_n,
                    cell_lines=cell_lines,
                    organ_scope=organ_scope,
                    dose_um=dose_um,
                    modalities=modalities,
                    clinical_phases=clinical_phases,
                    max_promiscuity=max_promiscuity,
                    indication=indication_context,
                    exclude_pan_cytotoxic=exclude_pan_cytotoxic,
                    collapse_by=collapse_by,
                    allow_low_signal=allow_low_signal,
                    allow_non_commercial=eff_nc,
                    max_matched_genes=max_matched_genes,
                    mode="mode_a_phenocopy",
                )
                scr_id = store.put_screening(
                    screen_resp,
                    prediction_artifact=sim_entry.prediction_artifact,
                    query_context=SimulationQueryContext(
                        mode="mode_a_phenocopy",
                        direction=direction,
                        pack_id=pack_id,
                        pack_version=pack_version,
                        rank_metric=rank_metric,
                        use_multiline_consensus=use_multiline_consensus,
                        use_pathway_space=use_pathway_space,
                        top_n=top_n,
                        cell_lines=tuple(cell_lines) if cell_lines is not None else None,
                        organ_scope=organ_scope,
                        indication_context=indication_context,
                    ),
                )
                return _to_pure_screening_response(screen_resp, artifact_id=scr_id)

            res = await asyncio.to_thread(
                client.search,
                pack=pack_id,
                version=pack_version,
                gene=gene_symbol,
                perturbation_id=perturbation_id,
                query_pack=query_pack_id,
                query_pack_version=query_pack_version,
                direction=direction,
                rank_metric=rank_metric,
                use_multiline_consensus=use_multiline_consensus,
                use_pathway_space=use_pathway_space,
                strict_sign=strict_sign,
                top_k=top_k,
                top_n=top_n,
                cell_lines=cell_lines,
                organ_scope=organ_scope,
                dose_um=dose_um,
                modalities=modalities,
                clinical_phases=clinical_phases,
                max_promiscuity=max_promiscuity,
                indication=indication_context,
                exclude_pan_cytotoxic=exclude_pan_cytotoxic,
                collapse_by=collapse_by,
                allow_low_signal=allow_low_signal,
                allow_non_commercial=eff_nc,
                max_matched_genes=max_matched_genes,
            )
            scr_id = store.put_screening(res)
            return _to_pure_screening_response(res, artifact_id=scr_id)
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="search_phenocopies")(search_phenocopies)

    # ------------------------------------------------------------------
    # Tool 3: Mode B — reverse_disease_signature
    # ------------------------------------------------------------------

    async def reverse_disease_signature(
        pack_id: str,
        up_genes: list[str] | None = None,
        down_genes: list[str] | None = None,
        lfc_map: dict[str, float] | None = None,
        simulation_artifact_id: str | None = None,
        pack_version: str | None = None,
        direction: Literal["mimic", "reverse"] = "reverse",
        top_k: int = 25,
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        top_n: int | None = None,
        strict_sign: bool = True,
        cell_lines: list[str] | None = None,
        organ_scope: str | None = None,
        dose_um: float | None = None,
        modalities: list[Modality] | None = None,
        clinical_phases: list[str] | None = None,
        max_promiscuity: float | None = None,
        indication_context: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        allow_non_commercial: bool = False,
        max_matched_genes: int = 15,
    ) -> ScreeningResponseV2:
        """Mode B: Screen compounds reversing (or mimicking) a disease transcriptional signature.

        Accepts discrete ``up_genes``/``down_genes``, quantitative ``lfc_map``, OR a
        ``simulation_artifact_id`` from ``simulate_perturbation`` (never reads host files).
        Returns calibrated tau/BH-FDR, Tara coverage diagnostics, confidence, and ``artifact_id``.
        """
        try:
            _validate_bounded_int(top_k, "top_k", min_val=1, max_val=_MAX_TOP_K)
            _validate_bounded_int(
                max_matched_genes,
                "max_matched_genes",
                min_val=1,
                max_val=_MAX_MATCHED_GENES,
            )
            eff_nc = _effective_nc(allow_non_commercial)

            if simulation_artifact_id is not None:
                if up_genes is not None or down_genes is not None or lfc_map is not None:
                    raise ValueError(
                        "Cannot combine simulation_artifact_id with up_genes, down_genes, "
                        "or lfc_map."
                    )
                sim_entry = store.get(simulation_artifact_id)
                if sim_entry.kind != "simulation" or sim_entry.prediction_artifact is None:
                    raise ValueError(
                        f"Artifact {simulation_artifact_id!r} is not a simulation artifact "
                        f"(kind={sim_entry.kind!r})."
                    )
                screen_resp, _ = await asyncio.to_thread(
                    client.score_prediction_artifact,
                    sim_entry.prediction_artifact,
                    search_pack=pack_id,
                    search_pack_version=pack_version,
                    search_direction=direction,
                    top_k=top_k,
                    rank_metric=rank_metric,
                    use_multiline_consensus=use_multiline_consensus,
                    use_pathway_space=use_pathway_space,
                    strict_sign=strict_sign,
                    top_n=top_n,
                    cell_lines=cell_lines,
                    organ_scope=organ_scope,
                    dose_um=dose_um,
                    modalities=modalities,
                    clinical_phases=clinical_phases,
                    max_promiscuity=max_promiscuity,
                    indication=indication_context,
                    exclude_pan_cytotoxic=exclude_pan_cytotoxic,
                    collapse_by=collapse_by,
                    allow_low_signal=allow_low_signal,
                    allow_non_commercial=eff_nc,
                    max_matched_genes=max_matched_genes,
                    mode="mode_b_reversal",
                )
                scr_id = store.put_screening(
                    screen_resp,
                    prediction_artifact=sim_entry.prediction_artifact,
                    query_context=SimulationQueryContext(
                        mode="mode_b_reversal",
                        direction=direction,
                        pack_id=pack_id,
                        pack_version=pack_version,
                        rank_metric=rank_metric,
                        use_multiline_consensus=use_multiline_consensus,
                        use_pathway_space=use_pathway_space,
                        top_n=top_n,
                        cell_lines=tuple(cell_lines) if cell_lines is not None else None,
                        organ_scope=organ_scope,
                        indication_context=indication_context,
                    ),
                )
                return _to_pure_screening_response(screen_resp, artifact_id=scr_id)

            res = await asyncio.to_thread(
                client.reverse,
                pack=pack_id,
                version=pack_version,
                up_genes=up_genes,
                down_genes=down_genes,
                lfc_map=lfc_map,
                direction=direction,
                rank_metric=rank_metric,
                use_multiline_consensus=use_multiline_consensus,
                use_pathway_space=use_pathway_space,
                strict_sign=strict_sign,
                top_k=top_k,
                top_n=top_n,
                cell_lines=cell_lines,
                organ_scope=organ_scope,
                dose_um=dose_um,
                modalities=modalities,
                clinical_phases=clinical_phases,
                max_promiscuity=max_promiscuity,
                indication=indication_context,
                exclude_pan_cytotoxic=exclude_pan_cytotoxic,
                collapse_by=collapse_by,
                allow_low_signal=allow_low_signal,
                allow_non_commercial=eff_nc,
                max_matched_genes=max_matched_genes,
            )
            scr_id = store.put_screening(res)
            return _to_pure_screening_response(res, artifact_id=scr_id)
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="reverse_disease_signature")(reverse_disease_signature)

    # ------------------------------------------------------------------
    # Tool 4: Mode C — find_target_modulators
    # ------------------------------------------------------------------

    async def find_target_modulators(
        pack_id: str,
        target_genes: list[str] | dict[str, Literal["up", "down"]],
        direction: Literal["up", "down"] = "down",
        pack_version: str | None = None,
        delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
        stage1_sign_guard: Stage1SignGuard = "no_contradiction",
        top_k: int = 25,
        dose_um: float | None = None,
        modalities: list[Modality] | None = None,
        clinical_phases: list[str] | None = None,
        max_promiscuity: float | None = None,
        indication_context: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        allow_non_commercial: bool = False,
    ) -> ScreeningResponseV2:
        """Mode C: Find compounds modulating target gene mRNA with specificity shrinkage.

        Emits Tara basal summaries (``not_measured`` vs ``0.0``), calibrated abstention on
        inert/unexpressed targets, and the mandatory *mRNA knockdown != TKI enzymatic inhibition*
        disclosure.
        """
        try:
            _validate_bounded_int(top_k, "top_k", min_val=1, max_val=_MAX_TOP_K)
            eff_nc = _effective_nc(allow_non_commercial)
            eff_modalities: tuple[Modality, ...] | list[Modality] = (
                ("small_molecule",) if modalities is None else modalities
            )
            res = await asyncio.to_thread(
                client.target,
                target_genes,
                pack=pack_id,
                version=pack_version,
                direction=direction,
                delta_min=delta_min,
                stage1_sign_guard=stage1_sign_guard,
                top_k=top_k,
                dose_um=dose_um,
                modalities=eff_modalities,
                clinical_phases=clinical_phases,
                max_promiscuity=max_promiscuity,
                indication=indication_context,
                exclude_pan_cytotoxic=exclude_pan_cytotoxic,
                collapse_by=collapse_by,
                allow_low_signal=allow_low_signal,
                allow_non_commercial=eff_nc,
            )
            scr_id = store.put_screening(res)
            return _to_pure_screening_response(res, artifact_id=scr_id)
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="find_target_modulators")(find_target_modulators)

    # ------------------------------------------------------------------
    # Tool 5: O(1) explain_match (Modes A, B, C & Simulation Artifacts)
    # ------------------------------------------------------------------

    async def explain_match(
        candidate_id: str,
        artifact_id: str | None = None,
        pack_id: str | None = None,
        pack_version: str | None = None,
        mode: ScreeningMode | None = None,
        gene_symbol: str | None = None,
        perturbation_id: str | None = None,
        up_genes: list[str] | None = None,
        down_genes: list[str] | None = None,
        lfc_map: dict[str, float] | None = None,
        target_genes: list[str] | dict[str, Literal["up", "down"]] | None = None,
        target_direction: Literal["up", "down"] = "down",
        direction: Literal["mimic", "reverse"] | None = None,
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        top_n: int | None = None,
        cell_lines: list[str] | None = None,
        organ_scope: str | None = None,
        indication_context: IndicationContext = "unspecified",
        delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
        stage1_sign_guard: Stage1SignGuard = "no_contradiction",
        allow_non_commercial: bool = False,
        enrichment_provider: Literal["offline", "enrichr", "gprofiler", "none"] = "offline",
        include_literature: bool = False,
        enrichr_library: str = "MSigDB_Hallmark_2020",
        enrichment_top_n: int = 10,
        literature_page_size: int = 5,
        max_matched_genes: int = 15,
    ) -> ExplainMatchResponseV2:
        """O(1) single-candidate biological explanation supporting Modes A, B, C & simulations.

        Pass ``artifact_id`` from ``search_phenocopies``, ``reverse_disease_signature``,
        ``find_target_modulators``, or ``simulate_perturbation`` (or provide explicit query
        parameters + ``pack_id``). Air-gapped offline ULM pathways run by default; external
        ``enrichr``/``gprofiler``/Europe PMC calls occur only when explicitly requested and
        never open sockets when ``--offline`` is active.
        """
        try:
            _validate_bounded_int(
                max_matched_genes,
                "max_matched_genes",
                min_val=1,
                max_val=_MAX_MATCHED_GENES,
            )
            _validate_bounded_int(
                enrichment_top_n,
                "enrichment_top_n",
                min_val=1,
                max_val=_MAX_ENRICHMENT_TOP_N,
            )
            _validate_bounded_int(
                literature_page_size,
                "literature_page_size",
                min_val=1,
                max_val=_MAX_LITERATURE_PAGE_SIZE,
            )
            provider = _validate_provider(enrichment_provider)
            eff_nc = _effective_nc(allow_non_commercial)

            resp: ExplainMatchResponseV2
            if artifact_id is not None:
                entry = store.get(artifact_id)
                if entry.kind == "explanation":
                    raise ValueError(
                        f"Artifact {artifact_id!r} is an explanation artifact; pass a screening "
                        "('scr_...') or simulation ('sim_...') artifact_id to explain_match."
                    )

                if entry.prediction_artifact is not None:
                    # Ajuste #3 + BLOCK-2: O(1) explanation against an in-memory simulated
                    # PredictionArtifact inheriting stored mode, polarity, and query context.
                    qctx = entry.query_context
                    resolved_pack = pack_id
                    if resolved_pack is None:
                        if qctx is not None and qctx.pack_id is not None:
                            resolved_pack = qctx.pack_id
                        elif isinstance(entry.payload, ScreeningResponseV2):
                            resolved_pack = entry.payload.provenance.pack_id
                        elif (
                            isinstance(entry.payload, SimulationSummaryResponse)
                            and entry.payload.search_summary is not None
                        ):
                            resolved_pack = entry.payload.search_summary.provenance.pack_id
                        else:
                            resolved_pack = entry.prediction_artifact.spec.pack_id

                    if mode == "mode_c_target_modulation":
                        raise ValueError(
                            "Mode C target modulation explanation is not supported on a "
                            "simulation-backed artifact; pass a Mode C screening artifact_id or "
                            "explicit target_genes."
                        )
                    sim_mode: Literal["mode_a_phenocopy", "mode_b_reversal"]
                    if mode is not None:
                        sim_mode = mode
                    elif qctx is not None:
                        sim_mode = qctx.mode
                    elif isinstance(entry.payload, ScreeningResponseV2) and entry.payload.mode in (
                        "mode_a_phenocopy",
                        "mode_b_reversal",
                    ):
                        sim_mode = entry.payload.mode
                    else:
                        sim_mode = "mode_b_reversal"

                    sim_dir: Literal["mimic", "reverse"]
                    if direction is not None:
                        sim_dir = direction
                    elif qctx is not None:
                        sim_dir = qctx.direction
                    else:
                        sim_dir = "mimic"

                    sim_version = (
                        pack_version
                        if pack_version is not None
                        else (qctx.pack_version if qctx is not None else None)
                    )
                    sim_metric: RankMetricV2 = (
                        qctx.rank_metric
                        if (qctx is not None and rank_metric == "wxsum")
                        else rank_metric
                    )
                    sim_cons = (
                        qctx.use_multiline_consensus
                        if (qctx is not None and use_multiline_consensus is True)
                        else use_multiline_consensus
                    )
                    sim_pw = (
                        qctx.use_pathway_space
                        if (qctx is not None and use_pathway_space is False)
                        else use_pathway_space
                    )
                    sim_top_n = (
                        top_n
                        if top_n is not None
                        else (qctx.top_n if qctx is not None else None)
                    )
                    sim_cl = (
                        cell_lines
                        if cell_lines is not None
                        else (
                            list(qctx.cell_lines)
                            if (qctx is not None and qctx.cell_lines is not None)
                            else None
                        )
                    )
                    sim_organ = (
                        organ_scope
                        if organ_scope is not None
                        else (qctx.organ_scope if qctx is not None else None)
                    )
                    sim_ind: IndicationContext = (
                        qctx.indication_context
                        if (qctx is not None and indication_context == "unspecified")
                        else indication_context
                    )

                    base_resp, leading_genes = await asyncio.to_thread(
                        client.explain_prediction_artifact_row,
                        entry.prediction_artifact,
                        candidate_id,
                        pack=resolved_pack,
                        version=sim_version,
                        mode=sim_mode,
                        direction=sim_dir,
                        rank_metric=sim_metric,
                        use_multiline_consensus=sim_cons,
                        use_pathway_space=sim_pw,
                        top_n=sim_top_n,
                        cell_lines=sim_cl,
                        organ_scope=sim_organ,
                        indication=sim_ind,
                        allow_non_commercial=eff_nc,
                        compute_functional_pathways=(provider != "none"),
                        max_matched_genes=max_matched_genes,
                    )
                    if provider in ("enrichr", "gprofiler") or include_literature:
                        resp = await client._attach_external_enrichment_async(
                            base_resp,
                            leading_genes,
                            provider=provider,
                            include_literature=include_literature,
                            gene=gene_symbol or entry.prediction_artifact.spec.gene_symbol,
                            enrichr_library=enrichr_library,
                            enrichment_top_n=enrichment_top_n,
                            literature_page_size=literature_page_size,
                        )
                    else:
                        resp = base_resp
                elif isinstance(entry.payload, ScreeningResultV2):
                    resp = await client.explain_async(
                        entry.payload,
                        candidate_id,
                        pack=pack_id,
                        version=pack_version,
                        mode=mode,
                        gene=gene_symbol,
                        perturbation_id=perturbation_id,
                        up_genes=up_genes,
                        down_genes=down_genes,
                        lfc_map=lfc_map,
                        target_genes=target_genes,
                        target_direction=target_direction,
                        direction=direction,
                        rank_metric=rank_metric,
                        use_multiline_consensus=use_multiline_consensus,
                        use_pathway_space=use_pathway_space,
                        top_n=top_n,
                        cell_lines=cell_lines,
                        organ_scope=organ_scope,
                        indication=indication_context,
                        delta_min=delta_min,
                        stage1_sign_guard=stage1_sign_guard,
                        allow_non_commercial=eff_nc,
                        enrichment_provider=provider,
                        include_literature=include_literature,
                        enrichr_library=enrichr_library,
                        enrichment_top_n=enrichment_top_n,
                        literature_page_size=literature_page_size,
                        max_matched_genes=max_matched_genes,
                    )
                else:
                    raise ValueError(
                        f"Artifact {artifact_id!r} lacks query context for explain_match; "
                        "provide explicit query parameters alongside pack_id."
                    )
            else:
                resp = await client.explain_async(
                    None,
                    candidate_id,
                    pack=pack_id,
                    version=pack_version,
                    mode=mode,
                    gene=gene_symbol,
                    perturbation_id=perturbation_id,
                    up_genes=up_genes,
                    down_genes=down_genes,
                    lfc_map=lfc_map,
                    target_genes=target_genes,
                    target_direction=target_direction,
                    direction=direction,
                    rank_metric=rank_metric,
                    use_multiline_consensus=use_multiline_consensus,
                    use_pathway_space=use_pathway_space,
                    top_n=top_n,
                    cell_lines=cell_lines,
                    organ_scope=organ_scope,
                    indication=indication_context,
                    delta_min=delta_min,
                    stage1_sign_guard=stage1_sign_guard,
                    allow_non_commercial=eff_nc,
                    enrichment_provider=provider,
                    include_literature=include_literature,
                    enrichr_library=enrichr_library,
                    enrichment_top_n=enrichment_top_n,
                    literature_page_size=literature_page_size,
                    max_matched_genes=max_matched_genes,
                )

            exp_id = store.put_explanation(resp)
            return resp.model_copy(update={"artifact_id": exp_id})
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="explain_match")(explain_match)

    # ------------------------------------------------------------------
    # Tool 6: Layer 2/3 simulate_perturbation (Token-Safe Handle <= 4 KB)
    # ------------------------------------------------------------------

    async def simulate_perturbation(
        spec: PerturbationSpecV2,
        predictor_id: str = "cellgemma-e4b",
        domain_status: DomainStatus = "zero_shot_OOD",
        indication_context: IndicationContext = "unspecified",
        use_cache: bool = True,
        n_repeats: int | None = None,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        seed: int | None = None,
        allow_non_commercial: bool = False,
        search_index: bool = False,
        search_pack_id: str | None = None,
        search_pack_version: str | None = None,
        search_direction: Literal["mimic", "reverse"] = "mimic",
        top_k: int = 10,
    ) -> SimulationSummaryResponse:
        """Run opt-in Layer 2/3 perturbation simulation returning a compact handle (<= 4 KB).

        Stores the full predicted vector (e.g. 19,720 genes) in the bounded session store
        and returns only a compact ``ArtifactHandle`` (``sim_...``) + summary metadata. Pass
        the returned ``artifact_handle.artifact_id`` into ``reverse_disease_signature``,
        ``search_phenocopies``, ``explain_match``, or ``export_report``.
        """
        from phenocel.predictors import PredictorError

        try:
            _validate_bounded_int(top_k, "top_k", min_val=1, max_val=_MAX_TOP_K)
            eff_nc = _effective_nc(allow_non_commercial)
            artifact = await client.predict_artifact_async(
                spec,
                predictor_id=predictor_id,
                domain_status=domain_status,
                indication=indication_context,
                use_cache=use_cache,
                n_repeats=n_repeats,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                allow_non_commercial=eff_nc,
                predictor=predictor,
            )

            sim_id = f"sim_{uuid.uuid4().hex[:12]}"
            search_summary: ScreeningResponseV2 | None = None
            extra_warnings: list[str] = []

            if search_index:
                resolved_pack = search_pack_id if search_pack_id is not None else spec.pack_id
                search_summary, extra_warnings = await asyncio.to_thread(
                    client.score_prediction_artifact,
                    artifact,
                    search_pack=resolved_pack,
                    search_pack_version=search_pack_version,
                    search_direction=search_direction,
                    top_k=top_k,
                    indication=indication_context,
                    allow_non_commercial=eff_nc,
                )

            summary: SimulationSummaryResponse = cast(
                SimulationSummaryResponse,
                artifact.to_summary_response(
                    artifact_id=sim_id,
                    expires_policy=store.expires_policy,
                    search_summary=search_summary,
                ),
            )
            if extra_warnings:
                summary = summary.model_copy(
                    update={
                        "warnings": list(dict.fromkeys([*summary.warnings, *extra_warnings]))
                    }
                )
            resolved_sim_pack = (
                (search_pack_id if search_pack_id is not None else spec.pack_id)
                if search_index
                else spec.pack_id
            )
            store.put_simulation(
                summary,
                artifact,
                artifact_id=sim_id,
                query_context=SimulationQueryContext(
                    mode="mode_b_reversal",
                    direction=search_direction,
                    pack_id=resolved_sim_pack,
                    pack_version=search_pack_version if search_index else None,
                    indication_context=indication_context,
                ),
            )
            return summary
        except (*_handled_tool_errors, PredictorError) as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="simulate_perturbation")(simulate_perturbation)

    # ------------------------------------------------------------------
    # Tool 7: Sandboxed export_report (artifact_id + filename_slug ONLY)
    # ------------------------------------------------------------------

    async def export_report(
        artifact_id: str,
        filename_slug: str | None = None,
        title: str = "PhenoCel Screening Report",
        explanation_artifact_id: str | None = None,
    ) -> ExportReportResponseV2:
        """Export a self-contained HTML report from a session ``artifact_id`` into the sandbox.

        Writes strictly inside ``PHENOCEL_REPORT_DIR`` (or ``~/.cache/phenocel/reports``)
        using a validated ``filename_slug`` matching ``^[a-zA-Z0-9._-]{1,80}\\.html$``.
        Rejects path traversal, absolute paths, symlinks, and Windows reserved device names.
        """
        try:
            payload = store.resolve_report_payload(artifact_id)
            explanation = (
                store.resolve_explanation(explanation_artifact_id)
                if explanation_artifact_id is not None
                else None
            )
            slug = filename_slug if filename_slug is not None else f"{artifact_id}.html"

            def _resolve_and_export() -> ExportReportResponseV2:
                target_path = resolve_sandboxed_report_path(slug, report_dir=report_dir)
                return client.export_report(
                    payload,
                    target_path,
                    title=title,
                    explanation=explanation,
                )

            return await asyncio.to_thread(_resolve_and_export)
        except _handled_tool_errors as exc:
            raise tool_error_cls(str(exc)) from exc

    server.tool(name="export_report")(export_report)

    # ------------------------------------------------------------------
    # Static Read-Only Resources (3) & Resource Template (1)
    # ------------------------------------------------------------------

    async def read_packs_catalog() -> str:
        resp = await asyncio.to_thread(
            client.list_packs,
            allow_non_commercial=client.allow_non_commercial,
        )
        return _to_pure_pack_list_response(resp).model_dump_json(indent=2)

    server.resource(
        PACKS_CATALOG_URI,
        name="packs_catalog",
        description=(
            "Inventory of PhenoCel v0.2 Packs with coverage, EvidenceTier, LicenseTier, "
            "and local availability (zero local host paths)."
        ),
        mime_type="application/json",
    )(read_packs_catalog)

    def _load_sanitized_pack_metadata(pack_id: str) -> dict[str, Any]:
        info = client.inspect_pack(
            pack_id,
            allow_non_commercial=client.allow_non_commercial,
            verify_sha256=False,
        )
        loaded = client._load_pack(
            pack_id,
            allow_non_commercial=client.allow_non_commercial,
        )
        sanitized = {k: v for k, v in info.items() if k != "pack_dir"}
        sanitized["gene_vocab_sample"] = list(loaded.gene_metadata.hgnc_symbol[:10])
        sanitized["gene_vocab_omitted_for_context_budget"] = True
        sanitized["guardrail_thresholds"] = {
            "stress_alert_z": STRESS_ALERT_Z,
            "stress_high_z": STRESS_HIGH_Z,
            "promiscuity_alert_threshold": PROMISCUITY_ALERT_THRESHOLD,
            "mode_c_delta_min": DEFAULT_MODE_C_DELTA_MIN,
        }
        sanitized["research_use_only_notice"] = RESEARCH_USE_ONLY_NOTICE_V2
        return sanitized

    async def read_pack_metadata(pack_id: str) -> str:
        try:
            data = await asyncio.to_thread(_load_sanitized_pack_metadata, pack_id)
        except (ValueError, KeyError, PackError) as exc:
            raise resource_error_cls(str(exc)) from exc
        return json.dumps(data, indent=2, sort_keys=False)

    server.resource(
        PACK_METADATA_URI_TEMPLATE,
        name="pack_metadata",
        description=(
            "Technical metadata for a specific PhenoCel Pack v2: EvidenceTier, LicenseTier, "
            "cell lines, doses, available layers, 10-gene vocabulary sample, and guardrail "
            "thresholds (omits local host paths and enforces academic_nc gating)."
        ),
        mime_type="application/json",
    )(read_pack_metadata)

    def read_docs_tara_guardrails() -> str:
        return DOCS_TARA_GUARDRAILS_MD

    server.resource(
        DOCS_TARA_GUARDRAILS_URI,
        name="docs_tara_and_guardrails",
        description=(
            "PhenoCel v0.2 scientific guardrails: Tara not_measured != 0.0 rule, 3-tier "
            "EvidenceTier/LicenseTier policy, EmeraldBay vs DepMap PRISM licensing, honest "
            "abstention, Mode C mRNA != TKI caveats, and Layer 3 V2-Gate-B3 disclosures."
        ),
        mime_type="text/markdown",
    )(read_docs_tara_guardrails)

    def read_docs_agent_recipes() -> str:
        return DOCS_AGENT_RECIPES_MD

    server.resource(
        DOCS_AGENT_RECIPES_URI,
        name="docs_agent_recipes",
        description=(
            "Composable multi-MCP v0.2 recipes chaining phenocel-mcp with BioMCP "
            "(biomcp-python==0.7.3), external AlphaFold Kinome (Ser/Thr-only, CC BY-NC 4.0), "
            "and Biomni / ToolUniverse."
        ),
        mime_type="text/markdown",
    )(read_docs_agent_recipes)

    return server


def create_http_app_v2(
    sdk: PhenoCel | None = None,
    *,
    artifact_store: SessionArtifactStore | None = None,
    report_dir: str | Path | None = None,
    predictor: Any | None = None,
    path: str = "/mcp",
    stateless_http: bool = False,
) -> Any:
    """Create a Starlette ASGI app serving hardened ``phenocel-mcp`` v2 via ``streamable-http``."""
    server = create_mcp_server_v2(
        sdk,
        artifact_store=artifact_store,
        report_dir=report_dir,
        predictor=predictor,
    )
    return server.http_app(
        transport="streamable-http",
        path=path,
        stateless_http=stateless_http,
    )


def run_server_v2(
    *,
    transport: Literal["stdio", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
    path: str = "/mcp",
    show_banner: bool = False,
    sdk: PhenoCel | None = None,
    artifact_store: SessionArtifactStore | None = None,
    report_dir: str | Path | None = None,
    predictor: Any | None = None,
) -> None:
    """Run the hardened ``phenocel-mcp`` v2 server over ``stdio`` or ``streamable-http``."""
    if transport not in ("stdio", "streamable-http"):
        raise ValueError(
            f"Unsupported MCP transport {transport!r}; expected 'stdio' or 'streamable-http'"
        )
    server = create_mcp_server_v2(
        sdk,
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


__all__ = [
    "create_http_app_v2",
    "create_mcp_server_v2",
    "run_server_v2",
]
