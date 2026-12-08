"""Transport-agnostic service layer assembling PhenoCel indexing, scoring, and inference.

Shared by both ``phenocel.mcp.server`` (FastMCP) and ``phenocel.cli`` (Typer).
Strict Zero-FastMCP and Zero-PyTorch invariant: this module NEVER imports
``fastmcp``, ``mcp``, ``uvicorn``, ``starlette``, ``torch``, or ``transformers``.
"""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Literal, Protocol, Self, cast, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from phenocel.enrichment import (
    DEFAULT_ENRICHR_LIBRARY,
    DEFAULT_GPROFILER_SOURCES,
    THIRD_PARTY_PRIVACY_NOTICE,
    EnrichmentClient,
    EnrichmentResult,
    LiteratureResult,
)
from phenocel.index import (
    PINNED_MANIFEST_SHA256,
    VALID_CONTEXT_IDS,
    ContextIndex,
    GeneBasalStats,
    IndexIntegrityError,
    IndexNotAvailableError,
    IndexRegistry,
    compute_gene_basal_stats,
    load_controls_sample,
)
from phenocel.inference import (
    ForwardSimulator,
    InferenceBackend,
    InferenceCache,
    SamplingParams,
    SimulationContextAssets,
    SimulationResult,
    create_backend_from_env,
    default_assets_dir,
    load_simulation_assets,
)
from phenocel.schemas import (
    CONTEXT_LINEAGE_MAP,
    RESEARCH_USE_ONLY_NOTICE,
    BasalExprSource,
    CandidateDiagnostic,
    ContextId,
    DecoderName,
    DomainStatus,
    ExplainMatchResponse,
    ExportReportResponse,
    MatchResult,
    Modality,
    PerturbationSpec,
    ProvenanceBlock,
    QuantizationType,
    ScreeningMode,
    ScreeningResponse,
    SearchDiagnosticsModel,
    SimulationResponse,
    TargetBasalSummary,
    TargetDetailModel,
)
from phenocel.scoring import (
    DEFAULT_RANK_METRIC,
    DEFAULT_TOP_N,
    PROMISCUITY_ALERT_THRESHOLD,
    STAGE2_ZSCORE_EPS,
    STRESS_ALERT_Z,
    STRESS_HIGH_Z,
    Direction,
    DualSpaceScorer,
    QuerySignature,
    RankMetric,
    ScoredCandidate,
    SearchDiagnostics,
    SearchResult,
    TargetDirection,
    robust_zscore,
    to_match_result,
    to_match_results,
)

ENV_OFFLINE: Final[str] = "PHENOCEL_OFFLINE"
ENV_HF_HUB_OFFLINE: Final[str] = "HF_HUB_OFFLINE"
BASAL_LOW_EXPR_THRESHOLD: Final[float] = 0.10

_TRUTHY_ENV: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_VALID_QUANTIZATIONS: Final[frozenset[str]] = frozenset({"bf16", "int8", "nf4", "n/a"})
_VALID_DECODERS: Final[frozenset[str]] = frozenset(
    {
        "tahoe",
        "l1000",
        "emeraldbay",
        "sciplex",
        "hepg2",
        "jurkat",
        "k562",
        "rpe1",
        "norman",
        "vcc",
        "parse",
        "dong",
        "tisch",
    }
)
_DEFAULT_SCREEN_MODALITIES: Final[tuple[Modality, ...]] = ("small_molecule",)

AssetsProvider = Callable[
    [ContextId, DecoderName, Modality | None, float | None, float | None],
    SimulationContextAssets,
]


@runtime_checkable
class ReportRenderer(Protocol):
    """Protocol implemented by S4B ``phenocel.reports.html_export.render_html_report``."""

    def __call__(
        self,
        payload: ScreeningResponse | SimulationResponse | list[MatchResult],
        output_path: Path,
        *,
        title: str,
        explanation: ExplainMatchResponse | None = None,
    ) -> Path: ...


def _is_offline_env() -> bool:
    for var_name in (ENV_OFFLINE, ENV_HF_HUB_OFFLINE):
        if os.environ.get(var_name, "").strip().lower() in _TRUTHY_ENV:
            return True
    return False


def _validate_context_id(context_id: str) -> ContextId:
    if context_id == "tahoe_solid":
        return "tahoe_solid"
    if context_id == "k562_aligned":
        return "k562_aligned"
    raise ValueError(
        f"Unsupported context_id {context_id!r}; expected one of {VALID_CONTEXT_IDS}"
    )


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    cleaned = str(value).strip()
    return cleaned or None


def _format_europe_pmc_query(terms: Sequence[str]) -> str:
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


def _to_diagnostics_model(diag: SearchDiagnostics) -> SearchDiagnosticsModel:
    return SearchDiagnosticsModel(
        context_id=diag.context_id,
        index_version=diag.index_version,
        mode=diag.mode,
        query_origin=diag.query_origin,
        direction=diag.direction,
        rank_metric=diag.rank_metric,
        top_n=diag.top_n,
        tau_calibration_method=diag.tau_calibration_method,
        strict_sign=diag.strict_sign,
        max_promiscuity_filter=diag.max_promiscuity_filter,
        clinical_phases_filter=(
            list(diag.clinical_phases_filter)
            if diag.clinical_phases_filter is not None
            else None
        ),
        modalities_filter=(
            list(diag.modalities_filter) if diag.modalities_filter is not None else None
        ),
        exclude_high_toxicity=diag.exclude_high_toxicity,
        n_candidates_total=diag.n_candidates_total,
        n_candidates_eligible=diag.n_candidates_eligible,
        n_returned=diag.n_returned,
        n_query_genes_input=diag.n_query_genes_input,
        n_query_genes_matched=diag.n_query_genes_matched,
        query_coverage=diag.query_coverage,
        n_up_selected=diag.n_up_selected,
        n_down_selected=diag.n_down_selected,
        missing_genes=list(diag.missing_genes),
        conflicting_genes=list(diag.conflicting_genes),
        undersized_signature=diag.undersized_signature,
        undersized_warning=diag.undersized_warning,
        background_policy=diag.background_policy,
        background_n=diag.background_n,
        mixed_modality_background_diagnostic=(
            dict(diag.mixed_modality_background_diagnostic)
            if diag.mixed_modality_background_diagnostic is not None
            else None
        ),
        decoder_background_n=(
            dict(diag.decoder_background_n) if diag.decoder_background_n is not None else None
        ),
        targets_missing=list(diag.targets_missing),
    )


def _build_context_provenance(
    index: ContextIndex,
    *,
    results: Sequence[MatchResult] = (),
    default_decoder: DecoderName | None = None,
) -> ProvenanceBlock:
    if results:
        return results[0].provenance

    manifest = index.manifest
    model_id = str(manifest.get("model_id", "google/cellgemma-e4b"))
    model_revision = str(manifest["model_revision"])

    raw_quant = str(manifest.get("quantization", "bf16"))
    if raw_quant not in _VALID_QUANTIZATIONS:
        raise ValueError(f"Unsupported quantization {raw_quant!r} in index manifest")
    quantization = cast(QuantizationType, raw_quant)

    decoder_name: DecoderName
    if default_decoder is not None:
        decoder_name = default_decoder
    else:
        raw_decoders = manifest.get("decoders_used")
        if (
            isinstance(raw_decoders, Sequence)
            and not isinstance(raw_decoders, (str, bytes))
            and raw_decoders
            and str(raw_decoders[0]) in _VALID_DECODERS
        ):
            decoder_name = cast(DecoderName, str(raw_decoders[0]))
        else:
            decoder_name = index.metadata.decoder_used[0]

    raw_conc = manifest.get("concentration_um")
    conc_val: float | None = None
    if (
        raw_conc is not None
        and not isinstance(raw_conc, bool)
        and isinstance(raw_conc, (int, float))
        and float(raw_conc) > 0.0
    ):
        conc_val = float(raw_conc)

    raw_repeats = manifest.get("n_repeats", 5)
    n_repeats = max(1, int(raw_repeats)) if not isinstance(raw_repeats, bool) else 5

    raw_lineage = manifest.get("cell_lineage")
    cell_lineage = (
        str(raw_lineage).strip()
        if isinstance(raw_lineage, str) and raw_lineage.strip()
        else None
    )

    return ProvenanceBlock(
        model_id=model_id,
        model_revision=model_revision,
        context_id=index.context_id,
        cell_lineage=cell_lineage,
        decoder_name=decoder_name,
        backend_type="null",
        quantization=quantization,
        domain_status="in_distribution",
        prompt_sha256=None,
        index_version=index.index_version,
        concentration_um=conc_val,
        n_repeats=n_repeats,
        cache_hit=False,
    )


def _extract_szalai_ref_from_manifest(
    manifest: Mapping[str, Any],
) -> tuple[float | None, float | None]:
    panel = manifest.get("szalai_panel")
    if not isinstance(panel, Mapping):
        return None, None
    med = panel.get("szalai_ref_median")
    scale = panel.get("szalai_ref_scale")
    if (
        isinstance(med, (int, float))
        and not isinstance(med, bool)
        and isinstance(scale, (int, float))
        and not isinstance(scale, bool)
        and float(scale) > 0.0
    ):
        return float(med), float(scale)
    return None, None


def _parse_report_payload(
    payload: (
        ScreeningResponse
        | SimulationResponse
        | Sequence[MatchResult | Mapping[str, Any]]
        | Mapping[str, Any]
    ),
) -> ScreeningResponse | SimulationResponse | list[MatchResult]:
    if isinstance(payload, (ScreeningResponse, SimulationResponse)):
        return payload
    if isinstance(payload, Mapping):
        if "prediction" in payload:
            return SimulationResponse.model_validate(payload)
        if "mode" in payload and "diagnostics" in payload:
            return ScreeningResponse.model_validate(payload)
        raise ValueError(
            "Report payload mapping must match ScreeningResponse or SimulationResponse schema"
        )
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        results = [
            item if isinstance(item, MatchResult) else MatchResult.model_validate(item)
            for item in payload
        ]
        return results
    raise ValueError(
        "Unsupported report payload type; expected ScreeningResponse, SimulationResponse, "
        "list[MatchResult], or JSON-compatible mapping/list"
    )


def _parse_optional_explanation(
    explanation: ExplainMatchResponse | Mapping[str, Any] | None,
) -> ExplainMatchResponse | None:
    if explanation is None:
        return None
    if isinstance(explanation, ExplainMatchResponse):
        return explanation
    if isinstance(explanation, Mapping):
        return ExplainMatchResponse.model_validate(explanation)
    raise ValueError("explanation must be an ExplainMatchResponse, mapping, or None")


def _summarize_report_payload(
    payload: ScreeningResponse | SimulationResponse | list[MatchResult],
) -> tuple[int, ContextId | None, dict[str, Any], list[str]]:
    if isinstance(payload, ScreeningResponse):
        prov = payload.provenance
        return (
            len(payload.results),
            prov.context_id,
            prov.model_dump(mode="json"),
            list(payload.warnings),
        )
    if isinstance(payload, SimulationResponse):
        prov = payload.prediction.provenance
        n_res = len(payload.search_results.results) if payload.search_results is not None else 1
        return (
            n_res,
            prov.context_id,
            prov.model_dump(mode="json"),
            list(payload.warnings),
        )
    if payload:
        prov = payload[0].provenance
        return (len(payload), prov.context_id, prov.model_dump(mode="json"), [])
    return (0, None, {"note": "empty_result_list"}, ["Report generated with 0 candidate results."])


class PhenoCelService:
    """High-level PhenoCel service coordinating indices, scoring, simulation, and enrichment."""

    def __init__(
        self,
        *,
        registry: IndexRegistry | None = None,
        backend: InferenceBackend | None = None,
        inference_cache: InferenceCache | None = None,
        enrichment_client: EnrichmentClient | None = None,
        assets_provider: AssetsProvider | None = None,
        assets_dir: str | Path | None = None,
        basal_expr_by_gene: Mapping[ContextId, Mapping[str, float]] | None = None,
        controls_sample_path: str | Path | None = None,
        report_renderer: ReportRenderer | None = None,
        offline: bool | None = None,
    ) -> None:
        self._offline_override: bool | None = None if offline is None else bool(offline)
        self._registry: IndexRegistry = (
            registry if registry is not None else IndexRegistry(offline=offline)
        )
        self._backend: InferenceBackend | None = backend
        self._owns_backend: bool = backend is None
        self._inference_cache: InferenceCache | None = inference_cache
        self._enrichment_client: EnrichmentClient | None = enrichment_client
        self._owns_enrichment_client: bool = enrichment_client is None
        self._assets_provider: AssetsProvider | None = assets_provider
        self._assets_dir: Path | None = Path(assets_dir) if assets_dir is not None else None
        self._controls_sample_path: Path | None = (
            Path(controls_sample_path) if controls_sample_path is not None else None
        )
        self._report_renderer: ReportRenderer | None = report_renderer

        normalized_basal: dict[ContextId, dict[str, float]] = {}
        if basal_expr_by_gene is not None:
            for ctx_key, gene_map in basal_expr_by_gene.items():
                valid_ctx = _validate_context_id(ctx_key)
                normalized_basal[valid_ctx] = {
                    str(g).strip().upper(): float(v)
                    for g, v in gene_map.items()
                    if str(g).strip()
                }
        self._basal_expr_by_gene: dict[ContextId, dict[str, float]] = normalized_basal

        self._indices: dict[ContextId, ContextIndex] = {}
        self._scorers: dict[ContextId, DualSpaceScorer] = {}
        self._chem_metadata_cache: dict[
            ContextId, tuple[tuple[str | None, ...], tuple[str | None, ...]]
        ] = {}
        self._controls_basal_cache: dict[ContextId, GeneBasalStats | None] = {}

    @property
    def registry(self) -> IndexRegistry:
        return self._registry

    @property
    def offline(self) -> bool:
        if self._offline_override is not None:
            return self._offline_override
        return self._registry.offline or _is_offline_env()

    def close(self) -> None:
        """Close all open ``ContextIndex`` memory maps and release transient caches."""
        for idx in self._indices.values():
            idx.close()
        self._indices.clear()
        self._scorers.clear()
        self._chem_metadata_cache.clear()

    async def aclose(self) -> None:
        """Close all indices plus owned async backend and enrichment HTTP clients."""
        self.close()
        if self._owns_backend and self._backend is not None:
            await self._backend.aclose()
            self._backend = None
        if self._owns_enrichment_client and self._enrichment_client is not None:
            await self._enrichment_client.aclose()
            self._enrichment_client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def _get_context(self, context_id: str) -> tuple[ContextIndex, DualSpaceScorer]:
        valid_ctx = _validate_context_id(context_id)
        idx = self._indices.get(valid_ctx)
        if idx is None or idx.is_closed:
            idx = ContextIndex.load(valid_ctx, registry=self._registry)
            scorer = DualSpaceScorer(idx)
            self._indices[valid_ctx] = idx
            self._scorers[valid_ctx] = scorer
            self._chem_metadata_cache.pop(valid_ctx, None)
            return idx, scorer
        return idx, self._scorers[valid_ctx]

    def get_context_index(self, context_id: ContextId) -> ContextIndex:
        """Return the loaded read-only ``ContextIndex`` for ``context_id``."""
        index, _scorer = self._get_context(context_id)
        return index

    def _get_backend(self) -> InferenceBackend:
        if self._backend is None:
            self._backend = create_backend_from_env()
            self._owns_backend = True
        return self._backend

    def _get_inference_cache(self) -> InferenceCache:
        if self._inference_cache is None:
            self._inference_cache = InferenceCache()
        return self._inference_cache

    def _get_enrichment_client(self) -> EnrichmentClient:
        if self._enrichment_client is None:
            self._enrichment_client = EnrichmentClient()
            self._owns_enrichment_client = True
        return self._enrichment_client

    def _get_chem_columns(
        self,
        index: ContextIndex,
    ) -> tuple[tuple[str | None, ...], tuple[str | None, ...]]:
        """Lazily read & cache optional ``smiles_canonical`` / ``inchikey`` from metadata.parquet.

        Leaves ``phenocel.index.store`` completely untouched while exposing canonical
        chemical identifiers for BioMCP composability (Adjustment #4).
        """
        cached = self._chem_metadata_cache.get(index.context_id)
        if cached is not None:
            return cached

        n_rows = index.n_perturbations
        empty_col: tuple[str | None, ...] = (None,) * n_rows
        meta_path = index.context_dir / "metadata.parquet"
        smiles_col = empty_col
        inchikey_col = empty_col

        if meta_path.is_file():
            try:
                pf = pq.ParquetFile(meta_path)
                available = set(pf.schema_arrow.names)
                cols_to_read = [
                    col for col in ("smiles_canonical", "inchikey") if col in available
                ]
                if cols_to_read:
                    table = pq.read_table(meta_path, columns=cols_to_read, use_threads=False)
                    if int(table.num_rows) == n_rows:
                        if "smiles_canonical" in available:
                            smiles_col = tuple(
                                _clean_optional_str(v)
                                for v in table["smiles_canonical"].to_pylist()
                            )
                        if "inchikey" in available:
                            inchikey_col = tuple(
                                _clean_optional_str(v)
                                for v in table["inchikey"].to_pylist()
                            )
                    del table
                    pa.default_memory_pool().release_unused()
            except Exception:
                smiles_col = empty_col
                inchikey_col = empty_col

        result = (smiles_col, inchikey_col)
        self._chem_metadata_cache[index.context_id] = result
        return result

    def _to_candidate_diagnostic(
        self,
        cand: ScoredCandidate,
        smiles_col: tuple[str | None, ...],
        inchikey_col: tuple[str | None, ...],
    ) -> CandidateDiagnostic:
        return CandidateDiagnostic(
            perturbation_id=cand.perturbation_id,
            promiscuity_alert=cand.promiscuity_alert,
            smiles_canonical=smiles_col[cand.row_index],
            inchikey=inchikey_col[cand.row_index],
            aggravated_genes_up=list(cand.aggravated_genes_up),
            aggravated_genes_down=list(cand.aggravated_genes_down),
            target_details=[
                TargetDetailModel(
                    gene=td.gene,
                    desired_sign=td.desired_sign,
                    stage2_lfc=td.stage2_lfc,
                    stage1_weight=td.stage1_weight,
                )
                for td in cand.target_details
            ],
        )

    def _build_screening_response(
        self,
        *,
        mode: ScreeningMode,
        query_summary: str,
        index: ContextIndex,
        search_result: SearchResult,
        target_basal_summaries: list[TargetBasalSummary] | None = None,
        extra_warnings: Sequence[str] = (),
        default_decoder: DecoderName | None = None,
    ) -> ScreeningResponse:
        results = to_match_results(index, search_result)
        smiles_col, inchikey_col = self._get_chem_columns(index)
        cand_diags = [
            self._to_candidate_diagnostic(cand, smiles_col, inchikey_col)
            for cand in search_result.candidates
        ]
        diag_model = _to_diagnostics_model(search_result.diagnostics)

        warnings: list[str] = []
        if diag_model.undersized_warning is not None:
            warnings.append(diag_model.undersized_warning)
        for note in extra_warnings:
            if note and note not in warnings:
                warnings.append(note)

        provenance = _build_context_provenance(
            index,
            results=results,
            default_decoder=default_decoder,
        )

        return ScreeningResponse(
            mode=mode,
            query_summary=query_summary,
            results=results,
            candidate_diagnostics=cand_diags,
            diagnostics=diag_model,
            target_basal_summaries=list(target_basal_summaries or []),
            warnings=warnings,
            provenance=provenance,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE,
        )

    def _get_local_controls_basal_stats(self, context_id: ContextId) -> GeneBasalStats | None:
        """Read local ``controls_sample.json`` if present (strictly zero network)."""
        if context_id in self._controls_basal_cache:
            return self._controls_basal_cache[context_id]

        candidates: list[Path] = []
        if self._controls_sample_path is not None:
            candidates.append(self._controls_sample_path)
        if self._assets_dir is not None:
            candidates.append(self._assets_dir / "controls_sample.json")
        candidates.append(default_assets_dir() / "controls_sample.json")

        dataset_name: Literal["tahoe", "k562"] = (
            "tahoe" if context_id == "tahoe_solid" else "k562"
        )
        stats: GeneBasalStats | None = None
        for candidate in candidates:
            if candidate.is_file():
                try:
                    ds = load_controls_sample(candidate, dataset_name)
                    stats = compute_gene_basal_stats(ds)
                    break
                except Exception:
                    stats = None
        self._controls_basal_cache[context_id] = stats
        return stats

    def _compute_target_basal_summaries(
        self,
        index: ContextIndex,
        targets: Sequence[tuple[str, TargetDirection]],
        *,
        modalities: Sequence[Modality] | None,
    ) -> tuple[list[TargetBasalSummary], list[str]]:
        """Compute Zero-GPU Mode C target LFC range and optional basal expression summaries."""
        meta = index.metadata
        m = index.n_perturbations
        if modalities is not None:
            mod_set = set(modalities)
            row_mask = np.fromiter(
                (mod in mod_set for mod in meta.modality), dtype=np.bool_, count=m
            )
            checked_rows = np.flatnonzero(row_mask)
        else:
            checked_rows = np.arange(m, dtype=np.int64)

        injected_map = self._basal_expr_by_gene.get(index.context_id)
        controls_stats: GeneBasalStats | None = None
        if injected_map is None:
            controls_stats = self._get_local_controls_basal_stats(index.context_id)

        summaries: list[TargetBasalSummary] = []
        warnings: list[str] = []

        for gene, desired_dir in targets:
            col = index.gene_to_col.get(gene)
            if col is None:
                continue

            if checked_rows.size > 0:
                lfc_vals = np.asarray(index.stage2_lfc[checked_rows, col], dtype=np.float64)
                n_checked = int(lfc_vals.size)
                n_neg = int(np.count_nonzero(lfc_vals < 0.0))
                n_pos = int(np.count_nonzero(lfc_vals > 0.0))
                lfc_min = float(np.min(lfc_vals))
                lfc_median = float(np.median(lfc_vals))
                lfc_max = float(np.max(lfc_vals))
            else:
                n_checked = 0
                n_neg = 0
                n_pos = 0
                lfc_min = 0.0
                lfc_median = 0.0
                lfc_max = 0.0

            basal_mean: float | None = None
            basal_frac: float | None = None
            source: BasalExprSource = "unavailable_in_v0.1_index"

            if injected_map is not None and gene in injected_map:
                basal_mean = max(0.0, float(injected_map[gene]))
                source = "injected"
            elif controls_stats is not None:
                gene_stats = controls_stats.get(gene)
                if gene_stats is not None:
                    basal_mean = max(0.0, float(gene_stats["mean_expr"]))
                    basal_frac = float(np.clip(gene_stats["expressed_frac"], 0.0, 1.0))
                    source = "controls_sample"

            warn_parts: list[str] = []
            if desired_dir == "down" and n_neg == 0:
                warn_parts.append(
                    f"Target {gene} has 0 negative Stage 2 LFC rows across {n_checked} "
                    f"catalog entries in {index.context_id} (LFC range [{lfc_min:.4f}, "
                    f"{lfc_max:.4f}]): likely zero or near-zero basal expression in control "
                    f"cells under the ExpressionDecoder non-negative soft-clamp."
                )
            elif desired_dir == "up" and n_pos == 0:
                warn_parts.append(
                    f"Target {gene} has 0 positive Stage 2 LFC rows across {n_checked} "
                    f"catalog entries in {index.context_id} (LFC range [{lfc_min:.4f}, "
                    f"{lfc_max:.4f}])."
                )
            if basal_mean is not None and basal_mean < BASAL_LOW_EXPR_THRESHOLD:
                warn_parts.append(
                    f"Low or absent basal expression for {gene} in {index.context_id} "
                    f"(basal_mean_expr={basal_mean:.4f} < {BASAL_LOW_EXPR_THRESHOLD:.2f}; "
                    f"S3C validated expression threshold)."
                )

            warn_text = " ".join(warn_parts) if warn_parts else None
            if warn_text is not None:
                warnings.append(warn_text)

            summaries.append(
                TargetBasalSummary(
                    gene=gene,
                    desired_direction=desired_dir,
                    basal_mean_expr=basal_mean,
                    basal_expressed_frac=basal_frac,
                    basal_expr_source=source,
                    n_catalog_rows_checked=n_checked,
                    n_negative_lfc_rows=n_neg,
                    n_positive_lfc_rows=n_pos,
                    lfc_min=lfc_min,
                    lfc_median=lfc_median,
                    lfc_max=lfc_max,
                    warning=warn_text,
                )
            )

        return summaries, warnings

    # ------------------------------------------------------------------
    # Tool 1: Mode A — search_phenocopies
    # ------------------------------------------------------------------

    def search_phenocopies(
        self,
        *,
        gene_symbol: str | None = None,
        perturbation_id: str | None = None,
        context_id: ContextId = "k562_aligned",
        direction: Direction = "mimic",
        top_k: int = 25,
        rank_metric: RankMetric = DEFAULT_RANK_METRIC,
        top_n: int = DEFAULT_TOP_N,
        strict_sign: bool = True,
        max_promiscuity: float | None = None,
        modalities: Sequence[Modality] | None = _DEFAULT_SCREEN_MODALITIES,
        clinical_phases: Sequence[str] | None = None,
        exclude_high_toxicity: bool = False,
        max_matched_genes: int = 50,
    ) -> ScreeningResponse:
        """Mode A: discover small-molecule phenocopies or antagonists of a CRISPR/drug query."""
        has_gene = gene_symbol is not None
        has_pid = perturbation_id is not None
        if has_gene == has_pid:
            raise ValueError(
                "Provide exactly one of 'gene_symbol' or 'perturbation_id' for search_phenocopies."
            )

        index, scorer = self._get_context(context_id)

        if gene_symbol is not None:
            cleaned_gene = gene_symbol.strip().upper()
            if not cleaned_gene:
                raise ValueError("gene_symbol must be a non-empty string")
            query_row = index.crispr_row(cleaned_gene)
            query_summary = (
                f"Mode A phenocopy search for CRISPR knockdown {cleaned_gene} "
                f"({direction}) in {index.context_id}"
            )
        else:
            assert perturbation_id is not None
            cleaned_pid = perturbation_id.strip()
            if not cleaned_pid:
                raise ValueError("perturbation_id must be a non-empty string")
            query_row = index.resolve(cleaned_pid)
            resolved_pid = index.metadata.perturbation_id[query_row]
            resolved_name = index.metadata.name[query_row]
            query_summary = (
                f"Mode A phenocopy search for {resolved_pid} ({resolved_name}, "
                f"{direction}) in {index.context_id}"
            )

        query = scorer.indexed_query(query_row)
        search_result = scorer.search(
            query,
            direction=direction,
            rank_metric=rank_metric,
            top_n=top_n,
            top_k=top_k,
            strict_sign=strict_sign,
            max_promiscuity=max_promiscuity,
            modalities=modalities,
            clinical_phases=clinical_phases,
            exclude_high_toxicity=exclude_high_toxicity,
            max_matched_genes=max_matched_genes,
        )

        return self._build_screening_response(
            mode="mode_a_phenocopy",
            query_summary=query_summary,
            index=index,
            search_result=search_result,
        )

    # ------------------------------------------------------------------
    # Tool 2: Mode B — reverse_disease_signature
    # ------------------------------------------------------------------

    def reverse_disease_signature(
        self,
        *,
        up_genes: Sequence[str] | None = None,
        down_genes: Sequence[str] | None = None,
        lfc_map: Mapping[str, float] | None = None,
        context_id: ContextId = "tahoe_solid",
        direction: Direction = "reverse",
        top_k: int = 25,
        rank_metric: RankMetric = DEFAULT_RANK_METRIC,
        top_n: int = DEFAULT_TOP_N,
        strict_sign: bool = True,
        max_promiscuity: float | None = None,
        modalities: Sequence[Modality] | None = _DEFAULT_SCREEN_MODALITIES,
        clinical_phases: Sequence[str] | None = None,
        exclude_high_toxicity: bool = False,
        max_matched_genes: int = 50,
    ) -> ScreeningResponse:
        """Mode B: screen compounds that reverse (or mimic) an external disease signature."""
        has_lfc = lfc_map is not None
        has_lists = (up_genes is not None) or (down_genes is not None)
        if has_lfc and has_lists:
            raise ValueError(
                "Provide either 'lfc_map' OR 'up_genes'/'down_genes', not both."
            )
        if not has_lfc and not has_lists:
            raise ValueError(
                "Provide either a non-empty 'lfc_map' or non-empty 'up_genes'/'down_genes'."
            )

        index, scorer = self._get_context(context_id)

        if lfc_map is not None:
            query = scorer.lfc_query(lfc_map)
            query_summary = (
                f"Mode B disease signature ({len(lfc_map)} LFC genes, {direction}) "
                f"in {index.context_id}"
            )
        else:
            up_list = list(up_genes or [])
            down_list = list(down_genes or [])
            if not up_list and not down_list:
                raise ValueError("At least one of 'up_genes' or 'down_genes' must be non-empty.")
            query = scorer.signature_query(up_list, down_list)
            query_summary = (
                f"Mode B disease signature ({len(up_list)} up, {len(down_list)} down, "
                f"{direction}) in {index.context_id}"
            )

        search_result = scorer.search(
            query,
            direction=direction,
            rank_metric=rank_metric,
            top_n=top_n,
            top_k=top_k,
            strict_sign=strict_sign,
            max_promiscuity=max_promiscuity,
            modalities=modalities,
            clinical_phases=clinical_phases,
            exclude_high_toxicity=exclude_high_toxicity,
            max_matched_genes=max_matched_genes,
        )

        extra_warnings: list[str] = []
        diag = search_result.diagnostics
        if diag.n_query_genes_input > 0 and diag.query_coverage < 0.5:
            extra_warnings.append(
                f"Low signature gene coverage in {index.context_id}: "
                f"{diag.n_query_genes_matched}/{diag.n_query_genes_input} "
                f"({diag.query_coverage:.1%}) input genes matched the context vocabulary."
            )
        if diag.conflicting_genes:
            extra_warnings.append(
                f"Excluded {len(diag.conflicting_genes)} conflicting gene(s) appearing in both "
                f"up_genes and down_genes."
            )

        return self._build_screening_response(
            mode="mode_b_reversal",
            query_summary=query_summary,
            index=index,
            search_result=search_result,
            extra_warnings=extra_warnings,
        )

    # ------------------------------------------------------------------
    # Tool 3: Mode C — find_target_modulators
    # ------------------------------------------------------------------

    def find_target_modulators(
        self,
        target_genes: Sequence[str] | Mapping[str, TargetDirection | int],
        *,
        direction: TargetDirection = "down",
        context_id: ContextId = "tahoe_solid",
        top_k: int = 25,
        strict_sign: bool = True,
        min_specificity: float | None = None,
        max_promiscuity: float | None = None,
        modalities: Sequence[Modality] | None = _DEFAULT_SCREEN_MODALITIES,
        clinical_phases: Sequence[str] | None = None,
        exclude_high_toxicity: bool = False,
    ) -> ScreeningResponse:
        """Mode C: find specific modulators of one or more target genes with basal summaries."""
        index, scorer = self._get_context(context_id)

        search_result = scorer.target_modulators(
            target_genes,
            direction=direction,
            top_k=top_k,
            strict_sign=strict_sign,
            min_specificity=min_specificity,
            max_promiscuity=max_promiscuity,
            modalities=modalities,
            clinical_phases=clinical_phases,
            exclude_high_toxicity=exclude_high_toxicity,
        )

        parsed_targets: list[tuple[str, TargetDirection]] = []
        if isinstance(target_genes, Mapping):
            for raw_gene, raw_dir in target_genes.items():
                sym = str(raw_gene).strip().upper()
                t_dir: TargetDirection = "up" if raw_dir in ("up", 1) else "down"
                parsed_targets.append((sym, t_dir))
            target_desc = ", ".join(f"{g}:{d}" for g, d in parsed_targets)
        else:
            for raw_gene in target_genes:
                parsed_targets.append((str(raw_gene).strip().upper(), direction))
            target_desc = f"{', '.join(g for g, _ in parsed_targets)} ({direction})"

        basal_summaries, basal_warnings = self._compute_target_basal_summaries(
            index,
            parsed_targets,
            modalities=modalities,
        )
        extra_warnings = list(basal_warnings)
        if search_result.diagnostics.targets_missing:
            missing_str = ", ".join(search_result.diagnostics.targets_missing)
            extra_warnings.append(
                f"Target gene(s) not present in {index.context_id} vocabulary: {missing_str}."
            )

        return self._build_screening_response(
            mode="mode_c_target_modulation",
            query_summary=f"Mode C target modulation for {target_desc} in {index.context_id}",
            index=index,
            search_result=search_result,
            target_basal_summaries=basal_summaries,
            extra_warnings=extra_warnings,
        )

    # ------------------------------------------------------------------
    # Tool 4: Forward simulation — simulate_perturbation
    # ------------------------------------------------------------------

    @staticmethod
    def _simulation_to_query_signature(
        sim_result: SimulationResult,
        index: ContextIndex,
        *,
        label: str,
    ) -> QuerySignature:
        """Convert ``SimulationResult`` directly into ``QuerySignature`` (Adjustment #2).

        Preserves continuous multi-repeat Stage 1 weights ``w_bar != 0.0`` mapped to
        ``index.gene_to_col`` (ascending ``col_idx``) and applies ``robust_zscore`` to
        ``float16 -> float64`` aligned Stage 2 LFCs for 1:1 parity with
        ``DualSpaceScorer.indexed_query(row)``.
        """
        gene_to_col = index.gene_to_col
        output_genes = sim_result.output_genes
        w_bar = sim_result.stage1_weights

        s1_pairs: list[tuple[int, float]] = []
        for out_idx, gene in enumerate(output_genes):
            col = gene_to_col.get(gene)
            if col is None:
                continue
            weight = float(w_bar[out_idx])
            if weight != 0.0:
                s1_pairs.append((col, weight))
        s1_pairs.sort(key=lambda item: item[0])

        if s1_pairs:
            s1_cols = np.asarray([col for col, _ in s1_pairs], dtype=np.int64)
            # Round-trip through stage1_ranks.npz persisted float32 -> float64 for bit-exact
            # 1:1 parity with ContextIndex.stage1_row(row) and DualSpaceScorer.indexed_query(row).
            s1_vals = np.asarray([val for _, val in s1_pairs], dtype=np.float32).astype(
                np.float64
            )
            nz = s1_vals != 0.0
            if not bool(np.all(nz)):
                s1_cols = s1_cols[nz]
                s1_vals = s1_vals[nz]
        else:
            s1_cols = np.empty(0, dtype=np.int64)
            s1_vals = np.empty(0, dtype=np.float64)

        pred = sim_result.prediction
        aligned_lfc = np.zeros(index.n_genes, dtype=np.float64)
        n_matched = 0
        missing_genes: list[str] = []
        for gene, lfc_val in zip(pred.genes, pred.predicted_lfc, strict=True):
            col = gene_to_col.get(gene)
            if col is not None:
                aligned_lfc[col] = float(lfc_val)
                n_matched += 1
            else:
                missing_genes.append(gene)

        full_lfc_f64 = np.asarray(aligned_lfc, dtype=np.float16).astype(np.float64)
        z_contract = index.manifest.get("stage2_zscore_contract")
        scorer_eps = (
            float(z_contract["eps"])
            if isinstance(z_contract, Mapping) and "eps" in z_contract
            else STAGE2_ZSCORE_EPS
        )
        z_vec = robust_zscore(full_lfc_f64, eps=scorer_eps)
        s2_cols = np.flatnonzero(z_vec != 0.0).astype(np.int64, copy=False)
        s2_vals = z_vec[s2_cols].astype(np.float64, copy=True)

        s1_cols.flags.writeable = False
        s1_vals.flags.writeable = False
        s2_cols.flags.writeable = False
        s2_vals.flags.writeable = False

        return QuerySignature(
            origin="external_lfc",
            stage1_cols=s1_cols,
            stage1_vals=s1_vals,
            stage2_cols=s2_cols,
            stage2_vals=s2_vals,
            exclude_row=None,
            n_input_genes=len(pred.genes),
            n_matched_genes=n_matched,
            missing_genes=tuple(missing_genes),
            conflicting_genes=(),
            label=label,
        )

    async def simulate_perturbation(
        self,
        spec: PerturbationSpec,
        *,
        n_repeats: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.95,
        sampling_top_k: int = 64,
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
        modalities: Sequence[Modality] | None = _DEFAULT_SCREEN_MODALITIES,
        clinical_phases: Sequence[str] | None = None,
        exclude_high_toxicity: bool = False,
    ) -> SimulationResponse:
        """Run Stage 1 + Stage 2 forward simulation with optional dual-space index search."""
        sampling = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=sampling_top_k,
            max_new_tokens=max_new_tokens,
            n_repeats=n_repeats,
            seed=seed,
        )
        backend = self._get_backend()

        # Resolve optional index metadata (Szalai calibration & index_version) if available.
        index_pair: tuple[ContextIndex, DualSpaceScorer] | None = None
        szalai_med: float | None = None
        szalai_scale: float | None = None
        index_version: str | None = None

        if search_index:
            index_pair = self._get_context(spec.context_id)
            szalai_med, szalai_scale = _extract_szalai_ref_from_manifest(index_pair[0].manifest)
            index_version = index_pair[0].index_version
        elif self._registry.is_local_complete(spec.context_id):
            try:
                manifest_path = self._registry.context_dir(spec.context_id) / "manifest.json"
                raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw_manifest, Mapping):
                    szalai_med, szalai_scale = _extract_szalai_ref_from_manifest(raw_manifest)
                    raw_ver = raw_manifest.get("index_version")
                    if isinstance(raw_ver, str) and raw_ver.strip():
                        index_version = raw_ver.strip()
            except Exception:
                pass

        # In pure Zero-GPU NullBackend mode without injected assets, raise the exact actionable
        # BackendUnavailableError instead of failing with a missing controls_sample.json error.
        if backend.backend_type == "null" and self._assets_provider is None:
            assets_root = (
                self._assets_dir if self._assets_dir is not None else default_assets_dir()
            )
            if not use_cache or not (assets_root / "controls_sample.json").is_file():
                await backend.generate_stage1("", sampling)

        if self._assets_provider is not None:
            assets = self._assets_provider(
                spec.context_id,
                spec.decoder_name,
                spec.modality,
                szalai_med,
                szalai_scale,
            )
        else:
            assets = load_simulation_assets(
                spec.context_id,
                spec.decoder_name,
                modality=spec.modality,
                assets_dir=self._assets_dir,
                offline=self.offline,
                n_control_cells=max(5, n_repeats),
                szalai_ref_median=szalai_med,
                szalai_ref_scale=szalai_scale,
                model_id=backend.model_id,
                model_revision=backend.model_revision,
            )

        simulator = ForwardSimulator(backend, cache=self._get_inference_cache())
        sim_result = await simulator.simulate(
            spec,
            assets,
            params=sampling,
            use_cache=use_cache,
            domain_status=domain_status,
            index_version=index_version,
        )

        warnings: list[str] = []
        pred = sim_result.prediction
        if pred.provenance.precision_warning is not None:
            warnings.append(pred.provenance.precision_warning)
        if pred.toxicity.is_pan_toxic_confounder:
            warnings.append(pred.toxicity.advisory_note)

        search_response: ScreeningResponse | None = None
        if search_index:
            assert index_pair is not None
            idx, scorer = index_pair
            label = (
                spec.drug_name
                or spec.gene_symbol
                or spec.treatment_name
                or f"simulated_{spec.modality}"
            )
            query = self._simulation_to_query_signature(sim_result, idx, label=label)
            search_res = scorer.search(
                query,
                direction=search_direction,
                rank_metric=rank_metric,
                top_n=top_n,
                top_k=top_k,
                strict_sign=strict_sign,
                max_promiscuity=max_promiscuity,
                modalities=modalities,
                clinical_phases=clinical_phases,
                exclude_high_toxicity=exclude_high_toxicity,
            )
            screen_mode: ScreeningMode = (
                "mode_a_phenocopy" if search_direction == "mimic" else "mode_b_reversal"
            )
            search_response = self._build_screening_response(
                mode=screen_mode,
                query_summary=(
                    f"Simulated {spec.modality} ({label}, {search_direction}) "
                    f"searched against {idx.context_id}"
                ),
                index=idx,
                search_result=search_res,
                default_decoder=spec.decoder_name,
            )
            for warn in search_response.warnings:
                if warn not in warnings:
                    warnings.append(warn)

        return SimulationResponse(
            prediction=pred,
            search_results=search_response,
            cache_hits=sim_result.cache_hits,
            cache_misses=sim_result.cache_misses,
            warnings=warnings,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE,
        )

    # ------------------------------------------------------------------
    # Tool 5: Biological explanation — explain_match
    # ------------------------------------------------------------------

    async def explain_match(
        self,
        *,
        candidate_id: str,
        context_id: ContextId = "tahoe_solid",
        gene_symbol: str | None = None,
        perturbation_id: str | None = None,
        up_genes: Sequence[str] | None = None,
        down_genes: Sequence[str] | None = None,
        lfc_map: Mapping[str, float] | None = None,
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
        """Explain a query-candidate match with leading-edge genes, Broad Hub, and enrichment."""
        if enrichment_provider not in ("enrichr", "gprofiler", "none"):
            raise ValueError(
                f"Unsupported enrichment_provider {enrichment_provider!r}; "
                "expected 'enrichr', 'gprofiler', or 'none'"
            )

        has_gene = gene_symbol is not None
        has_pid = perturbation_id is not None
        has_sig = (up_genes is not None) or (down_genes is not None)
        has_lfc = lfc_map is not None
        if sum((has_gene, has_pid, has_sig, has_lfc)) != 1:
            raise ValueError(
                "Provide exactly one query source for explain_match: "
                "'gene_symbol', 'perturbation_id', 'up_genes'/'down_genes', or 'lfc_map'."
            )

        index, scorer = self._get_context(context_id)
        cand_row = index.resolve(candidate_id)

        query_row_opt: int | None = None
        if gene_symbol is not None:
            cleaned_gene = gene_symbol.strip().upper()
            if not cleaned_gene:
                raise ValueError("gene_symbol must be a non-empty string")
            query_row_opt = index.crispr_row(cleaned_gene)
            query = scorer.indexed_query(query_row_opt)
            query_label = f"CRISPR:{cleaned_gene}"
            default_dir: Direction = "mimic"
        elif perturbation_id is not None:
            cleaned_pid = perturbation_id.strip()
            if not cleaned_pid:
                raise ValueError("perturbation_id must be a non-empty string")
            query_row_opt = index.resolve(cleaned_pid)
            query = scorer.indexed_query(query_row_opt)
            query_label = index.metadata.perturbation_id[query_row_opt]
            default_dir = "mimic"
        elif has_sig:
            up_list = list(up_genes or [])
            down_list = list(down_genes or [])
            if not up_list and not down_list:
                raise ValueError("At least one of 'up_genes' or 'down_genes' must be non-empty.")
            query = scorer.signature_query(up_list, down_list)
            query_label = f"signature({len(up_list)}up/{len(down_list)}down)"
            default_dir = "reverse"
        else:
            assert lfc_map is not None
            query = scorer.lfc_query(lfc_map)
            query_label = f"lfc_map({len(lfc_map)}genes)"
            default_dir = "reverse"

        # Adjustment #3: explicit self-pair guard.
        if query.exclude_row is not None and cand_row == query.exclude_row:
            raise ValueError(
                f"Cannot explain self-pair: candidate {candidate_id!r} resolves to the same "
                f"catalog row ({cand_row}) as query {query_label!r}."
            )

        eff_direction: Direction = direction if direction is not None else default_dir
        exclude_others = [r for r in range(index.n_perturbations) if r != cand_row]
        res = scorer.search(
            query,
            direction=eff_direction,
            rank_metric=rank_metric,
            top_n=top_n,
            top_k=1,
            strict_sign=False,
            modalities=None,
            clinical_phases=None,
            exclude_high_toxicity=False,
            exclude_rows=exclude_others,
            max_matched_genes=max_leading_edge,
        )
        if not res.candidates:
            raise RuntimeError(
                f"Failed to score candidate {candidate_id!r} (row {cand_row}) in {index.context_id}"
            )

        scored = res.candidates[0]
        match_result = to_match_result(index, scored)
        smiles_col, inchikey_col = self._get_chem_columns(index)
        cand_diag = self._to_candidate_diagnostic(scored, smiles_col, inchikey_col)

        meta = index.metadata
        broad_hub_metadata: dict[str, Any] = {
            "perturbation_id": meta.perturbation_id[cand_row],
            "name": meta.name[cand_row],
            "modality": meta.modality[cand_row],
            "smiles_canonical": smiles_col[cand_row],
            "inchikey": inchikey_col[cand_row],
            "concentration_um": meta.concentration_um[cand_row],
            "gene_target": meta.gene_target[cand_row],
            "moa": meta.moa[cand_row],
            "moa_list": list(meta.moa_list[cand_row]),
            "clinical_phase": meta.clinical_phase[cand_row],
            "inclusion_tier": meta.inclusion_tier[cand_row],
            "known_targets": list(meta.known_targets[cand_row]),
            "benchmark_alias": meta.benchmark_alias[cand_row],
            "merged_synonyms": list(meta.merged_synonyms[cand_row]),
            "decoder_used": meta.decoder_used[cand_row],
            "stage2_l2_norm": float(meta.stage2_l2_norm[cand_row]),
        }

        leading_edge_up = list(scored.matched_genes_up)
        leading_edge_down = list(scored.matched_genes_down)
        combined_genes = list(dict.fromkeys([*leading_edge_up, *leading_edge_down]))

        third_party_notice: str | None = None
        enrichment_dict: dict[str, Any] | None = None
        literature_dict: dict[str, Any] | None = None

        if enrichment_provider != "none":
            third_party_notice = THIRD_PARTY_PRIVACY_NOTICE
            if self.offline:
                norm_genes = tuple(sorted({g.strip().upper() for g in combined_genes if g.strip()}))
                libs = (
                    (enrichr_library,)
                    if enrichment_provider == "enrichr"
                    else DEFAULT_GPROFILER_SOURCES
                )
                enrichment_dict = EnrichmentResult(
                    provider=enrichment_provider,
                    status="offline",
                    query_genes=norm_genes,
                    library_or_sources=libs,
                    error_message="Offline mode active; external enrichment skipped.",
                ).to_dict()
            else:
                client = self._get_enrichment_client()
                if enrichment_provider == "enrichr":
                    enr = await client.enrichr(
                        combined_genes,
                        library=enrichr_library,
                        top_n=enrichment_top_n,
                    )
                else:
                    enr = await client.gprofiler(
                        combined_genes,
                        top_n=enrichment_top_n,
                    )
                enrichment_dict = enr.to_dict()

        if include_literature:
            third_party_notice = THIRD_PARTY_PRIVACY_NOTICE
            lit_terms: list[str] = [meta.name[cand_row]]
            if gene_symbol is not None:
                lit_terms.append(gene_symbol.strip().upper())
            elif query_row_opt is not None and meta.gene_target[query_row_opt] is not None:
                lit_terms.append(str(meta.gene_target[query_row_opt]).strip().upper())
            elif meta.known_targets[cand_row]:
                lit_terms.append(meta.known_targets[cand_row][0])
            dedup_terms: list[str] = []
            seen_folded: set[str] = set()
            for term in lit_terms:
                cleaned = term.strip()
                if cleaned and cleaned.casefold() not in seen_folded:
                    seen_folded.add(cleaned.casefold())
                    dedup_terms.append(cleaned)

            if self.offline:
                literature_dict = LiteratureResult(
                    provider="europe_pmc",
                    status="offline",
                    query_terms=tuple(dedup_terms),
                    query_string=_format_europe_pmc_query(dedup_terms),
                    error_message="Offline mode active; external literature lookup skipped.",
                ).to_dict()
            else:
                lit = await self._get_enrichment_client().europe_pmc(
                    dedup_terms,
                    page_size=literature_page_size,
                )
                literature_dict = lit.to_dict()

        return ExplainMatchResponse(
            context_id=index.context_id,
            query_label=query_label,
            candidate=match_result,
            candidate_diagnostic=cand_diag,
            leading_edge_up=leading_edge_up,
            leading_edge_down=leading_edge_down,
            aggravated_genes_up=list(scored.aggravated_genes_up),
            aggravated_genes_down=list(scored.aggravated_genes_down),
            broad_hub_metadata=broad_hub_metadata,
            enrichment=enrichment_dict,
            literature=literature_dict,
            toxicity_alert=match_result.toxicity_alert,
            provenance=match_result.provenance,
            third_party_privacy_notice=third_party_notice,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE,
        )

    # ------------------------------------------------------------------
    # Tool 6: HTML Report export — export_report (S4A <-> S4B boundary)
    # ------------------------------------------------------------------

    def export_report(
        self,
        payload: (
            ScreeningResponse
            | SimulationResponse
            | Sequence[MatchResult | Mapping[str, Any]]
            | Mapping[str, Any]
        ),
        output_path: str | Path,
        *,
        title: str = "PhenoCel Screening Report",
        explanation: ExplainMatchResponse | Mapping[str, Any] | None = None,
    ) -> ExportReportResponse:
        """Render a self-contained HTML report using injected renderer or S4B ``html_export``."""
        if not str(output_path).strip():
            raise ValueError("output_path must be a non-empty filesystem path")
        cleaned_title = title.strip()
        if not cleaned_title:
            raise ValueError("title must be a non-empty string")

        typed_payload = _parse_report_payload(payload)
        typed_explanation = _parse_optional_explanation(explanation)
        target_path = Path(output_path)

        renderer: ReportRenderer
        if self._report_renderer is not None:
            renderer = self._report_renderer
        else:
            try:
                html_mod = importlib.import_module("phenocel.reports.html_export")
                render_fn = html_mod.render_html_report
            except (ImportError, ModuleNotFoundError, AttributeError) as exc:
                raise NotImplementedError(
                    "HTML report exporter (phenocel.reports.html_export) is scheduled for "
                    "session S4B. Provide a custom report_renderer or wait for S4B."
                ) from exc
            renderer = cast(ReportRenderer, render_fn)

        written_path = Path(
            renderer(
                typed_payload,
                target_path,
                title=cleaned_title,
                explanation=typed_explanation,
            )
        )
        n_results, ctx_id, prov_summary, warnings = _summarize_report_payload(typed_payload)
        return ExportReportResponse(
            output_path=str(written_path),
            title=cleaned_title,
            n_results=n_results,
            context_id=ctx_id,
            provenance_summary=prov_summary,
            warnings=warnings,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE,
        )

    # ------------------------------------------------------------------
    # Read-Only MCP Resource Payloads
    # ------------------------------------------------------------------

    def get_indices_catalog(self) -> dict[str, Any]:
        """Build JSON-serializable catalog inventory for ``phenocel://indices/catalog``."""
        contexts_info: list[dict[str, Any]] = []
        for ctx_id in VALID_CONTEXT_IDS:
            ctx_dir = self._registry.context_dir(ctx_id)
            missing = list(self._registry.missing_files(ctx_id))
            complete = len(missing) == 0
            entry: dict[str, Any] = {
                "context_id": ctx_id,
                "cell_lineage": CONTEXT_LINEAGE_MAP[ctx_id],
                "local_complete": complete,
                "missing_files": missing,
                "context_dir": str(ctx_dir),
                "pinned_manifest_sha256": PINNED_MANIFEST_SHA256.get(
                    self._registry.version, {}
                ).get(ctx_id),
            }
            if complete:
                report = self._registry.verify(ctx_id, full=False)
                entry["integrity_sizes_ok"] = report.ok
                entry["integrity_mismatches"] = list(report.mismatches)
                try:
                    manifest = json.loads((ctx_dir / "manifest.json").read_text(encoding="utf-8"))
                    if isinstance(manifest, Mapping):
                        entry["n_perturbations"] = manifest.get("n_perturbations")
                        entry["n_drugs"] = manifest.get("n_drugs")
                        entry["n_crispr"] = manifest.get("n_crispr")
                        entry["n_genes"] = manifest.get("n_genes")
                        entry["concentration_um"] = manifest.get("concentration_um")
                        entry["n_repeats"] = manifest.get("n_repeats")
                        entry["decoders_used"] = manifest.get("decoders_used")
                        entry["quantization"] = manifest.get("quantization")
                        entry["model_id"] = manifest.get("model_id")
                        entry["model_revision"] = manifest.get("model_revision")
                except (OSError, json.JSONDecodeError):
                    entry["integrity_sizes_ok"] = False
            contexts_info.append(entry)

        return {
            "index_version": self._registry.version,
            "local_root": str(self._registry.root),
            "repo_id": self._registry.repo_id,
            "offline": self.offline,
            "contexts": contexts_info,
            "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
        }

    def get_context_metadata(self, context_id: str) -> dict[str, Any]:
        """Build compact technical metadata for ``phenocel://contexts/{context_id}/metadata``."""
        valid_ctx = _validate_context_id(context_id)
        try:
            index, _scorer = self._get_context(valid_ctx)
        except (IndexNotAvailableError, IndexIntegrityError):
            raise

        manifest = dict(index.manifest)
        gene_vocab_raw = manifest.pop("gene_vocab", None)
        gene_vocab_sample = (
            list(gene_vocab_raw[:10])
            if isinstance(gene_vocab_raw, list)
            else list(index.gene_vocab[:10])
        )
        return {
            "context_id": index.context_id,
            "index_version": index.index_version,
            "cell_lineage": manifest.get("cell_lineage", CONTEXT_LINEAGE_MAP[valid_ctx]),
            "model_id": manifest.get("model_id", "google/cellgemma-e4b"),
            "model_revision": manifest.get("model_revision"),
            "serving_engine": manifest.get("serving_engine"),
            "quantization": manifest.get("quantization", "bf16"),
            "concentration_um": manifest.get("concentration_um"),
            "n_repeats": manifest.get("n_repeats"),
            "umi_scale": manifest.get("umi_scale"),
            "decoders_used": manifest.get("decoders_used"),
            "n_perturbations": index.n_perturbations,
            "n_drugs": index.n_drugs,
            "n_crispr": index.n_crispr,
            "n_genes": index.n_genes,
            "background_n": index.background_n,
            "stage1_dtype": manifest.get("stage1_dtype"),
            "stage2_dtype": manifest.get("stage2_dtype"),
            "stage2_zscore_contract": manifest.get("stage2_zscore_contract"),
            "szalai_panel": manifest.get("szalai_panel"),
            "null_config": manifest.get("null_config"),
            "created_at_utc": manifest.get("created_at_utc"),
            "gene_vocab_sample": gene_vocab_sample,
            "gene_vocab_omitted_for_context_budget": True,
            "guardrail_thresholds": {
                "default_rank_metric": DEFAULT_RANK_METRIC,
                "default_top_n": DEFAULT_TOP_N,
                "stress_alert_z": STRESS_ALERT_Z,
                "stress_high_z": STRESS_HIGH_Z,
                "promiscuity_alert_threshold": PROMISCUITY_ALERT_THRESHOLD,
                "basal_low_expr_threshold": BASAL_LOW_EXPR_THRESHOLD,
            },
            "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
        }


__all__ = [
    "AssetsProvider",
    "BASAL_LOW_EXPR_THRESHOLD",
    "ENV_HF_HUB_OFFLINE",
    "ENV_OFFLINE",
    "PhenoCelService",
    "ReportRenderer",
]
