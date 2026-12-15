"""Ergonomic Zero-PyTorch Python SDK for PhenoCel v0.2 (Experimental-First).

DAG & Lazy-Import Invariants:
- Top-level imports are restricted to Python stdlib, ``numpy``, ``pyarrow``,
  ``pydantic``, and core v0.2 libraries (``schemas``, ``ids``, ``packs``, ``io``,
  ``functional``, ``scoring``).
- ``phenocel.reports``, ``phenocel.enrichment``, ``phenocel.predictors``, and
  optional ``pandas`` are imported strictly lazily inside methods so importing
  ``phenocel`` or ``phenocel.sdk`` never pulls HTML exporters, HTTP clients,
  ``fastmcp``, ``typer``, ``torch``, ``transformers``, ``duckdb``, ``scanpy``,
  ``anndata``, ``pandas``, or ``h5py``.
- ``phenocel.sdk`` NEVER imports ``fastmcp``, ``typer``, or ``phenocel.mcp``.
"""

from __future__ import annotations

import asyncio
import json
import math
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import pyarrow as pa
from pydantic import PrivateAttr

from phenocel.functional import make_pathway_activity_hook
from phenocel.ids import IdBridge, get_default_id_bridge
from phenocel.io import (
    DEFormat,
    LoadedDETable,
    LoadedH5AD,
    LoadedSignature,
    load_de_table,
    load_h5ad,
    load_signature_from_table,
)
from phenocel.packs import (
    CellLineStatsLayer,
    LincsAccession,
    LincsImportConfig,
    LoadedPack,
    PackBuilder,
    PackBuildResult,
    PackNotAvailableError,
    PackPerturbationInput,
    PackRegistry,
    PackStore,
    ViabilityRowInput,
    import_lincs_from_geo,
    import_lincs_from_local_files,
)
from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE_V2,
    DomainStatus,
    EvidenceTier,
    ExplainMatchResponseV2,
    ExportReportResponseV2,
    IdMappingReport,
    IndicationContext,
    LicenseTier,
    Modality,
    PackListResponse,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QueryConfidence,
    ScreeningMode,
    ScreeningResponseV2,
    SimulationSummaryResponse,
)
from phenocel.scoring import (
    DEFAULT_MODE_C_DELTA_MIN,
    CollapseBy,
    PackScorerV2,
    RankMetricV2,
    Stage1SignGuard,
    make_null_builder_hook,
    make_szalai_hook,
)

if TYPE_CHECKING:
    from phenocel.enrichment import EnrichmentClient
    from phenocel.packs import NullBuilderHook, PathwayActivityHook, SzalaiHook
    from phenocel.predictors import PerturbationPredictor, PredictorRegistry

_DEFAULT_MODE_C_MODALITIES: tuple[Modality, ...] = ("small_molecule",)

_VALID_ENRICHMENT_PROVIDERS: frozenset[str] = frozenset(
    {"offline", "enrichr", "gprofiler", "none"}
)


def _check_no_running_loop(method_name: str, async_alt: str) -> None:
    """Raise a clear RuntimeError if called synchronously inside a running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"{method_name} cannot be called from an active event loop; "
        f"use `await {async_alt}` instead."
    )


def _to_dataframe_from_arrow(
    table: pa.Table,
    *,
    backend: Literal["pandas", "pyarrow"] = "pandas",
) -> Any:
    if backend == "pyarrow":
        return table
    if backend != "pandas":
        raise ValueError(f"Unsupported backend {backend!r}; expected 'pandas' or 'pyarrow'")
    try:
        import importlib

        importlib.import_module("pandas")
    except ImportError as exc:
        raise ImportError(
            "pandas is an optional dependency; install it with `pip install pandas` "
            "or call `.to_arrow()`."
        ) from exc
    return table.to_pandas()


def screening_to_arrow(resp: ScreeningResponseV2) -> pa.Table:
    """Flatten ``ScreeningResponseV2.results`` into a Tara-pure ``pyarrow.Table``.

    Unmeasured / ``None`` fields (viability, consensus, ``fdr_bh``, ``dose_um``,
    ``promiscuity_score``, ``target_specificity_score``) are preserved strictly as
    Arrow nulls and NEVER imputed to ``0.0``.
    """
    rows = resp.results
    prov = resp.provenance
    n = len(rows)

    return pa.table(
        {
            "rank": pa.array(list(range(1, n + 1)), type=pa.int32()),
            "perturbation_id": pa.array([r.perturbation_id for r in rows], type=pa.string()),
            "name": pa.array([r.name for r in rows], type=pa.string()),
            "modality": pa.array([r.modality for r in rows], type=pa.string()),
            "evidence_tier": pa.array([r.evidence_tier for r in rows], type=pa.string()),
            "dose_um": pa.array([r.dose_um for r in rows], type=pa.float64()),
            "tau_score": pa.array([r.tau_score for r in rows], type=pa.float64()),
            "raw_score": pa.array([r.raw_score for r in rows], type=pa.float64()),
            "fdr_bh": pa.array([r.fdr_bh for r in rows], type=pa.float64()),
            "promiscuity_score": pa.array([r.promiscuity_score for r in rows], type=pa.float64()),
            "target_specificity_score": pa.array(
                [r.target_specificity_score for r in rows], type=pa.float64()
            ),
            "n_lines_measured": pa.array(
                [r.consensus.n_lines_measured if r.consensus is not None else None for r in rows],
                type=pa.int32(),
            ),
            "n_lines_supporting": pa.array(
                [r.consensus.n_lines_supporting if r.consensus is not None else None for r in rows],
                type=pa.int32(),
            ),
            "support_fraction": pa.array(
                [r.consensus.support_fraction if r.consensus is not None else None for r in rows],
                type=pa.float64(),
            ),
            "sign_agreement": pa.array(
                [r.consensus.sign_agreement if r.consensus is not None else None for r in rows],
                type=pa.float64(),
            ),
            "organ_scope": pa.array(
                [r.consensus.organ_scope if r.consensus is not None else None for r in rows],
                type=pa.string(),
            ),
            "viability_status": pa.array(
                [r.viability.viability_status for r in rows], type=pa.string()
            ),
            "viability_source": pa.array(
                [r.viability.experimental_source for r in rows], type=pa.string()
            ),
            "viability_score": pa.array(
                [r.viability.viability_score for r in rows], type=pa.float64()
            ),
            "selectivity_index": pa.array(
                [r.viability.selectivity_index for r in rows], type=pa.float64()
            ),
            "szalai_acute_stress_z": pa.array(
                [r.viability.szalai_acute_stress_z for r in rows], type=pa.float64()
            ),
            "szalai_prolif_arrest_z": pa.array(
                [r.viability.szalai_prolif_arrest_z for r in rows], type=pa.float64()
            ),
            "viability_severity": pa.array(
                [r.viability.severity for r in rows], type=pa.string()
            ),
            "scaffold_cluster_id": pa.array(
                [r.scaffold_cluster_id for r in rows], type=pa.string()
            ),
            "cluster_size": pa.array([r.cluster_size for r in rows], type=pa.int32()),
            "moa": pa.array([r.moa for r in rows], type=pa.string()),
            "clinical_phase": pa.array([r.clinical_phase for r in rows], type=pa.string()),
            "known_targets": pa.array(
                [list(r.known_targets) for r in rows], type=pa.list_(pa.string())
            ),
            "smiles_canonical": pa.array([r.smiles_canonical for r in rows], type=pa.string()),
            "inchikey": pa.array([r.inchikey for r in rows], type=pa.string()),
            "n_genes_measured": pa.array([r.n_genes_measured for r in rows], type=pa.int32()),
            "matched_genes_up": pa.array(
                [list(r.matched_genes_up) for r in rows], type=pa.list_(pa.string())
            ),
            "matched_genes_down": pa.array(
                [list(r.matched_genes_down) for r in rows], type=pa.list_(pa.string())
            ),
            "aggravated_genes_up": pa.array(
                [list(r.aggravated_genes_up) for r in rows], type=pa.list_(pa.string())
            ),
            "aggravated_genes_down": pa.array(
                [list(r.aggravated_genes_down) for r in rows], type=pa.list_(pa.string())
            ),
            "pack_id": pa.array([prov.pack_id] * n, type=pa.string()),
            "pack_version": pa.array([prov.pack_version] * n, type=pa.string()),
            "license_tier": pa.array([prov.license_tier] * n, type=pa.string()),
        }
    )


def screening_to_dataframe(
    resp: ScreeningResponseV2,
    *,
    backend: Literal["pandas", "pyarrow"] = "pandas",
) -> Any:
    """Export ``ScreeningResponseV2`` to a pandas DataFrame (lazy) or PyArrow Table."""
    return _to_dataframe_from_arrow(screening_to_arrow(resp), backend=backend)


@dataclass(frozen=True)
class _QueryContext:
    """Lightweight serializable query context for ``explain()`` (ZERO ``LoadedPack``/mmap refs)."""

    mode: ScreeningMode
    pack_id: str
    pack_version: str | None
    direction: Literal["mimic", "reverse"] | None
    target_direction: Literal["up", "down"]
    rank_metric: RankMetricV2
    use_multiline_consensus: bool
    use_pathway_space: bool
    top_n: int | None
    cell_lines: tuple[str, ...] | None
    organ_scope: str | None
    indication_context: IndicationContext
    allow_non_commercial: bool
    perturbation_id: str | None = None
    gene_symbol: str | None = None
    up_genes: tuple[str, ...] | None = None
    down_genes: tuple[str, ...] | None = None
    lfc_map: dict[str, float] | None = None
    target_genes: tuple[str, ...] | dict[str, Literal["up", "down"]] | None = None
    delta_min: float = DEFAULT_MODE_C_DELTA_MIN
    stage1_sign_guard: Stage1SignGuard = "no_contradiction"
    query_label: str | None = None


class ScreeningResultV2(ScreeningResponseV2):
    """Ergonomic ``ScreeningResponseV2`` subclass with Arrow/DataFrame export & query context."""

    _query_context: _QueryContext | None = PrivateAttr(default=None)

    def to_arrow(self) -> pa.Table:
        """Flatten ranked results into a Tara-pure ``pyarrow.Table``."""
        return screening_to_arrow(self)

    def to_dataframe(self, *, backend: Literal["pandas", "pyarrow"] = "pandas") -> Any:
        """Export ranked results to a pandas DataFrame (lazy) or ``pyarrow.Table``."""
        return screening_to_dataframe(self, backend=backend)


class PackListResult(PackListResponse):
    """Ergonomic ``PackListResponse`` subclass with Arrow/DataFrame export."""

    def to_arrow(self) -> pa.Table:
        """Flatten pack inventory entries into a ``pyarrow.Table`` preserving nulls."""
        rows = self.packs
        return pa.table(
            {
                "pack_id": pa.array([p.pack_id for p in rows], type=pa.string()),
                "version": pa.array([p.version for p in rows], type=pa.string()),
                "evidence_tier": pa.array([p.evidence_tier for p in rows], type=pa.string()),
                "license_tier": pa.array([p.license_tier for p in rows], type=pa.string()),
                "upstream_license": pa.array([p.upstream_license for p in rows], type=pa.string()),
                "attribution": pa.array([p.attribution for p in rows], type=pa.string()),
                "n_perturbations": pa.array([p.n_perturbations for p in rows], type=pa.int32()),
                "n_genes": pa.array([p.n_genes for p in rows], type=pa.int32()),
                "cell_lines": pa.array(
                    [list(p.cell_lines) for p in rows], type=pa.list_(pa.string())
                ),
                "doses_um": pa.array([list(p.doses_um) for p in rows], type=pa.list_(pa.float64())),
                "layers_available": pa.array(
                    [list(p.layers_available) for p in rows], type=pa.list_(pa.string())
                ),
                "installed_locally": pa.array([p.installed_locally for p in rows], type=pa.bool_()),
                "disk_mb": pa.array([p.disk_mb for p in rows], type=pa.float64()),
                "manifest_sha256": pa.array([p.manifest_sha256 for p in rows], type=pa.string()),
            }
        )

    def to_dataframe(self, *, backend: Literal["pandas", "pyarrow"] = "pandas") -> Any:
        """Export pack inventory to a pandas DataFrame (lazy) or ``pyarrow.Table``."""
        return _to_dataframe_from_arrow(self.to_arrow(), backend=backend)


def _wrap_screening_result(
    resp: ScreeningResponseV2,
    ctx: _QueryContext | None,
) -> ScreeningResultV2:
    wrapped = ScreeningResultV2.model_construct(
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
        artifact_id=resp.artifact_id,
        warnings=resp.warnings,
        provenance=resp.provenance,
        research_use_only_notice=resp.research_use_only_notice,
    )
    wrapped._query_context = ctx
    return wrapped


def _load_json_signature(
    path: Path,
) -> tuple[list[str] | None, list[str] | None, dict[str, float] | None]:
    raw_text = path.read_text(encoding="utf-8")
    try:
        data: Any = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON signature file {path}: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError(f"JSON signature file {path} must contain a non-empty JSON object")

    if "lfc_map" in data:
        raw_map = data["lfc_map"]
        if not isinstance(raw_map, dict) or not raw_map:
            raise ValueError("'lfc_map' in signature JSON must be a non-empty object")
        return None, None, _validate_lfc_mapping(raw_map, source=str(path))

    if "up_genes" in data or "down_genes" in data:
        raw_up = data.get("up_genes", [])
        raw_down = data.get("down_genes", [])
        if not isinstance(raw_up, list) or not isinstance(raw_down, list):
            raise ValueError("'up_genes' and 'down_genes' in signature JSON must be lists")
        up_list = [str(g).strip().upper() for g in raw_up if str(g).strip()]
        down_list = [str(g).strip().upper() for g in raw_down if str(g).strip()]
        if not up_list and not down_list:
            raise ValueError("Signature JSON has empty 'up_genes' and 'down_genes'")
        return up_list, down_list, None

    return None, None, _validate_lfc_mapping(data, source=str(path))


def _validate_lfc_mapping(raw: Mapping[str, Any], *, source: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw_k, raw_v in raw.items():
        gene = str(raw_k).strip().upper()
        if not gene:
            raise ValueError(f"Blank gene key in {source}")
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise ValueError(f"Non-numeric LFC value for {raw_k!r} in {source}: {raw_v!r}")
        fval = float(raw_v)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite LFC value for {raw_k!r} in {source}: {raw_v!r}")
        out[gene] = fval
    if not out:
        raise ValueError(f"Empty LFC mapping from {source}")
    return out


def _extract_row_lfc_map(pack: LoadedPack, row_idx: int) -> dict[str, float]:
    """Extract finite measured ``{HGNC: lfc}`` from ``pack.gene_de_row(row_idx)`` (Tara-pure)."""
    vals, mask = pack.gene_de_row(row_idx)
    genes = pack.gene_metadata.hgnc_symbol
    out: dict[str, float] = {}
    for j in range(pack.n_genes):
        if bool(mask[j]):
            v = float(vals[j])
            if math.isfinite(v):
                out[genes[j]] = v
    return out


def _find_crispr_row_in_pack(pack: LoadedPack, gene_symbol: str) -> int:
    target = gene_symbol.strip().upper()
    if not target:
        raise ValueError("gene_symbol must be non-blank")
    meta = pack.metadata
    for idx in range(pack.n_perturbations):
        if meta.modality[idx] == "crispr_knockdown" and meta.name[idx].strip().upper() == target:
            return idx
    suffix = f"_{target}"
    for idx in range(pack.n_perturbations):
        if meta.modality[idx] != "crispr_knockdown":
            continue
        pid_u = meta.perturbation_id[idx].strip().upper()
        if pid_u == target or pid_u.endswith(suffix):
            return idx
    for idx in range(pack.n_perturbations):
        if meta.modality[idx] != "crispr_knockdown":
            continue
        if any(str(t).strip().upper() == target for t in meta.known_targets[idx]):
            return idx
    raise KeyError(
        f"CRISPR knockdown for gene {gene_symbol!r} not found in pack "
        f"'{pack.pack_id}/{pack.version}'"
    )


def _build_compound_metadata(pack: LoadedPack, row_idx: int) -> dict[str, Any]:
    meta = pack.metadata
    prom = float(meta.promiscuity_score[row_idx])
    acute = float(meta.szalai_acute_stress_z[row_idx])
    prolif = float(meta.szalai_prolif_arrest_z[row_idx])
    l2_norm = float(meta.l2_offtarget_norm[row_idx])
    return {
        "perturbation_id": meta.perturbation_id[row_idx],
        "name": meta.name[row_idx],
        "modality": meta.modality[row_idx],
        "dose_um": meta.dose_um[row_idx],
        "cell_line_scope": meta.cell_line_scope[row_idx],
        "smiles_canonical": meta.smiles_canonical[row_idx],
        "inchikey": meta.inchikey[row_idx],
        "murcko_scaffold": meta.murcko_scaffold[row_idx],
        "scaffold_cluster_id": meta.scaffold_cluster_id[row_idx],
        "moa": meta.moa[row_idx],
        "clinical_phase": meta.clinical_phase[row_idx],
        "known_targets": list(meta.known_targets[row_idx]),
        "metadata_source": meta.metadata_source[row_idx],
        "n_genes_measured": int(meta.n_genes_measured[row_idx]),
        "n_lines_measured": int(meta.n_lines_measured[row_idx]),
        "promiscuity_score": prom if math.isfinite(prom) else None,
        "szalai_acute_stress_z": acute if math.isfinite(acute) else None,
        "szalai_prolif_arrest_z": prolif if math.isfinite(prolif) else None,
        "l2_offtarget_norm": l2_norm if math.isfinite(l2_norm) else None,
    }


def _validate_provider_local(provider: str) -> Literal["offline", "enrichr", "gprofiler", "none"]:
    cleaned = provider.strip().lower()
    if cleaned not in _VALID_ENRICHMENT_PROVIDERS:
        raise ValueError(
            f"Unsupported enrichment_provider {provider!r}; expected one of "
            f"{sorted(_VALID_ENRICHMENT_PROVIDERS)}"
        )
    return cast(Literal["offline", "enrichr", "gprofiler", "none"], cleaned)


class PhenoCel:
    """High-level Zero-PyTorch Python SDK for PhenoCel v0.2 Pack screening & simulation."""

    def __init__(
        self,
        *,
        pack_root: str | Path | None = None,
        repo_id: str | None = None,
        offline: bool | None = None,
        token: str | None = None,
        allow_non_commercial: bool = False,
        max_cached_packs: int = 4,
        max_memory_mb: float | None = 512.0,
        legacy_v01_root: str | Path | None = None,
        id_bridge: IdBridge | None = None,
        scorer: PackScorerV2 | None = None,
        predictor_registry: PredictorRegistry | None = None,
        enrichment_client: EnrichmentClient | None = None,
    ) -> None:
        self._registry: PackRegistry = PackRegistry(
            root=pack_root,
            repo_id=repo_id,
            offline=offline,
            token=token,
            legacy_v01_root=legacy_v01_root,
        )
        self._store: PackStore = PackStore(
            registry=self._registry,
            max_entries=max_cached_packs,
            max_memory_mb=max_memory_mb,
        )
        self._allow_non_commercial: bool = bool(allow_non_commercial)
        self._id_bridge: IdBridge | None = id_bridge
        self._scorer: PackScorerV2 = scorer if scorer is not None else PackScorerV2()
        self._predictor_registry: PredictorRegistry | None = predictor_registry
        self._enrichment_client: EnrichmentClient | None = enrichment_client
        self._owns_enrichment_client: bool = enrichment_client is None

    @property
    def registry(self) -> PackRegistry:
        """Underlying ``PackRegistry``."""
        return self._registry

    @property
    def store(self) -> PackStore:
        """Underlying bounded-LRU ``PackStore``."""
        return self._store

    @property
    def scorer(self) -> PackScorerV2:
        """Underlying ``PackScorerV2``."""
        return self._scorer

    @property
    def allow_non_commercial(self) -> bool:
        """Default opt-in flag for ``academic_nc`` packs and predictors."""
        return self._allow_non_commercial

    def _effective_nc(self, allow_non_commercial: bool | None) -> bool:
        return (
            self._allow_non_commercial
            if allow_non_commercial is None
            else bool(allow_non_commercial)
        )

    def _get_id_bridge(self) -> IdBridge:
        if self._id_bridge is None:
            self._id_bridge = get_default_id_bridge()
        return self._id_bridge

    def _get_predictor_registry(self) -> PredictorRegistry:
        if self._predictor_registry is None:
            from phenocel.predictors import create_default_predictor_registry

            self._predictor_registry = create_default_predictor_registry()
        return self._predictor_registry

    def _get_enrichment_client(self) -> EnrichmentClient:
        if self._enrichment_client is None:
            from phenocel.enrichment import EnrichmentClient as _EnrichmentClient

            self._enrichment_client = _EnrichmentClient(offline=self._registry.offline)
            self._owns_enrichment_client = True
        return self._enrichment_client

    def _load_pack(
        self,
        pack_id: str,
        *,
        version: str | None = None,
        allow_non_commercial: bool | None = None,
        verify_sha256: bool = False,
    ) -> LoadedPack:
        return self._store.load(
            pack_id,
            version=version,
            allow_non_commercial=self._effective_nc(allow_non_commercial),
            verify_sha256=verify_sha256,
        )

    def close(self) -> None:
        """Close all memory-mapped Pack handles immediately (Windows-safe)."""
        self._store.close_all()

    async def aclose(self) -> None:
        """Close all memory-mapped Pack handles and any owned async enrichment client."""
        self.close()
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

    # ------------------------------------------------------------------
    # Pack Inventory, Pull, Inspect, Build & LINCS Local Import
    # ------------------------------------------------------------------

    def list_packs(
        self,
        *,
        allow_non_commercial: bool | None = None,
        include_local_imports: bool = True,
        include_remote: bool = True,
        include_v01: bool = False,
        evidence_tiers: Sequence[EvidenceTier] | None = None,
        license_tiers: Sequence[LicenseTier] | None = None,
    ) -> PackListResult:
        """List available local and remote packs honoring the 3-tier license policy."""
        resp = self._registry.list_packs(
            allow_non_commercial=self._effective_nc(allow_non_commercial),
            include_local_imports=include_local_imports,
            include_remote=include_remote,
            include_v01=include_v01,
            evidence_tiers=evidence_tiers,
            license_tiers=license_tiers,
        )
        return PackListResult.model_construct(
            packs=resp.packs,
            allow_non_commercial=resp.allow_non_commercial,
            research_use_only_notice=resp.research_use_only_notice,
        )

    def pull_pack(
        self,
        pack_id: str,
        *,
        version: str | None = None,
        allow_non_commercial: bool | None = None,
        verify_sha256: bool = True,
    ) -> Path:
        """Ensure a Pack v2 is present locally and integrity-verified."""
        return self._registry.ensure_local(
            pack_id,
            version=version,
            allow_non_commercial=self._effective_nc(allow_non_commercial),
            verify_sha256=verify_sha256,
        )

    def inspect_pack(
        self,
        pack_id: str,
        *,
        version: str | None = None,
        allow_non_commercial: bool | None = None,
        verify_sha256: bool = False,
    ) -> dict[str, Any]:
        """Inspect pack metadata, coverage, licensing, layers, and memory footprint."""
        eff_nc = self._effective_nc(allow_non_commercial)
        pack_dir = self._registry.ensure_local(
            pack_id,
            version=version,
            allow_non_commercial=eff_nc,
            verify_sha256=verify_sha256,
        )
        loaded = self._store.open_dir(
            pack_dir,
            verify_sha256=False,
            allow_non_commercial=eff_nc,
        )
        return {
            "pack_id": loaded.pack_id,
            "version": loaded.version,
            "format_version": loaded.format_version,
            "pack_dir": str(pack_dir),
            "evidence_tier": loaded.evidence_tier,
            "license_tier": loaded.license_tier,
            "upstream_license": loaded.upstream_license,
            "attribution": loaded.attribution,
            "n_perturbations": loaded.n_perturbations,
            "n_genes": loaded.n_genes,
            "cell_lines": list(loaded.cell_lines),
            "doses_um": list(loaded.doses_um),
            "layers_available": list(loaded.layers_available),
            "gene_de_dtype": str(loaded.gene_de.dtype),
            "memory_footprint_bytes": loaded.memory_footprint_bytes(),
            "sha256_verified": bool(verify_sha256),
        }

    def build_pack(
        self,
        source: str | Path | LoadedDETable | LoadedH5AD,
        *,
        pack_id: str,
        version: str = "0.1.0",
        output_dir: str | Path | None = None,
        evidence_tier: EvidenceTier = "experimental_direct",
        license_tier: LicenseTier = "commercial_safe",
        upstream_license: str = "Proprietary/Local",
        attribution: str = "Local laboratory build",
        perturbations: Sequence[PackPerturbationInput] | None = None,
        default_modality: Modality = "small_molecule",
        gene_de_dtype: Literal["float16", "float32"] = "float16",
        cell_lines: Sequence[str] | None = None,
        doses_um: Sequence[float] | None = None,
        compute_hooks: bool = True,
        format: DEFormat | Literal["auto"] = "auto",
        layer: str | None = None,
        obs_col: str | None = None,
        var_col: str | None = None,
        basal_mean: Any | None = None,
        basal_expressed_frac: Any | None = None,
        basal_measured_mask: Any | None = None,
        cell_line_stats: CellLineStatsLayer | None = None,
        viability_rows: Sequence[ViabilityRowInput] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> PackBuildResult:
        """Build a local Pack v2 from a DE table, ``.h5ad`` file, or preloaded IO container."""
        bridge = self._get_id_bridge()
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else self._registry.pack_dir(pack_id, version)
        )

        loaded_h5ad: LoadedH5AD | None = None
        loaded_table: LoadedDETable | None = None
        if isinstance(source, LoadedH5AD):
            loaded_h5ad = source
        elif isinstance(source, LoadedDETable):
            loaded_table = source
        elif isinstance(source, (str, Path)):
            src_path = Path(source)
            if src_path.suffix.lower() == ".h5ad":
                loaded_h5ad = load_h5ad(
                    src_path,
                    layer=layer,
                    obs_col=obs_col,
                    var_col=var_col,
                    bridge=bridge,
                )
            else:
                loaded_table = load_de_table(
                    src_path,
                    format=format,
                    bridge=bridge,
                )
        else:
            raise TypeError(
                "source must be a filesystem path, LoadedDETable, or LoadedH5AD "
                f"(got {type(source).__name__})"
            )

        szalai_hook: SzalaiHook | None = (
            cast("SzalaiHook", make_szalai_hook()) if compute_hooks else None
        )
        pathway_hook: PathwayActivityHook | None = (
            cast("PathwayActivityHook", make_pathway_activity_hook()) if compute_hooks else None
        )
        builder = PackBuilder(id_bridge=bridge)

        if loaded_h5ad is not None:
            null_hook: NullBuilderHook | None = (
                cast("NullBuilderHook", make_null_builder_hook(genes=loaded_h5ad.var_genes))
                if compute_hooks
                else None
            )
            return builder.build_from_h5ad(
                loaded_h5ad,
                pack_id=pack_id,
                version=version,
                output_dir=target_dir,
                evidence_tier=evidence_tier,
                license_tier=license_tier,
                upstream_license=upstream_license,
                attribution=attribution,
                perturbations=perturbations,
                default_modality=default_modality,
                gene_de_dtype=gene_de_dtype,
                cell_lines=cell_lines,
                doses_um=doses_um,
                basal_mean=basal_mean,
                basal_expressed_frac=basal_expressed_frac,
                basal_measured_mask=basal_measured_mask,
                cell_line_stats=cell_line_stats,
                viability_rows=viability_rows,
                szalai_hook=szalai_hook,
                null_builder_hook=null_hook,
                pathway_activity_hook=pathway_hook,
                extra_metadata=extra_metadata,
                overwrite=overwrite,
            )

        assert loaded_table is not None
        null_hook = (
            cast("NullBuilderHook", make_null_builder_hook(genes=loaded_table.genes))
            if compute_hooks
            else None
        )
        return builder.build_from_de_table(
            loaded_table,
            pack_id=pack_id,
            version=version,
            output_dir=target_dir,
            evidence_tier=evidence_tier,
            license_tier=license_tier,
            upstream_license=upstream_license,
            attribution=attribution,
            perturbations=perturbations,
            default_modality=default_modality,
            gene_de_dtype=gene_de_dtype,
            cell_lines=cell_lines,
            doses_um=doses_um,
            basal_mean=basal_mean,
            basal_expressed_frac=basal_expressed_frac,
            basal_measured_mask=basal_measured_mask,
            cell_line_stats=cell_line_stats,
            viability_rows=viability_rows,
            szalai_hook=szalai_hook,
            null_builder_hook=null_hook,
            pathway_activity_hook=pathway_hook,
            extra_metadata=extra_metadata,
            overwrite=overwrite,
        )

    def import_lincs(
        self,
        *,
        output_dir: str | Path | None = None,
        matrix_path: str | Path | None = None,
        gene_info_path: str | Path | None = None,
        sig_info_path: str | Path | None = None,
        pert_info_path: str | Path | None = None,
        accession: LincsAccession = "GSE92742",
        staging_dir: str | Path | None = None,
        config: LincsImportConfig | None = None,
        pack_id: str = "lincs_l1000_local",
        version: str = "0.1.0",
        overwrite: bool = False,
    ) -> PackBuildResult:
        """Import LINCS L1000 Level 5 into a local ``local_import_only`` Pack v2."""
        cfg = (
            config
            if config is not None
            else LincsImportConfig(
                accession=accession,
                pack_id=pack_id,
                version=version,
                overwrite=overwrite,
            )
        )
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else self._registry.pack_dir(cfg.pack_id, cfg.version)
        )
        bridge = self._get_id_bridge()

        if matrix_path is not None:
            if gene_info_path is None or sig_info_path is None:
                raise ValueError(
                    "Local LINCS import requires matrix_path, gene_info_path, and sig_info_path."
                )
            return import_lincs_from_local_files(
                matrix_path=matrix_path,
                gene_info_path=gene_info_path,
                sig_info_path=sig_info_path,
                pert_info_path=pert_info_path,
                output_dir=target_dir,
                config=cfg,
                id_bridge=bridge,
            )

        if self._registry.offline:
            raise PackNotAvailableError(
                "Cannot download LINCS L1000 from NCBI GEO while offline mode is active; "
                "provide local matrix_path/gene_info_path/sig_info_path instead."
            )
        return import_lincs_from_geo(
            output_dir=target_dir,
            staging_dir=staging_dir,
            config=cfg,
            id_bridge=bridge,
        )

    # ------------------------------------------------------------------
    # Screening Modes A, B, C
    # ------------------------------------------------------------------

    def search(
        self,
        query: str | Path | Mapping[str, float] | LoadedSignature | None = None,
        *,
        pack: str,
        version: str | None = None,
        gene: str | None = None,
        perturbation_id: str | None = None,
        query_pack: str | None = None,
        query_pack_version: str | None = None,
        direction: Literal["mimic", "reverse"] = "mimic",
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        strict_sign: bool = True,
        top_k: int = 25,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        dose_um: float | None = None,
        modalities: Collection[Modality] | None = None,
        clinical_phases: Collection[str] | None = None,
        max_promiscuity: float | None = None,
        indication: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        allow_non_commercial: bool | None = None,
        compute_functional_pathways: bool = True,
        max_matched_genes: int = 15,
    ) -> ScreeningResultV2:
        """Mode A: Screen phenocopies or antagonists of a CRISPR/compound/profile query."""
        eff_nc = self._effective_nc(allow_non_commercial)
        target_pack = self._load_pack(pack, version=version, allow_non_commercial=eff_nc)

        resolved_pid: str | None = perturbation_id
        resolved_gene: str | None = gene
        resolved_lfc: dict[str, float] | None = None
        id_report: IdMappingReport | None = None
        query_label: str | None = None

        if query is not None:
            if resolved_pid is not None or resolved_gene is not None:
                raise ValueError(
                    "Provide either positional `query` OR `gene`/`perturbation_id`, not both."
                )
            if isinstance(query, LoadedSignature):
                if not query.lfc:
                    raise ValueError("LoadedSignature passed to search() has no quantitative LFCs")
                resolved_lfc = dict(query.lfc)
                id_report = query.id_mapping_report
            elif isinstance(query, Mapping):
                resolved_lfc = _validate_lfc_mapping(query, source="query")
            elif isinstance(query, Path):
                sig = load_signature_from_table(query, bridge=self._get_id_bridge())
                resolved_lfc = dict(sig.lfc)
                id_report = sig.id_mapping_report
                query_label = f"Mode A ({direction}): {query.name}"
            elif isinstance(query, str):
                cleaned_q = query.strip()
                if not cleaned_q:
                    raise ValueError("query must be a non-blank string")
                if query_pack is None:
                    try:
                        target_pack.row_of(cleaned_q)
                        resolved_pid = cleaned_q
                    except KeyError:
                        resolved_gene = cleaned_q
                else:
                    resolved_pid = cleaned_q
            else:
                raise TypeError(
                    "query must be str, Path, Mapping[str, float], or LoadedSignature "
                    f"(got {type(query).__name__})"
                )

        if query_pack is not None:
            if resolved_lfc is not None:
                raise ValueError("query_pack cannot be combined with an external LFC mapping")
            src_pack = self._load_pack(
                query_pack,
                version=query_pack_version,
                allow_non_commercial=eff_nc,
            )
            if resolved_pid is not None and resolved_gene is not None:
                raise ValueError("Specify either perturbation_id OR gene, not both.")
            if resolved_pid is not None:
                try:
                    src_row = src_pack.row_of(resolved_pid)
                except KeyError:
                    if query is not None:
                        src_row = _find_crispr_row_in_pack(src_pack, resolved_pid)
                    else:
                        raise
            elif resolved_gene is not None:
                src_row = _find_crispr_row_in_pack(src_pack, resolved_gene)
            else:
                raise ValueError("query_pack requires `query`, `gene`, or `perturbation_id`.")

            resolved_lfc = _extract_row_lfc_map(src_pack, src_row)
            query_label = (
                f"Mode A ({direction}): {src_pack.metadata.name[src_row]} "
                f"[{src_pack.pack_id} -> {target_pack.pack_id}]"
            )
            resolved_pid = None
            resolved_gene = None

        resp = self._scorer.search_phenocopies(
            target_pack,
            perturbation_id=resolved_pid,
            gene_symbol=resolved_gene,
            lfc_map=resolved_lfc,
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
            indication_context=indication,
            exclude_pan_cytotoxic=exclude_pan_cytotoxic,
            collapse_by=collapse_by,
            allow_low_signal=allow_low_signal,
            compute_functional_pathways=compute_functional_pathways,
            max_matched_genes=max_matched_genes,
            query_label=query_label,
            id_mapping_report=id_report,
        )
        ctx = _QueryContext(
            mode="mode_a_phenocopy",
            pack_id=target_pack.pack_id,
            pack_version=target_pack.version,
            direction=direction,
            target_direction="down",
            rank_metric=rank_metric,
            use_multiline_consensus=use_multiline_consensus,
            use_pathway_space=use_pathway_space,
            top_n=top_n,
            cell_lines=tuple(cell_lines) if cell_lines is not None else None,
            organ_scope=organ_scope,
            indication_context=indication,
            allow_non_commercial=eff_nc,
            perturbation_id=resolved_pid,
            gene_symbol=resolved_gene,
            lfc_map=dict(resolved_lfc) if resolved_lfc is not None else None,
            query_label=resp.query_summary,
        )
        return _wrap_screening_result(resp, ctx)

    def reverse(
        self,
        signature: (
            str
            | Path
            | LoadedSignature
            | Mapping[str, float]
            | tuple[Sequence[str], Sequence[str]]
            | None
        ) = None,
        *,
        pack: str,
        version: str | None = None,
        up_genes: Sequence[str] | None = None,
        down_genes: Sequence[str] | None = None,
        lfc_map: Mapping[str, float] | None = None,
        perturbation: str | None = None,
        format: DEFormat | Literal["auto"] = "auto",
        direction: Literal["mimic", "reverse"] = "reverse",
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        strict_sign: bool = True,
        top_k: int = 25,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        dose_um: float | None = None,
        modalities: Collection[Modality] | None = None,
        clinical_phases: Collection[str] | None = None,
        max_promiscuity: float | None = None,
        indication: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        allow_non_commercial: bool | None = None,
        compute_functional_pathways: bool = True,
        max_matched_genes: int = 15,
    ) -> ScreeningResultV2:
        """Mode B: Screen compounds reversing (or mimicking) a disease transcriptional signature."""
        eff_nc = self._effective_nc(allow_non_commercial)
        target_pack = self._load_pack(pack, version=version, allow_non_commercial=eff_nc)

        resolved_up: list[str] | None = list(up_genes) if up_genes is not None else None
        resolved_down: list[str] | None = list(down_genes) if down_genes is not None else None
        resolved_lfc: dict[str, float] | None = (
            _validate_lfc_mapping(lfc_map, source="lfc_map") if lfc_map is not None else None
        )
        id_report: IdMappingReport | None = None
        query_label: str | None = None

        if signature is not None:
            if resolved_up is not None or resolved_down is not None or resolved_lfc is not None:
                raise ValueError(
                    "Provide either positional `signature` OR explicit "
                    "up_genes/down_genes/lfc_map, not both."
                )
            if isinstance(signature, LoadedSignature):
                id_report = signature.id_mapping_report
                if signature.is_quantitative and signature.lfc:
                    resolved_lfc = dict(signature.lfc)
                else:
                    resolved_up = list(signature.up_genes)
                    resolved_down = list(signature.down_genes)
            elif isinstance(signature, Mapping):
                resolved_lfc = _validate_lfc_mapping(signature, source="signature")
            elif isinstance(signature, tuple) and len(signature) == 2:
                resolved_up = [str(g).strip().upper() for g in signature[0] if str(g).strip()]
                resolved_down = [str(g).strip().upper() for g in signature[1] if str(g).strip()]
            elif isinstance(signature, (str, Path)):
                sig_path = Path(signature)
                if not sig_path.is_file():
                    raise FileNotFoundError(f"Signature file not found: {sig_path}")
                if sig_path.suffix.lower() == ".json":
                    resolved_up, resolved_down, resolved_lfc = _load_json_signature(sig_path)
                else:
                    loaded_sig = load_signature_from_table(
                        sig_path,
                        perturbation=perturbation,
                        format=format,
                        bridge=self._get_id_bridge(),
                    )
                    id_report = loaded_sig.id_mapping_report
                    if loaded_sig.is_quantitative and loaded_sig.lfc:
                        resolved_lfc = dict(loaded_sig.lfc)
                    else:
                        resolved_up = list(loaded_sig.up_genes)
                        resolved_down = list(loaded_sig.down_genes)
                query_label = f"Mode B ({direction}): {sig_path.name}"
            else:
                raise TypeError(
                    "signature must be a file path, LoadedSignature, Mapping[str, float], "
                    f"or (up_genes, down_genes) tuple (got {type(signature).__name__})"
                )

        if resolved_lfc is None and not resolved_up and not resolved_down:
            raise ValueError(
                "reverse() requires a signature file, lfc_map, or non-empty up_genes/down_genes."
            )

        resp = self._scorer.reverse_disease_signature(
            target_pack,
            up_genes=resolved_up,
            down_genes=resolved_down,
            lfc_map=resolved_lfc,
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
            indication_context=indication,
            exclude_pan_cytotoxic=exclude_pan_cytotoxic,
            collapse_by=collapse_by,
            allow_low_signal=allow_low_signal,
            compute_functional_pathways=compute_functional_pathways,
            max_matched_genes=max_matched_genes,
            query_label=query_label,
            id_mapping_report=id_report,
        )
        ctx = _QueryContext(
            mode="mode_b_reversal",
            pack_id=target_pack.pack_id,
            pack_version=target_pack.version,
            direction=direction,
            target_direction="down",
            rank_metric=rank_metric,
            use_multiline_consensus=use_multiline_consensus,
            use_pathway_space=use_pathway_space,
            top_n=top_n,
            cell_lines=tuple(cell_lines) if cell_lines is not None else None,
            organ_scope=organ_scope,
            indication_context=indication,
            allow_non_commercial=eff_nc,
            up_genes=tuple(resolved_up) if resolved_up is not None else None,
            down_genes=tuple(resolved_down) if resolved_down is not None else None,
            lfc_map=dict(resolved_lfc) if resolved_lfc is not None else None,
            query_label=resp.query_summary,
        )
        return _wrap_screening_result(resp, ctx)

    def target(
        self,
        target_genes: str | Sequence[str] | Mapping[str, Literal["up", "down"]],
        *,
        pack: str,
        version: str | None = None,
        direction: Literal["up", "down"] = "down",
        delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
        stage1_sign_guard: Stage1SignGuard = "no_contradiction",
        top_k: int = 25,
        dose_um: float | None = None,
        modalities: Collection[Modality] | None = _DEFAULT_MODE_C_MODALITIES,
        clinical_phases: Collection[str] | None = None,
        max_promiscuity: float | None = None,
        indication: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        allow_non_commercial: bool | None = None,
    ) -> ScreeningResultV2:
        """Mode C: Find compounds modulating target gene mRNA with specificity control."""
        eff_nc = self._effective_nc(allow_non_commercial)
        target_pack = self._load_pack(pack, version=version, allow_non_commercial=eff_nc)

        norm_targets: Sequence[str] | Mapping[str, Literal["up", "down"]]
        ctx_targets: tuple[str, ...] | dict[str, Literal["up", "down"]]
        if isinstance(target_genes, str):
            cleaned = target_genes.strip().upper()
            if not cleaned:
                raise ValueError("target_genes must not be blank")
            norm_targets = [cleaned]
            ctx_targets = (cleaned,)
        elif isinstance(target_genes, Mapping):
            ctx_targets = {
                str(k).strip().upper(): v for k, v in target_genes.items() if str(k).strip()
            }
            norm_targets = ctx_targets
        else:
            norm_list = [str(g).strip().upper() for g in target_genes if str(g).strip()]
            norm_targets = norm_list
            ctx_targets = tuple(norm_list)

        resp = self._scorer.find_target_modulators(
            target_pack,
            norm_targets,
            direction=direction,
            delta_min=delta_min,
            stage1_sign_guard=stage1_sign_guard,
            top_k=top_k,
            dose_um=dose_um,
            modalities=modalities,
            clinical_phases=clinical_phases,
            max_promiscuity=max_promiscuity,
            indication_context=indication,
            exclude_pan_cytotoxic=exclude_pan_cytotoxic,
            collapse_by=collapse_by,
            allow_low_signal=allow_low_signal,
        )
        ctx = _QueryContext(
            mode="mode_c_target_modulation",
            pack_id=target_pack.pack_id,
            pack_version=target_pack.version,
            direction=None,
            target_direction=direction,
            rank_metric="wxsum",
            use_multiline_consensus=False,
            use_pathway_space=False,
            top_n=None,
            cell_lines=None,
            organ_scope=None,
            indication_context=indication,
            allow_non_commercial=eff_nc,
            target_genes=ctx_targets,
            delta_min=delta_min,
            stage1_sign_guard=stage1_sign_guard,
            query_label=resp.query_summary,
        )
        return _wrap_screening_result(resp, ctx)

    # ------------------------------------------------------------------
    # O(1) Biological Explanation (Air-Gapped Offline Default)
    # ------------------------------------------------------------------

    def _explain_offline_core(
        self,
        *,
        query_or_response: ScreeningResultV2 | None,
        candidate_id: str,
        pack: str | None,
        version: str | None,
        mode: ScreeningMode | None,
        gene: str | None,
        perturbation_id: str | None,
        up_genes: Sequence[str] | None,
        down_genes: Sequence[str] | None,
        lfc_map: Mapping[str, float] | None,
        target_genes: str | Sequence[str] | Mapping[str, Literal["up", "down"]] | None,
        target_direction: Literal["up", "down"],
        direction: Literal["mimic", "reverse"] | None,
        rank_metric: RankMetricV2,
        use_multiline_consensus: bool,
        use_pathway_space: bool,
        top_n: int | None,
        cell_lines: Sequence[str] | None,
        organ_scope: str | None,
        indication: IndicationContext,
        delta_min: float,
        stage1_sign_guard: Stage1SignGuard,
        allow_non_commercial: bool | None,
        compute_functional_pathways: bool,
        max_matched_genes: int,
        query_label: str | None,
    ) -> tuple[ExplainMatchResponseV2, list[str]]:
        ctx = query_or_response._query_context if query_or_response is not None else None
        resolved_mode: ScreeningMode | None
        if ctx is not None:
            resolved_pack_id = pack or ctx.pack_id
            resolved_version = version if version is not None else ctx.pack_version
            resolved_nc = (
                ctx.allow_non_commercial
                if allow_non_commercial is None
                else bool(allow_non_commercial)
            )
            resolved_mode = mode or ctx.mode
            resolved_pid = perturbation_id if perturbation_id is not None else ctx.perturbation_id
            resolved_gene = gene if gene is not None else ctx.gene_symbol
            resolved_up: Sequence[str] | None = up_genes if up_genes is not None else ctx.up_genes
            resolved_down: Sequence[str] | None = (
                down_genes if down_genes is not None else ctx.down_genes
            )
            resolved_lfc: Mapping[str, float] | None = (
                lfc_map if lfc_map is not None else ctx.lfc_map
            )
            resolved_targets: Sequence[str] | Mapping[str, Literal["up", "down"]] | None
            if target_genes is not None:
                resolved_targets = (
                    [target_genes.strip().upper()]
                    if isinstance(target_genes, str)
                    else target_genes
                )
            else:
                resolved_targets = ctx.target_genes
            resolved_tdir = ctx.target_direction if target_genes is None else target_direction
            resolved_dir = direction if direction is not None else ctx.direction
            resolved_metric = ctx.rank_metric
            resolved_cons = ctx.use_multiline_consensus
            resolved_pw = ctx.use_pathway_space
            resolved_top_n = top_n if top_n is not None else ctx.top_n
            resolved_cl = cell_lines if cell_lines is not None else ctx.cell_lines
            resolved_organ = organ_scope if organ_scope is not None else ctx.organ_scope
            resolved_ind = ctx.indication_context if indication == "unspecified" else indication
            resolved_dmin = ctx.delta_min
            resolved_guard = ctx.stage1_sign_guard
            resolved_label = query_label or ctx.query_label
        else:
            if pack is None:
                raise ValueError(
                    "explain() requires either a ScreeningResultV2 from search/reverse/target "
                    "OR an explicit `pack` argument."
                )
            resolved_pack_id = pack
            resolved_version = version
            resolved_nc = self._effective_nc(allow_non_commercial)
            resolved_mode = mode
            resolved_pid = perturbation_id
            resolved_gene = gene
            resolved_up = up_genes
            resolved_down = down_genes
            resolved_lfc = lfc_map
            if isinstance(target_genes, str):
                resolved_targets = [target_genes.strip().upper()]
            else:
                resolved_targets = target_genes
            resolved_tdir = target_direction
            resolved_dir = direction
            resolved_metric = rank_metric
            resolved_cons = use_multiline_consensus
            resolved_pw = use_pathway_space
            resolved_top_n = top_n
            resolved_cl = cell_lines
            resolved_organ = organ_scope
            resolved_ind = indication
            resolved_dmin = delta_min
            resolved_guard = stage1_sign_guard
            resolved_label = query_label

        loaded_pack = self._load_pack(
            resolved_pack_id,
            version=resolved_version,
            allow_non_commercial=resolved_nc,
        )
        sr = self._scorer.score_single_row(
            loaded_pack,
            candidate_id,
            mode=resolved_mode,
            perturbation_id=resolved_pid,
            gene_symbol=resolved_gene,
            up_genes=resolved_up,
            down_genes=resolved_down,
            lfc_map=resolved_lfc,
            target_genes=resolved_targets,
            target_direction=resolved_tdir,
            delta_min=resolved_dmin,
            stage1_sign_guard=resolved_guard,
            direction=resolved_dir,
            rank_metric=resolved_metric,
            use_multiline_consensus=resolved_cons,
            use_pathway_space=resolved_pw,
            top_n=resolved_top_n,
            cell_lines=resolved_cl,
            organ_scope=resolved_organ,
            indication_context=resolved_ind,
            max_matched_genes=max_matched_genes,
            compute_functional_pathways=compute_functional_pathways,
            query_label=resolved_label,
        )
        cand_row = loaded_pack.row_of(candidate_id)
        compound_meta = _build_compound_metadata(loaded_pack, cand_row)
        leading_genes = list(dict.fromkeys([*sr.leading_edge_up, *sr.leading_edge_down]))

        base_resp = ExplainMatchResponseV2(
            mode=sr.mode,
            query_label=sr.query_label,
            candidate=sr.candidate,
            confidence=sr.confidence,
            leading_edge_up=list(sr.leading_edge_up),
            leading_edge_down=list(sr.leading_edge_down),
            aggravated_genes_up=list(sr.aggravated_genes_up),
            aggravated_genes_down=list(sr.aggravated_genes_down),
            functional_pathways=list(sr.functional_pathways),
            target_basal_summaries=list(sr.target_basal_summaries),
            compound_metadata=compound_meta,
            enrichment_external=None,
            literature_external=None,
            id_mapping_report=(
                query_or_response.id_mapping_report if query_or_response is not None else None
            ),
            artifact_id=None,
            third_party_privacy_notice=None,
            provenance=sr.provenance,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE_V2,
        )
        return base_resp, leading_genes

    async def explain_async(
        self,
        query_or_response: ScreeningResultV2 | None = None,
        candidate_id: str | None = None,
        *,
        pack: str | None = None,
        version: str | None = None,
        mode: ScreeningMode | None = None,
        gene: str | None = None,
        perturbation_id: str | None = None,
        up_genes: Sequence[str] | None = None,
        down_genes: Sequence[str] | None = None,
        lfc_map: Mapping[str, float] | None = None,
        target_genes: str | Sequence[str] | Mapping[str, Literal["up", "down"]] | None = None,
        target_direction: Literal["up", "down"] = "down",
        direction: Literal["mimic", "reverse"] | None = None,
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        indication: IndicationContext = "unspecified",
        delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
        stage1_sign_guard: Stage1SignGuard = "no_contradiction",
        allow_non_commercial: bool | None = None,
        enrichment_provider: str = "offline",
        include_literature: bool = False,
        enrichr_library: str = "MSigDB_Hallmark_2020",
        enrichment_top_n: int = 10,
        literature_page_size: int = 5,
        max_matched_genes: int = 15,
        query_label: str | None = None,
    ) -> ExplainMatchResponseV2:
        """Async O(1) biological explanation for Modes A, B, and C (air-gapped offline default)."""
        if candidate_id is None or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-blank string")

        provider = _validate_provider_local(enrichment_provider)
        compute_offline_pw = provider != "none"

        base_resp, leading_genes = await asyncio.to_thread(
            self._explain_offline_core,
            query_or_response=query_or_response,
            candidate_id=candidate_id,
            pack=pack,
            version=version,
            mode=mode,
            gene=gene,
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
            indication=indication,
            delta_min=delta_min,
            stage1_sign_guard=stage1_sign_guard,
            allow_non_commercial=allow_non_commercial,
            compute_functional_pathways=compute_offline_pw,
            max_matched_genes=max_matched_genes,
            query_label=query_label,
        )

        needs_external = provider in ("enrichr", "gprofiler") or include_literature
        if not needs_external:
            return base_resp

        effective_gene = gene
        if (
            (effective_gene is None or not effective_gene.strip())
            and isinstance(query_or_response, ScreeningResultV2)
            and query_or_response._query_context is not None
        ):
            effective_gene = query_or_response._query_context.gene_symbol

        return await self._attach_external_enrichment_async(
            base_resp,
            leading_genes,
            provider=provider,
            include_literature=include_literature,
            gene=effective_gene,
            enrichr_library=enrichr_library,
            enrichment_top_n=enrichment_top_n,
            literature_page_size=literature_page_size,
        )

    async def _attach_external_enrichment_async(
        self,
        base_resp: ExplainMatchResponseV2,
        leading_genes: Sequence[str],
        *,
        provider: Literal["offline", "enrichr", "gprofiler", "none"],
        include_literature: bool,
        gene: str | None = None,
        enrichr_library: str = "MSigDB_Hallmark_2020",
        enrichment_top_n: int = 10,
        literature_page_size: int = 5,
    ) -> ExplainMatchResponseV2:
        """Opt-in external Enrichr/g:Profiler/Europe PMC helper honoring offline air-gap."""
        from phenocel.enrichment import THIRD_PARTY_PRIVACY_NOTICE

        client = self._get_enrichment_client()
        enrichment_ext: dict[str, Any] | None = None
        literature_ext: dict[str, Any] | None = None

        if provider == "enrichr":
            enr_res = await client.enrichr(
                leading_genes,
                library=enrichr_library,
                top_n=enrichment_top_n,
            )
            enrichment_ext = enr_res.to_dict()
        elif provider == "gprofiler":
            enr_res = await client.gprofiler(
                leading_genes,
                top_n=enrichment_top_n,
            )
            enrichment_ext = enr_res.to_dict()

        if include_literature:
            lit_terms: list[str] = [base_resp.candidate.name]
            if gene is not None and gene.strip():
                lit_terms.append(gene.strip().upper())
            elif base_resp.candidate.known_targets:
                lit_terms.append(base_resp.candidate.known_targets[0])
            lit_res = await client.europe_pmc(
                lit_terms,
                page_size=literature_page_size,
            )
            literature_ext = lit_res.to_dict()

        updated_prov = base_resp.provenance.model_copy(
            update={"air_gapped": bool(client.offline)}
        )
        return base_resp.model_copy(
            update={
                "enrichment_external": enrichment_ext,
                "literature_external": literature_ext,
                "third_party_privacy_notice": THIRD_PARTY_PRIVACY_NOTICE,
                "provenance": updated_prov,
            }
        )

    def explain(
        self,
        query_or_response: ScreeningResultV2 | None = None,
        candidate_id: str | None = None,
        *,
        pack: str | None = None,
        version: str | None = None,
        mode: ScreeningMode | None = None,
        gene: str | None = None,
        perturbation_id: str | None = None,
        up_genes: Sequence[str] | None = None,
        down_genes: Sequence[str] | None = None,
        lfc_map: Mapping[str, float] | None = None,
        target_genes: str | Sequence[str] | Mapping[str, Literal["up", "down"]] | None = None,
        target_direction: Literal["up", "down"] = "down",
        direction: Literal["mimic", "reverse"] | None = None,
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        indication: IndicationContext = "unspecified",
        delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
        stage1_sign_guard: Stage1SignGuard = "no_contradiction",
        allow_non_commercial: bool | None = None,
        enrichment_provider: str = "offline",
        include_literature: bool = False,
        enrichr_library: str = "MSigDB_Hallmark_2020",
        enrichment_top_n: int = 10,
        literature_page_size: int = 5,
        max_matched_genes: int = 15,
        query_label: str | None = None,
    ) -> ExplainMatchResponseV2:
        """Synchronous O(1) biological explanation (pure sync when offline; loop-safe guard)."""
        if candidate_id is None or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-blank string")

        provider = _validate_provider_local(enrichment_provider)
        if provider in ("offline", "none") and not include_literature:
            base_resp, _ = self._explain_offline_core(
                query_or_response=query_or_response,
                candidate_id=candidate_id,
                pack=pack,
                version=version,
                mode=mode,
                gene=gene,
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
                indication=indication,
                delta_min=delta_min,
                stage1_sign_guard=stage1_sign_guard,
                allow_non_commercial=allow_non_commercial,
                compute_functional_pathways=provider != "none",
                max_matched_genes=max_matched_genes,
                query_label=query_label,
            )
            return base_resp

        _check_no_running_loop("PhenoCel.explain()", "client.explain_async(...)")

        async def _run_explain_and_cleanup() -> ExplainMatchResponseV2:
            try:
                return await self.explain_async(
                    query_or_response,
                    candidate_id,
                    pack=pack,
                    version=version,
                    mode=mode,
                    gene=gene,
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
                    indication=indication,
                    delta_min=delta_min,
                    stage1_sign_guard=stage1_sign_guard,
                    allow_non_commercial=allow_non_commercial,
                    enrichment_provider=provider,
                    include_literature=include_literature,
                    enrichr_library=enrichr_library,
                    enrichment_top_n=enrichment_top_n,
                    literature_page_size=literature_page_size,
                    max_matched_genes=max_matched_genes,
                    query_label=query_label,
                )
            finally:
                if self._owns_enrichment_client and self._enrichment_client is not None:
                    await self._enrichment_client.aclose()
                    self._enrichment_client = None

        return asyncio.run(_run_explain_and_cleanup())

    # ------------------------------------------------------------------
    # Layer 3 Forward Simulation (Strictly Lazy Predictor Plugin)
    # ------------------------------------------------------------------

    async def predict_artifact_async(
        self,
        spec: PerturbationSpecV2,
        *,
        predictor_id: str = "cellgemma-e4b",
        domain_status: DomainStatus = "zero_shot_OOD",
        indication: IndicationContext = "unspecified",
        use_cache: bool = True,
        n_repeats: int | None = None,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        seed: int | None = None,
        allow_non_commercial: bool | None = None,
        predictor: PerturbationPredictor | None = None,
    ) -> Any:
        """Run a Layer 2/3 predictor and return the full in-memory ``PredictionArtifact``."""
        from phenocel.predictors import PredictionRequest, PredictorUnavailableError

        eff_nc = self._effective_nc(allow_non_commercial)
        created_predictor = predictor is None
        active_predictor = (
            predictor
            if predictor is not None
            else self._get_predictor_registry().create(
                predictor_id,
                allow_non_commercial=eff_nc,
            )
        )
        req = PredictionRequest(
            spec=spec,
            domain_status=domain_status,
            indication_context=indication,
            use_cache=use_cache,
            n_repeats=n_repeats,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        try:
            if self._registry.offline:
                if (
                    created_predictor
                    and hasattr(active_predictor, "_offline")
                    and getattr(active_predictor, "_offline", None) is None
                ):
                    active_predictor._offline = True
                backend = getattr(active_predictor, "backend", None)
                if backend is not None and getattr(backend, "backend_type", None) == "remote_http":
                    raise PredictorUnavailableError(
                        "Offline mode is active (offline=True): remote_http Layer 3 simulation "
                        "backend is disabled to preserve air-gapped guarantees."
                    )
            return await active_predictor.predict(req)
        finally:
            if created_predictor:
                await active_predictor.aclose()

    def score_prediction_artifact(
        self,
        artifact: Any,
        *,
        search_pack: str,
        search_pack_version: str | None = None,
        search_direction: Literal["mimic", "reverse"] = "mimic",
        top_k: int = 25,
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        strict_sign: bool = True,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        dose_um: float | None = None,
        modalities: Collection[Modality] | None = None,
        clinical_phases: Collection[str] | None = None,
        max_promiscuity: float | None = None,
        indication: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        allow_non_commercial: bool | None = None,
        max_matched_genes: int = 15,
        mode: Literal["mode_a_phenocopy", "mode_b_reversal"] = "mode_b_reversal",
    ) -> tuple[ScreeningResponseV2, list[str]]:
        """Screen an in-memory ``PredictionArtifact`` against a Pack v2 honoring Tara rules."""
        eff_nc = self._effective_nc(allow_non_commercial)
        target_pack = self._load_pack(
            search_pack,
            version=search_pack_version,
            allow_non_commercial=eff_nc,
        )
        spec = artifact.spec
        label_target = (
            spec.drug_name or spec.gene_symbol or spec.treatment_name or spec.modality
        )
        q_label = f"Simulated ({artifact.predictor_id}): {label_target}"
        extra_warnings: list[str] = []

        if artifact.stage2_status == "measured" and artifact.predicted_lfc is not None:
            lfc_map: dict[str, float] = {}
            for g, val, is_meas in zip(
                artifact.genes,
                artifact.predicted_lfc,
                artifact.measured_mask,
                strict=True,
            ):
                if bool(is_meas):
                    fv = float(val)
                    if math.isfinite(fv):
                        lfc_map[g] = fv
            if mode == "mode_a_phenocopy":
                raw_screen = self._scorer.search_phenocopies(
                    target_pack,
                    lfc_map=lfc_map,
                    direction=search_direction,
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
                    indication_context=indication,
                    exclude_pan_cytotoxic=exclude_pan_cytotoxic,
                    collapse_by=collapse_by,
                    allow_low_signal=allow_low_signal,
                    max_matched_genes=max_matched_genes,
                    query_label=q_label,
                )
            else:
                raw_screen = self._scorer.reverse_disease_signature(
                    target_pack,
                    lfc_map=lfc_map,
                    direction=search_direction,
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
                    indication_context=indication,
                    exclude_pan_cytotoxic=exclude_pan_cytotoxic,
                    collapse_by=collapse_by,
                    allow_low_signal=allow_low_signal,
                    max_matched_genes=max_matched_genes,
                    query_label=q_label,
                )
        else:
            # Tara rule: Stage-1-only artifact -> NEVER impute 0.0 for unmeasured genes.
            extra_warnings.append(
                "Stage-1-only simulation (stage2_status='not_measured'): secondary pack "
                "search uses discrete Stage 1 genes only without zero-imputation."
            )
            if artifact.stage1_up or artifact.stage1_down:
                raw_screen = self._scorer.reverse_disease_signature(
                    target_pack,
                    up_genes=artifact.stage1_up,
                    down_genes=artifact.stage1_down,
                    direction=search_direction,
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
                    indication_context=indication,
                    exclude_pan_cytotoxic=exclude_pan_cytotoxic,
                    collapse_by=collapse_by,
                    allow_low_signal=allow_low_signal,
                    max_matched_genes=max_matched_genes,
                    query_label=f"{q_label} [Stage-1-only]",
                )
                if raw_screen.mode != mode:
                    raw_screen = raw_screen.model_copy(update={"mode": mode})
            else:
                raw_screen = ScreeningResponseV2(
                    mode=mode,
                    query_summary=f"{q_label} [Stage-1-only empty]",
                    results=[],
                    confidence=QueryConfidence(
                        status="abstain",
                        reasons=["low_gene_overlap"],
                        advisory_note=(
                            "Stage-1-only simulation produced no discrete DEGs and Stage 2 "
                            "continuous LFCs are not_measured; abstaining without zero "
                            "imputation."
                        ),
                    ),
                    allow_low_signal=False,
                    n_genes_input=0,
                    n_genes_measured=0,
                    query_coverage=None,
                    warnings=list(extra_warnings),
                    provenance=ProvenanceBlockV2(
                        pack_id=target_pack.pack_id,
                        pack_version=target_pack.version,
                        evidence_tier=artifact.evidence_tier,
                        license_tier=target_pack.license_tier,
                        upstream_license=target_pack.upstream_license,
                        cell_lines_scope=list(target_pack.cell_lines),
                        predictor_id=artifact.predictor_id,
                        quantization=artifact.provenance.quantization,
                        domain_status=artifact.domain_status,
                        scoring_method="stage1_only_abstain",
                        indication_context=indication,
                        air_gapped=artifact.provenance.air_gapped,
                    ),
                )

        # Never hide virtual_cell_gpu provenance on secondary search of a simulated profile.
        updated_search_prov = raw_screen.provenance.model_copy(
            update={
                "evidence_tier": artifact.evidence_tier,
                "predictor_id": artifact.predictor_id,
                "quantization": artifact.provenance.quantization,
                "precision_warning": artifact.provenance.precision_warning,
                "domain_status": artifact.domain_status,
            }
        )
        search_summary = raw_screen.model_copy(
            update={
                "provenance": updated_search_prov,
                "warnings": list(dict.fromkeys([*extra_warnings, *raw_screen.warnings])),
            }
        )
        return search_summary, extra_warnings

    def explain_prediction_artifact_row(
        self,
        artifact: Any,
        candidate_id: str,
        *,
        pack: str,
        version: str | None = None,
        mode: Literal["mode_a_phenocopy", "mode_b_reversal"] = "mode_b_reversal",
        direction: Literal["mimic", "reverse"] = "mimic",
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        indication: IndicationContext = "unspecified",
        allow_non_commercial: bool | None = None,
        compute_functional_pathways: bool = True,
        max_matched_genes: int = 15,
    ) -> tuple[ExplainMatchResponseV2, list[str]]:
        """Strictly O(1) single-row explanation of a catalog hit against a simulated artifact."""
        eff_nc = self._effective_nc(allow_non_commercial)
        loaded_pack = self._load_pack(
            pack,
            version=version,
            allow_non_commercial=eff_nc,
        )
        spec = artifact.spec
        label_target = (
            spec.drug_name or spec.gene_symbol or spec.treatment_name or spec.modality
        )
        q_label = f"Simulated ({artifact.predictor_id}): {label_target}"

        if artifact.stage2_status == "measured" and artifact.predicted_lfc is not None:
            lfc_map: dict[str, float] = {}
            for g, val, is_meas in zip(
                artifact.genes,
                artifact.predicted_lfc,
                artifact.measured_mask,
                strict=True,
            ):
                if bool(is_meas):
                    fv = float(val)
                    if math.isfinite(fv):
                        lfc_map[g] = fv
            sr = self._scorer.score_single_row(
                loaded_pack,
                candidate_id,
                mode=mode,
                lfc_map=lfc_map,
                direction=direction,
                rank_metric=rank_metric,
                use_multiline_consensus=use_multiline_consensus,
                use_pathway_space=use_pathway_space,
                top_n=top_n,
                cell_lines=cell_lines,
                organ_scope=organ_scope,
                indication_context=indication,
                max_matched_genes=max_matched_genes,
                compute_functional_pathways=compute_functional_pathways,
                query_label=q_label,
            )
        else:
            if not artifact.stage1_up and not artifact.stage1_down:
                raise ValueError(
                    "Stage-1-only simulation artifact produced no discrete DEGs and Stage 2 "
                    "continuous LFCs are not_measured; cannot explain candidate without zero "
                    "imputation."
                )
            sr = self._scorer.score_single_row(
                loaded_pack,
                candidate_id,
                mode=mode,
                up_genes=artifact.stage1_up,
                down_genes=artifact.stage1_down,
                direction=direction,
                rank_metric=rank_metric,
                use_multiline_consensus=use_multiline_consensus,
                use_pathway_space=use_pathway_space,
                top_n=top_n,
                cell_lines=cell_lines,
                organ_scope=organ_scope,
                indication_context=indication,
                max_matched_genes=max_matched_genes,
                compute_functional_pathways=compute_functional_pathways,
                query_label=f"{q_label} [Stage-1-only]",
            )

        cand_row = loaded_pack.row_of(candidate_id)
        compound_meta = _build_compound_metadata(loaded_pack, cand_row)
        leading_genes = list(dict.fromkeys([*sr.leading_edge_up, *sr.leading_edge_down]))

        updated_prov = sr.provenance.model_copy(
            update={
                "evidence_tier": artifact.evidence_tier,
                "predictor_id": artifact.predictor_id,
                "quantization": artifact.provenance.quantization,
                "precision_warning": artifact.provenance.precision_warning,
                "domain_status": artifact.domain_status,
            }
        )
        base_resp = ExplainMatchResponseV2(
            mode=sr.mode,
            query_label=sr.query_label,
            candidate=sr.candidate,
            confidence=sr.confidence,
            leading_edge_up=list(sr.leading_edge_up),
            leading_edge_down=list(sr.leading_edge_down),
            aggravated_genes_up=list(sr.aggravated_genes_up),
            aggravated_genes_down=list(sr.aggravated_genes_down),
            functional_pathways=list(sr.functional_pathways),
            target_basal_summaries=list(sr.target_basal_summaries),
            compound_metadata=compound_meta,
            enrichment_external=None,
            literature_external=None,
            id_mapping_report=None,
            artifact_id=None,
            third_party_privacy_notice=None,
            provenance=updated_prov,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE_V2,
        )
        return base_resp, leading_genes

    async def simulate_async(
        self,
        spec: PerturbationSpecV2,
        *,
        predictor_id: str = "cellgemma-e4b",
        domain_status: DomainStatus = "zero_shot_OOD",
        indication: IndicationContext = "unspecified",
        use_cache: bool = True,
        n_repeats: int | None = None,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        seed: int | None = None,
        allow_non_commercial: bool | None = None,
        search_pack: str | None = None,
        search_pack_version: str | None = None,
        search_direction: Literal["mimic", "reverse"] = "mimic",
        top_k: int = 25,
        predictor: PerturbationPredictor | None = None,
    ) -> SimulationSummaryResponse:
        """Async opt-in Layer 2/3 forward simulation honoring Tara Stage-1-only semantics."""
        eff_nc = self._effective_nc(allow_non_commercial)
        artifact = await self.predict_artifact_async(
            spec,
            predictor_id=predictor_id,
            domain_status=domain_status,
            indication=indication,
            use_cache=use_cache,
            n_repeats=n_repeats,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
            allow_non_commercial=eff_nc,
            predictor=predictor,
        )

        artifact_id = f"sim_{uuid.uuid4().hex[:12]}"
        search_summary: ScreeningResponseV2 | None = None
        extra_warnings: list[str] = []

        if search_pack is not None:
            search_summary, extra_warnings = await asyncio.to_thread(
                self.score_prediction_artifact,
                artifact,
                search_pack=search_pack,
                search_pack_version=search_pack_version,
                search_direction=search_direction,
                top_k=top_k,
                indication=indication,
                allow_non_commercial=eff_nc,
            )

        summary: SimulationSummaryResponse = cast(
            SimulationSummaryResponse,
            artifact.to_summary_response(
                artifact_id=artifact_id,
                search_summary=search_summary,
            ),
        )
        if extra_warnings:
            summary = summary.model_copy(
                update={"warnings": list(dict.fromkeys([*summary.warnings, *extra_warnings]))}
            )
        return summary

    def simulate(
        self,
        spec: PerturbationSpecV2,
        *,
        predictor_id: str = "cellgemma-e4b",
        domain_status: DomainStatus = "zero_shot_OOD",
        indication: IndicationContext = "unspecified",
        use_cache: bool = True,
        n_repeats: int | None = None,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        seed: int | None = None,
        allow_non_commercial: bool | None = None,
        search_pack: str | None = None,
        search_pack_version: str | None = None,
        search_direction: Literal["mimic", "reverse"] = "mimic",
        top_k: int = 25,
        predictor: PerturbationPredictor | None = None,
    ) -> SimulationSummaryResponse:
        """Synchronous wrapper around ``simulate_async`` (raises inside active event loops)."""
        _check_no_running_loop("PhenoCel.simulate()", "client.simulate_async(...)")
        return asyncio.run(
            self.simulate_async(
                spec,
                predictor_id=predictor_id,
                domain_status=domain_status,
                indication=indication,
                use_cache=use_cache,
                n_repeats=n_repeats,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                allow_non_commercial=allow_non_commercial,
                search_pack=search_pack,
                search_pack_version=search_pack_version,
                search_direction=search_direction,
                top_k=top_k,
                predictor=predictor,
            )
        )

    # ------------------------------------------------------------------
    # Offline HTML Report Export (Strictly Lazy Reports Import)
    # ------------------------------------------------------------------

    def export_report(
        self,
        payload: ScreeningResponseV2 | SimulationSummaryResponse | ExplainMatchResponseV2,
        output_path: str | Path,
        *,
        title: str = "PhenoCel Screening Report",
        explanation: ExplainMatchResponseV2 | None = None,
    ) -> ExportReportResponseV2:
        """Export a v0.2 response carrying real ``ProvenanceBlockV2`` to self-contained HTML."""
        # Ajuste #4: require real ProvenanceBlockV2; never fabricate synthetic provenance.
        if not isinstance(
            payload, (ScreeningResponseV2, SimulationSummaryResponse, ExplainMatchResponseV2)
        ):
            raise ValueError(
                "export_report requires a v0.2 response carrying a real ProvenanceBlockV2 "
                "(ScreeningResponseV2, SimulationSummaryResponse, or ExplainMatchResponseV2); "
                f"got {type(payload).__name__}"
            )
        prov = getattr(payload, "provenance", None)
        if not isinstance(prov, ProvenanceBlockV2):
            raise ValueError(
                "export_report payload is missing a valid ProvenanceBlockV2; refusing to "
                "fabricate synthetic provenance."
            )
        if explanation is not None and not isinstance(explanation, ExplainMatchResponseV2):
            raise ValueError(
                "explanation must be an ExplainMatchResponseV2 or None "
                f"(got {type(explanation).__name__})"
            )

        # Strictly lazy import of phenocel.reports (Ajuste #1).
        from phenocel.reports import render_html_report

        render_fn: Any = render_html_report
        written = Path(render_fn(payload, output_path, title=title, explanation=explanation))

        if isinstance(payload, ScreeningResponseV2):
            n_results = len(payload.results)
            artifact_id = payload.artifact_id
            confidence: QueryConfidence | None = payload.confidence
            warnings = list(payload.warnings)
        elif isinstance(payload, SimulationSummaryResponse):
            n_results = (
                len(payload.search_summary.results) if payload.search_summary is not None else 0
            )
            artifact_id = payload.artifact_handle.artifact_id
            confidence = payload.confidence
            warnings = list(payload.warnings)
        else:
            n_results = 1
            artifact_id = payload.artifact_id
            confidence = payload.confidence
            warnings = []

        return ExportReportResponseV2(
            output_path=str(written),
            title=title,
            n_results=n_results,
            artifact_id=artifact_id,
            confidence=confidence,
            provenance=prov,
            warnings=warnings,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE_V2,
        )


PhenoCelSDK = PhenoCel


# ----------------------------------------------------------------------
# Top-Level Ergonomic Convenience Functions (Deterministic Windows Close)
# ----------------------------------------------------------------------


def list_packs(
    *,
    pack_root: str | Path | None = None,
    allow_non_commercial: bool = False,
    include_local_imports: bool = True,
    include_remote: bool = True,
    include_v01: bool = False,
    evidence_tiers: Sequence[EvidenceTier] | None = None,
    license_tiers: Sequence[LicenseTier] | None = None,
    offline: bool | None = None,
) -> PackListResult:
    """List available PhenoCel packs honoring the 3-tier license policy."""
    with PhenoCel(
        pack_root=pack_root,
        allow_non_commercial=allow_non_commercial,
        offline=offline,
    ) as client:
        return client.list_packs(
            allow_non_commercial=allow_non_commercial,
            include_local_imports=include_local_imports,
            include_remote=include_remote,
            include_v01=include_v01,
            evidence_tiers=evidence_tiers,
            license_tiers=license_tiers,
        )


def pull_pack(
    pack_id: str,
    *,
    version: str | None = None,
    pack_root: str | Path | None = None,
    allow_non_commercial: bool = False,
    verify_sha256: bool = True,
    offline: bool | None = None,
) -> Path:
    """Ensure a Pack v2 is present locally and integrity-verified."""
    with PhenoCel(
        pack_root=pack_root,
        allow_non_commercial=allow_non_commercial,
        offline=offline,
    ) as client:
        return client.pull_pack(
            pack_id,
            version=version,
            allow_non_commercial=allow_non_commercial,
            verify_sha256=verify_sha256,
        )


def inspect_pack(
    pack_id: str,
    *,
    version: str | None = None,
    pack_root: str | Path | None = None,
    allow_non_commercial: bool = False,
    verify_sha256: bool = False,
    offline: bool | None = None,
) -> dict[str, Any]:
    """Inspect metadata, coverage, and memory footprint of a local Pack v2."""
    with PhenoCel(
        pack_root=pack_root,
        allow_non_commercial=allow_non_commercial,
        offline=offline,
    ) as client:
        return client.inspect_pack(
            pack_id,
            version=version,
            allow_non_commercial=allow_non_commercial,
            verify_sha256=verify_sha256,
        )


def build_pack(
    source: str | Path | LoadedDETable | LoadedH5AD,
    *,
    pack_id: str,
    version: str = "0.1.0",
    output_dir: str | Path | None = None,
    pack_root: str | Path | None = None,
    **kwargs: Any,
) -> PackBuildResult:
    """Build a local Pack v2 from a DE table or ``.h5ad`` file."""
    with PhenoCel(pack_root=pack_root) as client:
        return client.build_pack(
            source,
            pack_id=pack_id,
            version=version,
            output_dir=output_dir,
            **kwargs,
        )


def import_lincs(
    *,
    pack_root: str | Path | None = None,
    offline: bool | None = None,
    **kwargs: Any,
) -> PackBuildResult:
    """Import LINCS L1000 Level 5 into a local ``local_import_only`` Pack v2."""
    with PhenoCel(pack_root=pack_root, offline=offline) as client:
        return client.import_lincs(**kwargs)


def search(
    query: str | Path | Mapping[str, float] | LoadedSignature | None = None,
    *,
    pack: str,
    pack_root: str | Path | None = None,
    offline: bool | None = None,
    allow_non_commercial: bool = False,
    **kwargs: Any,
) -> ScreeningResultV2:
    """Mode A convenience wrapper with deterministic mmap handle closure."""
    with PhenoCel(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        return client.search(
            query,
            pack=pack,
            allow_non_commercial=allow_non_commercial,
            **kwargs,
        )


def reverse(
    signature: (
        str
        | Path
        | LoadedSignature
        | Mapping[str, float]
        | tuple[Sequence[str], Sequence[str]]
        | None
    ) = None,
    *,
    pack: str,
    pack_root: str | Path | None = None,
    offline: bool | None = None,
    allow_non_commercial: bool = False,
    **kwargs: Any,
) -> ScreeningResultV2:
    """Mode B convenience wrapper with deterministic mmap handle closure."""
    with PhenoCel(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        return client.reverse(
            signature,
            pack=pack,
            allow_non_commercial=allow_non_commercial,
            **kwargs,
        )


def target(
    target_genes: str | Sequence[str] | Mapping[str, Literal["up", "down"]],
    *,
    pack: str,
    pack_root: str | Path | None = None,
    offline: bool | None = None,
    allow_non_commercial: bool = False,
    **kwargs: Any,
) -> ScreeningResultV2:
    """Mode C convenience wrapper with deterministic mmap handle closure."""
    with PhenoCel(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        return client.target(
            target_genes,
            pack=pack,
            allow_non_commercial=allow_non_commercial,
            **kwargs,
        )


def explain(
    query_or_response: ScreeningResultV2 | None = None,
    candidate_id: str | None = None,
    *,
    pack_root: str | Path | None = None,
    offline: bool | None = None,
    allow_non_commercial: bool = False,
    **kwargs: Any,
) -> ExplainMatchResponseV2:
    """O(1) explanation convenience wrapper with deterministic mmap handle closure."""
    with PhenoCel(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        return client.explain(
            query_or_response,
            candidate_id,
            allow_non_commercial=allow_non_commercial,
            **kwargs,
        )


def simulate(
    spec: PerturbationSpecV2,
    *,
    pack_root: str | Path | None = None,
    offline: bool | None = None,
    allow_non_commercial: bool = False,
    **kwargs: Any,
) -> SimulationSummaryResponse:
    """Layer 2/3 forward simulation convenience wrapper."""
    with PhenoCel(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        return client.simulate(
            spec,
            allow_non_commercial=allow_non_commercial,
            **kwargs,
        )


def export_report(
    payload: ScreeningResponseV2 | SimulationSummaryResponse | ExplainMatchResponseV2,
    output_path: str | Path,
    *,
    title: str = "PhenoCel Screening Report",
    explanation: ExplainMatchResponseV2 | None = None,
) -> ExportReportResponseV2:
    """Export a v0.2 response carrying real ``ProvenanceBlockV2`` to self-contained HTML."""
    with PhenoCel(offline=True) as client:
        return client.export_report(
            payload,
            output_path,
            title=title,
            explanation=explanation,
        )


__all__ = [
    "PackListResult",
    "PhenoCel",
    "PhenoCelSDK",
    "ScreeningResultV2",
    "build_pack",
    "explain",
    "export_report",
    "import_lincs",
    "inspect_pack",
    "list_packs",
    "pull_pack",
    "reverse",
    "screening_to_arrow",
    "screening_to_dataframe",
    "search",
    "simulate",
    "target",
]
