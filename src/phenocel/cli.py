"""Typer CLI for PhenoCel v0.2 (Experimental-First, Virtual-Cell-Extended).

Exposes canonical root commands (``search``, ``reverse``, ``target``, ``explain``,
``simulate``, ``serve-mcp``, ``export-report``), the ``pack`` subgroup
(``list``, ``pull``, ``inspect``, ``build``, ``import lincs``), and the legacy
``index`` subgroup (``status``, ``pull``).

Strict Zero-FastMCP, Zero-PyTorch & Lazy-Import invariants:
- NEVER imports ``fastmcp``, ``mcp``, ``uvicorn``, ``starlette``, ``torch``,
  ``transformers``, ``bitsandbytes``, ``modal``, ``rdkit``, or ``pandas`` anywhere.
- ``phenocel.mcp.service``, ``phenocel.reports``, ``phenocel.enrichment``, and
  ``phenocel.predictors`` are never imported at module top level.
"""

from __future__ import annotations

import asyncio
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn, cast

import typer
from pydantic import ValidationError

from phenocel.index import (
    DEFAULT_INDEX_VERSION,
    VALID_CONTEXT_IDS,
    IndexIntegrityError,
    IndexNotAvailableError,
    IndexRegistry,
)
from phenocel.packs import (
    LincsAccession,
    PackCoverageError,
    PackError,
    PackIntegrityError,
    PackLicenseError,
    PackNotAvailableError,
)
from phenocel.schemas import (
    ContextId,
    DecoderName,
    EvidenceTier,
    ExplainMatchResponseV2,
    ExportReportResponse,
    ExportReportResponseV2,
    IndicationContext,
    LicenseTier,
    Modality,
    PackListResponse,
    PerturbationSpec,
    PerturbationSpecV2,
    ProvenanceBlock,
    ProvenanceBlockV2,
    ScreeningResponse,
    ScreeningResponseV2,
    SimulationResponse,
    SimulationSummaryResponse,
)
from phenocel.scoring import (
    DEFAULT_MODE_C_DELTA_MIN,
    DEFAULT_RANK_METRIC,
    DEFAULT_TOP_N,
    CollapseBy,
    CoverageError,
    Direction,
    RankMetric,
    RankMetricV2,
)
from phenocel.sdk import PhenoCel

if TYPE_CHECKING:
    from phenocel.mcp.service import PhenoCelService

app = typer.Typer(
    name="phenocel",
    help="PhenoCel: Experimental-First, Zero-GPU inverse pharmacotranscriptomics CLI.",
    no_args_is_help=True,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)

pack_app = typer.Typer(
    name="pack",
    help="Manage local and remote PhenoCel Pack v2 datasets.",
    no_args_is_help=True,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)
pack_import_app = typer.Typer(
    name="import",
    help="Import local-only datasets (e.g. LINCS L1000) into Pack v2.",
    no_args_is_help=True,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)
pack_app.add_typer(pack_import_app, name="import")
app.add_typer(pack_app, name="pack")

index_app = typer.Typer(
    name="index",
    help="Inspect or pull legacy v0.1 PhenoCel context indices.",
    no_args_is_help=True,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)
app.add_typer(index_app, name="index")

_VALID_MODALITIES: frozenset[str] = frozenset(
    {"small_molecule", "crispr_knockdown", "cytokine", "clinical", "combinatorial"}
)
_VALID_DECODERS: frozenset[str] = frozenset(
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
_VALID_RANK_METRICS_V01: frozenset[str] = frozenset(
    {"stage1_xsum", "stage1_xcos", "stage2_xsum", "stage2_xcos"}
)
_VALID_RANK_METRICS_V2: frozenset[str] = frozenset({"wxsum", "wxcos", "xsum", "pathway_ulm"})
_VALID_INDICATIONS: frozenset[str] = frozenset({"oncology", "non_oncology", "unspecified"})
_VALID_COLLAPSE_BY: frozenset[str] = frozenset({"none", "scaffold", "murcko", "moa"})
_VALID_EVIDENCE_TIERS: frozenset[str] = frozenset(
    {"experimental_direct", "statistical_transfer_cpu", "virtual_cell_gpu"}
)
_VALID_LICENSE_TIERS: frozenset[str] = frozenset(
    {"commercial_safe", "local_import_only", "academic_nc"}
)


def _fail(message: str, *, code: int) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=code)


def _build_service(
    *,
    index_root: Path | None = None,
    version: str = DEFAULT_INDEX_VERSION,
    repo_id: str | None = None,
    offline: bool = False,
    assets_dir: Path | None = None,
    controls_sample: Path | None = None,
) -> PhenoCelService:
    """Construct legacy v0.1 ``PhenoCelService`` lazily (monkeypatchable hook for CLI tests)."""
    from phenocel.mcp.service import PhenoCelService

    offline_flag: bool | None = True if offline else None
    registry = IndexRegistry(
        root=index_root,
        version=version,
        repo_id=repo_id,
        offline=offline_flag,
    )
    return PhenoCelService(
        registry=registry,
        assets_dir=assets_dir,
        controls_sample_path=controls_sample,
        offline=offline_flag,
    )


def _build_sdk(
    *,
    pack_root: Path | None = None,
    repo_id: str | None = None,
    offline: bool = False,
    allow_non_commercial: bool = False,
) -> PhenoCel:
    """Construct v0.2 ``PhenoCel`` SDK client (monkeypatchable factory hook)."""
    offline_flag: bool | None = True if offline else None
    return PhenoCel(
        pack_root=pack_root,
        repo_id=repo_id,
        offline=offline_flag,
        allow_non_commercial=allow_non_commercial,
    )


def _resolve_cli_route(
    *,
    pack: str | None,
    context: str | None,
    index_root: Path | None,
    pack_root: Path | None = None,
    default_legacy_context: ContextId,
) -> tuple[Literal["v2", "v01"], str]:
    """Enforce Tara zero-silent-substitution routing between Pack v2 and legacy v0.1."""
    if pack is not None and (context is not None or index_root is not None):
        raise ValueError(
            "Provide either --pack <pack_id> (Pack v2, with --pack-root) OR "
            "--context/--index-root (legacy v0.1), not both."
        )
    if pack is not None:
        cleaned = pack.strip()
        if not cleaned:
            raise ValueError("--pack must be a non-empty pack_id (run `phenocel pack list`).")
        return "v2", cleaned
    if (context is not None or index_root is not None) and pack_root is not None:
        raise ValueError(
            "Cannot combine --pack-root (Pack v2) with legacy --context/--index-root; "
            "pass --pack <pack_id> instead."
        )
    if context is not None:
        return "v01", context
    if index_root is not None:
        return "v01", default_legacy_context
    raise ValueError(
        "No pack specified (zero silent substitution). Pass --pack <pack_id> "
        "(run `phenocel pack list` to see available packs) or --context <context_id> "
        "for legacy v0.1 indices."
    )


def _parse_context(value: str) -> ContextId:
    cleaned = value.strip()
    if cleaned == "tahoe_solid":
        return "tahoe_solid"
    if cleaned == "k562_aligned":
        return "k562_aligned"
    raise ValueError(f"Unsupported context {value!r}; expected one of {VALID_CONTEXT_IDS}")


def _parse_direction(value: str) -> Direction:
    cleaned = value.strip().lower()
    if cleaned == "mimic":
        return "mimic"
    if cleaned == "reverse":
        return "reverse"
    raise ValueError(f"Unsupported direction {value!r}; expected 'mimic' or 'reverse'")


def _parse_target_direction(value: str) -> Literal["up", "down"]:
    cleaned = value.strip().lower()
    if cleaned == "up":
        return "up"
    if cleaned == "down":
        return "down"
    raise ValueError(f"Unsupported target direction {value!r}; expected 'up' or 'down'")


def _parse_rank_metric_v01(value: str | None) -> RankMetric:
    if value is None:
        return DEFAULT_RANK_METRIC
    cleaned = value.strip().lower()
    if cleaned not in _VALID_RANK_METRICS_V01:
        raise ValueError(
            f"Unsupported rank_metric {value!r}; expected one of {sorted(_VALID_RANK_METRICS_V01)}"
        )
    return cast(RankMetric, cleaned)


def _parse_rank_metric_v2(value: str | None) -> RankMetricV2:
    if value is None:
        return "wxsum"
    cleaned = value.strip().lower()
    if cleaned not in _VALID_RANK_METRICS_V2:
        raise ValueError(
            f"Unsupported v2 rank_metric {value!r}; expected one of "
            f"{sorted(_VALID_RANK_METRICS_V2)}"
        )
    return cast(RankMetricV2, cleaned)


def _parse_indication(value: str) -> IndicationContext:
    cleaned = value.strip().lower()
    if cleaned not in _VALID_INDICATIONS:
        raise ValueError(
            f"Unsupported --indication {value!r}; expected one of {sorted(_VALID_INDICATIONS)}"
        )
    return cast(IndicationContext, cleaned)


def _parse_collapse_by(value: str) -> CollapseBy:
    cleaned = value.strip().lower()
    if cleaned not in _VALID_COLLAPSE_BY:
        raise ValueError(
            "Unsupported --collapse-by "
            f"{value!r}; expected one of ['moa', 'none', 'scaffold'] (alias: 'murcko')"
        )
    normalized = "scaffold" if cleaned == "murcko" else cleaned
    return cast(CollapseBy, normalized)


def _parse_modalities(
    raw_modalities: Sequence[str] | None,
    *,
    all_modalities: bool,
    default_if_none: list[Modality] | None = None,
) -> list[Modality] | None:
    if all_modalities:
        return None
    if not raw_modalities:
        return list(default_if_none) if default_if_none is not None else None
    parsed: list[Modality] = []
    for item in raw_modalities:
        for part in item.split(","):
            cleaned = part.strip()
            if not cleaned:
                continue
            if cleaned not in _VALID_MODALITIES:
                raise ValueError(
                    f"Unsupported modality {cleaned!r}; expected one of {sorted(_VALID_MODALITIES)}"
                )
            mod = cast(Modality, cleaned)
            if mod not in parsed:
                parsed.append(mod)
    if not parsed:
        return list(default_if_none) if default_if_none is not None else None
    return parsed


def _parse_output_format(
    value: str,
    *,
    as_json: bool = False,
    allowed: tuple[str, ...] = ("table", "json"),
) -> str:
    if as_json:
        return "json"
    cleaned = value.strip().lower()
    if cleaned not in allowed:
        raise ValueError(f"Unsupported --format {value!r}; expected one of {allowed}")
    return cleaned


def _split_gene_args(values: Sequence[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for raw in values:
        for part in raw.split(","):
            cleaned = part.strip().upper()
            if cleaned:
                out.append(cleaned)
    return out


def _split_str_args(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    for raw in values:
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out or None


def _load_signature_file(
    path: Path,
) -> tuple[list[str] | None, list[str] | None, dict[str, float] | None]:
    """Load a disease signature from JSON (up/down or lfc_map) or TSV/CSV (gene, lfc)."""
    if not path.is_file():
        raise FileNotFoundError(f"Signature file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    stripped = raw_text.lstrip()
    if path.suffix.lower() == ".json" or stripped.startswith("{"):
        try:
            data: Any = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON signature file {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"JSON signature file {path} must contain a top-level JSON object")

        if "lfc_map" in data:
            lfc_raw = data["lfc_map"]
            if not isinstance(lfc_raw, dict) or not lfc_raw:
                raise ValueError("'lfc_map' in signature JSON must be a non-empty object")
            return None, None, _validate_lfc_dict(lfc_raw, source=str(path))

        if "up_genes" in data or "down_genes" in data:
            up_raw = data.get("up_genes", [])
            down_raw = data.get("down_genes", [])
            if not isinstance(up_raw, list) or not isinstance(down_raw, list):
                raise ValueError("'up_genes' and 'down_genes' in signature JSON must be lists")
            up_list = [str(g).strip().upper() for g in up_raw if str(g).strip()]
            down_list = [str(g).strip().upper() for g in down_raw if str(g).strip()]
            if not up_list and not down_list:
                raise ValueError("Signature JSON has empty 'up_genes' and 'down_genes'")
            return up_list, down_list, None

        if not data:
            raise ValueError(f"JSON signature file {path} is empty")
        return None, None, _validate_lfc_dict(data, source=str(path))

    lines = [
        line for line in raw_text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"Signature file {path} contains no data rows")

    first = lines[0]
    delimiter = "\t" if "\t" in first else ("," if "," in first else None)
    if delimiter is not None:
        rows = list(csv.reader(lines, delimiter=delimiter))
    else:
        rows = [line.split() for line in lines]

    if not rows or len(rows[0]) < 2:
        raise ValueError(
            f"Tabular signature file {path} must have at least 2 columns (gene, lfc)"
        )

    gene_col = 0
    lfc_col = 1
    start_row = 0

    header_lower = [cell.strip().lower() for cell in rows[0]]
    gene_headers = {"gene", "gene_symbol", "symbol", "hgnc"}
    lfc_headers = {"lfc", "log2fc", "logfc", "log2foldchange", "log2_fc", "score", "cd"}
    header_gene_idx = next((i for i, h in enumerate(header_lower) if h in gene_headers), None)
    header_lfc_idx = next((i for i, h in enumerate(header_lower) if h in lfc_headers), None)

    if header_gene_idx is not None and header_lfc_idx is not None:
        gene_col = header_gene_idx
        lfc_col = header_lfc_idx
        start_row = 1
    else:
        try:
            float(rows[0][lfc_col].strip())
        except ValueError:
            start_row = 1

    lfc_map: dict[str, float] = {}
    for row_num, row in enumerate(rows[start_row:], start=start_row + 1):
        if len(row) <= max(gene_col, lfc_col):
            raise ValueError(
                f"Signature file {path} row {row_num} has too few columns: {row!r}"
            )
        gene = row[gene_col].strip().upper()
        if not gene:
            raise ValueError(f"Signature file {path} row {row_num} has blank gene symbol")
        try:
            val = float(row[lfc_col].strip())
        except ValueError as exc:
            raise ValueError(
                f"Signature file {path} row {row_num} has non-numeric LFC {row[lfc_col]!r}"
            ) from exc
        if not math.isfinite(val):
            raise ValueError(f"Signature file {path} row {row_num} has non-finite LFC {val!r}")
        if gene in lfc_map:
            raise ValueError(f"Duplicate gene {gene!r} in signature file {path}")
        lfc_map[gene] = val

    if not lfc_map:
        raise ValueError(f"Signature file {path} contained 0 valid (gene, lfc) rows")
    return None, None, lfc_map


def _validate_lfc_dict(raw: dict[str, Any], *, source: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw_gene, raw_val in raw.items():
        gene = str(raw_gene).strip().upper()
        if not gene:
            raise ValueError(f"Blank gene key in {source}")
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(f"Non-numeric LFC value for {raw_gene!r} in {source}: {raw_val!r}")
        fval = float(raw_val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite LFC value for {raw_gene!r} in {source}: {raw_val!r}")
        if gene in out:
            raise ValueError(f"Duplicate normalized gene key {gene!r} in {source}")
        out[gene] = fval
    return out


# ----------------------------------------------------------------------
# Formatters (v0.1 Legacy + v0.2 Pack Engine)
# ----------------------------------------------------------------------


def _format_provenance_lines(prov: ProvenanceBlock) -> list[str]:
    dose_str = f"{prov.concentration_um:g} uM" if prov.concentration_um is not None else "n/a"
    lines = [
        f"Provenance: model={prov.model_id}@{prov.model_revision[:10]} | "
        f"context={prov.context_id} ({prov.cell_lineage}) | decoder={prov.decoder_name} | "
        f"backend={prov.backend_type} | precision={prov.quantization} | "
        f"n_repeats={prov.n_repeats} | dose={dose_str} | domain={prov.domain_status}"
    ]
    if prov.precision_warning:
        lines.append(f"Precision Warning: {prov.precision_warning}")
    return lines


def _format_provenance_v2_lines(prov: ProvenanceBlockV2) -> list[str]:
    dose_str = f"{prov.dose_um:g} uM" if prov.dose_um is not None else "n/a"
    lines_str = ",".join(prov.cell_lines_scope[:4]) or "unspecified"
    if len(prov.cell_lines_scope) > 4:
        lines_str += f"+{len(prov.cell_lines_scope) - 4}"
    lines = [
        f"Provenance: pack={prov.pack_id}@{prov.pack_version} | "
        f"evidence={prov.evidence_tier} | license={prov.license_tier} ({prov.upstream_license}) | "
        f"method={prov.scoring_method} | lines={lines_str} | dose={dose_str} | "
        f"indication={prov.indication_context} | air_gapped={prov.air_gapped}"
    ]
    if prov.predictor_id:
        lines.append(
            f"Predictor: {prov.predictor_id} | quantization={prov.quantization} | "
            f"domain={prov.domain_status}"
        )
    if prov.precision_warning:
        lines.append(f"Precision Warning: {prov.precision_warning}")
    return lines


def _format_screening_table(resp: ScreeningResponse) -> str:
    lines: list[str] = []
    lines.append(f"PhenoCel Screening — {resp.query_summary}")
    lines.extend(_format_provenance_lines(resp.provenance))
    diag = resp.diagnostics
    lines.append(
        f"Diagnostics: mode={diag.mode} | metric={diag.rank_metric} | "
        f"returned={diag.n_returned}/{diag.n_candidates_eligible} eligible "
        f"(total={diag.n_candidates_total}) | coverage={diag.query_coverage:.1%} "
        f"({diag.n_query_genes_matched}/{diag.n_query_genes_input})"
    )

    if resp.target_basal_summaries:
        lines.append("")
        lines.append("Target Basal & Catalog LFC Summary:")
        for tbs in resp.target_basal_summaries:
            basal_txt = (
                f"{tbs.basal_mean_expr:.4f} ({tbs.basal_expr_source})"
                if tbs.basal_mean_expr is not None
                else tbs.basal_expr_source
            )
            lines.append(
                f"  - {tbs.gene} ({tbs.desired_direction}): basal={basal_txt} | "
                f"neg_rows={tbs.n_negative_lfc_rows}/{tbs.n_catalog_rows_checked} | "
                f"pos_rows={tbs.n_positive_lfc_rows}/{tbs.n_catalog_rows_checked} | "
                f"lfc=[{tbs.lfc_min:.4f}, med={tbs.lfc_median:.4f}, {tbs.lfc_max:.4f}]"
            )

    lines.append("")
    is_mode_c = resp.mode == "mode_c_target_modulation"
    if resp.results:
        if is_mode_c:
            header = (
                f"{'Rank':>4}  {'Name':<24}  {'Tau':>7}  {'Spec':>8}  "
                f"{'Prom':>6}  {'StressZ':>8}  {'Alert':<8}  {'Phase':<10}  MoA"
            )
        else:
            header = (
                f"{'Rank':>4}  {'Name':<24}  {'Tau':>7}  {'S1_XSum':>8}  "
                f"{'Prom':>6}  {'StressZ':>8}  {'Alert':<8}  {'Phase':<10}  MoA"
            )
        lines.append(header)
        lines.append("-" * len(header))
        for idx, item in enumerate(resp.results, start=1):
            phase = (item.clinical_phase or "-")[:10]
            moa = (item.moa or "-")[:36]
            name = item.name[:24]
            if is_mode_c:
                score_val = (
                    f"{item.target_specificity_score:8.3f}"
                    if item.target_specificity_score is not None
                    else f"{'-':>8}"
                )
            else:
                score_val = (
                    f"{item.stage1_xsum:8.3f}" if item.stage1_xsum is not None else f"{'-':>8}"
                )
            lines.append(
                f"{idx:>4}  {name:<24}  {item.tau_score:7.2f}  {score_val}  "
                f"{item.promiscuity_score:6.3f}  {item.viability_stress_score:8.2f}  "
                f"{item.toxicity_alert.severity:<8}  {phase:<10}  {moa}"
            )
    else:
        lines.append("No eligible candidates matched the active query and filters.")

    if resp.warnings:
        lines.append("")
        lines.append("Warnings:")
        for warn in resp.warnings:
            lines.append(f"  ! {warn}")

    lines.append("")
    lines.append(resp.research_use_only_notice)
    return "\n".join(lines)


def _format_screening_v2_table(resp: ScreeningResponseV2) -> str:
    lines: list[str] = [f"PhenoCel v0.2 Screening — {resp.query_summary}"]
    lines.extend(_format_provenance_v2_lines(resp.provenance))
    cov_txt = f"{resp.query_coverage:.1%}" if resp.query_coverage is not None else "n/a"
    reasons_txt = f" ({', '.join(resp.confidence.reasons)})" if resp.confidence.reasons else ""
    lines.append(
        f"Confidence: {resp.confidence.status.upper()}{reasons_txt} | "
        f"Coverage: {cov_txt} ({resp.n_genes_measured}/{resp.n_genes_input} measured) | "
        f"Returned: {len(resp.results)}"
    )
    lines.append(f"Advisory: {resp.confidence.advisory_note}")

    if resp.target_basal_summaries:
        lines.append("")
        lines.append("Target Basal & Catalog LFC Summary:")
        for tbs in resp.target_basal_summaries:
            basal_txt = (
                f"{tbs.basal_mean_expr:.4f}"
                if tbs.basal_status == "measured" and tbs.basal_mean_expr is not None
                else "not_measured"
            )
            lfc_txt = (
                f"[{tbs.lfc_min:.4f}, {tbs.lfc_max:.4f}]"
                if tbs.lfc_min is not None and tbs.lfc_max is not None
                else "not_measured"
            )
            lines.append(
                f"  - {tbs.gene} ({tbs.desired_direction}): basal={basal_txt} | "
                f"n_measured={tbs.n_catalog_measured} | lfc={lfc_txt}"
            )

    lines.append("")
    is_mode_c = resp.mode == "mode_c_target_modulation"
    if resp.results:
        col4 = "Spec" if is_mode_c else "Raw"
        header = (
            f"{'Rank':>4}  {'Name':<24}  {'Tau':>7}  {col4:>8}  {'FDR':>7}  "
            f"{'Lines':>7}  {'Viab':<12}  {'Phase':<10}  MoA"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for idx, item in enumerate(resp.results, start=1):
            name = item.name[:24]
            val4 = (
                f"{item.target_specificity_score:8.3f}"
                if (is_mode_c and item.target_specificity_score is not None)
                else f"{item.raw_score:8.3f}"
            )
            fdr_str = f"{item.fdr_bh:7.3f}" if item.fdr_bh is not None else f"{'-':>7}"
            lines_str = (
                f"{item.consensus.n_lines_supporting}/{item.consensus.n_lines_measured}"
                if item.consensus is not None
                else "-"
            )
            viab_str = item.viability.severity[:12]
            phase = (item.clinical_phase or "-")[:10]
            moa = (item.moa or "-")[:32]
            lines.append(
                f"{idx:>4}  {name:<24}  {item.tau_score:7.2f}  {val4}  {fdr_str}  "
                f"{lines_str:>7}  {viab_str:<12}  {phase:<10}  {moa}"
            )
    else:
        lines.append("No candidates returned (see Confidence / Warnings above).")

    if resp.warnings:
        lines.append("")
        lines.append("Warnings:")
        for warn in resp.warnings:
            lines.append(f"  ! {warn}")

    lines.append("")
    lines.append(resp.research_use_only_notice)
    return "\n".join(lines)


def _format_pack_list_table(resp: PackListResponse) -> str:
    lines = [
        f"PhenoCel Packs — count={len(resp.packs)} | "
        f"allow_non_commercial={resp.allow_non_commercial}",
        "",
    ]
    if resp.packs:
        header = (
            f"{'Pack ID':<24}  {'Ver':<8}  {'Evidence':<22}  {'License':<17}  "
            f"{'Perts':>6}  {'Genes':>6}  {'Local':<5}  Upstream License"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for p in resp.packs:
            lines.append(
                f"{p.pack_id[:24]:<24}  {p.version[:8]:<8}  {p.evidence_tier:<22}  "
                f"{p.license_tier:<17}  {p.n_perturbations:>6}  {p.n_genes:>6}  "
                f"{('yes' if p.installed_locally else 'no'):<5}  {p.upstream_license[:36]}"
            )
    else:
        lines.append("No packs found (build one with `phenocel pack build` or pull a remote pack).")
    lines.append("")
    lines.append(resp.research_use_only_notice)
    return "\n".join(lines)


def _format_explain_v2_table(resp: ExplainMatchResponseV2) -> str:
    cand = resp.candidate
    lines = [
        f"PhenoCel Explanation — {resp.query_label}",
        f"Candidate: {cand.name} [{cand.perturbation_id}] | mode={resp.mode} | "
        f"tau={cand.tau_score:.2f} | raw={cand.raw_score:.4f} | "
        f"confidence={resp.confidence.status}",
    ]
    lines.extend(_format_provenance_v2_lines(resp.provenance))
    if resp.leading_edge_up:
        lines.append(f"Leading Edge Up:   {', '.join(resp.leading_edge_up[:12])}")
    if resp.leading_edge_down:
        lines.append(f"Leading Edge Down: {', '.join(resp.leading_edge_down[:12])}")
    if resp.functional_pathways:
        top_pw = ", ".join(
            f"{p.pathway_name} ({p.score:+.2f})"
            for p in resp.functional_pathways[:5]
            if p.score is not None
        )
        if top_pw:
            lines.append(f"Offline Pathways:  {top_pw}")
    if resp.third_party_privacy_notice:
        lines.append(f"Privacy Notice: {resp.third_party_privacy_notice}")
    lines.append("")
    lines.append(resp.research_use_only_notice)
    return "\n".join(lines)


def _format_simulation_table(resp: SimulationResponse) -> str:
    pred = resp.prediction
    lines: list[str] = [
        f"PhenoCel Forward Simulation — modality={pred.spec.modality} | "
        f"context={pred.spec.context_id} | decoder={pred.spec.decoder_name}",
    ]
    lines.extend(_format_provenance_lines(pred.provenance))
    lines.append(
        f"Cache: hits={resp.cache_hits}, misses={resp.cache_misses} | "
        f"Stage 1 DEGs: {len(pred.stage1_up)} up, {len(pred.stage1_down)} down | "
        f"Stage 2 genes: {len(pred.genes)}"
    )
    triggered_suffix = (
        f" | triggered: {', '.join(pred.toxicity.stress_genes_triggered)}"
        if pred.toxicity.stress_genes_triggered
        else ""
    )
    lines.append(
        f"Toxicity Alert: severity={pred.toxicity.severity} "
        f"(viability_stress_score={pred.toxicity.viability_stress_score:.2f}, "
        f"pan_toxic={pred.toxicity.is_pan_toxic_confounder}){triggered_suffix}"
    )
    if pred.stage1_up:
        lines.append(f"Top Stage 1 Up:   {', '.join(pred.stage1_up[:10])}")
    if pred.stage1_down:
        lines.append(f"Top Stage 1 Down: {', '.join(pred.stage1_down[:10])}")

    if resp.search_results is not None:
        search_warnings = set(resp.search_results.warnings)
        extra_warnings = list(dict.fromkeys(w for w in resp.warnings if w not in search_warnings))
        if extra_warnings:
            lines.append("")
            lines.append("Simulation Warnings:")
            for warn in extra_warnings:
                lines.append(f"  ! {warn}")
        lines.append("")
        lines.append(_format_screening_table(resp.search_results))
    else:
        if resp.warnings:
            lines.append("")
            lines.append("Warnings:")
            for warn in dict.fromkeys(resp.warnings):
                lines.append(f"  ! {warn}")
        lines.append("")
        lines.append(resp.research_use_only_notice)
    return "\n".join(lines)


def _format_simulation_v2_table(resp: SimulationSummaryResponse) -> str:
    h = resp.artifact_handle
    lines = [
        f"PhenoCel v0.2 Simulation — artifact={h.artifact_id} | "
        f"modality={resp.spec.modality} | pack={resp.spec.pack_id} | "
        f"measured_genes={h.n_genes_measured}",
    ]
    lines.extend(_format_provenance_v2_lines(resp.provenance))
    lines.append(
        f"Confidence: {resp.confidence.status} | Viability: {resp.viability.severity} | "
        f"Cache: hits={resp.cache_hits}, misses={resp.cache_misses}"
    )
    if h.top_up:
        lines.append(f"Top Up:   {', '.join(h.top_up[:10])}")
    if h.top_down:
        lines.append(f"Top Down: {', '.join(h.top_down[:10])}")
    if resp.search_summary is not None:
        lines.append("")
        lines.append(_format_screening_v2_table(resp.search_summary))
    else:
        if resp.warnings:
            lines.append("")
            lines.append("Warnings:")
            for warn in resp.warnings:
                lines.append(f"  ! {warn}")
        lines.append("")
        lines.append(resp.research_use_only_notice)
    return "\n".join(lines)


def _format_export_text(resp: ExportReportResponse | ExportReportResponseV2) -> str:
    if isinstance(resp, ExportReportResponseV2):
        lines = [
            f"Exported HTML Report: {resp.output_path}",
            f"Title: {resp.title} | Results: {resp.n_results} | "
            f"Pack: {resp.provenance.pack_id}@{resp.provenance.pack_version}",
        ]
    else:
        lines = [
            f"Exported HTML Report: {resp.output_path}",
            f"Title: {resp.title} | Results: {resp.n_results} | "
            f"Context: {resp.context_id or 'n/a'}",
        ]
    if resp.warnings:
        for warn in resp.warnings:
            lines.append(f"  ! {warn}")
    lines.append(resp.research_use_only_notice)
    return "\n".join(lines)


def _handle_command_error(exc: Exception) -> NoReturn:
    if isinstance(
        exc,
        (
            IndexNotAvailableError,
            IndexIntegrityError,
            PackNotAvailableError,
            PackIntegrityError,
        ),
    ):
        _fail(str(exc), code=1)
    if isinstance(
        exc,
        (
            PackLicenseError,
            PackCoverageError,
            PackError,
            CoverageError,
            PermissionError,
            ValueError,
            KeyError,
            ValidationError,
            ImportError,
            NotImplementedError,
        ),
    ):
        _fail(str(exc), code=2)
    if isinstance(exc, OSError):
        _fail(str(exc), code=1)
    if type(exc).__name__ in (
        "BackendUnavailableError",
        "RemoteHTTPError",
        "PredictorUnavailableError",
        "PredictorError",
    ):
        _fail(str(exc), code=1)
    _fail(f"{type(exc).__name__}: {exc}", code=1)


# ----------------------------------------------------------------------
# Root Command 1: search (Mode A — Phenocopies)
# ----------------------------------------------------------------------


@app.command("search")
def search_cmd(
    gene: Annotated[
        str | None,
        typer.Option("--gene", "-g", help="HGNC gene symbol for CRISPRi knockdown."),
    ] = None,
    perturbation_id: Annotated[
        str | None,
        typer.Option(
            "--perturbation-id",
            "-p",
            help="Catalog perturbation_id, canonical name, or alias to mimic/reverse.",
        ),
    ] = None,
    pack: Annotated[
        str | None,
        typer.Option("--pack", help="Pack v2 ID (run `phenocel pack list` to inspect)."),
    ] = None,
    pack_version: Annotated[
        str | None,
        typer.Option("--pack-version", help="Optional explicit Pack v2 version."),
    ] = None,
    query_pack: Annotated[
        str | None,
        typer.Option("--query-pack", help="Optional source Pack v2 ID for cross-pack queries."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    context: Annotated[
        str | None,
        typer.Option(
            "--context", "-c", help="Legacy v0.1 cell context: k562_aligned or tahoe_solid."
        ),
    ] = None,
    direction: Annotated[
        str,
        typer.Option("--direction", "-d", help="Connectivity direction: mimic or reverse."),
    ] = "mimic",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Maximum number of ranked candidates to return."),
    ] = 25,
    rank_metric: Annotated[
        str | None,
        typer.Option(
            "--rank-metric",
            help="Metric: v2 wxsum|wxcos|xsum|pathway_ulm; v0.1 stage1_xsum|stage2_*.",
        ),
    ] = None,
    top_n: Annotated[
        int | None,
        typer.Option("--top-n", help="Top-N signature genes per polarity."),
    ] = None,
    cell_line: Annotated[
        list[str] | None,
        typer.Option("--cell-line", help="Filter Pack v2 query to cell line(s) (repeatable)."),
    ] = None,
    organ_scope: Annotated[
        str | None,
        typer.Option("--organ-scope", help="Optional Pack v2 organ scope label."),
    ] = None,
    dose_um: Annotated[
        float | None,
        typer.Option("--dose-um", help="Optional exact Pack v2 dose filter in uM."),
    ] = None,
    indication: Annotated[
        str,
        typer.Option("--indication", help="Indication policy: oncology|non_oncology|unspecified."),
    ] = "unspecified",
    collapse_by: Annotated[
        str,
        typer.Option("--collapse-by", help="Candidate collapse mode: none|scaffold|moa."),
    ] = "none",
    no_consensus: Annotated[
        bool,
        typer.Option("--no-consensus", help="Disable multi-line consensus scoring (Pack v2)."),
    ] = False,
    pathway_space: Annotated[
        bool,
        typer.Option("--pathway-space", help="Score in offline ULM pathway space (Pack v2)."),
    ] = False,
    allow_low_signal: Annotated[
        bool,
        typer.Option("--allow-low-signal", help="Return exploratory hits even when abstaining."),
    ] = False,
    allow_non_commercial: Annotated[
        bool,
        typer.Option("--allow-non-commercial", help="Opt in to academic_nc packs."),
    ] = False,
    max_promiscuity: Annotated[
        float | None,
        typer.Option("--max-promiscuity", help="Optional upper bound on promiscuity_score [0, 1]."),
    ] = None,
    clinical_phase: Annotated[
        list[str] | None,
        typer.Option("--clinical-phase", help="Filter by clinical phase (repeatable)."),
    ] = None,
    modality: Annotated[
        list[str] | None,
        typer.Option("--modality", help="Candidate modality filter (repeatable)."),
    ] = None,
    all_modalities: Annotated[
        bool,
        typer.Option("--all-modalities", help="Include all candidate modalities in ranking."),
    ] = False,
    exclude_high_toxicity: Annotated[
        bool,
        typer.Option("--exclude-high-toxicity", help="Exclude high-toxicity / pan-cytotoxic hits."),
    ] = False,
    no_strict_sign: Annotated[
        bool,
        typer.Option("--no-strict-sign", help="Allow opposite-sign tau scores in output."),
    ] = False,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override legacy v0.1 PhenoCel index root directory."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads for packs/indices."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Mode A: Discover small-molecule phenocopies or antagonists of a CRISPR/drug query."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
        route, target_id = _resolve_cli_route(
            pack=pack,
            context=context,
            index_root=index_root,
            pack_root=pack_root,
            default_legacy_context="k562_aligned",
        )
        dir_val = _parse_direction(direction)
    except ValueError as exc:
        _fail(str(exc), code=2)

    if route == "v2":
        try:
            metric_v2 = _parse_rank_metric_v2(rank_metric)
            ind_val = _parse_indication(indication)
            collapse_val = _parse_collapse_by(collapse_by)
            mods_v2 = _parse_modalities(modality, all_modalities=all_modalities)
            cell_lines_val = _split_str_args(cell_line)
        except ValueError as exc:
            _fail(str(exc), code=2)

        with _build_sdk(
            pack_root=pack_root,
            offline=offline,
            allow_non_commercial=allow_non_commercial,
        ) as client:
            try:
                resp_v2 = client.search(
                    pack=target_id,
                    version=pack_version,
                    gene=gene,
                    perturbation_id=perturbation_id,
                    query_pack=query_pack,
                    direction=dir_val,
                    rank_metric=metric_v2,
                    use_multiline_consensus=not no_consensus,
                    use_pathway_space=pathway_space,
                    strict_sign=not no_strict_sign,
                    top_k=top_k,
                    top_n=top_n,
                    cell_lines=cell_lines_val,
                    organ_scope=organ_scope,
                    dose_um=dose_um,
                    modalities=mods_v2,
                    clinical_phases=clinical_phase,
                    max_promiscuity=max_promiscuity,
                    indication=ind_val,
                    exclude_pan_cytotoxic=True if exclude_high_toxicity else None,
                    collapse_by=collapse_val,
                    allow_low_signal=allow_low_signal,
                    allow_non_commercial=allow_non_commercial,
                )
            except Exception as exc:
                _handle_command_error(exc)

        if fmt == "json":
            typer.echo(resp_v2.model_dump_json(indent=2))
        else:
            typer.echo(_format_screening_v2_table(resp_v2))
        return

    # Legacy v0.1 route
    try:
        ctx = _parse_context(target_id)
        metric_v01 = _parse_rank_metric_v01(rank_metric)
        mods_v01 = _parse_modalities(
            modality, all_modalities=all_modalities, default_if_none=["small_molecule"]
        )
        eff_top_n = DEFAULT_TOP_N if top_n is None else top_n
    except ValueError as exc:
        _fail(str(exc), code=2)

    svc = _build_service(index_root=index_root, offline=offline)
    try:
        resp_v01 = svc.search_phenocopies(
            gene_symbol=gene,
            perturbation_id=perturbation_id,
            context_id=ctx,
            direction=dir_val,
            top_k=top_k,
            rank_metric=metric_v01,
            top_n=eff_top_n,
            strict_sign=not no_strict_sign,
            max_promiscuity=max_promiscuity,
            modalities=mods_v01,
            clinical_phases=clinical_phase,
            exclude_high_toxicity=exclude_high_toxicity,
        )
    except Exception as exc:
        _handle_command_error(exc)
    finally:
        svc.close()

    if fmt == "json":
        typer.echo(resp_v01.model_dump_json(indent=2))
    else:
        typer.echo(_format_screening_table(resp_v01))


# ----------------------------------------------------------------------
# Root Command 2: reverse (Mode B — Disease Signature Reversal)
# ----------------------------------------------------------------------


@app.command("reverse")
def reverse_cmd(
    up: Annotated[
        list[str] | None,
        typer.Option(
            "--up", help="Disease up-regulated HGNC genes (repeatable or comma-separated)."
        ),
    ] = None,
    down: Annotated[
        list[str] | None,
        typer.Option(
            "--down", help="Disease down-regulated HGNC genes (repeatable or comma-separated)."
        ),
    ] = None,
    signature_file: Annotated[
        Path | None,
        typer.Option(
            "--signature-file",
            "-s",
            help="Path to JSON, DESeq2/edgeR/limma/scanpy/cell-eval2 TSV/CSV/Parquet signature.",
        ),
    ] = None,
    pack: Annotated[
        str | None,
        typer.Option("--pack", help="Pack v2 ID (run `phenocel pack list` to inspect)."),
    ] = None,
    pack_version: Annotated[
        str | None,
        typer.Option("--pack-version", help="Optional explicit Pack v2 version."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    context: Annotated[
        str | None,
        typer.Option(
            "--context", "-c", help="Legacy v0.1 cell context: tahoe_solid or k562_aligned."
        ),
    ] = None,
    direction: Annotated[
        str,
        typer.Option("--direction", "-d", help="Connectivity direction: reverse or mimic."),
    ] = "reverse",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Maximum number of ranked candidates to return."),
    ] = 25,
    rank_metric: Annotated[
        str | None,
        typer.Option(
            "--rank-metric",
            help="Metric: v2 wxsum|wxcos|xsum|pathway_ulm; v0.1 stage1_xsum|stage2_*.",
        ),
    ] = None,
    top_n: Annotated[
        int | None,
        typer.Option("--top-n", help="Top-N signature genes per polarity."),
    ] = None,
    cell_line: Annotated[
        list[str] | None,
        typer.Option("--cell-line", help="Filter Pack v2 query to cell line(s) (repeatable)."),
    ] = None,
    organ_scope: Annotated[
        str | None,
        typer.Option("--organ-scope", help="Optional Pack v2 organ scope label."),
    ] = None,
    dose_um: Annotated[
        float | None,
        typer.Option("--dose-um", help="Optional exact Pack v2 dose filter in uM."),
    ] = None,
    indication: Annotated[
        str,
        typer.Option("--indication", help="Indication policy: oncology|non_oncology|unspecified."),
    ] = "unspecified",
    collapse_by: Annotated[
        str,
        typer.Option("--collapse-by", help="Candidate collapse mode: none|scaffold|moa."),
    ] = "none",
    no_consensus: Annotated[
        bool,
        typer.Option("--no-consensus", help="Disable multi-line consensus scoring (Pack v2)."),
    ] = False,
    pathway_space: Annotated[
        bool,
        typer.Option("--pathway-space", help="Score in offline ULM pathway space (Pack v2)."),
    ] = False,
    allow_low_signal: Annotated[
        bool,
        typer.Option("--allow-low-signal", help="Return exploratory hits even when abstaining."),
    ] = False,
    allow_non_commercial: Annotated[
        bool,
        typer.Option("--allow-non-commercial", help="Opt in to academic_nc packs."),
    ] = False,
    max_promiscuity: Annotated[
        float | None,
        typer.Option("--max-promiscuity", help="Optional upper bound on promiscuity_score [0, 1]."),
    ] = None,
    clinical_phase: Annotated[
        list[str] | None,
        typer.Option("--clinical-phase", help="Filter by clinical phase (repeatable)."),
    ] = None,
    modality: Annotated[
        list[str] | None,
        typer.Option("--modality", help="Candidate modality filter (repeatable)."),
    ] = None,
    all_modalities: Annotated[
        bool,
        typer.Option("--all-modalities", help="Include all candidate modalities in ranking."),
    ] = False,
    exclude_high_toxicity: Annotated[
        bool,
        typer.Option("--exclude-high-toxicity", help="Exclude high-toxicity / pan-cytotoxic hits."),
    ] = False,
    no_strict_sign: Annotated[
        bool,
        typer.Option("--no-strict-sign", help="Allow opposite-sign tau scores in output."),
    ] = False,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override legacy v0.1 PhenoCel index root directory."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads for packs/indices."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Mode B: Screen compounds that reverse (tau < 0) an external disease signature."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
        route, target_id = _resolve_cli_route(
            pack=pack,
            context=context,
            index_root=index_root,
            pack_root=pack_root,
            default_legacy_context="tahoe_solid",
        )
        dir_val = _parse_direction(direction)
        up_genes_arg = _split_gene_args(up)
        down_genes_arg = _split_gene_args(down)
        if signature_file is not None and (up_genes_arg or down_genes_arg):
            raise ValueError("Provide either --signature-file OR --up/--down, not both.")
    except ValueError as exc:
        _fail(str(exc), code=2)

    if route == "v2":
        try:
            metric_v2 = _parse_rank_metric_v2(rank_metric)
            ind_val = _parse_indication(indication)
            collapse_val = _parse_collapse_by(collapse_by)
            mods_v2 = _parse_modalities(modality, all_modalities=all_modalities)
            cell_lines_val = _split_str_args(cell_line)
        except ValueError as exc:
            _fail(str(exc), code=2)

        with _build_sdk(
            pack_root=pack_root,
            offline=offline,
            allow_non_commercial=allow_non_commercial,
        ) as client:
            try:
                resp_v2 = client.reverse(
                    signature=signature_file,
                    pack=target_id,
                    version=pack_version,
                    up_genes=up_genes_arg if (up_genes_arg or down_genes_arg) else None,
                    down_genes=down_genes_arg if (up_genes_arg or down_genes_arg) else None,
                    direction=dir_val,
                    rank_metric=metric_v2,
                    use_multiline_consensus=not no_consensus,
                    use_pathway_space=pathway_space,
                    strict_sign=not no_strict_sign,
                    top_k=top_k,
                    top_n=top_n,
                    cell_lines=cell_lines_val,
                    organ_scope=organ_scope,
                    dose_um=dose_um,
                    modalities=mods_v2,
                    clinical_phases=clinical_phase,
                    max_promiscuity=max_promiscuity,
                    indication=ind_val,
                    exclude_pan_cytotoxic=True if exclude_high_toxicity else None,
                    collapse_by=collapse_val,
                    allow_low_signal=allow_low_signal,
                    allow_non_commercial=allow_non_commercial,
                )
            except Exception as exc:
                _handle_command_error(exc)

        if fmt == "json":
            typer.echo(resp_v2.model_dump_json(indent=2))
        else:
            typer.echo(_format_screening_v2_table(resp_v2))
        return

    # Legacy v0.1 route
    try:
        ctx = _parse_context(target_id)
        metric_v01 = _parse_rank_metric_v01(rank_metric)
        mods_v01 = _parse_modalities(
            modality, all_modalities=all_modalities, default_if_none=["small_molecule"]
        )
        eff_top_n = DEFAULT_TOP_N if top_n is None else top_n

        file_up: list[str] | None = None
        file_down: list[str] | None = None
        lfc_map: dict[str, float] | None = None
        if signature_file is not None:
            file_up, file_down, lfc_map = _load_signature_file(signature_file)
        else:
            file_up = up_genes_arg if (up_genes_arg or down_genes_arg) else None
            file_down = down_genes_arg if (up_genes_arg or down_genes_arg) else None
    except FileNotFoundError as exc:
        _fail(str(exc), code=1)
    except ValueError as exc:
        _fail(str(exc), code=2)

    svc = _build_service(index_root=index_root, offline=offline)
    try:
        resp_v01 = svc.reverse_disease_signature(
            up_genes=file_up,
            down_genes=file_down,
            lfc_map=lfc_map,
            context_id=ctx,
            direction=dir_val,
            top_k=top_k,
            rank_metric=metric_v01,
            top_n=eff_top_n,
            strict_sign=not no_strict_sign,
            max_promiscuity=max_promiscuity,
            modalities=mods_v01,
            clinical_phases=clinical_phase,
            exclude_high_toxicity=exclude_high_toxicity,
        )
    except Exception as exc:
        _handle_command_error(exc)
    finally:
        svc.close()

    if fmt == "json":
        typer.echo(resp_v01.model_dump_json(indent=2))
    else:
        typer.echo(_format_screening_table(resp_v01))


# ----------------------------------------------------------------------
# Root Command 3: target (Mode C — Target Modulation)
# ----------------------------------------------------------------------


@app.command("target")
def target_cmd(
    gene: Annotated[
        list[str],
        typer.Option(
            "--gene",
            "-g",
            help="Target HGNC gene symbol(s) to modulate (repeatable or comma-separated).",
        ),
    ],
    direction: Annotated[
        str,
        typer.Option("--direction", "-d", help="Desired modulation direction: up or down."),
    ] = "down",
    pack: Annotated[
        str | None,
        typer.Option("--pack", help="Pack v2 ID (run `phenocel pack list` to inspect)."),
    ] = None,
    pack_version: Annotated[
        str | None,
        typer.Option("--pack-version", help="Optional explicit Pack v2 version."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    context: Annotated[
        str | None,
        typer.Option(
            "--context", "-c", help="Legacy v0.1 cell context: tahoe_solid or k562_aligned."
        ),
    ] = None,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Maximum number of ranked candidates to return."),
    ] = 25,
    delta_min: Annotated[
        float,
        typer.Option("--delta-min", help="Minimum target modulation magnitude (Pack v2 Mode C)."),
    ] = DEFAULT_MODE_C_DELTA_MIN,
    dose_um: Annotated[
        float | None,
        typer.Option("--dose-um", help="Optional exact Pack v2 dose filter in uM."),
    ] = None,
    indication: Annotated[
        str,
        typer.Option("--indication", help="Indication policy: oncology|non_oncology|unspecified."),
    ] = "unspecified",
    collapse_by: Annotated[
        str,
        typer.Option("--collapse-by", help="Candidate collapse mode: none|scaffold|moa."),
    ] = "none",
    allow_low_signal: Annotated[
        bool,
        typer.Option("--allow-low-signal", help="Return exploratory hits even when abstaining."),
    ] = False,
    allow_non_commercial: Annotated[
        bool,
        typer.Option("--allow-non-commercial", help="Opt in to academic_nc packs."),
    ] = False,
    min_specificity: Annotated[
        float | None,
        typer.Option("--min-specificity", help="Optional minimum specificity (legacy v0.1)."),
    ] = None,
    max_promiscuity: Annotated[
        float | None,
        typer.Option("--max-promiscuity", help="Optional upper bound on promiscuity_score [0, 1]."),
    ] = None,
    clinical_phase: Annotated[
        list[str] | None,
        typer.Option("--clinical-phase", help="Filter by clinical phase (repeatable)."),
    ] = None,
    modality: Annotated[
        list[str] | None,
        typer.Option("--modality", help="Candidate modality filter (default: small_molecule)."),
    ] = None,
    all_modalities: Annotated[
        bool,
        typer.Option("--all-modalities", help="Include all candidate modalities in ranking."),
    ] = False,
    exclude_high_toxicity: Annotated[
        bool,
        typer.Option("--exclude-high-toxicity", help="Exclude high-toxicity / pan-cytotoxic hits."),
    ] = False,
    no_strict_sign: Annotated[
        bool,
        typer.Option("--no-strict-sign", help="Allow non-positive specificity (legacy v0.1)."),
    ] = False,
    controls_sample: Annotated[
        Path | None,
        typer.Option(
            "--controls-sample",
            help="Optional local controls_sample.json path (legacy v0.1).",
        ),
    ] = None,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override legacy v0.1 PhenoCel index root directory."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads for packs/indices."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Mode C: Find compounds modulating target gene(s) with off-target specificity control."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
        route, target_id = _resolve_cli_route(
            pack=pack,
            context=context,
            index_root=index_root,
            pack_root=pack_root,
            default_legacy_context="tahoe_solid",
        )
        dir_val = _parse_target_direction(direction)
        genes = _split_gene_args(gene)
        if not genes:
            raise ValueError("Provide at least one target gene via --gene.")
    except ValueError as exc:
        _fail(str(exc), code=2)

    if route == "v2":
        try:
            ind_val = _parse_indication(indication)
            collapse_val = _parse_collapse_by(collapse_by)
            mods_v2 = _parse_modalities(
                modality, all_modalities=all_modalities, default_if_none=["small_molecule"]
            )
        except ValueError as exc:
            _fail(str(exc), code=2)

        with _build_sdk(
            pack_root=pack_root,
            offline=offline,
            allow_non_commercial=allow_non_commercial,
        ) as client:
            try:
                resp_v2 = client.target(
                    genes,
                    pack=target_id,
                    version=pack_version,
                    direction=dir_val,
                    delta_min=delta_min,
                    top_k=top_k,
                    dose_um=dose_um,
                    modalities=mods_v2,
                    clinical_phases=clinical_phase,
                    max_promiscuity=max_promiscuity,
                    indication=ind_val,
                    exclude_pan_cytotoxic=True if exclude_high_toxicity else None,
                    collapse_by=collapse_val,
                    allow_low_signal=allow_low_signal,
                    allow_non_commercial=allow_non_commercial,
                )
            except Exception as exc:
                _handle_command_error(exc)

        if fmt == "json":
            typer.echo(resp_v2.model_dump_json(indent=2))
        else:
            typer.echo(_format_screening_v2_table(resp_v2))
        return

    # Legacy v0.1 route
    try:
        ctx = _parse_context(target_id)
        mods_v01 = _parse_modalities(
            modality, all_modalities=all_modalities, default_if_none=["small_molecule"]
        )
    except ValueError as exc:
        _fail(str(exc), code=2)

    svc = _build_service(
        index_root=index_root,
        offline=offline,
        controls_sample=controls_sample,
    )
    try:
        resp_v01 = svc.find_target_modulators(
            genes,
            direction=dir_val,
            context_id=ctx,
            top_k=top_k,
            strict_sign=not no_strict_sign,
            min_specificity=min_specificity,
            max_promiscuity=max_promiscuity,
            modalities=mods_v01,
            clinical_phases=clinical_phase,
            exclude_high_toxicity=exclude_high_toxicity,
        )
    except Exception as exc:
        _handle_command_error(exc)
    finally:
        svc.close()

    if fmt == "json":
        typer.echo(resp_v01.model_dump_json(indent=2))
    else:
        typer.echo(_format_screening_table(resp_v01))


# ----------------------------------------------------------------------
# Root Command 4: explain (O(1) Modes A/B/C Explanation, Air-Gapped Default)
# ----------------------------------------------------------------------


@app.command("explain")
def explain_cmd(
    pack: Annotated[
        str,
        typer.Option("--pack", help="Pack v2 ID (required; zero silent substitution)."),
    ],
    candidate_id: Annotated[
        str,
        typer.Option("--candidate-id", help="Candidate perturbation_id to explain in O(1)."),
    ],
    gene: Annotated[
        str | None,
        typer.Option("--gene", "-g", help="Mode A query CRISPR gene symbol."),
    ] = None,
    perturbation_id: Annotated[
        str | None,
        typer.Option("--perturbation-id", "-p", help="Mode A query perturbation_id."),
    ] = None,
    up: Annotated[
        list[str] | None,
        typer.Option("--up", help="Mode B up-regulated genes (repeatable or comma-separated)."),
    ] = None,
    down: Annotated[
        list[str] | None,
        typer.Option("--down", help="Mode B down-regulated genes (repeatable or comma-separated)."),
    ] = None,
    signature_file: Annotated[
        Path | None,
        typer.Option("--signature-file", "-s", help="Mode B signature file (JSON/TSV/CSV)."),
    ] = None,
    target_gene: Annotated[
        list[str] | None,
        typer.Option("--target-gene", help="Mode C target gene(s) (repeatable/comma-separated)."),
    ] = None,
    target_direction: Annotated[
        str,
        typer.Option("--target-direction", help="Mode C target direction: up or down."),
    ] = "down",
    direction: Annotated[
        str | None,
        typer.Option("--direction", "-d", help="Mode A/B direction: mimic or reverse."),
    ] = None,
    rank_metric: Annotated[
        str,
        typer.Option("--rank-metric", help="Pack v2 metric: wxsum|wxcos|xsum|pathway_ulm."),
    ] = "wxsum",
    cell_line: Annotated[
        list[str] | None,
        typer.Option("--cell-line", help="Optional cell line(s) filter."),
    ] = None,
    organ_scope: Annotated[
        str | None,
        typer.Option("--organ-scope", help="Optional organ scope label."),
    ] = None,
    indication: Annotated[
        str,
        typer.Option("--indication", help="Indication policy: oncology|non_oncology|unspecified."),
    ] = "unspecified",
    no_consensus: Annotated[
        bool,
        typer.Option("--no-consensus", help="Disable multi-line consensus scoring."),
    ] = False,
    pathway_space: Annotated[
        bool,
        typer.Option("--pathway-space", help="Explain in offline ULM pathway space."),
    ] = False,
    enrichment: Annotated[
        str,
        typer.Option(
            "--enrichment",
            help="Enrichment provider: offline (default) | enrichr | gprofiler | none.",
        ),
    ] = "offline",
    include_literature: Annotated[
        bool,
        typer.Option("--include-literature", help="Opt in to Europe PMC literature co-mentions."),
    ] = False,
    enrichr_library: Annotated[
        str,
        typer.Option("--enrichr-library", help="Enrichr library name when --enrichment enrichr."),
    ] = "MSigDB_Hallmark_2020",
    enrichment_top_n: Annotated[
        int,
        typer.Option("--enrichment-top-n", help="Top external enrichment terms to return."),
    ] = 10,
    literature_page_size: Annotated[
        int,
        typer.Option("--literature-page-size", help="Max Europe PMC literature hits."),
    ] = 5,
    pack_version: Annotated[
        str | None,
        typer.Option("--pack-version", help="Optional explicit Pack v2 version."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    allow_non_commercial: Annotated[
        bool,
        typer.Option("--allow-non-commercial", help="Opt in to academic_nc packs."),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads/calls."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """O(1) biological explanation for a single candidate across Modes A, B, and C."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
        metric_v2 = _parse_rank_metric_v2(rank_metric)
        ind_val = _parse_indication(indication)
        tdir_val = _parse_target_direction(target_direction)
        dir_val: Direction | None = _parse_direction(direction) if direction is not None else None
        cell_lines_val = _split_str_args(cell_line)
        target_genes_arg = _split_gene_args(target_gene) or None
        up_genes_arg = _split_gene_args(up)
        down_genes_arg = _split_gene_args(down)

        file_up: list[str] | None = None
        file_down: list[str] | None = None
        lfc_map: dict[str, float] | None = None
        if signature_file is not None:
            if up_genes_arg or down_genes_arg:
                raise ValueError("Provide either --signature-file OR --up/--down, not both.")
            if signature_file.suffix.lower() == ".json":
                file_up, file_down, lfc_map = _load_signature_file(signature_file)
            else:
                from phenocel.ids import get_default_id_bridge
                from phenocel.io import load_signature_from_table

                loaded_sig = load_signature_from_table(
                    signature_file,
                    bridge=get_default_id_bridge(),
                )
                if loaded_sig.is_quantitative and loaded_sig.lfc:
                    lfc_map = dict(loaded_sig.lfc)
                else:
                    file_up = list(loaded_sig.up_genes)
                    file_down = list(loaded_sig.down_genes)
        elif up_genes_arg or down_genes_arg:
            file_up = up_genes_arg
            file_down = down_genes_arg
    except FileNotFoundError as exc:
        _fail(str(exc), code=1)
    except ValueError as exc:
        _fail(str(exc), code=2)

    with _build_sdk(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        try:
            resp = client.explain(
                candidate_id=candidate_id,
                pack=pack,
                version=pack_version,
                gene=gene,
                perturbation_id=perturbation_id,
                up_genes=file_up,
                down_genes=file_down,
                lfc_map=lfc_map,
                target_genes=target_genes_arg,
                target_direction=tdir_val,
                direction=dir_val,
                rank_metric=metric_v2,
                use_multiline_consensus=not no_consensus,
                use_pathway_space=pathway_space,
                cell_lines=cell_lines_val,
                organ_scope=organ_scope,
                indication=ind_val,
                allow_non_commercial=allow_non_commercial,
                enrichment_provider=enrichment,
                include_literature=include_literature,
                enrichr_library=enrichr_library,
                enrichment_top_n=enrichment_top_n,
                literature_page_size=literature_page_size,
            )
        except Exception as exc:
            _handle_command_error(exc)

    if fmt == "json":
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(_format_explain_v2_table(resp))


# ----------------------------------------------------------------------
# Root Command 5: simulate (Forward Simulation — v0.2 Pack + Legacy v0.1)
# ----------------------------------------------------------------------


@app.command("simulate")
def simulate_cmd(
    modality: Annotated[
        str,
        typer.Option(
            "--modality",
            "-m",
            help="Perturbation modality: small_molecule|crispr_knockdown|cytokine|clinical.",
        ),
    ] = "small_molecule",
    pack: Annotated[
        str | None,
        typer.Option("--pack", help="Pack v2 target pack_id for Layer 2/3 simulation."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    predictor_id: Annotated[
        str,
        typer.Option("--predictor", help="Layer 2/3 predictor plugin ID (default: cellgemma-e4b)."),
    ] = "cellgemma-e4b",
    cell_line: Annotated[
        str | None,
        typer.Option("--cell-line", help="Optional cell line for Pack v2 simulation."),
    ] = None,
    search_pack: Annotated[
        str | None,
        typer.Option("--search-pack", help="Optional Pack v2 ID to search the simulated profile."),
    ] = None,
    indication: Annotated[
        str,
        typer.Option("--indication", help="Indication policy: oncology|non_oncology|unspecified."),
    ] = "unspecified",
    allow_non_commercial: Annotated[
        bool,
        typer.Option("--allow-non-commercial", help="Opt in to academic_nc packs/predictors."),
    ] = False,
    context: Annotated[
        str | None,
        typer.Option(
            "--context", "-c", help="Legacy v0.1 cell context: tahoe_solid or k562_aligned."
        ),
    ] = None,
    decoder: Annotated[
        str | None,
        typer.Option("--decoder", help="Stage 2 decoder name (defaults to tahoe or k562)."),
    ] = None,
    drug_name: Annotated[
        str | None,
        typer.Option("--drug-name", help="Canonical drug name (for small_molecule)."),
    ] = None,
    smiles: Annotated[
        str | None,
        typer.Option("--smiles", help="Canonical SMILES string (for small_molecule)."),
    ] = None,
    concentration_um: Annotated[
        float | None,
        typer.Option("--concentration-um", help="Concentration in uM (for small_molecule)."),
    ] = None,
    gene: Annotated[
        str | None,
        typer.Option("--gene", "-g", help="HGNC gene symbol (for crispr_knockdown / cytokine)."),
    ] = None,
    treatment_name: Annotated[
        str | None,
        typer.Option("--treatment-name", help="Clinical treatment label (for clinical modality)."),
    ] = None,
    spec_file: Annotated[
        Path | None,
        typer.Option(
            "--spec-file",
            help="Optional JSON file with a complete PerturbationSpec or PerturbationSpecV2.",
        ),
    ] = None,
    n_repeats: Annotated[
        int,
        typer.Option("--n-repeats", help="Number of stochastic Stage 1 repeats (default: 5)."),
    ] = 5,
    temperature: Annotated[
        float,
        typer.Option("--temperature", help="Stage 1 sampling temperature (default: 0.7)."),
    ] = 0.7,
    max_new_tokens: Annotated[
        int,
        typer.Option("--max-new-tokens", help="Stage 1 token budget (default: 4096)."),
    ] = 4096,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Optional sampling seed."),
    ] = None,
    search_index: Annotated[
        bool,
        typer.Option("--search-index", help="Search the simulated profile (legacy v0.1)."),
    ] = False,
    search_direction: Annotated[
        str,
        typer.Option("--search-direction", help="Search direction: mimic or reverse."),
    ] = "mimic",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Top-K matches when searching the simulated profile."),
    ] = 25,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass local Stage 1 inference cache."),
    ] = False,
    assets_dir: Annotated[
        Path | None,
        typer.Option(
            "--assets-dir", help="Local directory with controls_sample.json and decoders."
        ),
    ] = None,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override legacy v0.1 PhenoCel index root directory."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads for assets/packs/indices."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Run forward perturbation simulation (Pack v2 predictor plugin or legacy v0.1 backend)."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
        search_dir = _parse_direction(search_direction)
    except ValueError as exc:
        _fail(str(exc), code=2)

    if pack is not None and (context is not None or index_root is not None):
        _fail(
            "Provide either --pack <pack_id> (v0.2, with --pack-root) OR "
            "--context/--index-root (legacy v0.1), not both.",
            code=2,
        )
    if pack is None and (context is not None or index_root is not None) and pack_root is not None:
        _fail(
            "Cannot combine --pack-root (v0.2) with legacy --context/--index-root; "
            "pass --pack <pack_id> instead.",
            code=2,
        )

    # Detect Pack v2 simulation route: explicit --pack OR spec_file with pack_id.
    is_v2 = pack is not None
    raw_spec_data: Any = None
    if spec_file is not None:
        try:
            if not spec_file.is_file():
                raise FileNotFoundError(f"Spec file not found: {spec_file}")
            raw_spec_data = json.loads(spec_file.read_text(encoding="utf-8"))
            if isinstance(raw_spec_data, dict) and "pack_id" in raw_spec_data:
                is_v2 = True
        except FileNotFoundError as exc:
            _fail(str(exc), code=1)
        except (ValueError, json.JSONDecodeError) as exc:
            _fail(str(exc), code=2)

    if is_v2:
        try:
            ind_val = _parse_indication(indication)
            if raw_spec_data is not None:
                spec_v2 = PerturbationSpecV2.model_validate(raw_spec_data)
            else:
                assert pack is not None
                cleaned_mod = modality.strip()
                if cleaned_mod not in _VALID_MODALITIES:
                    raise ValueError(
                        f"Unsupported modality {modality!r}; expected one of "
                        f"{sorted(_VALID_MODALITIES)}"
                    )
                spec_v2 = PerturbationSpecV2(
                    modality=cast(Modality, cleaned_mod),
                    pack_id=pack.strip(),
                    cell_line=cell_line,
                    decoder_name=decoder,
                    drug_name=drug_name,
                    smiles=smiles,
                    concentration_um=concentration_um,
                    gene_symbol=gene,
                    treatment_name=treatment_name,
                )
        except (ValueError, ValidationError) as exc:
            _fail(str(exc), code=2)

        with _build_sdk(
            pack_root=pack_root,
            offline=offline,
            allow_non_commercial=allow_non_commercial,
        ) as client:
            try:
                resp_v2 = client.simulate(
                    spec_v2,
                    predictor_id=predictor_id,
                    indication=ind_val,
                    use_cache=not no_cache,
                    n_repeats=n_repeats,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    allow_non_commercial=allow_non_commercial,
                    search_pack=search_pack,
                    search_direction=search_dir,
                    top_k=top_k,
                )
            except Exception as exc:
                _handle_command_error(exc)

        if fmt == "json":
            typer.echo(resp_v2.model_dump_json(indent=2))
        else:
            typer.echo(_format_simulation_v2_table(resp_v2))
        return

    # Legacy v0.1 route (requires --context, --index-root, or v0.1 --spec-file).
    if context is None and index_root is None and raw_spec_data is None:
        _fail(
            "No pack or context specified (zero silent substitution). Pass --pack <pack_id> "
            "(run `phenocel pack list`) or --context <context_id> for legacy v0.1.",
            code=2,
        )

    try:
        if raw_spec_data is not None:
            spec = PerturbationSpec.model_validate(raw_spec_data)
        else:
            ctx = _parse_context(context if context is not None else "tahoe_solid")
            cleaned_mod = modality.strip()
            if cleaned_mod not in _VALID_MODALITIES:
                raise ValueError(
                    f"Unsupported modality {modality!r}; expected one of "
                    f"{sorted(_VALID_MODALITIES)}"
                )
            mod_val = cast(Modality, cleaned_mod)
            if decoder is None:
                dec_str = (
                    "k562"
                    if (ctx == "k562_aligned" and mod_val == "crispr_knockdown")
                    else "tahoe"
                )
            else:
                dec_str = decoder.strip().lower()
            if dec_str not in _VALID_DECODERS:
                raise ValueError(
                    f"Unsupported decoder {decoder!r}; expected one of {sorted(_VALID_DECODERS)}"
                )
            dec_val = cast(DecoderName, dec_str)
            spec = PerturbationSpec(
                modality=mod_val,
                context_id=ctx,
                decoder_name=dec_val,
                drug_name=drug_name,
                smiles=smiles,
                concentration_um=concentration_um,
                gene_symbol=gene,
                treatment_name=treatment_name,
            )
    except (ValueError, ValidationError) as exc:
        _fail(str(exc), code=2)

    svc = _build_service(index_root=index_root, offline=offline, assets_dir=assets_dir)

    async def _run() -> SimulationResponse:
        try:
            return await svc.simulate_perturbation(
                spec,
                n_repeats=n_repeats,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                use_cache=not no_cache,
                search_index=search_index,
                search_direction=search_dir,
                top_k=top_k,
            )
        finally:
            await svc.aclose()

    try:
        resp_v01 = asyncio.run(_run())
    except Exception as exc:
        _handle_command_error(exc)

    if fmt == "json":
        typer.echo(resp_v01.model_dump_json(indent=2))
    else:
        typer.echo(_format_simulation_table(resp_v01))


# ----------------------------------------------------------------------
# Root Command 6: serve-mcp (FastMCP Server)
# ----------------------------------------------------------------------


@app.command("serve-mcp")
def serve_mcp_cmd(
    transport: Annotated[
        str,
        typer.Option("--transport", help="MCP transport: stdio or streamable-http."),
    ] = "stdio",
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host for streamable-http transport."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", help="Bind port for streamable-http transport."),
    ] = 8000,
    path: Annotated[
        str,
        typer.Option("--path", help="HTTP path for streamable-http transport."),
    ] = "/mcp",
    pack_root: Annotated[
        Path | None,
        typer.Option(
            "--pack-root",
            help="Override local PhenoCel Pack v2 root directory (MCP v2).",
        ),
    ] = None,
    report_dir: Annotated[
        Path | None,
        typer.Option(
            "--report-dir",
            help="Sandboxed HTML report output directory (overrides PHENOCEL_REPORT_DIR; MCP v2).",
        ),
    ] = None,
    allow_non_commercial: Annotated[
        bool,
        typer.Option(
            "--allow-non-commercial",
            help="Opt in to academic_nc packs and predictors (MCP v2).",
        ),
    ] = False,
    max_artifacts: Annotated[
        int | None,
        typer.Option(
            "--max-artifacts",
            help="Maximum session artifacts retained in LRU cache (default: 32; MCP v2).",
        ),
    ] = None,
    legacy_v01: Annotated[
        bool,
        typer.Option(
            "--legacy-v01",
            help="Serve the frozen v0.1 6-tool MCP server instead of hardened MCP v2.",
        ),
    ] = False,
    index_root: Annotated[
        Path | None,
        typer.Option(
            "--index-root",
            help="Override local legacy v0.1 index root directory (implies --legacy-v01).",
        ),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable external network requests."),
    ] = False,
    show_banner: Annotated[
        bool,
        typer.Option("--show-banner", help="Display FastMCP banner on stderr."),
    ] = False,
) -> None:
    """Start the ``phenocel-mcp`` FastMCP server (v0.2 Pack Engine default; requires ``[mcp]``)."""
    cleaned_transport = transport.strip().lower()
    if cleaned_transport not in ("stdio", "streamable-http"):
        _fail(
            f"Unsupported transport {transport!r}; expected 'stdio' or 'streamable-http'",
            code=2,
        )
    typed_transport: Literal["stdio", "streamable-http"] = (
        "stdio" if cleaned_transport == "stdio" else "streamable-http"
    )

    use_legacy = bool(legacy_v01 or index_root is not None)
    has_v2_opts = bool(
        pack_root is not None
        or report_dir is not None
        or allow_non_commercial
        or max_artifacts is not None
    )
    if use_legacy and has_v2_opts:
        _fail(
            "Cannot combine legacy v0.1 options (--legacy-v01 / --index-root) with "
            "MCP v2 options (--pack-root / --report-dir / --allow-non-commercial / "
            "--max-artifacts).",
            code=2,
        )

    from phenocel.mcp.server import run_server

    if use_legacy:
        svc = _build_service(index_root=index_root, offline=offline)
        try:
            run_server(
                transport=typed_transport,
                host=host,
                port=port,
                path=path,
                show_banner=show_banner,
                service=svc,
            )
        except Exception as exc:
            _handle_command_error(exc)
        finally:
            try:
                asyncio.run(svc.aclose())
            except RuntimeError:
                svc.close()
        return

    from phenocel.mcp.artifacts import DEFAULT_MAX_ARTIFACTS, SessionArtifactStore

    eff_max_artifacts = DEFAULT_MAX_ARTIFACTS if max_artifacts is None else max_artifacts
    try:
        store = SessionArtifactStore(max_entries=eff_max_artifacts)
    except ValueError as exc:
        _fail(str(exc), code=2)

    sdk = _build_sdk(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    )
    try:
        run_server(
            transport=typed_transport,
            host=host,
            port=port,
            path=path,
            show_banner=show_banner,
            service=sdk,
            artifact_store=store,
            report_dir=report_dir,
        )
    except Exception as exc:
        _handle_command_error(exc)
    finally:
        try:
            asyncio.run(sdk.aclose())
        except RuntimeError:
            sdk.close()


# ----------------------------------------------------------------------
# Root Command 7: export-report (HTML Report Export — v0.2 + Legacy v0.1)
# ----------------------------------------------------------------------


def _is_v2_report_payload(raw_payload: Any) -> bool:
    if not isinstance(raw_payload, dict):
        return False
    prov = raw_payload.get("provenance")
    return isinstance(prov, dict) and "pack_id" in prov and "evidence_tier" in prov


def _parse_v2_report_payload(
    raw_payload: dict[str, Any],
) -> ScreeningResponseV2 | SimulationSummaryResponse | ExplainMatchResponseV2:
    if "artifact_handle" in raw_payload:
        return SimulationSummaryResponse.model_validate(raw_payload)
    if "candidate" in raw_payload and "query_label" in raw_payload:
        return ExplainMatchResponseV2.model_validate(raw_payload)
    return ScreeningResponseV2.model_validate(raw_payload)


@app.command("export-report")
def export_report_cmd(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help=(
                "Path to a JSON file emitted by "
                "`phenocel search|reverse|target|explain|simulate`."
            ),
        ),
    ],
    output_path: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination path for the self-contained HTML report."),
    ],
    title: Annotated[
        str,
        typer.Option("--title", help="Report title shown in the HTML header."),
    ] = "PhenoCel Screening Report",
    explanation_path: Annotated[
        Path | None,
        typer.Option("--explanation", help="Optional ExplainMatchResponse JSON file to embed."),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: text or json."),
    ] = "text",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Export a self-contained HTML report from a PhenoCel JSON screening or simulation output."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("text", "json"))
        if not input_path.is_file():
            raise FileNotFoundError(f"Input JSON file not found: {input_path}")
        raw_payload = json.loads(input_path.read_text(encoding="utf-8"))

        raw_explanation: Any = None
        if explanation_path is not None:
            if not explanation_path.is_file():
                raise FileNotFoundError(f"Explanation JSON file not found: {explanation_path}")
            raw_explanation = json.loads(explanation_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        _fail(str(exc), code=1)
    except (ValueError, json.JSONDecodeError) as exc:
        _fail(str(exc), code=2)

    if _is_v2_report_payload(raw_payload):
        try:
            typed_payload = _parse_v2_report_payload(raw_payload)
            typed_expl = (
                ExplainMatchResponseV2.model_validate(raw_explanation)
                if raw_explanation is not None
                else None
            )
            with _build_sdk(offline=True) as client:
                resp_v2 = client.export_report(
                    typed_payload,
                    output_path,
                    title=title,
                    explanation=typed_expl,
                )
        except Exception as exc:
            _handle_command_error(exc)

        if fmt == "json":
            typer.echo(resp_v2.model_dump_json(indent=2))
        else:
            typer.echo(_format_export_text(resp_v2))
        return

    # Legacy v0.1 route
    svc = _build_service(offline=True)
    try:
        resp_v01 = svc.export_report(
            raw_payload,
            output_path,
            title=title,
            explanation=raw_explanation,
        )
    except Exception as exc:
        _handle_command_error(exc)
    finally:
        svc.close()

    if fmt == "json":
        typer.echo(resp_v01.model_dump_json(indent=2))
    else:
        typer.echo(_format_export_text(resp_v01))


# ----------------------------------------------------------------------
# Pack v2 Subgroup: pack (list | pull | inspect | build | import lincs)
# ----------------------------------------------------------------------


@pack_app.command("list")
def pack_list_cmd(
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    allow_non_commercial: Annotated[
        bool,
        typer.Option("--allow-non-commercial", help="Include academic_nc packs in listing."),
    ] = False,
    no_remote: Annotated[
        bool,
        typer.Option("--no-remote", help="Exclude remote catalog entries."),
    ] = False,
    no_local_imports: Annotated[
        bool,
        typer.Option("--no-local-imports", help="Exclude local_import_only packs."),
    ] = False,
    include_v01: Annotated[
        bool,
        typer.Option("--include-v01", help="Include frozen v0.1 indices (requires NC opt-in)."),
    ] = False,
    evidence_tier: Annotated[
        list[str] | None,
        typer.Option("--evidence-tier", help="Filter by evidence_tier (repeatable)."),
    ] = None,
    license_tier: Annotated[
        list[str] | None,
        typer.Option("--license-tier", help="Filter by license_tier (repeatable)."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Inspect local packs without network access."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """List installed and available PhenoCel Pack v2 datasets with coverage and licensing."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
        ev_tiers: list[EvidenceTier] | None = None
        if evidence_tier:
            ev_tiers = []
            for raw_ev in evidence_tier:
                cleaned = raw_ev.strip()
                if cleaned not in _VALID_EVIDENCE_TIERS:
                    raise ValueError(f"Unsupported evidence_tier {raw_ev!r}")
                ev_tiers.append(cast(EvidenceTier, cleaned))
        lic_tiers: list[LicenseTier] | None = None
        if license_tier:
            lic_tiers = []
            for raw_lic in license_tier:
                cleaned = raw_lic.strip()
                if cleaned not in _VALID_LICENSE_TIERS:
                    raise ValueError(f"Unsupported license_tier {raw_lic!r}")
                lic_tiers.append(cast(LicenseTier, cleaned))
    except ValueError as exc:
        _fail(str(exc), code=2)

    with _build_sdk(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        try:
            resp = client.list_packs(
                allow_non_commercial=allow_non_commercial,
                include_local_imports=not no_local_imports,
                include_remote=not no_remote,
                include_v01=include_v01,
                evidence_tiers=ev_tiers,
                license_tiers=lic_tiers,
            )
        except Exception as exc:
            _handle_command_error(exc)

    if fmt == "json":
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(_format_pack_list_table(resp))


@pack_app.command("pull")
def pack_pull_cmd(
    pack_id: Annotated[str, typer.Argument(help="Pack v2 identifier to pull or verify locally.")],
    version: Annotated[
        str | None,
        typer.Option("--version", help="Optional explicit Pack v2 version."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    repo_id: Annotated[
        str | None,
        typer.Option("--repo-id", help="Override Hugging Face Datasets repository ID."),
    ] = None,
    allow_non_commercial: Annotated[
        bool,
        typer.Option("--allow-non-commercial", help="Opt in to academic_nc packs."),
    ] = False,
    no_verify_sha256: Annotated[
        bool,
        typer.Option("--no-verify-sha256", help="Skip full SHA-256 verification on local files."),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Verify local availability without network downloads."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Download and SHA-256 verify a Pack v2 dataset locally."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
    except ValueError as exc:
        _fail(str(exc), code=2)

    with _build_sdk(
        pack_root=pack_root,
        repo_id=repo_id,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        try:
            pack_dir = client.pull_pack(
                pack_id,
                version=version,
                allow_non_commercial=allow_non_commercial,
                verify_sha256=not no_verify_sha256,
            )
        except Exception as exc:
            _handle_command_error(exc)

    payload = {
        "pack_id": pack_id,
        "version": version,
        "pack_dir": str(pack_dir),
        "verified_sha256": not no_verify_sha256,
    }
    if fmt == "json":
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(
            f"Pack ready: {pack_id} at {pack_dir} (sha256_verified={not no_verify_sha256})"
        )


@pack_app.command("inspect")
def pack_inspect_cmd(
    pack_id: Annotated[str, typer.Argument(help="Pack v2 identifier to inspect.")],
    version: Annotated[
        str | None,
        typer.Option("--version", help="Optional explicit Pack v2 version."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    allow_non_commercial: Annotated[
        bool,
        typer.Option("--allow-non-commercial", help="Opt in to academic_nc packs."),
    ] = False,
    verify_sha256: Annotated[
        bool,
        typer.Option("--verify-sha256", help="Run full SHA-256 verification before inspecting."),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Inspect strictly offline."),
    ] = True,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Inspect metadata, coverage, layers, and memory footprint of a local Pack v2."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
    except ValueError as exc:
        _fail(str(exc), code=2)

    with _build_sdk(
        pack_root=pack_root,
        offline=offline,
        allow_non_commercial=allow_non_commercial,
    ) as client:
        try:
            info = client.inspect_pack(
                pack_id,
                version=version,
                allow_non_commercial=allow_non_commercial,
                verify_sha256=verify_sha256,
            )
        except Exception as exc:
            _handle_command_error(exc)

    if fmt == "json":
        typer.echo(json.dumps(info, indent=2))
    else:
        lines = [
            f"Pack Inspect — {info['pack_id']}@{info['version']} (format={info['format_version']})",
            f"Path: {info['pack_dir']}",
            f"Evidence: {info['evidence_tier']} | License: {info['license_tier']} "
            f"({info['upstream_license']})",
            f"Shape: {info['n_perturbations']} perturbations x {info['n_genes']} genes "
            f"(dtype={info['gene_de_dtype']})",
            f"Cell Lines: {', '.join(info['cell_lines']) or 'none'}",
            f"Doses (uM): {', '.join(f'{d:g}' for d in info['doses_um']) or 'none'}",
            f"Layers: {', '.join(info['layers_available'])}",
        ]
        typer.echo("\n".join(lines))


@pack_app.command("build")
def pack_build_cmd(
    source: Annotated[
        Path,
        typer.Argument(help="Input DE table (CSV/TSV/.gz/Parquet) or AnnData .h5ad file."),
    ],
    pack_id: Annotated[str, typer.Option("--pack-id", help="Target Pack v2 ID.")],
    version: Annotated[str, typer.Option("--version", help="Pack v2 version.")] = "0.1.0",
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Explicit output directory for the pack."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    evidence_tier: Annotated[
        str,
        typer.Option("--evidence-tier", help="Evidence tier (default: experimental_direct)."),
    ] = "experimental_direct",
    license_tier: Annotated[
        str,
        typer.Option("--license-tier", help="License tier (default: commercial_safe)."),
    ] = "commercial_safe",
    upstream_license: Annotated[
        str,
        typer.Option("--upstream-license", help="Upstream license label."),
    ] = "Proprietary/Local",
    attribution: Annotated[
        str,
        typer.Option("--attribution", help="Attribution notice."),
    ] = "Local laboratory build",
    modality: Annotated[
        str,
        typer.Option("--modality", help="Default perturbation modality."),
    ] = "small_molecule",
    dtype: Annotated[
        str,
        typer.Option("--dtype", help="gene_de storage dtype: float16 or float32."),
    ] = "float16",
    cell_line: Annotated[
        list[str] | None,
        typer.Option("--cell-line", help="Cell line name(s) (repeatable)."),
    ] = None,
    dose_um: Annotated[
        list[float] | None,
        typer.Option("--dose-um", help="Dose(s) in uM (repeatable)."),
    ] = None,
    layer: Annotated[
        str | None,
        typer.Option("--layer", help="Optional .h5ad layer name."),
    ] = None,
    obs_col: Annotated[
        str | None,
        typer.Option("--obs-col", help="Optional .h5ad obs index column."),
    ] = None,
    var_col: Annotated[
        str | None,
        typer.Option("--var-col", help="Optional .h5ad var index column."),
    ] = None,
    no_hooks: Annotated[
        bool,
        typer.Option("--no-hooks", help="Skip computing Szalai/pathway/null derived layers."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite an existing pack at output_dir."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Compile a local DE table or ``.h5ad`` file into a verified Pack v2 directory."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
        if evidence_tier not in _VALID_EVIDENCE_TIERS:
            raise ValueError(f"Unsupported evidence_tier {evidence_tier!r}")
        if license_tier not in _VALID_LICENSE_TIERS:
            raise ValueError(f"Unsupported license_tier {license_tier!r}")
        if modality not in _VALID_MODALITIES:
            raise ValueError(f"Unsupported modality {modality!r}")
        if dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float16' or 'float32'")
        cell_lines_val = _split_str_args(cell_line)
    except ValueError as exc:
        _fail(str(exc), code=2)

    with _build_sdk(pack_root=pack_root, offline=True) as client:
        try:
            res = client.build_pack(
                source,
                pack_id=pack_id,
                version=version,
                output_dir=output_dir,
                evidence_tier=cast(EvidenceTier, evidence_tier),
                license_tier=cast(LicenseTier, license_tier),
                upstream_license=upstream_license,
                attribution=attribution,
                default_modality=cast(Modality, modality),
                gene_de_dtype=cast(Literal["float16", "float32"], dtype),
                cell_lines=cell_lines_val,
                doses_um=dose_um,
                compute_hooks=not no_hooks,
                layer=layer,
                obs_col=obs_col,
                var_col=var_col,
                overwrite=overwrite,
            )
        except Exception as exc:
            _handle_command_error(exc)

    payload = {
        "pack_id": res.manifest.pack_id,
        "version": res.manifest.version,
        "pack_dir": str(res.pack_dir),
        "n_perturbations": res.manifest.n_perturbations,
        "n_genes": res.manifest.n_genes,
        "layers_available": list(res.manifest.layers_available),
        "manifest_sha256": res.manifest_sha256,
    }
    if fmt == "json":
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(
            f"Built Pack v2: {res.manifest.pack_id}@{res.manifest.version} at {res.pack_dir} "
            f"({res.manifest.n_perturbations} x {res.manifest.n_genes}, "
            f"layers={','.join(res.manifest.layers_available)})"
        )


@pack_import_app.command("lincs")
def pack_import_lincs_cmd(
    accession: Annotated[
        str,
        typer.Option("--accession", help="LINCS GEO accession: GSE92742 or GSE70138."),
    ] = "GSE92742",
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Explicit output directory for the pack."),
    ] = None,
    pack_root: Annotated[
        Path | None,
        typer.Option("--pack-root", help="Override local PhenoCel Pack v2 root directory."),
    ] = None,
    pack_id: Annotated[
        str,
        typer.Option("--pack-id", help="Local pack_id (default: lincs_l1000_local)."),
    ] = "lincs_l1000_local",
    version: Annotated[str, typer.Option("--version", help="Pack version.")] = "0.1.0",
    matrix: Annotated[
        Path | None,
        typer.Option("--matrix", help="Local Level 5 GCTX/TSV matrix path (skips GEO download)."),
    ] = None,
    gene_info: Annotated[
        Path | None,
        typer.Option("--gene-info", help="Local LINCS gene_info.txt(.gz) path."),
    ] = None,
    sig_info: Annotated[
        Path | None,
        typer.Option("--sig-info", help="Local LINCS sig_info.txt(.gz) path."),
    ] = None,
    pert_info: Annotated[
        Path | None,
        typer.Option("--pert-info", help="Optional local LINCS pert_info.txt(.gz) path."),
    ] = None,
    staging_dir: Annotated[
        Path | None,
        typer.Option("--staging-dir", help="Optional staging directory for GEO downloads."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite an existing local LINCS pack."),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable GEO network downloads (require local files)."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output (shorthand for --format json)."),
    ] = False,
) -> None:
    """Import LINCS L1000 into a local ``local_import_only`` Pack v2 (never redistributed)."""
    try:
        fmt = _parse_output_format(output_format, as_json=as_json, allowed=("table", "json"))
        cleaned_acc = accession.strip().upper()
        if cleaned_acc not in ("GSE92742", "GSE70138"):
            raise ValueError(
                f"Unsupported LINCS accession {accession!r}; expected 'GSE92742' or 'GSE70138'"
            )
        typed_acc = cast(LincsAccession, cleaned_acc)
    except ValueError as exc:
        _fail(str(exc), code=2)

    with _build_sdk(pack_root=pack_root, offline=offline) as client:
        try:
            res = client.import_lincs(
                output_dir=output_dir,
                matrix_path=matrix,
                gene_info_path=gene_info,
                sig_info_path=sig_info,
                pert_info_path=pert_info,
                accession=typed_acc,
                staging_dir=staging_dir,
                pack_id=pack_id,
                version=version,
                overwrite=overwrite,
            )
        except Exception as exc:
            _handle_command_error(exc)

    payload = {
        "pack_id": res.manifest.pack_id,
        "version": res.manifest.version,
        "license_tier": res.manifest.license_tier,
        "pack_dir": str(res.pack_dir),
        "n_perturbations": res.manifest.n_perturbations,
        "n_genes": res.manifest.n_genes,
        "manifest_sha256": res.manifest_sha256,
    }
    if fmt == "json":
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(
            f"Imported LINCS Pack ({res.manifest.license_tier}): "
            f"{res.manifest.pack_id}@{res.manifest.version} at {res.pack_dir} "
            f"({res.manifest.n_perturbations} x {res.manifest.n_genes})"
        )


# ----------------------------------------------------------------------
# Legacy Subgroup: index (status | pull)
# ----------------------------------------------------------------------


@index_app.command("status")
def index_status_cmd(
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override local PhenoCel index root directory."),
    ] = None,
    version: Annotated[
        str,
        typer.Option("--version", help="Index release tag (default: v0.1)."),
    ] = DEFAULT_INDEX_VERSION,
    verify_sha256: Annotated[
        bool,
        typer.Option("--verify-sha256", help="Compute full SHA-256 verification of all artifacts."),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Display status in offline mode."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
) -> None:
    """Inspect local availability and integrity of legacy v0.1 context indices."""
    try:
        fmt = _parse_output_format(output_format, allowed=("table", "json"))
        offline_flag: bool | None = True if offline else None
        registry = IndexRegistry(root=index_root, version=version, offline=offline_flag)
    except ValueError as exc:
        _fail(str(exc), code=2)

    contexts_report: list[dict[str, Any]] = []
    for ctx_id in VALID_CONTEXT_IDS:
        missing = list(registry.missing_files(ctx_id))
        complete = len(missing) == 0
        report = registry.verify(ctx_id, full=verify_sha256) if complete else None
        contexts_report.append(
            {
                "context_id": ctx_id,
                "context_dir": str(registry.context_dir(ctx_id)),
                "local_complete": complete,
                "missing_files": missing,
                "verification_mode": report.mode if report is not None else "none",
                "integrity_ok": report.ok if report is not None else False,
                "mismatches": list(report.mismatches) if report is not None else [],
            }
        )

    payload: dict[str, Any] = {
        "index_version": registry.version,
        "local_root": str(registry.root),
        "repo_id": registry.repo_id,
        "offline": registry.offline,
        "contexts": contexts_report,
    }

    if fmt == "json":
        typer.echo(json.dumps(payload, indent=2))
    else:
        lines = [
            f"PhenoCel Index Status — version={registry.version} | root={registry.root} | "
            f"offline={registry.offline}",
            "",
            f"{'Context':<15}  {'Complete':<8}  {'Integrity':<10}  {'Missing / Details'}",
            "-" * 72,
        ]
        for item in contexts_report:
            status_txt = (
                "ok"
                if item["integrity_ok"]
                else ("incomplete" if not item["local_complete"] else "FAIL")
            )
            detail = (
                ", ".join(item["missing_files"])
                if item["missing_files"]
                else ("; ".join(item["mismatches"]) if item["mismatches"] else item["context_dir"])
            )
            lines.append(
                f"{item['context_id']:<15}  {str(item['local_complete']):<8}  "
                f"{status_txt:<10}  {detail}"
            )
        typer.echo("\n".join(lines))


@index_app.command("pull")
def index_pull_cmd(
    context: Annotated[
        list[str] | None,
        typer.Option(
            "--context",
            "-c",
            help="Context(s) to ensure locally (repeatable; defaults to both v0.1 contexts).",
        ),
    ] = None,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override local PhenoCel index root directory."),
    ] = None,
    version: Annotated[
        str,
        typer.Option("--version", help="Index release tag (default: v0.1)."),
    ] = DEFAULT_INDEX_VERSION,
    repo_id: Annotated[
        str | None,
        typer.Option("--repo-id", help="Hugging Face Datasets repository ID (owner/repo)."),
    ] = None,
    no_verify_sha256: Annotated[
        bool,
        typer.Option("--no-verify-sha256", help="Skip full SHA-256 check on already-local files."),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Verify local availability without network downloads."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
) -> None:
    """Ensure local verified legacy v0.1 context indices via ``IndexRegistry``."""
    try:
        fmt = _parse_output_format(output_format, allowed=("table", "json"))
        contexts_to_pull: list[ContextId] = (
            [_parse_context(c) for c in context] if context else list(VALID_CONTEXT_IDS)
        )
        offline_flag: bool | None = True if offline else None
        registry = IndexRegistry(
            root=index_root,
            version=version,
            repo_id=repo_id,
            offline=offline_flag,
        )
    except ValueError as exc:
        _fail(str(exc), code=2)

    pulled: list[dict[str, Any]] = []
    try:
        for ctx_id in contexts_to_pull:
            ctx_dir = registry.ensure_local(ctx_id, verify_sha256=not no_verify_sha256)
            pulled.append(
                {
                    "context_id": ctx_id,
                    "context_dir": str(ctx_dir),
                    "version": registry.version,
                    "verified_sha256": not no_verify_sha256,
                }
            )
    except Exception as exc:
        _handle_command_error(exc)

    payload = {
        "index_version": registry.version,
        "local_root": str(registry.root),
        "pulled": pulled,
    }
    if fmt == "json":
        typer.echo(json.dumps(payload, indent=2))
    else:
        lines = [f"PhenoCel Index Pull — version={registry.version}"]
        for entry in pulled:
            lines.append(
                f"  - {entry['context_id']}: ready at {entry['context_dir']} "
                f"(sha256_verified={entry['verified_sha256']})"
            )
        typer.echo("\n".join(lines))


def main() -> None:
    """Console script entrypoint for ``phenocel``."""
    app()


__all__ = [
    "app",
    "index_app",
    "main",
    "pack_app",
    "pack_import_app",
]

if __name__ == "__main__":
    main()
