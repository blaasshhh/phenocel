"""Typer CLI for PhenoCel (Zero-GPU First inverse pharmacotranscriptomics).

Exposes the exact 6 canonical root commands (``search``, ``reverse``, ``target``,
``simulate``, ``serve-mcp``, ``export-report``) plus the thin ``index`` subgroup
(``status``, ``pull``).

Strict Zero-FastMCP & Zero-PyTorch invariant: never imports ``fastmcp``, ``mcp``,
``uvicorn``, ``starlette``, ``torch``, ``transformers``, ``bitsandbytes``,
``modal``, ``rdkit``, or ``pandas`` at module top level.
"""

from __future__ import annotations

import asyncio
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, NoReturn, cast

import typer
from pydantic import ValidationError

from phenocel.index import (
    DEFAULT_INDEX_VERSION,
    VALID_CONTEXT_IDS,
    IndexIntegrityError,
    IndexNotAvailableError,
    IndexRegistry,
)
from phenocel.inference import BackendUnavailableError, RemoteHTTPError
from phenocel.mcp.service import PhenoCelService
from phenocel.schemas import (
    ContextId,
    DecoderName,
    ExportReportResponse,
    Modality,
    PerturbationSpec,
    ProvenanceBlock,
    ScreeningResponse,
    SimulationResponse,
)
from phenocel.scoring import DEFAULT_RANK_METRIC, DEFAULT_TOP_N, Direction, RankMetric

app = typer.Typer(
    name="phenocel",
    help="PhenoCel: Zero-GPU First inverse pharmacotranscriptomics CLI (google/cellgemma-e4b).",
    no_args_is_help=True,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)

index_app = typer.Typer(
    name="index",
    help="Inspect or pull local versioned PhenoCel context indices.",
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
_VALID_RANK_METRICS: frozenset[str] = frozenset(
    {"stage1_xsum", "stage1_xcos", "stage2_xsum", "stage2_xcos"}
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
    """Construct ``PhenoCelService`` (monkeypatchable factory hook for CLI tests)."""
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


def _parse_rank_metric(value: str) -> RankMetric:
    cleaned = value.strip().lower()
    if cleaned not in _VALID_RANK_METRICS:
        raise ValueError(
            f"Unsupported rank_metric {value!r}; expected one of {sorted(_VALID_RANK_METRICS)}"
        )
    return cast(RankMetric, cleaned)


def _parse_modalities(
    raw_modalities: Sequence[str] | None,
    *,
    all_modalities: bool,
) -> list[Modality] | None:
    if all_modalities:
        return None
    if not raw_modalities:
        return ["small_molecule"]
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
        return ["small_molecule"]
    return parsed


def _parse_output_format(
    value: str,
    *,
    allowed: tuple[str, ...] = ("table", "json"),
) -> str:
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

    # Tabular TSV/CSV/whitespace file: gene + lfc columns.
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
        # Check if row 0 is a non-numeric header row.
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


def _format_export_text(resp: ExportReportResponse) -> str:
    lines = [
        f"Exported HTML Report: {resp.output_path}",
        f"Title: {resp.title} | Results: {resp.n_results} | Context: {resp.context_id or 'n/a'}",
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
            BackendUnavailableError,
            RemoteHTTPError,
            OSError,
        ),
    ):
        _fail(str(exc), code=1)
    if isinstance(exc, (ValueError, KeyError, ValidationError, ImportError, NotImplementedError)):
        _fail(str(exc), code=2)
    _fail(f"{type(exc).__name__}: {exc}", code=1)


# ----------------------------------------------------------------------
# Root Command 1: search (Mode A — Phenocopies)
# ----------------------------------------------------------------------


@app.command("search")
def search_cmd(
    gene: Annotated[
        str | None,
        typer.Option("--gene", "-g", help="HGNC gene symbol for CRISPRi knockdown (k562_aligned)."),
    ] = None,
    perturbation_id: Annotated[
        str | None,
        typer.Option(
            "--perturbation-id",
            "-p",
            help="Catalog perturbation_id, canonical name, or alias to mimic/reverse.",
        ),
    ] = None,
    context: Annotated[
        str,
        typer.Option("--context", "-c", help="Cell context: k562_aligned or tahoe_solid."),
    ] = "k562_aligned",
    direction: Annotated[
        str,
        typer.Option("--direction", "-d", help="Connectivity direction: mimic or reverse."),
    ] = "mimic",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Maximum number of ranked candidates to return."),
    ] = 25,
    rank_metric: Annotated[
        str,
        typer.Option("--rank-metric", help="Primary metric: stage1_xsum|stage1_xcos|stage2_*."),
    ] = DEFAULT_RANK_METRIC,
    top_n: Annotated[
        int,
        typer.Option("--top-n", help="Top-N signature genes per polarity (100 or 150)."),
    ] = DEFAULT_TOP_N,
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
        typer.Option("--exclude-high-toxicity", help="Exclude candidates with Szalai Z > 3.0."),
    ] = False,
    no_strict_sign: Annotated[
        bool,
        typer.Option("--no-strict-sign", help="Allow opposite-sign tau scores in output."),
    ] = False,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override local PhenoCel index root directory."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads for indices."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
) -> None:
    """Mode A: Discover small-molecule phenocopies or antagonists of a CRISPR/drug query."""
    try:
        fmt = _parse_output_format(output_format, allowed=("table", "json"))
        ctx = _parse_context(context)
        dir_val = _parse_direction(direction)
        metric_val = _parse_rank_metric(rank_metric)
        mods = _parse_modalities(modality, all_modalities=all_modalities)
    except ValueError as exc:
        _fail(str(exc), code=2)

    svc = _build_service(index_root=index_root, offline=offline)
    try:
        resp = svc.search_phenocopies(
            gene_symbol=gene,
            perturbation_id=perturbation_id,
            context_id=ctx,
            direction=dir_val,
            top_k=top_k,
            rank_metric=metric_val,
            top_n=top_n,
            strict_sign=not no_strict_sign,
            max_promiscuity=max_promiscuity,
            modalities=mods,
            clinical_phases=clinical_phase,
            exclude_high_toxicity=exclude_high_toxicity,
        )
    except Exception as exc:
        _handle_command_error(exc)
    finally:
        svc.close()

    if fmt == "json":
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(_format_screening_table(resp))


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
            help="Path to JSON (up_genes/down_genes or lfc_map) or TSV/CSV (gene, lfc) signature.",
        ),
    ] = None,
    context: Annotated[
        str,
        typer.Option("--context", "-c", help="Cell context: tahoe_solid or k562_aligned."),
    ] = "tahoe_solid",
    direction: Annotated[
        str,
        typer.Option("--direction", "-d", help="Connectivity direction: reverse or mimic."),
    ] = "reverse",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Maximum number of ranked candidates to return."),
    ] = 25,
    rank_metric: Annotated[
        str,
        typer.Option("--rank-metric", help="Primary metric: stage1_xsum|stage1_xcos|stage2_*."),
    ] = DEFAULT_RANK_METRIC,
    top_n: Annotated[
        int,
        typer.Option("--top-n", help="Top-N signature genes per polarity (100 or 150)."),
    ] = DEFAULT_TOP_N,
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
        typer.Option("--exclude-high-toxicity", help="Exclude candidates with Szalai Z > 3.0."),
    ] = False,
    no_strict_sign: Annotated[
        bool,
        typer.Option("--no-strict-sign", help="Allow opposite-sign tau scores in output."),
    ] = False,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override local PhenoCel index root directory."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads for indices."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
) -> None:
    """Mode B: Screen compounds that reverse (tau < 0) an external disease signature."""
    try:
        fmt = _parse_output_format(output_format, allowed=("table", "json"))
        ctx = _parse_context(context)
        dir_val = _parse_direction(direction)
        metric_val = _parse_rank_metric(rank_metric)
        mods = _parse_modalities(modality, all_modalities=all_modalities)

        up_genes_arg = _split_gene_args(up)
        down_genes_arg = _split_gene_args(down)
        if signature_file is not None and (up_genes_arg or down_genes_arg):
            raise ValueError("Provide either --signature-file OR --up/--down, not both.")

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
        resp = svc.reverse_disease_signature(
            up_genes=file_up,
            down_genes=file_down,
            lfc_map=lfc_map,
            context_id=ctx,
            direction=dir_val,
            top_k=top_k,
            rank_metric=metric_val,
            top_n=top_n,
            strict_sign=not no_strict_sign,
            max_promiscuity=max_promiscuity,
            modalities=mods,
            clinical_phases=clinical_phase,
            exclude_high_toxicity=exclude_high_toxicity,
        )
    except Exception as exc:
        _handle_command_error(exc)
    finally:
        svc.close()

    if fmt == "json":
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(_format_screening_table(resp))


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
    context: Annotated[
        str,
        typer.Option("--context", "-c", help="Cell context: tahoe_solid or k562_aligned."),
    ] = "tahoe_solid",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Maximum number of ranked candidates to return."),
    ] = 25,
    min_specificity: Annotated[
        float | None,
        typer.Option("--min-specificity", help="Optional minimum target_specificity_score."),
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
        typer.Option("--exclude-high-toxicity", help="Exclude candidates with Szalai Z > 3.0."),
    ] = False,
    no_strict_sign: Annotated[
        bool,
        typer.Option("--no-strict-sign", help="Allow non-positive target specificity in output."),
    ] = False,
    controls_sample: Annotated[
        Path | None,
        typer.Option(
            "--controls-sample",
            help="Optional local controls_sample.json path for basal expression statistics.",
        ),
    ] = None,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override local PhenoCel index root directory."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads for indices."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
) -> None:
    """Mode C: Find compounds modulating target gene(s) with off-target L2 specificity control."""
    try:
        fmt = _parse_output_format(output_format, allowed=("table", "json"))
        ctx = _parse_context(context)
        dir_val = _parse_target_direction(direction)
        mods = _parse_modalities(modality, all_modalities=all_modalities)
        genes = _split_gene_args(gene)
        if not genes:
            raise ValueError("Provide at least one target gene via --gene.")
    except ValueError as exc:
        _fail(str(exc), code=2)

    svc = _build_service(
        index_root=index_root,
        offline=offline,
        controls_sample=controls_sample,
    )
    try:
        resp = svc.find_target_modulators(
            genes,
            direction=dir_val,
            context_id=ctx,
            top_k=top_k,
            strict_sign=not no_strict_sign,
            min_specificity=min_specificity,
            max_promiscuity=max_promiscuity,
            modalities=mods,
            clinical_phases=clinical_phase,
            exclude_high_toxicity=exclude_high_toxicity,
        )
    except Exception as exc:
        _handle_command_error(exc)
    finally:
        svc.close()

    if fmt == "json":
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(_format_screening_table(resp))


# ----------------------------------------------------------------------
# Root Command 4: simulate (Forward Simulation)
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
    context: Annotated[
        str,
        typer.Option("--context", "-c", help="Cell context: tahoe_solid or k562_aligned."),
    ] = "tahoe_solid",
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
            help="Optional JSON file with a complete PerturbationSpec (supports combinatorial).",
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
        typer.Option("--search-index", help="Search the simulated profile against the index."),
    ] = False,
    search_direction: Annotated[
        str,
        typer.Option("--search-direction", help="Index search direction: mimic or reverse."),
    ] = "mimic",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Top-K index matches when --search-index is set."),
    ] = 25,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass the local SQLite Stage 1 inference cache."),
    ] = False,
    assets_dir: Annotated[
        Path | None,
        typer.Option(
            "--assets-dir", help="Local directory with controls_sample.json and decoders."
        ),
    ] = None,
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override local PhenoCel index root directory."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Disable network downloads for assets and indices."),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: table or json."),
    ] = "table",
) -> None:
    """Run Stage 1 + Stage 2 forward simulation (requires Remote HTTP or local GPU backend)."""
    try:
        fmt = _parse_output_format(output_format, allowed=("table", "json"))
        search_dir = _parse_direction(search_direction)

        if spec_file is not None:
            if not spec_file.is_file():
                raise FileNotFoundError(f"Spec file not found: {spec_file}")
            raw_spec = json.loads(spec_file.read_text(encoding="utf-8"))
            spec = PerturbationSpec.model_validate(raw_spec)
        else:
            ctx = _parse_context(context)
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
    except FileNotFoundError as exc:
        _fail(str(exc), code=1)
    except (ValueError, ValidationError, json.JSONDecodeError) as exc:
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
        resp = asyncio.run(_run())
    except Exception as exc:
        _handle_command_error(exc)

    if fmt == "json":
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(_format_simulation_table(resp))


# ----------------------------------------------------------------------
# Root Command 5: serve-mcp (FastMCP Server)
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
    index_root: Annotated[
        Path | None,
        typer.Option("--index-root", help="Override local PhenoCel index root directory."),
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
    """Start the ``phenocel-mcp`` FastMCP server (requires optional ``phenocel[mcp]`` extra)."""
    cleaned_transport = transport.strip().lower()
    if cleaned_transport not in ("stdio", "streamable-http"):
        _fail(
            f"Unsupported transport {transport!r}; expected 'stdio' or 'streamable-http'",
            code=2,
        )
    typed_transport: Literal["stdio", "streamable-http"] = (
        "stdio" if cleaned_transport == "stdio" else "streamable-http"
    )

    from phenocel.mcp.server import run_server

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


# ----------------------------------------------------------------------
# Root Command 6: export-report (HTML Report Export)
# ----------------------------------------------------------------------


@app.command("export-report")
def export_report_cmd(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Path to a JSON file emitted by `phenocel search|reverse|target|simulate`.",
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
) -> None:
    """Export a self-contained HTML report from a PhenoCel JSON screening or simulation output."""
    try:
        fmt = _parse_output_format(output_format, allowed=("text", "json"))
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

    svc = _build_service(offline=True)
    try:
        resp = svc.export_report(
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
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(_format_export_text(resp))


# ----------------------------------------------------------------------
# Light Subgroup: index (status | pull)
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
    """Inspect local availability and integrity of PhenoCel context indices."""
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
    """Ensure local verified PhenoCel context indices via ``IndexRegistry``."""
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
]

if __name__ == "__main__":
    main()
