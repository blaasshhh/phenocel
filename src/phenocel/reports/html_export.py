"""Self-contained portable HTML report exporter for PhenoCel (Zero-GPU, Zero-CDN).

Renders ``ScreeningResponse`` (Modes A/B/C), ``SimulationResponse`` (standalone or
with secondary catalog search, preserving ``zero_shot_OOD`` provenance per NOTE-7),
or raw ``Sequence[MatchResult]`` — plus an optional ``ExplainMatchResponse`` dossier —
into a single offline-readable HTML5 document with embedded CSS, accessible inline
``<svg>`` charts, pre-built STRING-db deep links, and progressive-enhancement JS.

DAG invariant: imports ONLY Python standard library modules (zero network/socket/
subprocess/asyncio modules) and ``phenocel.schemas``. Zero ``torch``, ``numpy``,
``scipy``, ``httpx``, ``fastmcp``, or sibling ``phenocel.*`` imports.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import quote, urlsplit

from phenocel.schemas import (
    CONTEXT_LINEAGE_MAP,
    QUANTIZED_PRECISION_WARNING_TEMPLATE,
    RESEARCH_USE_ONLY_NOTICE,
    CandidateDiagnostic,
    ExplainMatchResponse,
    MatchResult,
    PerturbationPrediction,
    PerturbationSpec,
    ProvenanceBlock,
    ScreeningResponse,
    SearchDiagnosticsModel,
    SimulationResponse,
    TargetBasalSummary,
    ToxicityAlert,
)

STRINGDB_SPECIES_HUMAN: Final[int] = 9606
STRINGDB_MAX_GENES: Final[int] = 20

# Replicated locally from phenocel.scoring.guardrails.PROMISCUITY_ALERT_THRESHOLD
# to strictly preserve the reports -> schemas DAG boundary (zero scoring import).
_PROMISCUITY_ALERT_THRESHOLD: Final[float] = 0.15
_BASAL_LOW_EXPR_THRESHOLD: Final[float] = 0.10

_STRINGDB_BASE_URL: Final[str] = "https://string-db.org/cgi/network"
_DEFAULT_TITLE: Final[str] = "PhenoCel Screening Report"
_MAX_SVG_CANDIDATES: Final[int] = 15
_MAX_SVG_DRIVERS: Final[int] = 15
_MAX_SIM_STAGE2_ROWS: Final[int] = 20
_MAX_PROVENANCE_CARDS: Final[int] = 6

_PMID_RE: Final[re.Pattern[str]] = re.compile(r"^\d{1,12}$")
_EPMC_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")
_DOI_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", re.IGNORECASE
)
_WHITESPACE_OR_CTRL_RE: Final[re.Pattern[str]] = re.compile(r"[\s\x00-\x1f\x7f]")

_ReportDirection = Literal["mimic", "reverse", "neutral"]

_DEGRADED_STATUS_MESSAGES: Final[dict[str, str]] = {
    "offline": "Offline mode active — external API request was intentionally skipped.",
    "skipped_empty": "Skipped — no eligible input genes or terms were available to query.",
    "timeout": "External API request timed out; report rendered gracefully without remote data.",
    "rate_limited": "External API returned HTTP 429 rate-limit; retry later or use cache.",
    "http_error": "External API returned an HTTP error response.",
    "invalid_response": "External API returned a malformed or non-finite payload.",
}

_MODE_LABELS: Final[dict[str, str]] = {
    "mode_a_phenocopy": "Mode A · Phenocopy / Similarity",
    "mode_b_reversal": "Mode B · Disease Signature Reversal",
    "mode_c_target_modulation": "Mode C · Target Modulation",
}

_BROAD_HUB_KEY_ORDER: Final[tuple[str, ...]] = (
    "perturbation_id",
    "name",
    "modality",
    "clinical_phase",
    "inclusion_tier",
    "moa",
    "moa_list",
    "known_targets",
    "gene_target",
    "concentration_um",
    "decoder_used",
    "stage2_l2_norm",
    "smiles_canonical",
    "inchikey",
    "benchmark_alias",
    "merged_synonyms",
)

_CODE_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {"perturbation_id", "smiles_canonical", "inchikey", "decoder_used"}
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_stringdb_url(
    genes: Sequence[str],
    *,
    species: int = STRINGDB_SPECIES_HUMAN,
    max_genes: int = STRINGDB_MAX_GENES,
    caller_identity: str = "phenocel",
) -> str | None:
    """Build a STRING-db protein interaction network URL for HGNC gene symbols.

    Normalizes symbols via ``strip().upper()``, removes blanks, deduplicates
    preserving first-seen rank order, caps to ``max_genes``, percent-encodes
    each symbol, and joins identifiers with literal ``%0d`` matching STRING-db's
    verified ``/cgi/network`` GET contract.

    Returns ``None`` if no valid non-blank gene symbols remain.
    """
    if isinstance(species, bool) or not isinstance(species, int) or species < 1:
        raise ValueError(f"species must be an integer >= 1 (got {species!r})")
    if isinstance(max_genes, bool) or not isinstance(max_genes, int) or max_genes < 1:
        raise ValueError(f"max_genes must be an integer >= 1 (got {max_genes!r})")
    if isinstance(genes, (str, bytes, bytearray)):
        raise TypeError("genes must be a sequence of gene symbol strings, not str/bytes")

    normalized: list[str] = []
    seen: set[str] = set()
    for raw in genes:
        if not isinstance(raw, str):
            raise TypeError(f"gene symbol must be a str (got {type(raw).__name__})")
        symbol = raw.strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        normalized.append(symbol)
        if len(normalized) >= max_genes:
            break

    if not normalized:
        return None

    encoded_genes = "%0d".join(quote(symbol, safe="") for symbol in normalized)
    raw_caller = caller_identity.strip() if isinstance(caller_identity, str) else ""
    encoded_caller = quote(raw_caller or "phenocel", safe="")
    url = (
        f"{_STRINGDB_BASE_URL}?identifiers={encoded_genes}"
        f"&species={species}&caller_identity={encoded_caller}"
    )
    return _safe_https_url(url)


def build_html_report(
    payload: ScreeningResponse | SimulationResponse | Sequence[MatchResult],
    *,
    title: str = _DEFAULT_TITLE,
    explanation: ExplainMatchResponse | None = None,
) -> str:
    """Render a standalone, offline-safe HTML5 report string.

    Accepts ``ScreeningResponse``, ``SimulationResponse``, or any ``Sequence``
    of ``MatchResult`` (including empty sequences), plus an optional
    ``ExplainMatchResponse`` biological dossier. Performs zero network I/O and
    escapes every dynamic value via ``html.escape(..., quote=True)``.
    """
    cleaned_title = _validate_title(title)
    typed_payload = _validate_payload(payload)
    if explanation is not None and not isinstance(explanation, ExplainMatchResponse):
        raise TypeError(
            "explanation must be an ExplainMatchResponse or None "
            f"(got {type(explanation).__name__})"
        )

    generated_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    if isinstance(typed_payload, ScreeningResponse):
        doc = _build_screening_document(
            typed_payload,
            title=cleaned_title,
            generated_utc=generated_utc,
            explanation=explanation,
        )
    elif isinstance(typed_payload, SimulationResponse):
        doc = _build_simulation_document(
            typed_payload,
            title=cleaned_title,
            generated_utc=generated_utc,
            explanation=explanation,
        )
    else:
        doc = _build_match_list_document(
            typed_payload,
            title=cleaned_title,
            generated_utc=generated_utc,
            explanation=explanation,
        )

    return doc.replace("\r\n", "\n").replace("\r", "\n")


def render_html_report(
    payload: ScreeningResponse | SimulationResponse | Sequence[MatchResult],
    output_path: Path | str,
    *,
    title: str = _DEFAULT_TITLE,
    explanation: ExplainMatchResponse | None = None,
) -> Path:
    """Write a self-contained HTML5 report to ``output_path`` (UTF-8, strict LF).

    Creates parent directories if they do not exist and returns the written
    ``Path``. Signature is contravariantly compatible with
    ``phenocel.mcp.service.ReportRenderer``.
    """
    if not isinstance(output_path, (Path, str)) or not str(output_path).strip():
        raise ValueError("output_path must be a non-empty filesystem path")
    html_doc = build_html_report(payload, title=title, explanation=explanation)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(html_doc)
    return target


# ---------------------------------------------------------------------------
# Validation, escaping & URL safety helpers
# ---------------------------------------------------------------------------


def _validate_title(title: str) -> str:
    if not isinstance(title, str):
        raise ValueError(f"title must be a non-empty string (got {type(title).__name__})")
    cleaned = title.strip()
    if not cleaned:
        raise ValueError("title must be a non-empty string")
    return cleaned


def _validate_payload(
    payload: ScreeningResponse | SimulationResponse | Sequence[MatchResult],
) -> ScreeningResponse | SimulationResponse | list[MatchResult]:
    if isinstance(payload, (ScreeningResponse, SimulationResponse)):
        return payload
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        items: list[MatchResult] = []
        for idx, item in enumerate(payload):
            if not isinstance(item, MatchResult):
                raise TypeError(
                    f"payload[{idx}] must be a MatchResult instance "
                    f"(got {type(item).__name__})"
                )
            items.append(item)
        return items
    raise TypeError(
        "payload must be ScreeningResponse, SimulationResponse, or Sequence[MatchResult] "
        f"(got {type(payload).__name__})"
    )


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _safe_https_url(url: str) -> str | None:
    if not isinstance(url, str) or not url:
        return None
    if _WHITESPACE_OR_CTRL_RE.search(url):
        return None
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return url


def _build_pubmed_url(source: object, pmid: object) -> str | None:
    if source != "MED" or not isinstance(pmid, str):
        return None
    cleaned = pmid.strip()
    if not _PMID_RE.fullmatch(cleaned):
        return None
    return _safe_https_url(f"https://pubmed.ncbi.nlm.nih.gov/{cleaned}/")


def _build_epmc_url(source: object, record_id: object) -> str | None:
    if not isinstance(source, str) or not isinstance(record_id, str):
        return None
    src = source.strip()
    rid = record_id.strip()
    if src in (".", "..") or rid in (".", ".."):
        return None
    if not _EPMC_TOKEN_RE.fullmatch(src) or not _EPMC_TOKEN_RE.fullmatch(rid):
        return None
    return _safe_https_url(
        f"https://europepmc.org/article/{quote(src, safe='')}/{quote(rid, safe='')}"
    )


def _build_doi_url(doi: object) -> str | None:
    if not isinstance(doi, str):
        return None
    cleaned = _DOI_PREFIX_RE.sub("", doi.strip()).strip()
    if len(cleaned) <= 3 or not cleaned.startswith("10."):
        return None
    if _WHITESPACE_OR_CTRL_RE.search(cleaned):
        return None
    return _safe_https_url(f"https://doi.org/{quote(cleaned, safe='/._-:')}")


def _ext_link(
    url: str | None,
    label: str,
    *,
    css_class: str = "ext-link",
    title: str | None = None,
) -> str:
    safe = _safe_https_url(url) if url is not None else None
    if safe is None:
        return ""
    title_attr = f' title="{_esc(title)}"' if title else ""
    return (
        f'<a class="{_esc(css_class)}" href="{_esc(safe)}" '
        f'target="_blank" rel="noopener noreferrer"{title_attr}>{_esc(label)}</a>'
    )


def _is_promiscuity_alert(score: float) -> bool:
    return math.isfinite(score) and score >= _PROMISCUITY_ALERT_THRESHOLD


def _fmt_float(value: float | None, digits: int = 3, *, signed: bool = False) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(num):
        return "—"
    spec = f"{'+' if signed else ''}.{digits}f"
    return format(num, spec)


def _fmt_conc(value: float | None) -> str:
    if value is None or isinstance(value, bool) or not math.isfinite(value):
        return "n/a"
    return f"{value:g} µM"


def _fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None or isinstance(value, bool) or not math.isfinite(value):
        return "—"
    return f"{value * 100.0:.{digits}f}%"


def _fmt_pval(value: object) -> str:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        return "—"
    if num == 0.0:
        return "0"
    if num < 1e-3:
        return f"{num:.2e}"
    return f"{num:.4f}"


def _fmt_dt(dt: datetime) -> str:
    aware = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return aware.strftime("%Y-%m-%d %H:%M:%S UTC")


def _fmt_num_attr(value: float | None) -> str:
    if value is None or isinstance(value, bool) or not math.isfinite(value):
        return ""
    return f"{value:.6f}"


def _fmt_metadata_value(key: str, value: object) -> str:
    if value is None:
        return '<span class="muted">—</span>'
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        if not math.isfinite(value):
            return '<span class="muted">—</span>'
        if key == "concentration_um":
            return _esc(_fmt_conc(value))
        return f'<span class="mono">{_esc(f"{value:.4f}")}</span>'
    if isinstance(value, int):
        return f'<span class="mono">{_esc(f"{value:,}")}</span>'
    if isinstance(value, str):
        if not value.strip():
            return '<span class="muted">—</span>'
        if key in _CODE_METADATA_KEYS:
            return f'<code class="code-wrap">{_esc(value)}</code>'
        return _esc(value)
    if isinstance(value, (list, tuple)):
        if not value:
            return '<span class="muted">None</span>'
        if all(isinstance(v, (str, int, float, bool)) for v in value):
            chips = "".join(f'<span class="chip chip-neutral">{_esc(v)}</span>' for v in value)
            return f'<div class="chip-row">{chips}</div>'
        dumped = json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)
        return f'<code class="code-wrap">{_esc(dumped)}</code>'
    if isinstance(value, Mapping):
        if not value:
            return '<span class="muted">None</span>'
        dumped = json.dumps(dict(value), ensure_ascii=True, sort_keys=True, default=str)
        return f'<code class="code-wrap">{_esc(dumped)}</code>'
    return _esc(value)


def _dedupe_preserve(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _select_balanced_genes(
    up: Sequence[str],
    down: Sequence[str],
    *,
    limit: int = STRINGDB_MAX_GENES,
) -> list[str]:
    """Select up to ``limit`` unique genes balancing up/down lists when combined > limit."""
    clean_up = _dedupe_preserve([g.upper() for g in up if isinstance(g, str)])
    clean_down = _dedupe_preserve([g.upper() for g in down if isinstance(g, str)])
    combined = _dedupe_preserve([*clean_up, *clean_down])
    if len(combined) <= limit:
        return combined
    half = limit // 2
    head_up = clean_up[:half]
    head_down = clean_down[: limit - half]
    balanced = _dedupe_preserve([*head_up, *head_down])
    if len(balanced) < limit:
        tail = [*clean_up[half:], *clean_down[limit - half :]]
        for gene in tail:
            if gene not in balanced:
                balanced.append(gene)
                if len(balanced) >= limit:
                    break
    return balanced[:limit]


def _truncate_label(text: str, max_len: int = 26) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[: max_len - 1]}…"


def _resolve_direction(response: ScreeningResponse) -> _ReportDirection:
    if response.mode == "mode_b_reversal" or response.diagnostics.direction == "reverse":
        return "reverse"
    return "mimic"


def _pair_results_with_diagnostics(
    results: Sequence[MatchResult],
    diagnostics: Sequence[CandidateDiagnostic] | None,
) -> list[tuple[MatchResult, CandidateDiagnostic | None]]:
    if diagnostics is None:
        return [(res, None) for res in results]
    by_id: dict[str, CandidateDiagnostic] = {}
    for diag in diagnostics:
        by_id.setdefault(diag.perturbation_id, diag)
    paired: list[tuple[MatchResult, CandidateDiagnostic | None]] = []
    for idx, res in enumerate(results):
        if idx < len(diagnostics) and diagnostics[idx].perturbation_id == res.perturbation_id:
            paired.append((res, diagnostics[idx]))
        else:
            paired.append((res, by_id.get(res.perturbation_id)))
    return paired


def _resolve_promiscuity_alert(res: MatchResult, diag: CandidateDiagnostic | None) -> bool:
    if diag is not None:
        return diag.promiscuity_alert
    return _is_promiscuity_alert(res.promiscuity_score)


# ---------------------------------------------------------------------------
# Badges, chips & reusable micro-components
# ---------------------------------------------------------------------------


def _domain_badge(domain_status: str, *, prefix: str = "") -> str:
    label = f"{prefix}{domain_status}"
    if domain_status == "zero_shot_OOD":
        cls = "badge badge-ood"
        tip = "Live forward simulation outside precomputed v0.1 catalog (zero_shot_OOD)"
    else:
        cls = "badge badge-indist"
        tip = "Precomputed v0.1 catalog profile (in_distribution)"
    return (
        f'<span class="{cls}" data-domain-status="{_esc(domain_status)}" '
        f'title="{_esc(tip)}">{_esc(label)}</span>'
    )


def _quantization_badge(quant: str) -> str:
    if quant in ("int8", "nf4"):
        cls = "badge badge-quant-warn"
        label = f"{quant} (quantized)"
    elif quant == "bf16":
        cls = "badge badge-quant-ref"
        label = "bf16 (reference)"
    else:
        cls = "badge badge-neutral"
        label = quant
    return f'<span class="{cls}">{_esc(label)}</span>'


def _toxicity_badge(alert: ToxicityAlert, *, compact: bool = False) -> str:
    sev = alert.severity
    z_txt = _fmt_float(alert.viability_stress_score, 2, signed=True)
    if sev == "high":
        cls = "badge badge-tox-high"
        label = f"HIGH (Z={z_txt})" if compact else f"HIGH toxicity alert · Z={z_txt}"
    elif sev == "moderate":
        cls = "badge badge-tox-mod"
        label = f"MOD (Z={z_txt})" if compact else f"MODERATE stress alert · Z={z_txt}"
    else:
        cls = "badge badge-tox-none"
        label = f"NONE (Z={z_txt})" if compact else f"None · Z={z_txt}"
    return (
        f'<span class="{cls}" title="{_esc(alert.advisory_note)}" '
        f'data-tox-severity="{_esc(sev)}">{_esc(label)}</span>'
    )


def _promiscuity_badge(score: float, is_alert: bool) -> str:
    txt = _fmt_float(score, 3)
    if is_alert:
        return (
            f'<span class="badge badge-prom-alert" data-promiscuity-alert="true" '
            f'title="Promiscuity score >= {_PROMISCUITY_ALERT_THRESHOLD:.2f} '
            f'(non-selective hub alert)">{_esc(txt)} · ALERT</span>'
        )
    return f'<span class="mono muted" data-promiscuity-alert="false">{_esc(txt)}</span>'


def _tau_potency_info(
    tau: float, direction: _ReportDirection, *, is_mode_c: bool = False
) -> tuple[str, str]:
    """Return ``(css_class, label)`` reflecting exact directional sign semantics."""
    if direction == "reverse":
        if tau <= -80.0:
            return ("tau-rev-strong", "Strong reversal")
        if tau <= -50.0:
            return ("tau-rev-mod", "Moderate reversal")
        if tau < 0.0:
            return ("tau-rev-weak", "Weak reversal")
        return ("tau-opposite", "Non-reversing (τ ≥ 0)")
    if direction == "mimic":
        noun = "modulator" if is_mode_c else "mimic"
        if tau >= 80.0:
            return ("tau-mim-strong", f"Strong {noun}")
        if tau >= 50.0:
            return ("tau-mim-mod", f"Moderate {noun}")
        if tau > 0.0:
            return ("tau-mim-weak", f"Weak {noun}")
        return ("tau-opposite", "Opposite (τ ≤ 0)")
    if tau > 0.0:
        return ("tau-mim-mod", "Mimic (+)")
    if tau < 0.0:
        return ("tau-rev-mod", "Reverse (−)")
    return ("tau-opposite", "Neutral (0)")


def _tau_cell_html(
    tau: float, direction: _ReportDirection, *, is_mode_c: bool = False
) -> str:
    cls, tag = _tau_potency_info(tau, direction, is_mode_c=is_mode_c)
    val_txt = _fmt_float(tau, 2, signed=True)
    return (
        f'<div class="tau-cell">'
        f'<span class="tau-pill {cls} mono">{_esc(val_txt)}</span>'
        f'<span class="tau-tag">{_esc(tag)}</span>'
        f"</div>"
    )


def _status_badge(status: str) -> str:
    if status == "ok":
        cls = "badge badge-indist"
    elif status == "cached":
        cls = "badge badge-quant-ref"
    elif status in ("offline", "skipped_empty"):
        cls = "badge badge-neutral"
    else:
        cls = "badge badge-tox-mod"
    return f'<span class="{cls}">{_esc(status)}</span>'


def _gene_chips(
    genes: Sequence[str],
    *,
    chip_class: str,
    prefix: str = "",
    inline_limit: int = 30,
    empty_text: str = "None",
) -> str:
    clean = [g.strip() for g in genes if isinstance(g, str) and g.strip()]
    if not clean:
        return f'<span class="muted small">{_esc(empty_text)}</span>'
    visible = clean[:inline_limit]
    remainder = clean[inline_limit:]
    chips = "".join(
        f'<span class="chip {chip_class}">{_esc(prefix + gene)}</span>' for gene in visible
    )
    if not remainder:
        return f'<div class="chip-row">{chips}</div>'
    more_chips = "".join(
        f'<span class="chip {chip_class}">{_esc(prefix + gene)}</span>' for gene in remainder
    )
    return (
        f'<div class="chip-row">{chips}</div>'
        f'<details class="inline-more"><summary>Show all {len(clean)} genes '
        f"(+{len(remainder)} more)</summary>"
        f'<div class="chip-row">{more_chips}</div></details>'
    )


def _stringdb_button(
    genes: Sequence[str],
    *,
    label: str = "Open PPI Network in STRING-db",
) -> str:
    url = build_stringdb_url(genes)
    if url is None:
        return ""
    n_used = min(
        len(_dedupe_preserve([g.upper() for g in genes if isinstance(g, str)])),
        STRINGDB_MAX_GENES,
    )
    tip = f"Inspect top {n_used} HGNC genes in STRING-db (Homo sapiens, species=9606)"
    return _ext_link(url, f"{label} ({n_used} genes) ↗", css_class="btn-stringdb", title=tip)


def _toxicity_detail_card(
    alert: ToxicityAlert,
    *,
    heading: str = "Szalai Viability / Cytotoxicity Guardrail",
) -> str:
    border_cls = f"tox-box tox-box-{alert.severity}"
    confounder_txt = "Yes (pan-toxic confounder)" if alert.is_pan_toxic_confounder else "No"
    markers_html = _gene_chips(
        alert.stress_genes_triggered,
        chip_class="chip-agg",
        empty_text="No individual stress markers flagged",
    )
    return (
        f'<div class="{border_cls}">'
        f'<div class="tox-box-head">'
        f"<strong>{_esc(heading)}</strong>"
        f"{_toxicity_badge(alert)}"
        f"</div>"
        f'<p class="small">{_esc(alert.advisory_note)}</p>'
        f'<div class="kv-inline">'
        f'<span><strong>viability_stress_score:</strong> '
        f'<code class="mono">'
        f"{_esc(_fmt_float(alert.viability_stress_score, 3, signed=True))}</code>"
        f"</span>"
        f"<span><strong>is_pan_toxic_confounder:</strong> {_esc(confounder_txt)}</span>"
        f"<span><strong>severity:</strong> <code>{_esc(alert.severity)}</code></span>"
        f"</div>"
        f'<div class="mt-xs"><span class="label-sm">Triggered Szalai markers:</span> '
        f"{markers_html}</div>"
        f"</div>"
    )


def _warnings_box(warnings: Sequence[str], *, title: str = "Warnings & Advisories") -> str:
    unique = _dedupe_preserve(warnings)
    if not unique:
        return ""
    items = "".join(f"<li>{_esc(msg)}</li>" for msg in unique)
    return (
        f'<div class="callout callout-warn" role="note">'
        f'<div class="callout-title">{_esc(title)} ({len(unique)})</div>'
        f'<ul class="compact-list">{items}</ul>'
        f"</div>"
    )


def _precision_warning_callout(prov: ProvenanceBlock) -> str:
    if prov.quantization not in ("int8", "nf4") and prov.precision_warning is None:
        return ""
    msg = prov.precision_warning or QUANTIZED_PRECISION_WARNING_TEMPLATE.format(
        quantization=prov.quantization
    )
    return (
        '<div class="callout callout-quant" role="alert">'
        f'<div class="callout-title">Quantized Precision Notice ({_esc(prov.quantization)})</div>'
        f"<p>{_esc(msg)}</p>"
        '<p class="small muted">Gate 5 reference: <code>nf4</code> (9.02 GB, 99.4% PDS L1, '
        "93.7% global RBO) is the local default for small molecules; <code>int8</code> "
        "(10.78 GB) or <code>bf16</code> (14.40 GB / remote Modal) is recommended for "
        "high-fidelity CRISPRi (embeddings, <code>lm_head</code>, and 85 PLE linears kept "
        "in <code>bfloat16</code>).</p>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Accessible inline <svg> charts (zero external assets, zero http:// xmlns)
# ---------------------------------------------------------------------------


def _render_candidate_tau_svg(
    pairs: Sequence[tuple[MatchResult, CandidateDiagnostic | None]],
    direction: _ReportDirection,
    *,
    is_mode_c: bool,
    chart_id: str,
) -> str:
    """Render Top-15 diverging horizontal signed ``tau_score`` bar chart."""
    shown = pairs[:_MAX_SVG_CANDIDATES]
    if not shown:
        return ""

    width = 820
    left_pad = 196
    right_pad = 148
    top_pad = 50
    row_h = 26
    bar_h = 15
    bottom_pad = 44
    plot_w = width - left_pad - right_pad
    zero_x = left_pad + plot_w / 2.0
    height = top_pad + len(shown) * row_h + bottom_pad

    def x_for_tau(val: float) -> float:
        clamped = max(-100.0, min(100.0, val))
        return zero_x + (clamped / 100.0) * (plot_w / 2.0)

    title_id = f"{chart_id}-title"
    desc_id = f"{chart_id}-desc"
    if direction == "reverse":
        chart_title = f"Top-{len(shown)} Candidates: Signed τ Reversal Potency (−100 to +100)"
        chart_desc = (
            "Horizontal diverging bar chart of calibrated tau_score for the top candidates. "
            "More negative tau (extending left in chlorophyll green) indicates stronger "
            "therapeutic reversal."
        )
        left_note = "← −100 Stronger reversal potency"
        left_color = "#0A7F5A"
        right_note = "+100 Non-reversing / mimic →"
        right_color = "#71717A"
    elif direction == "mimic":
        noun = "Target Modulation" if is_mode_c else "Mimic"
        chart_title = f"Top-{len(shown)} Candidates: Signed τ {noun} Potency (−100 to +100)"
        chart_desc = (
            "Horizontal diverging bar chart of calibrated tau_score for the top candidates. "
            "More positive tau (extending right in chlorophyll green) indicates stronger "
            "desired potency."
        )
        left_note = "← −100 Opposite sign"
        left_color = "#71717A"
        right_note = f"+100 Stronger {noun.lower()} potency →"
        right_color = "#0A7F5A"
    else:
        chart_title = f"Top-{len(shown)} Candidates: Signed τ Connectivity (−100 to +100)"
        chart_desc = (
            "Neutral diverging bar chart of calibrated tau_score: positive values denote mimic "
            "and negative values denote reversal."
        )
        left_note = "← −100 Reverse (−)"
        left_color = "#52525B"
        right_note = "+100 Mimic (+) →"
        right_color = "#0A7F5A"

    parts: list[str] = [
        f'<svg class="chart-svg" role="img" aria-labelledby="{_esc(title_id)} {_esc(desc_id)}" '
        f'data-direction="{_esc(direction)}" viewBox="0 0 {width} {height}">',
        f'<title id="{_esc(title_id)}">{_esc(chart_title)}</title>',
        f'<desc id="{_esc(desc_id)}">{_esc(chart_desc)}</desc>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="2"/>',
        # Directional header hints
        f'<text x="{left_pad}" y="20" font-size="10.5" font-weight="600" '
        f'fill="{left_color}" class="svg-mono">{_esc(left_note)}</text>',
        f'<text x="{left_pad + plot_w}" y="20" font-size="10.5" font-weight="600" '
        f'text-anchor="end" fill="{right_color}" class="svg-mono">{_esc(right_note)}</text>',
    ]

    # Highlight favorable half subtly
    if direction == "reverse":
        parts.append(
            f'<rect x="{left_pad:.1f}" y="{top_pad - 6}" width="{plot_w / 2.0:.1f}" '
            f'height="{len(shown) * row_h + 6}" fill="#0A7F5A" opacity="0.045"/>'
        )
    elif direction == "mimic":
        parts.append(
            f'<rect x="{zero_x:.1f}" y="{top_pad - 6}" width="{plot_w / 2.0:.1f}" '
            f'height="{len(shown) * row_h + 6}" fill="#0A7F5A" opacity="0.045"/>'
        )

    # Vertical reference gridlines
    for tick in (-100, -80, -50, 0, 50, 80, 100):
        tx = x_for_tau(float(tick))
        stroke = "#0F0F10" if tick == 0 else "#E4E4DF"
        sw = "1.2" if tick == 0 else "1"
        dash = "" if tick == 0 else ' stroke-dasharray="2,3"'
        parts.append(
            f'<line x1="{tx:.1f}" y1="{top_pad - 6}" x2="{tx:.1f}" '
            f'y2="{top_pad + len(shown) * row_h}" stroke="{stroke}" '
            f'stroke-width="{sw}"{dash}/>'
        )
        tick_lbl = f"{tick:+d}" if tick != 0 else "0"
        parts.append(
            f'<text x="{tx:.1f}" y="{top_pad - 12}" font-size="9.5" text-anchor="middle" '
            f'fill="#71717A" class="svg-mono">{tick_lbl}</text>'
        )

    # Candidate rows
    for idx, (res, _diag) in enumerate(shown):
        cy = top_pad + idx * row_h + row_h / 2.0
        by = cy - bar_h / 2.0
        tau = float(res.tau_score)
        x_end = x_for_tau(tau)
        bx = min(zero_x, x_end)
        bw = max(1.5, abs(x_end - zero_x))

        if direction == "reverse":
            fill = "#0A7F5A" if tau <= -80.0 else ("#3F9B7B" if tau < 0.0 else "#A1A1AA")
        elif direction == "mimic":
            fill = "#0A7F5A" if tau >= 80.0 else ("#3F9B7B" if tau > 0.0 else "#A1A1AA")
        else:
            fill = "#0A7F5A" if tau >= 0.0 else "#52525B"

        label = _truncate_label(f"{idx + 1}. {res.name}", 24)
        parts.append(
            f'<text x="{left_pad - 20}" y="{cy + 3.5:.1f}" font-size="11" '
            f'text-anchor="end" fill="#0F0F10">{_esc(label)}</text>'
        )

        # Szalai severity marker beside candidate label
        sev = res.toxicity_alert.severity
        mx = left_pad - 10
        if sev == "high":
            parts.append(
                f'<rect x="{mx - 3.75:.1f}" y="{cy - 3.75:.1f}" width="7.5" height="7.5" '
                f'fill="#D12E26" rx="1">'
                f"<title>High Szalai alert (Z={_fmt_float(res.viability_stress_score, 2)})</title>"
                "</rect>"
            )
        elif sev == "moderate":
            pts = (
                f"{mx:.1f},{cy - 4.2:.1f} "
                f"{mx + 4.2:.1f},{cy + 3.8:.1f} {mx - 4.2:.1f},{cy + 3.8:.1f}"
            )
            parts.append(
                f'<polygon points="{pts}" fill="#B45309">'
                f"<title>Moderate Szalai alert (Z={_fmt_float(res.viability_stress_score, 2)})"
                "</title></polygon>"
            )
        else:
            parts.append(
                f'<circle cx="{mx:.1f}" cy="{cy:.1f}" r="3.0" fill="#0A7F5A" opacity="0.85">'
                f"<title>No Szalai alert (Z={_fmt_float(res.viability_stress_score, 2)})</title>"
                "</circle>"
            )

        # Bar
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" '
            f'fill="{fill}" rx="1.5" data-bar-tau="{_fmt_num_attr(tau)}">'
            f"<title>{_esc(res.name)}: tau={_fmt_float(tau, 2, signed=True)}</title></rect>"
        )

        # Right-side annotation column
        annot = f"τ={_fmt_float(tau, 1, signed=True)}"
        if is_mode_c and res.target_specificity_score is not None:
            annot += f" · sp={_fmt_float(res.target_specificity_score, 2)}"
        parts.append(
            f'<text x="{left_pad + plot_w + 10}" y="{cy + 3.5:.1f}" font-size="10.5" '
            f'fill="#52525B" class="svg-mono">{_esc(annot)}</text>'
        )

    # Bottom legend for Szalai markers
    ly = height - 16
    parts.extend(
        [
            f'<text x="{left_pad}" y="{ly}" font-size="9.5" fill="#71717A" '
            'class="svg-mono">Szalai markers:</text>',
            f'<circle cx="{left_pad + 96}" cy="{ly - 3.5}" r="3.0" fill="#0A7F5A"/>',
            f'<text x="{left_pad + 104}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            "none (Z≤2.0)</text>",
            f'<polygon points="{left_pad + 188},{ly - 7.5} {left_pad + 192.5},{ly + 0.5} '
            f'{left_pad + 183.5},{ly + 0.5}" fill="#B45309"/>',
            f'<text x="{left_pad + 198}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            "moderate (2&lt;Z≤3)</text>",
            f'<rect x="{left_pad + 306}" y="{ly - 7.5}" width="7.5" height="7.5" '
            'fill="#D12E26" rx="1"/>',
            f'<text x="{left_pad + 318}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            "high (Z&gt;3.0)</text>",
            "</svg>",
        ]
    )
    return "\n".join(parts)


def _render_driver_genes_svg(
    pairs: Sequence[tuple[MatchResult, CandidateDiagnostic | None]],
    direction: _ReportDirection,
    *,
    chart_id: str,
) -> tuple[str, list[str]]:
    """Render recurring matched/reversed vs aggravated driver genes chart.

    Returns ``(svg_html, top_matched_genes)`` so callers can attach a STRING-db
    deep link for the recurring matched genes.
    """
    up_counts: dict[str, int] = {}
    down_counts: dict[str, int] = {}
    agg_counts: dict[str, int] = {}

    for res, diag in pairs:
        for gene in _dedupe_preserve([g.upper() for g in res.matched_genes_up]):
            up_counts[gene] = up_counts.get(gene, 0) + 1
        for gene in _dedupe_preserve([g.upper() for g in res.matched_genes_down]):
            down_counts[gene] = down_counts.get(gene, 0) + 1
        if diag is not None:
            agg_all = _dedupe_preserve(
                [g.upper() for g in (*diag.aggravated_genes_up, *diag.aggravated_genes_down)]
            )
            for gene in agg_all:
                agg_counts[gene] = agg_counts.get(gene, 0) + 1

    all_genes = set(up_counts) | set(down_counts) | set(agg_counts)
    if not all_genes:
        return ("", [])

    ranked = sorted(
        all_genes,
        key=lambda g: (-(up_counts.get(g, 0) + down_counts.get(g, 0)), -agg_counts.get(g, 0), g),
    )[:_MAX_SVG_DRIVERS]
    top_matched = [g for g in ranked if (up_counts.get(g, 0) + down_counts.get(g, 0)) > 0]
    has_agg = any(agg_counts.get(g, 0) > 0 for g in ranked)

    max_pos = max((up_counts.get(g, 0) + down_counts.get(g, 0) for g in ranked), default=1)
    max_neg = max((agg_counts.get(g, 0) for g in ranked), default=0)
    scale_max = max(1, max_pos, max_neg)

    width = 820
    left_pad = 132
    right_pad = 110
    top_pad = 44
    row_h = 24
    bar_h = 14
    bottom_pad = 38
    plot_w = width - left_pad - right_pad
    zero_x = left_pad + (plot_w * 0.38 if has_agg else 0.0)
    pos_span = (left_pad + plot_w) - zero_x
    neg_span = zero_x - left_pad
    height = top_pad + len(ranked) * row_h + bottom_pad

    title_id = f"{chart_id}-title"
    desc_id = f"{chart_id}-desc"
    if direction == "reverse":
        up_lbl = "Rescued ↑"
        dn_lbl = "Suppressed ↓"
        heading = "Recurring Therapeutically Reversed vs Aggravated Genes"
    elif direction == "mimic":
        up_lbl = "Concordant ↑"
        dn_lbl = "Concordant ↓"
        heading = "Recurring Concordant Leading-Edge Genes"
    else:
        up_lbl = "Matched ↑"
        dn_lbl = "Matched ↓"
        heading = "Recurring Matched Leading-Edge Genes"

    parts: list[str] = [
        f'<svg class="chart-svg" role="img" aria-labelledby="{_esc(title_id)} {_esc(desc_id)}" '
        f'viewBox="0 0 {width} {height}">',
        f'<title id="{_esc(title_id)}">{_esc(heading)}</title>',
        f'<desc id="{_esc(desc_id)}">Candidate occurrence count for the top {len(ranked)} '
        f"driver genes across {len(pairs)} returned candidates.</desc>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="2"/>',
        f'<line x1="{zero_x:.1f}" y1="{top_pad - 6}" x2="{zero_x:.1f}" '
        f'y2="{top_pad + len(ranked) * row_h}" stroke="#0F0F10" stroke-width="1.2"/>',
    ]

    if has_agg:
        parts.append(
            f'<text x="{zero_x - 8:.1f}" y="22" font-size="10" font-weight="600" '
            'text-anchor="end" fill="#D12E26" class="svg-mono">← Aggravated (n candidates)</text>'
        )
    parts.append(
        f'<text x="{zero_x + 8:.1f}" y="22" font-size="10" font-weight="600" '
        f'fill="#0A7F5A" class="svg-mono">{_esc(up_lbl)} / {_esc(dn_lbl)} (n candidates) →</text>'
    )

    for idx, gene in enumerate(ranked):
        cy = top_pad + idx * row_h + row_h / 2.0
        by = cy - bar_h / 2.0
        u = up_counts.get(gene, 0)
        d = down_counts.get(gene, 0)
        a = agg_counts.get(gene, 0)

        parts.append(
            f'<text x="{left_pad - 10}" y="{cy + 3.5:.1f}" font-size="10.5" '
            f'text-anchor="end" fill="#0F0F10" class="svg-mono">'
            f"{_esc(_truncate_label(gene, 15))}</text>"
        )

        if has_agg and a > 0:
            aw = (a / scale_max) * neg_span
            parts.append(
                f'<rect x="{zero_x - aw:.1f}" y="{by:.1f}" width="{aw:.1f}" height="{bar_h}" '
                'fill="#D12E26" rx="1.5">'
                f"<title>{_esc(gene)}: aggravated in {a} candidate(s)</title></rect>"
            )

        cur_x = zero_x
        if u > 0:
            uw = (u / scale_max) * pos_span
            parts.append(
                f'<rect x="{cur_x:.1f}" y="{by:.1f}" width="{uw:.1f}" height="{bar_h}" '
                'fill="#0A7F5A" rx="1.5">'
                f"<title>{_esc(gene)}: {_esc(up_lbl)} in {u} candidate(s)</title></rect>"
            )
            cur_x += uw
        if d > 0:
            dw = (d / scale_max) * pos_span
            parts.append(
                f'<rect x="{cur_x:.1f}" y="{by:.1f}" width="{dw:.1f}" height="{bar_h}" '
                'fill="#52525B" rx="1.5">'
                f"<title>{_esc(gene)}: {_esc(dn_lbl)} in {d} candidate(s)</title></rect>"
            )

        summary = f"{u + d}/{len(pairs)}"
        if has_agg and a > 0:
            summary += f" (agg {a})"
        parts.append(
            f'<text x="{left_pad + plot_w + 10}" y="{cy + 3.5:.1f}" font-size="10" '
            f'fill="#52525B" class="svg-mono">{_esc(summary)}</text>'
        )

    ly = height - 13
    parts.extend(
        [
            f'<rect x="{left_pad}" y="{ly - 8}" width="10" height="8" fill="#0A7F5A" rx="1"/>',
            f'<text x="{left_pad + 14}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            f"{_esc(up_lbl)}</text>",
            f'<rect x="{left_pad + 120}" y="{ly - 8}" width="10" height="8" '
            'fill="#52525B" rx="1"/>',
            f'<text x="{left_pad + 134}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            f"{_esc(dn_lbl)}</text>",
        ]
    )
    if has_agg:
        parts.extend(
            [
                f'<rect x="{left_pad + 248}" y="{ly - 8}" width="10" height="8" '
                'fill="#D12E26" rx="1"/>',
                f'<text x="{left_pad + 262}" y="{ly}" font-size="9.5" '
                'fill="#52525B" class="svg-mono">'
                "Aggravated</text>",
            ]
        )
    parts.append("</svg>")
    return ("\n".join(parts), top_matched)


def _render_mode_c_lfc_svg(
    pairs: Sequence[tuple[MatchResult, CandidateDiagnostic | None]],
    *,
    chart_id: str,
) -> str:
    """Render per-candidate Stage 2 LFC diverging bar chart across Mode C target genes."""
    rows: list[tuple[str, str, int, float]] = []
    for res, diag in pairs[:_MAX_SVG_CANDIDATES]:
        if diag is None or not diag.target_details:
            continue
        for detail in diag.target_details:
            if math.isfinite(detail.stage2_lfc):
                rows.append((res.name, detail.gene, detail.desired_sign, detail.stage2_lfc))
            if len(rows) >= 18:
                break
        if len(rows) >= 18:
            break

    if not rows:
        return ""

    max_abs = max((abs(r[3]) for r in rows), default=1.0)
    if max_abs <= 0.0:
        max_abs = 1.0

    width = 820
    left_pad = 228
    right_pad = 120
    top_pad = 44
    row_h = 24
    bar_h = 14
    bottom_pad = 36
    plot_w = width - left_pad - right_pad
    zero_x = left_pad + plot_w / 2.0
    height = top_pad + len(rows) * row_h + bottom_pad

    title_id = f"{chart_id}-title"
    desc_id = f"{chart_id}-desc"
    parts: list[str] = [
        f'<svg class="chart-svg" role="img" aria-labelledby="{_esc(title_id)} {_esc(desc_id)}" '
        f'viewBox="0 0 {width} {height}">',
        f'<title id="{_esc(title_id)}">Mode C Per-Candidate Target Stage 2 LFC</title>',
        f'<desc id="{_esc(desc_id)}">Predicted Stage 2 log-fold-change per candidate and '
        "target gene; emerald bars match desired direction, amber bars oppose it.</desc>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="2"/>',
        f'<text x="{left_pad}" y="20" font-size="10" fill="#71717A" class="svg-mono">'
        f"−{max_abs:.2f} LFC</text>",
        f'<text x="{zero_x:.1f}" y="20" font-size="10" text-anchor="middle" '
        'fill="#52525B" class="svg-mono">0.00</text>',
        f'<text x="{left_pad + plot_w}" y="20" font-size="10" text-anchor="end" '
        f'fill="#71717A" class="svg-mono">+{max_abs:.2f} LFC</text>',
        f'<line x1="{zero_x:.1f}" y1="{top_pad - 8}" x2="{zero_x:.1f}" '
        f'y2="{top_pad + len(rows) * row_h}" stroke="#0F0F10" stroke-width="1.2"/>',
    ]

    for idx, (cand_name, gene, desired_sign, lfc) in enumerate(rows):
        cy = top_pad + idx * row_h + row_h / 2.0
        by = cy - bar_h / 2.0
        x_end = zero_x + (lfc / max_abs) * (plot_w / 2.0)
        bx = min(zero_x, x_end)
        bw = max(1.5, abs(x_end - zero_x))
        concordant = (lfc > 0 and desired_sign == 1) or (lfc < 0 and desired_sign == -1)
        fill = "#0A7F5A" if concordant else ("#A1A1AA" if lfc == 0.0 else "#B45309")
        arrow = "↑" if desired_sign == 1 else "↓"
        lbl = f"{_truncate_label(cand_name, 18)} · {gene} ({arrow})"
        parts.append(
            f'<text x="{left_pad - 10}" y="{cy + 3.5:.1f}" font-size="10.5" '
            f'text-anchor="end" fill="#0F0F10">{_esc(lbl)}</text>'
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" '
            f'fill="{fill}" rx="1.5">'
            f"<title>{_esc(cand_name)} / {_esc(gene)}: LFC={_fmt_float(lfc, 4, signed=True)}"
            "</title></rect>"
        )
        parts.append(
            f'<text x="{left_pad + plot_w + 10}" y="{cy + 3.5:.1f}" font-size="10" '
            f'fill="#52525B" class="svg-mono">{_esc(_fmt_float(lfc, 3, signed=True))}</text>'
        )

    ly = height - 12
    parts.extend(
        [
            f'<rect x="{left_pad}" y="{ly - 8}" width="10" height="8" fill="#0A7F5A" rx="1"/>',
            f'<text x="{left_pad + 14}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            "Matches desired sign</text>",
            f'<rect x="{left_pad + 162}" y="{ly - 8}" width="10" height="8" '
            'fill="#B45309" rx="1"/>',
            f'<text x="{left_pad + 176}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            "Opposes desired sign</text>",
            "</svg>",
        ]
    )
    return "\n".join(parts)


def _render_basal_range_svg(
    summary: TargetBasalSummary,
    scale_min: float,
    scale_max: float,
    *,
    svg_id: str,
) -> str:
    """Compact inline whisker-range indicator for Stage 2 catalog LFC min/median/max."""
    width = 164
    height = 24
    pad = 10.0
    span = max(1e-6, scale_max - scale_min)

    def x_pos(val: float) -> float:
        return pad + ((val - scale_min) / span) * (width - 2.0 * pad)

    x0 = x_pos(0.0)
    xmin = x_pos(summary.lfc_min)
    xmed = x_pos(summary.lfc_median)
    xmax = x_pos(summary.lfc_max)
    bar_color = "#D12E26" if summary.n_negative_lfc_rows == 0 else "#0A7F5A"
    tid = f"{svg_id}-t"
    did = f"{svg_id}-d"
    return (
        f'<svg class="range-svg" role="img" aria-labelledby="{_esc(tid)} {_esc(did)}" '
        f'viewBox="0 0 {width} {height}">'
        f'<title id="{_esc(tid)}">{_esc(summary.gene)} LFC range</title>'
        f'<desc id="{_esc(did)}">Min {_fmt_float(summary.lfc_min, 3)}, median '
        f"{_fmt_float(summary.lfc_median, 3)}, max {_fmt_float(summary.lfc_max, 3)}.</desc>"
        f'<line x1="{pad:.1f}" y1="12" x2="{width - pad:.1f}" y2="12" '
        'stroke="#E4E4DF" stroke-width="2"/>'
        f'<line x1="{x0:.1f}" y1="3" x2="{x0:.1f}" y2="21" '
        'stroke="#71717A" stroke-width="1" stroke-dasharray="2,2"/>'
        f'<line x1="{xmin:.1f}" y1="12" x2="{xmax:.1f}" y2="12" '
        f'stroke="{bar_color}" stroke-width="3.5" stroke-linecap="round"/>'
        f'<polygon points="{xmed:.1f},6 {xmed + 4:.1f},12 {xmed:.1f},18 {xmed - 4:.1f},12" '
        'fill="#0F0F10"/>'
        "</svg>"
    )


def _render_simulation_lfc_svg(
    top_rows: Sequence[tuple[str, float, float, str]],
    *,
    chart_id: str,
) -> str:
    """Diverging horizontal bar chart of top-20 ``|predicted_lfc|`` genes."""
    if not top_rows:
        return ""

    max_abs = max((abs(r[1]) for r in top_rows), default=1.0)
    if max_abs <= 0.0:
        max_abs = 1.0

    width = 820
    left_pad = 136
    right_pad = 112
    top_pad = 42
    row_h = 22
    bar_h = 13
    bottom_pad = 34
    plot_w = width - left_pad - right_pad
    zero_x = left_pad + plot_w / 2.0
    height = top_pad + len(top_rows) * row_h + bottom_pad

    tid = f"{chart_id}-title"
    did = f"{chart_id}-desc"
    parts: list[str] = [
        f'<svg class="chart-svg" role="img" aria-labelledby="{_esc(tid)} {_esc(did)}" '
        f'viewBox="0 0 {width} {height}">',
        f'<title id="{_esc(tid)}">Top-{len(top_rows)} Simulated Stage 2 |LFC| Genes</title>',
        f'<desc id="{_esc(did)}">Diverging bar chart of top predicted log-fold-changes '
        "from live zero_shot_OOD simulation (chlorophyll green = up, graphite = down)."
        "</desc>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="2"/>',
        f'<text x="{left_pad}" y="20" font-size="10" fill="#52525B" font-weight="600" '
        'class="svg-mono">'
        f"← −{max_abs:.2f} (Down LFC)</text>",
        f'<text x="{zero_x:.1f}" y="20" font-size="10" text-anchor="middle" '
        'fill="#71717A" class="svg-mono">0.00</text>',
        f'<text x="{left_pad + plot_w}" y="20" font-size="10" text-anchor="end" '
        f'fill="#0A7F5A" font-weight="600" class="svg-mono">+{max_abs:.2f} (Up LFC) →</text>',
        f'<line x1="{zero_x:.1f}" y1="{top_pad - 8}" x2="{zero_x:.1f}" '
        f'y2="{top_pad + len(top_rows) * row_h}" stroke="#0F0F10" stroke-width="1.2"/>',
    ]

    for idx, (gene, lfc, _expr, _tag) in enumerate(top_rows):
        cy = top_pad + idx * row_h + row_h / 2.0
        by = cy - bar_h / 2.0
        x_end = zero_x + (lfc / max_abs) * (plot_w / 2.0)
        bx = min(zero_x, x_end)
        bw = max(1.5, abs(x_end - zero_x))
        fill = "#0A7F5A" if lfc >= 0.0 else "#52525B"
        parts.append(
            f'<text x="{left_pad - 10}" y="{cy + 3.5:.1f}" font-size="10.5" '
            f'text-anchor="end" fill="#0F0F10" class="svg-mono">'
            f"{_esc(_truncate_label(gene, 15))}</text>"
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" '
            f'fill="{fill}" rx="1.5">'
            f"<title>{_esc(gene)}: LFC={_fmt_float(lfc, 4, signed=True)}</title></rect>"
        )
        parts.append(
            f'<text x="{left_pad + plot_w + 10}" y="{cy + 3.5:.1f}" font-size="10" '
            f'fill="#52525B" class="svg-mono">{_esc(_fmt_float(lfc, 3, signed=True))}</text>'
        )

    ly = height - 11
    parts.extend(
        [
            f'<rect x="{left_pad}" y="{ly - 8}" width="10" height="8" fill="#0A7F5A" rx="1"/>',
            f'<text x="{left_pad + 14}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            "Predicted LFC &gt; 0 (Up)</text>",
            f'<rect x="{left_pad + 170}" y="{ly - 8}" width="10" height="8" '
            'fill="#52525B" rx="1"/>',
            f'<text x="{left_pad + 184}" y="{ly}" font-size="9.5" fill="#52525B" class="svg-mono">'
            "Predicted LFC &lt; 0 (Down)</text>",
            "</svg>",
        ]
    )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Major section renderers
# ---------------------------------------------------------------------------


def _render_ruo_banner(notice: str) -> str:
    return (
        '<aside class="ruo-banner" role="region" aria-label="Research-Use-Only Notice">'
        '<div class="ruo-inner">'
        '<span class="ruo-pill">RESEARCH-USE-ONLY</span>'
        f'<span class="ruo-text">{_esc(notice)}</span>'
        "</div>"
        "</aside>"
    )


def _render_kpi_strip(cards: Sequence[tuple[str, str, str, str]]) -> str:
    """Render KPI cards from ``(label, value_html, subtext, extra_class)`` tuples."""
    blocks = []
    for label, val_html, sub, extra_cls in cards:
        cls = f"kpi-card {extra_cls}".strip()
        sub_html = f'<div class="kpi-sub">{_esc(sub)}</div>' if sub else ""
        blocks.append(
            f'<div class="{cls}">'
            f'<div class="kpi-label">{_esc(label)}</div>'
            f'<div class="kpi-value">{val_html}</div>'
            f"{sub_html}"
            "</div>"
        )
    return f'<div class="kpi-grid">{"".join(blocks)}</div>'


def _render_jump_nav(links: Sequence[tuple[str, str]]) -> str:
    if not links:
        return ""
    items = "".join(
        f'<a class="nav-pill" href="#{_esc(anchor)}">{_esc(label)}</a>' for anchor, label in links
    )
    return f'<nav class="jump-nav" aria-label="Report sections">{items}</nav>'


def _render_diagnostics_panel(
    query_summary: str,
    diag: SearchDiagnosticsModel,
    warnings: Sequence[str],
    *,
    section_id: str,
    heading: str = "Search Diagnostics & Coverage",
) -> str:
    cov_pct = max(0.0, min(100.0, diag.query_coverage * 100.0))
    cov_cls = "cov-good" if cov_pct >= 80.0 else ("cov-warn" if cov_pct >= 50.0 else "cov-low")

    mods = ", ".join(diag.modalities_filter) if diag.modalities_filter else "All modalities"
    phases = (
        ", ".join(diag.clinical_phases_filter)
        if diag.clinical_phases_filter
        else "All clinical phases"
    )
    max_prom = (
        f"≤ {diag.max_promiscuity_filter:.3f}"
        if diag.max_promiscuity_filter is not None
        else "Unfiltered"
    )
    tox_filter = "High toxicity excluded (Z > 3.0)" if diag.exclude_high_toxicity else "All shown"
    top_n_txt = str(diag.top_n) if diag.top_n is not None else "n/a"
    dir_txt = diag.direction if diag.direction is not None else "n/a"

    dec_bg_html = '<span class="muted">—</span>'
    if diag.decoder_background_n:
        dec_chips = "".join(
            f'<span class="chip chip-neutral mono">{_esc(k)}: {v:,}</span>'
            for k, v in sorted(diag.decoder_background_n.items())
        )
        dec_bg_html = f'<div class="chip-row">{dec_chips}</div>'

    mixed_html = ""
    if diag.mixed_modality_background_diagnostic:
        dumped = json.dumps(
            diag.mixed_modality_background_diagnostic,
            ensure_ascii=True,
            sort_keys=True,
            default=str,
        )
        mixed_html = (
            '<div class="mt-sm">'
            '<span class="label-sm">mixed_modality_background_diagnostic:</span>'
            f'<pre class="pre-code"><code>{_esc(dumped)}</code></pre>'
            "</div>"
        )

    undersized_html = ""
    if diag.undersized_signature:
        u_msg = diag.undersized_warning or (
            "Query signature contains fewer than top_n matched genes in at least one polarity. "
            "stage1_xsum conservatively attenuates |tau| toward 0; stage1_xcos may inflate "
            "extreme |tau| tails ~3–4× on short signatures."
        )
        undersized_html = (
            '<div class="callout callout-warn mt-sm" role="note">'
            '<div class="callout-title">Undersized Signature Flag '
            "(<code>undersized_signature=True</code>)</div>"
            f"<p>{_esc(u_msg)}</p>"
            "</div>"
        )

    hygiene_blocks: list[str] = []
    if diag.missing_genes:
        hygiene_blocks.append(
            f'<div class="hygiene-item">'
            f'<span class="label-sm">Missing from context vocabulary '
            f"({len(diag.missing_genes)}):</span>"
            f"{_gene_chips(diag.missing_genes, chip_class='chip-neutral', inline_limit=24)}"
            "</div>"
        )
    if diag.conflicting_genes:
        hygiene_blocks.append(
            f'<div class="hygiene-item">'
            f'<span class="label-sm">Conflicting genes excluded from both lists '
            f"({len(diag.conflicting_genes)}):</span>"
            f"{_gene_chips(diag.conflicting_genes, chip_class='chip-agg', inline_limit=24)}"
            "</div>"
        )
    if diag.targets_missing:
        hygiene_blocks.append(
            f'<div class="hygiene-item">'
            f'<span class="label-sm">Target genes missing from vocabulary '
            f"({len(diag.targets_missing)}):</span>"
            f"{_gene_chips(diag.targets_missing, chip_class='chip-agg', inline_limit=24)}"
            "</div>"
        )
    hygiene_html = (
        f'<div class="hygiene-grid mt-sm">{"".join(hygiene_blocks)}</div>'
        if hygiene_blocks
        else ""
    )

    return (
        f'<section id="{_esc(section_id)}" class="card">'
        f'<h2 class="sec-title">{_esc(heading)}</h2>'
        f'<p class="query-summary"><strong>Query:</strong> {_esc(query_summary)}</p>'
        '<div class="cov-block">'
        '<div class="cov-head">'
        "<span><strong>Vocabulary Query Coverage:</strong> "
        f'<span class="mono">{diag.n_query_genes_matched:,} / '
        f"{diag.n_query_genes_input:,}</span> genes "
        f"({cov_pct:.1f}%)</span>"
        f'<span class="mono small muted">Selected: {diag.n_up_selected:,} ↑ · '
        f"{diag.n_down_selected:,} ↓</span>"
        "</div>"
        '<div class="cov-track" role="progressbar" '
        f'aria-valuenow="{cov_pct:.1f}" aria-valuemin="0" aria-valuemax="100">'
        f'<div class="cov-fill {cov_cls}" style="width: {cov_pct:.1f}%"></div>'
        "</div>"
        "</div>"
        '<div class="diag-grid mt-sm">'
        f'<div class="kv"><span class="kv-k">query_origin</span>'
        f'<span class="kv-v"><code>{_esc(diag.query_origin)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">direction</span>'
        f'<span class="kv-v"><code>{_esc(dir_txt)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">rank_metric</span>'
        f'<span class="kv-v"><code>{_esc(diag.rank_metric)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">top_n</span>'
        f'<span class="kv-v mono">{_esc(top_n_txt)}</span></div>'
        f'<div class="kv"><span class="kv-k">tau_calibration_method</span>'
        f'<span class="kv-v"><code>{_esc(diag.tau_calibration_method)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">strict_sign</span>'
        f'<span class="kv-v"><code>{_esc(str(diag.strict_sign))}</code></span></div>'
        f'<div class="kv"><span class="kv-k">modalities_filter</span>'
        f'<span class="kv-v">{_esc(mods)}</span></div>'
        f'<div class="kv"><span class="kv-k">clinical_phases_filter</span>'
        f'<span class="kv-v">{_esc(phases)}</span></div>'
        f'<div class="kv"><span class="kv-k">exclude_high_toxicity</span>'
        f'<span class="kv-v">{_esc(tox_filter)}</span></div>'
        f'<div class="kv"><span class="kv-k">max_promiscuity_filter</span>'
        f'<span class="kv-v mono">{_esc(max_prom)}</span></div>'
        f'<div class="kv"><span class="kv-k">background_policy</span>'
        f'<span class="kv-v"><code>{_esc(diag.background_policy)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">background_n</span>'
        f'<span class="kv-v mono">{diag.background_n:,}</span></div>'
        f'<div class="kv"><span class="kv-k">candidates (ret / elig / total)</span>'
        f'<span class="kv-v mono">{diag.n_returned:,} / {diag.n_candidates_eligible:,} / '
        f"{diag.n_candidates_total:,}</span></div>"
        f'<div class="kv"><span class="kv-k">decoder_background_n</span>'
        f'<span class="kv-v">{dec_bg_html}</span></div>'
        "</div>"
        f"{mixed_html}"
        f"{undersized_html}"
        f"{hygiene_html}"
        f"{_warnings_box(warnings, title='Screening Warnings')}"
        "</section>"
    )


def _render_target_basal_panel(
    summaries: Sequence[TargetBasalSummary],
    *,
    section_id: str,
) -> str:
    if not summaries:
        return ""

    scale_min = min([0.0, *(s.lfc_min for s in summaries)])
    scale_max = max([0.0, *(s.lfc_max for s in summaries)])
    if scale_min == scale_max:
        scale_min, scale_max = -0.5, 0.5

    alerts: list[str] = []
    has_blocking_alert = False
    row_html: list[str] = []
    for idx, s in enumerate(summaries):
        soft_clamp = s.n_catalog_rows_checked > 0 and s.n_negative_lfc_rows == 0
        soft_clamp_blocking = soft_clamp and s.desired_direction == "down"
        if soft_clamp_blocking:
            has_blocking_alert = True
        low_basal = (
            s.basal_mean_expr is not None and s.basal_mean_expr < _BASAL_LOW_EXPR_THRESHOLD
        )
        flagged = soft_clamp or low_basal or s.warning is not None

        if flagged:
            reasons: list[str] = []
            if soft_clamp:
                reasons.append("soft-clamp (n_negative_lfc_rows=0; no compound yields LFC < 0)")
            if low_basal and s.basal_mean_expr is not None:
                reasons.append(
                    f"low basal mean_expr={s.basal_mean_expr:.4f} < "
                    f"{_BASAL_LOW_EXPR_THRESHOLD:.2f}"
                )
            if s.warning:
                reasons.append(s.warning)
            alerts.append(f"{s.gene} ({s.desired_direction}): " + " · ".join(reasons))

        dir_badge = (
            '<span class="chip chip-up">↑ up</span>'
            if s.desired_direction == "up"
            else '<span class="chip chip-down">↓ down</span>'
        )
        basal_txt = (
            f'<span class="mono">{s.basal_mean_expr:.4f}</span>'
            if s.basal_mean_expr is not None
            else '<span class="muted">Unavailable</span>'
        )
        if low_basal:
            basal_txt += ' <span class="badge badge-tox-mod">LOW (&lt;0.10)</span>'
        frac_txt = _fmt_pct(s.basal_expressed_frac, 1)
        range_svg = _render_basal_range_svg(
            s, scale_min, scale_max, svg_id=f"{section_id}-r-{idx}"
        )
        status_bits: list[str] = []
        if soft_clamp_blocking:
            status_bits.append('<span class="badge badge-tox-high">Soft-Clamp (0 neg LFC)</span>')
        elif soft_clamp:
            status_bits.append('<span class="badge badge-tox-mod">Soft-Clamp (0 neg LFC)</span>')
        elif low_basal:
            status_bits.append('<span class="badge badge-tox-mod">Low Basal Expr</span>')
        if s.warning:
            status_bits.append(f'<div class="small muted mt-xs">{_esc(s.warning)}</div>')
        if not status_bits:
            status_bits.append('<span class="badge badge-indist">OK</span>')

        tr_cls = "row-softclamp" if soft_clamp_blocking else ""
        row_html.append(
            f'<tr class="{tr_cls}">'
            f'<td><strong class="mono">{_esc(s.gene)}</strong></td>'
            f"<td>{dir_badge}</td>"
            f"<td>{basal_txt}</td>"
            f'<td class="mono">{_esc(frac_txt)}</td>'
            f'<td><code class="small">{_esc(s.basal_expr_source)}</code></td>'
            f'<td class="mono">{s.n_catalog_rows_checked:,}</td>'
            f'<td class="mono">{s.n_negative_lfc_rows:,} / {s.n_positive_lfc_rows:,}</td>'
            f'<td><div class="range-cell">{range_svg}'
            f'<span class="mono tiny muted">'
            f"{_fmt_float(s.lfc_min, 2, signed=True)} / "
            f"{_fmt_float(s.lfc_median, 2, signed=True)} / "
            f"{_fmt_float(s.lfc_max, 2, signed=True)}</span></div></td>"
            f'<td>{"".join(status_bits)}</td>'
            "</tr>"
        )

    alert_box = ""
    if alerts:
        items = "".join(f"<li>{_esc(item)}</li>" for item in alerts)
        callout_cls = "callout-danger" if has_blocking_alert else "callout-warn"
        callout_role = "alert" if has_blocking_alert else "note"
        alert_box = (
            f'<div class="callout {callout_cls} mb-sm" role="{callout_role}">'
            '<div class="callout-title">Soft-Clamp / Low-Basal Expression Alert</div>'
            "<p class=\"small\">Stage 2 <code>ExpressionDecoder</code> enforces a non-negative "
            "exponential soft-clamp (<code>predicted_expr &ge; 0</code>). Genes with zero or near-"
            "zero basal expression in control cells cannot generate negative LFC values "
            "(<code>n_negative_lfc_rows == 0</code>), and validated S3C MoA retrieval is strongest "
            "when basal <code>mean_expr &ge; 0.10</code>.</p>"
            f'<ul class="compact-list">{items}</ul>'
            "</div>"
        )

    return (
        f'<section id="{_esc(section_id)}" class="card">'
        '<h2 class="sec-title">Mode C Target Basal Expression &amp; LFC Distribution</h2>'
        f"{alert_box}"
        '<div class="table-wrap">'
        '<table class="data-table">'
        "<thead><tr>"
        "<th>Target</th>"
        "<th>Desired</th>"
        "<th>Basal Mean Expr</th>"
        "<th>Expressed Frac</th>"
        "<th>Source</th>"
        "<th>Rows Checked</th>"
        "<th>Neg / Pos LFC</th>"
        "<th>Stage 2 LFC (min / med / max)</th>"
        "<th>Status / Warning</th>"
        "</tr></thead>"
        f'<tbody>{"".join(row_html)}</tbody>'
        "</table>"
        "</div>"
        "</section>"
    )


def _render_candidate_table_section(
    pairs: Sequence[tuple[MatchResult, CandidateDiagnostic | None]],
    direction: _ReportDirection,
    *,
    is_mode_c: bool,
    section_id: str,
    table_id: str,
    heading: str,
    subtitle: str,
    empty_message: str,
) -> str:
    if not pairs:
        return (
            f'<section id="{_esc(section_id)}" class="card">'
            f'<h2 class="sec-title">{_esc(heading)}</h2>'
            f'<p class="muted small">{_esc(subtitle)}</p>'
            '<div class="empty-state">'
            "<strong>No eligible candidates returned (0 rows)</strong>"
            f"<p>{_esc(empty_message)}</p>"
            "</div>"
            "</section>"
        )

    # Collect unique clinical phases for dropdown filter
    phases_seen: list[str] = []
    seen_phase_keys: set[str] = set()
    has_unannotated_phase = False
    for res, _ in pairs:
        if res.clinical_phase:
            key = res.clinical_phase.strip().lower()
            if key not in seen_phase_keys:
                seen_phase_keys.add(key)
                phases_seen.append(res.clinical_phase.strip())
        else:
            has_unannotated_phase = True

    phase_opts = ['<option value="all">All phases</option>']
    for phase in sorted(phases_seen, key=str.casefold):
        phase_opts.append(
            f'<option value="{_esc(phase.casefold())}">{_esc(phase)}</option>'
        )
    if has_unannotated_phase:
        phase_opts.append('<option value="unannotated">Unannotated / n/a</option>')

    if direction == "reverse":
        sort_opts = (
            '<option value="potency" selected>'
            "Reversal strength (most negative τ first)</option>"
            '<option value="rank">Original rank</option>'
            '<option value="tau_asc">τ ascending (most negative first)</option>'
            '<option value="tau_desc">τ descending (most positive first)</option>'
            '<option value="abs_tau">|τ| descending</option>'
            '<option value="stress_asc">Viability stress Z (lowest first)</option>'
            '<option value="stress_desc">Viability stress Z (highest first)</option>'
            '<option value="prom_asc">Promiscuity (lowest first)</option>'
            '<option value="spec_desc">Target specificity (highest first)</option>'
        )
        default_sort = "potency"
        up_lbl = "Rescued ↑"
        dn_lbl = "Suppressed ↓"
        matched_heading = "Therapeutically reversed genes"
        agg_heading = "Aggravated disease genes"
    elif direction == "mimic":
        potency_lbl = (
            "Target modulation strength (highest τ first)"
            if is_mode_c
            else "Mimic strength (highest τ first)"
        )
        sort_opts = (
            f'<option value="potency" selected>{_esc(potency_lbl)}</option>'
            '<option value="rank">Original rank</option>'
            '<option value="tau_desc">τ descending (most positive first)</option>'
            '<option value="tau_asc">τ ascending (most negative first)</option>'
            '<option value="abs_tau">|τ| descending</option>'
            '<option value="stress_asc">Viability stress Z (lowest first)</option>'
            '<option value="stress_desc">Viability stress Z (highest first)</option>'
            '<option value="prom_asc">Promiscuity (lowest first)</option>'
            '<option value="spec_desc">Target specificity (highest first)</option>'
        )
        default_sort = "potency"
        up_lbl = "Target modulation ↑" if is_mode_c else "Concordant ↑"
        dn_lbl = "Target modulation ↓" if is_mode_c else "Concordant ↓"
        matched_heading = (
            "Target modulation genes" if is_mode_c else "Concordant leading-edge genes"
        )
        agg_heading = "Discordant / aggravated genes"
    else:
        sort_opts = (
            '<option value="rank" selected>Original rank</option>'
            '<option value="abs_tau">|τ| descending</option>'
            '<option value="tau_desc">τ descending (+ mimic first)</option>'
            '<option value="tau_asc">τ ascending (− reverse first)</option>'
            '<option value="stress_asc">Viability stress Z (lowest first)</option>'
            '<option value="stress_desc">Viability stress Z (highest first)</option>'
            '<option value="prom_asc">Promiscuity (lowest first)</option>'
            '<option value="spec_desc">Target specificity (highest first)</option>'
        )
        default_sort = "rank"
        up_lbl = "Matched ↑"
        dn_lbl = "Matched ↓"
        matched_heading = "Matched genes (signed convention: + mimic / − reverse)"
        agg_heading = "Aggravated genes"

    rows_html: list[str] = []
    for idx, (res, diag) in enumerate(pairs):
        rank = idx + 1
        prom_flag = _resolve_promiscuity_alert(res, diag)
        searchable = " ".join(
            part
            for part in (
                res.name,
                res.perturbation_id,
                res.moa or "",
                " ".join(res.known_targets),
                res.clinical_phase or "",
            )
            if part
        ).casefold()
        phase_key = res.clinical_phase.strip().casefold() if res.clinical_phase else "unannotated"
        targets_preview = (
            ", ".join(res.known_targets[:4])
            + (f" (+{len(res.known_targets) - 4})" if len(res.known_targets) > 4 else "")
            if res.known_targets
            else "—"
        )
        dual_compact = (
            f'<div class="dual-mini mono">'
            f"<span>S1 XSum: {_fmt_float(res.stage1_xsum, 3, signed=True)}</span>"
            f"<span>S1 XCos: {_fmt_float(res.stage1_xcos, 3, signed=True)}</span>"
            f"<span>S2 XSum: {_fmt_float(res.stage2_xsum, 3, signed=True)}</span>"
            f"<span>S2 ρ: {_fmt_float(res.stage2_spearman, 3, signed=True)}</span>"
            "</div>"
        )
        spec_txt = (
            f'<span class="mono">{_fmt_float(res.target_specificity_score, 3, signed=True)}</span>'
            if res.target_specificity_score is not None
            else '<span class="muted">—</span>'
        )
        row_genes_for_string = _select_balanced_genes(
            res.matched_genes_up, res.matched_genes_down, limit=STRINGDB_MAX_GENES
        )
        string_btn = _stringdb_button(row_genes_for_string, label="STRING-db")

        agg_up = diag.aggravated_genes_up if diag is not None else []
        agg_down = diag.aggravated_genes_down if diag is not None else []
        agg_block = ""
        if direction == "reverse" or agg_up or agg_down:
            agg_block = (
                '<div class="detail-panel">'
                f"<h4>{_esc(agg_heading)}</h4>"
                '<div class="gene-pair">'
                f'<div><span class="label-sm">Aggravated ↑ ({len(agg_up)}):</span>'
                f"{_gene_chips(agg_up, chip_class='chip-agg', prefix='+', inline_limit=24)}</div>"
                f'<div><span class="label-sm">Aggravated ↓ ({len(agg_down)}):</span>'
                f"{_gene_chips(agg_down, chip_class='chip-agg-dn', prefix='−', inline_limit=24)}"
                "</div>"
                "</div>"
                "</div>"
            )

        target_details_html = ""
        if diag is not None and diag.target_details:
            td_rows = []
            for td in diag.target_details:
                sign_lbl = "+1 (↑ up)" if td.desired_sign == 1 else "−1 (↓ down)"
                ok = (td.stage2_lfc > 0 and td.desired_sign == 1) or (
                    td.stage2_lfc < 0 and td.desired_sign == -1
                )
                match_pill = (
                    '<span class="badge badge-indist">Concordant</span>'
                    if ok
                    else '<span class="badge badge-tox-mod">Discordant</span>'
                )
                td_rows.append(
                    "<tr>"
                    f'<td class="mono"><strong>{_esc(td.gene)}</strong></td>'
                    f'<td class="mono">{_esc(sign_lbl)}</td>'
                    f'<td class="mono">{_esc(_fmt_float(td.stage2_lfc, 4, signed=True))}</td>'
                    f'<td class="mono">{_esc(_fmt_float(td.stage1_weight, 4, signed=True))}</td>'
                    f"<td>{match_pill}</td>"
                    "</tr>"
                )
            target_details_html = (
                '<div class="detail-panel">'
                "<h4>Mode C Per-Target Evidence (<code>target_details</code>)</h4>"
                '<table class="sub-table"><thead><tr>'
                "<th>Gene</th><th>Desired Sign</th><th>Stage 2 LFC</th>"
                "<th>Stage 1 Weight</th><th>Direction</th>"
                f'</tr></thead><tbody>{"".join(td_rows)}</tbody></table>'
                "</div>"
            )

        chem_html = ""
        if diag is not None and (diag.smiles_canonical or diag.inchikey):
            sm_val = (
                f'<code class="code-wrap">{_esc(diag.smiles_canonical)}</code>'
                if diag.smiles_canonical
                else '<span class="muted">—</span>'
            )
            ik_val = (
                f'<code>{_esc(diag.inchikey)}</code>'
                if diag.inchikey
                else '<span class="muted">—</span>'
            )
            chem_html = (
                '<div class="detail-panel">'
                "<h4>Canonical Chemical Identifiers</h4>"
                '<div class="chem-grid">'
                f'<div><span class="label-sm">smiles_canonical:</span> {sm_val}</div>'
                f'<div><span class="label-sm">inchikey:</span> {ik_val}</div>'
                "</div>"
                "</div>"
            )

        all_targets_html = _gene_chips(
            res.known_targets, chip_class="chip-neutral", empty_text="Unannotated"
        )

        # Primary sortable row with strictly escaped data-* attributes on <tr>
        rows_html.append(
            f'<tr class="cand-row" '
            f'data-row-id="{idx}" '
            f'data-rank="{rank}" '
            f'data-name="{_esc(searchable)}" '
            f'data-tau="{_fmt_num_attr(res.tau_score)}" '
            f'data-abs-tau="{_fmt_num_attr(abs(res.tau_score))}" '
            f'data-tox="{_esc(res.toxicity_alert.severity)}" '
            f'data-stress="{_fmt_num_attr(res.viability_stress_score)}" '
            f'data-prom="{_fmt_num_attr(res.promiscuity_score)}" '
            f'data-prom-alert="{"1" if prom_flag else "0"}" '
            f'data-phase="{_esc(phase_key)}" '
            f'data-spec="{_fmt_num_attr(res.target_specificity_score)}">'
            f'<td class="mono rank-col">#{rank}</td>'
            f"<td>"
            f'<div class="cand-name">{_esc(res.name)}</div>'
            f'<div class="cand-sub"><code class="tiny">{_esc(res.perturbation_id)}</code> · '
            f"{_esc(res.modality)} · {_esc(_fmt_conc(res.concentration_um))}</div>"
            f'<div class="mt-xxs">{_domain_badge(res.provenance.domain_status)}</div>'
            "</td>"
            f'<td><div>{_esc(res.moa or "—")}</div>'
            f'<div class="tiny muted">Targets: {_esc(targets_preview)}</div></td>'
            f'<td><span class="phase-tag">{_esc(res.clinical_phase or "n/a")}</span></td>'
            f"<td>{_tau_cell_html(res.tau_score, direction, is_mode_c=is_mode_c)}</td>"
            f"<td>{dual_compact}</td>"
            f"<td>{spec_txt}</td>"
            f"<td>{_toxicity_badge(res.toxicity_alert, compact=True)}</td>"
            f"<td>{_promiscuity_badge(res.promiscuity_score, prom_flag)}</td>"
            "</tr>"
        )

        # Full-width expandable details companion row (100% readable without JS)
        rows_html.append(
            f'<tr class="cand-detail-row" data-parent-id="{idx}">'
            '<td colspan="9">'
            '<details class="row-details">'
            f"<summary>Inspect details for <strong>{_esc(res.name)}</strong> "
            f"(+{len(res.matched_genes_up)} / −{len(res.matched_genes_down)} genes"
            f"{f', {len(agg_up) + len(agg_down)} aggravated' if (agg_up or agg_down) else ''}"
            f"{', chemical IDs' if (diag and (diag.smiles_canonical or diag.inchikey)) else ''})"
            "</summary>"
            '<div class="detail-body">'
            '<div class="detail-panel">'
            "<h4>Complete Dual-Space Scores &amp; Metadata</h4>"
            '<div class="score-grid mono">'
            f"<div><span>tau_score</span><strong>{_fmt_float(res.tau_score, 3, signed=True)}"
            "</strong></div>"
            f"<div><span>stage1_xsum</span><strong>{_fmt_float(res.stage1_xsum, 4, signed=True)}"
            "</strong></div>"
            f"<div><span>stage1_xcos</span><strong>{_fmt_float(res.stage1_xcos, 4, signed=True)}"
            "</strong></div>"
            f"<div><span>stage2_xsum</span><strong>{_fmt_float(res.stage2_xsum, 4, signed=True)}"
            "</strong></div>"
            f"<div><span>stage2_xcos</span><strong>{_fmt_float(res.stage2_xcos, 4, signed=True)}"
            "</strong></div>"
            f"<div><span>stage2_spearman</span><strong>"
            f"{_fmt_float(res.stage2_spearman, 4, signed=True)}</strong></div>"
            f"<div><span>target_specificity</span><strong>"
            f"{_fmt_float(res.target_specificity_score, 4, signed=True)}</strong></div>"
            f"<div><span>promiscuity_score</span><strong>"
            f"{_fmt_float(res.promiscuity_score, 4)}</strong></div>"
            f"<div><span>context_id</span><strong>{_esc(res.context_id)}</strong></div>"
            "</div>"
            f'<div class="mt-xs"><span class="label-sm">Known targets:</span> '
            f"{all_targets_html}</div>"
            "</div>"
            f"{_toxicity_detail_card(res.toxicity_alert)}"
            f"{chem_html}"
            f"{target_details_html}"
            '<div class="detail-panel">'
            f'<div class="panel-head-row"><h4>{_esc(matched_heading)}</h4>{string_btn}</div>'
            '<div class="gene-pair">'
            f'<div><span class="label-sm">{_esc(up_lbl)} ({len(res.matched_genes_up)}):</span>'
            + _gene_chips(
                res.matched_genes_up, chip_class="chip-up", prefix="+", inline_limit=28
            )
            + "</div>"
            f'<div><span class="label-sm">{_esc(dn_lbl)} ({len(res.matched_genes_down)}):</span>'
            + _gene_chips(
                res.matched_genes_down, chip_class="chip-down", prefix="−", inline_limit=28
            )
            + "</div>"
            "</div>"
            "</div>"
            f"{agg_block}"
            "</div>"
            "</details>"
            "</td>"
            "</tr>"
        )

    legend_note = (
        '<p class="tiny muted mt-xs">Signed τ legend: in neutral result lists, '
        "<strong>positive τ (+)</strong> indicates transcriptional mimicry and "
        "<strong>negative τ (−)</strong> indicates signature reversal.</p>"
        if direction == "neutral"
        else ""
    )

    return (
        f'<section id="{_esc(section_id)}" class="card" data-phenocel-table="{_esc(table_id)}" '
        f'data-direction="{_esc(direction)}" data-default-sort="{_esc(default_sort)}">'
        f'<div class="sec-head-row">'
        f'<div><h2 class="sec-title">{_esc(heading)}</h2>'
        f'<p class="muted small">{_esc(subtitle)}</p></div>'
        f'<div class="table-count mono small" data-role="count">'
        f"Showing {len(pairs)} of {len(pairs)} candidates</div>"
        "</div>"
        '<div class="toolbar no-print" aria-label="Candidate table filters and sorting">'
        '<label class="tool-field"><span>Search</span>'
        '<input type="search" data-role="search" '
        'placeholder="Name, ID, MoA, target…"></label>'
        '<label class="tool-field"><span>Toxicity</span>'
        '<select data-role="tox">'
        '<option value="all">All severities</option>'
        '<option value="exclude_high">Exclude high (Z &gt; 3.0)</option>'
        '<option value="none_only">None only (Z &le; 2.0)</option>'
        "</select></label>"
        '<label class="tool-field"><span>Clinical Phase</span>'
        f'<select data-role="phase">{"".join(phase_opts)}</select></label>'
        '<label class="tool-field"><span>Sort by</span>'
        f'<select data-role="sort">{sort_opts}</select></label>'
        '<label class="tool-check">'
        '<input type="checkbox" data-role="hide-prom"> '
        f"<span>Hide promiscuous (&ge;{_PROMISCUITY_ALERT_THRESHOLD:.2f})</span></label>"
        '<div class="tool-actions">'
        '<button type="button" class="btn-ghost" data-role="toggle-details">'
        "Expand all</button>"
        '<button type="button" class="btn-ghost" data-role="reset">Reset</button>'
        "</div>"
        "</div>"
        f"{legend_note}"
        '<div class="table-wrap">'
        '<table class="data-table cand-table">'
        "<thead><tr>"
        "<th>Rank</th>"
        "<th>Candidate</th>"
        "<th>MoA &amp; Targets</th>"
        "<th>Phase</th>"
        "<th>Calibrated τ</th>"
        "<th>Dual-Space Scores</th>"
        "<th>Specificity</th>"
        "<th>ToxicityAlert</th>"
        "<th>Promiscuity</th>"
        "</tr></thead>"
        f'<tbody data-role="tbody">{"".join(rows_html)}'
        '<tr class="no-filter-matches" data-role="empty-row" style="display:none">'
        '<td colspan="9">No candidates match the active filters. Click <strong>Reset</strong> '
        "to restore all rows.</td></tr>"
        "</tbody>"
        "</table>"
        "</div>"
        "</section>"
    )


def _render_charts_section(
    pairs: Sequence[tuple[MatchResult, CandidateDiagnostic | None]],
    direction: _ReportDirection,
    *,
    is_mode_c: bool,
    section_id: str,
) -> str:
    if not pairs:
        return ""
    tau_svg = _render_candidate_tau_svg(
        pairs, direction, is_mode_c=is_mode_c, chart_id=f"{section_id}-tau"
    )
    if is_mode_c:
        driver_svg = _render_mode_c_lfc_svg(pairs, chart_id=f"{section_id}-mc")
        driver_title = "Per-Candidate Stage 2 Target LFC"
        driver_footer = ""
        if not driver_svg:
            driver_svg, top_genes = _render_driver_genes_svg(
                pairs, direction, chart_id=f"{section_id}-drv"
            )
            driver_title = "Recurring Matched Genes"
            driver_footer = _stringdb_button(top_genes, label="STRING-db (recurring drivers)")
    else:
        driver_svg, top_genes = _render_driver_genes_svg(
            pairs, direction, chart_id=f"{section_id}-drv"
        )
        driver_title = (
            "Recurring Reversed vs Aggravated Driver Genes"
            if direction == "reverse"
            else "Recurring Leading-Edge Driver Genes"
        )
        driver_footer = _stringdb_button(top_genes, label="STRING-db (recurring drivers)")

    driver_block = ""
    if driver_svg:
        driver_block = (
            '<div class="chart-card mt-md">'
            f'<div class="panel-head-row"><h3>{_esc(driver_title)}</h3>{driver_footer}</div>'
            f"{driver_svg}"
            "</div>"
        )

    return (
        f'<section id="{_esc(section_id)}" class="card">'
        '<h2 class="sec-title">Visual Summary</h2>'
        '<div class="chart-card">'
        f"<h3>Candidate Overview · Calibrated Signed τ (Top {min(len(pairs), _MAX_SVG_CANDIDATES)})"
        "</h3>"
        f"{tau_svg}"
        "</div>"
        f"{driver_block}"
        "</section>"
    )


def _render_screening_body(
    response: ScreeningResponse,
    *,
    id_prefix: str,
    is_secondary: bool = False,
) -> str:
    direction = _resolve_direction(response)
    is_mode_c = response.mode == "mode_c_target_modulation"
    pairs = _pair_results_with_diagnostics(response.results, response.candidate_diagnostics)

    if is_mode_c and any(s.n_negative_lfc_rows == 0 for s in response.target_basal_summaries):
        empty_msg = (
            "Zero candidates passed eligibility (e.g., Stage 2 non-negative soft-clamp on "
            "unexpressed/low-basal target gene when requesting downregulation). Review the "
            "Target Basal Expression table and warnings above."
        )
    else:
        empty_msg = (
            "No catalog perturbations satisfied the query signature, sign constraint, and "
            "active filters. Relax filters or verify gene symbol overlap in Diagnostics."
        )

    dir_desc = (
        "More negative τ indicates stronger therapeutic reversal potency."
        if direction == "reverse"
        else (
            "More positive τ and higher target_specificity_score indicate stronger, cleaner "
            "target modulation."
            if is_mode_c
            else "More positive τ indicates stronger transcriptional phenocopy concordance."
        )
    )
    table_heading = (
        "Reference Catalog Candidates (for Simulated Query)"
        if is_secondary
        else "Ranked Candidate Perturbations"
    )
    diag_heading = (
        "Secondary Catalog Search Diagnostics"
        if is_secondary
        else "Search Diagnostics & Coverage"
    )

    sections = [
        _render_diagnostics_panel(
            response.query_summary,
            response.diagnostics,
            response.warnings,
            section_id=f"{id_prefix}diagnostics",
            heading=diag_heading,
        ),
        _render_target_basal_panel(
            response.target_basal_summaries,
            section_id=f"{id_prefix}basal",
        ),
        _render_charts_section(
            pairs,
            direction,
            is_mode_c=is_mode_c,
            section_id=f"{id_prefix}charts",
        ),
        _render_candidate_table_section(
            pairs,
            direction,
            is_mode_c=is_mode_c,
            section_id=f"{id_prefix}candidates",
            table_id=f"{id_prefix}cand-table",
            heading=table_heading,
            subtitle=dir_desc,
            empty_message=empty_msg,
        ),
    ]
    return "\n".join(s for s in sections if s)


def _render_atomic_spec_fields(spec: PerturbationSpec) -> str:
    cells: list[str] = [
        f'<div class="kv"><span class="kv-k">modality</span>'
        f'<span class="kv-v"><code>{_esc(spec.modality)}</code></span></div>',
        f'<div class="kv"><span class="kv-k">context_id</span>'
        f'<span class="kv-v"><code>{_esc(spec.context_id)}</code></span></div>',
        f'<div class="kv"><span class="kv-k">decoder_name</span>'
        f'<span class="kv-v"><code>{_esc(spec.decoder_name)}</code></span></div>',
    ]
    if spec.drug_name is not None:
        cells.append(
            f'<div class="kv"><span class="kv-k">drug_name</span>'
            f'<span class="kv-v"><strong>{_esc(spec.drug_name)}</strong></span></div>'
        )
    if spec.smiles is not None:
        cells.append(
            f'<div class="kv kv-wide"><span class="kv-k">smiles</span>'
            f'<span class="kv-v"><code class="code-wrap">{_esc(spec.smiles)}</code></span></div>'
        )
    if spec.concentration_um is not None:
        cells.append(
            f'<div class="kv"><span class="kv-k">concentration_um</span>'
            f'<span class="kv-v mono">{_esc(_fmt_conc(spec.concentration_um))}</span></div>'
        )
    if spec.gene_symbol is not None:
        cells.append(
            f'<div class="kv"><span class="kv-k">gene_symbol</span>'
            f'<span class="kv-v mono"><strong>{_esc(spec.gene_symbol)}</strong></span></div>'
        )
    if spec.treatment_name is not None:
        cells.append(
            f'<div class="kv"><span class="kv-k">treatment_name</span>'
            f'<span class="kv-v"><strong>{_esc(spec.treatment_name)}</strong></span></div>'
        )
    return f'<div class="diag-grid">{"".join(cells)}</div>'


def _render_perturbation_spec(spec: PerturbationSpec) -> str:
    base = _render_atomic_spec_fields(spec)
    if spec.modality != "combinatorial" or not spec.components:
        return base
    comp_rows: list[str] = []
    for idx, comp in enumerate(spec.components, start=1):
        target_desc = (
            comp.drug_name
            or comp.gene_symbol
            or comp.treatment_name
            or "—"
        )
        extra = (
            f'<code class="code-wrap tiny">{_esc(comp.smiles)}</code>'
            if comp.smiles
            else '<span class="muted">—</span>'
        )
        comp_rows.append(
            "<tr>"
            f'<td class="mono">#{idx}</td>'
            f'<td><code>{_esc(comp.modality)}</code></td>'
            f"<td><strong>{_esc(target_desc)}</strong></td>"
            f'<td class="mono">{_esc(_fmt_conc(comp.concentration_um))}</td>'
            f"<td>{extra}</td>"
            "</tr>"
        )
    return (
        f"{base}"
        '<div class="mt-sm">'
        f'<span class="label-sm">Combinatorial Components ({len(spec.components)} atomic):</span>'
        '<div class="table-wrap mt-xxs">'
        '<table class="sub-table">'
        "<thead><tr><th>#</th><th>Modality</th><th>Name / Gene / Treatment</th>"
        "<th>Dose</th><th>SMILES</th></tr></thead>"
        f'<tbody>{"".join(comp_rows)}</tbody>'
        "</table></div></div>"
    )


def _describe_spec_short(spec: PerturbationSpec) -> str:
    if spec.modality == "small_molecule" and spec.drug_name:
        return f"{spec.drug_name} ({_fmt_conc(spec.concentration_um)})"
    if spec.modality in ("crispr_knockdown", "cytokine") and spec.gene_symbol:
        return f"{spec.gene_symbol} ({spec.modality})"
    if spec.modality == "clinical" and spec.treatment_name:
        return spec.treatment_name
    if spec.modality == "combinatorial" and spec.components:
        parts = [_describe_spec_short(c) for c in spec.components]
        return " + ".join(parts)
    return spec.modality


def _render_simulation_primary_section(sim: SimulationResponse) -> str:
    pred: PerturbationPrediction = sim.prediction
    prov = pred.provenance
    up_set = {g.strip().upper() for g in pred.stage1_up if g.strip()}
    dn_set = {g.strip().upper() for g in pred.stage1_down if g.strip()}

    # Build top-20 |predicted_lfc| Stage 2 table rows
    triples: list[tuple[str, float, float, str]] = []
    for gene, lfc, expr in zip(pred.genes, pred.predicted_lfc, pred.predicted_expr, strict=True):
        if not math.isfinite(lfc):
            continue
        norm_g = gene.strip().upper()
        tag = "+ up" if norm_g in up_set else ("− down" if norm_g in dn_set else "—")
        triples.append((gene, float(lfc), float(expr), tag))
    triples.sort(key=lambda item: (-abs(item[1]), item[0]))
    top_stage2 = triples[:_MAX_SIM_STAGE2_ROWS]

    sim_svg = _render_simulation_lfc_svg(top_stage2, chart_id="sim-stage2-lfc")
    stage2_rows_html = []
    for rank, (gene, lfc, expr, tag) in enumerate(top_stage2, start=1):
        tag_html = (
            '<span class="chip chip-up">+ up</span>'
            if tag == "+ up"
            else ('<span class="chip chip-down">− down</span>' if tag == "− down" else "—")
        )
        lfc_cls = "lfc-pos" if lfc > 0 else ("lfc-neg" if lfc < 0 else "muted")
        stage2_rows_html.append(
            "<tr>"
            f'<td class="mono">#{rank}</td>'
            f'<td class="mono"><strong>{_esc(gene)}</strong></td>'
            f'<td class="mono {lfc_cls}">{_esc(_fmt_float(lfc, 4, signed=True))}</td>'
            f'<td class="mono">{_esc(_fmt_float(expr, 4))}</td>'
            f"<td>{tag_html}</td>"
            "</tr>"
        )

    stage1_for_string = _select_balanced_genes(
        pred.stage1_up, pred.stage1_down, limit=STRINGDB_MAX_GENES
    )
    string_btn = _stringdb_button(
        stage1_for_string, label="Inspect Stage 1 genes in STRING-db"
    )
    sha_html = (
        f'<code class="sha256">{_esc(prov.prompt_sha256)}</code>'
        if prov.prompt_sha256
        else '<span class="muted">Unavailable</span>'
    )
    conc_val = (
        prov.concentration_um
        if prov.concentration_um is not None
        else pred.spec.concentration_um
    )

    stage2_block = (
        '<p class="muted small">No finite Stage 2 expression predictions present.</p>'
        if not top_stage2
        else (
            f'<div class="chart-card">{sim_svg}</div>'
            '<div class="table-wrap mt-sm">'
            '<table class="data-table">'
            "<thead><tr><th>Rank</th><th>HGNC Gene</th><th>Predicted LFC</th>"
            "<th>Predicted Expr (&ge;0)</th><th>Stage 1 Residual</th></tr></thead>"
            f'<tbody>{"".join(stage2_rows_html)}</tbody>'
            "</table></div>"
        )
    )

    return (
        '<section id="simulation" class="card card-ood">'
        '<div class="sec-head-row">'
        "<div>"
        '<h2 class="sec-title">Primary Forward Simulation '
        f'<span class="muted small">· {_esc(_describe_spec_short(pred.spec))}</span></h2>'
        '<p class="small muted">Live <em>in silico</em> perturbation prediction executed via '
        f"<code>{_esc(prov.backend_type)}</code>. Out-of-distribution hypotheses require "
        "experimental validation.</p>"
        "</div>"
        '<div class="badge-stack">'
        f"{_domain_badge(prov.domain_status)}"
        f"{_quantization_badge(prov.quantization)}"
        "</div>"
        "</div>"
        f"{_precision_warning_callout(prov)}"
        '<div class="detail-panel mt-sm">'
        "<h4>Perturbation Specification (<code>PerturbationSpec</code>)</h4>"
        f"{_render_perturbation_spec(pred.spec)}"
        "</div>"
        '<div class="detail-panel mt-sm">'
        "<h4>Execution, Reproducibility &amp; Cache Telemetry</h4>"
        '<div class="diag-grid">'
        f'<div class="kv"><span class="kv-k">backend_type</span>'
        f'<span class="kv-v"><code>{_esc(prov.backend_type)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">quantization</span>'
        f'<span class="kv-v">{_quantization_badge(prov.quantization)}</span></div>'
        f'<div class="kv"><span class="kv-k">n_repeats</span>'
        f'<span class="kv-v mono">{pred.n_repeats}</span></div>'
        f'<div class="kv"><span class="kv-k">concentration_um</span>'
        f'<span class="kv-v mono">{_esc(_fmt_conc(conc_val))}</span></div>'
        f'<div class="kv"><span class="kv-k">cache_hits / cache_misses</span>'
        f'<span class="kv-v mono">{sim.cache_hits} hits / {sim.cache_misses} misses</span></div>'
        f'<div class="kv"><span class="kv-k">provenance.cache_hit</span>'
        f'<span class="kv-v"><code>{_esc(str(prov.cache_hit))}</code></span></div>'
        f'<div class="kv kv-wide"><span class="kv-k">prompt_sha256</span>'
        f'<span class="kv-v">{sha_html}</span></div>'
        "</div>"
        "</div>"
        '<div class="mt-sm">'
        + _toxicity_detail_card(
            pred.toxicity,
            heading="Predicted Cytotoxicity / Viability Stress (prediction.toxicity)",
        )
        + "</div>"
        f"{_warnings_box(sim.warnings, title='Simulation Warnings')}"
        '<div class="detail-panel mt-sm">'
        f'<div class="panel-head-row">'
        "<h4>Stage 1 Discrete Residual Genes "
        f"(+{len(pred.stage1_up)} ↑ / −{len(pred.stage1_down)} ↓)</h4>"
        f"{string_btn}"
        "</div>"
        '<div class="gene-pair">'
        f'<div><span class="label-sm">stage1_up ({len(pred.stage1_up)}):</span>'
        f"{_gene_chips(pred.stage1_up, chip_class='chip-up', prefix='+', inline_limit=40)}</div>"
        f'<div><span class="label-sm">stage1_down ({len(pred.stage1_down)}):</span>'
        f"{_gene_chips(pred.stage1_down, chip_class='chip-down', prefix='−', inline_limit=40)}"
        "</div>"
        "</div>"
        "</div>"
        '<div class="detail-panel mt-sm">'
        f"<h4>Stage 2 Predicted LFC — Top {len(top_stage2)} by |predicted_lfc| "
        f"(of {len(pred.genes):,} decoded genes)</h4>"
        f"{stage2_block}"
        "</div>"
        "</section>"
    )


def _render_enrichment_panel(enrichment: Mapping[str, Any] | None) -> str:
    if enrichment is None:
        return (
            '<div class="detail-panel">'
            "<h4>Pathway Enrichment</h4>"
            '<p class="muted small">Not requested for this dossier '
            "(<code>enrichment_provider='none'</code>).</p>"
            "</div>"
        )

    provider = str(enrichment.get("provider") or "unknown")
    status = str(enrichment.get("status") or "unknown")
    from_cache = bool(enrichment.get("from_cache", False))
    source_ver = enrichment.get("source_version")
    bg_scope = enrichment.get("background_scope")
    http_status = enrichment.get("http_status")
    err_msg = enrichment.get("error_message")
    raw_libs = enrichment.get("library_or_sources")
    libs = (
        ", ".join(str(x) for x in raw_libs)
        if isinstance(raw_libs, (list, tuple)) and raw_libs
        else "—"
    )
    raw_qgenes = enrichment.get("query_genes")
    n_qgenes = len(raw_qgenes) if isinstance(raw_qgenes, (list, tuple)) else 0

    meta_strip = (
        '<div class="kv-inline small">'
        f"<span><strong>Provider:</strong> <code>{_esc(provider)}</code></span>"
        f"<span><strong>Library / Sources:</strong> {_esc(libs)}</span>"
        f"<span><strong>Query genes:</strong> <span class=\"mono\">{n_qgenes}</span></span>"
        f"<span><strong>From cache:</strong> {'Yes' if from_cache else 'No'}</span>"
        + (
            f"<span><strong>Version:</strong> <code>{_esc(source_ver)}</code></span>"
            if source_ver
            else ""
        )
        + (
            f"<span><strong>Background:</strong> <code>{_esc(bg_scope)}</code></span>"
            if bg_scope
            else ""
        )
        + (
            f"<span><strong>HTTP:</strong> <code>{_esc(http_status)}</code></span>"
            if http_status is not None
            else ""
        )
        + "</div>"
    )

    body_html: str
    raw_terms = enrichment.get("terms")
    if status in ("ok", "cached"):
        if isinstance(raw_terms, list) and raw_terms:
            t_rows: list[str] = []
            for item in raw_terms:
                if not isinstance(item, Mapping):
                    continue
                t_src = str(item.get("source") or "—")
                t_id = str(item.get("term_id") or "—")
                t_name = str(item.get("term_name") or "—")
                pval = _fmt_pval(item.get("p_value"))
                adjp = _fmt_pval(item.get("adjusted_p_value"))
                odds = item.get("odds_ratio")
                comb = item.get("combined_score")
                metric_parts: list[str] = []
                if isinstance(odds, (int, float)) and not isinstance(odds, bool):
                    metric_parts.append(f"OR={_fmt_float(float(odds), 2)}")
                if isinstance(comb, (int, float)) and not isinstance(comb, bool):
                    metric_parts.append(f"CS={_fmt_float(float(comb), 1)}")
                metric_txt = " · ".join(metric_parts) if metric_parts else "—"

                inter = item.get("intersection_size")
                tsize = item.get("term_size")
                overlap_txt = (
                    f"{inter}/{tsize}"
                    if isinstance(inter, int)
                    and not isinstance(inter, bool)
                    and isinstance(tsize, int)
                    and not isinstance(tsize, bool)
                    else (
                        str(inter)
                        if isinstance(inter, int) and not isinstance(inter, bool)
                        else "—"
                    )
                )
                sig = item.get("significant")
                sig_txt = (
                    '<span class="badge badge-indist">Yes</span>'
                    if sig is True
                    else ('<span class="muted">No</span>' if sig is False else "—")
                )
                raw_ov = item.get("overlapping_genes")
                ov_genes = (
                    [str(g) for g in raw_ov] if isinstance(raw_ov, (list, tuple)) else []
                )
                t_rows.append(
                    "<tr>"
                    f'<td><code class="tiny">{_esc(t_src)}</code></td>'
                    f'<td class="mono tiny">{_esc(t_id)}</td>'
                    f"<td><strong>{_esc(t_name)}</strong></td>"
                    f'<td class="mono">{_esc(pval)}</td>'
                    f'<td class="mono">{_esc(adjp)}</td>'
                    f'<td class="mono tiny">{_esc(metric_txt)}</td>'
                    f'<td class="mono">{_esc(overlap_txt)}</td>'
                    f"<td>{sig_txt}</td>"
                    f"<td>{_gene_chips(ov_genes, chip_class='chip-neutral', inline_limit=10)}</td>"
                    "</tr>"
                )
            body_html = (
                '<div class="table-wrap mt-xs">'
                '<table class="sub-table">'
                "<thead><tr><th>Source</th><th>Term ID</th><th>Term Name</th>"
                "<th>p-value</th><th>Adj. p</th><th>OR / Score</th>"
                "<th>Overlap</th><th>Sig.</th><th>Genes</th></tr></thead>"
                f'<tbody>{"".join(t_rows)}</tbody>'
                "</table></div>"
            )
        else:
            body_html = (
                '<p class="muted small mt-xs">Enrichment succeeded with 0 pathway terms '
                "returned.</p>"
            )
    else:
        default_note = _DEGRADED_STATUS_MESSAGES.get(
            status, f"Enrichment unavailable (status={status})."
        )
        err_line = f"<p class=\"tiny mono muted\">{_esc(err_msg)}</p>" if err_msg else ""
        body_html = (
            '<div class="callout callout-info mt-xs" role="note">'
            f'<div class="callout-title">Degraded / Skipped Enrichment ({_esc(status)})</div>'
            f"<p class=\"small\">{_esc(default_note)}</p>"
            f"{err_line}"
            "</div>"
        )

    return (
        '<div class="detail-panel">'
        f'<div class="panel-head-row"><h4>Pathway Enrichment ({_esc(provider)})</h4>'
        f"{_status_badge(status)}</div>"
        f"{meta_strip}"
        f"{body_html}"
        "</div>"
    )


def _render_literature_panel(literature: Mapping[str, Any] | None) -> str:
    if literature is None:
        return (
            '<div class="detail-panel">'
            "<h4>Europe PMC Literature Co-Mentions</h4>"
            '<p class="muted small">Not requested for this dossier '
            "(<code>include_literature=False</code>).</p>"
            "</div>"
        )

    status = str(literature.get("status") or "unknown")
    query_string = str(literature.get("query_string") or "")
    raw_terms = literature.get("query_terms")
    terms_txt = (
        ", ".join(str(t) for t in raw_terms)
        if isinstance(raw_terms, (list, tuple)) and raw_terms
        else "—"
    )
    raw_count = literature.get("hit_count", 0)
    hit_count = (
        raw_count if isinstance(raw_count, int) and not isinstance(raw_count, bool) else 0
    )
    from_cache = bool(literature.get("from_cache", False))
    source_ver = literature.get("source_version")
    http_status = literature.get("http_status")
    err_msg = literature.get("error_message")

    meta_strip = (
        '<div class="kv-inline small">'
        f"<span><strong>Terms:</strong> {_esc(terms_txt)}</span>"
        f'<span><strong>Total hits:</strong> <span class="mono">{hit_count:,}</span></span>'
        f"<span><strong>From cache:</strong> {'Yes' if from_cache else 'No'}</span>"
        + (
            f"<span><strong>API Version:</strong> <code>{_esc(source_ver)}</code></span>"
            if source_ver
            else ""
        )
        + (
            f"<span><strong>HTTP:</strong> <code>{_esc(http_status)}</code></span>"
            if http_status is not None
            else ""
        )
        + "</div>"
        + (
            f'<div class="tiny mt-xxs"><strong>Query:</strong> '
            f'<code class="code-wrap">{_esc(query_string)}</code></div>'
            if query_string
            else ""
        )
    )

    body_html: str
    raw_hits = literature.get("hits")
    if status in ("ok", "cached"):
        if isinstance(raw_hits, list) and raw_hits:
            items: list[str] = []
            for hit in raw_hits:
                if not isinstance(hit, Mapping):
                    continue
                h_title = str(hit.get("title") or "Untitled record")
                h_authors = str(hit.get("author_string") or "")
                h_journal = str(hit.get("journal_title") or "")
                h_year = hit.get("pub_year")
                h_source = hit.get("source")
                h_rid = hit.get("record_id")
                h_pmid = hit.get("pmid")
                h_doi = hit.get("doi")

                year_str = (
                    str(h_year)
                    if isinstance(h_year, int) and not isinstance(h_year, bool)
                    else ""
                )
                cite_meta = " · ".join(p for p in (h_authors, h_journal, year_str) if p)

                links: list[str] = []
                pm_url = _build_pubmed_url(h_source, h_pmid)
                if pm_url is not None and isinstance(h_pmid, str):
                    links.append(
                        _ext_link(
                            pm_url,
                            f"PubMed {h_pmid.strip()} ↗",
                            css_class="btn-link",
                        )
                    )
                epmc_url = _build_epmc_url(h_source, h_rid)
                if epmc_url is not None:
                    links.append(
                        _ext_link(
                            epmc_url,
                            f"Europe PMC ({str(h_source).strip()}:{str(h_rid).strip()}) ↗",
                            css_class="btn-link",
                        )
                    )
                doi_url = _build_doi_url(h_doi)
                if doi_url is not None:
                    links.append(_ext_link(doi_url, "DOI ↗", css_class="btn-link"))

                raw_id_label = (
                    f'<span class="tiny mono muted">'
                    f"{_esc(str(h_source or '?'))}:{_esc(str(h_rid or '?'))}</span>"
                    if not links
                    else ""
                )
                links_html = (
                    f'<div class="link-row">{"".join(links)}</div>'
                    if links
                    else raw_id_label
                )
                items.append(
                    '<li class="lit-item">'
                    f'<div class="lit-title">{_esc(h_title)}</div>'
                    + (f'<div class="lit-meta">{_esc(cite_meta)}</div>' if cite_meta else "")
                    + f"{links_html}"
                    "</li>"
                )
            body_html = f'<ol class="lit-list mt-xs">{"".join(items)}</ol>'
        else:
            body_html = (
                '<p class="muted small mt-xs">Europe PMC query succeeded with 0 matching '
                "literature records.</p>"
            )
    else:
        default_note = _DEGRADED_STATUS_MESSAGES.get(
            status, f"Literature search unavailable (status={status})."
        )
        err_line = f"<p class=\"tiny mono muted\">{_esc(err_msg)}</p>" if err_msg else ""
        body_html = (
            '<div class="callout callout-info mt-xs" role="note">'
            f'<div class="callout-title">Degraded / Skipped Literature ({_esc(status)})</div>'
            f"<p class=\"small\">{_esc(default_note)}</p>"
            f"{err_line}"
            "</div>"
        )

    return (
        '<div class="detail-panel">'
        '<div class="panel-head-row"><h4>Europe PMC Literature Co-Mentions</h4>'
        f"{_status_badge(status)}</div>"
        f"{meta_strip}"
        f"{body_html}"
        "</div>"
    )


def _render_explanation_dossier(
    explanation: ExplainMatchResponse,
    *,
    primary_contexts: set[str],
    primary_candidate_ids: set[str] | None,
    is_standalone_sim: bool,
) -> str:
    """Render attached ``ExplainMatchResponse`` biological dossier.

    Always displays ``explanation.context_id`` and full ``explanation.provenance``.
    Emits clean informational notes (never raises) when ``context_id`` differs
    from the primary payload or ``candidate.perturbation_id`` is absent from
    the primary candidate list.
    """
    cand = explanation.candidate
    diag = explanation.candidate_diagnostic
    notes: list[str] = []

    if primary_contexts and explanation.context_id not in primary_contexts:
        ctx_list = ", ".join(sorted(primary_contexts))
        notes.append(
            f"Cross-context dossier: explanation context_id is '{explanation.context_id}', "
            f"whereas the primary report context is '{ctx_list}'. Scores, calibration nulls, "
            "and gene vocabularies are not directly comparable across cellular lineages."
        )
    if primary_candidate_ids is not None and cand.perturbation_id not in primary_candidate_ids:
        notes.append(
            f"Cross-candidate dossier: '{cand.name}' ({cand.perturbation_id}) is not present "
            f"among the {len(primary_candidate_ids)} candidate row(s) shown in the primary "
            "report table."
        )
    elif is_standalone_sim:
        notes.append(
            "Attached dossier accompanies a standalone forward simulation (no reference "
            "catalog table in primary payload)."
        )

    cross_note_html = ""
    if notes:
        items = "".join(f"<li>{_esc(n)}</li>" for n in notes)
        cross_note_html = (
            '<div class="callout callout-info mb-sm" role="note" '
            'data-role="cross-context-note">'
            '<div class="callout-title">Dossier Alignment Note</div>'
            f'<ul class="compact-list">{items}</ul>'
            "</div>"
        )

    # Third-party privacy notice (prominent whenever present)
    privacy_notices: list[str] = []
    if explanation.third_party_privacy_notice:
        privacy_notices.append(explanation.third_party_privacy_notice)
    else:
        for block in (explanation.enrichment, explanation.literature):
            if isinstance(block, Mapping):
                pn = block.get("privacy_notice")
                if isinstance(pn, str) and pn.strip():
                    privacy_notices.append(pn.strip())
    privacy_unique = _dedupe_preserve(privacy_notices)
    privacy_html = ""
    if privacy_unique:
        p_body = "".join(f"<p class=\"small\">{_esc(n)}</p>" for n in privacy_unique)
        privacy_html = (
            '<div class="callout callout-privacy mt-sm" role="note">'
            '<div class="callout-title">Third-Party Network &amp; Privacy Notice</div>'
            f"{p_body}"
            "</div>"
        )

    # Broad Hub metadata grid (deterministic key ordering, then remaining keys sorted)
    bh_keys = [k for k in _BROAD_HUB_KEY_ORDER if k in explanation.broad_hub_metadata]
    extra_keys = sorted(k for k in explanation.broad_hub_metadata if k not in set(bh_keys))
    bh_cells: list[str] = []
    for k in (*bh_keys, *extra_keys):
        val = explanation.broad_hub_metadata[k]
        wide_cls = " kv-wide" if k in ("smiles_canonical", "merged_synonyms") else ""
        bh_cells.append(
            f'<div class="kv{wide_cls}">'
            f'<span class="kv-k">{_esc(k)}</span>'
            f'<span class="kv-v">{_fmt_metadata_value(k, val)}</span>'
            "</div>"
        )
    bh_html = (
        f'<div class="diag-grid">{"".join(bh_cells)}</div>'
        if bh_cells
        else '<p class="muted small">No local Broad Hub metadata fields provided.</p>'
    )

    lead_for_string = _select_balanced_genes(
        explanation.leading_edge_up, explanation.leading_edge_down, limit=STRINGDB_MAX_GENES
    )
    string_btn = _stringdb_button(lead_for_string, label="Inspect leading-edge in STRING-db")
    lineage = explanation.provenance.cell_lineage or CONTEXT_LINEAGE_MAP[explanation.context_id]

    return (
        '<section id="explanation" class="card card-dossier">'
        '<div class="sec-head-row">'
        "<div>"
        '<h2 class="sec-title">Biological Explanation Dossier '
        f'<span class="muted small">· {_esc(cand.name)}</span></h2>'
        f'<p class="small"><strong>Query:</strong> {_esc(explanation.query_label)} · '
        f"<strong>Dossier context:</strong> <code>{_esc(explanation.context_id)}</code> "
        f"({_esc(lineage)})</p>"
        "</div>"
        '<div class="badge-stack">'
        f'<span class="badge badge-neutral">context: {_esc(explanation.context_id)}</span>'
        f"{_domain_badge(explanation.provenance.domain_status)}"
        "</div>"
        "</div>"
        f"{cross_note_html}"
        f"{_precision_warning_callout(explanation.provenance)}"
        '<div class="detail-panel">'
        "<h4>Candidate Summary &amp; Dual-Space Metrics</h4>"
        '<div class="score-grid mono">'
        f"<div><span>perturbation_id</span><strong>{_esc(cand.perturbation_id)}</strong></div>"
        f"<div><span>modality</span><strong>{_esc(cand.modality)}</strong></div>"
        f"<div><span>concentration</span><strong>{_esc(_fmt_conc(cand.concentration_um))}"
        "</strong></div>"
        f"<div><span>clinical_phase</span><strong>{_esc(cand.clinical_phase or 'n/a')}"
        "</strong></div>"
        f"<div><span>tau_score</span><strong>{_fmt_float(cand.tau_score, 3, signed=True)}"
        "</strong></div>"
        f"<div><span>stage1_xsum</span><strong>{_fmt_float(cand.stage1_xsum, 4, signed=True)}"
        "</strong></div>"
        f"<div><span>stage1_xcos</span><strong>{_fmt_float(cand.stage1_xcos, 4, signed=True)}"
        "</strong></div>"
        f"<div><span>stage2_xsum</span><strong>{_fmt_float(cand.stage2_xsum, 4, signed=True)}"
        "</strong></div>"
        f"<div><span>stage2_xcos</span><strong>{_fmt_float(cand.stage2_xcos, 4, signed=True)}"
        "</strong></div>"
        f"<div><span>stage2_spearman</span><strong>"
        f"{_fmt_float(cand.stage2_spearman, 4, signed=True)}</strong></div>"
        f"<div><span>target_specificity</span><strong>"
        f"{_fmt_float(cand.target_specificity_score, 4, signed=True)}</strong></div>"
        f"<div><span>promiscuity</span><strong>"
        f"{_promiscuity_badge(cand.promiscuity_score, diag.promiscuity_alert)}</strong></div>"
        "</div>"
        f'<p class="small mt-xs"><strong>MoA:</strong> {_esc(cand.moa or "—")}</p>'
        "</div>"
        f'<div class="mt-sm">{_toxicity_detail_card(explanation.toxicity_alert)}</div>'
        '<div class="detail-panel mt-sm">'
        f'<div class="panel-head-row"><h4>Leading-Edge &amp; Aggravated Genes</h4>'
        f"{string_btn}</div>"
        '<div class="gene-pair">'
        f'<div><span class="label-sm">leading_edge_up ({len(explanation.leading_edge_up)}):</span>'
        + _gene_chips(
            explanation.leading_edge_up, chip_class="chip-up", prefix="+", inline_limit=32
        )
        + "</div>"
        f'<div><span class="label-sm">leading_edge_down '
        f"({len(explanation.leading_edge_down)}):</span>"
        + _gene_chips(
            explanation.leading_edge_down, chip_class="chip-down", prefix="−", inline_limit=32
        )
        + "</div>"
        "</div>"
        '<div class="gene-pair mt-xs">'
        f'<div><span class="label-sm">aggravated_genes_up '
        f"({len(explanation.aggravated_genes_up)}):</span>"
        + _gene_chips(
            explanation.aggravated_genes_up, chip_class="chip-agg", prefix="+", inline_limit=24
        )
        + "</div>"
        f'<div><span class="label-sm">aggravated_genes_down '
        f"({len(explanation.aggravated_genes_down)}):</span>"
        + _gene_chips(
            explanation.aggravated_genes_down,
            chip_class="chip-agg-dn",
            prefix="−",
            inline_limit=24,
        )
        + "</div>"
        "</div>"
        "</div>"
        f"{privacy_html}"
        '<div class="detail-panel mt-sm">'
        "<h4>Local Broad Drug Repurposing Hub Metadata (Offline)</h4>"
        f"{bh_html}"
        "</div>"
        f'<div class="mt-sm">{_render_enrichment_panel(explanation.enrichment)}</div>'
        f'<div class="mt-sm">{_render_literature_panel(explanation.literature)}</div>'
        '<div class="mt-sm">'
        + _render_provenance_card(
            explanation.provenance,
            card_title="Explanation Dossier Provenance",
            subtitle=f"context_id={explanation.context_id}",
        )
        + "</div>"
        "</section>"
    )


def _render_provenance_card(
    prov: ProvenanceBlock,
    *,
    card_title: str,
    subtitle: str | None = None,
    highlight_ood: bool = False,
) -> str:
    lineage = prov.cell_lineage or CONTEXT_LINEAGE_MAP[prov.context_id]
    is_ood = highlight_ood or prov.domain_status == "zero_shot_OOD"
    cls = "prov-card prov-card-ood" if is_ood else "prov-card"
    sha_html = (
        f'<code class="sha256">{_esc(prov.prompt_sha256)}</code>'
        if prov.prompt_sha256
        else '<span class="muted">n/a (catalog profile)</span>'
    )
    prec_html = (
        f'<span class="warn-text">{_esc(prov.precision_warning)}</span>'
        if prov.precision_warning
        else '<span class="muted">None</span>'
    )
    sub_html = f'<div class="tiny muted">{_esc(subtitle)}</div>' if subtitle else ""
    return (
        f'<div class="{cls}">'
        '<div class="prov-head">'
        f"<div><strong>{_esc(card_title)}</strong>{sub_html}</div>"
        '<div class="badge-stack">'
        f"{_domain_badge(prov.domain_status)}"
        f"{_quantization_badge(prov.quantization)}"
        "</div>"
        "</div>"
        '<div class="diag-grid mt-xs">'
        f'<div class="kv"><span class="kv-k">model_id</span>'
        f'<span class="kv-v"><code>{_esc(prov.model_id)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">model_revision</span>'
        f'<span class="kv-v"><code>{_esc(prov.model_revision)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">context_id</span>'
        f'<span class="kv-v"><code>{_esc(prov.context_id)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">cell_lineage</span>'
        f'<span class="kv-v">{_esc(lineage)}</span></div>'
        f'<div class="kv"><span class="kv-k">decoder_name</span>'
        f'<span class="kv-v"><code>{_esc(prov.decoder_name)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">backend_type</span>'
        f'<span class="kv-v"><code>{_esc(prov.backend_type)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">quantization</span>'
        f'<span class="kv-v"><code>{_esc(prov.quantization)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">domain_status</span>'
        f'<span class="kv-v"><code>{_esc(prov.domain_status)}</code></span></div>'
        f'<div class="kv"><span class="kv-k">index_version</span>'
        f'<span class="kv-v"><code>{_esc(prov.index_version or "n/a")}</code></span></div>'
        f'<div class="kv"><span class="kv-k">concentration_um</span>'
        f'<span class="kv-v mono">{_esc(_fmt_conc(prov.concentration_um))}</span></div>'
        f'<div class="kv"><span class="kv-k">n_repeats</span>'
        f'<span class="kv-v mono">{prov.n_repeats}</span></div>'
        f'<div class="kv"><span class="kv-k">cache_hit</span>'
        f'<span class="kv-v"><code>{_esc(str(prov.cache_hit))}</code></span></div>'
        f'<div class="kv"><span class="kv-k">timestamp_utc</span>'
        f'<span class="kv-v mono">{_esc(_fmt_dt(prov.timestamp_utc))}</span></div>'
        f'<div class="kv kv-wide"><span class="kv-k">precision_warning</span>'
        f'<span class="kv-v">{prec_html}</span></div>'
        f'<div class="kv kv-wide"><span class="kv-k">prompt_sha256</span>'
        f'<span class="kv-v">{sha_html}</span></div>'
        f'<div class="kv kv-wide"><span class="kv-k">research_use_only_notice</span>'
        f'<span class="kv-v small muted">{_esc(prov.research_use_only_notice)}</span></div>'
        "</div>"
        "</div>"
    )


def _render_methodology_footer() -> str:
    """Methodological limitations, verified S3B/S3C benchmarks, and attributions.

    Every quantitative figure traces 1:1 to ``benchmarks/results_v0.1.json`` and
    ``src/phenocel/mcp/resources.py``.
    """
    return (
        '<footer id="methodology" class="card meth-footer">'
        '<h2 class="sec-title">Methodological Limitations, Benchmarks &amp; Attributions</h2>'
        '<div class="meth-grid">'
        '<div class="meth-block">'
        "<h3>Intrinsic Model Ceiling &amp; Multi-Lineage Verification</h3>"
        "<ul>"
        "<li><strong>~49% biological signal ceiling:</strong> <code>google/cellgemma-e4b</code> "
        "recovers ~49% of attainable biological signal across 32 official held-out splits; "
        "~51% of biology remains unmodeled (tissue microenvironment, PK/ADMET, metabolism, "
        "isoforms, off-target kinetics). Experimental wet-lab validation is mandatory before "
        "acting on any hypothesis.</li>"
        "<li><strong>Multi-cell-line verification:</strong> Confirm prioritized candidates across "
        "both <code>tahoe_solid</code> (solid-tumor epithelial) and <code>k562_aligned</code> "
        "(erythroleukemia myeloid) whenever the target is expressed in both contexts. Never "
        "compare raw K562 CRISPRi against <code>tahoe_solid</code>: misalignment caused a "
        "<strong>17.2&times; MRR collapse</strong> (<code>0.1255 &rarr; 0.0073</code>, "
        "Wilcoxon <code>p=0.0415</code>).</li>"
        "<li><strong>Empirical calibration &amp; guardrails:</strong> <code>tau_score</code> "
        "(&minus;100 to +100) is calibrated against the real empirical catalog null matrix "
        "(<code>Q=301</code>), never synthetic random noise. Szalai cytotoxicity thresholds: "
        "<code>Z &le; 2.0</code> (<code>none</code>), <code>2.0 &lt; Z &le; 3.0</code> "
        "(<code>moderate</code>), <code>Z &gt; 3.0</code> (<code>high</code>). Promiscuity "
        f"alert threshold: <code>&ge; {_PROMISCUITY_ALERT_THRESHOLD:.2f}</code>.</li>"
        "</ul>"
        "</div>"
        '<div class="meth-block">'
        "<h3>Validated Biological Domain (S3C, <code>results_v0.1.json</code>)</h3>"
        "<ul>"
        "<li><strong>Target basal expression (<code>mean_expr &ge; 0.10</code>):</strong> "
        "expressed-target compounds achieve higher non-toxic (<code>Z &le; 2</code>) MoA "
        "self-retrieval in <code>tahoe_solid</code> (<code>mAUC=0.5910</code> vs "
        "<code>0.5624</code> low/unexpressed) and <code>k562_aligned</code> "
        "(<code>mAUC=0.5851</code> vs <code>0.5273</code>).</li>"
        "<li><strong>Strongest MoA classes:</strong> intracellular, oncology, proliferative, and "
        "epigenetic mechanisms (<code>mAUC=0.6353</code>, <code>mR10=0.1160</code> in "
        "<code>tahoe_solid</code>; <code>mAUC=0.6110</code> in <code>k562_aligned</code>).</li>"
        "<li><strong>Weaker / out-of-domain classes:</strong> extracellular GPCR / ion-channel "
        "neuro-cardiovascular drugs (<code>mAUC=0.5323</code> in <code>tahoe_solid</code>, "
        "<code>0.5451</code> in <code>k562_aligned</code>) and non-human anti-infectives "
        "(<code>+0.0010</code> vs naive cosine; chemical prior only).</li>"
        "</ul>"
        "</div>"
        '<div class="meth-block meth-wide">'
        "<h3>Symmetric Comparison vs <code>SigCom LINCS</code> "
        "(<code>L1000 Consensus 2021</code>, <code>K=1,870</code>)</h3>"
        '<div class="sym-grid">'
        "<div>"
        "<h4>Where PhenoCel Leads</h4>"
        "<ul>"
        "<li>Mode B <code>APPROVAL</code>: <strong>Hit@25=57.1%</strong>, "
        "<strong>Hit@50=71.4%</strong>; <code>Phase 3+</code>: "
        "<strong>Hit@50=100.0% (7/7)</strong>; <strong>3.0&times; native-catalog R@50</strong> "
        "(<code>2,763</code> vs <code>33,608</code>; <code>0.0535</code> vs "
        "<code>0.0179</code>).</li>"
        "<li>Myeloid leukemias: <strong>AUROC=0.6593</strong> "
        "(AML <strong>0.7192</strong>).</li>"
        "<li>Top-25 Szalai <code>Z &gt; 2.0</code> alerts cut from "
        "<code>20.6%&ndash;21.1%</code> (<code>SigCom LINCS</code>) to <code>8.0%</code> "
        "unfiltered, <code>4.0%</code> (<code>0.0%</code> <code>Z &gt; 3.0</code>) with "
        "<code>exclude_high_toxicity=True</code>, and <code>0.0%</code> at "
        "<code>Z &le; 2.0</code>, evaluated on PhenoCel&rsquo;s <strong>shared intrinsic "
        "<code>0.5 uM</code> Szalai scale</strong>; independent external Broad Hub "
        "<code>frac_cytotoxic_moa</code>: <code>3.4%</code> vs <code>2.9%</code> "
        "(<code>LINCS full</code>) / <code>5.1%</code> (<code>LINCS top_150</code>) "
        "[<code>1.6%</code> vs <code>3.2%&ndash;5.6%</code> in solid tumors].</li>"
        "<li><strong>~62&times; faster offline CPU search</strong> "
        "(<code>10.92 ms</code> vs <code>676.2 ms</code>) plus zero-shot simulation.</li>"
        "</ul>"
        "</div>"
        "<div>"
        "<h4>Where Experimental L1000 Leads</h4>"
        "<ul>"
        "<li>Mode A shared-universe <code>CRISPR &rarr; Drug</code>: "
        "<code>MRR_best</code> <strong>0.2700&ndash;0.3163</strong> vs "
        "<code>0.1430</code>; <code>Top-5%</code> <strong>54.5%</strong> vs "
        "<code>27.3%</code>.</li>"
        "<li>Mode B <code>AUROC</code>: 7-cohort overall <strong>0.5726 / 0.5699</strong> vs "
        "<code>0.5493</code>; solid-tumor <strong>0.5549</strong> vs "
        "<code>0.5053</code>.</li>"
        "</ul>"
        "</div>"
        "</div>"
        "</div>"
        "</div>"
        '<div class="attrib-bar">'
        "<strong>Attributions &amp; Licenses:</strong> "
        "PhenoCel (<code>Apache-2.0</code>) &middot; "
        "<code>google/cellgemma-e4b</code> (<code>Apache-2.0</code>) &middot; "
        "Broad Drug Repurposing Hub (Corsello et al., <em>Nature Medicine</em> 2017) &middot; "
        "<code>CREEDS</code> (Wang et al., <em>Nature Communications</em> 2016, "
        "<code>CC-BY-4.0</code>) &middot; "
        "<code>Open Targets 26.09</code> (<code>Apache-2.0 / CC0-1.0</code>) &middot; "
        "<code>SigCom LINCS</code> / <code>LINCS2020</code> &middot; "
        "Szalai et al. (<em>NAR</em> 2019) &middot; "
        "Subramanian et al. (<em>Cell</em> 2017) &middot; "
        "STRING-db (<code>species=9606</code>)."
        "</div>"
        "</footer>"
    )


# ---------------------------------------------------------------------------
# Top-level document builders
# ---------------------------------------------------------------------------


def _wrap_html_document(
    *,
    title: str,
    ruo_notice: str,
    header_html: str,
    body_html: str,
) -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>\n{_EMBEDDED_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        f"{_render_ruo_banner(ruo_notice)}\n"
        '<main class="page-wrap">\n'
        f"{header_html}\n"
        f"{body_html}\n"
        f"{_render_methodology_footer()}\n"
        "</main>\n"
        f"<script>\n{_EMBEDDED_JS}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def _compute_candidate_kpis(
    pairs: Sequence[tuple[MatchResult, CandidateDiagnostic | None]],
    direction: _ReportDirection,
    *,
    is_mode_c: bool,
    eligible_str: str,
) -> list[tuple[str, str, str, str]]:
    n_tox = sum(1 for r, _ in pairs if r.toxicity_alert.severity in ("moderate", "high"))
    n_high = sum(1 for r, _ in pairs if r.toxicity_alert.severity == "high")
    n_prom = sum(1 for r, d in pairs if _resolve_promiscuity_alert(r, d))

    if not pairs:
        tau_val_html = '<span class="muted">—</span>'
        tau_lbl = "Strongest Reversal τ" if direction == "reverse" else "Top τ Score"
        tau_sub = "No candidates returned"
    elif direction == "reverse":
        best_tau = min(r.tau_score for r, _ in pairs)
        tau_val_html = f'<span class="mono kpi-rev">{_fmt_float(best_tau, 2, signed=True)}</span>'
        tau_lbl = "Strongest Reversal τ"
        tau_sub = "More negative = stronger reversal"
    elif direction == "mimic":
        best_tau = max(r.tau_score for r, _ in pairs)
        tau_val_html = f'<span class="mono kpi-mim">{_fmt_float(best_tau, 2, signed=True)}</span>'
        tau_lbl = "Top Modulation τ" if is_mode_c else "Top Concordance τ"
        tau_sub = "More positive = stronger potency"
    else:
        peak = max(pairs, key=lambda p: abs(p[0].tau_score))[0].tau_score
        cls = "kpi-mim" if peak >= 0 else "kpi-rev"
        tau_val_html = f'<span class="mono {cls}">{_fmt_float(peak, 2, signed=True)}</span>'
        tau_lbl = "Peak |τ| Score"
        tau_sub = "+ mimic / − reverse"

    return [
        ("Candidates", f'<span class="mono">{_esc(eligible_str)}</span>', "ret / elig / total", ""),
        (tau_lbl, tau_val_html, tau_sub, ""),
        (
            "Toxicity Alerts",
            f'<span class="mono">{n_tox}</span>',
            f"{n_high} high · {n_tox - n_high} moderate",
            "kpi-warn" if n_tox > 0 else "",
        ),
        (
            "Promiscuity Alerts",
            f'<span class="mono">{n_prom}</span>',
            f"threshold ≥ {_PROMISCUITY_ALERT_THRESHOLD:.2f}",
            "kpi-prom" if n_prom > 0 else "",
        ),
    ]


def _build_screening_document(
    response: ScreeningResponse,
    *,
    title: str,
    generated_utc: str,
    explanation: ExplainMatchResponse | None,
) -> str:
    prov = response.provenance
    diag = response.diagnostics
    direction = _resolve_direction(response)
    is_mode_c = response.mode == "mode_c_target_modulation"
    lineage = prov.cell_lineage or CONTEXT_LINEAGE_MAP[prov.context_id]
    pairs = _pair_results_with_diagnostics(response.results, response.candidate_diagnostics)
    mode_label = _MODE_LABELS.get(response.mode, response.mode)

    kpis: list[tuple[str, str, str, str]] = [
        ("Context", f"<code>{_esc(prov.context_id)}</code>", lineage, ""),
        (
            "Domain Status",
            _domain_badge(prov.domain_status),
            f"index {prov.index_version or 'n/a'}",
            "kpi-ood" if prov.domain_status == "zero_shot_OOD" else "",
        ),
        *_compute_candidate_kpis(
            pairs,
            direction,
            is_mode_c=is_mode_c,
            eligible_str=(
                f"{len(response.results)} / {diag.n_candidates_eligible:,} / "
                f"{diag.n_candidates_total:,}"
            ),
        ),
    ]

    nav_links: list[tuple[str, str]] = [("diagnostics", "Diagnostics")]
    if response.target_basal_summaries:
        nav_links.append(("basal", "Basal Expression"))
    if response.results:
        nav_links.append(("charts", "Charts"))
    nav_links.append(("candidates", f"Candidates ({len(response.results)})"))
    if explanation is not None:
        nav_links.append(("explanation", "Explanation Dossier"))
    nav_links.extend([("provenance", "Provenance"), ("methodology", "Methodology")])

    header_html = (
        '<header class="card hero">'
        '<div class="hero-top">'
        "<div>"
        '<div class="hero-eyebrow">'
        '<span class="brand-mark">PhenoCel</span>'
        f'<span class="mode-pill">{_esc(mode_label)}</span>'
        f"{_domain_badge(prov.domain_status)}"
        f"{_quantization_badge(prov.quantization)}"
        "</div>"
        f'<h1 class="hero-title">{_esc(title)}</h1>'
        f'<p class="hero-meta">Generated {_esc(generated_utc)} &middot; '
        f"Context: <code>{_esc(prov.context_id)}</code> ({_esc(lineage)}) &middot; "
        f"Metric: <code>{_esc(diag.rank_metric)}</code></p>"
        "</div>"
        "</div>"
        f"{_precision_warning_callout(prov)}"
        f"{_render_kpi_strip(kpis)}"
        f"{_render_jump_nav(nav_links)}"
        "</header>"
    )

    body_parts = [_render_screening_body(response, id_prefix="")]
    if explanation is not None:
        body_parts.append(
            _render_explanation_dossier(
                explanation,
                primary_contexts={prov.context_id},
                primary_candidate_ids={r.perturbation_id for r in response.results},
                is_standalone_sim=False,
            )
        )
    body_parts.append(
        '<section id="provenance" class="card">'
        '<h2 class="sec-title">Reproducibility &amp; Provenance</h2>'
        + _render_provenance_card(
            prov,
            card_title="Primary Screening Provenance",
            subtitle=mode_label,
        )
        + "</section>"
    )
    return _wrap_html_document(
        title=title,
        ruo_notice=response.research_use_only_notice,
        header_html=header_html,
        body_html="\n".join(body_parts),
    )


def _build_simulation_document(
    sim: SimulationResponse,
    *,
    title: str,
    generated_utc: str,
    explanation: ExplainMatchResponse | None,
) -> str:
    pred = sim.prediction
    prov = pred.provenance
    lineage = prov.cell_lineage or CONTEXT_LINEAGE_MAP[prov.context_id]
    has_search = sim.search_results is not None
    mode_label = (
        "Forward Simulation + Reference Catalog Search"
        if has_search
        else "Forward Simulation (Standalone)"
    )

    mod_sub = (
        f"{len(pred.spec.components)} atomic components"
        if pred.spec.modality == "combinatorial"
        else f"decoder: {pred.spec.decoder_name}"
    )
    kpis: list[tuple[str, str, str, str]] = [
        (
            "Query Domain",
            _domain_badge(prov.domain_status),
            "Live simulated perturbation",
            "kpi-ood" if prov.domain_status == "zero_shot_OOD" else "",
        ),
        ("Context", f"<code>{_esc(prov.context_id)}</code>", lineage, ""),
        ("Modality", f"<code>{_esc(pred.spec.modality)}</code>", mod_sub, ""),
        (
            "Precision / Backend",
            _quantization_badge(prov.quantization),
            f"{prov.backend_type} · n={pred.n_repeats}",
            "kpi-warn" if prov.quantization in ("int8", "nf4") else "",
        ),
        (
            "Stage 1 Residuals",
            f'<span class="mono">+{len(pred.stage1_up)} / −{len(pred.stage1_down)}</span>',
            f"{len(pred.genes):,} Stage 2 genes",
            "",
        ),
        (
            "Predicted Stress Z",
            _toxicity_badge(pred.toxicity, compact=True),
            f"cache: {sim.cache_hits}h / {sim.cache_misses}m",
            "kpi-warn" if pred.toxicity.severity in ("moderate", "high") else "",
        ),
    ]
    is_ood = prov.domain_status == "zero_shot_OOD"
    if sim.search_results is not None:
        sr = sim.search_results
        sr_dir = _resolve_direction(sr)
        if sr.results:
            top_tau = (
                min(r.tau_score for r in sr.results)
                if sr_dir == "reverse"
                else max(r.tau_score for r in sr.results)
            )
            q_tag = "OOD query" if is_ood else f"{prov.domain_status} query"
            sub_tau = f"top τ={_fmt_float(top_tau, 1, signed=True)} ({q_tag})"
        else:
            sub_tau = "0 hits returned"
        kpis.append(
            (
                "Catalog Matches",
                f'<span class="mono">{len(sr.results)} / '
                f"{sr.diagnostics.n_candidates_eligible:,}</span>",
                sub_tau,
                "",
            )
        )

    sim_nav_label = "Forward Simulation (OOD)" if is_ood else "Forward Simulation"
    nav_links: list[tuple[str, str]] = [("simulation", sim_nav_label)]
    if sim.search_results is not None:
        nav_links.append(
            ("sim-catalog", f"Catalog Search ({len(sim.search_results.results)})")
        )
    if explanation is not None:
        nav_links.append(("explanation", "Explanation Dossier"))
    nav_links.extend([("provenance", "Provenance"), ("methodology", "Methodology")])

    hero_cls = "card hero hero-ood" if is_ood else "card hero"
    pill_cls = "mode-pill mode-pill-ood" if is_ood else "mode-pill"
    header_html = (
        f'<header class="{hero_cls}">'
        '<div class="hero-top">'
        "<div>"
        '<div class="hero-eyebrow">'
        '<span class="brand-mark">PhenoCel</span>'
        f'<span class="{pill_cls}">{_esc(mode_label)}</span>'
        f"{_domain_badge(prov.domain_status)}"
        f"{_quantization_badge(prov.quantization)}"
        "</div>"
        f'<h1 class="hero-title">{_esc(title)}</h1>'
        f'<p class="hero-meta">Generated {_esc(generated_utc)} &middot; '
        f"Perturbation: <strong>{_esc(_describe_spec_short(pred.spec))}</strong> &middot; "
        f"Context: <code>{_esc(prov.context_id)}</code> ({_esc(lineage)})</p>"
        "</div>"
        "</div>"
        f"{_render_kpi_strip(kpis)}"
        f"{_render_jump_nav(nav_links)}"
        "</header>"
    )

    body_parts: list[str] = [_render_simulation_primary_section(sim)]

    if sim.search_results is not None:
        sr = sim.search_results
        sr_prov = sr.provenance
        secondary_html = (
            '<div id="sim-catalog" class="secondary-catalog-wrap">'
            '<div class="secondary-banner">'
            '<div class="sec-head-row">'
            "<div>"
            '<h2 class="sec-title">Catalog Search Results for Simulated Query '
            f"(<code>{_esc(prov.domain_status)}</code> query &rarr; "
            f"<code>{_esc(sr_prov.domain_status)}</code> reference catalog)</h2>"
            '<p class="small">Although individual reference catalog rows carry '
            f"<code>{_esc(sr_prov.domain_status)}</code> provenance (precomputed v0.1 profiles), "
            f"the <strong>query driving this search is a live "
            f"<code>{_esc(prov.domain_status)}</code> forward simulation</strong>. All returned "
            "matches inherit out-of-distribution query uncertainty.</p>"
            "</div>"
            '<div class="dual-domain-badges">'
            f"{_domain_badge(prov.domain_status, prefix='Query: ')}"
            '<span class="arrow-sep" aria-hidden="true">&rarr;</span>'
            f"{_domain_badge(sr_prov.domain_status, prefix='Catalog: ')}"
            "</div>"
            "</div>"
            "</div>"
            f"{_render_screening_body(sr, id_prefix='catalog-', is_secondary=True)}"
            "</div>"
        )
        body_parts.append(secondary_html)

    if explanation is not None:
        primary_ids = (
            {r.perturbation_id for r in sim.search_results.results}
            if sim.search_results is not None
            else None
        )
        sim_contexts: set[str] = {prov.context_id}
        if sim.search_results is not None:
            sim_contexts.add(sim.search_results.provenance.context_id)
        body_parts.append(
            _render_explanation_dossier(
                explanation,
                primary_contexts=sim_contexts,
                primary_candidate_ids=primary_ids,
                is_standalone_sim=sim.search_results is None,
            )
        )

    prov_subtitle = (
        "Live forward simulation · zero_shot_OOD query origin preserved (NOTE-7)"
        if is_ood
        else f"Live forward simulation · {prov.domain_status} query origin preserved"
    )
    prov_cards = [
        _render_provenance_card(
            prov,
            card_title="Primary Simulated Query Provenance (prediction.provenance)",
            subtitle=prov_subtitle,
            highlight_ood=is_ood,
        )
    ]
    if sim.search_results is not None:
        prov_cards.append(
            _render_provenance_card(
                sim.search_results.provenance,
                card_title="Secondary Reference Catalog Provenance (search_results.provenance)",
                subtitle="Precomputed reference catalog searched against the simulated query",
            )
        )

    body_parts.append(
        '<section id="provenance" class="card">'
        '<h2 class="sec-title">Reproducibility &amp; Provenance</h2>'
        f'<div class="prov-stack">{"".join(prov_cards)}</div>'
        "</section>"
    )

    return _wrap_html_document(
        title=title,
        ruo_notice=sim.research_use_only_notice,
        header_html=header_html,
        body_html="\n".join(body_parts),
    )


def _build_match_list_document(
    results: list[MatchResult],
    *,
    title: str,
    generated_utc: str,
    explanation: ExplainMatchResponse | None,
) -> str:
    if not results:
        kpis: list[tuple[str, str, str, str]] = [
            ("Context", '<span class="muted">n/a</span>', "empty_result_list", ""),
            ("Candidates", '<span class="mono">0</span>', "empty sequence", ""),
            ("Toxicity Alerts", '<span class="mono">0</span>', "—", ""),
            ("Promiscuity Alerts", '<span class="mono">0</span>', "—", ""),
        ]
        nav_links: list[tuple[str, str]] = [("candidates", "Candidates (0)")]
        if explanation is not None:
            nav_links.append(("explanation", "Explanation Dossier"))
        nav_links.extend([("provenance", "Provenance"), ("methodology", "Methodology")])

        header_html = (
            '<header class="card hero">'
            '<div class="hero-eyebrow">'
            '<span class="brand-mark">PhenoCel</span>'
            '<span class="mode-pill">Candidate Match List</span>'
            '<span class="badge badge-neutral">empty_result_list</span>'
            "</div>"
            f'<h1 class="hero-title">{_esc(title)}</h1>'
            f'<p class="hero-meta">Generated {_esc(generated_utc)} &middot; '
            "0 candidate rows supplied.</p>"
            f"{_render_kpi_strip(kpis)}"
            f"{_render_jump_nav(nav_links)}"
            "</header>"
        )

        body_parts = [
            _render_candidate_table_section(
                [],
                "neutral",
                is_mode_c=False,
                section_id="candidates",
                table_id="raw-cand-table",
                heading="Candidate Perturbations",
                subtitle="Raw Sequence[MatchResult] input (0 items).",
                empty_message=(
                    "Report generated with 0 candidate results (empty_result_list). "
                    "Supply a non-empty ScreeningResponse, SimulationResponse, or "
                    "Sequence[MatchResult] to populate metrics and charts."
                ),
            )
        ]
        if explanation is not None:
            body_parts.append(
                _render_explanation_dossier(
                    explanation,
                    primary_contexts=set(),
                    primary_candidate_ids=set(),
                    is_standalone_sim=False,
                )
            )
        body_parts.append(
            '<section id="provenance" class="card">'
            '<h2 class="sec-title">Reproducibility &amp; Provenance</h2>'
            '<div class="empty-state">'
            "<code>empty_result_list</code> — No candidate <code>ProvenanceBlock</code> "
            "records were attached to this empty result list."
            "</div>"
            "</section>"
        )
        return _wrap_html_document(
            title=title,
            ruo_notice=RESEARCH_USE_ONLY_NOTICE,
            header_html=header_html,
            body_html="\n".join(body_parts),
        )

    # Populated raw Sequence[MatchResult]
    pairs = _pair_results_with_diagnostics(results, None)
    distinct_contexts = list(dict.fromkeys(r.context_id for r in results))
    distinct_domains = list(dict.fromkeys(r.provenance.domain_status for r in results))
    primary_prov = results[0].provenance
    ruo_notice = primary_prov.research_use_only_notice

    ctx_display = (
        f"<code>{_esc(distinct_contexts[0])}</code>"
        if len(distinct_contexts) == 1
        else f"Mixed ({len(distinct_contexts)})"
    )
    ctx_sub = (
        primary_prov.cell_lineage or CONTEXT_LINEAGE_MAP[distinct_contexts[0]]
        if len(distinct_contexts) == 1
        else ", ".join(distinct_contexts)
    )
    domain_html = " ".join(_domain_badge(d) for d in distinct_domains)
    has_ood = "zero_shot_OOD" in distinct_domains

    kpis = [
        ("Context", ctx_display, ctx_sub, "kpi-warn" if len(distinct_contexts) > 1 else ""),
        (
            "Domain Status",
            domain_html,
            "mixed domains" if len(distinct_domains) > 1 else "uniform domain",
            "kpi-ood" if has_ood else "",
        ),
        *_compute_candidate_kpis(
            pairs,
            "neutral",
            is_mode_c=False,
            eligible_str=f"{len(results)} / {len(results)} / {len(results)}",
        ),
    ]

    nav_links = [
        ("charts", "Charts"),
        ("candidates", f"Candidates ({len(results)})"),
    ]
    if explanation is not None:
        nav_links.append(("explanation", "Explanation Dossier"))
    nav_links.extend([("provenance", "Provenance"), ("methodology", "Methodology")])

    # Deduplicate distinct ProvenanceBlocks preserving order
    unique_provs: list[ProvenanceBlock] = []
    seen_prov_keys: set[str] = set()
    for r in results:
        pkey = json.dumps(r.provenance.model_dump(mode="json"), sort_keys=True)
        if pkey not in seen_prov_keys:
            seen_prov_keys.add(pkey)
            unique_provs.append(r.provenance)

    quant_callouts = "".join(
        _precision_warning_callout(p)
        for p in unique_provs[:2]
        if p.quantization in ("int8", "nf4") or p.precision_warning is not None
    )

    header_html = (
        f'<header class="card hero{" hero-ood" if has_ood else ""}">'
        '<div class="hero-eyebrow">'
        '<span class="brand-mark">PhenoCel</span>'
        '<span class="mode-pill">Candidate Match List (Neutral Signed τ)</span>'
        f"{domain_html}"
        "</div>"
        f'<h1 class="hero-title">{_esc(title)}</h1>'
        f'<p class="hero-meta">Generated {_esc(generated_utc)} &middot; '
        f"{len(results)} candidate result(s) &middot; "
        f"Contexts: {_esc(', '.join(distinct_contexts))}</p>"
        f"{quant_callouts}"
        f"{_render_kpi_strip(kpis)}"
        f"{_render_jump_nav(nav_links)}"
        "</header>"
    )

    mixed_notice = ""
    if len(distinct_contexts) > 1 or len(unique_provs) > 1:
        mixed_notice = (
            '<div class="callout callout-warn mb-sm" role="note">'
            '<div class="callout-title">Mixed Context / Provenance List Notice</div>'
            "<p class=\"small\">This raw candidate list spans "
            f"<strong>{len(distinct_contexts)} context(s)</strong> "
            f"(<code>{_esc(', '.join(distinct_contexts))}</code>) and "
            f"<strong>{len(unique_provs)} distinct ProvenanceBlock record(s)</strong>. "
            "Do not compare raw scores across mismatched cellular lineages or decoders.</p>"
            "</div>"
        )

    prov_cards = [
        _render_provenance_card(
            p,
            card_title=(
                f"Provenance Record #{i}" if len(unique_provs) > 1 else "Candidate Provenance"
            ),
            subtitle=f"context_id={p.context_id} · domain={p.domain_status}",
        )
        for i, p in enumerate(unique_provs[:_MAX_PROVENANCE_CARDS], start=1)
    ]
    overflow_note = (
        f'<p class="tiny muted mt-xs">Showing first {_MAX_PROVENANCE_CARDS} of '
        f"{len(unique_provs)} distinct provenance records.</p>"
        if len(unique_provs) > _MAX_PROVENANCE_CARDS
        else ""
    )

    body_parts = [
        _render_charts_section(pairs, "neutral", is_mode_c=False, section_id="charts"),
        _render_candidate_table_section(
            pairs,
            "neutral",
            is_mode_c=False,
            section_id="candidates",
            table_id="raw-cand-table",
            heading="Candidate Perturbations",
            subtitle=(
                "Raw Sequence[MatchResult] rendered with neutral signed τ "
                "(+ mimic / − reverse)."
            ),
            empty_message="No candidates supplied.",
        ),
    ]
    if explanation is not None:
        body_parts.append(
            _render_explanation_dossier(
                explanation,
                primary_contexts=set(distinct_contexts),
                primary_candidate_ids={r.perturbation_id for r in results},
                is_standalone_sim=False,
            )
        )
    body_parts.append(
        '<section id="provenance" class="card">'
        '<h2 class="sec-title">Reproducibility &amp; Provenance</h2>'
        f"{mixed_notice}"
        f'<div class="prov-stack">{"".join(prov_cards)}</div>'
        f"{overflow_note}"
        "</section>"
    )

    return _wrap_html_document(
        title=title,
        ruo_notice=ruo_notice,
        header_html=header_html,
        body_html="\n".join(body_parts),
    )


# ---------------------------------------------------------------------------
# Embedded offline CSS (zero CDN, zero @import, zero external url())
# ---------------------------------------------------------------------------

_EMBEDDED_CSS: Final[str] = """\
:root {
  --bg: #F7F7F4;
  --surface: #FFFFFF;
  --surface-alt: #EFEFEA;
  --border: rgba(15, 15, 16, 0.10);
  --border-strong: rgba(15, 15, 16, 0.22);
  --ink: #0F0F10;
  --ink-2: #3F3F46;
  --muted: #52525B;
  --subtle: #71717A;
  --brand: #0A7F5A;
  --brand-soft: rgba(10, 127, 90, 0.08);
  --mimic: #0A7F5A;
  --mimic-bg: rgba(10, 127, 90, 0.08);
  --rev: #0A7F5A;
  --rev-bg: rgba(10, 127, 90, 0.08);
  --ood-ink: #B45309;
  --ood-bg: rgba(180, 83, 9, 0.09);
  --ood-border: #B45309;
  --ok-ink: #0A7F5A;
  --ok-bg: rgba(10, 127, 90, 0.08);
  --ok-border: rgba(10, 127, 90, 0.30);
  --warn-ink: #B45309;
  --warn-bg: rgba(180, 83, 9, 0.09);
  --warn-border: #B45309;
  --danger-ink: #D12E26;
  --danger-bg: rgba(209, 46, 38, 0.08);
  --danger-border: #D12E26;
  --prom-ink: #B45309;
  --prom-bg: rgba(180, 83, 9, 0.09);
  --prom-border: rgba(180, 83, 9, 0.35);
  --serif: "Instrument Serif", Georgia, "Iowan Old Style", "Palatino Linotype", serif;
  --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 13.5px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}
code, pre, .mono {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
}
code {
  background: rgba(15, 15, 16, 0.045);
  color: var(--ink);
  border: none;
  padding: 1px 4px;
  border-radius: 2px;
  font-size: 0.88em;
}
.code-wrap, .sha256 {
  word-break: break-all;
  overflow-wrap: anywhere;
  font-size: 0.8em;
}
.pre-code {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 3px;
  padding: 10px 12px;
  margin: 6px 0 0;
  overflow-x: auto;
  font-size: 11px;
  line-height: 1.55;
}
.pre-code code { background: none; border: none; padding: 0; }
.small { font-size: 12px; }
.tiny { font-size: 11px; }
.muted { color: var(--muted); }
.warn-text { color: var(--warn-ink); font-weight: 600; }
.mt-xxs { margin-top: 4px; }
.mt-xs { margin-top: 8px; }
.mt-sm { margin-top: 14px; }
.mt-md { margin-top: 20px; }
.mb-sm { margin-bottom: 14px; }
.label-sm {
  display: inline-block;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--subtle);
  margin-bottom: 4px;
}

/* Research-Use-Only Archival Top Strip */
.ruo-banner {
  background: var(--surface);
  color: var(--ink);
  border-bottom: 1px solid var(--border);
  padding: 10px 24px;
}
.ruo-inner {
  max-width: 1160px;
  margin: 0 auto;
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
  border-left: 2px solid var(--warn-border);
  padding-left: 12px;
}
.ruo-pill {
  font-family: var(--mono);
  color: var(--warn-ink);
  font-weight: 600;
  font-size: 9.5px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  flex-shrink: 0;
}
.ruo-text { font-size: 11.5px; color: var(--muted); line-height: 1.45; }

/* Open Monograph Layout (Zero Card-in-Card Bloat) */
.page-wrap {
  max-width: 1160px;
  margin: 0 auto;
  padding: 28px 24px 64px;
  display: flex;
  flex-direction: column;
  gap: 28px;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 3px;
  padding: 24px 28px;
}
.hero {
  background: transparent;
  border: none;
  border-bottom: 1px solid var(--border);
  border-radius: 0;
  padding: 4px 0 22px;
}
.hero-ood {
  border-bottom: 1px solid var(--ood-border);
}
.card-ood {
  border-color: var(--border);
  border-left: 2px solid var(--ood-border);
}
.card-dossier {
  border-color: var(--border);
  border-top: 2px solid var(--ink);
}
.hero-eyebrow {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.hero-eyebrow::before {
  content: "";
  display: inline-block;
  width: 22px;
  height: 2px;
  background: var(--brand);
  flex-shrink: 0;
}
.hero-ood .hero-eyebrow::before {
  background: var(--ood-border);
}
.brand-mark {
  font-family: var(--mono);
  font-weight: 600;
  font-size: 10px;
  letter-spacing: 0.16em;
  color: var(--ink);
  text-transform: uppercase;
}
.mode-pill {
  font-family: var(--mono);
  color: var(--subtle);
  font-weight: 500;
  font-size: 10px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  padding: 2px 7px;
  border-radius: 3px;
  border: 1px solid var(--border);
  background: var(--surface);
}
.mode-pill-ood {
  background: var(--surface);
  color: var(--ood-ink);
  border-color: var(--ood-border);
}
.hero-title {
  margin: 0;
  font-family: var(--serif);
  font-weight: 400;
  font-size: 36px;
  line-height: 1.08;
  letter-spacing: -0.02em;
  color: var(--ink);
}
.hero-meta {
  margin: 8px 0 0;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--subtle);
}
.sec-title {
  margin: 0 0 14px;
  font-family: var(--serif);
  font-weight: 400;
  font-size: 24px;
  line-height: 1.15;
  letter-spacing: -0.015em;
  color: var(--ink);
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
}
.sec-head-row, .panel-head-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
}
.sec-head-row {
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
  margin-bottom: 14px;
}
.sec-head-row .sec-title { border-bottom: none; padding-bottom: 0; margin-bottom: 0; }
.panel-head-row h3, .panel-head-row h4 {
  margin: 0;
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ink);
}
.query-summary {
  margin: 10px 0 14px;
  padding: 4px 0 4px 14px;
  background: transparent;
  border: none;
  border-left: 2px solid var(--brand);
  font-size: 13px;
  color: var(--ink-2);
}

/* Secondary catalog wrapper for NOTE-7 */
.secondary-catalog-wrap {
  display: flex;
  flex-direction: column;
  gap: 20px;
  padding: 20px 0 0;
  background: transparent;
  border: none;
  border-top: 2px solid var(--border-strong);
}
.secondary-banner {
  background: transparent;
  border: none;
  border-left: 2px solid var(--ood-border);
  border-radius: 0;
  padding: 2px 0 2px 16px;
}
.dual-domain-badges {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.arrow-sep { font-family: var(--mono); font-weight: 600; color: var(--subtle); }

/* Open Hairline KPI Ledger & Editorial Jump Nav */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0;
  margin-top: 18px;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  background: var(--surface);
}
.kpi-card {
  background: transparent;
  border: none;
  border-right: 1px solid var(--border);
  border-radius: 0;
  padding: 12px 14px;
}
.kpi-card:last-child { border-right: none; }
.kpi-ood { border-top: 2px solid var(--ood-border); }
.kpi-warn { border-top: 2px solid var(--warn-border); }
.kpi-prom { border-top: 2px solid var(--prom-border); }
.kpi-label {
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 500;
  letter-spacing: 0.06em;
  color: var(--subtle);
}
.kpi-value {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  font-size: 15.5px;
  font-weight: 500;
  margin-top: 4px;
  color: var(--ink);
  letter-spacing: -0.02em;
}
.kpi-sub {
  font-family: var(--mono);
  font-size: 10px;
  color: var(--subtle);
  margin-top: 3px;
}
.kpi-rev { color: var(--brand); }
.kpi-mim { color: var(--brand); }
.jump-nav {
  display: flex;
  gap: 18px;
  flex-wrap: wrap;
  margin-top: 14px;
  padding-top: 2px;
}
.nav-pill {
  text-decoration: none;
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 500;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  background: transparent;
  border: none;
  border-bottom: 1px solid transparent;
  padding: 2px 0;
  border-radius: 0;
  transition: color 0.12s ease, border-color 0.12s ease;
}
.nav-pill:hover {
  color: var(--ink);
  border-bottom-color: var(--brand);
}

/* Badges & Micro-Stamps */
.badge-stack { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.badge {
  display: inline-flex;
  align-items: center;
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  font-size: 10px;
  font-weight: 500;
  padding: 2px 7px;
  border-radius: 3px;
  border: 1px solid var(--border);
  line-height: 1.35;
  white-space: nowrap;
  background: var(--bg);
  color: var(--ink-2);
}
.badge-indist {
  background: var(--bg);
  color: var(--ok-ink);
  border-color: var(--ok-border);
}
.badge-ood {
  background: var(--ood-bg);
  color: var(--ood-ink);
  border: 1px solid var(--ood-border);
  font-weight: 600;
  letter-spacing: 0.04em;
}
.badge-quant-ref {
  background: var(--bg);
  color: var(--ink-2);
  border-color: var(--border-strong);
}
.badge-quant-warn {
  background: var(--warn-bg);
  color: var(--warn-ink);
  border-color: var(--warn-border);
}
.badge-tox-none {
  background: var(--bg);
  color: var(--ok-ink);
  border-color: var(--ok-border);
}
.badge-tox-mod {
  background: var(--warn-bg);
  color: var(--warn-ink);
  border-color: rgba(180, 83, 9, 0.35);
}
.badge-tox-high {
  background: var(--danger-bg);
  color: var(--danger-ink);
  border-color: rgba(209, 46, 38, 0.35);
}
.badge-prom-alert {
  background: var(--prom-bg);
  color: var(--prom-ink);
  border-color: var(--prom-border);
}
.badge-neutral {
  background: var(--bg);
  color: var(--muted);
  border-color: var(--border);
}
.chip-row { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 3px; }
.chip {
  display: inline-block;
  font-family: var(--mono);
  font-size: 10px;
  padding: 1px 6px;
  border-radius: 3px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--ink);
}
.chip-up { color: var(--brand); border-color: rgba(10, 127, 90, 0.28); background: var(--bg); }
.chip-down { color: var(--ink-2); border-color: var(--border-strong); background: var(--bg); }
.chip-agg {
  color: var(--danger-ink);
  border-color: rgba(209, 46, 38, 0.30);
  background: var(--bg);
}
.chip-agg-dn {
  color: var(--warn-ink);
  border-color: rgba(180, 83, 9, 0.30);
  background: var(--bg);
}
.chip-neutral { color: var(--muted); border-color: var(--border); background: var(--bg); }

/* Open Architectural Hairline Notices (Zero Tinted Alert Boxes) */
.callout {
  border-radius: 0;
  padding: 4px 0 4px 14px;
  border: none;
  border-left: 2px solid var(--border-strong);
  background: transparent;
  margin-top: 14px;
  color: var(--muted);
}
.callout p { margin: 4px 0 0; font-size: 12px; color: var(--muted); }
.callout-title {
  font-family: var(--mono);
  font-weight: 600;
  font-size: 10px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ink);
}
.callout-warn, .callout-quant {
  border-left-color: var(--warn-border);
}
.callout-warn .callout-title, .callout-quant .callout-title {
  color: var(--warn-ink);
}
.callout-danger {
  border-left-color: var(--danger-border);
}
.callout-danger .callout-title {
  color: var(--danger-ink);
}
.callout-info {
  border-left-color: var(--brand);
}
.callout-info .callout-title {
  color: var(--brand);
}
.callout-privacy {
  border-left-color: var(--border-strong);
}
.compact-list { margin: 6px 0 0 16px; padding: 0; font-size: 12px; color: var(--muted); }
.compact-list li { margin: 3px 0; }

/* Coverage bar & open specification key-value grids */
.cov-block { margin-top: 8px; }
.cov-head {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--ink-2);
  margin-bottom: 6px;
}
.cov-track {
  height: 5px;
  background: var(--surface-alt);
  border-radius: 2px;
  overflow: hidden;
}
.cov-fill { height: 100%; border-radius: 2px; }
.cov-good { background: var(--brand); }
.cov-warn { background: var(--warn-border); }
.cov-low { background: var(--danger-border); }
.diag-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0 24px;
  border-top: 1px solid var(--border);
}
.kv {
  background: transparent;
  border: none;
  border-bottom: 1px solid var(--border);
  border-radius: 0;
  padding: 9px 0;
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.kv-wide { grid-column: 1 / -1; }
.kv-k {
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--subtle);
}
.kv-v { font-size: 12px; color: var(--ink); }
.kv-inline {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 18px;
  margin-top: 8px;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
}
.hygiene-grid { display: flex; flex-direction: column; gap: 10px; }

/* Charts */
.chart-card {
  background: transparent;
  border: none;
  border-top: 1px solid var(--border);
  border-radius: 0;
  padding: 16px 0 4px;
}
.chart-card:first-of-type { border-top: none; padding-top: 4px; }
.chart-card h3 {
  margin: 0 0 10px;
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--subtle);
}
.chart-svg {
  width: 100%;
  height: auto;
  display: block;
  border: 1px solid var(--border);
  border-radius: 2px;
}
.svg-mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.range-svg { width: 150px; height: 22px; display: block; }
.range-cell { display: flex; flex-direction: column; align-items: flex-start; gap: 2px; }

/* Toolbar & Controls */
.toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 14px;
  align-items: flex-end;
  background: transparent;
  border: none;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  border-radius: 0;
  padding: 12px 0;
  margin: 12px 0 14px;
}
.tool-field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 500;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--subtle);
}
.tool-field input, .tool-field select {
  font-family: var(--sans);
  font-size: 12px;
  padding: 5px 8px;
  border: 1px solid var(--border-strong);
  border-radius: 3px;
  background: var(--bg);
  color: var(--ink);
}
.tool-check {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--ink-2);
  padding: 6px 4px;
  cursor: pointer;
}
.tool-actions { display: flex; gap: 6px; margin-left: auto; }
.btn-ghost {
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 500;
  letter-spacing: 0.04em;
  color: var(--ink);
  background: var(--bg);
  border: 1px solid var(--border-strong);
  border-radius: 3px;
  padding: 5px 10px;
  cursor: pointer;
}
.btn-ghost:hover { background: var(--surface-alt); }
.btn-stringdb, .btn-link {
  display: inline-block;
  text-decoration: none;
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 500;
  padding: 4px 10px;
  border-radius: 3px;
  border: 1px solid var(--border-strong);
  color: var(--ink);
  background: var(--bg);
  white-space: nowrap;
  transition: background 0.12s ease, color 0.12s ease, border-color 0.12s ease;
}
.btn-stringdb:hover, .btn-link:hover {
  background: var(--ink);
  color: var(--bg);
  border-color: var(--ink);
}
.link-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }

/* Tables */
.table-wrap { overflow-x: auto; }
.data-table, .sub-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}
.data-table th, .sub-table th {
  text-align: left;
  background: transparent;
  color: var(--subtle);
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  padding: 9px 10px;
  border-bottom: 1px solid var(--border-strong);
  white-space: nowrap;
}
.data-table td, .sub-table td {
  padding: 10px 10px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
.cand-row:hover { background: rgba(15, 15, 16, 0.025); }
.cand-detail-row td {
  background: var(--bg);
  padding: 4px 14px 12px;
  border-bottom: 1px solid var(--border-strong);
}
.row-softclamp { background: rgba(209, 46, 38, 0.045); }
.rank-col { font-family: var(--mono); font-weight: 500; color: var(--subtle); }
.cand-name { font-weight: 600; color: var(--ink); font-size: 13px; }
.cand-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
.phase-tag {
  display: inline-block;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 500;
  padding: 1px 6px;
  border-radius: 3px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--muted);
}
.dual-mini {
  display: grid;
  grid-template-columns: 1fr;
  font-family: var(--mono);
  font-size: 10.5px;
  color: var(--muted);
  line-height: 1.45;
}
.tau-cell { display: flex; flex-direction: column; gap: 2px; align-items: flex-start; }
.tau-pill {
  font-family: var(--mono);
  font-size: 12px;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 3px;
  border: 1px solid transparent;
}
.tau-rev-strong, .tau-mim-strong {
  background: var(--brand);
  color: #FFFFFF;
}
.tau-rev-mod, .tau-mim-mod {
  background: var(--brand-soft);
  color: var(--brand);
  border-color: rgba(10, 127, 90, 0.25);
}
.tau-rev-weak, .tau-mim-weak {
  background: var(--bg);
  color: var(--ink-2);
  border-color: var(--border);
}
.tau-opposite {
  background: var(--bg);
  color: var(--subtle);
  border-color: var(--border);
}
.tau-tag { font-family: var(--mono); font-size: 9.5px; color: var(--subtle); }
.lfc-pos { color: var(--brand); font-weight: 600; }
.lfc-neg { color: var(--ink-2); font-weight: 600; }
.no-filter-matches td { text-align: center; padding: 24px; color: var(--muted); }

/* Expandable details (Open Hairline Dossier inside Table) */
.row-details > summary {
  cursor: pointer;
  font-family: var(--mono);
  font-size: 10.5px;
  color: var(--brand);
  font-weight: 500;
  letter-spacing: 0.04em;
  padding: 4px 0;
  list-style: disclosure-closed inside;
}
.row-details[open] > summary { list-style: disclosure-open inside; margin-bottom: 10px; }
.inline-more { margin-top: 6px; }
.inline-more > summary {
  cursor: pointer;
  font-family: var(--mono);
  font-size: 10px;
  color: var(--brand);
  font-weight: 500;
}
.detail-body { display: flex; flex-direction: column; gap: 14px; padding: 6px 0 8px; }
.detail-panel {
  background: transparent;
  border: none;
  border-top: 1px solid var(--border);
  border-radius: 0;
  padding: 12px 0 2px;
}
.detail-panel:first-child { border-top: none; padding-top: 2px; }
.detail-panel h4 {
  margin: 0 0 8px;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--subtle);
}
.score-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(132px, 1fr));
  gap: 0;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  background: var(--surface);
}
.score-grid > div {
  background: transparent;
  border: none;
  border-right: 1px solid var(--border);
  border-radius: 0;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  font-size: 12px;
}
.score-grid > div:last-child { border-right: none; }
.score-grid span {
  font-family: var(--mono);
  font-size: 9.5px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--subtle);
}
.gene-pair {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 16px;
}
.chem-grid { display: flex; flex-direction: column; gap: 6px; font-size: 12px; }

/* Szalai Viability Guardrail Strip (Open Hairline — Zero Tinted Box) */
.tox-box {
  border-radius: 0;
  padding: 4px 0 4px 14px;
  border: none;
  border-left: 2px solid var(--border-strong);
  background: transparent;
}
.tox-box-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.tox-box-head strong {
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ink);
}
.tox-box p { margin: 6px 0 0; color: var(--muted); }
.tox-box-none { border-left-color: var(--brand); }
.tox-box-moderate { border-left-color: var(--warn-border); }
.tox-box-high { border-left-color: var(--danger-border); }

/* Literature list */
.lit-list { margin: 10px 0 0 18px; padding: 0; display: flex; flex-direction: column; gap: 10px; }
.lit-item { padding-bottom: 10px; border-bottom: 1px solid var(--border); }
.lit-item:last-child { border-bottom: none; padding-bottom: 0; }
.lit-title { font-weight: 600; font-size: 12.5px; color: var(--ink); }
.lit-meta { font-family: var(--mono); font-size: 10.5px; color: var(--subtle); margin-top: 3px; }

/* Empty state & open provenance ledger */
.empty-state {
  background: transparent;
  border: none;
  border-left: 2px solid var(--border-strong);
  border-radius: 0;
  padding: 10px 0 10px 16px;
  text-align: left;
  color: var(--ink);
}
.empty-state p { margin: 6px 0 0; font-size: 12.5px; color: var(--muted); }
.prov-stack { display: flex; flex-direction: column; gap: 20px; }
.prov-card {
  border: none;
  border-left: 2px solid var(--brand);
  border-radius: 0;
  padding: 2px 0 2px 16px;
  background: transparent;
}
.prov-card-ood { border-left-color: var(--ood-border); }
.prov-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

/* Open Editorial Methodology Colophon (Directly on Gallery Stone --bg) */
.meth-footer {
  background: transparent;
  border: none;
  border-top: 1px solid var(--border-strong);
  border-radius: 0;
  padding: 28px 0 12px;
}
.meth-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 24px 36px;
}
.meth-wide {
  grid-column: 1 / -1;
  border-top: 1px solid var(--border);
  padding-top: 20px;
}
.meth-block {
  background: transparent;
  border: none;
  border-radius: 0;
  padding: 0;
  font-size: 12px;
  color: var(--muted);
}
.meth-block h3 {
  margin: 0 0 10px;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--ink);
}
.meth-block h4 {
  margin: 0 0 8px;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ink);
}
.meth-block ul { margin: 0 0 0 16px; padding: 0; }
.meth-block li { margin: 6px 0; color: var(--muted); line-height: 1.55; }
.sym-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 20px 32px;
}
.sym-grid > div:first-child {
  border-left: 2px solid var(--brand);
  padding-left: 14px;
}
.sym-grid > div:first-child h4 {
  color: var(--brand);
}
.sym-grid > div:last-child {
  border-left: 2px solid var(--border-strong);
  padding-left: 14px;
}
.attrib-bar {
  margin-top: 22px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  font-family: var(--mono);
  font-size: 10.5px;
  color: var(--subtle);
  line-height: 1.65;
}

@media print {
  body { background: #FFFFFF; font-size: 11px; }
  .no-print, .jump-nav { display: none !important; }
  .page-wrap { margin: 0; padding: 0; max-width: 100%; gap: 14px; }
  .card { border-color: rgba(15, 15, 16, 0.25); padding: 14px; }
  .kpi-card, .chart-card, .prov-card, .meth-block, .callout { break-inside: avoid; }
  .ruo-banner {
    background: #FFFFFF;
    color: #0F0F10;
    border-bottom: 1px solid #0F0F10;
    padding: 8px 0;
  }
  .ruo-text { color: #0F0F10; }
}
"""

# ---------------------------------------------------------------------------
# Progressive-enhancement vanilla JS (reads data-* on <tr>; zero dynamic DOM
# HTML string parsing; zero dynamic interpolation inside <script>)
# ---------------------------------------------------------------------------

_EMBEDDED_JS: Final[str] = """\
(function () {
  "use strict";

  function parseNum(raw, fallback) {
    if (raw === null || raw === "") {
      return fallback;
    }
    var n = Number(raw);
    return Number.isFinite(n) ? n : fallback;
  }

  function initTable(section) {
    var tbody = section.querySelector('[data-role="tbody"]');
    if (!tbody) {
      return;
    }
    var searchEl = section.querySelector('[data-role="search"]');
    var toxEl = section.querySelector('[data-role="tox"]');
    var phaseEl = section.querySelector('[data-role="phase"]');
    var sortEl = section.querySelector('[data-role="sort"]');
    var promEl = section.querySelector('[data-role="hide-prom"]');
    var countEl = section.querySelector('[data-role="count"]');
    var emptyRow = section.querySelector('[data-role="empty-row"]');
    var resetBtn = section.querySelector('[data-role="reset"]');
    var toggleBtn = section.querySelector('[data-role="toggle-details"]');

    var direction = section.getAttribute("data-direction") || "neutral";
    var defaultSort = section.getAttribute("data-default-sort") || "rank";

    var mainRows = Array.prototype.slice.call(tbody.querySelectorAll("tr.cand-row"));
    var items = mainRows.map(function (row) {
      var id = row.getAttribute("data-row-id");
      var detail = tbody.querySelector('tr.cand-detail-row[data-parent-id="' + id + '"]');
      var specRaw = row.getAttribute("data-spec");
      return {
        row: row,
        detail: detail,
        rank: parseNum(row.getAttribute("data-rank"), 0),
        name: row.getAttribute("data-name") || "",
        tau: parseNum(row.getAttribute("data-tau"), 0),
        absTau: parseNum(row.getAttribute("data-abs-tau"), 0),
        tox: row.getAttribute("data-tox") || "none",
        stress: parseNum(row.getAttribute("data-stress"), 0),
        prom: parseNum(row.getAttribute("data-prom"), 0),
        promAlert: row.getAttribute("data-prom-alert") === "1",
        phase: row.getAttribute("data-phase") || "unannotated",
        hasSpec: specRaw !== null && specRaw !== "",
        spec: parseNum(specRaw, -Infinity)
      };
    });

    function compare(a, b, mode) {
      var d = 0;
      if (mode === "potency") {
        d = direction === "reverse" ? (a.tau - b.tau) : (b.tau - a.tau);
      } else if (mode === "tau_asc") {
        d = a.tau - b.tau;
      } else if (mode === "tau_desc") {
        d = b.tau - a.tau;
      } else if (mode === "abs_tau") {
        d = b.absTau - a.absTau;
      } else if (mode === "stress_asc") {
        d = a.stress - b.stress;
      } else if (mode === "stress_desc") {
        d = b.stress - a.stress;
      } else if (mode === "prom_asc") {
        d = a.prom - b.prom;
      } else if (mode === "spec_desc") {
        if (a.hasSpec !== b.hasSpec) {
          return a.hasSpec ? -1 : 1;
        }
        if (!a.hasSpec) {
          return a.rank - b.rank;
        }
        d = b.spec - a.spec;
      } else {
        d = a.rank - b.rank;
      }
      return d !== 0 ? d : (a.rank - b.rank);
    }

    function apply(shouldSort) {
      var q = searchEl ? searchEl.value.trim().toLowerCase() : "";
      var tox = toxEl ? toxEl.value : "all";
      var phase = phaseEl ? phaseEl.value : "all";
      var hideProm = promEl ? promEl.checked : false;
      var sortMode = sortEl ? sortEl.value : defaultSort;

      if (shouldSort) {
        items.sort(function (a, b) { return compare(a, b, sortMode); });
        items.forEach(function (item) {
          tbody.appendChild(item.row);
          if (item.detail) {
            tbody.appendChild(item.detail);
          }
        });
        if (emptyRow) {
          tbody.appendChild(emptyRow);
        }
      }

      var shown = 0;
      items.forEach(function (item) {
        var visible = true;
        if (q && item.name.indexOf(q) === -1) {
          visible = false;
        }
        if (visible && tox === "exclude_high" && item.tox === "high") {
          visible = false;
        }
        if (visible && tox === "none_only" && item.tox !== "none") {
          visible = false;
        }
        if (visible && hideProm && item.promAlert) {
          visible = false;
        }
        if (visible && phase !== "all" && item.phase !== phase) {
          visible = false;
        }
        var disp = visible ? "" : "none";
        item.row.style.display = disp;
        if (item.detail) {
          item.detail.style.display = disp;
        }
        if (visible) {
          shown += 1;
        }
      });

      if (countEl) {
        countEl.textContent = "Showing " + shown + " of " + items.length + " candidates";
      }
      if (emptyRow) {
        emptyRow.style.display = (shown === 0 && items.length > 0) ? "" : "none";
      }
    }

    if (searchEl) {
      searchEl.addEventListener("input", function () { apply(false); });
    }
    if (toxEl) {
      toxEl.addEventListener("change", function () { apply(false); });
    }
    if (phaseEl) {
      phaseEl.addEventListener("change", function () { apply(false); });
    }
    if (promEl) {
      promEl.addEventListener("change", function () { apply(false); });
    }
    if (sortEl) {
      sortEl.addEventListener("change", function () { apply(true); });
    }
    if (resetBtn) {
      resetBtn.addEventListener("click", function () {
        if (searchEl) { searchEl.value = ""; }
        if (toxEl) { toxEl.value = "all"; }
        if (phaseEl) { phaseEl.value = "all"; }
        if (promEl) { promEl.checked = false; }
        if (sortEl) { sortEl.value = defaultSort; }
        apply(true);
      });
    }
    if (toggleBtn) {
      var expanded = false;
      toggleBtn.addEventListener("click", function () {
        expanded = !expanded;
        var nodes = tbody.querySelectorAll("details.row-details");
        Array.prototype.forEach.call(nodes, function (el) {
          el.open = expanded;
        });
        toggleBtn.textContent = expanded ? "Collapse all" : "Expand all";
      });
    }
  }

  var sections = document.querySelectorAll("[data-phenocel-table]");
  Array.prototype.forEach.call(sections, initTable);
})();
"""

__all__ = [
    "STRINGDB_MAX_GENES",
    "STRINGDB_SPECIES_HUMAN",
    "build_html_report",
    "build_stringdb_url",
    "render_html_report",
]
