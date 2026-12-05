"""Reproducible Zero-PyTorch E2E MCP + BioMCP validator for PhenoCel S4B.

Exercises:
1. Real ``phenocel-mcp`` ``stdio`` subprocess (``--offline``): tools/resources
   discovery, Mode A/B/C queries, ``simulate_perturbation`` Zero-GPU ``NullBackend``
   rejection, offline ``explain_match``, and 5 standalone HTML exports via
   ``export_report`` (including the empty Mode C ``GPNMB`` down soft-clamp guard).
2. Real ``phenocel-mcp`` ``streamable-http`` TCP subprocess on an ephemeral
   ``127.0.0.1:<port>/mcp`` endpoint (``--offline``) plus exact ``stdio`` vs
   ``streamable-http`` parity checks.
3. CLI cross-check: ``phenocel search`` + ``phenocel export-report --explanation``.
4. Optional live multi-MCP composable session (enabled by default; skip with
   ``--skip-biomcp``): concurrent ``phenocel-mcp`` (online) +
   ``uvx --from biomcp-python==0.7.3 biomcp run`` executing an 11-step transcript
   with canonical HGNC, drug name, InChIKey, and Europe PMC ``MED`` PMID handoffs.

All JSON output is validated strictly (no ``NaN``/``Infinity``, zero local
filesystem path leaks, UTF-8 with strict LF line endings). GPU cost: ``$0.00``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import html
import importlib
import importlib.metadata
import json
import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE,
    ExplainMatchResponse,
    ExportReportResponse,
    ScreeningResponse,
)

BIOMCP_PACKAGE_PIN: Final[str] = "biomcp-python==0.7.3"
DEFAULT_INDEX_ROOT: Final[Path] = Path(".cache/indices")
DEFAULT_COHORTS_FILE: Final[Path] = Path("benchmarks/s3c_mode_b_cohorts_v0.1.json")
DEFAULT_REPORTS_DIR: Final[Path] = Path(".cache/s4b/reports")
DEFAULT_OUTPUT_PATH: Final[Path] = Path("benchmarks/s4b_mcp_biomcp_e2e.json")
DEFAULT_TIMEOUT_S: Final[float] = 30.0
EXCERPT_MAX_CHARS: Final[int] = 600

EXPECTED_PHENOCEL_TOOLS: Final[tuple[str, ...]] = (
    "search_phenocopies",
    "reverse_disease_signature",
    "find_target_modulators",
    "simulate_perturbation",
    "explain_match",
    "export_report",
)

_EXTERNAL_ASSET_CHECKS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "external <script src>",
        re.compile(r"<script\b[^>]*\bsrc\s*=\s*['\"]?https?:", re.IGNORECASE),
    ),
    (
        "external <link href>",
        re.compile(r"<link\b[^>]*\bhref\s*=\s*['\"]?https?:", re.IGNORECASE),
    ),
    (
        "external <img src>",
        re.compile(r"<img\b[^>]*\bsrc\s*=\s*['\"]?https?:", re.IGNORECASE),
    ),
    (
        "external CSS @import",
        re.compile(r"@import\s+(?:url\s*\(\s*)?['\"]?https?:", re.IGNORECASE),
    ),
    (
        "external CSS url()",
        re.compile(r"(?<![A-Za-z0-9_])url\s*\(\s*['\"]?https?://", re.IGNORECASE),
    ),
)

_SCRIPT_BLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"<script\b[^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)
_STRINGDB_URL_RE: Final[re.Pattern[str]] = re.compile(
    r"https://string-db\.org/cgi/network\?identifiers=[^\"'\s<>]+",
)
_STRINGDB_BAD_DELIM_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:%0a|%2c|,|;|\+)",
    re.IGNORECASE,
)
_SVG_OPEN_RE: Final[re.Pattern[str]] = re.compile(r"<svg\b", re.IGNORECASE)
_NCT_ID_RE: Final[re.Pattern[str]] = re.compile(r"\bNCT\d{8}\b")
_DIGITS_RE: Final[re.Pattern[str]] = re.compile(r"^\d{1,12}$")

_LITERAL_PATH_LEAKS: Final[tuple[str, ...]] = (
    "c:\\users",
    "c:/users",
)
_WIN_DRIVE_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9+.-])[A-Za-z]:[/\\]",
)
_SAFE_URL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:https?|phenocel|biomcp)://[^\s\"'<>\\]+",
    re.IGNORECASE,
)
_POSIX_HOME_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_])/(?:Users|home)/",
)


# ---------------------------------------------------------------------------
# Pure, offline-testable helper functions
# ---------------------------------------------------------------------------


def _portable_path_str(
    path: Path | None,
    *,
    cwd: Path | None = None,
    home: Path | None = None,
) -> str | None:
    """Serialize a filesystem path without leaking local usernames or OS separators.

    Converts repo/cwd-relative paths to POSIX relative strings and home-relative
    paths to ``~/...``. Returns ``None`` when ``path`` is ``None``.
    """
    if path is None:
        return None
    try:
        resolved = path.resolve()
        base_cwd = (cwd if cwd is not None else Path.cwd()).resolve()
        base_home = (home if home is not None else Path.home()).resolve()
    except OSError:
        return path.as_posix()

    try:
        rel_cwd = resolved.relative_to(base_cwd)
        return rel_cwd.as_posix()
    except ValueError:
        pass

    try:
        rel_home = resolved.relative_to(base_home)
        rel_posix = rel_home.as_posix()
        return "~" if rel_posix == "." else f"~/{rel_posix}"
    except ValueError:
        pass

    return path.as_posix()


def _sanitize_local_paths_in_text(
    text: str,
    *,
    cwd: Path | None = None,
    home: Path | None = None,
) -> str:
    """Redact accidental local workspace/home absolute paths inside text excerpts."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    base_cwd = (cwd if cwd is not None else Path.cwd()).resolve()
    base_home = (home if home is not None else Path.home()).resolve()

    replacements: list[tuple[str, str]] = [
        (str(base_cwd), "<repo>"),
        (base_cwd.as_posix(), "<repo>"),
        (str(base_home), "~"),
        (base_home.as_posix(), "~"),
    ]
    for raw_prefix, token in sorted(replacements, key=lambda pair: len(pair[0]), reverse=True):
        if raw_prefix:
            normalized = re.sub(re.escape(raw_prefix), token, normalized, flags=re.IGNORECASE)

    # Replace any remaining Windows drive paths (e.g. from external traceback messages).
    normalized = re.sub(
        r"(?<![A-Za-z0-9+.-])[A-Za-z]:[/\\][^\s\"'<>|]+",
        "<local-path>",
        normalized,
    )
    # Replace any remaining POSIX /Users/... or /home/... outside safe URLs.
    normalized = re.sub(
        r"(?<![A-Za-z0-9_/:])/(?:Users|home)/[^\s\"'<>|]+",
        "<local-path>",
        normalized,
    )
    return normalized


def _make_excerpt(text: str, *, max_len: int = EXCERPT_MAX_CHARS) -> str:
    """Normalize line endings, sanitize paths, and cap excerpt to ``<= max_len`` chars."""
    cleaned = _sanitize_local_paths_in_text(text).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(0, max_len - 3)] + "..."


def audit_html_report(
    path: Path,
    *,
    require_stringdb: bool = True,
    expected_substrings: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit a standalone PhenoCel HTML report for offline safety and mandatory metadata."""
    portable = _portable_path_str(path)
    if not path.is_file():
        return {
            "path": portable,
            "size_bytes": 0,
            "sha256": None,
            "crlf_count": 0,
            "stringdb_link_count": 0,
            "stringdb_multigene_link_count": 0,
            "svg_count": 0,
            "passed": False,
            "failures": ["HTML file does not exist"],
        }

    raw = path.read_bytes()
    size_bytes = len(raw)
    sha256 = hashlib.sha256(raw).hexdigest()
    crlf_count = raw.count(b"\r\n")
    failures: list[str] = []

    if size_bytes == 0:
        failures.append("HTML file is empty (0 bytes)")

    if crlf_count > 0:
        failures.append(f"Found {crlf_count} CRLF line ending(s); strict LF required")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        failures.append(f"HTML file is not valid UTF-8: {exc}")
        return {
            "path": portable,
            "size_bytes": size_bytes,
            "sha256": sha256,
            "crlf_count": crlf_count,
            "stringdb_link_count": 0,
            "stringdb_multigene_link_count": 0,
            "svg_count": 0,
            "passed": False,
            "failures": failures,
        }

    if RESEARCH_USE_ONLY_NOTICE not in text:
        failures.append("Missing mandatory RESEARCH_USE_ONLY_NOTICE text")

    for marker in ("google/cellgemma-e4b", "Provenance"):
        if marker not in text:
            failures.append(f"Missing provenance marker: {marker!r}")

    for label, pattern in _EXTERNAL_ASSET_CHECKS:
        if pattern.search(text) is not None:
            failures.append(f"Detected forbidden {label} reference")

    for script_match in _SCRIPT_BLOCK_RE.finditer(text):
        script_body = script_match.group(1)
        if re.search(r"\binnerHTML\b", script_body, re.IGNORECASE) is not None:
            failures.append("Detected forbidden innerHTML usage inside <script>")
            break

    stringdb_matches = _STRINGDB_URL_RE.findall(text)
    multigene_count = 0
    for idx, raw_url in enumerate(stringdb_matches):
        unescaped = html.unescape(raw_url)
        if "species=9606" not in unescaped:
            failures.append(f"STRING-db link #{idx + 1} missing species=9606")
        after_ident = unescaped.split("identifiers=", 1)[1]
        raw_ident = after_ident.split("&", 1)[0]
        if not raw_ident:
            failures.append(f"STRING-db link #{idx + 1} has empty identifiers parameter")
            continue
        if _STRINGDB_BAD_DELIM_RE.search(raw_ident) is not None:
            failures.append(
                f"STRING-db link #{idx + 1} uses non-%0d delimiter in identifiers={raw_ident!r}"
            )
        if "%0D" in raw_ident and "%0d" not in raw_ident:
            failures.append(f"STRING-db link #{idx + 1} must use lowercase %0d delimiter")
        parts = [p for p in re.split(r"%0d", raw_ident, flags=re.IGNORECASE) if p]
        if len(parts) >= 2:
            if "%0d" not in raw_ident:
                failures.append(
                    f"STRING-db link #{idx + 1} has >=2 identifiers without literal %0d"
                )
            else:
                multigene_count += 1

    if require_stringdb and not stringdb_matches:
        failures.append(
            "Missing required STRING-db link (https://string-db.org/cgi/network?identifiers=...)"
        )

    for sub in expected_substrings:
        if sub not in text:
            failures.append(f"Missing expected substring: {sub!r}")

    svg_count = len(_SVG_OPEN_RE.findall(text))
    return {
        "path": portable,
        "size_bytes": size_bytes,
        "sha256": sha256,
        "crlf_count": crlf_count,
        "stringdb_link_count": len(stringdb_matches),
        "stringdb_multigene_link_count": multigene_count,
        "svg_count": svg_count,
        "passed": len(failures) == 0,
        "failures": failures,
    }


def _scan_string_for_path_leaks(value: str, location: str, violations: list[str]) -> None:
    lowered = value.lower()
    for literal in _LITERAL_PATH_LEAKS:
        if literal in lowered:
            violations.append(f"{location}: contains forbidden local path literal {literal!r}")
            return

    if _WIN_DRIVE_PATH_RE.search(value) is not None:
        violations.append(f"{location}: contains Windows drive-letter path pattern")
        return

    without_safe_urls = _SAFE_URL_RE.sub("", value)
    if _POSIX_HOME_PATH_RE.search(without_safe_urls) is not None:
        violations.append(f"{location}: contains POSIX /Users/ or /home/ path outside safe URL")


def _walk_payload_strings(node: Any, location: str, violations: list[str]) -> None:
    if isinstance(node, str):
        _scan_string_for_path_leaks(node, location, violations)
    elif isinstance(node, Mapping):
        for key, val in node.items():
            key_str = str(key)
            if isinstance(key, str):
                _scan_string_for_path_leaks(key, f"{location}.<key:{key_str}>", violations)
            _walk_payload_strings(val, f"{location}.{key_str}", violations)
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            _walk_payload_strings(item, f"{location}[{idx}]", violations)


def validate_e2e_json_payload(payload: Mapping[str, Any]) -> list[str]:
    """Validate strict JSON finiteness (no NaN/Inf) and zero local filesystem path leaks."""
    violations: list[str] = []
    try:
        json.dumps(payload, indent=2, allow_nan=False, sort_keys=False)
    except (ValueError, TypeError) as exc:
        violations.append(f"Strict JSON serialization failed (NaN/Inf or invalid type): {exc}")
        return violations

    _walk_payload_strings(payload, "$", violations)
    return violations


def write_e2e_json(payload: Mapping[str, Any], output_path: Path) -> Path:
    """Validate and write an E2E JSON report using UTF-8, strict LF, and trailing newline."""
    violations = validate_e2e_json_payload(payload)
    if violations:
        details = "\n- ".join(violations)
        raise ValueError(f"E2E JSON payload validation failed:\n- {details}")

    text = json.dumps(payload, indent=2, allow_nan=False, sort_keys=False)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.endswith("\n"):
        text += "\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return output_path


# ---------------------------------------------------------------------------
# Internal E2E runner utilities
# ---------------------------------------------------------------------------


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _import_fastmcp_transports() -> tuple[Any, Any, Any]:
    fastmcp_mod = importlib.import_module("fastmcp")
    transports_mod = importlib.import_module("fastmcp.client.transports")
    return (
        fastmcp_mod,
        transports_mod.StdioTransport,
        transports_mod.StreamableHttpTransport,
    )


def _extract_result_text(result: Any) -> str:
    """Extract readable text from a ``fastmcp`` ``CallToolResult``."""
    parts: list[str] = []
    for block in getattr(result, "content", None) or ():
        txt = getattr(block, "text", None)
        if isinstance(txt, str) and txt.strip():
            parts.append(txt)
    if parts:
        return "\n".join(parts)
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return ""


def _load_cohorts(cohorts_file: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(cohorts_file.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for entry in raw["cohorts"]:
        by_id[str(entry["cohort_id"])] = entry
    return by_id


def _ordered_gene_list(pairs: Sequence[Sequence[Any]]) -> list[str]:
    return [str(pair[0]) for pair in pairs]


def _summarize_screening(
    resp: ScreeningResponse,
    *,
    latency_ms: float,
    max_preview: int = 5,
) -> dict[str, Any]:
    preview: list[dict[str, Any]] = []
    for rank, (item, diag) in enumerate(
        zip(resp.results[:max_preview], resp.candidate_diagnostics[:max_preview], strict=True),
        start=1,
    ):
        preview.append(
            {
                "rank": rank,
                "perturbation_id": item.perturbation_id,
                "name": item.name,
                "tau_score": round(float(item.tau_score), 4),
                "stage1_xsum": (
                    round(float(item.stage1_xsum), 4) if item.stage1_xsum is not None else None
                ),
                "target_specificity_score": (
                    round(float(item.target_specificity_score), 4)
                    if item.target_specificity_score is not None
                    else None
                ),
                "promiscuity_score": round(float(item.promiscuity_score), 4),
                "viability_stress_score": round(float(item.viability_stress_score), 4),
                "toxicity_severity": item.toxicity_alert.severity,
                "clinical_phase": item.clinical_phase,
                "moa": item.moa,
                "inchikey": diag.inchikey,
                "smiles_canonical": diag.smiles_canonical,
            }
        )

    basal_summaries = [
        {
            "gene": s.gene,
            "desired_direction": s.desired_direction,
            "basal_mean_expr": (
                round(float(s.basal_mean_expr), 6) if s.basal_mean_expr is not None else None
            ),
            "basal_expr_source": s.basal_expr_source,
            "n_catalog_rows_checked": s.n_catalog_rows_checked,
            "lfc_min": round(float(s.lfc_min), 6),
            "lfc_median": round(float(s.lfc_median), 6),
            "lfc_max": round(float(s.lfc_max), 6),
            "n_negative_lfc_rows": s.n_negative_lfc_rows,
            "n_positive_lfc_rows": s.n_positive_lfc_rows,
            "warning": s.warning,
        }
        for s in resp.target_basal_summaries
    ]
    top1 = resp.results[0] if resp.results else None
    return {
        "mode": resp.mode,
        "context_id": resp.provenance.context_id,
        "latency_ms": round(latency_ms, 2),
        "n_results": len(resp.results),
        "top1_perturbation_id": top1.perturbation_id if top1 is not None else None,
        "top1_name": top1.name if top1 is not None else None,
        "top1_tau_score": round(float(top1.tau_score), 6) if top1 is not None else None,
        "top_candidates": preview,
        "query_coverage": (
            round(float(resp.diagnostics.query_coverage), 4)
            if resp.diagnostics.query_coverage is not None
            else None
        ),
        "undersized_signature": resp.diagnostics.undersized_signature,
        "target_basal_summaries": basal_summaries,
        "warnings": list(resp.warnings),
        "provenance": {
            "model_id": resp.provenance.model_id,
            "context_id": resp.provenance.context_id,
            "decoder_name": resp.provenance.decoder_name,
            "quantization": resp.provenance.quantization,
            "domain_status": resp.provenance.domain_status,
            "index_version": resp.provenance.index_version,
            "concentration_um": resp.provenance.concentration_um,
            "n_repeats": resp.provenance.n_repeats,
        },
        "has_ruo_notice": resp.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE,
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_tcp_port(
    host: str,
    port: int,
    proc: subprocess.Popen[bytes],
    *,
    timeout_s: float = 20.0,
    poll_interval_s: float = 0.15,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            stderr_preview = ""
            if proc.stderr is not None:
                stderr_preview = _make_excerpt(
                    proc.stderr.read().decode("utf-8", errors="replace"),
                    max_len=400,
                )
            raise RuntimeError(
                f"streamable-http server exited early with code {rc}: {stderr_preview}"
            )
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(poll_interval_s)
    raise TimeoutError(f"Timed out waiting {timeout_s:.1f}s for {host}:{port}")


def _shutdown_process(proc: subprocess.Popen[bytes]) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
    finally:
        for pipe in (proc.stdout, proc.stderr, proc.stdin):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()


async def _call_tool_timed(
    client: Any,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    timeout_s: float,
) -> tuple[Any | None, float, str, str | None]:
    """Call an MCP tool with bounded timeout; returns (result, latency_ms, status, error)."""
    t0 = time.perf_counter()
    try:
        res = await asyncio.wait_for(
            client.call_tool(tool_name, arguments, raise_on_error=False),
            timeout=timeout_s,
        )
    except TimeoutError:
        return None, (time.perf_counter() - t0) * 1000.0, "timeout", f"Timed out after {timeout_s}s"
    except Exception as exc:
        return (
            None,
            (time.perf_counter() - t0) * 1000.0,
            "exception",
            _make_excerpt(f"{type(exc).__name__}: {exc}", max_len=300),
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res.is_error:
        return res, elapsed_ms, "tool_error", _make_excerpt(_extract_result_text(res), max_len=300)
    return res, elapsed_ms, "ok", None


def _export_response_summary(resp: ExportReportResponse, latency_ms: float) -> dict[str, Any]:
    return {
        "output_path": _portable_path_str(Path(resp.output_path)),
        "title": resp.title,
        "n_results": resp.n_results,
        "context_id": resp.context_id,
        "model_id": resp.provenance_summary.get("model_id"),
        "warnings_count": len(resp.warnings),
        "has_ruo_notice": resp.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE,
        "latency_ms": round(latency_ms, 2),
    }


def _first_med_pmid(explain_payload: Mapping[str, Any] | None) -> str | None:
    if not explain_payload:
        return None
    lit = explain_payload.get("literature")
    if not isinstance(lit, Mapping):
        return None
    hits = lit.get("hits")
    if not isinstance(hits, Sequence):
        return None
    for hit in hits:
        if not isinstance(hit, Mapping):
            continue
        source = str(hit.get("source") or "").strip().upper()
        pmid = str(hit.get("pmid") or "").strip()
        if source == "MED" and _DIGITS_RE.match(pmid):
            return pmid
    return None


# ---------------------------------------------------------------------------
# Surface 1: Real stdio subprocess (--offline)
# ---------------------------------------------------------------------------


async def run_stdio_offline_surface(
    *,
    index_root: Path,
    cohorts: Mapping[str, Mapping[str, Any]],
    reports_dir: Path,
    timeout_s: float,
) -> tuple[dict[str, Any], Path]:
    """Run Surface 1 against a real ``phenocel-mcp --transport stdio --offline`` process."""
    fastmcp_mod, stdio_cls, _ = _import_fastmcp_transports()
    reports_dir.mkdir(parents=True, exist_ok=True)
    stderr_log = reports_dir / "phenocel_stdio_offline_stderr.log"
    explain_json_path = reports_dir / "mtor_explain_offline.json"

    aml = cohorts["aml"]
    melanoma = cohorts["melanoma"]
    aml_up = _ordered_gene_list(aml["up_genes"])
    aml_down = _ordered_gene_list(aml["down_genes"])
    mel_up = _ordered_gene_list(melanoma["up_genes"])
    mel_down = _ordered_gene_list(melanoma["down_genes"])

    checks: dict[str, bool] = {}
    html_audits: dict[str, dict[str, Any]] = {}
    exports: dict[str, dict[str, Any]] = {}

    with stderr_log.open("w", encoding="utf-8", newline="\n") as err_fh:
        transport = stdio_cls(
            command=sys.executable,
            args=[
                "-m",
                "phenocel.mcp.server",
                "--transport",
                "stdio",
                "--index-root",
                str(index_root),
                "--offline",
            ],
            log_file=err_fh,
        )
        async with fastmcp_mod.Client(transport) as client:
            tools = await asyncio.wait_for(client.list_tools(), timeout=timeout_s)
            resources = await asyncio.wait_for(client.list_resources(), timeout=timeout_s)
            templates = await asyncio.wait_for(client.list_resource_templates(), timeout=timeout_s)

            tool_names = [t.name for t in tools]
            all_have_input_schema = all(t.input_schema is not None for t in tools)
            all_have_output_schema = all(t.output_schema is not None for t in tools)
            static_uris = [str(r.uri) for r in resources]
            template_uris = [str(t.uri_template) for t in templates]

            checks["tools_count_6"] = set(tool_names) == set(EXPECTED_PHENOCEL_TOOLS) and (
                len(tool_names) == 6
            )
            checks["tools_schemas_present"] = all_have_input_schema and all_have_output_schema
            checks["static_resources_count_4"] = len(static_uris) == 4
            checks["resource_templates_count_1"] = template_uris == [
                "phenocel://contexts/{context_id}/metadata"
            ]

            catalog_raw = (
                await asyncio.wait_for(
                    client.read_resource("phenocel://indices/catalog"),
                    timeout=timeout_s,
                )
            )[0].text
            catalog_data = json.loads(catalog_raw)
            catalog_summary = {
                "index_version": catalog_data.get("index_version"),
                "repo_id": catalog_data.get("repo_id"),
                "offline": catalog_data.get("offline"),
                "contexts": [
                    {
                        "context_id": c.get("context_id"),
                        "local_complete": c.get("local_complete"),
                        "integrity_sizes_ok": c.get("integrity_sizes_ok"),
                        "missing_files": list(c.get("missing_files") or ()),
                        "n_perturbations": c.get("n_perturbations"),
                        "n_drugs": c.get("n_drugs"),
                        "n_crispr": c.get("n_crispr"),
                        "n_genes": c.get("n_genes"),
                    }
                    for c in catalog_data.get("contexts", ())
                ],
            }
            checks["catalog_contexts_complete"] = bool(catalog_summary["contexts"]) and all(
                bool(c["local_complete"]) and bool(c["integrity_sizes_ok"])
                for c in catalog_summary["contexts"]
            )

            k562_meta_raw = (
                await asyncio.wait_for(
                    client.read_resource("phenocel://contexts/k562_aligned/metadata"),
                    timeout=timeout_s,
                )
            )[0].text
            k562_meta = json.loads(k562_meta_raw)
            checks["k562_metadata_valid"] = (
                k562_meta.get("context_id") == "k562_aligned"
                and k562_meta.get("research_use_only_notice") == RESEARCH_USE_ONLY_NOTICE
            )

            biomcp_doc = (
                await asyncio.wait_for(
                    client.read_resource("phenocel://docs/biomcp-recipes"),
                    timeout=timeout_s,
                )
            )[0].text
            checks["docs_biomcp_synced"] = all(
                tok in biomcp_doc
                for tok in (
                    BIOMCP_PACKAGE_PIN,
                    "think",
                    "gene_getter",
                    "drug_getter",
                    "trial_searcher",
                    "article_getter",
                    "openfda_approval_searcher",
                    "mcpServers",
                )
            )

            # Mode A queries
            mtor_res, mtor_ms, mtor_st, mtor_err = await _call_tool_timed(
                client,
                "search_phenocopies",
                {"gene_symbol": "MTOR", "context_id": "k562_aligned", "top_k": 5},
                timeout_s=timeout_s,
            )
            assert mtor_st == "ok" and mtor_res is not None, f"MTOR failed: {mtor_err}"
            mtor_model = ScreeningResponse.model_validate(mtor_res.structured_content)

            abl1_res, abl1_ms, abl1_st, abl1_err = await _call_tool_timed(
                client,
                "search_phenocopies",
                {"gene_symbol": "ABL1", "context_id": "k562_aligned", "top_k": 10},
                timeout_s=timeout_s,
            )
            assert abl1_st == "ok" and abl1_res is not None, f"ABL1 failed: {abl1_err}"
            abl1_model = ScreeningResponse.model_validate(abl1_res.structured_content)

            # Mode B queries
            aml_res, aml_ms, aml_st, aml_err = await _call_tool_timed(
                client,
                "reverse_disease_signature",
                {
                    "up_genes": aml_up,
                    "down_genes": aml_down,
                    "context_id": "k562_aligned",
                    "exclude_high_toxicity": True,
                    "top_k": 10,
                },
                timeout_s=timeout_s,
            )
            assert aml_st == "ok" and aml_res is not None, f"AML failed: {aml_err}"
            aml_model = ScreeningResponse.model_validate(aml_res.structured_content)

            mel_res, mel_ms, mel_st, mel_err = await _call_tool_timed(
                client,
                "reverse_disease_signature",
                {
                    "up_genes": mel_up,
                    "down_genes": mel_down,
                    "context_id": "tahoe_solid",
                    "exclude_high_toxicity": True,
                    "top_k": 10,
                },
                timeout_s=timeout_s,
            )
            assert mel_st == "ok" and mel_res is not None, f"Melanoma failed: {mel_err}"
            mel_model = ScreeningResponse.model_validate(mel_res.structured_content)

            # Mode C queries
            gpnmb_up_res, gpnmb_up_ms, gpnmb_up_st, gpnmb_up_err = await _call_tool_timed(
                client,
                "find_target_modulators",
                {
                    "target_genes": ["GPNMB"],
                    "direction": "up",
                    "context_id": "tahoe_solid",
                    "top_k": 5,
                },
                timeout_s=timeout_s,
            )
            assert gpnmb_up_st == "ok" and gpnmb_up_res is not None, (
                f"GPNMB up failed: {gpnmb_up_err}"
            )
            gpnmb_up_model = ScreeningResponse.model_validate(gpnmb_up_res.structured_content)

            gpnmb_dn_res, gpnmb_dn_ms, gpnmb_dn_st, gpnmb_dn_err = await _call_tool_timed(
                client,
                "find_target_modulators",
                {
                    "target_genes": ["GPNMB"],
                    "direction": "down",
                    "context_id": "tahoe_solid",
                    "top_k": 5,
                },
                timeout_s=timeout_s,
            )
            assert gpnmb_dn_st == "ok" and gpnmb_dn_res is not None, (
                f"GPNMB down failed: {gpnmb_dn_err}"
            )
            gpnmb_dn_model = ScreeningResponse.model_validate(gpnmb_dn_res.structured_content)

            egfr_dn_res, egfr_dn_ms, egfr_dn_st, egfr_dn_err = await _call_tool_timed(
                client,
                "find_target_modulators",
                {
                    "target_genes": ["EGFR"],
                    "direction": "down",
                    "context_id": "tahoe_solid",
                    "top_k": 10,
                },
                timeout_s=timeout_s,
            )
            assert egfr_dn_st == "ok" and egfr_dn_res is not None, (
                f"EGFR down failed: {egfr_dn_err}"
            )
            egfr_dn_model = ScreeningResponse.model_validate(egfr_dn_res.structured_content)

            gpnmb_dn_basal = gpnmb_dn_model.target_basal_summaries
            has_softclamp_warning = any(
                "negative" in w.lower() or "soft-clamp" in w.lower() or "basal" in w.lower()
                for w in gpnmb_dn_model.warnings
            )
            checks["gpnmb_down_softclamp_guard"] = (
                len(gpnmb_dn_model.results) == 0
                and len(gpnmb_dn_basal) == 1
                and gpnmb_dn_basal[0].n_negative_lfc_rows == 0
                and has_softclamp_warning
                and gpnmb_dn_model.provenance.model_id == "google/cellgemma-e4b"
            )

            # simulate_perturbation -> Zero-GPU NullBackend clean rejection
            sim_res, sim_ms, sim_st, sim_err = await _call_tool_timed(
                client,
                "simulate_perturbation",
                {
                    "spec": {
                        "modality": "small_molecule",
                        "context_id": "tahoe_solid",
                        "decoder_name": "tahoe",
                        "drug_name": "ethanol-probe",
                        "smiles": "CCO",
                        "concentration_um": 0.5,
                    },
                    "n_repeats": 1,
                },
                timeout_s=timeout_s,
            )
            sim_msg = _make_excerpt(_extract_result_text(sim_res) if sim_res else (sim_err or ""))
            checks["simulate_null_backend_rejected"] = (
                sim_st == "tool_error"
                and sim_res is not None
                and bool(sim_res.is_error)
                and any(
                    tok in sim_msg.lower()
                    for tok in ("phenocel_remote_url", "inference-local", "backend", "gpu")
                )
            )

            # explain_match (offline)
            exp_res, exp_ms, exp_st, exp_err = await _call_tool_timed(
                client,
                "explain_match",
                {
                    "candidate_id": "sirolimus",
                    "gene_symbol": "MTOR",
                    "context_id": "k562_aligned",
                    "enrichment_provider": "enrichr",
                    "include_literature": True,
                },
                timeout_s=timeout_s,
            )
            assert exp_st == "ok" and exp_res is not None, f"explain_match failed: {exp_err}"
            exp_model = ExplainMatchResponse.model_validate(exp_res.structured_content)
            enr_status = (exp_model.enrichment or {}).get("status")
            lit_status = (exp_model.literature or {}).get("status")
            checks["explain_match_offline_status"] = (
                enr_status == "offline" and lit_status == "offline"
            )

            explain_json_text = exp_model.model_dump_json(indent=2) + "\n"
            with explain_json_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(explain_json_text.replace("\r\n", "\n"))

            # 5 MCP export_report calls
            export_specs: list[
                tuple[str, dict[str, Any], str, dict[str, Any] | None, bool, tuple[str, ...]]
            ] = [
                (
                    "mode_a_mtor_stdio.html",
                    mtor_res.structured_content,
                    "MTOR Phenocopy Report (stdio, offline explained)",
                    exp_res.structured_content,
                    True,
                    ("MTOR", "sirolimus", "offline"),
                ),
                (
                    "mode_b_aml_stdio.html",
                    aml_res.structured_content,
                    "AML GSE9476 Signature Reversal (stdio)",
                    None,
                    True,
                    ("k562_aligned",),
                ),
                (
                    "mode_b_melanoma_stdio.html",
                    mel_res.structured_content,
                    "Melanoma GSE3189 Signature Reversal (stdio)",
                    None,
                    True,
                    ("tahoe_solid",),
                ),
                (
                    "mode_c_gpnmb_up_stdio.html",
                    gpnmb_up_res.structured_content,
                    "GPNMB Up Modulation Report (stdio)",
                    None,
                    True,
                    ("GPNMB", "tahoe_solid"),
                ),
                (
                    "mode_c_gpnmb_down_softclamp_stdio.html",
                    gpnmb_dn_res.structured_content,
                    "GPNMB Down Soft-Clamp Guard Report (stdio)",
                    None,
                    False,
                    ("GPNMB", "tahoe_solid", "google/cellgemma-e4b"),
                ),
            ]
            for filename, payload_dict, title, expl_dict, req_sdb, exp_subs in export_specs:
                out_file = reports_dir / filename
                call_args: dict[str, Any] = {
                    "payload": payload_dict,
                    "output_path": str(out_file),
                    "title": title,
                }
                if expl_dict is not None:
                    call_args["explanation"] = expl_dict
                ex_res, ex_ms, ex_st, ex_err = await _call_tool_timed(
                    client,
                    "export_report",
                    call_args,
                    timeout_s=timeout_s,
                )
                assert ex_st == "ok" and ex_res is not None, f"export {filename} failed: {ex_err}"
                ex_model = ExportReportResponse.model_validate(ex_res.structured_content)
                exports[filename] = _export_response_summary(ex_model, ex_ms)
                audit = audit_html_report(
                    out_file,
                    require_stringdb=req_sdb,
                    expected_substrings=exp_subs,
                )
                if filename == "mode_c_gpnmb_down_softclamp_stdio.html":
                    raw_txt = out_file.read_text(encoding="utf-8").lower()
                    if (
                        "soft-clamp" not in raw_txt
                        and "no negative" not in raw_txt
                        and "basal" not in raw_txt
                    ):
                        audit["passed"] = False
                        audit["failures"].append("Missing soft-clamp / basal warning text in HTML")
                html_audits[filename] = audit

    checks["all_stdio_html_audits_passed"] = all(a["passed"] for a in html_audits.values())
    surface = {
        "transport": "stdio",
        "offline": True,
        "tools": tool_names,
        "static_resources": static_uris,
        "resource_templates": template_uris,
        "catalog_summary": catalog_summary,
        "queries": {
            "mode_a_mtor": _summarize_screening(mtor_model, latency_ms=mtor_ms),
            "mode_a_abl1": _summarize_screening(abl1_model, latency_ms=abl1_ms),
            "mode_b_aml_gse9476": {
                "cohort_id": "aml",
                "geo_id": aml.get("geo_id"),
                "n_up_genes": len(aml_up),
                "n_down_genes": len(aml_down),
                **_summarize_screening(aml_model, latency_ms=aml_ms),
            },
            "mode_b_melanoma_gse3189": {
                "cohort_id": "melanoma",
                "geo_id": melanoma.get("geo_id"),
                "n_up_genes": len(mel_up),
                "n_down_genes": len(mel_down),
                **_summarize_screening(mel_model, latency_ms=mel_ms),
            },
            "mode_c_gpnmb_up": _summarize_screening(gpnmb_up_model, latency_ms=gpnmb_up_ms),
            "mode_c_gpnmb_down": _summarize_screening(gpnmb_dn_model, latency_ms=gpnmb_dn_ms),
            "mode_c_egfr_down": _summarize_screening(egfr_dn_model, latency_ms=egfr_dn_ms),
        },
        "simulate_perturbation_null_backend": {
            "status": sim_st,
            "is_error": bool(sim_res.is_error) if sim_res is not None else False,
            "latency_ms": round(sim_ms, 2),
            "message_excerpt": sim_msg,
        },
        "explain_match_offline": {
            "candidate_id": "sirolimus",
            "gene_symbol": "MTOR",
            "context_id": "k562_aligned",
            "latency_ms": round(exp_ms, 2),
            "enrichment_status": enr_status,
            "literature_status": lit_status,
            "n_leading_edge_up": len(exp_model.leading_edge_up),
            "n_leading_edge_down": len(exp_model.leading_edge_down),
            "inchikey": exp_model.broad_hub_metadata.get("inchikey"),
            "saved_json": _portable_path_str(explain_json_path),
        },
        "exports": exports,
        "html_audits": html_audits,
        "checks": checks,
        "passed": all(checks.values()),
    }
    return surface, explain_json_path


# ---------------------------------------------------------------------------
# Surface 2: Real streamable-http TCP subprocess (--offline)
# ---------------------------------------------------------------------------


async def run_streamable_http_offline_surface(
    *,
    index_root: Path,
    cohorts: Mapping[str, Mapping[str, Any]],
    reports_dir: Path,
    timeout_s: float,
) -> dict[str, Any]:
    """Run Surface 2 against a real TCP ``streamable-http`` subprocess."""
    fastmcp_mod, _, http_cls = _import_fastmcp_transports()
    reports_dir.mkdir(parents=True, exist_ok=True)
    port = _find_free_port()
    url = f"http://127.0.0.1:{port}/mcp"

    melanoma = cohorts["melanoma"]
    mel_up = _ordered_gene_list(melanoma["up_genes"])
    mel_down = _ordered_gene_list(melanoma["down_genes"])

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "phenocel.mcp.server",
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--path",
            "/mcp",
            "--index-root",
            str(index_root),
            "--offline",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    checks: dict[str, bool] = {}
    try:
        _wait_for_tcp_port("127.0.0.1", port, proc, timeout_s=20.0, poll_interval_s=0.15)
        transport = http_cls(url=url)
        async with fastmcp_mod.Client(transport) as client:
            tools = await asyncio.wait_for(client.list_tools(), timeout=timeout_s)
            tool_names = [t.name for t in tools]
            checks["tools_count_6"] = set(tool_names) == set(EXPECTED_PHENOCEL_TOOLS) and (
                len(tool_names) == 6
            )
            checks["tools_schemas_present"] = all(
                t.input_schema is not None and t.output_schema is not None for t in tools
            )

            tahoe_meta_raw = (
                await asyncio.wait_for(
                    client.read_resource("phenocel://contexts/tahoe_solid/metadata"),
                    timeout=timeout_s,
                )
            )[0].text
            tahoe_meta = json.loads(tahoe_meta_raw)
            checks["tahoe_metadata_valid"] = (
                tahoe_meta.get("context_id") == "tahoe_solid"
                and tahoe_meta.get("research_use_only_notice") == RESEARCH_USE_ONLY_NOTICE
            )

            mtor_res, mtor_ms, mtor_st, mtor_err = await _call_tool_timed(
                client,
                "search_phenocopies",
                {"gene_symbol": "MTOR", "context_id": "k562_aligned", "top_k": 5},
                timeout_s=timeout_s,
            )
            assert mtor_st == "ok" and mtor_res is not None, f"HTTP MTOR failed: {mtor_err}"
            mtor_model = ScreeningResponse.model_validate(mtor_res.structured_content)

            mel_res, mel_ms, mel_st, mel_err = await _call_tool_timed(
                client,
                "reverse_disease_signature",
                {
                    "up_genes": mel_up,
                    "down_genes": mel_down,
                    "context_id": "tahoe_solid",
                    "exclude_high_toxicity": True,
                    "top_k": 10,
                },
                timeout_s=timeout_s,
            )
            assert mel_st == "ok" and mel_res is not None, f"HTTP Melanoma failed: {mel_err}"
            mel_model = ScreeningResponse.model_validate(mel_res.structured_content)

            egfr_res, egfr_ms, egfr_st, egfr_err = await _call_tool_timed(
                client,
                "find_target_modulators",
                {
                    "target_genes": ["EGFR"],
                    "direction": "down",
                    "context_id": "tahoe_solid",
                    "top_k": 10,
                },
                timeout_s=timeout_s,
            )
            assert egfr_st == "ok" and egfr_res is not None, f"HTTP EGFR down failed: {egfr_err}"
            egfr_model = ScreeningResponse.model_validate(egfr_res.structured_content)

            gpnmb_dn_res, gpnmb_dn_ms, gpnmb_dn_st, gpnmb_dn_err = await _call_tool_timed(
                client,
                "find_target_modulators",
                {
                    "target_genes": ["GPNMB"],
                    "direction": "down",
                    "context_id": "tahoe_solid",
                    "top_k": 5,
                },
                timeout_s=timeout_s,
            )
            assert gpnmb_dn_st == "ok" and gpnmb_dn_res is not None, (
                f"HTTP GPNMB down failed: {gpnmb_dn_err}"
            )
            gpnmb_dn_model = ScreeningResponse.model_validate(gpnmb_dn_res.structured_content)

            exp_res, exp_ms, exp_st, exp_err = await _call_tool_timed(
                client,
                "explain_match",
                {
                    "candidate_id": "sirolimus",
                    "gene_symbol": "MTOR",
                    "context_id": "k562_aligned",
                    "enrichment_provider": "enrichr",
                    "include_literature": True,
                },
                timeout_s=timeout_s,
            )
            assert exp_st == "ok" and exp_res is not None, f"HTTP explain_match failed: {exp_err}"
            exp_model = ExplainMatchResponse.model_validate(exp_res.structured_content)
            enr_status = (exp_model.enrichment or {}).get("status")
            lit_status = (exp_model.literature or {}).get("status")
            checks["explain_match_offline_status"] = (
                enr_status == "offline" and lit_status == "offline"
            )

            egfr_html = reports_dir / "mode_c_egfr_http.html"
            ex_res, ex_ms, ex_st, ex_err = await _call_tool_timed(
                client,
                "export_report",
                {
                    "payload": egfr_res.structured_content,
                    "output_path": str(egfr_html),
                    "title": "EGFR Down Modulation Report (streamable-http)",
                },
                timeout_s=timeout_s,
            )
            assert ex_st == "ok" and ex_res is not None, f"HTTP export failed: {ex_err}"
            ex_model = ExportReportResponse.model_validate(ex_res.structured_content)
            egfr_audit = audit_html_report(
                egfr_html,
                require_stringdb=True,
                expected_substrings=("EGFR", "tahoe_solid"),
            )
            checks["http_html_audit_passed"] = bool(egfr_audit["passed"])
    finally:
        _shutdown_process(proc)

    return {
        "transport": "streamable-http",
        "offline": True,
        "endpoint": f"http://127.0.0.1:{port}/mcp",
        "port_ephemeral": port,
        "tools": tool_names,
        "queries": {
            "mode_a_mtor": _summarize_screening(mtor_model, latency_ms=mtor_ms),
            "mode_b_melanoma_gse3189": {
                "cohort_id": "melanoma",
                "geo_id": melanoma.get("geo_id"),
                "n_up_genes": len(mel_up),
                "n_down_genes": len(mel_down),
                **_summarize_screening(mel_model, latency_ms=mel_ms),
            },
            "mode_c_egfr_down": _summarize_screening(egfr_model, latency_ms=egfr_ms),
            "mode_c_gpnmb_down": _summarize_screening(gpnmb_dn_model, latency_ms=gpnmb_dn_ms),
        },
        "explain_match_offline": {
            "candidate_id": "sirolimus",
            "gene_symbol": "MTOR",
            "context_id": "k562_aligned",
            "latency_ms": round(exp_ms, 2),
            "enrichment_status": enr_status,
            "literature_status": lit_status,
        },
        "exports": {
            "mode_c_egfr_http.html": _export_response_summary(ex_model, ex_ms),
        },
        "html_audits": {
            "mode_c_egfr_http.html": egfr_audit,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def compute_stdio_http_parity(
    stdio_surface: Mapping[str, Any],
    http_surface: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare deterministic query results between ``stdio`` and ``streamable-http``."""
    keys = (
        "mode_a_mtor",
        "mode_b_melanoma_gse3189",
        "mode_c_egfr_down",
        "mode_c_gpnmb_down",
    )
    comparisons: dict[str, dict[str, Any]] = {}
    for key in keys:
        sq = stdio_surface["queries"][key]
        hq = http_surface["queries"][key]
        exact = (
            sq["n_results"] == hq["n_results"]
            and sq["top1_perturbation_id"] == hq["top1_perturbation_id"]
            and sq["top1_name"] == hq["top1_name"]
            and sq["top1_tau_score"] == hq["top1_tau_score"]
        )
        comparisons[key] = {
            "stdio_n_results": sq["n_results"],
            "http_n_results": hq["n_results"],
            "stdio_top1_perturbation_id": sq["top1_perturbation_id"],
            "http_top1_perturbation_id": hq["top1_perturbation_id"],
            "stdio_top1_name": sq["top1_name"],
            "http_top1_name": hq["top1_name"],
            "stdio_top1_tau_score": sq["top1_tau_score"],
            "http_top1_tau_score": hq["top1_tau_score"],
            "exact_match": exact,
        }
    return {
        "comparisons": comparisons,
        "all_exact_match": all(c["exact_match"] for c in comparisons.values()),
    }


# ---------------------------------------------------------------------------
# Surface 3: CLI cross-check
# ---------------------------------------------------------------------------


def run_cli_crosscheck(
    *,
    index_root: Path,
    reports_dir: Path,
    explain_json_path: Path,
) -> dict[str, Any]:
    """Run ``phenocel search`` + ``phenocel export-report --explanation`` cross-check."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    cli_input_json = reports_dir / "mtor_cli_input.json"
    cli_html = reports_dir / "mode_a_mtor_cli.html"

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"

    t0 = time.perf_counter()
    proc_search = subprocess.run(
        [
            sys.executable,
            "-m",
            "phenocel.cli",
            "search",
            "--gene",
            "MTOR",
            "--context",
            "k562_aligned",
            "--top-k",
            "5",
            "--index-root",
            str(index_root),
            "--offline",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    search_ms = (time.perf_counter() - t0) * 1000.0
    search_ok = proc_search.returncode == 0
    if search_ok:
        search_model = ScreeningResponse.model_validate_json(proc_search.stdout)
        with cli_input_json.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(proc_search.stdout.replace("\r\n", "\n"))
    else:
        search_model = None

    t1 = time.perf_counter()
    proc_export = subprocess.run(
        [
            sys.executable,
            "-m",
            "phenocel.cli",
            "export-report",
            "--input",
            str(cli_input_json),
            "--explanation",
            str(explain_json_path),
            "--output",
            str(cli_html),
            "--title",
            "MTOR CLI Phenocopy Report",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    export_ms = (time.perf_counter() - t1) * 1000.0
    export_ok = proc_export.returncode == 0
    export_summary: dict[str, Any] | None = None
    if export_ok:
        exported = ExportReportResponse.model_validate_json(proc_export.stdout)
        export_summary = _export_response_summary(exported, export_ms)

    audit = audit_html_report(
        cli_html,
        require_stringdb=True,
        expected_substrings=("MTOR CLI Phenocopy Report", "MTOR", "sirolimus", "offline"),
    )

    return {
        "search_exit_code": proc_search.returncode,
        "search_latency_ms": round(search_ms, 2),
        "search_top1_name": (
            search_model.results[0].name if search_model and search_model.results else None
        ),
        "search_stderr_excerpt": _make_excerpt(proc_search.stderr, max_len=300),
        "export_exit_code": proc_export.returncode,
        "export_latency_ms": round(export_ms, 2),
        "export_summary": export_summary,
        "export_stderr_excerpt": _make_excerpt(proc_export.stderr, max_len=300),
        "input_json": _portable_path_str(cli_input_json),
        "explanation_json": _portable_path_str(explain_json_path),
        "html_audit": audit,
        "passed": search_ok and export_ok and bool(audit["passed"]),
    }


# ---------------------------------------------------------------------------
# Surface 4: Live Multi-MCP Composable Session (PhenoCel + BioMCP)
# ---------------------------------------------------------------------------


async def run_live_biomcp_session(
    *,
    index_root: Path,
    cohorts: Mapping[str, Mapping[str, Any]],
    reports_dir: Path,
    timeout_s: float,
) -> dict[str, Any]:
    """Run concurrent online ``phenocel-mcp`` + ``biomcp-python==0.7.3`` 11-step transcript."""
    fastmcp_mod, stdio_cls, _ = _import_fastmcp_transports()
    reports_dir.mkdir(parents=True, exist_ok=True)
    phenocel_err_log = reports_dir / "phenocel_online_stderr.log"
    biomcp_err_log = reports_dir / "biomcp_stderr.log"

    melanoma = cohorts["melanoma"]
    mel_up = _ordered_gene_list(melanoma["up_genes"])
    mel_down = _ordered_gene_list(melanoma["down_genes"])

    steps: list[dict[str, Any]] = []
    handoffs: dict[str, Any] = {}
    phenocel_tools: list[str] = []
    biomcp_tools: list[str] = []
    biomcp_resources: list[str] = []
    live_html_audit: dict[str, Any] | None = None
    session_error: str | None = None

    with (
        phenocel_err_log.open("w", encoding="utf-8", newline="\n") as pc_err_fh,
        biomcp_err_log.open("w", encoding="utf-8", newline="\n") as bio_err_fh,
    ):
        pc_transport = stdio_cls(
            command=sys.executable,
            args=[
                "-m",
                "phenocel.mcp.server",
                "--transport",
                "stdio",
                "--index-root",
                str(index_root),
            ],
            log_file=pc_err_fh,
        )
        bio_transport = stdio_cls(
            command="uvx",
            args=["--from", BIOMCP_PACKAGE_PIN, "biomcp", "run"],
            log_file=bio_err_fh,
        )

        try:
            async with (
                fastmcp_mod.Client(pc_transport) as pc_client,
                fastmcp_mod.Client(bio_transport) as bio_client,
            ):
                pc_tool_objs = await asyncio.wait_for(pc_client.list_tools(), timeout=timeout_s)
                bio_tool_objs = await asyncio.wait_for(bio_client.list_tools(), timeout=timeout_s)
                bio_res_objs = await asyncio.wait_for(
                    bio_client.list_resources(), timeout=timeout_s
                )

                phenocel_tools = [t.name for t in pc_tool_objs]
                biomcp_tools = [t.name for t in bio_tool_objs]
                biomcp_resources = [str(r.uri) for r in bio_res_objs]

                # Step 1: phenocel:search_phenocopies (MTOR)
                s1_args: dict[str, Any] = {
                    "gene_symbol": "MTOR",
                    "context_id": "k562_aligned",
                    "exclude_high_toxicity": True,
                    "top_k": 5,
                }
                s1_res, s1_ms, s1_st, s1_err = await _call_tool_timed(
                    pc_client, "search_phenocopies", s1_args, timeout_s=timeout_s
                )
                s1_model = (
                    ScreeningResponse.model_validate(s1_res.structured_content)
                    if s1_st == "ok" and s1_res is not None
                    else None
                )
                top_mode_a_name = (
                    s1_model.results[0].name if s1_model and s1_model.results else "sirolimus"
                )
                top_mode_a_inchikey = (
                    s1_model.candidate_diagnostics[0].inchikey
                    if s1_model and s1_model.candidate_diagnostics
                    else None
                )
                steps.append(
                    {
                        "step": 1,
                        "server": "phenocel",
                        "tool": "search_phenocopies",
                        "arguments": s1_args,
                        "status": s1_st,
                        "latency_ms": round(s1_ms, 2),
                        "error": s1_err,
                        "summary": {
                            "n_results": len(s1_model.results) if s1_model else 0,
                            "top1_name": top_mode_a_name,
                            "top1_tau_score": (
                                round(float(s1_model.results[0].tau_score), 4)
                                if s1_model and s1_model.results
                                else None
                            ),
                            "top1_inchikey": top_mode_a_inchikey,
                        },
                        "response_excerpt": _make_excerpt(
                            _extract_result_text(s1_res) if s1_res else (s1_err or "")
                        ),
                    }
                )

                # Step 2: phenocel:explain_match (sirolimus vs MTOR, live Enrichr + Europe PMC)
                s2_args: dict[str, Any] = {
                    "candidate_id": "sirolimus",
                    "gene_symbol": "MTOR",
                    "context_id": "k562_aligned",
                    "enrichment_provider": "enrichr",
                    "include_literature": True,
                    "literature_page_size": 3,
                }
                s2_res, s2_ms, s2_st, s2_err = await _call_tool_timed(
                    pc_client, "explain_match", s2_args, timeout_s=timeout_s
                )
                s2_payload = (
                    s2_res.structured_content if s2_st == "ok" and s2_res is not None else None
                )
                s2_model = (
                    ExplainMatchResponse.model_validate(s2_payload)
                    if s2_payload is not None
                    else None
                )
                if top_mode_a_inchikey is None and s2_model is not None:
                    top_mode_a_inchikey = s2_model.broad_hub_metadata.get("inchikey")
                first_med_pmid = _first_med_pmid(s2_payload)
                steps.append(
                    {
                        "step": 2,
                        "server": "phenocel",
                        "tool": "explain_match",
                        "arguments": s2_args,
                        "status": s2_st,
                        "latency_ms": round(s2_ms, 2),
                        "error": s2_err,
                        "summary": {
                            "enrichment_status": (
                                (s2_model.enrichment or {}).get("status") if s2_model else None
                            ),
                            "enrichment_n_terms": (
                                len((s2_model.enrichment or {}).get("terms") or ())
                                if s2_model
                                else 0
                            ),
                            "literature_status": (
                                (s2_model.literature or {}).get("status") if s2_model else None
                            ),
                            "literature_n_hits": (
                                len((s2_model.literature or {}).get("hits") or ())
                                if s2_model
                                else 0
                            ),
                            "first_med_pmid": first_med_pmid,
                            "inchikey": (
                                s2_model.broad_hub_metadata.get("inchikey") if s2_model else None
                            ),
                        },
                        "response_excerpt": _make_excerpt(
                            _extract_result_text(s2_res) if s2_res else (s2_err or "")
                        ),
                    }
                )

                # Step 3: phenocel:reverse_disease_signature (melanoma GSE3189, clinical filtered)
                s3_call_args: dict[str, Any] = {
                    "up_genes": mel_up,
                    "down_genes": mel_down,
                    "context_id": "tahoe_solid",
                    "exclude_high_toxicity": True,
                    "max_promiscuity": 0.15,
                    "clinical_phases": ["Launched", "Phase 3"],
                    "top_k": 5,
                }
                s3_recorded_args: dict[str, Any] = {
                    "cohort_id": "melanoma",
                    "geo_id": melanoma.get("geo_id"),
                    "up_genes_count": len(mel_up),
                    "up_genes_sample": mel_up[:5],
                    "down_genes_count": len(mel_down),
                    "down_genes_sample": mel_down[:5],
                    "context_id": "tahoe_solid",
                    "exclude_high_toxicity": True,
                    "max_promiscuity": 0.15,
                    "clinical_phases": ["Launched", "Phase 3"],
                    "top_k": 5,
                }
                s3_res, s3_ms, s3_st, s3_err = await _call_tool_timed(
                    pc_client, "reverse_disease_signature", s3_call_args, timeout_s=timeout_s
                )
                s3_model = (
                    ScreeningResponse.model_validate(s3_res.structured_content)
                    if s3_st == "ok" and s3_res is not None
                    else None
                )
                top_mode_b_name = (
                    s3_model.results[0].name
                    if s3_model and s3_model.results
                    else top_mode_a_name
                )
                steps.append(
                    {
                        "step": 3,
                        "server": "phenocel",
                        "tool": "reverse_disease_signature",
                        "arguments": s3_recorded_args,
                        "status": s3_st,
                        "latency_ms": round(s3_ms, 2),
                        "error": s3_err,
                        "summary": {
                            "n_results": len(s3_model.results) if s3_model else 0,
                            "top1_name": (
                                s3_model.results[0].name
                                if s3_model and s3_model.results
                                else None
                            ),
                            "top1_tau_score": (
                                round(float(s3_model.results[0].tau_score), 4)
                                if s3_model and s3_model.results
                                else None
                            ),
                            "top1_clinical_phase": (
                                s3_model.results[0].clinical_phase
                                if s3_model and s3_model.results
                                else None
                            ),
                        },
                        "response_excerpt": _make_excerpt(
                            _extract_result_text(s3_res) if s3_res else (s3_err or "")
                        ),
                    }
                )

                # Step 4: phenocel:find_target_modulators (GPNMB up)
                s4_args: dict[str, Any] = {
                    "target_genes": ["GPNMB"],
                    "direction": "up",
                    "context_id": "tahoe_solid",
                    "exclude_high_toxicity": True,
                    "top_k": 5,
                }
                s4_res, s4_ms, s4_st, s4_err = await _call_tool_timed(
                    pc_client, "find_target_modulators", s4_args, timeout_s=timeout_s
                )
                s4_model = (
                    ScreeningResponse.model_validate(s4_res.structured_content)
                    if s4_st == "ok" and s4_res is not None
                    else None
                )
                top_mode_c_name = (
                    s4_model.results[0].name
                    if s4_model and s4_model.results
                    else top_mode_a_name
                )
                steps.append(
                    {
                        "step": 4,
                        "server": "phenocel",
                        "tool": "find_target_modulators",
                        "arguments": s4_args,
                        "status": s4_st,
                        "latency_ms": round(s4_ms, 2),
                        "error": s4_err,
                        "summary": {
                            "n_results": len(s4_model.results) if s4_model else 0,
                            "top1_name": (
                                s4_model.results[0].name
                                if s4_model and s4_model.results
                                else None
                            ),
                            "top1_tau_score": (
                                round(float(s4_model.results[0].tau_score), 4)
                                if s4_model and s4_model.results
                                else None
                            ),
                            "top1_specificity": (
                                round(float(s4_model.results[0].target_specificity_score), 4)
                                if s4_model
                                and s4_model.results
                                and s4_model.results[0].target_specificity_score is not None
                                else None
                            ),
                        },
                        "response_excerpt": _make_excerpt(
                            _extract_result_text(s4_res) if s4_res else (s4_err or "")
                        ),
                    }
                )

                # Step 5: biomcp:think (mandatory prerequisite)
                s5_args: dict[str, Any] = {
                    "thought": (
                        f"Cross-validate PhenoCel v0.1 hits in BioMCP: "
                        f"Mode A MTOR phenocopy top-1={top_mode_a_name}, "
                        f"Mode B melanoma GSE3189 top-1={top_mode_b_name}, "
                        f"Mode C GPNMB up top-1={top_mode_c_name}."
                    ),
                    "thoughtNumber": 1,
                    "totalThoughts": 1,
                    "nextThoughtNeeded": False,
                }
                s5_res, s5_ms, s5_st, s5_err = await _call_tool_timed(
                    bio_client, "think", s5_args, timeout_s=timeout_s
                )
                steps.append(
                    {
                        "step": 5,
                        "server": "biomcp",
                        "tool": "think",
                        "arguments": s5_args,
                        "status": s5_st,
                        "latency_ms": round(s5_ms, 2),
                        "error": s5_err,
                        "response_excerpt": _make_excerpt(
                            _extract_result_text(s5_res) if s5_res else (s5_err or "")
                        ),
                    }
                )

                # Step 6: biomcp:gene_getter (MTOR)
                s6_args: dict[str, Any] = {"gene_id_or_symbol": "MTOR"}
                s6_res, s6_ms, s6_st, s6_err = await _call_tool_timed(
                    bio_client, "gene_getter", s6_args, timeout_s=timeout_s
                )
                s6_text = _extract_result_text(s6_res) if s6_res else (s6_err or "")
                steps.append(
                    {
                        "step": 6,
                        "server": "biomcp",
                        "tool": "gene_getter",
                        "arguments": s6_args,
                        "status": s6_st,
                        "latency_ms": round(s6_ms, 2),
                        "error": s6_err,
                        "summary": {"hgnc_mtor_in_response": "MTOR" in s6_text},
                        "response_excerpt": _make_excerpt(s6_text),
                    }
                )

                # Step 7: biomcp:drug_getter (top Mode A name + InChIKey verification)
                s7_args: dict[str, Any] = {"drug_id_or_name": top_mode_a_name}
                s7_res, s7_ms, s7_st, s7_err = await _call_tool_timed(
                    bio_client, "drug_getter", s7_args, timeout_s=timeout_s
                )
                s7_text = _extract_result_text(s7_res) if s7_res else (s7_err or "")
                inchikey_verified = bool(
                    top_mode_a_inchikey and top_mode_a_inchikey.upper() in s7_text.upper()
                )
                inchikey_connectivity_verified = bool(
                    top_mode_a_inchikey
                    and top_mode_a_inchikey.split("-", 1)[0].upper() in s7_text.upper()
                )
                steps.append(
                    {
                        "step": 7,
                        "server": "biomcp",
                        "tool": "drug_getter",
                        "arguments": s7_args,
                        "status": s7_st,
                        "latency_ms": round(s7_ms, 2),
                        "error": s7_err,
                        "summary": {
                            "phenocel_inchikey": top_mode_a_inchikey,
                            "inchikey_verified_in_response": inchikey_verified,
                            "inchikey_first_block_verified": inchikey_connectivity_verified,
                        },
                        "response_excerpt": _make_excerpt(s7_text),
                    }
                )

                # Step 8: biomcp:trial_searcher (melanoma + top Mode B, complementary if 0 NCT)
                s8_args: dict[str, Any] = {
                    "conditions": ["melanoma"],
                    "interventions": [top_mode_b_name],
                    "page_size": 3,
                }
                s8_res, s8_ms, s8_st, s8_err = await _call_tool_timed(
                    bio_client, "trial_searcher", s8_args, timeout_s=timeout_s
                )
                s8_text = _extract_result_text(s8_res) if s8_res else (s8_err or "")
                s8_ncts = sorted(set(_NCT_ID_RE.findall(s8_text)))
                complementary_trial: dict[str, Any] | None = None
                if not s8_ncts:
                    comp_args: dict[str, Any] = {
                        "conditions": ["leukemia"],
                        "interventions": [top_mode_a_name],
                        "page_size": 3,
                    }
                    c_res, c_ms, c_st, c_err = await _call_tool_timed(
                        bio_client, "trial_searcher", comp_args, timeout_s=timeout_s
                    )
                    c_text = _extract_result_text(c_res) if c_res else (c_err or "")
                    c_ncts = sorted(set(_NCT_ID_RE.findall(c_text)))
                    complementary_trial = {
                        "tool": "trial_searcher",
                        "arguments": comp_args,
                        "status": c_st,
                        "latency_ms": round(c_ms, 2),
                        "error": c_err,
                        "nct_ids": c_ncts,
                        "response_excerpt": _make_excerpt(c_text),
                    }
                steps.append(
                    {
                        "step": 8,
                        "server": "biomcp",
                        "tool": "trial_searcher",
                        "arguments": s8_args,
                        "status": s8_st,
                        "latency_ms": round(s8_ms, 2),
                        "error": s8_err,
                        "summary": {
                            "nct_ids": s8_ncts,
                            "complementary_triggered": complementary_trial is not None,
                        },
                        "complementary_query": complementary_trial,
                        "response_excerpt": _make_excerpt(s8_text),
                    }
                )

                # Step 9: biomcp:openfda_approval_searcher (top Mode C drug)
                s9_args: dict[str, Any] = {"drug": top_mode_c_name, "limit": 3}
                s9_res, s9_ms, s9_st, s9_err = await _call_tool_timed(
                    bio_client, "openfda_approval_searcher", s9_args, timeout_s=timeout_s
                )
                s9_text = _extract_result_text(s9_res) if s9_res else (s9_err or "")
                steps.append(
                    {
                        "step": 9,
                        "server": "biomcp",
                        "tool": "openfda_approval_searcher",
                        "arguments": s9_args,
                        "status": s9_st,
                        "latency_ms": round(s9_ms, 2),
                        "error": s9_err,
                        "response_excerpt": _make_excerpt(s9_text),
                    }
                )

                # Step 10: biomcp:article_getter(pmid) or fallback article_searcher
                if first_med_pmid is not None:
                    s10_tool = "article_getter"
                    s10_args: dict[str, Any] = {"pmid": first_med_pmid}
                    s10_path = "article_getter_from_phenocel_med_pmid"
                else:
                    s10_tool = "article_searcher"
                    s10_args = {
                        "chemicals": [top_mode_a_name],
                        "genes": ["MTOR"],
                        "page_size": 2,
                    }
                    s10_path = "article_searcher_fallback"
                s10_res, s10_ms, s10_st, s10_err = await _call_tool_timed(
                    bio_client, s10_tool, s10_args, timeout_s=timeout_s
                )
                s10_text = _extract_result_text(s10_res) if s10_res else (s10_err or "")
                steps.append(
                    {
                        "step": 10,
                        "server": "biomcp",
                        "tool": s10_tool,
                        "arguments": s10_args,
                        "path_taken": s10_path,
                        "status": s10_st,
                        "latency_ms": round(s10_ms, 2),
                        "error": s10_err,
                        "summary": {
                            "handoff_pmid": first_med_pmid,
                            "pmid_confirmed_in_response": bool(
                                first_med_pmid and first_med_pmid in s10_text
                            ),
                        },
                        "response_excerpt": _make_excerpt(s10_text),
                    }
                )

                # Step 11: phenocel:export_report (live explained MTOR dossier)
                live_html = reports_dir / "mode_a_mtor_live_explained.html"
                s11_recorded_args = {
                    "output_path": _portable_path_str(live_html),
                    "title": "MTOR Live Explained Phenocopy Report (PhenoCel + BioMCP)",
                    "has_explanation": s2_payload is not None,
                }
                if s1_res is not None and s1_res.structured_content is not None:
                    s11_call_args: dict[str, Any] = {
                        "payload": s1_res.structured_content,
                        "output_path": str(live_html),
                        "title": s11_recorded_args["title"],
                    }
                    if s2_payload is not None:
                        s11_call_args["explanation"] = s2_payload
                    s11_res, s11_ms, s11_st, s11_err = await _call_tool_timed(
                        pc_client, "export_report", s11_call_args, timeout_s=timeout_s
                    )
                    if s11_st == "ok" and s11_res is not None:
                        s11_model = ExportReportResponse.model_validate(s11_res.structured_content)
                        live_html_audit = audit_html_report(
                            live_html,
                            require_stringdb=True,
                            expected_substrings=("MTOR", "sirolimus"),
                        )
                        s11_summary = _export_response_summary(s11_model, s11_ms)
                    else:
                        s11_summary = None
                    steps.append(
                        {
                            "step": 11,
                            "server": "phenocel",
                            "tool": "export_report",
                            "arguments": s11_recorded_args,
                            "status": s11_st,
                            "latency_ms": round(s11_ms, 2),
                            "error": s11_err,
                            "summary": s11_summary,
                            "html_audit": live_html_audit,
                            "response_excerpt": _make_excerpt(
                                _extract_result_text(s11_res) if s11_res else (s11_err or "")
                            ),
                        }
                    )
                else:
                    steps.append(
                        {
                            "step": 11,
                            "server": "phenocel",
                            "tool": "export_report",
                            "arguments": s11_recorded_args,
                            "status": "skipped",
                            "latency_ms": 0.0,
                            "error": "Skipped because step 1 search_phenocopies failed",
                            "summary": None,
                            "html_audit": None,
                            "response_excerpt": "",
                        }
                    )

                handoffs = {
                    "mode_a_gene_hgnc": "MTOR",
                    "mode_a_top1_name": top_mode_a_name,
                    "mode_a_top1_inchikey": top_mode_a_inchikey,
                    "inchikey_verified_in_biomcp_drug_getter": inchikey_verified,
                    "inchikey_first_block_verified": inchikey_connectivity_verified,
                    "mode_b_melanoma_top1_name": top_mode_b_name,
                    "mode_b_melanoma_nct_ids": s8_ncts,
                    "complementary_leukemia_nct_ids": (
                        complementary_trial["nct_ids"] if complementary_trial else None
                    ),
                    "mode_c_gpnmb_up_top1_name": top_mode_c_name,
                    "explain_match_first_med_pmid": first_med_pmid,
                    "step10_path_taken": s10_path,
                }
        except Exception as exc:
            session_error = _make_excerpt(f"{type(exc).__name__}: {exc}", max_len=400)

    biomcp_stderr_text = (
        biomcp_err_log.read_text(encoding="utf-8", errors="replace")
        if biomcp_err_log.is_file()
        else ""
    )
    saw_server_discover = "server/discover" in biomcp_stderr_text
    interop_note = (
        "Observed expected harmless Pydantic stderr warning on fastmcp>=4 "
        "server/discover probe; biomcp-python==0.7.3 continued cleanly."
        if saw_server_discover
        else "No server/discover stderr warning detected in biomcp stderr log."
    )

    phenocel_step_statuses = [s["status"] for s in steps if s["server"] == "phenocel"]
    biomcp_step_statuses = [s["status"] for s in steps if s["server"] == "biomcp"]
    return {
        "skipped": False,
        "biomcp_package": BIOMCP_PACKAGE_PIN,
        "launch_command": ["uvx", "--from", BIOMCP_PACKAGE_PIN, "biomcp", "run"],
        "phenocel_tools_count": len(phenocel_tools),
        "phenocel_tools": phenocel_tools,
        "biomcp_tools_count": len(biomcp_tools),
        "biomcp_tools": biomcp_tools,
        "biomcp_resources_count": len(biomcp_resources),
        "biomcp_resources": biomcp_resources,
        "biomcp_stderr_log": _portable_path_str(biomcp_err_log),
        "saw_server_discover_warning": saw_server_discover,
        "protocol_interop_note": interop_note,
        "session_error": session_error,
        "handoffs": handoffs,
        "steps": steps,
        "live_html_audit": live_html_audit,
        "phenocel_steps_ok": bool(phenocel_step_statuses)
        and all(st == "ok" for st in phenocel_step_statuses),
        "biomcp_steps_ok_count": sum(1 for st in biomcp_step_statuses if st == "ok"),
        "biomcp_steps_total": len(biomcp_step_statuses),
        "all_steps_ok": session_error is None
        and len(steps) == 11
        and all(s["status"] == "ok" for s in steps)
        and bool(live_html_audit and live_html_audit["passed"]),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible Zero-PyTorch S4B MCP + BioMCP E2E validator."
    )
    parser.add_argument(
        "--index-root",
        type=Path,
        default=DEFAULT_INDEX_ROOT,
        help="Path to local PhenoCel index root (default: .cache/indices).",
    )
    parser.add_argument(
        "--cohorts-file",
        type=Path,
        default=DEFAULT_COHORTS_FILE,
        help="Path to S3C Mode B cohorts JSON.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for ephemeral HTML/log artifacts (default: .cache/s4b/reports).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination JSON report path (default: benchmarks/s4b_mcp_biomcp_e2e.json).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="Per-tool-call timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--skip-biomcp",
        action="store_true",
        default=False,
        help="Skip live concurrent PhenoCel (online) + BioMCP session.",
    )
    return parser


async def run_all(args: argparse.Namespace) -> dict[str, Any]:
    cohorts = _load_cohorts(args.cohorts_file)

    stdio_surface, explain_json_path = await run_stdio_offline_surface(
        index_root=args.index_root,
        cohorts=cohorts,
        reports_dir=args.reports_dir,
        timeout_s=args.timeout_s,
    )
    http_surface = await run_streamable_http_offline_surface(
        index_root=args.index_root,
        cohorts=cohorts,
        reports_dir=args.reports_dir,
        timeout_s=args.timeout_s,
    )
    parity = compute_stdio_http_parity(stdio_surface, http_surface)
    cli_crosscheck = run_cli_crosscheck(
        index_root=args.index_root,
        reports_dir=args.reports_dir,
        explain_json_path=explain_json_path,
    )

    if args.skip_biomcp:
        live_biomcp: dict[str, Any] = {
            "skipped": True,
            "biomcp_package": BIOMCP_PACKAGE_PIN,
            "reason": "--skip-biomcp flag supplied",
        }
    else:
        live_biomcp = await run_live_biomcp_session(
            index_root=args.index_root,
            cohorts=cohorts,
            reports_dir=args.reports_dir,
            timeout_s=args.timeout_s,
        )

    all_html_audits: dict[str, dict[str, Any]] = {
        **stdio_surface["html_audits"],
        **http_surface["html_audits"],
        "mode_a_mtor_cli.html": cli_crosscheck["html_audit"],
    }
    if not live_biomcp.get("skipped") and live_biomcp.get("live_html_audit"):
        all_html_audits["mode_a_mtor_live_explained.html"] = live_biomcp["live_html_audit"]

    all_core_passed = bool(
        stdio_surface["passed"]
        and http_surface["passed"]
        and parity["all_exact_match"]
        and cli_crosscheck["passed"]
        and all(a["passed"] for a in all_html_audits.values())
    )

    return {
        "schema_version": "s4b_mcp_biomcp_e2e.v1",
        "generated_utc": datetime.now(UTC).isoformat(),
        "gpu_cost_usd": 0.0,
        "torch_imported": "torch" in sys.modules,
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "phenocel": _pkg_version("phenocel"),
            "fastmcp": _pkg_version("fastmcp"),
            "mcp": _pkg_version("mcp"),
            "uvicorn": _pkg_version("uvicorn"),
            "starlette": _pkg_version("starlette"),
            "pydantic": _pkg_version("pydantic"),
            "biomcp_package": BIOMCP_PACKAGE_PIN,
        },
        "inputs": {
            "index_root": _portable_path_str(args.index_root),
            "cohorts_file": _portable_path_str(args.cohorts_file),
            "reports_dir": _portable_path_str(args.reports_dir),
            "timeout_s": float(args.timeout_s),
            "skip_biomcp": bool(args.skip_biomcp),
        },
        "surface_1_stdio_offline": stdio_surface,
        "surface_2_streamable_http_offline": http_surface,
        "stdio_vs_http_parity": parity,
        "cli_crosscheck": cli_crosscheck,
        "live_biomcp_session": live_biomcp,
        "html_audit_summary": {
            "total_reports": len(all_html_audits),
            "passed_reports": sum(1 for a in all_html_audits.values() if a["passed"]),
            "all_passed": all(a["passed"] for a in all_html_audits.values()),
            "reports": {
                name: {
                    "size_bytes": audit["size_bytes"],
                    "crlf_count": audit["crlf_count"],
                    "stringdb_link_count": audit["stringdb_link_count"],
                    "svg_count": audit["svg_count"],
                    "passed": audit["passed"],
                }
                for name, audit in all_html_audits.items()
            },
        },
        "all_core_passed": all_core_passed,
        "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    payload = asyncio.run(run_all(args))
    written = write_e2e_json(payload, args.output)
    print(f"Wrote E2E report: {_portable_path_str(written)}")
    print(f"  stdio_offline passed:           {payload['surface_1_stdio_offline']['passed']}")
    print(
        f"  streamable_http_offline passed: "
        f"{payload['surface_2_streamable_http_offline']['passed']}"
    )
    print(f"  stdio_vs_http all_exact_match:  {payload['stdio_vs_http_parity']['all_exact_match']}")
    print(f"  cli_crosscheck passed:          {payload['cli_crosscheck']['passed']}")
    hsum = payload["html_audit_summary"]
    print(
        f"  html_audits passed:             "
        f"{hsum['passed_reports']}/{hsum['total_reports']} (all={hsum['all_passed']})"
    )
    live = payload["live_biomcp_session"]
    if live.get("skipped"):
        print("  live_biomcp_session:            SKIPPED")
    else:
        print(
            f"  live_biomcp_session:            "
            f"biomcp_ok={live['biomcp_steps_ok_count']}/{live['biomcp_steps_total']} "
            f"phenocel_ok={live['phenocel_steps_ok']} all_ok={live['all_steps_ok']}"
        )
    print(f"  all_core_passed:                {payload['all_core_passed']}")
    return 0 if payload["all_core_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
