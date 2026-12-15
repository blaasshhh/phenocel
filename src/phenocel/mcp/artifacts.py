"""Bounded session artifact store and hardened report path sandbox for MCP v2.

Strict Zero-FastMCP & Zero-PyTorch invariant: this module NEVER imports ``fastmcp``,
``mcp``, ``uvicorn``, ``starlette``, ``torch``, ``transformers``, ``duckdb``,
``pandas``, or ``h5py``.
"""

from __future__ import annotations

import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from phenocel.schemas import (
    ExplainMatchResponseV2,
    IndicationContext,
    ScreeningResponseV2,
    SimulationSummaryResponse,
)
from phenocel.scoring import RankMetricV2
from phenocel.sdk import ScreeningResultV2

ENV_REPORT_DIR: Final[str] = "PHENOCEL_REPORT_DIR"
DEFAULT_MAX_ARTIFACTS: Final[int] = 32

_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9._-]{1,80}\.html$")
_WINDOWS_RESERVED_DEVICES: Final[frozenset[str]] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

ArtifactStoreKind = Literal["screening", "explanation", "simulation"]
ReportPayloadV2 = ScreeningResponseV2 | SimulationSummaryResponse | ExplainMatchResponseV2


def default_report_dir() -> Path:
    """Return the default sandboxed report directory (``~/.cache/phenocel/reports``)."""
    return Path.home() / ".cache" / "phenocel" / "reports"


@dataclass(frozen=True)
class SimulationQueryContext:
    """Stored query context for simulation-backed screening/simulation artifacts."""

    mode: Literal["mode_a_phenocopy", "mode_b_reversal"]
    direction: Literal["mimic", "reverse"]
    pack_id: str | None = None
    pack_version: str | None = None
    rank_metric: RankMetricV2 = "wxsum"
    use_multiline_consensus: bool = True
    use_pathway_space: bool = False
    top_n: int | None = None
    cell_lines: tuple[str, ...] | None = None
    organ_scope: str | None = None
    indication_context: IndicationContext = "unspecified"


@dataclass(frozen=True)
class StoredArtifact:
    """Immutable session entry stored inside ``SessionArtifactStore``."""

    artifact_id: str
    kind: ArtifactStoreKind
    payload: (
        ScreeningResultV2
        | ScreeningResponseV2
        | ExplainMatchResponseV2
        | SimulationSummaryResponse
    )
    prediction_artifact: Any | None = None
    query_context: SimulationQueryContext | None = None


def _copy_screening_with_artifact_id(
    result: ScreeningResultV2 | ScreeningResponseV2,
    artifact_id: str,
) -> ScreeningResultV2 | ScreeningResponseV2:
    copied = result.model_copy(update={"artifact_id": artifact_id})
    if isinstance(result, ScreeningResultV2) and isinstance(copied, ScreeningResultV2):
        copied._query_context = result._query_context
    return copied


class SessionArtifactStore:
    """Thread-safe bounded LRU in-memory store for MCP v2 session artifacts."""

    def __init__(self, *, max_entries: int = DEFAULT_MAX_ARTIFACTS) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be an integer >= 1 (got {max_entries!r})")
        self._max_entries: int = max_entries
        self._lock: threading.RLock = threading.RLock()
        self._items: OrderedDict[str, StoredArtifact] = OrderedDict()

    @property
    def max_entries(self) -> int:
        """Maximum number of artifacts retained before LRU eviction."""
        return self._max_entries

    @property
    def expires_policy(self) -> str:
        """Canonical expiration policy string exposed in ``ArtifactHandle``."""
        return f"session_lru_{self._max_entries}"

    def _put(self, entry: StoredArtifact) -> str:
        with self._lock:
            aid = entry.artifact_id
            if aid in self._items:
                self._items.move_to_end(aid)
            self._items[aid] = entry
            while len(self._items) > self._max_entries:
                self._items.popitem(last=False)
            return aid

    def put_screening(
        self,
        result: ScreeningResultV2 | ScreeningResponseV2,
        *,
        artifact_id: str | None = None,
        prediction_artifact: Any | None = None,
        query_context: SimulationQueryContext | None = None,
    ) -> str:
        """Store a screening response and return its ``scr_<12hex>`` handle."""
        aid = artifact_id.strip() if isinstance(artifact_id, str) and artifact_id.strip() else (
            f"scr_{uuid.uuid4().hex[:12]}"
        )
        stored_payload = _copy_screening_with_artifact_id(result, aid)
        return self._put(
            StoredArtifact(
                artifact_id=aid,
                kind="screening",
                payload=stored_payload,
                prediction_artifact=prediction_artifact,
                query_context=query_context,
            )
        )

    def put_explanation(
        self,
        resp: ExplainMatchResponseV2,
        *,
        artifact_id: str | None = None,
    ) -> str:
        """Store an explanation response and return its ``exp_<12hex>`` handle."""
        aid = artifact_id.strip() if isinstance(artifact_id, str) and artifact_id.strip() else (
            f"exp_{uuid.uuid4().hex[:12]}"
        )
        stored_payload = resp.model_copy(update={"artifact_id": aid})
        return self._put(
            StoredArtifact(
                artifact_id=aid,
                kind="explanation",
                payload=stored_payload,
                prediction_artifact=None,
            )
        )

    def put_simulation(
        self,
        summary: SimulationSummaryResponse,
        artifact: Any,
        *,
        artifact_id: str | None = None,
        query_context: SimulationQueryContext | None = None,
    ) -> str:
        """Store a simulation summary + full in-memory ``PredictionArtifact``."""
        aid = artifact_id.strip() if isinstance(artifact_id, str) and artifact_id.strip() else (
            f"sim_{uuid.uuid4().hex[:12]}"
        )
        synced_handle = summary.artifact_handle.model_copy(
            update={"artifact_id": aid, "expires_policy": self.expires_policy}
        )
        synced_summary = summary.model_copy(update={"artifact_handle": synced_handle})
        return self._put(
            StoredArtifact(
                artifact_id=aid,
                kind="simulation",
                payload=synced_summary,
                prediction_artifact=artifact,
                query_context=query_context,
            )
        )

    def get(self, artifact_id: str) -> StoredArtifact:
        """Retrieve a stored artifact (updating LRU recency) or raise ``KeyError``."""
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise KeyError("artifact_id must be a non-blank string")
        key = artifact_id.strip()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                raise KeyError(
                    f"Artifact {key!r} was not found in the active MCP session store "
                    f"(it may have been evicted under {self.expires_policy!r} or originated "
                    "in a previous session; re-run the screening, explain, or simulation tool "
                    "to obtain a fresh artifact_id)."
                )
            self._items.move_to_end(key)
            return entry

    def resolve_report_payload(self, artifact_id: str) -> ReportPayloadV2:
        """Resolve an ``artifact_id`` into a v0.2 payload accepted by ``export_report``."""
        entry = self.get(artifact_id)
        return entry.payload

    def resolve_explanation(self, artifact_id: str) -> ExplainMatchResponseV2:
        """Resolve an ``artifact_id`` strictly expecting an ``explanation`` entry."""
        entry = self.get(artifact_id)
        if entry.kind != "explanation" or not isinstance(entry.payload, ExplainMatchResponseV2):
            raise ValueError(
                f"Artifact {artifact_id!r} has kind={entry.kind!r}, expected 'explanation' "
                "(pass an artifact_id returned by explain_match)."
            )
        return entry.payload

    def list_ids(self) -> list[str]:
        """Return currently retained artifact IDs in LRU order (oldest -> newest)."""
        with self._lock:
            return list(self._items.keys())

    def clear(self) -> None:
        """Remove all stored artifacts from the session store."""
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def resolve_sandboxed_report_path(
    filename_slug: str,
    *,
    report_dir: str | Path | None = None,
) -> Path:
    """Validate ``filename_slug`` and resolve an HTML report path strictly inside the sandbox.

    Rejects path traversal (``..``), absolute paths, directory separators, null bytes,
    colons/alternate data streams, leading dots, Windows reserved device names
    (``CON``, ``PRN``, ``AUX``, ``NUL``, ``COM1..9``, ``LPT1..9``), symlinks, and
    directory collisions BEFORE any report file is written.
    """
    if not isinstance(filename_slug, str):
        raise ValueError(f"filename_slug must be a string (got {type(filename_slug).__name__})")
    if not filename_slug or filename_slug != filename_slug.strip():
        raise ValueError("filename_slug must be a non-empty HTML filename without outer whitespace")
    if any(bad in filename_slug for bad in ("\x00", "/", "\\", ":")):
        raise ValueError(
            f"Invalid filename_slug {filename_slug!r}: path separators, colons, and null bytes "
            "are forbidden (provide a simple slug like 'report.html')."
        )
    if ".." in filename_slug or filename_slug.startswith("."):
        raise ValueError(
            f"Invalid filename_slug {filename_slug!r}: '..' and leading dots are forbidden."
        )
    if _SLUG_RE.fullmatch(filename_slug) is None:
        raise ValueError(
            f"Invalid filename_slug {filename_slug!r}: must match "
            r"'^[a-zA-Z0-9._-]{1,80}\.html$'."
        )
    slug_path = Path(filename_slug)
    if slug_path.is_absolute() or slug_path.name != filename_slug:
        raise ValueError(
            f"Invalid filename_slug {filename_slug!r}: must be a bare filename without directories."
        )
    first_segment = filename_slug.split(".", 1)[0].upper()
    if first_segment in _WINDOWS_RESERVED_DEVICES:
        raise ValueError(
            f"Invalid filename_slug {filename_slug!r}: '{first_segment}' is a reserved "
            "Windows device name."
        )

    if report_dir is not None:
        raw_root = Path(report_dir)
    else:
        env_dir = os.environ.get(ENV_REPORT_DIR, "").strip()
        raw_root = Path(env_dir) if env_dir else default_report_dir()

    expanded_root = raw_root.expanduser()
    expanded_root.mkdir(parents=True, exist_ok=True)
    sandbox_root = expanded_root.resolve(strict=True)

    raw_target = sandbox_root / filename_slug
    if raw_target.is_symlink():
        raise ValueError(
            f"Refusing to write report through symlink {filename_slug!r} inside sandbox."
        )

    resolved = raw_target.resolve(strict=False)
    if not resolved.is_relative_to(sandbox_root) or resolved.parent != sandbox_root:
        raise ValueError(
            f"Resolved report path for {filename_slug!r} escaped the configured report sandbox."
        )
    if resolved.exists() and resolved.is_dir():
        raise ValueError(
            f"Invalid filename_slug {filename_slug!r}: target path is an existing directory."
        )
    return resolved


__all__ = [
    "ArtifactStoreKind",
    "DEFAULT_MAX_ARTIFACTS",
    "ENV_REPORT_DIR",
    "ReportPayloadV2",
    "SessionArtifactStore",
    "SimulationQueryContext",
    "StoredArtifact",
    "default_report_dir",
    "resolve_sandboxed_report_path",
]
