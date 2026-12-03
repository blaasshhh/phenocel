"""Lazy, Windows-safe SQLite TTL cache for PhenoCel external enrichment responses.

This module sits inside ``phenocel.enrichment`` and imports ONLY Python standard
library modules. It never creates directories or SQLite files on import or
during ``EnrichmentCache.__init__``; filesystem creation happens lazily on the
first ``set()`` call.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Final

ENV_CACHE_DIR: Final[str] = "PHENOCEL_CACHE_DIR"
DEFAULT_TTL_SECONDS: Final[float] = 30.0 * 86400.0
_CACHE_FILENAME: Final[str] = "enrichment_cache.sqlite"

_CREATE_TABLE_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS enrichment_cache (
    cache_key TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
)
"""

_CREATE_INDEX_SQL: Final[str] = """
CREATE INDEX IF NOT EXISTS idx_enrichment_cache_expires_at
ON enrichment_cache (expires_at)
"""


def default_cache_dir() -> Path:
    """Return the local PhenoCel cache directory, honoring ``PHENOCEL_CACHE_DIR``."""
    env_dir = os.environ.get(ENV_CACHE_DIR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "phenocel"


def _to_json_canonical(value: Any) -> Any:
    """Recursively convert mappings/sequences into plain JSON-serializable primitives."""
    if isinstance(value, Mapping):
        return {str(k): _to_json_canonical(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_to_json_canonical(v) for v in value]
    if isinstance(value, list):
        return [_to_json_canonical(v) for v in value]
    return value


class EnrichmentCache:
    """Persistent SQLite cache with configurable TTL and Windows-safe handle cleanup.

    Connections are explicitly closed via ``contextlib.closing`` on every
    operation and configured with ``journal_mode=DELETE`` so no lingering file
    handles or ``-wal``/``-shm`` sidecar files prevent cleanup on Windows.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)):
            raise ValueError("ttl_seconds must be a finite positive number")
        ttl_val = float(ttl_seconds)
        if not math.isfinite(ttl_val) or ttl_val <= 0.0:
            raise ValueError("ttl_seconds must be a finite positive number")

        self._path: Path = (
            default_cache_dir() / _CACHE_FILENAME if path is None else Path(path)
        )
        self._ttl_seconds: float = ttl_val
        self._clock: Callable[[], float] = clock

    @property
    def path(self) -> Path:
        """Filesystem path to the SQLite cache file (may not exist until first write)."""
        return self._path

    @property
    def ttl_seconds(self) -> float:
        """Configured cache entry time-to-live in seconds."""
        return self._ttl_seconds

    @staticmethod
    def make_key(
        source: str,
        genes: Iterable[str] | None,
        params: Mapping[str, Any],
    ) -> str:
        """Build a deterministic 64-char lowercase SHA-256 cache key.

        Normalizes ``source`` via ``.strip().lower()``, normalizes ``genes`` (if
        not ``None``) by stripping whitespace, uppercasing, dropping blanks, and
        sorting unique symbols, and serializes canonical JSON.
        """
        norm_source = source.strip().lower()
        if not norm_source:
            raise ValueError("source must be a non-empty string")

        norm_genes: list[str] | None = (
            None
            if genes is None
            else sorted({gene.strip().upper() for gene in genes if gene.strip()})
        )
        canonical_payload: dict[str, Any] = {
            "source": norm_source,
            "genes": norm_genes,
            "params": _to_json_canonical(params),
        }
        canonical_json = json.dumps(
            canonical_payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached JSON dict if present and unexpired, else ``None``.

        Never creates directories or SQLite files when the database does not
        yet exist on disk.
        """
        if not key.strip() or not self._path.exists():
            return None

        now = float(self._clock())
        try:
            with contextlib.closing(sqlite3.connect(str(self._path))) as conn, conn:
                cur = conn.execute(
                    "SELECT payload_json, expires_at "
                    "FROM enrichment_cache WHERE cache_key = ?",
                    (key,),
                )
                row = cur.fetchone()
                cur.close()
        except sqlite3.DatabaseError:
            return None

        if row is None:
            return None

        payload_json, expires_at = row
        if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
            return None
        expires_val = float(expires_at)
        if not math.isfinite(expires_val) or now >= expires_val:
            return None

        if not isinstance(payload_json, str):
            return None
        try:
            parsed = json.loads(payload_json)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def set(self, key: str, source: str, payload: Mapping[str, Any]) -> None:
        """Persist ``payload`` under ``key`` with ``expires_at = clock() + ttl_seconds``."""
        norm_key = key.strip()
        if not norm_key:
            raise ValueError("key must be a non-empty string")
        norm_source = source.strip().lower()
        if not norm_source:
            raise ValueError("source must be a non-empty string")

        payload_json = json.dumps(
            _to_json_canonical(dict(payload)),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        now = float(self._clock())
        if not math.isfinite(now):
            raise ValueError("clock() must return a finite float timestamp")
        expires_at = now + self._ttl_seconds

        self._path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(str(self._path))) as conn:
            conn.execute("PRAGMA journal_mode=DELETE")
            with conn:
                conn.execute(_CREATE_TABLE_SQL)
                conn.execute(_CREATE_INDEX_SQL)
                cur = conn.execute(
                    """
                    INSERT INTO enrichment_cache (
                        cache_key, source, payload_json, created_at, expires_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        source = excluded.source,
                        payload_json = excluded.payload_json,
                        created_at = excluded.created_at,
                        expires_at = excluded.expires_at
                    """,
                    (norm_key, norm_source, payload_json, now, expires_at),
                )
                cur.close()

    def purge_expired(self) -> int:
        """Delete entries with ``expires_at <= clock()`` and return rows deleted.

        Returns ``0`` without touching the filesystem if the SQLite file does
        not yet exist.
        """
        if not self._path.exists():
            return 0

        now = float(self._clock())
        try:
            with contextlib.closing(sqlite3.connect(str(self._path))) as conn, conn:
                cur = conn.execute(
                    "DELETE FROM enrichment_cache WHERE expires_at <= ?",
                    (now,),
                )
                deleted = cur.rowcount
                cur.close()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return 0
            raise
        return max(0, int(deleted))


__all__ = [
    "DEFAULT_TTL_SECONDS",
    "ENV_CACHE_DIR",
    "EnrichmentCache",
    "default_cache_dir",
]
