"""Lazy, Windows-safe deterministic SQLite cache for Stage 1 CellGemma generations.

This module sits inside ``phenocel.predictors.cellgemma`` and imports ONLY Python
standard library modules and ``phenocel.schemas``. It never creates directories or
SQLite files on import, during ``InferenceCache.__init__``, or on ``get()``,
``delete()``, or ``count()`` when the database does not yet exist; filesystem
creation happens lazily on the first ``set()`` call.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from phenocel.schemas import BackendType, QuantizationType

ENV_CACHE_DIR: Final[str] = "PHENOCEL_CACHE_DIR"
_CACHE_FILENAME: Final[str] = "inference_cache.sqlite"

DEFAULT_TOP_P: Final[float] = 0.95
DEFAULT_TOP_K: Final[int] = 64

_VALID_BACKENDS: Final[frozenset[str]] = frozenset({"null", "remote_http", "local_transformers"})
_VALID_QUANTIZATIONS: Final[frozenset[str]] = frozenset({"bf16", "int8", "nf4", "n/a"})

_CREATE_TABLE_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS inference_cache (
    cache_key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    quantization TEXT NOT NULL,
    prompt_sha256 TEXT NOT NULL,
    repeat_index INTEGER NOT NULL,
    temperature REAL NOT NULL,
    max_new_tokens INTEGER NOT NULL,
    raw_text TEXT NOT NULL,
    finish_reason TEXT NOT NULL,
    generated_tokens INTEGER,
    latency_s REAL,
    backend_type TEXT NOT NULL,
    precision_warning TEXT,
    created_at_utc TEXT NOT NULL
)
"""

_CREATE_INDEX_SQL: Final[str] = """
CREATE INDEX IF NOT EXISTS idx_inference_cache_prompt_sha256
ON inference_cache (prompt_sha256)
"""


def default_cache_dir() -> Path:
    """Return the local PhenoCel cache directory, honoring ``PHENOCEL_CACHE_DIR``."""
    env_dir = os.environ.get(ENV_CACHE_DIR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "phenocel"


def default_inference_cache_path() -> Path:
    """Return the default SQLite path for ``InferenceCache``."""
    return default_cache_dir() / _CACHE_FILENAME


def _normalize_finite_float(value: float, field_name: str) -> float:
    """Validate and normalize a finite float so ``0.7`` and ``0.70`` match identically."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number (got {value!r})")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValueError(f"{field_name} must be finite (got {value!r})")
    if as_float == 0.0:
        return 0.0
    return float(Decimal(str(as_float)).normalize())


def _require_int(value: int, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field_name} must be an integer >= {minimum} (got {value!r})")
    return int(value)


def _require_non_blank(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class InferenceCacheEntry:
    """Immutable Stage 1 cached generation record."""

    cache_key: str
    model_id: str
    model_revision: str
    quantization: QuantizationType
    prompt_sha256: str
    repeat_index: int
    temperature: float
    max_new_tokens: int
    raw_text: str
    finish_reason: str = "eos"
    generated_tokens: int | None = None
    latency_s: float | None = None
    backend_type: BackendType = "null"
    precision_warning: str | None = None
    created_at_utc: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        _require_non_blank(self.cache_key, "cache_key")
        _require_non_blank(self.model_id, "model_id")
        _require_non_blank(self.model_revision, "model_revision")
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(f"Unsupported quantization {self.quantization!r}")
        _require_non_blank(self.prompt_sha256, "prompt_sha256")
        _require_int(self.repeat_index, "repeat_index", minimum=0)
        temp_norm = _normalize_finite_float(self.temperature, "temperature")
        if temp_norm < 0.0:
            raise ValueError(f"temperature must be >= 0.0 (got {self.temperature!r})")
        object.__setattr__(self, "temperature", temp_norm)
        _require_int(self.max_new_tokens, "max_new_tokens", minimum=1)
        if not isinstance(self.raw_text, str):
            raise ValueError("raw_text must be a string")
        _require_non_blank(self.finish_reason, "finish_reason")
        if self.generated_tokens is not None:
            _require_int(self.generated_tokens, "generated_tokens", minimum=0)
        if self.latency_s is not None:
            lat = _normalize_finite_float(self.latency_s, "latency_s")
            if lat < 0.0:
                raise ValueError(f"latency_s must be >= 0.0 (got {self.latency_s!r})")
            object.__setattr__(self, "latency_s", lat)
        if self.backend_type not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported backend_type {self.backend_type!r}")
        if self.precision_warning is not None and not self.precision_warning.strip():
            raise ValueError("precision_warning must be None or non-blank")
        if not self.created_at_utc.strip():
            object.__setattr__(self, "created_at_utc", _utc_now_iso())


class InferenceCache:
    """Persistent SHA-256 SQLite cache for Stage 1 generations with Windows-safe cleanup.

    Every database operation uses ``with contextlib.closing(sqlite3.connect(...)) as conn:``
    together with ``PRAGMA journal_mode=DELETE`` so no lingering file handles or
    ``-wal``/``-shm`` sidecar files interfere with teardown on Windows.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._path: Path = default_inference_cache_path() if path is None else Path(path)

    @property
    def path(self) -> Path:
        """Filesystem path to the SQLite cache file (not created until first ``set()``)."""
        return self._path

    @staticmethod
    def make_key(
        model_id: str,
        model_revision: str,
        quantization: str,
        prompt: str,
        temperature: float,
        max_new_tokens: int,
        repeat_index: int,
        *,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
        seed: int | None = None,
    ) -> str:
        """Build a separator-unambiguous 64-char SHA-256 key from canonical UTF-8 JSON.

        Serializes the exact 7-tuple ``[model_id, model_revision, quantization, prompt,``
        ``temp_norm, max_new_tokens, repeat_index]`` and appends an 8th sorted dict only
        when ``top_p``, ``top_k``, or ``seed`` deviate from the closed Gate 3 defaults
        (``top_p=0.95``, ``top_k=64``, ``seed=None``).
        """
        norm_model_id = _require_non_blank(model_id, "model_id")
        norm_revision = _require_non_blank(model_revision, "model_revision")
        norm_quant = _require_non_blank(quantization, "quantization")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")

        temp_norm = _normalize_finite_float(temperature, "temperature")
        if temp_norm < 0.0:
            raise ValueError(f"temperature must be >= 0.0 (got {temperature!r})")
        max_tok = _require_int(max_new_tokens, "max_new_tokens", minimum=1)
        rep_idx = _require_int(repeat_index, "repeat_index", minimum=0)

        top_p_norm = _normalize_finite_float(top_p, "top_p")
        if top_p_norm <= 0.0 or top_p_norm > 1.0:
            raise ValueError(f"top_p must lie in (0, 1] (got {top_p!r})")
        top_k_int = _require_int(top_k, "top_k", minimum=1)
        seed_int: int | None = None
        if seed is not None:
            seed_int = _require_int(seed, "seed", minimum=0)

        payload: list[Any] = [
            norm_model_id,
            norm_revision,
            norm_quant,
            prompt,
            temp_norm,
            max_tok,
            rep_idx,
        ]
        overrides: dict[str, Any] = {}
        if top_p_norm != DEFAULT_TOP_P:
            overrides["top_p"] = top_p_norm
        if top_k_int != DEFAULT_TOP_K:
            overrides["top_k"] = top_k_int
        if seed_int is not None:
            overrides["seed"] = seed_int
        if overrides:
            payload.append(dict(sorted(overrides.items())))

        canonical_json = json.dumps(
            payload,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    def get(self, key: str) -> InferenceCacheEntry | None:
        """Return cached ``InferenceCacheEntry`` if present, else ``None``.

        Never creates directories or SQLite files when the database does not exist.
        """
        if not isinstance(key, str) or not key.strip() or not self._path.exists():
            return None

        try:
            with contextlib.closing(sqlite3.connect(str(self._path))) as conn:
                conn.execute("PRAGMA journal_mode=DELETE")
                cur = conn.execute(
                    """
                    SELECT
                        cache_key,
                        model_id,
                        model_revision,
                        quantization,
                        prompt_sha256,
                        repeat_index,
                        temperature,
                        max_new_tokens,
                        raw_text,
                        finish_reason,
                        generated_tokens,
                        latency_s,
                        backend_type,
                        precision_warning,
                        created_at_utc
                    FROM inference_cache
                    WHERE cache_key = ?
                    """,
                    (key,),
                )
                row = cur.fetchone()
                cur.close()
        except sqlite3.DatabaseError:
            return None

        if row is None:
            return None

        (
            cache_key,
            model_id,
            model_revision,
            quantization,
            prompt_sha256,
            repeat_index,
            temperature,
            max_new_tokens,
            raw_text,
            finish_reason,
            generated_tokens,
            latency_s,
            backend_type,
            precision_warning,
            created_at_utc,
        ) = row

        if quantization not in _VALID_QUANTIZATIONS or backend_type not in _VALID_BACKENDS:
            return None
        try:
            return InferenceCacheEntry(
                cache_key=str(cache_key),
                model_id=str(model_id),
                model_revision=str(model_revision),
                quantization=quantization,
                prompt_sha256=str(prompt_sha256),
                repeat_index=int(repeat_index),
                temperature=float(temperature),
                max_new_tokens=int(max_new_tokens),
                raw_text=str(raw_text),
                finish_reason=str(finish_reason),
                generated_tokens=(
                    int(generated_tokens) if generated_tokens is not None else None
                ),
                latency_s=float(latency_s) if latency_s is not None else None,
                backend_type=backend_type,
                precision_warning=(
                    str(precision_warning) if precision_warning is not None else None
                ),
                created_at_utc=str(created_at_utc),
            )
        except (TypeError, ValueError):
            return None

    def set(self, entry: InferenceCacheEntry) -> None:
        """Persist or upsert ``entry`` into SQLite (creating the DB lazily on first write)."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(str(self._path))) as conn:
            conn.execute("PRAGMA journal_mode=DELETE")
            with conn:
                conn.execute(_CREATE_TABLE_SQL)
                conn.execute(_CREATE_INDEX_SQL)
                cur = conn.execute(
                    """
                    INSERT INTO inference_cache (
                        cache_key,
                        model_id,
                        model_revision,
                        quantization,
                        prompt_sha256,
                        repeat_index,
                        temperature,
                        max_new_tokens,
                        raw_text,
                        finish_reason,
                        generated_tokens,
                        latency_s,
                        backend_type,
                        precision_warning,
                        created_at_utc
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        model_id = excluded.model_id,
                        model_revision = excluded.model_revision,
                        quantization = excluded.quantization,
                        prompt_sha256 = excluded.prompt_sha256,
                        repeat_index = excluded.repeat_index,
                        temperature = excluded.temperature,
                        max_new_tokens = excluded.max_new_tokens,
                        raw_text = excluded.raw_text,
                        finish_reason = excluded.finish_reason,
                        generated_tokens = excluded.generated_tokens,
                        latency_s = excluded.latency_s,
                        backend_type = excluded.backend_type,
                        precision_warning = excluded.precision_warning,
                        created_at_utc = excluded.created_at_utc
                    """,
                    (
                        entry.cache_key,
                        entry.model_id,
                        entry.model_revision,
                        entry.quantization,
                        entry.prompt_sha256,
                        entry.repeat_index,
                        entry.temperature,
                        entry.max_new_tokens,
                        entry.raw_text,
                        entry.finish_reason,
                        entry.generated_tokens,
                        entry.latency_s,
                        entry.backend_type,
                        entry.precision_warning,
                        entry.created_at_utc,
                    ),
                )
                cur.close()

    def delete(self, key: str) -> bool:
        """Delete the cached row for ``key`` and return ``True`` if a row was removed.

        Never creates directories or SQLite files when the database does not exist.
        """
        if not isinstance(key, str) or not key.strip() or not self._path.exists():
            return False

        try:
            with contextlib.closing(sqlite3.connect(str(self._path))) as conn:
                conn.execute("PRAGMA journal_mode=DELETE")
                with conn:
                    cur = conn.execute(
                        "DELETE FROM inference_cache WHERE cache_key = ?",
                        (key,),
                    )
                    deleted = cur.rowcount
                    cur.close()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return False
            raise
        return bool(deleted and deleted > 0)

    def count(self) -> int:
        """Return total number of cached Stage 1 entries without creating missing DB files."""
        if not self._path.exists():
            return 0

        try:
            with contextlib.closing(sqlite3.connect(str(self._path))) as conn:
                conn.execute("PRAGMA journal_mode=DELETE")
                cur = conn.execute("SELECT COUNT(*) FROM inference_cache")
                row = cur.fetchone()
                cur.close()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return 0
            raise
        return int(row[0]) if row is not None else 0


__all__ = [
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_P",
    "ENV_CACHE_DIR",
    "InferenceCache",
    "InferenceCacheEntry",
    "default_cache_dir",
    "default_inference_cache_path",
]
