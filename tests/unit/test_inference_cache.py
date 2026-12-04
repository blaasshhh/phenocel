"""Unit tests for the lazy, Windows-safe SQLite Stage 1 InferenceCache."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sqlite3
from pathlib import Path

import pytest

from phenocel.inference.cache import (
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    ENV_CACHE_DIR,
    InferenceCache,
    InferenceCacheEntry,
    default_cache_dir,
    default_inference_cache_path,
)

MODEL_ID = "google/cellgemma-e4b"
MODEL_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"
SAMPLE_PROMPT = "<bos><|turn>user\nTarget: <turn|>\n<|turn>model\n"
SAMPLE_PROMPT_SHA = hashlib.sha256(SAMPLE_PROMPT.encode("utf-8")).hexdigest()


def _make_entry(
    *,
    cache_key: str | None = None,
    raw_text: str = "+MYC -EGFR +CDKN1A",
    repeat_index: int = 0,
    temperature: float = 0.7,
    max_new_tokens: int = 4096,
    quantization: str = "bf16",
    backend_type: str = "remote_http",
    precision_warning: str | None = None,
) -> InferenceCacheEntry:
    key = cache_key or InferenceCache.make_key(
        MODEL_ID,
        MODEL_REV,
        quantization,
        SAMPLE_PROMPT,
        temperature,
        max_new_tokens,
        repeat_index,
    )
    return InferenceCacheEntry(
        cache_key=key,
        model_id=MODEL_ID,
        model_revision=MODEL_REV,
        quantization=quantization,  # type: ignore[arg-type]
        prompt_sha256=SAMPLE_PROMPT_SHA,
        repeat_index=repeat_index,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        raw_text=raw_text,
        finish_reason="eos_or_eot",
        generated_tokens=12,
        latency_s=0.45,
        backend_type=backend_type,  # type: ignore[arg-type]
        precision_warning=precision_warning,
    )


def test_default_cache_path_honors_env_var(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom_dir = tmp_path / "custom_phenocel_cache"
    monkeypatch.setenv(ENV_CACHE_DIR, str(custom_dir))
    assert default_cache_dir() == custom_dir
    assert default_inference_cache_path() == custom_dir / "inference_cache.sqlite"

    monkeypatch.delenv(ENV_CACHE_DIR, raising=False)
    assert default_cache_dir() == Path.home() / ".cache" / "phenocel"
    assert default_inference_cache_path() == Path.home() / ".cache" / "phenocel" / (
        "inference_cache.sqlite"
    )


def test_lazy_filesystem_init_creates_nothing_until_first_set(tmp_path: Path) -> None:
    nested_dir = tmp_path / "never_created" / "sub"
    db_path = nested_dir / "inference_cache.sqlite"
    cache = InferenceCache(db_path)

    assert cache.path == db_path
    assert not nested_dir.exists()
    assert not db_path.exists()

    assert cache.get("a" * 64) is None
    assert cache.delete("a" * 64) is False
    assert cache.count() == 0
    assert not nested_dir.exists()
    assert not db_path.exists()

    entry = _make_entry()
    cache.set(entry)
    assert db_path.is_file()
    assert cache.count() == 1

    # Verify Windows-safe journal_mode=DELETE and absence of -wal/-shm sidecars.
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()
    assert mode is not None and str(mode[0]).lower() == "delete"
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()


def test_make_key_canonical_json_float_normalization_and_separator_safety() -> None:
    k_default = InferenceCache.make_key(
        MODEL_ID,
        MODEL_REV,
        "bf16",
        SAMPLE_PROMPT,
        0.7,
        4096,
        0,
    )
    k_trailing_zero = InferenceCache.make_key(
        MODEL_ID,
        MODEL_REV,
        "bf16",
        SAMPLE_PROMPT,
        0.7000,
        4096,
        0,
        top_p=DEFAULT_TOP_P,
        top_k=DEFAULT_TOP_K,
        seed=None,
    )
    assert k_default == k_trailing_zero
    assert len(k_default) == 64

    # Exact canonical 7-tuple digest verification for Gate 3 defaults.
    expected_json = json.dumps(
        [MODEL_ID, MODEL_REV, "bf16", SAMPLE_PROMPT, 0.7, 4096, 0],
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    assert k_default == hashlib.sha256(expected_json.encode("utf-8")).hexdigest()

    # -0.0 and 0.0 normalize identically.
    k_zero = InferenceCache.make_key(MODEL_ID, MODEL_REV, "bf16", SAMPLE_PROMPT, 0.0, 128, 0)
    k_neg_zero = InferenceCache.make_key(MODEL_ID, MODEL_REV, "bf16", SAMPLE_PROMPT, -0.0, 128, 0)
    assert k_zero == k_neg_zero

    # Separator ambiguity resistance: "|" inside fields cannot collide.
    k_sep_a = InferenceCache.make_key("a|b", "c", "bf16", "p", 0.7, 100, 0)
    k_sep_b = InferenceCache.make_key("a", "b|c", "bf16", "p", 0.7, 100, 0)
    assert k_sep_a != k_sep_b

    # Non-default overrides append sorted 8th dict and avoid silent collisions.
    k_top_p = InferenceCache.make_key(
        MODEL_ID, MODEL_REV, "bf16", SAMPLE_PROMPT, 0.7, 4096, 0, top_p=0.9
    )
    k_top_k = InferenceCache.make_key(
        MODEL_ID, MODEL_REV, "bf16", SAMPLE_PROMPT, 0.7, 4096, 0, top_k=32
    )
    k_seed = InferenceCache.make_key(
        MODEL_ID, MODEL_REV, "bf16", SAMPLE_PROMPT, 0.7, 4096, 0, seed=42
    )
    assert len({k_default, k_top_p, k_top_k, k_seed}) == 4

    # Every primary dimension affects key.
    k_rev = InferenceCache.make_key(MODEL_ID, "other_rev", "bf16", SAMPLE_PROMPT, 0.7, 4096, 0)
    k_quant = InferenceCache.make_key(MODEL_ID, MODEL_REV, "nf4", SAMPLE_PROMPT, 0.7, 4096, 0)
    k_rep = InferenceCache.make_key(MODEL_ID, MODEL_REV, "bf16", SAMPLE_PROMPT, 0.7, 4096, 1)
    assert len({k_default, k_rev, k_quant, k_rep}) == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": math.nan},
        {"temperature": math.inf},
        {"temperature": -0.1},
        {"temperature": True},
        {"max_new_tokens": 0},
        {"max_new_tokens": True},
        {"repeat_index": -1},
        {"top_p": 0.0},
        {"top_p": 1.1},
        {"top_k": 0},
        {"seed": -5},
        {"seed": False},
        {"model_id": "   "},
    ],
)
def test_make_key_rejects_invalid_arguments(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "quantization": "bf16",
        "prompt": SAMPLE_PROMPT,
        "temperature": 0.7,
        "max_new_tokens": 4096,
        "repeat_index": 0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        InferenceCache.make_key(**base)  # type: ignore[arg-type]


def test_crud_roundtrip_upsert_delete_and_corrupt_db_handling(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.sqlite"
    cache = InferenceCache(db_path)

    e0 = _make_entry(repeat_index=0, raw_text="+MYC -EGFR")
    e1 = _make_entry(
        repeat_index=1,
        raw_text="+TP53 -BIRC5",
        quantization="nf4",
        backend_type="local_transformers",
        precision_warning="Quantized nf4 active.",
    )
    cache.set(e0)
    cache.set(e1)
    assert cache.count() == 2

    got0 = cache.get(e0.cache_key)
    got1 = cache.get(e1.cache_key)
    assert got0 == e0
    assert got1 == e1

    # Upsert overwrites raw_text cleanly without duplicating rows.
    e0_updated = _make_entry(cache_key=e0.cache_key, repeat_index=0, raw_text="+MYC +GAPDH")
    cache.set(e0_updated)
    assert cache.count() == 2
    assert cache.get(e0.cache_key) == e0_updated

    # Delete existing & missing keys.
    assert cache.delete(e0.cache_key) is True
    assert cache.delete(e0.cache_key) is False
    assert cache.get(e0.cache_key) is None
    assert cache.count() == 1

    # Corrupt file returns None safely on get().
    corrupt_path = tmp_path / "corrupt.sqlite"
    corrupt_path.write_bytes(b"not a valid sqlite database")
    corrupt_cache = InferenceCache(corrupt_path)
    assert corrupt_cache.get("a" * 64) is None
