"""Streaming Zero-Disk-Cache CPU ETL for official PhenoCel Pack v2 atlases (v0.2.0).

Builds all 4 official ``commercial_safe`` experimental-first Pack v2 directories on CPU:

1. ``tahoe_100m_full`` (``v0.2.0``, ``CC0-1.0``, ``experimental_direct``, ``commercial_safe``):
   Streams all 1,026 ``PyDESeq2`` shards of ``tahoebio/Tahoe-100M`` directly in RAM (0 raw
   shards saved to disk), applies frozen ``V2-Gate-F`` math (within-line
   ``col_then_row_zscore`` + pan-line Tukey's Trimean), stores compact
   ``CellLineStatsLayer`` (``G_sub=3,000``), ``basal_expr.npz`` (``log1p(median baseMean)``),
   and ``EmeraldBay 5d`` viability (unmatched drugs strictly Tara ``not_measured``).
2. ``replogle_k562`` (``v0.2.0``, ``CC-BY-4.0``, ``experimental_direct``, ``commercial_safe``):
   Loads Figshare ``20029387`` K562 essential normalized bulk ``.h5ad`` via ``phenocel.io``,
   verifies MD5, excludes non-targeting controls, collapses multi-transcript targets via
   Tara-masked mean, and populates ``basal_expr.npz`` from ``var["mean"]``.
3. ``replogle_rpe1`` (``v0.2.0``, ``CC-BY-4.0``, ``experimental_direct``, ``commercial_safe``):
   Same pipeline on RPE1 bulk ``.h5ad``, explicitly auditing and sanitizing upstream ``+inf``
   entries (253 total across ``ATF3``/``CCL2``) strictly to ``NaN`` (``not_measured``, never 0.0).
4. ``emeraldbay`` (``v0.2.0``, ``CC-BY-4.0``, ``experimental_direct``, ``commercial_safe``):
   Streams all 116 raw-UMI scRNA-seq shards of ``tahoebio/EmeraldBay`` directly in RAM,
   computes CPM + DESeq2-style median-of-ratios library-size normalization vs ``DMSO_TF``,
   applies within-line ``col_then_row_zscore`` + pan-52-line Tukey's Trimean, stores compact
   ``CellLineStatsLayer`` (``G_sub=5,000``), measured ``basal_mean`` & ``basal_expressed_frac``,
   and 5d experimental viability for all 91 treatments (44 single-agent + 47 combinations).

Zero-heavy-dep top-level contract:
   Top-level imports use ONLY stdlib, ``httpx``, ``numpy``, ``pyarrow``, and ``phenocel``
   core modules. ``h5py`` and ``rdkit`` are strictly lazy. ZERO ``torch``, ``duckdb``,
   ``pandas``, ``scanpy``, or ``anndata``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import ctypes
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

# Ensure sibling script import works whether executed as `python scripts/build_v2_packs.py`
# or imported directly from unit tests with `scripts/` on sys.path.
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import etl_v2_metadata as meta_etl  # noqa: E402

from phenocel.functional import make_pathway_activity_hook  # noqa: E402
from phenocel.ids.bridge import AmbiguityPolicy, IdBridge, get_default_id_bridge  # noqa: E402
from phenocel.packs.builder import PackBuilder  # noqa: E402
from phenocel.packs.manifest import (  # noqa: E402
    CANONICAL_LAYER_FILES,
    PackManifest,
    load_manifest_json,
    sha256_file,
    verify_pack_integrity,
)
from phenocel.packs.store import PackStore, _close_memmap  # noqa: E402
from phenocel.packs.types import (  # noqa: E402
    CellLineStatsLayer,
    PackBuildResult,
    PackPerturbationInput,
    ViabilityRowInput,
)
from phenocel.schemas import Modality  # noqa: E402
from phenocel.scoring import make_null_builder_hook, make_szalai_hook  # noqa: E402

# ---------------------------------------------------------------------------
# Pinned Upstream Revisions, MD5 Checksums, and Operational Constants
# ---------------------------------------------------------------------------

PACK_VERSION: Final[str] = "0.2.0"
DEFAULT_PACK_ROOT: Final[Path] = Path(".cache/packs/v0.2")
DEFAULT_STAGING_ROOT: Final[Path] = Path(".cache/v2_s3")
DEFAULT_V2_GATES_CACHE: Final[Path] = Path(".cache/v2_gates")
DEFAULT_V2_S0_CACHE: Final[Path] = Path(".cache/v2_s0/f")
DEFAULT_PROGENY_TSV: Final[Path] = DEFAULT_V2_S0_CACHE / "pathways" / "omnipath_progeny.tsv"
DEFAULT_FULL_VOCAB_JSON: Final[Path] = DEFAULT_V2_S0_CACHE / "compiled" / "gene_vocab_full.json"

TAHOE_100M_REPO: Final[str] = "tahoebio/Tahoe-100M"
TAHOE_100M_REV: Final[str] = "349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"
TAHOE_PYDESEQ2_N_SHARDS: Final[int] = 1026
TAHOE_DOSES: Final[tuple[float, ...]] = (0.05, 0.5, 5.0)
TAHOE_G_SUB: Final[int] = 3000

EMERALDBAY_REPO: Final[str] = "tahoebio/EmeraldBay"
EMERALDBAY_REV: Final[str] = "752eb8f0d68765fe554194b6c003dfb782ad661d"
EMERALDBAY_N_SHARDS: Final[int] = 116
EMERALDBAY_G_SUB: Final[int] = 5000
EMERALDBAY_MIN_CELLS: Final[int] = 10
EMERALDBAY_CKPT_EVERY_SHARDS: Final[int] = 8

REPLOGLE_FIGSHARE_MD5: Final[dict[str, str]] = {
    "K562_essential_normalized_bulk_01.h5ad": "30496767641cd2e660ee6ecb5baee132",
    "rpe1_normalized_bulk_01.h5ad": "6f1e7d6a09e2f869759e3c4526b7f171",
}

SZALAI_STRESS_UP: Final[tuple[str, ...]] = ("DDIT3", "ATF3", "ATF4", "CDKN1A", "GADD45A", "HSPA1A")
SZALAI_PROLIF_DOWN: Final[tuple[str, ...]] = ("MKI67", "TOP2A", "CDK1", "BIRC5")
SZALAI_ALL_10: Final[tuple[str, ...]] = SZALAI_STRESS_UP + SZALAI_PROLIF_DOWN

MIN_FREE_DISK_GB: Final[float] = 4.0
SCALE_EPS: Final[float] = 1e-6
PSEUDOCOUNT_C_EPS: Final[float] = 0.10
MAX_STREAM_WORKERS: Final[int] = 4

ALL_PACK_IDS: Final[tuple[str, ...]] = (
    "tahoe_100m_full",
    "replogle_k562",
    "replogle_rpe1",
    "emeraldbay",
)

_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")


# ---------------------------------------------------------------------------
# OS Guards: Windows Anti-Sleep + Disk Space Protection + Strict JSON
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _windows_keep_awake() -> Iterator[None]:
    """Prevent Windows idle sleep during streaming ETL without ever shutting down/restarting."""
    es_continuous = 0x80000000
    es_system_required = 0x00000001
    activated = False
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
            activated = True
        except Exception:
            activated = False
    try:
        yield
    finally:
        if activated and sys.platform == "win32":
            with contextlib.suppress(Exception):
                ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)


def check_free_disk_gb(path: Path = Path("."), min_gb: float = MIN_FREE_DISK_GB) -> float:
    """Assert at least ``min_gb`` GB free disk space before staging or PackBuilder writes."""
    target = Path(path)
    while not target.exists() and target.parent != target:
        target = target.parent
    free_gb = shutil.disk_usage(target).free / 1e9
    if free_gb < float(min_gb):
        raise RuntimeError(
            f"Disk protection abort: free space {free_gb:.2f} GB < required {min_gb:.2f} GB "
            f"on {target}"
        )
    return float(free_gb)


def _portable_path_str(path: Path | str) -> str:
    p = Path(path)
    cwd = Path.cwd().resolve()
    try:
        return p.resolve().relative_to(cwd).as_posix()
    except Exception:
        return f"{p.parent.name}/{p.name}" if p.parent.name else p.name


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, Path):
        return _portable_path_str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json_obj(obj.tolist())
    return obj


def write_json_strict(path: Path, payload: Any) -> None:
    """Write UTF-8 LF-only JSON strictly rejecting NaN/Inf and local drive-path leakage."""
    clean = _sanitize_json_obj(payload)
    encoded = json.dumps(clean, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    user_name = Path.home().name
    if (
        "C:\\" in encoded
        or "C:/" in encoded
        or f"/{user_name}/" in encoded
        or f"\\{user_name}\\" in encoded
    ):
        raise ValueError(f"Refusing to write JSON with local absolute path leakage to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(encoded + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slugify(text: str) -> str:
    s = _SLUG_RE.sub("_", str(text or "").strip().lower()).strip("_")
    return s or "unknown"


# ---------------------------------------------------------------------------
# Frozen V2-Gate-F Mathematical Operators (Pure NumPy, Tara-Compliant)
# ---------------------------------------------------------------------------


def masked_robust_zscore_1d(
    values: NDArray[np.floating[Any]],
    *,
    n_min: int = 25,
    z_cap: float = 25.0,
    eps: float = SCALE_EPS,
) -> NDArray[np.float64]:
    """Tara-compliant 1D masked robust z-score strictly over finite entries.

    Non-finite entries remain ``NaN`` (``not_measured``), never filled with ``0.0``.
    Scale fallback hierarchy: ``1.4826 * MAD`` -> ``IQR / 1.349`` -> ``std(ddof=1)`` -> flat 0.0.
    """
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr)
    n_valid = int(np.sum(mask))
    if n_valid < int(n_min):
        return out
    vals = arr[mask]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad
    if scale < eps:
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        scale = float((q75 - q25) / 1.349)
    if scale < eps:
        scale = float(np.std(vals, ddof=1)) if n_valid > 1 else 0.0
    if scale < eps:
        out[mask] = 0.0
        return out
    z = np.clip((vals - med) / scale, -float(z_cap), float(z_cap))
    out[mask] = z
    return out


def _vectorized_masked_robust_zscore_axis(
    mat: NDArray[np.float64],
    *,
    axis: int,
    n_min: int,
    z_cap: float,
    eps: float = SCALE_EPS,
) -> NDArray[np.float64]:
    """Vectorized Tara-compliant masked robust z-score along axis 0 (cols) or 1 (rows)."""
    arr = np.where(np.isfinite(mat), mat, np.nan)
    counts = np.sum(np.isfinite(arr), axis=axis)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    eligible = counts >= int(n_min)
    if not np.any(eligible):
        return out

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(arr, axis=axis, keepdims=True)
        mad = np.nanmedian(np.abs(arr - med), axis=axis, keepdims=True)
    scale = 1.4826 * mad
    scale_1d = np.squeeze(scale, axis=axis)

    fast_ok = eligible & np.isfinite(scale_1d) & (scale_1d >= eps)
    if np.any(fast_ok):
        z_all = np.clip(
            (arr - med) / np.where(scale >= eps, scale, 1.0),
            -float(z_cap),
            float(z_cap),
        )
        if axis == 0:
            out[:, fast_ok] = z_all[:, fast_ok]
        else:
            out[fast_ok, :] = z_all[fast_ok, :]

    fallback_idx = np.flatnonzero(eligible & (~fast_ok))
    for idx in fallback_idx.tolist():
        if axis == 0:
            out[:, idx] = masked_robust_zscore_1d(arr[:, idx], n_min=n_min, z_cap=z_cap, eps=eps)
        else:
            out[idx, :] = masked_robust_zscore_1d(arr[idx, :], n_min=n_min, z_cap=z_cap, eps=eps)
    return out


def standardize_masked_matrix(
    mat: NDArray[Any],
    *,
    mode: Literal["row_robust_zscore", "col_then_row_zscore"] = "col_then_row_zscore",
    row_n_min: int = 25,
    col_n_min: int = 10,
    row_z_cap: float = 25.0,
    col_z_cap: float = 15.0,
) -> NDArray[np.float64]:
    """Standardize a 2D ``(M, G)`` matrix preserving ``NaN`` (``not_measured``) strictly."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    m, g = arr.shape
    if m == 0 or g == 0:
        return np.empty((m, g), dtype=np.float64)

    work = np.where(np.isfinite(arr), arr, np.nan)
    if mode == "col_then_row_zscore":
        work = _vectorized_masked_robust_zscore_axis(work, axis=0, n_min=col_n_min, z_cap=col_z_cap)
    elif mode != "row_robust_zscore":
        raise ValueError(f"Unsupported standardization mode: {mode!r}")

    return _vectorized_masked_robust_zscore_axis(work, axis=1, n_min=row_n_min, z_cap=row_z_cap)


def fast_nan_trimean_axis0(arr: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Vectorized Tukey's Trimean ``(Q25 + 2*Q50 + Q75) / 4`` along axis=0 ignoring NaNs."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array for fast_nan_trimean_axis0, got {x.shape}")
    _n_rows, n_cols = x.shape
    counts = np.sum(np.isfinite(x), axis=0)
    out = np.full(n_cols, np.nan, dtype=np.float32)
    valid = counts > 0
    if not np.any(valid):
        return out
    s = np.where(np.isfinite(x[:, valid]), x[:, valid], np.inf)
    s.sort(axis=0)
    cnt = counts[valid].astype(np.float64)
    col_idx = np.arange(s.shape[1])

    def _q(prob: float) -> NDArray[np.float32]:
        pos = prob * (cnt - 1.0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.ceil(pos).astype(np.int64)
        frac = (pos - lo).astype(np.float32)
        return s[lo, col_idx] * (1.0 - frac) + s[hi, col_idx] * frac

    out[valid] = 0.25 * _q(0.25) + 0.50 * _q(0.50) + 0.25 * _q(0.75)
    return out


# ---------------------------------------------------------------------------
# Basal Expression Anti-Overflow Transform (Ajuste #1 — BLOCKING)
# ---------------------------------------------------------------------------


def compute_log1p_basal_from_medians(
    per_line_medians: NDArray[np.floating[Any]],
) -> tuple[NDArray[np.float16], NDArray[np.float16], NDArray[np.bool_]]:
    """Compute Tara-pure ``float16`` ``log1p(nanmedian(baseMean))`` without float16 overflow.

    Accepts 1D ``(G,)`` or 2D ``(L, G)`` non-negative linear expression arrays (e.g. PyDESeq2
    ``baseMean`` or DMSO ``CPM``):
    - Negative or non-finite inputs are treated as ``NaN`` (``not_measured``).
    - Exact ``0.0`` remains ``log1p(0.0) == 0.0`` with ``basal_measured_mask = True``.
    - Large values (e.g. ``baseMean = 150_000.0``) map cleanly to ``log1p(150000) ≈ 11.92``
      well inside ``float16`` max (``65504.0``).
    - ``basal_expressed_frac`` is returned as all-``NaN`` (``not_measured``) unless explicitly
      measured from single-cell counts (e.g. EmeraldBay).
    """
    arr = np.asarray(per_line_medians, dtype=np.float64)
    if arr.ndim == 1:
        med = np.where(np.isfinite(arr) & (arr >= 0.0), arr, np.nan)
    elif arr.ndim == 2:
        clean = np.where(np.isfinite(arr) & (arr >= 0.0), arr, np.nan)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(clean, axis=0)
    else:
        raise ValueError(f"Expected 1D or 2D array for basal medians, got shape {arr.shape}")

    g_len = int(med.shape[0])
    measured_mask = np.isfinite(med) & (med >= 0.0)
    basal_mean = np.full(g_len, np.nan, dtype=np.float16)
    if np.any(measured_mask):
        basal_mean[measured_mask] = np.log1p(med[measured_mask]).astype(np.float16)
    basal_frac = np.full(g_len, np.nan, dtype=np.float16)
    return basal_mean, basal_frac, measured_mask.astype(np.bool_)


# ---------------------------------------------------------------------------
# Deterministic G_sub Selection for CellLineStatsLayer (Ajuste #2 — BLOCKING)
# ---------------------------------------------------------------------------


def load_progeny_top_genes(
    progeny_tsv_path: Path | None,
    *,
    top_k_per_pathway: int = 100,
) -> set[str]:
    """Parse OmniPath PROGENy TSV (Apache-2.0) and return top-K genes by ``|weight|``."""
    if progeny_tsv_path is None or not Path(progeny_tsv_path).is_file():
        return set()

    records: dict[str, dict[str, str]] = {}
    with Path(progeny_tsv_path).open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        if not {"genesymbol", "label", "value", "record_id"} <= set(header):
            return set()
        idx_g = header.index("genesymbol")
        idx_l = header.index("label")
        idx_v = header.index("value")
        idx_r = header.index("record_id")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(idx_g, idx_l, idx_v, idx_r):
                continue
            rid = parts[idx_r]
            rec = records.setdefault(rid, {"gene": parts[idx_g].strip().upper()})
            rec[parts[idx_l]] = parts[idx_v]

    by_pw: dict[str, list[tuple[str, float, float]]] = {}
    for rec in records.values():
        pw = rec.get("pathway")
        wt = rec.get("weight")
        pv = rec.get("p_value")
        gene = rec.get("gene", "")
        if not pw or wt is None or not gene:
            continue
        try:
            wf = float(wt)
            pf = float(pv) if pv is not None else 1.0
        except ValueError:
            continue
        if math.isfinite(wf):
            by_pw.setdefault(pw, []).append((gene, abs(wf), pf))

    selected: set[str] = set()
    for _pw, items in sorted(by_pw.items()):
        # Top-K strictly by largest |weight| (tie-broken by p_value, then gene symbol)
        items.sort(key=lambda x: (-x[1], x[2], x[0]))
        seen_pw: set[str] = set()
        for gene, _abs_w, _p in items:
            if gene not in seen_pw:
                seen_pw.add(gene)
                selected.add(gene)
            if len(seen_pw) >= int(top_k_per_pathway):
                break
    return selected


def select_compact_gene_indices(
    genes: Sequence[str],
    gene_de_pan: NDArray[np.floating[Any]],
    progeny_tsv_path: Path | None,
    g_sub: int,
    *,
    progeny_genes_override: Sequence[str] | set[str] | None = None,
) -> NDArray[np.int32]:
    """Deterministically select ``min(g_sub, G)`` gene column indices for ``CellLineStatsLayer``.

    Exact priority hierarchy (Ajuste #2):
    1. ``Szalai-10`` genes present in ``genes``.
    2. Top-100 genes by ``|weight|`` per pathway across the 14 ``PROGENy`` pathways.
    3. Remaining slots filled by **inter-condition perturbational variability**:
       MAD across finite conditions in ``gene_de_pan``, tie-broken by finite variance
       and then lexicographic gene symbol (NEVER basal expression variance!).
    Returns sorted unique ``np.int32`` indices.
    """
    g_total = len(genes)
    target_k = min(int(g_sub), g_total)
    if target_k <= 0:
        return np.empty(0, dtype=np.int32)

    mat = np.asarray(gene_de_pan, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != g_total:
        raise ValueError(
            f"gene_de_pan shape {mat.shape} incompatible with len(genes)={g_total}"
        )

    upper_to_idx = {str(g).strip().upper(): idx for idx, g in enumerate(genes)}
    chosen: list[int] = []
    chosen_set: set[int] = set()

    # Priority 1: Szalai-10
    for gsym in SZALAI_ALL_10:
        idx = upper_to_idx.get(gsym)
        if idx is not None and idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)

    # Priority 2: Top-100 PROGENy genes per pathway
    if progeny_genes_override is not None:
        prog_genes = {str(g).strip().upper() for g in progeny_genes_override}
    else:
        prog_genes = load_progeny_top_genes(progeny_tsv_path, top_k_per_pathway=100)

    for gsym in sorted(prog_genes):
        if len(chosen) >= target_k:
            break
        idx = upper_to_idx.get(gsym)
        if idx is not None and idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)

    # Priority 3: Inter-condition perturbational MAD -> variance -> lexicographic symbol
    if len(chosen) < target_k:
        rem_indices = [idx for idx in range(g_total) if idx not in chosen_set]
        sub = np.where(np.isfinite(mat[:, rem_indices]), mat[:, rem_indices], np.nan)
        counts = np.sum(np.isfinite(sub), axis=0)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(sub, axis=0)
            mad = np.nanmedian(np.abs(sub - med[None, :]), axis=0)
            var = np.nanvar(sub, axis=0)

        mad_clean = np.where((counts >= 2) & np.isfinite(mad), mad, -1.0)
        var_clean = np.where((counts >= 2) & np.isfinite(var), var, -1.0)

        ranked = sorted(
            range(len(rem_indices)),
            key=lambda pos: (
                -float(mad_clean[pos]),
                -float(var_clean[pos]),
                str(genes[rem_indices[pos]]).upper(),
            ),
        )
        need = target_k - len(chosen)
        for pos in ranked[:need]:
            chosen.append(rem_indices[pos])

    out = np.asarray(sorted(chosen[:target_k]), dtype=np.int32)
    return out


# ---------------------------------------------------------------------------
# Pre-Builder Gene Resolution & Tara-Masked Deduplication (V2-S2 Trap)
# ---------------------------------------------------------------------------


def resolve_and_deduplicate_genes(
    raw_genes: Sequence[str],
    *,
    bridge: IdBridge | None = None,
    ambiguity_policy: AmbiguityPolicy = "prefer_protein_coding",
) -> tuple[list[str], list[list[int]], dict[str, int]]:
    """Resolve raw symbols via ``IdBridge`` and group duplicate canonical HGNC symbols.

    Returns ``(canonical_genes, groups_raw_indices, raw_upper_to_canon_idx)``.
    Guarantees unique canonical symbols for ``PackBuilder.build(..., gene_namespace="symbol")``.
    """
    active_bridge = bridge or get_default_id_bridge()
    entries, _report = active_bridge.resolve_many(
        raw_genes,
        namespace="symbol",
        ambiguity_policy=ambiguity_policy,
    )

    canon_genes: list[str] = []
    canon_to_pos: dict[str, int] = {}
    groups: list[list[int]] = []
    raw_upper_to_canon_idx: dict[str, int] = {}

    for j, (raw_g, entry) in enumerate(zip(raw_genes, entries, strict=True)):
        raw_clean = str(raw_g).strip().upper()
        if not raw_clean:
            continue
        canon = entry.hgnc_symbol if entry.hgnc_symbol is not None else raw_clean
        pos = canon_to_pos.get(canon)
        if pos is None:
            pos = len(canon_genes)
            canon_to_pos[canon] = pos
            canon_genes.append(canon)
            groups.append([])
        groups[pos].append(j)
        raw_upper_to_canon_idx[raw_clean] = pos
        raw_upper_to_canon_idx[canon.upper()] = pos

    return canon_genes, groups, raw_upper_to_canon_idx


def collapse_duplicate_gene_columns(
    raw_mat: NDArray[Any],
    groups: Sequence[Sequence[int]],
) -> NDArray[np.float32]:
    """Collapse grouped duplicate gene columns via Tara-masked mean (NEVER NaN -> 0.0)."""
    arr = np.asarray(raw_mat, dtype=np.float32)
    m = int(arr.shape[0])
    g_out = len(groups)
    out = np.full((m, g_out), np.nan, dtype=np.float32)
    for out_j, col_idxs in enumerate(groups):
        if len(col_idxs) == 1:
            col = arr[:, col_idxs[0]]
            out[:, out_j] = np.where(np.isfinite(col), col, np.nan)
        else:
            block = arr[:, list(col_idxs)]
            fin = np.isfinite(block)
            cnt = np.sum(fin, axis=1)
            safe_sum = np.where(fin, block, np.float32(0.0)).sum(axis=1)
            ok = cnt > 0
            out[ok, out_j] = (safe_sum[ok] / cnt[ok]).astype(np.float32)
    return out


def load_canonical_full_genome_vocab(
    *,
    vocab_json_path: Path = DEFAULT_FULL_VOCAB_JSON,
    tahoe_gene_meta_path: Path = DEFAULT_V2_GATES_CACHE / "tahoe_meta" / "gene_metadata.parquet",
    bridge: IdBridge | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Load the full-genome canonical HGNC vocabulary deduplicated via ``IdBridge``."""
    raw_genes: list[str]
    if vocab_json_path.is_file():
        doc = json.loads(vocab_json_path.read_text(encoding="utf-8"))
        raw_list = doc["genes"] if isinstance(doc, dict) and "genes" in doc else doc
        raw_genes = [str(g).strip().upper() for g in raw_list if str(g).strip()]
    elif tahoe_gene_meta_path.is_file():
        tbl = pq.read_table(tahoe_gene_meta_path, columns=["gene_symbol"])
        raw_genes = sorted(
            {str(g).strip().upper() for g in tbl["gene_symbol"].to_pylist() if g and str(g).strip()}
        )
    else:
        raise FileNotFoundError(
            f"Neither {vocab_json_path} nor {tahoe_gene_meta_path} exists for full-genome vocab."
        )

    canon_genes, _groups, raw_to_canon = resolve_and_deduplicate_genes(
        raw_genes,
        bridge=bridge,
        ambiguity_policy="prefer_protein_coding",
    )
    # Also map any additional Tahoe gene_metadata aliases/symbols that resolve to a vocab gene
    if tahoe_gene_meta_path.is_file():
        active_bridge = bridge or get_default_id_bridge()
        canon_to_idx = {g: i for i, g in enumerate(canon_genes)}
        tbl = pq.read_table(tahoe_gene_meta_path, columns=["gene_symbol"])
        extra_syms = [
            str(g).strip().upper()
            for g in tbl["gene_symbol"].to_pylist()
            if g and str(g).strip().upper() not in raw_to_canon
        ]
        if extra_syms:
            entries, _ = active_bridge.resolve_many(
                extra_syms,
                namespace="symbol",
                ambiguity_policy="prefer_protein_coding",
            )
            for raw_s, ent in zip(extra_syms, entries, strict=True):
                if ent.hgnc_symbol and ent.hgnc_symbol in canon_to_idx:
                    raw_to_canon[raw_s] = canon_to_idx[ent.hgnc_symbol]

    return canon_genes, raw_to_canon


# ---------------------------------------------------------------------------
# HTTP Download Helper (In-Memory Bytes Only — Zero Raw Shard Caching)
# ---------------------------------------------------------------------------


def _http_get_bytes(
    url: str,
    *,
    read_timeout_s: float = 240.0,
    max_attempts: int = 5,
    client: httpx.Client | None = None,
) -> bytes:
    own_client = client is None
    active_client = (
        httpx.Client(
            timeout=httpx.Timeout(30.0, read=read_timeout_s),
            follow_redirects=True,
        )
        if own_client
        else client
    )
    try:
        for attempt in range(max_attempts):
            try:
                assert active_client is not None
                resp = active_client.get(url)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return resp.content
            except Exception:
                if attempt == max_attempts - 1:
                    raise
                time.sleep(min(45.0, 2.0 ** (attempt + 1)))
    finally:
        if own_client and active_client is not None:
            active_client.close()
    raise RuntimeError(f"Unreachable download failure for {url}")


def _fetch_small_file_cached(url: str, dest: Path, *, offline: bool, label: str) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    if offline:
        raise FileNotFoundError(f"Offline mode active and {label} missing: {dest}")
    check_free_disk_gb(dest.parent)
    data = _http_get_bytes(url, read_timeout_s=120.0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------------------
# Pack 1: Tahoe-100M Full-Genome PyDESeq2 (Streaming Zero-Disk-Cache)
# ---------------------------------------------------------------------------


def _flush_tahoe_line_checkpoint(
    cl: str,
    line_state: dict[str, Any],
    *,
    g_len: int,
    line_dir: Path,
) -> Path:
    """Standardize one completed Tahoe cell line and persist compact resumable ``.npz``."""
    check_free_disk_gb(line_dir)
    cond_list: list[tuple[str, float]] = line_state["cond_list"]
    lfc_sums: list[NDArray[np.float32]] = line_state["lfc_sums"]
    lfc_cnts: list[NDArray[np.uint16]] = line_state["lfc_cnts"]
    bm_sums: NDArray[np.float64] = line_state["bm_sum"]
    bm_cnts: NDArray[np.int32] = line_state["bm_cnt"]

    m_cl = len(cond_list)
    lfc_mat = np.full((m_cl, g_len), np.nan, dtype=np.float64)
    for row_i in range(m_cl):
        cnt = lfc_cnts[row_i]
        ok = cnt > 0
        if np.any(ok):
            lfc_mat[row_i, ok] = lfc_sums[row_i][ok].astype(np.float64) / cnt[ok].astype(np.float64)

    # Frozen F2 normalization: within-line col_then_row_zscore
    z_cr = standardize_masked_matrix(lfc_mat, mode="col_then_row_zscore").astype(np.float16)

    # Per-gene median baseMean across per-shard snapshots in this line (preserving exact 0.0)
    bm_samples: list[NDArray[np.float32]] = line_state.get("bm_rows") or []
    med_bm = np.full(g_len, np.nan, dtype=np.float32)
    if bm_samples:
        bm_stack = np.vstack(bm_samples)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            med_bm = np.nanmedian(bm_stack, axis=0).astype(np.float32)
        del bm_stack
    missing_from_sample = (~np.isfinite(med_bm)) & (bm_cnts > 0)
    if np.any(missing_from_sample):
        med_bm[missing_from_sample] = (
            bm_sums[missing_from_sample] / bm_cnts[missing_from_sample]
        ).astype(np.float32)

    drugs_arr = np.asarray([d for d, _c in cond_list], dtype=str)
    doses_arr = np.asarray([c for _d, c in cond_list], dtype=np.float64)
    row_has_finite = np.any(np.isfinite(z_cr), axis=1)

    out_path = line_dir / f"{cl}.npz"
    tmp_path = line_dir / f".{cl}.tmp.npz"
    np.savez_compressed(
        tmp_path,
        cond_drugs=drugs_arr,
        cond_doses=doses_arr,
        z_col_row=z_cr,
        median_base_mean=med_bm,
        row_has_finite=row_has_finite,
    )
    tmp_path.replace(out_path)
    del lfc_mat, z_cr, med_bm
    gc.collect()
    return out_path


def build_tahoe_100m_full_pack(
    *,
    pack_root: Path = DEFAULT_PACK_ROOT,
    staging_root: Path = DEFAULT_STAGING_ROOT,
    v2_gates_cache: Path = DEFAULT_V2_GATES_CACHE,
    v2_s0_cache: Path = DEFAULT_V2_S0_CACHE,
    progeny_tsv_path: Path = DEFAULT_PROGENY_TSV,
    resume: bool = True,
    offline: bool = False,
    smoke_max_lines: int | None = None,
    include_prism_24q2: bool = False,
    allow_non_commercial: bool = False,
    max_workers: int = MAX_STREAM_WORKERS,
    overwrite: bool = True,
    bridge: IdBridge | None = None,
) -> PackBuildResult:
    """Stream Tahoe-100M PyDESeq2 shards in RAM and build ``tahoe_100m_full`` Pack v2."""
    # Enforce Broad Institute April 2, 2026 PRISM 24Q2 guardrail UP FRONT before any work!
    base_license = (
        "CC0-1.0 (Tahoe-100M, Open Targets) + CC-BY-4.0 (EmeraldBay 5d viability) "
        "+ US Public Domain (FDA Orange Book)"
    )
    base_attribution = (
        "Tahoe-100M PyDESeq2 pseudobulk DE (Tahoe Therapeutics / Vevo, CC0-1.0, HF rev "
        f"{TAHOE_100M_REV[:12]}); EmeraldBay 5d viability (CC-BY-4.0, "
        f"HF rev {EMERALDBAY_REV[:12]}); "
        "FDA Orange Book (US Public Domain); Open Targets Platform v26.09 (CC0-1.0)"
    )
    license_tier, upstream_license, attribution = meta_etl.resolve_prism_license_policy(
        include_prism_24q2=include_prism_24q2,
        allow_non_commercial=allow_non_commercial,
        base_license_tier="commercial_safe",
        base_upstream_license=base_license,
        base_attribution=base_attribution,
    )

    active_bridge = bridge or get_default_id_bridge()
    check_free_disk_gb(pack_root)
    check_free_disk_gb(staging_root)

    canon_genes, raw_to_canon = load_canonical_full_genome_vocab(
        vocab_json_path=v2_s0_cache / "compiled" / "gene_vocab_full.json",
        tahoe_gene_meta_path=v2_gates_cache / "tahoe_meta" / "gene_metadata.parquet",
        bridge=active_bridge,
    )
    g_len = len(canon_genes)

    line_dir = staging_root / "tahoe_lines"
    line_dir.mkdir(parents=True, exist_ok=True)
    progress_path = staging_root / "tahoe_progress.json"

    progress: dict[str, Any] = {
        "completed_lines": {},
        "last_fully_closed_shard": -1,
        "shards_processed": 0,
    }
    if resume and progress_path.is_file():
        loaded_p = json.loads(progress_path.read_text(encoding="utf-8"))
        if isinstance(loaded_p, dict):
            progress.update(loaded_p)

    # Verify which checkpoint files actually exist on disk
    completed_lines: dict[str, dict[str, Any]] = {
        cl: info
        for cl, info in (progress.get("completed_lines") or {}).items()
        if (line_dir / f"{cl}.npz").is_file()
    }
    for npz_p in sorted(line_dir.glob("*.npz")):
        cl_nm = npz_p.stem
        if not cl_nm.startswith(".") and cl_nm not in completed_lines:
            completed_lines[cl_nm] = {"resumed_from_disk": True}

    target_lines_cap = smoke_max_lines if smoke_max_lines is not None else 50
    need_streaming = len(completed_lines) < target_lines_cap and (
        smoke_max_lines is None or len(completed_lines) < smoke_max_lines
    )
    if smoke_max_lines is None and int(progress.get("last_fully_closed_shard", -1)) >= (
        TAHOE_PYDESEQ2_N_SHARDS - 1
    ):
        need_streaming = False

    base_url = (
        f"https://huggingface.co/datasets/{TAHOE_100M_REPO}/resolve/"
        f"{TAHOE_100M_REV}/metadata/pseudobulk_differential_expression"
    )
    shard_cols = [
        "gene_name",
        "baseMean",
        "log2FoldChange",
        "Cell_ID_Cellosaur",
        "drug",
        "concentration",
    ]

    if need_streaming:
        if offline:
            raise FileNotFoundError(
                f"Offline mode active but Tahoe checkpoints incomplete "
                f"({len(completed_lines)}/{target_lines_cap} lines in {line_dir})."
            )

        start_shard = int(progress.get("last_fully_closed_shard", -1)) + 1 if resume else 0
        start_shard = max(0, min(start_shard, TAHOE_PYDESEQ2_N_SHARDS))

        shared_client = httpx.Client(
            timeout=httpx.Timeout(30.0, read=240.0),
            follow_redirects=True,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
        )

        def _fetch_shard_table(sidx: int) -> tuple[int, pa.Table]:
            url = f"{base_url}/train-{sidx:05d}-of-{TAHOE_PYDESEQ2_N_SHARDS:05d}.parquet"
            raw_bytes = _http_get_bytes(url, read_timeout_s=240.0, client=shared_client)
            tbl = pq.read_table(io.BytesIO(raw_bytes), columns=shard_cols)
            del raw_bytes
            return sidx, tbl

        active_lines: dict[str, dict[str, Any]] = {}
        flushed_this_run: set[str] = set()
        n_workers = max(1, min(int(max_workers), MAX_STREAM_WORKERS))
        stop_early = False

        print(
            f"[tahoe_100m_full] Streaming PyDESeq2 shards "
            f"{start_shard}..{TAHOE_PYDESEQ2_N_SHARDS - 1} "
            f"(completed_lines={len(completed_lines)}, workers={n_workers}, "
            f"smoke_max_lines={smoke_max_lines})",
            flush=True,
        )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                pending: dict[int, concurrent.futures.Future[tuple[int, pa.Table]]] = {}
                next_submit = start_shard

                def _refill_prefetch() -> None:
                    nonlocal next_submit
                    while len(pending) < n_workers and next_submit < TAHOE_PYDESEQ2_N_SHARDS:
                        pending[next_submit] = pool.submit(_fetch_shard_table, next_submit)
                        next_submit += 1

                _refill_prefetch()
                for sidx in range(start_shard, TAHOE_PYDESEQ2_N_SHARDS):
                    if stop_early:
                        break
                    if sidx not in pending:
                        pending[sidx] = pool.submit(_fetch_shard_table, sidx)
                    fut = pending.pop(sidx)
                    _s_got, tbl = fut.result()
                    _refill_prefetch()

                    # Vectorized dictionary lookups on shard
                    cl_dict = tbl["Cell_ID_Cellosaur"].combine_chunks().dictionary_encode()
                    cl_names_in_shard = [
                        str(x or "").strip() for x in cl_dict.dictionary.to_pylist()
                    ]
                    cl_idx_col = cl_dict.indices.to_numpy(zero_copy_only=False)

                    g_dict = tbl["gene_name"].combine_chunks().dictionary_encode()
                    g_lut = np.asarray(
                        [
                            raw_to_canon.get(str(g or "").strip().upper(), -1)
                            for g in g_dict.dictionary.to_pylist()
                        ],
                        dtype=np.int32,
                    )
                    row_gidx = g_lut[g_dict.indices.to_numpy(zero_copy_only=False)]

                    d_dict = tbl["drug"].combine_chunks().dictionary_encode()
                    d_vals = [str(x or "").strip() for x in d_dict.dictionary.to_pylist()]
                    d_idx_col = d_dict.indices.to_numpy(zero_copy_only=False)

                    c_col = (
                        tbl["concentration"]
                        .to_numpy(zero_copy_only=False)
                        .astype(np.float64, copy=False)
                    )
                    bm_col = (
                        tbl["baseMean"]
                        .to_numpy(zero_copy_only=False)
                        .astype(np.float64, copy=False)
                    )
                    lfc_col = (
                        tbl["log2FoldChange"]
                        .to_numpy(zero_copy_only=False)
                        .astype(np.float64, copy=False)
                    )
                    del tbl, cl_dict, g_dict, d_dict

                    seen_in_this_shard: set[str] = set()
                    for local_cl_i, cl in enumerate(cl_names_in_shard):
                        if not cl:
                            continue
                        if cl in flushed_this_run:
                            raise RuntimeError(
                                f"Non-contiguous Tahoe PyDESeq2 shard stream: cell line {cl!r} "
                                f"reappeared in shard {sidx} after already being flushed."
                            )
                        if cl in completed_lines:
                            continue
                        seen_in_this_shard.add(cl)
                        cl_mask = (cl_idx_col == local_cl_i) & (row_gidx >= 0)
                        if not np.any(cl_mask):
                            continue

                        state = active_lines.get(cl)
                        if state is None:
                            state = {
                                "first_shard": sidx,
                                "last_shard": sidx,
                                "missed_shards": 0,
                                "cond_to_idx": {},
                                "cond_list": [],
                                "lfc_sums": [],
                                "lfc_cnts": [],
                                "bm_sum": np.zeros(g_len, dtype=np.float64),
                                "bm_cnt": np.zeros(g_len, dtype=np.int32),
                                "bm_rows": [],
                            }
                            active_lines[cl] = state
                        state["last_shard"] = sidx
                        state["missed_shards"] = 0

                        # Fast vectorized bincount accumulation of finite baseMean >= 0.0
                        bm_ok_mask = cl_mask & np.isfinite(bm_col) & (bm_col >= 0.0)
                        if np.any(bm_ok_mask):
                            g_bm = row_gidx[bm_ok_mask]
                            v_bm = bm_col[bm_ok_mask]
                            state["bm_sum"] += np.bincount(g_bm, weights=v_bm, minlength=g_len)
                            state["bm_cnt"] += np.bincount(g_bm, minlength=g_len).astype(np.int32)
                            if len(state["bm_rows"]) < 64:
                                bm_snap = np.full(g_len, np.nan, dtype=np.float32)
                                bm_snap[g_bm] = v_bm.astype(np.float32, copy=False)
                                state["bm_rows"].append(bm_snap)

                        # Accumulate PyDESeq2 log2FoldChange strictly where baseMean > 0 & finite
                        de_mask = (
                            cl_mask
                            & np.isfinite(c_col)
                            & (c_col > 0.0)
                            & np.isfinite(bm_col)
                            & (bm_col > 0.0)
                            & np.isfinite(lfc_col)
                        )
                        if not np.any(de_mask):
                            continue

                        d_sub = d_idx_col[de_mask].astype(np.int64, copy=False)
                        c_sub = c_col[de_mask]
                        g_sub = row_gidx[de_mask]
                        lfc_sub = lfc_col[de_mask]

                        c_snap = c_sub.copy()
                        for d0 in TAHOE_DOSES:
                            c_snap = np.where(np.abs(c_snap - d0) <= 1e-4, d0, c_snap)

                        # Vectorized grouping by (drug_idx, snapped_conc) via single sort
                        c_code = np.round(c_snap * 10000.0).astype(np.int64)
                        pair_key = (d_sub << 24) | (c_code & 0xFFFFFF)
                        order = np.argsort(pair_key, kind="mergesort")
                        pk_s = pair_key[order]
                        d_s = d_sub[order]
                        c_s = c_snap[order]
                        g_s = g_sub[order]
                        lfc_s = lfc_sub[order]

                        splits = np.flatnonzero(np.diff(pk_s)) + 1
                        starts = np.concatenate(([0], splits))
                        ends = np.concatenate((splits, [pk_s.size]))

                        cond_to_idx: dict[tuple[str, float], int] = state["cond_to_idx"]
                        cond_list: list[tuple[str, float]] = state["cond_list"]
                        lfc_sums: list[NDArray[np.float32]] = state["lfc_sums"]
                        lfc_cnts: list[NDArray[np.uint16]] = state["lfc_cnts"]

                        for st_i, en_i in zip(starts.tolist(), ends.tolist(), strict=True):
                            drug = d_vals[int(d_s[st_i])]
                            if not drug or drug.upper() in ("DMSO", "DMSO_TF", "DMSO_T0"):
                                continue
                            conc = float(c_s[st_i])
                            key = (drug, conc)
                            ridx = cond_to_idx.get(key)
                            if ridx is None:
                                ridx = len(cond_list)
                                cond_to_idx[key] = ridx
                                cond_list.append(key)
                                lfc_sums.append(np.zeros(g_len, dtype=np.float32))
                                lfc_cnts.append(np.zeros(g_len, dtype=np.uint16))
                            gg = g_s[st_i:en_i]
                            lf = lfc_s[st_i:en_i]
                            lfc_sums[ridx] += np.bincount(
                                gg, weights=lf, minlength=g_len
                            ).astype(np.float32)
                            lfc_cnts[ridx] += np.bincount(gg, minlength=g_len).astype(np.uint16)

                    del cl_idx_col, row_gidx, d_idx_col, c_col, bm_col, lfc_col

                    # Flush any active cell line absent for >= 2 consecutive shards
                    to_flush: list[str] = []
                    for cl, st in active_lines.items():
                        if cl not in seen_in_this_shard:
                            st["missed_shards"] += 1
                            if st["missed_shards"] >= 2:
                                to_flush.append(cl)

                    for cl in to_flush:
                        st = active_lines.pop(cl)
                        _flush_tahoe_line_checkpoint(cl, st, g_len=g_len, line_dir=line_dir)
                        flushed_this_run.add(cl)
                        completed_lines[cl] = {
                            "first_shard": st["first_shard"],
                            "last_shard": st["last_shard"],
                            "n_conditions": len(st["cond_list"]),
                        }
                        print(
                            f"  [tahoe_100m_full] Flushed {cl} "
                            f"(shards {st['first_shard']}..{st['last_shard']}, "
                            f"conds={len(st['cond_list'])}, total_done={len(completed_lines)})",
                            flush=True,
                        )
                        if smoke_max_lines is not None and len(completed_lines) >= smoke_max_lines:
                            stop_early = True
                            break

                    if not active_lines:
                        progress["last_fully_closed_shard"] = sidx
                    else:
                        min_open = min(int(st["first_shard"]) for st in active_lines.values())
                        progress["last_fully_closed_shard"] = max(
                            int(progress.get("last_fully_closed_shard", -1)),
                            min_open - 1,
                        )
                    progress["completed_lines"] = completed_lines
                    progress["shards_processed"] = sidx + 1
                    if to_flush or (sidx % 20 == 0):
                        write_json_strict(progress_path, progress)

                # Cancel remaining prefetched futures on smoke early stop
                for fut in pending.values():
                    fut.cancel()
        finally:
            shared_client.close()

        # Flush remaining active lines at stream end (unless stopped early by smoke cap)
        if not stop_early:
            for cl in sorted(list(active_lines.keys())):
                st = active_lines.pop(cl)
                _flush_tahoe_line_checkpoint(cl, st, g_len=g_len, line_dir=line_dir)
                completed_lines[cl] = {
                    "first_shard": st["first_shard"],
                    "last_shard": st["last_shard"],
                    "n_conditions": len(st["cond_list"]),
                }
            progress["last_fully_closed_shard"] = TAHOE_PYDESEQ2_N_SHARDS - 1
            progress["completed_lines"] = completed_lines
            write_json_strict(progress_path, progress)

    # ------------------------------------------------------------------
    # Pan-Line Aggregation Across Completed Cell-Line Checkpoints
    # ------------------------------------------------------------------
    sorted_lines = sorted(completed_lines.keys())
    if smoke_max_lines is not None:
        sorted_lines = sorted_lines[:smoke_max_lines]
    if not sorted_lines:
        raise RuntimeError("No completed Tahoe cell-line checkpoints available to build pack.")

    # Pass 1: discover union of (drug, dose_um) conditions and collect per-line median baseMean
    all_conds_set: set[tuple[str, float]] = set()
    line_base_means: list[NDArray[np.float32]] = []
    line_cond_maps: list[dict[tuple[str, float], int]] = []
    line_has_finite_rows: list[NDArray[np.bool_]] = []

    for cl in sorted_lines:
        with np.load(line_dir / f"{cl}.npz", allow_pickle=False) as zf:
            c_drugs = [str(x) for x in zf["cond_drugs"].tolist()]
            c_doses = [float(x) for x in zf["cond_doses"].tolist()]
            l_bm = np.array(zf["median_base_mean"], dtype=np.float32, copy=True)
            l_fin = np.array(zf["row_has_finite"], dtype=np.bool_, copy=True)
        cmap: dict[tuple[str, float], int] = {}
        for idx, (d, c) in enumerate(zip(c_drugs, c_doses, strict=True)):
            key = (d, c)
            cmap[key] = idx
            all_conds_set.add(key)
        line_cond_maps.append(cmap)
        line_base_means.append(l_bm)
        line_has_finite_rows.append(l_fin)

    cond_list_all = sorted(all_conds_set, key=lambda x: (x[0].lower(), x[1]))
    m_total = len(cond_list_all)
    n_lines = len(sorted_lines)

    # Compute Tara-pure log1p basal_expr (Ajuste #1 — anti-overflow float16!)
    basal_mean, basal_frac, basal_mask = compute_log1p_basal_from_medians(
        np.vstack(line_base_means)
    )
    del line_base_means

    # Pass 2: compute pan-line Tukey's Trimean in gene chunks (peak RAM < 2 GB!)
    gene_de_pan = np.full((m_total, g_len), np.nan, dtype=np.float16)
    pert_line_measured = np.zeros((m_total, n_lines), dtype=np.bool_)
    for l_idx, (cmap, l_fin) in enumerate(zip(line_cond_maps, line_has_finite_rows, strict=True)):
        for p_idx, ckey in enumerate(cond_list_all):
            r_in = cmap.get(ckey)
            if r_in is not None and bool(l_fin[r_in]):
                pert_line_measured[p_idx, l_idx] = True

    chunk_g = 2048
    for g0 in range(0, g_len, chunk_g):
        g1 = min(g_len, g0 + chunk_g)
        cw = g1 - g0
        stack = np.full((n_lines, m_total, cw), np.nan, dtype=np.float32)
        for l_idx, cl in enumerate(sorted_lines):
            cmap = line_cond_maps[l_idx]
            with np.load(line_dir / f"{cl}.npz", allow_pickle=False) as zf:
                z_sub = np.array(zf["z_col_row"][:, g0:g1], dtype=np.float32, copy=True)
            for p_idx, ckey in enumerate(cond_list_all):
                r_in = cmap.get(ckey)
                if r_in is not None:
                    stack[l_idx, p_idx, :] = z_sub[r_in]
            del z_sub
        # Apply fast_nan_trimean_axis0 per perturbation row across the L lines
        for p_idx in range(m_total):
            gene_de_pan[p_idx, g0:g1] = fast_nan_trimean_axis0(stack[:, p_idx, :]).astype(
                np.float16
            )
        del stack
        gc.collect()

    # Pass 3: deterministic G_sub=3,000 selection + compact CellLineStatsLayer
    line_gene_indices = select_compact_gene_indices(
        canon_genes,
        gene_de_pan,
        progeny_tsv_path,
        TAHOE_G_SUB,
    )
    g_sub_actual = int(line_gene_indices.shape[0])
    n_pairs = int(np.sum(pert_line_measured))
    pair_p = np.empty(n_pairs, dtype=np.int32)
    pair_l = np.empty(n_pairs, dtype=np.int32)
    pair_de = np.full((n_pairs, g_sub_actual), np.nan, dtype=np.float16)

    cursor = 0
    for l_idx, cl in enumerate(sorted_lines):
        cmap = line_cond_maps[l_idx]
        with np.load(line_dir / f"{cl}.npz", allow_pickle=False) as zf:
            z_all = np.array(zf["z_col_row"], dtype=np.float16, copy=True)
        for p_idx in np.flatnonzero(pert_line_measured[:, l_idx]).tolist():
            r_in = cmap[cond_list_all[p_idx]]
            pair_p[cursor] = p_idx
            pair_l[cursor] = l_idx
            pair_de[cursor] = z_all[r_in, line_gene_indices]
            cursor += 1
        del z_all
    assert cursor == n_pairs

    cell_line_stats = CellLineStatsLayer(
        cell_lines=tuple(sorted_lines),
        perturbation_line_measured=pert_line_measured,
        pair_perturbation_idx=pair_p,
        pair_line_idx=pair_l,
        pair_de=pair_de,
        line_gene_indices=line_gene_indices,
    )

    # Pass 4: 3-source commercial_safe metadata + EmeraldBay-only (or opt-in NC PRISM) viability
    meta_cache_dir = staging_root / "metadata"
    tahoe_drug_meta_path = v2_gates_cache / "tahoe_meta" / "drug_metadata.parquet"
    tahoe_rows = pq.read_table(tahoe_drug_meta_path).to_pylist()
    enriched_tahoe = meta_etl.enrich_drug_table(
        tahoe_rows,
        primary_source_tag="tahoe",
        cache_dir=meta_cache_dir,
        offline=offline,
        bridge=active_bridge,
    )

    eb_dir = v2_s0_cache / "emeraldbay"
    eb_drug_rows = pq.read_table(eb_dir / "drug_metadata.parquet").to_pylist()
    eb_chem = meta_etl.compute_rdkit_chemistry(
        {
            str(r["drug"]).strip(): str(r.get("canonical-smiles") or "").strip() or None
            for r in eb_drug_rows
            if r.get("drug")
        },
        allow_missing_rdkit=False,
    )
    eb_name_to_ik14 = {k: v.get("inchikey14") for k, v in eb_chem.items()}
    _eb_by_cond, eb_by_name, eb_by_ik14 = meta_etl.load_emeraldbay_viability_tables(
        eb_dir / "summary_statistics.parquet",
        drug_name_to_ik14=eb_name_to_ik14,
    )

    prism_by_name = (
        meta_etl.load_prism_24q2_viability_lookup(
            v2_s0_cache / "prism",
            allow_non_commercial=allow_non_commercial,
        )
        if include_prism_24q2
        else None
    )

    perturbations: list[PackPerturbationInput] = []
    seen_pids: set[str] = set()
    for drug, dose in cond_list_all:
        base_pid = f"tahoe_{_slugify(drug)}_{dose:g}uM"
        pid = base_pid
        suffix = 2
        while pid in seen_pids:
            pid = f"{base_pid}_{suffix}"
            suffix += 1
        seen_pids.add(pid)

        enr = enriched_tahoe.get(drug)
        perturbations.append(
            PackPerturbationInput(
                perturbation_id=pid,
                name=f"{drug} ({dose:g} uM)",
                modality="small_molecule",
                dose_um=float(dose),
                cell_line_scope="pan_solid",
                smiles_canonical=enr.smiles_canonical if enr else None,
                inchikey=enr.inchikey if enr else None,
                murcko_scaffold=enr.murcko_scaffold if enr else None,
                scaffold_cluster_id=enr.scaffold_cluster_id if enr else None,
                moa=enr.moa if enr else None,
                clinical_phase=enr.clinical_phase if enr else None,
                known_targets=enr.known_targets if enr else (),
                metadata_source=enr.metadata_source if enr else "tahoe",
            )
        )

    viability_rows = meta_etl.build_tahoe_viability_rows(
        [d for d, _c in cond_list_all],
        enriched_tahoe,
        emeraldbay_by_name=eb_by_name,
        emeraldbay_by_ik14=eb_by_ik14,
        perturbation_doses=[float(c) for _d, c in cond_list_all],
        include_prism_24q2=include_prism_24q2,
        allow_non_commercial=allow_non_commercial,
        prism_by_name=prism_by_name,
    )

    meta_etl.assert_commercial_safe_metadata(
        perturbations,
        license_tier=license_tier,
        viability_rows=viability_rows,
        upstream_license=upstream_license,
        attribution=attribution,
    )

    check_free_disk_gb(pack_root)
    out_dir = pack_root / "tahoe_100m_full" / PACK_VERSION
    builder = PackBuilder(id_bridge=active_bridge)
    n_viab_meas = sum(1 for v in viability_rows if v.viability_status == "measured")
    tahoe_compound_keys = tuple(
        (
            p.inchikey[:14]
            if p.inchikey and len(p.inchikey) >= 14
            else meta_etl.normalize_drug_name(re.sub(r"\s*\([^)]*uM\)\s*$", "", p.name))
        )
        for p in perturbations
    )
    result = builder.build(
        pack_id="tahoe_100m_full",
        version=PACK_VERSION,
        output_dir=out_dir,
        gene_de=gene_de_pan,
        genes=canon_genes,
        perturbations=perturbations,
        evidence_tier="experimental_direct",
        license_tier=license_tier,
        upstream_license=upstream_license,
        attribution=attribution,
        gene_de_dtype="float16",
        cell_lines=sorted_lines,
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        cell_line_stats=cell_line_stats,
        viability_rows=viability_rows,
        szalai_hook=make_szalai_hook(),
        null_builder_hook=make_null_builder_hook(
            compound_keys=tahoe_compound_keys,
            genes=canon_genes,
        ),
        pathway_activity_hook=make_pathway_activity_hook(),
        gene_namespace="symbol",
        ambiguity_policy="prefer_protein_coding",
        extra_metadata={
            "etl_source": "tahoe_100m_pydeseq2",
            "upstream_repo": TAHOE_100M_REPO,
            "upstream_revision": TAHOE_100M_REV,
            "normalization": "within_line_col_then_row_zscore_then_pan_tukey_trimean",
            "basal_mean_scale": "log1p(median_pan_line_pydeseq2_baseMean)",
            "cell_line_stats_g_sub": g_sub_actual,
            "n_viability_measured_rows": n_viab_meas,
            "n_viability_not_measured_rows": len(viability_rows) - n_viab_meas,
            "include_prism_24q2": bool(include_prism_24q2),
            "smoke_max_lines": smoke_max_lines,
            "v2_s4_hooks_pending": False,
        },
        overwrite=overwrite,
    )
    return result


# ---------------------------------------------------------------------------
# Packs 2 & 3: Replogle 2022 K562 & RPE1 (CRISPRi Bulk, Tara +inf Audit)
# ---------------------------------------------------------------------------


def parse_replogle_obs_gene_symbol(raw_label: str) -> str | None:
    """Parse target gene symbol from Replogle ``{id}_{SYMBOL}_{PROMOTER}_{ENSG|nan}``."""
    cleaned = str(raw_label or "").strip()
    if not cleaned or "non-targeting" in cleaned.lower():
        return None
    parts = cleaned.split("_")
    if len(parts) >= 4 and (
        parts[-1].upper().startswith("ENSG")
        or parts[-1].upper().startswith("ENSMUSG")
        or parts[-1].lower() == "nan"
    ):
        sym = "_".join(parts[1:-2]).strip().upper()
        return sym or None
    if len(parts) >= 2:
        sym = parts[1].strip().upper()
        return sym or None
    return cleaned.upper() or None


def _read_raw_h5ad_posinf_mask(h5ad_path: Path) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Lazily read raw ``+inf`` and ``-inf`` boolean masks from ``.h5ad`` ``X`` dataset."""
    from phenocel.io.h5ad import _import_h5py  # noqa: PLC2701

    h5py = _import_h5py()
    with h5py.File(h5ad_path, "r") as fh:
        x_raw = np.asarray(fh["X"][:], dtype=np.float32)
    return np.isposinf(x_raw), np.isneginf(x_raw)


def build_replogle_pack_from_h5ad(
    *,
    h5ad_path: Path,
    pack_id: Literal["replogle_k562", "replogle_rpe1"],
    cell_line_name: Literal["K562", "RPE1"],
    output_dir: Path,
    expected_md5: str | None = None,
    bridge: IdBridge | None = None,
    overwrite: bool = True,
) -> PackBuildResult:
    """Build a ``commercial_safe`` Replogle 2022 CRISPRi Pack v2 directly from an ``.h5ad`` file."""
    from phenocel.io.h5ad import load_h5ad

    if not h5ad_path.is_file():
        raise FileNotFoundError(f"Replogle .h5ad not found: {h5ad_path}")
    if expected_md5 is not None:
        got_md5 = compute_md5(h5ad_path)
        if got_md5.lower() != expected_md5.lower():
            raise ValueError(
                f"MD5 mismatch for {h5ad_path.name}: got {got_md5}, expected {expected_md5}"
            )

    active_bridge = bridge or get_default_id_bridge()
    loaded = load_h5ad(
        h5ad_path,
        normalize_ids=True,
        bridge=active_bridge,
        ambiguity_policy="prefer_protein_coding",
        duplicate_policy="mean",
    )

    # Track raw +inf/-inf positions across var columns aligned to loaded.var_genes
    raw_pos_inf, raw_neg_inf = _read_raw_h5ad_posinf_mask(h5ad_path)
    var_entries, _var_rep = active_bridge.resolve_many(
        loaded.var_names_raw,
        ambiguity_policy="prefer_protein_coding",
    )
    var_groups: dict[str, list[int]] = {}
    for col_j, ent in enumerate(var_entries):
        if ent.hgnc_symbol is not None:
            var_groups.setdefault(ent.hgnc_symbol, []).append(col_j)

    g_len = len(loaded.var_genes)
    n_obs = int(loaded.matrix.shape[0])
    posinf_aligned = np.zeros((n_obs, g_len), dtype=np.bool_)
    neginf_aligned = np.zeros((n_obs, g_len), dtype=np.bool_)
    for out_j, sym in enumerate(loaded.var_genes):
        cidxs = var_groups.get(sym) or []
        if len(cidxs) == 1:
            posinf_aligned[:, out_j] = raw_pos_inf[:, cidxs[0]]
            neginf_aligned[:, out_j] = raw_neg_inf[:, cidxs[0]]
        elif len(cidxs) > 1:
            posinf_aligned[:, out_j] = np.all(raw_pos_inf[:, cidxs], axis=1)
            neginf_aligned[:, out_j] = np.all(raw_neg_inf[:, cidxs], axis=1)

    # Align var["mean"] -> canonical deduplicated var_genes via Tara-masked mean
    basal_mean: NDArray[np.float16] | None = None
    basal_frac: NDArray[np.float16] | None = None
    basal_mask: NDArray[np.bool_] | None = None
    if "mean" in loaded.var_columns:
        raw_vm = np.asarray(
            [np.nan if v is None else float(v) for v in loaded.var_columns["mean"]],
            dtype=np.float64,
        )
        aligned_vm = np.full(g_len, np.nan, dtype=np.float64)
        for out_j, sym in enumerate(loaded.var_genes):
            cidxs = var_groups.get(sym) or []
            vals = raw_vm[cidxs]
            fin = vals[np.isfinite(vals) & (vals >= 0.0)]
            if fin.size > 0:
                aligned_vm[out_j] = float(np.mean(fin))
        basal_mask = np.isfinite(aligned_vm)
        basal_mean = np.full(g_len, np.nan, dtype=np.float16)
        basal_mean[basal_mask] = aligned_vm[basal_mask].astype(np.float16)
        basal_frac = np.full(g_len, np.nan, dtype=np.float16)  # Tara: not_measured!

    # Exclude non-targeting & core_control rows; collapse multi-transcript perturbations by target
    obs_labels = loaded.obs_columns.get("gene_transcript") or list(loaded.obs_names)
    core_ctrl = loaded.obs_columns.get("core_control") or [False] * n_obs

    target_groups: dict[str, list[int]] = {}
    n_excluded_controls = 0
    for row_i, (raw_lab, is_ctrl) in enumerate(zip(obs_labels, core_ctrl, strict=True)):
        lab_str = str(raw_lab or "")
        if bool(is_ctrl) or "non-targeting" in lab_str.lower():
            n_excluded_controls += 1
            continue
        raw_sym = parse_replogle_obs_gene_symbol(lab_str)
        if raw_sym is None:
            n_excluded_controls += 1
            continue
        ent = active_bridge.resolve(
            raw_sym,
            namespace="symbol",
            ambiguity_policy="prefer_protein_coding",
        )
        canon_target = ent.hgnc_symbol if ent.hgnc_symbol is not None else raw_sym
        target_groups.setdefault(canon_target, []).append(row_i)

    sorted_targets = sorted(target_groups.keys())
    m_out = len(sorted_targets)
    collapsed_mat = np.full((m_out, g_len), np.nan, dtype=np.float32)

    n_all_transcript_posinf = 0
    n_partial_transcript_posinf = 0
    for out_i, tgt in enumerate(sorted_targets):
        ridxs = target_groups[tgt]
        block = loaded.matrix[ridxs, :]  # non-finite already NaN from load_h5ad!
        pi_block = posinf_aligned[ridxs, :]
        ni_block = neginf_aligned[ridxs, :]

        fin = np.isfinite(block)
        cnt = np.sum(fin, axis=0)
        safe_sum = np.where(fin, block, np.float32(0.0)).sum(axis=0)
        ok = cnt > 0
        collapsed_mat[out_i, ok] = (safe_sum[ok] / cnt[ok]).astype(np.float32)

        # Preserve all-transcript +inf/-inf into PackBuilder so manifest sanitized_nonfinite_audit
        # directly audits +inf -> NaN (never 0.0) while finite replicates remain unpoisoned!
        all_pi = np.all(pi_block, axis=0) & (~ok)
        all_ni = np.all(ni_block, axis=0) & (~ok)
        partial_pi = np.any(pi_block, axis=0) & ok
        n_all_transcript_posinf += int(np.sum(all_pi))
        n_partial_transcript_posinf += int(np.sum(partial_pi))
        if np.any(all_pi):
            collapsed_mat[out_i, all_pi] = np.float32(np.inf)
        if np.any(all_ni):
            collapsed_mat[out_i, all_ni] = np.float32(-np.inf)

    perturbations = [
        PackPerturbationInput(
            perturbation_id=f"{pack_id}_{tgt}",
            name=f"{tgt} CRISPRi ({cell_line_name})",
            modality="crispr_knockdown",
            dose_um=None,
            cell_line_scope=cell_line_name,
            known_targets=(tgt,),
            metadata_source="replogle_2022_figshare_20029387",
            n_lines_measured=1,
        )
        for tgt in sorted_targets
    ]

    upstream_license = "CC-BY-4.0"
    attribution = (
        f"Replogle et al. 2022 Cell (Perturb-seq {cell_line_name} normalized bulk, "
        "Figshare Plus DOI 10.25452/figshare.plus.20029387.v1, CC-BY-4.0)"
    )
    meta_etl.assert_commercial_safe_metadata(
        perturbations,
        license_tier="commercial_safe",
        upstream_license=upstream_license,
        attribution=attribution,
    )

    check_free_disk_gb(output_dir.parent)
    builder = PackBuilder(id_bridge=active_bridge)
    nf = loaded.nonfinite_audit
    return builder.build(
        pack_id=pack_id,
        version=PACK_VERSION,
        output_dir=output_dir,
        gene_de=collapsed_mat,
        genes=loaded.var_genes,
        perturbations=perturbations,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license=upstream_license,
        attribution=attribution,
        gene_de_dtype="float16",
        cell_lines=[cell_line_name],
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        szalai_hook=make_szalai_hook(),
        null_builder_hook=make_null_builder_hook(genes=loaded.var_genes),
        pathway_activity_hook=make_pathway_activity_hook(),
        gene_namespace="symbol",
        ambiguity_policy="prefer_protein_coding",
        extra_metadata={
            "etl_source": "replogle_2022_normalized_bulk_h5ad",
            "source_filename": h5ad_path.name,
            "source_md5": expected_md5 or compute_md5(h5ad_path),
            "n_obs_raw": n_obs,
            "n_obs_excluded_controls": n_excluded_controls,
            "n_obs_targeting_kept": n_obs - n_excluded_controls,
            "n_unique_target_genes": m_out,
            "basal_mean_scale": "replogle_var_mean_native",
            "upstream_h5ad_nonfinite_audit": {
                "n_total_entries": nf.n_total_entries,
                "n_nan": nf.n_nan,
                "n_pos_inf": nf.n_pos_inf,
                "n_neg_inf": nf.n_neg_inf,
                "n_reclassified_to_not_measured": nf.n_reclassified_to_not_measured,
                "affected_genes": dict(nf.affected_genes),
                "n_targeting_all_transcripts_pos_inf": n_all_transcript_posinf,
                "n_targeting_partial_transcripts_pos_inf_masked": n_partial_transcript_posinf,
                "n_imputed_to_zero": 0,
            },
            "v2_s4_hooks_pending": False,
        },
        overwrite=overwrite,
    )


# ---------------------------------------------------------------------------
# Pack 4: EmeraldBay Raw-UMI Pseudobulk + Median-of-Ratios Normalization
# ---------------------------------------------------------------------------


def compute_emeraldbay_normalized_lfc(
    sum_counts_t: NDArray[np.floating[Any]],
    total_umi_t: float,
    n_cells_t: int,
    sum_counts_c: NDArray[np.floating[Any]],
    total_umi_c: float,
    n_cells_c: int,
    *,
    min_cells: int = EMERALDBAY_MIN_CELLS,
) -> tuple[NDArray[np.float64], float]:
    """Compute library-size-normalized EmeraldBay ``log2FC`` (CPM + median-of-ratios vs DMSO_TF).

    Implements Ajuste #3:
    - Requires ``n_cells_t >= min_cells`` and ``n_cells_c >= min_cells`` (otherwise all ``NaN``).
    - Converts raw pseudobulk UMI sums to CPM using exact full-transcriptome ``total_umi``.
    - Estimates a DESeq2-style median-of-ratios size factor ``sf`` across stably expressed
      genes (``cpm_c >= P25(cpm_c > 0)`` and ``cpm_t > 0``) to remove global library-size
      composition shifts (e.g. from cytotoxic transcriptional shutdown).
    - Computes scale-anchored ``log2((norm_t + eps_l) / (cpm_c + eps_l))`` with
      ``eps_l = 0.10 * median(cpm_c > 0)``, masking unexpressed genes
      (``norm_t == 0`` AND ``cpm_c < P10(cpm_c > 0)``) strictly to ``NaN`` (Tara Rule).
    Returns ``(lfc_vector, size_factor)``.
    """
    ct = np.asarray(sum_counts_t, dtype=np.float64)
    cc = np.asarray(sum_counts_c, dtype=np.float64)
    g_len = int(ct.shape[0])
    nan_vec = np.full(g_len, np.nan, dtype=np.float64)

    if (
        int(n_cells_t) < int(min_cells)
        or int(n_cells_c) < int(min_cells)
        or not math.isfinite(float(total_umi_t))
        or not math.isfinite(float(total_umi_c))
        or float(total_umi_t) <= 0.0
        or float(total_umi_c) <= 0.0
    ):
        return nan_vec, float("nan")

    cpm_t = (np.maximum(ct, 0.0) / float(total_umi_t)) * 1e6
    cpm_c = (np.maximum(cc, 0.0) / float(total_umi_c)) * 1e6

    pos_c = cpm_c[np.isfinite(cpm_c) & (cpm_c > 0.0)]
    if pos_c.size < 25:
        return nan_vec, float("nan")

    p10_c, p25_c, med_c = np.percentile(pos_c, [10.0, 25.0, 50.0])
    ref_mask = (cpm_c >= float(p25_c)) & (cpm_t > 0.0) & np.isfinite(cpm_t) & np.isfinite(cpm_c)
    if int(np.sum(ref_mask)) >= 25:
        ratios = cpm_t[ref_mask] / cpm_c[ref_mask]
        sf = float(np.median(ratios))
        if not math.isfinite(sf) or sf <= 0.0:
            sf = 1.0
    else:
        sf = 1.0

    norm_t = cpm_t / sf
    eps_l = max(PSEUDOCOUNT_C_EPS * float(med_c), 1e-12)
    lfc = np.log2((norm_t + eps_l) / (cpm_c + eps_l))

    unmeasured = (norm_t <= 0.0) & (cpm_c < float(p10_c))
    lfc = np.where(unmeasured | (~np.isfinite(lfc)), np.nan, lfc)
    return lfc, sf


def _accumulate_emeraldbay_shard(
    tbl: pa.Table,
    *,
    cond_to_idx: Mapping[str, int],
    line_to_idx: Mapping[str, int],
    dmso_tf_idx: int,
    token_to_vocab: NDArray[np.int32],
    is_real_gene_token: NDArray[np.bool_],
    sum_counts: NDArray[np.float32],
    total_umi: NDArray[np.float64],
    n_cells: NDArray[np.int64],
    dmso_expr_cells: NDArray[np.int64],
    compute_scale_stats: bool = False,
) -> tuple[int, dict[str, Any] | None]:
    """Vectorized zero-copy Arrow accumulation of one EmeraldBay raw-UMI shard into RAM buffers."""
    n_rows = int(tbl.num_rows)
    if n_rows == 0:
        return 0, None

    cond_dict = tbl["drugname_drugconc"].combine_chunks().dictionary_encode()
    cond_lut = np.asarray(
        [cond_to_idx.get(str(s or "").strip(), -1) for s in cond_dict.dictionary.to_pylist()],
        dtype=np.int32,
    )
    row_cidx = cond_lut[cond_dict.indices.to_numpy(zero_copy_only=False)]

    line_dict = tbl["cell_line"].combine_chunks().dictionary_encode()
    line_lut = np.asarray(
        [line_to_idx.get(str(s or "").strip(), -1) for s in line_dict.dictionary.to_pylist()],
        dtype=np.int32,
    )
    row_lidx = line_lut[line_dict.indices.to_numpy(zero_copy_only=False)]

    genes_arr = tbl["genes"].combine_chunks()
    expr_arr = tbl["expressions"].combine_chunks()
    offsets = genes_arr.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    g_flat = genes_arr.values.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    e_flat = expr_arr.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    max_tid = int(token_to_vocab.shape[0]) - 1

    # Guard against special CLS/padding tokens outside valid gene_metadata token_ids
    in_range = (g_flat >= 0) & (g_flat <= max_tid)
    safe_tid = np.where(in_range, g_flat, 0)
    valid_gene_mask = in_range & is_real_gene_token[safe_tid] & np.isfinite(e_flat) & (e_flat > 0.0)
    valid_e = np.where(valid_gene_mask, e_flat, 0.0)

    lengths = np.diff(offsets)
    nonempty_rows = lengths > 0
    cell_umi = np.zeros(n_rows, dtype=np.float64)
    if np.any(nonempty_rows):
        ne_idx = np.flatnonzero(nonempty_rows)
        # np.add.reduceat over strictly increasing offsets for non-empty rows
        starts = offsets[ne_idx]
        ends = offsets[ne_idx + 1]
        # Fast contiguous reduceat when all cells non-empty (normal case)
        if ne_idx.size == n_rows:
            cell_umi = np.add.reduceat(valid_e, offsets[:-1])
        else:
            csum = np.empty(valid_e.size + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(valid_e, out=csum[1:])
            cell_umi[ne_idx] = csum[ends] - csum[starts]

    scale_stats: dict[str, Any] | None = None
    if compute_scale_stats and np.any(valid_gene_mask):
        sample_e = e_flat[valid_gene_mask]
        int_frac = float(np.mean(np.isclose(sample_e, np.round(sample_e), atol=1e-6)))
        pos_umi = cell_umi[cell_umi > 0.0]
        scale_stats = {
            "integer_frac": int_frac,
            "min_expr": float(np.min(sample_e)),
            "max_expr": float(np.max(sample_e)),
            "median_cell_sum": float(np.median(pos_umi)) if pos_umi.size > 0 else 0.0,
            "n_cells_audited": int(n_rows),
            "normalization": "cpm_plus_median_of_ratios",
        }

    # Update per-(cond, line) cell counts and total UMI via fast bincount
    n_c_tot, n_l_tot, g_len = sum_counts.shape
    valid_row = (row_cidx >= 0) & (row_lidx >= 0) & (cell_umi > 0.0)
    if np.any(valid_row):
        vr_c = row_cidx[valid_row].astype(np.int64, copy=False)
        vr_l = row_lidx[valid_row].astype(np.int64, copy=False)
        flat_cl = vr_c * n_l_tot + vr_l
        n_cells += np.bincount(flat_cl, minlength=n_c_tot * n_l_tot).reshape(n_c_tot, n_l_tot)
        total_umi += np.bincount(
            flat_cl, weights=cell_umi[valid_row], minlength=n_c_tot * n_l_tot
        ).reshape(n_c_tot, n_l_tot)

    # Expand per-row (cond, line) across flattened sparse gene entries in C
    elem_row_c = np.repeat(row_cidx, lengths)
    elem_row_l = np.repeat(row_lidx, lengths)
    elem_vocab = np.where(in_range, token_to_vocab[safe_tid], -1)

    keep = valid_gene_mask & (elem_row_c >= 0) & (elem_row_l >= 0) & (elem_vocab >= 0)
    if np.any(keep):
        kc = elem_row_c[keep].astype(np.int64, copy=False)
        kl = elem_row_l[keep].astype(np.int64, copy=False)
        kv = elem_vocab[keep]
        ke = e_flat[keep]
        pair_ids = kc * n_l_tot + kl
        order = np.argsort(pair_ids, kind="mergesort")
        pids_s = pair_ids[order]
        kv_s = kv[order]
        ke_s = ke[order]
        splits = np.flatnonzero(np.diff(pids_s)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [pids_s.size]))
        for st_i, en_i in zip(starts.tolist(), ends.tolist(), strict=True):
            pid = int(pids_s[st_i])
            c_i, l_i = divmod(pid, n_l_tot)
            sum_counts[c_i, l_i] += np.bincount(
                kv_s[st_i:en_i], weights=ke_s[st_i:en_i], minlength=g_len
            ).astype(np.float32)

    # Track DMSO_TF expressed cell fraction per canonical gene (deduplicated per cell & valid_row)
    dmso_rows_added = int(np.sum(valid_row & (row_cidx == dmso_tf_idx)))
    if dmso_rows_added > 0:
        elem_valid_row = np.repeat(valid_row, lengths)
        dmso_keep = (
            valid_gene_mask
            & elem_valid_row
            & (elem_row_c == dmso_tf_idx)
            & (elem_vocab >= 0)
        )
        if np.any(dmso_keep):
            elem_cell_idx = np.repeat(np.arange(n_rows, dtype=np.int64), lengths)
            cell_vocab_key = (
                elem_cell_idx[dmso_keep] * int(g_len)
                + elem_vocab[dmso_keep].astype(np.int64, copy=False)
            )
            uniq_keys = np.unique(cell_vocab_key)
            uniq_vocab = (uniq_keys % int(g_len)).astype(np.int64, copy=False)
            dmso_expr_cells += np.bincount(uniq_vocab, minlength=g_len)

    return dmso_rows_added, scale_stats


def build_emeraldbay_pack(
    *,
    pack_root: Path = DEFAULT_PACK_ROOT,
    staging_root: Path = DEFAULT_STAGING_ROOT,
    v2_gates_cache: Path = DEFAULT_V2_GATES_CACHE,
    v2_s0_cache: Path = DEFAULT_V2_S0_CACHE,
    progeny_tsv_path: Path = DEFAULT_PROGENY_TSV,
    resume: bool = True,
    offline: bool = False,
    smoke_max_shards: int | None = None,
    max_workers: int = MAX_STREAM_WORKERS,
    overwrite: bool = True,
    bridge: IdBridge | None = None,
) -> PackBuildResult:
    """Stream EmeraldBay scRNA-seq shards in RAM and build ``emeraldbay`` Pack v2."""
    active_bridge = bridge or get_default_id_bridge()
    check_free_disk_gb(pack_root)
    check_free_disk_gb(staging_root)

    canon_genes, raw_to_canon = load_canonical_full_genome_vocab(
        vocab_json_path=v2_s0_cache / "compiled" / "gene_vocab_full.json",
        tahoe_gene_meta_path=v2_gates_cache / "tahoe_meta" / "gene_metadata.parquet",
        bridge=active_bridge,
    )
    g_len = len(canon_genes)
    canon_to_idx = {g: i for i, g in enumerate(canon_genes)}

    eb_meta_dir = v2_s0_cache / "emeraldbay"
    eb_summary_path = _fetch_small_file_cached(
        f"https://huggingface.co/datasets/{EMERALDBAY_REPO}/resolve/{EMERALDBAY_REV}/metadata/summary_statistics.parquet",
        eb_meta_dir / "summary_statistics.parquet",
        offline=offline,
        label="EmeraldBay summary_statistics.parquet",
    )
    eb_drug_meta_path = _fetch_small_file_cached(
        f"https://huggingface.co/datasets/{EMERALDBAY_REPO}/resolve/{EMERALDBAY_REV}/metadata/drug_metadata.parquet",
        eb_meta_dir / "drug_metadata.parquet",
        offline=offline,
        label="EmeraldBay drug_metadata.parquet",
    )
    eb_gene_meta_path = _fetch_small_file_cached(
        f"https://huggingface.co/datasets/{EMERALDBAY_REPO}/resolve/{EMERALDBAY_REV}/metadata/gene_metadata.parquet",
        staging_root / "metadata" / "emeraldbay_gene_metadata.parquet",
        offline=offline,
        label="EmeraldBay gene_metadata.parquet",
    )

    # Build token_id -> canonical vocab index LUT + valid token mask (symbol + Ensembl fallback)
    eb_gm_schema_cols = pq.read_schema(eb_gene_meta_path).names
    read_gm_cols = ["gene_symbol", "token_id"] + (
        ["ensembl_id"] if "ensembl_id" in eb_gm_schema_cols else []
    )
    eb_gm = pq.read_table(eb_gene_meta_path, columns=read_gm_cols)
    eb_syms = [str(s or "").strip().upper() for s in eb_gm["gene_symbol"].to_pylist()]
    eb_tids = [int(t) for t in eb_gm["token_id"].to_pylist()]
    eb_ens = (
        [str(e or "").strip().upper().split(".", 1)[0] for e in eb_gm["ensembl_id"].to_pylist()]
        if "ensembl_id" in eb_gm_schema_cols
        else ["" for _ in eb_tids]
    )
    max_tid = max(eb_tids) if eb_tids else 0
    token_to_vocab = np.full(max_tid + 1, -1, dtype=np.int32)
    is_real_gene_token = np.zeros(max_tid + 1, dtype=np.bool_)

    # Resolve any EmeraldBay symbols not directly in raw_to_canon
    missing_syms = [s for s in eb_syms if s and s not in raw_to_canon]
    if missing_syms:
        entries, _ = active_bridge.resolve_many(
            missing_syms,
            namespace="symbol",
            ambiguity_policy="prefer_protein_coding",
        )
        for rs, ent in zip(missing_syms, entries, strict=True):
            if ent.hgnc_symbol and ent.hgnc_symbol in canon_to_idx:
                raw_to_canon[rs] = canon_to_idx[ent.hgnc_symbol]

    # Ensembl fallback for unmapped EmeraldBay gene symbols (e.g. ENSG* canonical entries)
    ens_to_canon: dict[str, int] = {}
    unmapped_ens = [
        e
        for s, e in zip(eb_syms, eb_ens, strict=True)
        if e and raw_to_canon.get(s, -1) < 0
    ]
    if unmapped_ens:
        for e in unmapped_ens:
            if e in canon_to_idx:
                ens_to_canon[e] = canon_to_idx[e]
        still_missing_ens = [e for e in unmapped_ens if e not in ens_to_canon]
        if still_missing_ens:
            ens_entries, _ = active_bridge.resolve_many(
                still_missing_ens,
                namespace="ensembl",
                ambiguity_policy="prefer_protein_coding",
            )
            for rens, ent in zip(still_missing_ens, ens_entries, strict=True):
                if ent.hgnc_symbol and ent.hgnc_symbol in canon_to_idx:
                    ens_to_canon[rens] = canon_to_idx[ent.hgnc_symbol]

    for sym, ens, tid in zip(eb_syms, eb_ens, eb_tids, strict=True):
        if 0 <= tid <= max_tid:
            is_real_gene_token[tid] = True
            vidx = raw_to_canon.get(sym, -1)
            if vidx < 0 and ens:
                vidx = ens_to_canon.get(ens, -1)
            if vidx >= 0:
                token_to_vocab[tid] = vidx

    # Tara Rule (BLOCK-1): track canonical vocab indices actually measured by EmeraldBay tokens
    vocab_measured_in_assay = np.zeros(g_len, dtype=np.bool_)
    mapped_vidxs = token_to_vocab[token_to_vocab >= 0]
    if mapped_vidxs.size > 0:
        vocab_measured_in_assay[mapped_vidxs] = True

    # Enumerate exact 93 conditions (91 treatments + DMSO_TF + DMSO_T0) and 52 cell lines
    eb_ss = pq.read_table(eb_summary_path)
    all_conds_sorted = sorted({str(c).strip() for c in eb_ss["condition"].to_pylist() if c})
    all_lines_sorted = sorted({str(cl).strip() for cl in eb_ss["cell_line"].to_pylist() if cl})

    dmso_tf_cond = next(
        (c for c in all_conds_sorted if "DMSO_TF" in c),
        "[('DMSO_TF', 0.0, 'uM')]",
    )
    if dmso_tf_cond not in all_conds_sorted:
        all_conds_sorted.append(dmso_tf_cond)
        all_conds_sorted.sort()

    cond_to_idx = {c: i for i, c in enumerate(all_conds_sorted)}
    line_to_idx = {cl: i for i, cl in enumerate(all_lines_sorted)}
    dmso_tf_idx = cond_to_idx[dmso_tf_cond]
    n_conds = len(all_conds_sorted)
    n_lines = len(all_lines_sorted)

    ckpt_dir = staging_root / "emeraldbay_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_npz = ckpt_dir / "state.npz"
    ckpt_json = ckpt_dir / "progress.json"

    n_target_shards = (
        min(int(smoke_max_shards), EMERALDBAY_N_SHARDS)
        if smoke_max_shards is not None
        else EMERALDBAY_N_SHARDS
    )

    start_shard = 0
    dmso_total_cells = 0
    shard0_scale_stats: dict[str, Any] | None = None

    if resume and ckpt_npz.is_file() and ckpt_json.is_file():
        prog = json.loads(ckpt_json.read_text(encoding="utf-8"))
        start_shard = int(prog.get("next_shard", 0))
        dmso_total_cells = int(prog.get("dmso_total_cells", 0))
        shard0_scale_stats = prog.get("shard0_scale_stats")
        with np.load(ckpt_npz, allow_pickle=False) as zf:
            sum_counts = np.array(zf["sum_counts"], dtype=np.float32, copy=True)
            total_umi = np.array(zf["total_umi"], dtype=np.float64, copy=True)
            n_cells = np.array(zf["n_cells"], dtype=np.int64, copy=True)
            dmso_expr_cells = np.array(zf["dmso_expr_cells"], dtype=np.int64, copy=True)
    else:
        sum_counts = np.zeros((n_conds, n_lines, g_len), dtype=np.float32)
        total_umi = np.zeros((n_conds, n_lines), dtype=np.float64)
        n_cells = np.zeros((n_conds, n_lines), dtype=np.int64)
        dmso_expr_cells = np.zeros(g_len, dtype=np.int64)

    if start_shard < n_target_shards:
        if offline:
            raise FileNotFoundError(
                f"Offline mode active but EmeraldBay checkpoints incomplete "
                f"({start_shard}/{n_target_shards} shards in {ckpt_dir})."
            )

        eb_base_url = (
            f"https://huggingface.co/datasets/{EMERALDBAY_REPO}/resolve/"
            f"{EMERALDBAY_REV}/expression_data"
        )
        eb_cols = ["genes", "expressions", "drugname_drugconc", "cell_line"]
        n_workers = max(1, min(int(max_workers), MAX_STREAM_WORKERS))

        eb_shared_client = httpx.Client(
            timeout=httpx.Timeout(30.0, read=300.0),
            follow_redirects=True,
            limits=httpx.Limits(max_connections=6, max_keepalive_connections=6),
        )

        def _fetch_eb_shard(sidx: int) -> tuple[int, pa.Table]:
            url = f"{eb_base_url}/train-{sidx:05d}-of-{EMERALDBAY_N_SHARDS:05d}.parquet"
            raw_bytes = _http_get_bytes(url, read_timeout_s=300.0, client=eb_shared_client)
            tbl = pq.read_table(io.BytesIO(raw_bytes), columns=eb_cols)
            del raw_bytes
            return sidx, tbl

        print(
            f"[emeraldbay] Streaming expression shards {start_shard}..{n_target_shards - 1} "
            f"(workers={n_workers}, zero raw shard disk cache)",
            flush=True,
        )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                pending: dict[int, concurrent.futures.Future[tuple[int, pa.Table]]] = {}
                next_submit = start_shard

                def _refill() -> None:
                    nonlocal next_submit
                    while len(pending) < n_workers and next_submit < n_target_shards:
                        pending[next_submit] = pool.submit(_fetch_eb_shard, next_submit)
                        next_submit += 1

                _refill()
                for sidx in range(start_shard, n_target_shards):
                    if sidx not in pending:
                        pending[sidx] = pool.submit(_fetch_eb_shard, sidx)
                    fut = pending.pop(sidx)
                    _got, tbl = fut.result()
                    _refill()

                    dmso_added, s_stats = _accumulate_emeraldbay_shard(
                        tbl,
                        cond_to_idx=cond_to_idx,
                        line_to_idx=line_to_idx,
                        dmso_tf_idx=dmso_tf_idx,
                        token_to_vocab=token_to_vocab,
                        is_real_gene_token=is_real_gene_token,
                        sum_counts=sum_counts,
                        total_umi=total_umi,
                        n_cells=n_cells,
                        dmso_expr_cells=dmso_expr_cells,
                        compute_scale_stats=(sidx == 0 and shard0_scale_stats is None),
                    )
                    dmso_total_cells += dmso_added
                    if s_stats is not None:
                        shard0_scale_stats = s_stats
                    del tbl
                    gc.collect()

                    if ((sidx + 1) % EMERALDBAY_CKPT_EVERY_SHARDS == 0) or (
                        sidx + 1 == n_target_shards
                    ):
                        check_free_disk_gb(ckpt_dir)
                        tmp_npz = ckpt_dir / ".state.tmp.npz"
                        np.savez(
                            tmp_npz,
                            sum_counts=sum_counts,
                            total_umi=total_umi,
                            n_cells=n_cells,
                            dmso_expr_cells=dmso_expr_cells,
                        )
                        tmp_npz.replace(ckpt_npz)
                        write_json_strict(
                            ckpt_json,
                            {
                                "next_shard": sidx + 1,
                                "n_target_shards": n_target_shards,
                                "dmso_total_cells": dmso_total_cells,
                                "shard0_scale_stats": shard0_scale_stats,
                            },
                        )
                        print(
                            f"  [emeraldbay] Checkpoint saved at shard "
                            f"{sidx + 1}/{n_target_shards} (dmso_tf_cells={dmso_total_cells})",
                            flush=True,
                        )
        finally:
            eb_shared_client.close()

    # ------------------------------------------------------------------
    # Normalize Treatment vs DMSO_TF per Cell Line (CPM + Median-of-Ratios)
    # ------------------------------------------------------------------
    treat_conds = [c for c in all_conds_sorted if not meta_etl.is_dmso_condition(c)]
    m_treat = len(treat_conds)
    z_per_line = np.full((n_lines, m_treat, g_len), np.nan, dtype=np.float16)
    pert_line_measured = np.zeros((m_treat, n_lines), dtype=np.bool_)
    dmso_cpm_per_line = np.full((n_lines, g_len), np.nan, dtype=np.float64)
    size_factors_log: list[float] = []

    for l_idx in range(n_lines):
        nc_c = int(n_cells[dmso_tf_idx, l_idx])
        umi_c = float(total_umi[dmso_tf_idx, l_idx])
        if nc_c >= EMERALDBAY_MIN_CELLS and umi_c > 0.0:
            line_cpm = (sum_counts[dmso_tf_idx, l_idx].astype(np.float64) / umi_c) * 1e6
            line_cpm[~vocab_measured_in_assay] = np.nan
            dmso_cpm_per_line[l_idx] = line_cpm

        lfc_line = np.full((m_treat, g_len), np.nan, dtype=np.float64)
        for t_pos, cond_str in enumerate(treat_conds):
            c_idx = cond_to_idx[cond_str]
            lfc_vec, sf = compute_emeraldbay_normalized_lfc(
                sum_counts[c_idx, l_idx],
                float(total_umi[c_idx, l_idx]),
                int(n_cells[c_idx, l_idx]),
                sum_counts[dmso_tf_idx, l_idx],
                umi_c,
                nc_c,
                min_cells=EMERALDBAY_MIN_CELLS,
            )
            lfc_line[t_pos] = lfc_vec
            if math.isfinite(sf):
                size_factors_log.append(sf)

        z_line = standardize_masked_matrix(lfc_line, mode="col_then_row_zscore").astype(np.float16)
        z_per_line[l_idx] = z_line
        pert_line_measured[:, l_idx] = np.any(np.isfinite(z_line), axis=1)

    del sum_counts
    gc.collect()

    # Pan-52-line Tukey's Trimean -> layers/gene_de.npy (91 x G float16)
    gene_de_pan = np.full((m_treat, g_len), np.nan, dtype=np.float16)
    for t_pos in range(m_treat):
        gene_de_pan[t_pos] = fast_nan_trimean_axis0(z_per_line[:, t_pos, :]).astype(np.float16)

    # Basal expression: log1p(nanmedian(CPM_DMSO_TF)) + measured expressed fraction in [0, 1]
    basal_mean, _unused_frac, basal_mask = compute_log1p_basal_from_medians(dmso_cpm_per_line)
    basal_frac = np.full(g_len, np.nan, dtype=np.float16)
    if dmso_total_cells > 0:
        frac_f64 = np.clip(
            dmso_expr_cells.astype(np.float64) / float(dmso_total_cells),
            0.0,
            1.0,
        )
        basal_frac[basal_mask] = frac_f64[basal_mask].astype(np.float16)

    # Compact CellLineStatsLayer with G_sub = 5,000
    line_gene_indices = select_compact_gene_indices(
        canon_genes,
        gene_de_pan,
        progeny_tsv_path,
        EMERALDBAY_G_SUB,
    )
    g_sub_actual = int(line_gene_indices.shape[0])
    n_pairs = int(np.sum(pert_line_measured))
    pair_p = np.empty(n_pairs, dtype=np.int32)
    pair_l = np.empty(n_pairs, dtype=np.int32)
    pair_de = np.full((n_pairs, g_sub_actual), np.nan, dtype=np.float16)
    cursor = 0
    for l_idx in range(n_lines):
        for t_pos in np.flatnonzero(pert_line_measured[:, l_idx]).tolist():
            pair_p[cursor] = t_pos
            pair_l[cursor] = l_idx
            pair_de[cursor] = z_per_line[l_idx, t_pos, line_gene_indices]
            cursor += 1
    assert cursor == n_pairs
    del z_per_line

    cell_line_stats = CellLineStatsLayer(
        cell_lines=tuple(all_lines_sorted),
        perturbation_line_measured=pert_line_measured,
        pair_perturbation_idx=pair_p,
        pair_line_idx=pair_l,
        pair_de=pair_de,
        line_gene_indices=line_gene_indices,
    )

    # Commercial-safe metadata enrichment + 5d viability for ALL 91 treatments
    eb_drug_rows = pq.read_table(eb_drug_meta_path).to_pylist()
    enriched_eb = meta_etl.enrich_drug_table(
        eb_drug_rows,
        primary_source_tag="emeraldbay",
        cache_dir=staging_root / "metadata",
        offline=offline,
        bridge=active_bridge,
    )
    eb_by_cond, _eb_by_name, _eb_by_ik14 = meta_etl.load_emeraldbay_viability_tables(
        eb_summary_path
    )

    perturbations: list[PackPerturbationInput] = []
    viability_rows: list[ViabilityRowInput] = []
    seen_pids: set[str] = set()

    for cond_str in treat_conds:
        tuples = meta_etl.parse_condition_tuples(cond_str)
        if len(tuples) == 1:
            dname, dose = tuples[0]
            modality: Modality = "small_molecule"
            dose_um: float | None = float(dose) if dose > 0.0 else None
            disp_name = f"{dname} ({dose:g} uM)"
            base_pid = f"emeraldbay_{_slugify(dname)}_{dose:g}uM"
            enr = enriched_eb.get(dname)
            smiles_c = enr.smiles_canonical if enr else None
            ik = enr.inchikey if enr else None
            murcko = enr.murcko_scaffold if enr else None
            cluster_id = enr.scaffold_cluster_id if enr else None
            moa = enr.moa if enr else None
            clin_phase = enr.clinical_phase if enr else None
            targets = enr.known_targets if enr else ()
            msrc = enr.metadata_source if enr else "emeraldbay"
        else:
            modality = "combinatorial"
            dose_um = None
            disp_name = " + ".join(f"{d} ({c:g} uM)" for d, c in tuples)
            base_pid = "emeraldbay_combo_" + "__".join(f"{_slugify(d)}_{c:g}uM" for d, c in tuples)
            smiles_c = None
            ik = None
            murcko = None
            cluster_id = None
            moa_parts: list[str] = []
            tgt_parts: list[str] = []
            src_parts: list[str] = ["emeraldbay"]
            phase_parts: list[str] = []
            for d, _c in tuples:
                enr = enriched_eb.get(d)
                if enr is None:
                    continue
                if enr.moa and enr.moa not in moa_parts:
                    moa_parts.append(enr.moa)
                for t in enr.known_targets:
                    if t not in tgt_parts:
                        tgt_parts.append(t)
                if enr.clinical_phase and enr.clinical_phase not in phase_parts:
                    phase_parts.append(enr.clinical_phase)
                for tok in enr.metadata_source.split("+"):
                    if tok and tok not in src_parts:
                        src_parts.append(tok)
            moa = " + ".join(moa_parts) if moa_parts else None
            clin_phase = " + ".join(phase_parts) if phase_parts else None
            targets = tuple(tgt_parts)
            msrc = "+".join(src_parts)

        pid = base_pid
        suffix = 2
        while pid in seen_pids:
            pid = f"{base_pid}_{suffix}"
            suffix += 1
        seen_pids.add(pid)

        perturbations.append(
            PackPerturbationInput(
                perturbation_id=pid,
                name=disp_name,
                modality=modality,
                dose_um=dose_um,
                cell_line_scope="pan_solid",
                smiles_canonical=smiles_c,
                inchikey=ik,
                murcko_scaffold=murcko,
                scaffold_cluster_id=cluster_id,
                moa=moa,
                clinical_phase=clin_phase,
                known_targets=targets,
                metadata_source=msrc,
            )
        )
        viability_rows.append(
            meta_etl.build_viability_row_from_metric(
                eb_by_cond.get(cond_str),
                experimental_source="emeraldbay_5d",
            )
        )

    upstream_license = (
        "CC-BY-4.0 (EmeraldBay) + CC0-1.0 (Open Targets) + US Public Domain (FDA Orange Book)"
    )
    attribution = (
        f"EmeraldBay perturbation & 5d viability atlas (Tahoe Therapeutics, CC-BY-4.0, "
        f"HF rev {EMERALDBAY_REV[:12]}); FDA Orange Book (US Public Domain); "
        "Open Targets Platform v26.09 (CC0-1.0)"
    )
    meta_etl.assert_commercial_safe_metadata(
        perturbations,
        license_tier="commercial_safe",
        viability_rows=viability_rows,
        upstream_license=upstream_license,
        attribution=attribution,
    )

    check_free_disk_gb(pack_root)
    out_dir = pack_root / "emeraldbay" / PACK_VERSION
    builder = PackBuilder(id_bridge=active_bridge)
    n_viab_meas = sum(1 for v in viability_rows if v.viability_status == "measured")
    n_vocab_in_assay = int(np.sum(vocab_measured_in_assay))
    eb_compound_keys = tuple(
        (
            p.inchikey[:14]
            if p.modality == "small_molecule" and p.inchikey and len(p.inchikey) >= 14
            else (
                meta_etl.normalize_drug_name(re.sub(r"\s*\([^)]*uM\)\s*$", "", p.name))
                if p.modality == "small_molecule"
                else ""
            )
        )
        for p in perturbations
    )
    return builder.build(
        pack_id="emeraldbay",
        version=PACK_VERSION,
        output_dir=out_dir,
        gene_de=gene_de_pan,
        genes=canon_genes,
        perturbations=perturbations,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license=upstream_license,
        attribution=attribution,
        gene_de_dtype="float16",
        cell_lines=all_lines_sorted,
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        cell_line_stats=cell_line_stats,
        viability_rows=viability_rows,
        szalai_hook=make_szalai_hook(),
        null_builder_hook=make_null_builder_hook(
            compound_keys=eb_compound_keys,
            genes=canon_genes,
        ),
        pathway_activity_hook=make_pathway_activity_hook(),
        gene_namespace="symbol",
        ambiguity_policy="prefer_protein_coding",
        extra_metadata={
            "etl_source": "emeraldbay_raw_umi_pseudobulk",
            "upstream_repo": EMERALDBAY_REPO,
            "upstream_revision": EMERALDBAY_REV,
            "normalization": "cpm_plus_median_of_ratios_then_col_then_row_zscore_then_trimean",
            "basal_mean_scale": "log1p(median_pan_line_dmso_tf_cpm)",
            "cell_line_stats_g_sub": g_sub_actual,
            "shard0_scale_audit": shard0_scale_stats or {},
            "median_size_factor": float(np.median(size_factors_log)) if size_factors_log else None,
            "n_shards_processed": n_target_shards,
            "n_viability_measured_rows": n_viab_meas,
            "n_vocab_genes_measured_in_assay": n_vocab_in_assay,
            "n_vocab_genes_not_in_assay": int(g_len - n_vocab_in_assay),
            "smoke_max_shards": smoke_max_shards,
            "v2_s4_hooks_pending": False,
        },
        overwrite=overwrite,
    )


# ---------------------------------------------------------------------------
# Pack Integrity Verification & V2-S4 Hook Readiness
# ---------------------------------------------------------------------------


def _derive_compound_keys_from_metadata(
    meta_table: pa.Table,
) -> tuple[str, ...] | None:
    """Build compound-disjoint keys for small-molecule packs (Tahoe/EmeraldBay)."""
    modalities = [str(m) for m in meta_table["modality"].to_pylist()]
    if not any(m == "small_molecule" for m in modalities):
        return None
    inchikeys = meta_table["inchikey"].to_pylist()
    names = meta_table["name"].to_pylist()
    keys: list[str] = []
    for mod, ik, nm in zip(modalities, inchikeys, names, strict=True):
        if mod != "small_molecule":
            keys.append("")
            continue
        if isinstance(ik, str) and len(ik.strip()) >= 14:
            keys.append(ik.strip()[:14])
        else:
            base = re.sub(r"\s*\([^)]*uM\)\s*$", "", str(nm or "")).strip()
            keys.append(meta_etl.normalize_drug_name(base))
    return tuple(keys)


def apply_v2_s4_hooks_in_place(
    pack_dir: Path,
    *,
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    """Apply V2-S4 Szalai, empirical null, and offline ULM pathway hooks in-place.

    Updates ``metadata.parquet``, ``null_distributions.npz``, ``layers/pathway_activity.npy``,
    and atomically rewrites ``manifest.json`` LAST without repeating upstream streaming.
    """
    resolved_dir = Path(pack_dir)
    manifest_path = resolved_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Pack manifest.json not found at {manifest_path}")

    manifest = load_manifest_json(manifest_path)
    if manifest.license_tier == "academic_nc" and not allow_non_commercial:
        raise PermissionError(
            f"Refusing to modify academic_nc pack '{manifest.pack_id}/{manifest.version}' "
            "without explicit allow_non_commercial=True."
        )
    t0 = time.perf_counter()

    gene_table = pq.read_table(resolved_dir / "gene_metadata.parquet", use_threads=False)
    meta_table = pq.read_table(resolved_dir / "metadata.parquet", use_threads=False)
    canon_genes = tuple(str(s) for s in gene_table["hgnc_symbol"].to_pylist())
    modalities = tuple(str(m) for m in meta_table["modality"].to_pylist())
    compound_keys = _derive_compound_keys_from_metadata(meta_table)

    gene_de_path = resolved_dir / CANONICAL_LAYER_FILES["gene_de"]
    raw_mmap = np.load(gene_de_path, mmap_mode="r", allow_pickle=False)
    try:
        de_f32 = np.array(raw_mmap, dtype=np.float32, copy=True)
    finally:
        _close_memmap(raw_mmap)
        del raw_mmap

    # 1) Szalai hook (standardized strictly on small_molecule rows)
    sz_hook = make_szalai_hook()
    sz_res = sz_hook(de_f32, canon_genes, modalities)  # type: ignore[arg-type]

    # 2) Offline ULM pathway activity hook (64 orthogonal Hallmark + PROGENy pathways)
    pw_hook = make_pathway_activity_hook()
    pw_res = pw_hook(de_f32, canon_genes)

    # 3) Empirical mono-modality null builder hook (Q=301 Hazen + pathway_ulm + Ajuste #1 sentinel)
    null_hook = make_null_builder_hook(
        compound_keys=compound_keys,
        pathway_scores=pw_res.scores,
    )
    null_res = null_hook(de_f32, modalities)  # type: ignore[arg-type]

    # Update metadata.parquet columns atomically (preserving all other columns verbatim)
    prom_arr = (
        np.asarray(null_res.promiscuity_score, dtype=np.float32)
        if null_res.promiscuity_score is not None
        else np.full(manifest.n_perturbations, np.nan, dtype=np.float32)
    )
    updated_cols: dict[str, pa.Array] = {}
    for col_name in meta_table.column_names:
        if col_name == "promiscuity_score":
            updated_cols[col_name] = pa.array(prom_arr, type=pa.float32())
        elif col_name == "szalai_acute_stress_z":
            updated_cols[col_name] = pa.array(
                np.asarray(sz_res.acute_stress_z, dtype=np.float32), type=pa.float32()
            )
        elif col_name == "szalai_prolif_arrest_z":
            updated_cols[col_name] = pa.array(
                np.asarray(sz_res.prolif_arrest_z, dtype=np.float32), type=pa.float32()
            )
        else:
            updated_cols[col_name] = meta_table[col_name]
    new_meta_table = pa.table(updated_cols)
    meta_path = resolved_dir / "metadata.parquet"
    tmp_meta = meta_path.with_suffix(".parquet.tmp")
    pq.write_table(new_meta_table, tmp_meta, compression="zstd")
    os.replace(tmp_meta, meta_path)

    # Write null_distributions.npz atomically
    null_path = resolved_dir / "null_distributions.npz"
    tmp_null = resolved_dir / ".null_distributions.tmp.npz"
    savez_fn: Any = np.savez_compressed
    savez_fn(tmp_null, **{str(k): np.asarray(v) for k, v in null_res.arrays.items()})
    os.replace(tmp_null, null_path)

    # Write layers/pathway_activity.npy atomically
    pw_rel = CANONICAL_LAYER_FILES["pathway_activity"]
    pw_path = resolved_dir / pw_rel
    pw_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pw = pw_path.parent / ".pathway_activity.tmp.npy"
    np.save(tmp_pw, np.asarray(pw_res.scores, dtype=np.float16))
    os.replace(tmp_pw, pw_path)

    # Rebuild manifest artifact hashes & metadata; write manifest.json strictly LAST
    layers_available = list(manifest.layers_available)
    if "pathway_activity" not in layers_available:
        layers_available.append("pathway_activity")

    artifact_keys = sorted(set(manifest.sha256_map.keys()) | {pw_rel})
    file_sizes: dict[str, int] = {}
    sha_map: dict[str, str] = {}
    for rel_key in artifact_keys:
        fpath = resolved_dir / rel_key
        file_sizes[rel_key] = int(fpath.stat().st_size)
        sha_map[rel_key] = sha256_file(fpath)

    extra_meta = dict(manifest.extra_metadata)
    pw_meta_entry = dict(pw_res.metadata)
    pw_meta_entry["pathway_ids"] = list(pw_res.pathway_ids)
    extra_meta["pathway_activity"] = pw_meta_entry
    extra_meta["v2_s4_hooks_pending"] = False

    new_manifest = PackManifest(
        schema_version=manifest.schema_version,
        pack_id=manifest.pack_id,
        version=manifest.version,
        evidence_tier=manifest.evidence_tier,
        license_tier=manifest.license_tier,
        upstream_license=manifest.upstream_license,
        attribution=manifest.attribution,
        n_perturbations=manifest.n_perturbations,
        n_genes=manifest.n_genes,
        cell_lines=list(manifest.cell_lines),
        doses_um=list(manifest.doses_um),
        layers_available=layers_available,
        missing_encoding=manifest.missing_encoding,
        gene_de_dtype=manifest.gene_de_dtype,
        sanitized_nonfinite_audit=dict(manifest.sanitized_nonfinite_audit),
        szalai_panel=dict(sz_res.szalai_panel),
        null_config=dict(null_res.null_config),
        file_sizes_bytes=file_sizes,
        sha256_map=sha_map,
        extra_metadata=extra_meta,
    )

    manifest_text = (
        json.dumps(
            new_manifest.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).replace("\r\n", "\n")
    tmp_manifest = resolved_dir / f".manifest.json.tmp.{os.getpid()}"
    try:
        with tmp_manifest.open("wb") as fh:
            fh.write(manifest_text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_manifest, manifest_path)
    except Exception:
        tmp_manifest.unlink(missing_ok=True)
        raise

    manifest_digest = sha256_file(manifest_path)
    elapsed = round(time.perf_counter() - t0, 2)
    entry: dict[str, Any] = {
        "pack_dir": _portable_path_str(resolved_dir),
        "manifest_sha256": manifest_digest,
        "license_tier": new_manifest.license_tier,
        "n_perturbations": new_manifest.n_perturbations,
        "n_genes": new_manifest.n_genes,
        "layers_available": list(new_manifest.layers_available),
        "sanitized_nonfinite_audit": dict(new_manifest.sanitized_nonfinite_audit),
        "szalai_status": str(new_manifest.szalai_panel.get("status")),
        "null_status": str(new_manifest.null_config.get("status")),
        "n_pathways": len(pw_res.pathway_ids),
        "elapsed_seconds": elapsed,
    }
    entry["verification"] = verify_built_pack(
        resolved_dir,
        allow_non_commercial=allow_non_commercial,
    )
    return entry


def verify_built_pack(
    pack_dir: Path,
    *,
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    """Run full SHA-256 verification + ``PackStore`` round-trip load + clean Windows mmap close."""
    report = verify_pack_integrity(pack_dir, full_sha256=True)
    if not report.ok:
        raise RuntimeError(
            f"Pack integrity verification FAILED for {pack_dir}: {report.mismatches}"
        )

    store = PackStore(max_entries=2, max_memory_mb=640)
    try:
        pack = store.open_dir(
            pack_dir,
            verify_sha256=True,
            allow_non_commercial=allow_non_commercial,
        )
        m, g = pack.n_perturbations, pack.n_genes
        pack_summary = pack.to_summary()
        n_viab = (
            sum(1 for s in pack.viability.viability_status if s == "measured")
            if pack.viability is not None
            else 0
        )
        summary = {
            "pack_id": pack.pack_id,
            "version": pack.version,
            "license_tier": pack.license_tier,
            "evidence_tier": pack.evidence_tier,
            "n_perturbations": m,
            "n_genes": g,
            "n_cell_lines": len(pack.cell_lines),
            "layers_available": list(pack.layers_available),
            "n_viability_measured": n_viab,
            "disk_total_mb": pack_summary.disk_mb,
            "manifest_sha256": pack_summary.manifest_sha256,
            "integrity_ok": True,
        }
    finally:
        store.close_all()
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Streaming Zero-Disk-Cache CPU ETL for official PhenoCel Pack v2 atlases."
    )
    p.add_argument("--pack-root", type=Path, default=DEFAULT_PACK_ROOT)
    p.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    p.add_argument(
        "--packs",
        nargs="+",
        default=["all"],
        help="Pack IDs to build (all, tahoe_100m_full, replogle_k562, replogle_rpe1, emeraldbay).",
    )
    p.add_argument("--resume", action="store_true", help="Resume from staging checkpoints.")
    p.add_argument("--offline", action="store_true", help="Zero network I/O; cached assets only.")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Run full SHA-256 + PackStore verification after building each pack.",
    )
    p.add_argument(
        "--smoke-max-lines",
        type=int,
        default=None,
        help="Cap Tahoe cell lines for fast end-to-end smoke testing (e.g. 1).",
    )
    p.add_argument(
        "--smoke-max-shards",
        type=int,
        default=None,
        help="Cap EmeraldBay shards for fast end-to-end smoke testing (e.g. 2).",
    )
    p.add_argument(
        "--include-prism-24q2",
        action="store_true",
        help=(
            "Opt-in DepMap PRISM 24Q2 viability "
            "(REQUIRES --allow-non-commercial; forces academic_nc)."
        ),
    )
    p.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Explicitly acknowledge non-commercial Broad DepMap Terms of Use (April 2, 2026).",
    )
    p.add_argument(
        "--cleanup-staging",
        action="store_true",
        help="Remove temporary Tahoe/EmeraldBay streaming checkpoints after verified build.",
    )
    p.add_argument(
        "--apply-v2-s4-hooks",
        action="store_true",
        help="Reserved interface for V2-S4 Szalai / empirical null / pathway hooks.",
    )
    return p


def _parse_selected_packs(raw_packs: Sequence[str]) -> list[str]:
    tokens: list[str] = []
    for item in raw_packs:
        for piece in item.split(","):
            s = piece.strip()
            if s:
                tokens.append(s)
    if not tokens or "all" in tokens:
        return list(ALL_PACK_IDS)
    unknown = [t for t in tokens if t not in ALL_PACK_IDS]
    if unknown:
        raise ValueError(f"Unknown pack ID(s): {unknown}. Allowed: {list(ALL_PACK_IDS)}")
    return list(dict.fromkeys(tokens))


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.apply_v2_s4_hooks:
        selected = _parse_selected_packs(args.packs)
        t0 = time.perf_counter()
        summary_path = args.pack_root / "build_summary.json"
        existing_summary: dict[str, Any] = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.is_file()
            else {
                "schema_version": "2.0",
                "pack_version": PACK_VERSION,
                "packs": {},
            }
        )
        packs_block: dict[str, Any] = dict(existing_summary.get("packs") or {})
        for pid in selected:
            pack_dir = args.pack_root / pid / PACK_VERSION
            entry = apply_v2_s4_hooks_in_place(
                pack_dir,
                allow_non_commercial=args.allow_non_commercial,
            )
            packs_block[pid] = entry
            print(
                f"[build_v2_packs --apply-v2-s4-hooks] Updated {pid} v{PACK_VERSION}: "
                f"layers={entry['layers_available']}, szalai={entry['szalai_status']}, "
                f"null={entry['null_status']}, pathways={entry['n_pathways']}, "
                f"disk_mb={entry['verification']['disk_total_mb']}, "
                f"sha256={entry['manifest_sha256'][:16]}..., elapsed={entry['elapsed_seconds']}s"
            )
        existing_summary["packs"] = packs_block
        existing_summary["hooks_applied_at_utc"] = datetime.now(UTC).isoformat()
        existing_summary["hooks_elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        write_json_strict(summary_path, existing_summary)
        return 0

    # Enforce PRISM 24Q2 guardrail before starting any streaming job
    if args.include_prism_24q2 and not args.allow_non_commercial:
        meta_etl.resolve_prism_license_policy(
            include_prism_24q2=True,
            allow_non_commercial=False,
        )

    selected = _parse_selected_packs(args.packs)
    t0 = time.perf_counter()
    results_summary: dict[str, Any] = {
        "schema_version": "2.0",
        "pack_version": PACK_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "packs": {},
    }

    with _windows_keep_awake():
        for pid in selected:
            t_pack = time.perf_counter()
            if pid == "tahoe_100m_full":
                res = build_tahoe_100m_full_pack(
                    pack_root=args.pack_root,
                    staging_root=args.staging_root,
                    resume=args.resume,
                    offline=args.offline,
                    smoke_max_lines=args.smoke_max_lines,
                    include_prism_24q2=args.include_prism_24q2,
                    allow_non_commercial=args.allow_non_commercial,
                )
            elif pid == "replogle_k562":
                fn = "K562_essential_normalized_bulk_01.h5ad"
                res = build_replogle_pack_from_h5ad(
                    h5ad_path=DEFAULT_V2_GATES_CACHE / "replogle" / fn,
                    pack_id="replogle_k562",
                    cell_line_name="K562",
                    output_dir=args.pack_root / "replogle_k562" / PACK_VERSION,
                    expected_md5=REPLOGLE_FIGSHARE_MD5[fn],
                )
            elif pid == "replogle_rpe1":
                fn = "rpe1_normalized_bulk_01.h5ad"
                res = build_replogle_pack_from_h5ad(
                    h5ad_path=DEFAULT_V2_GATES_CACHE / "replogle" / fn,
                    pack_id="replogle_rpe1",
                    cell_line_name="RPE1",
                    output_dir=args.pack_root / "replogle_rpe1" / PACK_VERSION,
                    expected_md5=REPLOGLE_FIGSHARE_MD5[fn],
                )
            elif pid == "emeraldbay":
                res = build_emeraldbay_pack(
                    pack_root=args.pack_root,
                    staging_root=args.staging_root,
                    resume=args.resume,
                    offline=args.offline,
                    smoke_max_shards=args.smoke_max_shards,
                )
            else:
                raise ValueError(f"Unsupported pack_id: {pid!r}")

            pack_entry: dict[str, Any] = {
                "pack_dir": _portable_path_str(res.pack_dir),
                "manifest_sha256": res.manifest_sha256,
                "license_tier": res.manifest.license_tier,
                "n_perturbations": res.manifest.n_perturbations,
                "n_genes": res.manifest.n_genes,
                "layers_available": list(res.manifest.layers_available),
                "sanitized_nonfinite_audit": dict(res.manifest.sanitized_nonfinite_audit),
                "elapsed_seconds": round(time.perf_counter() - t_pack, 2),
            }
            if args.verify:
                pack_entry["verification"] = verify_built_pack(
                    res.pack_dir,
                    allow_non_commercial=args.allow_non_commercial,
                )
            results_summary["packs"][pid] = pack_entry
            print(
                f"[build_v2_packs] Completed {pid} v{PACK_VERSION}: "
                f"{res.manifest.n_perturbations}x{res.manifest.n_genes}, "
                f"license_tier={res.manifest.license_tier}, "
                f"elapsed={pack_entry['elapsed_seconds']}s"
            )

    if args.cleanup_staging:
        for sub in ("tahoe_lines", "emeraldbay_ckpt"):
            target = args.staging_root / sub
            if target.is_dir():
                shutil.rmtree(target)

    results_summary["total_elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    write_json_strict(args.pack_root / "build_summary.json", results_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
