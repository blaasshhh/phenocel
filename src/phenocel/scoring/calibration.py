"""Empirical all-vs-all tau calibration and same-decoder catalog percentile calibration.

All functions preserve bit-exact numerical parity with
``scripts/build_null_distributions.py`` (Subramanian et al., Cell 2017 empirical
``drug x drug`` calibration; NEVER synthetic random gene permutations).

DAG invariant: imports ONLY Python stdlib, ``numpy``, and ``phenocel.scoring.types``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from phenocel.scoring.types import RankMetric

SUPPORTED_TOP_NS: Final[tuple[int, ...]] = (100, 150)
DEFAULT_TOP_N: Final[int] = 150  # Provisional default pending S3B empirical benchmark validation.
DEFAULT_RANK_METRIC: Final[RankMetric] = (
    "stage1_xsum"  # Provisional default pending S3B empirical benchmark validation.
)
QUANTILE_GRID_SIZE: Final[int] = 301

_VALID_RANK_METRICS: Final[frozenset[str]] = frozenset(
    {"stage1_xsum", "stage1_xcos", "stage2_xsum", "stage2_xcos"}
)


def build_quantile_grid() -> NDArray[np.float32]:
    """Return the tail-refined ``float32`` quantile grid of exact length 301.

    Bit-exact port of ``scripts/build_null_distributions.py:build_quantile_grid``:
    - ``[0.00, 0.90)``: 90 knots, step ``0.01``
    - ``[0.90, 0.95)``: 50 knots, step ``0.001``
    - ``[0.95, 1.00]``: 161 knots, step ``0.0003125``
    """
    grid: NDArray[np.float32] = np.concatenate(
        [
            np.linspace(0.0, 0.90, 90, endpoint=False),
            np.linspace(0.90, 0.95, 50, endpoint=False),
            np.linspace(0.95, 1.00, 161, endpoint=True),
        ]
    ).astype(np.float32)
    if grid.shape != (QUANTILE_GRID_SIZE,):
        raise RuntimeError(
            f"Expected quantile_grid shape ({QUANTILE_GRID_SIZE},), got {grid.shape}"
        )
    if float(grid[0]) != 0.0 or float(grid[-1]) != 1.0 or not bool(np.all(np.diff(grid) > 0.0)):
        raise RuntimeError("quantile_grid must start at 0.0, end at 1.0, and strictly increase")
    return grid


def null_metric_key(rank_metric: RankMetric, top_n: int) -> str:
    """Resolve and validate the ``null_distributions.npz`` metric key."""
    if rank_metric not in _VALID_RANK_METRICS:
        raise ValueError(
            f"Unsupported rank_metric {rank_metric!r}; expected one of "
            f"{sorted(_VALID_RANK_METRICS)}"
        )
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)):
        raise ValueError(f"top_n must be an integer in {SUPPORTED_TOP_NS} (got {top_n!r})")
    top_n_int = int(top_n)
    if top_n_int not in SUPPORTED_TOP_NS:
        raise ValueError(
            f"Unsupported top_n={top_n_int}; empirical nulls are precomputed for "
            f"top_n in {SUPPORTED_TOP_NS}"
        )
    return f"{rank_metric}_n{top_n_int}"


def compute_tau_from_quantiles(
    raw_score: float,
    quantiles: NDArray[Any],
    quantile_grid: NDArray[Any],
) -> float:
    """Map a scalar raw connectivity score to calibrated ``tau in [-100, +100]``.

    Bit-exact port of ``scripts/build_null_distributions.py:compute_tau_from_quantiles``.
    Uses ``np.searchsorted(..., side="left")`` so ties map to ``P(|S_{j,k}| < |s|)``
    with piecewise-linear interpolation strictly between distinct adjacent knots.
    Returns exact ``0.0`` when ``raw_score == 0.0``.
    """
    score = float(raw_score)
    if not math.isfinite(score):
        raise ValueError(f"raw_score must be finite (got {raw_score!r})")
    if score == 0.0:
        return 0.0

    q = np.asarray(quantiles, dtype=np.float64)
    g = np.asarray(quantile_grid, dtype=np.float64)
    if q.ndim != 1 or g.ndim != 1 or q.shape != g.shape or q.size < 2:
        raise ValueError(
            f"quantiles and quantile_grid must be matching 1D arrays of len >= 2 "
            f"(got {q.shape} and {g.shape})"
        )

    abs_s = abs(score)
    sign = 1.0 if score > 0.0 else -1.0
    idx = int(np.searchsorted(q, abs_s, side="left"))
    if idx <= 0:
        prob = 0.0
    elif idx >= q.size:
        prob = 1.0
    else:
        q_lo = float(q[idx - 1])
        q_hi = float(q[idx])
        denom = q_hi - q_lo
        if denom <= 0.0:
            prob = float(g[idx])
        else:
            frac = (abs_s - q_lo) / denom
            prob = float(g[idx - 1]) + frac * float(g[idx] - g[idx - 1])

    tau = sign * 100.0 * prob
    return float(max(-100.0, min(100.0, tau)))


def compute_tau_vectorized(
    raw: NDArray[Any],
    q_rows_f32: NDArray[np.float32],
    grid: NDArray[Any],
) -> NDArray[np.float64]:
    """Vectorized empirical ``tau`` calibration with exact ``float64`` knot-boundary parity (A4).

    Compares ``q_rows_f32 < abs_s_f32[:, None]`` in ``float32`` across all ``(M, Q)``
    entries, executes exact ``np.searchsorted(q_row_f64, abs_s_f64, side="left")``
    fallback for every row ``k`` where ``(q_rows_f32[k] == abs_s_f32[k]).any()`` or
    ``not np.isfinite(abs_s_f32[k])``, and performs piecewise-linear interpolation in
    ``float64`` on the extracted ``(M,)`` knot vectors.
    """
    raw_f64 = np.asarray(raw, dtype=np.float64)
    if raw_f64.ndim != 1:
        raise ValueError(f"raw must be 1D (got shape {raw_f64.shape})")
    if raw_f64.size > 0 and not bool(np.all(np.isfinite(raw_f64))):
        raise ValueError("raw scores must contain only finite values")

    q_f32 = np.asarray(q_rows_f32, dtype=np.float32)
    g_f64 = np.asarray(grid, dtype=np.float64)
    if q_f32.ndim != 2 or g_f64.ndim != 1:
        raise ValueError(
            f"q_rows_f32 must be 2D and grid must be 1D (got {q_f32.shape} and {g_f64.shape})"
        )
    m = int(raw_f64.shape[0])
    q_len = int(g_f64.shape[0])
    if q_f32.shape != (m, q_len) or q_len < 2:
        raise ValueError(
            f"Incompatible shapes: raw={raw_f64.shape}, q_rows_f32={q_f32.shape}, "
            f"grid={g_f64.shape} (need Q >= 2)"
        )
    if m == 0:
        return np.empty(0, dtype=np.float64)

    abs_f64 = np.abs(raw_f64)
    with np.errstate(over="ignore"):
        abs_f32 = abs_f64.astype(np.float32)

    # Fast vectorized float32 comparison over (M, Q).
    idx = np.sum(q_f32 < abs_f32[:, None], axis=1, dtype=np.int64)

    # Exact float64 fallback whenever float32 rounding could touch a knot or overflow.
    boundary_mask = (~np.isfinite(abs_f32)) | np.any(q_f32 == abs_f32[:, None], axis=1)
    if bool(np.any(boundary_mask)):
        for row_k in np.flatnonzero(boundary_mask):
            k_int = int(row_k)
            q_row_f64 = q_f32[k_int].astype(np.float64)
            idx[k_int] = int(np.searchsorted(q_row_f64, float(abs_f64[k_int]), side="left"))

    # Piecewise-linear interpolation strictly in float64 on (M,) slices.
    prob = np.zeros(m, dtype=np.float64)
    prob[idx >= q_len] = 1.0
    mid_mask = (idx > 0) & (idx < q_len)
    if bool(np.any(mid_mask)):
        mid_rows = np.flatnonzero(mid_mask)
        mid_idx = idx[mid_rows]
        q_lo = q_f32[mid_rows, mid_idx - 1].astype(np.float64)
        q_hi = q_f32[mid_rows, mid_idx].astype(np.float64)
        g_lo = g_f64[mid_idx - 1]
        g_hi = g_f64[mid_idx]
        denom = q_hi - q_lo

        p_mid = g_hi.copy()
        pos_denom = denom > 0.0
        if bool(np.any(pos_denom)):
            frac = (abs_f64[mid_rows[pos_denom]] - q_lo[pos_denom]) / denom[pos_denom]
            p_mid[pos_denom] = g_lo[pos_denom] + frac * (g_hi[pos_denom] - g_lo[pos_denom])
        prob[mid_rows] = p_mid

    signs = np.where(raw_f64 > 0.0, 1.0, np.where(raw_f64 < 0.0, -1.0, 0.0))
    tau = np.clip(signs * 100.0 * prob, -100.0, 100.0).astype(np.float64, copy=False)
    tau[raw_f64 == 0.0] = 0.0
    return tau


def catalog_percentile_tau(
    values: NDArray[Any],
    group_labels: Sequence[str],
) -> NDArray[np.float64]:
    """Compute exact same-decoder catalog percentile ``tau in [-100, +100]`` (D5).

    For each candidate ``k`` belonging to decoder group ``D(k)`` of size ``K_dec``:
    ``tau_k = sign(s_k) * (100.0 / (K_dec - 1)) * sum_{j in D(k), j != k} I(|s_j| < |s_k|)``
    returning ``0.0`` when ``s_k == 0.0`` or ``K_dec <= 1``.
    """
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1:
        raise ValueError(f"values must be 1D (got shape {vals.shape})")
    if len(group_labels) != int(vals.size):
        raise ValueError(
            f"group_labels length ({len(group_labels)}) != values length ({vals.size})"
        )
    if vals.size > 0 and not bool(np.all(np.isfinite(vals))):
        raise ValueError("values must contain only finite numbers")

    tau = np.zeros(vals.size, dtype=np.float64)
    if vals.size == 0:
        return tau

    groups: dict[str, list[int]] = {}
    for idx, label in enumerate(group_labels):
        groups.setdefault(str(label), []).append(idx)

    for indices in groups.values():
        k_dec = len(indices)
        if k_dec <= 1:
            continue
        idx_arr = np.asarray(indices, dtype=np.int64)
        g_vals = vals[idx_arr]
        abs_vals = np.abs(g_vals)
        sorted_abs = np.sort(abs_vals)
        # Strict inequality |s_j| < |s_k| automatically excludes j == k.
        strictly_less = np.searchsorted(sorted_abs, abs_vals, side="left").astype(np.float64)
        signs = np.where(g_vals > 0.0, 1.0, np.where(g_vals < 0.0, -1.0, 0.0))
        g_tau = np.clip(signs * (100.0 / float(k_dec - 1)) * strictly_less, -100.0, 100.0)
        g_tau[g_vals == 0.0] = 0.0
        tau[idx_arr] = g_tau

    return tau


__all__ = [
    "DEFAULT_RANK_METRIC",
    "DEFAULT_TOP_N",
    "QUANTILE_GRID_SIZE",
    "SUPPORTED_TOP_NS",
    "build_quantile_grid",
    "catalog_percentile_tau",
    "compute_tau_from_quantiles",
    "compute_tau_vectorized",
    "null_metric_key",
]
