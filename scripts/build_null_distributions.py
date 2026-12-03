"""Empirical all-vs-all null distribution builder and guardrail engine for PhenoCel.

Computes real biological all-vs-all directed connectivity matrices (``S[j, k] =
score(query=j, ref=k)``, excluding self-pairs ``j == k``) for both Stage 1
(sparse reciprocal-rank weights in ``stage1_ranks.npz``) and Stage 2 (persisted
``float16`` LFCs in ``stage2_lfc.npy`` promoted to ``float64`` before median/MAD
robust Z-scoring), compresses column-wise ``|S[:, k]|`` distributions onto a
tail-refined ``float32`` quantile grid (``Q = 301``), computes exact ``theta95``
and ``promiscuity_score`` prior to quantile compression, computes drug-anchored
Szalai viability/stress scores without composition bias, updates
``metadata.parquet``, writes ``null_distributions.npz``, and enriches
``manifest.json`` with SHA-256 digests and provenance contracts.

Strict dependency contract: stdlib + ``numpy``, ``scipy``, ``pyarrow`` only.
Zero imports of ``torch``, ``transformers``, ``modal``, ``rdkit``, ``pandas``,
or ``psutil``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from scipy import sparse

NULL_METRIC_KEYS: tuple[str, ...] = (
    "stage1_xsum_n100",
    "stage1_xsum_n150",
    "stage1_xcos_n100",
    "stage1_xcos_n150",
    "stage2_xsum_n100",
    "stage2_xsum_n150",
    "stage2_xcos_n100",
    "stage2_xcos_n150",
)

QUANTILE_GRID_SIZE: int = 301
QUANTILE_METHOD: str = "hazen"

SZALAI_STRESS_UP: tuple[str, ...] = (
    "DDIT3",
    "ATF3",
    "ATF4",
    "CDKN1A",
    "GADD45A",
    "HSPA1A",
)
SZALAI_PROLIF_DOWN: tuple[str, ...] = (
    "MKI67",
    "TOP2A",
    "CDK1",
    "BIRC5",
)

STAGE2_ZSCORE_HIERARCHY: tuple[str, ...] = (
    "1.4826*mad",
    "1.4826*nz_mad",
    "nz_iqr/1.349",
    "nz_std",
    "mean_abs_dev",
    "constant_zero",
)

STAGE2_ZSCORE_CONTRACT: dict[str, Any] = {
    "source_dtype": "float16_persisted_promoted_to_float64",
    "eps": 1e-8,
    "hierarchy": list(STAGE2_ZSCORE_HIERARCHY),
}

_COSINE_EPS: float = 1e-12
_STAGE1_BLOCK_SIZE: int = 512
_STAGE2_BLOCK_SIZE: int = 256
_QUANTILE_COL_CHUNK: int = 256


# ---------------------------------------------------------------------------
# Quantile grid and empirical tau calibration
# ---------------------------------------------------------------------------


def build_quantile_grid() -> NDArray[np.float32]:
    """Return the tail-refined ``float32`` quantile grid of exact length 301.

    Segments:
    - ``[0.00, 0.90)``: 90 knots, step ``0.01``
    - ``[0.90, 0.95)``: 50 knots, step ``0.001``
    - ``[0.95, 1.00]``: 161 knots, step ``0.0003125``
    """
    grid = np.concatenate(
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


def compute_tau_from_quantiles(
    raw_score: float,
    quantiles: NDArray[Any],
    quantile_grid: NDArray[Any],
) -> float:
    """Map a raw connectivity score to calibrated ``tau in [-100, +100]``.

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


def audit_quantile_tau_accuracy(
    abs_matrix_offdiag_cols: NDArray[Any],
    q_matrix: NDArray[Any],
    quantile_grid: NDArray[Any],
    *,
    sample_cols: int = 64,
) -> dict[str, float | int]:
    """Audit ``|delta_tau|`` between quantile interpolation and exact empirical CDF.

    Accepts ``abs_matrix_offdiag_cols`` of shape ``(M, M - 1)`` (where row ``k`` holds
    the ``M - 1`` off-diagonal ``|S[j, k]|`` entries for reference ``k``) or a full
    square ``(M, M)`` absolute score matrix (from which the diagonal is excluded).
    """
    abs_arr = np.asarray(abs_matrix_offdiag_cols, dtype=np.float64)
    q_arr = np.asarray(q_matrix, dtype=np.float64)
    grid_arr = np.asarray(quantile_grid, dtype=np.float64)

    if abs_arr.ndim != 2 or q_arr.ndim != 2:
        raise ValueError("abs_matrix_offdiag_cols and q_matrix must be 2D arrays")
    m = q_arr.shape[0]
    if abs_arr.shape == (m, m - 1):
        is_square = False
        n_bg = m - 1
    elif abs_arr.shape == (m, m) and m >= 2:
        is_square = True
        n_bg = m - 1
    else:
        raise ValueError(
            f"abs_matrix_offdiag_cols shape {abs_arr.shape} is incompatible with "
            f"q_matrix shape {q_arr.shape}"
        )

    n_sample = max(1, min(int(sample_cols), m))
    col_indices = np.linspace(0, m - 1, n_sample, dtype=int)
    col_indices = np.unique(col_indices)

    all_errors: list[float] = []
    tail90_errors: list[float] = []
    tail95_errors: list[float] = []

    for k in col_indices:
        col = np.delete(abs_arr[:, k], int(k)) if is_square else abs_arr[int(k)]
        sorted_col = np.sort(col)
        if n_bg >= 2:
            body_idx = np.linspace(0, n_bg - 2, min(100, n_bg - 1), dtype=int)
            tail_start = max(0, int(0.88 * (n_bg - 1)))
            tail_idx = np.arange(tail_start, n_bg - 1, dtype=int)
            probe_idx = np.unique(np.concatenate([body_idx, tail_idx]))
            probes = 0.5 * (sorted_col[probe_idx] + sorted_col[probe_idx + 1])
            probe_list = [0.0, *probes.tolist(), float(sorted_col[-1]) * 1.05 + 1e-6]
        else:
            val0 = float(sorted_col[0])
            probe_list = [0.0, val0, val0 + 1.0]

        q_k = q_arr[int(k)]
        for s in probe_list:
            if s == 0.0:
                exact_tau = 0.0
            else:
                exact_tau = 100.0 * float(np.searchsorted(sorted_col, s, side="left")) / float(n_bg)
            approx_tau = compute_tau_from_quantiles(s, q_k, grid_arr)
            err = abs(exact_tau - approx_tau)
            all_errors.append(err)
            if exact_tau >= 90.0:
                tail90_errors.append(err)
            if exact_tau >= 95.0:
                tail95_errors.append(err)

    return {
        "n_cols_audited": int(col_indices.size),
        "n_probes_total": int(len(all_errors)),
        "max_abs_delta_tau_overall": float(max(all_errors)) if all_errors else 0.0,
        "mean_abs_delta_tau_overall": float(np.mean(all_errors)) if all_errors else 0.0,
        "max_abs_delta_tau_tail90": float(max(tail90_errors)) if tail90_errors else 0.0,
        "mean_abs_delta_tau_tail90": float(np.mean(tail90_errors)) if tail90_errors else 0.0,
        "max_abs_delta_tau_tail95": float(max(tail95_errors)) if tail95_errors else 0.0,
        "mean_abs_delta_tau_tail95": float(np.mean(tail95_errors)) if tail95_errors else 0.0,
    }


# ---------------------------------------------------------------------------
# Robust Z-scoring (exact smoke_test_modal.py hierarchy)
# ---------------------------------------------------------------------------


def compute_robust_location_scale(
    vec: NDArray[Any] | Sequence[float],
    eps: float = 1e-8,
) -> tuple[float, float, float, bool]:
    """Compute ``(median, raw_mad, scale, is_constant)`` using exact zero-MAD fallback.

    Hierarchy matches ``scripts/smoke_test_modal.py:robust_zscore``:
    1. ``1.4826 * mad + eps`` when ``mad > 0``
    2. Else on ``non_med = arr[arr != med]``:
       - ``1.4826 * nz_mad`` if ``nz_mad > 0``
       - ``nz_iqr / 1.349`` if ``nz_iqr > 0``
       - ``nz_std`` if ``nz_std > 0``
       - ``mean(|non_med - med|)`` otherwise
       plus ``eps``.
    3. If ``non_med`` is empty, returns ``is_constant=True`` and ``scale=eps``.
    """
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"vec must be 1D (got shape {arr.shape})")
    if arr.size == 0:
        raise ValueError("vec must be non-empty")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("vec must contain only finite values")

    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad > 0.0:
        return med, mad, 1.4826 * mad + eps, False

    non_med = arr[arr != med]
    if non_med.size == 0:
        return med, 0.0, float(eps), True

    nz_mad = float(np.median(np.abs(non_med - med)))
    nz_iqr = float(np.percentile(non_med, 75) - np.percentile(non_med, 25))
    nz_std = float(np.std(non_med))
    if nz_mad > 0.0:
        fallback = 1.4826 * nz_mad
    elif nz_iqr > 0.0:
        fallback = nz_iqr / 1.349
    elif nz_std > 0.0:
        fallback = nz_std
    else:
        fallback = float(np.mean(np.abs(non_med - med)))
    return med, mad, fallback + eps, False


def robust_zscore(
    vec: NDArray[Any] | Sequence[float],
    eps: float = 1e-8,
) -> NDArray[np.float64]:
    """Standardize a 1D vector with median / ``1.4826 * MAD`` and zero-MAD fallback."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"vec must be 1D (got shape {arr.shape})")
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    med, _mad, scale, is_constant = compute_robust_location_scale(arr, eps=eps)
    if is_constant:
        return np.zeros_like(arr, dtype=np.float64)
    return ((arr - med) / scale).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# Vectorized directed XSum & XCos query operators and all-vs-all engines
# ---------------------------------------------------------------------------


def _select_top_extreme_from_arrays(
    cols: NDArray[np.int64],
    vals: NDArray[np.float64],
    top_n: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    """Select Top-N strictly positive and Top-N strictly negative entries deterministically.

    Tie-breaking:
    - Positive ``U_q``: descending ``val``, then ascending column index.
    - Negative ``D_q``: ascending ``val`` (descending ``|val|``), then ascending column index.
    """
    pos_mask = vals > 0.0
    pos_cols = cols[pos_mask]
    pos_vals = vals[pos_mask]
    if pos_vals.size > top_n:
        thresh = float(np.partition(-pos_vals, top_n - 1)[top_n - 1])
        cand = np.flatnonzero(-pos_vals <= thresh)
        order = np.lexsort((pos_cols[cand], -pos_vals[cand]))[:top_n]
        sel_pos_cols = pos_cols[cand[order]]
        sel_pos_vals = pos_vals[cand[order]]
    elif pos_vals.size > 0:
        order = np.lexsort((pos_cols, -pos_vals))
        sel_pos_cols = pos_cols[order]
        sel_pos_vals = pos_vals[order]
    else:
        sel_pos_cols = np.empty(0, dtype=np.int64)
        sel_pos_vals = np.empty(0, dtype=np.float64)

    neg_mask = vals < 0.0
    neg_cols = cols[neg_mask]
    neg_vals = vals[neg_mask]
    if neg_vals.size > top_n:
        thresh = float(np.partition(neg_vals, top_n - 1)[top_n - 1])
        cand = np.flatnonzero(neg_vals <= thresh)
        order = np.lexsort((neg_cols[cand], neg_vals[cand]))[:top_n]
        sel_neg_cols = neg_cols[cand[order]]
        sel_neg_vals = neg_vals[cand[order]]
    elif neg_vals.size > 0:
        order = np.lexsort((neg_cols, neg_vals))
        sel_neg_cols = neg_cols[order]
        sel_neg_vals = neg_vals[order]
    else:
        sel_neg_cols = np.empty(0, dtype=np.int64)
        sel_neg_vals = np.empty(0, dtype=np.float64)

    return sel_pos_cols, sel_pos_vals, sel_neg_cols, sel_neg_vals


def _finalize_query_operators(
    m: int,
    g: int,
    sign_indices: list[NDArray[np.int64]],
    sign_data: list[NDArray[np.float64]],
    val_indices: list[NDArray[np.int64]],
    val_data: list[NDArray[np.float64]],
    row_nnz: list[int],
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """Assemble ``(Q_sign, Q_val, Q_mask)`` CSR matrices of shape ``(m, g)``."""
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(row_nnz, out=indptr[1:])
    total_nnz = int(indptr[-1])
    if total_nnz == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_d = np.empty(0, dtype=np.float64)
        q_sign = sparse.csr_matrix((empty_d, empty_i, indptr), shape=(m, g), dtype=np.float64)
        q_val = sparse.csr_matrix((empty_d, empty_i, indptr), shape=(m, g), dtype=np.float64)
        q_mask = sparse.csr_matrix((empty_d, empty_i, indptr), shape=(m, g), dtype=np.float64)
        return q_sign, q_val, q_mask

    all_cols = np.concatenate(sign_indices).astype(np.int32, copy=False)
    all_sign = np.concatenate(sign_data).astype(np.float64, copy=False)
    all_val_cols = np.concatenate(val_indices).astype(np.int32, copy=False)
    all_val = np.concatenate(val_data).astype(np.float64, copy=False)
    all_mask = np.ones(total_nnz, dtype=np.float64)

    q_sign = sparse.csr_matrix((all_sign, all_cols, indptr.copy()), shape=(m, g), dtype=np.float64)
    q_val = sparse.csr_matrix(
        (all_val, all_val_cols, indptr.copy()), shape=(m, g), dtype=np.float64
    )
    q_mask = sparse.csr_matrix(
        (all_mask, all_cols.copy(), indptr.copy()), shape=(m, g), dtype=np.float64
    )
    q_sign.sort_indices()
    q_val.sort_indices()
    q_mask.sort_indices()
    return q_sign, q_val, q_mask


def build_sparse_query_operators_from_csr(
    mat_csr: sparse.csr_matrix,
    top_n: int,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """Build ``(Q_sign, Q_val, Q_mask)`` sparse query matrices from a CSR matrix."""
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1 (got {top_n})")
    csr = mat_csr.tocsr()
    m, g = csr.shape

    sign_indices: list[NDArray[np.int64]] = []
    sign_data: list[NDArray[np.float64]] = []
    val_indices: list[NDArray[np.int64]] = []
    val_data: list[NDArray[np.float64]] = []
    row_nnz: list[int] = []

    indptr = csr.indptr
    indices = csr.indices
    data = csr.data

    for row_idx in range(m):
        start = int(indptr[row_idx])
        end = int(indptr[row_idx + 1])
        if start == end:
            row_nnz.append(0)
            continue
        r_cols = indices[start:end].astype(np.int64, copy=False)
        r_vals = data[start:end].astype(np.float64, copy=False)
        pos_c, pos_v, neg_c, neg_v = _select_top_extreme_from_arrays(r_cols, r_vals, top_n)
        n_pos = pos_c.size
        n_neg = neg_c.size
        n_tot = n_pos + n_neg
        row_nnz.append(int(n_tot))
        if n_tot == 0:
            continue

        s_cols = np.concatenate([pos_c, neg_c])
        s_signs = np.concatenate(
            [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
        )
        s_vals = np.concatenate([pos_v, neg_v])
        norm_q = float(np.linalg.norm(s_vals))
        s_unit = s_vals / norm_q if norm_q > 0.0 else np.zeros_like(s_vals)

        sign_indices.append(s_cols)
        sign_data.append(s_signs)
        val_indices.append(s_cols)
        val_data.append(s_unit)

    return _finalize_query_operators(m, g, sign_indices, sign_data, val_indices, val_data, row_nnz)


def compute_all_vs_all_xsum_xcos_stage1(
    stage1_csr: sparse.csr_matrix,
    top_n: int,
    *,
    block_size: int = _STAGE1_BLOCK_SIZE,
    eps_cos: float = _COSINE_EPS,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute directed all-vs-all ``(S_xsum, S_xcos)`` in ``float32`` on Stage 1 CSR.

    ``S[j, k] = score(query=j, ref=k)`` preserving directed asymmetry.
    """
    csr = stage1_csr.tocsr()
    m, _g = csr.shape
    if m < 2:
        raise ValueError(f"At least 2 rows required for all-vs-all scoring (got {m})")
    if csr.nnz > 0 and not bool(np.all(np.isfinite(csr.data))):
        raise ValueError("stage1_csr contains non-finite values")

    q_sign, q_val, q_mask = build_sparse_query_operators_from_csr(csr, top_n=top_n)
    s_xsum = np.empty((m, m), dtype=np.float32)
    s_xcos = np.empty((m, m), dtype=np.float32)

    step = max(1, int(block_size))
    for col_start in range(0, m, step):
        col_end = min(m, col_start + step)
        r_block = csr[col_start:col_end].toarray().astype(np.float64, copy=False)
        r_block_t = r_block.T
        s_xsum[:, col_start:col_end] = (q_sign @ r_block_t).astype(np.float32)
        num = q_val @ r_block_t
        ref_sq = q_mask @ (r_block * r_block).T
        denom = np.sqrt(np.maximum(0.0, ref_sq)) + eps_cos
        s_xcos[:, col_start:col_end] = np.clip(num / denom, -1.0, 1.0).astype(np.float32)

    return s_xsum, s_xcos


def _build_stage2_query_operators_and_norms(
    stage2_lfc_f16: NDArray[Any],
    top_ns: Sequence[int],
    *,
    eps_zscore: float = 1e-8,
    chunk_rows: int = 64,
) -> tuple[
    NDArray[np.float32],
    dict[int, tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]],
]:
    """Single-pass read of persisted ``float16`` Stage 2 LFCs to build query operators and norms."""
    if stage2_lfc_f16.ndim != 2:
        raise ValueError(f"stage2_lfc must be 2D (got shape {stage2_lfc_f16.shape})")
    if stage2_lfc_f16.dtype != np.float16:
        raise ValueError(
            f"Expected persisted stage2_lfc.npy dtype float16, got {stage2_lfc_f16.dtype}"
        )
    m, g = stage2_lfc_f16.shape
    if m < 2:
        raise ValueError(f"At least 2 rows required for all-vs-all scoring (got {m})")

    stage2_l2_norm = np.empty(m, dtype=np.float32)
    accum: dict[
        int,
        tuple[
            list[NDArray[np.int64]],
            list[NDArray[np.float64]],
            list[NDArray[np.int64]],
            list[NDArray[np.float64]],
            list[int],
        ],
    ] = {int(n): ([], [], [], [], []) for n in top_ns}

    col_arange = np.arange(g, dtype=np.int64)
    step = max(1, int(chunk_rows))
    for row_start in range(0, m, step):
        row_end = min(m, row_start + step)
        chunk_f64 = np.asarray(stage2_lfc_f16[row_start:row_end], dtype=np.float64)
        if not bool(np.all(np.isfinite(chunk_f64))):
            raise ValueError(
                f"Persisted stage2_lfc.npy contains non-finite values in rows "
                f"[{row_start}, {row_end})"
            )
        stage2_l2_norm[row_start:row_end] = np.linalg.norm(chunk_f64, axis=1).astype(np.float32)

        for local_i in range(row_end - row_start):
            z_row = robust_zscore(chunk_f64[local_i], eps=eps_zscore)
            nz_cols = np.flatnonzero(z_row != 0.0)
            nz_vals = z_row[nz_cols] if nz_cols.size < g else z_row
            active_cols = nz_cols if nz_cols.size < g else col_arange

            for n in top_ns:
                sign_idx, sign_dat, val_idx, val_dat, row_nnz = accum[int(n)]
                pos_c, pos_v, neg_c, neg_v = _select_top_extreme_from_arrays(
                    active_cols, nz_vals, int(n)
                )
                n_pos = pos_c.size
                n_neg = neg_c.size
                n_tot = n_pos + n_neg
                row_nnz.append(int(n_tot))
                if n_tot == 0:
                    continue
                s_cols = np.concatenate([pos_c, neg_c])
                s_signs = np.concatenate(
                    [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
                )
                s_vals = np.concatenate([pos_v, neg_v])
                norm_q = float(np.linalg.norm(s_vals))
                s_unit = s_vals / norm_q if norm_q > 0.0 else np.zeros_like(s_vals)
                sign_idx.append(s_cols)
                sign_dat.append(s_signs)
                val_idx.append(s_cols)
                val_dat.append(s_unit)

    operators: dict[int, tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]] = {}
    for n in top_ns:
        sign_idx, sign_dat, val_idx, val_dat, row_nnz = accum[int(n)]
        operators[int(n)] = _finalize_query_operators(
            m, g, sign_idx, sign_dat, val_idx, val_dat, row_nnz
        )
    return stage2_l2_norm, operators


def _compute_stage2_all_vs_all_from_operators(
    stage2_lfc_f16: NDArray[Any],
    q_sign: sparse.csr_matrix,
    q_val: sparse.csr_matrix,
    q_mask: sparse.csr_matrix,
    *,
    eps_zscore: float = 1e-8,
    eps_cos: float = _COSINE_EPS,
    block_size: int = _STAGE2_BLOCK_SIZE,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute directed all-vs-all Stage 2 ``(S_xsum, S_xcos)`` in ``float32``."""
    m, g = stage2_lfc_f16.shape
    s_xsum = np.empty((m, m), dtype=np.float32)
    s_xcos = np.empty((m, m), dtype=np.float32)

    step = max(1, int(block_size))
    for col_start in range(0, m, step):
        col_end = min(m, col_start + step)
        width = col_end - col_start
        chunk_f64 = np.asarray(stage2_lfc_f16[col_start:col_end], dtype=np.float64)
        z_block = np.empty((width, g), dtype=np.float64)
        for local_i in range(width):
            z_block[local_i] = robust_zscore(chunk_f64[local_i], eps=eps_zscore)

        z_block_t = z_block.T
        s_xsum[:, col_start:col_end] = (q_sign @ z_block_t).astype(np.float32)
        num = q_val @ z_block_t
        ref_sq = q_mask @ (z_block * z_block).T
        denom = np.sqrt(np.maximum(0.0, ref_sq)) + eps_cos
        s_xcos[:, col_start:col_end] = np.clip(num / denom, -1.0, 1.0).astype(np.float32)

    return s_xsum, s_xcos


def compute_all_vs_all_xsum_xcos_stage2(
    stage2_lfc_f16: NDArray[Any],
    top_n: int,
    *,
    eps_zscore: float = 1e-8,
    eps_cos: float = _COSINE_EPS,
    block_size: int = _STAGE2_BLOCK_SIZE,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute directed all-vs-all ``(S_xsum, S_xcos)`` from persisted ``float16`` Stage 2 LFCs."""
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1 (got {top_n})")
    _norms, ops = _build_stage2_query_operators_and_norms(
        stage2_lfc_f16, top_ns=(top_n,), eps_zscore=eps_zscore
    )
    q_sign, q_val, q_mask = ops[int(top_n)]
    return _compute_stage2_all_vs_all_from_operators(
        stage2_lfc_f16,
        q_sign,
        q_val,
        q_mask,
        eps_zscore=eps_zscore,
        eps_cos=eps_cos,
        block_size=block_size,
    )


# ---------------------------------------------------------------------------
# Off-diagonal null summarization (quantiles, theta95, promiscuity)
# ---------------------------------------------------------------------------


def summarize_off_diagonal_null(
    score_matrix: NDArray[Any],
    quantile_grid: NDArray[np.float32],
    *,
    sample_cols: int = 64,
) -> dict[str, Any]:
    """Compress directed ``(M, M)`` scores onto off-diagonal quantiles, ``theta95``, promiscuity.

    Exact ``theta95`` and ``promiscuity`` are computed over all ``M * (M - 1)``
    off-diagonal ``|S[j, k]|`` values BEFORE quantile compression.
    """
    arr = np.asarray(score_matrix)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError(f"score_matrix must be square with M >= 2 (got shape {arr.shape})")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("score_matrix contains NaN or Inf values")

    m = arr.shape[0]
    abs_s = np.abs(arr).astype(np.float32, copy=False)

    # Exact global 95th percentile across all M * (M - 1) off-diagonal entries.
    off_diag_mask = ~np.eye(m, dtype=bool)
    all_off_diag = abs_s[off_diag_mask]
    theta95 = np.float32(np.percentile(all_off_diag, 95.0))
    del all_off_diag

    # Exact per-column promiscuity before quantile compression: mean_{j != k}(|S[j, k]| >= theta95).
    hits = abs_s >= theta95
    np.fill_diagonal(hits, False)
    promiscuity = (hits.sum(axis=0, dtype=np.int64) / float(m - 1)).astype(np.float32)
    promiscuity = np.clip(promiscuity, np.float32(0.0), np.float32(1.0))
    del hits

    # Column-wise quantile compression in float64 -> float32 (monotone non-decreasing).
    grid_f64 = quantile_grid.astype(np.float64)
    q_matrix = np.empty((m, quantile_grid.size), dtype=np.float32)
    for col_start in range(0, m, _QUANTILE_COL_CHUNK):
        col_end = min(m, col_start + _QUANTILE_COL_CHUNK)
        width = col_end - col_start
        chunk_cols = np.empty((width, m - 1), dtype=np.float64)
        for local_i, k in enumerate(range(col_start, col_end)):
            chunk_cols[local_i, :k] = abs_s[:k, k]
            chunk_cols[local_i, k:] = abs_s[k + 1 :, k]
        q_chunk = np.quantile(chunk_cols, grid_f64, axis=1, method=QUANTILE_METHOD).T
        q_f32 = q_chunk.astype(np.float32)
        q_matrix[col_start:col_end] = np.maximum.accumulate(q_f32, axis=1)

    if not bool(np.all(np.isfinite(q_matrix))):
        raise RuntimeError("Computed q_matrix contains non-finite values")
    if not bool(np.isfinite(theta95)) or not bool(np.all(np.isfinite(promiscuity))):
        raise RuntimeError("Computed theta95 or promiscuity contains non-finite values")

    tau_audit = audit_quantile_tau_accuracy(
        abs_s, q_matrix, quantile_grid, sample_cols=sample_cols
    )

    return {
        "q_matrix": q_matrix,
        "theta95": theta95,
        "promiscuity": promiscuity,
        "tau_audit": tau_audit,
    }


def _compute_mixed_modality_background_diagnostic(
    score_matrix: NDArray[Any],
    modalities: Sequence[str],
    q_all: NDArray[np.float32],
    promiscuity_all: NDArray[np.float32],
    theta95_all: float,
    quantile_grid: NDArray[np.float32],
    *,
    sample_cols: int = 64,
) -> dict[str, Any] | None:
    """Compare ``drugs_only`` vs ``all_perturbations_in_context`` background on mixed contexts."""
    drug_idx = np.array(
        [i for i, mod in enumerate(modalities) if mod == "small_molecule"], dtype=int
    )
    crispr_idx = np.array(
        [i for i, mod in enumerate(modalities) if mod == "crispr_knockdown"], dtype=int
    )
    if drug_idx.size < 2 or crispr_idx.size < 1:
        return None

    abs_s = np.abs(np.asarray(score_matrix, dtype=np.float32))
    n_drugs = int(drug_idx.size)
    drug_sub = abs_s[np.ix_(drug_idx, drug_idx)]
    drug_off_mask = ~np.eye(n_drugs, dtype=bool)
    theta95_drugs = float(np.percentile(drug_sub[drug_off_mask], 95.0))

    drug_hits = drug_sub >= np.float32(theta95_drugs)
    np.fill_diagonal(drug_hits, False)
    promiscuity_drugs_only = (drug_hits.sum(axis=0, dtype=np.int64) / float(n_drugs - 1)).astype(
        np.float64
    )
    promiscuity_all_on_drugs = promiscuity_all[drug_idx].astype(np.float64)

    std_a = float(np.std(promiscuity_all_on_drugs))
    std_b = float(np.std(promiscuity_drugs_only))
    if std_a > 0.0 and std_b > 0.0:
        prom_pearson = float(np.corrcoef(promiscuity_all_on_drugs, promiscuity_drugs_only)[0, 1])
    else:
        prom_pearson = 1.0 if np.allclose(promiscuity_all_on_drugs, promiscuity_drugs_only) else 0.0

    # Compare tau under all-perturbations vs drugs-only background on sampled columns.
    m = abs_s.shape[0]
    n_sample = max(1, min(int(sample_cols), m))
    col_indices = np.unique(np.linspace(0, m - 1, n_sample, dtype=int))
    grid_f64 = quantile_grid.astype(np.float64)
    drug_set = set(drug_idx.tolist())

    delta_all: list[float] = []
    delta_tail90: list[float] = []
    for k in col_indices:
        k_int = int(k)
        bg_rows = drug_idx[drug_idx != k_int] if k_int in drug_set else drug_idx
        col_drugs = abs_s[bg_rows, k_int].astype(np.float64)
        q_drugs_k = np.quantile(col_drugs, grid_f64, method=QUANTILE_METHOD).astype(np.float32)
        q_drugs_k = np.maximum.accumulate(q_drugs_k)

        col_all = np.delete(abs_s[:, k_int], k_int).astype(np.float64)
        probes = np.quantile(col_all, np.linspace(0.05, 0.995, 50), method=QUANTILE_METHOD)
        q_all_k = q_all[k_int]
        for s in probes:
            tau_all = compute_tau_from_quantiles(float(s), q_all_k, quantile_grid)
            tau_drugs = compute_tau_from_quantiles(float(s), q_drugs_k, quantile_grid)
            diff = abs(tau_all - tau_drugs)
            delta_all.append(diff)
            if abs(tau_all) >= 90.0 or abs(tau_drugs) >= 90.0:
                delta_tail90.append(diff)

    return {
        "metric_key": "stage1_xsum_n150",
        "n_total": int(m),
        "n_drugs": n_drugs,
        "n_crispr": int(crispr_idx.size),
        "theta95_all_perturbations": float(theta95_all),
        "theta95_drugs_only": float(theta95_drugs),
        "promiscuity_pearson_all_vs_drugs_only": prom_pearson,
        "mean_abs_delta_tau_all_vs_drugs_only": float(np.mean(delta_all)) if delta_all else 0.0,
        "max_abs_delta_tau_all_vs_drugs_only": float(max(delta_all)) if delta_all else 0.0,
        "mean_abs_delta_tau_tail90_all_vs_drugs_only": (
            float(np.mean(delta_tail90)) if delta_tail90 else 0.0
        ),
        "n_cols_audited": int(col_indices.size),
    }


# ---------------------------------------------------------------------------
# Drug-anchored Szalai viability / stress guardrail (no composition bias)
# ---------------------------------------------------------------------------


def compute_szalai_guardrail(
    stage1_csr: sparse.csr_matrix,
    gene_vocab: Sequence[str],
    modalities: Sequence[str],
    *,
    row_l2_norms: NDArray[np.float64] | None = None,
    eps: float = 1e-8,
    eps_cos: float = _COSINE_EPS,
) -> dict[str, Any]:
    """Compute raw Szalai cosines, triggered markers, and drug-anchored robust Z-scores.

    CRITICAL (composition-bias guardrail): reference ``(median, MAD, scale)`` are
    computed EXCLUSIVELY over ``modality == "small_molecule"`` rows (falling back
    to all rows ONLY if zero small-molecule rows exist in a synthetic test), then
    applied unchanged to standardize ALL rows (including CRISPRi perturbations).
    """
    csr = stage1_csr.tocsr()
    m, g = csr.shape
    if len(gene_vocab) != g:
        raise ValueError(f"gene_vocab length {len(gene_vocab)} != matrix columns {g}")
    if len(modalities) != m:
        raise ValueError(f"modalities length {len(modalities)} != matrix rows {m}")

    gene_to_col = {gene.upper(): idx for idx, gene in enumerate(gene_vocab)}
    v_stress = np.zeros(g, dtype=np.float64)
    present_up: list[tuple[str, int]] = []
    present_down: list[tuple[str, int]] = []
    missing_genes: list[str] = []

    for gene in SZALAI_STRESS_UP:
        col = gene_to_col.get(gene)
        if col is not None:
            v_stress[col] = 1.0
            present_up.append((gene, col))
        else:
            missing_genes.append(gene)

    for gene in SZALAI_PROLIF_DOWN:
        col = gene_to_col.get(gene)
        if col is not None:
            v_stress[col] = -1.0
            present_down.append((gene, col))
        else:
            missing_genes.append(gene)

    if row_l2_norms is None:
        sq = csr.astype(np.float64)
        sq.data **= 2
        norms = np.sqrt(np.asarray(sq.sum(axis=1)).ravel())
    else:
        norms = np.asarray(row_l2_norms, dtype=np.float64)
        if norms.shape != (m,):
            raise ValueError(f"row_l2_norms shape {norms.shape} != ({m},)")

    norm_v = math.sqrt(float(len(SZALAI_STRESS_UP) + len(SZALAI_PROLIF_DOWN)))
    dots = np.asarray(csr.astype(np.float64) @ v_stress, dtype=np.float64).ravel()
    raw_cosines = np.clip(dots / (norms * norm_v + eps_cos), -1.0, 1.0)

    # Drug-anchored reference distribution (no CRISPRi composition bias).
    drug_mask = np.array([mod == "small_molecule" for mod in modalities], dtype=bool)
    n_drugs = int(drug_mask.sum())
    if n_drugs > 0:
        ref_vals = raw_cosines[drug_mask]
        ref_modality = "small_molecule"
    else:
        ref_vals = raw_cosines
        ref_modality = "all_rows_fallback"

    ref_med, ref_mad, ref_scale, _is_const = compute_robust_location_scale(ref_vals, eps=eps)
    z_scores = ((raw_cosines - ref_med) / ref_scale).astype(np.float64)
    if not bool(np.all(np.isfinite(z_scores))):
        raise RuntimeError("Computed Szalai viability_stress_score contains non-finite values")

    # Extract triggered stress/proliferation genes per row via minimal column slice.
    panel_entries = [(f"+{gene}", col, True) for gene, col in present_up] + [
        (f"-{gene}", col, False) for gene, col in present_down
    ]
    if panel_entries:
        panel_cols = [col for _, col, _ in panel_entries]
        panel_dense = csr[:, panel_cols].toarray()
        triggered_all: list[list[str]] = []
        for row_idx in range(m):
            row_vals = panel_dense[row_idx]
            row_trig = [
                label
                for j, (label, _col, is_up) in enumerate(panel_entries)
                if (row_vals[j] > 0.0 if is_up else row_vals[j] < 0.0)
            ]
            triggered_all.append(row_trig)
    else:
        triggered_all = [[] for _ in range(m)]

    return {
        "viability_stress_raw_cosine": raw_cosines.astype(np.float32),
        "viability_stress_score": z_scores.astype(np.float32),
        "stress_genes_triggered": triggered_all,
        "szalai_ref_median": float(ref_med),
        "szalai_ref_mad": float(ref_mad),
        "szalai_ref_scale": float(ref_scale),
        "szalai_ref_n_drugs": n_drugs,
        "szalai_ref_modality": ref_modality,
        "panel_genes_present": [gene for gene, _ in present_up]
        + [gene for gene, _ in present_down],
        "panel_genes_missing": missing_genes,
    }


# ---------------------------------------------------------------------------
# Artifact I/O helpers (Parquet, SHA-256, manifest)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_metadata_parquet(
    metadata_path: Path,
    *,
    promiscuity_score: NDArray[np.float32],
    viability_stress_score: NDArray[np.float32],
    viability_stress_raw_cosine: NDArray[np.float32],
    stress_genes_triggered: list[list[str]],
    l2_offtarget_norm: NDArray[np.float32],
    stage2_l2_norm: NDArray[np.float32],
) -> None:
    """Update the 6 derived columns in ``metadata.parquet`` preserving schema & row order."""
    table = pq.read_table(metadata_path)
    n_rows = table.num_rows
    if promiscuity_score.shape != (n_rows,):
        raise ValueError(
            f"Derived column length {promiscuity_score.shape[0]} != metadata rows {n_rows}"
        )

    derived_specs: list[tuple[str, Any, pa.DataType]] = [
        ("promiscuity_score", promiscuity_score, pa.float32()),
        ("viability_stress_score", viability_stress_score, pa.float32()),
        ("viability_stress_raw_cosine", viability_stress_raw_cosine, pa.float32()),
        ("stress_genes_triggered", stress_genes_triggered, pa.list_(pa.string())),
        ("l2_offtarget_norm", l2_offtarget_norm, pa.float32()),
        ("stage2_l2_norm", stage2_l2_norm, pa.float32()),
    ]

    for col_name, values, default_type in derived_specs:
        if col_name in table.column_names:
            col_idx = table.schema.get_field_index(col_name)
            existing_field = table.schema.field(col_idx)
            target_field = existing_field.with_nullable(False)
            col_array = pa.array(values, type=target_field.type)
            table = table.set_column(col_idx, target_field, col_array)
        else:
            target_field = pa.field(col_name, default_type, nullable=False)
            col_array = pa.array(values, type=default_type)
            table = table.append_column(target_field, col_array)

    tmp_path = metadata_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="zstd", store_schema=True)
    tmp_path.replace(metadata_path)


# ---------------------------------------------------------------------------
# End-to-end context null builder
# ---------------------------------------------------------------------------


def _validate_top_ns(top_ns: Sequence[int]) -> tuple[int, ...]:
    """Validate and normalize ``top_ns``."""
    parsed = tuple(int(n) for n in top_ns)
    if not parsed:
        raise ValueError("top_ns must be non-empty")
    if any(n < 1 for n in parsed):
        raise ValueError(f"All top_ns entries must be >= 1 (got {parsed})")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"top_ns must not contain duplicates (got {parsed})")
    return parsed


def build_null_distributions_for_context(
    context_dir: Path,
    *,
    top_ns: Sequence[int] = (100, 150),
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Build ``null_distributions.npz`` and update ``metadata.parquet`` & ``manifest.json``.

    Parameters
    ----------
    context_dir:
        Directory containing ``manifest.json``, ``metadata.parquet``,
        ``stage1_ranks.npz``, and ``stage2_lfc.npy`` (persisted ``float16``).
    top_ns:
        Top-N extreme gene set sizes per polarity (default ``(100, 150)``).
    eps:
        Numerical stabilization epsilon for ``robust_zscore`` and Szalai Z-scoring.

    Returns
    -------
    dict[str, Any]
        JSON-serializable summary of metrics, audits, guardrails, and SHA-256 digests.
    """
    t0 = time.perf_counter()
    ctx_dir = Path(context_dir)
    top_ns_tuple = _validate_top_ns(top_ns)

    manifest_path = ctx_dir / "manifest.json"
    metadata_path = ctx_dir / "metadata.parquet"
    stage1_path = ctx_dir / "stage1_ranks.npz"
    stage2_path = ctx_dir / "stage2_lfc.npy"
    null_path = ctx_dir / "null_distributions.npz"

    for required in (manifest_path, metadata_path, stage1_path, stage2_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required context artifact missing: {required}")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    gene_vocab = list(manifest["gene_vocab"])
    context_id = str(manifest.get("context_id", ctx_dir.name))

    meta_table = pq.read_table(metadata_path)
    m = meta_table.num_rows
    g = len(gene_vocab)
    if m < 2:
        raise ValueError(f"Context {context_id!r} must have at least 2 perturbations (got {m})")
    if "row_index" in meta_table.column_names:
        row_indices = meta_table["row_index"].to_pylist()
        if row_indices != list(range(m)):
            raise ValueError("metadata.parquet row_index must be contiguous 0..M-1")
    modalities: list[str] = [str(v) for v in meta_table["modality"].to_pylist()]

    # Load Stage 1 CSR and validate shape / finiteness.
    stage1_csr = sparse.load_npz(stage1_path).tocsr()
    if stage1_csr.shape != (m, g):
        raise ValueError(
            f"stage1_ranks.npz shape {stage1_csr.shape} != expected ({m}, {g})"
        )
    if stage1_csr.nnz > 0 and not bool(np.all(np.isfinite(stage1_csr.data))):
        raise ValueError("stage1_ranks.npz contains non-finite values")

    # Stage 1 row L2 norms (float64 -> float32) and drug-anchored Szalai guardrail.
    sq_stage1 = stage1_csr.astype(np.float64)
    sq_stage1.data **= 2
    stage1_l2_f64 = np.sqrt(np.asarray(sq_stage1.sum(axis=1)).ravel())
    del sq_stage1
    l2_offtarget_norm = stage1_l2_f64.astype(np.float32)

    szalai = compute_szalai_guardrail(
        stage1_csr,
        gene_vocab,
        modalities,
        row_l2_norms=stage1_l2_f64,
        eps=eps,
    )

    quantile_grid = build_quantile_grid()
    npz_payload: dict[str, Any] = {
        "quantile_grid": quantile_grid,
        "background_n": np.int32(m - 1),
        "row_count": np.int32(m),
    }

    theta95_by_metric: dict[str, float] = {}
    promiscuity_by_metric: dict[str, NDArray[np.float32]] = {}
    tau_audit_by_metric: dict[str, dict[str, float | int]] = {}
    mixed_modality_diag: dict[str, Any] | None = None

    # Stage 1 all-vs-all nulls (one top_n at a time to bound peak RAM).
    for top_n in top_ns_tuple:
        s1_xsum, s1_xcos = compute_all_vs_all_xsum_xcos_stage1(stage1_csr, top_n=top_n)

        key_xsum = f"stage1_xsum_n{top_n}"
        res_xsum = summarize_off_diagonal_null(s1_xsum, quantile_grid)
        npz_payload[f"q_{key_xsum}"] = res_xsum["q_matrix"]
        npz_payload[f"theta95_{key_xsum}"] = res_xsum["theta95"]
        npz_payload[f"promiscuity_{key_xsum}"] = res_xsum["promiscuity"]
        theta95_by_metric[key_xsum] = float(res_xsum["theta95"])
        promiscuity_by_metric[key_xsum] = res_xsum["promiscuity"]
        tau_audit_by_metric[key_xsum] = res_xsum["tau_audit"]

        if key_xsum == "stage1_xsum_n150":
            mixed_modality_diag = _compute_mixed_modality_background_diagnostic(
                s1_xsum,
                modalities,
                res_xsum["q_matrix"],
                res_xsum["promiscuity"],
                float(res_xsum["theta95"]),
                quantile_grid,
            )
        del s1_xsum

        key_xcos = f"stage1_xcos_n{top_n}"
        res_xcos = summarize_off_diagonal_null(s1_xcos, quantile_grid)
        npz_payload[f"q_{key_xcos}"] = res_xcos["q_matrix"]
        npz_payload[f"theta95_{key_xcos}"] = res_xcos["theta95"]
        npz_payload[f"promiscuity_{key_xcos}"] = res_xcos["promiscuity"]
        theta95_by_metric[key_xcos] = float(res_xcos["theta95"])
        promiscuity_by_metric[key_xcos] = res_xcos["promiscuity"]
        tau_audit_by_metric[key_xcos] = res_xcos["tau_audit"]
        del s1_xcos

    # Free Stage 1 matrix before Stage 2 work.
    del stage1_csr

    # Stage 2: load persisted float16 LFCs via mmap and promote chunks to float64.
    stage2_lfc = np.load(stage2_path, mmap_mode="r")
    if stage2_lfc.shape != (m, g):
        raise ValueError(
            f"stage2_lfc.npy shape {stage2_lfc.shape} != expected ({m}, {g})"
        )
    if stage2_lfc.dtype != np.float16:
        raise ValueError(
            f"Expected persisted stage2_lfc.npy dtype float16, got {stage2_lfc.dtype}"
        )

    stage2_l2_norm, stage2_ops = _build_stage2_query_operators_and_norms(
        stage2_lfc, top_ns=top_ns_tuple, eps_zscore=eps
    )

    for top_n in top_ns_tuple:
        q_sign, q_val, q_mask = stage2_ops.pop(int(top_n))
        s2_xsum, s2_xcos = _compute_stage2_all_vs_all_from_operators(
            stage2_lfc, q_sign, q_val, q_mask, eps_zscore=eps
        )
        del q_sign, q_val, q_mask

        key_xsum = f"stage2_xsum_n{top_n}"
        res_xsum = summarize_off_diagonal_null(s2_xsum, quantile_grid)
        npz_payload[f"q_{key_xsum}"] = res_xsum["q_matrix"]
        npz_payload[f"theta95_{key_xsum}"] = res_xsum["theta95"]
        npz_payload[f"promiscuity_{key_xsum}"] = res_xsum["promiscuity"]
        theta95_by_metric[key_xsum] = float(res_xsum["theta95"])
        promiscuity_by_metric[key_xsum] = res_xsum["promiscuity"]
        tau_audit_by_metric[key_xsum] = res_xsum["tau_audit"]
        del s2_xsum

        key_xcos = f"stage2_xcos_n{top_n}"
        res_xcos = summarize_off_diagonal_null(s2_xcos, quantile_grid)
        npz_payload[f"q_{key_xcos}"] = res_xcos["q_matrix"]
        npz_payload[f"theta95_{key_xcos}"] = res_xcos["theta95"]
        npz_payload[f"promiscuity_{key_xcos}"] = res_xcos["promiscuity"]
        theta95_by_metric[key_xcos] = float(res_xcos["theta95"])
        promiscuity_by_metric[key_xcos] = res_xcos["promiscuity"]
        tau_audit_by_metric[key_xcos] = res_xcos["tau_audit"]
        del s2_xcos

    # Release mmap handle cleanly on Windows before hashing/finishing.
    del stage2_lfc

    metric_keys = [
        f"{space}_{metric}_n{n}"
        for space in ("stage1", "stage2")
        for metric in ("xsum", "xcos")
        for n in top_ns_tuple
    ]

    # Persist null_distributions.npz atomically.
    tmp_null = ctx_dir / "null_distributions.tmp.npz"
    np.savez_compressed(tmp_null, **npz_payload)
    tmp_null.replace(null_path)

    primary_promiscuity_key = (
        "stage1_xsum_n150"
        if "stage1_xsum_n150" in promiscuity_by_metric
        else f"stage1_xsum_n{top_ns_tuple[-1]}"
    )

    _update_metadata_parquet(
        metadata_path,
        promiscuity_score=promiscuity_by_metric[primary_promiscuity_key],
        viability_stress_score=szalai["viability_stress_score"],
        viability_stress_raw_cosine=szalai["viability_stress_raw_cosine"],
        stress_genes_triggered=szalai["stress_genes_triggered"],
        l2_offtarget_norm=l2_offtarget_norm,
        stage2_l2_norm=stage2_l2_norm,
    )

    # Enrich manifest.json in place and recompute SHA-256 digests + file sizes.
    manifest["null_config"] = {
        "metric_keys": metric_keys,
        "primary_promiscuity_key": primary_promiscuity_key,
        "top_ns": list(top_ns_tuple),
        "quantile_grid_size": QUANTILE_GRID_SIZE,
        "quantile_dtype": "float32",
        "quantile_method": QUANTILE_METHOD,
        "quantile_segments": [
            {"start": 0.0, "end": 0.90, "count": 90, "step": 0.01, "endpoint": False},
            {"start": 0.90, "end": 0.95, "count": 50, "step": 0.001, "endpoint": False},
            {"start": 0.95, "end": 1.00, "count": 161, "step": 0.0003125, "endpoint": True},
        ],
        "background_policy": "all_perturbations_in_context",
        "background_n": int(m - 1),
        "self_pairs_excluded": True,
        "directed_asymmetry_preserved": True,
        "theta95_by_metric": theta95_by_metric,
        "tau_accuracy_audit": tau_audit_by_metric,
        "mixed_modality_background_diagnostic": mixed_modality_diag,
    }
    manifest["szalai_panel"] = {
        "stress_up": list(SZALAI_STRESS_UP),
        "prolif_down": list(SZALAI_PROLIF_DOWN),
        "szalai_ref_median": szalai["szalai_ref_median"],
        "szalai_ref_mad": szalai["szalai_ref_mad"],
        "szalai_ref_scale": szalai["szalai_ref_scale"],
        "szalai_ref_n_drugs": szalai["szalai_ref_n_drugs"],
        "szalai_ref_modality": szalai["szalai_ref_modality"],
        "panel_genes_present": szalai["panel_genes_present"],
        "panel_genes_missing": szalai["panel_genes_missing"],
    }
    manifest["stage2_zscore_contract"] = {
        "source_dtype": "float16_persisted_promoted_to_float64",
        "eps": float(eps),
        "hierarchy": list(STAGE2_ZSCORE_HIERARCHY),
    }

    sha256_map: dict[str, str] = dict(manifest.get("sha256_map") or {})
    file_sizes_bytes: dict[str, int] = dict(manifest.get("file_sizes_bytes") or {})
    artifact_names = (
        "metadata.parquet",
        "stage1_ranks.npz",
        "stage2_lfc.npy",
        "null_distributions.npz",
    )
    for fname in artifact_names:
        fpath = ctx_dir / fname
        sha256_map[fname] = _sha256_file(fpath)
        file_sizes_bytes[fname] = int(fpath.stat().st_size)
    manifest["sha256_map"] = sha256_map
    manifest["file_sizes_bytes"] = file_sizes_bytes

    manifest_text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")

    elapsed = time.perf_counter() - t0
    return {
        "context_id": context_id,
        "context_dir": str(ctx_dir),
        "n_perturbations": int(m),
        "n_genes": int(g),
        "background_n": int(m - 1),
        "metric_keys": metric_keys,
        "primary_promiscuity_key": primary_promiscuity_key,
        "quantile_grid_size": QUANTILE_GRID_SIZE,
        "quantile_dtype": "float32",
        "quantile_method": QUANTILE_METHOD,
        "theta95_by_metric": theta95_by_metric,
        "promiscuity_stats_by_metric": {
            key: {
                "min": float(np.min(vals)),
                "median": float(np.median(vals)),
                "max": float(np.max(vals)),
            }
            for key, vals in promiscuity_by_metric.items()
        },
        "tau_accuracy_audit": tau_audit_by_metric,
        "szalai_panel": manifest["szalai_panel"],
        "stage2_zscore_contract": manifest["stage2_zscore_contract"],
        "mixed_modality_background_diagnostic": mixed_modality_diag,
        "sha256_map": sha256_map,
        "file_sizes_bytes": file_sizes_bytes,
        "elapsed_seconds": float(elapsed),
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build empirical all-vs-all null distributions and guardrails for PhenoCel."
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--context-dir",
        type=Path,
        help="Path to a single context directory (e.g., indices/v0.1/tahoe_solid).",
    )
    target_group.add_argument(
        "--indices-root",
        type=Path,
        help="Root directory containing one or more context subdirectories with manifest.json.",
    )
    parser.add_argument(
        "--top-ns",
        type=str,
        default="100,150",
        help="Comma-separated Top-N extreme gene set sizes per polarity (default: 100,150).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-8,
        help="Numerical epsilon for robust Z-scoring and Szalai standardization (default: 1e-8).",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional path to write a JSON summary report.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone execution."""
    args = _parse_args(argv)
    top_ns = tuple(int(tok.strip()) for tok in args.top_ns.split(",") if tok.strip())

    if args.context_dir is not None:
        context_dirs = [args.context_dir]
    else:
        root = Path(args.indices_root)
        if not root.is_dir():
            raise FileNotFoundError(f"indices-root does not exist or is not a directory: {root}")
        context_dirs = sorted(
            child
            for child in root.iterdir()
            if child.is_dir() and (child / "manifest.json").is_file()
        )
        if not context_dirs:
            raise FileNotFoundError(
                f"No context subdirectories containing manifest.json found under {root}"
            )

    summaries: dict[str, dict[str, Any]] = {}
    for ctx_dir in context_dirs:
        summary = build_null_distributions_for_context(ctx_dir, top_ns=top_ns, eps=args.eps)
        summaries[summary["context_id"]] = summary
        print(
            f"[build_null_distributions] context={summary['context_id']} "
            f"M={summary['n_perturbations']} G={summary['n_genes']} "
            f"metrics={len(summary['metric_keys'])} "
            f"elapsed={summary['elapsed_seconds']:.2f}s"
        )

    payload: dict[str, Any] = {
        "contexts": summaries,
        "n_contexts": len(summaries),
    }
    if args.summary_output is not None:
        out_path = Path(args.summary_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
