"""Mono-modality empirical null calibration (Q=301 Hazen), masked BH-FDR, and PackBuilder hook.

Strictly obeys:
- Mono-modality backgrounds (``small_molecule`` vs ``small_molecule``,
  ``crispr_knockdown`` vs ``crispr_knockdown``, ``combinatorial`` vs ``combinatorial``).
- Never calibrates against synthetic random gene permutations.
- Ajuste #1 Tara sentinel handling: rows with ``< min_bg_size`` valid background scores
  store finite ``0.0`` sentinels in ``null_distributions.npz`` (to satisfy ``LoadedPack``
  finiteness checks), ``np.nan`` in ``metadata.parquet.promiscuity_score``, and their
  row indices in ``null_config["invalid_row_indices"]``. Query-time calibration NEVER
  treats a sentinel ``0.0`` row as a real empirical null.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy.sparse``,
``phenocel.schemas``, ``phenocel.functional``, and sibling modules inside
``phenocel.scoring``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
import scipy.sparse as sparse
from numpy.typing import NDArray

from phenocel.functional.engine import FUNC_EPS
from phenocel.functional.hooks import make_pathway_activity_hook
from phenocel.schemas import Modality
from phenocel.scoring.calibration import (
    compute_tau_from_quantiles,
    compute_tau_vectorized,
)
from phenocel.scoring.pack_protocols import PackLike
from phenocel.scoring.tara_math import (
    DEFAULT_N0,
    DEFAULT_V2_TOP_N,
    SCORE_EPS,
    compute_min_eval_genes,
)

HAZEN_GRID_SIZE: Final[int] = 301
DEFAULT_NULL_METRICS: Final[tuple[str, ...]] = ("wxsum", "wxcos", "xsum")
_EXACT_THETA95_MAX_M: Final[int] = 4096
_NULL_CHUNK_SIZE: Final[int] = 512


@dataclass(frozen=True)
class EmpiricalCalibrationResult:
    """Calibrated empirical ``tau``, ``p_emp``, and masked ``fdr_bh`` across a catalog."""

    tau: NDArray[np.float64]
    p_emp: NDArray[np.float64]
    fdr_bh: NDArray[np.float64]
    n_eval: int
    calibration_method: Literal["empirical_null", "catalog_percentile_fallback"]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class NullComputationResult:
    """Output returned by ``make_null_builder_hook`` (matches ``NullBuilderHookResultLike``)."""

    arrays: dict[str, NDArray[Any]]
    promiscuity_score: NDArray[np.float32] | None = None
    null_config: dict[str, Any] = field(default_factory=dict)


def build_hazen_q301_grid() -> NDArray[np.float64]:
    """Build exact ``Q = 301`` strictly increasing tail-refined quantile grid on ``[0.0, 1.0]``.

    - ``[0.00, 0.90)``: 90 knots (step ``0.01``)
    - ``[0.90, 0.95)``: 50 knots (step ``0.001``)
    - ``[0.95, 1.00]``: 161 knots (step ``0.0003125``)
    """
    grid = np.concatenate(
        [
            np.linspace(0.0, 0.90, 90, endpoint=False),
            np.linspace(0.90, 0.95, 50, endpoint=False),
            np.linspace(0.95, 1.00, 161, endpoint=True),
        ]
    ).astype(np.float64, copy=False)
    if grid.shape != (HAZEN_GRID_SIZE,):
        raise RuntimeError(f"Expected grid shape ({HAZEN_GRID_SIZE},), got {grid.shape}")
    if float(grid[0]) != 0.0 or float(grid[-1]) != 1.0 or not bool(np.all(np.diff(grid) > 0.0)):
        raise RuntimeError("Hazen quantile grid must strictly increase from 0.0 to 1.0")
    return grid


def benjamini_hochberg_masked(p_values: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """Compute Benjamini-Hochberg FDR strictly over finite ``M_eval`` p-values (Tara-pure).

    Non-finite (``NaN``) entries remain ``NaN`` and do not enter ``M_eval``.
    """
    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.ndim != 1:
        raise ValueError(f"p_values must be 1D (got shape {p_arr.shape})")
    fdr = np.full(p_arr.shape, np.nan, dtype=np.float64)
    eval_idx = np.flatnonzero(np.isfinite(p_arr))
    m_eval = int(eval_idx.size)
    if m_eval == 0:
        return fdr
    p_eval = p_arr[eval_idx]
    if bool(np.any((p_eval < 0.0) | (p_eval > 1.0))):
        raise ValueError("Finite p_values must lie strictly within [0.0, 1.0]")

    order = np.argsort(p_eval, kind="mergesort")
    p_sorted = p_eval[order]
    ranks = np.arange(1, m_eval + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate(((float(m_eval) / ranks) * p_sorted)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_eval = np.empty(m_eval, dtype=np.float64)
    q_eval[order] = q_sorted
    fdr[eval_idx] = q_eval
    return fdr


def _extract_null_config(pack: PackLike) -> Mapping[str, Any]:
    raw = pack.raw_manifest.get("null_config")
    return raw if isinstance(raw, Mapping) else {}


def row_null_valid_mask(
    pack: PackLike,
    q_mat: NDArray[np.float32],
) -> NDArray[np.bool_]:
    """Return boolean mask of rows carrying a genuine (non-sentinel) empirical null (Ajuste #1)."""
    m = pack.n_perturbations
    valid = np.ones(m, dtype=np.bool_)
    if m == 0:
        return valid

    null_cfg = _extract_null_config(pack)
    invalid_raw = null_cfg.get("invalid_row_indices", ())
    if isinstance(invalid_raw, Sequence) and not isinstance(invalid_raw, (str, bytes)):
        for item in invalid_raw:
            idx = int(item)
            if 0 <= idx < m:
                valid[idx] = False

    # Sentinel 0.0 rows have q_row[-1] == 0.0; never treat them as a real null.
    valid &= np.isfinite(q_mat[:, -1]) & (q_mat[:, -1] > np.float32(0.0))

    # Ajuste #1: metadata.parquet.promiscuity_score is NaN for invalid rows when populated.
    prom_arr = pack.metadata.promiscuity_score
    hook_provided = bool(null_cfg.get("hook_provided", False))
    if hook_provided or bool(np.any(np.isfinite(prom_arr))):
        valid &= np.isfinite(prom_arr)

    return valid


def _row_background_n(pack: PackLike, row_idx: int) -> int:
    null_cfg = _extract_null_config(pack)
    mod_map = null_cfg.get("modality_background_n")
    if isinstance(mod_map, Mapping):
        mod = pack.metadata.modality[row_idx]
        if mod in mod_map:
            try:
                val = int(mod_map[mod])
                if val >= 2:
                    return val
            except (TypeError, ValueError):
                pass
    return max(2, int(pack.background_n))


def _mono_modality_catalog_percentile_tau(
    raw_scores: NDArray[np.float64],
    row_modalities: Sequence[Modality],
    eval_mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Tara-masked mono-modality catalog percentile ``tau in [-100, +100]`` fallback."""
    m = int(raw_scores.size)
    tau = np.full(m, np.nan, dtype=np.float64)
    groups: dict[str, list[int]] = {}
    for i in range(m):
        if bool(eval_mask[i]) and math.isfinite(float(raw_scores[i])):
            groups.setdefault(str(row_modalities[i]), []).append(i)

    for indices in groups.values():
        k_g = len(indices)
        idx_arr = np.asarray(indices, dtype=np.int64)
        vals = raw_scores[idx_arr]
        if k_g <= 1:
            tau[idx_arr] = 0.0
            continue
        abs_vals = np.abs(vals)
        sorted_abs = np.sort(abs_vals)
        strictly_less = np.searchsorted(sorted_abs, abs_vals, side="left").astype(np.float64)
        signs = np.where(vals > 0.0, 1.0, np.where(vals < 0.0, -1.0, 0.0))
        g_tau = np.clip(signs * (100.0 / float(k_g - 1)) * strictly_less, -100.0, 100.0)
        g_tau[vals == 0.0] = 0.0
        tau[idx_arr] = g_tau
    return tau


def calibrate_scores_from_pack(
    raw_scores: NDArray[np.floating[Any]],
    pack: PackLike,
    metric_key: str,
    *,
    modalities: Sequence[Modality] | None = None,
) -> EmpiricalCalibrationResult:
    """Calibrate raw connectivity scores against ``pack`` empirical mono-modality nulls.

    Honors Ajuste #1 (rejects sentinel ``0.0`` rows via ``invalid_row_indices``,
    ``np.isfinite(promiscuity_score)``, and ``q_row[-1] > 0.0``) and falls back
    transparently to mono-modality catalog percentile ``tau`` when ``background_n == 0``
    or ``metric_key`` is not precomputed in ``null_distributions.npz``.
    """
    raw_arr = np.asarray(raw_scores, dtype=np.float64)
    m = pack.n_perturbations
    if raw_arr.ndim != 1 or int(raw_arr.shape[0]) != m:
        raise ValueError(
            f"raw_scores shape {raw_arr.shape} != expected ({m},)"
        )

    if modalities is not None:
        allowed_mods = frozenset(modalities)
        mod_mask = np.asarray(
            [mod in allowed_mods for mod in pack.metadata.modality],
            dtype=np.bool_,
        )
    else:
        mod_mask = np.ones(m, dtype=np.bool_)

    finite_mask = np.isfinite(raw_arr) & mod_mask
    tau_out = np.full(m, np.nan, dtype=np.float64)
    p_emp_out = np.full(m, np.nan, dtype=np.float64)
    fdr_out = np.full(m, np.nan, dtype=np.float64)

    q_mat: NDArray[np.float32] | None = None
    fallback_reason: str | None = None
    if pack.background_n <= 0:
        fallback_reason = (
            f"Pack '{pack.pack_id}/{pack.version}' has background_n=0 (no empirical null "
            "precomputed); using mono-modality catalog percentile tau fallback without BH-FDR."
        )
    else:
        try:
            q_mat = pack.null_quantiles(metric_key)
        except KeyError:
            fallback_reason = (
                f"Metric {metric_key!r} not precomputed in null_distributions.npz for pack "
                f"'{pack.pack_id}/{pack.version}'; using mono-modality catalog percentile tau "
                "fallback without BH-FDR."
            )

    if q_mat is None:
        tau_fb = _mono_modality_catalog_percentile_tau(raw_arr, pack.metadata.modality, mod_mask)
        return EmpiricalCalibrationResult(
            tau=tau_fb,
            p_emp=p_emp_out,
            fdr_bh=fdr_out,
            n_eval=int(np.sum(np.isfinite(tau_fb))),
            calibration_method="catalog_percentile_fallback",
            warnings=(fallback_reason,) if fallback_reason else (),
        )

    valid_null = row_null_valid_mask(pack, q_mat)
    eval_mask = finite_mask & valid_null
    eval_idx = np.flatnonzero(eval_mask)
    warnings_list: list[str] = []

    skipped_invalid = int(np.sum(finite_mask & (~valid_null)))
    if skipped_invalid > 0:
        warnings_list.append(
            f"{skipped_invalid} measured row(s) lacked a valid empirical mono-modality null "
            "background (sentinel 0.0 excluded under Tara/Ajuste #1)."
        )

    if eval_idx.size > 0:
        tau_eval = compute_tau_vectorized(
            raw_arr[eval_idx],
            q_mat[eval_idx],
            pack.quantile_grid,
        )
        tau_out[eval_idx] = tau_eval

        for pos, row_i in enumerate(eval_idx.tolist()):
            k_bg = _row_background_n(pack, row_i)
            abs_tau = abs(float(tau_eval[pos]))
            p_val = (1.0 + (1.0 - abs_tau / 100.0) * float(k_bg - 1)) / float(k_bg)
            p_emp_out[row_i] = float(max(1.0 / float(k_bg), min(1.0, p_val)))

        fdr_out = benjamini_hochberg_masked(p_emp_out)

    return EmpiricalCalibrationResult(
        tau=tau_out,
        p_emp=p_emp_out,
        fdr_bh=fdr_out,
        n_eval=int(eval_idx.size),
        calibration_method="empirical_null",
        warnings=tuple(warnings_list),
    )


def calibrate_single_row_from_pack(
    raw_score: float | None,
    pack: PackLike,
    row_idx: int,
    metric_key: str,
) -> tuple[float | None, float | None]:
    """O(1) single-row empirical ``(tau, p_emp)`` calibration respecting Ajuste #1."""
    if raw_score is None or not math.isfinite(raw_score):
        return None, None
    if pack.background_n <= 0:
        return None, None
    try:
        q_mat = pack.null_quantiles(metric_key)
    except KeyError:
        return None, None

    valid_mask = row_null_valid_mask(pack, q_mat)
    if not bool(valid_mask[row_idx]):
        return None, None

    tau = compute_tau_from_quantiles(raw_score, q_mat[row_idx], pack.quantile_grid)
    k_bg = _row_background_n(pack, row_idx)
    p_val = (1.0 + (1.0 - abs(tau) / 100.0) * float(k_bg - 1)) / float(k_bg)
    p_emp = float(max(1.0 / float(k_bg), min(1.0, p_val)))
    return float(tau), p_emp


def calibrate_from_direct_background(
    query_scores: NDArray[np.floating[Any]],
    bg_abs_matrix: NDArray[np.floating[Any]],
    *,
    bg_compound_keys: Sequence[str] | None = None,
    candidate_compound_keys: Sequence[str] | None = None,
    min_bg_size: int = 5,
) -> dict[str, NDArray[np.float64]]:
    """Direct empirical calibration from ``(K_bg, M)`` absolute background matrix.

    Computes exact ``p_emp = (1 + count(|S_bg| >= |s|)) / (1 + K_bg)``, Q=301 Hazen
    ``tau in [-100, +100]``, and masked BH-FDR strictly over valid ``M_eval`` rows.
    """
    qs = np.asarray(query_scores, dtype=np.float64)
    bg = np.asarray(bg_abs_matrix, dtype=np.float64)
    if qs.ndim != 1 or bg.ndim != 2 or bg.shape[1] != qs.shape[0]:
        raise ValueError(
            f"Incompatible shapes: query_scores={qs.shape}, bg_abs_matrix={bg.shape}"
        )

    m = int(qs.shape[0])
    grid = build_hazen_q301_grid()
    tau = np.full(m, np.nan, dtype=np.float64)
    p_emp = np.full(m, np.nan, dtype=np.float64)
    n_bg_used = np.zeros(m, dtype=np.float64)

    bg_keys_arr = (
        np.asarray(bg_compound_keys, dtype=object)
        if (bg_compound_keys is not None and candidate_compound_keys is not None)
        else None
    )

    for k in range(m):
        if not math.isfinite(float(qs[k])):
            continue
        col = bg[:, k]
        valid = np.isfinite(col)
        if bg_keys_arr is not None and candidate_compound_keys is not None:
            ck = candidate_compound_keys[k]
            if ck:
                valid = valid & (bg_keys_arr != ck)
        bg_vals = np.sort(np.abs(col[valid]))
        kb = int(bg_vals.size)
        n_bg_used[k] = float(kb)
        if kb < int(min_bg_size):
            continue
        abs_s = abs(float(qs[k]))
        q_row = np.quantile(bg_vals, grid, method="hazen")
        if abs_s == 0.0:
            tau[k] = 0.0
        else:
            tau[k] = compute_tau_from_quantiles(float(qs[k]), q_row, grid)
        idx_ge = int(np.searchsorted(bg_vals, abs_s, side="left"))
        n_ge = kb - idx_ge
        p_emp[k] = float(1 + n_ge) / float(1 + kb)

    fdr_bh = benjamini_hochberg_masked(p_emp)
    return {
        "tau": tau,
        "p_emp": p_emp,
        "fdr_bh": fdr_bh,
        "n_bg_used": n_bg_used,
    }


def _vectorized_hazen_quantiles_axis0(
    abs_blk: NDArray[np.float32],
    grid: NDArray[np.float64],
    min_bg_size: int,
) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """Vectorized exact Hazen Q=301 quantiles over axis=0 ignoring NaNs (10x faster)."""
    _m_rows, b_cols = abs_blk.shape
    q_len = int(grid.size)
    finite = np.isfinite(abs_blk)
    counts = np.sum(finite, axis=0, dtype=np.int32)
    out = np.zeros((b_cols, q_len), dtype=np.float32)
    valid_cols = np.flatnonzero(counts >= int(min_bg_size))
    if valid_cols.size == 0:
        return out, counts

    s = np.where(finite[:, valid_cols], abs_blk[:, valid_cols], np.float32(np.inf))
    s.sort(axis=0)
    cnt = counts[valid_cols].astype(np.float64)  # (V,)
    # Exact NumPy method="hazen": pos = clip(n * p - 0.5, 0, n - 1)
    pos = np.clip(cnt[:, None] * grid[None, :] - 0.5, 0.0, (cnt - 1.0)[:, None])
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    frac = (pos - lo).astype(np.float32)
    col_arange = np.arange(valid_cols.size)[:, None]
    q_valid = s[lo, col_arange] * (np.float32(1.0) - frac) + s[hi, col_arange] * frac
    out[valid_cols] = q_valid
    return out, counts


def _build_query_sparse_blocks(
    mat: NDArray[np.float64],
    top_n: int,
) -> tuple[
    sparse.csr_matrix,
    sparse.csr_matrix,
    sparse.csr_matrix,
    sparse.csr_matrix,
    sparse.csr_matrix,
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """Extract Top-N P99-winsorized query supports for all rows into float32 CSR matrices."""
    m_rows, g_len = mat.shape
    indptr = np.zeros(m_rows + 1, dtype=np.int64)
    cols_chunks: list[NDArray[np.int32]] = []
    w_chunks: list[NDArray[np.float32]] = []
    s_chunks: list[NDArray[np.float32]] = []

    k_glob = np.zeros(m_rows, dtype=np.float32)
    n_min_eval = np.zeros(m_rows, dtype=np.float32)
    q_abs_mean = np.zeros(m_rows, dtype=np.float32)
    total_q_mass = np.zeros(m_rows, dtype=np.float32)
    total_q_sq = np.zeros(m_rows, dtype=np.float32)

    for j in range(m_rows):
        row = mat[j]
        nz = np.flatnonzero(np.isfinite(row) & (row != 0.0))
        if nz.size == 0:
            indptr[j + 1] = indptr[j]
            continue

        vals_nz = row[nz]
        c_max = max(float(np.percentile(np.abs(vals_nz), 99.0)), SCORE_EPS)

        pos_mask = vals_nz > 0.0
        neg_mask = vals_nz < 0.0

        pos_cols = nz[pos_mask]
        pos_vals = vals_nz[pos_mask]
        if pos_vals.size > top_n:
            order_p = np.lexsort((pos_cols, -pos_vals))[:top_n]
            sel_p_cols = pos_cols[order_p]
            sel_p_vals = pos_vals[order_p]
        else:
            sel_p_cols = pos_cols
            sel_p_vals = pos_vals

        neg_cols = nz[neg_mask]
        neg_vals = vals_nz[neg_mask]
        if neg_vals.size > top_n:
            order_n = np.lexsort((neg_cols, neg_vals))[:top_n]
            sel_n_cols = neg_cols[order_n]
            sel_n_vals = neg_vals[order_n]
        else:
            sel_n_cols = neg_cols
            sel_n_vals = neg_vals

        sel_cols = np.concatenate([sel_p_cols, sel_n_cols]).astype(np.int32, copy=False)
        sel_raw = np.concatenate([sel_p_vals, sel_n_vals]).astype(np.float64, copy=False)
        w = np.sign(sel_raw) * np.minimum(np.abs(sel_raw), c_max)
        s = np.sign(sel_raw)

        k_j = int(sel_cols.size)
        k_glob[j] = np.float32(k_j)
        n_min_eval[j] = np.float32(compute_min_eval_genes(k_j))
        abs_w = np.abs(w)
        mass_j = float(np.sum(abs_w))
        total_q_mass[j] = np.float32(mass_j)
        q_abs_mean[j] = np.float32(mass_j / float(k_j))
        total_q_sq[j] = np.float32(float(np.dot(w, w)))

        cols_chunks.append(sel_cols)
        w_chunks.append(w.astype(np.float32))
        s_chunks.append(s.astype(np.float32))
        indptr[j + 1] = indptr[j] + k_j

    if cols_chunks:
        all_cols = np.concatenate(cols_chunks)
        all_w = np.concatenate(w_chunks)
        all_s = np.concatenate(s_chunks)
        all_abs = np.abs(all_w)
        all_sq = all_w * all_w
        all_ones = np.ones(all_cols.size, dtype=np.float32)
    else:
        all_cols = np.empty(0, dtype=np.int32)
        all_w = np.empty(0, dtype=np.float32)
        all_s = np.empty(0, dtype=np.float32)
        all_abs = np.empty(0, dtype=np.float32)
        all_sq = np.empty(0, dtype=np.float32)
        all_ones = np.empty(0, dtype=np.float32)

    shape = (m_rows, g_len)
    q_w = sparse.csr_matrix((all_w, all_cols, indptr), shape=shape, dtype=np.float32)
    q_abs = sparse.csr_matrix((all_abs, all_cols, indptr), shape=shape, dtype=np.float32)
    q_sq = sparse.csr_matrix((all_sq, all_cols, indptr), shape=shape, dtype=np.float32)
    q_sign = sparse.csr_matrix((all_s, all_cols, indptr), shape=shape, dtype=np.float32)
    q_nz = sparse.csr_matrix((all_ones, all_cols, indptr), shape=shape, dtype=np.float32)
    return (
        q_w,
        q_abs,
        q_sq,
        q_sign,
        q_nz,
        k_glob,
        n_min_eval,
        q_abs_mean,
        total_q_mass,
        total_q_sq,
    )


def make_null_builder_hook(
    *,
    metrics: Sequence[str] = DEFAULT_NULL_METRICS,
    top_n: int = DEFAULT_V2_TOP_N,
    n0: float = DEFAULT_N0,
    compound_keys: Sequence[str | None] | None = None,
    pathway_scores: NDArray[np.floating[Any]] | None = None,
    genes: Sequence[str] | None = None,
    pathway_collection: str = "compact_primary",
    pathway_min_shared: int = 10,
    min_bg_size: int = 5,
) -> Callable[[NDArray[np.float32], tuple[Modality, ...]], NullComputationResult]:
    """Return a concrete mono-modality ``NullBuilderHook`` compatible with ``PackBuilder``.

    Computes all-vs-all empirical mono-modality nulls (``Q = 301`` Hazen quantiles,
    ``theta95``, ``promiscuity``) using chunked sparse-query × dense-candidate products
    (``< 5 s`` on CPU for full-genome Tahoe/Replogle packs). When ``pathway_scores``
    or ``genes`` is provided, also precomputes the mono-modality compound-disjoint
    empirical null for ``pathway_ulm`` (``q_pathway_ulm``, ``promiscuity_pathway_ulm``,
    ``theta95_pathway_ulm``) from all-vs-all shrunk pathway cosine similarities.

    Ajuste #1 contract:
    - Rows with ``< min_bg_size`` valid background scores receive ``bg_valid_mask[i] = False``,
      finite ``0.0`` sentinels in ``null_distributions.npz``, ``np.nan`` in
      ``promiscuity_score`` (``metadata.parquet``), and inclusion in
      ``null_config["invalid_row_indices"]``.
    """
    metric_list = list(dict.fromkeys(str(m).strip().lower() for m in metrics))
    allowed = {"wxsum", "wxcos", "xsum", "pathway_ulm"}
    if not metric_list or any(m not in allowed for m in metric_list):
        raise ValueError(
            f"Unsupported null metrics {tuple(metric_list)!r}; expected subset of {sorted(allowed)}"
        )
    if (pathway_scores is not None or genes is not None) and "pathway_ulm" not in metric_list:
        metric_list.append("pathway_ulm")
    if "pathway_ulm" in metric_list and pathway_scores is None and genes is None:
        raise ValueError(
            "Null metric 'pathway_ulm' requires either pathway_scores=(M, P) or genes=(G,)"
        )
    metric_tuple = tuple(metric_list)
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1 (got {top_n!r})")
    if pathway_min_shared < 1:
        raise ValueError(f"pathway_min_shared must be >= 1 (got {pathway_min_shared!r})")
    if min_bg_size < 1:
        raise ValueError(f"min_bg_size must be >= 1 (got {min_bg_size!r})")

    primary_metric = "wxsum" if "wxsum" in metric_tuple else metric_tuple[0]

    def _hook(
        gene_de: NDArray[np.float32],
        modalities: tuple[Modality, ...],
    ) -> NullComputationResult:
        m_total, g_total = gene_de.shape
        if len(modalities) != m_total:
            raise ValueError(
                f"modalities length ({len(modalities)}) != gene_de rows ({m_total})"
            )
        if compound_keys is not None and len(compound_keys) != m_total:
            raise ValueError(
                f"compound_keys length ({len(compound_keys)}) != gene_de rows ({m_total})"
            )

        pw_mat_f64: NDArray[np.float64] | None = None
        if "pathway_ulm" in metric_tuple:
            if pathway_scores is not None:
                pw_arr = np.asarray(pathway_scores, dtype=np.float64)
                if pw_arr.ndim != 2 or int(pw_arr.shape[0]) != m_total:
                    raise ValueError(
                        f"pathway_scores shape {pw_arr.shape} incompatible with M={m_total}"
                    )
                pw_mat_f64 = pw_arr
            else:
                assert genes is not None
                if len(genes) != g_total:
                    raise ValueError(
                        f"genes length ({len(genes)}) != gene_de cols ({g_total})"
                    )
                pw_hook = make_pathway_activity_hook(collection=pathway_collection)
                pw_res = pw_hook(gene_de, tuple(genes))
                pw_mat_f64 = np.asarray(pw_res.scores, dtype=np.float64)

        grid = build_hazen_q301_grid()
        q_arrays: dict[str, NDArray[np.float32]] = {
            metric: np.zeros((m_total, HAZEN_GRID_SIZE), dtype=np.float32)
            for metric in metric_tuple
        }
        prom_npz: dict[str, NDArray[np.float32]] = {
            metric: np.zeros(m_total, dtype=np.float32)
            for metric in metric_tuple
        }
        theta95_per_metric: dict[str, float] = {metric: 0.0 for metric in metric_tuple}
        modality_theta95: dict[str, dict[str, float]] = {metric: {} for metric in metric_tuple}

        bg_valid_mask = np.zeros(m_total, dtype=np.bool_)
        bg_n_per_row = np.zeros(m_total, dtype=np.int32)
        modality_bg_n: dict[str, int] = {}

        # Group row indices strictly by modality (mono-modality background invariant).
        mod_groups: dict[Modality, list[int]] = {}
        for row_i, mod in enumerate(modalities):
            mod_groups.setdefault(mod, []).append(row_i)

        largest_mod_for_theta: tuple[int, str] = (-1, "")

        for mod, row_list in mod_groups.items():
            m_g = len(row_list)
            row_idx_arr = np.asarray(row_list, dtype=np.int64)
            if m_g <= int(min_bg_size):
                modality_bg_n[mod] = max(0, m_g - 1)
                continue

            sub_mat = np.asarray(gene_de[row_idx_arr], dtype=np.float64)
            (
                q_w,
                q_abs,
                q_sq,
                q_sign,
                q_nz,
                k_glob,
                n_min_arr,
                q_abs_mean,
                total_q_mass,
                total_q_sq,
            ) = _build_query_sparse_blocks(sub_mat, top_n=top_n)

            ck_group: NDArray[Any] | None = None
            if compound_keys is not None:
                ck_group = np.asarray(
                    [str(compound_keys[i]).strip() if compound_keys[i] else "" for i in row_list],
                    dtype=object,
                )

            exact_store = m_g <= _EXACT_THETA95_MAX_M
            abs_stores: dict[str, NDArray[np.float32]] = (
                {
                    metric: np.full((m_g, m_g), np.nan, dtype=np.float32)
                    for metric in metric_tuple
                }
                if exact_store
                else {}
            )

            mod_valid_local = np.zeros(m_g, dtype=np.bool_)
            mod_max_bg = 0
            n0_f = np.float32(n0)
            eps_f32 = np.float32(SCORE_EPS)
            want_wxsum = "wxsum" in metric_tuple
            want_wxcos = "wxcos" in metric_tuple
            want_xsum = "xsum" in metric_tuple
            want_pw = "pathway_ulm" in metric_tuple and pw_mat_f64 is not None

            pw_valid_f64: NDArray[np.float64] | None = None
            pw_zero_f64: NDArray[np.float64] | None = None
            pw_sq_f64: NDArray[np.float64] | None = None
            if want_pw and pw_mat_f64 is not None:
                sub_pw = pw_mat_f64[row_idx_arr]
                sub_pw_fin = np.isfinite(sub_pw)
                pw_valid_f64 = sub_pw_fin.astype(np.float64)
                pw_zero_f64 = np.where(sub_pw_fin, sub_pw, 0.0)
                pw_sq_f64 = pw_zero_f64 * pw_zero_f64

            for c0 in range(0, m_g, _NULL_CHUNK_SIZE):
                c1 = min(m_g, c0 + _NULL_CHUNK_SIZE)
                b_len = c1 - c0
                r_chunk = sub_mat[c0:c1]
                valid_c = np.isfinite(r_chunk)
                nan_count = int(valid_c.size - int(np.sum(valid_c)))
                r_zero_t = np.ascontiguousarray(
                    np.where(valid_c, r_chunk, 0.0).T, dtype=np.float32
                )

                if nan_count == 0:
                    n_meas_mat = np.broadcast_to(k_glob[:, None], (m_g, b_len))
                    q_mass_mat = np.broadcast_to(total_q_mass[:, None], (m_g, b_len))
                    q_sq_mat = np.broadcast_to(total_q_sq[:, None], (m_g, b_len))
                elif (float(nan_count) / float(valid_c.size)) < 0.05:
                    m_nan_t = sparse.csc_matrix((~valid_c).T.astype(np.float32))
                    n_meas_mat = k_glob[:, None] - (q_nz @ m_nan_t).toarray()
                    q_mass_mat = total_q_mass[:, None] - (q_abs @ m_nan_t).toarray()
                    q_sq_mat = total_q_sq[:, None] - (q_sq @ m_nan_t).toarray()
                else:
                    v_t = np.ascontiguousarray(valid_c.T, dtype=np.float32)
                    n_meas_mat = np.asarray(q_nz @ v_t, dtype=np.float32)
                    q_mass_mat = np.asarray(q_abs @ v_t, dtype=np.float32)
                    q_sq_mat = np.asarray(q_sq @ v_t, dtype=np.float32)

                pass_mat = (k_glob[:, None] > np.float32(0.0)) & (n_meas_mat >= n_min_arr[:, None])

                # Mask self diagonal (j == k) and same-compound pairs once per chunk.
                excl_mask = np.zeros((m_g, b_len), dtype=np.bool_)
                loc_cols = np.arange(b_len)
                excl_mask[c0 + loc_cols, loc_cols] = True
                if ck_group is not None:
                    chunk_keys = ck_group[c0:c1]
                    for local_offset in range(b_len):
                        ck_val = chunk_keys[local_offset]
                        if ck_val:
                            excl_mask[:, local_offset] |= ck_group == ck_val
                keep_mat = pass_mat & (~excl_mask)

                abs_blk_map: dict[str, NDArray[np.float32]] = {}
                wx_num: NDArray[np.float32] | None = None
                if want_wxsum or want_wxcos:
                    wx_num = np.asarray(q_w @ r_zero_t, dtype=np.float32)
                if want_wxsum:
                    assert wx_num is not None
                    denom_wx = q_mass_mat + n0_f * q_abs_mean[:, None] + eps_f32
                    abs_blk_map["wxsum"] = np.where(
                        keep_mat, np.abs(wx_num / denom_wx), np.float32(np.nan)
                    )
                if want_wxcos:
                    assert wx_num is not None
                    r_sq_sum = np.asarray(q_nz @ (r_zero_t * r_zero_t), dtype=np.float32)
                    n_eff = np.maximum(
                        np.float32(0.0),
                        (q_mass_mat * q_mass_mat) / (q_sq_mat + eps_f32),
                    )
                    shrink = np.sqrt(n_eff / (n_eff + n0_f + eps_f32))
                    raw_cos = wx_num / (
                        np.sqrt(np.maximum(np.float32(0.0), q_sq_mat))
                        * np.sqrt(np.maximum(np.float32(0.0), r_sq_sum))
                        + eps_f32
                    )
                    abs_blk_map["wxcos"] = np.where(
                        keep_mat,
                        np.minimum(np.float32(1.0), np.abs(shrink * raw_cos)),
                        np.float32(np.nan),
                    )
                if want_xsum:
                    xs_num = np.asarray(q_sign @ r_zero_t, dtype=np.float32)
                    abs_blk_map["xsum"] = np.where(
                        keep_mat,
                        np.abs(xs_num / (n_meas_mat + n0_f + eps_f32)),
                        np.float32(np.nan),
                    )
                if want_pw:
                    assert (
                        pw_valid_f64 is not None
                        and pw_zero_f64 is not None
                        and pw_sq_f64 is not None
                    )
                    c_valid_t = pw_valid_f64[c0:c1].T
                    c_zero_t = pw_zero_f64[c0:c1].T
                    c_sq_t = pw_sq_f64[c0:c1].T
                    n_sh_pw = pw_valid_f64 @ c_valid_t
                    pw_num = pw_zero_f64 @ c_zero_t
                    q_pw_norm = np.sqrt(np.maximum(0.0, pw_sq_f64 @ c_valid_t))
                    c_pw_norm = np.sqrt(np.maximum(0.0, pw_valid_f64 @ c_sq_t))
                    pw_shrink = np.sqrt(n_sh_pw / (n_sh_pw + float(n0)))
                    pw_cos = np.clip(
                        pw_shrink * (pw_num / (q_pw_norm * c_pw_norm + FUNC_EPS)),
                        -1.0,
                        1.0,
                    )
                    keep_pw = (n_sh_pw >= float(pathway_min_shared)) & (~excl_mask)
                    abs_blk_map["pathway_ulm"] = np.where(
                        keep_pw, np.abs(pw_cos), np.nan
                    ).astype(np.float32)

                prim_q, prim_counts = _vectorized_hazen_quantiles_axis0(
                    abs_blk_map[primary_metric], grid, int(min_bg_size)
                )
                chunk_glob_idx = row_idx_arr[c0:c1]
                bg_n_per_row[chunk_glob_idx] = prim_counts
                if prim_counts.size > 0:
                    mod_max_bg = max(mod_max_bg, int(np.max(prim_counts)))

                valid_chunk_mask = prim_counts >= int(min_bg_size)
                mod_valid_local[c0:c1] = valid_chunk_mask
                bg_valid_mask[chunk_glob_idx] = valid_chunk_mask
                q_arrays[primary_metric][chunk_glob_idx] = prim_q
                if exact_store:
                    abs_stores[primary_metric][:, c0:c1] = abs_blk_map[primary_metric]

                for metric in metric_tuple:
                    if metric == primary_metric:
                        continue
                    m_q, _m_cnt = _vectorized_hazen_quantiles_axis0(
                        abs_blk_map[metric], grid, int(min_bg_size)
                    )
                    # Keep Ajuste #1 alignment: invalid rows retain finite 0.0 sentinel.
                    m_q[~valid_chunk_mask] = np.float32(0.0)
                    q_arrays[metric][chunk_glob_idx] = m_q
                    if exact_store:
                        abs_stores[metric][:, c0:c1] = abs_blk_map[metric]

            modality_bg_n[mod] = mod_max_bg
            n_mod_valid = int(np.sum(mod_valid_local))
            if n_mod_valid == 0:
                continue

            idx_95 = int(np.searchsorted(grid, 0.95))

            for metric in metric_tuple:
                metric_valid_local = mod_valid_local & (
                    q_arrays[metric][row_idx_arr, -1] > np.float32(0.0)
                )
                m_valid_local_idx = np.flatnonzero(metric_valid_local)
                if m_valid_local_idx.size == 0:
                    modality_theta95[metric][mod] = 0.0
                    continue
                m_valid_global_idx = row_idx_arr[m_valid_local_idx]
                if exact_store:
                    store_mat = abs_stores[metric][:, m_valid_local_idx]
                    all_fin = store_mat[np.isfinite(store_mat)]
                    theta95 = float(np.quantile(all_fin, 0.95)) if all_fin.size > 0 else 0.0
                    modality_theta95[metric][mod] = theta95
                    for loc_k, glob_k in zip(
                        m_valid_local_idx.tolist(), m_valid_global_idx.tolist(), strict=True
                    ):
                        col_vals = abs_stores[metric][:, loc_k]
                        fin_col = col_vals[np.isfinite(col_vals)]
                        if fin_col.size > 0:
                            prom_npz[metric][glob_k] = np.float32(
                                float(np.mean(fin_col > np.float32(theta95)))
                            )
                else:
                    q_sub = q_arrays[metric][m_valid_global_idx]
                    theta95 = float(np.median(q_sub[:, idx_95]))
                    modality_theta95[metric][mod] = theta95
                    for glob_k in m_valid_global_idx.tolist():
                        cdf_val = float(
                            np.interp(
                                theta95,
                                q_arrays[metric][glob_k].astype(np.float64),
                                grid,
                                left=0.0,
                                right=1.0,
                            )
                        )
                        prom_npz[metric][glob_k] = np.float32(max(0.0, min(1.0, 1.0 - cdf_val)))

            # Prefer small_molecule for pack-level theta95 scalar; else largest valid modality.
            score_priority = (1 if mod == "small_molecule" else 0) * 1_000_000_000 + n_mod_valid
            if score_priority > largest_mod_for_theta[0]:
                largest_mod_for_theta = (score_priority, mod)
                for metric in metric_tuple:
                    theta95_per_metric[metric] = modality_theta95[metric].get(mod, 0.0)

        # Ajuste #1: metadata.parquet gets NaN wherever bg_valid_mask is False.
        prom_parquet = np.full(m_total, np.nan, dtype=np.float32)
        if bool(np.any(bg_valid_mask)):
            prom_parquet[bg_valid_mask] = prom_npz[primary_metric][bg_valid_mask]

        max_bg_overall = int(np.max(bg_n_per_row)) if m_total > 0 else 0
        invalid_rows = [int(i) for i in np.flatnonzero(~bg_valid_mask).tolist()]
        any_valid = bool(np.any(bg_valid_mask))

        arrays: dict[str, NDArray[Any]] = {
            "quantile_grid": grid,
            "background_n": np.asarray(max_bg_overall if any_valid else 0, dtype=np.int64),
            "row_count": np.asarray(m_total, dtype=np.int64),
            "bg_valid_mask": bg_valid_mask,
            "background_n_per_row": bg_n_per_row,
        }
        for metric in metric_tuple:
            arrays[f"q_{metric}"] = q_arrays[metric]
            arrays[f"promiscuity_{metric}"] = prom_npz[metric]
            arrays[f"theta95_{metric}"] = np.asarray(theta95_per_metric[metric], dtype=np.float64)

        null_config: dict[str, Any] = {
            "status": "computed" if any_valid else "insufficient_background",
            "hook_provided": True,
            "mono_modality": True,
            "metrics": list(metric_tuple),
            "primary_metric": primary_metric,
            "top_n": int(top_n),
            "n0": float(n0),
            "min_bg_size": int(min_bg_size),
            "quantile_method": "hazen",
            "quantile_grid_size": HAZEN_GRID_SIZE,
            "compound_disjoint": compound_keys is not None,
            "modality_background_n": modality_bg_n,
            "modality_theta95": modality_theta95,
            "invalid_row_indices": invalid_rows,
            "n_valid_rows": int(np.sum(bg_valid_mask)),
            "n_invalid_rows": len(invalid_rows),
        }

        return NullComputationResult(
            arrays=arrays,
            promiscuity_score=prom_parquet,
            null_config=null_config,
        )

    return _hook


__all__ = [
    "DEFAULT_NULL_METRICS",
    "EmpiricalCalibrationResult",
    "HAZEN_GRID_SIZE",
    "NullComputationResult",
    "benjamini_hochberg_masked",
    "build_hazen_q301_grid",
    "calibrate_from_direct_background",
    "calibrate_scores_from_pack",
    "calibrate_single_row_from_pack",
    "make_null_builder_hook",
    "row_null_valid_mask",
]
