"""Pure-NumPy offline functional activity engine (exact ULM & centered WMean).

Implements decoupleR-exact Univariate Linear Model (ULM) and centered Weighted Mean
(WMean) strictly obeying the Tara rule (``not_measured != 0.0``), plus shrunk
pathway-space cosine similarity and 100% offline pathway concordance explanations.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy``, ``phenocel.schemas``,
and ``phenocel.functional.collections``. Zero network traffic, zero ``packs``,
zero ``pyarrow``, zero ``torch``, zero ``pandas``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal

import numpy as np
import scipy.sparse as sparse
from numpy.typing import NDArray
from scipy import stats

from phenocel.functional.collections import (
    FunctionalCollection,
    build_weight_matrix,
    load_bundled_collection,
)
from phenocel.schemas import FunctionalMethod, FunctionalPathwayResult

FUNC_EPS: Final[float] = 1e-12
DEFAULT_MIN_MEASURED_GENES: Final[int] = 10
DEFAULT_MIN_PATHWAY_GENES: Final[int] = 5
DEFAULT_MIN_PATHWAY_FRACTION: Final[float] = 0.15


def _benjamini_hochberg_1d(p_vals: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute Benjamini-Hochberg FDR strictly over finite 1D p-values."""
    n = int(p_vals.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p_vals, kind="mergesort")
    p_sorted = p_vals[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate(((float(n) / ranks) * p_sorted)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_out = np.empty(n, dtype=np.float64)
    q_out[order] = q_sorted
    return q_out


def _csc_with_data(w_csc: sparse.csc_matrix, new_data: NDArray[np.float64]) -> sparse.csc_matrix:
    """Create a shallow CSC view with replaced ``data`` sharing ``indices``/``indptr``."""
    return sparse.csc_matrix(
        (new_data, w_csc.indices, w_csc.indptr),
        shape=w_csc.shape,
        dtype=np.float64,
        copy=False,
    )


def compute_ulm_and_wmean(
    y: NDArray[np.floating[Any]],
    w_mat: NDArray[np.floating[Any]] | sparse.spmatrix,
    pathway_total_sizes: NDArray[np.integer[Any]],
    *,
    min_measured_genes: int = DEFAULT_MIN_MEASURED_GENES,
    min_pathway_genes: int = DEFAULT_MIN_PATHWAY_GENES,
    min_pathway_fraction: float = DEFAULT_MIN_PATHWAY_FRACTION,
) -> dict[str, NDArray[np.float64]]:
    """Compute exact decoupleR ULM and centered WMean strictly over finite genes.

    Enforces all Tara guards (``docs/SCIENTIFIC_METHODOLOGY.md`` Section 4.1):
    - ``|I| >= max(3, min_measured_genes)``
    - ``m_p >= min_pathway_genes``
    - ``m_p / total_size >= min_pathway_fraction``
    - ``ss_w > 1e-12`` (strictly positive weight variance within ``I``)
    - ``ss_y > 1e-12`` (strictly positive signal variance within ``I``; flat ``y``
      returns ``NaN`` / ``not_measured`` for all pathways)
    """
    yv = np.asarray(y, dtype=np.float64)
    if yv.ndim != 1:
        raise ValueError(f"y must be 1D (got shape {yv.shape})")
    g_len = int(yv.shape[0])

    is_sp = bool(sparse.issparse(w_mat))
    if is_sp:
        w_sp_any: Any = w_mat
        w_sp = w_sp_any.tocsc().astype(np.float64, copy=False)
        if w_sp.ndim != 2 or w_sp.shape[0] != g_len:
            raise ValueError(
                f"w_mat shape {w_sp.shape} incompatible with y length {g_len}"
            )
        p_count = int(w_sp.shape[1])
    else:
        w_dense = np.asarray(w_mat, dtype=np.float64)
        if w_dense.ndim != 2 or w_dense.shape[0] != g_len:
            raise ValueError(
                f"w_mat shape {w_dense.shape} incompatible with y length {g_len}"
            )
        p_count = int(w_dense.shape[1])

    tot_arr = np.asarray(pathway_total_sizes, dtype=np.float64)
    if tot_arr.ndim != 1 or tot_arr.shape[0] != p_count:
        raise ValueError(
            f"pathway_total_sizes shape {tot_arr.shape} != expected ({p_count},)"
        )

    ulm_t = np.full(p_count, np.nan, dtype=np.float64)
    ulm_p = np.full(p_count, np.nan, dtype=np.float64)
    ulm_fdr = np.full(p_count, np.nan, dtype=np.float64)
    wmean = np.full(p_count, np.nan, dtype=np.float64)
    wmean_z = np.full(p_count, np.nan, dtype=np.float64)

    valid_g = np.isfinite(yv)
    n = int(np.sum(valid_g))
    if p_count == 0 or n == 0:
        return {
            "ulm_t": ulm_t,
            "ulm_p": ulm_p,
            "ulm_fdr": ulm_fdr,
            "wmean": wmean,
            "wmean_z": wmean_z,
            "n_genes_measured": np.zeros(p_count, dtype=np.float64),
        }

    min_n = max(3, int(min_measured_genes))
    y_sub = yv[valid_g]
    y_c = y_sub - float(np.mean(y_sub))
    ss_y = float(np.dot(y_c, y_c))

    if is_sp:
        w_clean = w_sp.copy()
        w_clean.eliminate_zeros()
        valid_f = valid_g.astype(np.float64)
        w_nz = _csc_with_data(w_clean, np.ones(w_clean.nnz, dtype=np.float64))
        m_p = np.asarray(valid_f @ w_nz, dtype=np.float64).ravel()
        if n < min_n or ss_y <= FUNC_EPS:
            return {
                "ulm_t": ulm_t,
                "ulm_p": ulm_p,
                "ulm_fdr": ulm_fdr,
                "wmean": wmean,
                "wmean_z": wmean_z,
                "n_genes_measured": m_p,
            }
        w_sum = np.asarray(valid_f @ w_clean, dtype=np.float64).ravel()
        w_sq = _csc_with_data(w_clean, w_clean.data * w_clean.data)
        w_sq_sum = np.asarray(valid_f @ w_sq, dtype=np.float64).ravel()
        w_abs = _csc_with_data(w_clean, np.abs(w_clean.data))
        abs_w_sum = np.asarray(valid_f @ w_abs, dtype=np.float64).ravel()
        y_c_full = np.zeros(g_len, dtype=np.float64)
        y_c_full[valid_g] = y_c
        cov_yw = np.asarray(y_c_full @ w_clean, dtype=np.float64).ravel()
    else:
        w_sub = w_dense[valid_g, :]
        m_p = np.count_nonzero(w_sub, axis=0).astype(np.float64)
        if n < min_n or ss_y <= FUNC_EPS:
            return {
                "ulm_t": ulm_t,
                "ulm_p": ulm_p,
                "ulm_fdr": ulm_fdr,
                "wmean": wmean,
                "wmean_z": wmean_z,
                "n_genes_measured": m_p,
            }
        w_sum = np.sum(w_sub, axis=0)
        w_sq_sum = np.einsum("ij,ij->j", w_sub, w_sub)
        abs_w_sum = np.sum(np.abs(w_sub), axis=0)
        cov_yw = y_c @ w_sub

    tot = np.maximum(1.0, tot_arr)
    cov_frac = m_p / tot
    ss_w = np.maximum(0.0, w_sq_sum - (w_sum * w_sum) / float(n))
    ss_w_floor = FUNC_EPS * np.maximum(1.0, w_sq_sum)

    valid_p = (
        (m_p >= float(min_pathway_genes))
        & (cov_frac >= float(min_pathway_fraction))
        & (ss_w > ss_w_floor)
    )
    if not bool(np.any(valid_p)):
        return {
            "ulm_t": ulm_t,
            "ulm_p": ulm_p,
            "ulm_fdr": ulm_fdr,
            "wmean": wmean,
            "wmean_z": wmean_z,
            "n_genes_measured": m_p,
        }

    vp_cov = cov_yw[valid_p]
    vp_abs_w = abs_w_sum[valid_p]
    vp_ss_w = ss_w[valid_p]

    wmean[valid_p] = vp_cov / (vp_abs_w + FUNC_EPS)

    r_vals = vp_cov / np.sqrt(ss_y * vp_ss_w)
    r_clipped = np.clip(r_vals, -1.0 + 1e-7, 1.0 - 1e-7)
    df = float(n - 2)
    t_vals = r_clipped * math.sqrt(df) / np.sqrt(1.0 - r_clipped * r_clipped)
    p_vals = np.asarray(2.0 * stats.t.sf(np.abs(t_vals), df=df), dtype=np.float64)

    ulm_t[valid_p] = t_vals
    ulm_p[valid_p] = p_vals
    wmean_z[valid_p] = r_clipped * math.sqrt(float(n - 1))

    vp_idx = np.flatnonzero(valid_p)
    ulm_fdr[vp_idx] = _benjamini_hochberg_1d(p_vals)

    return {
        "ulm_t": ulm_t,
        "ulm_p": ulm_p,
        "ulm_fdr": ulm_fdr,
        "wmean": wmean,
        "wmean_z": wmean_z,
        "n_genes_measured": m_p,
    }


def compute_ulm_and_wmean_batch(
    y_mat: NDArray[np.floating[Any]],
    w_csc: sparse.csc_matrix,
    pathway_total_sizes: NDArray[np.integer[Any]],
    *,
    min_measured_genes: int = DEFAULT_MIN_MEASURED_GENES,
    min_pathway_genes: int = DEFAULT_MIN_PATHWAY_GENES,
    min_pathway_fraction: float = DEFAULT_MIN_PATHWAY_FRACTION,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized 5-sparse-matmul masked ULM t-stat & centered WMean over ``(M, G)``.

    Honors exact Tara guards including ``ss_y <= 1e-12 -> NaN`` (parity with
    ``compute_ulm_and_wmean``).
    """
    if y_mat.ndim != 2:
        raise ValueError(f"y_mat must be 2D (got shape {y_mat.shape})")
    m_rows, g_len = int(y_mat.shape[0]), int(y_mat.shape[1])

    w_clean = w_csc.tocsc().astype(np.float64, copy=True)
    w_clean.eliminate_zeros()
    if w_clean.shape[0] != g_len:
        raise ValueError(
            f"w_csc row count ({w_clean.shape[0]}) != y_mat columns ({g_len})"
        )
    p_count = int(w_clean.shape[1])
    tot_arr = np.asarray(pathway_total_sizes, dtype=np.float64)
    if tot_arr.ndim != 1 or tot_arr.shape[0] != p_count:
        raise ValueError(
            f"pathway_total_sizes shape {tot_arr.shape} != expected ({p_count},)"
        )

    if m_rows == 0 or p_count == 0:
        empty = np.full((m_rows, p_count), np.nan, dtype=np.float64)
        return empty, empty.copy()

    min_n = max(3, int(min_measured_genes))
    w_nz = _csc_with_data(w_clean, np.ones(w_clean.nnz, dtype=np.float64))
    w_abs = _csc_with_data(w_clean, np.abs(w_clean.data))
    w_sq = _csc_with_data(w_clean, w_clean.data * w_clean.data)

    # Precompute full-column pathway sums once for all-finite rows fast path.
    all_m_p = np.asarray(w_nz.sum(axis=0), dtype=np.float64).ravel()
    all_w_sum = np.asarray(w_clean.sum(axis=0), dtype=np.float64).ravel()
    all_w_sq_sum = np.asarray(w_sq.sum(axis=0), dtype=np.float64).ravel()
    all_abs_w_sum = np.asarray(w_abs.sum(axis=0), dtype=np.float64).ravel()

    tot = np.maximum(1.0, tot_arr)[None, :]
    ulm_t = np.full((m_rows, p_count), np.nan, dtype=np.float64)
    wmean = np.full((m_rows, p_count), np.nan, dtype=np.float64)

    # Process in L3-cache-friendly row chunks to avoid multi-hundred-MB temporaries.
    chunk_rows = 256
    for r0 in range(0, m_rows, chunk_rows):
        r1 = min(m_rows, r0 + chunk_rows)
        ym_c = np.asarray(y_mat[r0:r1], dtype=np.float64)
        valid = np.isfinite(ym_c)
        n_vec = np.sum(valid, axis=1).astype(np.float64)
        nan_count = int(valid.size - int(np.sum(valid)))

        if nan_count == 0:
            y_mean = np.mean(ym_c, axis=1)
            y_c = ym_c - y_mean[:, None]
            ss_y = np.einsum("ij,ij->i", y_c, y_c)
            m_p = np.broadcast_to(all_m_p[None, :], (r1 - r0, p_count))
            w_sum = np.broadcast_to(all_w_sum[None, :], (r1 - r0, p_count))
            w_sq_sum = np.broadcast_to(all_w_sq_sum[None, :], (r1 - r0, p_count))
            abs_w_sum = np.broadcast_to(all_abs_w_sum[None, :], (r1 - r0, p_count))
        else:
            y_zero = np.where(valid, ym_c, 0.0)
            y_mean = np.divide(np.sum(y_zero, axis=1), np.maximum(1.0, n_vec))
            y_c = np.where(valid, ym_c - y_mean[:, None], 0.0)
            ss_y = np.einsum("ij,ij->i", y_c, y_c)
            if (float(nan_count) / float(valid.size)) < 0.05:
                m_nan = sparse.csr_matrix((~valid).astype(np.float64))
                m_p = all_m_p[None, :] - (m_nan @ w_nz).toarray()
                w_sum = all_w_sum[None, :] - (m_nan @ w_clean).toarray()
                w_sq_sum = all_w_sq_sum[None, :] - (m_nan @ w_sq).toarray()
                abs_w_sum = all_abs_w_sum[None, :] - (m_nan @ w_abs).toarray()
            else:
                valid_f = valid.astype(np.float64)
                m_p = np.asarray(valid_f @ w_nz, dtype=np.float64)
                w_sum = np.asarray(valid_f @ w_clean, dtype=np.float64)
                w_sq_sum = np.asarray(valid_f @ w_sq, dtype=np.float64)
                abs_w_sum = np.asarray(valid_f @ w_abs, dtype=np.float64)

        cov_yw = np.asarray(y_c @ w_clean, dtype=np.float64)

        ss_w = np.maximum(0.0, w_sq_sum - (w_sum * w_sum) / np.maximum(1.0, n_vec)[:, None])
        ss_w_floor = FUNC_EPS * np.maximum(1.0, w_sq_sum)

        valid_p = (
            (n_vec[:, None] >= float(min_n))
            & (ss_y[:, None] > FUNC_EPS)
            & (m_p >= float(min_pathway_genes))
            & ((m_p / tot) >= float(min_pathway_fraction))
            & (ss_w > ss_w_floor)
        )

        denom = np.sqrt(np.maximum(FUNC_EPS, ss_y[:, None] * ss_w))
        r_vals = np.clip(cov_yw / denom, -1.0 + 1e-7, 1.0 - 1e-7)
        df = np.maximum(1.0, n_vec - 2.0)[:, None]
        t_vals = r_vals * np.sqrt(df) / np.sqrt(1.0 - r_vals * r_vals)
        wm_vals = cov_yw / (abs_w_sum + FUNC_EPS)

        ulm_t[r0:r1] = np.where(valid_p, t_vals, np.nan)
        wmean[r0:r1] = np.where(valid_p, wm_vals, np.nan)

    return ulm_t, wmean


def _coerce_profile_vector(
    profile: Mapping[str, float] | NDArray[np.floating[Any]],
    genes: Sequence[str] | None,
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Align a mapping or 1D array onto a gene sequence preserving NaN = not_measured."""
    if isinstance(profile, Mapping):
        upper_map: dict[str, float] = {}
        for raw_g, raw_v in profile.items():
            sym = str(raw_g).strip().upper()
            if not sym:
                continue
            val = float(raw_v)
            upper_map[sym] = val if math.isfinite(val) else float("nan")
        if genes is None:
            gene_tuple = tuple(upper_map.keys())
            vec = np.asarray([upper_map[g] for g in gene_tuple], dtype=np.float64)
            return vec, gene_tuple
        gene_tuple = tuple(str(g).strip() for g in genes)
        vec = np.full(len(gene_tuple), np.nan, dtype=np.float64)
        for idx, sym in enumerate(gene_tuple):
            val_opt = upper_map.get(sym.upper())
            if val_opt is not None and math.isfinite(val_opt):
                vec[idx] = val_opt
        return vec, gene_tuple

    arr = np.asarray(profile, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"profile array must be 1D (got shape {arr.shape})")
    if genes is None:
        raise ValueError("genes sequence is required when profile is an ndarray")
    if len(genes) != int(arr.shape[0]):
        raise ValueError(
            f"genes length ({len(genes)}) != profile length ({arr.shape[0]})"
        )
    vec = np.where(np.isfinite(arr), arr, np.nan)
    return vec, tuple(str(g).strip() for g in genes)


def infer_pathway_activities(
    profile: Mapping[str, float] | NDArray[np.floating[Any]],
    genes: Sequence[str] | None = None,
    *,
    collection: str | FunctionalCollection = "compact_primary",
    method: FunctionalMethod = "ulm",
    min_measured_genes: int = DEFAULT_MIN_MEASURED_GENES,
    min_pathway_genes: int = DEFAULT_MIN_PATHWAY_GENES,
    min_pathway_fraction: float = DEFAULT_MIN_PATHWAY_FRACTION,
) -> list[FunctionalPathwayResult]:
    """Infer Tara-compliant offline pathway activities for a differential profile.

    Returns ``list[FunctionalPathwayResult]`` ordered with measured pathways first
    (by ``abs(score)`` descending, tie-break ``pathway_id`` ascending), followed by
    unmeasured pathways (``status="not_measured"``, ``score=None``, ``p_value=None``,
    ``fdr_bh=None``).
    """
    if method not in ("ulm", "wmean"):
        raise ValueError(f"Unsupported functional method {method!r}; expected 'ulm' or 'wmean'")

    col_obj = (
        collection
        if isinstance(collection, FunctionalCollection)
        else load_bundled_collection(collection)
    )
    y_vec, gene_tuple = _coerce_profile_vector(profile, genes)
    w_csc, total_sizes = build_weight_matrix(col_obj, gene_tuple)
    stats_out = compute_ulm_and_wmean(
        y_vec,
        w_csc,
        total_sizes,
        min_measured_genes=min_measured_genes,
        min_pathway_genes=min_pathway_genes,
        min_pathway_fraction=min_pathway_fraction,
    )

    score_arr = stats_out["ulm_t"] if method == "ulm" else stats_out["wmean"]
    p_arr = stats_out["ulm_p"]
    fdr_arr = stats_out["ulm_fdr"]
    n_meas_arr = stats_out["n_genes_measured"]

    measured_items: list[FunctionalPathwayResult] = []
    unmeasured_items: list[FunctionalPathwayResult] = []

    for idx, pid in enumerate(col_obj.pathway_ids):
        n_tot = max(1, int(total_sizes[idx]))
        n_meas = min(n_tot, max(0, int(round(float(n_meas_arr[idx])))))
        raw_score = float(score_arr[idx])
        src_col = col_obj.pathway_source_collections.get(pid, col_obj.collection_id)
        pname = col_obj.pathway_names[idx]

        if math.isfinite(raw_score) and n_meas >= 1:
            p_val: float | None = None
            fdr_val: float | None = None
            if method == "ulm":
                raw_p = float(p_arr[idx])
                raw_fdr = float(fdr_arr[idx])
                p_val = min(1.0, max(0.0, raw_p)) if math.isfinite(raw_p) else None
                fdr_val = min(1.0, max(0.0, raw_fdr)) if math.isfinite(raw_fdr) else None
            measured_items.append(
                FunctionalPathwayResult(
                    pathway_id=pid,
                    pathway_name=pname,
                    collection=src_col,
                    method=method,
                    status="measured",
                    score=raw_score,
                    p_value=p_val,
                    fdr_bh=fdr_val,
                    n_genes_measured=n_meas,
                    n_genes_total=n_tot,
                )
            )
        else:
            unmeasured_items.append(
                FunctionalPathwayResult(
                    pathway_id=pid,
                    pathway_name=pname,
                    collection=src_col,
                    method=method,
                    status="not_measured",
                    score=None,
                    p_value=None,
                    fdr_bh=None,
                    n_genes_measured=n_meas,
                    n_genes_total=n_tot,
                )
            )

    measured_items.sort(
        key=lambda item: (-abs(item.score if item.score is not None else 0.0), item.pathway_id)
    )
    unmeasured_items.sort(key=lambda item: (-item.n_genes_measured, item.pathway_id))
    return measured_items + unmeasured_items


def score_pathway_space_cosine(
    q_t: NDArray[np.floating[Any]],
    cat_t: NDArray[np.floating[Any]],
    *,
    min_shared: int = 10,
    n0: float = 10.0,
) -> NDArray[np.float64]:
    """Shrunk cosine similarity on shared finite pathway ULM t-vectors ``(M, P)``.

    Returns ``NaN`` for any catalog row with fewer than ``min_shared`` finite shared
    pathways (Tara rule).
    """
    q_arr = np.asarray(q_t, dtype=np.float64)
    c_arr = np.asarray(cat_t, dtype=np.float64)
    if q_arr.ndim != 1 or c_arr.ndim != 2 or c_arr.shape[1] != q_arr.shape[0]:
        raise ValueError(
            f"Incompatible shapes for pathway cosine: q_t={q_arr.shape}, cat_t={c_arr.shape}"
        )
    m = int(c_arr.shape[0])
    if m == 0:
        return np.empty(0, dtype=np.float64)

    qf = np.isfinite(q_arr)
    if int(np.sum(qf)) < int(min_shared):
        return np.full(m, np.nan, dtype=np.float64)

    shared = np.isfinite(c_arr) & qf[None, :]
    n_sh = np.sum(shared, axis=1).astype(np.float64)
    ok = n_sh >= float(min_shared)

    qv = np.where(qf, q_arr, 0.0)
    cv = np.where(shared, c_arr, 0.0)
    num = cv @ qv
    q_norm = np.sqrt(np.maximum(0.0, shared.astype(np.float64) @ (qv * qv)))
    c_norm = np.sqrt(np.maximum(0.0, np.einsum("ij,ij->i", cv, cv)))
    shrink = np.sqrt(n_sh / (n_sh + float(n0)))
    cos = np.clip(shrink * (num / (q_norm * c_norm + FUNC_EPS)), -1.0, 1.0)
    return np.where(ok, cos, np.nan)


def explain_pathway_concordance(
    query_profile: Mapping[str, float] | NDArray[np.floating[Any]],
    candidate_profile: Mapping[str, float] | NDArray[np.floating[Any]],
    genes: Sequence[str],
    *,
    direction: Literal["mimic", "reverse"] = "reverse",
    collection: str | FunctionalCollection = "compact_primary",
    method: FunctionalMethod = "ulm",
    top_k: int = 15,
    min_measured_genes: int = DEFAULT_MIN_MEASURED_GENES,
    min_pathway_genes: int = DEFAULT_MIN_PATHWAY_GENES,
    min_pathway_fraction: float = DEFAULT_MIN_PATHWAY_FRACTION,
) -> list[FunctionalPathwayResult]:
    """Extract top concordant pathways offline between a query and candidate profile.

    For ``direction="reverse"``, selects pathways where query and candidate have
    opposite finite activity signs (``q_score * c_score < 0``). For ``direction="mimic"``,
    selects pathways with matching signs (``q_score * c_score > 0``). Ranks by
    ``|q_score * c_score|`` descending and returns the candidate's
    ``FunctionalPathwayResult`` records (zero outbound HTTP traffic).
    """
    if direction not in ("mimic", "reverse"):
        raise ValueError(f"Unsupported direction {direction!r}; expected 'mimic' or 'reverse'")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1 (got {top_k!r})")

    col_obj = (
        collection
        if isinstance(collection, FunctionalCollection)
        else load_bundled_collection(collection)
    )
    q_res = infer_pathway_activities(
        query_profile,
        genes,
        collection=col_obj,
        method=method,
        min_measured_genes=min_measured_genes,
        min_pathway_genes=min_pathway_genes,
        min_pathway_fraction=min_pathway_fraction,
    )
    c_res = infer_pathway_activities(
        candidate_profile,
        genes,
        collection=col_obj,
        method=method,
        min_measured_genes=min_measured_genes,
        min_pathway_genes=min_pathway_genes,
        min_pathway_fraction=min_pathway_fraction,
    )

    q_by_id = {r.pathway_id: r for r in q_res if r.status == "measured" and r.score is not None}
    dir_sign = -1.0 if direction == "reverse" else 1.0

    concordant: list[tuple[float, str, FunctionalPathwayResult]] = []
    for c_item in c_res:
        if c_item.status != "measured" or c_item.score is None:
            continue
        q_item = q_by_id.get(c_item.pathway_id)
        if q_item is None or q_item.score is None:
            continue
        aligned_prod = dir_sign * q_item.score * c_item.score
        if aligned_prod > 0.0:
            concordant.append((aligned_prod, c_item.pathway_id, c_item))

    concordant.sort(key=lambda tup: (-tup[0], tup[1]))
    return [item for _, _, item in concordant[:top_k]]


__all__ = [
    "DEFAULT_MIN_MEASURED_GENES",
    "DEFAULT_MIN_PATHWAY_FRACTION",
    "DEFAULT_MIN_PATHWAY_GENES",
    "FUNC_EPS",
    "compute_ulm_and_wmean",
    "compute_ulm_and_wmean_batch",
    "explain_pathway_concordance",
    "infer_pathway_activities",
    "score_pathway_space_cosine",
]
