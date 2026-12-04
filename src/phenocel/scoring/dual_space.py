"""Vectorized dual-space connectivity scorer (Stage 1 sparse + Stage 2 continuous).

Implements exact mathematical parity with ``scripts/build_null_distributions.py``
and ``docs/SCIENTIFIC_METHODOLOGY.md`` (Stages 1 & 2 ``XSum``/``XCos``, Stage 2
robust Z-scoring and Spearman ``rho``, Mode A/B/C screening, and A1-A5 / D3-D5
audit contracts).

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy``, ``phenocel.schemas``,
and sibling modules inside ``phenocel.scoring``.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, Literal

import numpy as np
import scipy.sparse as sparse
from numpy.typing import NDArray
from scipy import stats

from phenocel.schemas import Modality
from phenocel.scoring.calibration import (
    DEFAULT_RANK_METRIC,
    DEFAULT_TOP_N,
    catalog_percentile_tau,
    compute_tau_vectorized,
    null_metric_key,
)
from phenocel.scoring.guardrails import (
    STRESS_HIGH_Z,
    build_toxicity_alert,
    promiscuity_alert,
    target_specificity,
)
from phenocel.scoring.types import (
    Direction,
    QuerySignature,
    RankMetric,
    ScoredCandidate,
    ScoringIndex,
    SearchDiagnostics,
    SearchResult,
    TargetDetail,
    TargetDirection,
)

COSINE_EPS: Final[float] = 1e-12
STAGE2_ZSCORE_EPS: Final[float] = 1e-8
STAGE2_ZSCORE_HIERARCHY: Final[tuple[str, ...]] = (
    "1.4826*mad",
    "1.4826*nz_mad",
    "nz_iqr/1.349",
    "nz_std",
    "mean_abs_dev",
    "constant_zero",
)

_VALID_MODALITIES: Final[frozenset[str]] = frozenset(
    {"small_molecule", "crispr_knockdown", "cytokine", "clinical", "combinatorial"}
)
_DEFAULT_TARGET_MODALITIES: Final[tuple[Modality, ...]] = ("small_molecule",)


def compute_robust_location_scale(
    vec: NDArray[Any] | Sequence[float],
    eps: float = STAGE2_ZSCORE_EPS,
) -> tuple[float, float, float, bool]:
    """Compute ``(median, raw_mad, scale, is_constant)`` with exact zero-MAD fallback.

    Bit-exact port of ``scripts/build_null_distributions.py:compute_robust_location_scale``:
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
    eps: float = STAGE2_ZSCORE_EPS,
) -> NDArray[np.float64]:
    """Standardize a 1D vector via median / ``1.4826 * MAD`` with exact zero-MAD fallback."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"vec must be 1D (got shape {arr.shape})")
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    med, _mad, scale, is_constant = compute_robust_location_scale(arr, eps=eps)
    if is_constant:
        return np.zeros_like(arr, dtype=np.float64)
    return ((arr - med) / scale).astype(np.float64, copy=False)


def select_top_extreme(
    cols: NDArray[np.int64],
    vals: NDArray[np.float64],
    top_n: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    """Select Top-N strictly positive and Top-N strictly negative entries deterministically.

    Bit-exact port of ``scripts/build_null_distributions.py:_select_top_extreme_from_arrays``:
    - Positive ``U_q``: descending ``val``, then ascending column index.
    - Negative ``D_q``: ascending ``val`` (descending ``|val|``), then ascending column index.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or int(top_n) < 1:
        raise ValueError(f"top_n must be >= 1 (got {top_n!r})")
    top_n_int = int(top_n)

    cols_arr = np.asarray(cols, dtype=np.int64)
    vals_arr = np.asarray(vals, dtype=np.float64)
    if cols_arr.ndim != 1 or vals_arr.ndim != 1 or cols_arr.shape != vals_arr.shape:
        raise ValueError(
            f"cols and vals must be matching 1D arrays (got {cols_arr.shape} and {vals_arr.shape})"
        )

    pos_mask = vals_arr > 0.0
    pos_cols = cols_arr[pos_mask]
    pos_vals = vals_arr[pos_mask]
    if pos_vals.size > top_n_int:
        thresh = float(np.partition(-pos_vals, top_n_int - 1)[top_n_int - 1])
        cand = np.flatnonzero(-pos_vals <= thresh)
        order = np.lexsort((pos_cols[cand], -pos_vals[cand]))[:top_n_int]
        sel_pos_cols = pos_cols[cand[order]]
        sel_pos_vals = pos_vals[cand[order]]
    elif pos_vals.size > 0:
        order = np.lexsort((pos_cols, -pos_vals))
        sel_pos_cols = pos_cols[order]
        sel_pos_vals = pos_vals[order]
    else:
        sel_pos_cols = np.empty(0, dtype=np.int64)
        sel_pos_vals = np.empty(0, dtype=np.float64)

    neg_mask = vals_arr < 0.0
    neg_cols = cols_arr[neg_mask]
    neg_vals = vals_arr[neg_mask]
    if neg_vals.size > top_n_int:
        thresh = float(np.partition(neg_vals, top_n_int - 1)[top_n_int - 1])
        cand = np.flatnonzero(neg_vals <= thresh)
        order = np.lexsort((neg_cols[cand], neg_vals[cand]))[:top_n_int]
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


def reciprocal_rank_weights(n: int, *, sign: float = 1.0) -> NDArray[np.float64]:
    """Return signed reciprocal-rank weights ``sign / log2(r + 1)`` for ``r = 1..n``."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
        raise ValueError(f"n must be a non-negative integer (got {n!r})")
    n_int = int(n)
    if n_int == 0:
        return np.empty(0, dtype=np.float64)
    ranks = np.arange(1, n_int + 1, dtype=np.float64)
    return (float(sign) / np.log2(ranks + 1.0)).astype(np.float64, copy=False)


def _normalize_gene_symbol(raw: Any, *, label: str) -> str:
    """Validate, strip, and uppercase a single HGNC gene symbol."""
    if not isinstance(raw, str):
        raise ValueError(f"{label} entries must be str (got {type(raw).__name__})")
    if "\n" in raw or "\r" in raw:
        raise ValueError(f"{label} entry must be single-line: {raw!r}")
    cleaned = raw.strip().upper()
    if not cleaned:
        raise ValueError(f"{label} entry must not be blank")
    return cleaned


def _normalize_clinical_phases(
    clinical_phases: Collection[str] | None,
) -> tuple[frozenset[str] | None, tuple[str, ...] | None]:
    """Normalize optional ``clinical_phases`` filter for case-insensitive matching (A1)."""
    if clinical_phases is None:
        return None, None
    if isinstance(clinical_phases, (str, bytes)):
        raise ValueError(
            "clinical_phases must be a collection of strings (e.g. ['Launched']), not a bare str"
        )
    lower_set: set[str] = set()
    cleaned_display: list[str] = []
    for raw in clinical_phases:
        if not isinstance(raw, str):
            raise ValueError(f"clinical_phases entries must be str (got {type(raw).__name__})")
        cleaned = raw.strip()
        if not cleaned:
            raise ValueError("clinical_phases entries must not be blank")
        key = cleaned.lower()
        if key not in lower_set:
            lower_set.add(key)
            cleaned_display.append(cleaned)
    return frozenset(lower_set), tuple(cleaned_display)


def _validate_max_promiscuity(max_promiscuity: float | None) -> float | None:
    """Validate optional ``max_promiscuity`` filter strictly in ``[0.0, 1.0]``."""
    if max_promiscuity is None:
        return None
    if isinstance(max_promiscuity, bool) or not isinstance(
        max_promiscuity, (int, float, np.number)
    ):
        raise ValueError(
            f"max_promiscuity must be a finite float in [0.0, 1.0] (got {max_promiscuity!r})"
        )
    val = float(max_promiscuity)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(
            f"max_promiscuity must be finite and within [0.0, 1.0] (got {max_promiscuity!r})"
        )
    return val


def _normalize_modalities(
    modalities: Collection[Modality] | None,
) -> tuple[frozenset[Modality] | None, tuple[Modality, ...] | None]:
    """Validate and deduplicate optional modality filter collection."""
    if modalities is None:
        return None, None
    if isinstance(modalities, (str, bytes)):
        raise ValueError(
            "modalities must be a collection of Modality strings, not a bare string"
        )
    seen: list[Modality] = []
    seen_set: set[Modality] = set()
    for mod in modalities:
        if mod not in _VALID_MODALITIES:
            raise ValueError(f"Unsupported modality filter {mod!r}")
        if mod not in seen_set:
            seen_set.add(mod)
            seen.append(mod)
    return frozenset(seen_set), tuple(seen)


def _safe_spearman_rows(
    query_vals: NDArray[np.float64],
    candidate_matrix: NDArray[np.float64],
) -> list[float | None]:
    """Compute anti-NaN Spearman ``rho`` between ``query_vals`` and each candidate row (A3).

    Returns ``None`` when ``len(query_vals) < 2``; returns ``0.0`` whenever query or
    candidate rank variance is zero; always clipped to ``[-1.0, 1.0]`` (never ``NaN``).
    """
    n_rows = int(candidate_matrix.shape[0])
    n_genes = int(query_vals.size)
    if n_genes < 2:
        return [None] * n_rows
    if n_rows == 0:
        return []

    q_ranks = np.asarray(stats.rankdata(query_vals), dtype=np.float64)
    q_centered = q_ranks - float(np.mean(q_ranks))
    q_norm = float(np.linalg.norm(q_centered))
    if not math.isfinite(q_norm) or q_norm == 0.0:
        return [0.0] * n_rows

    c_ranks = np.asarray(stats.rankdata(candidate_matrix, axis=1), dtype=np.float64)
    c_centered = c_ranks - np.mean(c_ranks, axis=1, keepdims=True)
    c_norms = np.linalg.norm(c_centered, axis=1)
    dots = c_centered @ q_centered
    denom = q_norm * c_norms
    valid = np.isfinite(denom) & (denom > 0.0)

    rhos = np.zeros(n_rows, dtype=np.float64)
    if bool(np.any(valid)):
        rhos[valid] = np.clip(dots[valid] / denom[valid], -1.0, 1.0)
    rhos[~np.isfinite(rhos)] = 0.0
    return [float(val) for val in rhos]


def _rank_genes_by_value(
    cols: NDArray[np.int64],
    vals: NDArray[np.float64],
    gene_vocab: tuple[str, ...],
    *,
    positive: bool,
    limit: int,
) -> tuple[str, ...]:
    """Order matching genes by signed value magnitude with ascending ``col_idx`` tie-break."""
    if limit <= 0 or cols.size == 0:
        return ()
    mask = vals > 0.0 if positive else vals < 0.0
    if not bool(np.any(mask)):
        return ()
    m_cols = cols[mask]
    m_vals = vals[mask]
    primary_key = -m_vals if positive else m_vals
    order = np.lexsort((m_cols, primary_key))[:limit]
    return tuple(gene_vocab[int(m_cols[idx])] for idx in order)


class Stage2RowStats:
    """Lazy per-row robust location/scale cache for ``stage2_lfc`` (``float16 -> float64``).

    Never retains a direct reference to the ``stage2_lfc`` memmap so ``ContextIndex.close()``
    always releases Windows file handles cleanly.
    """

    def __init__(self, index: ScoringIndex, *, eps: float = STAGE2_ZSCORE_EPS) -> None:
        self._index: ScoringIndex = index
        self._eps: float = float(eps)
        m = int(index.n_perturbations)
        self._m: int = m
        self._median: NDArray[np.float64] = np.zeros(m, dtype=np.float64)
        self._scale: NDArray[np.float64] = np.ones(m, dtype=np.float64)
        self._is_constant: NDArray[np.bool_] = np.zeros(m, dtype=np.bool_)
        self._computed: NDArray[np.bool_] = np.zeros(m, dtype=np.bool_)
        self._all_computed: bool = False

    @property
    def is_warmed_up(self) -> bool:
        """Return True once all rows have cached robust location/scale statistics."""
        return self._all_computed

    def _compute_row(self, row_idx: int, stage2_lfc: NDArray[np.float16]) -> None:
        vec_f64 = np.asarray(stage2_lfc[row_idx], dtype=np.float64)
        med, _mad, scale, is_const = compute_robust_location_scale(vec_f64, eps=self._eps)
        self._median[row_idx] = med
        self._scale[row_idx] = scale
        self._is_constant[row_idx] = is_const
        self._computed[row_idx] = True

    def ensure_rows(
        self,
        rows: Sequence[int] | NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        """Compute and return ``(median, scale, is_constant)`` for the requested rows."""
        rows_arr = np.asarray(rows, dtype=np.int64)
        if rows_arr.size == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.bool_),
            )
        if not self._all_computed:
            missing_mask = ~self._computed[rows_arr]
            if bool(np.any(missing_mask)):
                stage2_lfc = self._index.stage2_lfc
                for row_idx in np.unique(rows_arr[missing_mask]):
                    self._compute_row(int(row_idx), stage2_lfc)
                if bool(np.all(self._computed)):
                    self._all_computed = True
        return (
            self._median[rows_arr],
            self._scale[rows_arr],
            self._is_constant[rows_arr],
        )

    def ensure_all(
        self,
        *,
        chunk_rows: int = 128,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        """Compute and cache robust location/scale for every perturbation in bounded chunks."""
        if not self._all_computed:
            stage2_lfc = self._index.stage2_lfc
            step = max(1, int(chunk_rows))
            for start in range(0, self._m, step):
                end = min(self._m, start + step)
                if bool(np.all(self._computed[start:end])):
                    continue
                chunk_f64 = np.asarray(stage2_lfc[start:end], dtype=np.float64)
                if not bool(np.all(np.isfinite(chunk_f64))):
                    raise ValueError(
                        f"stage2_lfc contains non-finite values in rows [{start}, {end})"
                    )
                meds = np.median(chunk_f64, axis=1)
                mads = np.median(np.abs(chunk_f64 - meds[:, None]), axis=1)
                pos_mad = mads > 0.0

                for local_i in range(end - start):
                    row_idx = start + local_i
                    if self._computed[row_idx]:
                        continue
                    if bool(pos_mad[local_i]):
                        self._median[row_idx] = float(meds[local_i])
                        self._scale[row_idx] = 1.4826 * float(mads[local_i]) + self._eps
                        self._is_constant[row_idx] = False
                        self._computed[row_idx] = True
                    else:
                        med, _mad, scale, is_const = compute_robust_location_scale(
                            chunk_f64[local_i], eps=self._eps
                        )
                        self._median[row_idx] = med
                        self._scale[row_idx] = scale
                        self._is_constant[row_idx] = is_const
                        self._computed[row_idx] = True
            self._all_computed = True
        return self._median, self._scale, self._is_constant

    def row_zscore(self, row: int) -> NDArray[np.float64]:
        """Return full-genome robust Z-score for row ``row`` (``float16 -> float64``)."""
        row_idx = int(row)
        stage2_lfc = self._index.stage2_lfc
        vec_f64 = np.asarray(stage2_lfc[row_idx], dtype=np.float64)
        if not self._computed[row_idx]:
            med, _mad, scale, is_const = compute_robust_location_scale(vec_f64, eps=self._eps)
            self._median[row_idx] = med
            self._scale[row_idx] = scale
            self._is_constant[row_idx] = is_const
            self._computed[row_idx] = True
        if bool(self._is_constant[row_idx]):
            return np.zeros_like(vec_f64, dtype=np.float64)
        return ((vec_f64 - float(self._median[row_idx])) / float(self._scale[row_idx])).astype(
            np.float64, copy=False
        )

    def subset_zscores(
        self,
        rows: NDArray[np.int64],
        cols: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """Compute Stage 2 robust Z-scores strictly on ``(rows, cols)``."""
        if rows.size == 0 or cols.size == 0:
            return np.empty((int(rows.size), int(cols.size)), dtype=np.float64)
        meds, scales, is_consts = self.ensure_rows(rows)
        sub_f64 = np.asarray(self._index.stage2_lfc[np.ix_(rows, cols)], dtype=np.float64)
        z_sub = (sub_f64 - meds[:, None]) / scales[:, None]
        if bool(np.any(is_consts)):
            z_sub[is_consts] = 0.0
        return z_sub.astype(np.float64, copy=False)

    def all_rows_subset_zscores(self, cols: NDArray[np.int64]) -> NDArray[np.float64]:
        """Compute Stage 2 robust Z-scores for ALL ``M`` rows strictly on columns ``cols``."""
        if cols.size == 0:
            return np.empty((self._m, 0), dtype=np.float64)
        meds, scales, is_consts = self.ensure_all()
        sub_f64 = np.asarray(self._index.stage2_lfc[:, cols], dtype=np.float64)
        z_sub = (sub_f64 - meds[:, None]) / scales[:, None]
        if bool(np.any(is_consts)):
            z_sub[is_consts] = 0.0
        return z_sub.astype(np.float64, copy=False)


class DualSpaceScorer:
    """In-memory vectorized inverse pharmacotranscriptomics scorer (Modes A, B, and C)."""

    def __init__(
        self,
        index: ScoringIndex,
        *,
        stage2_eps: float | None = None,
    ) -> None:
        self._index: ScoringIndex = index
        if stage2_eps is not None:
            eps_val = float(stage2_eps)
        else:
            z_contract = index.manifest.get("stage2_zscore_contract")
            if isinstance(z_contract, Mapping) and "eps" in z_contract:
                eps_val = float(z_contract["eps"])
            else:
                eps_val = STAGE2_ZSCORE_EPS
        if not math.isfinite(eps_val) or eps_val <= 0.0:
            raise ValueError(f"stage2_eps must be finite and > 0 (got {eps_val!r})")
        self._stage2_eps: float = eps_val
        self._stage2_stats: Stage2RowStats = Stage2RowStats(index, eps=eps_val)

    @property
    def index(self) -> ScoringIndex:
        return self._index

    @property
    def stage2_stats(self) -> Stage2RowStats:
        return self._stage2_stats

    def warmup_stage2(self) -> None:
        """Precompute Stage 2 robust location/scale statistics for all catalog rows."""
        self._stage2_stats.ensure_all()

    # ------------------------------------------------------------------
    # Query constructors
    # ------------------------------------------------------------------

    def signature_query(
        self,
        up_genes: Sequence[str],
        down_genes: Sequence[str],
        *,
        label: str | None = None,
    ) -> QuerySignature:
        """Build a dual-space query from discrete ordered ``up_genes`` and ``down_genes``.

        - Normalizes symbols via ``.strip().upper()``; first occurrence wins within each list.
        - Excludes and reports genes present in BOTH lists (``conflicting_genes``).
        - Reports out-of-vocabulary genes in ``missing_genes``.
        - Computes reciprocal-rank weights ``±1 / log2(r + 1)`` over vocabulary-matched lists
          and reuses them in Stage 2 against candidate robust Z-scores (A3).
        """
        if isinstance(up_genes, (str, bytes)) or isinstance(down_genes, (str, bytes)):
            raise ValueError("up_genes and down_genes must be sequences of gene symbols, not str")

        up_dedup: list[str] = []
        up_seen: set[str] = set()
        for raw in up_genes:
            sym = _normalize_gene_symbol(raw, label="up_genes")
            if sym not in up_seen:
                up_seen.add(sym)
                up_dedup.append(sym)

        down_dedup: list[str] = []
        down_seen: set[str] = set()
        for raw in down_genes:
            sym = _normalize_gene_symbol(raw, label="down_genes")
            if sym not in down_seen:
                down_seen.add(sym)
                down_dedup.append(sym)

        conflict_set = up_seen & down_seen
        conflicting = tuple(g for g in up_dedup if g in conflict_set)
        up_clean = [g for g in up_dedup if g not in conflict_set]
        down_clean = [g for g in down_dedup if g not in conflict_set]

        gene_to_col = self._index.gene_to_col
        up_cols_list: list[int] = []
        down_cols_list: list[int] = []
        missing_list: list[str] = []

        for g in up_clean:
            col = gene_to_col.get(g)
            if col is not None:
                up_cols_list.append(col)
            else:
                missing_list.append(g)

        for g in down_clean:
            col = gene_to_col.get(g)
            if col is not None:
                down_cols_list.append(col)
            else:
                missing_list.append(g)

        up_cols = np.asarray(up_cols_list, dtype=np.int64)
        down_cols = np.asarray(down_cols_list, dtype=np.int64)
        up_vals = reciprocal_rank_weights(len(up_cols_list), sign=1.0)
        down_vals = reciprocal_rank_weights(len(down_cols_list), sign=-1.0)

        if up_cols.size or down_cols.size:
            cols = np.concatenate([up_cols, down_cols])
            vals = np.concatenate([up_vals, down_vals])
        else:
            cols = np.empty(0, dtype=np.int64)
            vals = np.empty(0, dtype=np.float64)
        cols.flags.writeable = False
        vals.flags.writeable = False

        n_input = len(up_clean) + len(down_clean) + len(conflicting)
        return QuerySignature(
            origin="external_signature",
            stage1_cols=cols,
            stage1_vals=vals,
            stage2_cols=cols,
            stage2_vals=vals,
            exclude_row=None,
            n_input_genes=n_input,
            n_matched_genes=len(up_cols_list) + len(down_cols_list),
            missing_genes=tuple(missing_list),
            conflicting_genes=conflicting,
            label=label,
        )

    def lfc_query(
        self,
        lfc: Mapping[str, float],
        *,
        label: str | None = None,
    ) -> QuerySignature:
        """Build a dual-space query from a continuous ``{gene: lfc}`` mapping (A3 + D4).

        - Normalizes keys via ``.strip().upper()``; rejects duplicate normalized keys,
          booleans, and non-finite values with ``ValueError`` (A3).
        - Stage 1: ranks ``lfc > 0`` by ``(-lfc, col_idx)`` with ``+1 / log2(r + 1)`` and
          ``lfc < 0`` by ``(lfc, col_idx)`` with ``-1 / log2(r + 1)`` (scale/outlier invariant).
        - Stage 2 (D4): populates a zero-initialized ``(G,)`` vector over matched genes and
          applies ``robust_zscore(..., eps=stage2_eps)``.
        """
        if not isinstance(lfc, Mapping) or len(lfc) == 0:
            raise ValueError("lfc must be a non-empty mapping of {gene_symbol: float}")

        seen_raw_keys: dict[str, str] = {}
        gene_to_col = self._index.gene_to_col
        matched_cols: list[int] = []
        matched_vals: list[float] = []
        missing_list: list[str] = []

        for raw_gene, raw_val in lfc.items():
            norm_gene = _normalize_gene_symbol(raw_gene, label="lfc")
            if norm_gene in seen_raw_keys:
                raise ValueError(
                    f"Duplicate gene key after normalization: {norm_gene!r} "
                    f"(raw keys {seen_raw_keys[norm_gene]!r} and {raw_gene!r})"
                )
            seen_raw_keys[norm_gene] = raw_gene

            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float, np.number)):
                raise ValueError(
                    f"LFC value for {raw_gene!r} must be a finite real number (got {raw_val!r})"
                )
            fval = float(raw_val)
            if not math.isfinite(fval):
                raise ValueError(
                    f"LFC value for {raw_gene!r} must be finite (got {raw_val!r})"
                )

            col = gene_to_col.get(norm_gene)
            if col is not None:
                matched_cols.append(col)
                matched_vals.append(fval)
            else:
                missing_list.append(norm_gene)

        # Stage 1: scale- and outlier-invariant reciprocal-rank weights.
        pos_pairs = [
            (col, val) for col, val in zip(matched_cols, matched_vals, strict=True) if val > 0.0
        ]
        neg_pairs = [
            (col, val) for col, val in zip(matched_cols, matched_vals, strict=True) if val < 0.0
        ]
        pos_pairs.sort(key=lambda item: (-item[1], item[0]))
        neg_pairs.sort(key=lambda item: (item[1], item[0]))

        s1_pos_cols = np.asarray([col for col, _ in pos_pairs], dtype=np.int64)
        s1_neg_cols = np.asarray([col for col, _ in neg_pairs], dtype=np.int64)
        s1_pos_vals = reciprocal_rank_weights(len(pos_pairs), sign=1.0)
        s1_neg_vals = reciprocal_rank_weights(len(neg_pairs), sign=-1.0)

        if s1_pos_cols.size or s1_neg_cols.size:
            s1_cols = np.concatenate([s1_pos_cols, s1_neg_cols])
            s1_vals = np.concatenate([s1_pos_vals, s1_neg_vals])
        else:
            s1_cols = np.empty(0, dtype=np.int64)
            s1_vals = np.empty(0, dtype=np.float64)

        # Stage 2 (D4): zero-initialized length-G vector + exact robust_zscore.
        full_vec = np.zeros(self._index.n_genes, dtype=np.float64)
        if matched_cols:
            full_vec[np.asarray(matched_cols, dtype=np.int64)] = np.asarray(
                matched_vals, dtype=np.float64
            )
        z_vec = robust_zscore(full_vec, eps=self._stage2_eps)
        s2_cols = np.flatnonzero(z_vec != 0.0).astype(np.int64, copy=False)
        s2_vals = z_vec[s2_cols].astype(np.float64, copy=True)

        s1_cols.flags.writeable = False
        s1_vals.flags.writeable = False
        s2_cols.flags.writeable = False
        s2_vals.flags.writeable = False

        return QuerySignature(
            origin="external_lfc",
            stage1_cols=s1_cols,
            stage1_vals=s1_vals,
            stage2_cols=s2_cols,
            stage2_vals=s2_vals,
            exclude_row=None,
            n_input_genes=len(seen_raw_keys),
            n_matched_genes=len(matched_cols),
            missing_genes=tuple(missing_list),
            conflicting_genes=(),
            label=label,
        )

    def indexed_query(
        self,
        row: int,
        *,
        label: str | None = None,
    ) -> QuerySignature:
        """Build a dual-space query directly from an indexed perturbation row ``row``."""
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)):
            raise TypeError(f"row must be an int (got {type(row).__name__})")
        row_idx = int(row)
        if row_idx < 0 or row_idx >= self._index.n_perturbations:
            raise IndexError(
                f"row {row_idx} out of bounds for {self._index.n_perturbations} perturbations"
            )

        s1_cols, s1_vals = self._index.stage1_row(row_idx)
        z_row = self._stage2_stats.row_zscore(row_idx)
        s2_cols = np.flatnonzero(z_row != 0.0).astype(np.int64, copy=False)
        s2_vals = z_row[s2_cols].astype(np.float64, copy=True)
        s2_cols.flags.writeable = False
        s2_vals.flags.writeable = False

        n_genes = self._index.n_genes
        return QuerySignature(
            origin="catalog_indexed",
            stage1_cols=s1_cols,
            stage1_vals=s1_vals,
            stage2_cols=s2_cols,
            stage2_vals=s2_vals,
            exclude_row=row_idx,
            n_input_genes=n_genes,
            n_matched_genes=n_genes,
            missing_genes=(),
            conflicting_genes=(),
            label=label or self._index.metadata.perturbation_id[row_idx],
        )

    # ------------------------------------------------------------------
    # Modes A & B: Dual-space connectivity search
    # ------------------------------------------------------------------

    def _score_stage1_all(
        self,
        pos_c: NDArray[np.int64],
        pos_v: NDArray[np.float64],
        neg_c: NDArray[np.int64],
        neg_v: NDArray[np.float64],
        *,
        need_xcos_all: bool,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64] | None,
        sparse.csc_matrix | None,
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        m = self._index.n_perturbations
        n_pos = int(pos_c.size)
        n_neg = int(neg_c.size)
        if n_pos + n_neg == 0:
            empty = np.empty(0, dtype=np.float64)
            zeros = np.zeros(m, dtype=np.float64)
            return zeros, (zeros.copy() if need_xcos_all else None), None, empty, empty

        s_cols = np.concatenate([pos_c, neg_c])
        s_signs = np.concatenate(
            [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
        )
        s_vals = np.concatenate([pos_v, neg_v])
        norm_q = float(np.linalg.norm(s_vals))
        q_unit = (s_vals / norm_q) if norm_q > 0.0 else np.zeros_like(s_vals)

        sub_csc = self._index.stage1_csc[:, s_cols]
        # SciPy promotes float32 CSC @ float64 vector in C++ without allocating a float64 CSC copy.
        xsum = np.asarray(sub_csc @ s_signs, dtype=np.float64).ravel()
        if not need_xcos_all:
            return xsum, None, sub_csc, s_signs, q_unit

        num = np.asarray(sub_csc @ q_unit, dtype=np.float64).ravel()
        sub_sq = sub_csc.astype(np.float64)
        sub_sq.data **= 2
        ref_sq = np.asarray(sub_sq.sum(axis=1), dtype=np.float64).ravel()
        denom = np.sqrt(np.maximum(0.0, ref_sq)) + COSINE_EPS
        xcos = np.clip(num / denom, -1.0, 1.0).astype(np.float64, copy=False)
        return xsum, xcos, sub_csc, s_signs, q_unit

    def _score_stage1_rows(
        self,
        rows: NDArray[np.int64],
        pos_c: NDArray[np.int64],
        pos_v: NDArray[np.float64],
        neg_c: NDArray[np.int64],
        neg_v: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        k = int(rows.size)
        n_pos = int(pos_c.size)
        n_neg = int(neg_c.size)
        if k == 0 or n_pos + n_neg == 0:
            return np.zeros(k, dtype=np.float64), np.zeros(k, dtype=np.float64)

        s_cols = np.concatenate([pos_c, neg_c])
        s_signs = np.concatenate(
            [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
        )
        s_vals = np.concatenate([pos_v, neg_v])
        norm_q = float(np.linalg.norm(s_vals))
        q_unit = (s_vals / norm_q) if norm_q > 0.0 else np.zeros_like(s_vals)

        sub_dense = self._index.stage1_csc[:, s_cols][rows].toarray().astype(np.float64)
        xsum = (sub_dense @ s_signs).astype(np.float64, copy=False)
        num = sub_dense @ q_unit
        ref_sq = np.einsum("ij,ij->i", sub_dense, sub_dense)
        denom = np.sqrt(np.maximum(0.0, ref_sq)) + COSINE_EPS
        xcos = np.clip(num / denom, -1.0, 1.0).astype(np.float64, copy=False)
        return xsum, xcos

    def _score_stage2_all(
        self,
        pos_c: NDArray[np.int64],
        pos_v: NDArray[np.float64],
        neg_c: NDArray[np.int64],
        neg_v: NDArray[np.float64],
        *,
        need_xcos_all: bool,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64] | None,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        m = self._index.n_perturbations
        n_pos = int(pos_c.size)
        n_neg = int(neg_c.size)
        if n_pos + n_neg == 0:
            empty = np.empty(0, dtype=np.float64)
            zeros = np.zeros(m, dtype=np.float64)
            return (
                zeros,
                (zeros.copy() if need_xcos_all else None),
                np.empty((m, 0), dtype=np.float64),
                empty,
                empty,
            )

        s_cols = np.concatenate([pos_c, neg_c])
        s_signs = np.concatenate(
            [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
        )
        s_vals = np.concatenate([pos_v, neg_v])
        norm_q = float(np.linalg.norm(s_vals))
        q_unit = (s_vals / norm_q) if norm_q > 0.0 else np.zeros_like(s_vals)

        z_sub = self._stage2_stats.all_rows_subset_zscores(s_cols)
        xsum = (z_sub @ s_signs).astype(np.float64, copy=False)
        if not need_xcos_all:
            return xsum, None, z_sub, s_signs, q_unit

        num = z_sub @ q_unit
        ref_sq = np.einsum("ij,ij->i", z_sub, z_sub)
        denom = np.sqrt(np.maximum(0.0, ref_sq)) + COSINE_EPS
        xcos = np.clip(num / denom, -1.0, 1.0).astype(np.float64, copy=False)
        return xsum, xcos, z_sub, s_signs, q_unit

    def _score_stage2_rows(
        self,
        rows: NDArray[np.int64],
        pos_c: NDArray[np.int64],
        pos_v: NDArray[np.float64],
        neg_c: NDArray[np.int64],
        neg_v: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[float | None]]:
        k = int(rows.size)
        n_pos = int(pos_c.size)
        n_neg = int(neg_c.size)
        if k == 0 or n_pos + n_neg == 0:
            return (
                np.zeros(k, dtype=np.float64),
                np.zeros(k, dtype=np.float64),
                [None] * k,
            )

        s_cols = np.concatenate([pos_c, neg_c])
        s_signs = np.concatenate(
            [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
        )
        s_vals = np.concatenate([pos_v, neg_v])
        norm_q = float(np.linalg.norm(s_vals))
        q_unit = (s_vals / norm_q) if norm_q > 0.0 else np.zeros_like(s_vals)

        z_top = self._stage2_stats.subset_zscores(rows, s_cols)
        xsum = (z_top @ s_signs).astype(np.float64, copy=False)
        num = z_top @ q_unit
        ref_sq = np.einsum("ij,ij->i", z_top, z_top)
        denom = np.sqrt(np.maximum(0.0, ref_sq)) + COSINE_EPS
        xcos = np.clip(num / denom, -1.0, 1.0).astype(np.float64, copy=False)
        spearman = _safe_spearman_rows(s_vals, z_top)
        return xsum, xcos, spearman

    def search(
        self,
        query: QuerySignature,
        *,
        direction: Direction = "mimic",
        rank_metric: RankMetric = DEFAULT_RANK_METRIC,
        top_n: int = DEFAULT_TOP_N,
        top_k: int = 25,
        strict_sign: bool = True,
        max_promiscuity: float | None = None,
        modalities: Collection[Modality] | None = None,
        clinical_phases: Collection[str] | None = None,
        exclude_high_toxicity: bool = False,
        exclude_rows: Collection[int] | None = None,
        max_matched_genes: int = 50,
    ) -> SearchResult:
        """Execute Mode A (``mimic``) or Mode B (``reverse``) connectivity screening.

        All candidates are scored and empirically ``tau``-calibrated against the full
        context null PRIOR to applying ``strict_sign``, ``max_promiscuity``,
        ``modalities``, ``clinical_phases`` (A1), ``exclude_high_toxicity``, or
        ``top_k`` truncation. Secondary-space metrics and gene-overlap explanations
        are computed strictly for the ``top_k`` winners.
        """
        if direction not in ("mimic", "reverse"):
            raise ValueError(f"direction must be 'mimic' or 'reverse' (got {direction!r})")
        metric_key = null_metric_key(rank_metric, top_n)
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
            raise ValueError(f"top_k must be >= 1 (got {top_k!r})")
        top_k_int = int(top_k)
        if (
            isinstance(max_matched_genes, bool)
            or not isinstance(max_matched_genes, (int, np.integer))
            or int(max_matched_genes) < 0
        ):
            raise ValueError(f"max_matched_genes must be >= 0 (got {max_matched_genes!r})")
        max_genes_int = int(max_matched_genes)

        strict_sign_flag = bool(strict_sign)
        max_prom_val = _validate_max_promiscuity(max_promiscuity)
        mod_set, mod_filter_tuple = _normalize_modalities(modalities)
        phase_set, phase_filter_tuple = _normalize_clinical_phases(clinical_phases)

        m = self._index.n_perturbations
        meta = self._index.metadata
        gene_vocab = self._index.gene_vocab
        is_stage1_primary = rank_metric.startswith("stage1_")
        need_xcos_all = rank_metric.endswith("_xcos")

        # Select primary-space Top-N extreme query sets.
        if is_stage1_primary:
            pos_c, pos_v, neg_c, neg_v = select_top_extreme(
                query.stage1_cols, query.stage1_vals, top_n
            )
            (
                primary_xsum,
                primary_xcos,
                stage1_sub_csc,
                _primary_signs,
                primary_q_unit,
            ) = self._score_stage1_all(
                pos_c, pos_v, neg_c, neg_v, need_xcos_all=need_xcos_all
            )
            stage2_sub_all: NDArray[np.float64] | None = None
        else:
            pos_c, pos_v, neg_c, neg_v = select_top_extreme(
                query.stage2_cols, query.stage2_vals, top_n
            )
            (
                primary_xsum,
                primary_xcos,
                stage2_sub_all,
                _primary_signs,
                primary_q_unit,
            ) = self._score_stage2_all(
                pos_c, pos_v, neg_c, neg_v, need_xcos_all=need_xcos_all
            )
            stage1_sub_csc = None

        n_up_sel = int(pos_c.size)
        n_down_sel = int(neg_c.size)
        undersized = (n_up_sel < top_n) or (n_down_sel < top_n)
        if undersized:
            bias_note = (
                "tau magnitudes may be inflated on short signatures due to higher cosine "
                "variance on small gene subsets."
                if need_xcos_all
                else "tau magnitudes may be conservative."
            )
            undersized_warning: str | None = (
                f"Undersized query signature for top_n={top_n}: selected {n_up_sel} up and "
                f"{n_down_sel} down genes (null distribution calibrated at top_n={top_n}); "
                f"{bias_note}"
            )
        else:
            undersized_warning = None

        # Calibrate tau against full empirical all-vs-all null BEFORE any filtering.
        if need_xcos_all:
            assert primary_xcos is not None
            raw_rank = primary_xcos
        else:
            raw_rank = primary_xsum
        q_rows = self._index.null_quantiles(metric_key)
        tau_scores = compute_tau_vectorized(raw_rank, q_rows, self._index.quantile_grid)
        prom_scores = self._index.null_promiscuity(metric_key)

        # Eligibility mask applied AFTER tau calibration and BEFORE top_k selection.
        eligible = np.ones(m, dtype=np.bool_)
        if query.exclude_row is not None and 0 <= query.exclude_row < m:
            eligible[query.exclude_row] = False
        if exclude_rows is not None:
            for r in exclude_rows:
                r_int = int(r)
                if 0 <= r_int < m:
                    eligible[r_int] = False
        if mod_set is not None:
            eligible &= np.fromiter(
                (mod in mod_set for mod in meta.modality), dtype=np.bool_, count=m
            )
        if phase_set is not None:
            eligible &= np.fromiter(
                (
                    phase is not None and phase.strip().lower() in phase_set
                    for phase in meta.clinical_phase
                ),
                dtype=np.bool_,
                count=m,
            )
        if exclude_high_toxicity:
            eligible &= meta.viability_stress_score <= np.float32(STRESS_HIGH_Z)
        if max_prom_val is not None:
            eligible &= prom_scores.astype(np.float64) <= max_prom_val
        if strict_sign_flag:
            if direction == "mimic":
                eligible &= tau_scores > 0.0
            else:
                eligible &= tau_scores < 0.0

        eligible_rows = np.flatnonzero(eligible)
        n_eligible = int(eligible_rows.size)

        if n_eligible > 0:
            if direction == "mimic":
                order = np.lexsort(
                    (eligible_rows, -raw_rank[eligible_rows], -tau_scores[eligible_rows])
                )
            else:
                order = np.lexsort(
                    (eligible_rows, raw_rank[eligible_rows], tau_scores[eligible_rows])
                )
            top_rows = eligible_rows[order[:top_k_int]].astype(np.int64, copy=False)
        else:
            top_rows = np.empty(0, dtype=np.int64)

        k_ret = int(top_rows.size)

        # Compute secondary-space metrics strictly on top_rows.
        if is_stage1_primary:
            s1_xsum_top = primary_xsum[top_rows]
            if stage1_sub_csc is not None and k_ret > 0:
                active_top = stage1_sub_csc[top_rows].toarray().astype(np.float64)
            else:
                active_top = np.empty((k_ret, n_up_sel + n_down_sel), dtype=np.float64)

            if primary_xcos is not None:
                s1_xcos_top = primary_xcos[top_rows]
            elif k_ret > 0 and primary_q_unit.size > 0:
                num_top = active_top @ primary_q_unit
                ref_sq_top = np.einsum("ij,ij->i", active_top, active_top)
                s1_xcos_top = np.clip(
                    num_top / (np.sqrt(np.maximum(0.0, ref_sq_top)) + COSINE_EPS), -1.0, 1.0
                )
            else:
                s1_xcos_top = np.zeros(k_ret, dtype=np.float64)

            s2_pos_c, s2_pos_v, s2_neg_c, s2_neg_v = select_top_extreme(
                query.stage2_cols, query.stage2_vals, top_n
            )
            s2_xsum_top, s2_xcos_top, s2_spearman_top = self._score_stage2_rows(
                top_rows, s2_pos_c, s2_pos_v, s2_neg_c, s2_neg_v
            )
        else:
            s2_xsum_top = primary_xsum[top_rows]
            assert stage2_sub_all is not None
            active_top = stage2_sub_all[top_rows]
            if primary_xcos is not None:
                s2_xcos_top = primary_xcos[top_rows]
            elif k_ret > 0 and primary_q_unit.size > 0:
                num_top = active_top @ primary_q_unit
                ref_sq_top = np.einsum("ij,ij->i", active_top, active_top)
                s2_xcos_top = np.clip(
                    num_top / (np.sqrt(np.maximum(0.0, ref_sq_top)) + COSINE_EPS), -1.0, 1.0
                )
            else:
                s2_xcos_top = np.zeros(k_ret, dtype=np.float64)

            s2_query_vals = (
                np.concatenate([pos_v, neg_v])
                if (n_up_sel + n_down_sel) > 0
                else np.empty(0, dtype=np.float64)
            )
            s2_spearman_top = _safe_spearman_rows(s2_query_vals, active_top)
            s1_pos_c, s1_pos_v, s1_neg_c, s1_neg_v = select_top_extreme(
                query.stage1_cols, query.stage1_vals, top_n
            )
            s1_xsum_top, s1_xcos_top = self._score_stage1_rows(
                top_rows, s1_pos_c, s1_pos_v, s1_neg_c, s1_neg_v
            )

        # Build ScoredCandidate objects with A2 directional matched / aggravated genes.
        candidates: list[ScoredCandidate] = []
        for local_i in range(k_ret):
            row_idx = int(top_rows[local_i])
            v_score = float(meta.viability_stress_score[row_idx])
            tox_alert = build_toxicity_alert(v_score, meta.stress_genes_triggered[row_idx])
            prom_val = float(prom_scores[row_idx])

            pos_vals_k = active_top[local_i, :n_up_sel]
            neg_vals_k = active_top[local_i, n_up_sel:]

            if direction == "mimic":
                matched_up = _rank_genes_by_value(
                    pos_c, pos_vals_k, gene_vocab, positive=True, limit=max_genes_int
                )
                matched_down = _rank_genes_by_value(
                    neg_c, neg_vals_k, gene_vocab, positive=False, limit=max_genes_int
                )
                aggravated_up: tuple[str, ...] = ()
                aggravated_down: tuple[str, ...] = ()
            else:
                matched_up = _rank_genes_by_value(
                    neg_c, neg_vals_k, gene_vocab, positive=True, limit=max_genes_int
                )
                matched_down = _rank_genes_by_value(
                    pos_c, pos_vals_k, gene_vocab, positive=False, limit=max_genes_int
                )
                aggravated_up = _rank_genes_by_value(
                    pos_c, pos_vals_k, gene_vocab, positive=True, limit=max_genes_int
                )
                aggravated_down = _rank_genes_by_value(
                    neg_c, neg_vals_k, gene_vocab, positive=False, limit=max_genes_int
                )

            candidates.append(
                ScoredCandidate(
                    row_index=row_idx,
                    perturbation_id=meta.perturbation_id[row_idx],
                    name=meta.name[row_idx],
                    modality=meta.modality[row_idx],
                    context_id=self._index.context_id,
                    concentration_um=meta.concentration_um[row_idx],
                    stage1_xsum=float(s1_xsum_top[local_i]),
                    stage1_xcos=float(s1_xcos_top[local_i]),
                    stage2_xsum=float(s2_xsum_top[local_i]),
                    stage2_xcos=float(s2_xcos_top[local_i]),
                    stage2_spearman=s2_spearman_top[local_i],
                    tau_score=float(tau_scores[row_idx]),
                    promiscuity_score=prom_val,
                    promiscuity_alert=promiscuity_alert(prom_val),
                    viability_stress_score=v_score,
                    target_specificity_score=None,
                    toxicity_alert=tox_alert,
                    moa=meta.moa[row_idx],
                    clinical_phase=meta.clinical_phase[row_idx],
                    known_targets=meta.known_targets[row_idx],
                    matched_genes_up=matched_up,
                    matched_genes_down=matched_down,
                    aggravated_genes_up=aggravated_up,
                    aggravated_genes_down=aggravated_down,
                )
            )

        null_cfg = self._index.manifest.get("null_config")
        if isinstance(null_cfg, Mapping):
            bg_policy = str(null_cfg.get("background_policy", "all_perturbations_in_context"))
            mixed_diag = null_cfg.get("mixed_modality_background_diagnostic")
            mixed_diag_map = mixed_diag if isinstance(mixed_diag, Mapping) else None
        else:
            bg_policy = "all_perturbations_in_context"
            mixed_diag_map = None

        coverage = (
            float(query.n_matched_genes) / float(query.n_input_genes)
            if query.n_input_genes > 0
            else 0.0
        )
        diagnostics = SearchDiagnostics(
            context_id=self._index.context_id,
            index_version=self._index.index_version,
            mode="search",
            query_origin=query.origin,
            direction=direction,
            rank_metric=rank_metric,
            top_n=top_n,
            tau_calibration_method="null_quantiles_all_vs_all",
            strict_sign=strict_sign_flag,
            max_promiscuity_filter=max_prom_val,
            clinical_phases_filter=phase_filter_tuple,
            modalities_filter=mod_filter_tuple,
            exclude_high_toxicity=bool(exclude_high_toxicity),
            n_candidates_total=m,
            n_candidates_eligible=n_eligible,
            n_returned=k_ret,
            n_query_genes_input=query.n_input_genes,
            n_query_genes_matched=query.n_matched_genes,
            query_coverage=coverage,
            n_up_selected=n_up_sel,
            n_down_selected=n_down_sel,
            missing_genes=query.missing_genes,
            conflicting_genes=query.conflicting_genes,
            undersized_signature=undersized,
            undersized_warning=undersized_warning,
            background_policy=bg_policy,
            background_n=self._index.background_n,
            mixed_modality_background_diagnostic=mixed_diag_map,
            decoder_background_n=None,
            targets_missing=(),
        )
        return SearchResult(candidates=tuple(candidates), diagnostics=diagnostics)

    # ------------------------------------------------------------------
    # Mode C: Directed target modulation with off-target L2 specificity
    # ------------------------------------------------------------------

    def target_modulators(
        self,
        target_genes: Sequence[str] | Mapping[str, TargetDirection | int],
        *,
        direction: TargetDirection = "down",
        top_k: int = 25,
        strict_sign: bool = True,
        min_specificity: float | None = None,
        max_promiscuity: float | None = None,
        modalities: Collection[Modality] | None = _DEFAULT_TARGET_MODALITIES,
        clinical_phases: Collection[str] | None = None,
        exclude_high_toxicity: bool = False,
        exclude_rows: Collection[int] | None = None,
    ) -> SearchResult:
        """Execute Mode C directed target-modulation screening (A1, A2, D5).

        Scores raw Stage 2 LFCs via ``target_specificity`` against ``stage2_l2_norm``,
        calibrates ``tau_score`` strictly within each candidate's ``decoder_used`` via
        ``catalog_percentile_tau`` (D5), and exposes ``metadata.promiscuity_score``
        (``stage1_xsum_n150``). Defaults to ``modalities=("small_molecule",)`` and
        ``strict_sign=True`` (``spec_scores > 0.0``), both applied post-calibration.

        Ranking uses intra-decoder ``tau_score`` as primary sort key and raw
        ``target_specificity_score`` as tie-breaker: within any single decoder this
        is strictly order-equivalent to descending specificity, while in mixed-decoder
        queries (e.g. ``modalities=None`` on ``k562_aligned``) it avoids comparing
        uncalibrated raw specificities across decoders (``tahoe`` vs ``k562``).
        """
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
            raise ValueError(f"top_k must be >= 1 (got {top_k!r})")
        top_k_int = int(top_k)

        if min_specificity is not None and (
            isinstance(min_specificity, bool) or not math.isfinite(float(min_specificity))
        ):
            raise ValueError(f"min_specificity must be finite (got {min_specificity!r})")

        strict_sign_flag = bool(strict_sign)
        max_prom_val = _validate_max_promiscuity(max_promiscuity)
        mod_set, mod_filter_tuple = _normalize_modalities(modalities)
        phase_set, phase_filter_tuple = _normalize_clinical_phases(clinical_phases)

        parsed_targets: list[tuple[str, Literal[1, -1]]] = []
        seen_targets: set[str] = set()

        if isinstance(target_genes, Mapping):
            if len(target_genes) == 0:
                raise ValueError("target_genes must be non-empty")
            for raw_gene, raw_dir in target_genes.items():
                sym = _normalize_gene_symbol(raw_gene, label="target_genes")
                if sym in seen_targets:
                    raise ValueError(f"Duplicate target gene after normalization: {sym!r}")
                seen_targets.add(sym)
                if raw_dir in ("up", 1) and not isinstance(raw_dir, bool):
                    sign: Literal[1, -1] = 1
                elif raw_dir in ("down", -1) and not isinstance(raw_dir, bool):
                    sign = -1
                else:
                    raise ValueError(
                        f"Invalid target direction {raw_dir!r} for {sym!r}; "
                        "expected 'up', 'down', 1, or -1"
                    )
                parsed_targets.append((sym, sign))
        else:
            if isinstance(target_genes, (str, bytes)):
                raise ValueError("target_genes must be a sequence or mapping, not a bare str")
            if direction not in ("up", "down"):
                raise ValueError(f"direction must be 'up' or 'down' (got {direction!r})")
            default_sign: Literal[1, -1] = 1 if direction == "up" else -1
            for raw_gene in target_genes:
                sym = _normalize_gene_symbol(raw_gene, label="target_genes")
                if sym in seen_targets:
                    raise ValueError(f"Duplicate target gene after normalization: {sym!r}")
                seen_targets.add(sym)
                parsed_targets.append((sym, default_sign))
            if not parsed_targets:
                raise ValueError("target_genes must be non-empty")

        gene_to_col = self._index.gene_to_col
        matched_targets: list[tuple[str, int, Literal[1, -1]]] = []
        missing_targets: list[str] = []
        for sym, sign in parsed_targets:
            col = gene_to_col.get(sym)
            if col is not None:
                matched_targets.append((sym, col, sign))
            else:
                missing_targets.append(sym)

        if not matched_targets:
            raise ValueError(
                f"None of the requested target genes {missing_targets} exist in "
                f"context {self._index.context_id!r}"
            )

        m = self._index.n_perturbations
        meta = self._index.metadata
        gene_vocab = self._index.gene_vocab

        t_cols = np.asarray([col for _, col, _ in matched_targets], dtype=np.int64)
        t_signs = np.asarray([float(sign) for _, _, sign in matched_targets], dtype=np.float64)

        lfc_targets = np.asarray(self._index.stage2_lfc[:, t_cols], dtype=np.float64)
        spec_scores = target_specificity(
            lfc_targets,
            t_signs,
            meta.stage2_l2_norm,
            self._index.n_genes,
        )

        # D5: Calibrate tau strictly within each candidate's decoder_used BEFORE filtering.
        tau_scores = catalog_percentile_tau(spec_scores, meta.decoder_used)

        eligible = np.ones(m, dtype=np.bool_)
        if exclude_rows is not None:
            for r in exclude_rows:
                r_int = int(r)
                if 0 <= r_int < m:
                    eligible[r_int] = False
        if mod_set is not None:
            eligible &= np.fromiter(
                (mod in mod_set for mod in meta.modality), dtype=np.bool_, count=m
            )
        if phase_set is not None:
            eligible &= np.fromiter(
                (
                    phase is not None and phase.strip().lower() in phase_set
                    for phase in meta.clinical_phase
                ),
                dtype=np.bool_,
                count=m,
            )
        if exclude_high_toxicity:
            eligible &= meta.viability_stress_score <= np.float32(STRESS_HIGH_Z)
        if min_specificity is not None:
            eligible &= spec_scores >= float(min_specificity)
        if max_prom_val is not None:
            eligible &= meta.promiscuity_score.astype(np.float64) <= max_prom_val
        if strict_sign_flag:
            eligible &= spec_scores > 0.0

        eligible_rows = np.flatnonzero(eligible)
        n_eligible = int(eligible_rows.size)
        if n_eligible > 0:
            order = np.lexsort(
                (eligible_rows, -spec_scores[eligible_rows], -tau_scores[eligible_rows])
            )
            top_rows = eligible_rows[order[:top_k_int]].astype(np.int64, copy=False)
        else:
            top_rows = np.empty(0, dtype=np.int64)

        k_ret = int(top_rows.size)
        s1_top = (
            self._index.stage1_csc[:, t_cols][top_rows].toarray().astype(np.float64)
            if k_ret > 0
            else np.empty((0, len(matched_targets)), dtype=np.float64)
        )

        up_mask_t = t_signs > 0.0
        down_mask_t = t_signs < 0.0
        up_cols_t = t_cols[up_mask_t]
        down_cols_t = t_cols[down_mask_t]

        candidates: list[ScoredCandidate] = []
        for local_i in range(k_ret):
            row_idx = int(top_rows[local_i])
            v_score = float(meta.viability_stress_score[row_idx])
            tox_alert = build_toxicity_alert(v_score, meta.stress_genes_triggered[row_idx])
            # D5: Mode C promiscuity_score comes directly from metadata (stage1_xsum_n150).
            prom_val = float(meta.promiscuity_score[row_idx])

            row_lfc_t = lfc_targets[row_idx]
            matched_up = _rank_genes_by_value(
                up_cols_t,
                row_lfc_t[up_mask_t],
                gene_vocab,
                positive=True,
                limit=len(matched_targets),
            )
            matched_down = _rank_genes_by_value(
                down_cols_t,
                row_lfc_t[down_mask_t],
                gene_vocab,
                positive=False,
                limit=len(matched_targets),
            )

            details = tuple(
                TargetDetail(
                    gene=sym,
                    desired_sign=sign,
                    stage2_lfc=float(row_lfc_t[j]),
                    stage1_weight=float(s1_top[local_i, j]),
                )
                for j, (sym, _col, sign) in enumerate(matched_targets)
            )

            candidates.append(
                ScoredCandidate(
                    row_index=row_idx,
                    perturbation_id=meta.perturbation_id[row_idx],
                    name=meta.name[row_idx],
                    modality=meta.modality[row_idx],
                    context_id=self._index.context_id,
                    concentration_um=meta.concentration_um[row_idx],
                    stage1_xsum=None,
                    stage1_xcos=None,
                    stage2_xsum=None,
                    stage2_xcos=None,
                    stage2_spearman=None,
                    tau_score=float(tau_scores[row_idx]),
                    promiscuity_score=prom_val,
                    promiscuity_alert=promiscuity_alert(prom_val),
                    viability_stress_score=v_score,
                    target_specificity_score=float(spec_scores[row_idx]),
                    toxicity_alert=tox_alert,
                    moa=meta.moa[row_idx],
                    clinical_phase=meta.clinical_phase[row_idx],
                    known_targets=meta.known_targets[row_idx],
                    matched_genes_up=matched_up,
                    matched_genes_down=matched_down,
                    aggravated_genes_up=(),
                    aggravated_genes_down=(),
                    target_details=details,
                )
            )

        dec_counts: dict[str, int] = {}
        for dec in meta.decoder_used:
            dec_counts[dec] = dec_counts.get(dec, 0) + 1
        decoder_bg = MappingProxyType(
            {dec: max(0, cnt - 1) for dec, cnt in sorted(dec_counts.items())}
        )

        active_decoders: set[str]
        if eligible_rows.size > 0:
            active_decoders = {str(meta.decoder_used[int(r)]) for r in eligible_rows}
        elif mod_set is not None:
            active_decoders = {
                str(meta.decoder_used[r]) for r in range(m) if meta.modality[r] in mod_set
            }
            if not active_decoders:
                active_decoders = set(decoder_bg.keys())
        else:
            active_decoders = set(decoder_bg.keys())

        if len(active_decoders) == 1:
            only_dec = next(iter(active_decoders))
            mode_c_background_n = decoder_bg[only_dec]
        else:
            mode_c_background_n = self._index.background_n

        n_input_t = len(parsed_targets)
        n_matched_t = len(matched_targets)
        diagnostics = SearchDiagnostics(
            context_id=self._index.context_id,
            index_version=self._index.index_version,
            mode="target_modulators",
            query_origin="target_modulation",
            direction=None,
            rank_metric="target_specificity",
            top_n=None,
            tau_calibration_method="same_decoder_catalog_percentile",
            strict_sign=strict_sign_flag,
            max_promiscuity_filter=max_prom_val,
            clinical_phases_filter=phase_filter_tuple,
            modalities_filter=mod_filter_tuple,
            exclude_high_toxicity=bool(exclude_high_toxicity),
            n_candidates_total=m,
            n_candidates_eligible=n_eligible,
            n_returned=k_ret,
            n_query_genes_input=n_input_t,
            n_query_genes_matched=n_matched_t,
            query_coverage=float(n_matched_t) / float(n_input_t) if n_input_t > 0 else 0.0,
            n_up_selected=int(up_cols_t.size),
            n_down_selected=int(down_cols_t.size),
            missing_genes=tuple(missing_targets),
            conflicting_genes=(),
            undersized_signature=False,
            undersized_warning=None,
            background_policy="same_decoder_catalog_percentile",
            background_n=mode_c_background_n,
            mixed_modality_background_diagnostic=None,
            decoder_background_n=decoder_bg,
            targets_missing=tuple(missing_targets),
        )
        return SearchResult(candidates=tuple(candidates), diagnostics=diagnostics)


__all__ = [
    "COSINE_EPS",
    "STAGE2_ZSCORE_EPS",
    "STAGE2_ZSCORE_HIERARCHY",
    "DualSpaceScorer",
    "Stage2RowStats",
    "compute_robust_location_scale",
    "reciprocal_rank_weights",
    "robust_zscore",
    "select_top_extreme",
]
