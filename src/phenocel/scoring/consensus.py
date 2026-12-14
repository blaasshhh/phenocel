"""Tara-compliant multi-cell-line consensus scoring (Tukey's Trimean + shrinkage).

Honors:
- Zero silent cell-line substitution: every requested line is validated via
  ``pack.require_cell_line`` (raising ``CoverageError`` if absent).
- Ajuste #3 gene-subset overlap check on ``cell_line_stats.line_gene_indices``:
  - Explicit ``cell_lines`` requested + low overlap -> ``abstain_low_overlap=True``
    (NEVER falls back to pan-line ``gene_de``).
  - Default pan-line (``cell_lines=None``) + low overlap -> ``used_cell_line_stats=False``
    with explicit diagnostic warning so ``PackScorerV2`` scores full-genome ``gene_de``.
- Vectorized pair-chunk scoring over compact ``CellLineStatsLayer`` (``< 0.5 s`` for
  56,827 Tahoe pairs) plus exact O(1) single-row parity.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``phenocel.schemas``, and
sibling modules inside ``phenocel.scoring``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from phenocel.schemas import MultiLineConsensus
from phenocel.scoring.empirical_null import row_null_valid_mask
from phenocel.scoring.pack_protocols import (
    CellLineStatsLike,
    CoverageError,
    PackLike,
    require_cell_line_or_raise,
)
from phenocel.scoring.tara_math import (
    DEFAULT_N0,
    SCORE_EPS,
    QueryVectorV2,
    compute_min_eval_genes,
)

DEFAULT_SHRINKAGE_LAMBDA: Final[float] = 3.0
_PAIR_CHUNK_SIZE: Final[int] = 8192
_SUPPORT_FALLBACK_EPS: Final[float] = 1e-9


@dataclass(frozen=True)
class ConsensusBatchResult:
    """Batch multi-line consensus results aligned ``0..M-1``."""

    used_cell_line_stats: bool
    abstain_low_overlap: bool
    diagnostic_warning: str | None
    organ_scope: str
    cell_lines_evaluated: tuple[str, ...]
    n_query_overlap_in_line_layer: int
    consensus_scores: NDArray[np.float64]
    n_lines_measured: NDArray[np.int32]
    n_lines_supporting: NDArray[np.int32]
    support_fraction: NDArray[np.float64]
    sign_agreement: NDArray[np.float64]

    def to_row_consensus(self, row_idx: int) -> MultiLineConsensus | None:
        """Build a Tara-pure ``MultiLineConsensus`` schema object for ``row_idx``."""
        if not self.used_cell_line_stats:
            return None
        lk = int(self.n_lines_measured[row_idx])
        sup = int(self.n_lines_supporting[row_idx])
        if lk == 0:
            return MultiLineConsensus(
                n_lines_measured=0,
                n_lines_supporting=0,
                support_fraction=None,
                sign_agreement=None,
                organ_scope=self.organ_scope,
            )
        sf_raw = float(self.support_fraction[row_idx])
        sa_raw = float(self.sign_agreement[row_idx])
        return MultiLineConsensus(
            n_lines_measured=lk,
            n_lines_supporting=min(lk, max(0, sup)),
            support_fraction=(
                float(max(0.0, min(1.0, sf_raw))) if math.isfinite(sf_raw) else None
            ),
            sign_agreement=(
                float(max(0.0, min(1.0, sa_raw))) if math.isfinite(sa_raw) else None
            ),
            organ_scope=self.organ_scope,
        )


@dataclass(frozen=True)
class SingleRowConsensusResult:
    """Exact O(1) single-row multi-line consensus result."""

    used_cell_line_stats: bool
    abstain_low_overlap: bool
    diagnostic_warning: str | None
    consensus_score: float | None
    consensus: MultiLineConsensus | None


def _normalize_requested_cell_lines(
    pack: PackLike,
    cell_lines: Sequence[str] | None,
) -> tuple[str, ...] | None:
    if cell_lines is None:
        return None
    if isinstance(cell_lines, (str, bytes)):
        raise ValueError("cell_lines must be a sequence of cell-line names, not a bare str")
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in cell_lines:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"cell_lines entries must be non-blank strings (got {raw!r})")
        cl = raw.strip()
        if cl not in seen:
            seen.add(cl)
            cleaned.append(cl)
    if not cleaned:
        raise ValueError("cell_lines must not be empty when explicitly specified")

    # Zero silent substitution: validate EVERY requested line against the pack.
    for cl in cleaned:
        require_cell_line_or_raise(pack, cl)
    return tuple(cleaned)


def _min_subspace_overlap_required(k_glob: int) -> int:
    """Require >=15% query overlap (min 10 for queries >=10 genes) in compact ``G_sub``."""
    if k_glob <= 0:
        return 3
    if k_glob < 10:
        return max(3, compute_min_eval_genes(k_glob))
    return min(k_glob, max(10, int(math.ceil(0.15 * float(k_glob)))))


def _project_query_to_line_layer(
    query: QueryVectorV2,
    cl_stats: CellLineStatsLike,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], float]:
    """Project ``query`` columns onto ``cl_stats.line_gene_indices`` (or full width)."""
    if query.cols.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, 0.0

    if cl_stats.line_gene_indices is None:
        return query.cols, query.weights, query.signs, query.q_abs_mean

    orig_to_sub = {
        int(orig_col): int(sub_idx)
        for sub_idx, orig_col in enumerate(cl_stats.line_gene_indices.tolist())
    }
    sub_cols_list: list[int] = []
    keep_pos_list: list[int] = []
    for pos, orig_col in enumerate(query.cols.tolist()):
        sub_col = orig_to_sub.get(int(orig_col))
        if sub_col is not None:
            sub_cols_list.append(sub_col)
            keep_pos_list.append(pos)

    if not sub_cols_list:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, 0.0

    keep_idx = np.asarray(keep_pos_list, dtype=np.int64)
    sub_cols = np.asarray(sub_cols_list, dtype=np.int64)
    sub_w = query.weights[keep_idx]
    sub_s = query.signs[keep_idx]
    sub_q_bar = float(np.mean(np.abs(sub_w)))
    return sub_cols, sub_w, sub_s, sub_q_bar


def _resolve_support_thresholds(
    pack: PackLike,
    metric: str,
) -> NDArray[np.float64]:
    """Resolve O(1)-consistent per-row line support threshold anchored to empirical ``q70``."""
    m = pack.n_perturbations
    thresholds = np.full(m, _SUPPORT_FALLBACK_EPS, dtype=np.float64)
    if m == 0 or pack.background_n <= 0:
        return thresholds
    try:
        q_mat = pack.null_quantiles(metric)
    except KeyError:
        return thresholds

    valid_null = row_null_valid_mask(pack, q_mat)
    if not bool(np.any(valid_null)):
        return thresholds

    grid = pack.quantile_grid
    idx_70 = int(np.searchsorted(grid, 0.70, side="left"))
    idx_70 = min(max(0, idx_70), int(grid.size) - 1)
    q70_vals = q_mat[:, idx_70].astype(np.float64)
    thresholds = np.where(
        valid_null,
        np.maximum(_SUPPORT_FALLBACK_EPS, q70_vals),
        _SUPPORT_FALLBACK_EPS,
    )
    return thresholds


def _resolve_single_row_support_threshold(
    pack: PackLike,
    row_idx: int,
    metric: str,
) -> float:
    if pack.background_n <= 0:
        return _SUPPORT_FALLBACK_EPS
    try:
        q_mat = pack.null_quantiles(metric)
    except KeyError:
        return _SUPPORT_FALLBACK_EPS
    valid_null = row_null_valid_mask(pack, q_mat)
    if not bool(valid_null[row_idx]):
        return _SUPPORT_FALLBACK_EPS
    grid = pack.quantile_grid
    idx_70 = min(max(0, int(np.searchsorted(grid, 0.70, side="left"))), int(grid.size) - 1)
    return max(_SUPPORT_FALLBACK_EPS, float(q_mat[row_idx, idx_70]))


def _score_pair_matrix_chunk(
    sub_f64: NDArray[np.float64],
    sub_w: NDArray[np.float64],
    sub_s: NDArray[np.float64],
    sub_q_bar: float,
    *,
    metric: Literal["wxsum", "wxcos", "xsum"],
    n_min_pair: int,
    n0: float,
) -> NDArray[np.float64]:
    valid = np.isfinite(sub_f64)
    n_meas = np.sum(valid, axis=1).astype(np.float64)
    pass_gate = n_meas >= float(n_min_pair)
    sub_zero = np.where(valid, sub_f64, 0.0)
    n0_f = float(n0)

    if metric == "xsum":
        num = sub_zero @ sub_s
        return np.where(pass_gate, num / (n_meas + n0_f + SCORE_EPS), np.nan)

    valid_f = valid.astype(np.float64)
    abs_w = np.abs(sub_w)
    wx_num = sub_zero @ sub_w
    q_mass = valid_f @ abs_w

    if metric == "wxsum":
        return np.where(
            pass_gate,
            wx_num / (q_mass + n0_f * sub_q_bar + SCORE_EPS),
            np.nan,
        )

    # wxcos with Kish N_eff shrinkage
    q_sq = sub_w * sub_w
    q_sq_sum = valid_f @ q_sq
    r_sq_sum = np.einsum("ij,ij->i", sub_zero, sub_zero)
    n_eff = (q_mass * q_mass) / (q_sq_sum + SCORE_EPS)
    shrink = np.sqrt(n_eff / (n_eff + n0_f))
    raw_cos = wx_num / (
        np.sqrt(np.maximum(0.0, q_sq_sum)) * np.sqrt(np.maximum(0.0, r_sq_sum)) + SCORE_EPS
    )
    return np.where(pass_gate, np.clip(shrink * raw_cos, -1.0, 1.0), np.nan)


def _trimean_axis1_masked(
    mat: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Vectorized Tukey's Trimean along axis=1 ignoring NaNs (exact percentile parity)."""
    m_rows = int(mat.shape[0])
    finite = np.isfinite(mat)
    counts = np.sum(finite, axis=1, dtype=np.int32)
    out = np.full(m_rows, np.nan, dtype=np.float64)
    valid_rows = counts > 0
    if not bool(np.any(valid_rows)):
        return out, counts

    sub = np.where(finite[valid_rows], mat[valid_rows], np.inf)
    sub.sort(axis=1)
    cnt = counts[valid_rows].astype(np.float64)
    row_arange = np.arange(sub.shape[0])

    def _q(prob: float) -> NDArray[np.float64]:
        pos = prob * (cnt - 1.0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.ceil(pos).astype(np.int64)
        frac = pos - lo
        return sub[row_arange, lo] * (1.0 - frac) + sub[row_arange, hi] * frac

    out[valid_rows] = 0.25 * _q(0.25) + 0.50 * _q(0.50) + 0.25 * _q(0.75)
    return out, counts


def compute_multiline_consensus_for_query(
    query: QueryVectorV2,
    pack: PackLike,
    *,
    metric: Literal["wxsum", "wxcos", "xsum"] = "wxsum",
    direction: Literal["mimic", "reverse"] = "reverse",
    cell_lines: Sequence[str] | None = None,
    organ_scope: str | None = None,
    n0: float = DEFAULT_N0,
    shrinkage_lambda: float = DEFAULT_SHRINKAGE_LAMBDA,
) -> ConsensusBatchResult:
    """Compute Tara-pure multi-cell-line consensus across ``pack.cell_line_stats``.

    - Validates every requested cell line strictly (raises ``CoverageError`` if absent).
    - Applies Ajuste #3 gene-subset overlap check on ``line_gene_indices``.
    - Computes ``Tukey's Trimean * (L_k / (L_k + shrinkage_lambda))``,
      ``n_lines_measured``, ``n_lines_supporting``, ``support_fraction``, and
      ``sign_agreement`` strictly over finite measured line scores.
    """
    if metric not in ("wxsum", "wxcos", "xsum"):
        raise ValueError(f"Unsupported consensus metric {metric!r}")
    if direction not in ("mimic", "reverse"):
        raise ValueError(f"Unsupported direction {direction!r}")

    m = pack.n_perturbations
    requested_lines = _normalize_requested_cell_lines(pack, cell_lines)
    nan_f64 = np.full(m, np.nan, dtype=np.float64)
    zeros_i32 = np.zeros(m, dtype=np.int32)

    scope_label = (
        organ_scope.strip()
        if isinstance(organ_scope, str) and organ_scope.strip()
        else (
            ",".join(requested_lines)
            if requested_lines is not None
            else (pack.cell_lines[0] if len(pack.cell_lines) == 1 else "pan_line")
        )
    )

    cl_stats = pack.cell_line_stats
    if cl_stats is None:
        if (
            requested_lines is not None
            and len(pack.cell_lines) > 1
            and set(requested_lines) != set(pack.cell_lines)
        ):
            raise CoverageError(
                f"Pack '{pack.pack_id}/{pack.version}' does not contain the 'cell_line_stats' "
                f"layer required to filter cell_lines={list(requested_lines)}"
            )
        return ConsensusBatchResult(
            used_cell_line_stats=False,
            abstain_low_overlap=False,
            diagnostic_warning=None,
            organ_scope=scope_label,
            cell_lines_evaluated=(
                requested_lines if requested_lines is not None else pack.cell_lines
            ),
            n_query_overlap_in_line_layer=int(query.cols.size),
            consensus_scores=nan_f64,
            n_lines_measured=zeros_i32,
            n_lines_supporting=zeros_i32.copy(),
            support_fraction=nan_f64.copy(),
            sign_agreement=nan_f64.copy(),
        )

    line_name_to_idx = {name: idx for idx, name in enumerate(cl_stats.cell_lines)}
    if requested_lines is not None:
        missing_in_layer = [cl for cl in requested_lines if cl not in line_name_to_idx]
        if missing_in_layer:
            raise CoverageError(
                f"Requested cell_lines {missing_in_layer} are not present in "
                f"cell_line_stats for pack '{pack.pack_id}/{pack.version}'"
            )
        eval_lines = requested_lines
        allowed_line_idx = np.asarray([line_name_to_idx[cl] for cl in eval_lines], dtype=np.int32)
    else:
        eval_lines = cl_stats.cell_lines
        allowed_line_idx = np.arange(cl_stats.n_lines, dtype=np.int32)

    sub_cols, sub_w, sub_s, sub_q_bar = _project_query_to_line_layer(query, cl_stats)
    k_sub = int(sub_cols.size)
    n_min_required = _min_subspace_overlap_required(int(query.cols.size))

    # Ajuste #3: overlap check against compact cell_line_stats gene subset.
    if k_sub < n_min_required:
        if requested_lines is not None:
            return ConsensusBatchResult(
                used_cell_line_stats=False,
                abstain_low_overlap=True,
                diagnostic_warning=(
                    f"Only {k_sub} query genes overlap the cell_line_stats gene subset "
                    f"(minimum required: {n_min_required}) for requested cell_lines="
                    f"{list(requested_lines)}; abstaining without pan-line substitution."
                ),
                organ_scope=scope_label,
                cell_lines_evaluated=eval_lines,
                n_query_overlap_in_line_layer=k_sub,
                consensus_scores=nan_f64,
                n_lines_measured=zeros_i32,
                n_lines_supporting=zeros_i32.copy(),
                support_fraction=nan_f64.copy(),
                sign_agreement=nan_f64.copy(),
            )
        return ConsensusBatchResult(
            used_cell_line_stats=False,
            abstain_low_overlap=False,
            diagnostic_warning=(
                f"Only {k_sub} query genes overlap the compact cell_line_stats gene subset "
                f"(minimum required: {n_min_required}); scoring full-genome gene_de without "
                "multi-line consensus."
            ),
            organ_scope=scope_label,
            cell_lines_evaluated=eval_lines,
            n_query_overlap_in_line_layer=k_sub,
            consensus_scores=nan_f64,
            n_lines_measured=zeros_i32,
            n_lines_supporting=zeros_i32.copy(),
            support_fraction=nan_f64.copy(),
            sign_agreement=nan_f64.copy(),
        )

    l_sel = len(eval_lines)
    per_line_scores = np.full((m, l_sel), np.nan, dtype=np.float64)

    if cl_stats.n_pairs > 0 and l_sel > 0:
        if requested_lines is None:
            sel_pair_pos = np.arange(cl_stats.n_pairs, dtype=np.int64)
            sel_p_idx = cl_stats.pair_perturbation_idx
            remapped_l_idx = cl_stats.pair_line_idx
        else:
            line_remap = np.full(cl_stats.n_lines, -1, dtype=np.int32)
            for new_pos, orig_l in enumerate(allowed_line_idx.tolist()):
                line_remap[orig_l] = new_pos
            mapped_all = line_remap[cl_stats.pair_line_idx]
            keep_pairs = mapped_all >= 0
            sel_pair_pos = np.flatnonzero(keep_pairs)
            sel_p_idx = cl_stats.pair_perturbation_idx[sel_pair_pos]
            remapped_l_idx = mapped_all[sel_pair_pos]

        n_min_pair = compute_min_eval_genes(k_sub)
        n_sel = int(sel_pair_pos.size)
        pair_scores = np.full(n_sel, np.nan, dtype=np.float64)

        for p0 in range(0, n_sel, _PAIR_CHUNK_SIZE):
            p1 = min(n_sel, p0 + _PAIR_CHUNK_SIZE)
            if requested_lines is None:
                chunk_f64 = np.asarray(cl_stats.pair_de[p0:p1, sub_cols], dtype=np.float64)
            else:
                pos_slice = sel_pair_pos[p0:p1]
                chunk_f64 = np.asarray(
                    cl_stats.pair_de[pos_slice][:, sub_cols], dtype=np.float64
                )
            pair_scores[p0:p1] = _score_pair_matrix_chunk(
                chunk_f64,
                sub_w,
                sub_s,
                sub_q_bar,
                metric=metric,
                n_min_pair=n_min_pair,
                n0=n0,
            )

        per_line_scores[sel_p_idx, remapped_l_idx] = pair_scores

    trimean, n_lines_meas = _trimean_axis1_masked(per_line_scores)
    lk_f = n_lines_meas.astype(np.float64)
    lam = float(shrinkage_lambda)
    with np.errstate(invalid="ignore", divide="ignore"):
        consensus_scores = np.where(
            n_lines_meas > 0,
            trimean * (lk_f / (lk_f + lam)),
            np.nan,
        )

    dir_sign = -1.0 if direction == "reverse" else 1.0
    finite_pl = np.isfinite(per_line_scores)
    aligned_pl = dir_sign * per_line_scores

    concordant_cnt = np.sum(finite_pl & (aligned_pl > 0.0), axis=1, dtype=np.int32)
    support_thresholds = _resolve_support_thresholds(pack, metric)
    supporting_cnt = np.sum(
        finite_pl & (aligned_pl >= support_thresholds[:, None]),
        axis=1,
        dtype=np.int32,
    )

    support_fraction = np.full(m, np.nan, dtype=np.float64)
    sign_agreement = np.full(m, np.nan, dtype=np.float64)
    has_lines = n_lines_meas > 0
    if bool(np.any(has_lines)):
        support_fraction[has_lines] = (
            supporting_cnt[has_lines].astype(np.float64) / lk_f[has_lines]
        )
        sign_agreement[has_lines] = (
            concordant_cnt[has_lines].astype(np.float64) / lk_f[has_lines]
        )

    return ConsensusBatchResult(
        used_cell_line_stats=True,
        abstain_low_overlap=False,
        diagnostic_warning=None,
        organ_scope=scope_label,
        cell_lines_evaluated=eval_lines,
        n_query_overlap_in_line_layer=k_sub,
        consensus_scores=consensus_scores,
        n_lines_measured=n_lines_meas,
        n_lines_supporting=supporting_cnt,
        support_fraction=support_fraction,
        sign_agreement=sign_agreement,
    )


def score_single_row_consensus(
    query: QueryVectorV2,
    pack: PackLike,
    row_idx: int,
    *,
    metric: Literal["wxsum", "wxcos", "xsum"] = "wxsum",
    direction: Literal["mimic", "reverse"] = "reverse",
    cell_lines: Sequence[str] | None = None,
    organ_scope: str | None = None,
    n0: float = DEFAULT_N0,
    shrinkage_lambda: float = DEFAULT_SHRINKAGE_LAMBDA,
) -> SingleRowConsensusResult:
    """Exact O(1) multi-line consensus for a single perturbation row ``row_idx``."""
    if metric not in ("wxsum", "wxcos", "xsum"):
        raise ValueError(f"Unsupported consensus metric {metric!r}")
    if direction not in ("mimic", "reverse"):
        raise ValueError(f"Unsupported direction {direction!r}")

    requested_lines = _normalize_requested_cell_lines(pack, cell_lines)
    scope_label = (
        organ_scope.strip()
        if isinstance(organ_scope, str) and organ_scope.strip()
        else (
            ",".join(requested_lines)
            if requested_lines is not None
            else (pack.cell_lines[0] if len(pack.cell_lines) == 1 else "pan_line")
        )
    )

    cl_stats = pack.cell_line_stats
    if cl_stats is None:
        if (
            requested_lines is not None
            and len(pack.cell_lines) > 1
            and set(requested_lines) != set(pack.cell_lines)
        ):
            raise CoverageError(
                f"Pack '{pack.pack_id}/{pack.version}' does not contain the 'cell_line_stats' "
                f"layer required to filter cell_lines={list(requested_lines)}"
            )
        return SingleRowConsensusResult(
            used_cell_line_stats=False,
            abstain_low_overlap=False,
            diagnostic_warning=None,
            consensus_score=None,
            consensus=None,
        )

    line_name_to_idx = {name: idx for idx, name in enumerate(cl_stats.cell_lines)}
    if requested_lines is not None:
        missing_in_layer = [cl for cl in requested_lines if cl not in line_name_to_idx]
        if missing_in_layer:
            raise CoverageError(
                f"Requested cell_lines {missing_in_layer} are not present in "
                f"cell_line_stats for pack '{pack.pack_id}/{pack.version}'"
            )
        target_line_indices = [line_name_to_idx[cl] for cl in requested_lines]
    else:
        target_line_indices = list(range(cl_stats.n_lines))

    sub_cols, sub_w, sub_s, sub_q_bar = _project_query_to_line_layer(query, cl_stats)
    k_sub = int(sub_cols.size)
    n_min_required = _min_subspace_overlap_required(int(query.cols.size))
    if k_sub < n_min_required:
        if requested_lines is not None:
            return SingleRowConsensusResult(
                used_cell_line_stats=False,
                abstain_low_overlap=True,
                diagnostic_warning=(
                    f"Only {k_sub} query genes overlap cell_line_stats (min {n_min_required}) "
                    f"for cell_lines={list(requested_lines)}."
                ),
                consensus_score=None,
                consensus=None,
            )
        return SingleRowConsensusResult(
            used_cell_line_stats=False,
            abstain_low_overlap=False,
            diagnostic_warning=(
                f"Only {k_sub} query genes overlap cell_line_stats (min {n_min_required}); "
                "using full-genome gene_de."
            ),
            consensus_score=None,
            consensus=None,
        )

    n_min_pair = compute_min_eval_genes(k_sub)
    line_scores_list: list[float] = []
    for l_idx in target_line_indices:
        pair_res = cl_stats.pair_de_for(row_idx, l_idx)
        if pair_res is None:
            continue
        vals_f32, _mask = pair_res
        row_sub = np.asarray(vals_f32[sub_cols], dtype=np.float64)[None, :]
        sc = float(
            _score_pair_matrix_chunk(
                row_sub,
                sub_w,
                sub_s,
                sub_q_bar,
                metric=metric,
                n_min_pair=n_min_pair,
                n0=n0,
            )[0]
        )
        if math.isfinite(sc):
            line_scores_list.append(sc)

    lk = len(line_scores_list)
    if lk == 0:
        return SingleRowConsensusResult(
            used_cell_line_stats=True,
            abstain_low_overlap=False,
            diagnostic_warning=None,
            consensus_score=None,
            consensus=MultiLineConsensus(
                n_lines_measured=0,
                n_lines_supporting=0,
                support_fraction=None,
                sign_agreement=None,
                organ_scope=scope_label,
            ),
        )

    vals = np.sort(np.asarray(line_scores_list, dtype=np.float64))

    def _q_1d(prob: float) -> float:
        pos = prob * float(lk - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - float(lo)
        return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)

    trimean = 0.25 * _q_1d(0.25) + 0.50 * _q_1d(0.50) + 0.25 * _q_1d(0.75)
    consensus_score = (float(lk) / (float(lk) + float(shrinkage_lambda))) * trimean

    dir_sign = -1.0 if direction == "reverse" else 1.0
    aligned = dir_sign * vals
    threshold = _resolve_single_row_support_threshold(pack, row_idx, metric)
    n_sup = int(np.sum(aligned >= threshold))
    n_conc = int(np.sum(aligned > 0.0))

    return SingleRowConsensusResult(
        used_cell_line_stats=True,
        abstain_low_overlap=False,
        diagnostic_warning=None,
        consensus_score=float(consensus_score),
        consensus=MultiLineConsensus(
            n_lines_measured=lk,
            n_lines_supporting=min(lk, n_sup),
            support_fraction=float(min(lk, n_sup)) / float(lk),
            sign_agreement=float(n_conc) / float(lk),
            organ_scope=scope_label,
        ),
    )


__all__ = [
    "ConsensusBatchResult",
    "DEFAULT_SHRINKAGE_LAMBDA",
    "SingleRowConsensusResult",
    "compute_multiline_consensus_for_query",
    "score_single_row_consensus",
]
