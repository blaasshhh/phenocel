"""Tara-compliant quantitative masked connectivity operators (WXSum, WXCos, XSum, Spearman).

Strictly obeys ``not_measured != 0.0`` across query construction, vectorized catalog
scoring, and O(1) single-row scoring with exact floating-point parity.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy.stats``, and
``phenocel.schemas``. Zero imports from ``phenocel.packs``, ``pyarrow``, or ``torch``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats

SCORE_EPS: Final[float] = 1e-12
DEFAULT_V2_TOP_N: Final[int] = 250
DEFAULT_N0: Final[float] = 10.0


@dataclass(frozen=True)
class QueryVectorV2:
    """Prepared quantitative or discrete query signature aligned to a pack vocabulary."""

    cols: NDArray[np.int64]
    weights: NDArray[np.float64]
    signs: NDArray[np.float64]
    q_abs_mean: float
    n_input_genes: int
    n_matched_genes: int
    not_measured_genes: tuple[str, ...]
    is_discrete: bool
    label: str
    exclude_row: int | None = None

    @property
    def query_coverage(self) -> float | None:
        if self.n_input_genes <= 0:
            return None
        return float(self.n_matched_genes) / float(self.n_input_genes)


@dataclass(frozen=True)
class SingleRowScore:
    """Exact O(1) Tara-masked single-row connectivity score and leading-edge breakdown."""

    wxsum: float | None
    wxcos: float | None
    xsum: float | None
    spearman: float | None
    n_genes_measured: int
    n_query_support: int
    pass_gate: bool
    matched_genes_up: tuple[str, ...] = ()
    matched_genes_down: tuple[str, ...] = ()
    aggravated_genes_up: tuple[str, ...] = ()
    aggravated_genes_down: tuple[str, ...] = ()


def compute_min_eval_genes(k_glob: int) -> int:
    """Return the Tara minimum measured overlap ``min(10, max(3, ceil(0.15 * k_glob)))``."""
    if k_glob <= 0:
        return 0
    return min(10, max(3, int(math.ceil(0.15 * float(k_glob)))))


def _select_top_n_signed(
    cols: NDArray[np.int64],
    vals: NDArray[np.float64],
    top_n: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Deterministically select up to ``top_n`` positive and ``top_n`` negative entries."""
    pos_mask = vals > 0.0
    neg_mask = vals < 0.0

    pos_cols = cols[pos_mask]
    pos_vals = vals[pos_mask]
    if pos_vals.size > 0:
        order_p = np.lexsort((pos_cols, -pos_vals))[:top_n]
        sel_pos_cols = pos_cols[order_p]
        sel_pos_vals = pos_vals[order_p]
    else:
        sel_pos_cols = np.empty(0, dtype=np.int64)
        sel_pos_vals = np.empty(0, dtype=np.float64)

    neg_cols = cols[neg_mask]
    neg_vals = vals[neg_mask]
    if neg_vals.size > 0:
        order_n = np.lexsort((neg_cols, neg_vals))[:top_n]
        sel_neg_cols = neg_cols[order_n]
        sel_neg_vals = neg_vals[order_n]
    else:
        sel_neg_cols = np.empty(0, dtype=np.int64)
        sel_neg_vals = np.empty(0, dtype=np.float64)

    out_cols = np.concatenate([sel_pos_cols, sel_neg_cols]).astype(np.int64, copy=False)
    out_vals = np.concatenate([sel_pos_vals, sel_neg_vals]).astype(np.float64, copy=False)
    return out_cols, out_vals


def _build_upper_gene_lookup(
    gene_vocab: Sequence[str],
    gene_to_col: Mapping[str, int] | None = None,
) -> dict[str, int]:
    lookup: dict[str, int] = {}
    if gene_to_col is not None:
        for sym, idx in gene_to_col.items():
            key = str(sym).strip().upper()
            if key and key not in lookup:
                lookup[key] = int(idx)
    if len(lookup) < len(gene_vocab):
        for idx, sym in enumerate(gene_vocab):
            key = str(sym).strip().upper()
            if key and key not in lookup:
                lookup[key] = idx
    return lookup


def _freeze_query_arrays(
    cols: NDArray[np.int64],
    weights: NDArray[np.float64],
    signs: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    cols_c = np.ascontiguousarray(cols, dtype=np.int64)
    weights_c = np.ascontiguousarray(weights, dtype=np.float64)
    signs_c = np.ascontiguousarray(signs, dtype=np.float64)
    cols_c.flags.writeable = False
    weights_c.flags.writeable = False
    signs_c.flags.writeable = False
    return cols_c, weights_c, signs_c


def build_query_vector(
    gene_vocab: Sequence[str],
    *,
    lfc_map: Mapping[str, float] | None = None,
    up_genes: Sequence[str] | None = None,
    down_genes: Sequence[str] | None = None,
    query_vec: NDArray[np.floating[Any]] | None = None,
    top_n: int = DEFAULT_V2_TOP_N,
    label: str = "query",
    exclude_row: int | None = None,
    gene_to_col: Mapping[str, int] | None = None,
) -> QueryVectorV2:
    """Build a Tara-pure ``QueryVectorV2`` from ``lfc_map``, ``up/down_genes``, or ``query_vec``.

    - Continuous inputs (``lfc_map``, ``query_vec``): winsorize magnitudes at P99
      (``c_max``) over all finite nonzero genes, select up to ``top_n`` up and
      ``top_n`` down genes, and place any ``NaN``/``±inf`` or out-of-vocab genes
      strictly into ``not_measured_genes`` (never imputed to ``0.0``).
    - Discrete inputs (``up_genes``/``down_genes``): assign signed reciprocal-rank
      weights ``±1 / log2(r + 1)`` preserving user rank ordering, selecting up to
      ``top_n`` up and ``top_n`` down matched genes.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or int(top_n) < 1:
        raise ValueError(f"top_n must be an integer >= 1 (got {top_n!r})")
    top_n_int = int(top_n)

    has_lfc = lfc_map is not None
    has_discrete = (up_genes is not None) or (down_genes is not None)
    has_vec = query_vec is not None
    n_sources = int(has_lfc) + int(has_discrete) + int(has_vec)
    if n_sources != 1:
        raise ValueError(
            "Provide exactly one query source: lfc_map, up_genes/down_genes, or query_vec"
        )

    clean_label = str(label).strip() or "query"
    sym_to_col = _build_upper_gene_lookup(gene_vocab, gene_to_col)

    if lfc_map is not None:
        seen_genes: set[str] = set()
        not_measured: list[str] = []
        nz_cols_list: list[int] = []
        nz_vals_list: list[float] = []
        n_matched = 0

        for raw_g, raw_v in lfc_map.items():
            if not isinstance(raw_g, str) or not raw_g.strip():
                raise ValueError(f"lfc_map gene keys must be non-blank strings (got {raw_g!r})")
            sym = raw_g.strip().upper()
            if sym in seen_genes:
                continue
            seen_genes.add(sym)

            if isinstance(raw_v, bool):
                raise ValueError(f"lfc_map[{raw_g!r}] must be numeric, not bool")
            val = float(raw_v)
            if not math.isfinite(val):
                not_measured.append(sym)
                continue
            col = sym_to_col.get(sym)
            if col is None:
                not_measured.append(sym)
                continue
            n_matched += 1
            if val != 0.0:
                nz_cols_list.append(col)
                nz_vals_list.append(val)

        n_input = len(seen_genes)
        if not nz_cols_list:
            c_arr, w_arr, s_arr = _freeze_query_arrays(
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
            return QueryVectorV2(
                cols=c_arr,
                weights=w_arr,
                signs=s_arr,
                q_abs_mean=0.0,
                n_input_genes=n_input,
                n_matched_genes=n_matched,
                not_measured_genes=tuple(not_measured),
                is_discrete=False,
                label=clean_label,
                exclude_row=exclude_row,
            )

        nz_cols = np.asarray(nz_cols_list, dtype=np.int64)
        nz_vals = np.asarray(nz_vals_list, dtype=np.float64)
        c_max = max(float(np.percentile(np.abs(nz_vals), 99.0)), SCORE_EPS)
        sel_cols, sel_raw = _select_top_n_signed(nz_cols, nz_vals, top_n_int)
        weights = np.sign(sel_raw) * np.minimum(np.abs(sel_raw), c_max)
        signs = np.sign(sel_raw)
        q_abs_mean = float(np.mean(np.abs(weights))) if weights.size > 0 else 0.0
        c_arr, w_arr, s_arr = _freeze_query_arrays(sel_cols, weights, signs)
        return QueryVectorV2(
            cols=c_arr,
            weights=w_arr,
            signs=s_arr,
            q_abs_mean=q_abs_mean,
            n_input_genes=n_input,
            n_matched_genes=n_matched,
            not_measured_genes=tuple(not_measured),
            is_discrete=False,
            label=clean_label,
            exclude_row=exclude_row,
        )

    if query_vec is not None:
        q_arr = np.asarray(query_vec, dtype=np.float64)
        if q_arr.ndim != 1 or int(q_arr.shape[0]) != len(gene_vocab):
            raise ValueError(
                f"query_vec must be 1D of length {len(gene_vocab)} (got shape {q_arr.shape})"
            )
        finite_mask = np.isfinite(q_arr)
        n_input = len(gene_vocab)
        n_matched = int(np.sum(finite_mask))
        not_measured = [
            str(gene_vocab[idx]).strip().upper()
            for idx in np.flatnonzero(~finite_mask).tolist()
        ]
        nz_idx = np.flatnonzero(finite_mask & (q_arr != 0.0)).astype(np.int64, copy=False)
        if nz_idx.size == 0:
            c_arr, w_arr, s_arr = _freeze_query_arrays(
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
            return QueryVectorV2(
                cols=c_arr,
                weights=w_arr,
                signs=s_arr,
                q_abs_mean=0.0,
                n_input_genes=n_input,
                n_matched_genes=n_matched,
                not_measured_genes=tuple(not_measured),
                is_discrete=False,
                label=clean_label,
                exclude_row=exclude_row,
            )

        nz_vals = q_arr[nz_idx]
        c_max = max(float(np.percentile(np.abs(nz_vals), 99.0)), SCORE_EPS)
        sel_cols, sel_raw = _select_top_n_signed(nz_idx, nz_vals, top_n_int)
        weights = np.sign(sel_raw) * np.minimum(np.abs(sel_raw), c_max)
        signs = np.sign(sel_raw)
        q_abs_mean = float(np.mean(np.abs(weights))) if weights.size > 0 else 0.0
        c_arr, w_arr, s_arr = _freeze_query_arrays(sel_cols, weights, signs)
        return QueryVectorV2(
            cols=c_arr,
            weights=w_arr,
            signs=s_arr,
            q_abs_mean=q_abs_mean,
            n_input_genes=n_input,
            n_matched_genes=n_matched,
            not_measured_genes=tuple(not_measured),
            is_discrete=False,
            label=clean_label,
            exclude_row=exclude_row,
        )

    # Discrete up_genes / down_genes path with signed reciprocal-rank weights +-1/log2(r+1).
    if isinstance(up_genes, (str, bytes)) or isinstance(down_genes, (str, bytes)):
        raise ValueError("up_genes and down_genes must be sequences of gene symbols, not bare str")

    def _dedup_symbols(seq: Sequence[str] | None, *, field_name: str) -> list[str]:
        if seq is None:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for raw_g in seq:
            if not isinstance(raw_g, str) or not raw_g.strip():
                raise ValueError(
                    f"{field_name} entries must be non-blank strings (got {raw_g!r})"
                )
            sym = raw_g.strip().upper()
            if sym not in seen:
                seen.add(sym)
                out.append(sym)
        return out

    up_list = _dedup_symbols(up_genes, field_name="up_genes")
    down_list = _dedup_symbols(down_genes, field_name="down_genes")
    overlap = sorted(set(up_list) & set(down_list))
    if overlap:
        raise ValueError(
            f"Overlapping genes between up_genes and down_genes are not allowed: {overlap[:10]}"
        )

    not_measured = []
    up_cols_list: list[int] = []
    up_w_list: list[float] = []
    for rank_idx, sym in enumerate(up_list, start=1):
        col = sym_to_col.get(sym)
        if col is None:
            not_measured.append(sym)
            continue
        up_cols_list.append(col)
        up_w_list.append(1.0 / math.log2(float(rank_idx) + 1.0))

    down_cols_list: list[int] = []
    down_w_list: list[float] = []
    for rank_idx, sym in enumerate(down_list, start=1):
        col = sym_to_col.get(sym)
        if col is None:
            not_measured.append(sym)
            continue
        down_cols_list.append(col)
        down_w_list.append(-1.0 / math.log2(float(rank_idx) + 1.0))

    n_input = len(up_list) + len(down_list)
    n_matched = len(up_cols_list) + len(down_cols_list)

    sel_cols_list = up_cols_list[:top_n_int] + down_cols_list[:top_n_int]
    sel_w_list = up_w_list[:top_n_int] + down_w_list[:top_n_int]
    if not sel_cols_list:
        c_arr, w_arr, s_arr = _freeze_query_arrays(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
        return QueryVectorV2(
            cols=c_arr,
            weights=w_arr,
            signs=s_arr,
            q_abs_mean=0.0,
            n_input_genes=n_input,
            n_matched_genes=n_matched,
            not_measured_genes=tuple(not_measured),
            is_discrete=True,
            label=clean_label,
            exclude_row=exclude_row,
        )

    sel_cols = np.asarray(sel_cols_list, dtype=np.int64)
    weights = np.asarray(sel_w_list, dtype=np.float64)
    signs = np.sign(weights)
    q_abs_mean = float(np.mean(np.abs(weights)))
    c_arr, w_arr, s_arr = _freeze_query_arrays(sel_cols, weights, signs)
    return QueryVectorV2(
        cols=c_arr,
        weights=w_arr,
        signs=s_arr,
        q_abs_mean=q_abs_mean,
        n_input_genes=n_input,
        n_matched_genes=n_matched,
        not_measured_genes=tuple(not_measured),
        is_discrete=True,
        label=clean_label,
        exclude_row=exclude_row,
    )


def _masked_spearman_1d(q_vals: NDArray[np.float64], r_vals: NDArray[np.float64]) -> float | None:
    """Anti-NaN Spearman correlation returning ``None`` if ``n < 2`` or zero variance."""
    if q_vals.size < 2 or r_vals.size < 2:
        return None
    if float(np.ptp(q_vals)) <= 0.0 or float(np.ptp(r_vals)) <= 0.0:
        return None
    rq = np.asarray(stats.rankdata(q_vals, method="average"), dtype=np.float64)
    rr = np.asarray(stats.rankdata(r_vals, method="average"), dtype=np.float64)
    rq -= float(np.mean(rq))
    rr -= float(np.mean(rr))
    denom = float(np.linalg.norm(rq) * np.linalg.norm(rr))
    if not math.isfinite(denom) or denom <= SCORE_EPS:
        return None
    rho = float(np.clip(float(np.dot(rq, rr)) / denom, -1.0, 1.0))
    return rho if math.isfinite(rho) else None


def score_masked_catalog(
    query: QueryVectorV2,
    gene_de: NDArray[np.floating[Any]],
    *,
    metrics: Sequence[str] = ("wxsum", "wxcos", "xsum"),
    n0: float = DEFAULT_N0,
    compute_spearman: bool = False,
) -> dict[str, NDArray[np.float64]]:
    """Tara-masked vectorized ``WXSum``, ``WXCos`` (Kish ``N_eff``), ``XSum``, and ``Spearman``.

    Rows with ``n_genes_measured < n_min_eval`` (``min(10, max(3, ceil(0.15 * k_glob)))``)
    strictly return ``NaN`` (never ``0.0``).
    """
    if gene_de.ndim != 2:
        raise ValueError(f"gene_de must be 2D (got shape {gene_de.shape})")
    m = int(gene_de.shape[0])
    req_metrics = set(metrics)
    want_spearman = bool(compute_spearman or ("spearman" in req_metrics))
    valid_names = {"wxsum", "wxcos", "xsum", "spearman"}
    unknown = req_metrics - valid_names
    if unknown:
        raise ValueError(f"Unsupported masked scoring metric(s): {sorted(unknown)}")

    k_glob = int(query.cols.size)
    nan_vec = np.full(m, np.nan, dtype=np.float64)
    n_meas = np.zeros(m, dtype=np.float64)
    n_support = np.full(m, float(k_glob), dtype=np.float64)

    if k_glob == 0 or m == 0:
        out: dict[str, NDArray[np.float64]] = {
            "n_genes_measured": n_meas,
            "n_query_support": n_support,
        }
        for name in ("wxsum", "wxcos", "xsum"):
            if name in req_metrics:
                out[name] = nan_vec.copy()
        if want_spearman:
            out["spearman"] = nan_vec.copy()
        return out

    n_min_eval = compute_min_eval_genes(k_glob)
    sub = np.asarray(gene_de[:, query.cols], dtype=np.float64)
    valid = np.isfinite(sub)
    n_meas = np.sum(valid, axis=1).astype(np.float64)
    pass_gate = n_meas >= float(n_min_eval)

    sub_zero = np.where(valid, sub, 0.0)
    valid_f = valid.astype(np.float64)
    q_w = query.weights
    q_s = query.signs
    abs_q = np.abs(q_w)
    n0_f = float(n0)

    out = {
        "n_genes_measured": n_meas,
        "n_query_support": n_support,
    }

    wx_num: NDArray[np.float64] | None = None
    q_mass: NDArray[np.float64] | None = None

    if "wxsum" in req_metrics or "wxcos" in req_metrics:
        wx_num = sub_zero @ q_w
        q_mass = valid_f @ abs_q

    if "wxsum" in req_metrics:
        assert wx_num is not None and q_mass is not None
        out["wxsum"] = np.where(
            pass_gate,
            wx_num / (q_mass + n0_f * query.q_abs_mean + SCORE_EPS),
            np.nan,
        )

    if "wxcos" in req_metrics:
        assert wx_num is not None and q_mass is not None
        q_sq = q_w * q_w
        q_sq_sum = valid_f @ q_sq
        r_sq_sum = np.einsum("ij,ij->i", sub_zero, sub_zero)
        n_eff = (q_mass * q_mass) / (q_sq_sum + SCORE_EPS)
        shrink = np.sqrt(n_eff / (n_eff + n0_f))
        raw_cos = wx_num / (
            np.sqrt(np.maximum(0.0, q_sq_sum)) * np.sqrt(np.maximum(0.0, r_sq_sum)) + SCORE_EPS
        )
        out["wxcos"] = np.where(pass_gate, np.clip(shrink * raw_cos, -1.0, 1.0), np.nan)

    if "xsum" in req_metrics:
        xsum_num = sub_zero @ q_s
        out["xsum"] = np.where(
            pass_gate,
            xsum_num / (n_meas + n0_f + SCORE_EPS),
            np.nan,
        )

    if want_spearman:
        sp = np.full(m, np.nan, dtype=np.float64)
        for i in range(m):
            if not bool(pass_gate[i]) or n_meas[i] < 2.0:
                continue
            vm = valid[i]
            rho = _masked_spearman_1d(q_w[vm], sub[i, vm])
            if rho is not None:
                sp[i] = rho
        out["spearman"] = sp

    return out


def score_masked_single_row(
    query: QueryVectorV2,
    row_vals: NDArray[np.floating[Any]],
    *,
    gene_vocab: Sequence[str] | None = None,
    direction: Literal["mimic", "reverse"] = "reverse",
    n0: float = DEFAULT_N0,
    max_matched_genes: int = 15,
) -> SingleRowScore:
    """Compute exact O(1) Tara-masked scores and leading-edge genes for a single row."""
    if direction not in ("mimic", "reverse"):
        raise ValueError(f"direction must be 'mimic' or 'reverse' (got {direction!r})")
    row_arr = np.asarray(row_vals, dtype=np.float64)
    if row_arr.ndim != 1:
        raise ValueError(f"row_vals must be 1D (got shape {row_arr.shape})")

    k_glob = int(query.cols.size)
    if k_glob == 0:
        return SingleRowScore(
            wxsum=None,
            wxcos=None,
            xsum=None,
            spearman=None,
            n_genes_measured=0,
            n_query_support=0,
            pass_gate=False,
        )

    sub = row_arr[query.cols]
    valid = np.isfinite(sub)
    n_meas = int(np.sum(valid))
    n_min_eval = compute_min_eval_genes(k_glob)
    pass_gate = n_meas >= n_min_eval

    if not pass_gate:
        return SingleRowScore(
            wxsum=None,
            wxcos=None,
            xsum=None,
            spearman=None,
            n_genes_measured=n_meas,
            n_query_support=k_glob,
            pass_gate=False,
        )

    q_w = query.weights[valid]
    q_s = query.signs[valid]
    r_v = sub[valid]
    n0_f = float(n0)

    wx_num = float(np.dot(r_v, q_w))
    q_mass = float(np.sum(np.abs(q_w)))
    q_sq_sum = float(np.dot(q_w, q_w))
    r_sq_sum = float(np.dot(r_v, r_v))

    wxsum = wx_num / (q_mass + n0_f * query.q_abs_mean + SCORE_EPS)
    n_eff = (q_mass * q_mass) / (q_sq_sum + SCORE_EPS)
    shrink = math.sqrt(n_eff / (n_eff + n0_f))
    raw_cos = wx_num / (math.sqrt(max(0.0, q_sq_sum)) * math.sqrt(max(0.0, r_sq_sum)) + SCORE_EPS)
    wxcos = float(max(-1.0, min(1.0, shrink * raw_cos)))
    xsum = float(np.dot(r_v, q_s)) / (float(n_meas) + n0_f + SCORE_EPS)
    spearman = _masked_spearman_1d(q_w, r_v)

    matched_up: tuple[str, ...] = ()
    matched_down: tuple[str, ...] = ()
    agg_up: tuple[str, ...] = ()
    agg_down: tuple[str, ...] = ()

    if gene_vocab is not None and max_matched_genes > 0:
        dir_sign = -1.0 if direction == "reverse" else 1.0
        sel_cols = query.cols[valid]
        contrib = dir_sign * q_w * r_v

        def _extract(mask: NDArray[np.bool_], scores_1d: NDArray[np.float64]) -> tuple[str, ...]:
            if not bool(np.any(mask)):
                return ()
            c_sub = sel_cols[mask]
            s_sub = scores_1d[mask]
            order = np.lexsort((c_sub, -s_sub))[:max_matched_genes]
            return tuple(str(gene_vocab[int(c_sub[idx])]) for idx in order)

        matched_up = _extract((contrib > 0.0) & (q_w > 0.0), contrib)
        matched_down = _extract((contrib > 0.0) & (q_w < 0.0), contrib)
        agg_up = _extract((contrib < 0.0) & (q_w > 0.0), -contrib)
        agg_down = _extract((contrib < 0.0) & (q_w < 0.0), -contrib)

    return SingleRowScore(
        wxsum=float(wxsum),
        wxcos=float(wxcos),
        xsum=float(xsum),
        spearman=spearman,
        n_genes_measured=n_meas,
        n_query_support=k_glob,
        pass_gate=True,
        matched_genes_up=matched_up,
        matched_genes_down=matched_down,
        aggravated_genes_up=agg_up,
        aggravated_genes_down=agg_down,
    )


__all__ = [
    "DEFAULT_N0",
    "DEFAULT_V2_TOP_N",
    "QueryVectorV2",
    "SCORE_EPS",
    "SingleRowScore",
    "build_query_vector",
    "compute_min_eval_genes",
    "score_masked_catalog",
    "score_masked_single_row",
]
