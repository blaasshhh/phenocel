"""Exact mathematical parity tests between ``phenocel.scoring`` and S2B null builder."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from phenocel.index import ContextIndex
from phenocel.scoring import (
    DualSpaceScorer,
    build_quantile_grid,
    compute_robust_location_scale,
    compute_tau_from_quantiles,
    compute_tau_vectorized,
    robust_zscore,
    select_top_extreme,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_null_distributions as bnd  # noqa: E402


def test_build_quantile_grid_bit_exact_with_s2b() -> None:
    """``scoring.build_quantile_grid`` is bit-identical to ``bnd.build_quantile_grid``."""
    g_score = build_quantile_grid()
    g_bnd = bnd.build_quantile_grid()
    assert g_score.dtype == np.float32
    assert g_score.shape == (301,)
    assert np.array_equal(g_score, g_bnd)


def test_robust_zscore_all_six_hierarchy_branches_match_s2b() -> None:
    """All 6 zero-MAD fallback branches match ``bnd.compute_robust_location_scale`` bit-exact."""
    vectors = [
        # 1. mad > 0
        np.array([-2.5, -0.4, 0.1, 0.8, 1.9, 3.2, -1.1], dtype=np.float64),
        # 2. mad == 0, nz_mad > 0
        np.array([0.0] * 10 + [1.0, 2.0, 4.0, 9.0, -3.0], dtype=np.float64),
        # 3. mad == 0, nz_mad == 0, nz_iqr > 0
        np.array([0.0] * 10 + [1.0, 1.0, 1.0, 5.0, 6.0], dtype=np.float64),
        # 4. mad == 0, nz_mad == 0, nz_iqr == 0, nz_std > 0
        np.array([0.0] * 20 + [1.0, 1.0, 1.0, 1.0, 1.0, 9.0], dtype=np.float64),
        # 5. mad == 0, nz_mad == 0, nz_iqr == 0, nz_std == 0, mean_abs_dev > 0
        np.array([0.0] * 10 + [2.5, 2.5, 2.5], dtype=np.float64),
        # 6. constant_zero
        np.array([3.14] * 12, dtype=np.float64),
    ]
    for vec in vectors:
        assert compute_robust_location_scale(vec) == bnd.compute_robust_location_scale(vec)
        z_s = robust_zscore(vec)
        z_b = bnd.robust_zscore(vec)
        assert np.array_equal(z_s, z_b)
        assert bool(np.all(np.isfinite(z_s)))


def test_select_top_extreme_matches_s2b_including_ties() -> None:
    """``select_top_extreme`` matches ``bnd._select_top_extreme_from_arrays`` including ties."""
    cols = np.array([10, 3, 7, 1, 9, 2, 5, 8, 4, 6], dtype=np.int64)
    vals = np.array([1.0, 1.0, 2.0, 0.0, -1.0, -1.0, -2.0, 1.0, -1.0, 0.5], dtype=np.float64)

    for top_n in (1, 2, 3, 10):
        res_s = select_top_extreme(cols, vals, top_n)
        res_b = bnd._select_top_extreme_from_arrays(cols, vals, top_n)
        for arr_s, arr_b in zip(res_s, res_b, strict=True):
            assert np.array_equal(arr_s, arr_b)


def test_compute_tau_vectorized_knot_boundary_parity_a4() -> None:
    """A4: ``compute_tau_vectorized`` matches scalar ``bnd.compute_tau_from_quantiles`` < 1e-12.

    Explicitly probes ``float(knot) ± 1e-12``, exact knots, flat duplicate knots,
    zero, negative signs, below-min, above-max, and float32-overflowing float64 values.
    """
    grid = build_quantile_grid()
    rng = np.random.default_rng(777)

    # Construct quantile rows including flat plateau segments and exact float32 knots.
    base = np.sort(rng.uniform(0.0, 25.0, size=(12, grid.size)).astype(np.float32), axis=1)
    base[0, :20] = np.float32(0.0)
    base[1, 100:130] = base[1, 100]  # flat interior duplicate knots
    base[2, :] = np.float32(1.5)  # completely flat quantile row

    probe_rows: list[np.ndarray] = []
    probe_scores: list[float] = []

    for row_idx in range(base.shape[0]):
        q_row = base[row_idx]
        knot_indices = [0, 1, 50, 100, 115, 250, 299, 300]
        for ki in knot_indices:
            knot_f64 = float(q_row[ki])
            for eps_delta in (-1e-12, 0.0, 1e-12):
                for sign in (1.0, -1.0):
                    val = sign * max(0.0, knot_f64 + eps_delta)
                    probe_rows.append(q_row)
                    probe_scores.append(val)
        # Edge probes: exact 0.0, -0.0, beyond max, float32-overflow float64.
        for extra_val in (0.0, -0.0, 1e-15, -1e-15, 1e40, -1e40):
            probe_rows.append(q_row)
            probe_scores.append(extra_val)

    q_mat = np.stack(probe_rows, axis=0).astype(np.float32)
    raw_arr = np.asarray(probe_scores, dtype=np.float64)

    vec_tau = compute_tau_vectorized(raw_arr, q_mat, grid)
    scalar_tau = np.array(
        [
            bnd.compute_tau_from_quantiles(float(raw_arr[i]), q_mat[i], grid)
            for i in range(raw_arr.size)
        ],
        dtype=np.float64,
    )
    scalar_local = np.array(
        [
            compute_tau_from_quantiles(float(raw_arr[i]), q_mat[i], grid)
            for i in range(raw_arr.size)
        ],
        dtype=np.float64,
    )

    assert np.array_equal(scalar_local, scalar_tau)
    max_diff = float(np.max(np.abs(vec_tau - scalar_tau)))
    assert max_diff < 1e-12, f"A4 knot-boundary parity failed: max_diff={max_diff:.3e}"
    assert bool(np.all(np.isfinite(vec_tau)))
    assert bool(np.all((vec_tau >= -100.0) & (vec_tau <= 100.0)))


@pytest.mark.parametrize("context_key", ["tahoe_solid", "k562_aligned"])
@pytest.mark.parametrize("top_n", [100, 150])
def test_mini_index_dual_space_scores_match_s2b_all_vs_all(
    synthetic_indices_root: Path,
    context_key: str,
    top_n: int,
) -> None:
    """``DualSpaceScorer`` reproduces ``bnd.compute_all_vs_all_xsum_xcos_stage1/stage2`` 1:1."""
    ctx_dir = synthetic_indices_root / "v0.1" / context_key
    stage1_csr = sparse.load_npz(ctx_dir / "stage1_ranks.npz").tocsr()
    stage2_f16 = np.load(ctx_dir / "stage2_lfc.npy")

    s1_xsum_ref, s1_xcos_ref = bnd.compute_all_vs_all_xsum_xcos_stage1(stage1_csr, top_n=top_n)
    s2_xsum_ref, s2_xcos_ref = bnd.compute_all_vs_all_xsum_xcos_stage2(stage2_f16, top_n=top_n)

    with ContextIndex.from_dir(ctx_dir) as idx:
        scorer = DualSpaceScorer(idx)
        m = idx.n_perturbations
        q_s1_xsum = idx.null_quantiles(f"stage1_xsum_n{top_n}")
        q_s1_xcos = idx.null_quantiles(f"stage1_xcos_n{top_n}")
        q_s2_xsum = idx.null_quantiles(f"stage2_xsum_n{top_n}")
        q_s2_xcos = idx.null_quantiles(f"stage2_xcos_n{top_n}")

        # Verify across diverse rows (including sparse zero-MAD row 3 and CRISPR row 12).
        sample_rows = [0, 1, 3, m - 1]
        for q_row in sample_rows:
            query = scorer.indexed_query(q_row)

            # Stage 1 primary (xsum) -> checks stage1_xsum, stage1_xcos, stage2_xsum, stage2_xcos
            res_s1 = scorer.search(
                query,
                direction="mimic",
                rank_metric="stage1_xsum",
                top_n=top_n,
                top_k=m,
                strict_sign=False,
            )
            assert len(res_s1.candidates) == m - 1
            for cand in res_s1.candidates:
                k = cand.row_index
                assert k != q_row
                assert cand.stage1_xsum == pytest.approx(float(s1_xsum_ref[q_row, k]), abs=1e-5)
                assert cand.stage1_xcos == pytest.approx(float(s1_xcos_ref[q_row, k]), abs=1e-5)
                assert cand.stage2_xsum == pytest.approx(float(s2_xsum_ref[q_row, k]), abs=1e-4)
                assert cand.stage2_xcos == pytest.approx(float(s2_xcos_ref[q_row, k]), abs=1e-5)
                expected_tau = bnd.compute_tau_from_quantiles(
                    cand.stage1_xsum, q_s1_xsum[k], idx.quantile_grid
                )
                assert cand.tau_score == pytest.approx(expected_tau, abs=1e-12)

            # Stage 1 xcos primary
            res_s1_cos = scorer.search(
                query,
                direction="mimic",
                rank_metric="stage1_xcos",
                top_n=top_n,
                top_k=m,
                strict_sign=False,
            )
            for cand in res_s1_cos.candidates:
                k = cand.row_index
                assert cand.stage1_xcos == pytest.approx(float(s1_xcos_ref[q_row, k]), abs=1e-5)
                expected_tau = bnd.compute_tau_from_quantiles(
                    cand.stage1_xcos, q_s1_xcos[k], idx.quantile_grid
                )
                assert cand.tau_score == pytest.approx(expected_tau, abs=1e-12)

            # Stage 2 xsum primary
            res_s2 = scorer.search(
                query,
                direction="mimic",
                rank_metric="stage2_xsum",
                top_n=top_n,
                top_k=m,
                strict_sign=False,
            )
            for cand in res_s2.candidates:
                k = cand.row_index
                assert cand.stage2_xsum == pytest.approx(float(s2_xsum_ref[q_row, k]), abs=1e-4)
                assert cand.stage2_xcos == pytest.approx(float(s2_xcos_ref[q_row, k]), abs=1e-5)
                assert cand.stage1_xsum == pytest.approx(float(s1_xsum_ref[q_row, k]), abs=1e-5)
                expected_tau = bnd.compute_tau_from_quantiles(
                    cand.stage2_xsum, q_s2_xsum[k], idx.quantile_grid
                )
                assert cand.tau_score == pytest.approx(expected_tau, abs=1e-12)

            # Stage 2 xcos primary
            res_s2_cos = scorer.search(
                query,
                direction="mimic",
                rank_metric="stage2_xcos",
                top_n=top_n,
                top_k=m,
                strict_sign=False,
            )
            for cand in res_s2_cos.candidates:
                k = cand.row_index
                expected_tau = bnd.compute_tau_from_quantiles(
                    cand.stage2_xcos, q_s2_xcos[k], idx.quantile_grid
                )
                assert cand.tau_score == pytest.approx(expected_tau, abs=1e-12)
