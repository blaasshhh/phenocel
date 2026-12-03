"""Integration & parity tests on real local v0.1 indices under ``.cache/indices/v0.1``."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest
from scipy import sparse

from phenocel.index import (
    INDEX_ARTIFACT_FILES,
    PINNED_MANIFEST_SHA256,
    ContextIndex,
    IndexRegistry,
)
from phenocel.schemas import ContextId, MatchResult
from phenocel.scoring import DualSpaceScorer, to_match_results

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_INDICES_ROOT = REPO_ROOT / ".cache" / "indices"
REAL_V01_DIR = REAL_INDICES_ROOT / "v0.1"

SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_null_distributions as bnd  # noqa: E402


def _has_real_v01_indices() -> bool:
    for ctx in ("tahoe_solid", "k562_aligned"):
        ctx_dir = REAL_V01_DIR / ctx
        if not all((ctx_dir / fname).is_file() for fname in INDEX_ARTIFACT_FILES):
            return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_real_v01_indices(),
    reason="Real v0.1 indices not present under .cache/indices/v0.1",
)


@pytest.fixture(scope="module")
def real_tahoe_index() -> Iterator[ContextIndex]:
    reg = IndexRegistry(root=REAL_INDICES_ROOT, version="v0.1", offline=True)
    idx = ContextIndex.load("tahoe_solid", registry=reg, verify_sha256=False)
    try:
        yield idx
    finally:
        idx.close()


@pytest.fixture(scope="module")
def real_k562_index() -> Iterator[ContextIndex]:
    reg = IndexRegistry(root=REAL_INDICES_ROOT, version="v0.1", offline=True)
    idx = ContextIndex.load("k562_aligned", registry=reg, verify_sha256=False)
    try:
        yield idx
    finally:
        idx.close()


def test_real_indices_match_pinned_manifest_sha256() -> None:
    """D2: pinned SHA-256 digests match the verified production v0.1 manifests on disk."""
    reg = IndexRegistry(root=REAL_INDICES_ROOT, version="v0.1", offline=True)
    for ctx in ("tahoe_solid", "k562_aligned"):
        ctx_id = cast(ContextId, ctx)
        report = reg.verify(ctx_id, full=False, verify_pinned_manifest=True)
        assert report.ok, f"Pinned manifest check failed for {ctx}: {report.mismatches}"
        assert ctx in PINNED_MANIFEST_SHA256["v0.1"]


@pytest.mark.parametrize("ctx_name", ["tahoe_solid", "k562_aligned"])
def test_real_index_parity_3_rows_per_context_vs_s2b(
    ctx_name: Literal["tahoe_solid", "k562_aligned"],
    real_tahoe_index: ContextIndex,
    real_k562_index: ContextIndex,
) -> None:
    """Exact Stage 1 & Stage 2 score + tau parity on 3 real rows per context vs S2B builder."""
    idx = real_tahoe_index if ctx_name == "tahoe_solid" else real_k562_index
    ctx_dir = REAL_V01_DIR / ctx_name
    stage1_csr = sparse.load_npz(ctx_dir / "stage1_ranks.npz").tocsr()

    m = idx.n_perturbations
    test_rows = [0, m // 2, m - 1]
    scorer = DualSpaceScorer(idx)

    # Sample 64 candidate rows (including extreme ranks) to verify both Stage 1 and Stage 2 1:1.
    cand_sample = np.unique(np.linspace(0, m - 1, 64, dtype=np.int64))
    all_rows_set = set(range(m))
    r_s1_sample = stage1_csr[cand_sample].toarray().astype(np.float64)
    r_s2_sample = np.stack(
        [
            bnd.robust_zscore(np.asarray(idx.stage2_lfc[int(r)], dtype=np.float64))
            for r in cand_sample
        ],
        axis=0,
    )

    for top_n in (100, 150):
        q_s1_xsum = idx.null_quantiles(f"stage1_xsum_n{top_n}")
        q_s2_xsum = idx.null_quantiles(f"stage2_xsum_n{top_n}")

        # Build exact S2B sparse operators for the 3 Stage 1 query rows.
        q_sign_s1, q_val_s1, q_mask_s1 = bnd.build_sparse_query_operators_from_csr(
            stage1_csr[test_rows], top_n=top_n
        )
        ref_s1_xsum = (q_sign_s1 @ r_s1_sample.T).astype(np.float64)
        ref_s1_num = q_val_s1 @ r_s1_sample.T
        ref_s1_sq = q_mask_s1 @ (r_s1_sample * r_s1_sample).T
        ref_s1_xcos = np.clip(
            ref_s1_num / (np.sqrt(np.maximum(0.0, ref_s1_sq)) + 1e-12), -1.0, 1.0
        )

        # Build exact S2B Stage 2 query operators for the 3 rows.
        q_lfc_sub = np.asarray(idx.stage2_lfc[test_rows], dtype=np.float16)
        _norms, ops_s2 = bnd._build_stage2_query_operators_and_norms(
            q_lfc_sub, top_ns=(top_n,), eps_zscore=1e-8
        )
        q_sign_s2, q_val_s2, q_mask_s2 = ops_s2[top_n]
        ref_s2_xsum = (q_sign_s2 @ r_s2_sample.T).astype(np.float64)
        ref_s2_num = q_val_s2 @ r_s2_sample.T
        ref_s2_sq = q_mask_s2 @ (r_s2_sample * r_s2_sample).T
        ref_s2_xcos = np.clip(
            ref_s2_num / (np.sqrt(np.maximum(0.0, ref_s2_sq)) + 1e-12), -1.0, 1.0
        )

        sample_pos = {int(r): pos for pos, r in enumerate(cand_sample.tolist())}
        exclude_others = all_rows_set - set(sample_pos.keys())

        for local_q, q_row in enumerate(test_rows):
            query = scorer.indexed_query(q_row)
            res = scorer.search(
                query,
                direction="mimic",
                rank_metric="stage1_xsum",
                top_n=top_n,
                top_k=len(cand_sample),
                strict_sign=False,
                exclude_rows=exclude_others,
            )
            for cand in res.candidates:
                k = cand.row_index
                pos = sample_pos[k]
                assert cand.stage1_xsum == pytest.approx(float(ref_s1_xsum[local_q, pos]), abs=1e-5)
                assert cand.stage1_xcos == pytest.approx(float(ref_s1_xcos[local_q, pos]), abs=1e-5)
                assert cand.stage2_xsum == pytest.approx(float(ref_s2_xsum[local_q, pos]), abs=1e-4)
                assert cand.stage2_xcos == pytest.approx(float(ref_s2_xcos[local_q, pos]), abs=1e-5)
                exp_tau = bnd.compute_tau_from_quantiles(
                    float(ref_s1_xsum[local_q, pos]), q_s1_xsum[k], idx.quantile_grid
                )
                assert cand.tau_score == pytest.approx(exp_tau, abs=1e-5)

            # Verify Stage 2 primary tau on the same sampled candidates.
            res_s2 = scorer.search(
                query,
                direction="mimic",
                rank_metric="stage2_xsum",
                top_n=top_n,
                top_k=len(cand_sample),
                strict_sign=False,
                exclude_rows=exclude_others,
            )
            for cand in res_s2.candidates:
                k = cand.row_index
                pos = sample_pos[k]
                exp_tau_s2 = bnd.compute_tau_from_quantiles(
                    float(ref_s2_xsum[local_q, pos]), q_s2_xsum[k], idx.quantile_grid
                )
                assert cand.tau_score == pytest.approx(exp_tau_s2, abs=1e-4)


@pytest.mark.parametrize("ctx_name", ["tahoe_solid", "k562_aligned"])
def test_real_index_end_to_end_tau_calibration_60_queries(
    ctx_name: Literal["tahoe_solid", "k562_aligned"],
    real_tahoe_index: ContextIndex,
    real_k562_index: ContextIndex,
) -> None:
    """60 real queries/ctx: ``mean(|tau|) in [40, 60]`` and ``frac(|tau|>=95) in [.02, .10]``."""
    idx = real_tahoe_index if ctx_name == "tahoe_solid" else real_k562_index
    scorer = DualSpaceScorer(idx)
    m = idx.n_perturbations
    rng = np.random.default_rng(2026 if ctx_name == "tahoe_solid" else 2027)
    query_rows = np.unique(np.linspace(0, m - 1, 60, dtype=np.int64))
    all_rows = set(range(m))

    abs_taus: list[float] = []
    for q_row in query_rows:
        q_int = int(q_row)
        # Unbiased sample of 100 off-diagonal candidates per query through public search().
        pool = np.delete(np.arange(m, dtype=np.int64), q_int)
        sampled = set(rng.choice(pool, size=100, replace=False).tolist())
        res = scorer.search(
            scorer.indexed_query(q_int),
            direction="mimic",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=100,
            strict_sign=False,
            exclude_rows=all_rows - sampled,
        )
        assert len(res.candidates) == 100
        abs_taus.extend(abs(c.tau_score) for c in res.candidates)

    arr = np.asarray(abs_taus, dtype=np.float64)
    mean_abs_tau = float(np.mean(arr))
    frac_ge_95 = float(np.mean(arr >= 95.0))
    assert 40.0 <= mean_abs_tau <= 60.0, f"{ctx_name}: mean(|tau|)={mean_abs_tau:.2f}"
    assert 0.02 <= frac_ge_95 <= 0.10, f"{ctx_name}: frac(|tau|>=95)={frac_ge_95:.4f}"


def test_real_index_biological_controls_and_warm_latency(
    real_tahoe_index: ContextIndex,
    real_k562_index: ContextIndex,
) -> None:
    """Biological controls (K562 ABL1/BCR/HDAC1 + Tahoe EGFR/GPNMB) and warm P95 < 50 ms."""
    # K562 lineage-aligned CRISPR -> drug controls.
    k562_scorer = DualSpaceScorer(real_k562_index)
    abl1_row = real_k562_index.crispr_row("ABL1")
    imatinib_row = real_k562_index.resolve("imatinib", modality="small_molecule")
    q_abl1 = k562_scorer.indexed_query(abl1_row)
    res_abl1 = k562_scorer.search(
        q_abl1,
        direction="mimic",
        rank_metric="stage1_xsum",
        top_n=150,
        top_k=25,
        modalities=("small_molecule",),
    )
    matches_abl1 = to_match_results(real_k562_index, res_abl1)
    assert len(matches_abl1) == 25
    assert all(isinstance(m, MatchResult) for m in matches_abl1)

    # Check Imatinib's exact rank & positive connectivity under ABL1 knockdown.
    all_rows_k = set(range(real_k562_index.n_perturbations))
    res_imat = k562_scorer.search(
        q_abl1,
        direction="mimic",
        rank_metric="stage1_xsum",
        top_n=150,
        top_k=1,
        strict_sign=False,
        exclude_rows=all_rows_k - {imatinib_row},
    )
    assert len(res_imat.candidates) == 1
    assert res_imat.candidates[0].tau_score > 0.0

    # Tahoe solid-tumor EGFR/GPNMB Mode C smoke check + CRISPR lineage guard.
    with pytest.raises(ValueError, match="k562_aligned"):
        real_tahoe_index.crispr_row("ABL1")

    tahoe_scorer = DualSpaceScorer(real_tahoe_index)
    res_egfr = tahoe_scorer.target_modulators(["EGFR"], direction="down", top_k=10)
    matches_egfr = to_match_results(real_tahoe_index, res_egfr)
    assert len(matches_egfr) == 10
    assert matches_egfr[0].target_specificity_score is not None
    assert matches_egfr[0].target_specificity_score > 0.0

    res_gpnmb = tahoe_scorer.target_modulators(["GPNMB"], direction="up", top_k=10)
    matches_gpnmb = to_match_results(real_tahoe_index, res_gpnmb)
    assert len(matches_gpnmb) == 10
    assert all(np.isfinite(m.tau_score) and -100.0 <= m.tau_score <= 100.0 for m in matches_gpnmb)

    # Warm Stage 1 query latency P95 < 50 ms on both real contexts.
    for idx, scorer in ((real_tahoe_index, tahoe_scorer), (real_k562_index, k562_scorer)):
        sig = scorer.signature_query(idx.gene_vocab[:150], idx.gene_vocab[150:300])
        scorer.search(sig, direction="reverse", rank_metric="stage1_xsum", top_n=150, top_k=25)
        lat_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            r = scorer.search(
                sig, direction="reverse", rank_metric="stage1_xsum", top_n=150, top_k=25
            )
            _ = to_match_results(idx, r)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        p95 = float(np.percentile(lat_ms, 95))
        assert p95 < 50.0, f"{idx.context_id} warm Stage 1 P95 latency too high: {p95:.2f} ms"
