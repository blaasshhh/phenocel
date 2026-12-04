"""Unit tests for ``scripts/run_benchmarks.py`` (100% Zero-GPU / Zero-Modal)."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phenocel.index import ContextIndex
from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE
from phenocel.scoring import DualSpaceScorer

UNIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = UNIT_DIR.parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(UNIT_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_benchmarks as rb  # noqa: E402
from conftest import build_synthetic_context_dir  # noqa: E402

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "modal",
        "pandas",
        "sklearn",
        "scikit_learn",
        "rdkit",
        "datasets",
        "bitsandbytes",
        "vllm",
        "sglang",
    }
)


def test_run_benchmarks_ast_zero_heavy_deps() -> None:
    """scripts/run_benchmarks.py must never import torch/modal/pandas/sklearn/rdkit."""
    script_path = SCRIPTS_DIR / "run_benchmarks.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    found_forbidden: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in FORBIDDEN_IMPORTS:
                    found_forbidden.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            if root_pkg in FORBIDDEN_IMPORTS:
                found_forbidden.append(node.module)
    assert not found_forbidden, f"Forbidden heavy imports found: {found_forbidden}"


def test_exact_auroc_and_micro_auroc_parity_with_ties() -> None:
    """Fast L2-cache micro-AUROC matches brute-force pooled Mann-Whitney U (< 1e-12)."""
    rng = np.random.default_rng(123)

    for mode in ("continuous", "heavy_ties", "all_tied", "perfect"):
        p = 30
        if mode == "continuous":
            mat = rng.normal(size=(p, p)).astype(np.float64)
        elif mode == "heavy_ties":
            mat = rng.choice([-1.0, 0.0, 0.5, 1.0], size=(p, p)).astype(np.float64)
        elif mode == "all_tied":
            mat = np.full((p, p), 3.14, dtype=np.float64)
        else:
            mat = np.zeros((p, p), dtype=np.float64)

        # Multi-label queries with varying positive counts.
        query_indices = np.array([0, 1, 2, 5, 6, 10, 11, 12, 18, 19], dtype=np.int64)
        pos_by_q = [
            np.array([1, 2, 10], dtype=np.int64),
            np.array([0, 2], dtype=np.int64),
            np.array([0, 1, 5, 6], dtype=np.int64),
            np.array([6], dtype=np.int64),
            np.array([5, 18], dtype=np.int64),
            np.array([11, 12], dtype=np.int64),
            np.array([10, 12], dtype=np.int64),
            np.array([10, 11], dtype=np.int64),
            np.array([19], dtype=np.int64),
            np.array([18], dtype=np.int64),
        ]
        if mode == "perfect":
            for q_i, pos_arr in zip(query_indices.tolist(), pos_by_q, strict=True):
                mat[q_i, pos_arr] = 10.0

        fast_micro = rb.compute_exact_micro_auroc(mat, query_indices, pos_by_q, row_chunk=3)

        # Brute-force reference over all off-diagonal pairs.
        all_scores: list[float] = []
        pos_positions: list[int] = []
        for q_i, pos_arr in zip(query_indices.tolist(), pos_by_q, strict=True):
            pos_set = set(pos_arr.tolist())
            for k in range(p):
                if k == q_i:
                    continue
                if k in pos_set:
                    pos_positions.append(len(all_scores))
                all_scores.append(float(mat[q_i, k]))
        ref_micro = rb.compute_exact_binary_auroc(
            np.asarray(all_scores, dtype=np.float64),
            np.asarray(pos_positions, dtype=np.int64),
        )
        assert fast_micro == pytest.approx(ref_micro, abs=1e-12)
        if mode == "all_tied":
            assert fast_micro == pytest.approx(0.5, abs=1e-12)
        if mode == "perfect":
            assert fast_micro == pytest.approx(1.0, abs=1e-12)


def test_moa_retrieval_macro_vs_query_mean_and_tie_break() -> None:
    """Verify macro-by-class vs query-mean, capped vs uncapped Recall@10, and tie-breaking."""
    # Pool of 20 items:
    # - class_large: 13 items (0..12) -> |P_q| = 12 (> 10, separates recall@10 vs recall@10_capped)
    # - class_small: 2 items (13, 14) -> |P_q| = 1
    # - distractors: 5 items (15..19)
    p = 20
    global_rows = np.arange(100, 100 + p, dtype=np.int64)
    scores = np.zeros((p, p), dtype=np.float64)

    # class_large: place exactly 5 positives strictly above 0 (score=2.0), remaining at -1.0,
    # distractors at 0.0 -> top10 has 5 positives and 5 distractors (tied at 0.0).
    for q in range(13):
        others = [j for j in range(13) if j != q]
        scores[q, others[:5]] = 2.0
        scores[q, others[5:]] = -1.0
        scores[q, 15:20] = 0.0
        scores[q, 13:15] = -2.0

    # class_small: exact tie at score=1.0 between positive and 1 distractor, broken by global row.
    # For q=13, positive=14 (global 114) beats distractor=15 (global 115) -> rank 1!
    # For q=14, positive=13 (global 113) beats distractor=15 (global 115) -> rank 1!
    scores[13, 14] = 1.0
    scores[13, 15] = 1.0
    scores[14, 13] = 1.0
    scores[14, 15] = 1.0

    moa_cfgs = {
        "exact_ge2": {"large": list(range(13)), "small": [13, 14]},
        "exact_ge5": {"large": list(range(13))},
    }
    res = rb.evaluate_score_matrix_on_stratum(scores, global_rows, moa_cfgs)

    ge5 = res["exact_ge5"]
    assert ge5["n_classes"] == 1
    assert ge5["n_queries"] == 13
    assert ge5["macro_recall_at_10"] == pytest.approx(5.0 / 12.0, abs=1e-12)
    assert ge5["macro_recall_at_10_capped"] == pytest.approx(5.0 / 10.0, abs=1e-12)
    assert ge5["macro_hit_at_10"] == pytest.approx(1.0, abs=1e-12)
    assert ge5["macro_precision_at_10"] == pytest.approx(5.0 / 10.0, abs=1e-12)
    assert ge5["macro_mrr"] == pytest.approx(1.0, abs=1e-12)

    ge2 = res["exact_ge2"]
    assert ge2["n_classes"] == 2
    assert ge2["n_queries"] == 15
    # Macro averages 5/12 and 1.0 equally; query-mean weights 13 queries of 5/12 and 2 of 1.0.
    assert ge2["macro_recall_at_10"] == pytest.approx(0.5 * (5.0 / 12.0 + 1.0), abs=1e-12)
    assert ge2["query_mean_recall_at_10"] == pytest.approx(
        (13.0 * (5.0 / 12.0) + 2.0 * 1.0) / 15.0, abs=1e-12
    )
    assert ge2["macro_recall_at_10"] != pytest.approx(ge2["query_mean_recall_at_10"])


def test_vectorized_operators_exact_parity_with_dual_space_scorer(
    mini_tahoe_index: ContextIndex,
    mini_k562_index: ContextIndex,
) -> None:
    """Vectorized Stage 1/2 XSum/XCos/Spearman and tau match DualSpaceScorer 1:1."""
    for idx in (mini_tahoe_index, mini_k562_index):
        scorer = DualSpaceScorer(idx)
        scorer.warmup_stage2()
        meta = idx.metadata
        drug_rows = np.asarray(
            [i for i in range(idx.n_perturbations) if meta.modality[i] == "small_molecule"],
            dtype=np.int64,
        )
        s1_csr = idx.stage1_csc.tocsr()[drug_rows]
        z_drugs = rb.compute_stage2_z_matrix(idx.stage2_lfc, drug_rows)

        for top_n in (100, 150):
            s1_xsum, s1_xcos = rb.compute_stage1_all_vs_all(s1_csr, top_n=top_n)
            s1_xsum_tau = rb.calibrate_matrix_tau(
                s1_xsum, idx.null_quantiles(f"stage1_xsum_n{top_n}")[drug_rows], idx.quantile_grid
            )
            s1_xcos_tau = rb.calibrate_matrix_tau(
                s1_xcos, idx.null_quantiles(f"stage1_xcos_n{top_n}")[drug_rows], idx.quantile_grid
            )
            s2_xsum, s2_xcos, q_supports = rb.compute_stage2_all_vs_all(z_drugs, top_n=top_n)
            s2_xsum_tau = rb.calibrate_matrix_tau(
                s2_xsum, idx.null_quantiles(f"stage2_xsum_n{top_n}")[drug_rows], idx.quantile_grid
            )
            s2_rho = rb.compute_stage2_spearman_all_vs_all(z_drugs, q_supports)
            assert bool(np.all(np.isfinite(s2_rho)))

            global_to_local = {int(r): i for i, r in enumerate(drug_rows.tolist())}
            # Verify several queries including row 3 (sparse zero-MAD fallback row in conftest).
            for q_local in (0, 2, 3):
                q_global = int(drug_rows[q_local])
                q_sig = scorer.indexed_query(q_global)
                res_s1 = scorer.search(
                    q_sig,
                    direction="mimic",
                    rank_metric="stage1_xsum",
                    top_n=top_n,
                    top_k=int(drug_rows.size),
                    strict_sign=False,
                    modalities=("small_molecule",),
                    max_matched_genes=0,
                )
                for cand in res_s1.candidates:
                    k_local = global_to_local[cand.row_index]
                    assert cand.stage1_xsum == pytest.approx(
                        float(s1_xsum[q_local, k_local]), abs=1e-10
                    )
                    assert cand.stage1_xcos == pytest.approx(
                        float(s1_xcos[q_local, k_local]), abs=1e-10
                    )
                    assert cand.tau_score == pytest.approx(
                        float(s1_xsum_tau[q_local, k_local]), abs=1e-6
                    )
                    assert cand.stage2_xsum == pytest.approx(
                        float(s2_xsum[q_local, k_local]), abs=1e-9
                    )
                    assert cand.stage2_xcos == pytest.approx(
                        float(s2_xcos[q_local, k_local]), abs=1e-10
                    )
                    assert cand.stage2_spearman == pytest.approx(
                        float(s2_rho[q_local, k_local]), abs=1e-10
                    )

                res_s1_cos = scorer.search(
                    q_sig,
                    direction="mimic",
                    rank_metric="stage1_xcos",
                    top_n=top_n,
                    top_k=int(drug_rows.size),
                    strict_sign=False,
                    modalities=("small_molecule",),
                    max_matched_genes=0,
                )
                for cand in res_s1_cos.candidates:
                    k_local = global_to_local[cand.row_index]
                    assert cand.tau_score == pytest.approx(
                        float(s1_xcos_tau[q_local, k_local]), abs=1e-6
                    )

                res_s2 = scorer.search(
                    q_sig,
                    direction="mimic",
                    rank_metric="stage2_xsum",
                    top_n=top_n,
                    top_k=int(drug_rows.size),
                    strict_sign=False,
                    modalities=("small_molecule",),
                    max_matched_genes=0,
                )
                for cand in res_s2.candidates:
                    k_local = global_to_local[cand.row_index]
                    assert cand.tau_score == pytest.approx(
                        float(s2_xsum_tau[q_local, k_local]), abs=1e-6
                    )


def test_benchmark1_szalai_strata_and_20_metrics(
    mini_tahoe_index: ContextIndex,
    mini_k562_index: ContextIndex,
) -> None:
    """Benchmark 1 emits all 20 ablation metrics across all 4 Szalai strata with zero NaN."""
    b1 = rb.run_benchmark1(mini_tahoe_index, mini_k562_index)
    rb.assert_all_finite_json(b1)

    for ctx_id in ("tahoe_solid", "k562_aligned"):
        ctx_out = b1["contexts"][ctx_id]
        assert ctx_out["tau_frozen_pre_stratum_filtering"] is True
        core = ctx_out["cohorts"]["core_clinical"]
        assert set(core.keys()) == set(rb.SZALAI_STRATA)
        for stratum in rb.SZALAI_STRATA:
            metrics = core[stratum]["metrics"]
            assert set(metrics.keys()) == set(rb.BENCHMARK1_METRIC_NAMES)
        assert "all" in ctx_out["validation_summary"]
        assert "non_toxic_z_le_2" in ctx_out["validation_summary"]
        # Verify stratum pool sizes partition core_clinical exactly: non_toxic + toxic == all.
        n_all = core["all"]["pool_summary"]["n_pool"]
        n_nt = core["non_toxic_z_le_2"]["pool_summary"]["n_pool"]
        n_tox = core["toxic_stratum_z_gt_2"]["pool_summary"]["n_pool"]
        assert n_nt + n_tox == n_all
        assert core["non_high_toxic_z_le_3"]["pool_summary"]["n_pool"] >= n_nt


def test_benchmark2_aggregation_levels_and_wilcoxon_guard() -> None:
    """Verify exact 14-query, 13-table-row, and 11-axis deduplication + Wilcoxon edge cases."""
    records: list[dict[str, Any]] = []
    # Give BCR rank 1, ABL1 rank 3 (axis bcr_abl1 avg rank=2, avg best_rr=(1+1/3)/2=2/3)
    # Give RRM1 rank 10, RRM2 rank 30 (table row 12 and axis rrm1_2 avg rank=20)
    rank_overrides = {"BCR": 1, "ABL1": 3, "HDAC1": 2, "HDAC2": 6, "RRM1": 10, "RRM2": 30}
    for i, spec in enumerate(rb.BENCHMARK2_PANEL):
        r = rank_overrides.get(spec.gene, 20 + i)
        pct = rb._percentile_from_rank(r, 2763)
        records.append(
            {
                "gene": spec.gene,
                "table_row": spec.table_row,
                "table_label": spec.table_label,
                "axis_id": spec.axis_id,
                "axis_label": spec.axis_label,
                "pathway": spec.pathway,
                "inhibitors": list(spec.inhibitors),
                "inhibitor_results": [],
                "best_inhibitor": spec.inhibitors[0],
                "best_rank": r,
                "best_percentile": pct,
                "best_tau": 95.0 if r <= 28 else 60.0,
                "best_raw_score": 10.0,
                "best_rr": 1.0 / float(r),
                "mean_rank": float(r),
                "mean_percentile": pct,
                "mean_tau": 95.0 if r <= 28 else 60.0,
                "mean_rr": 1.0 / float(r),
            }
        )

    agg = rb._aggregate_b2_query_records(records, n_drugs=2763)
    assert agg["summary_14_queries"]["n_groups"] == 14
    assert agg["summary_13_table_rows"]["n_groups"] == 13
    assert agg["summary_11_axes"]["n_groups"] == 11
    assert agg["summary_11_axes"]["top_1pct_rank_cutoff"] == 28
    assert agg["summary_11_axes"]["top_5pct_rank_cutoff"] == 138

    bcr_axis = next(a for a in agg["axes_11"] if a["axis_id"] == "bcr_abl1")
    assert bcr_axis["genes"] == ["BCR", "ABL1"]
    assert bcr_axis["best_rank"] == pytest.approx(2.0)
    assert bcr_axis["best_rr"] == pytest.approx(0.5 * (1.0 + 1.0 / 3.0))

    rrm_row = next(r for r in agg["table_rows_13"] if r["table_row"] == 12)
    assert rrm_row["genes"] == ["RRM1", "RRM2"]
    assert rrm_row["best_rank"] == pytest.approx(20.0)
    assert rrm_row["top_1pct_hit"] == pytest.approx(0.5)  # RRM1 <= 28, RRM2 > 28

    # Wilcoxon zero-diff guard vs strictly better ranks.
    w_zero = rb._safe_wilcoxon_less([5.0, 10.0, 15.0], [5.0, 10.0, 15.0])
    assert w_zero["n_nonzero"] == 0
    assert w_zero["pvalue_one_sided_less"] == pytest.approx(1.0)

    w_better = rb._safe_wilcoxon_less(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
    )
    assert w_better["n_improved"] == 8
    assert w_better["pvalue_one_sided_less"] < 0.01


def test_misaligned_stage2_strict_intersection_ignores_tahoe_only_genes(
    tmp_path: Path,
) -> None:
    """MANDATORY ADJUSTMENT #4: tahoe-only genes must have ZERO impact on misaligned Stage 2."""
    tahoe_dir = tmp_path / "v0.1" / "tahoe_solid"
    k562_dir = tmp_path / "v0.1" / "k562_aligned"

    # tahoe has 450 genes (includes extra GENE0383..GENE0432 not in k562's 400 genes).
    build_synthetic_context_dir(
        tahoe_dir, context_id="tahoe_solid", n_drugs=14, n_crispr=0, n_genes=450, seed=301
    )
    build_synthetic_context_dir(
        k562_dir, context_id="k562_aligned", n_drugs=14, n_crispr=4, n_genes=400, seed=302
    )

    custom_panel = (
        rb.Benchmark2QuerySpec(
            gene="ABL1",
            table_row=1,
            table_label="ABL1",
            axis_id="bcr_abl1",
            axis_label="BCR-ABL1",
            inhibitors=("drug-00", "drug-01"),
            pathway="test",
        ),
        rb.Benchmark2QuerySpec(
            gene="BCR",
            table_row=2,
            table_label="BCR",
            axis_id="bcr_abl1",
            axis_label="BCR-ABL1",
            inhibitors=("drug-00",),
            pathway="test",
        ),
    )

    with (
        ContextIndex.from_dir(tahoe_dir) as t_idx,
        ContextIndex.from_dir(k562_dir) as k_idx,
    ):
        assert t_idx.n_genes == 450
        assert k_idx.n_genes == 400
        aligned = rb.evaluate_k562_positive_controls(
            k_idx, panel=custom_panel, metrics=rb.BENCHMARK2_PRIMARY_METRICS
        )
        res_before = rb.evaluate_lineage_misalignment_ablation(
            k_idx, t_idx, aligned, panel=custom_panel
        )
        assert res_before["n_shared_genes"] == 400
        assert res_before["n_tahoe_exclusive_genes_excluded_from_stage2"] == 50
        k_vocab = set(k_idx.gene_vocab)
        tahoe_only_cols = [i for i, g in enumerate(t_idx.gene_vocab) if g not in k_vocab]
        assert len(tahoe_only_cols) == 50

    # Inject huge spikes into tahoe-only Stage 2 LFC columns without changing shared columns.
    lfc_path = tahoe_dir / "stage2_lfc.npy"
    lfc_arr = np.load(lfc_path).copy()
    lfc_arr[:, tahoe_only_cols] = np.float16(64.0)
    np.save(lfc_path, lfc_arr)

    # Update manifest file size & sha256 so ContextIndex.from_dir loads cleanly.
    manifest_path = tahoe_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["file_sizes_bytes"]["stage2_lfc.npy"] = int(lfc_path.stat().st_size)
    manifest["sha256_map"]["stage2_lfc.npy"] = rb.sha256_file(lfc_path)
    rb.write_json_strict(manifest_path, manifest)

    with (
        ContextIndex.from_dir(tahoe_dir) as t_idx2,
        ContextIndex.from_dir(k562_dir) as k_idx2,
    ):
        aligned2 = rb.evaluate_k562_positive_controls(
            k_idx2, panel=custom_panel, metrics=rb.BENCHMARK2_PRIMARY_METRICS
        )
        res_after = rb.evaluate_lineage_misalignment_ablation(
            k_idx2, t_idx2, aligned2, panel=custom_panel
        )

    for mkey in ("stage2_xsum_n150_raw", "stage2_xcos_n150_raw"):
        q_before = res_before["misaligned_raw"][mkey]["per_query_14"]
        q_after = res_after["misaligned_raw"][mkey]["per_query_14"]
        for qb, qa in zip(q_before, q_after, strict=True):
            assert qb["best_rank"] == qa["best_rank"]
            assert qb["best_raw_score"] == pytest.approx(qa["best_raw_score"], abs=1e-12)


def test_gpnmb_mode_c_up_and_down_basal_zero_floor(tmp_path: Path) -> None:
    """MANDATORY ADJUSTMENT #4: GPNMB Mode C evaluates up+down and explains basal=0 floor."""
    tahoe_dir = tmp_path / "v0.1" / "tahoe_solid"
    build_synthetic_context_dir(
        tahoe_dir, context_id="tahoe_solid", n_drugs=12, n_crispr=0, n_genes=400, seed=404
    )

    with ContextIndex.from_dir(tahoe_dir) as t_idx:
        gpnmb_col = t_idx.gene_to_col["GPNMB"]
        genes = list(t_idx.gene_vocab)

    # Force all GPNMB Stage 2 LFCs to be >= 0 (simulating ExpressionDecoder non-negativity floor).
    lfc_path = tahoe_dir / "stage2_lfc.npy"
    lfc_arr = np.load(lfc_path).copy()
    lfc_arr[:, gpnmb_col] = np.float16(0.0)
    lfc_arr[0, gpnmb_col] = np.float16(0.45)
    lfc_arr[1, gpnmb_col] = np.float16(0.25)
    np.save(lfc_path, lfc_arr)
    manifest_path = tahoe_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["file_sizes_bytes"]["stage2_lfc.npy"] = int(lfc_path.stat().st_size)
    manifest["sha256_map"]["stage2_lfc.npy"] = rb.sha256_file(lfc_path)
    manifest["control_cell_indices"] = [0, 1, 2, 3, 4]
    rb.write_json_strict(manifest_path, manifest)

    # Synthetic controls_sample.json where GPNMB == 0 in cells [0..4], > 0 in cells [6, 8].
    n_cells = 10
    expr = np.zeros((n_cells, len(genes)), dtype=np.float64)
    # Give every cell exact sum(expm1) == 1543.0 on gene 0 (or non-GPNMB gene).
    other_col = 0 if gpnmb_col != 0 else 1
    for c_i in range(n_cells):
        if c_i in (6, 8):
            g_umi = 1.5
            expr[c_i, gpnmb_col] = math.log1p(g_umi)
            expr[c_i, other_col] = math.log1p(1543.0 - g_umi)
        else:
            expr[c_i, other_col] = math.log1p(1543.0)

    controls_path = tmp_path / "controls_sample.json"
    controls_payload = {
        "tahoe": {
            "genes": genes,
            "cells": [
                {"cell_id": f"c_{i}", "expression": expr[i].tolist()} for i in range(n_cells)
            ],
        }
    }
    rb.write_json_strict(controls_path, controls_payload)

    with ContextIndex.from_dir(tahoe_dir) as t_idx:
        out = rb.evaluate_gpnmb_smoke(t_idx, controls_path)

    rb.assert_all_finite_json(out)
    assert out["available"] is True
    assert out["stage2_lfc_distribution"]["n_neg"] == 0
    assert out["stage2_lfc_distribution"]["n_pos"] == 2
    assert out["direction_up_unfiltered"]["n_candidates_eligible"] == 2
    assert out["direction_down_unfiltered"]["n_candidates_eligible"] == 0
    assert out["direction_down_guardrailed"]["n_candidates_eligible"] == 0
    assert out["controls_basal_audit"]["positive_cell_indices"] == [6, 8]
    assert out["controls_basal_audit"]["n_positive_in_index_control_cells"] == 0


def test_stage2_spearman_anti_nan_on_constant_rows() -> None:
    """Vectorized Stage 2 Spearman returns 0.0 (never NaN) for constant query or candidate rows."""
    z = np.array(
        [
            [1.0, 2.0, -1.0, -2.0],
            [0.0, 0.0, 0.0, 0.0],  # constant candidate -> rank variance 0
            [5.0, 5.0, 5.0, 5.0],  # constant non-zero -> rank variance 0
            [-1.0, -2.0, 1.0, 2.0],  # exact inverse of row 0 -> rho = -1.0
        ],
        dtype=np.float64,
    )
    cols = np.array([0, 1, 2, 3], dtype=np.int64)
    supports = [(cols, z[i]) for i in range(4)]
    rho = rb.compute_stage2_spearman_all_vs_all(z, supports)
    assert bool(np.all(np.isfinite(rho)))
    assert rho[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert rho[0, 3] == pytest.approx(-1.0, abs=1e-12)
    assert rho[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert rho[0, 2] == pytest.approx(0.0, abs=1e-12)
    assert np.all(rho[1] == 0.0)
    assert np.all(rho[2] == 0.0)


def test_cli_partial_and_consolidate_zero_nan_lf(
    synthetic_indices_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end CLI partial run + consolidation with mock Gate 5 summary (zero NaN, LF only)."""
    monkeypatch.setattr(rb, "DEFAULT_CONTROLS_SNAPSHOT", tmp_path / "no_controls.json")
    partial_path = tmp_path / "benchmarks_cpu_partial.json"
    rc1 = rb.main(
        [
            "--indices-root",
            str(synthetic_indices_root),
            "--index-version",
            "v0.1",
            "--only",
            "benchmark1,benchmark2,calibration",
            "--output",
            str(partial_path),
        ]
    )
    assert rc1 == 0
    assert partial_path.is_file()
    raw_bytes = partial_path.read_bytes()
    assert b"\r\n" not in raw_bytes

    partial_data = json.loads(raw_bytes.decode("utf-8"))
    rb.assert_all_finite_json(partial_data)
    assert "benchmark1_moa_self_retrieval" in partial_data
    assert "benchmark2_positive_controls" in partial_data
    assert "calibration_s3a_defaults_and_guardrails" in partial_data
    assert partial_data["provenance"]["research_use_only_notice"] == RESEARCH_USE_ONLY_NOTICE

    # Write mock Gate 5 quantization summary and test --only consolidate.
    mock_quant_path = tmp_path / "mock_gate5.json"
    rb.write_json_strict(
        mock_quant_path,
        {
            "gate": "gate5_quantization",
            "recommendation": "bf16_reference",
            "metrics": {"pds_int8": 0.91, "rbo50_int8": 0.85},
        },
    )
    consolidated_path = tmp_path / "results_v0.1.json"
    rc2 = rb.main(
        [
            "--indices-root",
            str(synthetic_indices_root),
            "--index-version",
            "v0.1",
            "--only",
            "consolidate",
            "--cpu-partial",
            str(partial_path),
            "--quant-summary",
            str(mock_quant_path),
            "--output",
            str(consolidated_path),
        ]
    )
    assert rc2 == 0
    cons_bytes = consolidated_path.read_bytes()
    assert b"\r\n" not in cons_bytes
    cons_data = json.loads(cons_bytes.decode("utf-8"))
    rb.assert_all_finite_json(cons_data)
    assert cons_data["benchmark3_quantization"]["gate"] == "gate5_quantization"
    assert any(
        lim["id"] == "biological_signal_ceiling_49pct" for lim in cons_data["limitations"]
    )
    assert cons_data["provenance"]["contexts"]["tahoe_solid"]["manifest_sha256"] is not None
    assert cons_data["provenance"]["contexts"]["k562_aligned"]["manifest_sha256"] is not None

    # Validate error guards.
    with pytest.raises(ValueError, match="Unsupported --only"):
        rb.parse_only_sections("benchmark1,invalid_section")
    with pytest.raises(ValueError, match="Non-finite"):
        rb.assert_all_finite_json({"bad": float("nan")})
    with pytest.raises(ValueError, match="Non-finite"):
        rb.assert_all_finite_json({"bad": float("inf")})


def test_consolidate_with_s3c_summary_preserves_s3b_and_embeds_s3c(
    synthetic_indices_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consolidation with --s3c-summary keeps all S3B keys intact and embeds S3C blocks."""
    monkeypatch.setattr(rb, "DEFAULT_CONTROLS_SNAPSHOT", tmp_path / "no_controls.json")
    partial_path = tmp_path / "benchmarks_cpu_partial.json"
    rc1 = rb.main(
        [
            "--indices-root",
            str(synthetic_indices_root),
            "--index-version",
            "v0.1",
            "--only",
            "benchmark1,benchmark2,calibration",
            "--output",
            str(partial_path),
        ]
    )
    assert rc1 == 0
    partial_before = json.loads(partial_path.read_text(encoding="utf-8"))
    b1_keys_before = set(partial_before["benchmark1_moa_self_retrieval"].keys())
    b2_keys_before = set(partial_before["benchmark2_positive_controls"].keys())

    mock_quant_path = tmp_path / "mock_gate5.json"
    rb.write_json_strict(
        mock_quant_path,
        {"gate": "gate5_quantization", "recommendation": "nf4_drugs_int8_crispr"},
    )
    mock_fixture_path = tmp_path / "s3c_mode_b_cohorts_v0.1.json"
    rb.write_json_strict(mock_fixture_path, {"n_cohorts": 7, "cohorts": []})
    mock_s3c_path = tmp_path / "s3c_stratification_modeb_lincs.json"
    mock_s3c_payload = {
        "schema_version": "phenocel_s3c_external_benchmarks_v0.1",
        "provenance": {"mode_b_cohorts_fixture_path": str(mock_fixture_path)},
        "block1_apriori_biological_stratification": {"block": "b1_strata", "ok": True},
        "block2_mode_a_sigcom_lincs": {"block": "mode_a_lincs", "k_shared": 1864},
        "block3_mode_b_disease_reversal": {"block": "mode_b_reversal", "n_cohorts": 7},
    }
    rb.write_json_strict(mock_s3c_path, mock_s3c_payload)

    # Verify non-mutating Python API call first.
    cons_py = rb.consolidate_benchmark_results(
        cpu_payload=partial_before,
        quant_summary={"gate": "gate5_quantization"},
        s3c_summary=mock_s3c_payload,
    )
    assert (
        "apriori_biological_stratification" not in partial_before["benchmark1_moa_self_retrieval"]
    )
    assert "external_comparison_sigcom_lincs" not in partial_before["benchmark2_positive_controls"]
    assert (
        cons_py["benchmark1_moa_self_retrieval"]["apriori_biological_stratification"]["ok"] is True
    )
    assert (
        cons_py["benchmark2_positive_controls"]["external_comparison_sigcom_lincs"]["k_shared"]
        == 1864
    )
    assert cons_py["benchmark4_mode_b_disease_reversal"]["n_cohorts"] == 7

    # Verify CLI --only consolidate --s3c-summary path.
    consolidated_path = tmp_path / "results_v0.1.json"
    rc2 = rb.main(
        [
            "--indices-root",
            str(synthetic_indices_root),
            "--index-version",
            "v0.1",
            "--only",
            "consolidate",
            "--cpu-partial",
            str(partial_path),
            "--quant-summary",
            str(mock_quant_path),
            "--s3c-summary",
            str(mock_s3c_path),
            "--output",
            str(consolidated_path),
        ]
    )
    assert rc2 == 0
    raw = consolidated_path.read_bytes()
    assert b"\r\n" not in raw
    cons = json.loads(raw.decode("utf-8"))
    rb.assert_all_finite_json(cons)

    # All original S3B keys stay intact.
    assert b1_keys_before.issubset(cons["benchmark1_moa_self_retrieval"].keys())
    assert b2_keys_before.issubset(cons["benchmark2_positive_controls"].keys())
    assert cons["benchmark3_quantization"]["gate"] == "gate5_quantization"
    assert "calibration_s3a_defaults_and_guardrails" in cons

    # All S3C keys cleanly embedded + provenance recorded.
    assert cons["benchmark1_moa_self_retrieval"]["apriori_biological_stratification"]["ok"] is True
    assert (
        cons["benchmark2_positive_controls"]["external_comparison_sigcom_lincs"]["k_shared"]
        == 1864
    )
    assert cons["benchmark4_mode_b_disease_reversal"]["n_cohorts"] == 7
    assert cons["provenance"]["s3c_external_summary_path"] is not None
    assert cons["provenance"]["s3c_mode_b_cohorts_fixture_path"] is not None

    with pytest.raises(FileNotFoundError, match="--s3c-summary"):
        rb.main(
            [
                "--only",
                "consolidate",
                "--cpu-partial",
                str(partial_path),
                "--s3c-summary",
                str(tmp_path / "does_not_exist.json"),
            ]
        )
