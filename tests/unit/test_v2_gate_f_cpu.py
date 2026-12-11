"""Unit tests for V2-Gate-F CPU mathematical operators, Tara rule, and license hygiene."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_gate_f_cpu as gf  # noqa: E402


def test_top_level_zero_heavy_deps() -> None:
    """Loading scripts/run_v2_gate_f_cpu.py must never import heavy/GPU/DuckDB packages."""
    spec = importlib.util.spec_from_file_location(
        "run_v2_gate_f_cpu_isolated", SCRIPTS_DIR / "run_v2_gate_f_cpu.py"
    )
    assert spec is not None and spec.loader is not None
    before = set(sys.modules.keys())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    added = set(sys.modules.keys()) - before
    forbidden = {"torch", "transformers", "vllm", "modal", "duckdb", "pandas", "scanpy", "anndata"}
    assert not (forbidden & added)


def test_tara_pdex_finite_and_pseudocount_never_maps_zero_zero_to_zero() -> None:
    """(0, 0) and sub-detection genes MUST stay NaN (not_measured), never 0.0."""
    fc = np.array([1.0, -np.inf, np.inf, np.nan, -2.0, 0.5], dtype=np.float64)
    tm = np.array([0.02, 0.0, 0.00001, 0.0, 0.005, 0.00005], dtype=np.float64)
    rm = np.array([0.01, 0.02, 0.0, 0.0, 0.02, 0.00004], dtype=np.float64)

    fin, pseudo = gf.compute_pdex_finite_and_pseudocount(
        fc, tm, rm, eps_line=0.001, mu_min_line=0.0002
    )
    # Index 0: both positive -> finite in both
    assert math.isclose(fin[0], 1.0, rel_tol=1e-6)
    assert math.isfinite(pseudo[0]) and pseudo[0] > 0.0
    # Index 1: target_mean=0, ref_mean=0.02 -> NaN in finite, strongly negative finite in pseudo
    assert np.isnan(fin[1])
    assert math.isfinite(pseudo[1]) and pseudo[1] < -3.0
    # Index 2: max(1e-5, 0) < mu_min=2e-4 -> NaN in BOTH (prevents 1-UMI dropout inflation!)
    assert np.isnan(fin[2]) and np.isnan(pseudo[2])
    # Index 3: (0, 0) -> strictly NaN (not_measured), NEVER 0.0
    assert np.isnan(fin[3]) and np.isnan(pseudo[3])
    # Index 5: both positive below detection gate -> finite in fin, NaN in detection-gated pseudo
    assert math.isclose(fin[5], 0.5)
    assert np.isnan(pseudo[5])


def test_tara_masked_standardization_and_scoring() -> None:
    """Masked standardization and WXSum/WXCos/Spearman strictly preserve NaN != 0.0."""
    rng = np.random.default_rng(42)
    mat = rng.standard_normal((20, 60))
    # Inject NaN and +inf (like Replogle rpe1) into row 0
    mat[0, :10] = np.nan
    mat[0, 10:15] = np.inf
    # Row 1: almost entirely unmeasured -> must fail coverage gate -> NaN score!
    mat[1, 3:] = np.nan

    z_row = gf.standardize_masked_matrix(mat, mode="row_robust_zscore", row_n_min=20)
    assert np.all(np.isnan(z_row[0, :15]))
    assert np.all(np.isfinite(z_row[0, 15:]))
    assert np.all(np.isnan(z_row[1]))

    q = np.full(60, np.nan, dtype=np.float64)
    q[15:35] = np.linspace(2.0, 0.5, 20)
    q[35:55] = np.linspace(-2.0, -0.5, 20)
    # Make row 2 match q strongly, row 3 reverse q strongly
    z_row[2, 15:55] = q[15:55]
    z_row[3, 15:55] = -q[15:55]

    res = gf.score_masked_query_against_catalog(q, z_row, top_n=25, compute_spearman=True)
    assert np.isnan(res["wxsum"][1]) and np.isnan(res["wxcos"][1]) and np.isnan(res["spearman"][1])
    assert res["n_genes_measured"][1] == 0.0
    assert res["wxsum"][2] > 0.5 and res["wxcos"][2] > 0.5 and res["spearman"][2] > 0.9
    assert res["wxsum"][3] < -0.5 and res["wxcos"][3] < -0.5 and res["spearman"][3] < -0.9


def test_multiline_consensus_trimean_and_shrinkage() -> None:
    """Consensus excludes NaN lines from n_lines_measured and shrinks small L_k."""
    # Drug 0: measured in 10 lines, strong reversal (-1.0) across all 10
    # Drug 1: measured in only 1 line (-1.0), 9 lines NaN -> shrunk by 1/(1+3)=0.25!
    # Drug 2: measured in 0 lines -> NaN (not_measured)
    scores = np.full((3, 10), np.nan, dtype=np.float64)
    scores[0, :] = -1.0
    scores[1, 0] = -1.0

    cons = gf.compute_multiline_consensus(scores, direction_sign=-1.0, shrinkage_lambda=3.0)
    assert cons["n_lines_measured"][0] == 10.0
    assert cons["n_lines_measured"][1] == 1.0
    assert cons["n_lines_measured"][2] == 0.0
    assert math.isclose(cons["consensus_score"][0], -10.0 / 13.0, rel_tol=1e-6)
    assert math.isclose(cons["consensus_score"][1], -1.0 / 4.0, rel_tol=1e-6)
    assert np.isnan(cons["consensus_score"][2])
    assert abs(cons["consensus_score"][0]) > abs(cons["consensus_score"][1])


def test_compound_disjoint_tau_and_masked_bh_fdr() -> None:
    """Q=301 Hazen tau and masked BH-FDR exclude same-compound rows and NaN candidates."""
    rng = np.random.default_rng(7)
    k_bg, m = 400, 10
    bg_abs = np.abs(rng.normal(0.0, 0.2, size=(k_bg, m)))
    bg_keys = [f"IK{i % 100}" for i in range(k_bg)]
    cand_keys = [f"IK{i}" for i in range(m)]

    q_scores = np.array([-1.5, 0.01, np.nan, 0.05, -0.02, 0.0, 0.03, -0.04, 0.02, -0.01])
    cal = gf.calibrate_empirical_tau_and_fdr(
        q_scores, bg_abs, bg_compound_keys=bg_keys, candidate_compound_keys=cand_keys
    )
    assert cal["tau"][0] < -95.0
    assert cal["p_emp"][0] < 0.01
    assert cal["fdr_bh"][0] < 0.05
    assert np.isnan(cal["tau"][2]) and np.isnan(cal["fdr_bh"][2])
    assert cal["n_bg_used"][0] == float(k_bg - 4)  # 4 same-compound rows excluded


def test_ulm_and_wmean_tara_masks_and_exact_signal() -> None:
    """Pure-NumPy ULM/WMean detects true pathway enrichment and masks under-covered pathways."""
    g = 200
    y = np.zeros(g, dtype=np.float64)
    rng = np.random.default_rng(123)
    y[:] = rng.normal(0.0, 0.3, size=g)
    y[:20] += 3.0  # Strong activation in pathway 0
    y[180:] = np.nan  # Unmeasured tail

    w = np.zeros((g, 3), dtype=np.float64)
    w[:20, 0] = 1.0  # Active pathway (20/20 measured)
    w[20:40, 1] = 1.0  # Null pathway (20/20 measured)
    w[178:200, 2] = 1.0  # Only 2/22 genes measured (< MIN_PATHWAY_GENES=5 -> must be NaN!)
    tot = np.array([20, 20, 22], dtype=np.int64)

    res = gf.compute_ulm_and_wmean(y, w, tot)
    assert res["ulm_t"][0] > 8.0 and res["ulm_fdr"][0] < 1e-6
    assert abs(res["ulm_t"][1]) < 3.0
    assert np.isnan(res["ulm_t"][2]) and np.isnan(res["wmean"][2])


def test_collectri_strict_license_audit(tmp_path: Path) -> None:
    """CollecTRI auditor separates CC-BY-4.0 permissive edges from TRRUST SA and GEREDB academic."""
    resources = {
        "ExTRI_CollecTRI": {
            "license": {"purpose": "commercial", "sharing": "free", "name": "CC BY 4.0"}
        },
        "TRRUST_CollecTRI": {
            "license": {"purpose": "commercial", "sharing": "alike", "name": "CC BY-SA 4.0"}
        },
        "GEREDB_CollecTRI": {
            "license": {"purpose": "academic", "sharing": "alike", "name": "AFL 3.0"}
        },
    }
    res_p = tmp_path / "res.json"
    res_p.write_text(json.dumps(resources), encoding="utf-8")

    tsv_p = tmp_path / "col.tsv"
    tsv_p.write_text(
        "source_genesymbol\ttarget_genesymbol\tis_stimulation\tis_inhibition\tsources\n"
        "TP53\tCDKN1A\t1\t0\tCollecTRI;ExTRI_CollecTRI\n"
        "MYC\tCDK4\t1\t0\tCollecTRI;ExTRI_CollecTRI;TRRUST_CollecTRI\n"
        "STAT3\tBCL2\t1\t0\tCollecTRI;TRRUST_CollecTRI\n"
        "FOXO3\tSOD2\t1\t0\tCollecTRI;GEREDB_CollecTRI\n",
        encoding="utf-8",
    )
    full, perm, strict, audit = gf.audit_and_parse_collectri(tsv_p, res_p)
    assert audit["n_edges_total"] == 4
    assert audit["n_edges_permissive_ccby_any_source"] == 2  # TP53->CDKN1A, MYC->CDK4
    assert audit["n_edges_zero_sa_nc_gpl_taint"] == 1  # only TP53->CDKN1A
    assert audit["n_edges_touching_cc_by_sa"] == 2
    assert audit["n_edges_academic_only"] == 1
    assert len(full) == 4 and len(perm) == 2 and len(strict) == 1


def test_viability_tail_cvar_separates_driver_tki_from_pan_cytotoxic() -> None:
    """Tail-CVaR x Bulk-Sparing distinguishes 5% driver-sensitive TKI from pan-cytotoxic."""
    # Driver TKI (e.g. osimertinib): 95% lines near 0.0, 5% EGFR-mutant lines at -3.5
    tki_vals = np.concatenate([np.zeros(190), np.full(10, -3.5)])
    # Pan-cytotoxic (e.g. bortezomib): 100% lines near -4.0
    pan_vals = np.full(200, -4.0)
    # Insufficient lines (<10) -> Tara not_measured
    missing_vals = np.array([-1.0, -0.5, np.nan])

    v_tki = gf.compute_viability_metrics(tki_vals, min_lines=10, is_prism=True)
    v_pan = gf.compute_viability_metrics(pan_vals, min_lines=10, is_prism=True)
    v_miss = gf.compute_viability_metrics(missing_vals, min_lines=10, is_prism=True)

    assert v_tki["viability_class"] == "driver_selective"
    assert v_tki["driver_selectivity"] > 2.5 and v_tki["pan_toxicity"] < 0.1
    assert v_pan["viability_class"] == "pan_cytotoxic"
    assert v_pan["pan_toxicity"] >= 3.9 and v_pan["driver_selectivity"] < 0.1
    assert v_miss["viability_status"] == "not_measured" and v_miss["pan_toxicity"] is None


def test_two_tier_ranking_preserves_full_denominator() -> None:
    """Unmeasured (NaN) positives stay in Tier 2 denominator and are never dropped."""
    scores = np.array([-3.0, -2.0, -1.0, np.nan, np.nan])
    pos = np.array([True, False, False, True, False])
    ev = gf.evaluate_two_tier_ranking(scores, pos, lower_is_better=True)
    assert ev["n_universe"] == 5
    assert ev["n_measured"] == 3
    assert ev["n_positives"] == 2
    # Positives at rank 1 and Tier-2 mid-rank (3+1+5)/2 = 4.5 -> valid finite AUROC < 1.0
    assert ev["auroc"] is not None and 0.4 < ev["auroc"] < 0.9


def test_fast_nan_trimean_axis0_exact_parity() -> None:
    """Vectorized fast_nan_trimean_axis0 matches np.nanpercentile (<1e-5) including all-NaN cols."""
    rng = np.random.default_rng(99)
    arr = rng.standard_normal((17, 25)).astype(np.float32)
    arr[rng.random(arr.shape) < 0.35] = np.nan
    arr[:, 0] = np.nan  # all-NaN column -> must stay NaN (Tara rule)
    arr[1:, 1] = np.nan  # single finite value -> exact value

    got = gf.fast_nan_trimean_axis0(arr)
    assert np.isnan(got[0])
    assert math.isclose(float(got[1]), float(arr[0, 1]), rel_tol=1e-5, abs_tol=1e-5)

    for j in range(2, arr.shape[1]):
        fin = arr[np.isfinite(arr[:, j]), j].astype(np.float64)
        if fin.size == 0:
            assert np.isnan(got[j])
        else:
            q25, q50, q75 = np.percentile(fin, [25.0, 50.0, 75.0])
            expected = 0.25 * q25 + 0.50 * q50 + 0.25 * q75
            assert math.isclose(float(got[j]), float(expected), rel_tol=1e-5, abs_tol=1e-5)


def test_compute_ulm_and_wmean_batch_sparse_parity() -> None:
    """Sparse-accelerated ULM/WMean batch matches dense per-row OLS (<1e-10) & sparse queries."""
    from scipy import sparse

    rng = np.random.default_rng(314)
    y_mat = rng.normal(0.0, 1.0, size=(4, 150))
    y_mat[0, :15] += 3.5
    y_mat[1, 120:] = np.nan
    # Sparse partial query (only 25 finite genes, like CREEDS)
    y_mat[2, :] = np.nan
    y_mat[2, :25] = rng.choice([-1.0, 1.0], size=25)
    y_mat[3, :] = 0.0  # flat profile -> 0.0 (not NaN) for valid pathways

    w = np.zeros((150, 4), dtype=np.float64)
    w[:15, 0] = 1.0
    w[10:40, 1] = rng.choice([-1.0, 1.0], size=30)
    w[115:150, 2] = 1.0  # under-covered in row 1 (only 5/35 = 14.3% < 15%)
    w[50:70, 3] = 1.0
    tot = np.array([15, 30, 35, 20], dtype=np.int64)

    batch_t, batch_w = gf.compute_ulm_and_wmean_batch(y_mat, sparse.csc_matrix(w), tot)
    for i in range(y_mat.shape[0]):
        ref = gf.compute_ulm_and_wmean(y_mat[i], w, tot)
        np.testing.assert_allclose(batch_t[i], ref["ulm_t"], rtol=1e-10, atol=1e-10, equal_nan=True)
        np.testing.assert_allclose(batch_w[i], ref["wmean"], rtol=1e-10, atol=1e-10, equal_nan=True)

    # Sparse partial query mode (min_pathway_fraction=0.0, min_genes=3) activates pathways 0 and 1
    sp_t, _sp_w = gf.compute_ulm_and_wmean_batch(
        y_mat[2:3], sparse.csc_matrix(w), tot, min_pathway_genes=3, min_pathway_fraction=0.0
    )
    assert np.isfinite(sp_t[0, 0]) and np.isfinite(sp_t[0, 1]) and np.isnan(sp_t[0, 3])
