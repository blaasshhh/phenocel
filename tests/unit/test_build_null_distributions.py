"""Unit tests for ``scripts/build_null_distributions.py`` (Zero-GPU / Zero-Modal)."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_null_distributions as bnd  # noqa: E402
import smoke_test_modal as stm  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _create_mini_context(
    ctx_dir: Path,
    *,
    context_id: str,
    n_drugs: int,
    n_crispr: int,
    n_genes: int = 40,
    include_placeholder_derived: bool = True,
    seed: int = 123,
) -> dict[str, Any]:
    """Create a synthetic context directory matching the S2B 5-file artifact layout."""
    rng = np.random.default_rng(seed)
    ctx_dir.mkdir(parents=True, exist_ok=True)
    m = n_drugs + n_crispr

    # Ensure all 10 Szalai panel genes are present in gene_vocab.
    szalai_genes = list(bnd.SZALAI_STRESS_UP) + list(bnd.SZALAI_PROLIF_DOWN)
    extra_genes = [f"GENE{i:04d}" for i in range(n_genes - len(szalai_genes))]
    gene_vocab = sorted(szalai_genes + extra_genes)
    g = len(gene_vocab)

    # Stage 1 sparse reciprocal-rank-like weights (asymmetric sparsity per row).
    stage1_dense = np.zeros((m, g), dtype=np.float32)
    for row in range(m):
        k_nz = int(rng.integers(max(6, g // 5), max(8, g // 2)))
        cols = rng.choice(g, size=k_nz, replace=False)
        vals = rng.uniform(-1.0, 1.0, size=k_nz).astype(np.float32)
        vals[vals == 0.0] = 0.25
        stage1_dense[row, cols] = vals
    # Make one CRISPRi row strongly cytotoxic (if present) for sanity checks.
    gene_to_col = {gene: idx for idx, gene in enumerate(gene_vocab)}
    if n_crispr > 0:
        tox_row = n_drugs
        stage1_dense[tox_row, :] = 0.0
        for gene in bnd.SZALAI_STRESS_UP:
            stage1_dense[tox_row, gene_to_col[gene]] = 1.0
        for gene in bnd.SZALAI_PROLIF_DOWN:
            stage1_dense[tox_row, gene_to_col[gene]] = -1.0

    stage1_csr = sparse.csr_matrix(stage1_dense)
    sparse.save_npz(ctx_dir / "stage1_ranks.npz", stage1_csr)

    # Stage 2 persisted float16 LFCs.
    stage2_f16 = rng.normal(loc=0.0, scale=0.8, size=(m, g)).astype(np.float16)
    np.save(ctx_dir / "stage2_lfc.npy", stage2_f16)

    # Metadata Parquet (either full placeholder schema or minimal schema).
    modalities = ["small_molecule"] * n_drugs + ["crispr_knockdown"] * n_crispr
    pert_ids = [f"drug_{i:04d}" for i in range(n_drugs)] + [
        f"crispr_G{i:03d}" for i in range(n_crispr)
    ]
    names = [f"Drug-{i}" for i in range(n_drugs)] + [f"GENE_KD_{i}" for i in range(n_crispr)]
    columns: list[tuple[pa.Field, Any]] = [
        (pa.field("row_index", pa.int32(), nullable=False), list(range(m))),
        (pa.field("perturbation_id", pa.string(), nullable=False), pert_ids),
        (pa.field("name", pa.string(), nullable=False), names),
        (pa.field("modality", pa.string(), nullable=False), modalities),
        (pa.field("context_id", pa.string(), nullable=False), [context_id] * m),
        (
            pa.field("decoder_used", pa.string(), nullable=False),
            ["tahoe"] * n_drugs + ["k562"] * n_crispr,
        ),
        (
            pa.field("concentration_um", pa.float32(), nullable=True),
            [0.5] * n_drugs + [None] * n_crispr,
        ),
    ]
    if include_placeholder_derived:
        columns.extend(
            [
                (pa.field("promiscuity_score", pa.float32(), nullable=False), [0.0] * m),
                (pa.field("viability_stress_score", pa.float32(), nullable=False), [0.0] * m),
                (pa.field("viability_stress_raw_cosine", pa.float32(), nullable=False), [0.0] * m),
                (
                    pa.field("stress_genes_triggered", pa.list_(pa.string()), nullable=False),
                    [[] for _ in range(m)],
                ),
                (pa.field("l2_offtarget_norm", pa.float32(), nullable=False), [0.0] * m),
                (pa.field("stage2_l2_norm", pa.float32(), nullable=False), [0.0] * m),
            ]
        )
    schema = pa.schema([field for field, _ in columns])
    arrays = [pa.array(vals, type=field.type) for field, vals in columns]
    table = pa.Table.from_arrays(arrays, schema=schema)
    pq.write_table(table, ctx_dir / "metadata.parquet", compression="zstd", store_schema=True)

    manifest = {
        "index_version": "v0.1",
        "context_id": context_id,
        "model_id": "google/cellgemma-e4b",
        "n_perturbations": m,
        "n_drugs": n_drugs,
        "n_crispr": n_crispr,
        "n_genes": g,
        "gene_vocab": gene_vocab,
    }
    (ctx_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "gene_vocab": gene_vocab,
        "stage1_csr": stage1_csr,
        "stage2_f16": stage2_f16,
        "modalities": modalities,
    }


# ---------------------------------------------------------------------------
# 1. Quantile grid contract (BLOCKING #2)
# ---------------------------------------------------------------------------


def test_quantile_grid_exact_shape_dtype_and_steps() -> None:
    grid = bnd.build_quantile_grid()
    assert grid.shape == (301,)
    assert grid.dtype == np.float32
    assert float(grid[0]) == 0.0
    assert float(grid[-1]) == 1.0
    assert bool(np.all(np.isfinite(grid)))
    assert bool(np.all(np.diff(grid) > 0.0))

    # Segment 1: [0.00, 0.90), 90 points, step 0.01 (indices 0..89, transition 89->90 is 0.89->0.90)
    diffs_seg1 = np.diff(grid[:91].astype(np.float64))
    assert np.allclose(diffs_seg1, 0.01, atol=1e-6)
    assert np.isclose(float(grid[90]), 0.90, atol=1e-6)

    # Segment 2: [0.90, 0.95), 50 points, step 0.001 (indices 90..139, transition 139->140 is 0.95)
    diffs_seg2 = np.diff(grid[90:141].astype(np.float64))
    assert np.allclose(diffs_seg2, 0.001, atol=1e-6)
    assert np.isclose(float(grid[140]), 0.95, atol=1e-6)

    # Segment 3: [0.95, 1.00], 161 points, step 0.0003125 (indices 140..300)
    diffs_seg3 = np.diff(grid[140:].astype(np.float64))
    assert np.allclose(diffs_seg3, 0.0003125, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Directed XSum / XCos asymmetry and exact parity with scalar oracle
# ---------------------------------------------------------------------------


def test_stage1_xsum_xcos_directed_asymmetry_and_scalar_parity() -> None:
    rng = np.random.default_rng(42)
    m, g, top_n = 12, 50, 8
    genes = [f"G{i:03d}" for i in range(g)]

    dense = np.zeros((m, g), dtype=np.float32)
    for r in range(m - 1):
        # Deliberately vary sparsity and magnitude across rows to force asymmetry.
        nnz = int(rng.integers(6, 30))
        cols = rng.choice(g, size=nnz, replace=False)
        vals = rng.normal(0.0, 0.5 + 0.2 * r, size=nnz).astype(np.float32)
        vals[vals == 0.0] = 0.1
        dense[r, cols] = vals
    # Include an all-zero row (last row) to test empty support edge case.
    dense[m - 1, :] = 0.0

    # Inject an explicit tie in row 0 to verify deterministic ascending-column tie-break.
    dense[0, :4] = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)

    csr = sparse.csr_matrix(dense)
    s_xsum, s_xcos = bnd.compute_all_vs_all_xsum_xcos_stage1(csr, top_n=top_n, block_size=4)

    assert s_xsum.shape == (m, m) and s_xsum.dtype == np.float32
    assert s_xcos.shape == (m, m) and s_xcos.dtype == np.float32
    assert bool(np.all(np.isfinite(s_xsum))) and bool(np.all(np.isfinite(s_xcos)))

    # Directed asymmetry: XSum and XCos MUST NOT be symmetric!
    assert not np.allclose(s_xsum, s_xsum.T, atol=1e-4)
    assert not np.allclose(s_xcos, s_xcos.T, atol=1e-4)

    # Empty query row -> exact 0.0 across all references.
    assert np.all(s_xsum[m - 1, :] == 0.0)
    assert np.all(s_xcos[m - 1, :] == 0.0)

    # 1:1 parity against reference scalar compute_xsum / compute_xcos in smoke_test_modal.py.
    row_maps = [
        {genes[c]: float(dense[r, c]) for c in range(g) if dense[r, c] != 0.0}
        for r in range(m)
    ]
    for j in range(m):
        for k in range(m):
            ref_xsum = stm.compute_xsum(row_maps[j], row_maps[k], top_n=top_n)
            ref_xcos = stm.compute_xcos(row_maps[j], row_maps[k], top_n=top_n)
            assert float(s_xsum[j, k]) == pytest.approx(ref_xsum, abs=1e-4, rel=1e-5)
            assert float(s_xcos[j, k]) == pytest.approx(ref_xcos, abs=1e-5, rel=1e-5)


def test_stage2_xsum_xcos_directed_asymmetry_and_scalar_parity() -> None:
    rng = np.random.default_rng(99)
    m, g, top_n = 10, 60, 12
    genes = [f"G{i:03d}" for i in range(g)]

    lfc_f16 = rng.normal(0.0, 0.7, size=(m, g)).astype(np.float16)
    # Make row 0 zero-inflated (>60% zeros) and row 1 constant to exercise fallback paths.
    lfc_f16[0, :40] = np.float16(0.0)
    lfc_f16[1, :] = np.float16(0.25)

    s_xsum, s_xcos = bnd.compute_all_vs_all_xsum_xcos_stage2(
        lfc_f16, top_n=top_n, eps_zscore=1e-8, block_size=3
    )

    assert s_xsum.shape == (m, m) and s_xsum.dtype == np.float32
    assert s_xcos.shape == (m, m) and s_xcos.dtype == np.float32
    assert bool(np.all(np.isfinite(s_xsum))) and bool(np.all(np.isfinite(s_xcos)))
    assert not np.allclose(s_xsum, s_xsum.T, atol=1e-3)
    assert not np.allclose(s_xcos, s_xcos.T, atol=1e-4)

    # Constant query row -> robust_zscore == zeros -> empty support -> 0.0 score.
    assert np.all(s_xsum[1, :] == 0.0)
    assert np.all(s_xcos[1, :] == 0.0)

    # Exact parity against scalar reference on float16 promoted to float64.
    z_maps = []
    for r in range(m):
        z = stm.robust_zscore(lfc_f16[r].astype(np.float64), eps=1e-8)
        z_maps.append({genes[c]: float(z[c]) for c in range(g)})

    for j in range(m):
        for k in range(m):
            ref_xsum = stm.compute_xsum(z_maps[j], z_maps[k], top_n=top_n)
            ref_xcos = stm.compute_xcos(z_maps[j], z_maps[k], top_n=top_n)
            assert float(s_xsum[j, k]) == pytest.approx(ref_xsum, abs=1e-3, rel=1e-4)
            assert float(s_xcos[j, k]) == pytest.approx(ref_xcos, abs=1e-5, rel=1e-5)


# ---------------------------------------------------------------------------
# 3. Stage 2 large XSum > 65504 stored cleanly in float32 (no float16 Inf!)
# ---------------------------------------------------------------------------


def test_stage2_large_xsum_exceeds_float16_max_without_overflow() -> None:
    m, g, top_n = 6, 2000, 150
    lfc_f16 = np.zeros((m, g), dtype=np.float16)
    # Background tiny values across 1,800 genes so MAD is tiny (~1e-3), plus 150 huge
    # positive spikes and 50 huge negative spikes -> z-scores ~ 1000+ -> XSum > 65,504.
    for r in range(m):
        # 1,800 tiny varied background genes (half -0.001, half +0.001) -> MAD = 0.001 > 0
        lfc_f16[r, 200:1100] = np.float16(-0.001)
        lfc_f16[r, 1100:2000] = np.float16(0.001)
        lfc_f16[r, :150] = np.float16(5.0 + 0.1 * r)
        lfc_f16[r, 150:200] = np.float16(-5.0 - 0.1 * r)

    s_xsum, s_xcos = bnd.compute_all_vs_all_xsum_xcos_stage2(lfc_f16, top_n=top_n, eps_zscore=1e-8)
    grid = bnd.build_quantile_grid()
    summary = bnd.summarize_off_diagonal_null(s_xsum, grid)

    assert s_xsum.dtype == np.float32
    assert summary["q_matrix"].dtype == np.float32
    assert bool(np.all(np.isfinite(s_xsum)))
    assert bool(np.all(np.isfinite(s_xcos)))
    assert bool(np.all(np.isfinite(summary["q_matrix"])))
    assert bool(np.isfinite(summary["theta95"]))
    # Confirm values genuinely exceeded float16 max (65,504) without overflowing to Inf!
    assert float(np.max(summary["q_matrix"])) > 65_504.0
    assert float(summary["theta95"]) > 65_504.0


# ---------------------------------------------------------------------------
# 4. compute_tau_from_quantiles & M=600 tail accuracy
# ---------------------------------------------------------------------------


def test_compute_tau_from_quantiles_invariants_and_tail_accuracy() -> None:
    grid = bnd.build_quantile_grid()
    q_simple = np.linspace(0.0, 10.0, grid.size, dtype=np.float32)

    # Exact 0.0 when raw_score == 0.0.
    assert bnd.compute_tau_from_quantiles(0.0, q_simple, grid) == 0.0

    # Sign reversal symmetry and strict [-100, +100] bounds.
    for val in (1e-6, 0.5, 5.0, 9.75, 10.0, 1e9):
        tau_pos = bnd.compute_tau_from_quantiles(val, q_simple, grid)
        tau_neg = bnd.compute_tau_from_quantiles(-val, q_simple, grid)
        assert -100.0 <= tau_neg <= 0.0 <= tau_pos <= 100.0
        assert tau_neg == pytest.approx(-tau_pos, abs=1e-12)
    assert bnd.compute_tau_from_quantiles(1e9, q_simple, grid) == 100.0
    assert bnd.compute_tau_from_quantiles(-1e9, q_simple, grid) == -100.0

    # Ties handling via side="left": plateau at 1.0 across indices [10..20] -> tau = 100 * grid[10].
    q_tied = q_simple.copy()
    q_tied[10:21] = np.float32(1.0)
    q_tied[:10] = np.linspace(0.0, 0.9, 10, dtype=np.float32)
    q_tied[21:] = np.linspace(1.1, 10.0, grid.size - 21, dtype=np.float32)
    assert bnd.compute_tau_from_quantiles(1.0, q_tied, grid) == pytest.approx(
        100.0 * float(grid[10]), abs=1e-5
    )

    # Reject NaN / Inf inputs.
    with pytest.raises(ValueError, match="finite"):
        bnd.compute_tau_from_quantiles(float("nan"), q_simple, grid)

    # Synthetic M=600 null matrix: verify tail accuracy |delta_tau| < 0.08 for |tau| >= 90!
    rng = np.random.default_rng(2026)
    m = 600
    synth_scores = rng.standard_normal(size=(m, m)).astype(np.float32)
    res = bnd.summarize_off_diagonal_null(synth_scores, grid, sample_cols=64)
    audit = res["tau_audit"]

    assert audit["n_cols_audited"] == 64
    assert audit["max_abs_delta_tau_tail90"] < 0.08
    assert audit["mean_abs_delta_tau_tail90"] < 0.02
    assert audit["max_abs_delta_tau_tail95"] < 0.08
    assert audit["max_abs_delta_tau_overall"] < 1.0


# ---------------------------------------------------------------------------
# 5. robust_zscore fallback hierarchy parity (< 1e-12 vs smoke_test_modal.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "vec"),
    [
        ("normal_mad_gt_0", np.array([-2.5, -1.0, 0.0, 0.5, 1.2, 3.4, 5.1], dtype=np.float64)),
        (
            "zero_inflated_nz_mad",
            np.array([0.0] * 12 + [-3.0, -1.0, 0.5, 2.0, 4.5, 7.0], dtype=np.float64),
        ),
        (
            "tied_nonzero_nz_iqr",
            np.array([0.0] * 20 + [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 5.0, 8.0], dtype=np.float64),
        ),
        (
            "mostly_tied_nz_std",
            np.array([0.0] * 30 + [2.0] * 10 + [9.0], dtype=np.float64),
        ),
        (
            "two_value_mean_abs_dev",
            np.array([0.0] * 20 + [3.5, 3.5, 3.5], dtype=np.float64),
        ),
        ("all_constant", np.full(15, 1.25, dtype=np.float64)),
    ],
)
def test_robust_zscore_fallback_hierarchy_matches_oracle(name: str, vec: np.ndarray) -> None:
    got = bnd.robust_zscore(vec, eps=1e-8)
    expected = stm.robust_zscore(vec, eps=1e-8)
    assert got.dtype == np.float64
    assert bool(np.all(np.isfinite(got)))
    assert np.allclose(got, expected, atol=1e-12, rtol=1e-12), f"Mismatch on case {name}"


# ---------------------------------------------------------------------------
# 6. Post-float16 consistency (BLOCKING #4)
# ---------------------------------------------------------------------------


def test_stage2_nulls_derived_from_persisted_float16_not_unquantized_float64(
    tmp_path: Path,
) -> None:
    # Construct a float64 matrix whose tiny sub-float16 values (~1e-7) vanish when
    # persisted as float16, drastically altering MAD/z-scores vs unquantized float64.
    m, g = 8, 50
    rng = np.random.default_rng(7)
    lfc_f64 = np.zeros((m, g), dtype=np.float64)
    for r in range(m):
        # 30 tiny entries below float16 subnormal precision (< 5e-8 -> become exact 0.0 in float16)
        lfc_f64[r, :30] = rng.uniform(1e-9, 2e-8, size=30)
        # 20 substantial entries that survive float16 quantization
        lfc_f64[r, 30:] = rng.uniform(-2.0, 2.0, size=20)

    lfc_f16 = lfc_f64.astype(np.float16)
    # Confirm float16 quantization actually changed the subnormal entries to 0.0.
    assert np.all(lfc_f16[:, :30] == 0.0)

    ctx_dir = tmp_path / "post_f16_ctx"
    _create_mini_context(ctx_dir, context_id="tahoe_solid", n_drugs=m, n_crispr=0, n_genes=g)
    np.save(ctx_dir / "stage2_lfc.npy", lfc_f16)

    bnd.build_null_distributions_for_context(ctx_dir, top_ns=(10,), eps=1e-8)

    with np.load(ctx_dir / "null_distributions.npz") as npz:
        q_persisted = npz["q_stage2_xsum_n10"].copy()

    # Compute directly from persisted float16 promoted to float64 -> MUST match exactly.
    s2_from_f16, _ = bnd.compute_all_vs_all_xsum_xcos_stage2(lfc_f16, top_n=10, eps_zscore=1e-8)
    expected_from_f16 = bnd.summarize_off_diagonal_null(s2_from_f16, bnd.build_quantile_grid())[
        "q_matrix"
    ]
    assert np.allclose(q_persisted, expected_from_f16, atol=1e-6, rtol=1e-6)

    # Compare against unquantized float64 Z-scores -> MUST DIFFER because float16 zeroed <5e-8.
    z_f64 = np.vstack([bnd.robust_zscore(lfc_f64[r], eps=1e-8) for r in range(m)])
    z_f16_promoted = np.vstack(
        [bnd.robust_zscore(lfc_f16[r].astype(np.float64), eps=1e-8) for r in range(m)]
    )
    assert not np.allclose(z_f64, z_f16_promoted, atol=1e-2)

    # Also verify non-float16 stage2_lfc.npy is strictly rejected.
    np.save(ctx_dir / "stage2_lfc.npy", lfc_f64.astype(np.float32))
    with pytest.raises(ValueError, match="float16"):
        bnd.build_null_distributions_for_context(ctx_dir, top_ns=(10,), eps=1e-8)


# ---------------------------------------------------------------------------
# 7. Szalai composition-bias guardrail (BLOCKING #5)
# ---------------------------------------------------------------------------


def test_szalai_drug_anchored_standardization_immune_to_crispr_composition_bias() -> None:
    rng = np.random.default_rng(314)
    szalai_genes = list(bnd.SZALAI_STRESS_UP) + list(bnd.SZALAI_PROLIF_DOWN)
    gene_vocab = szalai_genes + [f"BG_{i:03d}" for i in range(40)]
    g = len(gene_vocab)
    gene_to_col = {gene: idx for idx, gene in enumerate(gene_vocab)}

    # 20 diverse small-molecule rows.
    n_drugs = 20
    drug_dense = rng.normal(0.0, 0.4, size=(n_drugs, g)).astype(np.float32)
    drug_csr = sparse.csr_matrix(drug_dense)
    drug_mods = ["small_molecule"] * n_drugs

    res_drugs_only = bnd.compute_szalai_guardrail(drug_csr, gene_vocab, drug_mods, eps=1e-8)

    # Verify raw_cosine matches scalar reference compute_szalai_raw_cosine (< 1e-6).
    for row in range(n_drugs):
        prof = {gene_vocab[c]: float(drug_dense[row, c]) for c in range(g)}
        ref_cos = stm.compute_szalai_raw_cosine(prof)
        assert float(res_drugs_only["viability_stress_raw_cosine"][row]) == pytest.approx(
            ref_cos, abs=1e-6
        )

    # Now append 10 extreme cytotoxic CRISPRi rows (e.g., PSMB5, essential genes).
    n_crispr = 10
    crispr_dense = np.zeros((n_crispr, g), dtype=np.float32)
    for r in range(n_crispr):
        for gene in bnd.SZALAI_STRESS_UP:
            crispr_dense[r, gene_to_col[gene]] = 1.0 + 0.1 * r
        for gene in bnd.SZALAI_PROLIF_DOWN:
            crispr_dense[r, gene_to_col[gene]] = -(1.0 + 0.1 * r)

    mixed_csr = sparse.csr_matrix(np.vstack([drug_dense, crispr_dense]))
    mixed_mods = drug_mods + ["crispr_knockdown"] * n_crispr
    res_mixed = bnd.compute_szalai_guardrail(mixed_csr, gene_vocab, mixed_mods, eps=1e-8)

    # Reference median, MAD, scale, and n_drugs MUST NOT shift at all!
    assert res_mixed["szalai_ref_modality"] == "small_molecule"
    assert res_mixed["szalai_ref_n_drugs"] == n_drugs
    assert res_mixed["szalai_ref_median"] == res_drugs_only["szalai_ref_median"]
    assert res_mixed["szalai_ref_mad"] == res_drugs_only["szalai_ref_mad"]
    assert res_mixed["szalai_ref_scale"] == res_drugs_only["szalai_ref_scale"]

    # Every drug's viability_stress_score MUST be bit-for-bit identical!
    assert np.array_equal(
        res_mixed["viability_stress_score"][:n_drugs],
        res_drugs_only["viability_stress_score"],
    )

    # Extreme cytotoxic CRISPRi rows MUST be strongly flagged on the drug Z-scale!
    for idx in range(n_drugs, n_drugs + n_crispr):
        assert float(res_mixed["viability_stress_score"][idx]) > 2.0
        assert float(res_mixed["viability_stress_raw_cosine"][idx]) == pytest.approx(1.0, abs=1e-5)
        expected_triggered = [f"+{g_up}" for g_up in bnd.SZALAI_STRESS_UP] + [
            f"-{g_dn}" for g_dn in bnd.SZALAI_PROLIF_DOWN
        ]
        assert res_mixed["stress_genes_triggered"][idx] == expected_triggered


# ---------------------------------------------------------------------------
# 8. End-to-end context build, CLI, SHA-256 verification, and zero-GPU AST check
# ---------------------------------------------------------------------------


def test_end_to_end_build_null_distributions_and_cli(tmp_path: Path) -> None:
    indices_root = tmp_path / "indices" / "v0.1"
    tahoe_dir = indices_root / "tahoe_solid"
    k562_dir = indices_root / "k562_aligned"

    tahoe_data = _create_mini_context(
        tahoe_dir,
        context_id="tahoe_solid",
        n_drugs=16,
        n_crispr=0,
        n_genes=40,
        include_placeholder_derived=False,
        seed=10,
    )
    k562_data = _create_mini_context(
        k562_dir,
        context_id="k562_aligned",
        n_drugs=14,
        n_crispr=6,
        n_genes=40,
        include_placeholder_derived=True,
        seed=20,
    )

    summary_path = tmp_path / "null_summary.json"
    exit_code = bnd.main(
        [
            "--indices-root",
            str(indices_root),
            "--top-ns",
            "100,150",
            "--summary-output",
            str(summary_path),
        ]
    )
    assert exit_code == 0
    assert summary_path.is_file()
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_payload["n_contexts"] == 2
    assert set(summary_payload["contexts"].keys()) == {"tahoe_solid", "k562_aligned"}

    # Mixed-modality diagnostic present for k562_aligned and None for drugs-only tahoe_solid.
    tahoe_ctx = summary_payload["contexts"]["tahoe_solid"]
    assert tahoe_ctx["mixed_modality_background_diagnostic"] is None
    diag = summary_payload["contexts"]["k562_aligned"]["mixed_modality_background_diagnostic"]
    assert diag is not None
    assert diag["n_drugs"] == 14
    assert diag["n_crispr"] == 6
    assert np.isfinite(diag["promiscuity_pearson_all_vs_drugs_only"])

    # Validate all 5 files, manifest SHA-256s, Parquet columns, and NPZ arrays for both contexts.
    for ctx_dir, expected_m, raw_data in (
        (tahoe_dir, 16, tahoe_data),
        (k562_dir, 20, k562_data),
    ):
        manifest = json.loads((ctx_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["null_config"]["metric_keys"] == list(bnd.NULL_METRIC_KEYS)
        assert manifest["null_config"]["quantile_grid_size"] == 301
        assert manifest["null_config"]["quantile_dtype"] == "float32"
        assert manifest["null_config"]["background_n"] == expected_m - 1
        assert manifest["stage2_zscore_contract"]["source_dtype"] == (
            "float16_persisted_promoted_to_float64"
        )
        assert manifest["szalai_panel"]["szalai_ref_modality"] == "small_molecule"

        for fname in (
            "metadata.parquet",
            "stage1_ranks.npz",
            "stage2_lfc.npy",
            "null_distributions.npz",
        ):
            fpath = ctx_dir / fname
            assert fpath.is_file()
            assert manifest["sha256_map"][fname] == _sha256_file(fpath)
            assert manifest["file_sizes_bytes"][fname] == fpath.stat().st_size

        # Validate null_distributions.npz arrays.
        with np.load(ctx_dir / "null_distributions.npz") as npz:
            assert npz["quantile_grid"].shape == (301,)
            assert npz["quantile_grid"].dtype == np.float32
            assert int(npz["background_n"]) == expected_m - 1
            assert int(npz["row_count"]) == expected_m
            for key in bnd.NULL_METRIC_KEYS:
                q_arr = npz[f"q_{key}"]
                t95 = npz[f"theta95_{key}"]
                prom = npz[f"promiscuity_{key}"]
                assert q_arr.shape == (expected_m, 301) and q_arr.dtype == np.float32
                assert bool(np.all(np.isfinite(q_arr)))
                assert bool(np.all(np.diff(q_arr, axis=1) >= 0.0))
                assert t95.dtype == np.float32 and bool(np.isfinite(t95))
                assert prom.shape == (expected_m,) and prom.dtype == np.float32
                assert bool(np.all((prom >= 0.0) & (prom <= 1.0)))

        # Validate updated metadata.parquet schema, nullability, norms, and bounds.
        table = pq.read_table(ctx_dir / "metadata.parquet")
        assert table.num_rows == expected_m
        for col in (
            "promiscuity_score",
            "viability_stress_score",
            "viability_stress_raw_cosine",
            "stress_genes_triggered",
            "l2_offtarget_norm",
            "stage2_l2_norm",
        ):
            field = table.schema.field(col)
            assert field.nullable is False

        prom_col = table["promiscuity_score"].to_numpy(zero_copy_only=False)
        assert bool(np.all(np.isfinite(prom_col)))
        assert bool(np.all((prom_col >= 0.0) & (prom_col <= 1.0)))

        l2_s1 = table["l2_offtarget_norm"].to_numpy(zero_copy_only=False)
        expected_l2_s1 = np.linalg.norm(
            raw_data["stage1_csr"].toarray().astype(np.float64), axis=1
        ).astype(np.float32)
        assert np.allclose(l2_s1, expected_l2_s1, atol=1e-5, rtol=1e-5)

        l2_s2 = table["stage2_l2_norm"].to_numpy(zero_copy_only=False)
        expected_l2_s2 = np.linalg.norm(
            raw_data["stage2_f16"].astype(np.float64), axis=1
        ).astype(np.float32)
        assert np.allclose(l2_s2, expected_l2_s2, atol=1e-4, rtol=1e-5)


def test_zero_forbidden_imports_and_lf_line_endings() -> None:
    forbidden = {"torch", "transformers", "modal", "rdkit", "pandas", "psutil"}
    script_path = SCRIPTS_DIR / "build_null_distributions.py"
    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "build_null_distributions.py must use strict LF line endings"

    tree = ast.parse(raw_bytes.decode("utf-8"), filename=str(script_path))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])

    overlap = imported_roots & forbidden
    assert not overlap, f"Forbidden imports detected in build_null_distributions.py: {overlap}"
