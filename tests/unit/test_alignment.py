"""Unit tests for ``phenocel.index.alignment`` and index package DAG invariants."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from phenocel.index import (
    CONTEXT_TARGET_UMI,
    DEFAULT_UMI_TOLERANCE,
    K562_GENE_COUNT,
    K562_NATIVE_UMI,
    MODEL_ID,
    MODEL_REVISION,
    SHARED_GENE_COUNT,
    TAHOE_GENE_COUNT,
    TAHOE_TARGET_UMI,
    ControlsDataset,
    build_gene_alignment_map,
    compute_gene_basal_stats,
    load_controls_sample,
    normalize_gene_vocab,
    rank_top_expressed_genes,
    renormalize_expression_to_umi,
    renormalize_k562_to_tahoe,
    select_control_cell_indices,
    verify_batch_source_ordinal_invariance,
    verify_source_ordinal_invariance,
)
from phenocel.inference.prompt_builder import format_top_genes

FORBIDDEN_INDEX_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel.inference",
        "phenocel.scoring",
        "phenocel.enrichment",
        "phenocel.reports",
        "phenocel.mcp",
        "torch",
        "transformers",
        "rdkit",
        "pandas",
    }
)


def _make_log1p_profile(weights: np.ndarray, total_umi: float) -> np.ndarray:
    """Create an exact log1p expression profile whose expm1 sum equals ``total_umi``."""
    weights_f64 = np.asarray(weights, dtype=np.float64)
    scaled = weights_f64 * (total_umi / weights_f64.sum())
    return np.log1p(scaled).astype(np.float32)


def test_index_package_dag_ast_forbids_disallowed_imports() -> None:
    """All files under ``src/phenocel/index/`` must strictly respect the Zero-PyTorch DAG."""
    index_dir = Path(__file__).resolve().parents[2] / "src" / "phenocel" / "index"
    py_files = sorted(index_dir.rglob("*.py"))
    assert py_files, f"No Python files found under {index_dir}"

    violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in FORBIDDEN_INDEX_IMPORTS:
                        if alias.name == forbidden or alias.name.startswith(f"{forbidden}."):
                            violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level > 0:
                    forbidden_siblings = {"inference", "scoring", "enrichment", "reports", "mcp"}
                    rel_root = module.split(".", 1)[0] if module else ""
                    if rel_root in forbidden_siblings:
                        violations.append(
                            f"{py_file.name}:{node.lineno}: relative import .{module}"
                        )
                    if not module:
                        for alias in node.names:
                            if alias.name in forbidden_siblings:
                                violations.append(
                                    f"{py_file.name}:{node.lineno}: relative import {alias.name}"
                                )
                for forbidden in FORBIDDEN_INDEX_IMPORTS:
                    if module == forbidden or module.startswith(f"{forbidden}."):
                        violations.append(f"{py_file.name}:{node.lineno}: from {module} import ...")
                if module == "phenocel":
                    for alias in node.names:
                        full = f"phenocel.{alias.name}"
                        if full in FORBIDDEN_INDEX_IMPORTS:
                            violations.append(
                                f"{py_file.name}:{node.lineno}: from phenocel import {alias.name}"
                            )

    assert not violations, f"Forbidden imports in src/phenocel/index/: {violations}"


def test_alignment_constants_match_verified_contract() -> None:
    """Verified UMI scales and gene counts match ``controls_sample.json``."""
    assert MODEL_ID == "google/cellgemma-e4b"
    assert len(MODEL_REVISION) == 40
    assert TAHOE_TARGET_UMI == 1543.0
    assert K562_NATIVE_UMI == 12142.0
    assert TAHOE_GENE_COUNT == 19720
    assert K562_GENE_COUNT == 18238
    assert SHARED_GENE_COUNT == 18127
    assert DEFAULT_UMI_TOLERANCE == 0.05
    assert CONTEXT_TARGET_UMI == {"tahoe_solid": 1543.0, "k562_aligned": 1543.0}


def test_normalize_gene_vocab_and_alignment_map() -> None:
    """Vocabulary normalization enforces uppercase uniqueness and deterministic overlap order."""
    assert normalize_gene_vocab([" bcr ", "abl1", "MYC"]) == ("BCR", "ABL1", "MYC")

    with pytest.raises(ValueError, match="non-empty"):
        normalize_gene_vocab([])
    with pytest.raises(ValueError, match="blank"):
        normalize_gene_vocab(["BCR", "   "])
    with pytest.raises(ValueError, match="single-line"):
        normalize_gene_vocab(["BCR\nABL1"])
    with pytest.raises(ValueError, match="duplicate"):
        normalize_gene_vocab(["MYC", "myc"])

    amap = build_gene_alignment_map(
        ["k562_only", "MYC", "abl1", "BCR"], ["bcr", "tahoe_only", "ABL1", "MYC"]
    )
    assert amap.n_shared == 3
    assert amap.shared_genes == ("MYC", "ABL1", "BCR")
    assert amap.src_indices.tolist() == [1, 2, 3]
    assert amap.dst_indices.tolist() == [3, 2, 0]

    with pytest.raises(ValueError, match="zero overlapping"):
        build_gene_alignment_map(["GENE_A"], ["GENE_B"])


def test_renormalize_1d_and_2d_exact_umi_and_zero_fill() -> None:
    """1D and 2D K562->Tahoe renormalization hits 1543.0 UMI and zero-fills dst \\ src."""
    k562_genes = ["K562_ONLY", "HBG2", "MYC", "HDAC1", "BCR", "ABL1", "ZERO_GENE"]
    tahoe_genes = ["EGFR", "ABL1", "BCR", "HDAC1", "MYC", "HBG2", "ZERO_GENE", "KRT7"]

    cell0 = _make_log1p_profile(
        np.array([15.0, 500.0, 220.0, 120.0, 40.0, 65.0, 0.0]), K562_NATIVE_UMI
    )
    cell1 = _make_log1p_profile(
        np.array([5.0, 400.0, 310.0, 90.0, 55.0, 55.0, 0.0]), K562_NATIVE_UMI
    )
    mat = np.stack([cell0, cell1], axis=0)

    out_1d = renormalize_k562_to_tahoe(cell0, k562_genes, tahoe_genes)
    assert out_1d.dtype == np.float32
    assert out_1d.shape == (len(tahoe_genes),)
    assert abs(float(np.expm1(out_1d.astype(np.float64)).sum()) - TAHOE_TARGET_UMI) < 1e-2
    assert out_1d[0] == np.float32(0.0)  # EGFR (tahoe-only)
    assert out_1d[7] == np.float32(0.0)  # KRT7 (tahoe-only)
    assert out_1d[6] == np.float32(0.0)  # ZERO_GENE

    amap = build_gene_alignment_map(k562_genes, tahoe_genes)
    out_2d = renormalize_k562_to_tahoe(mat, k562_genes, tahoe_genes, alignment=amap)
    assert out_2d.dtype == np.float32
    assert out_2d.shape == (2, len(tahoe_genes))
    assert np.array_equal(out_2d[0], out_1d)
    for row in out_2d:
        assert abs(float(np.expm1(row.astype(np.float64)).sum()) - TAHOE_TARGET_UMI) < 1e-2
        assert row[0] == np.float32(0.0)
        assert row[7] == np.float32(0.0)

    assert verify_source_ordinal_invariance(cell0, k562_genes, out_1d, tahoe_genes, top_k=5)
    assert verify_batch_source_ordinal_invariance(
        mat, k562_genes, out_2d, tahoe_genes, top_k=5
    ) == (2, 2)


def test_rank_top_expressed_genes_matches_prompt_builder_format_top_genes() -> None:
    """Pure-NumPy ``rank_top_expressed_genes`` matches ``format_top_genes`` 1:1 including ties."""
    genes = ["g0", "G1", "g2", "G3", "g4", "G5", "g6"]
    expr = np.array([0.0, 2.5, 1.0, 2.5, 0.0, 4.2, 1.0], dtype=np.float32)

    for k in (1, 3, 5, 10):
        expected = format_top_genes(expr, genes, k=k).split()
        observed = rank_top_expressed_genes(expr, genes, k=k)
        assert observed == expected


def test_verify_source_ordinal_invariance_detects_corruption() -> None:
    """Rank inversions or non-shared gene contamination must fail ordinal invariance."""
    src_genes = ["G1", "G2", "G3", "G4"]
    dst_genes = ["DST_ONLY", "G4", "G3", "G2", "G1"]
    src_expr = _make_log1p_profile(np.array([100.0, 50.0, 25.0, 10.0]), K562_NATIVE_UMI)
    renorm = renormalize_k562_to_tahoe(src_expr, src_genes, dst_genes)

    assert verify_source_ordinal_invariance(src_expr, src_genes, renorm, dst_genes, top_k=4)

    # Swap top two genes -> must fail.
    swapped = renorm.copy()
    swapped[4], swapped[3] = swapped[3], swapped[4]
    assert not verify_source_ordinal_invariance(src_expr, src_genes, swapped, dst_genes, top_k=4)

    # Inject signal into non-shared dst gene -> must fail.
    contaminated = renorm.copy()
    contaminated[0] = np.float32(5.0)
    assert not verify_source_ordinal_invariance(
        src_expr, src_genes, contaminated, dst_genes, top_k=4
    )


def test_renormalize_edge_cases_raise_value_error() -> None:
    """NaN, Inf, negatives, zero UMI, bad shapes, duplicate genes, and bad target_umi fail fast."""
    src_genes = ["A", "B", "C"]
    dst_genes = ["C", "B", "D"]
    valid = np.array([1.0, 2.0, 0.5], dtype=np.float32)

    with pytest.raises(ValueError, match="target_umi"):
        renormalize_expression_to_umi(valid, src_genes, dst_genes, target_umi=0.0)
    with pytest.raises(ValueError, match="target_umi"):
        renormalize_expression_to_umi(valid, src_genes, dst_genes, target_umi=-10.0)
    with pytest.raises(ValueError, match="target_umi"):
        renormalize_expression_to_umi(valid, src_genes, dst_genes, target_umi=float("nan"))
    with pytest.raises(ValueError, match="target_umi"):
        renormalize_expression_to_umi(valid, src_genes, dst_genes, target_umi=True)

    with pytest.raises(ValueError, match="finite"):
        renormalize_k562_to_tahoe(np.array([1.0, np.nan, 0.5]), src_genes, dst_genes)
    with pytest.raises(ValueError, match="finite"):
        renormalize_k562_to_tahoe(np.array([1.0, np.inf, 0.5]), src_genes, dst_genes)
    with pytest.raises(ValueError, match="non-negative"):
        renormalize_k562_to_tahoe(np.array([1.0, -0.1, 0.5]), src_genes, dst_genes)
    with pytest.raises(ValueError, match="Shared-gene UMI sum"):
        renormalize_k562_to_tahoe(np.array([5.0, 0.0, 0.0]), src_genes, dst_genes)
    with pytest.raises(ValueError, match="Shared-gene UMI sum"):
        renormalize_k562_to_tahoe(
            np.array([[1.0, 2.0, 0.5], [5.0, 0.0, 0.0]], dtype=np.float32),
            src_genes,
            dst_genes,
        )
    with pytest.raises(ValueError, match="1D or 2D"):
        renormalize_k562_to_tahoe(np.ones((1, 1, 3), dtype=np.float32), src_genes, dst_genes)
    with pytest.raises(ValueError, match="length"):
        renormalize_k562_to_tahoe(np.array([1.0, 2.0]), src_genes, dst_genes)
    with pytest.raises(ValueError, match="duplicate"):
        renormalize_k562_to_tahoe(valid, ["A", "a", "C"], dst_genes)


def test_load_controls_basal_stats_and_cell_selection(tmp_path: Path) -> None:
    """Loader validates dict & raw-list cells, UMI tolerance, basal stats, and selection."""
    genes = ["G1", "G2", "G3", "G4"]
    # 5 synthetic K562 cells with distinct numbers of expressed genes (1, 2, 3, 4, 2).
    k562_profiles = [
        _make_log1p_profile(np.array([10.0, 0.0, 0.0, 0.0]), K562_NATIVE_UMI),
        _make_log1p_profile(np.array([8.0, 2.0, 0.0, 0.0]), K562_NATIVE_UMI),
        _make_log1p_profile(np.array([5.0, 3.0, 2.0, 0.0]), K562_NATIVE_UMI),
        _make_log1p_profile(np.array([4.0, 3.0, 2.0, 1.0]), K562_NATIVE_UMI),
        _make_log1p_profile(np.array([7.0, 0.0, 3.0, 0.0]), K562_NATIVE_UMI),
    ]
    tahoe_profiles = [
        _make_log1p_profile(np.array([1.0, 2.0, 3.0, 4.0]), TAHOE_TARGET_UMI),
        _make_log1p_profile(np.array([0.0, 5.0, 5.0, 0.0]), TAHOE_TARGET_UMI),
    ]

    payload = {
        "k562": {
            "genes": genes,
            "cells": [
                {"cell_id": f"k562_c{i}", "expression": prof.tolist()}
                for i, prof in enumerate(k562_profiles)
            ],
        },
        "tahoe": {
            "genes": genes,
            "cells": [prof.tolist() for prof in tahoe_profiles],
        },
    }
    controls_path = tmp_path / "controls_sample.json"
    controls_path.write_text(json.dumps(payload), encoding="utf-8")

    k562_ds = load_controls_sample(controls_path, "k562")
    tahoe_ds = load_controls_sample(controls_path, "tahoe")

    assert isinstance(k562_ds, ControlsDataset)
    assert k562_ds.n_cells == 5 and k562_ds.n_genes == 4
    assert k562_ds.cell_ids == ("k562_c0", "k562_c1", "k562_c2", "k562_c3", "k562_c4")
    assert tahoe_ds.n_cells == 2 and tahoe_ds.cell_ids == ("tahoe_cell_0", "tahoe_cell_1")

    stats = compute_gene_basal_stats(k562_ds)
    stats_dict = stats.as_dict()
    assert stats_dict["G1"]["expressed_frac"] == pytest.approx(1.0)
    assert stats_dict["G4"]["expressed_frac"] == pytest.approx(0.2)
    assert stats.get("g4") == stats_dict["G4"]
    assert stats.get("MISSING") is None

    assert select_control_cell_indices(k562_ds, 3, strategy="head") == (0, 1, 2)
    # Ordered by (n_expressed, cell_id, idx): c0(1), c1(2), c4(2), c2(3), c3(4)
    assert select_control_cell_indices(k562_ds, 3, strategy="stratified_expressed") == (0, 4, 3)
    assert select_control_cell_indices(k562_ds, 1, strategy="stratified_expressed") == (4,)
    assert select_control_cell_indices(k562_ds, 5, strategy="stratified_expressed") == (
        0,
        1,
        4,
        2,
        3,
    )

    with pytest.raises(ValueError, match="n_cells"):
        select_control_cell_indices(k562_ds, 0)
    with pytest.raises(ValueError, match="n_cells"):
        select_control_cell_indices(k562_ds, 6)
    with pytest.raises(ValueError, match="UMI sums deviate"):
        load_controls_sample(controls_path, "k562", expected_umi=1543.0)


def test_real_cached_controls_sample_if_present() -> None:
    """When ``controls_sample.json`` is cached locally, verify 100/100 K562 cells pass."""
    from huggingface_hub import hf_hub_download

    try:
        cached = hf_hub_download(
            repo_id=MODEL_ID,
            filename="controls_sample.json",
            revision=MODEL_REVISION,
            local_files_only=True,
        )
    except Exception:
        pytest.skip("controls_sample.json not cached locally in HF hub cache")

    tahoe = load_controls_sample(cached, "tahoe")
    k562 = load_controls_sample(cached, "k562")
    assert tahoe.n_genes == TAHOE_GENE_COUNT and tahoe.n_cells == 100
    assert k562.n_genes == K562_GENE_COUNT and k562.n_cells == 100

    amap = build_gene_alignment_map(k562.genes, tahoe.genes)
    assert amap.n_shared == SHARED_GENE_COUNT

    renorm = renormalize_k562_to_tahoe(
        k562.expression_matrix, k562.genes, tahoe.genes, alignment=amap
    )
    passed, total = verify_batch_source_ordinal_invariance(
        k562.expression_matrix, k562.genes, renorm, tahoe.genes, top_k=1000, alignment=amap
    )
    assert (passed, total) == (100, 100)
