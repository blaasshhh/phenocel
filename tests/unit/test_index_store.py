"""Unit tests for ``phenocel.index.store`` (ContextIndex, lookups, A5 memoization & mmap close)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from phenocel.index import ContextIndex, IndexIntegrityError, IndexRegistry
from phenocel.scoring.types import CandidateTable, ScoringIndex


def test_context_index_loads_and_satisfies_scoring_protocols(
    mini_k562_index: ContextIndex,
    mini_tahoe_index: ContextIndex,
) -> None:
    """``ContextIndex`` and ``CandidateMetadata`` satisfy structural scoring protocols."""
    assert isinstance(mini_k562_index, ScoringIndex)
    assert isinstance(mini_k562_index.metadata, CandidateTable)
    assert isinstance(mini_tahoe_index, ScoringIndex)

    assert mini_tahoe_index.context_id == "tahoe_solid"
    assert mini_tahoe_index.n_perturbations == 16
    assert mini_tahoe_index.n_drugs == 16
    assert mini_tahoe_index.n_crispr == 0
    assert mini_tahoe_index.n_genes == 400
    assert mini_tahoe_index.stage2_lfc.dtype == np.float16
    assert isinstance(mini_tahoe_index.stage1_csc, sparse.csc_matrix)
    assert mini_tahoe_index.stage1_csc.has_sorted_indices

    assert mini_k562_index.context_id == "k562_aligned"
    assert mini_k562_index.n_perturbations == 16
    assert mini_k562_index.n_drugs == 12
    assert mini_k562_index.n_crispr == 4
    assert mini_k562_index.background_n == 15
    assert mini_k562_index.quantile_grid.dtype == np.float64
    assert mini_k562_index.quantile_grid.shape == (301,)


def test_load_via_registry_and_context_mismatch_rejected(
    synthetic_indices_root: Path,
    mini_tahoe_dir: Path,
) -> None:
    """``ContextIndex.load`` uses ``IndexRegistry`` and enforces ``expected_context_id``."""
    reg = IndexRegistry(root=synthetic_indices_root, offline=True)
    with ContextIndex.load("tahoe_solid", registry=reg, verify_sha256=True) as idx:
        assert idx.context_id == "tahoe_solid"
        assert idx.n_perturbations == 16

    with pytest.raises(IndexIntegrityError, match="Context mismatch"):
        ContextIndex.from_dir(mini_tahoe_dir, expected_context_id="k562_aligned")


def test_lazy_null_loading_and_memory_accounting(mini_k562_index: ContextIndex) -> None:
    """Null arrays load lazily per metric key and update ``memory_footprint_bytes()``."""
    fp_initial = mini_k562_index.memory_footprint_bytes()
    assert fp_initial["stage1_csc_bytes"] > 0
    assert fp_initial["stage2_mmap_file_bytes"] > 0
    assert fp_initial["in_memory_total_bytes"] < (
        fp_initial["in_memory_total_bytes"] + fp_initial["stage2_mmap_file_bytes"]
    )

    q_arr = mini_k562_index.null_quantiles("stage1_xsum_n150")
    assert q_arr.dtype == np.float32
    assert q_arr.shape == (16, 301)
    assert not q_arr.flags.writeable
    assert mini_k562_index.null_quantiles("stage1_xsum_n150") is q_arr

    prom_arr = mini_k562_index.null_promiscuity("stage1_xsum_n150")
    assert prom_arr.dtype == np.float32
    assert prom_arr.shape == (16,)
    assert mini_k562_index.null_promiscuity("stage1_xsum_n150") is prom_arr

    theta95 = mini_k562_index.null_theta95("stage1_xsum_n150")
    assert np.isfinite(theta95)
    assert mini_k562_index.null_theta95("stage1_xsum_n150") == theta95

    fp_after = mini_k562_index.memory_footprint_bytes()
    assert fp_after["null_loaded_bytes"] > fp_initial["null_loaded_bytes"]

    with pytest.raises(KeyError, match="not found"):
        mini_k562_index.null_quantiles("nonexistent_metric")


def test_stage1_row_matches_csr_and_is_memoized_a5(
    mini_k562_dir: Path,
    mini_k562_index: ContextIndex,
) -> None:
    """A5: ``stage1_row(row)`` matches CSR nonzeros exactly, is read-only, and memoized."""
    csr = sparse.load_npz(mini_k562_dir / "stage1_ranks.npz").tocsr()
    for row_idx in (0, 5, 11, 12):
        cols1, vals1 = mini_k562_index.stage1_row(row_idx)
        cols2, vals2 = mini_k562_index.stage1_row(row_idx)
        assert cols1 is cols2 and vals1 is vals2, "Second call must hit per-row memoization cache"
        assert not cols1.flags.writeable and not vals1.flags.writeable

        start, end = int(csr.indptr[row_idx]), int(csr.indptr[row_idx + 1])
        exp_cols = csr.indices[start:end].astype(np.int64)
        exp_vals = csr.data[start:end].astype(np.float64)
        nz = exp_vals != 0.0
        assert np.array_equal(cols1, exp_cols[nz])
        assert np.allclose(vals1, exp_vals[nz], atol=0.0, rtol=0.0)

    with pytest.raises(IndexError):
        mini_k562_index.stage1_row(999)
    with pytest.raises(TypeError):
        mini_k562_index.stage1_row(True)  # type: ignore[arg-type]


def test_lookups_row_of_crispr_row_and_tiered_resolve(
    mini_k562_index: ContextIndex,
    mini_tahoe_index: ContextIndex,
) -> None:
    """Lookups honor modality guards, precedence tiers, case-insensitivity, and ambiguity."""
    pid0 = mini_k562_index.metadata.perturbation_id[0]
    assert mini_k562_index.row_of(pid0) == 0
    with pytest.raises(KeyError):
        mini_k562_index.row_of("missing_pid")

    # CRISPR lookup works in k562_aligned and fails clearly in tahoe_solid.
    abl1_row = mini_k562_index.crispr_row("abl1")
    assert mini_k562_index.metadata.modality[abl1_row] == "crispr_knockdown"
    assert mini_k562_index.metadata.gene_target[abl1_row] == "ABL1"
    with pytest.raises(KeyError):
        mini_k562_index.crispr_row("UNKNOWN_GENE")
    with pytest.raises(ValueError, match="k562_aligned"):
        mini_tahoe_index.crispr_row("ABL1")

    # Tiered resolve(): perturbation_id -> name/gene_target -> benchmark_alias -> merged_synonyms.
    assert mini_k562_index.resolve(pid0.upper()) == 0
    assert mini_k562_index.resolve("DRUG-00") == 0
    assert mini_k562_index.resolve("abl1") == abl1_row
    assert mini_k562_index.resolve("aliasdrug2") == 2
    assert mini_k562_index.resolve("SYN-UNIQUE-3") == 3

    # Modality filter narrows resolution.
    assert mini_k562_index.resolve("abl1", modality="crispr_knockdown") == abl1_row
    with pytest.raises(KeyError):
        mini_k562_index.resolve("abl1", modality="small_molecule")

    # Ambiguous synonym raises ValueError.
    with pytest.raises(ValueError, match="Ambiguous"):
        mini_k562_index.resolve("shared-ambiguous-syn")

    with pytest.raises(KeyError):
        mini_k562_index.resolve("completely-unknown-compound")
    with pytest.raises(ValueError):
        mini_k562_index.resolve("   ")


def test_close_releases_mmap_for_windows_rmtree_a5(
    synthetic_indices_root: Path,
    tmp_path: Path,
) -> None:
    """A5: ``close()`` releases ``stage2_lfc`` mmap cleanly so ``shutil.rmtree`` succeeds on Win."""
    ephemeral_dir = tmp_path / "ephemeral_ctx"
    shutil.copytree(synthetic_indices_root / "v0.1" / "tahoe_solid", ephemeral_dir)

    with ContextIndex.from_dir(ephemeral_dir, expected_context_id="tahoe_solid") as idx:
        # Fault a page from stage2_lfc mmap before closing.
        _ = float(idx.stage2_lfc[0, 0])
        assert not idx.is_closed

    assert idx.is_closed
    # Calling close() a second time is idempotent.
    idx.close()
    with pytest.raises(RuntimeError, match="closed"):
        _ = idx.stage2_lfc

    # On Windows this fails with PermissionError if the mmap handle was leaked.
    shutil.rmtree(ephemeral_dir)
    assert not ephemeral_dir.exists()


def test_note3_integrity_guards_for_n_perturbations_and_null_promiscuity_bounds(
    synthetic_indices_root: Path,
    tmp_path: Path,
) -> None:
    """NOTE-3: missing/bad ``n_perturbations`` and out-of-range ``promiscuity_*`` fail cleanly."""
    # 1. Missing n_perturbations in manifest.json raises IndexIntegrityError (not KeyError).
    bad_manifest_dir = tmp_path / "bad_manifest"
    shutil.copytree(synthetic_indices_root / "v0.1" / "tahoe_solid", bad_manifest_dir)
    manifest_path = bad_manifest_dir / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest_data["n_perturbations"]
    manifest_path.write_text(
        json.dumps(manifest_data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(IndexIntegrityError, match="n_perturbations"):
        ContextIndex.from_dir(bad_manifest_dir)

    # 2. Out-of-range promiscuity array (> 1.0) in null_distributions.npz fails cleanly.
    bad_prom_dir = tmp_path / "bad_prom"
    shutil.copytree(synthetic_indices_root / "v0.1" / "tahoe_solid", bad_prom_dir)
    null_path = bad_prom_dir / "null_distributions.npz"
    with np.load(null_path) as zf:
        arrays = {k: zf[k].copy() for k in zf.files}
    arrays["promiscuity_stage1_xsum_n150"][0] = np.float32(1.25)
    np.savez_compressed(null_path, **arrays)

    # Update manifest file_sizes_bytes to match rewritten null_distributions.npz size.
    mp2 = bad_prom_dir / "manifest.json"
    md2 = json.loads(mp2.read_text(encoding="utf-8"))
    md2["file_sizes_bytes"]["null_distributions.npz"] = int(null_path.stat().st_size)
    mp2.write_text(json.dumps(md2, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    with ContextIndex.from_dir(bad_prom_dir) as idx, pytest.raises(
        IndexIntegrityError, match=r"outside \[0, 1\]"
    ):
        idx.null_promiscuity("stage1_xsum_n150")
