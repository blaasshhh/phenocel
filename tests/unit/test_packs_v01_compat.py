"""Unit and read-only integration tests for frozen v0.1 index compatibility loader."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sparse

from phenocel.ids.bridge import get_default_id_bridge
from phenocel.packs.manifest import PackLicenseError, sha256_file
from phenocel.packs.store import LoadedPack, PackStore
from phenocel.packs.v01_compat import is_v01_index_dir, load_v01_as_pack


def _create_synthetic_v01_dir(
    out_dir: Path,
    *,
    context_id: str = "k562_aligned",
    include_basal: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    genes = ["EGFR", "TP53", "BRAF", "MAP2K1"]
    m, g = 3, len(genes)

    # Row 0 & 1: small_molecule with doses; Row 2: crispr_knockdown with concentration_um=None!
    meta_table = pa.table(
        {
            "row_index": pa.array([0, 1, 2], type=pa.int32()),
            "perturbation_id": pa.array(["DRUG_001", "DRUG_002", "CRISPR_EGFR"], type=pa.string()),
            "name": pa.array(["Erlotinib", "Trametinib", "EGFR_KD"], type=pa.string()),
            "modality": pa.array(
                ["small_molecule", "small_molecule", "crispr_knockdown"], type=pa.string()
            ),
            "concentration_um": pa.array([0.5, 5.0, None], type=pa.float64()),
            "gene_target": pa.array([None, None, "EGFR"], type=pa.string()),
            "moa": pa.array(["EGFR inhibitor", "MEK inhibitor", None], type=pa.string()),
            "clinical_phase": pa.array(["Launched", "Launched", None], type=pa.string()),
            "known_targets": pa.array(
                [["EGFR"], ["MAP2K1"], ["EGFR"]], type=pa.list_(pa.string())
            ),
            "smiles_canonical": pa.array(["CCO", "CCC", None], type=pa.string()),
            "inchikey": pa.array(["IK1", "IK2", None], type=pa.string()),
            "promiscuity_score": pa.array([0.05, 0.25, 0.10], type=pa.float32()),
            "viability_stress_score": pa.array([0.2, 1.9, 0.3], type=pa.float32()),
            "l2_offtarget_norm": pa.array([1.2, 2.3, 0.9], type=pa.float32()),
            "stage2_l2_norm": pa.array([1.2, 2.3, 0.9], type=pa.float32()),
        }
    )
    pq.write_table(meta_table, out_dir / "metadata.parquet", compression="zstd")

    stage1_csr = sparse.csr_matrix(
        np.array(
            [
                [1.0, -0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.5, 0.0],
            ],
            dtype=np.float32,
        )
    )
    sparse.save_npz(out_dir / "stage1_ranks.npz", stage1_csr, compressed=True)

    stage2 = np.array(
        [
            [-1.5, 0.25, 0.0, 0.5],
            [0.1, -0.2, 0.3, -1.8],
            [-2.2, 0.0, 0.1, 0.2],
        ],
        dtype=np.float16,
    )
    np.save(out_dir / "stage2_lfc.npy", stage2)

    q_grid = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    q_s2 = np.tile(np.array([-1.0, 0.0, 1.0], dtype=np.float32), (m, 1))
    prom_s2 = np.array([0.05, 0.25, 0.10], dtype=np.float32)
    savez_fn: Any = np.savez_compressed
    savez_fn(
        out_dir / "null_distributions.npz",
        quantile_grid=q_grid,
        background_n=np.asarray(m, dtype=np.int64),
        row_count=np.asarray(m, dtype=np.int64),
        q_stage2_xsum=q_s2,
        promiscuity_stage2_xsum=prom_s2,
        theta95_stage2_xsum=np.asarray(0.95, dtype=np.float64),
    )

    if include_basal:
        np.savez_compressed(
            out_dir / "basal_expr.npz",
            basal_mean=np.array([2.0, 0.0, np.nan, 1.0], dtype=np.float16),
            basal_expressed_frac=np.array([0.7, 0.0, np.nan, 0.5], dtype=np.float16),
            basal_measured_mask=np.array([True, True, False, True], dtype=np.bool_),
        )

    data_files = (
        "metadata.parquet",
        "stage1_ranks.npz",
        "stage2_lfc.npy",
        "null_distributions.npz",
    )
    manifest = {
        "context_id": context_id,
        "index_version": "v0.1",
        "cell_lineage": "erythroleukemia (k562)",
        "concentration_um": 0.5,
        "n_perturbations": m,
        "n_genes": g,
        "gene_vocab": genes,
        "file_sizes_bytes": {f: int((out_dir / f).stat().st_size) for f in data_files},
        "sha256_map": {f: sha256_file(out_dir / f) for f in data_files},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_dir


def _snapshot_dir(root: Path) -> dict[str, tuple[str, int]]:
    snap: dict[str, tuple[str, int]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            snap[rel] = (sha256_file(p), p.stat().st_mtime_ns)
    return snap


def test_v01_compat_synthetic_license_tara_immutability_and_windows_rmtree(tmp_path: Path) -> None:
    v01_dir = _create_synthetic_v01_dir(tmp_path / "k562_v01", include_basal=False)
    assert is_v01_index_dir(v01_dir) is True
    assert is_v01_index_dir(tmp_path / "missing") is False

    before_snap = _snapshot_dir(v01_dir)

    # Ajuste #5: allow_non_commercial=False MUST raise PackLicenseError everywhere
    with pytest.raises(PackLicenseError):
        load_v01_as_pack(v01_dir, allow_non_commercial=False)
    with pytest.raises(PackLicenseError):
        LoadedPack.from_dir(v01_dir, allow_non_commercial=False)
    with PackStore() as store, pytest.raises(PackLicenseError):
        store.open_dir(v01_dir, allow_non_commercial=False)

    # Load read-only with allow_non_commercial=True + full SHA-256 verification
    with LoadedPack.from_dir(
        v01_dir,
        allow_non_commercial=True,
        verify_sha256=True,
        id_bridge=get_default_id_bridge(),
    ) as pack:
        assert pack.pack_id == "k562_aligned"
        assert pack.version == "v0.1"
        assert pack.format_version == "1.0_compat"
        assert pack.evidence_tier == "virtual_cell_gpu"
        assert pack.license_tier == "academic_nc"
        assert pack.manifest is None  # Zero fabricated v2 SHA-256 hashes!
        assert pack.raw_manifest["context_id"] == "k562_aligned"
        assert pack.layers_available == ("gene_de", "stage1_ranks")

        # CRISPRi concentration_um=None handled cleanly
        assert pack.metadata.dose_um == (0.5, 5.0, None)
        assert pack.doses_um == (0.5, 5.0)
        assert pack.metadata.n_genes_measured.tolist() == [4, 4, 4]
        assert pack.metadata.n_lines_measured.tolist() == [1, 1, 1]

        # Decoupled Szalai must remain NaN (never conflated with v0.1 combined score)
        assert np.all(np.isnan(pack.metadata.szalai_acute_stress_z))
        assert np.all(np.isnan(pack.metadata.szalai_prolif_arrest_z))
        assert math.isclose(float(pack.metadata.l2_offtarget_norm[0]), 1.2, rel_tol=1e-4)

        # IdBridge enrichment populated
        assert pack.gene_metadata.kinase_family[0] == "tyrosine"  # EGFR
        assert pack.gene_metadata.kinase_family[2] == "ser_thr"  # BRAF
        assert len(pack.gene_metadata.uniprot_ids[0]) >= 1

        # Tara: without basal_expr.npz, EVERY gene is not_measured (NEVER 0.0)
        for gene in ("EGFR", "TP53", "BRAF", "MAP2K1"):
            assert pack.gene_basal(gene) == ("not_measured", None, None)

        # Stage 1 CSC + Null arrays accessible
        assert pack.stage1_csc is not None
        cols, vals = pack.stage1_row(2)
        assert cols.tolist() == [0, 2]
        assert np.allclose(vals, [-1.0, 0.5])
        assert pack.null_quantiles("stage2_xsum").shape == (3, 3)
        assert math.isclose(pack.null_theta95("stage2_xsum"), 0.95, rel_tol=1e-6)

        summary = pack.to_summary()
        assert summary.evidence_tier == "virtual_cell_gpu"
        assert summary.license_tier == "academic_nc"

    # Zero mutations on disk!
    after_snap = _snapshot_dir(v01_dir)
    assert after_snap == before_snap

    # Windows mmap release verification
    shutil.rmtree(v01_dir)
    assert not v01_dir.exists()


def test_v01_compat_with_present_basal_expr_npz_preserves_measured_zero(tmp_path: Path) -> None:
    v01_dir = _create_synthetic_v01_dir(tmp_path / "k562_basal", include_basal=True)
    with LoadedPack.from_dir(
        v01_dir,
        allow_non_commercial=True,
        id_bridge=get_default_id_bridge(),
    ) as pack:
        assert pack.gene_basal("EGFR") == ("measured", 2.0, pytest.approx(0.7, rel=1e-2))
        assert pack.gene_basal("TP53") == ("measured", 0.0, 0.0)
        assert pack.gene_basal("BRAF") == ("not_measured", None, None)
    shutil.rmtree(v01_dir)


def test_pack_store_load_legacy_v01_end_to_end_via_registry(tmp_path: Path) -> None:
    """WARN-2: PackStore.load('tahoe_solid', allow_non_commercial=True) works via PackRegistry."""
    from phenocel.packs.registry import PackRegistry

    legacy_root = tmp_path / "legacy_indices"
    v01_dir = _create_synthetic_v01_dir(
        legacy_root / "v0.1" / "tahoe_solid",
        context_id="tahoe_solid",
        include_basal=False,
    )
    reg = PackRegistry(
        root=tmp_path / "packs_v2",
        legacy_v01_root=legacy_root,
        offline=True,
    )
    with PackStore(registry=reg, max_entries=2) as store:
        with pytest.raises(PackLicenseError, match="allow_non_commercial=True"):
            store.load("tahoe_solid", allow_non_commercial=False)

        pack = store.load("tahoe_solid", allow_non_commercial=True, verify_sha256=True)
        assert pack.pack_id == "tahoe_solid"
        assert pack.format_version == "1.0_compat"
        assert pack.evidence_tier == "virtual_cell_gpu"
        assert pack.license_tier == "academic_nc"
        assert pack.upstream_license == (
            "Apache-2.0 (google/cellgemma-e4b) + "
            "Non-Commercial/RUO (Broad Drug Repurposing Hub 20200324)"
        )
        assert pack.gene_basal("EGFR") == ("not_measured", None, None)

    shutil.rmtree(v01_dir)


@pytest.mark.parametrize(
    ("context_name", "expected_rows", "expected_genes", "expect_none_doses"),
    [
        ("tahoe_solid", 2763, 19720, False),
        ("k562_aligned", 3191, 18127, True),
    ],
)
def test_v01_compat_live_cached_indices_readonly(
    context_name: str,
    expected_rows: int,
    expected_genes: int,
    expect_none_doses: bool,
) -> None:
    v01_dir = Path(".cache/indices/v0.1") / context_name
    if not (v01_dir / "manifest.json").is_file():
        pytest.skip(f"Cached frozen v0.1 index not present at {v01_dir}")

    assert is_v01_index_dir(v01_dir) is True
    before_files = sorted(p.name for p in v01_dir.iterdir())
    before_mtimes = {p.name: p.stat().st_mtime_ns for p in v01_dir.iterdir()}

    with pytest.raises(PackLicenseError):
        LoadedPack.from_dir(v01_dir, allow_non_commercial=False)

    with LoadedPack.from_dir(v01_dir, allow_non_commercial=True, verify_sha256=False) as pack:
        assert pack.pack_id == context_name
        assert pack.format_version == "1.0_compat"
        assert pack.evidence_tier == "virtual_cell_gpu"
        assert pack.license_tier == "academic_nc"
        assert pack.n_perturbations == expected_rows
        assert pack.n_genes == expected_genes
        assert (None in pack.metadata.dose_um) is expect_none_doses
        assert pack.doses_um == (0.5,)
        assert pack.gene_basal("EGFR") == ("not_measured", None, None)
        assert np.all(np.isnan(pack.metadata.szalai_acute_stress_z))
        vals, mask = pack.gene_de_row(0)
        assert vals.shape == (expected_genes,)
        assert int(np.sum(mask)) == expected_genes

    after_files = sorted(p.name for p in v01_dir.iterdir())
    after_mtimes = {p.name: p.stat().st_mtime_ns for p in v01_dir.iterdir()}
    assert after_files == before_files
    assert after_mtimes == before_mtimes
