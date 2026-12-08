"""Zero-GPU / Zero-UMAP unit tests for ``scripts/build_spatial_embeddings.py``."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_spatial_embeddings as bse  # noqa: E402

from phenocel.index import (  # noqa: E402
    PINNED_MANIFEST_SHA256,
    ContextIndex,
    sha256_file,
)
from phenocel.scoring import STAGE2_ZSCORE_EPS, robust_zscore  # noqa: E402

REAL_SPATIAL_DIR = REPO_ROOT / "app" / "data" / "spatial_v0.1"
REAL_TAHOE_JSON = REAL_SPATIAL_DIR / "tahoe_solid_spatial_3d.json"
REAL_K562_JSON = REAL_SPATIAL_DIR / "k562_aligned_spatial_3d.json"


def test_module_imports_without_umap() -> None:
    """Importing ``build_spatial_embeddings`` must never import ``umap`` eagerly."""
    assert "umap" not in sys.modules
    assert bse.SCHEMA_VERSION == "phenocel_spatial_3d_v1"


def test_compute_dual_features_deterministic_and_matches_exact_robust_zscore(
    mini_tahoe_index: ContextIndex,
    mini_k562_index: ContextIndex,
) -> None:
    """Dual features clamp SVD dims safely, are unit-norm, finite, and bit-exact deterministic."""
    for idx in (mini_tahoe_index, mini_k562_index):
        feats1, k1, k2 = bse.compute_dual_features(idx)
        feats2, k1_b, k2_b = bse.compute_dual_features(idx)

        assert k1 == k1_b == min(64, idx.n_perturbations - 2, idx.n_genes - 1)
        assert k2 == k2_b == min(32, idx.n_perturbations - 2, idx.n_genes - 1)
        assert feats1.shape == (idx.n_perturbations, k1 + k2)
        assert np.all(np.isfinite(feats1))
        assert np.array_equal(feats1, feats2)

        norms = np.linalg.norm(feats1, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-12)

    # Verify Stage 2 chunked Gram SVD matches full dense robust_zscore SVD to <1e-10.
    m = mini_k562_index.n_perturbations
    g = mini_k562_index.n_genes
    z_dense = np.empty((m, g), dtype=np.float64)
    for r in range(m):
        z_dense[r] = robust_zscore(
            np.asarray(mini_k562_index.stage2_lfc[r], dtype=np.float64),
            eps=STAGE2_ZSCORE_EPS,
        )
    z_norm = bse.row_l2_normalize_dense(z_dense)
    u, s, _ = np.linalg.svd(z_norm, full_matrices=False)
    k_check = 6
    expected_f2 = bse._enforce_deterministic_sign(u[:, :k_check]) * s[:k_check][None, :]
    chunked_f2 = bse._stage2_svd_scores(mini_k562_index, k_check, chunk_rows=5)
    assert np.allclose(chunked_f2, expected_f2, atol=1e-10, rtol=1e-10)


def test_apply_intra_modality_centering_aligns_shifted_modalities() -> None:
    """Intra-modality centering removes a constant inter-modality offset and re-L2-normalizes."""
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 0.25, size=(12, 16))
    shift = np.zeros(16, dtype=np.float64)
    shift[0] = 4.0
    raw = np.vstack([base, base + shift])
    raw_norm = bse.row_l2_normalize_dense(raw)
    modalities = ["small_molecule"] * 12 + ["crispr_knockdown"] * 12

    centered = bse.apply_intra_modality_centering(raw_norm, modalities)
    assert centered.shape == raw_norm.shape
    assert np.all(np.isfinite(centered))
    assert np.allclose(np.linalg.norm(centered, axis=1), 1.0, atol=1e-12)

    raw_dist = float(np.linalg.norm(raw_norm[:12].mean(axis=0) - raw_norm[12:].mean(axis=0)))
    cen_dist = float(np.linalg.norm(centered[:12].mean(axis=0) - centered[12:].mean(axis=0)))
    assert cen_dist < raw_dist * 0.25


def test_canonicalize_coords_3d_invariants_and_soft_clip() -> None:
    """Canonicalization bounds coordinates in [-1.15, 1.15], aligns axes, and removes -0.0."""
    rng = np.random.default_rng(123)
    raw = rng.normal(loc=[5.0, -3.0, 12.0], scale=[4.0, 2.0, 1.0], size=(200, 3))
    # Inject extreme outliers that must be soft-clipped strictly inside [-1.15, 1.15].
    raw[0] = np.array([150.0, -200.0, 80.0])
    raw[1] = np.array([-180.0, 140.0, -90.0])

    c1 = bse.canonicalize_coords_3d(raw)
    # Translation, uniform positive scaling, and signed axis permutation are exact invariants
    # of coordinate-median centering + SVD principal-axis alignment + P98 scaling.
    c_trans = bse.canonicalize_coords_3d(raw + np.array([10.0, 20.0, -30.0]))
    c_scale = bse.canonicalize_coords_3d(raw * 3.75)
    c_perm_flip = bse.canonicalize_coords_3d(raw[:, [2, 0, 1]] * np.array([-1.0, 1.0, -1.0]))

    assert c1.shape == (200, 3)
    assert np.all(np.isfinite(c1))
    assert float(np.max(np.abs(c1))) <= 1.15
    assert np.allclose(c1, c_trans, atol=1e-4)
    assert np.allclose(c1, c_scale, atol=1e-4)
    assert np.allclose(c1, c_perm_flip, atol=1e-4)
    # Verify no -0.0 survived.
    assert not any(math.copysign(1.0, float(v)) < 0.0 and float(v) == 0.0 for v in c1.ravel())

    with pytest.raises(ValueError, match="finite"):
        bad = raw.copy()
        bad[5, 1] = np.nan
        bse.canonicalize_coords_3d(bad)


def test_assign_moa_group_taxonomy_and_priority() -> None:
    """Macro-class assignment respects modality override and anti-infective priority."""
    assert (
        bse.assign_moa_group("crispr_knockdown", "Bcr-Abl kinase inhibitor")
        == "crispr_knockdown"
    )
    assert (
        bse.assign_moa_group("small_molecule", "bacterial DNA gyrase inhibitor")
        == "anti_infective"
    )
    assert bse.assign_moa_group("small_molecule", "HIV protease inhibitor") == "anti_infective"
    assert bse.assign_moa_group("small_molecule", "HDAC inhibitor") == "epigenetic_chromatin"
    assert bse.assign_moa_group("small_molecule", "proteasome inhibitor") == "proteasome_stress"
    assert bse.assign_moa_group("small_molecule", "topoisomerase inhibitor") == "cell_cycle_dna"
    assert bse.assign_moa_group("small_molecule", "Bcr-Abl kinase inhibitor") == "kinase_signaling"
    assert (
        bse.assign_moa_group("small_molecule", "glucocorticoid receptor agonist")
        == "nuclear_receptor_hormone"
    )
    assert (
        bse.assign_moa_group("small_molecule", "calcium channel blocker")
        == "ion_channel_transporter"
    )
    assert (
        bse.assign_moa_group("small_molecule", "adrenergic receptor antagonist")
        == "gpcr_neuro_cardio"
    )
    assert bse.assign_moa_group("small_molecule", "cyclooxygenase inhibitor") == "metabolic_immune"
    assert bse.assign_moa_group("small_molecule", None) == "other_or_unannotated"
    assert bse.assign_moa_group("small_molecule", "   ") == "other_or_unannotated"


def test_svd3d_fallback_cli_roundtrip_and_determinism(
    synthetic_indices_root: Path,
    mini_tahoe_index: ContextIndex,
    mini_k562_index: ContextIndex,
    tmp_path: Path,
) -> None:
    """SVD-3D fallback and CLI produce deterministic, LF-only, schema-exact JSON."""
    fb = bse.compute_svd3d_fallback(mini_tahoe_index, seed=42)
    assert fb["schema_version"] == "phenocel_spatial_3d_v1"
    assert fb["algorithm"] == "dual_svd_3d"
    assert fb["context_id"] == "tahoe_solid"
    assert fb["n_points"] == mini_tahoe_index.n_perturbations
    assert fb["params"]["umap_version"] is None
    assert fb["quality_metrics"]["crispr_drug_mixing_knn15"] is None
    assert fb["quality_metrics"]["k562_b2_median_spatial_rank"] is None
    assert fb["quality_metrics"]["raw_vs_centered_audit"] is None

    out_dir_a = tmp_path / "run_a"
    out_dir_b = tmp_path / "run_b"
    v01_root = synthetic_indices_root / "v0.1"

    rc_a = bse.main(
        [
            "--indices-root",
            str(v01_root),
            "--output-dir",
            str(out_dir_a),
            "--contexts",
            "tahoe_solid,k562_aligned",
            "--method",
            "svd3d",
            "--seed",
            "42",
        ]
    )
    rc_b = bse.main(
        [
            "--indices-root",
            str(v01_root),
            "--output-dir",
            str(out_dir_b),
            "--contexts",
            "tahoe_solid,k562_aligned",
            "--method",
            "svd3d",
            "--seed",
            "42",
        ]
    )
    assert rc_a == 0 and rc_b == 0

    for ctx_id, idx in (("tahoe_solid", mini_tahoe_index), ("k562_aligned", mini_k562_index)):
        path_a = out_dir_a / f"{ctx_id}_spatial_3d.json"
        path_b = out_dir_b / f"{ctx_id}_spatial_3d.json"
        raw_a = path_a.read_bytes()
        raw_b = path_b.read_bytes()
        assert raw_a == raw_b, "Two identical runs must produce bit-identical JSON"
        assert b"\r\n" not in raw_a, "Spatial JSON must use pure LF line endings"

        data = json.loads(raw_a.decode("utf-8"))
        assert data["source_manifest_sha256"] == sha256_file(v01_root / ctx_id / "manifest.json")
        assert len(data["perturbation_ids"]) == idx.n_perturbations
        assert len(data["x"]) == idx.n_perturbations
        assert len(data["y"]) == idx.n_perturbations
        assert len(data["z"]) == idx.n_perturbations
        assert len(data["moa_group"]) == idx.n_perturbations
        assert set(data["moa_group"]).issubset(set(bse.VALID_MOA_GROUPS))
        for axis in ("x", "y", "z"):
            vals = data[axis]
            assert all(math.isfinite(v) and -1.15 <= v <= 1.15 for v in vals)


def test_a4_audit_triggers_and_records_raw_vs_centered_when_mixing_low(
    mini_k562_index: ContextIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When raw CRISPR-drug mixing < 0.05, A4 audit runs intra-modality centering and logs both."""
    # Force low mixing on raw features by creating a large modality offset in compute_dual_features.
    rng = np.random.default_rng(99)
    m = mini_k562_index.n_perturbations
    base = rng.normal(0.0, 0.05, size=(m, 12))
    is_crispr = np.asarray([mod == "crispr_knockdown" for mod in mini_k562_index.metadata.modality])
    raw_feats = base.copy()
    raw_feats[is_crispr, 0] += 5.0
    raw_feats[~is_crispr, 0] -= 5.0
    raw_feats = bse.row_l2_normalize_dense(raw_feats)

    monkeypatch.setattr(
        bse,
        "compute_dual_features",
        lambda *_args, **_kwargs: (raw_feats, 8, 4),
    )
    # On 16 points (12 drugs, 4 crispr), with k_neighbors=3 the 4 separated CRISPR points
    # have 0.0 drug neighbors (< 0.05), triggering the A4 audit cleanly.
    orig_qm = bse.compute_quality_metrics
    monkeypatch.setattr(
        bse,
        "compute_quality_metrics",
        lambda coords, idx: orig_qm(coords, idx, k_neighbors=3),
    )

    payload = bse.build_spatial_payload(mini_k562_index, method="svd3d", seed=42)
    audit = payload["quality_metrics"]["raw_vs_centered_audit"]
    assert audit is not None
    assert audit["raw"]["crispr_drug_mixing_knn15"] == 0.0
    assert audit["intra_modality_centered"]["crispr_drug_mixing_knn15"] > 0.0
    assert audit["selected"] in ("none", "intra_modality_centered")
    assert payload["params"]["modality_centering"] == audit["selected"]


@pytest.mark.skipif(
    not (REAL_TAHOE_JSON.is_file() and REAL_K562_JSON.is_file()),
    reason="Precomputed v0.1 spatial JSON artifacts not present under app/data/spatial_v0.1",
)
@pytest.mark.parametrize(
    ("context_id", "json_path", "expected_points"),
    [
        ("tahoe_solid", REAL_TAHOE_JSON, 2763),
        ("k562_aligned", REAL_K562_JSON, 3191),
    ],
)
def test_real_v01_spatial_artifacts_integrity_and_quality(
    context_id: str,
    json_path: Path,
    expected_points: int,
) -> None:
    """Validate precomputed production v0.1 spatial JSON schema, SHA-256 provenance, and quality."""
    raw_bytes = json_path.read_bytes()
    assert b"\r\n" not in raw_bytes, f"{json_path.name} must use pure LF line endings"
    assert 50_000 <= len(raw_bytes) <= 450_000, f"Unexpected size: {len(raw_bytes)} bytes"

    text = raw_bytes.decode("utf-8")
    assert "C:\\Users" not in text and "/Users/" not in text, "Must not leak local user paths"
    assert "NaN" not in text and "Infinity" not in text

    data = json.loads(text)
    assert data["schema_version"] == "phenocel_spatial_3d_v1"
    assert data["context_id"] == context_id
    assert data["index_version"] == "v0.1"
    assert data["source_manifest_sha256"] == PINNED_MANIFEST_SHA256["v0.1"][context_id]
    assert data["algorithm"] == "dual_svd_umap_3d"
    assert data["n_points"] == expected_points

    for field in ("perturbation_ids", "x", "y", "z", "moa_group"):
        assert len(data[field]) == expected_points
    assert len(set(data["perturbation_ids"])) == expected_points
    assert set(data["moa_group"]).issubset(set(bse.VALID_MOA_GROUPS))

    for axis in ("x", "y", "z"):
        vals = data[axis]
        assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)
        assert all(-1.15 <= float(v) <= 1.15 for v in vals)

    qm = data["quality_metrics"]
    assert qm["knn15_same_moa_hit_rate"] > qm["random_moa_baseline"] > 0.0
    assert qm["moa_enrichment_fold"] > 1.5

    if context_id == "tahoe_solid":
        assert data["params"]["modality_centering"] == "none"
        assert qm["crispr_drug_mixing_knn15"] is None
        assert qm["k562_b2_median_spatial_rank"] is None
        assert qm["raw_vs_centered_audit"] is None
    else:
        assert data["params"]["modality_centering"] in ("none", "intra_modality_centered")
        assert qm["crispr_drug_mixing_knn15"] is not None
        assert 0.0 <= float(qm["crispr_drug_mixing_knn15"]) <= 1.0
        assert qm["k562_b2_median_spatial_rank"] is not None
        assert 1.0 <= float(qm["k562_b2_median_spatial_rank"]) <= 2763.0
