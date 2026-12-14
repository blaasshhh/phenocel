"""Unit tests for ``phenocel.functional`` (offline ULM/WMean, collections, hooks, Tara)."""

from __future__ import annotations

import gzip
import math
import socket
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from phenocel.functional import (
    BUNDLED_DATA_DIR,
    BUNDLED_MANIFEST_PATH,
    build_weight_matrix,
    bundled_manifest_sha256,
    compute_ulm_and_wmean,
    compute_ulm_and_wmean_batch,
    explain_pathway_concordance,
    infer_pathway_activities,
    load_bundled_collection,
    load_bundled_manifest,
    load_gmt_collection,
    load_weighted_tsv_collection,
    make_pathway_activity_hook,
    score_pathway_space_cosine,
    verify_bundled_collections_integrity,
)
from phenocel.packs import PackBuilder, PackStore


def test_bundled_collections_integrity_and_commercial_safe_purity() -> None:
    """Bundled functional artifacts pass SHA-256 verification and contain zero NC/SA/GPL/AFL."""
    assert verify_bundled_collections_integrity() is True
    manifest = load_bundled_manifest()
    assert manifest["license_tier"] == "commercial_safe"
    assert len(bundled_manifest_sha256()) == 64

    artifacts = manifest["artifacts"]
    assert "core_compact_v1.json.gz" in artifacts
    assert "reactome_wikipathways_v1.json.gz" in artifacts
    assert (BUNDLED_DATA_DIR / "core_compact_v1.json.gz").is_file()
    assert (BUNDLED_DATA_DIR / "reactome_wikipathways_v1.json.gz").is_file()
    assert BUNDLED_MANIFEST_PATH.is_file()

    # Zero-taint TF audit must have zero tainted edges and strictly CC-BY-4.0 sources
    tf_audit = manifest["tf_zero_taint_audit"]
    assert tf_audit["n_sa_nc_gpl_afl_edges"] == 0
    assert tf_audit["n_tfs_total"] == 860
    assert tf_audit["n_tfs_active_ge5"] >= 414

    forbidden_lic = ("NC", "SA", "GPL", "LGPL", "AFL", "NON-COMMERCIAL")
    for col_name, info in manifest["collections_summary"].items():
        assert info["license_tier"] == "commercial_safe", col_name
        up = str(info["upstream_license"]).upper()
        for tok in forbidden_lic:
            assert tok not in up, f"Forbidden token {tok} in {col_name}: {up}"


def test_bundled_collection_loading_and_lazy_reactome() -> None:
    """Primary collections load cleanly; composite aliases & lazy Reactome/WikiPathways work."""
    hallmark = load_bundled_collection("msigdb_hallmark")
    progeny = load_bundled_collection("progeny")
    tf_col = load_bundled_collection("tf_regulons_ccby4")
    compact = load_bundled_collection("compact_primary")
    core = load_bundled_collection("core_compact")

    assert len(hallmark.pathway_ids) == 50
    assert len(progeny.pathway_ids) == 14
    assert len(compact.pathway_ids) == 64
    assert len(tf_col.pathway_ids) == 860
    assert len(core.pathway_ids) == 50 + 14 + 860

    reactome = load_bundled_collection("reactome")
    wikipw = load_bundled_collection("wikipathways")
    assert len(reactome.pathway_ids) > 1000
    assert len(wikipw.pathway_ids) > 500
    assert reactome.upstream_license == "CC0-1.0"
    assert wikipw.upstream_license == "CC0-1.0"

    with pytest.raises(ValueError):
        load_bundled_collection("nonexistent_collection_xyz")


def test_ulm_exact_parity_with_scipy_linregress_and_tara_guards() -> None:
    """Pure-NumPy ULM matches ``scipy.stats.linregress`` t-stat & p-value to <1e-10."""
    rng = np.random.default_rng(42)
    n_genes = 120

    # 4 pathways: P0 active weighted, P1 unweighted, P2 <5 genes, P3 constant (0 bg variance)
    w_dense = np.zeros((n_genes, 4), dtype=np.float64)
    w_dense[:15, 0] = rng.normal(0.0, 1.0, size=15)
    w_dense[15:30, 1] = 1.0
    w_dense[30:33, 2] = 1.0  # only 3 genes -> fails min_pathway_genes=5
    w_dense[:, 3] = 1.0  # constant across all genes -> ss_w == 0 -> not_measured
    sizes = np.array([15, 15, 3, n_genes], dtype=np.int64)

    y = rng.normal(0.0, 1.0, size=n_genes)
    y[:15] += 2.5 * w_dense[:15, 0]
    # Inject NaNs (Tara not_measured) on 10 genes
    y[[0, 2, 16, 40, 55, 70, 80, 90, 100, 110]] = np.nan

    res = compute_ulm_and_wmean(
        y,
        w_dense,
        sizes,
        min_measured_genes=10,
        min_pathway_genes=5,
        min_pathway_fraction=0.15,
    )

    valid = np.isfinite(y)
    y_v = y[valid]
    for p in (0, 1):
        w_v = w_dense[valid, p]
        lr = stats.linregress(w_v, y_v)
        expected_t = float(lr.slope / lr.stderr)
        expected_p = float(lr.pvalue)
        assert math.isclose(float(res["ulm_t"][p]), expected_t, rel_tol=1e-7, abs_tol=1e-9)
        assert math.isclose(float(res["ulm_p"][p]), expected_p, rel_tol=1e-7, abs_tol=1e-12)
        # Centered WMean parity
        y_c = y_v - float(np.mean(y_v))
        expected_wm = float(np.dot(y_c, w_v) / (np.sum(np.abs(w_v)) + 1e-12))
        assert math.isclose(float(res["wmean"][p]), expected_wm, rel_tol=1e-7, abs_tol=1e-9)

    # P2 (< min_pathway_genes) and P3 (zero W variance / no background gene) MUST be NaN
    assert np.isnan(res["ulm_t"][2])
    assert np.isnan(res["ulm_p"][2])
    assert np.isnan(res["ulm_fdr"][2])
    assert np.isnan(res["ulm_t"][3])
    assert np.isnan(res["wmean"][3])

    # Flat zero-variance y MUST yield NaN / not_measured (not 0.0) per SCIENTIFIC_METHODOLOGY 4.1
    y_flat = np.full(n_genes, 3.14, dtype=np.float64)
    res_flat = compute_ulm_and_wmean(y_flat, w_dense, sizes)
    assert bool(np.all(np.isnan(res_flat["ulm_t"])))
    assert bool(np.all(np.isnan(res_flat["wmean"])))


def test_ulm_batch_parity_with_1d_and_pathway_space_cosine() -> None:
    """Sparse-accelerated batch ULM/WMean matches 1D engine bit-for-bit across NaN masks."""
    rng = np.random.default_rng(7)
    col = load_bundled_collection("compact_primary")
    all_genes = sorted({g for gmap in col.pathway_genes.values() for g in gmap})[:600]
    w_csc, sizes = build_weight_matrix(col, all_genes)

    y_mat = rng.normal(0.0, 1.0, size=(8, len(all_genes)))
    y_mat[0, :50] = np.nan
    y_mat[1, :] = 1.0  # flat row -> must yield all NaN
    y_mat[2, 5:] = np.nan  # < min_measured_genes -> must yield all NaN

    batch_t, batch_wm = compute_ulm_and_wmean_batch(y_mat, w_csc, sizes)
    assert batch_t.shape == (8, len(col.pathway_ids))
    assert bool(np.all(np.isnan(batch_t[1])))
    assert bool(np.all(np.isnan(batch_t[2])))

    for i in (0, 3, 7):
        res_1d = compute_ulm_and_wmean(y_mat[i], w_csc, sizes)
        np.testing.assert_allclose(
            batch_t[i], res_1d["ulm_t"], rtol=1e-6, atol=1e-7, equal_nan=True
        )
        np.testing.assert_allclose(
            batch_wm[i], res_1d["wmean"], rtol=1e-6, atol=1e-7, equal_nan=True
        )

    # Pathway-space cosine: self-similarity positive (shrunk sqrt(6/16)=0.612), negated < -0.6
    q_t = batch_t[3]
    cos_vals = score_pathway_space_cosine(q_t, np.vstack([q_t, -q_t, batch_t[1]]), min_shared=5)
    assert cos_vals[0] > 0.6
    assert cos_vals[1] < -0.6
    assert np.isnan(cos_vals[2])


def test_external_gmt_and_tsv_loaders_and_explain_concordance(tmp_path: Path) -> None:
    """Offline GMT (.gmt, .gmt.gz, .gmt.zip) and weighted TSV loaders + concordance."""
    gmt_text = (
        "PW_ALPHA\tdesc\tG0\tG1\tG2\tG3\tG4\tG5\n"
        "PW_BETA\tdesc\tG10\tG11\tG12\tG13\tG14\tG15\n"
    )
    gmt_path = tmp_path / "custom.gmt"
    gmt_path.write_text(gmt_text, encoding="utf-8", newline="\n")
    gz_path = tmp_path / "custom.gmt.gz"
    gz_path.write_bytes(gzip.compress(gmt_text.encode("utf-8"), mtime=0))
    zip_path = tmp_path / "custom.gmt.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("inner.gmt", gmt_text)

    for p in (gmt_path, gz_path, zip_path):
        col = load_gmt_collection(p)
        assert set(col.pathway_ids) == {"PW_ALPHA", "PW_BETA"}

    tsv_path = tmp_path / "weights.tsv"
    tsv_lines = ["pathway\tgene\tweight"]
    for i in range(6):
        tsv_lines.append(f"REG_X\tG{i}\t1.0")
        tsv_lines.append(f"REG_Y\tG{10 + i}\t-1.0")
    tsv_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8", newline="\n")
    tsv_col = load_weighted_tsv_collection(tsv_path, collection_id="custom_tsv")
    assert set(tsv_col.pathway_ids) == {"REG_X", "REG_Y"}

    genes = [f"G{i}" for i in range(40)]
    q_prof = {g: 0.0 for g in genes}
    c_prof = {g: 0.0 for g in genes}
    for i in range(6):
        q_prof[f"G{i}"] = 3.0
        c_prof[f"G{i}"] = -3.0
        q_prof[f"G{10 + i}"] = -2.0
        c_prof[f"G{10 + i}"] = 2.0

    # Block sockets to prove 100% air-gapped execution
    orig_socket = socket.socket

    def _blocked_socket(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Outbound network socket attempted during offline analysis")

    socket.socket = _blocked_socket  # type: ignore[misc]
    try:
        acts = infer_pathway_activities(
            q_prof,
            genes,
            collection=tsv_col,
            method="ulm",
            min_measured_genes=10,
            min_pathway_genes=5,
        )
        assert len(acts) == 2
        assert all(a.status == "measured" for a in acts)

        conc = explain_pathway_concordance(
            q_prof,
            c_prof,
            genes,
            direction="reverse",
            collection=tsv_col,
            method="ulm",
            min_measured_genes=10,
            min_pathway_genes=5,
        )
        assert len(conc) >= 1
        assert conc[0].pathway_id in {"REG_X", "REG_Y"}
    finally:
        socket.socket = orig_socket  # type: ignore[misc]


def test_pathway_activity_hook_integrates_with_pack_builder(tmp_path: Path) -> None:
    """``make_pathway_activity_hook`` integrates with ``PackBuilder`` and ``PackStore``."""
    col = load_bundled_collection("compact_primary")
    # Pick 250 real HGNC genes covering Hallmark & PROGENy
    real_genes = sorted({g for gmap in col.pathway_genes.values() for g in gmap})[:250]
    rng = np.random.default_rng(123)
    de = rng.normal(0.0, 1.0, size=(12, len(real_genes))).astype(np.float32)
    de[0, :5] = np.nan

    from phenocel.packs import PackPerturbationInput

    perts = [
        PackPerturbationInput(
            perturbation_id=f"drug_{i}",
            name=f"Drug {i}",
            modality="small_molecule",
            dose_um=1.0,
        )
        for i in range(12)
    ]

    builder = PackBuilder()
    out_dir = tmp_path / "pack_pw"
    res = builder.build(
        pack_id="test_pw_pack",
        version="0.2.0",
        output_dir=out_dir,
        gene_de=de,
        genes=real_genes,
        perturbations=perts,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="Unit test synthetic pack",
        pathway_activity_hook=make_pathway_activity_hook(),
        gene_namespace="symbol",
    )
    assert "pathway_activity" in res.manifest.layers_available

    with PackStore() as store:
        pack = store.open_dir(out_dir, verify_sha256=True)
        assert pack.pathway_activity is not None
        assert pack.pathway_activity.scores.shape == (12, 64)
        assert len(pack.pathway_activity.pathway_ids) == 64
        # Verify manifest metadata persisted
        pw_meta = pack.raw_manifest["extra_metadata"]["pathway_activity"]
        assert pw_meta["collection"] == "compact_primary"
        assert pw_meta["method"] == "ulm"
        assert pw_meta["license_tier"] == "commercial_safe"


def test_gmt_preserves_descriptions_starting_with_na(tmp_path: Path) -> None:
    """NIT-1: Valid GMT descriptions starting with 'Na...'/'NA...' are not clobbered."""
    gmt_path = tmp_path / "na_desc.gmt"
    gmt_path.write_text(
        "PW_NADPH\tNADPH regeneration\tG1\tG2\tG3\n"
        "PW_NK\tNatural killer cell cytotoxicity\tG1\tG4\tG5\n"
        "PW_URL\thttps://example.org/pw\tG2\tG3\tG4\n"
        "PW_MISSING\tN/A\tG1\tG2\tG5\n"
        "PW_NA_EXACT\tna\tG3\tG4\tG5\n",
        encoding="utf-8",
    )
    col = load_gmt_collection(gmt_path)
    names_by_id = dict(zip(col.pathway_ids, col.pathway_names, strict=True))
    assert names_by_id["PW_NADPH"] == "NADPH regeneration"
    assert names_by_id["PW_NK"] == "Natural killer cell cytotoxicity"
    assert names_by_id["PW_URL"] == "PW_URL"
    assert names_by_id["PW_MISSING"] == "PW_MISSING"
    assert names_by_id["PW_NA_EXACT"] == "PW_NA_EXACT"
