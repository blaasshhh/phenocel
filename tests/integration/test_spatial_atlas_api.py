"""Zero-GPU integration tests for PhenoCel Spatial Atlas FastAPI backend (``app/api.py``)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from phenocel.index import IndexRegistry, sha256_file
from phenocel.mcp.service import PhenoCelService
from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api import (  # noqa: E402
    DISEASE_POLE_RADIUS,
    MAX_EXPORT_HTML_BYTES,
    SECURITY_CSP_VALUE,
    VALID_MOA_GROUPS,
    SpatialData,
    _derive_moa_group,
    create_app,
)

REAL_INDICES_ROOT = REPO_ROOT / ".cache" / "indices"
REAL_V01_DIR = REAL_INDICES_ROOT / "v0.1"
HAS_REAL_INDICES = (
    (REAL_V01_DIR / "tahoe_solid" / "manifest.json").is_file()
    and (REAL_V01_DIR / "k562_aligned" / "manifest.json").is_file()
)
BENCHMARKS_JSON = REPO_ROOT / "benchmarks" / "results_v0.1.json"
COHORTS_JSON = REPO_ROOT / "benchmarks" / "s3c_mode_b_cohorts_v0.1.json"


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")


def _collect_all_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(obj, list):
        for v in obj:
            keys.update(_collect_all_keys(v))
    return keys


def _make_synthetic_app(
    integration_indices_root: Path,
    *,
    spatial_dir: Path | None = None,
    dist_dir: Path | None = None,
) -> Any:
    registry = IndexRegistry(root=integration_indices_root, offline=True)
    service = PhenoCelService(registry=registry, offline=True)
    return create_app(
        service=service,
        spatial_dir=spatial_dir or (integration_indices_root / "no_spatial"),
        benchmarks_path=BENCHMARKS_JSON,
        cohorts_path=COHORTS_JSON,
        dist_dir=dist_dir or (integration_indices_root / "no_dist"),
        offline=True,
    )


# ---------------------------------------------------------------------------
# 1. Health, Lifespan, Degraded Mode (A5d) & Zero-PyTorch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_health_ok_lifespan_and_zero_pytorch(integration_indices_root: Path) -> None:
    app = _make_synthetic_app(integration_indices_root)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        resp = await client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["offline"] is True
        assert set(body["contexts_ready"]) == {"tahoe_solid", "k562_aligned"}
        assert body["spatial_sources"] == {
            "tahoe_solid": "runtime_svd_fallback",
            "k562_aligned": "runtime_svd_fallback",
        }
        assert body["torch_loaded"] is False
        assert "torch" not in sys.modules
        assert body["research_use_only_notice"] == RESEARCH_USE_ONLY_NOTICE
        # Security headers
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["referrer-policy"] == "no-referrer"
        assert resp.headers["content-security-policy"] == SECURITY_CSP_VALUE

    # After lifespan exit, service indices are cleanly closed (Windows mmap safety)
    assert app.state.atlas.initialized is False


@pytest.mark.asyncio
async def test_health_degraded_when_indices_missing(tmp_path: Path) -> None:
    empty_root = tmp_path / "empty_indices"
    empty_root.mkdir()
    registry = IndexRegistry(root=empty_root, offline=True)
    service = PhenoCelService(registry=registry, offline=True)
    app = create_app(
        service=service,
        spatial_dir=tmp_path / "no_spatial",
        benchmarks_path=BENCHMARKS_JSON,
        cohorts_path=COHORTS_JSON,
        dist_dir=tmp_path / "no_dist",
        offline=True,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        health = await client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "degraded"
        assert hdata["contexts_ready"] == []
        assert hdata["torch_loaded"] is False

        # Screening endpoints return clean HTTP 503 JSON
        r_cat = await client.get("/api/catalog/tahoe_solid")
        assert r_cat.status_code == 503
        assert "detail" in r_cat.json()

        r_search = await client.post(
            "/api/search",
            json={"context_id": "k562_aligned", "gene_symbol": "ABL1"},
        )
        assert r_search.status_code == 503

        r_rev = await client.post(
            "/api/reverse",
            json={"context_id": "tahoe_solid", "up_genes": ["MYC"], "down_genes": ["EGFR"]},
        )
        assert r_rev.status_code == 503

        r_tgt = await client.post(
            "/api/target",
            json={"context_id": "tahoe_solid", "target_genes": ["EGFR"], "direction": "down"},
        )
        assert r_tgt.status_code == 503


# ---------------------------------------------------------------------------
# 2. Catalog + Precomputed Spatial Verification vs SVD Fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_catalog_and_spatial_sha_verification(
    integration_indices_root: Path,
    tmp_path: Path,
) -> None:
    spatial_dir = tmp_path / "spatial_v0.1"
    spatial_dir.mkdir()

    # Create a VALID precomputed spatial JSON for tahoe_solid
    tahoe_dir = integration_indices_root / "v0.1" / "tahoe_solid"
    tahoe_sha = sha256_file(tahoe_dir / "manifest.json")
    reg = IndexRegistry(root=integration_indices_root, offline=True)
    svc_probe = PhenoCelService(registry=reg, offline=True)
    t_idx = svc_probe.get_context_index("tahoe_solid")
    t_pids = list(t_idx.metadata.perturbation_id)
    n_t = t_idx.n_perturbations
    svc_probe.close()

    valid_spatial = {
        "schema_version": "phenocel_spatial_3d_v0.1",
        "context_id": "tahoe_solid",
        "source_manifest_sha256": tahoe_sha,
        "algorithm": "umap_3d",
        "params": {"n_neighbors": 15, "seed": 42},
        "n_points": n_t,
        "quality_metrics": {"trustworthiness": 0.91},
        "perturbation_ids": t_pids,
        "x": [float(i) / max(1, n_t) for i in range(n_t)],
        "y": [0.1] * n_t,
        "z": [-0.2] * n_t,
        "moa_group": ["kinase_signaling"] * n_t,
    }
    (spatial_dir / "tahoe_solid_spatial_3d.json").write_text(
        json.dumps(valid_spatial), encoding="utf-8"
    )

    # Create a MISMATCHED SHA spatial JSON for k562_aligned -> must fall back to runtime SVD
    bad_spatial = dict(valid_spatial)
    bad_spatial["context_id"] = "k562_aligned"
    bad_spatial["source_manifest_sha256"] = "0" * 64
    (spatial_dir / "k562_aligned_spatial_3d.json").write_text(
        json.dumps(bad_spatial), encoding="utf-8"
    )

    app = _make_synthetic_app(integration_indices_root, spatial_dir=spatial_dir)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        health = (await client.get("/api/health")).json()
        assert health["spatial_sources"]["tahoe_solid"] == "precomputed_umap_3d"
        assert health["spatial_sources"]["k562_aligned"] == "runtime_svd_fallback"

        cat_t = (await client.get("/api/catalog/tahoe_solid")).json()
        assert cat_t["n_points"] == n_t
        assert cat_t["crispr_genes"] == []
        assert len(cat_t["gene_vocab"]) == 400
        assert cat_t["spatial_meta"]["spatial_source"] == "precomputed_umap_3d"
        assert cat_t["smiles_canonical"][0] is not None
        assert cat_t["inchikey"][0] is not None
        assert cat_t["manifest_summary"]["n_drugs"] == n_t

        cat_k = (await client.get("/api/catalog/k562_aligned")).json()
        assert cat_k["spatial_meta"]["spatial_source"] == "runtime_svd_fallback"
        assert sorted(cat_k["crispr_genes"]) == ["ABL1", "BCR", "HDAC1", "MTOR"]
        assert len(cat_k["x"]) == cat_k["n_points"]
        # Regression check: runtime_svd_fallback moa_group uses canonical 11-class snake_case
        canonical_moa_groups = {
            "crispr_knockdown",
            "kinase_signaling",
            "epigenetic_chromatin",
            "proteasome_stress",
            "cell_cycle_dna",
            "nuclear_receptor_hormone",
            "gpcr_neuro_cardio",
            "ion_channel_transporter",
            "anti_infective",
            "metabolic_immune",
            "other_or_unannotated",
        }
        assert set(VALID_MOA_GROUPS) == canonical_moa_groups
        assert set(cat_k["moa_group"]).issubset(canonical_moa_groups)
        assert "crispr_knockdown" in cat_k["moa_group"]
        _assert_all_finite(cat_k)


def test_derive_moa_group_matches_canonical_snake_case_taxonomy() -> None:
    expected = {
        "crispr_knockdown",
        "kinase_signaling",
        "epigenetic_chromatin",
        "proteasome_stress",
        "cell_cycle_dna",
        "nuclear_receptor_hormone",
        "gpcr_neuro_cardio",
        "ion_channel_transporter",
        "anti_infective",
        "metabolic_immune",
        "other_or_unannotated",
    }
    assert set(VALID_MOA_GROUPS) == expected
    samples = [
        ("crispr_knockdown", None, "crispr_knockdown"),
        ("small_molecule", "mTOR inhibitor", "kinase_signaling"),
        ("small_molecule", "HDAC inhibitor", "epigenetic_chromatin"),
        ("small_molecule", "proteasome inhibitor", "proteasome_stress"),
        ("small_molecule", "topoisomerase inhibitor", "cell_cycle_dna"),
        ("small_molecule", "glucocorticoid receptor agonist", "nuclear_receptor_hormone"),
        ("small_molecule", "adrenergic receptor antagonist", "gpcr_neuro_cardio"),
        (
            "small_molecule",
            "selective serotonin reuptake inhibitor (SSRI)",
            "ion_channel_transporter",
        ),
        ("small_molecule", "bacterial DNA gyrase inhibitor", "anti_infective"),
        ("small_molecule", "HMGCR inhibitor", "metabolic_immune"),
        ("small_molecule", None, "other_or_unannotated"),
        ("small_molecule", "   ", "other_or_unannotated"),
    ]
    observed = set()
    for modality, moa, want in samples:
        got = _derive_moa_group(modality, moa)  # type: ignore[arg-type]
        assert got == want
        observed.add(got)
    assert observed == expected


# ---------------------------------------------------------------------------
# 3. Mode A (/api/search), Mode B (/api/reverse + A1), Mode C (/api/target + A2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mode_a_search_synthetic(integration_indices_root: Path) -> None:
    app = _make_synthetic_app(integration_indices_root)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        # CRISPR query on k562_aligned
        resp = await client.post(
            "/api/search",
            json={"context_id": "k562_aligned", "gene_symbol": "ABL1", "top_k": 5},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["query_row_index"] >= 12
        assert len(data["query_coords"]) == 3
        assert data["elapsed_ms"] >= 0.0
        assert data["screening"]["mode"] == "mode_a_phenocopy"
        assert len(data["screening"]["results"]) > 0
        assert data["screening"]["provenance"]["context_id"] == "k562_aligned"
        assert data["screening"]["research_use_only_notice"] == RESEARCH_USE_ONLY_NOTICE
        _assert_all_finite(data)

        # CRISPR query on tahoe_solid -> 422
        r_bad_ctx = await client.post(
            "/api/search",
            json={"context_id": "tahoe_solid", "gene_symbol": "ABL1"},
        )
        assert r_bad_ctx.status_code == 422

        # Unknown perturbation_id -> 404
        r_missing = await client.post(
            "/api/search",
            json={"context_id": "tahoe_solid", "perturbation_id": "NO_SUCH_DRUG"},
        )
        assert r_missing.status_code == 404


@pytest.mark.asyncio
async def test_mode_b_reverse_a1_pole_zero_norm_and_cross_lineage(
    integration_indices_root: Path,
) -> None:
    app = _make_synthetic_app(integration_indices_root)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        cat = (await client.get("/api/catalog/tahoe_solid")).json()
        vocab = cat["gene_vocab"]

        # 1. Discrete up/down lists + cross-lineage check
        r1 = await client.post(
            "/api/reverse",
            json={
                "context_id": "tahoe_solid",
                "up_genes": vocab[:40],
                "down_genes": vocab[40:80],
                "top_k": 10,
                "include_cross_lineage_check": True,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        _assert_all_finite(d1)
        pole = d1["disease_pole"]
        assert pole["radius"] == pytest.approx(DISEASE_POLE_RADIUS)
        assert pole["method"] in (
            "connectivity_weighted_mimic_barycenter",
            "antipodal_reverser_pole",
        )
        assert "not a UMAP refit" in pole["disclosure"]
        r_norm = math.sqrt(sum(c * c for c in pole["coords"]))
        assert r_norm == pytest.approx(DISEASE_POLE_RADIUS, abs=1e-6)
        assert d1["cross_lineage_summary"]["sibling_context_id"] == "k562_aligned"
        assert d1["cross_lineage_summary"]["available"] is True

        # 2. LFC map mode
        lfc_payload = {g: 1.5 for g in vocab[:25]}
        lfc_payload.update({g: -1.5 for g in vocab[25:50]})
        r2 = await client.post(
            "/api/reverse",
            json={"context_id": "tahoe_solid", "lfc_map": lfc_payload, "top_k": 5},
        )
        assert r2.status_code == 200
        _assert_all_finite(r2.json())

        # 3. Zero-norm guard test: force all spatial coords to (0, 0, 0)
        orig_sp = app.state.atlas.spatial["tahoe_solid"]
        n_pts = len(orig_sp.x)
        app.state.atlas.spatial["tahoe_solid"] = SpatialData(
            context_id="tahoe_solid",
            spatial_source="runtime_svd_fallback",
            algorithm="zero_test",
            params={},
            quality_metrics={},
            x=[0.0] * n_pts,
            y=[0.0] * n_pts,
            z=[0.0] * n_pts,
            moa_group=orig_sp.moa_group,
        )
        r3 = await client.post(
            "/api/reverse",
            json={
                "context_id": "tahoe_solid",
                "up_genes": vocab[:30],
                "down_genes": vocab[30:60],
                "top_k": 5,
            },
        )
        assert r3.status_code == 200
        assert r3.json()["disease_pole"]["coords"] == [0.0, 0.0, DISEASE_POLE_RADIUS]

        # 4. Invalid combination (both lfc_map and up_genes) -> 422
        r_bad = await client.post(
            "/api/reverse",
            json={
                "context_id": "tahoe_solid",
                "up_genes": ["MYC"],
                "lfc_map": {"MYC": 1.0},
            },
        )
        assert r_bad.status_code == 422


@pytest.mark.asyncio
async def test_mode_c_target_a2_decoder_purity_soft_clamp_and_missing(
    integration_indices_root: Path,
) -> None:
    app = _make_synthetic_app(integration_indices_root)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        # 1. Soft-clamp GPNMB down in tahoe_solid (all LFCs >= 0.0005)
        r_gpnmb = await client.post(
            "/api/target",
            json={
                "context_id": "tahoe_solid",
                "target_genes": ["GPNMB"],
                "direction": "down",
            },
        )
        assert r_gpnmb.status_code == 200
        dg = r_gpnmb.json()
        _assert_all_finite(dg)
        cube_g = dg["decision_cube"]
        assert dg["screening"]["results"] == []
        assert cube_g["soft_clamp_blocked"] is True
        assert cube_g["all_targets_missing"] is False
        assert -1.0 < cube_g["x_zero_norm"] < 1.0
        # Every eligible row sits on X >= 0 (x_norm >= x_zero_norm)
        for is_el, xn in zip(cube_g["is_eligible_modality"], cube_g["x_norm"], strict=True):
            if is_el:
                assert xn >= cube_g["x_zero_norm"] - 1e-9

        # 2. A2 Decoder purity in k562_aligned even when modalities=None
        r_k562 = await client.post(
            "/api/target",
            json={
                "context_id": "k562_aligned",
                "target_genes": {"EGFR": "down", "MYC": "up"},
                "modalities": None,
            },
        )
        assert r_k562.status_code == 200
        dk = r_k562.json()
        _assert_all_finite(dk)
        cube_k = dk["decision_cube"]
        assert cube_k["active_decoder"] == "tahoe"
        # 12 drugs eligible, 4 k562 CRISPR rows ineligible and zeroed
        assert sum(cube_k["is_eligible_modality"]) == 12
        for idx in range(12, 16):
            assert cube_k["is_eligible_modality"][idx] is False
            assert cube_k["x_norm"][idx] == 0.0
            assert cube_k["y_norm"][idx] == 0.0
            assert cube_k["z_norm"][idx] == 0.0

        # 3. All-targets-missing edge case -> valid finite zeros, 0 NaN/Inf
        r_miss = await client.post(
            "/api/target",
            json={
                "context_id": "tahoe_solid",
                "target_genes": ["TOTALLY_NONEXISTENT_GENE_XYZ"],
                "direction": "down",
            },
        )
        assert r_miss.status_code == 200
        dm = r_miss.json()
        _assert_all_finite(dm)
        cube_m = dm["decision_cube"]
        assert cube_m["all_targets_missing"] is True
        assert cube_m["soft_clamp_blocked"] is False
        assert cube_m["x_zero_norm"] == 0.0
        assert all(v == 0.0 for v in cube_m["x_norm"])
        assert all(v == 0.0 for v in cube_m["y_norm"])


# ---------------------------------------------------------------------------
# 4. Explain, Export HTML (A5b 2 MiB streaming + XSS + filename) & Benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explain_offline_constellation_and_stringdb(
    integration_indices_root: Path,
) -> None:
    app = _make_synthetic_app(integration_indices_root)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        resp = await client.post(
            "/api/explain",
            json={
                "context_id": "k562_aligned",
                "gene_symbol": "ABL1",
                "candidate_id": "drug-00",
                "enrichment_provider": "enrichr",
                "include_literature": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        _assert_all_finite(data)
        expl = data["explanation"]
        assert expl["enrichment"]["status"] == "offline"
        assert expl["literature"]["status"] == "offline"
        assert expl["third_party_privacy_notice"] is not None
        assert len(data["gene_constellation"]) > 0
        assert len(data["gene_constellation"]) <= 50
        node0 = data["gene_constellation"][0]
        assert set(node0.keys()) == {
            "gene",
            "role",
            "stage1_weight",
            "stage2_lfc",
            "is_szalai_stress",
        }
        assert data["stringdb_url"].startswith("https://string-db.org/cgi/network?")


@pytest.mark.asyncio
async def test_export_html_security_xss_filename_and_2mib_cap(
    integration_indices_root: Path,
) -> None:
    app = _make_synthetic_app(integration_indices_root)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        sr = (
            await client.post(
                "/api/search",
                json={"context_id": "k562_aligned", "gene_symbol": "ABL1", "top_k": 5},
            )
        ).json()["screening"]

        # Valid export with XSS payload in title and malicious traversal filename
        r_ok = await client.post(
            "/api/export-html",
            json={
                "payload": sr,
                "title": '<script>alert("xss")</script> ABL1 Report',
                "filename": "../../evil;rm.html",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["content-type"].startswith("text/html")
        assert r_ok.headers["content-disposition"] == 'attachment; filename="phenocel_report.html"'
        assert r_ok.headers["x-content-type-options"] == "nosniff"
        html_doc = r_ok.text
        assert "Research-Use-Only" in html_doc
        assert '<script>alert("xss")</script>' not in html_doc
        assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc

        # Safe custom filename is preserved
        r_named = await client.post(
            "/api/export-html",
            json={
                "payload": sr,
                "title": "Clean Report",
                "filename": "abl1_k562_v0.1.html",
            },
        )
        assert r_named.status_code == 200
        assert (
            r_named.headers["content-disposition"]
            == 'attachment; filename="abl1_k562_v0.1.html"'
        )

        # A5b: Streaming > 2 MiB payload MUST return HTTP 413 regardless of Content-Length
        oversized = b'{"title":"' + (b"A" * (MAX_EXPORT_HTML_BYTES + 1024)) + b'"}'
        r_413 = await client.post(
            "/api/export-html",
            content=oversized,
            headers={"Content-Type": "application/json"},
        )
        assert r_413.status_code == 413
        assert "2 MiB" in r_413.json()["detail"]

        # Non-finite NaN JSON rejected with 422
        r_nan = await client.post(
            "/api/export-html",
            content=b'{"payload": {}, "title": "x", "extra": NaN}',
            headers={"Content-Type": "application/json"},
        )
        assert r_nan.status_code == 422


@pytest.mark.asyncio
async def test_benchmarks_1to1_match_and_no_global_abs_pearson(
    integration_indices_root: Path,
) -> None:
    app = _make_synthetic_app(integration_indices_root)
    raw_bench = json.loads(BENCHMARKS_JSON.read_text(encoding="utf-8"))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        resp = await client.get("/api/benchmarks")
        assert resp.status_code == 200
        b = resp.json()
        _assert_all_finite(b)
        assert b["available"] is True

        # Exact 1:1 fidelity checks against benchmarks/results_v0.1.json
        assert (
            b["benchmark1"]["contexts"]["tahoe_solid"]["core_clinical"]["non_toxic_z_le_2"][
                "metrics"
            ]["stage1_xsum_n150_tau"]["exact_moa_ge2"]["macro_auroc"]
            == raw_bench["benchmark1_moa_self_retrieval"]["contexts"]["tahoe_solid"]["cohorts"][
                "core_clinical"
            ]["non_toxic_z_le_2"]["metrics"]["stage1_xsum_n150_tau"]["exact_moa_ge2"][
                "macro_auroc"
            ]
        )
        assert (
            b["benchmark2"]["k562_aligned_positive_controls"]["stage1_xsum_n150_tau"][
                "summary_11_axes"
            ]["mrr_best_inhibitor"]
            == raw_bench["benchmark2_positive_controls"]["k562_aligned_positive_controls"][
                "metrics_tau"
            ]["stage1_xsum_n150"]["summary_11_axes"]["mrr_best_inhibitor"]
        )
        assert (
            b["benchmark3_gate5"]["configs"]["nf4"]["primary_pds_residual_delta"][
                "weighted_mean_pds_l1"
            ]
            == raw_bench["benchmark3_quantization"]["configs_vs_bf16_ref"]["nf4"][
                "primary_pds_residual_delta"
            ]["weighted_mean_pds_l1"]
        )
        assert (
            b["benchmark4_mode_b"]["macro_summaries"]["all_7_cohorts"]["top25_cytotoxicity_audit"][
                "sigcom_lincs_full_signature"
            ]["frac_szalai_moderate_or_high_z_gt_2"]
            == raw_bench["benchmark4_mode_b_disease_reversal"]["macro_summaries"]["all_7_cohorts"][
                "top25_cytotoxicity_audit"
            ]["sigcom_lincs_full_signature"]["frac_szalai_moderate_or_high_z_gt_2"]
        )

        # Zero global absolute-expression Pearson keys in Gate 5
        b3_keys = _collect_all_keys(b["benchmark3_gate5"])
        assert not any(
            "abs_expr" in k or "absolute_expr" in k or "global_expr" in k
            for k in b3_keys
        )
        assert "predicted_lfc_pearson_full_mean" not in b3_keys

        # 7 cohort presets present without raw gene lists
        presets = b["cohorts_presets"]
        assert len(presets) == 7
        for card in presets:
            assert "up_genes" not in card
            assert "down_genes" not in card
            assert card["n_up"] > 0 and card["n_down"] > 0


# ---------------------------------------------------------------------------
# 5. Strict Validation, Unknown /api/* 404 & SPA Fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_strict_validation_and_spa_routing(
    integration_indices_root: Path,
    tmp_path: Path,
) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body>SPA</body></html>",
        encoding="utf-8",
    )
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    app = _make_synthetic_app(integration_indices_root, dist_dir=dist_dir)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        # extra="forbid" rejected with 422
        r_extra = await client.post(
            "/api/search",
            json={
                "context_id": "k562_aligned",
                "gene_symbol": "ABL1",
                "unexpected_key": 123,
            },
        )
        assert r_extra.status_code == 422

        # NaN rejected with 422
        r_nan = await client.post(
            "/api/reverse",
            content=b'{"context_id":"tahoe_solid","lfc_map":{"MYC":NaN}}',
            headers={"Content-Type": "application/json"},
        )
        assert r_nan.status_code == 422

        # Unknown /api/* returns JSON 404 (NOT SPA index.html!)
        r_404 = await client.get("/api/nope")
        assert r_404.status_code == 404
        assert r_404.headers["content-type"].startswith("application/json")

        # SPA route serves index.html
        r_spa = await client.get("/benchmarks")
        assert r_spa.status_code == 200
        assert "<body>SPA</body>" in r_spa.text

        # Mounted static asset serves cleanly
        r_asset = await client.get("/assets/app.js")
        assert r_asset.status_code == 200
        assert "console.log('ok')" in r_asset.text


# ---------------------------------------------------------------------------
# 6. Real v0.1 Index End-to-End Scientific Regression Checks
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_REAL_INDICES, reason="Local .cache/indices/v0.1 not present")
@pytest.mark.asyncio
async def test_real_v01_scientific_regressions() -> None:
    registry = IndexRegistry(root=REAL_INDICES_ROOT, offline=True)
    service = PhenoCelService(registry=registry, offline=True)
    app = create_app(
        service=service,
        benchmarks_path=BENCHMARKS_JSON,
        cohorts_path=COHORTS_JSON,
        offline=True,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        # 1. Health & Catalogs
        health = (await client.get("/api/health")).json()
        assert health["status"] == "ok"
        assert health["torch_loaded"] is False
        cat_k = (await client.get("/api/catalog/k562_aligned")).json()
        assert cat_k["n_points"] == 3191
        assert len(cat_k["crispr_genes"]) == 428
        cat_t = (await client.get("/api/catalog/tahoe_solid")).json()
        assert cat_t["n_points"] == 2763
        assert cat_t["crispr_genes"] == []

        # 2. Mode A: MTOR -> Sirolimus #1
        r_mtor = (
            await client.post(
                "/api/search",
                json={"context_id": "k562_aligned", "gene_symbol": "MTOR", "top_k": 10},
            )
        ).json()
        assert r_mtor["screening"]["results"][0]["name"].lower() == "sirolimus"

        # 3. Mode A: PSMB5 toxicity guardrail (Bortezomib #3, Carfilzomib #15 -> Carfilzomib #4)
        r_psmb5_all = (
            await client.post(
                "/api/search",
                json={
                    "context_id": "k562_aligned",
                    "gene_symbol": "PSMB5",
                    "top_k": 25,
                    "exclude_high_toxicity": False,
                },
            )
        ).json()
        names_all = [r["name"].lower() for r in r_psmb5_all["screening"]["results"]]
        assert names_all[2] == "bortezomib"
        assert names_all[14] == "carfilzomib"

        r_psmb5_safe = (
            await client.post(
                "/api/search",
                json={
                    "context_id": "k562_aligned",
                    "gene_symbol": "PSMB5",
                    "top_k": 25,
                    "exclude_high_toxicity": True,
                },
            )
        ).json()
        names_safe = [r["name"].lower() for r in r_psmb5_safe["screening"]["results"]]
        assert "bortezomib" not in names_safe
        assert names_safe[3] == "carfilzomib"

        # 4. Mode B: AML (k562_aligned) & Melanoma (tahoe_solid) cohorts
        r_aml = (
            await client.post(
                "/api/reverse",
                json={
                    "cohort_id": "aml",
                    "top_k": 25,
                    "include_cross_lineage_check": True,
                },
            )
        ).json()
        _assert_all_finite(r_aml)
        assert r_aml["cohort_meta"]["context_id"] == "k562_aligned"
        assert len(r_aml["screening"]["results"]) == 25
        assert math.sqrt(sum(c * c for c in r_aml["disease_pole"]["coords"])) == pytest.approx(
            DISEASE_POLE_RADIUS, abs=1e-6
        )
        assert r_aml["cross_lineage_summary"]["sibling_context_id"] == "tahoe_solid"

        r_mel = (
            await client.post(
                "/api/reverse",
                json={"cohort_id": "melanoma", "top_k": 25},
            )
        ).json()
        _assert_all_finite(r_mel)
        assert r_mel["cohort_meta"]["context_id"] == "tahoe_solid"
        assert len(r_mel["screening"]["results"]) == 25

        # 5. Mode C: GPNMB down (0 hits, soft_clamp_blocked, X=0 plane) & GPNMB up (capecitabine #1)
        r_gpnmb_dn = (
            await client.post(
                "/api/target",
                json={
                    "context_id": "tahoe_solid",
                    "target_genes": ["GPNMB"],
                    "direction": "down",
                    "top_k": 10,
                },
            )
        ).json()
        _assert_all_finite(r_gpnmb_dn)
        assert r_gpnmb_dn["screening"]["results"] == []
        assert r_gpnmb_dn["screening"]["provenance"]["context_id"] == "tahoe_solid"
        assert r_gpnmb_dn["decision_cube"]["soft_clamp_blocked"] is True
        assert -1.0 < r_gpnmb_dn["decision_cube"]["x_zero_norm"] < 1.0
        for is_el, xn in zip(
            r_gpnmb_dn["decision_cube"]["is_eligible_modality"],
            r_gpnmb_dn["decision_cube"]["x_norm"],
            strict=True,
        ):
            if is_el:
                assert xn >= r_gpnmb_dn["decision_cube"]["x_zero_norm"] - 1e-9

        r_gpnmb_up = (
            await client.post(
                "/api/target",
                json={
                    "context_id": "tahoe_solid",
                    "target_genes": ["GPNMB"],
                    "direction": "up",
                    "top_k": 10,
                },
            )
        ).json()
        _assert_all_finite(r_gpnmb_up)
        assert r_gpnmb_up["screening"]["results"][0]["name"].lower() == "capecitabine"
        assert r_gpnmb_up["decision_cube"]["soft_clamp_blocked"] is False
