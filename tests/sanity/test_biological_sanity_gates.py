"""Mandatory CI Biological Sanity Gates (ADR-008 / V2-S4).

Fast, 100% deterministic CPU gates that MUST pass in GitHub Actions without relying on
``.cache/packs/v0.2/``, plus complementary validation against the 4 compiled local packs
when present on disk.

Enforces:
1. Tara Rule (``not_measured != 0.0``, zero silent imputation, zero silent substitution).
2. Honest abstention in Mode C (``GPNMB:up`` inert, ``EGFR:down`` basal=0.0) & null noise.
3. Biological positive controls (``MTOR`` rapalogs + scaffold collapse, ``HDAC1`` HDACi,
   ``ABL1`` TKI; zero sunscreen/inert compounds in Top-5).
4. Indication-aware viability (``oncology`` preserves anti-neoplastics; ``non_oncology``
   removes pan-cytotoxic confounders).
5. ``commercial_safe`` purity (zero full ``CollecTRI`` / SA / NC / LGPL / AFL) and
   air-gapped privacy (zero outbound HTTP sockets by default).
"""

from __future__ import annotations

import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phenocel.functional import (
    load_bundled_collection,
    load_bundled_manifest,
    make_pathway_activity_hook,
    verify_bundled_collections_integrity,
)
from phenocel.packs import (
    CellLineStatsLayer,
    PackBuilder,
    PackPerturbationInput,
    PackStore,
    ViabilityRowInput,
    verify_pack_integrity,
)
from phenocel.scoring import (
    SZALAI_PROLIF_DOWN,
    SZALAI_STRESS_UP,
    CoverageError,
    PackScorerV2,
    make_null_builder_hook,
    make_szalai_hook,
)

LOCAL_PACK_ROOT = Path(".cache/packs/v0.2")
LOCAL_PACK_IDS = ("tahoe_100m_full", "emeraldbay", "replogle_k562", "replogle_rpe1")


@pytest.fixture(scope="module")
def sanity_pack_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a compact biologically grounded Pack v2 fixture in <1s for CI."""
    tmp_dir = tmp_path_factory.mktemp("phenocel_sanity_pack")
    rng = np.random.default_rng(202604)
    col = load_bundled_collection("compact_primary")
    pw_genes = sorted({g for gmap in col.pathway_genes.values() for g in gmap})

    anchors = [
        "MTOR",
        "HDAC1",
        "ABL1",
        "EGFR",
        "GPNMB",
        "CDKN1A",
        "MYC",
        "BCL2",
        "TP53",
        "STAT3",
        *SZALAI_STRESS_UP,
        *SZALAI_PROLIF_DOWN,
    ]
    genes: list[str] = []
    seen: set[str] = set()
    for g in [*anchors, *pw_genes]:
        if g not in seen:
            seen.add(g)
            genes.append(g)
        if len(genes) >= 220:
            break
    g_len = len(genes)
    m = 44

    # Realistic co-regulated transcriptional factor structure (like real Tahoe/LINCS atlases)
    # so empirical background nulls reflect genuine biological co-expression, not iid noise.
    latent_u = rng.normal(0.0, 1.0, size=(m, 6))
    latent_v = rng.normal(0.0, 1.0, size=(6, g_len))
    de = (0.75 * (latent_u @ latent_v) + rng.normal(0.0, 0.25, size=(m, g_len))).astype(np.float32)

    # Disjoint transcriptional modules for positive biological axes:
    mtor_up, mtor_dn = list(range(25, 50)), list(range(50, 75))
    hdac_up, hdac_dn = list(range(75, 100)), list(range(100, 125))
    abl_up, abl_dn = list(range(125, 150)), list(range(150, 175))

    # Rows 0, 1, 2: Rapalogs sharing scaffold SC_RAPALOG (mimic MTOR KD)
    for r in (0, 1, 2):
        de[r, mtor_up] = 4.2 + rng.normal(0.0, 0.12, size=25)
        de[r, mtor_dn] = -4.2 + rng.normal(0.0, 0.12, size=25)
    # Rows 3, 4: HDAC inhibitors (Vorinostat, Panobinostat)
    for r in (3, 4):
        de[r, hdac_up] = 4.2 + rng.normal(0.0, 0.12, size=25)
        de[r, hdac_dn] = -4.2 + rng.normal(0.0, 0.12, size=25)
    # Rows 5, 6: BCR-ABL TKIs (Imatinib, Dasatinib)
    for r in (5, 6):
        de[r, abl_up] = 4.2 + rng.normal(0.0, 0.12, size=25)
        de[r, abl_dn] = -4.2 + rng.normal(0.0, 0.12, size=25)
    # Row 7: Pan-cytotoxic Bortezomib matching MTOR module strongly + high viability_score & Szalai
    de[7, mtor_up] = 4.5
    de[7, mtor_dn] = -4.5
    for g in SZALAI_STRESS_UP:
        de[7, genes.index(g)] = 5.5
    for g in SZALAI_PROLIF_DOWN:
        de[7, genes.index(g)] = -5.0
    # Rows 8, 9: Inert sunscreens (Octinoxate, Avobenzone) — weak, orthogonal to planted axes
    for r in (8, 9):
        de[r, :] = rng.normal(0.0, 0.05, size=g_len).astype(np.float32)
        de[r, mtor_up + hdac_up + abl_up] = -0.02
        de[r, mtor_dn + hdac_dn + abl_dn] = 0.02

    # Make GPNMB inert across entire catalog (< delta_min=0.05)
    de[:, genes.index("GPNMB")] = rng.uniform(-0.008, 0.008, size=m).astype(np.float32)
    # Tara partial NaN on row 10 inside mtor_up
    de[10, mtor_up[:8]] = np.nan

    # Basal expression: EGFR measured at exact 0.0 (K562-like), last gene Tara not_measured
    basal_mean = np.full(g_len, 2.2, dtype=np.float32)
    basal_frac = np.full(g_len, 0.65, dtype=np.float32)
    basal_mask = np.ones(g_len, dtype=np.bool_)
    basal_mean[genes.index("EGFR")] = 0.0
    basal_frac[genes.index("EGFR")] = 0.0
    basal_mean[-1] = np.nan
    basal_frac[-1] = np.nan
    basal_mask[-1] = False

    # Multi-line stats across 6 cell lines with scale-consistent line noise (matching real ETL)
    cell_lines = ("A549", "MCF7", "HT29", "HEPG2", "A375", "PC3")
    pert_line_measured = np.ones((m, len(cell_lines)), dtype=np.bool_)
    pert_line_measured[1, 4:] = False  # Everolimus measured in 4/6 lines
    pert_line_measured[11, 2:] = False  # BG row measured in 2/6 lines

    pair_p: list[int] = []
    pair_l: list[int] = []
    pair_de_rows: list[np.ndarray] = []
    for p_idx in range(m):
        row_scale = float(np.nanstd(de[p_idx]))
        line_sigma = 0.15 * row_scale
        for l_idx in range(len(cell_lines)):
            if pert_line_measured[p_idx, l_idx]:
                pair_p.append(p_idx)
                pair_l.append(l_idx)
                pair_de_rows.append(
                    (de[p_idx] + rng.normal(0.0, line_sigma, size=g_len)).astype(np.float16)
                )
    cl_stats = CellLineStatsLayer(
        cell_lines=cell_lines,
        perturbation_line_measured=pert_line_measured,
        pair_perturbation_idx=np.asarray(pair_p, dtype=np.int32),
        pair_line_idx=np.asarray(pair_l, dtype=np.int32),
        pair_de=np.vstack(pair_de_rows),
        line_gene_indices=np.arange(g_len, dtype=np.int32),
    )

    spec_rows: list[tuple[str, str, str, str, tuple[str, ...], ViabilityRowInput]] = [
        (
            "sanity_sirolimus_5uM",
            "Sirolimus (5 uM)",
            "SC_RAPALOG",
            "MTOR inhibitor",
            ("MTOR",),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.04, 0.22),
        ),
        (
            "sanity_everolimus_5uM",
            "Everolimus (5 uM)",
            "SC_RAPALOG",
            "MTOR inhibitor",
            ("MTOR",),
            ViabilityRowInput("not_measured"),
        ),
        (
            "sanity_temsirolimus_5uM",
            "Temsirolimus (5 uM)",
            "SC_RAPALOG",
            "MTOR inhibitor",
            ("MTOR",),
            ViabilityRowInput("not_measured"),
        ),
        (
            "sanity_vorinostat_5uM",
            "Vorinostat (5 uM)",
            "SC_HDAC_1",
            "HDAC inhibitor",
            ("HDAC1",),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.18, 0.55),
        ),
        (
            "sanity_panobinostat_0.5uM",
            "Panobinostat (0.5 uM)",
            "SC_HDAC_2",
            "HDAC inhibitor",
            ("HDAC1",),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.25, 0.60),
        ),
        (
            "sanity_imatinib_5uM",
            "Imatinib (5 uM)",
            "SC_ABL_1",
            "BCR-ABL TKI",
            ("ABL1",),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.08, 0.90),
        ),
        (
            "sanity_dasatinib_0.5uM",
            "Dasatinib (0.5 uM)",
            "SC_ABL_2",
            "BCR-ABL TKI",
            ("ABL1",),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.15, 0.85),
        ),
        (
            "sanity_bortezomib_5uM",
            "Bortezomib (5 uM)",
            "SC_PANTOX",
            "Proteasome inhibitor",
            (),
            ViabilityRowInput("measured", "emeraldbay_5d", 1.55, 0.05),
        ),
        (
            "sanity_octinoxate_5uM",
            "Octinoxate (5 uM)",
            "SC_SUN_1",
            "UV filter / sunscreen",
            (),
            ViabilityRowInput("not_measured"),
        ),
        (
            "sanity_avobenzone_5uM",
            "Avobenzone (5 uM)",
            "SC_SUN_2",
            "UV filter / sunscreen",
            (),
            ViabilityRowInput("not_measured"),
        ),
    ]

    perts: list[PackPerturbationInput] = []
    viab: list[ViabilityRowInput] = []
    for pid, nm, sc, moa, tgts, vrow in spec_rows:
        perts.append(
            PackPerturbationInput(
                perturbation_id=pid,
                name=nm,
                modality="small_molecule",
                dose_um=0.5 if "0.5uM" in pid else 5.0,
                scaffold_cluster_id=sc,
                moa=moa,
                clinical_phase="Approved",
                known_targets=tgts,
            )
        )
        viab.append(vrow)

    for i in range(len(spec_rows), m):
        perts.append(
            PackPerturbationInput(
                perturbation_id=f"sanity_bg_{i}_5uM",
                name=f"Background Compound {i} (5 uM)",
                modality="small_molecule",
                dose_um=5.0,
                scaffold_cluster_id=f"SC_BG_{i}",
                moa=f"Background MoA {i % 7}",
                clinical_phase="Phase 2",
            )
        )
        viab.append(ViabilityRowInput("not_measured"))

    PackBuilder().build(
        pack_id="ci_sanity_atlas",
        version="0.2.0",
        output_dir=tmp_dir,
        gene_de=de,
        genes=genes,
        perturbations=perts,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="PhenoCel CI Biological Sanity Fixture",
        cell_lines=cell_lines,
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        cell_line_stats=cl_stats,
        viability_rows=viab,
        szalai_hook=make_szalai_hook(),
        null_builder_hook=make_null_builder_hook(
            top_n=30,
            min_bg_size=5,
            genes=genes,
            pathway_min_shared=5,
        ),
        pathway_activity_hook=make_pathway_activity_hook(),
        gene_namespace="symbol",
    )
    return tmp_dir


def test_sanity_tara_not_measured_never_zero_and_no_silent_substitution(
    sanity_pack_dir: Path,
) -> None:
    """Tara Rule: NaN != 0.0 across genes, lines, basal, and viability; missing line raises."""
    with PackStore() as store:
        pack = store.open_dir(sanity_pack_dir, verify_sha256=True)
        genes = pack.gene_metadata.hgnc_symbol
        scorer = PackScorerV2()

        # Basal: EGFR is measured == 0.0; last gene is not_measured == None
        st_egfr, mean_egfr, _ = pack.gene_basal("EGFR")
        st_last, mean_last, _ = pack.gene_basal(genes[-1])
        assert (st_egfr, mean_egfr) == ("measured", 0.0)
        assert (st_last, mean_last) == ("not_measured", None)

        # Row 10 has 8 NaNs in genes[25:33]; row 0 has 0 NaNs
        lfc = {genes[i]: 2.0 for i in range(25, 50)} | {genes[i]: -2.0 for i in range(50, 75)}
        resp = scorer.reverse_disease_signature(
            pack,
            lfc_map=lfc,
            direction="mimic",
            strict_sign=False,
            top_k=44,
            allow_low_signal=True,
        )
        by_id = {r.perturbation_id: r for r in resp.results}
        assert by_id["sanity_sirolimus_5uM"].n_genes_measured == 50
        assert by_id["sanity_bg_10_5uM"].n_genes_measured == 42
        assert by_id["sanity_sirolimus_5uM"].consensus is not None
        assert by_id["sanity_sirolimus_5uM"].consensus.n_lines_measured == 6
        assert by_id["sanity_everolimus_5uM"].consensus is not None
        assert by_id["sanity_everolimus_5uM"].consensus.n_lines_measured == 4
        assert by_id["sanity_everolimus_5uM"].viability.viability_status == "not_measured"
        assert by_id["sanity_everolimus_5uM"].viability.viability_score is None

        # Zero silent substitution on missing cell line, dose, or pan-line-only pathway_ulm subset
        with pytest.raises(CoverageError):
            scorer.reverse_disease_signature(pack, lfc_map=lfc, cell_lines=["UNKNOWN_LINE_99"])
        with pytest.raises(CoverageError):
            scorer.reverse_disease_signature(pack, lfc_map=lfc, dose_um=42.0)
        with pytest.raises(CoverageError):
            scorer.reverse_disease_signature(
                pack,
                lfc_map=lfc,
                cell_lines=["A549"],
                rank_metric="pathway_ulm",
            )


def test_sanity_abstention_mode_c_and_null_noise(sanity_pack_dir: Path) -> None:
    """GPNMB:up inert, EGFR:down basal=0.0, and null noise MUST abstain (never tau>=90)."""
    with PackStore() as store:
        pack = store.open_dir(sanity_pack_dir)
        genes = pack.gene_metadata.hgnc_symbol
        scorer = PackScorerV2()

        r_gpnmb = scorer.find_target_modulators(pack, {"GPNMB": "up"})
        assert r_gpnmb.confidence.status == "abstain"
        assert r_gpnmb.results == []
        assert "low_dynamic_range" in r_gpnmb.confidence.reasons

        r_egfr = scorer.find_target_modulators(pack, {"EGFR": "down"})
        assert r_egfr.confidence.status == "abstain"
        assert r_egfr.results == []
        assert "target_unexpressed" in r_egfr.confidence.reasons

        # Null noise signature (genes uncorrelated with planted axes)
        rng = np.random.default_rng(999)
        noise_lfc = {genes[i]: float(rng.normal(0.0, 0.5)) for i in range(175, 215)}
        r_noise = scorer.reverse_disease_signature(pack, lfc_map=noise_lfc)
        assert r_noise.confidence.status == "abstain"
        assert r_noise.results == []
        assert "below_null_floor" in r_noise.confidence.reasons

        # Pathway-space ULM null noise MUST also abstain (never tau=+-100 / status='high')
        r_noise_pw = scorer.reverse_disease_signature(
            pack, lfc_map=noise_lfc, rank_metric="pathway_ulm"
        )
        assert r_noise_pw.confidence.status == "abstain"
        assert r_noise_pw.results == []


def test_sanity_biological_positive_controls_and_scaffold_collapse(
    sanity_pack_dir: Path,
) -> None:
    """MTOR/HDAC1/ABL1 recover canonical classes; scaffold collapse works; zero sunscreens Top-5."""
    with PackStore() as store:
        pack = store.open_dir(sanity_pack_dir)
        genes = pack.gene_metadata.hgnc_symbol
        scorer = PackScorerV2()
        sunscreens = {"sanity_octinoxate_5uM", "sanity_avobenzone_5uM"}

        # 1) MTOR axis -> rapalogs in Top-3; scaffold collapse merges all 3 into 1 representative
        mtor_sig = {genes[i]: 3.5 for i in range(25, 50)} | {
            genes[i]: -3.5 for i in range(50, 75)
        }
        r_mtor = scorer.reverse_disease_signature(
            pack,
            lfc_map=mtor_sig,
            direction="mimic",
            indication_context="non_oncology",
            collapse_by="scaffold",
            top_k=5,
        )
        assert r_mtor.confidence.status != "abstain"
        assert r_mtor.results[0].scaffold_cluster_id == "SC_RAPALOG"
        assert r_mtor.results[0].cluster_size == 3
        assert "sanity_bortezomib_5uM" not in {r.perturbation_id for r in r_mtor.results}
        assert sunscreens.isdisjoint({r.perturbation_id for r in r_mtor.results[:5]})

        # Oncology keeps bortezomib transparently (never silent exclusion)
        r_mtor_onc = scorer.reverse_disease_signature(
            pack, lfc_map=mtor_sig, direction="mimic", indication_context="oncology", top_k=5
        )
        assert "sanity_bortezomib_5uM" in {r.perturbation_id for r in r_mtor_onc.results}

        # 2) HDAC1 axis -> HDAC inhibitors Top-2; zero sunscreens
        hdac_sig = {genes[i]: 3.5 for i in range(75, 100)} | {
            genes[i]: -3.5 for i in range(100, 125)
        }
        r_hdac = scorer.reverse_disease_signature(
            pack, lfc_map=hdac_sig, direction="mimic", top_k=5
        )
        assert r_hdac.confidence.status != "abstain"
        assert {r.perturbation_id for r in r_hdac.results[:2]} == {
            "sanity_vorinostat_5uM",
            "sanity_panobinostat_0.5uM",
        }
        assert sunscreens.isdisjoint({r.perturbation_id for r in r_hdac.results[:5]})

        # 3) ABL1 axis -> BCR-ABL TKIs Top-2; zero sunscreens
        abl_sig = {genes[i]: 3.5 for i in range(125, 150)} | {
            genes[i]: -3.5 for i in range(150, 175)
        }
        r_abl = scorer.reverse_disease_signature(
            pack, lfc_map=abl_sig, direction="mimic", top_k=5
        )
        assert r_abl.confidence.status != "abstain"
        assert {r.perturbation_id for r in r_abl.results[:2]} == {
            "sanity_imatinib_5uM",
            "sanity_dasatinib_0.5uM",
        }
        assert sunscreens.isdisjoint({r.perturbation_id for r in r_abl.results[:5]})


def test_sanity_commercial_safe_purity_and_zero_outbound_sockets(
    sanity_pack_dir: Path,
) -> None:
    """Bundled collections are 100% commercial_safe; functional + scoring open 0 HTTP sockets."""
    assert verify_bundled_collections_integrity() is True
    manifest = load_bundled_manifest()
    assert manifest["license_tier"] == "commercial_safe"
    assert manifest["tf_zero_taint_audit"]["n_sa_nc_gpl_afl_edges"] == 0

    orig_socket = socket.socket

    def _forbid_socket(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Air-gapped violation: outbound network socket attempted!")

    socket.socket = _forbid_socket  # type: ignore[misc]
    try:
        with PackStore() as store:
            pack = store.open_dir(sanity_pack_dir, verify_sha256=True)
            genes = pack.gene_metadata.hgnc_symbol
            scorer = PackScorerV2()
            sig = {genes[i]: 3.0 for i in range(25, 50)} | {
                genes[i]: -3.0 for i in range(50, 75)
            }
            resp = scorer.reverse_disease_signature(
                pack, lfc_map=sig, direction="mimic", compute_functional_pathways=True
            )
            assert resp.provenance.air_gapped is True
            assert resp.provenance.license_tier == "commercial_safe"
            exp = scorer.score_single_row(
                pack,
                "sanity_sirolimus_5uM",
                mode="mode_b_reversal",
                lfc_map=sig,
                direction="mimic",
            )
            assert exp.provenance.air_gapped is True
    finally:
        socket.socket = orig_socket  # type: ignore[misc]


_HAS_LOCAL_PACKS = all(
    (LOCAL_PACK_ROOT / pid / "0.2.0" / "manifest.json").is_file()
    for pid in LOCAL_PACK_IDS
)


@pytest.mark.skipif(
    not _HAS_LOCAL_PACKS,
    reason="Compiled local Pack v2 atlases not present in .cache/packs/v0.2/ (skipped in CI)",
)
def test_sanity_local_compiled_packs_v2_hooks_latency_and_controls() -> None:
    """Validate all 4 compiled local packs: SHA-256, V2-S4 hooks, latency, and real biology."""
    scorer = PackScorerV2()
    with PackStore(max_entries=4, max_memory_mb=640) as store:
        packs = {}
        for pid in LOCAL_PACK_IDS:
            pdir = LOCAL_PACK_ROOT / pid / "0.2.0"
            rep = verify_pack_integrity(pdir, full_sha256=True)
            assert rep.ok, f"{pid} integrity failed: {rep.mismatches}"
            p = store.open_dir(pdir, verify_sha256=False)
            assert p.raw_manifest["extra_metadata"].get("v2_s4_hooks_pending") is False
            assert "pathway_activity" in p.layers_available
            assert p.pathway_activity is not None and p.pathway_activity.scores.shape[1] == 64
            assert p.raw_manifest["null_config"].get("status") == "computed"
            packs[pid] = p

        tahoe = packs["tahoe_100m_full"]
        k562 = packs["replogle_k562"]

        # Standard pan-genome query latency (< 2s) and multi-line consensus (< 10s)
        k562_genes = k562.gene_metadata.hgnc_symbol
        mtor_idx = k562.row_of("replogle_k562_MTOR")
        mtor_vals, mtor_mask = k562.gene_de_row(mtor_idx)
        mtor_lfc = {
            k562_genes[j]: float(mtor_vals[j])
            for j in np.flatnonzero(mtor_mask).tolist()
        }

        t0 = time.perf_counter()
        resp_pan = scorer.reverse_disease_signature(
            tahoe,
            lfc_map=mtor_lfc,
            direction="mimic",
            use_multiline_consensus=False,
            collapse_by="scaffold",
            top_k=15,
            allow_low_signal=True,
        )
        dt_pan = time.perf_counter() - t0
        assert dt_pan < 2.0, f"Standard Tahoe query too slow: {dt_pan:.2f}s"
        assert resp_pan.results and resp_pan.confidence.status != "abstain"

        t1 = time.perf_counter()
        resp_ml = scorer.reverse_disease_signature(
            tahoe,
            lfc_map=mtor_lfc,
            direction="mimic",
            use_multiline_consensus=True,
            collapse_by="scaffold",
            top_k=15,
            allow_low_signal=True,
        )
        dt_ml = time.perf_counter() - t1
        assert dt_ml < 10.0, f"Multi-line Tahoe query too slow: {dt_ml:.2f}s"

        # Real biological check: MTOR KD phenocopies MTOR/rapalog inhibitors in Top-15
        top_text = " ".join(
            f"{(r.moa or '').lower()} {r.name.lower()}" for r in resp_ml.results[:5]
        )
        mtor_tokens = ("mtor", "rapamycin", "everolimus", "sirolimus", "azd-8055")
        assert any(tok in top_text for tok in mtor_tokens), (
            f"Expected mTOR inhibitor in Top-5 for Replogle MTOR KD; "
            f"got: {[r.name for r in resp_ml.results[:5]]}"
        )
        assert resp_ml.results[0].consensus is not None
        assert resp_ml.results[0].consensus.n_lines_measured > 0

        # Real null-noise abstention on Tahoe (default multi-line, pan, AND pathway_ulm)
        rng = np.random.default_rng(777)
        t_genes = tahoe.gene_metadata.hgnc_symbol
        noise_map = {t_genes[i]: float(rng.normal(0.0, 1.0)) for i in range(0, 500)}
        resp_noise = scorer.reverse_disease_signature(tahoe, lfc_map=noise_map)
        assert resp_noise.confidence.status == "abstain"
        assert resp_noise.results == []

        assert "pathway_ulm" in tahoe.raw_manifest["null_config"]["metrics"]
        q_pw_tahoe = tahoe.null_quantiles("pathway_ulm")
        assert q_pw_tahoe.shape == (tahoe.n_perturbations, 301)
        resp_noise_pw = scorer.reverse_disease_signature(
            tahoe,
            lfc_map=noise_map,
            rank_metric="pathway_ulm",
        )
        assert resp_noise_pw.confidence.status == "abstain"
        assert resp_noise_pw.results == []
