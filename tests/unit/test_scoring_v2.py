"""Comprehensive unit tests for PhenoCel v0.2 scoring engine, hooks, and guardrails."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phenocel.functional import load_bundled_collection, make_pathway_activity_hook
from phenocel.packs import (
    CellLineStatsLayer,
    PackBuilder,
    PackPerturbationInput,
    PackStore,
    ViabilityRowInput,
)
from phenocel.schemas import MRNA_VS_ENZYMATIC_NOTICE
from phenocel.scoring import (
    SZALAI_PROLIF_DOWN,
    SZALAI_STRESS_UP,
    CoverageError,
    PackLike,
    PackScorerV2,
    assess_row_viability,
    benjamini_hochberg_masked,
    build_query_vector,
    calibrate_from_direct_background,
    collapse_candidates,
    compute_multiline_consensus_for_query,
    evaluate_query_confidence,
    make_null_builder_hook,
    make_szalai_hook,
    resolve_exclude_pan_cytotoxic,
    row_null_valid_mask,
    score_masked_catalog,
    score_masked_single_row,
)


def _build_rich_v2_pack(tmp_path: Path, *, include_hooks: bool = True) -> Path:
    """Build a realistic Pack v2 with 32 perturbations, 180 genes, multi-line stats, viability."""
    rng = np.random.default_rng(2026)
    col = load_bundled_collection("compact_primary")
    pw_genes = sorted({g for gmap in col.pathway_genes.values() for g in gmap})

    anchor_genes = [
        "MTOR",
        "HDAC1",
        "ABL1",
        "EGFR",
        "GPNMB",
        "TP53",
        "MYC",
        "BCL2",
        "STAT3",
        "PIK3CA",
        *SZALAI_STRESS_UP,
        *SZALAI_PROLIF_DOWN,
    ]
    genes: list[str] = []
    seen: set[str] = set()
    for g in [*anchor_genes, *pw_genes]:
        if g not in seen:
            seen.add(g)
            genes.append(g)
        if len(genes) >= 180:
            break
    g_len = len(genes)
    m = 32

    de = rng.normal(0.0, 0.5, size=(m, g_len)).astype(np.float32)

    # Plant strong biological axes on rows 0..3:
    # Row 0 & Row 1: rapalog analogs sharing scaffold SC_RAPA (reversing disease signature S_A)
    sig_a_up = list(range(20, 45))
    sig_a_down = list(range(45, 70))
    for r in (0, 1):
        de[r, sig_a_up] = -3.8 + rng.normal(0.0, 0.15, size=len(sig_a_up))
        de[r, sig_a_down] = 3.8 + rng.normal(0.0, 0.15, size=len(sig_a_down))
    # Row 2: pan-cytotoxic drug (high viability_score & high Szalai stress) also matching S_A
    de[2, sig_a_up] = -4.2
    de[2, sig_a_down] = 4.2
    for g in SZALAI_STRESS_UP:
        de[2, genes.index(g)] = 5.5
    for g in SZALAI_PROLIF_DOWN:
        de[2, genes.index(g)] = -5.0
    # Row 3: driver-selective TKI (EGFR/ABL1) with moderate selectivity, low pan_tox
    de[3, sig_a_up] = -2.8
    de[3, sig_a_down] = 2.8
    de[3, genes.index("MTOR")] = -1.8  # strong Mode C MTOR:down signal

    # Make GPNMB inert across entire catalog (< delta_min=0.05)
    de[:, genes.index("GPNMB")] = rng.uniform(-0.01, 0.01, size=m).astype(np.float32)

    # Inject Tara NaNs on row 30 (too few measured genes -> unmeasured/invalid null row!)
    de[30, 2:] = np.nan
    # Inject partial NaNs on row 5
    de[5, 20:30] = np.nan

    # Basal expression: EGFR measured at exact 0.0, GPNMB measured at 0.5, last gene not_measured
    basal_mean = np.full(g_len, 2.0, dtype=np.float32)
    basal_frac = np.full(g_len, 0.6, dtype=np.float32)
    basal_mask = np.ones(g_len, dtype=np.bool_)
    basal_mean[genes.index("EGFR")] = 0.0
    basal_frac[genes.index("EGFR")] = 0.0
    basal_mean[genes.index("GPNMB")] = 0.5
    basal_mean[-1] = np.nan
    basal_frac[-1] = np.nan
    basal_mask[-1] = False

    # Cell line stats over 5 lines and first 120 genes (G_sub=120)
    cell_lines = ("LUNG_A549", "BREAST_MCF7", "BOWEL_HT29", "LIVER_HEPG2", "SKIN_A375")
    g_sub = 120
    line_gene_indices = np.arange(g_sub, dtype=np.int32)
    pert_line_measured = np.ones((m, len(cell_lines)), dtype=np.bool_)
    pert_line_measured[1, 3:] = False  # row 1 measured in only 3/5 lines
    pert_line_measured[31, :] = False  # row 31 has 0 lines measured

    pair_p: list[int] = []
    pair_l: list[int] = []
    pair_de_list: list[np.ndarray] = []
    for p_idx in range(m):
        for l_idx in range(len(cell_lines)):
            if pert_line_measured[p_idx, l_idx]:
                pair_p.append(p_idx)
                pair_l.append(l_idx)
                noise = rng.normal(0.0, 0.1, size=g_sub).astype(np.float32)
                pair_de_list.append((de[p_idx, :g_sub] + noise).astype(np.float16))
    cell_line_stats = CellLineStatsLayer(
        cell_lines=cell_lines,
        perturbation_line_measured=pert_line_measured,
        pair_perturbation_idx=np.asarray(pair_p, dtype=np.int32),
        pair_line_idx=np.asarray(pair_l, dtype=np.int32),
        pair_de=np.vstack(pair_de_list),
        line_gene_indices=line_gene_indices,
    )

    perts: list[PackPerturbationInput] = []
    viab_rows: list[ViabilityRowInput] = []
    for i in range(m):
        if i == 0:
            perts.append(
                PackPerturbationInput(
                    perturbation_id="tahoe_sirolimus_5uM",
                    name="Sirolimus (5 uM)",
                    modality="small_molecule",
                    dose_um=5.0,
                    scaffold_cluster_id="SC_RAPA",
                    murcko_scaffold="RAPA_CORE",
                    moa="MTOR inhibitor",
                    clinical_phase="Approved",
                    known_targets=("MTOR",),
                )
            )
            viab_rows.append(
                ViabilityRowInput(
                    viability_status="measured",
                    experimental_source="emeraldbay_5d",
                    viability_score=0.05,
                    selectivity_index=0.15,
                )
            )
        elif i == 1:
            perts.append(
                PackPerturbationInput(
                    perturbation_id="tahoe_everolimus_5uM",
                    name="Everolimus (5 uM)",
                    modality="small_molecule",
                    dose_um=5.0,
                    scaffold_cluster_id="SC_RAPA",
                    murcko_scaffold="RAPA_CORE",
                    moa="MTOR inhibitor",
                    clinical_phase="Approved",
                    known_targets=("MTOR",),
                )
            )
            viab_rows.append(ViabilityRowInput(viability_status="not_measured"))
        elif i == 2:
            perts.append(
                PackPerturbationInput(
                    perturbation_id="tahoe_bortezomib_5uM",
                    name="Bortezomib (5 uM)",
                    modality="small_molecule",
                    dose_um=5.0,
                    scaffold_cluster_id="SC_TOX",
                    moa="Proteasome inhibitor",
                    clinical_phase="Approved",
                )
            )
            viab_rows.append(
                ViabilityRowInput(
                    viability_status="measured",
                    experimental_source="emeraldbay_5d",
                    viability_score=1.45,  # pan_cytotoxic >= 1.0
                    selectivity_index=0.10,
                )
            )
        elif i == 3:
            perts.append(
                PackPerturbationInput(
                    perturbation_id="tahoe_osimertinib_0.5uM",
                    name="Osimertinib (0.5 uM)",
                    modality="small_molecule",
                    dose_um=0.5,
                    scaffold_cluster_id="SC_TKI",
                    moa="EGFR inhibitor",
                    clinical_phase="Approved",
                    known_targets=("EGFR",),
                )
            )
            viab_rows.append(
                ViabilityRowInput(
                    viability_status="measured",
                    experimental_source="emeraldbay_5d",
                    viability_score=0.12,
                    selectivity_index=0.75,  # driver_selective >= 0.40
                )
            )
        else:
            perts.append(
                PackPerturbationInput(
                    perturbation_id=f"tahoe_bg_{i}_5uM",
                    name=f"Background Drug {i} (5 uM)",
                    modality="small_molecule",
                    dose_um=5.0,
                    scaffold_cluster_id=f"SC_BG_{i}",
                    moa=f"MoA_{i % 5}",
                    clinical_phase="Phase 2" if i % 2 == 0 else "Preclinical",
                )
            )
            viab_rows.append(ViabilityRowInput(viability_status="not_measured"))

    out_dir = tmp_path / "rich_v2_pack"
    builder = PackBuilder()
    builder.build(
        pack_id="rich_v2_test",
        version="0.2.0",
        output_dir=out_dir,
        gene_de=de,
        genes=genes,
        perturbations=perts,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="Unit test rich v2 pack",
        cell_lines=cell_lines,
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        cell_line_stats=cell_line_stats,
        viability_rows=viab_rows,
        szalai_hook=make_szalai_hook() if include_hooks else None,
        null_builder_hook=make_null_builder_hook(top_n=30, min_bg_size=5)
        if include_hooks
        else None,
        pathway_activity_hook=make_pathway_activity_hook() if include_hooks else None,
        gene_namespace="symbol",
    )
    return out_dir


def test_ajuste1_null_sentinel_tara_and_invalid_row_handling(tmp_path: Path) -> None:
    """Ajuste #1: sparse row 30 has 0.0 sentinel in .npz, NaN in metadata, and invalid mask."""
    pack_dir = _build_rich_v2_pack(tmp_path, include_hooks=True)
    with PackStore() as store:
        pack = store.open_dir(pack_dir, verify_sha256=True)
        assert isinstance(pack, PackLike)
        q_mat = pack.null_quantiles("wxsum")
        assert bool(np.all(np.isfinite(q_mat)))
        # Row 30 had only 2 finite genes -> invalid background
        assert np.isnan(pack.metadata.promiscuity_score[30])
        assert float(q_mat[30, -1]) == 0.0
        assert 30 in pack.raw_manifest["null_config"]["invalid_row_indices"]

        valid_mask = row_null_valid_mask(pack, q_mat)
        assert bool(valid_mask[30]) is False
        assert bool(valid_mask[0]) is True


def test_tara_masked_scoring_parity_and_spearman_no_nan(tmp_path: Path) -> None:
    """Batch & O(1) scoring match; NaN vs 0.0 changes n_genes_measured; Spearman != NaN."""
    pack_dir = _build_rich_v2_pack(tmp_path, include_hooks=True)
    with PackStore() as store:
        pack = store.open_dir(pack_dir)
        genes = pack.gene_metadata.hgnc_symbol
        lfc = {genes[i]: 2.5 for i in range(20, 45)} | {genes[i]: -2.5 for i in range(45, 70)}
        lfc[genes[10]] = float("nan")  # Tara: non-finite query value -> not_measured_genes

        q = build_query_vector(genes, lfc_map=lfc, top_n=25)
        assert genes[10] in q.not_measured_genes
        assert q.n_matched_genes == 50

        cat = score_masked_catalog(q, pack.gene_de, compute_spearman=True)
        # Row 5 has 10 NaNs inside 20..29 -> n_genes_measured must be 40, not 50!
        assert int(cat["n_genes_measured"][0]) == 50
        assert int(cat["n_genes_measured"][5]) == 40
        assert np.isnan(cat["wxsum"][30])  # below n_min_eval

        # O(1) single-row parity with batch
        row0, _ = pack.gene_de_row(0)
        s0 = score_masked_single_row(q, row0, direction="reverse", gene_vocab=genes)
        assert math.isclose(s0.wxsum or 0.0, float(cat["wxsum"][0]), rel_tol=1e-6, abs_tol=1e-7)
        assert math.isclose(s0.wxcos or 0.0, float(cat["wxcos"][0]), rel_tol=1e-6, abs_tol=1e-7)
        assert math.isclose(s0.xsum or 0.0, float(cat["xsum"][0]), rel_tol=1e-6, abs_tol=1e-7)
        assert s0.spearman is not None and s0.spearman < -0.5

        # Constant row -> Spearman must return None (never NaN)
        const_row = np.ones(pack.n_genes, dtype=np.float32)
        sc = score_masked_single_row(q, const_row, direction="reverse", gene_vocab=genes)
        assert sc.spearman is None


def test_multiline_consensus_ajuste3_and_zero_silent_substitution(tmp_path: Path) -> None:
    """Consensus reports L_k; missing line raises CoverageError; Ajuste #3 abstains."""
    pack_dir = _build_rich_v2_pack(tmp_path, include_hooks=True)
    with PackStore() as store:
        pack = store.open_dir(pack_dir)
        genes = pack.gene_metadata.hgnc_symbol
        scorer = PackScorerV2()

        # 1) Missing cell line or dose MUST raise CoverageError (zero silent substitution)
        lfc = {genes[i]: 3.0 for i in range(20, 45)} | {genes[i]: -3.0 for i in range(45, 70)}
        with pytest.raises(CoverageError):
            scorer.reverse_disease_signature(pack, lfc_map=lfc, cell_lines=["NONEXISTENT_LINE"])
        with pytest.raises(CoverageError):
            scorer.reverse_disease_signature(pack, lfc_map=lfc, dose_um=999.0)

        # 2) Valid multi-line query: row 0 has 5/5 lines, row 1 has 3/5 lines, row 31 has 0/5
        q = build_query_vector(genes, lfc_map=lfc, top_n=25)
        cons = compute_multiline_consensus_for_query(q, pack, metric="wxsum", direction="reverse")
        assert cons.used_cell_line_stats is True
        assert int(cons.n_lines_measured[0]) == 5
        assert int(cons.n_lines_measured[1]) == 3
        assert int(cons.n_lines_measured[31]) == 0
        assert np.isnan(cons.support_fraction[31])
        assert np.isnan(cons.sign_agreement[31])

        # 3) Ajuste #3: query exclusively on genes 130..175 (OUTSIDE G_sub=120)
        lfc_out = {genes[i]: 2.5 for i in range(130, 150)} | {
            genes[i]: -2.5 for i in range(150, 170)
        }
        # Without explicit cell_lines -> degrades cleanly to full-genome gene_de (consensus=None)
        resp_pan = scorer.reverse_disease_signature(
            pack, lfc_map=lfc_out, allow_low_signal=True, top_k=5
        )
        assert any(
            "cell_line_stats" in w.lower() or "full-genome" in w.lower()
            for w in resp_pan.warnings
        )
        if resp_pan.results:
            assert resp_pan.results[0].consensus is None

        # With explicit cell_lines -> MUST abstain (low_gene_overlap), NEVER fall back!
        resp_sub = scorer.reverse_disease_signature(
            pack,
            lfc_map=lfc_out,
            cell_lines=["LUNG_A549", "BREAST_MCF7"],
        )
        assert resp_sub.confidence.status == "abstain"
        assert "low_gene_overlap" in resp_sub.confidence.reasons
        assert resp_sub.results == []


def test_ajuste4_and_decision2_viability_and_indication_policies(tmp_path: Path) -> None:
    """Ajuste #4 (Szalai visible + driver_selective) & Decision #2 (non_oncology filter)."""
    pack_dir = _build_rich_v2_pack(tmp_path, include_hooks=True)
    with PackStore() as store:
        pack = store.open_dir(pack_dir)
        genes = pack.gene_metadata.hgnc_symbol
        scorer = PackScorerV2()

        assert resolve_exclude_pan_cytotoxic("oncology", None) is False
        assert resolve_exclude_pan_cytotoxic("unspecified", None) is False
        assert resolve_exclude_pan_cytotoxic("non_oncology", None) is True
        assert resolve_exclude_pan_cytotoxic("non_oncology", False) is False

        # Row 2 (pan_cytotoxic measured): Szalai axes ALSO populated (Ajuste #4)
        v_tox_onc, is_pan_onc = assess_row_viability(pack, 2, indication_context="oncology")
        assert v_tox_onc.viability_status == "measured"
        assert v_tox_onc.severity == "high"
        assert is_pan_onc is True
        assert v_tox_onc.szalai_acute_stress_z is not None and v_tox_onc.szalai_acute_stress_z > 2.0
        assert v_tox_onc.szalai_prolif_arrest_z is not None

        # Row 3 (driver_selective measured): severity='none' in oncology, 'moderate' in non_oncology
        v_drv_onc, is_pan_drv = assess_row_viability(pack, 3, indication_context="oncology")
        v_drv_non, is_pan_drv_non = assess_row_viability(pack, 3, indication_context="non_oncology")
        assert v_drv_onc.severity == "none"
        assert is_pan_drv is False
        assert v_drv_non.severity == "moderate"
        assert is_pan_drv_non is False

        # Row 1 (not_measured viability): experimental fields strictly None
        v_unm, _ = assess_row_viability(pack, 1, indication_context="unspecified")
        assert v_unm.viability_status == "not_measured"
        assert v_unm.experimental_source is None
        assert v_unm.viability_score is None
        assert v_unm.selectivity_index is None

        # Decision #2: oncology keeps bortezomib; non_oncology excludes it + logs warning
        lfc = {genes[i]: 3.5 for i in range(20, 45)} | {genes[i]: -3.5 for i in range(45, 70)}
        resp_onc = scorer.reverse_disease_signature(
            pack, lfc_map=lfc, indication_context="oncology", top_k=10, allow_low_signal=True
        )
        ids_onc = [r.perturbation_id for r in resp_onc.results]
        assert "tahoe_bortezomib_5uM" in ids_onc

        resp_non = scorer.reverse_disease_signature(
            pack, lfc_map=lfc, indication_context="non_oncology", top_k=10, allow_low_signal=True
        )
        ids_non = [r.perturbation_id for r in resp_non.results]
        assert "tahoe_bortezomib_5uM" not in ids_non
        assert any(
            "pan-cytotoxic" in w.lower() or "excluded" in w.lower()
            for w in resp_non.warnings
        )


def test_ajuste2_directional_null_floor_and_scaffold_collapse(tmp_path: Path) -> None:
    """Ajuste #2 directional abstention when only opposite-sign hits exist + scaffold collapse."""
    conf_no_aligned = evaluate_query_confidence(
        mode="mode_b_reversal",
        n_genes_input=50,
        n_genes_measured=50,
        query_coverage=1.0,
        aligned_taus=(),
        fdr_bhs=(),
    )
    assert conf_no_aligned.status == "abstain"
    assert "below_null_floor" in conf_no_aligned.reasons

    # Conjunction preserves high-tau hits in small packs where fdr_bh > 0.25
    conf_small_pack = evaluate_query_confidence(
        mode="mode_b_reversal",
        n_genes_input=50,
        n_genes_measured=50,
        query_coverage=1.0,
        aligned_taus=(92.0,),
        fdr_bhs=(0.35,),
    )
    assert conf_small_pack.status != "abstain"

    # Low aligned tau AND high FDR triggers abstain
    conf_noise = evaluate_query_confidence(
        mode="mode_b_reversal",
        n_genes_input=50,
        n_genes_measured=50,
        query_coverage=1.0,
        aligned_taus=(65.0,),
        fdr_bhs=(0.80,),
    )
    assert conf_noise.status == "abstain"
    assert "below_null_floor" in conf_noise.reasons

    # End-to-end scaffold collapse on rapalogs (rows 0 & 1 share SC_RAPA)
    pack_dir = _build_rich_v2_pack(tmp_path, include_hooks=True)
    with PackStore() as store:
        pack = store.open_dir(pack_dir)
        genes = pack.gene_metadata.hgnc_symbol
        scorer = PackScorerV2()
        lfc = {genes[i]: 3.5 for i in range(20, 45)} | {genes[i]: -3.5 for i in range(45, 70)}
        resp = scorer.reverse_disease_signature(
            pack,
            lfc_map=lfc,
            collapse_by="scaffold",
            indication_context="non_oncology",
            top_k=10,
            allow_low_signal=True,
        )
        rapa_hits = [r for r in resp.results if r.scaffold_cluster_id == "SC_RAPA"]
        assert len(rapa_hits) == 1
        assert rapa_hits[0].cluster_size == 2
        # Verify AlphaFold Kinome UniProt + kinase_family propagation on MTOR target
        assert "MTOR" in rapa_hits[0].known_target_kinase_families
        assert rapa_hits[0].known_target_kinase_families["MTOR"] == "ser_thr"
        assert "MTOR" in rapa_hits[0].known_target_uniprot_ids


def test_mode_c_moderated_abstention_and_o1_single_row(tmp_path: Path) -> None:
    """Mode C abstains on GPNMB:up (inert) and EGFR:down (basal=0.0), succeeds on MTOR:down."""
    pack_dir = _build_rich_v2_pack(tmp_path, include_hooks=True)
    with PackStore() as store:
        pack = store.open_dir(pack_dir)
        scorer = PackScorerV2()

        # 1) Inert GPNMB:up -> low_dynamic_range -> abstain, results=[]
        resp_gpnmb = scorer.find_target_modulators(pack, {"GPNMB": "up"})
        assert resp_gpnmb.confidence.status == "abstain"
        assert "low_dynamic_range" in resp_gpnmb.confidence.reasons
        assert resp_gpnmb.results == []
        assert len(resp_gpnmb.target_basal_summaries) == 1
        assert resp_gpnmb.target_basal_summaries[0].low_dynamic_range_alert is True
        assert (
            resp_gpnmb.target_basal_summaries[0].mrna_vs_enzymatic_notice
            == MRNA_VS_ENZYMATIC_NOTICE
        )

        # 2) EGFR:down with basal_status='measured' and basal_mean_expr=0.0 -> abstain
        resp_egfr = scorer.find_target_modulators(pack, {"EGFR": "down"})
        assert resp_egfr.confidence.status == "abstain"
        assert "target_unexpressed" in resp_egfr.confidence.reasons
        assert resp_egfr.results == []
        assert resp_egfr.target_basal_summaries[0].basal_status == "measured"
        assert resp_egfr.target_basal_summaries[0].basal_mean_expr == 0.0
        assert resp_egfr.target_basal_summaries[0].kinase_family == "tyrosine"

        # 3) Missing gene -> target_not_measured -> abstain
        resp_miss = scorer.find_target_modulators(pack, {"FAKE_GENE_XYZ": "down"})
        assert resp_miss.confidence.status == "abstain"
        assert "target_not_measured" in resp_miss.confidence.reasons
        assert resp_miss.target_basal_summaries[0].basal_status == "not_measured"
        assert resp_miss.target_basal_summaries[0].basal_mean_expr is None

        # 4) Active MTOR:down -> recovers row 3 (strong -1.8 LFC on MTOR) + O(1) explain parity
        resp_mtor = scorer.find_target_modulators(pack, {"MTOR": "down"}, top_k=5)
        assert resp_mtor.confidence.status != "abstain"
        assert resp_mtor.results[0].perturbation_id == "tahoe_osimertinib_0.5uM"
        assert resp_mtor.target_basal_summaries[0].kinase_family == "ser_thr"
        assert resp_mtor.target_basal_summaries[0].uniprot_id is not None

        exp_c = scorer.score_single_row(
            pack,
            "tahoe_osimertinib_0.5uM",
            mode="mode_c_target_modulation",
            target_genes={"MTOR": "down"},
        )
        assert exp_c.candidate.target_specificity_score is not None
        assert math.isclose(
            exp_c.candidate.target_specificity_score,
            resp_mtor.results[0].target_specificity_score or 0.0,
            rel_tol=1e-6,
        )


def test_szalai_hook_crispr_only_returns_nan_and_direct_fdr_math() -> None:
    """CRISPR-only pack gets Tara NaN Szalai; direct calibration + BH-FDR work on finite."""
    genes = tuple(list(SZALAI_STRESS_UP) + list(SZALAI_PROLIF_DOWN) + [f"G{i}" for i in range(10)])
    de = np.random.default_rng(0).normal(0.0, 1.0, size=(10, len(genes))).astype(np.float32)
    mods = tuple("crispr_knockdown" for _ in range(10))
    sz = make_szalai_hook()(de, genes, mods)  # type: ignore[arg-type]
    assert bool(np.all(np.isnan(sz.acute_stress_z)))
    assert bool(np.all(np.isnan(sz.prolif_arrest_z)))
    assert sz.szalai_panel["status"] == "not_applicable_no_small_molecules"

    # Masked BH-FDR strictly over M_eval
    p_in = np.array([0.001, np.nan, 0.02, 0.50, np.nan], dtype=np.float64)
    q_out = benjamini_hochberg_masked(p_in)
    assert np.isnan(q_out[1]) and np.isnan(q_out[4])
    assert math.isclose(float(q_out[0]), 0.003, rel_tol=1e-9)
    assert math.isclose(float(q_out[2]), 0.03, rel_tol=1e-9)
    assert math.isclose(float(q_out[3]), 0.50, rel_tol=1e-9)

    # Direct background calibration
    rng = np.random.default_rng(1)
    bg = np.abs(rng.normal(0.0, 1.0, size=(40, 4)))
    res = calibrate_from_direct_background(np.array([4.5, -0.1, np.nan, 0.0]), bg)
    assert res["tau"][0] > 95.0
    assert np.isnan(res["tau"][2])
    assert res["tau"][3] == 0.0

    # Collapse helper sanity with none/moa
    assert collapse_candidates([], collapse_by="none") == ([], {})


def test_r1_block1_pathway_ulm_null_and_catalog_fallback_confidence_cap(
    tmp_path: Path,
) -> None:
    """BLOCK-1: pathway_ulm precomputes empirical null & catalog fallback caps at 'low'."""
    from phenocel.functional import load_bundled_collection, make_pathway_activity_hook

    # 1) evaluate_query_confidence caps catalog_percentile_fallback at 'low' (never 'high'/'mod')
    conf_fb = evaluate_query_confidence(
        mode="mode_b_reversal",
        n_genes_input=100,
        n_genes_measured=100,
        query_coverage=1.0,
        aligned_taus=[100.0],
        fdr_bhs=(),
        calibration_method="catalog_percentile_fallback",
    )
    assert conf_fb.status == "low"
    assert "catalog-percentile fallback" in conf_fb.advisory_note.lower()

    # 2) Pack without empirical null (background_n=0) never emits 'high' or 'moderate'
    no_null_dir = tmp_path / "no_null_pack"
    genes_small = [f"G{i}" for i in range(60)]
    rng = np.random.default_rng(77)
    de_small = rng.normal(0.0, 1.0, size=(12, 60)).astype(np.float32)
    perts_small = [
        PackPerturbationInput(
            perturbation_id=f"d_{i}", name=f"Drug {i}", modality="small_molecule", dose_um=1.0
        )
        for i in range(12)
    ]
    PackBuilder().build(
        pack_id="no_null_test",
        version="0.2.0",
        output_dir=no_null_dir,
        gene_de=de_small,
        genes=genes_small,
        perturbations=perts_small,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="Test",
        gene_namespace="symbol",
    )
    with PackStore() as store:
        p_nn = store.open_dir(no_null_dir)
        scorer = PackScorerV2()
        q_lfc = {genes_small[i]: float(rng.normal(0.0, 1.0)) for i in range(60)}
        r_nn = scorer.reverse_disease_signature(
            p_nn, lfc_map=q_lfc, compute_functional_pathways=False
        )
        assert r_nn.confidence.status in ("low", "abstain")
        assert r_nn.confidence.status not in ("high", "moderate")

    # 3) make_null_builder_hook with pathway_scores / genes emits q_pathway_ulm in .npz
    col = load_bundled_collection("compact_primary")
    # Pick genes spanning >= 15 pathways (at least 10 genes per pathway)
    pw_genes_list: list[str] = []
    seen_g: set[str] = set()
    for pid in col.pathway_ids[:20]:
        for g in sorted(col.pathway_genes[pid]):
            if g not in seen_g:
                seen_g.add(g)
                pw_genes_list.append(g)
        if len(pw_genes_list) >= 350:
            break
    de_pw = rng.normal(0.0, 1.0, size=(20, len(pw_genes_list))).astype(np.float32)
    perts_pw = [
        PackPerturbationInput(
            perturbation_id=f"p_{i}", name=f"Pert {i}", modality="small_molecule", dose_um=1.0
        )
        for i in range(20)
    ]
    pw_pack_dir = tmp_path / "pw_null_pack"
    PackBuilder().build(
        pack_id="pw_null_test",
        version="0.2.0",
        output_dir=pw_pack_dir,
        gene_de=de_pw,
        genes=pw_genes_list,
        perturbations=perts_pw,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="Test",
        null_builder_hook=make_null_builder_hook(
            top_n=30,
            min_bg_size=5,
            genes=pw_genes_list,
            pathway_min_shared=5,
        ),
        pathway_activity_hook=make_pathway_activity_hook(),
        gene_namespace="symbol",
    )
    with PackStore() as store:
        p_pw = store.open_dir(pw_pack_dir, verify_sha256=True)
        q_pw = p_pw.null_quantiles("pathway_ulm")
        assert q_pw.shape == (20, 301)
        assert bool(np.all(np.isfinite(q_pw)))
        assert "pathway_ulm" in p_pw.raw_manifest["null_config"]["metrics"]


def test_r1_block2_mode_c_single_row_honest_tau_and_summary(tmp_path: Path) -> None:
    """BLOCK-2: Mode C O(1) never fabricates tau=100/'high' or catalog low_dynamic_range_alert."""
    pdir = _build_rich_v2_pack(tmp_path)
    with PackStore() as store:
        pack = store.open_dir(pdir)
        scorer = PackScorerV2()

        # Eligible candidate: tau_score=0.0 (not 100.0), confidence capped at 'low' (not 'high')
        exp_elig = scorer.score_single_row(
            pack,
            "tahoe_sirolimus_5uM",
            mode="mode_c_target_modulation",
            target_genes={"MTOR": "down"},
            compute_functional_pathways=False,
        )
        assert exp_elig.candidate.tau_score == 0.0
        assert exp_elig.confidence.status == "low"
        assert any("O(1) single-row Mode C" in w for w in exp_elig.warnings)
        assert exp_elig.target_basal_summaries[0].low_dynamic_range_alert is False

        # Ineligible candidate on a valid target (below delta_min):
        # MUST NOT emit low_dynamic_range_alert=True or "low_dynamic_range" reason
        exp_inelig = scorer.score_single_row(
            pack,
            "tahoe_sirolimus_5uM",
            mode="mode_c_target_modulation",
            target_genes={"MTOR": "down"},
            delta_min=10.0,
            compute_functional_pathways=False,
        )
        assert exp_inelig.candidate.tau_score == 0.0
        assert exp_inelig.target_basal_summaries[0].low_dynamic_range_alert is False
        assert exp_inelig.confidence.status == "abstain"
        assert "low_dynamic_range" not in exp_inelig.confidence.reasons
        assert any("below delta_min" in w for w in exp_inelig.warnings)


def test_r1_block3_zero_silent_pan_line_substitution_and_warn1_warn2(
    tmp_path: Path,
) -> None:
    """BLOCK-3 + WARN-1 + WARN-2: cell_lines validation, no p_emp->fdr_bh, bounded preview."""
    pdir = _build_rich_v2_pack(tmp_path)
    with PackStore() as store:
        pack = store.open_dir(pdir)
        genes = pack.gene_metadata.hgnc_symbol
        scorer = PackScorerV2()
        lfc = {genes[i]: 2.0 for i in range(10, 30)} | {genes[i]: -2.0 for i in range(30, 50)}

        # BLOCK-3: proper subset of cell_lines rejected with pathway_ulm / multiline=False
        with pytest.raises(CoverageError):
            scorer.reverse_disease_signature(
                pack, lfc_map=lfc, cell_lines=["LUNG_A549"], use_multiline_consensus=False
            )
        with pytest.raises(CoverageError):
            scorer.score_single_row(
                pack,
                "tahoe_sirolimus_5uM",
                mode="mode_b_reversal",
                lfc_map=lfc,
                cell_lines=["NONEXISTENT_LINE"],
                use_multiline_consensus=False,
                compute_functional_pathways=False,
            )
        with pytest.raises(CoverageError):
            scorer.score_single_row(
                pack,
                "tahoe_sirolimus_5uM",
                mode="mode_b_reversal",
                lfc_map=lfc,
                cell_lines=["LUNG_A549"],
                use_multiline_consensus=False,
                compute_functional_pathways=False,
            )
        with pytest.raises(ValueError):
            scorer.score_single_row(
                pack,
                "tahoe_sirolimus_5uM",
                mode="mode_b_reversal",
                lfc_map=lfc,
                cell_lines="LUNG_A549",  # type: ignore[arg-type]
                compute_functional_pathways=False,
            )

        # WARN-1: score_single_row does not report min_fdr_bh from unadjusted p_emp
        exp = scorer.score_single_row(
            pack,
            "tahoe_sirolimus_5uM",
            mode="mode_b_reversal",
            lfc_map=lfc,
            direction="mimic",
            compute_functional_pathways=False,
        )
        assert exp.candidate.fdr_bh is None
        assert "min_fdr_bh=n/a" in exp.confidence.advisory_note

        # WARN-2: not_measured_genes preview capped at 200 with explicit count warning
        huge_missing = {f"FAKE_GENE_{i}": 1.5 for i in range(350)}
        big_lfc = {**lfc, **huge_missing}
        resp_big = scorer.reverse_disease_signature(
            pack,
            lfc_map=big_lfc,
            direction="mimic",
            allow_low_signal=True,
            compute_functional_pathways=False,
        )
        assert len(resp_big.not_measured_genes) == 200
        assert resp_big.n_genes_input == len(big_lfc)
        assert resp_big.n_genes_measured == len(lfc)
        assert any("preview capped at 200 of 350" in w for w in resp_big.warnings)


def test_r1_nit3_apply_v2_s4_hooks_rejects_academic_nc_before_writing(tmp_path: Path) -> None:
    """NIT-3: apply_v2_s4_hooks_in_place refuses academic_nc without touching files."""
    import importlib.util

    nc_dir = tmp_path / "nc_pack"
    genes = [f"G{i}" for i in range(25)]
    de = np.random.default_rng(5).normal(0.0, 1.0, size=(8, 25)).astype(np.float32)
    perts = [
        PackPerturbationInput(
            perturbation_id=f"nc_{i}", name=f"NC {i}", modality="small_molecule", dose_um=1.0
        )
        for i in range(8)
    ]
    PackBuilder().build(
        pack_id="nc_test_pack",
        version="0.2.0",
        output_dir=nc_dir,
        gene_de=de,
        genes=genes,
        perturbations=perts,
        evidence_tier="experimental_direct",
        license_tier="academic_nc",
        upstream_license="CC-BY-NC-4.0",
        attribution="Test NC",
        gene_namespace="symbol",
    )
    manifest_before = (nc_dir / "manifest.json").read_bytes()

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "build_v2_packs.py"
    spec = importlib.util.spec_from_file_location("build_v2_packs_nit3", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with pytest.raises(PermissionError, match="academic_nc"):
        mod.apply_v2_s4_hooks_in_place(nc_dir, allow_non_commercial=False)

    # Verify zero files were modified or added before rejection
    assert (nc_dir / "manifest.json").read_bytes() == manifest_before
    assert not (nc_dir / "layers" / "pathway_activity.npy").exists()
