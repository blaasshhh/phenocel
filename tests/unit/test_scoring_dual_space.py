"""Unit tests for ``DualSpaceScorer`` covering A1, A2, A3, D4, D5, and < 10 ms benchmark."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest
from scipy import sparse

from phenocel.index import CandidateMetadata, ContextIndex
from phenocel.scoring import (
    DualSpaceScorer,
    build_quantile_grid,
    catalog_percentile_tau,
    robust_zscore,
)


def test_a1_clinical_phases_filtering_preserves_tau_across_modes_a_b_c(
    mini_k562_index: ContextIndex,
) -> None:
    """A1: ``clinical_phases`` filters post-calibration (tau unchanged), case-insensitive."""
    scorer = DualSpaceScorer(mini_k562_index)

    # Mode A (indexed CRISPR query)
    abl1_row = mini_k562_index.crispr_row("ABL1")
    q_idx = scorer.indexed_query(abl1_row)
    assert q_idx.origin == "catalog_indexed"
    full_a = scorer.search(q_idx, direction="mimic", top_k=16, strict_sign=False)
    filt_a = scorer.search(
        q_idx,
        direction="mimic",
        top_k=16,
        strict_sign=False,
        clinical_phases=["  launched ", "PHASE 3"],
    )
    tau_by_row_a = {c.row_index: c.tau_score for c in full_a.candidates}
    assert filt_a.diagnostics.clinical_phases_filter == ("launched", "PHASE 3")
    assert filt_a.diagnostics.query_origin == "catalog_indexed"
    assert len(filt_a.candidates) > 0
    for c in filt_a.candidates:
        assert c.clinical_phase is not None
        assert c.clinical_phase.lower() in {"launched", "phase 3"}
        # Tau is strictly identical because filtering happens AFTER calibration.
        assert c.tau_score == tau_by_row_a[c.row_index]
    # CRISPRi rows (clinical_phase=None) and Phase 2 / None drugs must be excluded.
    assert all(c.modality == "small_molecule" for c in filt_a.candidates)

    # Mode B (signature reverse)
    up = list(mini_k562_index.gene_vocab[:30])
    down = list(mini_k562_index.gene_vocab[30:60])
    q_sig = scorer.signature_query(up, down)
    assert q_sig.origin == "external_signature"
    full_b = scorer.search(q_sig, direction="reverse", top_k=16, strict_sign=False)
    filt_b = scorer.search(
        q_sig, direction="reverse", top_k=16, strict_sign=False, clinical_phases=["LAUNCHED"]
    )
    tau_by_row_b = {c.row_index: c.tau_score for c in full_b.candidates}
    assert filt_b.diagnostics.query_origin == "external_signature"
    assert len(filt_b.candidates) > 0
    for c in filt_b.candidates:
        assert c.clinical_phase == "Launched"
        assert c.tau_score == tau_by_row_b[c.row_index]

    # Mode C (target_modulators)
    full_c = scorer.target_modulators(
        ["EGFR"], direction="down", top_k=16, strict_sign=False, modalities=None
    )
    filt_c = scorer.target_modulators(
        ["EGFR"],
        direction="down",
        top_k=16,
        strict_sign=False,
        modalities=None,
        clinical_phases=["phase 3"],
    )
    tau_by_row_c = {c.row_index: c.tau_score for c in full_c.candidates}
    assert filt_c.diagnostics.clinical_phases_filter == ("phase 3",)
    assert filt_c.diagnostics.query_origin == "target_modulation"
    assert len(filt_c.candidates) > 0
    for c in filt_c.candidates:
        assert c.clinical_phase == "Phase 3"
        assert c.tau_score == tau_by_row_c[c.row_index]


@pytest.mark.parametrize("rank_metric", ["stage1_xsum", "stage2_xsum"])
def test_a2_matched_genes_and_mimic_reverse_symmetry(
    mini_tahoe_index: ContextIndex,
    rank_metric: str,
) -> None:
    """A2: ``mimic(U, D)`` and ``reverse(D, U)`` yield same order, negated scores, same matches."""
    scorer = DualSpaceScorer(mini_tahoe_index)
    up = list(mini_tahoe_index.gene_vocab[:120])
    down = list(mini_tahoe_index.gene_vocab[120:240])

    q_fwd = scorer.signature_query(up, down)
    q_rev = scorer.signature_query(down, up)

    res_mimic = scorer.search(
        q_fwd,
        direction="mimic",
        rank_metric=rank_metric,  # type: ignore[arg-type]
        top_n=100,
        top_k=10,
        strict_sign=False,
    )
    res_reverse = scorer.search(
        q_rev,
        direction="reverse",
        rank_metric=rank_metric,  # type: ignore[arg-type]
        top_n=100,
        top_k=10,
        strict_sign=False,
    )

    assert [c.row_index for c in res_mimic.candidates] == [
        c.row_index for c in res_reverse.candidates
    ]
    for c_m, c_r in zip(res_mimic.candidates, res_reverse.candidates, strict=True):
        assert c_r.stage1_xsum == pytest.approx(-float(c_m.stage1_xsum or 0.0), abs=1e-12)
        assert c_r.stage1_xcos == pytest.approx(-float(c_m.stage1_xcos or 0.0), abs=1e-12)
        assert c_r.stage2_xsum == pytest.approx(-float(c_m.stage2_xsum or 0.0), abs=1e-12)
        assert c_r.stage2_xcos == pytest.approx(-float(c_m.stage2_xcos or 0.0), abs=1e-12)
        assert c_r.tau_score == pytest.approx(-c_m.tau_score, abs=1e-12)
        assert c_m.matched_genes_up == c_r.matched_genes_up
        assert c_m.matched_genes_down == c_r.matched_genes_down
        assert c_m.aggravated_genes_up == ()
        assert c_m.aggravated_genes_down == ()

    # Verify aggravated_genes_up / aggravated_genes_down in Mode B (reverse on U, D).
    res_b = scorer.search(
        q_fwd,
        direction="reverse",
        rank_metric=rank_metric,  # type: ignore[arg-type]
        top_n=100,
        top_k=16,
        strict_sign=False,
    )
    up_set = set(up[:100])
    down_set = set(down[:100])
    for cand in res_b.candidates:
        assert set(cand.matched_genes_up).issubset(down_set)
        assert set(cand.matched_genes_down).issubset(up_set)
        assert set(cand.aggravated_genes_up).issubset(up_set)
        assert set(cand.aggravated_genes_down).issubset(down_set)
        # No gene can be simultaneously matched and aggravated.
        assert not (set(cand.matched_genes_down) & set(cand.aggravated_genes_up))
        assert not (set(cand.matched_genes_up) & set(cand.aggravated_genes_down))


def test_a3_lfc_query_validation_scale_invariance_and_d4_stage2_zscore(
    mini_tahoe_index: ContextIndex,
) -> None:
    """A3 + D4: ``lfc_query`` rejects dupes/NaN/bool, is Stage-1 scale-invariant, Z-scores S2."""
    scorer = DualSpaceScorer(mini_tahoe_index)
    g0, g1, g2, g3 = mini_tahoe_index.gene_vocab[:4]

    # Reject duplicate normalized keys.
    with pytest.raises(ValueError, match="Duplicate gene key"):
        scorer.lfc_query({g0.lower(): 1.2, f" {g0} ": -0.5})

    # Reject NaN, Inf, bool, empty.
    with pytest.raises(ValueError, match="finite"):
        scorer.lfc_query({g0: float("nan")})
    with pytest.raises(ValueError, match="finite"):
        scorer.lfc_query({g0: float("inf")})
    with pytest.raises(ValueError, match="finite real number"):
        scorer.lfc_query({g0: True})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="non-empty"):
        scorer.lfc_query({})

    # Stage 1 scale & extreme outlier invariance.
    base_map = {g0: 3.0, g1: 1.5, g2: -0.8, g3: -2.4, "UNKNOWN_GENE": 5.0}
    scaled_map = {g0: 300.0, g1: 150.0, g2: -80.0, g3: -240.0, "UNKNOWN_GENE": 500.0}
    outlier_map = {g0: 1e6, g1: 1.5, g2: -0.8, g3: -1e6, "UNKNOWN_GENE": 5.0}

    q_base = scorer.lfc_query(base_map)
    assert q_base.origin == "external_lfc"
    q_scaled = scorer.lfc_query(scaled_map)
    q_outlier = scorer.lfc_query(outlier_map)

    assert q_base.missing_genes == ("UNKNOWN_GENE",)
    assert q_base.n_input_genes == 5
    assert q_base.n_matched_genes == 4
    assert np.array_equal(q_base.stage1_cols, q_scaled.stage1_cols)
    assert np.array_equal(q_base.stage1_vals, q_scaled.stage1_vals)
    assert np.array_equal(q_base.stage1_cols, q_outlier.stage1_cols)
    assert np.array_equal(q_base.stage1_vals, q_outlier.stage1_vals)

    # D4: Stage 2 vector equals robust_zscore on zero-initialized length-G vector.
    expected_vec = np.zeros(mini_tahoe_index.n_genes, dtype=np.float64)
    for g_name, val in ((g0, 3.0), (g1, 1.5), (g2, -0.8), (g3, -2.4)):
        expected_vec[mini_tahoe_index.gene_to_col[g_name]] = val
    expected_z = robust_zscore(expected_vec)
    nz_cols = np.flatnonzero(expected_z != 0.0)
    assert np.array_equal(q_base.stage2_cols, nz_cols)
    assert np.allclose(q_base.stage2_vals, expected_z[nz_cols], atol=1e-12)


def test_a3_signature_query_conflicts_stage2_and_spearman_anti_nan(
    mini_tahoe_index: ContextIndex,
) -> None:
    """A3: conflicts excluded, Stage 2 uses reciprocal-rank weights, Spearman never returns NaN."""
    scorer = DualSpaceScorer(mini_tahoe_index)
    genes = mini_tahoe_index.gene_vocab

    # Deduplication, conflict removal, missing reporting.
    q = scorer.signature_query(
        up_genes=[f" {genes[0].lower()} ", genes[1], genes[0], genes[5], "NO_SUCH_UP"],
        down_genes=[genes[2], genes[5].lower(), genes[3], "NO_SUCH_DOWN"],
    )
    assert q.conflicting_genes == (genes[5],)
    assert q.missing_genes == ("NO_SUCH_UP", "NO_SUCH_DOWN")
    assert q.n_matched_genes == 4
    assert np.array_equal(q.stage1_cols, q.stage2_cols)
    assert np.array_equal(q.stage1_vals, q.stage2_vals)

    # Stage 2 search works cleanly on discrete signature_query.
    res_s2 = scorer.search(
        q, direction="mimic", rank_metric="stage2_xsum", top_n=100, top_k=5, strict_sign=False
    )
    assert res_s2.diagnostics.undersized_signature is True
    assert res_s2.diagnostics.undersized_warning is not None
    for cand in res_s2.candidates:
        assert cand.stage2_spearman is not None
        assert np.isfinite(cand.stage2_spearman)
        assert -1.0 <= cand.stage2_spearman <= 1.0

    # |S_q| == 1 -> stage2_spearman must be None (never NaN).
    q_single = scorer.signature_query(up_genes=[genes[0]], down_genes=[])
    res_single = scorer.search(q_single, direction="mimic", top_n=100, top_k=3, strict_sign=False)
    assert all(c.stage2_spearman is None for c in res_single.candidates)

    # |S_q| >= 2 with constant candidate row (row 4 has all zeros outside EGFR/GENE0000)
    # -> stage2_spearman must be 0.0 (never NaN).
    zero_genes_for_row4 = [g for g in genes if g not in ("EGFR", "GENE0000")][:10]
    q_const = scorer.signature_query(
        up_genes=zero_genes_for_row4[:5], down_genes=zero_genes_for_row4[5:]
    )
    res_const = scorer.search(
        q_const,
        direction="mimic",
        rank_metric="stage2_xsum",
        top_n=100,
        top_k=16,
        strict_sign=False,
    )
    row4_cand = next(c for c in res_const.candidates if c.row_index == 4)
    assert row4_cand.stage2_spearman == 0.0


def test_d4_undersized_signature_flag_toggles_at_top_n(mini_tahoe_index: ContextIndex) -> None:
    """D4: ``undersized_signature`` is False iff both ``|U_q| >= top_n`` and ``|D_q| >= top_n``."""
    scorer = DualSpaceScorer(mini_tahoe_index)
    genes = mini_tahoe_index.gene_vocab

    q_full = scorer.signature_query(genes[:100], genes[100:200])
    res_full = scorer.search(q_full, top_n=100, top_k=5)
    assert res_full.diagnostics.undersized_signature is False
    assert res_full.diagnostics.undersized_warning is None
    assert res_full.diagnostics.tau_calibration_method == "null_quantiles_all_vs_all"

    q_short = scorer.signature_query(genes[:99], genes[100:200])
    res_short = scorer.search(q_short, top_n=100, top_k=5)
    assert res_short.diagnostics.undersized_signature is True
    assert res_short.diagnostics.undersized_warning is not None
    assert "tau magnitudes may be conservative." in res_short.diagnostics.undersized_warning


def test_undersized_warning_distinguishes_xsum_conservative_vs_xcos_inflated(
    mini_tahoe_index: ContextIndex,
) -> None:
    """S3B calibration: undersized ``*_xsum`` warns conservative while ``*_xcos`` warns inflated."""
    scorer = DualSpaceScorer(mini_tahoe_index)
    genes = mini_tahoe_index.gene_vocab
    q_short = scorer.signature_query(genes[:15], genes[15:30])

    for metric in ("stage1_xsum", "stage2_xsum"):
        res = scorer.search(
            q_short,
            rank_metric=metric,  # type: ignore[arg-type]
            top_n=150,
            top_k=5,
            strict_sign=False,
        )
        assert res.diagnostics.undersized_signature is True
        assert res.diagnostics.undersized_warning is not None
        assert "tau magnitudes may be conservative." in res.diagnostics.undersized_warning
        assert "inflated" not in res.diagnostics.undersized_warning

    for metric in ("stage1_xcos", "stage2_xcos"):
        res = scorer.search(
            q_short,
            rank_metric=metric,  # type: ignore[arg-type]
            top_n=150,
            top_k=5,
            strict_sign=False,
        )
        assert res.diagnostics.undersized_signature is True
        assert res.diagnostics.undersized_warning is not None
        assert (
            "tau magnitudes may be inflated on short signatures due to higher cosine "
            "variance on small gene subsets."
        ) in res.diagnostics.undersized_warning
        assert "conservative" not in res.diagnostics.undersized_warning


def test_d5_mode_c_same_decoder_tau_and_target_details(mini_k562_index: ContextIndex) -> None:
    """D5 + A2: Mode C calibrates tau within each decoder, exposes promiscuity & details."""
    # Direct mathematical test of catalog_percentile_tau across two decoders.
    vals = np.array([-2.0, 1.0, 5.0, 100.0, -50.0, 0.0], dtype=np.float64)
    decoders = ["tahoe", "tahoe", "tahoe", "k562", "k562", "k562"]
    tau = catalog_percentile_tau(vals, decoders)
    # tahoe group [-2, 1, 5] (K=3): -50, 0, +100
    assert tau[:3].tolist() == pytest.approx([-50.0, 0.0, 100.0], abs=1e-12)
    # k562 group [100, -50, 0] (K=3): +100, -50, 0
    assert tau[3:].tolist() == pytest.approx([100.0, -50.0, 0.0], abs=1e-12)
    # Singleton decoder returns 0.0.
    assert catalog_percentile_tau(np.array([42.0]), ["only_one"]).tolist() == [0.0]

    scorer = DualSpaceScorer(mini_k562_index)
    res_egfr = scorer.target_modulators(["EGFR", "MISSING_TARGET"], direction="down", top_k=16)
    assert res_egfr.diagnostics.tau_calibration_method == "same_decoder_catalog_percentile"
    assert res_egfr.diagnostics.targets_missing == ("MISSING_TARGET",)
    assert res_egfr.candidates[0].row_index == 4  # Planted high-specificity EGFR repressor
    assert res_egfr.candidates[0].matched_genes_down == ("EGFR",)
    assert res_egfr.candidates[0].matched_genes_up == ()
    assert res_egfr.candidates[0].target_details[0].gene == "EGFR"
    assert res_egfr.candidates[0].target_details[0].desired_sign == -1
    assert res_egfr.candidates[0].target_details[0].stage2_lfc == pytest.approx(-1.5, abs=1e-2)

    # Promiscuity matches metadata.promiscuity_score (stage1_xsum_n150).
    for cand in res_egfr.candidates:
        expected_prom = float(mini_k562_index.metadata.promiscuity_score[cand.row_index])
        assert cand.promiscuity_score == pytest.approx(expected_prom, abs=1e-7)
        assert -100.0 <= cand.tau_score <= 100.0

    # Mixed-direction mapping {"GPNMB": "up", "EGFR": "down"} works cleanly.
    res_mixed = scorer.target_modulators({"GPNMB": "up", "EGFR": "down"}, top_k=5)
    assert res_mixed.diagnostics.n_up_selected == 1
    assert res_mixed.diagnostics.n_down_selected == 1
    assert len(res_mixed.candidates[0].target_details) == 2

    # All-missing targets raise ValueError.
    with pytest.raises(ValueError, match="None of the requested target genes"):
        scorer.target_modulators(["DOES_NOT_EXIST"], direction="up")


def test_strict_sign_and_target_modulators_default_modalities(
    mini_k562_index: ContextIndex,
) -> None:
    """``strict_sign=True`` enforces directional sign; Mode C defaults to ``small_molecule``."""
    scorer = DualSpaceScorer(mini_k562_index)
    q = scorer.indexed_query(0)

    # Mode A mimic: strict_sign=True returns strictly tau > 0; strict_sign=False returns both signs.
    mimic_strict = scorer.search(q, direction="mimic", top_k=16)
    mimic_all = scorer.search(q, direction="mimic", top_k=16, strict_sign=False)
    assert mimic_strict.diagnostics.strict_sign is True
    assert mimic_all.diagnostics.strict_sign is False
    assert len(mimic_strict.candidates) > 0
    assert all(c.tau_score > 0.0 for c in mimic_strict.candidates)
    assert any(c.tau_score < 0.0 for c in mimic_all.candidates)
    assert len(mimic_strict.candidates) < len(mimic_all.candidates)

    # Mode B reverse: strict_sign=True returns strictly tau < 0.
    rev_strict = scorer.search(q, direction="reverse", top_k=16)
    rev_all = scorer.search(q, direction="reverse", top_k=16, strict_sign=False)
    assert rev_strict.diagnostics.strict_sign is True
    assert len(rev_strict.candidates) > 0
    assert all(c.tau_score < 0.0 for c in rev_strict.candidates)
    assert any(c.tau_score > 0.0 for c in rev_all.candidates)

    # Mode C: defaults to modalities=("small_molecule",) and strict_sign=True (spec > 0).
    mod_default = scorer.target_modulators(["EGFR"], direction="down", top_k=16)
    assert mod_default.diagnostics.strict_sign is True
    assert mod_default.diagnostics.modalities_filter == ("small_molecule",)
    assert len(mod_default.candidates) > 0
    assert all(c.modality == "small_molecule" for c in mod_default.candidates)
    assert all(
        c.target_specificity_score is not None and c.target_specificity_score > 0.0
        for c in mod_default.candidates
    )

    # Mode C with modalities=None and strict_sign=False exposes CRISPRi and negative scores too.
    mod_all = scorer.target_modulators(
        ["EGFR"], direction="down", top_k=16, strict_sign=False, modalities=None
    )
    assert mod_all.diagnostics.strict_sign is False
    assert mod_all.diagnostics.modalities_filter is None
    assert len(mod_all.candidates) == mini_k562_index.n_perturbations
    assert any(c.modality == "crispr_knockdown" for c in mod_all.candidates)
    assert any(
        c.target_specificity_score is not None and c.target_specificity_score < 0.0
        for c in mod_all.candidates
    )


def test_max_promiscuity_post_calibration_in_search_and_target_modulators(
    mini_k562_index: ContextIndex,
) -> None:
    """``max_promiscuity`` filters post-calibration (tau unchanged) and validates bounds."""
    scorer = DualSpaceScorer(mini_k562_index)
    q = scorer.indexed_query(0)

    # Search mode: pick a threshold strictly between min and max promiscuity.
    full_s = scorer.search(q, direction="mimic", top_k=16, strict_sign=False)
    proms_s = sorted({c.promiscuity_score for c in full_s.candidates})
    thresh_s = float(np.median(proms_s))
    filt_s = scorer.search(
        q, direction="mimic", top_k=16, strict_sign=False, max_promiscuity=thresh_s
    )
    tau_by_row_s = {c.row_index: c.tau_score for c in full_s.candidates}
    assert filt_s.diagnostics.max_promiscuity_filter == pytest.approx(thresh_s)
    assert len(filt_s.candidates) > 0
    for c in filt_s.candidates:
        assert c.promiscuity_score <= thresh_s + 1e-7
        assert c.tau_score == tau_by_row_s[c.row_index]
    if proms_s[-1] > thresh_s:
        assert len(filt_s.candidates) < len(full_s.candidates)

    # Mode C: max_promiscuity filters post-calibration on metadata.promiscuity_score.
    full_c = scorer.target_modulators(["EGFR"], direction="down", top_k=16, strict_sign=False)
    proms_c = sorted({c.promiscuity_score for c in full_c.candidates})
    thresh_c = float(np.median(proms_c))
    filt_c = scorer.target_modulators(
        ["EGFR"], direction="down", top_k=16, strict_sign=False, max_promiscuity=thresh_c
    )
    tau_by_row_c = {c.row_index: c.tau_score for c in full_c.candidates}
    assert filt_c.diagnostics.max_promiscuity_filter == pytest.approx(thresh_c)
    assert len(filt_c.candidates) > 0
    for c in filt_c.candidates:
        assert c.promiscuity_score <= thresh_c + 1e-7
        assert c.tau_score == tau_by_row_c[c.row_index]

    # Invalid max_promiscuity values rejected in both methods.
    for bad in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_promiscuity"):
            scorer.search(q, max_promiscuity=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_promiscuity"):
            scorer.target_modulators(["EGFR"], max_promiscuity=bad)  # type: ignore[arg-type]


def test_warn1_mode_c_background_n_and_decoder_breakdown(mini_k562_index: ContextIndex) -> None:
    """WARN-1: Mode C reports single-decoder ``background_n`` and full ``decoder_background_n``."""
    scorer = DualSpaceScorer(mini_k562_index)

    # Default modalities=("small_molecule",) -> only tahoe decoder active (12 drugs -> bg_n = 11).
    res_drugs = scorer.target_modulators(["EGFR"], direction="down", top_k=16)
    assert res_drugs.diagnostics.background_n == mini_k562_index.n_drugs - 1
    assert res_drugs.diagnostics.decoder_background_n == {
        "k562": mini_k562_index.n_crispr - 1,
        "tahoe": mini_k562_index.n_drugs - 1,
    }

    # Explicit crispr_knockdown only -> only k562 decoder active (4 CRISPRi -> bg_n = 3).
    res_crispr = scorer.target_modulators(
        ["EGFR"], direction="down", top_k=16, strict_sign=False, modalities=("crispr_knockdown",)
    )
    assert res_crispr.diagnostics.background_n == mini_k562_index.n_crispr - 1
    assert res_crispr.diagnostics.decoder_background_n == {
        "k562": mini_k562_index.n_crispr - 1,
        "tahoe": mini_k562_index.n_drugs - 1,
    }

    # Mixed modalities=None -> both decoders active, background_n == M - 1 with exact breakdown.
    res_mixed = scorer.target_modulators(
        ["EGFR"], direction="down", top_k=16, strict_sign=False, modalities=None
    )
    assert res_mixed.diagnostics.background_n == mini_k562_index.background_n
    assert res_mixed.diagnostics.decoder_background_n == {
        "k562": mini_k562_index.n_crispr - 1,
        "tahoe": mini_k562_index.n_drugs - 1,
    }

    # Standard search() leaves decoder_background_n as None.
    res_s = scorer.search(scorer.indexed_query(0), top_k=5)
    assert res_s.diagnostics.decoder_background_n is None


def test_warn2_mode_c_mixed_decoder_ranks_by_intra_decoder_tau_first() -> None:
    """WARN-2: mixed-decoder Mode C sorts by ``tau_score`` primary, ``spec_score`` tie-break."""
    # Construct 6 perturbations (3 tahoe + 3 k562) across 10 genes:
    # - tahoe row 0 has top rank within tahoe (spec ~ 10 -> tau = +100)
    # - k562 row 3 has higher raw spec (~ 50) than tahoe row 0, YET is only 2nd within k562
    #   (k562 row 4 has spec ~ 100 -> tau = +100; k562 row 3 has tau = +50).
    # Primary sorting by tau MUST place tahoe row 0 (tau=+100) AHEAD of k562 row 3 (tau=+50).
    m, g = 6, 10
    gene_vocab = tuple(["TARGET"] + [f"BG{i}" for i in range(g - 1)])
    gene_to_col = {name: i for i, name in enumerate(gene_vocab)}

    stage2_f16 = np.zeros((m, g), dtype=np.float16)
    # All off-target genes set to small constant 0.01 (so off_target_rms == 0.01 for all rows).
    stage2_f16[:, 1:] = np.float16(0.01)
    # Target LFCs (direction="up"):
    # tahoe group [0, 1, 2]: 0.10 (rank #1 -> tau=+100), 0.05 (tau=+50), 0.01 (tau=0)
    # k562  group [3, 4, 5]: 0.50 (rank #2 -> tau=+50), 1.00 (rank #1 -> tau=+100), 0.02 (tau=0)
    target_lfcs = [0.10, 0.05, 0.01, 0.50, 1.00, 0.02]
    for r, val in enumerate(target_lfcs):
        stage2_f16[r, 0] = np.float16(val)
    l2_norms = np.linalg.norm(stage2_f16.astype(np.float64), axis=1).astype(np.float32)

    meta = CandidateMetadata(
        perturbation_id=tuple(f"p_{i}" for i in range(m)),
        name=tuple(f"Pert-{i}" for i in range(m)),
        modality=(
            "small_molecule",
            "small_molecule",
            "small_molecule",
            "crispr_knockdown",
            "crispr_knockdown",
            "crispr_knockdown",
        ),
        concentration_um=(0.5, 0.5, 0.5, None, None, None),
        gene_target=(None, None, None, "G3", "G4", "G5"),
        moa=tuple(None for _ in range(m)),
        moa_list=tuple(() for _ in range(m)),
        clinical_phase=tuple("Launched" if i < 3 else None for i in range(m)),
        known_targets=tuple(() for _ in range(m)),
        decoder_used=("tahoe", "tahoe", "tahoe", "k562", "k562", "k562"),
        benchmark_alias=tuple(None for _ in range(m)),
        merged_synonyms=tuple(() for _ in range(m)),
        inclusion_tier=tuple("core_clinical" for _ in range(m)),
        n_valid_repeats=np.full(m, 5, dtype=np.int32),
        promiscuity_score=np.full(m, 0.05, dtype=np.float32),
        viability_stress_score=np.zeros(m, dtype=np.float32),
        stress_genes_triggered=tuple(() for _ in range(m)),
        stage2_l2_norm=l2_norms,
    )

    class _MixedDecoderIndex:
        context_id = "k562_aligned"
        index_version = "v0.1"
        manifest: dict[str, Any] = {
            "model_id": "google/cellgemma-e4b",
            "model_revision": "6212145e0131d3744171739ea5232afc6aaa7c76",
            "quantization": "bf16",
        }
        n_perturbations = m
        n_genes = g
        background_n = m - 1

        def __init__(self) -> None:
            self.gene_vocab = gene_vocab
            self.gene_to_col = gene_to_col
            self.metadata = meta
            self.stage1_csc = sparse.csc_matrix((m, g), dtype=np.float32)
            self.stage2_lfc = stage2_f16
            self.quantile_grid = build_quantile_grid().astype(np.float64)

        def stage1_row(self, row: int) -> tuple[np.ndarray, np.ndarray]:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        def null_quantiles(self, metric_key: str) -> np.ndarray:
            return np.zeros((m, self.quantile_grid.size), dtype=np.float32)

        def null_promiscuity(self, metric_key: str) -> np.ndarray:
            return np.full(m, 0.05, dtype=np.float32)

        def null_theta95(self, metric_key: str) -> float:
            return 1.0

    scorer = DualSpaceScorer(_MixedDecoderIndex())  # type: ignore[arg-type]
    res = scorer.target_modulators(
        ["TARGET"], direction="up", top_k=6, strict_sign=False, modalities=None
    )
    ranked_rows = [c.row_index for c in res.candidates]
    # Top two are both tau=+100 (row 4 tie-breaks ahead of row 0 via higher spec);
    # critically, row 0 (tahoe, tau=+100, lower raw spec) MUST outrank row 3 (k562, tau=+50)!
    assert ranked_rows[:4] == [4, 0, 3, 1]
    assert res.candidates[1].row_index == 0 and res.candidates[1].tau_score == pytest.approx(100.0)
    assert res.candidates[2].row_index == 3 and res.candidates[2].tau_score == pytest.approx(50.0)
    assert (res.candidates[2].target_specificity_score or 0.0) > (
        res.candidates[1].target_specificity_score or 0.0
    )


def test_synthetic_2000x19720_stage1_scoring_latency_under_10ms() -> None:
    """Completion checklist: vectorized Stage 1 search on 2,000 x 19,720 runs in < 10 ms."""
    m, g = 2000, 19720
    rng = np.random.default_rng(12345)
    nnz_per_row = 900
    indptr = np.arange(0, (m + 1) * nnz_per_row, nnz_per_row, dtype=np.int32)
    indices = rng.integers(0, g, size=m * nnz_per_row, dtype=np.int32)
    data = rng.uniform(-1.0, 1.0, size=m * nnz_per_row).astype(np.float32)
    stage1_csc = sparse.csr_matrix((data, indices, indptr), shape=(m, g)).tocsc()
    stage1_csc.sort_indices()

    grid = build_quantile_grid().astype(np.float64)
    q_mat = np.sort(rng.uniform(0.0, 20.0, size=(m, grid.size)).astype(np.float32), axis=1)
    prom = rng.uniform(0.0, 0.2, size=m).astype(np.float32)
    gene_vocab = tuple(f"G{i:05d}" for i in range(g))
    gene_to_col = {name: idx for idx, name in enumerate(gene_vocab)}
    stage2_f16 = np.zeros((m, g), dtype=np.float16)

    meta = CandidateMetadata(
        perturbation_id=tuple(f"drug_{i:04d}" for i in range(m)),
        name=tuple(f"Drug-{i:04d}" for i in range(m)),
        modality=tuple("small_molecule" for _ in range(m)),
        concentration_um=tuple(0.5 for _ in range(m)),
        gene_target=tuple(None for _ in range(m)),
        moa=tuple(None for _ in range(m)),
        moa_list=tuple(() for _ in range(m)),
        clinical_phase=tuple("Launched" for _ in range(m)),
        known_targets=tuple(() for _ in range(m)),
        decoder_used=tuple("tahoe" for _ in range(m)),
        benchmark_alias=tuple(None for _ in range(m)),
        merged_synonyms=tuple(() for _ in range(m)),
        inclusion_tier=tuple("core_clinical" for _ in range(m)),
        n_valid_repeats=np.full(m, 5, dtype=np.int32),
        promiscuity_score=prom,
        viability_stress_score=np.zeros(m, dtype=np.float32),
        stress_genes_triggered=tuple(() for _ in range(m)),
        stage2_l2_norm=np.ones(m, dtype=np.float32),
    )

    class _SyntheticBenchIndex:
        context_id = "tahoe_solid"
        index_version = "v0.1"
        manifest: dict[str, Any] = {
            "model_id": "google/cellgemma-e4b",
            "model_revision": "6212145e0131d3744171739ea5232afc6aaa7c76",
            "quantization": "bf16",
        }
        n_perturbations = m
        n_genes = g
        background_n = m - 1

        def __init__(self) -> None:
            self.gene_vocab = gene_vocab
            self.gene_to_col = gene_to_col
            self.metadata = meta
            self.stage1_csc = stage1_csc
            self.stage2_lfc = stage2_f16
            self.quantile_grid = grid

        def stage1_row(self, row: int) -> tuple[np.ndarray, np.ndarray]:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        def null_quantiles(self, metric_key: str) -> np.ndarray:
            return q_mat

        def null_promiscuity(self, metric_key: str) -> np.ndarray:
            return prom

        def null_theta95(self, metric_key: str) -> float:
            return 10.0

    bench_idx = _SyntheticBenchIndex()
    scorer = DualSpaceScorer(bench_idx)  # type: ignore[arg-type]
    query = scorer.signature_query(gene_vocab[:150], gene_vocab[150:300])

    # Warm up once (populates Stage2RowStats for top-25 rows and CPU caches).
    scorer.search(query, direction="reverse", rank_metric="stage1_xsum", top_n=150, top_k=25)

    timings_ms: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        res = scorer.search(
            query, direction="reverse", rank_metric="stage1_xsum", top_n=150, top_k=25
        )
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(res.candidates) == 25

    median_ms = float(np.median(timings_ms))
    assert median_ms < 10.0, f"Expected < 10 ms on 2,000 x 19,720 benchmark, got {median_ms:.2f} ms"
