"""Unit tests for ``phenocel.scoring.guardrails`` and ``phenocel.scoring.results``."""

from __future__ import annotations

import numpy as np
import pytest

from phenocel.index import ContextIndex
from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE, MatchResult
from phenocel.scoring import (
    PROMISCUITY_ALERT_THRESHOLD,
    STRESS_ALERT_Z,
    STRESS_HIGH_Z,
    DualSpaceScorer,
    build_provenance,
    build_toxicity_alert,
    promiscuity_alert,
    target_specificity,
    to_match_result,
    to_match_results,
)


def test_build_toxicity_alert_thresholds_and_distinct_notes() -> None:
    """Szalai alert thresholds: <=2.0 none, (2.0,3.0] moderate, >3.0 high; distinct notes."""
    a_low = build_toxicity_alert(0.5, [])
    a_edge2 = build_toxicity_alert(STRESS_ALERT_Z, ["+DDIT3"])
    a_mod = build_toxicity_alert(2.01, ["+DDIT3", "-MKI67"])
    a_edge3 = build_toxicity_alert(STRESS_HIGH_Z, ["+ATF3"])
    a_high = build_toxicity_alert(3.01, ["+DDIT3", "+ATF3", "-TOP2A"])

    assert a_low.severity == "none" and a_low.is_pan_toxic_confounder is False
    assert a_edge2.severity == "none" and a_edge2.is_pan_toxic_confounder is False
    assert a_mod.severity == "moderate" and a_mod.is_pan_toxic_confounder is True
    assert a_edge3.severity == "moderate" and a_edge3.is_pan_toxic_confounder is True
    assert a_high.severity == "high" and a_high.is_pan_toxic_confounder is True

    # Notes must be deterministic and clearly differentiated across severities.
    assert a_low.advisory_note != a_mod.advisory_note
    assert a_mod.advisory_note != a_high.advisory_note
    assert a_low.advisory_note != a_high.advisory_note
    assert build_toxicity_alert(2.5, ["+DDIT3"]).advisory_note == build_toxicity_alert(
        2.5, ["+DDIT3"]
    ).advisory_note
    assert "+DDIT3" in a_high.advisory_note

    with pytest.raises(ValueError, match="finite"):
        build_toxicity_alert(float("nan"))


def test_promiscuity_alert_threshold() -> None:
    """``promiscuity_alert`` flags scores >= 0.15 and rejects non-finite inputs."""
    assert promiscuity_alert(0.05) is False
    assert promiscuity_alert(0.1499) is False
    assert promiscuity_alert(PROMISCUITY_ALERT_THRESHOLD) is True
    assert promiscuity_alert(0.35) is True
    with pytest.raises(ValueError, match="finite"):
        promiscuity_alert(float("inf"))


def test_target_specificity_exact_formula_and_edge_cases() -> None:
    """``target_specificity`` matches exact off-target RMS formula and handles float32 rounding."""
    # 2 candidates, 10 genes total, 2 target genes (T=2, |T^c|=8).
    # Cand 0: target LFCs = [+2.0, -2.0], signs = [+1, -1] -> mean signal = +2.0;
    #   off-target sq = 8 * (0.5^2) = 2.0 -> total L2 = sqrt(4 + 4 + 2) = sqrt(10),
    #   off-target RMS = sqrt(2.0 / 8) = 0.5 -> spec = 2.0 / (0.5 + 1e-8).
    # Cand 1: all signal on target, slightly underestimated float32 L2 norm -> clamped to 0.
    lfc_t = np.array([[2.0, -2.0], [1.0, -1.0]], dtype=np.float64)
    signs = np.array([1.0, -1.0], dtype=np.float64)
    l2 = np.array([np.sqrt(10.0), np.sqrt(2.0) - 1e-6], dtype=np.float64)

    spec = target_specificity(lfc_t, signs, l2, n_genes=10, eps=1e-8)
    assert spec[0] == pytest.approx(2.0 / (0.5 + 1e-8), rel=1e-12)
    assert spec[1] == pytest.approx(1.0 / 1e-8, rel=1e-12)
    assert bool(np.all(np.isfinite(spec)))


def test_exclude_high_toxicity_filters_only_high_never_silent(
    mini_k562_index: ContextIndex,
) -> None:
    """High-toxicity drug is flagged by default and dropped only if ``exclude_high_toxicity``."""
    scorer = DualSpaceScorer(mini_k562_index)
    # Row 11 is the planted pan-toxic drug (all 10 Szalai genes triggered).
    tox_row = 11
    assert float(mini_k562_index.metadata.viability_stress_score[tox_row]) > STRESS_HIGH_Z

    q = scorer.indexed_query(0)
    res_all = scorer.search(
        q, direction="mimic", top_k=16, strict_sign=False, exclude_high_toxicity=False
    )
    tox_cands = [c for c in res_all.candidates if c.row_index == tox_row]
    assert len(tox_cands) == 1
    assert tox_cands[0].toxicity_alert.severity == "high"
    assert tox_cands[0].toxicity_alert.is_pan_toxic_confounder is True

    res_filtered = scorer.search(
        q, direction="mimic", top_k=16, strict_sign=False, exclude_high_toxicity=True
    )
    assert all(c.row_index != tox_row for c in res_filtered.candidates)
    assert all(c.toxicity_alert.severity != "high" for c in res_filtered.candidates)


def test_match_result_and_provenance_serialization_strict_pydantic(
    mini_k562_index: ContextIndex,
) -> None:
    """``to_match_results`` produces strict Pydantic v2 ``MatchResult`` with full provenance."""
    scorer = DualSpaceScorer(mini_k562_index)
    abl1_row = mini_k562_index.crispr_row("ABL1")

    prov = build_provenance(mini_k562_index, abl1_row)
    prov_np_int = build_provenance(mini_k562_index, np.int64(abl1_row))
    assert prov.model_revision == prov_np_int.model_revision
    assert prov.decoder_name == prov_np_int.decoder_name
    assert prov.domain_status == "in_distribution"
    assert prov.backend_type == "null"
    assert prov.quantization == "bf16"
    assert prov.decoder_name == "k562"
    assert prov.concentration_um is None
    assert prov.cache_hit is False
    assert prov.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE

    res_a = scorer.search(
        scorer.indexed_query(abl1_row), direction="mimic", top_k=5, strict_sign=False
    )
    matches_a = to_match_results(mini_k562_index, res_a)
    assert len(matches_a) == 5
    for m in matches_a:
        assert isinstance(m, MatchResult)
        assert -100.0 <= m.tau_score <= 100.0
        assert 0.0 <= m.promiscuity_score <= 1.0
        assert m.provenance.backend_type == "null"
        assert m.provenance.domain_status == "in_distribution"
        assert m.provenance.index_version == "v0.1"
        assert m.provenance.cache_hit is False
        assert m.toxicity_alert.advisory_note

    # Mode C MatchResult serialization.
    res_c = scorer.target_modulators(["EGFR"], direction="down", top_k=3)
    single = to_match_result(mini_k562_index, res_c.candidates[0])
    assert isinstance(single, MatchResult)
    assert single.target_specificity_score is not None
    assert single.stage1_xsum is None
    assert single.provenance.context_id == "k562_aligned"
    assert single.provenance.cache_hit is False
