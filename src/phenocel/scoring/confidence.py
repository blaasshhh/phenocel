"""Calibrated per-query confidence, honest abstention, and deterministic scaffold/MoA collapse.

Honors:
- Structured ``QueryConfidence`` (``high`` | ``moderate`` | ``low`` | ``abstain``) with
  canonical ``ConfidenceReason`` codes (never returns ``tau = +-100`` on empty/noise).
- Ajuste #2 directional ``below_null_floor`` gate using ``max(direction_sign * tau_k)``
  strictly over post-sign-filter eligible candidates.
- Deterministic chemical scaffold / MoA collapsing preserving top representative,
  ``cluster_size``, and collapsed member mapping.

DAG invariant: imports ONLY Python stdlib and ``phenocel.schemas``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final, Literal

from phenocel.schemas import (
    MatchResultV2,
    QueryConfidence,
    ScreeningMode,
    TargetBasalSummaryV2,
)

DEFAULT_TAU_FLOOR: Final[float] = 80.0
DEFAULT_FDR_FLOOR: Final[float] = 0.25
DEFAULT_HIGH_TAU: Final[float] = 90.0
DEFAULT_HIGH_FDR: Final[float] = 0.05
DEFAULT_MIN_QUERY_COVERAGE: Final[float] = 0.30
DEFAULT_MIN_MULTILINE_MEDIAN: Final[float] = 3.0

CollapseBy = Literal["none", "scaffold", "moa"]


def evaluate_query_confidence(
    *,
    mode: ScreeningMode,
    n_genes_input: int,
    n_genes_measured: int,
    query_coverage: float | None,
    aligned_taus: Sequence[float],
    fdr_bhs: Sequence[float | None] = (),
    n_pack_lines: int = 1,
    median_lines_measured: float | None = None,
    target_summaries: Sequence[TargetBasalSummaryV2] = (),
    mode_c_n_eligible: int | None = None,
    abstain_low_overlap: bool = False,
    abstain_below_null: bool = False,
    min_measured_genes: int = 10,
    tau_floor: float = DEFAULT_TAU_FLOOR,
    fdr_floor: float = DEFAULT_FDR_FLOOR,
    domain_weak_neuro_cardio: bool = False,
    calibration_method: Literal["empirical_null", "catalog_percentile_fallback"] = (
        "empirical_null"
    ),
) -> QueryConfidence:
    """Evaluate calibrated ``QueryConfidence`` with explicit abstention triggers.

    Ajuste #2: ``below_null_floor`` operates on directional ``aligned_taus``
    (``direction_sign * tau_k``) strictly over post-sign-filter eligible candidates.
    Triggers ``abstain`` when zero eligible candidates remain OR when
    ``max_aligned_tau < tau_floor`` and ``min_fdr_bh > fdr_floor`` (or
    ``max_aligned_tau < tau_floor`` when ``fdr_bh`` is unavailable).
    """
    abstain_reasons: list[str] = []

    finite_taus = [float(t) for t in aligned_taus if math.isfinite(float(t))]
    finite_fdrs = [
        float(f) for f in fdr_bhs if f is not None and math.isfinite(float(f))
    ]
    max_aligned_tau: float | None = max(finite_taus) if finite_taus else None
    min_fdr_bh: float | None = min(finite_fdrs) if finite_fdrs else None

    if mode == "mode_c_target_modulation":
        if not target_summaries or all(ts.n_catalog_measured == 0 for ts in target_summaries):
            abstain_reasons.append("target_not_measured")

        if any(
            ts.desired_direction == "down"
            and ts.basal_status == "measured"
            and ts.basal_mean_expr is not None
            and ts.basal_mean_expr == 0.0
            for ts in target_summaries
        ):
            abstain_reasons.append("target_unexpressed")

        if (mode_c_n_eligible is not None and mode_c_n_eligible == 0) or (
            len(target_summaries) > 0
            and all(ts.low_dynamic_range_alert for ts in target_summaries)
        ):
            abstain_reasons.append("low_dynamic_range")

        if not abstain_reasons and max_aligned_tau is None:
            abstain_reasons.append("below_null_floor")
    else:
        if abstain_low_overlap or n_genes_input <= 0 or n_genes_measured < int(min_measured_genes):
            abstain_reasons.append("low_gene_overlap")

        # Ajuste #2: directional post-sign-filter null-floor check.
        if abstain_below_null or max_aligned_tau is None:
            abstain_reasons.append("below_null_floor")
        elif min_fdr_bh is not None:
            if max_aligned_tau < float(tau_floor) and min_fdr_bh > float(fdr_floor):
                abstain_reasons.append("below_null_floor")
        elif max_aligned_tau < float(tau_floor):
            abstain_reasons.append("below_null_floor")

    if abstain_reasons:
        dedup_reasons = list(dict.fromkeys(abstain_reasons))
        hints: list[str] = []
        if "target_unexpressed" in dedup_reasons:
            hints.append(
                "Target gene has measured basal_mean_expr=0.0 in this lineage; "
                "repression ('down') is not biologically detectable here."
            )
        if "low_dynamic_range" in dedup_reasons:
            hints.append(
                "Catalog dynamic range for target gene(s) is below delta_min; consider "
                "Mode A (knockdown phenocopy), Mode B (pathway reversal), or another pack."
            )
        if "target_not_measured" in dedup_reasons:
            hints.append("Requested target gene(s) are not measured in this pack.")
        if "low_gene_overlap" in dedup_reasons:
            hints.append(
                f"Measured gene overlap ({n_genes_measured}/{n_genes_input}) is below "
                f"reliability threshold ({min_measured_genes})."
            )
        if "below_null_floor" in dedup_reasons:
            tau_txt = f"{max_aligned_tau:.1f}" if max_aligned_tau is not None else "n/a"
            fdr_txt = f"{min_fdr_bh:.3f}" if min_fdr_bh is not None else "n/a"
            hints.append(
                f"No direction-concordant candidate exceeded the empirical null floor "
                f"(max_aligned_tau={tau_txt} < {tau_floor:.1f}, min_fdr_bh={fdr_txt})."
            )
        hints.append(
            "Abstaining (results=[]) to prevent false-positive hits; pass "
            "allow_low_signal=True only for exploratory inspection."
        )
        return QueryConfidence(
            status="abstain",
            reasons=dedup_reasons,
            advisory_note=" ".join(hints),
        )

    low_reasons: list[str] = []
    if query_coverage is not None and query_coverage < DEFAULT_MIN_QUERY_COVERAGE:
        low_reasons.append("low_gene_overlap")
    if (
        n_pack_lines >= 3
        and median_lines_measured is not None
        and median_lines_measured < DEFAULT_MIN_MULTILINE_MEDIAN
    ):
        low_reasons.append("few_lines_measured")
    if domain_weak_neuro_cardio:
        low_reasons.append("domain_weak_neuro_cardio")

    if calibration_method == "catalog_percentile_fallback":
        dedup_low = list(dict.fromkeys(low_reasons))
        tau_txt = f"{max_aligned_tau:.1f}" if max_aligned_tau is not None else "n/a"
        extra_note = (
            f" Additional caveats: {', '.join(dedup_low)}." if dedup_low else ""
        )
        return QueryConfidence(
            status="low",
            reasons=dedup_low,
            advisory_note=(
                "Uncalibrated catalog-percentile fallback (no precomputed empirical null "
                f"for this metric/mode; max_aligned_tau={tau_txt}, min_fdr_bh=n/a): "
                "confidence capped at 'low' because catalog-relative percentiles cannot "
                "separate signal from noise without an empirical background."
                f"{extra_note}"
            ),
        )

    if low_reasons:
        dedup_low = list(dict.fromkeys(low_reasons))
        return QueryConfidence(
            status="low",
            reasons=dedup_low,
            advisory_note=(
                f"Low confidence ranking ({', '.join(dedup_low)}): interpret candidates "
                "cautiously and corroborate with orthogonal experimental evidence."
            ),
        )

    cov_ok = (query_coverage is None) or (query_coverage >= DEFAULT_MIN_QUERY_COVERAGE)
    sig_ok = (min_fdr_bh is not None and min_fdr_bh < DEFAULT_HIGH_FDR) or (
        max_aligned_tau is not None and max_aligned_tau >= DEFAULT_HIGH_TAU
    )
    lines_ok = (
        n_pack_lines < 3
        or median_lines_measured is None
        or median_lines_measured >= DEFAULT_MIN_MULTILINE_MEDIAN
    )

    if cov_ok and sig_ok and lines_ok:
        tau_txt = f"{max_aligned_tau:.1f}" if max_aligned_tau is not None else "n/a"
        fdr_txt = f"{min_fdr_bh:.4f}" if min_fdr_bh is not None else "n/a"
        return QueryConfidence(
            status="high",
            reasons=[],
            advisory_note=(
                f"High confidence signal above empirical background "
                f"(max_aligned_tau={tau_txt}, min_fdr_bh={fdr_txt})."
            ),
        )

    tau_txt = f"{max_aligned_tau:.1f}" if max_aligned_tau is not None else "n/a"
    fdr_txt = f"{min_fdr_bh:.4f}" if min_fdr_bh is not None else "n/a"
    return QueryConfidence(
        status="moderate",
        reasons=[],
        advisory_note=(
            f"Moderate confidence signal above empirical null floor "
            f"(max_aligned_tau={tau_txt}, min_fdr_bh={fdr_txt}); verify dose and "
            "lineage reproducibility."
        ),
    )


def collapse_candidates(
    candidates: Sequence[MatchResultV2],
    *,
    collapse_by: CollapseBy = "none",
    murcko_by_id: Mapping[str, str | None] | None = None,
) -> tuple[list[MatchResultV2], dict[str, list[str]]]:
    """Deterministically collapse redundant chemical scaffolds or MoA classes.

    Preserves the top-ranked representative for each cluster, updates ``cluster_size``,
    and returns ``(collapsed_results, rep_id_to_member_ids)``.
    """
    if collapse_by not in ("none", "scaffold", "moa"):
        raise ValueError(
            f"collapse_by must be 'none', 'scaffold', or 'moa' (got {collapse_by!r})"
        )

    if collapse_by == "none":
        out_list = list(candidates)
        member_map = {c.perturbation_id: [c.perturbation_id] for c in out_list}
        return out_list, member_map

    group_order: list[str] = []
    group_reps: dict[str, MatchResultV2] = {}
    group_members: dict[str, list[str]] = {}

    for cand in candidates:
        key: str
        if collapse_by == "scaffold":
            if cand.scaffold_cluster_id and cand.scaffold_cluster_id.strip():
                key = f"scaf:{cand.scaffold_cluster_id.strip()}"
            elif murcko_by_id is not None:
                murcko = murcko_by_id.get(cand.perturbation_id)
                if murcko and murcko.strip():
                    key = f"murcko:{murcko.strip()}"
                else:
                    key = f"id:{cand.perturbation_id}"
            else:
                key = f"id:{cand.perturbation_id}"
        else:
            if cand.moa and cand.moa.strip():
                key = f"moa:{cand.moa.strip().lower()}"
            else:
                key = f"id:{cand.perturbation_id}"

        if key not in group_reps:
            group_order.append(key)
            group_reps[key] = cand
            group_members[key] = [cand.perturbation_id]
        else:
            group_members[key].append(cand.perturbation_id)

    collapsed: list[MatchResultV2] = []
    rep_to_members: dict[str, list[str]] = {}
    for key in group_order:
        rep = group_reps[key]
        members = group_members[key]
        collapsed.append(rep.model_copy(update={"cluster_size": len(members)}))
        rep_to_members[rep.perturbation_id] = members

    return collapsed, rep_to_members


__all__ = [
    "CollapseBy",
    "DEFAULT_FDR_FLOOR",
    "DEFAULT_HIGH_FDR",
    "DEFAULT_HIGH_TAU",
    "DEFAULT_MIN_MULTILINE_MEDIAN",
    "DEFAULT_MIN_QUERY_COVERAGE",
    "DEFAULT_TAU_FLOOR",
    "collapse_candidates",
    "evaluate_query_confidence",
]
