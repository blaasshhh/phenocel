"""Pydantic v2 ``MatchResult`` & ``ProvenanceBlock`` builders for ``phenocel.scoring``.

DAG invariant: imports ONLY Python stdlib, ``phenocel.schemas``, and
``phenocel.scoring.types``.
"""

from __future__ import annotations

import numbers
from typing import Final, cast

from phenocel.schemas import MatchResult, ProvenanceBlock, QuantizationType
from phenocel.scoring.types import ScoredCandidate, ScoringIndex, SearchResult

_VALID_QUANTIZATIONS: Final[frozenset[str]] = frozenset({"bf16", "int8", "nf4", "n/a"})


def build_provenance(
    index: ScoringIndex,
    row: int | numbers.Integral,
    *,
    cache_hit: bool = False,
) -> ProvenanceBlock:
    """Build a complete, strict ``ProvenanceBlock`` for indexed row ``row``."""
    if isinstance(row, bool) or not isinstance(row, numbers.Integral):
        raise TypeError(f"row must be an integer (got {type(row).__name__})")
    row_idx = int(row)
    if row_idx < 0 or row_idx >= index.n_perturbations:
        raise IndexError(
            f"row {row_idx} out of bounds for {index.n_perturbations} perturbations"
        )

    manifest = index.manifest
    meta = index.metadata

    model_id = str(manifest.get("model_id", "google/cellgemma-e4b"))
    model_revision = str(manifest["model_revision"])
    raw_quant = str(manifest.get("quantization", "bf16"))
    if raw_quant not in _VALID_QUANTIZATIONS:
        raise ValueError(f"Unsupported quantization {raw_quant!r} in index manifest")
    quantization = cast(QuantizationType, raw_quant)

    raw_lineage = manifest.get("cell_lineage")
    cell_lineage = (
        str(raw_lineage).strip()
        if isinstance(raw_lineage, str) and raw_lineage.strip()
        else None
    )

    return ProvenanceBlock(
        model_id=model_id,
        model_revision=model_revision,
        context_id=index.context_id,
        cell_lineage=cell_lineage,
        decoder_name=meta.decoder_used[row_idx],
        backend_type="null",
        quantization=quantization,
        domain_status="in_distribution",
        prompt_sha256=None,
        index_version=index.index_version,
        concentration_um=meta.concentration_um[row_idx],
        n_repeats=max(1, int(meta.n_valid_repeats[row_idx])),
        cache_hit=bool(cache_hit),
    )


def to_match_result(
    index: ScoringIndex,
    candidate: ScoredCandidate,
    *,
    cache_hit: bool = False,
) -> MatchResult:
    """Convert an internal ``ScoredCandidate`` into a strict Pydantic ``MatchResult``."""
    provenance = build_provenance(index, candidate.row_index, cache_hit=cache_hit)
    return MatchResult(
        perturbation_id=candidate.perturbation_id,
        name=candidate.name,
        modality=candidate.modality,
        context_id=candidate.context_id,
        concentration_um=candidate.concentration_um,
        stage1_xsum=candidate.stage1_xsum,
        stage1_xcos=candidate.stage1_xcos,
        stage2_xsum=candidate.stage2_xsum,
        stage2_xcos=candidate.stage2_xcos,
        stage2_spearman=candidate.stage2_spearman,
        tau_score=candidate.tau_score,
        promiscuity_score=candidate.promiscuity_score,
        viability_stress_score=candidate.viability_stress_score,
        target_specificity_score=candidate.target_specificity_score,
        toxicity_alert=candidate.toxicity_alert,
        moa=candidate.moa,
        clinical_phase=candidate.clinical_phase,
        known_targets=list(candidate.known_targets),
        matched_genes_up=list(candidate.matched_genes_up),
        matched_genes_down=list(candidate.matched_genes_down),
        provenance=provenance,
    )


def to_match_results(
    index: ScoringIndex,
    result: SearchResult,
    *,
    cache_hit: bool = False,
) -> list[MatchResult]:
    """Serialize all candidates in a ``SearchResult`` to strict ``MatchResult`` objects."""
    return [
        to_match_result(index, cand, cache_hit=cache_hit)
        for cand in result.candidates
    ]


__all__ = [
    "build_provenance",
    "to_match_result",
    "to_match_results",
]
