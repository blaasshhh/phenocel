"""PhenoCel v0.2 quantitative, Tara-pure, multi-line & offline-functional scoring engine.

Assembles ``tara_math``, ``consensus``, ``empirical_null``, ``viability``, ``mode_c``,
``confidence``, and offline ``phenocel.functional`` into ``PackScorerV2``, emitting
strict Pydantic v2 envelopes (``ScreeningResponseV2``, root-only ``ProvenanceBlockV2``,
``MatchResultV2``, ``MultiLineConsensus``, ``ViabilityAssessment``, ``QueryConfidence``,
``FunctionalPathwayResult``, ``TargetBasalSummaryV2``) with O(1) single-row support
for Modes A, B, and C.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``phenocel.schemas``,
``phenocel.functional``, and sibling modules inside ``phenocel.scoring``.
ZERO imports from ``phenocel.packs``, ``pyarrow``, ``httpx``, ``torch``, or ``pandas``.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from phenocel.functional.collections import (
    FunctionalCollection,
    build_weight_matrix,
    load_bundled_collection,
)
from phenocel.functional.engine import (
    DEFAULT_MIN_PATHWAY_FRACTION,
    DEFAULT_MIN_PATHWAY_GENES,
    compute_ulm_and_wmean,
    explain_pathway_concordance,
    infer_pathway_activities,
    score_pathway_space_cosine,
)
from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE_V2,
    DomainStatus,
    FunctionalMethod,
    FunctionalPathwayResult,
    IdMappingReport,
    IndicationContext,
    KinaseFamily,
    MatchResultV2,
    Modality,
    MultiLineConsensus,
    ProvenanceBlockV2,
    QueryConfidence,
    ScreeningMode,
    ScreeningResponseV2,
    TargetBasalSummaryV2,
)
from phenocel.scoring.confidence import (
    CollapseBy,
    collapse_candidates,
    evaluate_query_confidence,
)
from phenocel.scoring.consensus import (
    DEFAULT_SHRINKAGE_LAMBDA,
    ConsensusBatchResult,
    compute_multiline_consensus_for_query,
    score_single_row_consensus,
)
from phenocel.scoring.empirical_null import (
    calibrate_scores_from_pack,
    calibrate_single_row_from_pack,
)
from phenocel.scoring.mode_c import (
    DEFAULT_MODE_C_DELTA_MIN,
    Stage1SignGuard,
    score_mode_c_catalog,
    score_mode_c_single_row,
)
from phenocel.scoring.pack_protocols import (
    CoverageError,
    PackLike,
    require_cell_line_or_raise,
    require_dose_or_raise,
    require_layer_or_raise,
)
from phenocel.scoring.tara_math import (
    DEFAULT_N0,
    DEFAULT_V2_TOP_N,
    QueryVectorV2,
    build_query_vector,
    score_masked_catalog,
    score_masked_single_row,
)
from phenocel.scoring.viability import (
    assess_row_viability,
    resolve_exclude_pan_cytotoxic,
)

RankMetricV2 = Literal["wxsum", "wxcos", "xsum", "pathway_ulm"]
_VALID_MODALITIES: Final[frozenset[str]] = frozenset(
    {"small_molecule", "crispr_knockdown", "cytokine", "clinical", "combinatorial"}
)
_VALID_RANK_METRICS: Final[frozenset[str]] = frozenset(
    {"wxsum", "wxcos", "xsum", "pathway_ulm"}
)
_SPARSE_QUERY_GENE_CUTOFF: Final[int] = 2000
_MAX_QUERY_FUNCTIONAL_PATHWAYS: Final[int] = 20
_DEFAULT_MODE_C_MODALITIES: Final[tuple[Modality, ...]] = ("small_molecule",)
MAX_NOT_MEASURED_GENES_PREVIEW: Final[int] = 200
DEFAULT_PATHWAY_QUERY_FDR_FLOOR: Final[float] = 0.05


def _validate_cell_lines_param(
    pack: PackLike,
    cell_lines: Sequence[str] | None,
    *,
    effective_pathway_mode: bool,
    use_multiline_consensus: bool,
) -> tuple[str, ...] | None:
    """Validate ``cell_lines`` upfront and forbid silent pan-line substitution (Tara)."""
    if cell_lines is None:
        return None
    if isinstance(cell_lines, (str, bytes)):
        raise ValueError("cell_lines must be a sequence of cell-line names, not a bare str")
    if len(cell_lines) == 0:
        raise ValueError("cell_lines must not be empty when explicitly specified")
    cleaned: list[str] = []
    for cl in cell_lines:
        require_cell_line_or_raise(pack, cl)
        c_str = str(cl).strip()
        if c_str not in cleaned:
            cleaned.append(c_str)
    is_proper_subset = len(pack.cell_lines) > 1 and set(cleaned) != set(pack.cell_lines)
    if is_proper_subset:
        if effective_pathway_mode:
            raise CoverageError(
                f"Pack '{pack.pack_id}/{pack.version}' pathway_activity layer is pan-line only "
                f"and cannot filter to proper cell_lines subset {cleaned!r} "
                f"(pack cell_lines={list(pack.cell_lines)!r}); refusing silent pan-line "
                "substitution."
            )
        if not use_multiline_consensus:
            raise CoverageError(
                f"Pack '{pack.pack_id}/{pack.version}' cannot filter to proper cell_lines subset "
                f"{cleaned!r} when use_multiline_consensus=False (pan-line gene_de cannot filter "
                "by cell line); pass use_multiline_consensus=True or omit cell_lines."
            )
    return tuple(cleaned)


@dataclass(frozen=True)
class SingleRowExplanationResult:
    """O(1) single-row scoring and biological explanation payload for Modes A, B, and C."""

    mode: ScreeningMode
    query_label: str
    candidate: MatchResultV2
    confidence: QueryConfidence
    leading_edge_up: tuple[str, ...]
    leading_edge_down: tuple[str, ...]
    aggravated_genes_up: tuple[str, ...]
    aggravated_genes_down: tuple[str, ...]
    functional_pathways: tuple[FunctionalPathwayResult, ...]
    target_basal_summaries: tuple[TargetBasalSummaryV2, ...]
    provenance: ProvenanceBlockV2
    warnings: tuple[str, ...] = ()


def _normalize_modalities_opt(
    modalities: Collection[Modality] | None,
) -> tuple[frozenset[Modality] | None, tuple[Modality, ...] | None]:
    if modalities is None:
        return None, None
    if isinstance(modalities, (str, bytes)):
        raise ValueError(
            "modalities must be a collection of Modality strings, not a bare str"
        )
    seen: set[Modality] = set()
    ordered: list[Modality] = []
    for mod in modalities:
        if mod not in _VALID_MODALITIES:
            raise ValueError(f"Unsupported modality filter {mod!r}")
        if mod not in seen:
            seen.add(mod)
            ordered.append(mod)
    return frozenset(seen), tuple(ordered)


def _normalize_clinical_phases_opt(
    clinical_phases: Collection[str] | None,
) -> frozenset[str] | None:
    if clinical_phases is None:
        return None
    if isinstance(clinical_phases, (str, bytes)):
        raise ValueError("clinical_phases must be a collection of strings, not a bare str")
    out: set[str] = set()
    for raw in clinical_phases:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"clinical_phases entries must be non-blank strings (got {raw!r})")
        out.add(raw.strip().lower())
    return frozenset(out)


def _validate_max_promiscuity_opt(max_promiscuity: float | None) -> float | None:
    if max_promiscuity is None:
        return None
    if isinstance(max_promiscuity, bool) or not isinstance(
        max_promiscuity, (int, float, np.number)
    ):
        raise ValueError(f"max_promiscuity must be a float in [0.0, 1.0] (got {max_promiscuity!r})")
    val = float(max_promiscuity)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"max_promiscuity must be finite in [0.0, 1.0] (got {max_promiscuity!r})")
    return val


def _upper_gene_map(pack: PackLike) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for sym, idx in pack.gene_metadata.gene_to_col.items():
        key = str(sym).strip().upper()
        if key and key not in lookup:
            lookup[key] = int(idx)
    if len(lookup) < pack.n_genes:
        for idx, sym in enumerate(pack.gene_metadata.hgnc_symbol):
            key = str(sym).strip().upper()
            if key and key not in lookup:
                lookup[key] = idx
    return lookup


def _resolve_known_target_annotations(
    pack: PackLike,
    known_targets: Sequence[str],
    gene_upper_to_col: Mapping[str, int],
) -> tuple[dict[str, list[str]], dict[str, KinaseFamily]]:
    """Map ``known_targets`` to UniProt IDs & kinase families (AlphaFold Kinome recipe)."""
    uniprot_map: dict[str, list[str]] = {}
    kinase_map: dict[str, KinaseFamily] = {}
    for raw_t in known_targets:
        t_clean = str(raw_t).strip()
        if not t_clean:
            continue
        col = gene_upper_to_col.get(t_clean.upper())
        if col is None:
            continue
        canon_sym = pack.gene_metadata.hgnc_symbol[col]
        u_ids = [u for u in pack.gene_metadata.uniprot_ids[col] if str(u).strip()]
        if u_ids:
            uniprot_map[canon_sym] = u_ids
        kinase_map[canon_sym] = pack.gene_metadata.kinase_family[col]
    return uniprot_map, kinase_map


def _build_dense_query_for_functional(
    pack: PackLike,
    *,
    lfc_map: Mapping[str, float] | None = None,
    up_genes: Sequence[str] | None = None,
    down_genes: Sequence[str] | None = None,
    query_vec: NDArray[np.floating[Any]] | None = None,
    gene_upper_to_col: Mapping[str, int],
) -> NDArray[np.float64]:
    """Construct a Tara-pure ``(G,)`` dense vector (unmeasured = ``NaN``, never ``0.0``)."""
    g = pack.n_genes
    if query_vec is not None:
        arr = np.asarray(query_vec, dtype=np.float64)
        return np.where(np.isfinite(arr), arr, np.nan)

    out = np.full(g, np.nan, dtype=np.float64)
    if lfc_map is not None:
        for raw_g, raw_v in lfc_map.items():
            sym = str(raw_g).strip().upper()
            col = gene_upper_to_col.get(sym)
            if col is None:
                continue
            val = float(raw_v)
            if math.isfinite(val):
                out[col] = val
        return out

    if up_genes is not None:
        seen_u: set[str] = set()
        rank = 0
        for raw_g in up_genes:
            sym = str(raw_g).strip().upper()
            if not sym or sym in seen_u:
                continue
            seen_u.add(sym)
            rank += 1
            col = gene_upper_to_col.get(sym)
            if col is not None:
                out[col] = 1.0 / math.log2(float(rank) + 1.0)
    if down_genes is not None:
        seen_d: set[str] = set()
        rank = 0
        for raw_g in down_genes:
            sym = str(raw_g).strip().upper()
            if not sym or sym in seen_d:
                continue
            seen_d.add(sym)
            rank += 1
            col = gene_upper_to_col.get(sym)
            if col is not None:
                out[col] = -1.0 / math.log2(float(rank) + 1.0)
    return out


def _build_provenance_v2(
    pack: PackLike,
    *,
    cell_lines_scope: Sequence[str],
    dose_um: float | None,
    scoring_method: str,
    indication_context: IndicationContext,
    predictor_id: str | None = None,
    domain_status: DomainStatus = "in_distribution",
) -> ProvenanceBlockV2:
    resolved_predictor = predictor_id
    if pack.evidence_tier == "virtual_cell_gpu" and resolved_predictor is None:
        raw_pred = pack.raw_manifest.get("predictor_id")
        if isinstance(raw_pred, str) and raw_pred.strip():
            resolved_predictor = raw_pred.strip()
        else:
            resolved_predictor = "google/cellgemma-e4b"
    return ProvenanceBlockV2(
        pack_id=pack.pack_id,
        pack_version=pack.version,
        evidence_tier=pack.evidence_tier,
        license_tier=pack.license_tier,
        upstream_license=pack.upstream_license,
        cell_lines_scope=[str(cl).strip() for cl in cell_lines_scope if str(cl).strip()],
        dose_um=dose_um,
        predictor_id=resolved_predictor,
        quantization="n/a",
        domain_status=domain_status,
        scoring_method=scoring_method,
        indication_context=indication_context,
        air_gapped=True,
        research_use_only_notice=RESEARCH_USE_ONLY_NOTICE_V2,
    )


def _find_crispr_row_for_gene(pack: PackLike, gene_symbol: str) -> int:
    """Resolve a ``crispr_knockdown`` perturbation row for ``gene_symbol`` inside ``pack``."""
    target = gene_symbol.strip().upper()
    if not target:
        raise ValueError("gene_symbol must be a non-blank string")

    meta = pack.metadata
    # Priority 1: exact name match among crispr_knockdown rows
    for idx in range(pack.n_perturbations):
        if meta.modality[idx] != "crispr_knockdown":
            continue
        if meta.name[idx].strip().upper() == target:
            return idx
    # Priority 2: perturbation_id exact or suffix match among crispr_knockdown rows
    suffix = f"_{target}"
    for idx in range(pack.n_perturbations):
        if meta.modality[idx] != "crispr_knockdown":
            continue
        pid_u = meta.perturbation_id[idx].strip().upper()
        if pid_u == target or pid_u.endswith(suffix):
            return idx
    # Priority 3: known_targets membership among crispr_knockdown rows
    for idx in range(pack.n_perturbations):
        if meta.modality[idx] != "crispr_knockdown":
            continue
        if any(str(t).strip().upper() == target for t in meta.known_targets[idx]):
            return idx

    raise CoverageError(
        f"CRISPR knockdown perturbation for gene_symbol {gene_symbol!r} not found in pack "
        f"'{pack.pack_id}/{pack.version}'"
    )


class PackScorerV2:
    """High-level v0.2 pharmacotranscriptomics scorer operating over any ``PackLike``."""

    def __init__(
        self,
        *,
        functional_collection: str | FunctionalCollection = "compact_primary",
        functional_method: FunctionalMethod = "ulm",
        default_top_n: int = DEFAULT_V2_TOP_N,
        default_n0: float = DEFAULT_N0,
        min_measured_genes: int = 10,
        shrinkage_lambda: float = DEFAULT_SHRINKAGE_LAMBDA,
    ) -> None:
        if functional_method not in ("ulm", "wmean"):
            raise ValueError(
                f"functional_method must be 'ulm' or 'wmean' (got {functional_method!r})"
            )
        self._functional_collection: str | FunctionalCollection = functional_collection
        self._functional_method: FunctionalMethod = functional_method
        self._default_top_n: int = int(default_top_n)
        self._default_n0: float = float(default_n0)
        self._min_measured_genes: int = int(min_measured_genes)
        self._shrinkage_lambda: float = float(shrinkage_lambda)

    def _compute_query_pathway_stats(
        self,
        pack: PackLike,
        q_dense: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float | None, str]:
        """Compute aligned query pathway ULM t-vector, min ULM BH-FDR, and method."""
        require_layer_or_raise(pack, "pathway_activity")
        pw_layer = pack.pathway_activity
        if pw_layer is None:
            raise CoverageError(
                f"Layer 'pathway_activity' is not available in pack '{pack.pack_id}/{pack.version}'"
            )

        col_name = pw_layer.metadata.get("collection", self._functional_collection)
        if isinstance(col_name, FunctionalCollection):
            col_obj = col_name
        elif isinstance(col_name, str) and col_name.strip():
            col_obj = load_bundled_collection(col_name.strip())
        elif isinstance(self._functional_collection, FunctionalCollection):
            col_obj = self._functional_collection
        else:
            col_obj = load_bundled_collection(self._functional_collection)

        w_csc, total_sizes = build_weight_matrix(col_obj, pack.gene_metadata.hgnc_symbol)
        n_fin = int(np.sum(np.isfinite(q_dense)))
        is_sparse = n_fin < _SPARSE_QUERY_GENE_CUTOFF
        min_pw_genes = 3 if is_sparse else DEFAULT_MIN_PATHWAY_GENES
        min_pw_frac = 0.0 if is_sparse else DEFAULT_MIN_PATHWAY_FRACTION

        res = compute_ulm_and_wmean(
            q_dense,
            w_csc,
            total_sizes,
            min_measured_genes=min(self._min_measured_genes, max(3, min_pw_genes)),
            min_pathway_genes=min_pw_genes,
            min_pathway_fraction=min_pw_frac,
        )
        method_used = str(pw_layer.metadata.get("method", "ulm"))
        q_scores = res["ulm_t"] if method_used == "ulm" else res["wmean"]
        q_fdrs = res["ulm_fdr"]

        # Align strictly to pack.pathway_activity.pathway_ids order.
        pid_to_idx = {pid: idx for idx, pid in enumerate(col_obj.pathway_ids)}
        aligned = np.full(len(pw_layer.pathway_ids), np.nan, dtype=np.float64)
        aligned_fdr = np.full(len(pw_layer.pathway_ids), np.nan, dtype=np.float64)
        for p_pos, pid in enumerate(pw_layer.pathway_ids):
            src_idx = pid_to_idx.get(pid)
            if src_idx is not None:
                aligned[p_pos] = q_scores[src_idx]
                aligned_fdr[p_pos] = q_fdrs[src_idx]

        fin_fdr = aligned_fdr[np.isfinite(aligned_fdr)]
        min_fdr: float | None = float(np.min(fin_fdr)) if fin_fdr.size > 0 else None
        return aligned, min_fdr, method_used

    def _compute_query_pathway_vector(
        self,
        pack: PackLike,
        q_dense: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute query ULM t-vector aligned strictly to ``pack.pathway_activity.pathway_ids``."""
        aligned, _min_fdr, _method = self._compute_query_pathway_stats(pack, q_dense)
        return aligned

    def _infer_query_functional_pathways(
        self,
        pack: PackLike,
        q_dense: NDArray[np.float64],
    ) -> list[FunctionalPathwayResult]:
        n_fin = int(np.sum(np.isfinite(q_dense)))
        if n_fin < 3:
            return []
        is_sparse = n_fin < _SPARSE_QUERY_GENE_CUTOFF
        min_pw_genes = 3 if is_sparse else DEFAULT_MIN_PATHWAY_GENES
        min_pw_frac = 0.0 if is_sparse else DEFAULT_MIN_PATHWAY_FRACTION
        all_pw = infer_pathway_activities(
            q_dense,
            pack.gene_metadata.hgnc_symbol,
            collection=self._functional_collection,
            method=self._functional_method,
            min_measured_genes=min(self._min_measured_genes, max(3, min_pw_genes)),
            min_pathway_genes=min_pw_genes,
            min_pathway_fraction=min_pw_frac,
        )
        measured = [p for p in all_pw if p.status == "measured"]
        return measured[:_MAX_QUERY_FUNCTIONAL_PATHWAYS]

    def _build_match_result(
        self,
        pack: PackLike,
        row_idx: int,
        *,
        tau_score: float,
        raw_score: float,
        fdr_bh: float | None,
        consensus: MultiLineConsensus | None,
        viability_tuple: tuple[Any, bool],
        n_genes_measured: int,
        gene_upper_to_col: Mapping[str, int],
        target_specificity_score: float | None = None,
        matched_genes_up: Sequence[str] = (),
        matched_genes_down: Sequence[str] = (),
        aggravated_genes_up: Sequence[str] = (),
        aggravated_genes_down: Sequence[str] = (),
    ) -> MatchResultV2:
        meta = pack.metadata
        raw_prom = float(meta.promiscuity_score[row_idx])
        prom_val: float | None = raw_prom if math.isfinite(raw_prom) else None
        known_targets = list(meta.known_targets[row_idx])
        uniprot_map, kinase_map = _resolve_known_target_annotations(
            pack, known_targets, gene_upper_to_col
        )
        viability_obj, _is_pan = viability_tuple
        return MatchResultV2(
            perturbation_id=meta.perturbation_id[row_idx],
            name=meta.name[row_idx],
            modality=meta.modality[row_idx],
            evidence_tier=pack.evidence_tier,
            dose_um=meta.dose_um[row_idx],
            tau_score=float(max(-100.0, min(100.0, tau_score))),
            raw_score=float(raw_score),
            fdr_bh=(
                float(max(0.0, min(1.0, fdr_bh)))
                if fdr_bh is not None and math.isfinite(fdr_bh)
                else None
            ),
            promiscuity_score=prom_val,
            consensus=consensus,
            viability=viability_obj,
            target_specificity_score=(
                float(target_specificity_score)
                if target_specificity_score is not None and math.isfinite(target_specificity_score)
                else None
            ),
            scaffold_cluster_id=meta.scaffold_cluster_id[row_idx],
            cluster_size=1,
            moa=meta.moa[row_idx],
            clinical_phase=meta.clinical_phase[row_idx],
            known_targets=known_targets,
            known_target_uniprot_ids=uniprot_map,
            known_target_kinase_families=kinase_map,
            smiles_canonical=meta.smiles_canonical[row_idx],
            inchikey=meta.inchikey[row_idx],
            n_genes_measured=max(0, int(n_genes_measured)),
            matched_genes_up=list(matched_genes_up),
            matched_genes_down=list(matched_genes_down),
            aggravated_genes_up=list(aggravated_genes_up),
            aggravated_genes_down=list(aggravated_genes_down),
        )

    def _run_signature_screen(
        self,
        pack: PackLike,
        *,
        mode: ScreeningMode,
        query: QueryVectorV2,
        q_dense: NDArray[np.float64],
        direction: Literal["mimic", "reverse"],
        rank_metric: RankMetricV2,
        use_multiline_consensus: bool,
        use_pathway_space: bool,
        strict_sign: bool,
        top_k: int,
        cell_lines: Sequence[str] | None,
        organ_scope: str | None,
        dose_um: float | None,
        modalities: Collection[Modality] | None,
        clinical_phases: Collection[str] | None,
        max_promiscuity: float | None,
        indication_context: IndicationContext,
        exclude_pan_cytotoxic: bool | None,
        collapse_by: CollapseBy,
        allow_low_signal: bool,
        compute_functional_pathways: bool,
        max_matched_genes: int,
        id_mapping_report: IdMappingReport | None,
        domain_weak_neuro_cardio: bool,
    ) -> ScreeningResponseV2:
        if direction not in ("mimic", "reverse"):
            raise ValueError(f"direction must be 'mimic' or 'reverse' (got {direction!r})")
        if rank_metric not in _VALID_RANK_METRICS:
            raise ValueError(
                f"rank_metric must be one of {sorted(_VALID_RANK_METRICS)} (got {rank_metric!r})"
            )
        if isinstance(top_k, bool) or top_k < 1:
            raise ValueError(f"top_k must be >= 1 (got {top_k!r})")
        if indication_context not in ("oncology", "non_oncology", "unspecified"):
            raise ValueError(f"Unsupported indication_context {indication_context!r}")

        mod_set, mod_tuple = _normalize_modalities_opt(modalities)
        phase_set = _normalize_clinical_phases_opt(clinical_phases)
        max_prom = _validate_max_promiscuity_opt(max_promiscuity)

        effective_pathway_mode = bool(use_pathway_space or (rank_metric == "pathway_ulm"))

        # Enforce zero silent substitution on dose_um and cell_lines immediately.
        if dose_um is not None:
            require_dose_or_raise(pack, dose_um)
        cleaned_cell_lines = _validate_cell_lines_param(
            pack,
            cell_lines,
            effective_pathway_mode=effective_pathway_mode,
            use_multiline_consensus=use_multiline_consensus,
        )

        m = pack.n_perturbations
        gene_upper_to_col = _upper_gene_map(pack)
        warnings_list: list[str] = []
        abstain_low_overlap = False
        abstain_below_null = False
        consensus_batch: ConsensusBatchResult | None = None

        gene_metric: Literal["wxsum", "wxcos", "xsum"] = (
            "wxsum" if rank_metric == "pathway_ulm" else rank_metric
        )

        # Always compute gene-space measured counts (and base scores when needed).
        gene_cat_scores = score_masked_catalog(
            query,
            pack.gene_de,
            metrics=(gene_metric,),
            n0=self._default_n0,
        )
        n_genes_meas_per_row = gene_cat_scores["n_genes_measured"]

        if effective_pathway_mode:
            require_layer_or_raise(pack, "pathway_activity")
            pw_layer = pack.pathway_activity
            assert pw_layer is not None
            q_pw_vec, min_q_pw_fdr, pw_method = self._compute_query_pathway_stats(pack, q_dense)
            if pw_method == "ulm" and (
                min_q_pw_fdr is None or min_q_pw_fdr > DEFAULT_PATHWAY_QUERY_FDR_FLOOR
            ):
                abstain_below_null = True
                fdr_txt = f"{min_q_pw_fdr:.3f}" if min_q_pw_fdr is not None else "n/a"
                warnings_list.append(
                    "Query exhibits no statistically significant ULM pathway enrichment "
                    f"(min pathway BH-FDR={fdr_txt} > {DEFAULT_PATHWAY_QUERY_FDR_FLOOR:.2f}); "
                    "cosine similarity on unenriched pathway t-statistics cannot separate "
                    "signal from noise — abstaining (below_null_floor)."
                )
            n_fin_q = int(np.sum(np.isfinite(q_dense)))
            min_sh = 5 if n_fin_q < _SPARSE_QUERY_GENE_CUTOFF else 10
            raw_scores = score_pathway_space_cosine(
                q_pw_vec,
                np.asarray(pw_layer.scores, dtype=np.float64),
                min_shared=min_sh,
                n0=self._default_n0,
            )
            cal_metric_key = "pathway_ulm"
            scoring_method = "pathway_ulm_cosine"
            cell_lines_scope: Sequence[str] = (
                cleaned_cell_lines if cleaned_cell_lines is not None else pack.cell_lines
            )
        else:
            if use_multiline_consensus and (
                pack.cell_line_stats is not None or cleaned_cell_lines is not None
            ):
                consensus_batch = compute_multiline_consensus_for_query(
                    query,
                    pack,
                    metric=gene_metric,
                    direction=direction,
                    cell_lines=cleaned_cell_lines,
                    organ_scope=organ_scope,
                    n0=self._default_n0,
                    shrinkage_lambda=self._shrinkage_lambda,
                )
                if consensus_batch.diagnostic_warning:
                    warnings_list.append(consensus_batch.diagnostic_warning)
                if consensus_batch.abstain_low_overlap:
                    abstain_low_overlap = True
                    raw_scores = np.full(m, np.nan, dtype=np.float64)
                    scoring_method = f"multiline_trimean_{gene_metric}"
                elif consensus_batch.used_cell_line_stats:
                    raw_scores = consensus_batch.consensus_scores
                    scoring_method = f"multiline_trimean_{gene_metric}"
                else:
                    raw_scores = gene_cat_scores[gene_metric]
                    scoring_method = f"masked_{gene_metric}"
                cell_lines_scope = consensus_batch.cell_lines_evaluated
            else:
                raw_scores = gene_cat_scores[gene_metric]
                scoring_method = f"masked_{gene_metric}"
                cell_lines_scope = (
                    cleaned_cell_lines if cleaned_cell_lines is not None else pack.cell_lines
                )
            cal_metric_key = gene_metric

        cal = calibrate_scores_from_pack(
            raw_scores,
            pack,
            cal_metric_key,
            modalities=mod_tuple,
        )
        warnings_list.extend(cal.warnings)

        dir_sign = -1.0 if direction == "reverse" else 1.0
        exclude_pan = resolve_exclude_pan_cytotoxic(indication_context, exclude_pan_cytotoxic)
        meta = pack.metadata

        eligible_rows: list[int] = []
        viability_cache: dict[int, tuple[Any, bool]] = {}
        n_excluded_pan_cytotoxic = 0

        for row_i in range(m):
            if query.exclude_row is not None and row_i == query.exclude_row:
                continue
            if mod_set is not None and meta.modality[row_i] not in mod_set:
                continue
            if dose_um is not None:
                row_dose = meta.dose_um[row_i]
                if row_dose is None or not math.isclose(row_dose, float(dose_um), rel_tol=1e-6):
                    continue
            if phase_set is not None:
                row_phase = meta.clinical_phase[row_i]
                if row_phase is None or row_phase.strip().lower() not in phase_set:
                    continue
            if max_prom is not None:
                prom_i = float(meta.promiscuity_score[row_i])
                if math.isfinite(prom_i) and prom_i > max_prom:
                    continue

            r_val = float(raw_scores[row_i])
            t_val = float(cal.tau[row_i])
            if not (math.isfinite(r_val) and math.isfinite(t_val)):
                continue
            if strict_sign and not (dir_sign * r_val > 0.0 and dir_sign * t_val > 0.0):
                continue

            viab_pair = assess_row_viability(pack, row_i, indication_context=indication_context)
            if exclude_pan and viab_pair[1]:
                n_excluded_pan_cytotoxic += 1
                continue

            viability_cache[row_i] = viab_pair
            eligible_rows.append(row_i)

        if n_excluded_pan_cytotoxic > 0:
            warnings_list.append(
                f"Indication policy ({indication_context!r}): excluded "
                f"{n_excluded_pan_cytotoxic} pan-cytotoxic candidate(s) "
                "(pass exclude_pan_cytotoxic=False to inspect them)."
            )

        # Deterministic ranking: directional tau desc, directional raw_score desc, pid asc.
        eligible_rows.sort(
            key=lambda idx: (
                -(dir_sign * float(cal.tau[idx])),
                -(dir_sign * float(raw_scores[idx])),
                meta.perturbation_id[idx],
            )
        )

        aligned_taus = [dir_sign * float(cal.tau[idx]) for idx in eligible_rows]
        fdr_list: list[float | None] = [
            float(cal.fdr_bh[idx]) if math.isfinite(float(cal.fdr_bh[idx])) else None
            for idx in eligible_rows
        ]

        median_lines_meas: float | None = None
        if eligible_rows and len(pack.cell_lines) >= 3:
            sample_rows = eligible_rows[:top_k]
            if consensus_batch is not None and consensus_batch.used_cell_line_stats:
                line_counts = [int(consensus_batch.n_lines_measured[idx]) for idx in sample_rows]
            else:
                line_counts = [int(meta.n_lines_measured[idx]) for idx in sample_rows]
            median_lines_meas = float(np.median(np.asarray(line_counts, dtype=np.float64)))

        confidence = evaluate_query_confidence(
            mode=mode,
            n_genes_input=query.n_input_genes,
            n_genes_measured=query.n_matched_genes,
            query_coverage=query.query_coverage,
            aligned_taus=aligned_taus,
            fdr_bhs=fdr_list,
            n_pack_lines=len(pack.cell_lines),
            median_lines_measured=median_lines_meas,
            abstain_low_overlap=abstain_low_overlap,
            abstain_below_null=abstain_below_null,
            min_measured_genes=self._min_measured_genes,
            domain_weak_neuro_cardio=domain_weak_neuro_cardio,
            calibration_method=cal.calibration_method,
        )

        # Build candidate MatchResultV2 rows only when returning results.
        final_results: list[MatchResultV2] = []
        if confidence.status != "abstain" or allow_low_signal:
            if confidence.status == "abstain" and allow_low_signal:
                warnings_list.append(
                    "Exploratory results returned below abstention threshold "
                    "(allow_low_signal=True)."
                )
            rows_to_build = (
                eligible_rows if collapse_by != "none" else eligible_rows[:top_k]
            )
            built_pre_collapse: list[MatchResultV2] = []
            murcko_map: dict[str, str | None] = {}
            for row_i in rows_to_build:
                cons_obj = (
                    consensus_batch.to_row_consensus(row_i)
                    if consensus_batch is not None and consensus_batch.used_cell_line_stats
                    else None
                )
                fdr_i = float(cal.fdr_bh[row_i])
                built_pre_collapse.append(
                    self._build_match_result(
                        pack,
                        row_i,
                        tau_score=float(cal.tau[row_i]),
                        raw_score=float(raw_scores[row_i]),
                        fdr_bh=fdr_i if math.isfinite(fdr_i) else None,
                        consensus=cons_obj,
                        viability_tuple=viability_cache[row_i],
                        n_genes_measured=int(round(float(n_genes_meas_per_row[row_i]))),
                        gene_upper_to_col=gene_upper_to_col,
                    )
                )
                murcko_map[meta.perturbation_id[row_i]] = meta.murcko_scaffold[row_i]

            if collapse_by != "none":
                collapsed_all, _ = collapse_candidates(
                    built_pre_collapse,
                    collapse_by=collapse_by,
                    murcko_by_id=murcko_map,
                )
                selected = collapsed_all[:top_k]
            else:
                selected = built_pre_collapse[:top_k]

            # Populate leading-edge up/down & aggravated genes strictly for top_k winners.
            for item in selected:
                r_idx = pack.row_of(item.perturbation_id)
                row_vals, _ = pack.gene_de_row(r_idx)
                single_le = score_masked_single_row(
                    query,
                    row_vals,
                    gene_vocab=pack.gene_metadata.hgnc_symbol,
                    direction=direction,
                    n0=self._default_n0,
                    max_matched_genes=max_matched_genes,
                )
                final_results.append(
                    item.model_copy(
                        update={
                            "matched_genes_up": list(single_le.matched_genes_up),
                            "matched_genes_down": list(single_le.matched_genes_down),
                            "aggravated_genes_up": list(single_le.aggravated_genes_up),
                            "aggravated_genes_down": list(single_le.aggravated_genes_down),
                        }
                    )
                )

        functional_pathways: list[FunctionalPathwayResult] = []
        if compute_functional_pathways:
            functional_pathways = self._infer_query_functional_pathways(pack, q_dense)

        provenance = _build_provenance_v2(
            pack,
            cell_lines_scope=cell_lines_scope,
            dose_um=dose_um,
            scoring_method=scoring_method,
            indication_context=indication_context,
        )

        raw_not_meas = query.not_measured_genes
        if len(raw_not_meas) > MAX_NOT_MEASURED_GENES_PREVIEW:
            not_measured_preview = list(raw_not_meas[:MAX_NOT_MEASURED_GENES_PREVIEW])
            warnings_list.append(
                f"not_measured_genes preview capped at {MAX_NOT_MEASURED_GENES_PREVIEW} of "
                f"{len(raw_not_meas)} total unmeasured query gene(s) "
                f"(n_genes_measured={query.n_matched_genes}/{query.n_input_genes})."
            )
        else:
            not_measured_preview = list(raw_not_meas)

        return ScreeningResponseV2(
            mode=mode,
            query_summary=query.label,
            results=final_results,
            confidence=confidence,
            allow_low_signal=allow_low_signal,
            n_genes_input=query.n_input_genes,
            n_genes_measured=query.n_matched_genes,
            query_coverage=query.query_coverage,
            not_measured_genes=not_measured_preview,
            id_mapping_report=id_mapping_report,
            functional_pathways=functional_pathways,
            target_basal_summaries=[],
            warnings=warnings_list,
            provenance=provenance,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE_V2,
        )

    def search_phenocopies(
        self,
        pack: PackLike,
        *,
        perturbation_id: str | None = None,
        gene_symbol: str | None = None,
        query_vec: NDArray[np.floating[Any]] | None = None,
        lfc_map: Mapping[str, float] | None = None,
        direction: Literal["mimic", "reverse"] = "mimic",
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        strict_sign: bool = True,
        top_k: int = 25,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        dose_um: float | None = None,
        modalities: Collection[Modality] | None = None,
        clinical_phases: Collection[str] | None = None,
        max_promiscuity: float | None = None,
        indication_context: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        compute_functional_pathways: bool = True,
        max_matched_genes: int = 15,
        query_label: str | None = None,
        id_mapping_report: IdMappingReport | None = None,
        domain_weak_neuro_cardio: bool = False,
    ) -> ScreeningResponseV2:
        """Mode A: Screen phenocopies or antagonists of a catalog perturbation or profile."""
        n_sources = sum(
            x is not None for x in (perturbation_id, gene_symbol, query_vec, lfc_map)
        )
        if n_sources != 1:
            raise ValueError(
                "search_phenocopies requires exactly one of: "
                "perturbation_id, gene_symbol, query_vec, or lfc_map"
            )

        effective_top_n = self._default_top_n if top_n is None else int(top_n)
        gene_upper_to_col = _upper_gene_map(pack)
        exclude_row: int | None = None
        resolved_vec: NDArray[np.floating[Any]] | None = query_vec

        if perturbation_id is not None:
            q_row = pack.row_of(perturbation_id)
            row_vals, _ = pack.gene_de_row(q_row)
            resolved_vec = row_vals
            exclude_row = q_row
            label = (
                query_label
                or f"Mode A ({direction}): {pack.metadata.name[q_row]} [{perturbation_id}]"
            )
        elif gene_symbol is not None:
            q_row = _find_crispr_row_for_gene(pack, gene_symbol)
            row_vals, _ = pack.gene_de_row(q_row)
            resolved_vec = row_vals
            exclude_row = q_row
            label = query_label or f"Mode A ({direction}): CRISPRi {gene_symbol.strip().upper()}"
        elif lfc_map is not None:
            label = query_label or f"Mode A ({direction}): external lfc_map ({len(lfc_map)} genes)"
        else:
            label = query_label or f"Mode A ({direction}): external vector"

        query = build_query_vector(
            pack.gene_metadata.hgnc_symbol,
            lfc_map=lfc_map,
            query_vec=resolved_vec,
            top_n=effective_top_n,
            label=label,
            exclude_row=exclude_row,
            gene_to_col=pack.gene_metadata.gene_to_col,
        )
        q_dense = _build_dense_query_for_functional(
            pack,
            lfc_map=lfc_map,
            query_vec=resolved_vec,
            gene_upper_to_col=gene_upper_to_col,
        )

        return self._run_signature_screen(
            pack,
            mode="mode_a_phenocopy",
            query=query,
            q_dense=q_dense,
            direction=direction,
            rank_metric=rank_metric,
            use_multiline_consensus=use_multiline_consensus,
            use_pathway_space=use_pathway_space,
            strict_sign=strict_sign,
            top_k=top_k,
            cell_lines=cell_lines,
            organ_scope=organ_scope,
            dose_um=dose_um,
            modalities=modalities,
            clinical_phases=clinical_phases,
            max_promiscuity=max_promiscuity,
            indication_context=indication_context,
            exclude_pan_cytotoxic=exclude_pan_cytotoxic,
            collapse_by=collapse_by,
            allow_low_signal=allow_low_signal,
            compute_functional_pathways=compute_functional_pathways,
            max_matched_genes=max_matched_genes,
            id_mapping_report=id_mapping_report,
            domain_weak_neuro_cardio=domain_weak_neuro_cardio,
        )

    def reverse_disease_signature(
        self,
        pack: PackLike,
        *,
        up_genes: Sequence[str] | None = None,
        down_genes: Sequence[str] | None = None,
        lfc_map: Mapping[str, float] | None = None,
        query_vec: NDArray[np.floating[Any]] | None = None,
        direction: Literal["mimic", "reverse"] = "reverse",
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        strict_sign: bool = True,
        top_k: int = 25,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        dose_um: float | None = None,
        modalities: Collection[Modality] | None = None,
        clinical_phases: Collection[str] | None = None,
        max_promiscuity: float | None = None,
        indication_context: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        compute_functional_pathways: bool = True,
        max_matched_genes: int = 15,
        query_label: str | None = None,
        id_mapping_report: IdMappingReport | None = None,
        domain_weak_neuro_cardio: bool = False,
    ) -> ScreeningResponseV2:
        """Mode B: Screen compounds reversing (or mimicking) an external disease signature."""
        effective_top_n = self._default_top_n if top_n is None else int(top_n)
        gene_upper_to_col = _upper_gene_map(pack)

        if query_label:
            label = query_label
        elif lfc_map is not None:
            label = f"Mode B ({direction}): quantitative signature ({len(lfc_map)} genes)"
        elif query_vec is not None:
            label = f"Mode B ({direction}): dense signature ({len(pack.gene_metadata)} genes)"
        else:
            n_u = len(up_genes) if up_genes is not None else 0
            n_d = len(down_genes) if down_genes is not None else 0
            label = f"Mode B ({direction}): discrete signature ({n_u} up, {n_d} down)"

        query = build_query_vector(
            pack.gene_metadata.hgnc_symbol,
            lfc_map=lfc_map,
            up_genes=up_genes,
            down_genes=down_genes,
            query_vec=query_vec,
            top_n=effective_top_n,
            label=label,
            gene_to_col=pack.gene_metadata.gene_to_col,
        )
        q_dense = _build_dense_query_for_functional(
            pack,
            lfc_map=lfc_map,
            up_genes=up_genes,
            down_genes=down_genes,
            query_vec=query_vec,
            gene_upper_to_col=gene_upper_to_col,
        )

        return self._run_signature_screen(
            pack,
            mode="mode_b_reversal",
            query=query,
            q_dense=q_dense,
            direction=direction,
            rank_metric=rank_metric,
            use_multiline_consensus=use_multiline_consensus,
            use_pathway_space=use_pathway_space,
            strict_sign=strict_sign,
            top_k=top_k,
            cell_lines=cell_lines,
            organ_scope=organ_scope,
            dose_um=dose_um,
            modalities=modalities,
            clinical_phases=clinical_phases,
            max_promiscuity=max_promiscuity,
            indication_context=indication_context,
            exclude_pan_cytotoxic=exclude_pan_cytotoxic,
            collapse_by=collapse_by,
            allow_low_signal=allow_low_signal,
            compute_functional_pathways=compute_functional_pathways,
            max_matched_genes=max_matched_genes,
            id_mapping_report=id_mapping_report,
            domain_weak_neuro_cardio=domain_weak_neuro_cardio,
        )

    def find_target_modulators(
        self,
        pack: PackLike,
        target_genes: Sequence[str] | Mapping[str, Literal["up", "down"]],
        *,
        direction: Literal["up", "down"] = "down",
        delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
        stage1_sign_guard: Stage1SignGuard = "no_contradiction",
        top_k: int = 25,
        dose_um: float | None = None,
        modalities: Collection[Modality] | None = _DEFAULT_MODE_C_MODALITIES,
        clinical_phases: Collection[str] | None = None,
        max_promiscuity: float | None = None,
        indication_context: IndicationContext = "unspecified",
        exclude_pan_cytotoxic: bool | None = None,
        collapse_by: CollapseBy = "none",
        allow_low_signal: bool = False,
        query_label: str | None = None,
        id_mapping_report: IdMappingReport | None = None,
    ) -> ScreeningResponseV2:
        """Mode C: Moderated target mRNA modulation with Tara basal & abstention guardrails."""
        if isinstance(top_k, bool) or top_k < 1:
            raise ValueError(f"top_k must be >= 1 (got {top_k!r})")
        if indication_context not in ("oncology", "non_oncology", "unspecified"):
            raise ValueError(f"Unsupported indication_context {indication_context!r}")

        _mod_set, mod_tuple = _normalize_modalities_opt(modalities)
        phase_set = _normalize_clinical_phases_opt(clinical_phases)
        max_prom = _validate_max_promiscuity_opt(max_promiscuity)

        if dose_um is not None:
            require_dose_or_raise(pack, dose_um)

        mc = score_mode_c_catalog(
            pack,
            target_genes,
            direction=direction,
            delta_min=delta_min,
            stage1_sign_guard=stage1_sign_guard,
            modalities=mod_tuple,
        )

        exclude_pan = resolve_exclude_pan_cytotoxic(indication_context, exclude_pan_cytotoxic)
        meta = pack.metadata
        gene_upper_to_col = _upper_gene_map(pack)

        warnings_list: list[str] = []
        eligible_rows: list[int] = []
        exploratory_rows: list[int] = []
        viability_cache: dict[int, tuple[Any, bool]] = {}
        n_excluded_pan_cytotoxic = 0

        for row_i in range(pack.n_perturbations):
            if mod_tuple is not None and meta.modality[row_i] not in mod_tuple:
                continue
            if dose_um is not None:
                row_dose = meta.dose_um[row_i]
                if row_dose is None or not math.isclose(row_dose, float(dose_um), rel_tol=1e-6):
                    continue
            if phase_set is not None:
                row_phase = meta.clinical_phase[row_i]
                if row_phase is None or row_phase.strip().lower() not in phase_set:
                    continue
            if max_prom is not None:
                prom_i = float(meta.promiscuity_score[row_i])
                if math.isfinite(prom_i) and prom_i > max_prom:
                    continue

            spec_i = float(mc.target_specificity[row_i])
            tau_i = float(mc.tau[row_i])
            if not (math.isfinite(spec_i) and math.isfinite(tau_i)):
                continue

            viab_pair = assess_row_viability(pack, row_i, indication_context=indication_context)
            if exclude_pan and viab_pair[1]:
                n_excluded_pan_cytotoxic += 1
                continue

            viability_cache[row_i] = viab_pair
            if bool(mc.eligible_mask[row_i]):
                eligible_rows.append(row_i)
            else:
                exploratory_rows.append(row_i)

        if n_excluded_pan_cytotoxic > 0:
            warnings_list.append(
                f"Indication policy ({indication_context!r}): excluded "
                f"{n_excluded_pan_cytotoxic} pan-cytotoxic candidate(s) "
                "(pass exclude_pan_cytotoxic=False to inspect them)."
            )

        eligible_rows.sort(
            key=lambda idx: (
                -float(mc.target_specificity[idx]),
                -float(mc.target_signal[idx]),
                meta.perturbation_id[idx],
            )
        )
        exploratory_rows.sort(
            key=lambda idx: (
                -float(mc.target_specificity[idx]),
                -float(mc.target_signal[idx]),
                meta.perturbation_id[idx],
            )
        )

        n_targets_input = len(mc.targets)
        not_measured_targets = [
            ts.gene for ts in mc.target_summaries if ts.n_catalog_measured == 0
        ]
        n_targets_measured = n_targets_input - len(not_measured_targets)
        coverage = (
            float(n_targets_measured) / float(n_targets_input) if n_targets_input > 0 else None
        )

        aligned_taus = [float(mc.tau[idx]) for idx in eligible_rows]
        confidence = evaluate_query_confidence(
            mode="mode_c_target_modulation",
            n_genes_input=n_targets_input,
            n_genes_measured=n_targets_measured,
            query_coverage=coverage,
            aligned_taus=aligned_taus,
            fdr_bhs=(),
            n_pack_lines=len(pack.cell_lines),
            target_summaries=mc.target_summaries,
            mode_c_n_eligible=len(eligible_rows),
        )

        if any(ts.low_dynamic_range_alert for ts in mc.target_summaries):
            low_genes = [ts.gene for ts in mc.target_summaries if ts.low_dynamic_range_alert]
            warnings_list.append(
                f"Low catalog dynamic range (< delta_min={delta_min:.3f}) for target(s): "
                f"{', '.join(low_genes)}."
            )

        final_results: list[MatchResultV2] = []
        if confidence.status != "abstain" or allow_low_signal:
            if confidence.status == "abstain" and allow_low_signal:
                warnings_list.append(
                    "Exploratory Mode C results returned below abstention threshold "
                    "(allow_low_signal=True)."
                )
            ranked_pool = eligible_rows if eligible_rows else exploratory_rows
            rows_to_build = ranked_pool if collapse_by != "none" else ranked_pool[:top_k]

            built: list[MatchResultV2] = []
            murcko_map: dict[str, str | None] = {}
            for row_i in rows_to_build:
                row_vals, _ = pack.gene_de_row(row_i)
                m_up: list[str] = []
                m_dn: list[str] = []
                a_up: list[str] = []
                a_dn: list[str] = []
                for sym, desired_dir in mc.targets:
                    col_idx = gene_upper_to_col.get(sym)
                    if col_idx is None:
                        continue
                    v = float(row_vals[col_idx])
                    if not math.isfinite(v):
                        continue
                    sigma = 1.0 if desired_dir == "up" else -1.0
                    if sigma * v > 0.0:
                        (m_up if sigma > 0.0 else m_dn).append(sym)
                    elif sigma * v < 0.0:
                        (a_up if sigma > 0.0 else a_dn).append(sym)

                built.append(
                    self._build_match_result(
                        pack,
                        row_i,
                        tau_score=float(mc.tau[row_i]),
                        raw_score=float(mc.target_signal[row_i]),
                        fdr_bh=None,
                        consensus=None,
                        viability_tuple=viability_cache[row_i],
                        n_genes_measured=int(mc.n_targets_measured[row_i]),
                        gene_upper_to_col=gene_upper_to_col,
                        target_specificity_score=float(mc.target_specificity[row_i]),
                        matched_genes_up=m_up,
                        matched_genes_down=m_dn,
                        aggravated_genes_up=a_up,
                        aggravated_genes_down=a_dn,
                    )
                )
                murcko_map[meta.perturbation_id[row_i]] = meta.murcko_scaffold[row_i]

            if collapse_by != "none":
                collapsed_all, _ = collapse_candidates(
                    built, collapse_by=collapse_by, murcko_by_id=murcko_map
                )
                final_results = collapsed_all[:top_k]
            else:
                final_results = built[:top_k]

        label = query_label or (
            "Mode C: " + ", ".join(f"{sym}:{d}" for sym, d in mc.targets)
        )
        provenance = _build_provenance_v2(
            pack,
            cell_lines_scope=pack.cell_lines,
            dose_um=dose_um,
            scoring_method=f"moderated_mode_c_s0_{mc.s0:.4g}",
            indication_context=indication_context,
        )

        if len(not_measured_targets) > MAX_NOT_MEASURED_GENES_PREVIEW:
            not_measured_preview_c = not_measured_targets[:MAX_NOT_MEASURED_GENES_PREVIEW]
            warnings_list.append(
                f"not_measured_genes preview capped at {MAX_NOT_MEASURED_GENES_PREVIEW} of "
                f"{len(not_measured_targets)} total unmeasured target gene(s)."
            )
        else:
            not_measured_preview_c = not_measured_targets

        return ScreeningResponseV2(
            mode="mode_c_target_modulation",
            query_summary=label,
            results=final_results,
            confidence=confidence,
            allow_low_signal=allow_low_signal,
            n_genes_input=n_targets_input,
            n_genes_measured=n_targets_measured,
            query_coverage=coverage,
            not_measured_genes=not_measured_preview_c,
            id_mapping_report=id_mapping_report,
            functional_pathways=[],
            target_basal_summaries=list(mc.target_summaries),
            warnings=warnings_list,
            provenance=provenance,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE_V2,
        )

    def score_single_row(
        self,
        pack: PackLike,
        candidate_id: str,
        *,
        mode: ScreeningMode | None = None,
        perturbation_id: str | None = None,
        gene_symbol: str | None = None,
        up_genes: Sequence[str] | None = None,
        down_genes: Sequence[str] | None = None,
        lfc_map: Mapping[str, float] | None = None,
        query_vec: NDArray[np.floating[Any]] | None = None,
        target_genes: Sequence[str] | Mapping[str, Literal["up", "down"]] | None = None,
        target_direction: Literal["up", "down"] = "down",
        delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
        stage1_sign_guard: Stage1SignGuard = "no_contradiction",
        direction: Literal["mimic", "reverse"] | None = None,
        rank_metric: RankMetricV2 = "wxsum",
        use_multiline_consensus: bool = True,
        use_pathway_space: bool = False,
        top_n: int | None = None,
        cell_lines: Sequence[str] | None = None,
        organ_scope: str | None = None,
        indication_context: IndicationContext = "unspecified",
        max_matched_genes: int = 15,
        compute_functional_pathways: bool = True,
        query_label: str | None = None,
    ) -> SingleRowExplanationResult:
        """Strictly O(1) scoring & offline biological explanation for a single candidate row."""
        cand_row = pack.row_of(candidate_id)
        gene_upper_to_col = _upper_gene_map(pack)
        cand_vals, _ = pack.gene_de_row(cand_row)
        viab_pair = assess_row_viability(pack, cand_row, indication_context=indication_context)

        resolved_mode: ScreeningMode
        if mode is not None:
            resolved_mode = mode
        elif target_genes is not None:
            resolved_mode = "mode_c_target_modulation"
        elif perturbation_id is not None or gene_symbol is not None:
            resolved_mode = "mode_a_phenocopy"
        else:
            resolved_mode = "mode_b_reversal"

        warnings_list: list[str] = []

        if resolved_mode == "mode_c_target_modulation":
            if target_genes is None:
                raise ValueError("Mode C single-row scoring requires target_genes")
            cleaned_mc_lines = _validate_cell_lines_param(
                pack,
                cell_lines,
                effective_pathway_mode=False,
                use_multiline_consensus=False,
            )
            mc_row = score_mode_c_single_row(
                pack,
                cand_row,
                target_genes,
                direction=target_direction,
                delta_min=delta_min,
                stage1_sign_guard=stage1_sign_guard,
            )
            n_t_in = len(mc_row.targets)
            n_t_meas = mc_row.n_targets_measured
            cov = float(n_t_meas) / float(n_t_in) if n_t_in > 0 else None
            raw_sig = mc_row.target_signal if mc_row.target_signal is not None else 0.0
            spec_val = mc_row.target_specificity
            warnings_list.append(
                "O(1) single-row Mode C evaluation does not compute catalog-wide Mode C "
                "percentile tau; tau_score is set to 0.0 (inspect target_specificity_score "
                "and raw_score, or run find_target_modulators() for catalog-relative tau)."
            )
            if not mc_row.eligible:
                if mc_row.stage1_contradicted:
                    warnings_list.append(
                        "Candidate row is ineligible under Mode C stage1_sign_guard "
                        "(Stage 1 sign contradicts Stage 2 target modulation)."
                    )
                elif n_t_meas > 0:
                    warnings_list.append(
                        f"Candidate row target_signal ({raw_sig:.4f}) is below "
                        f"delta_min={float(delta_min):.4f} for the requested target modulation."
                    )
            conf = evaluate_query_confidence(
                mode="mode_c_target_modulation",
                n_genes_input=n_t_in,
                n_genes_measured=n_t_meas,
                query_coverage=cov,
                aligned_taus=[0.0] if mc_row.eligible else [],
                n_pack_lines=len(pack.cell_lines),
                target_summaries=mc_row.target_summaries,
                mode_c_n_eligible=None,
                calibration_method="catalog_percentile_fallback",
            )
            match_obj = self._build_match_result(
                pack,
                cand_row,
                tau_score=0.0,
                raw_score=raw_sig,
                fdr_bh=None,
                consensus=None,
                viability_tuple=viab_pair,
                n_genes_measured=n_t_meas,
                gene_upper_to_col=gene_upper_to_col,
                target_specificity_score=spec_val,
                matched_genes_up=mc_row.matched_genes_up,
                matched_genes_down=mc_row.matched_genes_down,
                aggravated_genes_up=mc_row.aggravated_genes_up,
                aggravated_genes_down=mc_row.aggravated_genes_down,
            )
            pw_list: list[FunctionalPathwayResult] = []
            if compute_functional_pathways:
                pw_list = [
                    p
                    for p in infer_pathway_activities(
                        cand_vals,
                        pack.gene_metadata.hgnc_symbol,
                        collection=self._functional_collection,
                        method=self._functional_method,
                    )
                    if p.status == "measured"
                ][:15]
            label = query_label or (
                "Mode C: " + ", ".join(f"{sym}:{d}" for sym, d in mc_row.targets)
            )
            prov = _build_provenance_v2(
                pack,
                cell_lines_scope=(
                    cleaned_mc_lines if cleaned_mc_lines is not None else pack.cell_lines
                ),
                dose_um=pack.metadata.dose_um[cand_row],
                scoring_method=f"moderated_mode_c_s0_{mc_row.s0:.4g}",
                indication_context=indication_context,
            )
            return SingleRowExplanationResult(
                mode="mode_c_target_modulation",
                query_label=label,
                candidate=match_obj,
                confidence=conf,
                leading_edge_up=mc_row.matched_genes_up,
                leading_edge_down=mc_row.matched_genes_down,
                aggravated_genes_up=mc_row.aggravated_genes_up,
                aggravated_genes_down=mc_row.aggravated_genes_down,
                functional_pathways=tuple(pw_list),
                target_basal_summaries=mc_row.target_summaries,
                provenance=prov,
                warnings=tuple(warnings_list),
            )

        # Modes A & B strictly O(1) single-row path.
        if rank_metric not in _VALID_RANK_METRICS:
            raise ValueError(
                f"rank_metric must be one of {sorted(_VALID_RANK_METRICS)} (got {rank_metric!r})"
            )
        effective_pathway = bool(use_pathway_space or (rank_metric == "pathway_ulm"))
        cleaned_sr_lines = _validate_cell_lines_param(
            pack,
            cell_lines,
            effective_pathway_mode=effective_pathway,
            use_multiline_consensus=use_multiline_consensus,
        )

        resolved_dir: Literal["mimic", "reverse"] = (
            direction
            if direction is not None
            else ("mimic" if resolved_mode == "mode_a_phenocopy" else "reverse")
        )
        effective_top_n = self._default_top_n if top_n is None else int(top_n)
        resolved_vec: NDArray[np.floating[Any]] | None = query_vec

        if perturbation_id is not None:
            q_row = pack.row_of(perturbation_id)
            q_row_vals, _ = pack.gene_de_row(q_row)
            resolved_vec = q_row_vals
            label = query_label or f"Mode A ({resolved_dir}): {pack.metadata.name[q_row]}"
        elif gene_symbol is not None:
            q_row = _find_crispr_row_for_gene(pack, gene_symbol)
            q_row_vals, _ = pack.gene_de_row(q_row)
            resolved_vec = q_row_vals
            label = query_label or f"Mode A ({resolved_dir}): CRISPRi {gene_symbol.strip().upper()}"
        else:
            label = query_label or f"{resolved_mode} ({resolved_dir})"

        query = build_query_vector(
            pack.gene_metadata.hgnc_symbol,
            lfc_map=lfc_map,
            up_genes=up_genes,
            down_genes=down_genes,
            query_vec=resolved_vec,
            top_n=effective_top_n,
            label=label,
            gene_to_col=pack.gene_metadata.gene_to_col,
        )
        q_dense = _build_dense_query_for_functional(
            pack,
            lfc_map=lfc_map,
            up_genes=up_genes,
            down_genes=down_genes,
            query_vec=resolved_vec,
            gene_upper_to_col=gene_upper_to_col,
        )

        single_gene = score_masked_single_row(
            query,
            cand_vals,
            gene_vocab=pack.gene_metadata.hgnc_symbol,
            direction=resolved_dir,
            n0=self._default_n0,
            max_matched_genes=max_matched_genes,
        )

        gene_metric: Literal["wxsum", "wxcos", "xsum"] = (
            "wxsum" if rank_metric == "pathway_ulm" else rank_metric
        )
        cons_obj: MultiLineConsensus | None = None
        abstain_low_overlap = False
        abstain_below_null = False
        raw_val: float | None = None

        if effective_pathway:
            require_layer_or_raise(pack, "pathway_activity")
            pw_layer = pack.pathway_activity
            assert pw_layer is not None
            q_pw_vec, min_q_pw_fdr, pw_method = self._compute_query_pathway_stats(pack, q_dense)
            if pw_method == "ulm" and (
                min_q_pw_fdr is None or min_q_pw_fdr > DEFAULT_PATHWAY_QUERY_FDR_FLOOR
            ):
                abstain_below_null = True
                fdr_txt = f"{min_q_pw_fdr:.3f}" if min_q_pw_fdr is not None else "n/a"
                warnings_list.append(
                    "Query exhibits no statistically significant ULM pathway enrichment "
                    f"(min pathway BH-FDR={fdr_txt} > {DEFAULT_PATHWAY_QUERY_FDR_FLOOR:.2f}); "
                    "abstaining in pathway_ulm space (below_null_floor)."
                )
            cand_pw_vals, _ = pw_layer.row_activities(cand_row)
            n_fin_q = int(np.sum(np.isfinite(q_dense)))
            min_sh = 5 if n_fin_q < _SPARSE_QUERY_GENE_CUTOFF else 10
            sc = float(
                score_pathway_space_cosine(
                    q_pw_vec,
                    cand_pw_vals.astype(np.float64)[None, :],
                    min_shared=min_sh,
                    n0=self._default_n0,
                )[0]
            )
            raw_val = sc if math.isfinite(sc) else None
            cal_metric = "pathway_ulm"
            scoring_method = "pathway_ulm_cosine"
            cl_scope: Sequence[str] = (
                cleaned_sr_lines if cleaned_sr_lines is not None else pack.cell_lines
            )
        else:
            if use_multiline_consensus and (
                pack.cell_line_stats is not None or cleaned_sr_lines is not None
            ):
                sr_cons = score_single_row_consensus(
                    query,
                    pack,
                    cand_row,
                    metric=gene_metric,
                    direction=resolved_dir,
                    cell_lines=cleaned_sr_lines,
                    organ_scope=organ_scope,
                    n0=self._default_n0,
                    shrinkage_lambda=self._shrinkage_lambda,
                )
                if sr_cons.diagnostic_warning:
                    warnings_list.append(sr_cons.diagnostic_warning)
                abstain_low_overlap = sr_cons.abstain_low_overlap
                if sr_cons.used_cell_line_stats:
                    raw_val = sr_cons.consensus_score
                    cons_obj = sr_cons.consensus
                    scoring_method = f"multiline_trimean_{gene_metric}"
                elif not abstain_low_overlap:
                    raw_val = getattr(single_gene, gene_metric)
                    scoring_method = f"masked_{gene_metric}"
                else:
                    raw_val = None
                    scoring_method = f"multiline_trimean_{gene_metric}"
            else:
                raw_val = getattr(single_gene, gene_metric)
                scoring_method = f"masked_{gene_metric}"
            cal_metric = gene_metric
            cl_scope = cleaned_sr_lines if cleaned_sr_lines is not None else pack.cell_lines

        tau_opt, _p_emp_opt = calibrate_single_row_from_pack(raw_val, pack, cand_row, cal_metric)
        if tau_opt is None:
            warnings_list.append(
                f"Single-row empirical null unavailable for metric {cal_metric!r} "
                f"on row {cand_row}; tau_score defaulted to 0.0."
            )
        tau_val = tau_opt if tau_opt is not None else 0.0
        raw_out = raw_val if (raw_val is not None and math.isfinite(raw_val)) else 0.0

        dir_sign = -1.0 if resolved_dir == "reverse" else 1.0
        aligned_taus = (
            [dir_sign * tau_val]
            if (raw_val is not None and tau_opt is not None and dir_sign * raw_val > 0.0)
            else []
        )
        conf = evaluate_query_confidence(
            mode=resolved_mode,
            n_genes_input=query.n_input_genes,
            n_genes_measured=query.n_matched_genes,
            query_coverage=query.query_coverage,
            aligned_taus=aligned_taus,
            fdr_bhs=(),
            n_pack_lines=len(pack.cell_lines),
            median_lines_measured=(
                float(cons_obj.n_lines_measured) if cons_obj is not None else None
            ),
            abstain_low_overlap=abstain_low_overlap,
            abstain_below_null=abstain_below_null,
            min_measured_genes=self._min_measured_genes,
            calibration_method=(
                "empirical_null" if tau_opt is not None else "catalog_percentile_fallback"
            ),
        )

        match_obj = self._build_match_result(
            pack,
            cand_row,
            tau_score=tau_val,
            raw_score=raw_out,
            fdr_bh=None,
            consensus=cons_obj,
            viability_tuple=viab_pair,
            n_genes_measured=single_gene.n_genes_measured,
            gene_upper_to_col=gene_upper_to_col,
            matched_genes_up=single_gene.matched_genes_up,
            matched_genes_down=single_gene.matched_genes_down,
            aggravated_genes_up=single_gene.aggravated_genes_up,
            aggravated_genes_down=single_gene.aggravated_genes_down,
        )

        pw_conc: list[FunctionalPathwayResult] = []
        if compute_functional_pathways:
            n_fin_q = int(np.sum(np.isfinite(q_dense)))
            is_sparse = n_fin_q < _SPARSE_QUERY_GENE_CUTOFF
            min_pw_genes = 3 if is_sparse else DEFAULT_MIN_PATHWAY_GENES
            min_pw_frac = 0.0 if is_sparse else DEFAULT_MIN_PATHWAY_FRACTION
            pw_conc = explain_pathway_concordance(
                q_dense,
                cand_vals,
                pack.gene_metadata.hgnc_symbol,
                direction=resolved_dir,
                collection=self._functional_collection,
                method=self._functional_method,
                top_k=15,
                min_measured_genes=min(self._min_measured_genes, max(3, min_pw_genes)),
                min_pathway_genes=min_pw_genes,
                min_pathway_fraction=min_pw_frac,
            )

        prov = _build_provenance_v2(
            pack,
            cell_lines_scope=cl_scope,
            dose_um=pack.metadata.dose_um[cand_row],
            scoring_method=scoring_method,
            indication_context=indication_context,
        )
        return SingleRowExplanationResult(
            mode=resolved_mode,
            query_label=label,
            candidate=match_obj,
            confidence=conf,
            leading_edge_up=single_gene.matched_genes_up,
            leading_edge_down=single_gene.matched_genes_down,
            aggravated_genes_up=single_gene.aggravated_genes_up,
            aggravated_genes_down=single_gene.aggravated_genes_down,
            functional_pathways=tuple(pw_conc),
            target_basal_summaries=(),
            provenance=prov,
            warnings=tuple(warnings_list),
        )


__all__ = [
    "PackScorerV2",
    "RankMetricV2",
    "SingleRowExplanationResult",
]
