"""Structural Pack v2 writer honoring Tara ``not_measured != 0.0`` and strict DAG bounds.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy.sparse``, ``pyarrow``,
``phenocel.schemas``, ``phenocel.ids``, and sibling modules in ``phenocel.packs``.
Zero imports from ``phenocel.io``, ``phenocel.functional``, ``phenocel.scoring``,
``phenocel.index``, ``phenocel.predictors``, ``torch``, ``duckdb``, or ``pandas``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sparse
from numpy.typing import NDArray

from phenocel.ids.bridge import (
    AmbiguityPolicy,
    IdBridge,
    IdNamespace,
    get_default_id_bridge,
)
from phenocel.packs.manifest import (
    CANONICAL_LAYER_FILES,
    OPTIONAL_LAYER_FILES,
    PackError,
    PackManifest,
    sha256_file,
    validate_pack_segment,
)
from phenocel.packs.types import (
    CellLineStatsLayer,
    NormalizedDETableLike,
    NormalizedH5ADLike,
    NullBuilderHook,
    PackBuildResult,
    PackPerturbationInput,
    PathwayActivityHook,
    SzalaiHook,
    ViabilityRowInput,
)
from phenocel.schemas import (
    EvidenceTier,
    KinaseFamily,
    LicenseTier,
    Modality,
)

_VALID_MODALITIES: Final[frozenset[str]] = frozenset(
    {"small_molecule", "crispr_knockdown", "cytokine", "clinical", "combinatorial"}
)
_VALID_VIABILITY_SOURCES: Final[frozenset[str]] = frozenset({"emeraldbay_5d", "depmap_prism"})
_FLOAT16_MAX: Final[float] = float(np.finfo(np.float16).max)
_FLOAT32_MAX: Final[float] = float(np.finfo(np.float32).max)


def _atomic_write_text_lf(target_path: Path, text: str) -> None:
    """Atomically write UTF-8 text with pure LF newlines via temp file + ``os.replace``."""
    lf_text = text.replace("\r\n", "\n")
    tmp_path = target_path.parent / f".{target_path.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("wb") as handle:
            handle.write(lf_text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _sanitize_basal_inputs(
    *,
    n_genes: int,
    basal_mean: NDArray[np.floating[Any]] | None,
    basal_expressed_frac: NDArray[np.floating[Any]] | None,
    basal_measured_mask: NDArray[np.bool_] | None,
) -> tuple[NDArray[np.float16], NDArray[np.float16], NDArray[np.bool_]]:
    """Validate and Tara-normalize basal expression arrays."""
    if basal_mean is None and basal_expressed_frac is None and basal_measured_mask is None:
        return (
            np.full(n_genes, np.nan, dtype=np.float16),
            np.full(n_genes, np.nan, dtype=np.float16),
            np.zeros(n_genes, dtype=np.bool_),
        )

    if basal_mean is None:
        raise PackError("basal_mean must be provided whenever basal_expressed_frac or mask is set")

    mean_f64 = np.asarray(basal_mean, dtype=np.float64)
    if mean_f64.shape != (n_genes,):
        raise PackError(f"basal_mean shape {mean_f64.shape} != expected ({n_genes},)")
    if bool(np.any(np.isinf(mean_f64))):
        raise PackError("basal_mean contains +/-inf values")

    if basal_measured_mask is not None:
        mask = np.asarray(basal_measured_mask, dtype=np.bool_).copy()
        if mask.shape != (n_genes,):
            raise PackError(f"basal_measured_mask shape {mask.shape} != expected ({n_genes},)")
        if bool(np.any(mask & (~np.isfinite(mean_f64)))):
            raise PackError(
                "Tara violation: basal_measured_mask=True requires finite basal_mean values"
            )
    else:
        mask = np.isfinite(mean_f64)

    measured_means = mean_f64[mask]
    if measured_means.size > 0:
        if bool(np.any(measured_means < 0.0)):
            raise PackError("Measured basal_mean values must be >= 0.0")
        if bool(np.any(measured_means > _FLOAT16_MAX)):
            raise PackError(f"Measured basal_mean exceeds float16 range ({_FLOAT16_MAX})")

    mean_out = np.full(n_genes, np.nan, dtype=np.float16)
    mean_out[mask] = mean_f64[mask].astype(np.float16)

    frac_out = np.full(n_genes, np.nan, dtype=np.float16)
    if basal_expressed_frac is not None:
        frac_f64 = np.asarray(basal_expressed_frac, dtype=np.float64)
        if frac_f64.shape != (n_genes,):
            raise PackError(
                f"basal_expressed_frac shape {frac_f64.shape} != expected ({n_genes},)"
            )
        if bool(np.any(np.isinf(frac_f64))):
            raise PackError("basal_expressed_frac contains +/-inf values")
        measured_frac = frac_f64[mask]
        finite_frac = measured_frac[np.isfinite(measured_frac)]
        if finite_frac.size > 0 and bool(np.any((finite_frac < 0.0) | (finite_frac > 1.0))):
            raise PackError("Measured basal_expressed_frac values must lie in [0.0, 1.0]")
        frac_out[mask] = frac_f64[mask].astype(np.float16)

    return mean_out, frac_out, mask


def _validate_cell_line_stats(
    stats: CellLineStatsLayer,
    *,
    n_rows: int,
    n_genes: int,
) -> None:
    """Strictly validate ``CellLineStatsLayer`` shapes, bounds, and Tara consistency."""
    n_lines = len(stats.cell_lines)
    if n_lines < 1 or any(not str(cl).strip() for cl in stats.cell_lines):
        raise PackError("cell_line_stats.cell_lines must contain non-blank strings")
    if len(set(stats.cell_lines)) != n_lines:
        raise PackError("cell_line_stats.cell_lines must not contain duplicates")

    if stats.perturbation_line_measured.shape != (n_rows, n_lines):
        raise PackError(
            f"cell_line_stats.perturbation_line_measured shape "
            f"{stats.perturbation_line_measured.shape} != expected ({n_rows}, {n_lines})"
        )
    if stats.perturbation_line_measured.dtype != np.bool_:
        raise PackError("cell_line_stats.perturbation_line_measured must have bool dtype")

    n_pairs = int(stats.pair_perturbation_idx.shape[0])
    if stats.pair_perturbation_idx.ndim != 1 or stats.pair_line_idx.shape != (n_pairs,):
        raise PackError("cell_line_stats pair index arrays must be 1D of equal length")
    if stats.pair_de.ndim != 2 or stats.pair_de.shape[0] != n_pairs:
        raise PackError(
            f"cell_line_stats.pair_de shape {stats.pair_de.shape} inconsistent with "
            f"n_pairs={n_pairs}"
        )
    if bool(np.any(np.isinf(stats.pair_de))):
        raise PackError("cell_line_stats.pair_de contains +/-inf values (encode missing as NaN)")

    if stats.line_gene_indices is not None:
        idx_arr = np.asarray(stats.line_gene_indices, dtype=np.int32)
        if idx_arr.ndim != 1 or idx_arr.shape[0] != stats.pair_de.shape[1]:
            raise PackError(
                "cell_line_stats.line_gene_indices length must match pair_de.shape[1]"
            )
        if idx_arr.size > 0 and (int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= n_genes):
            raise PackError("cell_line_stats.line_gene_indices contains out-of-bounds indices")
        if len(set(idx_arr.tolist())) != int(idx_arr.size):
            raise PackError("cell_line_stats.line_gene_indices contains duplicates")
    elif stats.pair_de.shape[1] != n_genes:
        raise PackError(
            f"cell_line_stats.pair_de gene width {stats.pair_de.shape[1]} != n_genes {n_genes}"
        )

    expected_pairs = int(np.sum(stats.perturbation_line_measured))
    if n_pairs != expected_pairs:
        raise PackError(
            f"cell_line_stats n_pairs ({n_pairs}) != sum(perturbation_line_measured) "
            f"({expected_pairs})"
        )

    seen_pairs: set[tuple[int, int]] = set()
    for pos in range(n_pairs):
        p_idx = int(stats.pair_perturbation_idx[pos])
        l_idx = int(stats.pair_line_idx[pos])
        if p_idx < 0 or p_idx >= n_rows or l_idx < 0 or l_idx >= n_lines:
            raise PackError(f"cell_line_stats pair ({p_idx}, {l_idx}) out of bounds")
        if not bool(stats.perturbation_line_measured[p_idx, l_idx]):
            raise PackError(
                f"cell_line_stats pair ({p_idx}, {l_idx}) not marked measured in "
                "perturbation_line_measured"
            )
        if (p_idx, l_idx) in seen_pairs:
            raise PackError(f"cell_line_stats duplicate pair ({p_idx}, {l_idx})")
        seen_pairs.add((p_idx, l_idx))


def _validate_viability_rows(
    viability_rows: Sequence[ViabilityRowInput],
    *,
    n_rows: int,
) -> None:
    """Strictly validate per-perturbation experimental viability rows under Tara semantics."""
    if len(viability_rows) != n_rows:
        raise PackError(
            f"viability_rows length ({len(viability_rows)}) != n_perturbations ({n_rows})"
        )
    for i, row in enumerate(viability_rows):
        if row.viability_status == "not_measured":
            if (
                row.experimental_source is not None
                or row.viability_score is not None
                or row.selectivity_index is not None
            ):
                raise PackError(
                    f"Tara violation in viability_rows[{i}]: viability_status='not_measured' "
                    "requires experimental_source, viability_score, and selectivity_index "
                    "to be None"
                )
        elif row.viability_status == "measured":
            if row.experimental_source not in _VALID_VIABILITY_SOURCES:
                raise PackError(
                    f"viability_rows[{i}] measured row requires valid experimental_source "
                    f"(got {row.experimental_source!r})"
                )
            if (
                row.viability_score is None
                or isinstance(row.viability_score, bool)
                or not math.isfinite(float(row.viability_score))
            ):
                raise PackError(
                    f"viability_rows[{i}] measured row requires finite viability_score "
                    f"(got {row.viability_score!r})"
                )
            if row.selectivity_index is not None and (
                isinstance(row.selectivity_index, bool)
                or not math.isfinite(float(row.selectivity_index))
            ):
                raise PackError(
                    f"viability_rows[{i}] has invalid selectivity_index={row.selectivity_index!r}"
                )
        else:
            raise PackError(
                f"viability_rows[{i}] has invalid viability_status={row.viability_status!r}"
            )


class PackBuilder:
    """Deterministic Pack v2 writer with Tara enforcement, ID normalization, and atomic manifest."""

    def __init__(self, *, id_bridge: IdBridge | None = None) -> None:
        self._id_bridge: IdBridge | None = id_bridge

    def _get_id_bridge(self) -> IdBridge:
        if self._id_bridge is None:
            self._id_bridge = get_default_id_bridge()
        return self._id_bridge

    def build(
        self,
        *,
        pack_id: str,
        version: str,
        output_dir: str | Path,
        gene_de: NDArray[np.float32] | NDArray[np.float16],
        genes: Sequence[str],
        perturbations: Sequence[PackPerturbationInput],
        evidence_tier: EvidenceTier,
        license_tier: LicenseTier,
        upstream_license: str,
        attribution: str,
        measured_mask: NDArray[np.bool_] | None = None,
        gene_de_dtype: Literal["float16", "float32"] = "float16",
        cell_lines: Sequence[str] | None = None,
        doses_um: Sequence[float] | None = None,
        basal_mean: NDArray[np.floating[Any]] | None = None,
        basal_expressed_frac: NDArray[np.floating[Any]] | None = None,
        basal_measured_mask: NDArray[np.bool_] | None = None,
        cell_line_stats: CellLineStatsLayer | None = None,
        viability_rows: Sequence[ViabilityRowInput] | None = None,
        stage1_ranks: sparse.spmatrix | None = None,
        szalai_hook: SzalaiHook | None = None,
        null_builder_hook: NullBuilderHook | None = None,
        pathway_activity_hook: PathwayActivityHook | None = None,
        gene_namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "prefer_protein_coding",
        extra_metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> PackBuildResult:
        """Build and atomically finalize a Pack v2 directory on disk."""
        try:
            safe_pack_id = validate_pack_segment(pack_id, label="pack_id")
            safe_version = validate_pack_segment(version, label="version")
        except ValueError as exc:
            raise PackError(str(exc)) from exc

        out_dir = Path(output_dir)
        manifest_path = out_dir / "manifest.json"
        if manifest_path.exists() and not overwrite:
            raise PackError(
                f"Pack already exists at {out_dir} (manifest.json present); "
                "pass overwrite=True to replace."
            )

        if gene_de_dtype not in ("float16", "float32"):
            raise PackError(
                f"gene_de_dtype must be 'float16' or 'float32' (got {gene_de_dtype!r})"
            )

        raw_arr = np.asarray(gene_de)
        if raw_arr.ndim != 2 or not np.issubdtype(raw_arr.dtype, np.floating):
            raise PackError(
                f"gene_de must be a 2D floating-point array (got ndim={raw_arr.ndim}, "
                f"dtype={raw_arr.dtype})"
            )
        m, g = int(raw_arr.shape[0]), int(raw_arr.shape[1])
        if m < 1 or g < 1:
            raise PackError(f"gene_de must have shape (M >= 1, G >= 1); got ({m}, {g})")
        if len(genes) != g:
            raise PackError(f"genes length ({len(genes)}) != gene_de columns ({g})")
        if len(perturbations) != m:
            raise PackError(f"perturbations length ({len(perturbations)}) != gene_de rows ({m})")

        if measured_mask is not None:
            mask_arr = np.asarray(measured_mask)
            if mask_arr.shape != (m, g) or mask_arr.dtype != np.bool_:
                raise PackError(
                    f"measured_mask must have shape ({m}, {g}) and bool dtype "
                    f"(got shape={mask_arr.shape}, dtype={mask_arr.dtype})"
                )
        else:
            mask_arr = None

        # Validate perturbation inputs before touching disk.
        seen_pids: set[str] = set()
        pert_ids: list[str] = []
        pert_names: list[str] = []
        modalities_list: list[Modality] = []
        pert_doses: list[float | None] = []
        for idx, p in enumerate(perturbations):
            pid = p.perturbation_id.strip()
            nm = p.name.strip()
            if not pid:
                raise PackError(f"perturbations[{idx}].perturbation_id must be non-blank")
            if pid in seen_pids:
                raise PackError(f"Duplicate perturbation_id {pid!r} in perturbations")
            seen_pids.add(pid)
            if not nm:
                raise PackError(f"perturbations[{idx}].name must be non-blank")
            if p.modality not in _VALID_MODALITIES:
                raise PackError(
                    f"perturbations[{idx}].modality {p.modality!r} is not supported"
                )
            if p.dose_um is not None:
                if isinstance(p.dose_um, bool) or not math.isfinite(p.dose_um) or p.dose_um <= 0.0:
                    raise PackError(
                        f"perturbations[{idx}].dose_um must be positive finite (got {p.dose_um!r})"
                    )
                pert_doses.append(float(p.dose_um))
            else:
                pert_doses.append(None)
            if p.n_lines_measured is not None and (
                isinstance(p.n_lines_measured, bool) or p.n_lines_measured < 0
            ):
                raise PackError(
                    f"perturbations[{idx}].n_lines_measured must be >= 0 "
                    f"(got {p.n_lines_measured!r})"
                )
            pert_ids.append(pid)
            pert_names.append(nm)
            modalities_list.append(p.modality)

        modalities_tuple = tuple(modalities_list)

        # Resolve genes via IdBridge and reject duplicate canonical HGNC symbols (Ajuste #1).
        bridge = self._get_id_bridge()
        entries, id_mapping_report = bridge.resolve_many(
            genes,
            namespace=gene_namespace,
            ambiguity_policy=ambiguity_policy,
        )

        canonical_symbols: list[str] = []
        ensembl_ids: list[str | None] = []
        uniprot_ids_col: list[list[str]] = []
        entrez_ids: list[int | None] = []
        aliases_col: list[list[str]] = []
        kinase_families: list[KinaseFamily] = []
        seen_canonical: dict[str, int] = {}

        for j, entry in enumerate(entries):
            if entry.hgnc_symbol is not None:
                canon = entry.hgnc_symbol
                rec = bridge.get_by_symbol(canon)
            else:
                cleaned_raw = str(genes[j]).strip().upper()
                if not cleaned_raw:
                    raise PackError(f"genes[{j}] is blank")
                canon = cleaned_raw
                rec = None

            if canon in seen_canonical:
                prev_j = seen_canonical[canon]
                raise PackError(
                    f"Duplicate canonical HGNC symbol {canon!r} after IdBridge resolution "
                    f"(columns {prev_j} [{genes[prev_j]!r}] and {j} [{genes[j]!r}]). "
                    "Deduplicate gene columns explicitly before calling PackBuilder.build()."
                )
            seen_canonical[canon] = j
            canonical_symbols.append(canon)

            if rec is not None:
                merged_aliases = list(dict.fromkeys((*rec.prev_symbols, *rec.alias_symbols)))
                ensembl_ids.append(rec.ensembl_id)
                uniprot_ids_col.append(list(rec.uniprot_ids))
                entrez_ids.append(rec.entrez_id)
                aliases_col.append(merged_aliases)
                kinase_families.append(rec.kinase_family)
            else:
                ensembl_ids.append(None)
                uniprot_ids_col.append([])
                entrez_ids.append(None)
                aliases_col.append([])
                kinase_families.append("non_kinase")

        canonical_symbols_tuple = tuple(canonical_symbols)

        # Sanitize gene_de strictly under Tara rule + float16 overflow guard (Ajuste #1).
        de_f64 = np.array(raw_arr, dtype=np.float64, copy=True)
        is_nan = np.isnan(de_f64)
        is_pos_inf = np.isposinf(de_f64)
        is_neg_inf = np.isneginf(de_f64)
        unmeasured_via_mask = (
            ~mask_arr if mask_arr is not None else np.zeros((m, g), dtype=np.bool_)
        )
        finite_measured = np.isfinite(de_f64) & (~unmeasured_via_mask)
        if gene_de_dtype == "float16":
            is_f16_overflow = finite_measured & (np.abs(de_f64) > _FLOAT16_MAX)
            is_f32_overflow = np.zeros((m, g), dtype=np.bool_)
        else:
            is_f16_overflow = np.zeros((m, g), dtype=np.bool_)
            is_f32_overflow = finite_measured & (np.abs(de_f64) > _FLOAT32_MAX)

        reclassified_mask = is_pos_inf | is_neg_inf | is_f16_overflow | is_f32_overflow
        not_measured_mask = is_nan | reclassified_mask | unmeasured_via_mask
        de_f64[not_measured_mask] = np.nan

        affected_genes: dict[str, int] = {}
        reclassified_per_gene = np.sum(reclassified_mask, axis=0)
        for j in np.flatnonzero(reclassified_per_gene > 0).tolist():
            affected_genes[canonical_symbols[j]] = int(reclassified_per_gene[j])

        sanitized_nonfinite_audit: dict[str, Any] = {
            "n_total_entries": int(de_f64.size),
            "n_nan": int(np.sum(is_nan)),
            "n_pos_inf": int(np.sum(is_pos_inf)),
            "n_neg_inf": int(np.sum(is_neg_inf)),
            "n_float16_overflow": int(np.sum(is_f16_overflow)),
            "n_float32_overflow": int(np.sum(is_f32_overflow)),
            "n_reclassified_to_not_measured": int(np.sum(reclassified_mask)),
            "n_not_measured_total": int(np.sum(not_measured_mask)),
            "affected_genes": affected_genes,
        }

        de_f32 = de_f64.astype(np.float32)
        de_disk: NDArray[np.float16] | NDArray[np.float32] = (
            de_f64.astype(np.float16) if gene_de_dtype == "float16" else de_f32
        )

        # Tara-pure per-row coverage and L2 norm strictly over finite measured entries.
        finite_disk = np.isfinite(de_disk)
        n_genes_measured = np.sum(finite_disk, axis=1, dtype=np.int32)
        l2_offtarget_norm = np.full(m, np.nan, dtype=np.float32)
        for row_i in range(m):
            if int(n_genes_measured[row_i]) > 0:
                row_vals = de_f64[row_i, finite_disk[row_i]]
                l2_offtarget_norm[row_i] = np.float32(np.sqrt(np.sum(row_vals * row_vals)))

        # Validate optional inputs BEFORE invoking hooks or writing any files.
        basal_mean_out, basal_frac_out, basal_mask_out = _sanitize_basal_inputs(
            n_genes=g,
            basal_mean=basal_mean,
            basal_expressed_frac=basal_expressed_frac,
            basal_measured_mask=basal_measured_mask,
        )

        if cell_line_stats is not None:
            _validate_cell_line_stats(cell_line_stats, n_rows=m, n_genes=g)

        if viability_rows is not None:
            _validate_viability_rows(viability_rows, n_rows=m)

        stage1_csr: sparse.csr_matrix | None = None
        if stage1_ranks is not None:
            if not sparse.issparse(stage1_ranks):
                raise PackError("stage1_ranks must be a scipy.sparse matrix")
            if stage1_ranks.shape != (m, g):
                raise PackError(
                    f"stage1_ranks shape {stage1_ranks.shape} != expected ({m}, {g})"
                )
            stage1_csr = stage1_ranks.tocsr().astype(np.float32)
            if stage1_csr.nnz > 0 and not bool(np.all(np.isfinite(stage1_csr.data))):
                raise PackError("stage1_ranks contains non-finite values")

        # Derive resolved cell_lines, doses_um, and per-row n_lines_measured.
        if cell_lines is not None:
            resolved_cell_lines = [str(cl).strip() for cl in cell_lines]
            if any(not cl for cl in resolved_cell_lines):
                raise PackError("cell_lines must not contain blank entries")
            if len(set(resolved_cell_lines)) != len(resolved_cell_lines):
                raise PackError("cell_lines must not contain duplicates")
            if cell_line_stats is not None and not set(cell_line_stats.cell_lines).issubset(
                set(resolved_cell_lines)
            ):
                raise PackError(
                    "cell_line_stats.cell_lines must be a subset of manifest cell_lines"
                )
        elif cell_line_stats is not None:
            resolved_cell_lines = list(cell_line_stats.cell_lines)
        else:
            seen_cl: list[str] = []
            for p in perturbations:
                if p.cell_line_scope is not None:
                    cl_clean = p.cell_line_scope.strip()
                    if cl_clean and cl_clean not in seen_cl:
                        seen_cl.append(cl_clean)
            resolved_cell_lines = seen_cl

        if doses_um is not None:
            resolved_doses_set: set[float] = set()
            for dose in doses_um:
                if isinstance(dose, bool) or not math.isfinite(float(dose)) or float(dose) <= 0.0:
                    raise PackError(f"doses_um must contain positive finite floats (got {dose!r})")
                resolved_doses_set.add(float(dose))
            resolved_doses_um = sorted(resolved_doses_set)
        else:
            resolved_doses_um = sorted({d for d in pert_doses if d is not None})

        if cell_line_stats is not None:
            n_lines_measured = np.sum(
                cell_line_stats.perturbation_line_measured, axis=1, dtype=np.int32
            )
        else:
            n_lines_list: list[int] = []
            for p in perturbations:
                if p.n_lines_measured is not None:
                    n_lines_list.append(int(p.n_lines_measured))
                elif p.cell_line_scope is not None or len(resolved_cell_lines) == 1:
                    n_lines_list.append(1)
                else:
                    n_lines_list.append(0)
            n_lines_measured = np.asarray(n_lines_list, dtype=np.int32)

        # Invoke injectable hooks BEFORE writing manifest.json (failure aborts cleanly).
        if szalai_hook is not None:
            sz_res = szalai_hook(de_f32, canonical_symbols_tuple, modalities_tuple)
            szalai_acute = np.asarray(sz_res.acute_stress_z, dtype=np.float32)
            szalai_prolif = np.asarray(sz_res.prolif_arrest_z, dtype=np.float32)
            if szalai_acute.shape != (m,) or szalai_prolif.shape != (m,):
                raise PackError(
                    f"szalai_hook returned invalid shapes: acute={szalai_acute.shape}, "
                    f"prolif={szalai_prolif.shape} (expected ({m},))"
                )
            if bool(np.any(np.isinf(szalai_acute))) or bool(np.any(np.isinf(szalai_prolif))):
                raise PackError("szalai_hook returned +/-inf values (encode missing as NaN)")
            szalai_panel: dict[str, Any] = dict(sz_res.szalai_panel)
        else:
            szalai_acute = np.full(m, np.nan, dtype=np.float32)
            szalai_prolif = np.full(m, np.nan, dtype=np.float32)
            szalai_panel = {"status": "not_computed"}

        if null_builder_hook is not None:
            null_res = null_builder_hook(de_f32, modalities_tuple)
            null_arrays: dict[str, NDArray[Any]] = {
                str(k): np.asarray(v) for k, v in null_res.arrays.items()
            }
            for req_key in ("quantile_grid", "background_n", "row_count"):
                if req_key not in null_arrays:
                    raise PackError(
                        f"null_builder_hook output missing required array {req_key!r}"
                    )
            q_grid = np.asarray(null_arrays["quantile_grid"], dtype=np.float64)
            row_count_val = int(np.asarray(null_arrays["row_count"]).item())
            bg_n_val = int(np.asarray(null_arrays["background_n"]).item())
            if row_count_val != m:
                raise PackError(
                    f"null_builder_hook row_count ({row_count_val}) != n_perturbations ({m})"
                )
            if bg_n_val < 0:
                raise PackError(f"null_builder_hook background_n must be >= 0 (got {bg_n_val})")
            if (
                q_grid.ndim != 1
                or q_grid.size < 2
                or not bool(np.all(np.isfinite(q_grid)))
                or float(q_grid[0]) != 0.0
                or float(q_grid[-1]) != 1.0
                or not bool(np.all(np.diff(q_grid) > 0.0))
            ):
                raise PackError(
                    "null_builder_hook quantile_grid must be finite, strictly increasing, "
                    "and span [0.0, 1.0]"
                )
            if null_res.promiscuity_score is not None:
                promiscuity_score = np.asarray(null_res.promiscuity_score, dtype=np.float32)
                if promiscuity_score.shape != (m,):
                    raise PackError(
                        f"null_builder_hook promiscuity_score shape {promiscuity_score.shape} "
                        f"!= expected ({m},)"
                    )
                if bool(np.any(np.isinf(promiscuity_score))):
                    raise PackError("null_builder_hook promiscuity_score contains +/-inf")
                fin_p = promiscuity_score[np.isfinite(promiscuity_score)]
                if fin_p.size > 0 and bool(
                    np.any((fin_p < np.float32(0.0)) | (fin_p > np.float32(1.0)))
                ):
                    raise PackError(
                        "null_builder_hook finite promiscuity_score must lie in [0.0, 1.0]"
                    )
            else:
                promiscuity_score = np.full(m, np.nan, dtype=np.float32)
            null_config: dict[str, Any] = dict(null_res.null_config)
        else:
            null_arrays = {
                "quantile_grid": np.array([0.0, 1.0], dtype=np.float64),
                "background_n": np.asarray(0, dtype=np.int64),
                "row_count": np.asarray(m, dtype=np.int64),
            }
            promiscuity_score = np.full(m, np.nan, dtype=np.float32)
            null_config = {"status": "not_computed", "hook_provided": False}

        manifest_extra: dict[str, Any] = dict(extra_metadata) if extra_metadata is not None else {}
        pathway_scores_disk: NDArray[np.float16] | None = None
        if pathway_activity_hook is not None:
            pw_res = pathway_activity_hook(de_f32, canonical_symbols_tuple)
            pw_ids = tuple(str(pid).strip() for pid in pw_res.pathway_ids)
            if not pw_ids or any(not pid for pid in pw_ids) or len(set(pw_ids)) != len(pw_ids):
                raise PackError(
                    "pathway_activity_hook pathway_ids must be non-empty unique strings"
                )
            pw_f64 = np.array(pw_res.scores, dtype=np.float64, copy=True)
            if pw_f64.shape != (m, len(pw_ids)):
                raise PackError(
                    f"pathway_activity_hook scores shape {pw_f64.shape} != expected "
                    f"({m}, {len(pw_ids)})"
                )
            pw_bad = (~np.isfinite(pw_f64)) | (np.abs(pw_f64) > _FLOAT16_MAX)
            pw_f64[pw_bad] = np.nan
            pathway_scores_disk = pw_f64.astype(np.float16)
            pw_meta_dict = dict(pw_res.metadata)
            pw_meta_dict["pathway_ids"] = list(pw_ids)
            manifest_extra["pathway_activity"] = pw_meta_dict

        # Write all Pack v2 artifacts to disk (manifest.json written strictly LAST).
        layers_dir = out_dir / "layers"
        layers_dir.mkdir(parents=True, exist_ok=True)

        layers_available: list[str] = ["gene_de"]
        written_rel_keys: list[str] = [
            "gene_metadata.parquet",
            "metadata.parquet",
            "basal_expr.npz",
            CANONICAL_LAYER_FILES["gene_de"],
            "null_distributions.npz",
        ]

        # 1) gene_metadata.parquet
        gene_table = pa.table(
            {
                "col_idx": pa.array(np.arange(g, dtype=np.int32), type=pa.int32()),
                "hgnc_symbol": pa.array(canonical_symbols, type=pa.string()),
                "ensembl_id": pa.array(ensembl_ids, type=pa.string()),
                "uniprot_ids": pa.array(uniprot_ids_col, type=pa.list_(pa.string())),
                "entrez_id": pa.array(entrez_ids, type=pa.int64()),
                "aliases": pa.array(aliases_col, type=pa.list_(pa.string())),
                "kinase_family": pa.array(list(kinase_families), type=pa.string()),
            }
        )
        pq.write_table(gene_table, out_dir / "gene_metadata.parquet", compression="zstd")

        # 2) metadata.parquet
        meta_table = pa.table(
            {
                "row_index": pa.array(np.arange(m, dtype=np.int32), type=pa.int32()),
                "perturbation_id": pa.array(pert_ids, type=pa.string()),
                "name": pa.array(pert_names, type=pa.string()),
                "modality": pa.array(list(modalities_tuple), type=pa.string()),
                "dose_um": pa.array(pert_doses, type=pa.float64()),
                "cell_line_scope": pa.array(
                    [p.cell_line_scope for p in perturbations], type=pa.string()
                ),
                "smiles_canonical": pa.array(
                    [p.smiles_canonical for p in perturbations], type=pa.string()
                ),
                "inchikey": pa.array([p.inchikey for p in perturbations], type=pa.string()),
                "murcko_scaffold": pa.array(
                    [p.murcko_scaffold for p in perturbations], type=pa.string()
                ),
                "scaffold_cluster_id": pa.array(
                    [p.scaffold_cluster_id for p in perturbations], type=pa.string()
                ),
                "moa": pa.array([p.moa for p in perturbations], type=pa.string()),
                "clinical_phase": pa.array(
                    [p.clinical_phase for p in perturbations], type=pa.string()
                ),
                "known_targets": pa.array(
                    [list(p.known_targets) for p in perturbations], type=pa.list_(pa.string())
                ),
                "metadata_source": pa.array(
                    [p.metadata_source for p in perturbations], type=pa.string()
                ),
                "n_genes_measured": pa.array(n_genes_measured, type=pa.int32()),
                "n_lines_measured": pa.array(n_lines_measured, type=pa.int32()),
                "promiscuity_score": pa.array(promiscuity_score, type=pa.float32()),
                "szalai_acute_stress_z": pa.array(szalai_acute, type=pa.float32()),
                "szalai_prolif_arrest_z": pa.array(szalai_prolif, type=pa.float32()),
                "l2_offtarget_norm": pa.array(l2_offtarget_norm, type=pa.float32()),
            }
        )
        pq.write_table(meta_table, out_dir / "metadata.parquet", compression="zstd")

        # 3) basal_expr.npz
        np.savez_compressed(
            out_dir / "basal_expr.npz",
            basal_mean=basal_mean_out,
            basal_expressed_frac=basal_frac_out,
            basal_measured_mask=basal_mask_out,
        )

        # 4) layers/gene_de.npy
        np.save(out_dir / CANONICAL_LAYER_FILES["gene_de"], de_disk)

        # 5) null_distributions.npz
        savez_fn: Any = np.savez_compressed
        savez_fn(out_dir / "null_distributions.npz", **null_arrays)

        # 6) Optional layers
        if cell_line_stats is not None:
            cl_rel = CANONICAL_LAYER_FILES["cell_line_stats"]
            cl_payload: dict[str, NDArray[Any]] = {
                "cell_lines": np.asarray(cell_line_stats.cell_lines, dtype=str),
                "perturbation_line_measured": np.asarray(
                    cell_line_stats.perturbation_line_measured, dtype=np.bool_
                ),
                "pair_perturbation_idx": np.asarray(
                    cell_line_stats.pair_perturbation_idx, dtype=np.int32
                ),
                "pair_line_idx": np.asarray(cell_line_stats.pair_line_idx, dtype=np.int32),
                "pair_de": np.asarray(cell_line_stats.pair_de, dtype=np.float16),
            }
            if cell_line_stats.line_gene_indices is not None:
                cl_payload["line_gene_indices"] = np.asarray(
                    cell_line_stats.line_gene_indices, dtype=np.int32
                )
            savez_fn(out_dir / cl_rel, **cl_payload)
            layers_available.append("cell_line_stats")
            written_rel_keys.append(cl_rel)

        if pathway_scores_disk is not None:
            pw_rel = CANONICAL_LAYER_FILES["pathway_activity"]
            np.save(out_dir / pw_rel, pathway_scores_disk)
            layers_available.append("pathway_activity")
            written_rel_keys.append(pw_rel)

        if viability_rows is not None:
            viab_rel = CANONICAL_LAYER_FILES["phenotype_viability"]
            viab_table = pa.table(
                {
                    "row_index": pa.array(np.arange(m, dtype=np.int32), type=pa.int32()),
                    "viability_status": pa.array(
                        [r.viability_status for r in viability_rows], type=pa.string()
                    ),
                    "experimental_source": pa.array(
                        [r.experimental_source for r in viability_rows], type=pa.string()
                    ),
                    "viability_score": pa.array(
                        [
                            None if r.viability_score is None else float(r.viability_score)
                            for r in viability_rows
                        ],
                        type=pa.float64(),
                    ),
                    "selectivity_index": pa.array(
                        [
                            None if r.selectivity_index is None else float(r.selectivity_index)
                            for r in viability_rows
                        ],
                        type=pa.float64(),
                    ),
                }
            )
            pq.write_table(viab_table, out_dir / viab_rel, compression="zstd")
            layers_available.append("phenotype_viability")
            written_rel_keys.append(viab_rel)

        if stage1_csr is not None:
            s1_rel = CANONICAL_LAYER_FILES["stage1_ranks"]
            sparse.save_npz(out_dir / s1_rel, stage1_csr, compressed=True)
            layers_available.append("stage1_ranks")
            written_rel_keys.append(s1_rel)

        # Clean stale optional layer files when overwriting an existing directory.
        if overwrite:
            active_layers = set(layers_available)
            for opt_layer, opt_rel in OPTIONAL_LAYER_FILES.items():
                if opt_layer not in active_layers:
                    stale_path = out_dir / opt_rel
                    if stale_path.exists():
                        stale_path.unlink()

        # Compute sizes and SHA-256 hashes for all written artifacts.
        file_sizes_bytes: dict[str, int] = {}
        sha256_map: dict[str, str] = {}
        for rel_key in sorted(written_rel_keys):
            fpath = out_dir / rel_key
            file_sizes_bytes[rel_key] = int(fpath.stat().st_size)
            sha256_map[rel_key] = sha256_file(fpath)

        manifest = PackManifest(
            pack_id=safe_pack_id,
            version=safe_version,
            evidence_tier=evidence_tier,
            license_tier=license_tier,
            upstream_license=upstream_license,
            attribution=attribution,
            n_perturbations=m,
            n_genes=g,
            cell_lines=resolved_cell_lines,
            doses_um=resolved_doses_um,
            layers_available=layers_available,
            gene_de_dtype=gene_de_dtype,
            sanitized_nonfinite_audit=sanitized_nonfinite_audit,
            szalai_panel=szalai_panel,
            null_config=null_config,
            file_sizes_bytes=file_sizes_bytes,
            sha256_map=sha256_map,
            extra_metadata=manifest_extra,
        )

        # Write manifest.json strictly LAST via atomic temp file + os.replace.
        manifest_json = (
            json.dumps(
                manifest.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )
        _atomic_write_text_lf(manifest_path, manifest_json)
        manifest_digest = sha256_file(manifest_path)

        return PackBuildResult(
            pack_dir=out_dir,
            manifest=manifest,
            manifest_sha256=manifest_digest,
            id_mapping_report=id_mapping_report,
        )

    def build_from_de_table(
        self,
        table: NormalizedDETableLike,
        *,
        pack_id: str,
        version: str,
        output_dir: str | Path,
        evidence_tier: EvidenceTier,
        license_tier: LicenseTier,
        upstream_license: str,
        attribution: str,
        perturbations: Sequence[PackPerturbationInput] | None = None,
        default_modality: Modality = "small_molecule",
        gene_de_dtype: Literal["float16", "float32"] = "float16",
        cell_lines: Sequence[str] | None = None,
        doses_um: Sequence[float] | None = None,
        basal_mean: NDArray[np.floating[Any]] | None = None,
        basal_expressed_frac: NDArray[np.floating[Any]] | None = None,
        basal_measured_mask: NDArray[np.bool_] | None = None,
        cell_line_stats: CellLineStatsLayer | None = None,
        viability_rows: Sequence[ViabilityRowInput] | None = None,
        stage1_ranks: sparse.spmatrix | None = None,
        szalai_hook: SzalaiHook | None = None,
        null_builder_hook: NullBuilderHook | None = None,
        pathway_activity_hook: PathwayActivityHook | None = None,
        gene_namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "prefer_protein_coding",
        extra_metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> PackBuildResult:
        """Build a Pack v2 directly from a ``NormalizedDETableLike`` (zero import of ``io``)."""
        if perturbations is None:
            pert_inputs: Sequence[PackPerturbationInput] = [
                PackPerturbationInput(
                    perturbation_id=pid,
                    name=pid,
                    modality=default_modality,
                )
                for pid in table.perturbations
            ]
        else:
            if len(perturbations) != len(table.perturbations):
                raise PackError(
                    f"perturbations length ({len(perturbations)}) != table.perturbations length "
                    f"({len(table.perturbations)})"
                )
            pert_inputs = perturbations

        return self.build(
            pack_id=pack_id,
            version=version,
            output_dir=output_dir,
            gene_de=table.lfc_matrix,
            genes=table.genes,
            perturbations=pert_inputs,
            evidence_tier=evidence_tier,
            license_tier=license_tier,
            upstream_license=upstream_license,
            attribution=attribution,
            measured_mask=table.measured_mask,
            gene_de_dtype=gene_de_dtype,
            cell_lines=cell_lines,
            doses_um=doses_um,
            basal_mean=basal_mean,
            basal_expressed_frac=basal_expressed_frac,
            basal_measured_mask=basal_measured_mask,
            cell_line_stats=cell_line_stats,
            viability_rows=viability_rows,
            stage1_ranks=stage1_ranks,
            szalai_hook=szalai_hook,
            null_builder_hook=null_builder_hook,
            pathway_activity_hook=pathway_activity_hook,
            gene_namespace=gene_namespace,
            ambiguity_policy=ambiguity_policy,
            extra_metadata=extra_metadata,
            overwrite=overwrite,
        )

    def build_from_h5ad(
        self,
        h5ad: NormalizedH5ADLike,
        *,
        pack_id: str,
        version: str,
        output_dir: str | Path,
        evidence_tier: EvidenceTier,
        license_tier: LicenseTier,
        upstream_license: str,
        attribution: str,
        perturbations: Sequence[PackPerturbationInput] | None = None,
        default_modality: Modality = "small_molecule",
        gene_de_dtype: Literal["float16", "float32"] = "float16",
        cell_lines: Sequence[str] | None = None,
        doses_um: Sequence[float] | None = None,
        basal_mean: NDArray[np.floating[Any]] | None = None,
        basal_expressed_frac: NDArray[np.floating[Any]] | None = None,
        basal_measured_mask: NDArray[np.bool_] | None = None,
        cell_line_stats: CellLineStatsLayer | None = None,
        viability_rows: Sequence[ViabilityRowInput] | None = None,
        stage1_ranks: sparse.spmatrix | None = None,
        szalai_hook: SzalaiHook | None = None,
        null_builder_hook: NullBuilderHook | None = None,
        pathway_activity_hook: PathwayActivityHook | None = None,
        gene_namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "prefer_protein_coding",
        extra_metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> PackBuildResult:
        """Build a Pack v2 directly from a ``NormalizedH5ADLike`` (zero import of ``io``)."""
        if perturbations is None:
            obs_cols = h5ad.obs_columns
            n_obs = len(h5ad.obs_names)
            synthesized: list[PackPerturbationInput] = []

            def _obs_str(col: str, i: int) -> str | None:
                vals = obs_cols.get(col)
                if vals is None or i >= len(vals) or vals[i] is None:
                    return None
                s = str(vals[i]).strip()
                return s if s else None

            def _obs_dose(i: int) -> float | None:
                for col in ("dose_um", "concentration_um"):
                    vals = obs_cols.get(col)
                    if vals is not None and i < len(vals) and vals[i] is not None:
                        fval = float(vals[i])
                        if math.isfinite(fval) and fval > 0.0:
                            return fval
                return None

            for i in range(n_obs):
                pid = str(h5ad.obs_names[i]).strip()
                nm = _obs_str("name", i) or pid
                raw_mod = _obs_str("modality", i)
                mod: Modality = (
                    cast(Modality, raw_mod)
                    if (raw_mod is not None and raw_mod in _VALID_MODALITIES)
                    else default_modality
                )
                synthesized.append(
                    PackPerturbationInput(
                        perturbation_id=pid,
                        name=nm,
                        modality=mod,
                        dose_um=_obs_dose(i),
                        cell_line_scope=_obs_str("cell_line_scope", i)
                        or _obs_str("cell_line", i),
                        smiles_canonical=_obs_str("smiles_canonical", i),
                        inchikey=_obs_str("inchikey", i),
                        moa=_obs_str("moa", i),
                        clinical_phase=_obs_str("clinical_phase", i),
                    )
                )
            pert_inputs: Sequence[PackPerturbationInput] = synthesized
        else:
            if len(perturbations) != len(h5ad.obs_names):
                raise PackError(
                    f"perturbations length ({len(perturbations)}) != h5ad.obs_names length "
                    f"({len(h5ad.obs_names)})"
                )
            pert_inputs = perturbations

        return self.build(
            pack_id=pack_id,
            version=version,
            output_dir=output_dir,
            gene_de=h5ad.matrix,
            genes=h5ad.var_genes,
            perturbations=pert_inputs,
            evidence_tier=evidence_tier,
            license_tier=license_tier,
            upstream_license=upstream_license,
            attribution=attribution,
            measured_mask=h5ad.measured_mask,
            gene_de_dtype=gene_de_dtype,
            cell_lines=cell_lines,
            doses_um=doses_um,
            basal_mean=basal_mean,
            basal_expressed_frac=basal_expressed_frac,
            basal_measured_mask=basal_measured_mask,
            cell_line_stats=cell_line_stats,
            viability_rows=viability_rows,
            stage1_ranks=stage1_ranks,
            szalai_hook=szalai_hook,
            null_builder_hook=null_builder_hook,
            pathway_activity_hook=pathway_activity_hook,
            gene_namespace=gene_namespace,
            ambiguity_policy=ambiguity_policy,
            extra_metadata=extra_metadata,
            overwrite=overwrite,
        )


__all__ = ["PackBuilder"]
