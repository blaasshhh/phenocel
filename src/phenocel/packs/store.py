"""Pack v2 memory-mapped store, Tara-pure accessors, and bounded LRU cache.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy.sparse``,
``pyarrow``, ``phenocel.schemas``, ``phenocel.ids``, and sibling modules in
``phenocel.packs``. Zero imports from ``phenocel.io``, ``phenocel.index``,
``phenocel.functional``, ``phenocel.scoring``, ``phenocel.predictors``,
``phenocel.mcp``, ``torch``, ``duckdb``, or ``pandas``.
"""

from __future__ import annotations

import importlib
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, Final, Protocol, Self, cast, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sparse
from numpy.typing import NDArray

from phenocel.ids.bridge import IdBridge
from phenocel.packs.manifest import (
    CANONICAL_LAYER_FILES,
    PackCoverageError,
    PackError,
    PackIntegrityError,
    PackLicenseError,
    PackManifest,
    PackNotAvailableError,
    collect_pack_mismatches,
    load_manifest_json,
    resolve_artifact_path,
    sha256_file,
    verify_pack_integrity,
)
from phenocel.packs.types import (
    BasalExprData,
    CellLineStatsLayer,
    GeneMetadataTable,
    PackFormatVersion,
    PackPerturbationMetadata,
    PathwayActivityLayer,
    ViabilityLayer,
)
from phenocel.schemas import (
    EvidenceTier,
    KinaseFamily,
    LicenseTier,
    MeasurementStatus,
    Modality,
    PackSummary,
    ViabilityExperimentalSource,
)

_VALID_MODALITIES: Final[frozenset[str]] = frozenset(
    {"small_molecule", "crispr_knockdown", "cytokine", "clinical", "combinatorial"}
)
_VALID_KINASE_FAMILIES: Final[frozenset[str]] = frozenset(
    {"ser_thr", "tyrosine", "atypical", "non_kinase"}
)
_VALID_VIABILITY_SOURCES: Final[frozenset[str]] = frozenset({"emeraldbay_5d", "depmap_prism"})

_REQUIRED_GENE_METADATA_COLS: Final[tuple[str, ...]] = (
    "col_idx",
    "hgnc_symbol",
    "ensembl_id",
    "uniprot_ids",
    "entrez_id",
    "aliases",
    "kinase_family",
)

_REQUIRED_PERTURBATION_METADATA_COLS: Final[tuple[str, ...]] = (
    "row_index",
    "perturbation_id",
    "name",
    "modality",
    "dose_um",
    "cell_line_scope",
    "smiles_canonical",
    "inchikey",
    "murcko_scaffold",
    "scaffold_cluster_id",
    "moa",
    "clinical_phase",
    "known_targets",
    "metadata_source",
    "n_genes_measured",
    "n_lines_measured",
    "promiscuity_score",
    "szalai_acute_stress_z",
    "szalai_prolif_arrest_z",
    "l2_offtarget_norm",
)

_REQUIRED_VIABILITY_COLS: Final[tuple[str, ...]] = (
    "row_index",
    "viability_status",
    "experimental_source",
    "viability_score",
    "selectivity_index",
)


def _close_memmap(arr: Any) -> None:
    """Safely and idempotently close the underlying mmap handle of a ``numpy.memmap``."""
    if arr is None:
        return
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        mm.close()


def _as_optional_str_tuple(values: list[Any]) -> tuple[str | None, ...]:
    return tuple(None if v is None else str(v) for v in values)


def _as_str_list_tuple(values: list[Any]) -> tuple[tuple[str, ...], ...]:
    out: list[tuple[str, ...]] = []
    for entry in values:
        if entry is None:
            out.append(())
        else:
            out.append(tuple(str(item) for item in entry))
    return tuple(out)


def _validate_row_idx(row_idx: int, n_rows: int) -> int:
    if isinstance(row_idx, bool) or not isinstance(row_idx, (int, np.integer)):
        raise TypeError(f"row_idx must be an int (got {type(row_idx).__name__})")
    idx = int(row_idx)
    if idx < 0 or idx >= n_rows:
        raise IndexError(f"row_idx {idx} out of bounds for {n_rows} perturbations")
    return idx


def _load_basal_expr(basal_path: Path, expected_genes: int) -> BasalExprData:
    """Load and Tara-validate ``basal_expr.npz``."""
    try:
        with np.load(basal_path, allow_pickle=False) as zf:
            files = set(zf.files)
            for req in ("basal_mean", "basal_expressed_frac", "basal_measured_mask"):
                if req not in files:
                    raise PackIntegrityError(
                        f"basal_expr.npz at {basal_path} missing required array {req!r}"
                    )
            basal_mean = np.array(zf["basal_mean"], dtype=np.float16, copy=True)
            basal_frac = np.array(zf["basal_expressed_frac"], dtype=np.float16, copy=True)
            basal_mask = np.array(zf["basal_measured_mask"], dtype=np.bool_, copy=True)
    except PackIntegrityError:
        raise
    except Exception as exc:
        raise PackIntegrityError(f"Failed to load basal_expr.npz at {basal_path}: {exc}") from exc

    expected_shape = (expected_genes,)
    if (
        basal_mean.shape != expected_shape
        or basal_frac.shape != expected_shape
        or basal_mask.shape != expected_shape
    ):
        raise PackIntegrityError(
            f"basal_expr.npz shape mismatch: expected {expected_shape}, got "
            f"mean={basal_mean.shape}, frac={basal_frac.shape}, mask={basal_mask.shape}"
        )

    if bool(np.any(np.isinf(basal_mean))) or bool(np.any(np.isinf(basal_frac))):
        raise PackIntegrityError("basal_expr.npz contains +/-inf values")

    unmeasured = ~basal_mask
    if bool(np.any(unmeasured)):
        if not bool(np.all(np.isnan(basal_mean[unmeasured]))):
            raise PackIntegrityError(
                "Tara rule violation in basal_expr.npz: unmeasured basal_mean entries must be NaN"
            )
        if not bool(np.all(np.isnan(basal_frac[unmeasured]))):
            raise PackIntegrityError(
                "Tara rule violation in basal_expr.npz: unmeasured basal_expressed_frac "
                "entries must be NaN"
            )

    if bool(np.any(basal_mask)):
        measured_mean = basal_mean[basal_mask]
        if not bool(np.all(np.isfinite(measured_mean))) or bool(
            np.any(measured_mean < np.float16(0.0))
        ):
            raise PackIntegrityError(
                "basal_expr.npz measured basal_mean values must be finite and >= 0.0"
            )
        measured_frac = basal_frac[basal_mask]
        finite_frac = measured_frac[np.isfinite(measured_frac)]
        if finite_frac.size > 0 and bool(
            np.any((finite_frac < np.float16(0.0)) | (finite_frac > np.float16(1.0)))
        ):
            raise PackIntegrityError(
                "basal_expr.npz finite basal_expressed_frac values must lie in [0.0, 1.0]"
            )

    basal_mean.flags.writeable = False
    basal_frac.flags.writeable = False
    basal_mask.flags.writeable = False
    return BasalExprData(
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
    )


def _load_null_header(
    null_path: Path, expected_rows: int
) -> tuple[frozenset[str], NDArray[np.float64], int]:
    """Read lightweight null header metadata without loading full ``(M, Q)`` quantile matrices."""
    try:
        with np.load(null_path, allow_pickle=False) as zf:
            available_files = frozenset(zf.files)
            for req in ("quantile_grid", "background_n", "row_count"):
                if req not in available_files:
                    raise PackIntegrityError(
                        f"null_distributions.npz at {null_path} missing required array {req!r}"
                    )
            quantile_grid = np.array(zf["quantile_grid"], dtype=np.float64, copy=True)
            background_n = int(np.asarray(zf["background_n"]).item())
            row_count = int(np.asarray(zf["row_count"]).item())
    except PackIntegrityError:
        raise
    except Exception as exc:
        raise PackIntegrityError(
            f"Failed to read null_distributions.npz at {null_path}: {exc}"
        ) from exc

    if row_count != expected_rows:
        raise PackIntegrityError(
            f"null_distributions.npz row_count ({row_count}) != n_perturbations ({expected_rows})"
        )
    if background_n < 0:
        raise PackIntegrityError(
            f"null_distributions.npz background_n must be >= 0 (got {background_n})"
        )
    if (
        quantile_grid.ndim != 1
        or quantile_grid.size < 2
        or not bool(np.all(np.isfinite(quantile_grid)))
        or float(quantile_grid[0]) != 0.0
        or float(quantile_grid[-1]) != 1.0
        or not bool(np.all(np.diff(quantile_grid) > 0.0))
    ):
        raise PackIntegrityError(
            "null_distributions.npz quantile_grid must be finite, strictly increasing, "
            "and span [0.0, 1.0]"
        )
    quantile_grid.flags.writeable = False
    return available_files, quantile_grid, background_n


def _load_stage1_csc(
    stage1_path: Path, expected_rows: int, expected_genes: int
) -> sparse.csc_matrix:
    """Load optional ``stage1_ranks.npz`` and convert once to a sorted CSC matrix."""
    try:
        raw_mat = sparse.load_npz(stage1_path)
    except Exception as exc:
        raise PackIntegrityError(
            f"Failed to load stage1_ranks.npz at {stage1_path}: {exc}"
        ) from exc

    if raw_mat.shape != (expected_rows, expected_genes):
        raise PackIntegrityError(
            f"stage1_ranks.npz shape {raw_mat.shape} != expected "
            f"({expected_rows}, {expected_genes})"
        )
    if raw_mat.nnz > 0 and not bool(np.all(np.isfinite(raw_mat.data))):
        raise PackIntegrityError("stage1_ranks.npz contains non-finite values")
    csc = raw_mat.tocsc()
    del raw_mat
    csc.sort_indices()
    return csc


def _load_gene_metadata(path: Path, expected_genes: int) -> tuple[GeneMetadataTable, int]:
    """Read and validate ``gene_metadata.parquet`` into ``GeneMetadataTable``."""
    try:
        table = pq.read_table(path, use_threads=False)
    except Exception as exc:
        raise PackIntegrityError(f"Failed to read gene_metadata.parquet at {path}: {exc}") from exc

    nbytes = int(table.nbytes)
    missing = [col for col in _REQUIRED_GENE_METADATA_COLS if col not in table.column_names]
    if missing:
        raise PackIntegrityError(
            f"gene_metadata.parquet at {path} missing required columns: {missing}"
        )
    n_rows = int(table.num_rows)
    if n_rows != expected_genes:
        raise PackIntegrityError(
            f"gene_metadata.parquet row count {n_rows} != manifest n_genes {expected_genes}"
        )

    col_idx = np.asarray(table["col_idx"].to_numpy(zero_copy_only=False), dtype=np.int32).copy()
    if not np.array_equal(col_idx, np.arange(n_rows, dtype=np.int32)):
        raise PackIntegrityError("gene_metadata.parquet col_idx must be contiguous 0..G-1")
    col_idx.flags.writeable = False

    symbols = tuple(str(v).strip() for v in table["hgnc_symbol"].to_pylist())
    if any(not sym for sym in symbols) or len(set(symbols)) != n_rows:
        raise PackIntegrityError(
            "gene_metadata.parquet contains blank or duplicate hgnc_symbol entries"
        )

    raw_entrez = table["entrez_id"].to_pylist()
    entrez_ids = tuple(None if v is None else int(v) for v in raw_entrez)

    raw_kf = [str(v) for v in table["kinase_family"].to_pylist()]
    bad_kf = [k for k in raw_kf if k not in _VALID_KINASE_FAMILIES]
    if bad_kf:
        raise PackIntegrityError(
            f"gene_metadata.parquet contains invalid kinase_family values: {bad_kf[:5]}"
        )
    kinase_families = cast(tuple[KinaseFamily, ...], tuple(raw_kf))

    gene_meta = GeneMetadataTable(
        col_idx=col_idx,
        hgnc_symbol=symbols,
        ensembl_id=_as_optional_str_tuple(table["ensembl_id"].to_pylist()),
        uniprot_ids=_as_str_list_tuple(table["uniprot_ids"].to_pylist()),
        entrez_id=entrez_ids,
        aliases=_as_str_list_tuple(table["aliases"].to_pylist()),
        kinase_family=kinase_families,
    )
    del table
    pa.default_memory_pool().release_unused()
    return gene_meta, nbytes


def _load_perturbation_metadata(
    path: Path, expected_rows: int
) -> tuple[PackPerturbationMetadata, int]:
    """Read and validate Pack v2 ``metadata.parquet`` into ``PackPerturbationMetadata``."""
    try:
        table = pq.read_table(path, use_threads=False)
    except Exception as exc:
        raise PackIntegrityError(f"Failed to read metadata.parquet at {path}: {exc}") from exc

    nbytes = int(table.nbytes)
    missing = [col for col in _REQUIRED_PERTURBATION_METADATA_COLS if col not in table.column_names]
    if missing:
        raise PackIntegrityError(f"metadata.parquet at {path} missing required columns: {missing}")

    n_rows = int(table.num_rows)
    if n_rows != expected_rows:
        raise PackIntegrityError(
            f"metadata.parquet row count {n_rows} != manifest n_perturbations {expected_rows}"
        )

    row_index = np.asarray(table["row_index"].to_numpy(zero_copy_only=False), dtype=np.int32).copy()
    if not np.array_equal(row_index, np.arange(n_rows, dtype=np.int32)):
        raise PackIntegrityError("metadata.parquet row_index must be contiguous 0..M-1")

    perturbation_ids = tuple(str(v).strip() for v in table["perturbation_id"].to_pylist())
    if any(not pid for pid in perturbation_ids) or len(set(perturbation_ids)) != n_rows:
        raise PackIntegrityError(
            "metadata.parquet contains blank or duplicate perturbation_id entries"
        )

    names = tuple(str(v).strip() for v in table["name"].to_pylist())
    if any(not nm for nm in names):
        raise PackIntegrityError("metadata.parquet contains blank perturbation names")

    raw_mods = [str(v) for v in table["modality"].to_pylist()]
    bad_mods = [m for m in raw_mods if m not in _VALID_MODALITIES]
    if bad_mods:
        raise PackIntegrityError(f"metadata.parquet contains invalid modalities: {bad_mods[:5]}")
    modalities = cast(tuple[Modality, ...], tuple(raw_mods))

    doses: list[float | None] = []
    for idx, val in enumerate(table["dose_um"].to_pylist()):
        if val is None:
            doses.append(None)
        else:
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise PackIntegrityError(f"metadata.parquet row {idx} has invalid dose_um={val!r}")
            doses.append(fval)

    n_genes_measured = np.asarray(
        table["n_genes_measured"].to_numpy(zero_copy_only=False), dtype=np.int32
    ).copy()
    n_lines_measured = np.asarray(
        table["n_lines_measured"].to_numpy(zero_copy_only=False), dtype=np.int32
    ).copy()
    if bool(np.any(n_genes_measured < 0)) or bool(np.any(n_lines_measured < 0)):
        raise PackIntegrityError("metadata.parquet measured counts must be >= 0")

    promiscuity_score = np.asarray(
        table["promiscuity_score"].to_numpy(zero_copy_only=False), dtype=np.float32
    ).copy()
    szalai_acute = np.asarray(
        table["szalai_acute_stress_z"].to_numpy(zero_copy_only=False), dtype=np.float32
    ).copy()
    szalai_prolif = np.asarray(
        table["szalai_prolif_arrest_z"].to_numpy(zero_copy_only=False), dtype=np.float32
    ).copy()
    l2_norm = np.asarray(
        table["l2_offtarget_norm"].to_numpy(zero_copy_only=False), dtype=np.float32
    ).copy()

    if (
        bool(np.any(np.isinf(promiscuity_score)))
        or bool(np.any(np.isinf(szalai_acute)))
        or bool(np.any(np.isinf(szalai_prolif)))
        or bool(np.any(np.isinf(l2_norm)))
    ):
        raise PackIntegrityError("metadata.parquet contains +/-inf in scalar summary columns")

    finite_prom = promiscuity_score[np.isfinite(promiscuity_score)]
    if finite_prom.size > 0 and bool(
        np.any((finite_prom < np.float32(0.0)) | (finite_prom > np.float32(1.0)))
    ):
        raise PackIntegrityError("metadata.parquet finite promiscuity_score must lie in [0, 1]")

    finite_l2 = l2_norm[np.isfinite(l2_norm)]
    if finite_l2.size > 0 and bool(np.any(finite_l2 < np.float32(0.0))):
        raise PackIntegrityError("metadata.parquet finite l2_offtarget_norm must be >= 0")

    for arr in (
        row_index,
        n_genes_measured,
        n_lines_measured,
        promiscuity_score,
        szalai_acute,
        szalai_prolif,
        l2_norm,
    ):
        arr.flags.writeable = False

    meta = PackPerturbationMetadata(
        row_index=row_index,
        perturbation_id=perturbation_ids,
        name=names,
        modality=modalities,
        dose_um=tuple(doses),
        cell_line_scope=_as_optional_str_tuple(table["cell_line_scope"].to_pylist()),
        smiles_canonical=_as_optional_str_tuple(table["smiles_canonical"].to_pylist()),
        inchikey=_as_optional_str_tuple(table["inchikey"].to_pylist()),
        murcko_scaffold=_as_optional_str_tuple(table["murcko_scaffold"].to_pylist()),
        scaffold_cluster_id=_as_optional_str_tuple(table["scaffold_cluster_id"].to_pylist()),
        moa=_as_optional_str_tuple(table["moa"].to_pylist()),
        clinical_phase=_as_optional_str_tuple(table["clinical_phase"].to_pylist()),
        known_targets=_as_str_list_tuple(table["known_targets"].to_pylist()),
        metadata_source=_as_optional_str_tuple(table["metadata_source"].to_pylist()),
        n_genes_measured=n_genes_measured,
        n_lines_measured=n_lines_measured,
        promiscuity_score=promiscuity_score,
        szalai_acute_stress_z=szalai_acute,
        szalai_prolif_arrest_z=szalai_prolif,
        l2_offtarget_norm=l2_norm,
    )
    del table
    pa.default_memory_pool().release_unused()
    return meta, nbytes


def _load_cell_line_stats(
    path: Path, expected_rows: int, expected_genes: int
) -> tuple[CellLineStatsLayer, int]:
    """Load and validate optional ``layers/cell_line_stats.npz``."""
    try:
        with np.load(path, allow_pickle=False) as zf:
            files = set(zf.files)
            required = (
                "cell_lines",
                "perturbation_line_measured",
                "pair_perturbation_idx",
                "pair_line_idx",
                "pair_de",
            )
            for req in required:
                if req not in files:
                    raise PackIntegrityError(
                        f"cell_line_stats.npz at {path} missing required array {req!r}"
                    )
            raw_lines = zf["cell_lines"]
            pert_line_measured = np.array(
                zf["perturbation_line_measured"], dtype=np.bool_, copy=True
            )
            pair_p = np.array(zf["pair_perturbation_idx"], dtype=np.int32, copy=True)
            pair_l = np.array(zf["pair_line_idx"], dtype=np.int32, copy=True)
            pair_de = np.array(zf["pair_de"], dtype=np.float16, copy=True)
            line_gene_indices: NDArray[np.int32] | None = None
            if "line_gene_indices" in files:
                line_gene_indices = np.array(zf["line_gene_indices"], dtype=np.int32, copy=True)
    except PackIntegrityError:
        raise
    except Exception as exc:
        raise PackIntegrityError(f"Failed to load cell_line_stats.npz at {path}: {exc}") from exc

    cell_lines = tuple(str(item).strip() for item in raw_lines.tolist())
    n_lines = len(cell_lines)
    if n_lines < 1 or any(not cl for cl in cell_lines) or len(set(cell_lines)) != n_lines:
        raise PackIntegrityError("cell_line_stats.npz cell_lines must be non-empty unique strings")

    if pert_line_measured.shape != (expected_rows, n_lines):
        raise PackIntegrityError(
            f"cell_line_stats.npz perturbation_line_measured shape {pert_line_measured.shape} "
            f"!= expected ({expected_rows}, {n_lines})"
        )

    n_pairs = int(pair_p.shape[0])
    if pair_p.ndim != 1 or pair_l.shape != (n_pairs,):
        raise PackIntegrityError("cell_line_stats.npz pair index arrays must be 1D of equal length")
    if pair_de.ndim != 2 or pair_de.shape[0] != n_pairs:
        raise PackIntegrityError(
            f"cell_line_stats.npz pair_de shape {pair_de.shape} inconsistent with n_pairs={n_pairs}"
        )
    if bool(np.any(np.isinf(pair_de))):
        raise PackIntegrityError("cell_line_stats.npz pair_de contains +/-inf values")

    if line_gene_indices is not None:
        if (
            line_gene_indices.ndim != 1
            or line_gene_indices.shape[0] != pair_de.shape[1]
            or (
                line_gene_indices.size > 0
                and (
                    int(np.min(line_gene_indices)) < 0
                    or int(np.max(line_gene_indices)) >= expected_genes
                )
            )
            or len(set(line_gene_indices.tolist())) != int(line_gene_indices.size)
        ):
            raise PackIntegrityError("cell_line_stats.npz line_gene_indices invalid")
        line_gene_indices.flags.writeable = False
    elif pair_de.shape[1] != expected_genes:
        raise PackIntegrityError(
            f"cell_line_stats.npz pair_de gene width {pair_de.shape[1]} != n_genes {expected_genes}"
        )

    expected_pairs = int(np.sum(pert_line_measured))
    if n_pairs != expected_pairs:
        raise PackIntegrityError(
            f"cell_line_stats.npz n_pairs ({n_pairs}) != sum(perturbation_line_measured) "
            f"({expected_pairs})"
        )
    seen_pairs: set[tuple[int, int]] = set()
    for pos in range(n_pairs):
        p_idx = int(pair_p[pos])
        l_idx = int(pair_l[pos])
        if p_idx < 0 or p_idx >= expected_rows or l_idx < 0 or l_idx >= n_lines:
            raise PackIntegrityError(
                f"cell_line_stats.npz pair ({p_idx}, {l_idx}) out of bounds"
            )
        if not bool(pert_line_measured[p_idx, l_idx]):
            raise PackIntegrityError(
                f"cell_line_stats.npz pair ({p_idx}, {l_idx}) not marked measured in mask"
            )
        if (p_idx, l_idx) in seen_pairs:
            raise PackIntegrityError(f"cell_line_stats.npz duplicate pair ({p_idx}, {l_idx})")
        seen_pairs.add((p_idx, l_idx))

    pert_line_measured.flags.writeable = False
    pair_p.flags.writeable = False
    pair_l.flags.writeable = False
    pair_de.flags.writeable = False

    nbytes = (
        int(pert_line_measured.nbytes)
        + int(pair_p.nbytes)
        + int(pair_l.nbytes)
        + int(pair_de.nbytes)
        + (int(line_gene_indices.nbytes) if line_gene_indices is not None else 0)
    )
    return (
        CellLineStatsLayer(
            cell_lines=cell_lines,
            perturbation_line_measured=pert_line_measured,
            pair_perturbation_idx=pair_p,
            pair_line_idx=pair_l,
            pair_de=pair_de,
            line_gene_indices=line_gene_indices,
        ),
        nbytes,
    )


def _load_viability_layer(path: Path, expected_rows: int) -> tuple[ViabilityLayer, int]:
    """Load and Tara-validate optional ``layers/phenotype_viability.parquet``."""
    try:
        table = pq.read_table(path, use_threads=False)
    except Exception as exc:
        raise PackIntegrityError(
            f"Failed to read phenotype_viability.parquet at {path}: {exc}"
        ) from exc

    nbytes = int(table.nbytes)
    missing = [col for col in _REQUIRED_VIABILITY_COLS if col not in table.column_names]
    if missing:
        raise PackIntegrityError(
            f"phenotype_viability.parquet at {path} missing required columns: {missing}"
        )
    if int(table.num_rows) != expected_rows:
        raise PackIntegrityError(
            f"phenotype_viability.parquet row count {table.num_rows} != n_perturbations "
            f"{expected_rows}"
        )
    row_index = np.asarray(table["row_index"].to_numpy(zero_copy_only=False), dtype=np.int32)
    if not np.array_equal(row_index, np.arange(expected_rows, dtype=np.int32)):
        raise PackIntegrityError(
            "phenotype_viability.parquet row_index must be contiguous 0..M-1"
        )

    raw_statuses = table["viability_status"].to_pylist()
    raw_sources = table["experimental_source"].to_pylist()
    raw_scores = table["viability_score"].to_pylist()
    raw_selectivity = table["selectivity_index"].to_pylist()

    statuses: list[MeasurementStatus] = []
    sources: list[ViabilityExperimentalSource | None] = []
    scores: list[float | None] = []
    selectivities: list[float | None] = []

    for i in range(expected_rows):
        st = str(raw_statuses[i])
        if st not in ("measured", "not_measured"):
            raise PackIntegrityError(
                f"phenotype_viability.parquet row {i} has invalid viability_status={st!r}"
            )
        src = raw_sources[i]
        sc = raw_scores[i]
        sel = raw_selectivity[i]
        if st == "not_measured":
            if src is not None or sc is not None or sel is not None:
                raise PackIntegrityError(
                    f"Tara violation in phenotype_viability.parquet row {i}: "
                    "not_measured row must have None source/score/selectivity"
                )
            statuses.append("not_measured")
            sources.append(None)
            scores.append(None)
            selectivities.append(None)
        else:
            src_str = str(src) if src is not None else ""
            if src_str not in _VALID_VIABILITY_SOURCES:
                raise PackIntegrityError(
                    f"phenotype_viability.parquet row {i} measured row has invalid "
                    f"experimental_source={src!r}"
                )
            if sc is None or not math.isfinite(float(sc)):
                raise PackIntegrityError(
                    f"phenotype_viability.parquet row {i} measured row requires finite "
                    f"viability_score (got {sc!r})"
                )
            sel_val: float | None = None
            if sel is not None:
                sel_f = float(sel)
                if not math.isfinite(sel_f):
                    raise PackIntegrityError(
                        f"phenotype_viability.parquet row {i} has non-finite selectivity_index"
                    )
                sel_val = sel_f
            statuses.append("measured")
            sources.append(cast(ViabilityExperimentalSource, src_str))
            scores.append(float(sc))
            selectivities.append(sel_val)

    del table
    pa.default_memory_pool().release_unused()
    return (
        ViabilityLayer(
            viability_status=tuple(statuses),
            experimental_source=tuple(sources),
            viability_score=tuple(scores),
            selectivity_index=tuple(selectivities),
        ),
        nbytes,
    )


class LoadedPack:
    """In-memory handle over a verified Pack v2 (or frozen v0.1 compat) directory.

    Honors Tara ``not_measured != 0.0``, zero silent dataset substitution, and strict
    lifecycle safety (every data accessor raises ``PackError`` once closed, and ``close()``
    promptly releases all Windows ``numpy.memmap`` file handles).
    """

    def __init__(
        self,
        *,
        pack_dir: Path,
        pack_id: str,
        version: str,
        format_version: PackFormatVersion,
        evidence_tier: EvidenceTier,
        license_tier: LicenseTier,
        upstream_license: str,
        attribution: str,
        cell_lines: tuple[str, ...],
        doses_um: tuple[float, ...],
        layers_available: tuple[str, ...],
        manifest: PackManifest | None,
        raw_manifest: Mapping[str, Any],
        gene_metadata: GeneMetadataTable,
        metadata: PackPerturbationMetadata,
        basal_expr: BasalExprData,
        gene_de: NDArray[np.float16] | NDArray[np.float32],
        null_path: Path,
        available_null_files: frozenset[str],
        quantile_grid: NDArray[np.float64],
        background_n: int,
        cell_line_stats: CellLineStatsLayer | None = None,
        pathway_activity: PathwayActivityLayer | None = None,
        viability: ViabilityLayer | None = None,
        stage1_csc: sparse.csc_matrix | None = None,
        gene_metadata_bytes: int = 0,
        metadata_bytes: int = 0,
        manifest_bytes: int = 0,
        gene_de_mmap_file_bytes: int = 0,
        pathway_mmap_file_bytes: int = 0,
        cell_line_stats_bytes: int = 0,
        viability_bytes: int = 0,
        disk_total_bytes: int = 0,
        manifest_sha256: str | None = None,
    ) -> None:
        self._pack_dir: Path = pack_dir
        self._pack_id: str = pack_id
        self._version: str = version
        self._format_version: PackFormatVersion = format_version
        self._evidence_tier: EvidenceTier = evidence_tier
        self._license_tier: LicenseTier = license_tier
        self._upstream_license: str = upstream_license
        self._attribution: str = attribution
        self._cell_lines: tuple[str, ...] = cell_lines
        self._doses_um: tuple[float, ...] = doses_um
        self._layers_available: tuple[str, ...] = layers_available
        self._manifest: PackManifest | None = manifest
        self._raw_manifest: Mapping[str, Any] = MappingProxyType(dict(raw_manifest))
        self._gene_metadata: GeneMetadataTable = gene_metadata
        self._metadata: PackPerturbationMetadata = metadata
        self._basal_expr: BasalExprData = basal_expr
        self._gene_de: NDArray[np.float16] | NDArray[np.float32] | None = gene_de
        self._null_path: Path = null_path
        self._available_null_files: frozenset[str] = available_null_files
        self._quantile_grid: NDArray[np.float64] = quantile_grid
        self._background_n: int = background_n
        self._cell_line_stats: CellLineStatsLayer | None = cell_line_stats
        self._pathway_activity: PathwayActivityLayer | None = pathway_activity
        self._viability: ViabilityLayer | None = viability
        self._stage1_csc: sparse.csc_matrix | None = stage1_csc

        self._gene_metadata_bytes: int = gene_metadata_bytes
        self._metadata_bytes: int = metadata_bytes
        self._manifest_bytes: int = manifest_bytes
        self._gene_de_mmap_file_bytes: int = gene_de_mmap_file_bytes
        self._pathway_mmap_file_bytes: int = pathway_mmap_file_bytes
        self._cell_line_stats_bytes: int = cell_line_stats_bytes
        self._viability_bytes: int = viability_bytes
        self._disk_total_bytes: int = disk_total_bytes
        self._manifest_sha256: str | None = manifest_sha256
        self._closed: bool = False

        self._pid_exact: dict[str, int] = {
            pid: idx for idx, pid in enumerate(metadata.perturbation_id)
        }
        self._gene_upper_to_col: dict[str, int] = {
            sym.upper(): idx for idx, sym in enumerate(gene_metadata.hgnc_symbol)
        }
        self._null_q_cache: dict[str, NDArray[np.float32]] = {}
        self._null_prom_cache: dict[str, NDArray[np.float32]] = {}
        self._null_theta95_cache: dict[str, float] = {}
        self._stage1_row_cache: dict[int, tuple[NDArray[np.int64], NDArray[np.float64]]] = {}

    @classmethod
    def from_dir(
        cls,
        pack_dir: str | Path,
        *,
        verify_sha256: bool = False,
        allow_non_commercial: bool = False,
        id_bridge: IdBridge | None = None,
    ) -> LoadedPack:
        """Load and validate a Pack v2 (or frozen v0.1 compat) directory from disk."""
        resolved_dir = Path(pack_dir)
        if not resolved_dir.is_dir():
            raise PackNotAvailableError(f"Pack directory does not exist: {resolved_dir}")

        from phenocel.packs.v01_compat import is_v01_index_dir, load_v01_as_pack

        if is_v01_index_dir(resolved_dir):
            return load_v01_as_pack(
                resolved_dir,
                allow_non_commercial=allow_non_commercial,
                verify_sha256=verify_sha256,
                id_bridge=id_bridge,
            )

        manifest_path = resolved_dir / "manifest.json"
        if not manifest_path.is_file():
            raise PackNotAvailableError(f"Missing manifest.json in pack directory {resolved_dir}")

        manifest = load_manifest_json(manifest_path)
        if manifest.license_tier == "academic_nc" and not allow_non_commercial:
            raise PackLicenseError(
                f"Pack '{manifest.pack_id}/{manifest.version}' carries license_tier='academic_nc' "
                f"({manifest.upstream_license}). Pass allow_non_commercial=True explicitly to load."
            )

        mismatches = collect_pack_mismatches(resolved_dir, manifest, full_sha256=verify_sha256)
        if mismatches:
            raise PackIntegrityError(
                f"Pack '{manifest.pack_id}/{manifest.version}' failed integrity verification: "
                f"{'; '.join(mismatches[:5])}"
            )

        m = manifest.n_perturbations
        g = manifest.n_genes

        gene_meta_path = resolve_artifact_path(resolved_dir, "gene_metadata.parquet")
        meta_path = resolve_artifact_path(resolved_dir, "metadata.parquet")
        basal_path = resolve_artifact_path(resolved_dir, "basal_expr.npz")
        gene_de_path = resolve_artifact_path(resolved_dir, CANONICAL_LAYER_FILES["gene_de"])
        null_path = resolve_artifact_path(resolved_dir, "null_distributions.npz")

        opened_mmaps: list[Any] = []
        try:
            gene_metadata, gene_meta_bytes = _load_gene_metadata(gene_meta_path, g)
            metadata, meta_bytes = _load_perturbation_metadata(meta_path, m)
            basal_expr = _load_basal_expr(basal_path, g)
            available_null_files, quantile_grid, background_n = _load_null_header(null_path, m)

            expected_dtype = np.float16 if manifest.gene_de_dtype == "float16" else np.float32
            raw_gene_de = np.load(gene_de_path, mmap_mode="r", allow_pickle=False)
            opened_mmaps.append(raw_gene_de)
            if (
                raw_gene_de.ndim != 2
                or raw_gene_de.shape != (m, g)
                or raw_gene_de.dtype != expected_dtype
            ):
                raise PackIntegrityError(
                    f"layers/gene_de.npy shape/dtype ({raw_gene_de.shape}, {raw_gene_de.dtype}) "
                    f"!= expected (({m}, {g}), {expected_dtype.__name__})"
                )
            gene_de = cast(NDArray[np.float16] | NDArray[np.float32], raw_gene_de)

            cell_line_stats: CellLineStatsLayer | None = None
            cell_line_stats_bytes = 0
            if "cell_line_stats" in manifest.layers_available:
                cl_path = resolve_artifact_path(
                    resolved_dir, CANONICAL_LAYER_FILES["cell_line_stats"]
                )
                cell_line_stats, cell_line_stats_bytes = _load_cell_line_stats(cl_path, m, g)

            pathway_activity: PathwayActivityLayer | None = None
            pathway_mmap_bytes = 0
            if "pathway_activity" in manifest.layers_available:
                pw_path = resolve_artifact_path(
                    resolved_dir, CANONICAL_LAYER_FILES["pathway_activity"]
                )
                raw_pw = np.load(pw_path, mmap_mode="r", allow_pickle=False)
                opened_mmaps.append(raw_pw)
                pw_meta_raw = manifest.extra_metadata.get("pathway_activity", {})
                if not isinstance(pw_meta_raw, Mapping):
                    raise PackIntegrityError(
                        "manifest.extra_metadata['pathway_activity'] must be a mapping"
                    )
                raw_pw_ids = pw_meta_raw.get("pathway_ids")
                if not isinstance(raw_pw_ids, list) or not raw_pw_ids:
                    raise PackIntegrityError(
                        "manifest.extra_metadata['pathway_activity']['pathway_ids'] must be a "
                        "non-empty list"
                    )
                pw_ids = tuple(str(pid).strip() for pid in raw_pw_ids)
                if any(not pid for pid in pw_ids) or len(set(pw_ids)) != len(pw_ids):
                    raise PackIntegrityError("pathway_ids must contain non-blank unique strings")
                if (
                    raw_pw.ndim != 2
                    or raw_pw.shape != (m, len(pw_ids))
                    or raw_pw.dtype != np.float16
                ):
                    raise PackIntegrityError(
                        f"layers/pathway_activity.npy shape/dtype ({raw_pw.shape}, {raw_pw.dtype}) "
                        f"!= expected (({m}, {len(pw_ids)}), float16)"
                    )
                if bool(np.any(np.isinf(raw_pw))):
                    raise PackIntegrityError("layers/pathway_activity.npy contains +/-inf values")
                pw_extra = {k: v for k, v in pw_meta_raw.items() if k != "pathway_ids"}
                pathway_activity = PathwayActivityLayer(
                    pathway_ids=pw_ids,
                    scores=cast(NDArray[np.float16], raw_pw),
                    metadata=MappingProxyType(pw_extra),
                )
                pathway_mmap_bytes = int(pw_path.stat().st_size)

            viability: ViabilityLayer | None = None
            viability_bytes = 0
            if "phenotype_viability" in manifest.layers_available:
                viab_path = resolve_artifact_path(
                    resolved_dir, CANONICAL_LAYER_FILES["phenotype_viability"]
                )
                viability, viability_bytes = _load_viability_layer(viab_path, m)

            stage1_csc: sparse.csc_matrix | None = None
            if "stage1_ranks" in manifest.layers_available:
                s1_path = resolve_artifact_path(
                    resolved_dir, CANONICAL_LAYER_FILES["stage1_ranks"]
                )
                stage1_csc = _load_stage1_csc(s1_path, m, g)

            manifest_bytes = int(manifest_path.stat().st_size)
            disk_total_bytes = manifest_bytes + sum(manifest.file_sizes_bytes.values())
            manifest_digest = sha256_file(manifest_path)

            return cls(
                pack_dir=resolved_dir,
                pack_id=manifest.pack_id,
                version=manifest.version,
                format_version="2.0",
                evidence_tier=manifest.evidence_tier,
                license_tier=manifest.license_tier,
                upstream_license=manifest.upstream_license,
                attribution=manifest.attribution,
                cell_lines=tuple(manifest.cell_lines),
                doses_um=tuple(manifest.doses_um),
                layers_available=tuple(manifest.layers_available),
                manifest=manifest,
                raw_manifest=manifest.model_dump(mode="json"),
                gene_metadata=gene_metadata,
                metadata=metadata,
                basal_expr=basal_expr,
                gene_de=gene_de,
                null_path=null_path,
                available_null_files=available_null_files,
                quantile_grid=quantile_grid,
                background_n=background_n,
                cell_line_stats=cell_line_stats,
                pathway_activity=pathway_activity,
                viability=viability,
                stage1_csc=stage1_csc,
                gene_metadata_bytes=gene_meta_bytes,
                metadata_bytes=meta_bytes,
                manifest_bytes=manifest_bytes,
                gene_de_mmap_file_bytes=int(gene_de_path.stat().st_size),
                pathway_mmap_file_bytes=pathway_mmap_bytes,
                cell_line_stats_bytes=cell_line_stats_bytes,
                viability_bytes=viability_bytes,
                disk_total_bytes=disk_total_bytes,
                manifest_sha256=manifest_digest,
            )
        except Exception:
            for arr in opened_mmaps:
                _close_memmap(arr)
            raise

    def _ensure_open(self) -> None:
        if self._closed:
            raise PackError(f"LoadedPack '{self._pack_id}/{self._version}' is closed")

    @property
    def pack_dir(self) -> Path:
        return self._pack_dir

    @property
    def pack_id(self) -> str:
        return self._pack_id

    @property
    def version(self) -> str:
        return self._version

    @property
    def format_version(self) -> PackFormatVersion:
        return self._format_version

    @property
    def evidence_tier(self) -> EvidenceTier:
        return self._evidence_tier

    @property
    def license_tier(self) -> LicenseTier:
        return self._license_tier

    @property
    def upstream_license(self) -> str:
        return self._upstream_license

    @property
    def attribution(self) -> str:
        return self._attribution

    @property
    def cell_lines(self) -> tuple[str, ...]:
        return self._cell_lines

    @property
    def doses_um(self) -> tuple[float, ...]:
        return self._doses_um

    @property
    def layers_available(self) -> tuple[str, ...]:
        return self._layers_available

    @property
    def manifest(self) -> PackManifest | None:
        return self._manifest

    @property
    def raw_manifest(self) -> Mapping[str, Any]:
        return self._raw_manifest

    @property
    def n_perturbations(self) -> int:
        return len(self._metadata)

    @property
    def n_genes(self) -> int:
        return len(self._gene_metadata)

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def gene_metadata(self) -> GeneMetadataTable:
        self._ensure_open()
        return self._gene_metadata

    @property
    def metadata(self) -> PackPerturbationMetadata:
        self._ensure_open()
        return self._metadata

    @property
    def basal_expr(self) -> BasalExprData:
        self._ensure_open()
        return self._basal_expr

    @property
    def gene_de(self) -> NDArray[np.float16] | NDArray[np.float32]:
        self._ensure_open()
        assert self._gene_de is not None
        return self._gene_de

    @property
    def cell_line_stats(self) -> CellLineStatsLayer | None:
        self._ensure_open()
        return self._cell_line_stats

    @property
    def pathway_activity(self) -> PathwayActivityLayer | None:
        self._ensure_open()
        return self._pathway_activity

    @property
    def viability(self) -> ViabilityLayer | None:
        self._ensure_open()
        return self._viability

    @property
    def stage1_csc(self) -> sparse.csc_matrix | None:
        self._ensure_open()
        return self._stage1_csc

    @property
    def quantile_grid(self) -> NDArray[np.float64]:
        self._ensure_open()
        return self._quantile_grid

    @property
    def background_n(self) -> int:
        self._ensure_open()
        return self._background_n

    def to_summary(self) -> PackSummary:
        """Build a Pydantic ``PackSummary`` describing this loaded pack."""
        return PackSummary(
            pack_id=self._pack_id,
            version=self._version,
            evidence_tier=self._evidence_tier,
            license_tier=self._license_tier,
            upstream_license=self._upstream_license,
            attribution=self._attribution,
            n_perturbations=self.n_perturbations,
            n_genes=self.n_genes,
            cell_lines=list(self._cell_lines),
            doses_um=list(self._doses_um),
            layers_available=list(self._layers_available),
            installed_locally=True,
            disk_mb=round(self._disk_total_bytes / (1024.0 * 1024.0), 4),
            manifest_sha256=self._manifest_sha256,
        )

    def gene_de_row(self, row_idx: int) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Return ``(values_f32, measured_mask)`` for perturbation ``row_idx`` (preserves NaN)."""
        self._ensure_open()
        idx = _validate_row_idx(row_idx, self.n_perturbations)
        assert self._gene_de is not None
        vals = np.array(self._gene_de[idx], dtype=np.float32, copy=True)
        mask = np.isfinite(vals)
        if not bool(np.all(mask)):
            vals[~mask] = np.nan
        vals.flags.writeable = False
        mask.flags.writeable = False
        return vals, mask

    def gene_de_column(self, gene_symbol: str) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Return ``(values_f32, measured_mask)`` across perturbations for ``gene_symbol``."""
        self._ensure_open()
        col_idx = self._gene_col_or_none(gene_symbol)
        if col_idx is None:
            raise PackCoverageError(
                f"Gene {gene_symbol!r} is not present in pack '{self._pack_id}/{self._version}'"
            )
        assert self._gene_de is not None
        vals = np.array(self._gene_de[:, col_idx], dtype=np.float32, copy=True)
        mask = np.isfinite(vals)
        if not bool(np.all(mask)):
            vals[~mask] = np.nan
        vals.flags.writeable = False
        mask.flags.writeable = False
        return vals, mask

    def _gene_col_or_none(self, gene_symbol: str) -> int | None:
        cleaned = gene_symbol.strip()
        if not cleaned:
            return None
        col = self._gene_metadata.gene_to_col.get(cleaned)
        if col is not None:
            return col
        return self._gene_upper_to_col.get(cleaned.upper())

    def gene_basal(
        self, gene_symbol: str
    ) -> tuple[MeasurementStatus, float | None, float | None]:
        """Return ``(basal_status, basal_mean, basal_expressed_frac)`` under Tara semantics."""
        self._ensure_open()
        col_idx = self._gene_col_or_none(gene_symbol)
        if col_idx is None:
            return ("not_measured", None, None)
        return self._basal_expr.gene_basal_by_col(col_idx)

    def viability_for_row(
        self, row_idx: int
    ) -> tuple[MeasurementStatus, ViabilityExperimentalSource | None, float | None, float | None]:
        """Return experimental viability tuple for ``row_idx`` (``not_measured`` if absent)."""
        self._ensure_open()
        idx = _validate_row_idx(row_idx, self.n_perturbations)
        if self._viability is None:
            return ("not_measured", None, None, None)
        return self._viability.for_row(idx)

    def cell_line_coverage(self, row_idx: int) -> tuple[int, tuple[str, ...]]:
        """Return ``(n_lines_measured, measured_line_names)`` for perturbation ``row_idx``."""
        self._ensure_open()
        idx = _validate_row_idx(row_idx, self.n_perturbations)
        if self._cell_line_stats is not None:
            return (
                self._cell_line_stats.n_lines_measured_for_row(idx),
                self._cell_line_stats.measured_lines_for_row(idx),
            )
        return (int(self._metadata.n_lines_measured[idx]), ())

    def require_cell_line(self, cell_line: str) -> None:
        """Enforce explicit cell-line coverage (raises ``PackCoverageError``, never substitutes)."""
        self._ensure_open()
        cleaned = cell_line.strip()
        if cleaned not in self._cell_lines:
            raise PackCoverageError(
                f"Cell line {cell_line!r} is not covered by pack "
                f"'{self._pack_id}/{self._version}'. Available cell_lines: {list(self._cell_lines)}"
            )

    def require_dose(self, dose_um: float, *, rtol: float = 1e-6) -> None:
        """Enforce explicit dose coverage (raises ``PackCoverageError``, never substitutes)."""
        self._ensure_open()
        if isinstance(dose_um, bool) or not math.isfinite(float(dose_um)) or float(dose_um) <= 0.0:
            raise PackCoverageError(f"Requested dose_um must be positive finite (got {dose_um!r})")
        target = float(dose_um)
        if not any(math.isclose(target, d, rel_tol=rtol, abs_tol=0.0) for d in self._doses_um):
            raise PackCoverageError(
                f"Dose {target} uM is not covered by pack '{self._pack_id}/{self._version}'. "
                f"Available doses_um: {list(self._doses_um)}"
            )

    def require_layer(self, layer_name: str) -> None:
        """Enforce explicit layer presence (raises ``PackCoverageError``, never substitutes)."""
        self._ensure_open()
        cleaned = layer_name.strip()
        if cleaned not in self._layers_available:
            raise PackCoverageError(
                f"Layer {layer_name!r} is not available in pack "
                f"'{self._pack_id}/{self._version}'. "
                f"Available layers: {list(self._layers_available)}"
            )

    def row_of(self, perturbation_id: str) -> int:
        """Return contiguous row index ``0..M-1`` for an exact ``perturbation_id``."""
        self._ensure_open()
        cleaned = perturbation_id.strip()
        if cleaned not in self._pid_exact:
            raise KeyError(
                f"perturbation_id {perturbation_id!r} not found in pack "
                f"'{self._pack_id}/{self._version}'"
            )
        return self._pid_exact[cleaned]

    def stage1_row(self, row_idx: int) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Return read-only ``(cols, vals)`` for Stage 1 row ``row_idx`` if layer is present."""
        self._ensure_open()
        if self._stage1_csc is None:
            raise PackCoverageError(
                f"Layer 'stage1_ranks' is not available in pack '{self._pack_id}/{self._version}'"
            )
        idx = _validate_row_idx(row_idx, self.n_perturbations)
        cached = self._stage1_row_cache.get(idx)
        if cached is not None:
            return cached

        hit_pos = np.flatnonzero(self._stage1_csc.indices == idx)
        if hit_pos.size == 0:
            cols = np.empty(0, dtype=np.int64)
            vals = np.empty(0, dtype=np.float64)
        else:
            cols = (
                np.searchsorted(self._stage1_csc.indptr, hit_pos, side="right") - 1
            ).astype(np.int64, copy=False)
            vals = self._stage1_csc.data[hit_pos].astype(np.float64, copy=True)
            nz = vals != 0.0
            if not bool(np.all(nz)):
                cols = cols[nz]
                vals = vals[nz]
        cols.flags.writeable = False
        vals.flags.writeable = False
        entry = (cols, vals)
        self._stage1_row_cache[idx] = entry
        return entry

    def null_quantiles(self, metric_key: str) -> NDArray[np.float32]:
        """Lazily load and memoize the ``(M, Q)`` ``float32`` null quantile matrix."""
        self._ensure_open()
        cached = self._null_q_cache.get(metric_key)
        if cached is not None:
            return cached

        arr_key = f"q_{metric_key}"
        if arr_key not in self._available_null_files:
            raise KeyError(f"Null quantile array {arr_key!r} not found in {self._null_path}")
        with np.load(self._null_path, allow_pickle=False) as zf:
            arr = np.array(zf[arr_key], dtype=np.float32, copy=True)

        expected_shape = (self.n_perturbations, int(self._quantile_grid.size))
        if arr.shape != expected_shape or not bool(np.all(np.isfinite(arr))):
            raise PackIntegrityError(
                f"Null array {arr_key!r} has invalid shape {arr.shape} or non-finite values "
                f"(expected {expected_shape})"
            )
        arr.flags.writeable = False
        self._null_q_cache[metric_key] = arr
        return arr

    def null_promiscuity(self, metric_key: str) -> NDArray[np.float32]:
        """Lazily load and memoize the ``(M,)`` ``float32`` promiscuity vector."""
        self._ensure_open()
        cached = self._null_prom_cache.get(metric_key)
        if cached is not None:
            return cached

        arr_key = f"promiscuity_{metric_key}"
        if arr_key not in self._available_null_files:
            raise KeyError(f"Null promiscuity array {arr_key!r} not found in {self._null_path}")
        with np.load(self._null_path, allow_pickle=False) as zf:
            arr = np.array(zf[arr_key], dtype=np.float32, copy=True)

        expected_shape = (self.n_perturbations,)
        if (
            arr.shape != expected_shape
            or not bool(np.all(np.isfinite(arr)))
            or bool(np.any((arr < np.float32(0.0)) | (arr > np.float32(1.0))))
        ):
            raise PackIntegrityError(
                f"Null array {arr_key!r} has invalid shape {arr.shape}, non-finite values, "
                f"or entries outside [0, 1] (expected {expected_shape})"
            )
        arr.flags.writeable = False
        self._null_prom_cache[metric_key] = arr
        return arr

    def null_theta95(self, metric_key: str) -> float:
        """Lazily load and memoize the scalar 95th-percentile threshold ``theta95``."""
        self._ensure_open()
        cached = self._null_theta95_cache.get(metric_key)
        if cached is not None:
            return cached

        arr_key = f"theta95_{metric_key}"
        if arr_key not in self._available_null_files:
            raise KeyError(f"Null theta95 scalar {arr_key!r} not found in {self._null_path}")
        with np.load(self._null_path, allow_pickle=False) as zf:
            val = float(np.asarray(zf[arr_key]).item())

        if not math.isfinite(val):
            raise PackIntegrityError(f"Null scalar {arr_key!r} is non-finite: {val!r}")
        self._null_theta95_cache[metric_key] = val
        return val

    def memory_footprint_bytes(self) -> dict[str, int]:
        """Return exact byte accounting for in-memory buffers vs read-only ``mmap`` files."""
        basal_bytes = (
            int(self._basal_expr.basal_mean.nbytes)
            + int(self._basal_expr.basal_expressed_frac.nbytes)
            + int(self._basal_expr.basal_measured_mask.nbytes)
        )
        stage1_bytes = 0
        if self._stage1_csc is not None:
            stage1_bytes = (
                int(self._stage1_csc.data.nbytes)
                + int(self._stage1_csc.indices.nbytes)
                + int(self._stage1_csc.indptr.nbytes)
            )
        null_loaded_bytes = (
            int(self._quantile_grid.nbytes)
            + sum(int(arr.nbytes) for arr in self._null_q_cache.values())
            + sum(int(arr.nbytes) for arr in self._null_prom_cache.values())
        )
        stage1_row_cache_bytes = sum(
            int(cols.nbytes) + int(vals.nbytes)
            for cols, vals in self._stage1_row_cache.values()
        )
        in_memory_total = (
            self._gene_metadata_bytes
            + self._metadata_bytes
            + basal_bytes
            + self._cell_line_stats_bytes
            + self._viability_bytes
            + stage1_bytes
            + null_loaded_bytes
            + stage1_row_cache_bytes
            + self._manifest_bytes
        )
        return {
            "gene_metadata_bytes": self._gene_metadata_bytes,
            "metadata_bytes": self._metadata_bytes,
            "basal_expr_bytes": basal_bytes,
            "cell_line_stats_bytes": self._cell_line_stats_bytes,
            "viability_bytes": self._viability_bytes,
            "stage1_csc_bytes": stage1_bytes,
            "null_loaded_bytes": null_loaded_bytes,
            "stage1_row_cache_bytes": stage1_row_cache_bytes,
            "manifest_bytes": self._manifest_bytes,
            "in_memory_total_bytes": in_memory_total,
            "gene_de_mmap_file_bytes": self._gene_de_mmap_file_bytes,
            "pathway_mmap_file_bytes": self._pathway_mmap_file_bytes,
        }

    def close(self) -> None:
        """Close all ``mmap`` file handles idempotently and clear transient caches."""
        if self._closed:
            return
        gene_de = self._gene_de
        self._gene_de = None
        _close_memmap(gene_de)

        pw = self._pathway_activity
        self._pathway_activity = None
        if pw is not None:
            _close_memmap(pw.scores)

        self._stage1_csc = None
        self._null_q_cache.clear()
        self._null_prom_cache.clear()
        self._null_theta95_cache.clear()
        self._stage1_row_cache.clear()
        self._closed = True

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


@runtime_checkable
class PackRegistryProtocol(Protocol):
    """Structural protocol for resolving a ``(pack_id, version)`` to a local directory."""

    def ensure_local(
        self,
        pack_id: str,
        *,
        version: str | None = None,
        allow_non_commercial: bool = False,
        verify_sha256: bool = False,
    ) -> Path: ...


class PackStore:
    """Thread-safe bounded LRU cache of ``LoadedPack`` handles with automatic mmap closure."""

    def __init__(
        self,
        *,
        registry: PackRegistryProtocol | None = None,
        max_entries: int = 4,
        max_memory_mb: float | None = 512.0,
    ) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be an int >= 1 (got {max_entries!r})")
        if max_memory_mb is not None and (
            isinstance(max_memory_mb, bool)
            or not math.isfinite(float(max_memory_mb))
            or float(max_memory_mb) <= 0.0
        ):
            raise ValueError(
                f"max_memory_mb must be None or a positive finite float (got {max_memory_mb!r})"
            )

        self._registry: PackRegistryProtocol | None = registry
        self._max_entries: int = max_entries
        self._max_memory_bytes: int | None = (
            int(float(max_memory_mb) * 1024.0 * 1024.0) if max_memory_mb is not None else None
        )
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, str], LoadedPack] = OrderedDict()
        self._dir_to_key: dict[Path, tuple[str, str]] = {}

    def _get_registry(self) -> PackRegistryProtocol:
        if self._registry is None:
            reg_mod = importlib.import_module("phenocel.packs.registry")
            reg_cls = reg_mod.PackRegistry
            self._registry = cast(PackRegistryProtocol, reg_cls())
        return self._registry

    def _cached_memory_bytes_unlocked(self) -> int:
        return sum(
            pack.memory_footprint_bytes()["in_memory_total_bytes"]
            for pack in self._cache.values()
        )

    def _drop_dir_mappings_for_key(self, key: tuple[str, str]) -> None:
        stale_dirs = [p for p, k in self._dir_to_key.items() if k == key]
        for p in stale_dirs:
            del self._dir_to_key[p]

    def _evict_if_needed_unlocked(self, keep_key: tuple[str, str]) -> None:
        while len(self._cache) > self._max_entries:
            oldest_key = next(iter(self._cache))
            if oldest_key == keep_key:
                break
            old_pack = self._cache.pop(oldest_key)
            self._drop_dir_mappings_for_key(oldest_key)
            old_pack.close()

        if self._max_memory_bytes is not None:
            while (
                len(self._cache) > 1
                and self._cached_memory_bytes_unlocked() > self._max_memory_bytes
            ):
                oldest_key = next(iter(self._cache))
                if oldest_key == keep_key:
                    break
                old_pack = self._cache.pop(oldest_key)
                self._drop_dir_mappings_for_key(oldest_key)
                old_pack.close()

    def open_dir(
        self,
        pack_dir: str | Path,
        *,
        verify_sha256: bool = False,
        allow_non_commercial: bool = False,
    ) -> LoadedPack:
        """Open a local pack directory (Pack v2 or v0.1 compat) via bounded LRU cache."""
        resolved = Path(pack_dir).resolve()
        with self._lock:
            existing_key = self._dir_to_key.get(resolved)
            if existing_key is not None:
                cached = self._cache.get(existing_key)
                if cached is not None and not cached.is_closed:
                    if cached.license_tier == "academic_nc" and not allow_non_commercial:
                        raise PackLicenseError(
                            f"Cached pack '{cached.pack_id}/{cached.version}' has "
                            "license_tier='academic_nc'. Pass allow_non_commercial=True explicitly."
                        )
                    if verify_sha256:
                        if cached.format_version == "2.0":
                            report = verify_pack_integrity(resolved, full_sha256=True)
                            if not report.ok:
                                raise PackIntegrityError(
                                    f"Cached pack '{cached.pack_id}/{cached.version}' failed "
                                    f"SHA-256 verification: {'; '.join(report.mismatches[:5])}"
                                )
                        else:
                            from phenocel.packs.v01_compat import verify_v01_sha256

                            verify_v01_sha256(resolved, cached.raw_manifest)
                    self._cache.move_to_end(existing_key)
                    return cached
                # Clean stale closed entry if caller manually closed it.
                if existing_key in self._cache:
                    del self._cache[existing_key]
                self._drop_dir_mappings_for_key(existing_key)

            pack = LoadedPack.from_dir(
                resolved,
                verify_sha256=verify_sha256,
                allow_non_commercial=allow_non_commercial,
            )
            key = (pack.pack_id, pack.version)
            prev = self._cache.pop(key, None)
            if prev is not None and prev is not pack:
                self._drop_dir_mappings_for_key(key)
                prev.close()

            self._cache[key] = pack
            self._cache.move_to_end(key)
            self._dir_to_key[resolved] = key
            self._evict_if_needed_unlocked(keep_key=key)
            return pack

    def load(
        self,
        pack_id: str,
        *,
        version: str | None = None,
        allow_non_commercial: bool = False,
        verify_sha256: bool = False,
    ) -> LoadedPack:
        """Ensure ``(pack_id, version)`` is available via registry and open it via LRU cache."""
        reg = self._get_registry()
        pack_dir = reg.ensure_local(
            pack_id,
            version=version,
            allow_non_commercial=allow_non_commercial,
            verify_sha256=verify_sha256,
        )
        # ensure_local already verified SHA-256 when requested; avoid double-hashing.
        return self.open_dir(
            pack_dir,
            verify_sha256=False,
            allow_non_commercial=allow_non_commercial,
        )

    def evict(self, pack_id: str, version: str) -> bool:
        """Evict and immediately close ``(pack_id, version)`` if present in cache."""
        key = (pack_id, version)
        with self._lock:
            pack = self._cache.pop(key, None)
            self._drop_dir_mappings_for_key(key)
            if pack is None:
                return False
            pack.close()
            return True

    def close_all(self) -> None:
        """Evict and close all cached packs immediately."""
        with self._lock:
            packs = list(self._cache.values())
            self._cache.clear()
            self._dir_to_key.clear()
            for pack in packs:
                pack.close()

    def cached_keys(self) -> tuple[tuple[str, str], ...]:
        """Return cached ``(pack_id, version)`` keys ordered from LRU to MRU."""
        with self._lock:
            return tuple(self._cache.keys())

    def cached_memory_bytes(self) -> int:
        """Return aggregate in-memory bytes of all currently cached packs."""
        with self._lock:
            return self._cached_memory_bytes_unlocked()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close_all()


__all__ = [
    "LoadedPack",
    "PackRegistryProtocol",
    "PackStore",
    "_close_memmap",
]
