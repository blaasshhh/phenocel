"""Read-only compatibility loader for frozen PhenoCel v0.1 index directories.

Reads frozen ``v0.1`` index directories (``tahoe_solid``, ``k562_aligned``) directly
from disk WITHOUT importing ``phenocel.index`` and WITHOUT ever mutating files in
the directory. Enforces ``allow_non_commercial=True`` (Broad Drug Repurposing Hub
20200324 ``academic_nc`` provenance) and strict Tara ``not_measured != 0.0``
semantics for basal expression and decoupled Szalai components.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from phenocel.ids.bridge import IdBridge, get_default_id_bridge
from phenocel.packs.manifest import (
    PackIntegrityError,
    PackLicenseError,
    PackNotAvailableError,
    sha256_file,
)
from phenocel.packs.store import (
    LoadedPack,
    _as_optional_str_tuple,
    _as_str_list_tuple,
    _close_memmap,
    _load_basal_expr,
    _load_null_header,
    _load_stage1_csc,
)
from phenocel.packs.types import (
    BasalExprData,
    GeneMetadataTable,
    PackPerturbationMetadata,
)
from phenocel.schemas import KinaseFamily, Modality

_V01_DATA_FILES: Final[tuple[str, ...]] = (
    "metadata.parquet",
    "stage1_ranks.npz",
    "stage2_lfc.npy",
    "null_distributions.npz",
)
_V01_REQUIRED_FILES: Final[tuple[str, ...]] = ("manifest.json", *_V01_DATA_FILES)
_VALID_MODALITIES: Final[frozenset[str]] = frozenset(
    {"small_molecule", "crispr_knockdown", "cytokine", "clinical", "combinatorial"}
)
_V01_UPSTREAM_LICENSE: Final[str] = (
    "Apache-2.0 (google/cellgemma-e4b) + "
    "Non-Commercial/RUO (Broad Drug Repurposing Hub 20200324)"
)
_V01_ATTRIBUTION: Final[str] = (
    "PhenoCel v0.1 frozen virtual-cell index "
    "(google/cellgemma-e4b + Broad Drug Repurposing Hub 20200324)"
)


def is_v01_index_dir(pack_dir: Path) -> bool:
    """Return ``True`` iff ``pack_dir`` contains a frozen v0.1 ``manifest.json``."""
    manifest_path = Path(pack_dir) / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(raw, dict):
        return False
    return (
        raw.get("schema_version") != "2.0"
        and "context_id" in raw
        and "index_version" in raw
    )


def verify_v01_sha256(pack_dir: Path, raw_manifest: Mapping[str, Any]) -> None:
    """Verify full SHA-256 digests of frozen v0.1 data artifacts against ``raw_manifest``."""
    sha_map = raw_manifest.get("sha256_map")
    if not isinstance(sha_map, Mapping):
        raise PackIntegrityError(f"v0.1 manifest.json in {pack_dir} lacks valid sha256_map")
    for fname in _V01_DATA_FILES:
        fpath = pack_dir / fname
        if not fpath.is_file():
            raise PackNotAvailableError(f"Missing required v0.1 artifact {fname!r} in {pack_dir}")
        expected_sha = sha_map.get(fname)
        actual_sha = sha256_file(fpath)
        if not isinstance(expected_sha, str) or actual_sha != expected_sha.strip().lower():
            raise PackIntegrityError(
                f"SHA-256 mismatch for v0.1 artifact {fname} in {pack_dir}: "
                f"expected {expected_sha!r}, got {actual_sha}"
            )


def _count_finite_per_row(
    stage2_lfc: NDArray[np.float16] | NDArray[np.float32],
    *,
    chunk_rows: int = 512,
) -> NDArray[np.int32]:
    """Compute exact per-row finite gene counts in bounded row chunks."""
    m = int(stage2_lfc.shape[0])
    counts = np.empty(m, dtype=np.int32)
    for start in range(0, m, chunk_rows):
        stop = min(start + chunk_rows, m)
        counts[start:stop] = np.sum(np.isfinite(stage2_lfc[start:stop]), axis=1, dtype=np.int32)
    counts.flags.writeable = False
    return counts


def _build_gene_metadata_from_vocab(
    gene_vocab: tuple[str, ...],
    id_bridge: IdBridge,
) -> tuple[GeneMetadataTable, int]:
    """Enrich a frozen v0.1 ``gene_vocab`` via offline ``IdBridge`` without renaming symbols."""
    g = len(gene_vocab)
    col_idx = np.arange(g, dtype=np.int32)
    col_idx.flags.writeable = False

    ensembl_ids: list[str | None] = []
    uniprot_lists: list[tuple[str, ...]] = []
    entrez_ids: list[int | None] = []
    alias_lists: list[tuple[str, ...]] = []
    kinase_families: list[KinaseFamily] = []

    for sym in gene_vocab:
        rec = id_bridge.get_by_symbol(sym)
        if rec is None:
            rec = id_bridge.resolve_record(
                sym,
                namespace="symbol",
                ambiguity_policy="prefer_protein_coding",
            )
        if rec is None:
            ensembl_ids.append(None)
            uniprot_lists.append(())
            entrez_ids.append(None)
            alias_lists.append(())
            kinase_families.append("non_kinase")
        else:
            merged_aliases = tuple(dict.fromkeys((*rec.prev_symbols, *rec.alias_symbols)))
            ensembl_ids.append(rec.ensembl_id)
            uniprot_lists.append(rec.uniprot_ids)
            entrez_ids.append(rec.entrez_id)
            alias_lists.append(merged_aliases)
            kinase_families.append(rec.kinase_family)

    table = GeneMetadataTable(
        col_idx=col_idx,
        hgnc_symbol=gene_vocab,
        ensembl_id=tuple(ensembl_ids),
        uniprot_ids=tuple(uniprot_lists),
        entrez_id=tuple(entrez_ids),
        aliases=tuple(alias_lists),
        kinase_family=tuple(kinase_families),
    )
    approx_bytes = int(col_idx.nbytes) + sum(len(s) for s in gene_vocab) * 4
    return table, approx_bytes


def _optional_float_col(
    table: pa.Table,
    col_name: str,
    n_rows: int,
) -> NDArray[np.float32]:
    if col_name not in table.column_names:
        arr = np.full(n_rows, np.nan, dtype=np.float32)
        arr.flags.writeable = False
        return arr
    raw = table[col_name].to_pylist()
    out = np.full(n_rows, np.nan, dtype=np.float32)
    for i, val in enumerate(raw):
        if val is None:
            continue
        fval = float(val)
        if not math.isfinite(fval):
            raise PackIntegrityError(
                f"v0.1 metadata.parquet column {col_name!r} row {i} has non-finite value {val!r}"
            )
        out[i] = np.float32(fval)
    out.flags.writeable = False
    return out


def _load_v01_metadata(
    meta_path: Path,
    *,
    expected_rows: int,
    n_genes_measured: NDArray[np.int32],
    cell_line_label: str,
) -> tuple[PackPerturbationMetadata, tuple[float, ...], int]:
    """Map frozen v0.1 ``metadata.parquet`` to Pack v2 ``PackPerturbationMetadata``."""
    try:
        table = pq.read_table(meta_path, use_threads=False)
    except Exception as exc:
        raise PackIntegrityError(
            f"Failed to read v0.1 metadata.parquet at {meta_path}: {exc}"
        ) from exc

    nbytes = int(table.nbytes)
    n_rows = int(table.num_rows)
    if n_rows != expected_rows:
        raise PackIntegrityError(
            f"v0.1 metadata.parquet row count {n_rows} != manifest n_perturbations {expected_rows}"
        )

    for req_col in ("row_index", "perturbation_id", "name", "modality"):
        if req_col not in table.column_names:
            raise PackIntegrityError(
                f"v0.1 metadata.parquet at {meta_path} missing required column {req_col!r}"
            )

    row_index = np.asarray(table["row_index"].to_numpy(zero_copy_only=False), dtype=np.int32).copy()
    if not np.array_equal(row_index, np.arange(n_rows, dtype=np.int32)):
        raise PackIntegrityError("v0.1 metadata.parquet row_index must be contiguous 0..M-1")
    row_index.flags.writeable = False

    perturbation_ids = tuple(str(v).strip() for v in table["perturbation_id"].to_pylist())
    if any(not pid for pid in perturbation_ids) or len(set(perturbation_ids)) != n_rows:
        raise PackIntegrityError(
            "v0.1 metadata.parquet contains blank or duplicate perturbation_id entries"
        )

    names = tuple(str(v).strip() for v in table["name"].to_pylist())
    if any(not nm for nm in names):
        raise PackIntegrityError("v0.1 metadata.parquet contains blank perturbation names")

    raw_mods = [str(v) for v in table["modality"].to_pylist()]
    bad_mods = [m for m in raw_mods if m not in _VALID_MODALITIES]
    if bad_mods:
        raise PackIntegrityError(f"v0.1 metadata.parquet has invalid modalities: {bad_mods[:5]}")
    modalities = cast(tuple[Modality, ...], tuple(raw_mods))

    # Handle concentration_um=None cleanly (e.g., CRISPRi rows in k562_aligned).
    doses_per_row: list[float | None] = []
    unique_doses: set[float] = set()
    if "concentration_um" in table.column_names:
        for idx, val in enumerate(table["concentration_um"].to_pylist()):
            if val is None:
                doses_per_row.append(None)
            else:
                fval = float(val)
                if not math.isfinite(fval) or fval <= 0.0:
                    raise PackIntegrityError(
                        f"v0.1 metadata.parquet row {idx} has invalid concentration_um={val!r}"
                    )
                doses_per_row.append(fval)
                unique_doses.add(fval)
    else:
        doses_per_row = [None] * n_rows

    def _opt_str(tbl: pa.Table, col: str) -> tuple[str | None, ...]:
        if col not in tbl.column_names:
            return (None,) * n_rows
        return _as_optional_str_tuple(tbl[col].to_pylist())

    def _opt_str_list(tbl: pa.Table, col: str) -> tuple[tuple[str, ...], ...]:
        if col not in tbl.column_names:
            return ((),) * n_rows
        return _as_str_list_tuple(tbl[col].to_pylist())

    promiscuity_score = _optional_float_col(table, "promiscuity_score", n_rows)
    # Never conflate v0.1 combined viability_stress_score with decoupled Szalai components.
    szalai_acute = _optional_float_col(table, "szalai_acute_stress_z", n_rows)
    szalai_prolif = _optional_float_col(table, "szalai_prolif_arrest_z", n_rows)

    if "l2_offtarget_norm" in table.column_names:
        l2_norm = _optional_float_col(table, "l2_offtarget_norm", n_rows)
    elif "stage2_l2_norm" in table.column_names:
        l2_norm = _optional_float_col(table, "stage2_l2_norm", n_rows)
    else:
        l2_norm = np.full(n_rows, np.nan, dtype=np.float32)
        l2_norm.flags.writeable = False

    n_lines_measured = np.ones(n_rows, dtype=np.int32)
    n_lines_measured.flags.writeable = False

    meta = PackPerturbationMetadata(
        row_index=row_index,
        perturbation_id=perturbation_ids,
        name=names,
        modality=modalities,
        dose_um=tuple(doses_per_row),
        cell_line_scope=(cell_line_label,) * n_rows,
        smiles_canonical=_opt_str(table, "smiles_canonical"),
        inchikey=_opt_str(table, "inchikey"),
        murcko_scaffold=_opt_str(table, "murcko_scaffold"),
        scaffold_cluster_id=_opt_str(table, "scaffold_cluster_id"),
        moa=_opt_str(table, "moa"),
        clinical_phase=_opt_str(table, "clinical_phase"),
        known_targets=_opt_str_list(table, "known_targets"),
        metadata_source=("broad_hub_20200324_nc",) * n_rows,
        n_genes_measured=n_genes_measured,
        n_lines_measured=n_lines_measured,
        promiscuity_score=promiscuity_score,
        szalai_acute_stress_z=szalai_acute,
        szalai_prolif_arrest_z=szalai_prolif,
        l2_offtarget_norm=l2_norm,
    )
    del table
    pa.default_memory_pool().release_unused()
    return meta, tuple(sorted(unique_doses)), nbytes


def load_v01_as_pack(
    pack_dir: str | Path,
    *,
    allow_non_commercial: bool = False,
    verify_sha256: bool = False,
    id_bridge: IdBridge | None = None,
) -> LoadedPack:
    """Load a frozen v0.1 index directory read-only as a ``LoadedPack`` (``1.0_compat``).

    Enforces ``allow_non_commercial=True`` because frozen v0.1 indices carry
    Broad Drug Repurposing Hub 20200324 ``academic_nc`` provenance.
    """
    if not allow_non_commercial:
        raise PackLicenseError(
            "Frozen v0.1 indices carry Non-Commercial/RUO metadata "
            "(Broad Drug Repurposing Hub 20200324, license_tier='academic_nc'). "
            "Pass allow_non_commercial=True explicitly to load them."
        )

    resolved_dir = Path(pack_dir)
    for fname in _V01_REQUIRED_FILES:
        if not (resolved_dir / fname).is_file():
            raise PackNotAvailableError(
                f"Missing required v0.1 index artifact {fname!r} in {resolved_dir}"
            )

    manifest_path = resolved_dir / "manifest.json"
    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PackIntegrityError(
            f"Failed to parse v0.1 manifest.json in {resolved_dir}: {exc}"
        ) from exc
    if not isinstance(raw_manifest, dict):
        raise PackIntegrityError(f"v0.1 manifest.json in {resolved_dir} must be a JSON object")

    context_id = str(raw_manifest.get("context_id", "")).strip()
    index_version = str(raw_manifest.get("index_version", "")).strip()
    if not context_id or not index_version:
        raise PackIntegrityError(
            f"v0.1 manifest.json in {resolved_dir} must define non-blank "
            "context_id and index_version"
        )

    sizes_map = raw_manifest.get("file_sizes_bytes")
    if not isinstance(sizes_map, Mapping):
        raise PackIntegrityError(
            f"v0.1 manifest.json in {resolved_dir} lacks valid file_sizes_bytes"
        )
    for fname in _V01_DATA_FILES:
        expected_size = sizes_map.get(fname)
        actual_size = int((resolved_dir / fname).stat().st_size)
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or actual_size != expected_size
        ):
            raise PackIntegrityError(
                f"Size mismatch for v0.1 artifact {fname} in {resolved_dir}: "
                f"expected {expected_size!r}, got {actual_size}"
            )

    if verify_sha256:
        verify_v01_sha256(resolved_dir, raw_manifest)

    raw_vocab = raw_manifest.get("gene_vocab")
    if not isinstance(raw_vocab, list) or not raw_vocab:
        raise PackIntegrityError(f"v0.1 manifest.json in {resolved_dir} lacks non-empty gene_vocab")
    gene_vocab = tuple(str(g).strip().upper() for g in raw_vocab)
    g = len(gene_vocab)
    if int(raw_manifest.get("n_genes", -1)) != g:
        raise PackIntegrityError(
            f"v0.1 manifest.json n_genes ({raw_manifest.get('n_genes')!r}) != len(gene_vocab) ({g})"
        )
    if any(not sym for sym in gene_vocab) or len(set(gene_vocab)) != g:
        raise PackIntegrityError("v0.1 manifest.json gene_vocab has blank or duplicate symbols")

    raw_m = raw_manifest.get("n_perturbations")
    if isinstance(raw_m, bool) or not isinstance(raw_m, int) or raw_m < 1:
        raise PackIntegrityError(
            f"v0.1 manifest.json must specify integer n_perturbations >= 1 (got {raw_m!r})"
        )
    m = raw_m

    raw_lineage = str(raw_manifest.get("cell_lineage", "")).strip()
    cell_line_label = raw_lineage if raw_lineage else context_id

    stage2_path = resolved_dir / "stage2_lfc.npy"
    stage1_path = resolved_dir / "stage1_ranks.npz"
    meta_path = resolved_dir / "metadata.parquet"
    null_path = resolved_dir / "null_distributions.npz"
    basal_path = resolved_dir / "basal_expr.npz"

    opened_mmaps: list[Any] = []
    try:
        raw_stage2 = np.load(stage2_path, mmap_mode="r", allow_pickle=False)
        opened_mmaps.append(raw_stage2)
        if (
            raw_stage2.ndim != 2
            or raw_stage2.shape != (m, g)
            or raw_stage2.dtype not in (np.float16, np.float32)
        ):
            raise PackIntegrityError(
                f"v0.1 stage2_lfc.npy shape/dtype ({raw_stage2.shape}, {raw_stage2.dtype}) "
                f"!= expected (({m}, {g}), float16|float32)"
            )
        stage2_lfc = cast(NDArray[np.float16] | NDArray[np.float32], raw_stage2)

        stage1_csc = _load_stage1_csc(stage1_path, m, g)
        n_genes_measured = _count_finite_per_row(stage2_lfc)
        metadata, doses_um, meta_bytes = _load_v01_metadata(
            meta_path,
            expected_rows=m,
            n_genes_measured=n_genes_measured,
            cell_line_label=cell_line_label,
        )

        bridge = id_bridge if id_bridge is not None else get_default_id_bridge()
        gene_metadata, gene_meta_bytes = _build_gene_metadata_from_vocab(gene_vocab, bridge)

        if basal_path.is_file():
            basal_expr = _load_basal_expr(basal_path, g)
        else:
            b_mean = np.full(g, np.nan, dtype=np.float16)
            b_frac = np.full(g, np.nan, dtype=np.float16)
            b_mask = np.zeros(g, dtype=np.bool_)
            b_mean.flags.writeable = False
            b_frac.flags.writeable = False
            b_mask.flags.writeable = False
            basal_expr = BasalExprData(
                basal_mean=b_mean,
                basal_expressed_frac=b_frac,
                basal_measured_mask=b_mask,
            )

        available_null_files, quantile_grid, background_n = _load_null_header(null_path, m)
        manifest_bytes = int(manifest_path.stat().st_size)
        disk_total_bytes = manifest_bytes + sum(
            int((resolved_dir / fname).stat().st_size) for fname in _V01_DATA_FILES
        )
        if basal_path.is_file():
            disk_total_bytes += int(basal_path.stat().st_size)

        return LoadedPack(
            pack_dir=resolved_dir,
            pack_id=context_id,
            version=index_version,
            format_version="1.0_compat",
            evidence_tier="virtual_cell_gpu",
            license_tier="academic_nc",
            upstream_license=_V01_UPSTREAM_LICENSE,
            attribution=_V01_ATTRIBUTION,
            cell_lines=(cell_line_label,),
            doses_um=doses_um,
            layers_available=("gene_de", "stage1_ranks"),
            manifest=None,
            raw_manifest=raw_manifest,
            gene_metadata=gene_metadata,
            metadata=metadata,
            basal_expr=basal_expr,
            gene_de=stage2_lfc,
            null_path=null_path,
            available_null_files=available_null_files,
            quantile_grid=quantile_grid,
            background_n=background_n,
            cell_line_stats=None,
            pathway_activity=None,
            viability=None,
            stage1_csc=stage1_csc,
            gene_metadata_bytes=gene_meta_bytes,
            metadata_bytes=meta_bytes,
            manifest_bytes=manifest_bytes,
            gene_de_mmap_file_bytes=int(stage2_path.stat().st_size),
            pathway_mmap_file_bytes=0,
            cell_line_stats_bytes=0,
            viability_bytes=0,
            disk_total_bytes=disk_total_bytes,
            manifest_sha256=sha256_file(manifest_path),
        )
    except Exception:
        for arr in opened_mmaps:
            _close_memmap(arr)
        raise


__all__ = [
    "is_v01_index_dir",
    "load_v01_as_pack",
    "verify_v01_sha256",
]
