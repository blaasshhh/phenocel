"""In-memory context index loader and metadata store (Zero-Vector-DB, Zero-PyTorch).

Loads verified PhenoCel context artifacts (``manifest.json``, ``metadata.parquet``,
``stage1_ranks.npz``, ``stage2_lfc.npy`` via read-only ``mmap``, and lazy arrays
from ``null_distributions.npz``) while staying strictly within the <= 150 MiB RAM
budget and cleanly closing Windows memory-mapped file handles on ``close()``.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy.sparse``,
``pyarrow.parquet``, ``phenocel.schemas``, and ``phenocel.index.registry``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, Final, Self, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sparse
from numpy.typing import NDArray

from phenocel.index.registry import (
    INDEX_ARTIFACT_FILES,
    IndexIntegrityError,
    IndexNotAvailableError,
    IndexRegistry,
    sha256_file,
)
from phenocel.schemas import ContextId, DecoderName, Modality

_VALID_MODALITIES: Final[frozenset[str]] = frozenset(
    {"small_molecule", "crispr_knockdown", "cytokine", "clinical", "combinatorial"}
)
_VALID_DECODERS: Final[frozenset[str]] = frozenset(
    {
        "tahoe",
        "l1000",
        "emeraldbay",
        "sciplex",
        "hepg2",
        "jurkat",
        "k562",
        "rpe1",
        "norman",
        "vcc",
        "parse",
        "dong",
        "tisch",
    }
)
_REQUIRED_METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "row_index",
    "perturbation_id",
    "name",
    "modality",
    "concentration_um",
    "gene_target",
    "moa",
    "moa_list",
    "clinical_phase",
    "known_targets",
    "decoder_used",
    "benchmark_alias",
    "merged_synonyms",
    "inclusion_tier",
    "n_valid_repeats",
    "promiscuity_score",
    "viability_stress_score",
    "stress_genes_triggered",
    "stage2_l2_norm",
)


@dataclass(frozen=True)
class CandidateMetadata:
    """Columnar perturbation metadata materialized from ``metadata.parquet`` (zero pandas)."""

    perturbation_id: tuple[str, ...]
    name: tuple[str, ...]
    modality: tuple[Modality, ...]
    concentration_um: tuple[float | None, ...]
    gene_target: tuple[str | None, ...]
    moa: tuple[str | None, ...]
    moa_list: tuple[tuple[str, ...], ...]
    clinical_phase: tuple[str | None, ...]
    known_targets: tuple[tuple[str, ...], ...]
    decoder_used: tuple[DecoderName, ...]
    benchmark_alias: tuple[str | None, ...]
    merged_synonyms: tuple[tuple[str, ...], ...]
    inclusion_tier: tuple[str, ...]
    n_valid_repeats: NDArray[np.int32]
    promiscuity_score: NDArray[np.float32]
    viability_stress_score: NDArray[np.float32]
    stress_genes_triggered: tuple[tuple[str, ...], ...]
    stage2_l2_norm: NDArray[np.float32]

    def __len__(self) -> int:
        """Return total number of perturbations in the table."""
        return len(self.perturbation_id)


def _close_memmap(arr: Any) -> None:
    """Safely close the underlying mmap handle of a ``numpy.memmap`` if present."""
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


def _load_candidate_metadata(
    metadata_path: Path,
    expected_rows: int,
) -> tuple[CandidateMetadata, int]:
    """Read and validate ``metadata.parquet`` into ``CandidateMetadata`` using PyArrow."""
    try:
        table = pq.read_table(metadata_path, use_threads=False)
    except Exception as exc:
        raise IndexIntegrityError(
            f"Failed to read metadata.parquet at {metadata_path}: {exc}"
        ) from exc

    table_nbytes = int(table.nbytes)
    missing_cols = [c for c in _REQUIRED_METADATA_COLUMNS if c not in table.column_names]
    if missing_cols:
        raise IndexIntegrityError(
            f"metadata.parquet at {metadata_path} is missing required columns: {missing_cols}"
        )

    n_rows = int(table.num_rows)
    if n_rows != expected_rows:
        raise IndexIntegrityError(
            f"metadata.parquet row count {n_rows} != manifest n_perturbations {expected_rows}"
        )
    if n_rows < 2:
        raise IndexIntegrityError(
            f"Context metadata must contain at least 2 perturbations (got {n_rows})"
        )

    row_indices = table["row_index"].to_numpy(zero_copy_only=False)
    if not np.array_equal(row_indices, np.arange(n_rows, dtype=row_indices.dtype)):
        raise IndexIntegrityError("metadata.parquet row_index column must be contiguous 0..M-1")

    raw_pids = table["perturbation_id"].to_pylist()
    perturbation_ids = tuple(str(v).strip() for v in raw_pids)
    if any(not pid for pid in perturbation_ids) or len(set(perturbation_ids)) != n_rows:
        raise IndexIntegrityError(
            "metadata.parquet contains blank or duplicate perturbation_id entries"
        )

    raw_names = table["name"].to_pylist()
    names = tuple(str(v).strip() for v in raw_names)
    if any(not nm for nm in names):
        raise IndexIntegrityError("metadata.parquet contains blank perturbation names")

    raw_modalities = [str(v) for v in table["modality"].to_pylist()]
    bad_mods = [m for m in raw_modalities if m not in _VALID_MODALITIES]
    if bad_mods:
        raise IndexIntegrityError(f"metadata.parquet contains invalid modalities: {bad_mods[:5]}")
    modalities = cast(tuple[Modality, ...], tuple(raw_modalities))

    raw_decoders = [str(v) for v in table["decoder_used"].to_pylist()]
    bad_decs = [d for d in raw_decoders if d not in _VALID_DECODERS]
    if bad_decs:
        raise IndexIntegrityError(
            f"metadata.parquet contains invalid decoder_used values: {bad_decs[:5]}"
        )
    decoders = cast(tuple[DecoderName, ...], tuple(raw_decoders))

    raw_concs = table["concentration_um"].to_pylist()
    concs: list[float | None] = []
    for idx, val in enumerate(raw_concs):
        if val is None:
            concs.append(None)
        else:
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise IndexIntegrityError(
                    f"metadata.parquet row {idx} has invalid concentration_um={val!r}"
                )
            concs.append(fval)

    n_valid_repeats = np.asarray(
        table["n_valid_repeats"].to_numpy(zero_copy_only=False), dtype=np.int32
    ).copy()
    promiscuity_score = np.asarray(
        table["promiscuity_score"].to_numpy(zero_copy_only=False), dtype=np.float32
    ).copy()
    viability_stress_score = np.asarray(
        table["viability_stress_score"].to_numpy(zero_copy_only=False), dtype=np.float32
    ).copy()
    stage2_l2_norm = np.asarray(
        table["stage2_l2_norm"].to_numpy(zero_copy_only=False), dtype=np.float32
    ).copy()

    if not bool(np.all(np.isfinite(promiscuity_score))) or bool(
        np.any((promiscuity_score < np.float32(0.0)) | (promiscuity_score > np.float32(1.0)))
    ):
        raise IndexIntegrityError("metadata.parquet promiscuity_score must be finite and in [0, 1]")
    if not bool(np.all(np.isfinite(viability_stress_score))):
        raise IndexIntegrityError("metadata.parquet viability_stress_score contains NaN/Inf")
    if not bool(np.all(np.isfinite(stage2_l2_norm))) or bool(
        np.any(stage2_l2_norm < np.float32(0.0))
    ):
        raise IndexIntegrityError("metadata.parquet stage2_l2_norm must be finite and >= 0")

    n_valid_repeats.flags.writeable = False
    promiscuity_score.flags.writeable = False
    viability_stress_score.flags.writeable = False
    stage2_l2_norm.flags.writeable = False

    meta = CandidateMetadata(
        perturbation_id=perturbation_ids,
        name=names,
        modality=modalities,
        concentration_um=tuple(concs),
        gene_target=_as_optional_str_tuple(table["gene_target"].to_pylist()),
        moa=_as_optional_str_tuple(table["moa"].to_pylist()),
        moa_list=_as_str_list_tuple(table["moa_list"].to_pylist()),
        clinical_phase=_as_optional_str_tuple(table["clinical_phase"].to_pylist()),
        known_targets=_as_str_list_tuple(table["known_targets"].to_pylist()),
        decoder_used=decoders,
        benchmark_alias=_as_optional_str_tuple(table["benchmark_alias"].to_pylist()),
        merged_synonyms=_as_str_list_tuple(table["merged_synonyms"].to_pylist()),
        inclusion_tier=tuple(str(v) for v in table["inclusion_tier"].to_pylist()),
        n_valid_repeats=n_valid_repeats,
        promiscuity_score=promiscuity_score,
        viability_stress_score=viability_stress_score,
        stress_genes_triggered=_as_str_list_tuple(table["stress_genes_triggered"].to_pylist()),
        stage2_l2_norm=stage2_l2_norm,
    )
    del table
    pa.default_memory_pool().release_unused()
    return meta, table_nbytes


class ContextIndex:
    """In-memory view over a verified PhenoCel context index (``tahoe_solid`` / ``k562_aligned``).

    Satisfies the ``ScoringIndex`` structural protocol without importing ``phenocel.scoring``.
    Supports context-manager protocol (``with ContextIndex.from_dir(...) as idx:``) to guarantee
    prompt release of the read-only ``stage2_lfc.npy`` memory-map handle on Windows.
    """

    def __init__(
        self,
        *,
        context_id: ContextId,
        context_dir: Path,
        index_version: str,
        manifest: Mapping[str, Any],
        gene_vocab: tuple[str, ...],
        gene_to_col: Mapping[str, int],
        metadata: CandidateMetadata,
        stage1_csc: sparse.csc_matrix,
        stage2_lfc: NDArray[np.float16],
        null_path: Path,
        available_null_files: frozenset[str],
        quantile_grid: NDArray[np.float64],
        background_n: int,
        metadata_table_bytes: int,
        manifest_file_bytes: int,
        stage2_file_bytes: int,
    ) -> None:
        self._context_id: ContextId = context_id
        self._context_dir: Path = context_dir
        self._index_version: str = index_version
        self._manifest: Mapping[str, Any] = MappingProxyType(dict(manifest))
        self._gene_vocab: tuple[str, ...] = gene_vocab
        self._gene_to_col: Mapping[str, int] = MappingProxyType(dict(gene_to_col))
        self._metadata: CandidateMetadata = metadata
        self._stage1_csc: sparse.csc_matrix = stage1_csc
        self._stage2_lfc: NDArray[np.float16] | None = stage2_lfc
        self._null_path: Path = null_path
        self._available_null_files: frozenset[str] = available_null_files
        self._quantile_grid: NDArray[np.float64] = quantile_grid
        self._background_n: int = background_n
        self._metadata_table_bytes: int = metadata_table_bytes
        self._manifest_file_bytes: int = manifest_file_bytes
        self._stage2_file_bytes: int = stage2_file_bytes
        self._closed: bool = False

        # Lazy caches (A5: memoize stage1_row extractions and lazy null arrays).
        self._stage1_row_cache: dict[int, tuple[NDArray[np.int64], NDArray[np.float64]]] = {}
        self._null_q_cache: dict[str, NDArray[np.float32]] = {}
        self._null_prom_cache: dict[str, NDArray[np.float32]] = {}
        self._null_theta95_cache: dict[str, float] = {}

        # Fast lookup tables for perturbation_id, CRISPR gene_symbol, and tiered resolve().
        self._pid_exact: dict[str, int] = {}
        self._pid_lower: dict[str, list[int]] = {}
        self._name_or_target_lower: dict[str, list[int]] = {}
        self._alias_lower: dict[str, list[int]] = {}
        self._synonym_lower: dict[str, list[int]] = {}
        self._crispr_by_gene: dict[str, int] = {}

        def _add_unique(bucket: dict[str, list[int]], key: str, row_idx: int) -> None:
            rows = bucket.setdefault(key, [])
            if not rows or rows[-1] != row_idx:
                rows.append(row_idx)

        for row_idx in range(len(metadata)):
            pid = metadata.perturbation_id[row_idx]
            self._pid_exact[pid] = row_idx
            _add_unique(self._pid_lower, pid.lower(), row_idx)

            name_key = metadata.name[row_idx].strip().lower()
            if name_key:
                _add_unique(self._name_or_target_lower, name_key, row_idx)

            g_target = metadata.gene_target[row_idx]
            if g_target is not None and g_target.strip():
                _add_unique(self._name_or_target_lower, g_target.strip().lower(), row_idx)

            alias = metadata.benchmark_alias[row_idx]
            if alias is not None and alias.strip():
                _add_unique(self._alias_lower, alias.strip().lower(), row_idx)

            for syn in metadata.merged_synonyms[row_idx]:
                syn_key = syn.strip().lower()
                if syn_key:
                    _add_unique(self._synonym_lower, syn_key, row_idx)

            if metadata.modality[row_idx] == "crispr_knockdown":
                gene_key = (
                    g_target.strip().upper()
                    if (g_target is not None and g_target.strip())
                    else metadata.name[row_idx].strip().upper()
                )
                if gene_key:
                    self._crispr_by_gene[gene_key] = row_idx

    @classmethod
    def from_dir(
        cls,
        context_dir: str | Path,
        *,
        expected_context_id: ContextId | None = None,
        verify_sha256: bool = False,
    ) -> Self:
        """Load and validate a ``ContextIndex`` directly from a local context directory."""
        ctx_dir = Path(context_dir)
        for fname in INDEX_ARTIFACT_FILES:
            if not (ctx_dir / fname).is_file():
                raise IndexNotAvailableError(
                    f"Missing required index artifact {fname!r} in {ctx_dir}"
                )

        manifest_path = ctx_dir / "manifest.json"
        try:
            manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise IndexIntegrityError(
                f"Failed to parse manifest.json in {ctx_dir}: {exc}"
            ) from exc
        if not isinstance(manifest, dict):
            raise IndexIntegrityError(f"manifest.json in {ctx_dir} must be a JSON object")

        raw_ctx = manifest.get("context_id")
        if raw_ctx not in ("tahoe_solid", "k562_aligned"):
            raise IndexIntegrityError(
                f"Invalid context_id {raw_ctx!r} in {manifest_path}"
            )
        context_id: ContextId = cast(ContextId, raw_ctx)
        if expected_context_id is not None and context_id != expected_context_id:
            raise IndexIntegrityError(
                f"Context mismatch: directory {ctx_dir} has context_id={context_id!r}, "
                f"expected {expected_context_id!r}"
            )

        # Validate file sizes (and optionally full SHA-256 digests) against manifest.json.
        sizes_map = manifest.get("file_sizes_bytes")
        if not isinstance(sizes_map, Mapping):
            raise IndexIntegrityError(f"manifest.json in {ctx_dir} lacks valid file_sizes_bytes")
        data_files = (
            "metadata.parquet",
            "stage1_ranks.npz",
            "stage2_lfc.npy",
            "null_distributions.npz",
        )
        for fname in data_files:
            expected_size = sizes_map.get(fname)
            actual_size = int((ctx_dir / fname).stat().st_size)
            if (
                isinstance(expected_size, bool)
                or not isinstance(expected_size, int)
                or actual_size != expected_size
            ):
                raise IndexIntegrityError(
                    f"Size mismatch for {fname} in {ctx_dir}: "
                    f"expected {expected_size!r}, got {actual_size}"
                )

        if verify_sha256:
            sha_map = manifest.get("sha256_map")
            if not isinstance(sha_map, Mapping):
                raise IndexIntegrityError(f"manifest.json in {ctx_dir} lacks valid sha256_map")
            for fname in data_files:
                expected_sha = sha_map.get(fname)
                actual_sha = sha256_file(ctx_dir / fname)
                if not isinstance(expected_sha, str) or actual_sha != expected_sha.strip().lower():
                    raise IndexIntegrityError(
                        f"SHA-256 mismatch for {fname} in {ctx_dir}: "
                        f"expected {expected_sha!r}, got {actual_sha}"
                    )

        raw_vocab = manifest.get("gene_vocab")
        if not isinstance(raw_vocab, list) or not raw_vocab:
            raise IndexIntegrityError(f"manifest.json in {ctx_dir} lacks a non-empty gene_vocab")
        gene_vocab = tuple(str(g).strip().upper() for g in raw_vocab)
        g = len(gene_vocab)
        if int(manifest.get("n_genes", -1)) != g:
            raise IndexIntegrityError(
                f"manifest.json n_genes ({manifest.get('n_genes')!r}) != len(gene_vocab) ({g})"
            )
        gene_to_col: dict[str, int] = {}
        for col_idx, gene in enumerate(gene_vocab):
            if not gene or gene in gene_to_col:
                raise IndexIntegrityError(
                    f"manifest.json gene_vocab contains blank or duplicate symbol: {gene!r}"
                )
            gene_to_col[gene] = col_idx

        raw_m = manifest.get("n_perturbations")
        if isinstance(raw_m, bool) or not isinstance(raw_m, int) or raw_m < 2:
            raise IndexIntegrityError(
                f"manifest.json in {ctx_dir} must specify integer n_perturbations >= 2 "
                f"(got {raw_m!r})"
            )
        m = raw_m
        index_version = str(manifest.get("index_version", "")).strip()
        if not index_version:
            raise IndexIntegrityError(f"manifest.json in {ctx_dir} lacks index_version")

        metadata, metadata_table_bytes = _load_candidate_metadata(
            ctx_dir / "metadata.parquet", expected_rows=m
        )

        # Load Stage 1 CSR, convert ONCE to sorted CSC, and release CSR immediately.
        stage1_raw = sparse.load_npz(ctx_dir / "stage1_ranks.npz")
        if stage1_raw.shape != (m, g):
            raise IndexIntegrityError(
                f"stage1_ranks.npz shape {stage1_raw.shape} != expected ({m}, {g})"
            )
        if stage1_raw.nnz > 0 and not bool(np.all(np.isfinite(stage1_raw.data))):
            raise IndexIntegrityError("stage1_ranks.npz contains non-finite values")
        stage1_csc = stage1_raw.tocsc()
        del stage1_raw
        stage1_csc.sort_indices()

        # Open Stage 2 LFCs as read-only mmap without copying into private RAM.
        stage2_path = ctx_dir / "stage2_lfc.npy"
        stage2_lfc_raw = np.load(stage2_path, mmap_mode="r")
        if (
            stage2_lfc_raw.ndim != 2
            or stage2_lfc_raw.shape != (m, g)
            or stage2_lfc_raw.dtype != np.float16
        ):
            _close_memmap(stage2_lfc_raw)
            raise IndexIntegrityError(
                f"stage2_lfc.npy shape/dtype ({stage2_lfc_raw.shape}, {stage2_lfc_raw.dtype}) "
                f"!= expected (({m}, {g}), float16)"
            )
        stage2_lfc = cast(NDArray[np.float16], stage2_lfc_raw)

        # Read only lightweight null metadata inside a context manager (zero open handles).
        null_path = ctx_dir / "null_distributions.npz"
        try:
            with np.load(null_path) as zf:
                available_null_files = frozenset(zf.files)
                for req_key in ("quantile_grid", "background_n", "row_count"):
                    if req_key not in available_null_files:
                        raise IndexIntegrityError(
                            f"null_distributions.npz missing required array {req_key!r}"
                        )
                quantile_grid = np.array(zf["quantile_grid"], dtype=np.float64)
                background_n = int(np.asarray(zf["background_n"]).item())
                row_count = int(np.asarray(zf["row_count"]).item())
        except Exception as exc:
            _close_memmap(stage2_lfc)
            if isinstance(exc, IndexIntegrityError):
                raise
            raise IndexIntegrityError(
                f"Failed to read null_distributions.npz in {ctx_dir}: {exc}"
            ) from exc

        if row_count != m:
            _close_memmap(stage2_lfc)
            raise IndexIntegrityError(
                f"null_distributions.npz row_count ({row_count}) != metadata rows ({m})"
            )
        if (
            quantile_grid.ndim != 1
            or quantile_grid.size < 2
            or not bool(np.all(np.isfinite(quantile_grid)))
            or float(quantile_grid[0]) != 0.0
            or float(quantile_grid[-1]) != 1.0
            or not bool(np.all(np.diff(quantile_grid) > 0.0))
        ):
            _close_memmap(stage2_lfc)
            raise IndexIntegrityError(
                "null_distributions.npz quantile_grid must be finite, strictly increasing, "
                "and span [0.0, 1.0]"
            )
        quantile_grid.flags.writeable = False

        return cls(
            context_id=context_id,
            context_dir=ctx_dir,
            index_version=index_version,
            manifest=manifest,
            gene_vocab=gene_vocab,
            gene_to_col=gene_to_col,
            metadata=metadata,
            stage1_csc=stage1_csc,
            stage2_lfc=stage2_lfc,
            null_path=null_path,
            available_null_files=available_null_files,
            quantile_grid=quantile_grid,
            background_n=background_n,
            metadata_table_bytes=metadata_table_bytes,
            manifest_file_bytes=int(manifest_path.stat().st_size),
            stage2_file_bytes=int(stage2_path.stat().st_size),
        )

    @classmethod
    def load(
        cls,
        context_id: ContextId,
        *,
        registry: IndexRegistry | None = None,
        verify_sha256: bool = False,
    ) -> Self:
        """Ensure ``context_id`` is available via ``IndexRegistry`` and load it."""
        reg = registry if registry is not None else IndexRegistry()
        ctx_dir = reg.ensure_local(context_id, verify_sha256=verify_sha256)
        # ensure_local already verified SHA-256 when requested; avoid double-hashing large files.
        return cls.from_dir(ctx_dir, expected_context_id=context_id, verify_sha256=False)

    @property
    def context_id(self) -> ContextId:
        return self._context_id

    @property
    def context_dir(self) -> Path:
        return self._context_dir

    @property
    def index_version(self) -> str:
        return self._index_version

    @property
    def manifest(self) -> Mapping[str, Any]:
        return self._manifest

    @property
    def n_perturbations(self) -> int:
        return len(self._metadata)

    @property
    def n_genes(self) -> int:
        return len(self._gene_vocab)

    @property
    def n_drugs(self) -> int:
        return sum(1 for mod in self._metadata.modality if mod == "small_molecule")

    @property
    def n_crispr(self) -> int:
        return sum(1 for mod in self._metadata.modality if mod == "crispr_knockdown")

    @property
    def gene_vocab(self) -> tuple[str, ...]:
        return self._gene_vocab

    @property
    def gene_to_col(self) -> Mapping[str, int]:
        return self._gene_to_col

    @property
    def metadata(self) -> CandidateMetadata:
        return self._metadata

    @property
    def stage1_csc(self) -> sparse.csc_matrix:
        return self._stage1_csc

    @property
    def stage2_lfc(self) -> NDArray[np.float16]:
        if self._closed or self._stage2_lfc is None:
            raise RuntimeError(
                f"ContextIndex({self._context_id!r}) has been closed; stage2_lfc is unavailable"
            )
        return self._stage2_lfc

    @property
    def quantile_grid(self) -> NDArray[np.float64]:
        return self._quantile_grid

    @property
    def background_n(self) -> int:
        return self._background_n

    @property
    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Close the ``stage2_lfc.npy`` memory map idempotently and clear transient caches."""
        if self._closed:
            return
        arr = self._stage2_lfc
        self._stage2_lfc = None
        _close_memmap(arr)
        self._stage1_row_cache.clear()
        self._null_q_cache.clear()
        self._null_prom_cache.clear()
        self._null_theta95_cache.clear()
        self._closed = True

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError(f"ContextIndex({self._context_id!r}) is already closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def stage1_row(self, row: int) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Return read-only ``(cols, vals)`` for Stage 1 row ``row`` with per-row memoization."""
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)):
            raise TypeError(f"row must be an int (got {type(row).__name__})")
        row_idx = int(row)
        if row_idx < 0 or row_idx >= self.n_perturbations:
            raise IndexError(
                f"Row index {row_idx} out of bounds for {self.n_perturbations} perturbations"
            )

        cached = self._stage1_row_cache.get(row_idx)
        if cached is not None:
            return cached

        # Extract row entries directly from CSC buffers in ascending column order.
        hit_pos = np.flatnonzero(self._stage1_csc.indices == row_idx)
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
        self._stage1_row_cache[row_idx] = entry
        return entry

    def clear_stage1_row_cache(self) -> None:
        """Clear the memoized Stage 1 row extraction cache."""
        self._stage1_row_cache.clear()

    def null_quantiles(self, metric_key: str) -> NDArray[np.float32]:
        """Lazily load and memoize the ``(M, Q)`` ``float32`` quantile matrix for ``metric_key``."""
        cached = self._null_q_cache.get(metric_key)
        if cached is not None:
            return cached

        arr_key = f"q_{metric_key}"
        if arr_key not in self._available_null_files:
            raise KeyError(
                f"Null quantile array {arr_key!r} not found in {self._null_path}"
            )
        with np.load(self._null_path) as zf:
            arr = np.asarray(zf[arr_key], dtype=np.float32).copy()

        expected_shape = (self.n_perturbations, int(self._quantile_grid.size))
        if arr.shape != expected_shape or not bool(np.all(np.isfinite(arr))):
            raise IndexIntegrityError(
                f"Null array {arr_key!r} has invalid shape {arr.shape} or non-finite values "
                f"(expected {expected_shape})"
            )
        arr.flags.writeable = False
        self._null_q_cache[metric_key] = arr
        return arr

    def null_promiscuity(self, metric_key: str) -> NDArray[np.float32]:
        """Lazily load and memoize the ``(M,)`` ``float32`` promiscuity vector."""
        cached = self._null_prom_cache.get(metric_key)
        if cached is not None:
            return cached

        arr_key = f"promiscuity_{metric_key}"
        if arr_key not in self._available_null_files:
            raise KeyError(
                f"Null promiscuity array {arr_key!r} not found in {self._null_path}"
            )
        with np.load(self._null_path) as zf:
            arr = np.asarray(zf[arr_key], dtype=np.float32).copy()

        expected_shape = (self.n_perturbations,)
        if (
            arr.shape != expected_shape
            or not bool(np.all(np.isfinite(arr)))
            or bool(np.any((arr < np.float32(0.0)) | (arr > np.float32(1.0))))
        ):
            raise IndexIntegrityError(
                f"Null array {arr_key!r} has invalid shape {arr.shape}, non-finite values, "
                f"or entries outside [0, 1] (expected shape {expected_shape})"
            )
        arr.flags.writeable = False
        self._null_prom_cache[metric_key] = arr
        return arr

    def null_theta95(self, metric_key: str) -> float:
        """Lazily load and memoize the scalar global 95th-percentile threshold ``theta95``."""
        cached = self._null_theta95_cache.get(metric_key)
        if cached is not None:
            return cached

        arr_key = f"theta95_{metric_key}"
        if arr_key not in self._available_null_files:
            raise KeyError(
                f"Null theta95 scalar {arr_key!r} not found in {self._null_path}"
            )
        with np.load(self._null_path) as zf:
            val = float(np.asarray(zf[arr_key]).item())

        if not math.isfinite(val):
            raise IndexIntegrityError(f"Null scalar {arr_key!r} is non-finite: {val!r}")
        self._null_theta95_cache[metric_key] = val
        return val

    def row_of(self, perturbation_id: str) -> int:
        """Return the contiguous row index for an exact ``perturbation_id``."""
        cleaned = perturbation_id.strip()
        if cleaned not in self._pid_exact:
            raise KeyError(
                f"perturbation_id {perturbation_id!r} not found in context {self._context_id!r}"
            )
        return self._pid_exact[cleaned]

    def crispr_row(self, gene_symbol: str) -> int:
        """Return the row index for a ``crispr_knockdown`` gene symbol.

        Raises a clear ``ValueError`` in ``tahoe_solid`` instructing callers to use
        ``k562_aligned`` for lineage-aligned CRISPRi queries.
        """
        if self._context_id == "tahoe_solid" or not self._crispr_by_gene:
            raise ValueError(
                f"Context {self._context_id!r} contains no CRISPR knockdown perturbations "
                "(solid-tumor small-molecule context only). Use context 'k562_aligned' for "
                "lineage-aligned CRISPRi queries."
            )
        cleaned = gene_symbol.strip().upper()
        if not cleaned:
            raise ValueError("gene_symbol must be a non-empty string")
        if cleaned not in self._crispr_by_gene:
            raise KeyError(
                f"CRISPR knockdown gene {cleaned!r} not found in context {self._context_id!r}"
            )
        return self._crispr_by_gene[cleaned]

    def resolve(
        self,
        identifier: str,
        *,
        modality: Modality | None = None,
    ) -> int:
        """Resolve an identifier by precedence: perturbation_id -> name/gene_target -> alias -> syn.

        Case-insensitive; raises ``ValueError`` on ambiguity and ``KeyError`` when absent.
        """
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("identifier must be a non-empty string")
        if modality is not None and modality not in _VALID_MODALITIES:
            raise ValueError(f"Unsupported modality filter {modality!r}")

        key = identifier.strip().lower()
        tiers: tuple[tuple[str, dict[str, list[int]]], ...] = (
            ("perturbation_id", self._pid_lower),
            ("name/gene_target", self._name_or_target_lower),
            ("benchmark_alias", self._alias_lower),
            ("merged_synonyms", self._synonym_lower),
        )
        for tier_name, lookup in tiers:
            raw_hits = lookup.get(key)
            if not raw_hits:
                continue
            hits = (
                [r for r in raw_hits if self._metadata.modality[r] == modality]
                if modality is not None
                else list(raw_hits)
            )
            if not hits:
                continue
            if len(hits) == 1:
                return hits[0]
            candidates = [
                f"{self._metadata.perturbation_id[r]} ({self._metadata.modality[r]}: "
                f"{self._metadata.name[r]})"
                for r in hits[:5]
            ]
            raise ValueError(
                f"Ambiguous identifier {identifier!r} matched {len(hits)} entries in "
                f"{tier_name}: {', '.join(candidates)}. Disambiguate with modality=... or "
                "an exact perturbation_id."
            )

        mod_note = f" (modality={modality!r})" if modality is not None else ""
        raise KeyError(
            f"Identifier {identifier!r} not found in context {self._context_id!r}{mod_note}"
        )

    def memory_footprint_bytes(self) -> dict[str, int]:
        """Return exact byte accounting for in-memory buffers vs read-only ``mmap`` file."""
        stage1_csc_bytes = (
            int(self._stage1_csc.data.nbytes)
            + int(self._stage1_csc.indices.nbytes)
            + int(self._stage1_csc.indptr.nbytes)
        )
        null_loaded_bytes = (
            int(self._quantile_grid.nbytes)
            + sum(int(arr.nbytes) for arr in self._null_q_cache.values())
            + sum(int(arr.nbytes) for arr in self._null_prom_cache.values())
        )
        row_cache_bytes = sum(
            int(cols.nbytes) + int(vals.nbytes)
            for cols, vals in self._stage1_row_cache.values()
        )
        in_memory_total = (
            stage1_csc_bytes
            + self._metadata_table_bytes
            + null_loaded_bytes
            + row_cache_bytes
            + self._manifest_file_bytes
        )
        return {
            "stage1_csc_bytes": stage1_csc_bytes,
            "metadata_bytes": self._metadata_table_bytes,
            "null_loaded_bytes": null_loaded_bytes,
            "stage1_row_cache_bytes": row_cache_bytes,
            "manifest_bytes": self._manifest_file_bytes,
            "in_memory_total_bytes": in_memory_total,
            "stage2_mmap_file_bytes": self._stage2_file_bytes,
        }


__all__ = [
    "CandidateMetadata",
    "ContextIndex",
]
