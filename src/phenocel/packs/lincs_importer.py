"""User-driven local LINCS L1000 (GEO GSE92742 / GSE70138) Pack v2 importer.

Downloads public NCBI GEO Level 5 files on demand (strictly lazy ``httpx``) or
reads local GEO files, pre-filters signatures and genes before matrix allocation,
reads GCTX files in bounded HDF5 chunks (strictly lazy ``h5py``, extra ``[io]``)
or tabular matrices into ``float16`` with Tara ``NaN = not_measured`` semantics,
and builds a local Pack v2 permanently tagged ``license_tier="local_import_only"``
and ``evidence_tier="experimental_direct"``.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``phenocel.schemas``,
``phenocel.ids``, and sibling modules in ``phenocel.packs``. ``httpx`` and
``h5py`` are strictly lazy and never imported at module top level.
"""

from __future__ import annotations

import csv
import gzip
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from phenocel.ids.bridge import IdBridge, get_default_id_bridge
from phenocel.packs.manifest import PackIntegrityError, validate_pack_segment
from phenocel.packs.types import PackBuildResult, PackPerturbationInput
from phenocel.schemas import Modality

LincsAccession = Literal["GSE92742", "GSE70138"]

LINCS_LICENSE_TIER: Final[Literal["local_import_only"]] = "local_import_only"
LINCS_EVIDENCE_TIER: Final[Literal["experimental_direct"]] = "experimental_direct"

_F16_MAX: Final[float] = float(np.finfo(np.float16).max)
_GZIP_MAGIC: Final[bytes] = b"\x1f\x8b"
_HDF5_MAGIC: Final[bytes] = b"\x89HDF\r\n\x1a\n"
_MISSING_TOKENS: Final[frozenset[str]] = frozenset(
    {"", "-666", "-666.0", "na", "nan", "none", "null", "restricted"}
)
_DOSE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµμ/%]+)?\s*$"
)
_PERT_TYPE_TO_MODALITY: Final[Mapping[str, Modality]] = {
    "trt_cp": "small_molecule",
    "trt_sh": "crispr_knockdown",
    "trt_sh.cgs": "crispr_knockdown",
    "trt_sh.css": "crispr_knockdown",
    "trt_xpr": "crispr_knockdown",
    "trt_oe": "crispr_knockdown",
    "trt_kd": "crispr_knockdown",
    "trt_lig": "cytokine",
}


@dataclass(frozen=True, slots=True)
class LincsGeoSource:
    """Official public NCBI GEO source descriptors for LINCS L1000 Level 5 releases."""

    accession: LincsAccession
    phase_label: str
    upstream_license: str
    attribution: str
    matrix_url: str
    gene_info_url: str
    sig_info_url: str
    pert_info_url: str


LINCS_GEO_SOURCES: Final[Mapping[LincsAccession, LincsGeoSource]] = {
    "GSE92742": LincsGeoSource(
        accession="GSE92742",
        phase_label="LINCS L1000 Phase I (CMap 2017)",
        upstream_license="NCBI GEO Public Access / Broad LINCS L1000 Terms (local_import_only)",
        attribution=(
            "Subramanian et al., Cell 2017 (LINCS L1000 Phase I, NCBI GEO GSE92742); "
            "compiled locally by end user via PhenoCel (not redistributed)."
        ),
        matrix_url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/"
            "GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx.gz"
        ),
        gene_info_url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/"
            "GSE92742_Broad_LINCS_gene_info.txt.gz"
        ),
        sig_info_url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/"
            "GSE92742_Broad_LINCS_sig_info.txt.gz"
        ),
        pert_info_url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/"
            "GSE92742_Broad_LINCS_pert_info.txt.gz"
        ),
    ),
    "GSE70138": LincsGeoSource(
        accession="GSE70138",
        phase_label="LINCS L1000 Phase II (CMap 2017)",
        upstream_license="NCBI GEO Public Access / Broad LINCS L1000 Terms (local_import_only)",
        attribution=(
            "Broad Institute LINCS L1000 Phase II (NCBI GEO GSE70138); "
            "compiled locally by end user via PhenoCel (not redistributed)."
        ),
        matrix_url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
            "GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz"
        ),
        gene_info_url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
            "GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz"
        ),
        sig_info_url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
            "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz"
        ),
        pert_info_url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
            "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz"
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class LincsImportConfig:
    """Memory-bounded configuration for local LINCS L1000 Pack v2 compilation.

    Notice: ``license_tier`` and ``evidence_tier`` are intentionally omitted and
    hardcoded to ``local_import_only`` and ``experimental_direct`` to enforce
    3-tier licensing invariants.
    """

    accession: LincsAccession = "GSE92742"
    pack_id: str = "lincs_l1000_local"
    version: str = "v1.0"
    pert_types: tuple[str, ...] = ("trt_cp",)
    cell_ids: tuple[str, ...] | None = None
    max_signatures: int | None = None
    landmark_only: bool = False
    bing_only: bool = False
    chunk_size: int = 1024
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.accession not in LINCS_GEO_SOURCES:
            raise ValueError(
                f"Unsupported LINCS GEO accession {self.accession!r}; "
                f"expected one of {sorted(LINCS_GEO_SOURCES)}"
            )
        validate_pack_segment(self.pack_id, label="pack_id")
        validate_pack_segment(self.version, label="version")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1 (got {self.chunk_size})")
        if self.max_signatures is not None and self.max_signatures < 1:
            raise ValueError(f"max_signatures must be >= 1 (got {self.max_signatures})")


@dataclass(frozen=True, slots=True)
class LincsGeneRow:
    """Parsed row from LINCS ``gene_info``."""

    gene_id: str
    gene_symbol: str | None
    is_lm: bool
    is_bing: bool


@dataclass(frozen=True, slots=True)
class LincsSigRow:
    """Parsed row from LINCS ``sig_info``."""

    sig_id: str
    pert_id: str
    pert_iname: str
    pert_type: str
    cell_id: str | None
    dose_um: float | None
    pert_itime: str | None


@dataclass(frozen=True, slots=True)
class LincsPertInfo:
    """Parsed chemical structure metadata from LINCS ``pert_info``."""

    pert_id: str
    canonical_smiles: str | None
    inchi_key: str | None


def _is_gzip_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(2) == _GZIP_MAGIC
    except OSError:
        return False


def _is_hdf5_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(8) == _HDF5_MAGIC
    except OSError:
        return False


def _open_text_maybe_gz(path: Path) -> IO[str]:
    if _is_gzip_file(path) or path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")
    return path.open("r", encoding="utf-8", errors="replace", newline="")


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() in _MISSING_TOKENS:
        return None
    return stripped


def _parse_flag(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "t", "y"}


def download_geo_file(
    url: str,
    dest_path: Path,
    *,
    transport: Any | None = None,
    timeout: float = 60.0,
    chunk_bytes: int = 1 << 20,
) -> Path:
    """Stream-download a public NCBI GEO file to ``dest_path`` with atomic replacement.

    Strictly lazy: ``httpx`` is imported ONLY inside this function.
    """
    import httpx

    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None

    client_kwargs: dict[str, Any] = {
        "timeout": timeout,
        "follow_redirects": True,
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with httpx.Client(**client_kwargs) as client, client.stream("GET", url) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=chunk_bytes):
                    if chunk:
                        tmp_file.write(chunk)
        os.replace(tmp_path, target)
        return target
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def decompress_gzip_to_disk(
    src_gz: Path,
    dst_path: Path,
    *,
    chunk_bytes: int = 1 << 20,
) -> Path:
    """Stream-decompress a ``.gz`` file directly to disk without buffering in RAM."""
    source = Path(src_gz)
    target = Path(dst_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None

    try:
        with (
            gzip.open(source, "rb") as gz_in,
            tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_out,
        ):
            tmp_path = Path(tmp_out.name)
            while True:
                buf = gz_in.read(chunk_bytes)
                if not buf:
                    break
                tmp_out.write(buf)
        os.replace(tmp_path, target)
        return target
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _convert_dose_to_um(value: float, unit: str) -> float | None:
    if not math.isfinite(value) or value <= 0.0:
        return None
    norm = unit.strip().lower().replace("µ", "u").replace("μ", "u")
    if norm in {"um", "micromolar"}:
        result = value
    elif norm in {"nm", "nanomolar"}:
        result = value / 1000.0
    elif norm in {"mm", "millimolar"}:
        result = value * 1000.0
    elif norm in {"m", "molar"}:
        result = value * 1_000_000.0
    else:
        return None
    return result if (math.isfinite(result) and result > 0.0) else None


def parse_lincs_dose_um(
    *,
    pert_idose: str | None = None,
    pert_dose: str | None = None,
    pert_dose_unit: str | None = None,
) -> float | None:
    """Convert LINCS dose fields (``pert_dose`` + ``pert_dose_unit`` or ``pert_idose``) to uM."""
    clean_dose = _clean_optional_text(pert_dose)
    clean_unit = _clean_optional_text(pert_dose_unit)
    if clean_dose is not None and clean_unit is not None:
        try:
            numeric = float(clean_dose)
        except ValueError:
            numeric = math.nan
        converted = _convert_dose_to_um(numeric, clean_unit)
        if converted is not None:
            return converted

    clean_idose = _clean_optional_text(pert_idose)
    if clean_idose is not None:
        match = _DOSE_RE.match(clean_idose)
        if match is not None:
            val_str, unit_str = match.group(1), match.group(2)
            if unit_str:
                try:
                    numeric = float(val_str)
                except ValueError:
                    return None
                return _convert_dose_to_um(numeric, unit_str)

    return None


def _detect_delimiter(path: Path) -> str:
    with _open_text_maybe_gz(path) as handle:
        header = handle.readline()
    return "\t" if "\t" in header else ","


def parse_lincs_gene_info(
    path: Path,
    *,
    landmark_only: bool = False,
    bing_only: bool = False,
) -> list[LincsGeneRow]:
    """Parse LINCS ``gene_info`` (plain or ``.gz``) applying landmark/BING pre-filters."""
    delim = _detect_delimiter(path)
    rows: list[LincsGeneRow] = []

    with _open_text_maybe_gz(path) as handle:
        reader = csv.DictReader(handle, delimiter=delim)
        if reader.fieldnames is None:
            raise PackIntegrityError(f"LINCS gene_info at {path} is empty or missing header")
        for record in reader:
            raw_id = _clean_optional_text(
                record.get("pr_gene_id") or record.get("gene_id") or record.get("id")
            )
            if raw_id is None:
                continue
            raw_sym = _clean_optional_text(
                record.get("pr_gene_symbol") or record.get("gene_symbol") or record.get("symbol")
            )
            is_lm = _parse_flag(record.get("pr_is_lm") or record.get("is_lm"))
            is_bing = _parse_flag(record.get("pr_is_bing") or record.get("is_bing")) or is_lm

            if landmark_only and not is_lm:
                continue
            if bing_only and not is_bing:
                continue

            rows.append(
                LincsGeneRow(
                    gene_id=raw_id,
                    gene_symbol=raw_sym,
                    is_lm=is_lm,
                    is_bing=is_bing,
                )
            )

    if not rows:
        raise PackIntegrityError(
            f"No genes remained after parsing/filtering LINCS gene_info at {path}"
        )
    return rows


def parse_lincs_pert_info(path: Path) -> dict[str, LincsPertInfo]:
    """Parse optional LINCS ``pert_info`` (plain or ``.gz``) for SMILES/InChIKey enrichment."""
    delim = _detect_delimiter(path)
    out: dict[str, LincsPertInfo] = {}

    with _open_text_maybe_gz(path) as handle:
        reader = csv.DictReader(handle, delimiter=delim)
        if reader.fieldnames is None:
            return out
        for record in reader:
            pert_id = _clean_optional_text(record.get("pert_id"))
            if pert_id is None:
                continue
            smiles = _clean_optional_text(
                record.get("canonical_smiles") or record.get("smiles")
            )
            inchi_key = _clean_optional_text(
                record.get("inchi_key") or record.get("inchikey")
            )
            out[pert_id] = LincsPertInfo(
                pert_id=pert_id,
                canonical_smiles=smiles,
                inchi_key=inchi_key,
            )

    return out


def parse_lincs_sig_info(
    path: Path,
    *,
    pert_types: Sequence[str] | None = ("trt_cp",),
    cell_ids: Sequence[str] | None = None,
    max_signatures: int | None = None,
) -> list[LincsSigRow]:
    """Parse LINCS ``sig_info`` applying pre-filters BEFORE reading any expression matrix."""
    delim = _detect_delimiter(path)
    allowed_pert_types = {p.strip() for p in pert_types if p.strip()} if pert_types else None
    allowed_cell_ids = {c.strip() for c in cell_ids if c.strip()} if cell_ids else None

    rows: list[LincsSigRow] = []
    seen_sig_ids: set[str] = set()

    with _open_text_maybe_gz(path) as handle:
        reader = csv.DictReader(handle, delimiter=delim)
        if reader.fieldnames is None:
            raise PackIntegrityError(f"LINCS sig_info at {path} is empty or missing header")
        for record in reader:
            sig_id = _clean_optional_text(record.get("sig_id"))
            if sig_id is None or sig_id in seen_sig_ids:
                continue

            pert_type = _clean_optional_text(record.get("pert_type")) or "trt_cp"
            if allowed_pert_types is not None and pert_type not in allowed_pert_types:
                continue

            cell_id = _clean_optional_text(record.get("cell_id"))
            if allowed_cell_ids is not None and (
                cell_id is None or cell_id not in allowed_cell_ids
            ):
                continue

            pert_id = _clean_optional_text(record.get("pert_id")) or sig_id
            pert_iname = _clean_optional_text(record.get("pert_iname")) or pert_id
            dose_um = parse_lincs_dose_um(
                pert_idose=record.get("pert_idose"),
                pert_dose=record.get("pert_dose"),
                pert_dose_unit=record.get("pert_dose_unit"),
            )
            pert_itime = _clean_optional_text(record.get("pert_itime"))

            seen_sig_ids.add(sig_id)
            rows.append(
                LincsSigRow(
                    sig_id=sig_id,
                    pert_id=pert_id,
                    pert_iname=pert_iname,
                    pert_type=pert_type,
                    cell_id=cell_id,
                    dose_um=dose_um,
                    pert_itime=pert_itime,
                )
            )
            if max_signatures is not None and len(rows) >= max_signatures:
                break

    if not rows:
        raise PackIntegrityError(
            f"No signatures matched filters (pert_types={pert_types!r}, cell_ids={cell_ids!r}) "
            f"in LINCS sig_info at {path}"
        )
    return rows


def _select_and_deduplicate_genes(
    gene_rows: Sequence[LincsGeneRow],
    id_bridge: IdBridge,
) -> tuple[list[LincsGeneRow], list[str], Literal["symbol"]]:
    """Resolve LINCS gene rows via ``IdBridge`` and deduplicate canonical HGNC symbols.

    Prefers landmark genes (``is_lm``) over BING (``is_bing``) over inferred genes
    when two LINCS rows collapse onto the same canonical HGNC symbol or unresolved
    fallback token. Always emits canonical HGNC symbols (or uppercase fallback tokens)
    for ``gene_namespace="symbol"`` in ``PackBuilder.build()`` to prevent numeric or
    Ensembl-like alias drift under ``auto`` namespace inference.
    """
    best_by_key: dict[str, tuple[int, int, LincsGeneRow, str]] = {}

    for order_idx, row in enumerate(gene_rows):
        entry = id_bridge.resolve(
            row.gene_id,
            namespace="entrez",
            ambiguity_policy="prefer_protein_coding",
        )
        if entry.hgnc_symbol is None and row.gene_symbol is not None:
            sym_entry = id_bridge.resolve(
                row.gene_symbol,
                namespace="symbol",
                ambiguity_policy="prefer_protein_coding",
            )
            if sym_entry.hgnc_symbol is not None:
                entry = sym_entry

        if entry.hgnc_symbol is not None:
            token = entry.hgnc_symbol
            canon_key = entry.hgnc_symbol
        else:
            fallback_tok = (row.gene_symbol or row.gene_id).strip().upper()
            token = fallback_tok
            canon_key = f"__raw__:{fallback_tok}"

        priority = 2 if row.is_lm else (1 if row.is_bing else 0)

        existing = best_by_key.get(canon_key)
        if existing is None or priority > existing[0]:
            best_by_key[canon_key] = (priority, order_idx, row, token)

    surviving = sorted(best_by_key.values(), key=lambda item: item[1])
    selected_rows = [item[2] for item in surviving]
    builder_genes = [item[3] for item in surviving]
    return selected_rows, builder_genes, "symbol"


def _sanitize_to_float16(block: NDArray[Any]) -> NDArray[np.float16]:
    """Convert numeric block to ``float16``, mapping non-finite and overflow to ``NaN`` (Tara)."""
    arr_f32 = np.asarray(block, dtype=np.float32)
    valid = np.isfinite(arr_f32) & (np.abs(arr_f32) <= _F16_MAX)
    out = np.full(arr_f32.shape, np.nan, dtype=np.float16)
    if np.any(valid):
        out[valid] = arr_f32[valid].astype(np.float16)
    return out


def _decode_h5_str_array(raw: Any) -> list[str]:
    out: list[str] = []
    for item in raw:
        if isinstance(item, (bytes, np.bytes_)):
            out.append(item.decode("utf-8", errors="replace").strip())
        else:
            out.append(str(item).strip())
    return out


def _read_gctx_chunked(
    gctx_path: Path,
    selected_sig_ids: Sequence[str],
    selected_gene_ids: Sequence[str],
    *,
    chunk_size: int = 1024,
) -> tuple[NDArray[np.float16], list[int], list[int]]:
    """Read selected slices of a GCTX 1.0 HDF5 matrix in bounded RAM chunks.

    Strictly lazy ``h5py`` import. Follows GCTX 1.0 HDF5 axis convention
    ``(n_cols, n_rows) = (signatures, genes)`` including for square matrices
    (``n_cols == n_rows``).
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading LINCS GCTX files requires optional dependency 'h5py'. "
            "Install with: pip install 'phenocel[io]'"
        ) from exc

    with h5py.File(gctx_path, "r") as hf:
        try:
            row_ids = _decode_h5_str_array(hf["/0/META/ROW/id"][:])
            col_ids = _decode_h5_str_array(hf["/0/META/COL/id"][:])
            ds = hf["/0/DATA/0/matrix"]
        except KeyError as exc:
            raise PackIntegrityError(
                f"Invalid GCTX 1.0 structure in {gctx_path}: missing dataset {exc}"
            ) from exc

        if len(ds.shape) != 2:
            raise PackIntegrityError(
                f"GCTX matrix in {gctx_path} must be 2D (got shape {ds.shape})"
            )

        n_cols = len(col_ids)
        n_rows = len(row_ids)
        if ds.shape == (n_cols, n_rows):
            # GCTX 1.0 canonical HDF5 storage (including square matrices n_cols == n_rows):
            # axis 0 = signatures (COL), axis 1 = genes (ROW).
            sig_on_axis0 = True
        elif n_cols != n_rows and ds.shape == (n_rows, n_cols):
            sig_on_axis0 = False
        else:
            raise PackIntegrityError(
                f"GCTX matrix shape {ds.shape} does not match metadata "
                f"(n_cols={n_cols}, n_rows={n_rows}) in {gctx_path}"
            )

        col_to_h5 = {cid: idx for idx, cid in enumerate(col_ids)}
        row_to_h5 = {rid: idx for idx, rid in enumerate(row_ids)}

        matched_sig_positions: list[int] = []
        sig_h5_indices: list[int] = []
        for pos, sig_id in enumerate(selected_sig_ids):
            h5_idx = col_to_h5.get(sig_id)
            if h5_idx is not None:
                matched_sig_positions.append(pos)
                sig_h5_indices.append(h5_idx)

        matched_gene_positions: list[int] = []
        gene_h5_indices: list[int] = []
        for pos, gene_id in enumerate(selected_gene_ids):
            h5_idx = row_to_h5.get(gene_id)
            if h5_idx is not None:
                matched_gene_positions.append(pos)
                gene_h5_indices.append(h5_idx)

        if not matched_sig_positions or not matched_gene_positions:
            raise PackIntegrityError(
                f"No overlapping signatures ({len(matched_sig_positions)}) or genes "
                f"({len(matched_gene_positions)}) found in GCTX file {gctx_path}"
            )

        n_sigs = len(matched_sig_positions)
        n_genes = len(matched_gene_positions)
        out = np.full((n_sigs, n_genes), np.nan, dtype=np.float16)

        # Precompute sorted gene indices for HDF5 compatibility and inverse permutation.
        gene_order = np.argsort(np.asarray(gene_h5_indices, dtype=np.int64))
        sorted_gene_h5 = [gene_h5_indices[int(k)] for k in gene_order]
        inv_gene_order = np.empty(n_genes, dtype=np.int64)
        inv_gene_order[gene_order] = np.arange(n_genes, dtype=np.int64)

        for start in range(0, n_sigs, chunk_size):
            end = min(start + chunk_size, n_sigs)
            chunk_sig_h5 = sig_h5_indices[start:end]
            sig_order = np.argsort(np.asarray(chunk_sig_h5, dtype=np.int64))
            sorted_sig_h5 = [chunk_sig_h5[int(k)] for k in sig_order]
            inv_sig_order = np.empty(len(chunk_sig_h5), dtype=np.int64)
            inv_sig_order[sig_order] = np.arange(len(chunk_sig_h5), dtype=np.int64)

            if sig_on_axis0:
                raw_slice = np.asarray(ds[sorted_sig_h5, :])[:, sorted_gene_h5]
            else:
                raw_slice = np.asarray(ds[:, sorted_sig_h5])[sorted_gene_h5, :].T

            reordered = raw_slice[inv_sig_order, :][:, inv_gene_order]
            out[start:end, :] = _sanitize_to_float16(reordered)

    return out, matched_sig_positions, matched_gene_positions


def _parse_float16_cell(token: str) -> float:
    cleaned = token.strip()
    if not cleaned or cleaned.lower() in _MISSING_TOKENS:
        return math.nan
    try:
        val = float(cleaned)
    except ValueError:
        return math.nan
    if not math.isfinite(val) or abs(val) > _F16_MAX:
        return math.nan
    return val


def _read_tabular_matrix(
    matrix_path: Path,
    selected_sig_ids: Sequence[str],
    selected_gene_ids: Sequence[str],
) -> tuple[NDArray[np.float16], list[int], list[int]]:
    """Stream-read a tabular (TSV/CSV, plain or ``.gz``) gene-by-signature DE matrix."""
    delim = _detect_delimiter(matrix_path)
    gene_id_to_pos = {gid: idx for idx, gid in enumerate(selected_gene_ids)}

    with _open_text_maybe_gz(matrix_path) as handle:
        reader = csv.reader(handle, delimiter=delim)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise PackIntegrityError(
                f"Tabular LINCS matrix at {matrix_path} must have gene_id + >=1 signature columns"
            )

        col_to_file_idx = {col.strip(): idx for idx, col in enumerate(header[1:], start=1)}
        matched_sig_positions: list[int] = []
        sig_file_cols: list[int] = []
        for pos, sig_id in enumerate(selected_sig_ids):
            file_col = col_to_file_idx.get(sig_id)
            if file_col is not None:
                matched_sig_positions.append(pos)
                sig_file_cols.append(file_col)

        if not matched_sig_positions:
            raise PackIntegrityError(
                f"No selected signatures matched header columns in tabular matrix {matrix_path}"
            )

        n_sigs = len(matched_sig_positions)
        n_total_genes = len(selected_gene_ids)
        full_buf = np.full((n_sigs, n_total_genes), np.nan, dtype=np.float16)
        gene_seen = np.zeros(n_total_genes, dtype=np.bool_)

        for row in reader:
            if not row:
                continue
            gid = row[0].strip()
            g_pos = gene_id_to_pos.get(gid)
            if g_pos is None:
                continue
            gene_seen[g_pos] = True
            row_len = len(row)
            for out_sig_idx, file_col in enumerate(sig_file_cols):
                if file_col < row_len:
                    val = _parse_float16_cell(row[file_col])
                    if math.isfinite(val):
                        full_buf[out_sig_idx, g_pos] = np.float16(val)

    matched_gene_positions = [int(i) for i in np.flatnonzero(gene_seen).tolist()]
    if not matched_gene_positions:
        raise PackIntegrityError(
            f"No selected genes matched rows in tabular matrix {matrix_path}"
        )
    out = np.ascontiguousarray(full_buf[:, matched_gene_positions], dtype=np.float16)
    return out, matched_sig_positions, matched_gene_positions


def _is_gctx_path(path: Path) -> bool:
    lower_name = path.name.lower()
    if lower_name.endswith(".gctx") or lower_name.endswith(".gctx.gz"):
        return True
    return _is_hdf5_file(path)


def _map_modality(pert_type: str) -> Modality:
    return _PERT_TYPE_TO_MODALITY.get(pert_type.strip().lower(), "small_molecule")


def import_lincs_from_local_files(
    *,
    matrix_path: str | Path,
    gene_info_path: str | Path,
    sig_info_path: str | Path,
    output_dir: str | Path,
    pert_info_path: str | Path | None = None,
    config: LincsImportConfig | None = None,
    id_bridge: IdBridge | None = None,
) -> PackBuildResult:
    """Compile local LINCS L1000 Level 5 files into a ``local_import_only`` Pack v2."""
    from phenocel.packs.builder import PackBuilder

    cfg = config if config is not None else LincsImportConfig()
    source = LINCS_GEO_SOURCES[cfg.accession]
    bridge = id_bridge if id_bridge is not None else get_default_id_bridge()

    mat_path = Path(matrix_path)
    gene_path = Path(gene_info_path)
    sig_path = Path(sig_info_path)
    pert_path = Path(pert_info_path) if pert_info_path is not None else None

    for required_path, label in (
        (mat_path, "matrix_path"),
        (gene_path, "gene_info_path"),
        (sig_path, "sig_info_path"),
    ):
        if not required_path.is_file():
            raise FileNotFoundError(f"LINCS {label} does not exist: {required_path}")

    # Step 1: Parse & pre-filter metadata BEFORE reading any matrix slice.
    raw_gene_rows = parse_lincs_gene_info(
        gene_path,
        landmark_only=cfg.landmark_only,
        bing_only=cfg.bing_only,
    )
    selected_gene_rows, builder_gene_tokens, gene_namespace = _select_and_deduplicate_genes(
        raw_gene_rows, bridge
    )
    sig_rows = parse_lincs_sig_info(
        sig_path,
        pert_types=cfg.pert_types,
        cell_ids=cfg.cell_ids,
        max_signatures=cfg.max_signatures,
    )
    pert_map: dict[str, LincsPertInfo] = (
        parse_lincs_pert_info(pert_path) if (pert_path is not None and pert_path.is_file()) else {}
    )

    selected_sig_ids = [row.sig_id for row in sig_rows]
    selected_gene_ids = [row.gene_id for row in selected_gene_rows]

    # Step 2: Load matrix slice into float16 (with streaming .gctx.gz decompression if needed).
    if _is_gctx_path(mat_path):
        if _is_gzip_file(mat_path):
            with tempfile.TemporaryDirectory(prefix="phenocel_lincs_gctx_") as tmp_dir:
                unpacked = decompress_gzip_to_disk(mat_path, Path(tmp_dir) / "level5.gctx")
                gene_de, matched_sig_pos, matched_gene_pos = _read_gctx_chunked(
                    unpacked,
                    selected_sig_ids,
                    selected_gene_ids,
                    chunk_size=cfg.chunk_size,
                )
        else:
            gene_de, matched_sig_pos, matched_gene_pos = _read_gctx_chunked(
                mat_path,
                selected_sig_ids,
                selected_gene_ids,
                chunk_size=cfg.chunk_size,
            )
    else:
        gene_de, matched_sig_pos, matched_gene_pos = _read_tabular_matrix(
            mat_path,
            selected_sig_ids,
            selected_gene_ids,
        )

    matched_sigs = [sig_rows[i] for i in matched_sig_pos]
    matched_builder_genes = [builder_gene_tokens[i] for i in matched_gene_pos]

    perturbations: list[PackPerturbationInput] = []
    cell_lines_set: set[str] = set()
    doses_set: set[float] = set()

    for sig in matched_sigs:
        pert_info = pert_map.get(sig.pert_id)
        if sig.cell_id is not None:
            cell_lines_set.add(sig.cell_id)
        if sig.dose_um is not None:
            doses_set.add(sig.dose_um)

        perturbations.append(
            PackPerturbationInput(
                perturbation_id=sig.sig_id,
                name=sig.pert_iname,
                modality=_map_modality(sig.pert_type),
                dose_um=sig.dose_um,
                cell_line_scope=sig.cell_id,
                smiles_canonical=pert_info.canonical_smiles if pert_info is not None else None,
                inchikey=pert_info.inchi_key if pert_info is not None else None,
                metadata_source=f"lincs_{cfg.accession.lower()}",
                n_lines_measured=1 if sig.cell_id is not None else 0,
            )
        )

    return PackBuilder(id_bridge=bridge).build(
        pack_id=cfg.pack_id,
        version=cfg.version,
        output_dir=Path(output_dir),
        gene_de=gene_de,
        genes=matched_builder_genes,
        perturbations=perturbations,
        evidence_tier=LINCS_EVIDENCE_TIER,
        license_tier=LINCS_LICENSE_TIER,
        upstream_license=source.upstream_license,
        attribution=source.attribution,
        gene_de_dtype="float16",
        cell_lines=sorted(cell_lines_set),
        doses_um=sorted(doses_set),
        gene_namespace=gene_namespace,
        ambiguity_policy="prefer_protein_coding",
        extra_metadata={
            "source_accession": cfg.accession,
            "source_phase": source.phase_label,
            "pert_types_filter": list(cfg.pert_types),
            "cell_ids_filter": list(cfg.cell_ids) if cfg.cell_ids is not None else None,
            "landmark_only": cfg.landmark_only,
            "bing_only": cfg.bing_only,
            "local_import_only": True,
        },
        overwrite=cfg.overwrite,
    )


def import_lincs_from_geo(
    *,
    output_dir: str | Path,
    staging_dir: str | Path | None = None,
    config: LincsImportConfig | None = None,
    source_urls: Mapping[str, str] | None = None,
    transport: Any | None = None,
    id_bridge: IdBridge | None = None,
    timeout: float = 60.0,
) -> PackBuildResult:
    """Download public NCBI GEO LINCS L1000 files on demand and build a local Pack v2.

    Always produces a pack tagged ``license_tier="local_import_only"`` and
    ``evidence_tier="experimental_direct"``.
    """
    cfg = config if config is not None else LincsImportConfig()
    default_source = LINCS_GEO_SOURCES[cfg.accession]

    urls = dict(source_urls) if source_urls is not None else {}
    matrix_url = urls.get("matrix", default_source.matrix_url)
    gene_info_url = urls.get("gene_info", default_source.gene_info_url)
    sig_info_url = urls.get("sig_info", default_source.sig_info_url)
    default_pert_url = None if source_urls is not None else default_source.pert_info_url
    pert_info_url: str | None = urls.get("pert_info", default_pert_url)

    def _url_filename(url: str, fallback: str) -> str:
        tail = url.rsplit("/", 1)[-1].split("?", 1)[0].strip()
        return tail if tail else fallback

    def _run_in_staging(stage_root: Path) -> PackBuildResult:
        stage_root.mkdir(parents=True, exist_ok=True)
        gene_local = download_geo_file(
            gene_info_url,
            stage_root / _url_filename(gene_info_url, "gene_info.txt.gz"),
            transport=transport,
            timeout=timeout,
        )
        sig_local = download_geo_file(
            sig_info_url,
            stage_root / _url_filename(sig_info_url, "sig_info.txt.gz"),
            transport=transport,
            timeout=timeout,
        )
        pert_local: Path | None = None
        if pert_info_url is not None:
            pert_local = download_geo_file(
                pert_info_url,
                stage_root / _url_filename(pert_info_url, "pert_info.txt.gz"),
                transport=transport,
                timeout=timeout,
            )

        matrix_local = download_geo_file(
            matrix_url,
            stage_root / _url_filename(matrix_url, "level5.gctx.gz"),
            transport=transport,
            timeout=timeout,
        )

        # Stream-decompress .gctx.gz directly to disk before GCTX HDF5 reading.
        if matrix_local.name.lower().endswith(".gctx.gz") and _is_gzip_file(matrix_local):
            decompressed = stage_root / matrix_local.name[:-3]
            matrix_local = decompress_gzip_to_disk(matrix_local, decompressed)

        return import_lincs_from_local_files(
            matrix_path=matrix_local,
            gene_info_path=gene_local,
            sig_info_path=sig_local,
            pert_info_path=pert_local,
            output_dir=output_dir,
            config=cfg,
            id_bridge=id_bridge,
        )

    if staging_dir is not None:
        return _run_in_staging(Path(staging_dir))

    with tempfile.TemporaryDirectory(prefix=f"phenocel_lincs_{cfg.accession}_") as tmp_dir:
        return _run_in_staging(Path(tmp_dir))


__all__ = [
    "LINCS_EVIDENCE_TIER",
    "LINCS_GEO_SOURCES",
    "LINCS_LICENSE_TIER",
    "LincsAccession",
    "LincsGeneRow",
    "LincsGeoSource",
    "LincsImportConfig",
    "LincsPertInfo",
    "LincsSigRow",
    "decompress_gzip_to_disk",
    "download_geo_file",
    "import_lincs_from_geo",
    "import_lincs_from_local_files",
    "parse_lincs_dose_um",
    "parse_lincs_gene_info",
    "parse_lincs_pert_info",
    "parse_lincs_sig_info",
]
