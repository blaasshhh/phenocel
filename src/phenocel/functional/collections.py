"""Offline commercial-safe functional gene-set and regulon collections.

Loads bundled SHA-256-verified ``commercial_safe`` pathway/regulon bundles
(``msigdb_hallmark``, ``progeny``, ``tf_regulons_ccby4`` in ``core_compact_v1.json.gz``;
``reactome``, ``wikipathways`` lazily in ``reactome_wikipathways_v1.json.gz``)
plus pure-stdlib offline GMT and weighted-TSV loaders.

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``scipy.sparse``, and
``phenocel.schemas``. Zero network traffic, zero ``pyarrow``, zero ``packs``.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, cast

import numpy as np
import scipy.sparse as sparse
from numpy.typing import NDArray

from phenocel.schemas import LicenseTier

BUNDLED_DATA_DIR: Final[Path] = Path(__file__).resolve().parent / "data"
BUNDLED_MANIFEST_PATH: Final[Path] = BUNDLED_DATA_DIR / "manifest.json"

BUNDLED_COLLECTION_NAMES: Final[tuple[str, ...]] = (
    "msigdb_hallmark",
    "progeny",
    "tf_regulons_ccby4",
    "reactome",
    "wikipathways",
)

COMPOSITE_COLLECTION_ALIASES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "compact_primary": ("msigdb_hallmark", "progeny"),
        "core_compact": ("msigdb_hallmark", "progeny", "tf_regulons_ccby4"),
    }
)


def _sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_bundled_manifest() -> dict[str, Any]:
    """Load and return the parsed bundled functional collections ``manifest.json``."""
    if not BUNDLED_MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Bundled functional manifest missing at {BUNDLED_MANIFEST_PATH}"
        )
    raw = json.loads(BUNDLED_MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Bundled functional manifest must decode to a JSON object")
    return raw


def bundled_manifest_sha256() -> str:
    """Return the SHA-256 digest of the bundled functional ``manifest.json``."""
    return _sha256_file(BUNDLED_MANIFEST_PATH)


def verify_bundled_collections_integrity() -> bool:
    """Verify sizes and SHA-256 checksums of all bundled functional artifacts."""
    try:
        manifest = load_bundled_manifest()
    except (OSError, ValueError):
        return False

    if manifest.get("license_tier") != "commercial_safe":
        return False
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping) or not artifacts:
        return False

    for filename, meta in artifacts.items():
        if not isinstance(meta, Mapping):
            return False
        art_path = BUNDLED_DATA_DIR / str(filename)
        if not art_path.is_file():
            return False
        expected_size = meta.get("size_bytes")
        expected_sha = meta.get("sha256")
        if not isinstance(expected_size, int) or not isinstance(expected_sha, str):
            return False
        if int(art_path.stat().st_size) != expected_size:
            return False
        if _sha256_file(art_path) != expected_sha.lower():
            return False
    return True


@dataclass(frozen=True)
class FunctionalCollection:
    """Immutable functional pathway or regulon collection with license provenance."""

    collection_id: str
    upstream_license: str
    license_tier: LicenseTier
    attribution: str
    weighted: bool
    pathway_ids: tuple[str, ...]
    pathway_names: tuple[str, ...]
    pathway_genes: Mapping[str, Mapping[str, float]]
    pathway_sizes: NDArray[np.int64]
    pathway_source_collections: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def n_pathways(self) -> int:
        return len(self.pathway_ids)


@functools.lru_cache(maxsize=4)
def _load_bundled_artifact(artifact_filename: str, verify_sha256: bool) -> Mapping[str, Any]:
    """Load and cache a single bundled ``.json.gz`` artifact strictly on demand."""
    manifest = load_bundled_manifest()
    artifacts = manifest.get("artifacts", {})
    if artifact_filename not in artifacts:
        raise ValueError(f"Artifact {artifact_filename!r} is not listed in functional manifest")
    art_meta = artifacts[artifact_filename]
    art_path = BUNDLED_DATA_DIR / artifact_filename
    if not art_path.is_file():
        raise FileNotFoundError(f"Bundled functional artifact missing: {art_path}")

    if verify_sha256:
        expected_size = int(art_meta["size_bytes"])
        expected_sha = str(art_meta["sha256"]).lower()
        actual_size = int(art_path.stat().st_size)
        if actual_size != expected_size:
            raise ValueError(
                f"Bundled functional artifact {artifact_filename!r} size mismatch: "
                f"{actual_size} != expected {expected_size}"
            )
        actual_sha = _sha256_file(art_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Bundled functional artifact {artifact_filename!r} SHA-256 mismatch: "
                f"{actual_sha} != expected {expected_sha}"
            )

    with gzip.open(art_path, mode="rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Artifact {artifact_filename!r} did not decode to a JSON object")
    return MappingProxyType(payload)


def _freeze_pathway_entries(
    raw_pathways: Mapping[str, Any],
    *,
    collection_id: str,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    Mapping[str, Mapping[str, float]],
    NDArray[np.int64],
    Mapping[str, str],
]:
    pathway_ids: list[str] = []
    pathway_names: list[str] = []
    pathway_genes: dict[str, Mapping[str, float]] = {}
    pathway_sizes: list[int] = []
    source_cols: dict[str, str] = {}

    for raw_pid, raw_entry in raw_pathways.items():
        pid = str(raw_pid).strip()
        if not pid:
            continue
        if not isinstance(raw_entry, Mapping):
            raise ValueError(f"Pathway {pid!r} in {collection_id!r} must be a mapping")
        pname = str(raw_entry.get("name", pid)).strip() or pid
        genes_raw = raw_entry.get("genes")
        gene_weights: dict[str, float] = {}
        if isinstance(genes_raw, list):
            for sym in genes_raw:
                clean = str(sym).strip().upper()
                if clean and clean not in gene_weights:
                    gene_weights[clean] = 1.0
        elif isinstance(genes_raw, Mapping):
            for sym, raw_w in genes_raw.items():
                clean = str(sym).strip().upper()
                if not clean:
                    continue
                w_val = float(raw_w)
                if math.isfinite(w_val) and w_val != 0.0:
                    gene_weights[clean] = w_val
        else:
            raise ValueError(f"Pathway {pid!r} genes field must be list or mapping")

        if not gene_weights:
            continue
        pathway_ids.append(pid)
        pathway_names.append(pname)
        pathway_genes[pid] = MappingProxyType(gene_weights)
        pathway_sizes.append(len(gene_weights))
        source_cols[pid] = collection_id

    sizes_arr = np.asarray(pathway_sizes, dtype=np.int64)
    sizes_arr.flags.writeable = False
    return (
        tuple(pathway_ids),
        tuple(pathway_names),
        MappingProxyType(pathway_genes),
        sizes_arr,
        MappingProxyType(source_cols),
    )


def _merge_collections(
    collection_id: str,
    parts: Sequence[FunctionalCollection],
) -> FunctionalCollection:
    if not parts:
        raise ValueError("Cannot merge an empty sequence of FunctionalCollection objects")

    pathway_ids: list[str] = []
    pathway_names: list[str] = []
    pathway_genes: dict[str, Mapping[str, float]] = {}
    pathway_sizes: list[int] = []
    source_cols: dict[str, str] = {}
    seen: set[str] = set()

    for part in parts:
        for idx, pid in enumerate(part.pathway_ids):
            if pid in seen:
                raise ValueError(
                    f"Duplicate pathway_id {pid!r} while merging composite collection "
                    f"{collection_id!r}"
                )
            seen.add(pid)
            pathway_ids.append(pid)
            pathway_names.append(part.pathway_names[idx])
            pathway_genes[pid] = part.pathway_genes[pid]
            pathway_sizes.append(int(part.pathway_sizes[idx]))
            source_cols[pid] = part.pathway_source_collections.get(pid, part.collection_id)

    licenses = list(dict.fromkeys(p.upstream_license for p in parts))
    attributions = list(dict.fromkeys(p.attribution for p in parts))
    tiers = {p.license_tier for p in parts}
    merged_tier: LicenseTier
    if "academic_nc" in tiers:
        merged_tier = "academic_nc"
    elif "local_import_only" in tiers:
        merged_tier = "local_import_only"
    else:
        merged_tier = "commercial_safe"

    sizes_arr = np.asarray(pathway_sizes, dtype=np.int64)
    sizes_arr.flags.writeable = False
    return FunctionalCollection(
        collection_id=collection_id,
        upstream_license=" + ".join(licenses),
        license_tier=merged_tier,
        attribution="; ".join(attributions),
        weighted=any(p.weighted for p in parts),
        pathway_ids=tuple(pathway_ids),
        pathway_names=tuple(pathway_names),
        pathway_genes=MappingProxyType(pathway_genes),
        pathway_sizes=sizes_arr,
        pathway_source_collections=MappingProxyType(source_cols),
    )


@functools.lru_cache(maxsize=16)
def _load_bundled_collection_cached(cleaned_name: str, verify_sha256: bool) -> FunctionalCollection:
    if cleaned_name in COMPOSITE_COLLECTION_ALIASES:
        parts = tuple(
            _load_bundled_collection_cached(member, verify_sha256)
            for member in COMPOSITE_COLLECTION_ALIASES[cleaned_name]
        )
        return _merge_collections(cleaned_name, parts)

    manifest = load_bundled_manifest()
    summary_map = manifest.get("collections_summary", {})
    if cleaned_name not in summary_map:
        available = sorted((*BUNDLED_COLLECTION_NAMES, *COMPOSITE_COLLECTION_ALIASES.keys()))
        raise ValueError(
            f"Unknown bundled functional collection {cleaned_name!r}; expected one of {available}"
        )
    col_summary = summary_map[cleaned_name]
    artifact_filename = str(col_summary["artifact"])
    artifact_payload = _load_bundled_artifact(artifact_filename, verify_sha256)

    collections_block = artifact_payload.get("collections", {})
    if cleaned_name not in collections_block:
        raise ValueError(
            f"Collection {cleaned_name!r} missing from artifact {artifact_filename!r}"
        )
    col_data = collections_block[cleaned_name]
    raw_tier = str(col_summary.get("license_tier", artifact_payload.get("license_tier", "")))
    if raw_tier not in ("commercial_safe", "local_import_only", "academic_nc"):
        raise ValueError(f"Invalid license_tier {raw_tier!r} for collection {cleaned_name!r}")
    license_tier = cast(LicenseTier, raw_tier)

    p_ids, p_names, p_genes, p_sizes, src_cols = _freeze_pathway_entries(
        col_data["pathways"],
        collection_id=cleaned_name,
    )
    return FunctionalCollection(
        collection_id=cleaned_name,
        upstream_license=str(col_data["upstream_license"]),
        license_tier=license_tier,
        attribution=str(col_data["attribution"]),
        weighted=bool(col_data.get("weighted", False)),
        pathway_ids=p_ids,
        pathway_names=p_names,
        pathway_genes=p_genes,
        pathway_sizes=p_sizes,
        pathway_source_collections=src_cols,
    )


def load_bundled_collection(
    name: str,
    *,
    verify_sha256: bool = True,
) -> FunctionalCollection:
    """Load a bundled ``commercial_safe`` functional collection with lazy artifact caching.

    Supported single collections: ``msigdb_hallmark``, ``progeny``,
    ``tf_regulons_ccby4``, ``reactome`` (lazy), ``wikipathways`` (lazy).
    Composite aliases: ``compact_primary`` (Hallmark + PROGENy, 64 pathways, frozen
    V2-Gate-F F4 default) and ``core_compact`` (Hallmark + PROGENy + TF regulons).
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Collection name must be a non-blank string (got {name!r})")
    return _load_bundled_collection_cached(name.strip().lower(), bool(verify_sha256))


def _derive_collection_id_from_path(path: Path) -> str:
    name = path.name
    for suffix in (
        ".gmt.gz",
        ".gmt.zip",
        ".tsv.gz",
        ".txt.gz",
        ".gmt",
        ".tsv",
        ".txt",
        ".gz",
        ".zip",
    ):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    cleaned = name.strip()
    return cleaned or "custom_collection"


def _read_text_lines_local(path: Path) -> list[str]:
    lower = path.name.lower()
    if lower.endswith(".gz"):
        with gzip.open(path, mode="rt", encoding="utf-8") as fh:
            return fh.readlines()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(path, mode="r") as zf:
            members = [info for info in zf.infolist() if not info.is_dir()]
            if not members:
                raise ValueError(f"ZIP archive {path} contains no files")
            gmt_members = [m for m in members if m.filename.lower().endswith(".gmt")]
            chosen = gmt_members[0] if gmt_members else members[0]
            return zf.read(chosen).decode("utf-8").splitlines()
    return path.read_text(encoding="utf-8").splitlines()


def load_gmt_collection(
    path: str | Path,
    *,
    collection_id: str | None = None,
    upstream_license: str = "custom_local",
    license_tier: LicenseTier = "commercial_safe",
    attribution: str = "User-supplied GMT",
) -> FunctionalCollection:
    """Load an unweighted gene-set collection from ``.gmt``, ``.gmt.gz``, or ``.gmt.zip``."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"GMT collection file not found: {file_path}")

    col_id = (
        collection_id.strip()
        if isinstance(collection_id, str) and collection_id.strip()
        else _derive_collection_id_from_path(file_path)
    )
    lines = _read_text_lines_local(file_path)

    pathway_ids: list[str] = []
    pathway_names: list[str] = []
    pathway_genes: dict[str, Mapping[str, float]] = {}
    pathway_sizes: list[int] = []
    source_cols: dict[str, str] = {}
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = raw_line.rstrip("\r\n").split("\t")
        if len(parts) < 3:
            raise ValueError(
                f"Malformed GMT line {line_no} in {file_path}: expected >= 3 tab-separated fields"
            )
        pid = parts[0].strip()
        desc = parts[1].strip()
        if not pid:
            raise ValueError(f"Blank pathway_id at line {line_no} in {file_path}")
        if pid in seen_ids:
            raise ValueError(f"Duplicate pathway_id {pid!r} at line {line_no} in {file_path}")

        gene_weights: dict[str, float] = {}
        for tok in parts[2:]:
            sym = tok.strip().upper()
            if sym and sym not in gene_weights:
                gene_weights[sym] = 1.0
        if not gene_weights:
            continue

        seen_ids.add(pid)
        desc_lower = desc.lower()
        is_placeholder_desc = (
            not desc
            or desc_lower.startswith(("http://", "https://"))
            or desc_lower in {"na", "n/a", "none", "null"}
        )
        pname = pid if is_placeholder_desc else desc
        pathway_ids.append(pid)
        pathway_names.append(pname)
        pathway_genes[pid] = MappingProxyType(gene_weights)
        pathway_sizes.append(len(gene_weights))
        source_cols[pid] = col_id

    if not pathway_ids:
        raise ValueError(f"GMT file {file_path} contained zero valid gene sets")

    sizes_arr = np.asarray(pathway_sizes, dtype=np.int64)
    sizes_arr.flags.writeable = False
    return FunctionalCollection(
        collection_id=col_id,
        upstream_license=upstream_license.strip() or "custom_local",
        license_tier=license_tier,
        attribution=attribution.strip() or "User-supplied GMT",
        weighted=False,
        pathway_ids=tuple(pathway_ids),
        pathway_names=tuple(pathway_names),
        pathway_genes=MappingProxyType(pathway_genes),
        pathway_sizes=sizes_arr,
        pathway_source_collections=MappingProxyType(source_cols),
    )


def load_weighted_tsv_collection(
    path: str | Path,
    *,
    collection_id: str | None = None,
    upstream_license: str = "custom_local",
    license_tier: LicenseTier = "commercial_safe",
    attribution: str = "User-supplied weighted TSV",
    has_header: bool | None = None,
) -> FunctionalCollection:
    """Load a weighted 3-column (``pathway\\tgene\\tweight``) TSV or ``.tsv.gz`` collection."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Weighted TSV collection file not found: {file_path}")

    col_id = (
        collection_id.strip()
        if isinstance(collection_id, str) and collection_id.strip()
        else _derive_collection_id_from_path(file_path)
    )
    lines = _read_text_lines_local(file_path)

    grouped: dict[str, dict[str, float]] = {}
    names_map: dict[str, str] = {}
    first_data_seen = False

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = raw_line.rstrip("\r\n").split("\t")
        if len(parts) < 3:
            raise ValueError(
                f"Malformed weighted TSV line {line_no} in {file_path}: "
                "expected at least 3 tab-separated columns (pathway, gene, weight)"
            )
        if not first_data_seen:
            first_data_seen = True
            if has_header is True:
                continue
            if has_header is None:
                try:
                    w_probe = float(parts[2].strip())
                    if not math.isfinite(w_probe):
                        raise ValueError("non-finite")
                except ValueError:
                    # Treat non-numeric first row as header row.
                    continue

        pid = parts[0].strip()
        gene = parts[1].strip().upper()
        if not pid or not gene:
            raise ValueError(
                f"Blank pathway or gene symbol at line {line_no} in {file_path}"
            )
        try:
            weight = float(parts[2].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric weight {parts[2]!r} at line {line_no} in {file_path}"
            ) from exc
        if not math.isfinite(weight):
            raise ValueError(
                f"Non-finite weight {parts[2]!r} at line {line_no} in {file_path}"
            )
        if weight == 0.0:
            continue
        bucket = grouped.setdefault(pid, {})
        bucket[gene] = weight
        if pid not in names_map:
            pname = parts[3].strip() if len(parts) >= 4 and parts[3].strip() else pid
            names_map[pid] = pname

    if not grouped:
        raise ValueError(f"Weighted TSV {file_path} contained zero valid nonzero edges")

    pathway_ids = tuple(grouped.keys())
    pathway_names = tuple(names_map[pid] for pid in pathway_ids)
    pathway_genes: Mapping[str, Mapping[str, float]] = MappingProxyType(
        {pid: MappingProxyType(gmap) for pid, gmap in grouped.items()}
    )
    sizes_arr = np.asarray([len(grouped[pid]) for pid in pathway_ids], dtype=np.int64)
    sizes_arr.flags.writeable = False
    source_cols: Mapping[str, str] = MappingProxyType({pid: col_id for pid in pathway_ids})

    return FunctionalCollection(
        collection_id=col_id,
        upstream_license=upstream_license.strip() or "custom_local",
        license_tier=license_tier,
        attribution=attribution.strip() or "User-supplied weighted TSV",
        weighted=True,
        pathway_ids=pathway_ids,
        pathway_names=pathway_names,
        pathway_genes=pathway_genes,
        pathway_sizes=sizes_arr,
        pathway_source_collections=source_cols,
    )


def build_weight_matrix(
    collection: FunctionalCollection,
    genes: Sequence[str],
) -> tuple[sparse.csc_matrix, NDArray[np.int64]]:
    """Align ``collection`` onto ``genes`` (case-insensitive uppercase) as CSC ``(G, P)``.

    Returns ``(W_csc, pathway_total_sizes)`` where ``pathway_total_sizes`` preserves the
    full pre-intersection pathway size for accurate Tara coverage fractions.
    """
    n_genes = len(genes)
    n_pathways = len(collection.pathway_ids)
    gene_to_row: dict[str, int] = {}
    for row_idx, sym in enumerate(genes):
        key = str(sym).strip().upper()
        if key and key not in gene_to_row:
            gene_to_row[key] = row_idx

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for p_idx, pid in enumerate(collection.pathway_ids):
        gene_map = collection.pathway_genes[pid]
        for g_sym, weight in gene_map.items():
            r_idx = gene_to_row.get(g_sym.upper())
            if r_idx is not None and math.isfinite(weight) and weight != 0.0:
                rows.append(r_idx)
                cols.append(p_idx)
                data.append(float(weight))

    if data:
        w_csc = sparse.csc_matrix(
            (
                np.asarray(data, dtype=np.float64),
                (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
            ),
            shape=(n_genes, n_pathways),
            dtype=np.float64,
        )
        w_csc.sum_duplicates()
        w_csc.eliminate_zeros()
        w_csc.sort_indices()
    else:
        w_csc = sparse.csc_matrix((n_genes, n_pathways), dtype=np.float64)

    total_sizes = np.array(collection.pathway_sizes, dtype=np.int64, copy=True)
    return w_csc, total_sizes


__all__ = [
    "BUNDLED_COLLECTION_NAMES",
    "BUNDLED_DATA_DIR",
    "BUNDLED_MANIFEST_PATH",
    "COMPOSITE_COLLECTION_ALIASES",
    "FunctionalCollection",
    "build_weight_matrix",
    "bundled_manifest_sha256",
    "load_bundled_collection",
    "load_bundled_manifest",
    "load_gmt_collection",
    "load_weighted_tsv_collection",
    "verify_bundled_collections_integrity",
]
