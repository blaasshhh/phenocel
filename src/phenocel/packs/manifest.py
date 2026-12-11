"""Pack v2 manifest schema, exceptions, and strict SHA-256 integrity verification.

DAG invariant: imports ONLY Python stdlib, ``pydantic``, and ``phenocel.schemas``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from phenocel.schemas import EvidenceTier, LicenseTier

PACK_SCHEMA_VERSION: Final[Literal["2.0"]] = "2.0"
MISSING_ENCODING_TARA: Final[Literal["ieee754_nan_not_measured"]] = "ieee754_nan_not_measured"

REQUIRED_PACK_V2_FILES: Final[tuple[str, ...]] = (
    "gene_metadata.parquet",
    "metadata.parquet",
    "basal_expr.npz",
    "layers/gene_de.npy",
    "null_distributions.npz",
)

OPTIONAL_LAYER_FILES: Final[Mapping[str, str]] = {
    "cell_line_stats": "layers/cell_line_stats.npz",
    "pathway_activity": "layers/pathway_activity.npy",
    "phenotype_viability": "layers/phenotype_viability.parquet",
    "stage1_ranks": "layers/stage1_ranks.npz",
}

CANONICAL_LAYER_FILES: Final[Mapping[str, str]] = {
    "gene_de": "layers/gene_de.npy",
    **OPTIONAL_LAYER_FILES,
}

VALID_LAYER_NAMES: Final[frozenset[str]] = frozenset(CANONICAL_LAYER_FILES.keys())

_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_STRICT_FROZEN_CONFIG = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class PackError(RuntimeError):
    """Base exception for PhenoCel Pack v2 operations."""


class PackNotAvailableError(PackError, FileNotFoundError):
    """Raised when a requested pack or version is not available locally or remotely."""


class PackIntegrityError(PackError, ValueError):
    """Raised when a pack fails manifest validation, size, or SHA-256 verification."""


class PackLicenseError(PackError, PermissionError):
    """Raised when a license policy blocks loading or downloading a pack."""


class PackCoverageError(PackError, KeyError):
    """Raised on missing requested cell line, dose, gene, or layer (zero silent substitution)."""


@dataclass(frozen=True, slots=True)
class PackIntegrityReport:
    """Structured integrity verification result for a local Pack v2 directory."""

    pack_id: str
    version: str
    pack_dir: Path
    mode: Literal["sizes", "sha256"]
    mismatches: tuple[str, ...]
    ok: bool


def validate_pack_segment(value: str, *, label: str) -> str:
    """Validate a single safe filesystem path segment (pack_id or version)."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string (got {type(value).__name__})")
    cleaned = value.strip()
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or "\x00" in cleaned
        or cleaned in (".", "..")
        or Path(cleaned).name != cleaned
        or not _SEGMENT_RE.match(cleaned)
    ):
        raise ValueError(
            f"Invalid {label} {value!r}: must match {_SEGMENT_RE.pattern!r} "
            "with no path separators or traversal segments"
        )
    return cleaned


def validate_relative_artifact_key(rel_key: str) -> str:
    """Validate a POSIX relative artifact path inside a pack directory (anti-traversal)."""
    if not isinstance(rel_key, str):
        raise ValueError(f"artifact path key must be a string (got {type(rel_key).__name__})")
    cleaned = rel_key.strip()
    if (
        not cleaned
        or cleaned.startswith("/")
        or cleaned.startswith("\\")
        or "\\" in cleaned
        or "\x00" in cleaned
        or ":" in cleaned
    ):
        raise ValueError(f"Invalid relative artifact path {rel_key!r}")
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(
            f"Invalid relative artifact path with traversal or empty segment: {rel_key!r}"
        )
    return cleaned


def resolve_artifact_path(pack_dir: Path, rel_key: str) -> Path:
    """Resolve ``rel_key`` strictly inside ``pack_dir`` (rejecting traversal & symlink escapes)."""
    safe_key = validate_relative_artifact_key(rel_key)
    root_resolved = pack_dir.resolve()
    target = (pack_dir / safe_key).resolve()
    if not target.is_relative_to(root_resolved):
        raise PackIntegrityError(
            f"Artifact path {rel_key!r} escapes pack directory {pack_dir}"
        )
    return target


def validate_sha256_hex(digest: str, *, label: str = "sha256") -> str:
    """Normalize and validate a lowercase 64-character hexadecimal SHA-256 digest."""
    if not isinstance(digest, str):
        raise ValueError(f"{label} must be a string (got {type(digest).__name__})")
    cleaned = digest.strip().lower()
    if not _SHA256_HEX_RE.match(cleaned):
        raise ValueError(
            f"{label} must be a 64-character lowercase hexadecimal SHA-256 digest (got {digest!r})"
        )
    return cleaned


def validate_sha256_optional(digest: str | None, *, label: str = "sha256") -> str | None:
    """Validate an optional SHA-256 hex digest."""
    if digest is None:
        return None
    return validate_sha256_hex(digest, label=label)


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of ``path`` in 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_non_blank(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string")
    return stripped


class PackManifest(BaseModel):
    """Canonical Pack v2 ``manifest.json`` schema (``schema_version='2.0'``)."""

    model_config = _STRICT_FROZEN_CONFIG

    schema_version: Literal["2.0"] = PACK_SCHEMA_VERSION
    pack_id: str
    version: str
    evidence_tier: EvidenceTier
    license_tier: LicenseTier
    upstream_license: str
    attribution: str
    n_perturbations: int = Field(ge=1)
    n_genes: int = Field(ge=1)
    cell_lines: list[str] = Field(default_factory=list)
    doses_um: list[float] = Field(default_factory=list)
    layers_available: list[str] = Field(default_factory=lambda: ["gene_de"])
    missing_encoding: Literal["ieee754_nan_not_measured"] = MISSING_ENCODING_TARA
    gene_de_dtype: Literal["float16", "float32"] = "float16"
    sanitized_nonfinite_audit: dict[str, Any]
    szalai_panel: dict[str, Any] = Field(default_factory=dict)
    null_config: dict[str, Any] = Field(default_factory=dict)
    file_sizes_bytes: dict[str, int]
    sha256_map: dict[str, str]
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    extra_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("pack_id", mode="after")
    @classmethod
    def _validate_pack_id(cls, value: str) -> str:
        return validate_pack_segment(value, label="pack_id")

    @field_validator("version", mode="after")
    @classmethod
    def _validate_version(cls, value: str) -> str:
        return validate_pack_segment(value, label="version")

    @field_validator("upstream_license", "attribution", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("cell_lines", mode="after")
    @classmethod
    def _validate_cell_lines(cls, values: list[str]) -> list[str]:
        cleaned = [_require_non_blank(item, "cell_lines") for item in values]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("cell_lines must not contain duplicate entries")
        return cleaned

    @field_validator("doses_um", mode="after")
    @classmethod
    def _validate_doses(cls, values: list[float]) -> list[float]:
        for dose in values:
            if dose <= 0.0:
                raise ValueError(f"doses_um entries must be strictly positive (got {dose})")
        return values

    @field_validator("layers_available", mode="after")
    @classmethod
    def _validate_layers(cls, values: list[str]) -> list[str]:
        cleaned = [_require_non_blank(item, "layers_available") for item in values]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("layers_available must not contain duplicates")
        unknown = [layer for layer in cleaned if layer not in VALID_LAYER_NAMES]
        if unknown:
            raise ValueError(
                f"layers_available contains unsupported layer names {unknown}; "
                f"allowed: {sorted(VALID_LAYER_NAMES)}"
            )
        if "gene_de" not in cleaned:
            raise ValueError("layers_available must always include 'gene_de'")
        return cleaned

    @field_validator("file_sizes_bytes", mode="after")
    @classmethod
    def _validate_file_sizes(cls, mapping: dict[str, int]) -> dict[str, int]:
        out: dict[str, int] = {}
        for key, size in mapping.items():
            safe_key = validate_relative_artifact_key(key)
            if isinstance(size, bool) or size < 0:
                raise ValueError(f"Invalid file size for {safe_key!r}: {size!r}")
            out[safe_key] = int(size)
        return out

    @field_validator("sha256_map", mode="after")
    @classmethod
    def _validate_sha256_map(cls, mapping: dict[str, str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for key, digest in mapping.items():
            safe_key = validate_relative_artifact_key(key)
            out[safe_key] = validate_sha256_hex(digest, label=f"sha256_map[{safe_key!r}]")
        return out

    @model_validator(mode="after")
    def _validate_artifact_maps_consistency(self) -> PackManifest:
        size_keys = set(self.file_sizes_bytes.keys())
        sha_keys = set(self.sha256_map.keys())
        if size_keys != sha_keys:
            only_sizes = sorted(size_keys - sha_keys)
            only_sha = sorted(sha_keys - size_keys)
            raise ValueError(
                "file_sizes_bytes and sha256_map keys must match exactly "
                f"(only in sizes={only_sizes}, only in sha256={only_sha})"
            )

        required_keys = set(REQUIRED_PACK_V2_FILES)
        for layer in self.layers_available:
            required_keys.add(CANONICAL_LAYER_FILES[layer])

        missing = sorted(required_keys - sha_keys)
        if missing:
            raise ValueError(
                f"manifest artifact maps are missing required files for declared layers: {missing}"
            )
        return self

    def expected_artifact_files(self) -> tuple[str, ...]:
        """Return sorted relative POSIX paths declared in ``sha256_map``."""
        return tuple(sorted(self.sha256_map.keys()))


def load_manifest_json(manifest_path: Path) -> PackManifest:
    """Read and strictly validate a Pack v2 ``manifest.json`` file."""
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PackIntegrityError(
            f"Failed to read or parse manifest.json at {manifest_path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise PackIntegrityError(f"manifest.json at {manifest_path} must decode to a JSON object")
    try:
        return PackManifest.model_validate(raw)
    except Exception as exc:
        raise PackIntegrityError(
            f"Invalid Pack v2 manifest.json at {manifest_path}: {exc}"
        ) from exc


def collect_pack_mismatches(
    pack_dir: Path,
    manifest: PackManifest,
    *,
    full_sha256: bool = True,
) -> list[str]:
    """Compare on-disk pack files against ``manifest.file_sizes_bytes`` and ``sha256_map``."""
    mismatches: list[str] = []
    for rel_key in manifest.expected_artifact_files():
        try:
            fpath = resolve_artifact_path(pack_dir, rel_key)
        except (PackIntegrityError, ValueError) as exc:
            mismatches.append(f"{rel_key}:path_error:{exc}")
            continue
        if not fpath.is_file():
            mismatches.append(f"{rel_key}:missing_file")
            continue
        expected_size = manifest.file_sizes_bytes[rel_key]
        actual_size = int(fpath.stat().st_size)
        if actual_size != expected_size:
            mismatches.append(
                f"{rel_key}:size_mismatch:expected={expected_size},actual={actual_size}"
            )
            continue
        if full_sha256:
            expected_sha = manifest.sha256_map[rel_key]
            actual_sha = sha256_file(fpath)
            if actual_sha != expected_sha:
                mismatches.append(
                    f"{rel_key}:sha256_mismatch:expected={expected_sha},actual={actual_sha}"
                )
    return mismatches


def verify_pack_integrity(
    pack_dir: Path,
    *,
    full_sha256: bool = True,
    expected_manifest_sha256: str | None = None,
) -> PackIntegrityReport:
    """Verify a local Pack v2 directory against its ``manifest.json`` (zero network I/O)."""
    resolved_dir = Path(pack_dir)
    mode: Literal["sizes", "sha256"] = "sha256" if full_sha256 else "sizes"
    manifest_path = resolved_dir / "manifest.json"
    mismatches: list[str] = []

    if not manifest_path.is_file():
        return PackIntegrityReport(
            pack_id="<unknown>",
            version="<unknown>",
            pack_dir=resolved_dir,
            mode=mode,
            mismatches=("manifest.json:missing_file",),
            ok=False,
        )

    expected_sha = validate_sha256_optional(
        expected_manifest_sha256, label="expected_manifest_sha256"
    )
    if expected_sha is not None:
        actual_manifest_sha = sha256_file(manifest_path)
        if actual_manifest_sha != expected_sha:
            mismatches.append(
                f"manifest.json:sha256_mismatch:expected={expected_sha},actual={actual_manifest_sha}"
            )

    try:
        manifest = load_manifest_json(manifest_path)
    except PackIntegrityError as exc:
        mismatches.append(f"manifest.json:validation_error:{exc}")
        return PackIntegrityReport(
            pack_id="<invalid>",
            version="<invalid>",
            pack_dir=resolved_dir,
            mode=mode,
            mismatches=tuple(mismatches),
            ok=False,
        )

    mismatches.extend(collect_pack_mismatches(resolved_dir, manifest, full_sha256=full_sha256))
    return PackIntegrityReport(
        pack_id=manifest.pack_id,
        version=manifest.version,
        pack_dir=resolved_dir,
        mode=mode,
        mismatches=tuple(mismatches),
        ok=(len(mismatches) == 0),
    )


__all__ = [
    "CANONICAL_LAYER_FILES",
    "MISSING_ENCODING_TARA",
    "OPTIONAL_LAYER_FILES",
    "PACK_SCHEMA_VERSION",
    "PackCoverageError",
    "PackError",
    "PackIntegrityError",
    "PackIntegrityReport",
    "PackLicenseError",
    "PackManifest",
    "PackNotAvailableError",
    "REQUIRED_PACK_V2_FILES",
    "VALID_LAYER_NAMES",
    "collect_pack_mismatches",
    "load_manifest_json",
    "resolve_artifact_path",
    "sha256_file",
    "validate_pack_segment",
    "validate_relative_artifact_key",
    "validate_sha256_hex",
    "validate_sha256_optional",
    "verify_pack_integrity",
]
