"""Local index registry, lazy verified download, and SHA-256 integrity checks.

DAG invariant: imports ONLY Python stdlib and ``phenocel.schemas``, plus a lazy
import of ``huggingface_hub.hf_hub_download`` strictly inside
``IndexRegistry.ensure_local`` when a required artifact is missing locally.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from phenocel.schemas import ContextId

DEFAULT_INDEX_VERSION: Final[str] = "v0.1"
DEFAULT_INDEX_REPO_ID: Final[str] = "blaasshhh/phenocel-indices"

INDEX_ARTIFACT_FILES: Final[tuple[str, ...]] = (
    "manifest.json",
    "metadata.parquet",
    "stage1_ranks.npz",
    "stage2_lfc.npy",
    "null_distributions.npz",
)

_DATA_ARTIFACT_FILES: Final[tuple[str, ...]] = (
    "metadata.parquet",
    "stage1_ranks.npz",
    "stage2_lfc.npy",
    "null_distributions.npz",
)

VALID_CONTEXT_IDS: Final[tuple[ContextId, ...]] = ("tahoe_solid", "k562_aligned")

ENV_CACHE_DIR: Final[str] = "PHENOCEL_CACHE_DIR"
ENV_INDEX_ROOT: Final[str] = "PHENOCEL_INDEX_ROOT"
ENV_INDEX_REPO_ID: Final[str] = "PHENOCEL_INDEX_REPO_ID"
ENV_OFFLINE: Final[str] = "PHENOCEL_OFFLINE"

PINNED_MANIFEST_SHA256: Final[Mapping[str, Mapping[str, str]]] = {
    "v0.1": {
        "tahoe_solid": "187427285eb4da09f7e2d0d49b5f419a9ed72fa64da69e6637cbc53ab0e945b5",
        "k562_aligned": "004f87204adfc7a3b01aa6f65fc3f6bed40a76a54c3841759079ca424c1091ec",
    }
}

_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_TRUTHY_ENV_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_DISABLED_REPO_ENV_VALUES: Final[frozenset[str]] = frozenset({"", "none", "disabled", "off"})


class IndexNotAvailableError(FileNotFoundError):
    """Raised when an index artifact is missing locally and cannot be fetched."""


class IndexIntegrityError(ValueError):
    """Raised when an index artifact fails manifest, size, or SHA-256 verification."""


@dataclass(frozen=True)
class IntegrityReport:
    """Structured integrity verification result for a local context index."""

    context_id: ContextId
    context_dir: Path
    mode: Literal["sizes", "sha256"]
    mismatches: tuple[str, ...]
    ok: bool


def _is_env_truthy(var_name: str) -> bool:
    """Return True when an environment variable is set to a truthy toggle value."""
    raw = os.environ.get(var_name)
    return raw is not None and raw.strip().lower() in _TRUTHY_ENV_VALUES


def _validate_context_id(context_id: str) -> ContextId:
    """Validate that ``context_id`` is a supported PhenoCel context identifier."""
    if context_id == "tahoe_solid":
        return "tahoe_solid"
    if context_id == "k562_aligned":
        return "k562_aligned"
    raise ValueError(
        f"Unsupported context_id {context_id!r}; expected one of {VALID_CONTEXT_IDS}"
    )


def _validate_version(version: str) -> str:
    """Validate an index version tag against empty strings and path traversal."""
    if not isinstance(version, str):
        raise ValueError(f"version must be a string (got {type(version).__name__})")
    cleaned = version.strip()
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or "\x00" in cleaned
        or cleaned in (".", "..")
        or Path(cleaned).name != cleaned
    ):
        raise ValueError(
            f"Invalid index version {version!r}: must be a non-empty single path segment"
        )
    return cleaned


def _validate_sha256_optional(digest: str | None, *, label: str = "sha256") -> str | None:
    """Normalize and validate an optional lowercase 64-character hex SHA-256 digest."""
    if digest is None:
        return None
    if not isinstance(digest, str):
        raise ValueError(f"{label} must be a hex string (got {type(digest).__name__})")
    cleaned = digest.strip().lower()
    if not _SHA256_HEX_RE.match(cleaned):
        raise ValueError(
            f"{label} must be a 64-character hexadecimal SHA-256 digest (got {digest!r})"
        )
    return cleaned


def default_cache_dir() -> Path:
    """Return the PhenoCel local cache root (``$PHENOCEL_CACHE_DIR`` or ``~/.cache/phenocel``)."""
    env_dir = os.environ.get(ENV_CACHE_DIR)
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip()).expanduser()
    return Path.home() / ".cache" / "phenocel"


def resolve_indices_root(root: str | Path | None = None) -> Path:
    """Resolve the local indices root with precedence: arg > ``$PHENOCEL_INDEX_ROOT`` > cache."""
    if root is not None:
        if isinstance(root, str) and not root.strip():
            raise ValueError("root path must not be blank")
        return Path(root).expanduser()
    env_root = os.environ.get(ENV_INDEX_ROOT)
    if env_root is not None and env_root.strip():
        return Path(env_root.strip()).expanduser()
    return default_cache_dir() / "indices"


def sha256_file(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``path`` in 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest_dict(manifest_path: Path) -> dict[str, Any]:
    """Read and parse ``manifest.json``, raising ``IndexIntegrityError`` on corruption."""
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise IndexIntegrityError(
            f"Failed to parse manifest.json at {manifest_path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise IndexIntegrityError(
            f"manifest.json at {manifest_path} must decode to a JSON object"
        )
    return raw


def _collect_size_mismatches(ctx_dir: Path, manifest: Mapping[str, Any]) -> list[str]:
    """Compare on-disk artifact byte sizes against ``manifest['file_sizes_bytes']``."""
    mismatches: list[str] = []
    sizes_map = manifest.get("file_sizes_bytes")
    if not isinstance(sizes_map, Mapping):
        return ["manifest.json:missing_or_invalid_file_sizes_bytes"]

    for fname in _DATA_ARTIFACT_FILES:
        if fname not in sizes_map:
            mismatches.append(f"{fname}:missing_in_file_sizes_bytes")
            continue
        expected_raw = sizes_map[fname]
        if isinstance(expected_raw, bool) or not isinstance(expected_raw, int) or expected_raw < 0:
            mismatches.append(f"{fname}:invalid_expected_size:{expected_raw!r}")
            continue
        fpath = ctx_dir / fname
        if not fpath.is_file():
            mismatches.append(f"{fname}:missing_file")
            continue
        actual_size = int(fpath.stat().st_size)
        if actual_size != expected_raw:
            mismatches.append(f"{fname}:size_mismatch:expected={expected_raw},actual={actual_size}")

    return mismatches


def _collect_sha256_mismatches(ctx_dir: Path, manifest: Mapping[str, Any]) -> list[str]:
    """Compare on-disk artifact SHA-256 digests against ``manifest['sha256_map']``."""
    mismatches: list[str] = []
    sha_map = manifest.get("sha256_map")
    if not isinstance(sha_map, Mapping):
        return ["manifest.json:missing_or_invalid_sha256_map"]

    for fname in _DATA_ARTIFACT_FILES:
        expected_raw = sha_map.get(fname)
        if not isinstance(expected_raw, str):
            mismatches.append(f"{fname}:missing_in_sha256_map")
            continue
        expected_norm = expected_raw.strip().lower()
        if not _SHA256_HEX_RE.match(expected_norm):
            mismatches.append(f"{fname}:invalid_expected_sha256:{expected_raw!r}")
            continue
        fpath = ctx_dir / fname
        if not fpath.is_file():
            mismatches.append(f"{fname}:missing_file")
            continue
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_norm:
            mismatches.append(
                f"{fname}:sha256_mismatch:expected={expected_norm},actual={actual_sha}"
            )

    return mismatches


class IndexRegistry:
    """Manages local versioned PhenoCel indices with trust-anchored lazy downloads.

    Remote repository resolution follows deterministic precedence:
    1. Explicit ``repo_id`` argument (non-blank string).
    2. ``$PHENOCEL_INDEX_REPO_ID`` environment variable (setting ``""``, ``"none"``,
       ``"disabled"``, or ``"off"`` explicitly opts out of remote downloads without
       requiring ``offline=True``).
    3. ``DEFAULT_INDEX_REPO_ID`` (``"blaasshhh/phenocel-indices"``).
    """

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        version: str = DEFAULT_INDEX_VERSION,
        repo_id: str | None = None,
        offline: bool | None = None,
        token: str | None = None,
        download_fn: Callable[..., str] | None = None,
        expected_manifest_sha256: str | None = None,
        allow_unpinned_manifest: bool = False,
    ) -> None:
        self._root: Path = resolve_indices_root(root)
        self._version: str = _validate_version(version)

        if repo_id is not None:
            cleaned_repo = repo_id.strip()
            if not cleaned_repo:
                raise ValueError("repo_id must not be blank when explicitly provided")
            self._repo_id: str | None = cleaned_repo
        elif ENV_INDEX_REPO_ID in os.environ:
            raw_env = os.environ[ENV_INDEX_REPO_ID].strip()
            if raw_env.lower() in _DISABLED_REPO_ENV_VALUES:
                self._repo_id = None
            else:
                self._repo_id = raw_env
        else:
            self._repo_id = DEFAULT_INDEX_REPO_ID

        self._offline_override: bool | None = None if offline is None else bool(offline)
        self._token: str | None = token
        self._download_fn: Callable[..., str] | None = download_fn
        self._expected_manifest_sha256: str | None = _validate_sha256_optional(
            expected_manifest_sha256, label="expected_manifest_sha256"
        )
        self._allow_unpinned_manifest: bool = bool(allow_unpinned_manifest)

    @property
    def root(self) -> Path:
        """Local root directory storing versioned indices."""
        return self._root

    @property
    def version(self) -> str:
        """Index release tag (e.g. ``'v0.1'``)."""
        return self._version

    @property
    def repo_id(self) -> str | None:
        """Configured Hugging Face Datasets repo ID (defaults to ``DEFAULT_INDEX_REPO_ID``)."""
        return self._repo_id

    @property
    def offline(self) -> bool:
        """Return True if network downloads are disabled via argument or environment."""
        if self._offline_override is not None:
            return self._offline_override
        return _is_env_truthy(ENV_OFFLINE) or _is_env_truthy("HF_HUB_OFFLINE")

    def context_dir(self, context_id: ContextId) -> Path:
        """Return ``<root>/<version>/<context_id>`` after validating ``context_id``."""
        validated = _validate_context_id(context_id)
        return self._root / self._version / validated

    def missing_files(self, context_id: ContextId) -> tuple[str, ...]:
        """Return missing required artifact filenames for ``context_id``."""
        ctx_dir = self.context_dir(context_id)
        return tuple(fname for fname in INDEX_ARTIFACT_FILES if not (ctx_dir / fname).is_file())

    def is_local_complete(self, context_id: ContextId) -> bool:
        """Return True if all 5 required artifacts exist locally for ``context_id``."""
        return not self.missing_files(context_id)

    def list_local_contexts(self) -> tuple[ContextId, ...]:
        """Return all valid context IDs currently complete under ``<root>/<version>/``."""
        return tuple(ctx for ctx in VALID_CONTEXT_IDS if self.is_local_complete(ctx))

    def _resolve_pinned_manifest_sha256(
        self,
        context_id: ContextId,
        override_sha256: str | None = None,
    ) -> str | None:
        """Resolve pinned SHA-256 trust anchor for ``(version, context_id)``."""
        explicit = _validate_sha256_optional(override_sha256, label="expected_manifest_sha256")
        if explicit is not None:
            return explicit
        if self._expected_manifest_sha256 is not None:
            return self._expected_manifest_sha256
        return PINNED_MANIFEST_SHA256.get(self._version, {}).get(context_id)

    def verify(
        self,
        context_id: ContextId,
        *,
        full: bool = True,
        verify_pinned_manifest: bool = False,
        expected_manifest_sha256: str | None = None,
    ) -> IntegrityReport:
        """Verify local artifacts for ``context_id`` without triggering network I/O."""
        validated = _validate_context_id(context_id)
        ctx_dir = self.context_dir(validated)
        mode: Literal["sizes", "sha256"] = "sha256" if full else "sizes"
        mismatches: list[str] = []

        missing = self.missing_files(validated)
        if missing:
            mismatches.extend(f"{fname}:missing_file" for fname in missing)
            return IntegrityReport(
                context_id=validated,
                context_dir=ctx_dir,
                mode=mode,
                mismatches=tuple(mismatches),
                ok=False,
            )

        manifest_path = ctx_dir / "manifest.json"
        explicit_override = _validate_sha256_optional(
            expected_manifest_sha256, label="expected_manifest_sha256"
        )
        if verify_pinned_manifest or explicit_override is not None:
            pinned = self._resolve_pinned_manifest_sha256(validated, explicit_override)
            if pinned is None:
                mismatches.append(
                    f"manifest.json:unpinned_manifest_sha256:{self._version}/{validated}"
                )
            else:
                actual_manifest_sha = sha256_file(manifest_path)
                if actual_manifest_sha != pinned:
                    mismatches.append(
                        f"manifest.json:sha256_mismatch:"
                        f"expected={pinned},actual={actual_manifest_sha}"
                    )

        try:
            manifest = _load_manifest_dict(manifest_path)
        except IndexIntegrityError as exc:
            mismatches.append(f"manifest.json:parse_error:{exc}")
            return IntegrityReport(
                context_id=validated,
                context_dir=ctx_dir,
                mode=mode,
                mismatches=tuple(mismatches),
                ok=False,
            )

        manifest_ctx = manifest.get("context_id")
        if manifest_ctx != validated:
            mismatches.append(
                f"manifest.json:context_id_mismatch:expected={validated},actual={manifest_ctx!r}"
            )

        mismatches.extend(_collect_size_mismatches(ctx_dir, manifest))
        if full:
            mismatches.extend(_collect_sha256_mismatches(ctx_dir, manifest))

        return IntegrityReport(
            context_id=validated,
            context_dir=ctx_dir,
            mode=mode,
            mismatches=tuple(mismatches),
            ok=(len(mismatches) == 0),
        )

    def ensure_local(
        self,
        context_id: ContextId,
        *,
        verify_sha256: bool = False,
        expected_manifest_sha256: str | None = None,
        allow_unpinned_manifest: bool | None = None,
    ) -> Path:
        """Ensure all 5 artifacts for ``context_id`` are present locally and verified.

        Zero network activity occurs when all 5 files already exist locally. When any
        artifact is missing, enforces the D2 SHA-256 trust anchor on ``manifest.json``
        prior to downloading and deletes any downloaded file whose digest fails.
        """
        validated = _validate_context_id(context_id)
        ctx_dir = self.context_dir(validated)
        explicit_sha = _validate_sha256_optional(
            expected_manifest_sha256, label="expected_manifest_sha256"
        )
        effective_explicit_sha = (
            explicit_sha if explicit_sha is not None else self._expected_manifest_sha256
        )

        missing = self.missing_files(validated)

        # Fast path: all 5 artifacts present locally -> strictly zero network.
        if not missing:
            manifest_path = ctx_dir / "manifest.json"
            if effective_explicit_sha is not None:
                actual_manifest_sha = sha256_file(manifest_path)
                if actual_manifest_sha != effective_explicit_sha:
                    raise IndexIntegrityError(
                        f"Local manifest.json SHA-256 mismatch for {self._version}/{validated}: "
                        f"expected {effective_explicit_sha}, got {actual_manifest_sha}"
                    )
            manifest = _load_manifest_dict(manifest_path)
            if manifest.get("context_id") != validated:
                raise IndexIntegrityError(
                    f"Local manifest.json context_id mismatch at {manifest_path}: "
                    f"expected {validated!r}, got {manifest.get('context_id')!r}"
                )
            size_mismatches = _collect_size_mismatches(ctx_dir, manifest)
            if size_mismatches:
                raise IndexIntegrityError(
                    f"Local index size verification failed for {self._version}/{validated}: "
                    f"{'; '.join(size_mismatches)}"
                )
            if verify_sha256:
                sha_mismatches = _collect_sha256_mismatches(ctx_dir, manifest)
                if sha_mismatches:
                    raise IndexIntegrityError(
                        f"Local index SHA-256 verification failed for {self._version}/{validated}: "
                        f"{'; '.join(sha_mismatches)}"
                    )
            return ctx_dir

        # Missing artifacts path: check offline mode, repo_id, and D2 trust anchor BEFORE network.
        if self.offline:
            raise IndexNotAvailableError(
                f"Index '{self._version}/{validated}' is incomplete in offline mode "
                f"(missing: {', '.join(missing)}) under {ctx_dir}. "
                f"Point {ENV_INDEX_ROOT} to a complete local index directory "
                f"or unset {ENV_OFFLINE}."
            )

        if self._repo_id is None:
            raise IndexNotAvailableError(
                f"Index '{self._version}/{validated}' is missing local artifacts "
                f"({', '.join(missing)}) and remote Hugging Face downloads are disabled "
                f"(repo_id is None). Pass repo_id='<owner>/<repo>' to IndexRegistry, "
                f"unset or configure {ENV_INDEX_REPO_ID} (default: {DEFAULT_INDEX_REPO_ID!r}; "
                f"opt out via {ENV_INDEX_REPO_ID}='' or offline=True), "
                f"or set {ENV_INDEX_ROOT} to a complete local index directory."
            )

        allow_unpinned = (
            self._allow_unpinned_manifest
            if allow_unpinned_manifest is None
            else bool(allow_unpinned_manifest)
        )
        pinned_sha = self._resolve_pinned_manifest_sha256(validated, explicit_sha)
        if pinned_sha is None and not allow_unpinned:
            raise IndexIntegrityError(
                f"Refusing to download unpinned manifest for '{self._version}/{validated}': "
                "no pinned SHA-256 digest is registered for this version/context. "
                "Provide expected_manifest_sha256=<64-hex> or pass allow_unpinned_manifest=True."
            )

        dl_fn: Callable[..., str]
        if self._download_fn is not None:
            dl_fn = self._download_fn
        else:
            from huggingface_hub import hf_hub_download

            dl_fn = hf_hub_download

        self._root.mkdir(parents=True, exist_ok=True)
        ctx_dir.mkdir(parents=True, exist_ok=True)

        repo_id_str = self._repo_id

        def _fetch(fname: str) -> Path:
            remote_name = f"{self._version}/{validated}/{fname}"
            dl_fn(
                repo_id=repo_id_str,
                filename=remote_name,
                repo_type="dataset",
                revision=self._version,
                local_dir=str(self._root),
                token=self._token,
            )
            target_path = ctx_dir / fname
            if not target_path.is_file():
                raise IndexNotAvailableError(
                    f"Download handler did not materialize expected artifact at {target_path}"
                )
            return target_path

        # Step 1: Fetch (if missing) and trust-anchor verify manifest.json first.
        manifest_path = ctx_dir / "manifest.json"
        manifest_downloaded = "manifest.json" in missing
        if manifest_downloaded:
            _fetch("manifest.json")

        if pinned_sha is not None:
            actual_manifest_sha = sha256_file(manifest_path)
            if actual_manifest_sha != pinned_sha:
                if manifest_downloaded:
                    manifest_path.unlink(missing_ok=True)
                raise IndexIntegrityError(
                    f"Manifest SHA-256 trust-anchor mismatch for {self._version}/{validated}: "
                    f"expected {pinned_sha}, got {actual_manifest_sha}"
                )

        try:
            manifest = _load_manifest_dict(manifest_path)
        except IndexIntegrityError:
            if manifest_downloaded:
                manifest_path.unlink(missing_ok=True)
            raise

        if manifest.get("context_id") != validated:
            if manifest_downloaded:
                manifest_path.unlink(missing_ok=True)
            raise IndexIntegrityError(
                f"Downloaded manifest.json context_id mismatch: "
                f"expected {validated!r}, got {manifest.get('context_id')!r}"
            )

        sha_map_raw = manifest.get("sha256_map")
        if not isinstance(sha_map_raw, Mapping):
            if manifest_downloaded:
                manifest_path.unlink(missing_ok=True)
            raise IndexIntegrityError(
                f"manifest.json for {self._version}/{validated} is missing a valid 'sha256_map'"
            )

        # Step 2: Fetch each missing data artifact and verify SHA-256 against manifest.json.
        for fname in _DATA_ARTIFACT_FILES:
            if fname not in missing:
                continue
            expected_raw = sha_map_raw.get(fname)
            if not isinstance(expected_raw, str) or not _SHA256_HEX_RE.match(
                expected_raw.strip().lower()
            ):
                raise IndexIntegrityError(
                    f"manifest.json sha256_map lacks a valid SHA-256 digest for {fname!r}"
                )
            expected_digest = expected_raw.strip().lower()
            artifact_path = _fetch(fname)
            actual_digest = sha256_file(artifact_path)
            if actual_digest != expected_digest:
                artifact_path.unlink(missing_ok=True)
                raise IndexIntegrityError(
                    f"Downloaded artifact {fname!r} failed SHA-256 verification and was removed: "
                    f"expected {expected_digest}, got {actual_digest}"
                )

        # Step 3: Final size validation (and full SHA-256 validation when requested).
        size_mismatches = _collect_size_mismatches(ctx_dir, manifest)
        if size_mismatches:
            raise IndexIntegrityError(
                f"Post-download size verification failed for {self._version}/{validated}: "
                f"{'; '.join(size_mismatches)}"
            )
        if verify_sha256:
            sha_mismatches = _collect_sha256_mismatches(ctx_dir, manifest)
            if sha_mismatches:
                raise IndexIntegrityError(
                    f"Post-download SHA-256 verification failed for {self._version}/{validated}: "
                    f"{'; '.join(sha_mismatches)}"
                )

        return ctx_dir


__all__ = [
    "DEFAULT_INDEX_REPO_ID",
    "DEFAULT_INDEX_VERSION",
    "ENV_CACHE_DIR",
    "ENV_INDEX_REPO_ID",
    "ENV_INDEX_ROOT",
    "ENV_OFFLINE",
    "INDEX_ARTIFACT_FILES",
    "IndexIntegrityError",
    "IndexNotAvailableError",
    "IndexRegistry",
    "IntegrityReport",
    "PINNED_MANIFEST_SHA256",
    "VALID_CONTEXT_IDS",
    "default_cache_dir",
    "resolve_indices_root",
    "sha256_file",
]
