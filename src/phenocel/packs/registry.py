"""Pack v2 local/remote registry, 3-tier license policy, and SHA-256 trust anchors.

DAG invariant: imports ONLY Python stdlib, ``phenocel.schemas``, and
``phenocel.packs.manifest``, plus a strictly lazy import of
``huggingface_hub.hf_hub_download`` inside ``PackRegistry.ensure_local`` when
fetching a missing remote pack. NEVER imports ``phenocel.index``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from phenocel.packs.manifest import (
    PackIntegrityError,
    PackIntegrityReport,
    PackLicenseError,
    PackManifest,
    PackNotAvailableError,
    collect_pack_mismatches,
    load_manifest_json,
    resolve_artifact_path,
    sha256_file,
    validate_pack_segment,
    validate_relative_artifact_key,
    validate_sha256_optional,
    verify_pack_integrity,
)
from phenocel.schemas import (
    EvidenceTier,
    LicenseTier,
    PackListResponse,
    PackSummary,
)

DEFAULT_PACK_REPO_ID: Final[str] = "blaasshhh/phenocel-indices"
DEFAULT_PACK_RELEASE_TAG: Final[str] = "v0.2"

ENV_CACHE_DIR: Final[str] = "PHENOCEL_CACHE_DIR"
ENV_PACK_ROOT: Final[str] = "PHENOCEL_PACK_ROOT"
ENV_INDEX_REPO_ID: Final[str] = "PHENOCEL_INDEX_REPO_ID"
ENV_OFFLINE: Final[str] = "PHENOCEL_OFFLINE"
ENV_LEGACY_INDEX_ROOT: Final[str] = "PHENOCEL_INDEX_ROOT"

PINNED_MANIFEST_SHA256: Final[Mapping[str, Mapping[str, str]]] = {
    "v0.2": {
        "emeraldbay": "6da6cf77f77f0c316a2ca6b12c143f327c5ccad62ecc6c4fe616945b77d9fe12",
        "replogle_k562": "1bf11ecc29ba30835608fe6ec54250488e491b0b9bc751a3597e46b652191ccc",
        "replogle_rpe1": "5a8a83e47ffd8218c537f4816ea05e854299b04f884c2abc376ae2580b5235b7",
        "tahoe_100m_full": "4b03ae3f88326ad26d52992dc5a1d6fbe7bf902576c7b94c47cc6df741fd0d99",
    },
}

LEGACY_V01_CONTEXT_IDS: Final[tuple[str, ...]] = ("k562_aligned", "tahoe_solid")
_LEGACY_V01_UPSTREAM_LICENSE: Final[str] = (
    "Apache-2.0 (google/cellgemma-e4b) + "
    "Non-Commercial/RUO (Broad Drug Repurposing Hub 20200324)"
)
_LEGACY_V01_ATTRIBUTION: Final[str] = (
    "PhenoCel v0.1 frozen virtual-cell index "
    "(google/cellgemma-e4b + Broad Drug Repurposing Hub 20200324)"
)

_TRUTHY_ENV_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_DISABLED_REPO_ENV_VALUES: Final[frozenset[str]] = frozenset({"", "none", "disabled", "off"})
_VERSION_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\d+|[A-Za-z]+")


def _is_env_truthy(var_name: str) -> bool:
    raw = os.environ.get(var_name)
    return raw is not None and raw.strip().lower() in _TRUTHY_ENV_VALUES


def default_cache_dir() -> Path:
    """Return PhenoCel local cache root (``$PHENOCEL_CACHE_DIR`` or ``~/.cache/phenocel``)."""
    env_dir = os.environ.get(ENV_CACHE_DIR)
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip()).expanduser()
    return Path.home() / ".cache" / "phenocel"


def resolve_packs_root(root: str | Path | None = None) -> Path:
    """Resolve local Pack v2 root: arg > ``$PHENOCEL_PACK_ROOT`` > ``$PHENOCEL_CACHE_DIR/packs``."""
    if root is not None:
        if isinstance(root, str) and not root.strip():
            raise ValueError("root path must not be blank")
        return Path(root).expanduser()
    env_root = os.environ.get(ENV_PACK_ROOT)
    if env_root is not None and env_root.strip():
        return Path(env_root.strip()).expanduser()
    return default_cache_dir() / "packs"


def resolve_legacy_v01_root(root: str | Path | None = None) -> Path:
    """Resolve legacy v0.1 indices root: arg > ``$PHENOCEL_INDEX_ROOT`` > cache ``indices``."""
    if root is not None:
        if isinstance(root, str) and not root.strip():
            raise ValueError("legacy_v01_root path must not be blank")
        return Path(root).expanduser()
    env_root = os.environ.get(ENV_LEGACY_INDEX_ROOT)
    if env_root is not None and env_root.strip():
        return Path(env_root.strip()).expanduser()
    return default_cache_dir() / "indices"


def _version_sort_key(version: str) -> tuple[tuple[int, int, str], ...]:
    """Return a deterministic natural sort key for pack version strings."""
    tokens = _VERSION_TOKEN_RE.findall(version)
    parts: list[tuple[int, int, str]] = []
    for tok in tokens:
        if tok.isdigit():
            parts.append((0, int(tok), ""))
        else:
            parts.append((1, 0, tok.lower()))
    parts.append((2, 0, version))
    return tuple(parts)


@dataclass(frozen=True)
class RemotePackCatalogEntry:
    """Catalog metadata for a remotely hosted Pack v2 artifact on Hugging Face."""

    pack_id: str
    version: str
    evidence_tier: EvidenceTier
    license_tier: LicenseTier
    upstream_license: str
    attribution: str
    n_perturbations: int
    n_genes: int
    cell_lines: tuple[str, ...] = ()
    doses_um: tuple[float, ...] = ()
    layers_available: tuple[str, ...] = ("gene_de",)
    disk_mb: float | None = None
    manifest_sha256: str | None = None
    repo_subdir: str | None = None
    revision: str = DEFAULT_PACK_RELEASE_TAG

    def __post_init__(self) -> None:
        validate_pack_segment(self.pack_id, label="pack_id")
        validate_pack_segment(self.version, label="version")
        if self.manifest_sha256 is not None:
            normalized = validate_sha256_optional(self.manifest_sha256, label="manifest_sha256")
            object.__setattr__(self, "manifest_sha256", normalized)
        if self.repo_subdir is not None:
            cleaned = validate_relative_artifact_key(self.repo_subdir)
            object.__setattr__(self, "repo_subdir", cleaned)

    def to_pack_summary(self, *, installed_locally: bool = False) -> PackSummary:
        """Convert this remote entry into a validated ``PackSummary``."""
        return PackSummary(
            pack_id=self.pack_id,
            version=self.version,
            evidence_tier=self.evidence_tier,
            license_tier=self.license_tier,
            upstream_license=self.upstream_license,
            attribution=self.attribution,
            n_perturbations=self.n_perturbations,
            n_genes=self.n_genes,
            cell_lines=list(self.cell_lines),
            doses_um=list(self.doses_um),
            layers_available=list(self.layers_available),
            installed_locally=installed_locally,
            disk_mb=self.disk_mb,
            manifest_sha256=self.manifest_sha256,
        )


_EMERALDBAY_CELL_LINES: Final[tuple[str, ...]] = (
    "CVCL_0023",
    "CVCL_0028",
    "CVCL_0069",
    "CVCL_0099",
    "CVCL_0131",
    "CVCL_0152",
    "CVCL_0179",
    "CVCL_0186",
    "CVCL_0218",
    "CVCL_0292",
    "CVCL_0293",
    "CVCL_0320",
    "CVCL_0332",
    "CVCL_0334",
    "CVCL_0359",
    "CVCL_0366",
    "CVCL_0399",
    "CVCL_0428",
    "CVCL_0459",
    "CVCL_0480",
    "CVCL_0504",
    "CVCL_0546",
    "CVCL_0950",
    "CVCL_1055",
    "CVCL_1056",
    "CVCL_1094",
    "CVCL_1097",
    "CVCL_1098",
    "CVCL_1118",
    "CVCL_1119",
    "CVCL_1125",
    "CVCL_1239",
    "CVCL_1285",
    "CVCL_1381",
    "CVCL_1384",
    "CVCL_1478",
    "CVCL_1495",
    "CVCL_1517",
    "CVCL_1531",
    "CVCL_1547",
    "CVCL_1550",
    "CVCL_1571",
    "CVCL_1577",
    "CVCL_1603",
    "CVCL_1635",
    "CVCL_1666",
    "CVCL_1693",
    "CVCL_1715",
    "CVCL_1716",
    "CVCL_1717",
    "CVCL_1724",
    "CVCL_C466",
)

_TAHOE_100M_CELL_LINES: Final[tuple[str, ...]] = (
    "CVCL_0023",
    "CVCL_0028",
    "CVCL_0069",
    "CVCL_0099",
    "CVCL_0131",
    "CVCL_0152",
    "CVCL_0179",
    "CVCL_0218",
    "CVCL_0292",
    "CVCL_0293",
    "CVCL_0320",
    "CVCL_0332",
    "CVCL_0334",
    "CVCL_0359",
    "CVCL_0366",
    "CVCL_0371",
    "CVCL_0397",
    "CVCL_0399",
    "CVCL_0428",
    "CVCL_0459",
    "CVCL_0480",
    "CVCL_0504",
    "CVCL_0546",
    "CVCL_1055",
    "CVCL_1056",
    "CVCL_1094",
    "CVCL_1097",
    "CVCL_1098",
    "CVCL_1119",
    "CVCL_1125",
    "CVCL_1239",
    "CVCL_1285",
    "CVCL_1381",
    "CVCL_1478",
    "CVCL_1495",
    "CVCL_1517",
    "CVCL_1531",
    "CVCL_1547",
    "CVCL_1550",
    "CVCL_1571",
    "CVCL_1577",
    "CVCL_1635",
    "CVCL_1666",
    "CVCL_1693",
    "CVCL_1715",
    "CVCL_1716",
    "CVCL_1717",
    "CVCL_1724",
    "CVCL_1731",
    "CVCL_C466",
)

OFFICIAL_REMOTE_CATALOG: Final[tuple[RemotePackCatalogEntry, ...]] = (
    RemotePackCatalogEntry(
        pack_id="emeraldbay",
        version="0.2.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license=(
            "CC-BY-4.0 (EmeraldBay) + CC0-1.0 (Open Targets) + "
            "US Public Domain (FDA Orange Book)"
        ),
        attribution=(
            "EmeraldBay perturbation & 5d viability atlas (Tahoe Therapeutics, CC-BY-4.0, "
            "HF rev 752eb8f0d687); FDA Orange Book (US Public Domain); "
            "Open Targets Platform v26.09 (CC0-1.0)"
        ),
        n_perturbations=91,
        n_genes=25321,
        cell_lines=_EMERALDBAY_CELL_LINES,
        doses_um=(
            0.00067568,
            0.001,
            0.005,
            0.0067568,
            0.0068596,
            0.00692885,
            0.01,
            0.05,
            0.068596,
            0.0692885,
            0.1,
            0.5,
            1.0,
            2.0,
            4.0,
            5.0,
            7.5,
            10.0,
            20.0,
            25.0,
            100.0,
        ),
        layers_available=(
            "gene_de",
            "cell_line_stats",
            "phenotype_viability",
            "pathway_activity",
        ),
        disk_mb=40.835,
        manifest_sha256=PINNED_MANIFEST_SHA256["v0.2"]["emeraldbay"],
        repo_subdir=None,
        revision=DEFAULT_PACK_RELEASE_TAG,
    ),
    RemotePackCatalogEntry(
        pack_id="replogle_k562",
        version="0.2.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC-BY-4.0",
        attribution=(
            "Replogle et al. 2022 Cell (Perturb-seq K562 normalized bulk, "
            "Figshare Plus DOI 10.25452/figshare.plus.20029387.v1, CC-BY-4.0)"
        ),
        n_perturbations=2057,
        n_genes=8481,
        cell_lines=("K562",),
        doses_um=(),
        layers_available=("gene_de", "pathway_activity"),
        disk_mb=42.487,
        manifest_sha256=PINNED_MANIFEST_SHA256["v0.2"]["replogle_k562"],
        repo_subdir=None,
        revision=DEFAULT_PACK_RELEASE_TAG,
    ),
    RemotePackCatalogEntry(
        pack_id="replogle_rpe1",
        version="0.2.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC-BY-4.0",
        attribution=(
            "Replogle et al. 2022 Cell (Perturb-seq RPE1 normalized bulk, "
            "Figshare Plus DOI 10.25452/figshare.plus.20029387.v1, CC-BY-4.0)"
        ),
        n_perturbations=2393,
        n_genes=8712,
        cell_lines=("RPE1",),
        doses_um=(),
        layers_available=("gene_de", "pathway_activity"),
        disk_mb=50.289,
        manifest_sha256=PINNED_MANIFEST_SHA256["v0.2"]["replogle_rpe1"],
        repo_subdir=None,
        revision=DEFAULT_PACK_RELEASE_TAG,
    ),
    RemotePackCatalogEntry(
        pack_id="tahoe_100m_full",
        version="0.2.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license=(
            "CC0-1.0 (Tahoe-100M, Open Targets) + "
            "CC-BY-4.0 (EmeraldBay 5d viability) + "
            "US Public Domain (FDA Orange Book)"
        ),
        attribution=(
            "Tahoe-100M PyDESeq2 pseudobulk DE (Tahoe Therapeutics / Vevo, CC0-1.0, "
            "HF rev 349e2a55f553); EmeraldBay 5d viability (CC-BY-4.0, HF rev 752eb8f0d687); "
            "FDA Orange Book (US Public Domain); Open Targets Platform v26.09 (CC0-1.0)"
        ),
        n_perturbations=1137,
        n_genes=25321,
        cell_lines=_TAHOE_100M_CELL_LINES,
        doses_um=(0.05, 0.5, 5.0),
        layers_available=(
            "gene_de",
            "cell_line_stats",
            "phenotype_viability",
            "pathway_activity",
        ),
        disk_mb=237.863,
        manifest_sha256=PINNED_MANIFEST_SHA256["v0.2"]["tahoe_100m_full"],
        repo_subdir=None,
        revision=DEFAULT_PACK_RELEASE_TAG,
    ),
)


def _compute_local_disk_mb(manifest: PackManifest, manifest_path: Path) -> float:
    total_bytes = sum(manifest.file_sizes_bytes.values())
    with contextlib.suppress(OSError):
        total_bytes += int(manifest_path.stat().st_size)
    return round(total_bytes / (1024.0 * 1024.0), 3)


def _manifest_to_summary(
    manifest: PackManifest,
    *,
    disk_mb: float,
    manifest_sha256: str,
) -> PackSummary:
    return PackSummary(
        pack_id=manifest.pack_id,
        version=manifest.version,
        evidence_tier=manifest.evidence_tier,
        license_tier=manifest.license_tier,
        upstream_license=manifest.upstream_license,
        attribution=manifest.attribution,
        n_perturbations=manifest.n_perturbations,
        n_genes=manifest.n_genes,
        cell_lines=list(manifest.cell_lines),
        doses_um=list(manifest.doses_um),
        layers_available=list(manifest.layers_available),
        installed_locally=True,
        disk_mb=disk_mb,
        manifest_sha256=manifest_sha256,
    )


class PackRegistry:
    """Manages local/remote Pack v2 discovery, 3-tier licensing, and verified downloads."""

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        repo_id: str | None = None,
        offline: bool | None = None,
        token: str | None = None,
        download_fn: Callable[..., str] | None = None,
        remote_catalog: Sequence[RemotePackCatalogEntry] | None = None,
        pinned_manifest_sha256: Mapping[str, Mapping[str, str]] | None = None,
        allow_unpinned_manifest: bool = False,
        legacy_v01_root: str | Path | None = None,
    ) -> None:
        self._root: Path = resolve_packs_root(root)
        self._legacy_v01_root: Path = resolve_legacy_v01_root(legacy_v01_root)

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
            self._repo_id = DEFAULT_PACK_REPO_ID

        self._offline_override: bool | None = None if offline is None else bool(offline)
        self._token: str | None = token
        self._download_fn: Callable[..., str] | None = download_fn
        self._remote_catalog: tuple[RemotePackCatalogEntry, ...] = (
            tuple(remote_catalog) if remote_catalog is not None else OFFICIAL_REMOTE_CATALOG
        )
        self._pinned_manifest_sha256: Mapping[str, Mapping[str, str]] = (
            pinned_manifest_sha256
            if pinned_manifest_sha256 is not None
            else PINNED_MANIFEST_SHA256
        )
        self._allow_unpinned_manifest: bool = bool(allow_unpinned_manifest)

    @property
    def root(self) -> Path:
        """Local root directory storing Pack v2 directories ``<root>/<pack_id>/<version>/``."""
        return self._root

    @property
    def legacy_v01_root(self) -> Path:
        """Read-only legacy v0.1 indices root inspected only on explicit opt-in."""
        return self._legacy_v01_root

    @property
    def repo_id(self) -> str | None:
        """Configured Hugging Face Datasets repo ID (or ``None`` if remote disabled)."""
        return self._repo_id

    @property
    def offline(self) -> bool:
        """Return True if remote downloads are disabled via argument or environment."""
        if self._offline_override is not None:
            return self._offline_override
        return _is_env_truthy(ENV_OFFLINE) or _is_env_truthy("HF_HUB_OFFLINE")

    @property
    def remote_catalog(self) -> tuple[RemotePackCatalogEntry, ...]:
        """Configured remote catalog entries."""
        return self._remote_catalog

    def pack_dir(self, pack_id: str, version: str) -> Path:
        """Return ``<root>/<pack_id>/<version>`` after strict anti-traversal validation."""
        safe_pack_id = validate_pack_segment(pack_id, label="pack_id")
        safe_version = validate_pack_segment(version, label="version")
        return self._root / safe_pack_id / safe_version

    def verify(
        self,
        pack_id: str,
        version: str,
        *,
        full_sha256: bool = True,
        expected_manifest_sha256: str | None = None,
    ) -> PackIntegrityReport:
        """Verify local pack directory integrity without network access."""
        target = self.pack_dir(pack_id, version)
        return verify_pack_integrity(
            target,
            full_sha256=full_sha256,
            expected_manifest_sha256=expected_manifest_sha256,
        )

    def _discover_local_packs(self) -> list[tuple[PackManifest, Path, float, str]]:
        """Scan ``<root>/<pack_id>/<version>/manifest.json`` in deterministic sorted order."""
        if not self._root.is_dir():
            return []

        discovered: list[tuple[PackManifest, Path, float, str]] = []
        for pack_id_dir in sorted(self._root.iterdir(), key=lambda p: p.name):
            if not pack_id_dir.is_dir():
                continue
            try:
                validate_pack_segment(pack_id_dir.name, label="pack_id")
            except ValueError:
                continue

            for version_dir in sorted(pack_id_dir.iterdir(), key=lambda p: p.name):
                if not version_dir.is_dir():
                    continue
                try:
                    validate_pack_segment(version_dir.name, label="version")
                except ValueError:
                    continue

                manifest_path = version_dir / "manifest.json"
                if not manifest_path.is_file():
                    continue

                try:
                    manifest = load_manifest_json(manifest_path)
                except PackIntegrityError:
                    continue

                if manifest.pack_id != pack_id_dir.name or manifest.version != version_dir.name:
                    continue

                disk_mb = _compute_local_disk_mb(manifest, manifest_path)
                manifest_sha = sha256_file(manifest_path)
                discovered.append((manifest, version_dir, disk_mb, manifest_sha))

        return discovered

    def _discover_legacy_v01_packs(self) -> list[PackSummary]:
        """Read-only discovery of frozen v0.1 indices (zero imports from ``phenocel.index``)."""
        v01_base = self._legacy_v01_root / "v0.1"
        if not v01_base.is_dir():
            return []

        summaries: list[PackSummary] = []
        for ctx_id in LEGACY_V01_CONTEXT_IDS:
            ctx_dir = v01_base / ctx_id
            manifest_path = ctx_dir / "manifest.json"
            if not manifest_path.is_file():
                continue

            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(raw, dict):
                continue

            raw_version = raw.get("index_version")
            version = (
                str(raw_version).strip()
                if isinstance(raw_version, str) and raw_version.strip()
                else "v0.1"
            )

            raw_n_pert = raw.get("n_perturbations", 0)
            raw_n_genes = raw.get("n_genes", 0)
            n_perturbations = (
                int(raw_n_pert)
                if (
                    isinstance(raw_n_pert, int)
                    and not isinstance(raw_n_pert, bool)
                    and raw_n_pert >= 0
                )
                else 0
            )
            n_genes = (
                int(raw_n_genes)
                if (
                    isinstance(raw_n_genes, int)
                    and not isinstance(raw_n_genes, bool)
                    and raw_n_genes >= 0
                )
                else 0
            )

            raw_lineage = raw.get("cell_lineage")
            cell_lines = (
                [raw_lineage.strip()]
                if isinstance(raw_lineage, str) and raw_lineage.strip()
                else [ctx_id]
            )

            doses_um: list[float] = []
            raw_conc = raw.get("concentration_um")
            if (
                raw_conc is not None
                and not isinstance(raw_conc, bool)
                and isinstance(raw_conc, (int, float))
                and math.isfinite(float(raw_conc))
                and float(raw_conc) > 0.0
            ):
                doses_um.append(float(raw_conc))

            layers_available = ["gene_de"]
            if (ctx_dir / "stage1_ranks.npz").is_file():
                layers_available.append("stage1_ranks")

            total_bytes = 0
            sizes_map = raw.get("file_sizes_bytes")
            if isinstance(sizes_map, Mapping):
                for sz in sizes_map.values():
                    if isinstance(sz, int) and not isinstance(sz, bool) and sz >= 0:
                        total_bytes += sz
            with contextlib.suppress(OSError):
                total_bytes += int(manifest_path.stat().st_size)
            disk_mb = round(total_bytes / (1024.0 * 1024.0), 3)

            try:
                manifest_sha = sha256_file(manifest_path)
            except OSError:
                manifest_sha = None

            summaries.append(
                PackSummary(
                    pack_id=ctx_id,
                    version=version,
                    evidence_tier="virtual_cell_gpu",
                    license_tier="academic_nc",
                    upstream_license=_LEGACY_V01_UPSTREAM_LICENSE,
                    attribution=_LEGACY_V01_ATTRIBUTION,
                    n_perturbations=n_perturbations,
                    n_genes=n_genes,
                    cell_lines=cell_lines,
                    doses_um=doses_um,
                    layers_available=layers_available,
                    installed_locally=True,
                    disk_mb=disk_mb,
                    manifest_sha256=manifest_sha,
                )
            )

        return summaries

    def list_packs(
        self,
        *,
        allow_non_commercial: bool = False,
        include_local_imports: bool = True,
        include_remote: bool = True,
        include_v01: bool = False,
        evidence_tiers: Sequence[EvidenceTier] | None = None,
        license_tiers: Sequence[LicenseTier] | None = None,
    ) -> PackListResponse:
        """List available local and remote packs honoring the 3-tier license policy."""
        if (
            license_tiers is not None
            and "academic_nc" in license_tiers
            and not allow_non_commercial
        ):
            raise PackLicenseError(
                "Filtering for license_tier='academic_nc' requires allow_non_commercial=True."
            )

        by_key: dict[tuple[str, str], PackSummary] = {}

        for manifest, _pack_dir, disk_mb, manifest_sha in self._discover_local_packs():
            if manifest.license_tier == "academic_nc" and not allow_non_commercial:
                continue
            if manifest.license_tier == "local_import_only" and not include_local_imports:
                continue
            by_key[(manifest.pack_id, manifest.version)] = _manifest_to_summary(
                manifest, disk_mb=disk_mb, manifest_sha256=manifest_sha
            )

        if include_remote:
            for entry in self._remote_catalog:
                if entry.license_tier == "local_import_only":
                    continue
                if entry.license_tier == "academic_nc" and not allow_non_commercial:
                    continue
                key = (entry.pack_id, entry.version)
                if key not in by_key:
                    by_key[key] = entry.to_pack_summary(installed_locally=False)

        if include_v01 and allow_non_commercial:
            for legacy_summary in self._discover_legacy_v01_packs():
                key = (legacy_summary.pack_id, legacy_summary.version)
                if key not in by_key:
                    by_key[key] = legacy_summary

        allowed_evidence = set(evidence_tiers) if evidence_tiers is not None else None
        allowed_licenses = set(license_tiers) if license_tiers is not None else None

        filtered: list[PackSummary] = []
        for summary in by_key.values():
            if allowed_evidence is not None and summary.evidence_tier not in allowed_evidence:
                continue
            if allowed_licenses is not None and summary.license_tier not in allowed_licenses:
                continue
            filtered.append(summary)

        filtered.sort(key=lambda s: (s.pack_id, _version_sort_key(s.version)))
        return PackListResponse(packs=filtered, allow_non_commercial=allow_non_commercial)

    def _resolve_pinned_manifest_sha256(
        self,
        pack_id: str,
        version: str,
        *,
        revision: str | None = None,
        explicit_sha: str | None = None,
        entry_sha: str | None = None,
    ) -> str | None:
        if explicit_sha is not None:
            return explicit_sha
        for bucket_key, item_key in (
            (version, pack_id),
            (revision, pack_id),
            (pack_id, version),
        ):
            if bucket_key is None:
                continue
            bucket = self._pinned_manifest_sha256.get(bucket_key)
            if bucket is not None and item_key in bucket:
                return validate_sha256_optional(
                    bucket[item_key],
                    label=f"pinned_manifest_sha256[{bucket_key!r}][{item_key!r}]",
                )
        return validate_sha256_optional(entry_sha, label="entry.manifest_sha256")

    def _available_packs_hint(self, *, allow_non_commercial: bool) -> str:
        available = self.list_packs(
            allow_non_commercial=allow_non_commercial,
            include_local_imports=True,
            include_remote=True,
        ).packs
        if not available:
            return "none"
        return ", ".join(
            f"{p.pack_id}@{p.version} "
            f"({'local' if p.installed_locally else 'remote'}, {p.license_tier})"
            for p in available
        )

    def _validate_local_pack(
        self,
        target_dir: Path,
        *,
        expected_pack_id: str,
        expected_version: str,
        allow_non_commercial: bool,
        verify_sha256: bool,
        explicit_sha: str | None,
    ) -> Path:
        manifest_path = target_dir / "manifest.json"
        if explicit_sha is not None:
            actual_manifest_sha = sha256_file(manifest_path)
            if actual_manifest_sha != explicit_sha:
                raise PackIntegrityError(
                    f"Local manifest.json SHA-256 mismatch for "
                    f"'{expected_pack_id}@{expected_version}': "
                    f"expected {explicit_sha}, got {actual_manifest_sha}"
                )

        manifest = load_manifest_json(manifest_path)
        if manifest.pack_id != expected_pack_id or manifest.version != expected_version:
            raise PackIntegrityError(
                f"Local manifest identity mismatch at {manifest_path}: "
                f"expected ({expected_pack_id!r}, {expected_version!r}), "
                f"got ({manifest.pack_id!r}, {manifest.version!r})"
            )

        if manifest.license_tier == "academic_nc" and not allow_non_commercial:
            raise PackLicenseError(
                f"Pack '{expected_pack_id}@{expected_version}' has license_tier='academic_nc' "
                f"({manifest.upstream_license}). Pass allow_non_commercial=True to opt in."
            )

        mismatches = collect_pack_mismatches(target_dir, manifest, full_sha256=verify_sha256)
        if mismatches:
            raise PackIntegrityError(
                f"Local pack verification failed for '{expected_pack_id}@{expected_version}': "
                f"{'; '.join(mismatches)}"
            )

        return target_dir

    def _validate_legacy_v01_pack(
        self,
        legacy_dir: Path,
        *,
        expected_pack_id: str,
        expected_version: str | None,
        allow_non_commercial: bool,
        verify_sha256: bool,
        explicit_sha: str | None,
    ) -> Path | None:
        manifest_path = legacy_dir / "manifest.json"
        if not manifest_path.is_file():
            return None

        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise PackIntegrityError(
                f"Corrupt legacy v0.1 manifest.json at {manifest_path}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise PackIntegrityError(
                f"Legacy v0.1 manifest.json at {manifest_path} must be a JSON object"
            )

        raw_version = raw.get("index_version")
        legacy_version = (
            str(raw_version).strip()
            if isinstance(raw_version, str) and raw_version.strip()
            else "v0.1"
        )
        if expected_version is not None and expected_version not in (legacy_version, "v0.1"):
            return None

        if not allow_non_commercial:
            raise PackLicenseError(
                f"Legacy v0.1 pack '{expected_pack_id}@{legacy_version}' has "
                f"license_tier='academic_nc' ({_LEGACY_V01_UPSTREAM_LICENSE}). "
                "Pass allow_non_commercial=True to opt in."
            )

        if explicit_sha is not None:
            actual_manifest_sha = sha256_file(manifest_path)
            if actual_manifest_sha != explicit_sha:
                raise PackIntegrityError(
                    f"Legacy v0.1 manifest.json SHA-256 mismatch for "
                    f"'{expected_pack_id}@{legacy_version}': "
                    f"expected {explicit_sha}, got {actual_manifest_sha}"
                )

        if verify_sha256:
            from phenocel.packs.v01_compat import verify_v01_sha256

            verify_v01_sha256(legacy_dir, raw)

        return legacy_dir

    def ensure_local(
        self,
        pack_id: str,
        *,
        version: str | None = None,
        allow_non_commercial: bool = False,
        verify_sha256: bool = False,
        expected_manifest_sha256: str | None = None,
        allow_unpinned_manifest: bool | None = None,
    ) -> Path:
        """Ensure a requested Pack v2 is present locally and integrity-verified.

        Guarantees zero silent pack substitution, fast zero-network local hits,
        strict 3-tier license enforcement before any network call, and SHA-256
        trust-anchor verification with immediate deletion of corrupt downloads.
        """
        safe_pack_id = validate_pack_segment(pack_id, label="pack_id")
        safe_version = (
            validate_pack_segment(version, label="version") if version is not None else None
        )
        explicit_sha = validate_sha256_optional(
            expected_manifest_sha256, label="expected_manifest_sha256"
        )

        # 1) Fast local path (zero network) for exact requested pack_id (+ version if specified).
        if safe_version is not None:
            candidate_dir = self.pack_dir(safe_pack_id, safe_version)
            if (candidate_dir / "manifest.json").is_file():
                return self._validate_local_pack(
                    candidate_dir,
                    expected_pack_id=safe_pack_id,
                    expected_version=safe_version,
                    allow_non_commercial=allow_non_commercial,
                    verify_sha256=verify_sha256,
                    explicit_sha=explicit_sha,
                )
        else:
            pack_parent = self._root / safe_pack_id
            if pack_parent.is_dir():
                local_versions: list[str] = []
                for child in pack_parent.iterdir():
                    if not child.is_dir():
                        continue
                    try:
                        validate_pack_segment(child.name, label="version")
                    except ValueError:
                        continue
                    if (child / "manifest.json").is_file():
                        local_versions.append(child.name)
                if local_versions:
                    chosen_version = max(local_versions, key=_version_sort_key)
                    return self._validate_local_pack(
                        pack_parent / chosen_version,
                        expected_pack_id=safe_pack_id,
                        expected_version=chosen_version,
                        allow_non_commercial=allow_non_commercial,
                        verify_sha256=verify_sha256,
                        explicit_sha=explicit_sha,
                    )

        # 1b) Read-only frozen legacy v0.1 path (explicit allow_non_commercial=True gate).
        if safe_pack_id in LEGACY_V01_CONTEXT_IDS:
            legacy_dir = self._legacy_v01_root / "v0.1" / safe_pack_id
            resolved_legacy = self._validate_legacy_v01_pack(
                legacy_dir,
                expected_pack_id=safe_pack_id,
                expected_version=safe_version,
                allow_non_commercial=allow_non_commercial,
                verify_sha256=verify_sha256,
                explicit_sha=explicit_sha,
            )
            if resolved_legacy is not None:
                return resolved_legacy

        # 2) Resolve exact remote entry (zero silent substitution of pack_id!).
        matching_remote = [
            e
            for e in self._remote_catalog
            if e.pack_id == safe_pack_id
            and (safe_version is None or e.version == safe_version)
        ]
        if not matching_remote:
            req_label = f"{safe_pack_id}@{safe_version}" if safe_version else safe_pack_id
            available_hint = self._available_packs_hint(
                allow_non_commercial=allow_non_commercial
            )
            raise PackNotAvailableError(
                f"Requested pack '{req_label}' is not installed locally and not found in the "
                f"remote catalog (zero silent substitution). Available packs: {available_hint}."
            )

        entry = max(matching_remote, key=lambda e: _version_sort_key(e.version))

        # 3) Enforce 3-tier license policy BEFORE any network call.
        if entry.license_tier == "local_import_only":
            raise PackLicenseError(
                f"Pack '{entry.pack_id}@{entry.version}' is license_tier='local_import_only' "
                "and is never downloaded from Hugging Face. Build it locally via "
                "'phenocel pack import lincs'."
            )
        if entry.license_tier == "academic_nc" and not allow_non_commercial:
            raise PackLicenseError(
                f"Pack '{entry.pack_id}@{entry.version}' has license_tier='academic_nc' "
                f"({entry.upstream_license}). Pass allow_non_commercial=True to download."
            )

        # 4) Enforce offline mode, repo_id, and SHA-256 trust anchor BEFORE network.
        if self.offline:
            raise PackNotAvailableError(
                f"Pack '{entry.pack_id}@{entry.version}' is not installed locally and offline "
                f"mode is enabled. Point {ENV_PACK_ROOT} to a local pack directory or unset "
                f"{ENV_OFFLINE}."
            )
        if self._repo_id is None:
            raise PackNotAvailableError(
                f"Pack '{entry.pack_id}@{entry.version}' is not installed locally and remote "
                f"downloads are disabled (repo_id is None). Configure {ENV_INDEX_REPO_ID} or "
                f"install the pack under {self._root}."
            )

        effective_allow_unpinned = (
            self._allow_unpinned_manifest
            if allow_unpinned_manifest is None
            else bool(allow_unpinned_manifest)
        )
        pinned_sha = self._resolve_pinned_manifest_sha256(
            entry.pack_id,
            entry.version,
            revision=entry.revision,
            explicit_sha=explicit_sha,
            entry_sha=entry.manifest_sha256,
        )
        if pinned_sha is None and not effective_allow_unpinned:
            raise PackIntegrityError(
                f"Refusing to download unpinned manifest for '{entry.pack_id}@{entry.version}': "
                "no pinned SHA-256 trust anchor is registered. Provide "
                "expected_manifest_sha256=<64-hex> or pass allow_unpinned_manifest=True."
            )

        # 5) Strictly lazy huggingface_hub import.
        dl_fn: Callable[..., str]
        if self._download_fn is not None:
            dl_fn = self._download_fn
        else:
            from huggingface_hub import hf_hub_download

            dl_fn = hf_hub_download

        target_dir = self.pack_dir(entry.pack_id, entry.version)
        self._root.mkdir(parents=True, exist_ok=True)
        target_dir.mkdir(parents=True, exist_ok=True)

        repo_id_str = self._repo_id
        remote_prefix = (
            entry.repo_subdir
            if entry.repo_subdir is not None
            else f"{entry.pack_id}/{entry.version}"
        )

        def _fetch(
            rel_key: str,
            *,
            dest_override: Path | None = None,
            local_dir_override: Path | None = None,
        ) -> Path:
            dest_path = (
                dest_override
                if dest_override is not None
                else resolve_artifact_path(target_dir, rel_key)
            )
            dl_local_dir = local_dir_override if local_dir_override is not None else self._root
            remote_name = f"{remote_prefix}/{rel_key}"
            returned = dl_fn(
                repo_id=repo_id_str,
                filename=remote_name,
                repo_type="dataset",
                revision=entry.revision,
                local_dir=str(dl_local_dir),
                token=self._token,
            )
            if returned:
                returned_path = Path(returned)
                if returned_path.is_file() and returned_path.resolve() != dest_path.resolve():
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(returned_path, dest_path)
            if not dest_path.is_file():
                raise PackNotAvailableError(
                    f"Download handler did not materialize expected artifact at {dest_path}"
                )
            return dest_path

        manifest_final = target_dir / "manifest.json"
        manifest_staging_dir = target_dir / f".manifest_staging.{os.getpid()}"
        staged_manifest = target_dir / f".manifest.json.staging.{os.getpid()}"
        manifest_staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Step 1: Download and trust-anchor verify manifest.json in staging ONLY so
            # target_dir/manifest.json NEVER exists until every artifact is verified.
            _fetch(
                "manifest.json",
                dest_override=staged_manifest,
                local_dir_override=manifest_staging_dir,
            )
            if manifest_final.exists():
                manifest_final.unlink(missing_ok=True)

            if pinned_sha is not None:
                actual_manifest_sha = sha256_file(staged_manifest)
                if actual_manifest_sha != pinned_sha:
                    raise PackIntegrityError(
                        f"Manifest SHA-256 trust-anchor mismatch for "
                        f"'{entry.pack_id}@{entry.version}': "
                        f"expected {pinned_sha}, got {actual_manifest_sha}"
                    )

            manifest = load_manifest_json(staged_manifest)

            if manifest.pack_id != entry.pack_id or manifest.version != entry.version:
                raise PackIntegrityError(
                    f"Downloaded manifest identity mismatch: expected "
                    f"({entry.pack_id!r}, {entry.version!r}), got "
                    f"({manifest.pack_id!r}, {manifest.version!r})"
                )

            # Re-check downloaded manifest license tier to block tampered NC / local-only manifests.
            if manifest.license_tier == "local_import_only":
                raise PackLicenseError(
                    f"Downloaded manifest for '{entry.pack_id}@{entry.version}' declares "
                    "license_tier='local_import_only' and was rejected. "
                    "Use 'phenocel pack import lincs'."
                )
            if manifest.license_tier == "academic_nc" and not allow_non_commercial:
                raise PackLicenseError(
                    f"Downloaded manifest for '{entry.pack_id}@{entry.version}' declares "
                    "license_tier='academic_nc' without allow_non_commercial=True and was removed."
                )

            # Step 2: Download every declared artifact, verifying SHA-256 & size per file.
            for rel_key in manifest.expected_artifact_files():
                artifact_path = _fetch(rel_key)
                expected_sha = manifest.sha256_map[rel_key]
                actual_sha = sha256_file(artifact_path)
                if actual_sha != expected_sha:
                    artifact_path.unlink(missing_ok=True)
                    raise PackIntegrityError(
                        f"Downloaded artifact {rel_key!r} failed SHA-256 verification and was "
                        f"removed: expected {expected_sha}, got {actual_sha}"
                    )
                expected_size = manifest.file_sizes_bytes[rel_key]
                actual_size = int(artifact_path.stat().st_size)
                if actual_size != expected_size:
                    artifact_path.unlink(missing_ok=True)
                    raise PackIntegrityError(
                        f"Downloaded artifact {rel_key!r} failed size verification and was "
                        f"removed: expected {expected_size}, got {actual_size}"
                    )

            # Step 3: Final consistency check BEFORE committing manifest.json.
            mismatches = collect_pack_mismatches(target_dir, manifest, full_sha256=verify_sha256)
            if mismatches:
                raise PackIntegrityError(
                    f"Post-download verification failed for '{entry.pack_id}@{entry.version}': "
                    f"{'; '.join(mismatches)}"
                )

            # Step 4: Atomically commit manifest.json strictly after all artifacts pass.
            os.replace(staged_manifest, manifest_final)
        finally:
            staged_manifest.unlink(missing_ok=True)
            shutil.rmtree(manifest_staging_dir, ignore_errors=True)

        return target_dir


__all__ = [
    "DEFAULT_PACK_RELEASE_TAG",
    "DEFAULT_PACK_REPO_ID",
    "ENV_CACHE_DIR",
    "ENV_INDEX_REPO_ID",
    "ENV_LEGACY_INDEX_ROOT",
    "ENV_OFFLINE",
    "ENV_PACK_ROOT",
    "LEGACY_V01_CONTEXT_IDS",
    "OFFICIAL_REMOTE_CATALOG",
    "PINNED_MANIFEST_SHA256",
    "PackRegistry",
    "RemotePackCatalogEntry",
    "default_cache_dir",
    "resolve_legacy_v01_root",
    "resolve_packs_root",
]
