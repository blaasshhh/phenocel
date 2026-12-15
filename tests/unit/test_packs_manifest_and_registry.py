"""Unit tests for Pack v2 manifest validation, integrity checks, and PackRegistry."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from phenocel.packs.manifest import (
    REQUIRED_PACK_V2_FILES,
    PackIntegrityError,
    PackLicenseError,
    PackManifest,
    PackNotAvailableError,
    sha256_file,
    verify_pack_integrity,
)
from phenocel.packs.registry import (
    DEFAULT_PACK_RELEASE_TAG,
    ENV_CACHE_DIR,
    ENV_INDEX_REPO_ID,
    ENV_PACK_ROOT,
    OFFICIAL_REMOTE_CATALOG,
    PINNED_MANIFEST_SHA256,
    PackRegistry,
    RemotePackCatalogEntry,
    resolve_packs_root,
)
from phenocel.schemas import EvidenceTier, LicenseTier


def _create_synthetic_pack_v2(
    root: Path,
    pack_id: str,
    version: str,
    *,
    evidence_tier: EvidenceTier = "experimental_direct",
    license_tier: LicenseTier = "commercial_safe",
    upstream_license: str = "CC-BY-4.0",
    attribution: str = "Synthetic Pack v2 Test Attribution",
    cell_lines: list[str] | None = None,
    doses_um: list[float] | None = None,
    extra_layers: dict[str, str] | None = None,
) -> tuple[Path, PackManifest, str]:
    """Write a complete, SHA-256-valid synthetic Pack v2 directory under ``root``."""
    pack_dir = root / pack_id / version
    (pack_dir / "layers").mkdir(parents=True, exist_ok=True)

    rel_files: list[str] = list(REQUIRED_PACK_V2_FILES)
    layers_available = ["gene_de"]
    if extra_layers:
        for layer_name, rel_path in extra_layers.items():
            layers_available.append(layer_name)
            rel_files.append(rel_path)

    file_sizes: dict[str, int] = {}
    sha_map: dict[str, str] = {}
    for idx, rel in enumerate(sorted(set(rel_files))):
        fpath = pack_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        payload = f"synthetic-payload:{pack_id}:{version}:{rel}:{idx}\n".encode()
        fpath.write_bytes(payload)
        file_sizes[rel] = len(payload)
        sha_map[rel] = sha256_file(fpath)

    manifest = PackManifest(
        pack_id=pack_id,
        version=version,
        evidence_tier=evidence_tier,
        license_tier=license_tier,
        upstream_license=upstream_license,
        attribution=attribution,
        n_perturbations=4,
        n_genes=10,
        cell_lines=cell_lines if cell_lines is not None else ["A549", "MCF7"],
        doses_um=doses_um if doses_um is not None else [1.0, 10.0],
        layers_available=layers_available,
        sanitized_nonfinite_audit={"n_inf_to_nan": 0, "n_overflow_to_nan": 0},
        file_sizes_bytes=file_sizes,
        sha256_map=sha_map,
    )
    manifest_path = pack_dir / "manifest.json"
    manifest_path.write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return pack_dir, manifest, sha256_file(manifest_path)


def _make_mock_downloader(
    source_root: Path,
    *,
    corrupt_files: set[str] | None = None,
    call_log: list[dict[str, Any]] | None = None,
) -> Any:
    corrupt = corrupt_files or set()

    def _download(
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        revision: str,
        local_dir: str,
        token: str | None = None,
    ) -> str:
        if call_log is not None:
            call_log.append(
                {
                    "repo_id": repo_id,
                    "filename": filename,
                    "repo_type": repo_type,
                    "revision": revision,
                    "local_dir": local_dir,
                    "token": token,
                }
            )
        src = source_root / filename
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        rel_name = Path(filename).name
        if rel_name in corrupt or filename in corrupt:
            # Preserve exact length when corrupting to also test SHA-256 mismatch specifically.
            orig = dst.read_bytes()
            flipped = bytes([b ^ 0xFF for b in orig]) if orig else b"corrupted"
            dst.write_bytes(flipped)
        return str(dst)

    return _download


# ---------------------------------------------------------------------------
# PackManifest validation & verify_pack_integrity tests
# ---------------------------------------------------------------------------


def test_pack_manifest_validation_contracts(tmp_path: Path) -> None:
    """PackManifest enforces schema_version, required files, anti-traversal, and finite floats."""
    pack_dir, manifest, _ = _create_synthetic_pack_v2(tmp_path, "tahoe_core", "v1.0")
    assert manifest.expected_artifact_files() == tuple(sorted(REQUIRED_PACK_V2_FILES))
    assert verify_pack_integrity(pack_dir, full_sha256=True).ok

    base = manifest.model_dump()

    # Bad schema_version
    bad_schema = dict(base, schema_version="1.0")
    with pytest.raises(ValidationError):
        PackManifest.model_validate(bad_schema)

    # Path traversal in pack_id / version
    for bad_seg in ("../evil", "a/b", "a\\b", ".", "..", ""):
        with pytest.raises(ValidationError):
            PackManifest.model_validate(dict(base, pack_id=bad_seg))
        with pytest.raises(ValidationError):
            PackManifest.model_validate(dict(base, version=bad_seg))

    # Missing declared optional layer file
    bad_layers = dict(base, layers_available=["gene_de", "pathway_activity"])
    with pytest.raises(ValidationError, match="missing required files"):
        PackManifest.model_validate(bad_layers)

    # Mismatched file_sizes_bytes vs sha256_map
    extra_sizes = dict(base["file_sizes_bytes"])
    extra_sizes["layers/extra.npy"] = 42
    with pytest.raises(ValidationError, match="keys must match exactly"):
        PackManifest.model_validate(dict(base, file_sizes_bytes=extra_sizes))

    # Path traversal key in artifact maps
    evil_sizes = dict(base["file_sizes_bytes"])
    evil_sha = dict(base["sha256_map"])
    evil_sizes["../escape.npy"] = 10
    evil_sha["../escape.npy"] = "a" * 64
    with pytest.raises(ValidationError, match="traversal"):
        PackManifest.model_validate(
            dict(base, file_sizes_bytes=evil_sizes, sha256_map=evil_sha)
        )

    # NaN / Inf rejection (allow_inf_nan=False)
    with pytest.raises(ValidationError):
        PackManifest.model_validate(dict(base, doses_um=[math.nan]))
    with pytest.raises(ValidationError):
        PackManifest.model_validate(dict(base, doses_um=[math.inf]))


def test_verify_pack_integrity_detects_corruption(tmp_path: Path) -> None:
    """verify_pack_integrity detects missing manifest, size mismatch, SHA-256 mismatch, and pin."""
    pack_dir, _manifest, manifest_sha = _create_synthetic_pack_v2(tmp_path, "demo_pack", "v1.0")

    ok_report = verify_pack_integrity(
        pack_dir, full_sha256=True, expected_manifest_sha256=manifest_sha
    )
    assert ok_report.ok
    assert ok_report.mismatches == ()

    # Pinned manifest mismatch
    pin_fail = verify_pack_integrity(
        pack_dir, full_sha256=True, expected_manifest_sha256="0" * 64
    )
    assert not pin_fail.ok
    assert any("manifest.json:sha256_mismatch" in m for m in pin_fail.mismatches)

    # Same-length byte flip -> passes sizes, fails full SHA-256
    target = pack_dir / "layers/gene_de.npy"
    orig = target.read_bytes()
    target.write_bytes(bytes([b ^ 0xFF for b in orig]))

    size_only = verify_pack_integrity(pack_dir, full_sha256=False)
    assert size_only.ok
    full_check = verify_pack_integrity(pack_dir, full_sha256=True)
    assert not full_check.ok
    assert any("layers/gene_de.npy:sha256_mismatch" in m for m in full_check.mismatches)

    # Size mismatch
    target.write_bytes(b"short")
    size_fail = verify_pack_integrity(pack_dir, full_sha256=False)
    assert not size_fail.ok
    assert any("layers/gene_de.npy:size_mismatch" in m for m in size_fail.mismatches)

    # Missing manifest.json
    missing_report = verify_pack_integrity(tmp_path / "does_not_exist")
    assert not missing_report.ok
    assert "manifest.json:missing_file" in missing_report.mismatches


# ---------------------------------------------------------------------------
# PackRegistry env resolution, list_packs (3-tier + v0.1), and ensure_local
# ---------------------------------------------------------------------------


def test_resolve_packs_root_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    pack_root = tmp_path / "packs_env"
    arg_root = tmp_path / "packs_arg"

    monkeypatch.delenv(ENV_PACK_ROOT, raising=False)
    monkeypatch.setenv(ENV_CACHE_DIR, str(cache_dir))
    assert resolve_packs_root() == cache_dir / "packs"

    monkeypatch.setenv(ENV_PACK_ROOT, str(pack_root))
    assert resolve_packs_root() == pack_root
    assert resolve_packs_root(arg_root) == arg_root

    with pytest.raises(ValueError, match="must not be blank"):
        resolve_packs_root("   ")


def test_list_packs_three_tier_policy_and_legacy_v01(tmp_path: Path) -> None:
    """list_packs enforces commercial_safe default, local_import_only toggle, and v0.1 Ajuste #5."""
    local_root = tmp_path / "local_packs"
    legacy_root = tmp_path / "legacy_indices"

    _create_synthetic_pack_v2(
        local_root, "tahoe_comm", "v1.0", license_tier="commercial_safe"
    )
    _create_synthetic_pack_v2(
        local_root, "lincs_local", "v1.0", license_tier="local_import_only"
    )
    _create_synthetic_pack_v2(
        local_root, "parse_nc", "v1.0", license_tier="academic_nc"
    )

    # Create legacy v0.1 index dirs including one with concentration_um=None (Ajuste #5).
    for ctx_id, conc in (("tahoe_solid", 0.5), ("k562_aligned", None)):
        ctx_dir = legacy_root / "v0.1" / ctx_id
        ctx_dir.mkdir(parents=True, exist_ok=True)
        (ctx_dir / "stage1_ranks.npz").write_bytes(b"legacy-s1")
        v01_manifest = {
            "index_version": "v0.1",
            "context_id": ctx_id,
            "cell_lineage": f"lineage_{ctx_id}",
            "concentration_um": conc,
            "n_perturbations": 12,
            "n_genes": 100,
            "file_sizes_bytes": {"stage1_ranks.npz": 9},
        }
        (ctx_dir / "manifest.json").write_text(
            json.dumps(v01_manifest), encoding="utf-8", newline="\n"
        )

    remote_catalog = (
        RemotePackCatalogEntry(
            pack_id="replogle_remote",
            version="v1.0",
            evidence_tier="experimental_direct",
            license_tier="commercial_safe",
            upstream_license="CC-BY-4.0",
            attribution="Replogle remote",
            n_perturbations=50,
            n_genes=500,
        ),
        RemotePackCatalogEntry(
            pack_id="illegal_remote_lincs",
            version="v1.0",
            evidence_tier="experimental_direct",
            license_tier="local_import_only",
            upstream_license="GEO",
            attribution="Should never be exposed remotely",
            n_perturbations=10,
            n_genes=10,
        ),
        RemotePackCatalogEntry(
            pack_id="cellgemma_nc_remote",
            version="v1.0",
            evidence_tier="virtual_cell_gpu",
            license_tier="academic_nc",
            upstream_license="Gemma Terms",
            attribution="Remote NC",
            n_perturbations=20,
            n_genes=200,
        ),
    )

    reg = PackRegistry(
        root=local_root,
        remote_catalog=remote_catalog,
        legacy_v01_root=legacy_root,
    )

    # 1) Default: commercial_safe (local + remote) + local installed local_import_only.
    # Excludes academic_nc and remote local_import_only.
    default_resp = reg.list_packs()
    default_ids = {p.pack_id: p for p in default_resp.packs}
    assert set(default_ids.keys()) == {"tahoe_comm", "lincs_local", "replogle_remote"}
    assert default_ids["tahoe_comm"].installed_locally is True
    assert default_ids["lincs_local"].installed_locally is True
    assert default_ids["lincs_local"].license_tier == "local_import_only"
    assert default_ids["replogle_remote"].installed_locally is False
    assert "parse_nc" not in default_ids
    assert "cellgemma_nc_remote" not in default_ids
    assert "illegal_remote_lincs" not in default_ids

    # 2) include_local_imports=False -> strictly commercial_safe only
    strict_comm = reg.list_packs(include_local_imports=False)
    assert {p.pack_id for p in strict_comm.packs} == {"tahoe_comm", "replogle_remote"}

    # 3) Requesting academic_nc filter without allow_non_commercial raises PackLicenseError
    with pytest.raises(PackLicenseError):
        reg.list_packs(license_tiers=["academic_nc"])

    # 4) include_v01=True without allow_non_commercial=True still hides v0.1
    no_nc_v01 = reg.list_packs(include_v01=True, allow_non_commercial=False)
    assert "tahoe_solid" not in {p.pack_id for p in no_nc_v01.packs}
    assert "k562_aligned" not in {p.pack_id for p in no_nc_v01.packs}

    # 5) allow_non_commercial=True + include_v01=True exposes NC packs + v0.1 read-only
    full_resp = reg.list_packs(allow_non_commercial=True, include_v01=True)
    full_by_id = {p.pack_id: p for p in full_resp.packs}
    assert {
        "tahoe_comm",
        "lincs_local",
        "parse_nc",
        "replogle_remote",
        "cellgemma_nc_remote",
        "tahoe_solid",
        "k562_aligned",
    } == set(full_by_id.keys())

    # Check Ajuste #5: concentration_um=None handled cleanly as empty doses_um=[]
    # Check WARN-2: unified upstream_license matches v01_compat.py (never "Gemma Terms of Use")
    expected_v01_license = (
        "Apache-2.0 (google/cellgemma-e4b) + "
        "Non-Commercial/RUO (Broad Drug Repurposing Hub 20200324)"
    )
    assert full_by_id["tahoe_solid"].evidence_tier == "virtual_cell_gpu"
    assert full_by_id["tahoe_solid"].license_tier == "academic_nc"
    assert full_by_id["tahoe_solid"].upstream_license == expected_v01_license
    assert full_by_id["tahoe_solid"].doses_um == [0.5]
    assert full_by_id["k562_aligned"].evidence_tier == "virtual_cell_gpu"
    assert full_by_id["k562_aligned"].license_tier == "academic_nc"
    assert full_by_id["k562_aligned"].upstream_license == expected_v01_license
    assert full_by_id["k562_aligned"].doses_um == []

    # Check WARN-2: ensure_local resolves legacy v0.1 dir iff allow_non_commercial=True
    with pytest.raises(PackLicenseError, match="allow_non_commercial=True"):
        reg.ensure_local("tahoe_solid", allow_non_commercial=False)
    assert (
        reg.ensure_local("tahoe_solid", allow_non_commercial=True)
        == legacy_root / "v0.1" / "tahoe_solid"
    )
    assert (
        reg.ensure_local("k562_aligned", version="v0.1", allow_non_commercial=True)
        == legacy_root / "v0.1" / "k562_aligned"
    )


def test_ensure_local_fast_path_zero_network_and_latest_version(tmp_path: Path) -> None:
    """Fast local path performs zero network calls and selects deterministic latest version."""
    local_root = tmp_path / "packs"
    _create_synthetic_pack_v2(local_root, "tahoe_core", "v1.2")
    dir_v110, _, sha_v110 = _create_synthetic_pack_v2(local_root, "tahoe_core", "v1.10")
    _create_synthetic_pack_v2(local_root, "lincs_local", "v1.0", license_tier="local_import_only")
    _create_synthetic_pack_v2(local_root, "nc_pack", "v1.0", license_tier="academic_nc")

    def _forbid_download(**_kwargs: Any) -> str:
        raise AssertionError("Download must never be invoked on a local hit")

    reg = PackRegistry(root=local_root, offline=True, download_fn=_forbid_download)

    # Deterministic latest version: v1.10 > v1.2
    resolved = reg.ensure_local("tahoe_core", verify_sha256=True)
    assert resolved == dir_v110

    # Explicit manifest SHA-256 check on local hit
    assert (
        reg.ensure_local("tahoe_core", version="v1.10", expected_manifest_sha256=sha_v110)
        == dir_v110
    )
    with pytest.raises(PackIntegrityError, match="SHA-256 mismatch"):
        reg.ensure_local("tahoe_core", version="v1.10", expected_manifest_sha256="f" * 64)

    # Local local_import_only pack is allowed to load locally
    assert reg.ensure_local("lincs_local") == local_root / "lincs_local" / "v1.0"

    # Local academic_nc pack blocked without opt-in, allowed with allow_non_commercial=True
    with pytest.raises(PackLicenseError):
        reg.ensure_local("nc_pack")
    assert reg.ensure_local("nc_pack", allow_non_commercial=True) == local_root / "nc_pack" / "v1.0"

    # Zero silent substitution when requested pack_id or version is absent
    with pytest.raises(PackNotAvailableError, match="zero silent substitution"):
        reg.ensure_local("nonexistent_pack")
    with pytest.raises(PackNotAvailableError, match="zero silent substitution"):
        reg.ensure_local("tahoe_core", version="v9.9")


def test_ensure_local_remote_download_pinned_and_security_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remote download checks pinned SHA-256, deletes corrupt files, and blocks NC/local_import."""
    monkeypatch.delenv(ENV_INDEX_REPO_ID, raising=False)
    remote_src = tmp_path / "hf_remote"
    local_root = tmp_path / "local_cache"

    _, _m_comm, sha_comm = _create_synthetic_pack_v2(
        remote_src, "tahoe_v2", "v1.0", license_tier="commercial_safe"
    )
    _, _m_nc, sha_nc = _create_synthetic_pack_v2(
        remote_src, "parse_nc", "v1.0", license_tier="academic_nc"
    )
    _, _m_tampered, sha_tampered = _create_synthetic_pack_v2(
        remote_src, "sneaky_pack", "v1.0", license_tier="academic_nc"
    )

    catalog = (
        RemotePackCatalogEntry(
            pack_id="tahoe_v2",
            version="v1.0",
            evidence_tier="experimental_direct",
            license_tier="commercial_safe",
            upstream_license="CC-BY-4.0",
            attribution="Tahoe",
            n_perturbations=4,
            n_genes=10,
        ),
        RemotePackCatalogEntry(
            pack_id="parse_nc",
            version="v1.0",
            evidence_tier="experimental_direct",
            license_tier="academic_nc",
            upstream_license="CC-BY-NC-4.0",
            attribution="Parse",
            n_perturbations=4,
            n_genes=10,
            manifest_sha256=sha_nc,
        ),
        RemotePackCatalogEntry(
            pack_id="lincs_remote_forbidden",
            version="v1.0",
            evidence_tier="experimental_direct",
            license_tier="local_import_only",
            upstream_license="GEO",
            attribution="LINCS",
            n_perturbations=4,
            n_genes=10,
        ),
        RemotePackCatalogEntry(
            pack_id="sneaky_pack",
            version="v1.0",
            evidence_tier="experimental_direct",
            # Catalog claims commercial_safe, but downloaded manifest is academic_nc!
            license_tier="commercial_safe",
            upstream_license="CC-BY-4.0",
            attribution="Tampered",
            n_perturbations=4,
            n_genes=10,
            manifest_sha256=sha_tampered,
        ),
    )

    # 1) License blocks BEFORE any network call (0 calls logged)
    zero_calls: list[dict[str, Any]] = []
    reg_guard = PackRegistry(
        root=local_root,
        remote_catalog=catalog,
        download_fn=_make_mock_downloader(remote_src, call_log=zero_calls),
    )
    with pytest.raises(PackLicenseError):
        reg_guard.ensure_local("parse_nc")
    with pytest.raises(PackLicenseError, match="phenocel pack import lincs"):
        reg_guard.ensure_local("lincs_remote_forbidden")
    assert zero_calls == []

    # 2) Unpinned manifest refused without allow_unpinned_manifest=True
    with pytest.raises(PackIntegrityError, match="unpinned manifest"):
        reg_guard.ensure_local("tahoe_v2")
    assert zero_calls == []

    # 3) Tampered manifest claiming academic_nc is rejected and unlinked BEFORE data downloads
    tamper_calls: list[dict[str, Any]] = []
    reg_tamper = PackRegistry(
        root=local_root,
        remote_catalog=catalog,
        download_fn=_make_mock_downloader(remote_src, call_log=tamper_calls),
    )
    with pytest.raises(PackLicenseError, match="academic_nc"):
        reg_tamper.ensure_local("sneaky_pack")
    assert len(tamper_calls) == 1
    assert tamper_calls[0]["filename"].endswith("manifest.json")
    assert not (local_root / "sneaky_pack" / "v1.0" / "manifest.json").exists()

    # 4) Corrupt artifact download deletes corrupt file immediately
    reg_corrupt = PackRegistry(
        root=local_root / "corrupt_run",
        remote_catalog=catalog,
        pinned_manifest_sha256={"v0.2": {"tahoe_v2": sha_comm}},
        download_fn=_make_mock_downloader(remote_src, corrupt_files={"gene_de.npy"}),
    )
    with pytest.raises(PackIntegrityError, match="failed SHA-256 verification and was removed"):
        reg_corrupt.ensure_local("tahoe_v2")
    assert not (
        local_root / "corrupt_run" / "tahoe_v2" / "v1.0" / "layers" / "gene_de.npy"
    ).exists()

    # 5) Clean pinned download succeeds and passes full SHA-256 verification
    dl_calls: list[dict[str, Any]] = []
    reg_ok = PackRegistry(
        root=local_root / "ok_run",
        remote_catalog=catalog,
        pinned_manifest_sha256={"v0.2": {"tahoe_v2": sha_comm}},
        download_fn=_make_mock_downloader(remote_src, call_log=dl_calls),
    )
    out_dir = reg_ok.ensure_local("tahoe_v2", verify_sha256=True)
    assert out_dir == local_root / "ok_run" / "tahoe_v2" / "v1.0"
    assert reg_ok.verify("tahoe_v2", "v1.0", full_sha256=True).ok
    assert len(dl_calls) == 1 + len(REQUIRED_PACK_V2_FILES)


def test_ensure_local_atomic_manifest_staging_recovers_on_same_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BLOCK-1 + WARN-3: aborted download leaves no manifest.json; retry on same root recovers."""
    monkeypatch.delenv(ENV_INDEX_REPO_ID, raising=False)
    remote_src = tmp_path / "hf_remote"
    same_root = tmp_path / "retry_root"

    _, _m_comm, sha_comm = _create_synthetic_pack_v2(
        remote_src, "tahoe_v2", "v1.0", license_tier="commercial_safe"
    )
    catalog = (
        RemotePackCatalogEntry(
            pack_id="tahoe_v2",
            version="v1.0",
            evidence_tier="experimental_direct",
            license_tier="commercial_safe",
            upstream_license="CC-BY-4.0",
            attribution="Tahoe",
            n_perturbations=4,
            n_genes=10,
        ),
    )

    # Attempt 1: artifact SHA-256 corruption mid-download
    reg_fail = PackRegistry(
        root=same_root,
        remote_catalog=catalog,
        pinned_manifest_sha256={"v0.2": {"tahoe_v2": sha_comm}},
        download_fn=_make_mock_downloader(remote_src, corrupt_files={"gene_de.npy"}),
    )
    with pytest.raises(PackIntegrityError, match="failed SHA-256 verification"):
        reg_fail.ensure_local("tahoe_v2")

    pack_target = same_root / "tahoe_v2" / "v1.0"
    assert not (pack_target / "manifest.json").exists()
    assert not any(p.name.startswith(".manifest") for p in pack_target.iterdir())
    listed_after_fail = {p.pack_id: p for p in reg_fail.list_packs().packs}
    assert listed_after_fail["tahoe_v2"].installed_locally is False

    # Attempt 2: plant stale bytes at an existing artifact path and return external cache path
    # (WARN-3: _fetch must overwrite stale dest_path whenever returned_path != dest_path)
    stale_meta = pack_target / "metadata.parquet"
    stale_meta.parent.mkdir(parents=True, exist_ok=True)
    stale_meta.write_bytes(b"stale-corrupted-bytes-from-aborted-run")

    def _external_cache_downloader(
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        revision: str,
        local_dir: str,
        token: str | None = None,
    ) -> str:
        _ = (repo_id, repo_type, revision, local_dir, token)
        return str(remote_src / filename)

    reg_retry = PackRegistry(
        root=same_root,
        remote_catalog=catalog,
        pinned_manifest_sha256={"v0.2": {"tahoe_v2": sha_comm}},
        download_fn=_external_cache_downloader,
    )
    recovered_dir = reg_retry.ensure_local("tahoe_v2", verify_sha256=True)
    assert recovered_dir == pack_target
    assert (pack_target / "manifest.json").is_file()
    assert not any(p.name.startswith(".manifest") for p in pack_target.iterdir())
    assert reg_retry.verify("tahoe_v2", "v1.0", full_sha256=True).ok
    listed_after_ok = {p.pack_id: p for p in reg_retry.list_packs().packs}
    assert listed_after_ok["tahoe_v2"].installed_locally is True


# ---------------------------------------------------------------------------
# Official v0.2 remote catalog, SHA-256 trust anchors & HF staging validator
# ---------------------------------------------------------------------------


def _load_publish_hf_packs_v2_module() -> Any:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "publish_hf_packs_v2.py"
    spec = importlib.util.spec_from_file_location("publish_hf_packs_v2", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_official_remote_catalog_v02_contracts_and_pins(tmp_path: Path) -> None:
    """OFFICIAL_REMOTE_CATALOG exposes 4 pinned commercial_safe experimental_direct v0.2.0 packs."""
    expected_ids = ("emeraldbay", "replogle_k562", "replogle_rpe1", "tahoe_100m_full")
    actual_ids = tuple(entry.pack_id for entry in OFFICIAL_REMOTE_CATALOG)
    assert actual_ids == expected_ids
    assert set(PINNED_MANIFEST_SHA256["v0.2"].keys()) == set(expected_ids)

    expected_disk_mb = {
        "emeraldbay": 40.835,
        "replogle_k562": 42.487,
        "replogle_rpe1": 50.289,
        "tahoe_100m_full": 237.863,
    }
    for entry in OFFICIAL_REMOTE_CATALOG:
        assert entry.version == "0.2.0"
        assert entry.license_tier == "commercial_safe"
        assert entry.evidence_tier == "experimental_direct"
        assert entry.repo_subdir is None
        assert entry.revision == DEFAULT_PACK_RELEASE_TAG == "v0.2"
        assert entry.manifest_sha256 is not None
        assert len(entry.manifest_sha256) == 64
        assert entry.manifest_sha256 == PINNED_MANIFEST_SHA256["v0.2"][entry.pack_id]
        assert entry.disk_mb == expected_disk_mb[entry.pack_id]
        assert entry.n_perturbations > 0
        assert entry.n_genes > 0
        assert len(entry.cell_lines) >= 1

    # Offline registry with empty local dir lists all 4 official packs as remote commercial_safe.
    reg = PackRegistry(root=tmp_path, offline=True)
    listed = reg.list_packs(include_remote=True)
    assert tuple(p.pack_id for p in listed.packs) == expected_ids
    assert all(p.installed_locally is False for p in listed.packs)
    assert all(p.license_tier == "commercial_safe" for p in listed.packs)
    assert all(p.evidence_tier == "experimental_direct" for p in listed.packs)
    assert sum(1 for p in listed.packs if p.license_tier == "academic_nc") == 0


def test_publish_hf_packs_v2_dry_run_validation_and_registry_path_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """scripts/publish_hf_packs_v2.py validates pins/licenses and matches ensure_local paths."""
    monkeypatch.delenv(ENV_INDEX_REPO_ID, raising=False)
    mod = _load_publish_hf_packs_v2_module()

    staging_root = tmp_path / "staging"
    local_cache = tmp_path / "local_cache"

    _, comm_manifest, comm_sha = _create_synthetic_pack_v2(
        staging_root,
        "synth_comm",
        "0.2.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        extra_layers={"pathway_activity": "layers/pathway_activity.npy"},
    )
    _, _nc_manifest, nc_sha = _create_synthetic_pack_v2(
        staging_root,
        "synth_nc",
        "0.2.0",
        evidence_tier="experimental_direct",
        license_tier="academic_nc",
        upstream_license="CC-BY-NC-4.0",
    )
    _, _local_manifest, local_sha = _create_synthetic_pack_v2(
        staging_root,
        "synth_lincs",
        "0.2.0",
        evidence_tier="experimental_direct",
        license_tier="local_import_only",
        upstream_license="NCBI GEO",
    )

    pins = {
        "v0.2": {
            "synth_comm": comm_sha,
            "synth_nc": nc_sha,
            "synth_lincs": local_sha,
        }
    }

    # 1) Passes on commercial_safe + pinned SHA-256 (0 network calls in --dry-run)
    summary = mod.publish_packs(
        packs_root=staging_root,
        tag="v0.2",
        pack_ids=["synth_comm"],
        version="0.2.0",
        dry_run=True,
        pinned_manifest_sha256=pins,
    )
    assert summary["dry_run"] is True
    assert summary["published"] is False
    assert summary["n_packs"] == 1
    pack_info = summary["packs"][0]
    assert pack_info["pack_id"] == "synth_comm"
    assert pack_info["path_in_repo"] == "synth_comm/0.2.0"
    assert pack_info["manifest_sha256"] == comm_sha
    assert pack_info["pinned_sha256_verified"] is True

    staged_repo_paths = [f["repo_path"] for f in pack_info["files"]]
    expected_repo_paths = [
        f"synth_comm/0.2.0/{rel}"
        for rel in ["manifest.json", *comm_manifest.expected_artifact_files()]
    ]
    assert staged_repo_paths == expected_repo_paths

    # 2) CLI --dry-run --json produces portable JSON containing zero host absolute paths
    exit_code = mod.main(
        [
            "--packs-root",
            str(staging_root),
            "--packs",
            "synth_comm",
            "--version",
            "0.2.0",
            "--dry-run",
            "--allow-unpinned",
            "--json",
        ]
    )
    assert exit_code == 0
    raw_json_out = capsys.readouterr().out
    assert str(staging_root) not in raw_json_out
    parsed_cli = json.loads(raw_json_out)
    assert parsed_cli["packs"][0]["path_in_repo"] == "synth_comm/0.2.0"

    # 3) Rejects academic_nc pack
    with pytest.raises(PackLicenseError, match="academic_nc"):
        mod.validate_staging_packs(
            packs_root=staging_root,
            tag="v0.2",
            pack_ids=["synth_nc"],
            version="0.2.0",
            pinned_manifest_sha256=pins,
        )

    # 4) Rejects local_import_only pack
    with pytest.raises(PackLicenseError, match="local_import_only"):
        mod.validate_staging_packs(
            packs_root=staging_root,
            tag="v0.2",
            pack_ids=["synth_lincs"],
            version="0.2.0",
            pinned_manifest_sha256=pins,
        )

    # 5) Rejects SHA-256 pin mismatch
    with pytest.raises(PackIntegrityError, match="sha256_mismatch"):
        mod.validate_staging_packs(
            packs_root=staging_root,
            tag="v0.2",
            pack_ids=["synth_comm"],
            version="0.2.0",
            pinned_manifest_sha256={"v0.2": {"synth_comm": "0" * 64}},
        )

    # 6) Exact remote_path == "<pack_id>/<version>/<rel>" parity with PackRegistry.ensure_local
    dl_calls: list[dict[str, Any]] = []
    entry = RemotePackCatalogEntry(
        pack_id="synth_comm",
        version="0.2.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC-BY-4.0",
        attribution="Synthetic",
        n_perturbations=4,
        n_genes=10,
        layers_available=("gene_de", "pathway_activity"),
        manifest_sha256=comm_sha,
        repo_subdir=None,
        revision="v0.2",
    )
    reg = PackRegistry(
        root=local_cache,
        remote_catalog=(entry,),
        pinned_manifest_sha256=pins,
        download_fn=_make_mock_downloader(staging_root, call_log=dl_calls),
    )
    out_dir = reg.ensure_local("synth_comm", version="0.2.0", verify_sha256=True)
    assert out_dir == local_cache / "synth_comm" / "0.2.0"
    downloaded_repo_paths = [call["filename"] for call in dl_calls]
    assert downloaded_repo_paths == staged_repo_paths
    assert all(call["revision"] == "v0.2" for call in dl_calls)
    assert all(call["repo_type"] == "dataset" for call in dl_calls)
