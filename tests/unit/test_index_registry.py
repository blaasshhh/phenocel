"""Unit tests for ``phenocel.index.registry`` (D2 trust anchor, offline, SHA-256 integrity)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from phenocel.index import DEFAULT_INDEX_REPO_ID as INDEX_PKG_DEFAULT_REPO_ID
from phenocel.index.registry import (
    DEFAULT_INDEX_REPO_ID,
    DEFAULT_INDEX_VERSION,
    ENV_CACHE_DIR,
    ENV_INDEX_REPO_ID,
    ENV_INDEX_ROOT,
    ENV_OFFLINE,
    INDEX_ARTIFACT_FILES,
    PINNED_MANIFEST_SHA256,
    IndexIntegrityError,
    IndexNotAvailableError,
    IndexRegistry,
    default_cache_dir,
    resolve_indices_root,
    sha256_file,
)


def _make_mock_downloader(
    source_root: Path,
    *,
    corrupt_files: set[str] | None = None,
    call_log: list[dict[str, Any]] | None = None,
) -> Any:
    """Create a deterministic ``download_fn`` copying artifacts from ``source_root``."""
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
        if Path(filename).name in corrupt:
            dst.write_bytes(b"corrupted-payload-bytes")
        return str(dst)

    return _download


def test_env_resolution_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``resolve_indices_root`` honors arg > ``PHENOCEL_INDEX_ROOT`` > ``PHENOCEL_CACHE_DIR``."""
    cache_dir = tmp_path / "custom_cache"
    idx_root = tmp_path / "custom_indices"
    arg_root = tmp_path / "arg_indices"

    monkeypatch.delenv(ENV_INDEX_ROOT, raising=False)
    monkeypatch.setenv(ENV_CACHE_DIR, str(cache_dir))
    assert default_cache_dir() == cache_dir
    assert resolve_indices_root() == cache_dir / "indices"

    monkeypatch.setenv(ENV_INDEX_ROOT, str(idx_root))
    assert resolve_indices_root() == idx_root
    assert resolve_indices_root(arg_root) == arg_root


def test_registry_validates_context_id_and_version(tmp_path: Path) -> None:
    """Invalid context IDs and path-traversal version strings are strictly rejected."""
    for bad_ver in ("", "   ", "../v0.1", "v0.1/sub", "v0.1\\sub", "..", "."):
        with pytest.raises(ValueError, match="Invalid index version"):
            IndexRegistry(root=tmp_path, version=bad_ver)

    reg = IndexRegistry(root=tmp_path)
    with pytest.raises(ValueError, match="Unsupported context_id"):
        reg.context_dir("invalid_ctx")  # type: ignore[arg-type]


def test_complete_local_index_uses_zero_network(
    synthetic_indices_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all 5 local files exist, ``ensure_local`` makes zero network calls."""
    monkeypatch.delenv(ENV_INDEX_REPO_ID, raising=False)
    calls: list[dict[str, Any]] = []

    def _forbid_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        raise AssertionError("Download must not be called when local index is complete")

    reg = IndexRegistry(
        root=synthetic_indices_root,
        version=DEFAULT_INDEX_VERSION,
        offline=True,
        download_fn=_forbid_download,
    )
    assert reg.missing_files("tahoe_solid") == ()
    assert reg.is_local_complete("tahoe_solid")
    assert set(reg.list_local_contexts()) == {"tahoe_solid", "k562_aligned"}

    # Verify missing_files() reports all missing artifacts for an empty directory and partial dirs.
    empty_reg = IndexRegistry(root=synthetic_indices_root / "empty_root", offline=True)
    assert empty_reg.missing_files("tahoe_solid") == INDEX_ARTIFACT_FILES
    assert not empty_reg.is_local_complete("tahoe_solid")
    partial_dir = empty_reg.context_dir("tahoe_solid")
    partial_dir.mkdir(parents=True, exist_ok=True)
    (partial_dir / "manifest.json").write_text("{}", encoding="utf-8", newline="\n")
    assert empty_reg.missing_files("tahoe_solid") == INDEX_ARTIFACT_FILES[1:]

    ctx_dir = reg.ensure_local("tahoe_solid", verify_sha256=True)
    assert ctx_dir == synthetic_indices_root / "v0.1" / "tahoe_solid"
    assert calls == []

    # Explicit expected_manifest_sha256 is verified even on local hit.
    real_sha = sha256_file(ctx_dir / "manifest.json")
    assert reg.ensure_local("tahoe_solid", expected_manifest_sha256=real_sha) == ctx_dir
    with pytest.raises(IndexIntegrityError, match="SHA-256 mismatch"):
        reg.ensure_local("tahoe_solid", expected_manifest_sha256="0" * 64)


def test_local_size_mismatch_raises_integrity_error(synthetic_indices_root: Path) -> None:
    """Tampering with a local file size triggers ``IndexIntegrityError``."""
    ctx_dir = synthetic_indices_root / "v0.1" / "tahoe_solid"
    (ctx_dir / "metadata.parquet").write_bytes(b"short")

    reg = IndexRegistry(root=synthetic_indices_root)
    with pytest.raises(IndexIntegrityError, match="size_mismatch"):
        reg.ensure_local("tahoe_solid")

    report = reg.verify("tahoe_solid", full=False)
    assert not report.ok
    assert report.mode == "sizes"
    assert any("metadata.parquet:size_mismatch" in m for m in report.mismatches)


def test_repo_id_default_precedence_and_explicit_opt_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``repo_id`` resolves with precedence arg > ``PHENOCEL_INDEX_REPO_ID`` > default."""
    monkeypatch.delenv(ENV_INDEX_REPO_ID, raising=False)
    monkeypatch.delenv(ENV_OFFLINE, raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    assert DEFAULT_INDEX_REPO_ID == "blaasshhh/phenocel-indices"
    assert INDEX_PKG_DEFAULT_REPO_ID == DEFAULT_INDEX_REPO_ID

    # 1. Default fallback when neither arg nor env var is set.
    reg_default = IndexRegistry(root=tmp_path)
    assert reg_default.repo_id == DEFAULT_INDEX_REPO_ID == "blaasshhh/phenocel-indices"

    # 2. Environment variable overrides default.
    monkeypatch.setenv(ENV_INDEX_REPO_ID, "  custom-org/custom-indices  ")
    reg_env = IndexRegistry(root=tmp_path)
    assert reg_env.repo_id == "custom-org/custom-indices"

    # 3. Explicit repo_id argument overrides environment variable.
    reg_arg = IndexRegistry(root=tmp_path, repo_id="  arg-org/arg-indices  ")
    assert reg_arg.repo_id == "arg-org/arg-indices"

    # 4. Blank explicit repo_id fails loudly.
    with pytest.raises(ValueError, match="repo_id must not be blank"):
        IndexRegistry(root=tmp_path, repo_id="   ")

    # 5. Explicit opt-out values disable remote repo without setting offline=True.
    for opt_out in ("", "   ", "none", "NONE", "disabled", "Off"):
        monkeypatch.setenv(ENV_INDEX_REPO_ID, opt_out)
        reg_disabled = IndexRegistry(root=tmp_path)
        assert reg_disabled.repo_id is None
        assert not reg_disabled.offline

    # Explicit repo_id still wins even when env var opts out.
    monkeypatch.setenv(ENV_INDEX_REPO_ID, "")
    assert IndexRegistry(root=tmp_path, repo_id="arg-org/indices").repo_id == "arg-org/indices"


def test_offline_and_missing_repo_id_fail_actionably(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing files raise actionable ``IndexNotAvailableError`` when offline or opted out."""
    monkeypatch.delenv(ENV_INDEX_REPO_ID, raising=False)
    monkeypatch.delenv(ENV_OFFLINE, raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    calls: list[dict[str, Any]] = []

    def _forbid_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        raise AssertionError("Download must not be invoked when offline or opted out")

    # offline=True prevents any download even with DEFAULT_INDEX_REPO_ID active.
    reg_offline = IndexRegistry(root=tmp_path, offline=True, download_fn=_forbid_download)
    assert reg_offline.repo_id == DEFAULT_INDEX_REPO_ID
    with pytest.raises(IndexNotAvailableError, match="offline mode"):
        reg_offline.ensure_local("tahoe_solid")

    # PHENOCEL_OFFLINE=1 also blocks network calls with DEFAULT_INDEX_REPO_ID active.
    monkeypatch.setenv(ENV_OFFLINE, "1")
    reg_env_offline = IndexRegistry(root=tmp_path, download_fn=_forbid_download)
    assert reg_env_offline.repo_id == DEFAULT_INDEX_REPO_ID
    assert reg_env_offline.offline
    with pytest.raises(IndexNotAvailableError, match="offline mode"):
        reg_env_offline.ensure_local("tahoe_solid")

    # Explicit env opt-out ("" and "none") disables remote repo and fails actionably.
    monkeypatch.delenv(ENV_OFFLINE, raising=False)
    for opt_out in ("", "none"):
        monkeypatch.setenv(ENV_INDEX_REPO_ID, opt_out)
        reg_no_repo = IndexRegistry(root=tmp_path, download_fn=_forbid_download)
        assert reg_no_repo.repo_id is None
        with pytest.raises(IndexNotAvailableError, match=ENV_INDEX_REPO_ID):
            reg_no_repo.ensure_local("tahoe_solid")

    assert calls == []


def test_d2_trust_anchor_blocks_unpinned_manifest_before_download(
    synthetic_indices_root: Path,
    tmp_path: Path,
) -> None:
    """D2: unpinned versions are rejected with ``IndexIntegrityError`` BEFORE downloading."""
    dst_root = tmp_path / "client_cache"
    calls: list[dict[str, Any]] = []
    dl = _make_mock_downloader(synthetic_indices_root, call_log=calls)

    # Custom version 'v9.9' has no pinned digest in PINNED_MANIFEST_SHA256.
    reg_strict = IndexRegistry(
        root=dst_root,
        version="v9.9",
        repo_id="org/phenocel-indices",
        download_fn=dl,
        allow_unpinned_manifest=False,
    )
    with pytest.raises(IndexIntegrityError, match="unpinned manifest"):
        reg_strict.ensure_local("tahoe_solid")
    assert calls == [], "Must refuse unpinned manifest BEFORE issuing any download call"


def test_d2_trust_anchor_pinned_and_allow_unpinned_download(
    synthetic_indices_root: Path,
    tmp_path: Path,
) -> None:
    """D2: pinned SHA-256 download succeeds; wrong pinned digest deletes manifest and raises."""
    manifest_sha = sha256_file(synthetic_indices_root / "v0.1" / "tahoe_solid" / "manifest.json")

    # 1. Wrong pinned SHA-256 -> manifest deleted, IndexIntegrityError raised, no data downloaded.
    bad_root = tmp_path / "bad_pin"
    bad_calls: list[dict[str, Any]] = []
    reg_bad = IndexRegistry(
        root=bad_root,
        version="v0.1",
        repo_id="org/phenocel-indices",
        download_fn=_make_mock_downloader(synthetic_indices_root, call_log=bad_calls),
        expected_manifest_sha256="f" * 64,
    )
    with pytest.raises(IndexIntegrityError, match="trust-anchor mismatch"):
        reg_bad.ensure_local("tahoe_solid")
    assert len(bad_calls) == 1
    assert bad_calls[0]["filename"] == "v0.1/tahoe_solid/manifest.json"
    assert not (bad_root / "v0.1" / "tahoe_solid" / "manifest.json").exists()

    # 2. Matching expected_manifest_sha256 -> downloads all 5 files and verifies SHA-256.
    ok_root = tmp_path / "ok_pin"
    ok_calls: list[dict[str, Any]] = []
    reg_ok = IndexRegistry(
        root=ok_root,
        version="v0.1",
        repo_id="org/phenocel-indices",
        download_fn=_make_mock_downloader(synthetic_indices_root, call_log=ok_calls),
        expected_manifest_sha256=manifest_sha,
    )
    out_dir = reg_ok.ensure_local("tahoe_solid", verify_sha256=True)
    assert len(ok_calls) == len(INDEX_ARTIFACT_FILES)
    assert ok_calls[0]["filename"] == "v0.1/tahoe_solid/manifest.json"
    assert reg_ok.is_local_complete("tahoe_solid")
    assert out_dir == ok_root / "v0.1" / "tahoe_solid"

    # 3. Explicit allow_unpinned_manifest=True succeeds for custom version when opted in.
    v2_src = tmp_path / "src_v2"
    shutil.copytree(synthetic_indices_root / "v0.1", v2_src / "v0.2")
    unpinned_root = tmp_path / "unpinned_ok"
    reg_unpinned = IndexRegistry(
        root=unpinned_root,
        version="v0.2",
        repo_id="org/phenocel-indices",
        download_fn=_make_mock_downloader(v2_src),
        allow_unpinned_manifest=True,
    )
    assert reg_unpinned.ensure_local("tahoe_solid") == unpinned_root / "v0.2" / "tahoe_solid"


def test_corrupt_downloaded_artifact_is_deleted(
    synthetic_indices_root: Path,
    tmp_path: Path,
) -> None:
    """When a downloaded data artifact fails SHA-256, it is deleted before raising."""
    manifest_sha = sha256_file(synthetic_indices_root / "v0.1" / "tahoe_solid" / "manifest.json")
    dst_root = tmp_path / "corrupt_dl"
    reg = IndexRegistry(
        root=dst_root,
        version="v0.1",
        repo_id="org/phenocel-indices",
        download_fn=_make_mock_downloader(
            synthetic_indices_root, corrupt_files={"stage1_ranks.npz"}
        ),
        expected_manifest_sha256=manifest_sha,
    )
    with pytest.raises(IndexIntegrityError, match="stage1_ranks.npz"):
        reg.ensure_local("tahoe_solid")

    corrupt_path = dst_root / "v0.1" / "tahoe_solid" / "stage1_ranks.npz"
    assert not corrupt_path.exists(), "Corrupt downloaded artifact must be removed from disk"


def test_verify_synthetic_and_pinned_manifest_behavior(synthetic_indices_root: Path) -> None:
    """``verify()`` passes synthetic indices by default and checks pinned hash when requested."""
    reg = IndexRegistry(root=synthetic_indices_root, version="v0.1")
    report_default = reg.verify("tahoe_solid", full=True)
    assert report_default.ok
    assert report_default.mode == "sha256"
    assert report_default.mismatches == ()

    # Pinned v0.1 digests are for production manifests, so verify_pinned_manifest=True flags synth.
    report_pinned = reg.verify("tahoe_solid", full=True, verify_pinned_manifest=True)
    assert not report_pinned.ok
    assert any("manifest.json:sha256_mismatch" in m for m in report_pinned.mismatches)

    # Passing the synthetic manifest's actual SHA-256 passes pinned verification.
    synth_sha = sha256_file(synthetic_indices_root / "v0.1" / "tahoe_solid" / "manifest.json")
    report_explicit = reg.verify(
        "tahoe_solid",
        full=True,
        verify_pinned_manifest=True,
        expected_manifest_sha256=synth_sha,
    )
    assert report_explicit.ok

    # Verify PINNED_MANIFEST_SHA256 structure for v0.1.
    assert set(PINNED_MANIFEST_SHA256["v0.1"].keys()) == {"tahoe_solid", "k562_aligned"}
    for digest in PINNED_MANIFEST_SHA256["v0.1"].values():
        assert len(digest) == 64
