"""Zero-GPU, Zero-Network unit tests for ``scripts/deploy_hf_space.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import deploy_hf_space as dhs  # noqa: E402


def _create_fake_repo(tmp_path: Path) -> Path:
    """Create a realistic minimal PhenoCel repo tree including forbidden directories."""
    repo = tmp_path / "repo"
    repo.mkdir()

    (repo / "pyproject.toml").write_text(
        '[project]\nname = "phenocel"\nversion = "0.1.0"\nreadme = "README.md"\n',
        encoding="utf-8",
    )
    (repo / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
    (repo / ".dockerignore").write_text(".git\n.venv\n.cache\n", encoding="utf-8")

    # Root README should NOT overwrite Space README (app/SPACE_README.md wins)
    (repo / "README.md").write_text("# Root Repo README\n", encoding="utf-8")

    # src/phenocel + bytecode leak
    src_pkg = repo / "src" / "phenocel"
    (src_pkg / "__pycache__").mkdir(parents=True)
    (src_pkg / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    (src_pkg / "schemas.py").write_text("# schemas\n", encoding="utf-8")
    (src_pkg / "__pycache__" / "schemas.cpython-312.pyc").write_bytes(b"\x00\x01")
    (src_pkg / "stale.pyc").write_bytes(b"\x00")

    # app/ files + spatial_v0.1 + web with forbidden build/deps/env artifacts
    (repo / "app" / "data" / "spatial_v0.1").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "api.py").write_text("# api\n", encoding="utf-8")
    (repo / "app" / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "COPY pyproject.toml LICENSE README.md ./\n"
        "EXPOSE 7860\n",
        encoding="utf-8",
    )
    (repo / "app" / "SPACE_README.md").write_text(
        "---\n"
        "title: PhenoCel Spatial Atlas\n"
        "sdk: docker\n"
        "app_port: 7860\n"
        "license: apache-2.0\n"
        "---\n\n# Space Card\n",
        encoding="utf-8",
    )
    (repo / "app" / "data" / "spatial_v0.1" / "tahoe_solid_spatial_3d.json").write_text(
        "{}", encoding="utf-8"
    )
    (repo / "app" / "data" / "spatial_v0.1" / "k562_aligned_spatial_3d.json").write_text(
        "{}", encoding="utf-8"
    )

    web = repo / "app" / "web"
    (web / "src").mkdir(parents=True)
    (web / "package.json").write_text('{"name": "phenocel-atlas"}\n', encoding="utf-8")
    (web / "src" / "App.tsx").write_text("export const App = () => null;\n", encoding="utf-8")
    # Forbidden items inside app/web that MUST be excluded
    (web / "node_modules" / "react").mkdir(parents=True)
    (web / "node_modules" / "react" / "index.js").write_text("// dep\n", encoding="utf-8")
    (web / "dist").mkdir(parents=True)
    (web / "dist" / "index.html").write_text("<html></html>\n", encoding="utf-8")
    (web / ".vite").mkdir(parents=True)
    (web / ".vite" / "cache.json").write_text("{}", encoding="utf-8")
    (web / "tsconfig.tsbuildinfo").write_text("{}", encoding="utf-8")
    (web / ".env.local").write_text("SECRET=1\n", encoding="utf-8")

    # Benchmarks (only the 2 allowlisted JSONs should be staged)
    (repo / "benchmarks").mkdir()
    (repo / "benchmarks" / "results_v0.1.json").write_text("{}", encoding="utf-8")
    (repo / "benchmarks" / "s3c_mode_b_cohorts_v0.1.json").write_text("{}", encoding="utf-8")
    (repo / "benchmarks" / "s4b_mcp_biomcp_e2e.json").write_text("{}", encoding="utf-8")

    # Forbidden top-level directories/files that MUST NOT be staged
    (repo / ".cache" / "indices").mkdir(parents=True)
    (repo / ".cache" / "indices" / "huge.npy").write_bytes(b"0" * 16)
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").write_text("", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_dummy.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (repo / ".env").write_text("HF_TOKEN=secret\n", encoding="utf-8")
    (repo / "local.sqlite").write_bytes(b"sqlite")

    return repo


def test_stage_allowlist_mapping_and_zero_forbidden_leaks(tmp_path: Path) -> None:
    repo = _create_fake_repo(tmp_path)
    stage_dir = tmp_path / "stage"

    summary = dhs.stage_space_bundle(repo, stage_dir)

    assert summary.file_count == len(summary.relative_files)
    assert summary.total_bytes > 0
    staged_set = set(summary.relative_files)

    # Exact root mappings
    assert "Dockerfile" in staged_set
    assert "README.md" in staged_set
    assert "app/Dockerfile" not in staged_set
    assert "app/SPACE_README.md" not in staged_set
    assert "# Space Card" in (stage_dir / "README.md").read_text(encoding="utf-8")
    assert "# Root Repo README" not in (stage_dir / "README.md").read_text(encoding="utf-8")

    # Exact allowlisted benchmarks only
    assert "benchmarks/results_v0.1.json" in staged_set
    assert "benchmarks/s3c_mode_b_cohorts_v0.1.json" in staged_set
    assert "benchmarks/s4b_mcp_biomcp_e2e.json" not in staged_set

    # Source & frontend files copied cleanly without forbidden artifacts
    assert "src/phenocel/__init__.py" in staged_set
    assert "src/phenocel/schemas.py" in staged_set
    assert "app/web/package.json" in staged_set
    assert "app/web/src/App.tsx" in staged_set

    # Strictly zero forbidden leaks
    for rel in summary.relative_files:
        assert not rel.startswith(".cache/")
        assert not rel.startswith(".git/")
        assert not rel.startswith(".venv/")
        assert not rel.startswith("tests/")
        assert "node_modules" not in rel
        assert not rel.startswith("app/web/dist/")
        assert ".vite" not in rel
        assert "__pycache__" not in rel
        assert not rel.endswith((".pyc", ".tsbuildinfo", ".sqlite"))
        assert ".env" not in Path(rel).name


def test_verify_staged_bundle_rejects_forbidden_and_bad_frontmatter(tmp_path: Path) -> None:
    repo = _create_fake_repo(tmp_path)
    stage_dir = tmp_path / "stage_bad"
    dhs.stage_space_bundle(repo, stage_dir)

    # Inject a forbidden file and confirm strict rejection
    leak = stage_dir / "app" / "web" / "dist" / "leak.js"
    leak.parent.mkdir(parents=True, exist_ok=True)
    leak.write_text("console.log(1);", encoding="utf-8")
    with pytest.raises(ValueError, match="Forbidden paths"):
        dhs.verify_staged_bundle(stage_dir)
    leak.unlink()
    leak.parent.rmdir()

    # Corrupt README frontmatter (missing app_port: 7860)
    (stage_dir / "README.md").write_text("---\nsdk: docker\n---\n# Bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="app_port: 7860"):
        dhs.verify_staged_bundle(stage_dir)


def test_deploy_dry_run_and_mocked_hf_api(tmp_path: Path) -> None:
    repo = _create_fake_repo(tmp_path)
    inspected_stage = tmp_path / "inspected_stage"

    # Dry-run succeeds with zero token, zero network, zero huggingface_hub upload
    dry_res = dhs.deploy_hf_space(
        repo_id="blaasshhh/phenocel-spatial-atlas",
        repo_root=repo,
        dry_run=True,
        stage_dir=inspected_stage,
    )
    assert dry_res["dry_run"] is True
    assert dry_res["commit_url"] is None
    assert dry_res["file_count"] > 0
    assert (inspected_stage / "Dockerfile").is_file()
    assert (inspected_stage / "README.md").is_file()

    # Mocked live deploy verifies exact HfApi calls
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeHfApi:
        def __init__(self, *, token: str) -> None:
            calls.append(("init", {"token": token}))

        def create_repo(self, **kwargs: Any) -> str:
            calls.append(("create_repo", kwargs))
            return "https://huggingface.co/spaces/blaasshhh/phenocel-spatial-atlas"

        def upload_folder(self, **kwargs: Any) -> Any:
            folder = Path(kwargs["folder_path"])
            assert (folder / "Dockerfile").is_file()
            assert (folder / "README.md").is_file()
            assert not (folder / "app" / "web" / "node_modules").exists()
            calls.append(("upload_folder", kwargs))
            return SimpleNamespace(
                commit_url="https://huggingface.co/spaces/blaasshhh/phenocel-spatial-atlas/commit/abc123"
            )

    live_res = dhs.deploy_hf_space(
        repo_id="blaasshhh/phenocel-spatial-atlas",
        repo_root=repo,
        private=True,
        dry_run=False,
        commit_message="Test Space upload",
        token="hf_test_token_123",
        api_factory=FakeHfApi,
    )
    assert live_res["dry_run"] is False
    assert live_res["private"] is True
    assert live_res["commit_url"].endswith("/commit/abc123")
    assert [c[0] for c in calls] == ["init", "create_repo", "upload_folder"]
    assert calls[1][1] == {
        "repo_id": "blaasshhh/phenocel-spatial-atlas",
        "repo_type": "space",
        "space_sdk": "docker",
        "private": True,
        "exist_ok": True,
    }
    assert calls[2][1]["repo_type"] == "space"
    assert calls[2][1]["delete_patterns"] == ["**"]
    assert calls[2][1]["commit_message"] == "Test Space upload"


def test_validate_repo_id_and_cli_dry_run_against_real_repo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="Invalid Hugging Face Space repo_id"):
        dhs.validate_repo_id("not-a-valid-repo-id")
    with pytest.raises(ValueError, match="Invalid Hugging Face Space repo_id"):
        dhs.validate_repo_id("owner/../escape")

    # Stage against the real repository in dry-run mode (verifies real Space files + LF hygiene)
    real_stage = tmp_path / "real_stage"
    rc = dhs.main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--stage-dir",
            str(real_stage),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["repo_id"] == dhs.DEFAULT_SPACE_REPO_ID
    assert payload["file_count"] >= 20

    # Verify LF-only line endings on key text files
    for fname in ("Dockerfile", "README.md", ".dockerignore"):
        raw_bytes = (real_stage / fname).read_bytes()
        assert b"\r\n" not in raw_bytes, f"CRLF detected in staged {fname}"
    assert "torch" not in sys.modules
