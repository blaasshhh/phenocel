"""Deterministic CPU staging and Hugging Face Spaces Docker SDK publisher.

Builds a minimal, reproducible staging directory containing ONLY the exact files
required by ``app/Dockerfile`` (mapping ``app/Dockerfile -> Dockerfile`` and
``app/SPACE_README.md -> README.md``), strictly audits for zero forbidden leaks
(``.cache/``, ``.git/``, ``.venv/``, ``tests/``, ``node_modules/``,
``app/web/dist/``, ``.env*``, ``*.sqlite*``), and uploads to Hugging Face Spaces
via lazy-imported ``huggingface_hub.HfApi``.

Zero-GPU / Zero-PyTorch invariant: imports only Python stdlib at top level.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

DEFAULT_SPACE_REPO_ID: Final[str] = "blaasshhh/phenocel-spatial-atlas"
DEFAULT_COMMIT_MESSAGE: Final[str] = (
    "Deploy PhenoCel Spatial Atlas v0.1.0 (Zero-GPU Docker CPU)"
)
DEFAULT_REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

_REPO_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
)

# Exact top-level single files copied from repo_root -> stage_dir.
_SINGLE_FILE_MAPPINGS: Final[tuple[tuple[str, str], ...]] = (
    ("app/Dockerfile", "Dockerfile"),
    ("app/SPACE_README.md", "README.md"),
    (".dockerignore", ".dockerignore"),
    ("pyproject.toml", "pyproject.toml"),
    ("LICENSE", "LICENSE"),
    ("app/__init__.py", "app/__init__.py"),
    ("app/api.py", "app/api.py"),
    ("benchmarks/results_v0.1.json", "benchmarks/results_v0.1.json"),
    ("benchmarks/s3c_mode_b_cohorts_v0.1.json", "benchmarks/s3c_mode_b_cohorts_v0.1.json"),
)

# Exact recursive directory trees copied from repo_root -> stage_dir with exclusions.
_TREE_COPY_SPECS: Final[tuple[tuple[str, frozenset[str]], ...]] = (
    (
        "src/phenocel",
        frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}),
    ),
    (
        "app/data/spatial_v0.1",
        frozenset({"__pycache__"}),
    ),
    (
        "app/web",
        frozenset({"node_modules", "dist", ".vite", "__pycache__", ".git"}),
    ),
)

_SKIPPED_FILE_SUFFIXES: Final[tuple[str, ...]] = (
    ".pyc",
    ".pyo",
    ".pyd",
    ".tsbuildinfo",
    ".sqlite",
    ".sqlite3",
    ".sqlite-wal",
    ".sqlite-shm",
)

FORBIDDEN_PATH_SEGMENTS: Final[frozenset[str]] = frozenset(
    {
        ".cache",
        ".git",
        ".venv",
        "venv",
        "tests",
        "node_modules",
        ".vite",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

FORBIDDEN_RELATIVE_PREFIXES: Final[tuple[str, ...]] = (
    "app/web/dist/",
    "app/web/node_modules/",
    "app/web/.vite/",
)

REQUIRED_STAGED_FILES: Final[tuple[str, ...]] = (
    "Dockerfile",
    "README.md",
    ".dockerignore",
    "pyproject.toml",
    "LICENSE",
    "src/phenocel/__init__.py",
    "app/__init__.py",
    "app/api.py",
    "app/data/spatial_v0.1/tahoe_solid_spatial_3d.json",
    "app/data/spatial_v0.1/k562_aligned_spatial_3d.json",
    "app/web/package.json",
    "benchmarks/results_v0.1.json",
    "benchmarks/s3c_mode_b_cohorts_v0.1.json",
)


@dataclass(frozen=True)
class StageSummary:
    """Deterministic audit summary for a staged HF Space Docker directory."""

    stage_dir: Path
    file_count: int
    total_bytes: int
    relative_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_dir": str(self.stage_dir),
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "relative_files": list(self.relative_files),
        }


def validate_repo_id(repo_id: str) -> str:
    """Validate a Hugging Face Space ``owner/name`` repository identifier."""
    cleaned = repo_id.strip()
    if (
        not cleaned
        or ".." in cleaned
        or not _REPO_ID_RE.match(cleaned)
    ):
        raise ValueError(
            f"Invalid Hugging Face Space repo_id {repo_id!r}; expected 'owner/space-name'."
        )
    return cleaned


def _is_env_secret_name(name: str) -> bool:
    return name == ".env" or name.startswith(".env.")


def _should_skip_file(name: str) -> bool:
    lower = name.lower()
    if _is_env_secret_name(lower):
        return True
    return any(lower.endswith(suffix) for suffix in _SKIPPED_FILE_SUFFIXES)


def _copy_single_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Required source file missing for Space staging: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_filtered_tree(
    src_root: Path,
    dst_root: Path,
    *,
    excluded_dir_names: frozenset[str],
) -> None:
    if not src_root.is_dir():
        raise FileNotFoundError(f"Required source directory missing for Space staging: {src_root}")

    for dirpath, dirnames, filenames in os.walk(src_root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in excluded_dir_names
        )
        rel_dir = Path(dirpath).relative_to(src_root)
        target_dir = dst_root / rel_dir
        for fname in sorted(filenames):
            if _should_skip_file(fname):
                continue
            src_file = Path(dirpath) / fname
            dst_file = target_dir / fname
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)


def _parse_yaml_frontmatter(readme_text: str) -> str:
    """Return the raw YAML frontmatter block from a Space README or raise ValueError."""
    lines = readme_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("Space README.md must begin with YAML frontmatter delimiter '---'.")
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "\n".join(lines[1:idx])
    raise ValueError("Space README.md YAML frontmatter is missing closing '---' delimiter.")


def verify_staged_bundle(stage_dir: Path) -> StageSummary:
    """Strictly verify required Space files, YAML frontmatter, and zero forbidden leaks."""
    if not stage_dir.is_dir():
        raise FileNotFoundError(f"Staged directory does not exist: {stage_dir}")

    rel_files: list[str] = []
    total_bytes = 0
    forbidden_hits: list[str] = []

    for dirpath, dirnames, filenames in os.walk(stage_dir):
        dirnames.sort()
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(stage_dir)

        for dname in dirnames:
            rel_d = (rel_dir / dname).as_posix()
            if dname in FORBIDDEN_PATH_SEGMENTS or rel_d == "app/web/dist":
                forbidden_hits.append(f"{rel_d}/")

        for fname in sorted(filenames):
            fpath = cur_dir / fname
            rel_posix = fpath.relative_to(stage_dir).as_posix()
            parts = rel_posix.split("/")
            if any(part in FORBIDDEN_PATH_SEGMENTS for part in parts[:-1]):
                forbidden_hits.append(rel_posix)
                continue
            if any(rel_posix.startswith(prefix) for prefix in FORBIDDEN_RELATIVE_PREFIXES):
                forbidden_hits.append(rel_posix)
                continue
            if _should_skip_file(fname):
                forbidden_hits.append(rel_posix)
                continue

            rel_files.append(rel_posix)
            total_bytes += int(fpath.stat().st_size)

    if forbidden_hits:
        raise ValueError(
            "Forbidden paths detected in staged HF Space bundle: "
            + ", ".join(sorted(forbidden_hits))
        )

    rel_set = set(rel_files)
    missing_required = [req for req in REQUIRED_STAGED_FILES if req not in rel_set]
    if missing_required:
        raise ValueError(
            "Staged HF Space bundle is missing required files: " + ", ".join(missing_required)
        )

    dockerfile_text = (stage_dir / "Dockerfile").read_text(encoding="utf-8")
    if "EXPOSE 7860" not in dockerfile_text:
        raise ValueError("Staged Dockerfile must declare 'EXPOSE 7860'.")
    if "COPY pyproject.toml LICENSE README.md ./" not in dockerfile_text:
        raise ValueError(
            "Staged Dockerfile must copy 'pyproject.toml LICENSE README.md' for hatchling."
        )

    readme_text = (stage_dir / "README.md").read_text(encoding="utf-8")
    frontmatter = _parse_yaml_frontmatter(readme_text)
    if not re.search(r"^\s*sdk:\s*docker\s*$", frontmatter, flags=re.MULTILINE):
        raise ValueError("Staged Space README.md frontmatter must set 'sdk: docker'.")
    if not re.search(r"^\s*app_port:\s*7860\s*$", frontmatter, flags=re.MULTILINE):
        raise ValueError("Staged Space README.md frontmatter must set 'app_port: 7860'.")

    return StageSummary(
        stage_dir=stage_dir,
        file_count=len(rel_files),
        total_bytes=total_bytes,
        relative_files=tuple(sorted(rel_files)),
    )


def stage_space_bundle(
    repo_root: Path,
    stage_dir: Path,
    *,
    clean_existing: bool = False,
) -> StageSummary:
    """Assemble and audit the exact deterministic HF Space staging directory."""
    resolved_root = repo_root.resolve()
    resolved_stage = stage_dir.resolve()
    if resolved_stage == resolved_root or resolved_root in resolved_stage.parents and (
        resolved_stage == resolved_root / "app"
        or resolved_stage == resolved_root / "src"
        or resolved_stage == resolved_root / "benchmarks"
    ):
        raise ValueError(
            f"Refusing to stage into protected repository directory: {resolved_stage}"
        )

    if resolved_stage.exists() and any(resolved_stage.iterdir()):
        if not clean_existing:
            raise FileExistsError(
                f"Stage directory {resolved_stage} already exists and is non-empty "
                "(pass clean_existing=True to replace it)."
            )
        shutil.rmtree(resolved_stage)
    resolved_stage.mkdir(parents=True, exist_ok=True)

    for src_rel, dst_rel in _SINGLE_FILE_MAPPINGS:
        _copy_single_file(resolved_root / src_rel, resolved_stage / dst_rel)

    for tree_rel, excluded_dirs in _TREE_COPY_SPECS:
        _copy_filtered_tree(
            resolved_root / tree_rel,
            resolved_stage / tree_rel,
            excluded_dir_names=excluded_dirs,
        )

    return verify_staged_bundle(resolved_stage)


def _resolve_hf_token(explicit_token: str | None = None) -> str:
    """Resolve HF write token lazily via explicit arg -> HF_TOKEN -> huggingface_hub."""
    if explicit_token is not None and explicit_token.strip():
        return explicit_token.strip()
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    from huggingface_hub import get_token

    cached = get_token()
    if cached and cached.strip():
        return cached.strip()
    raise RuntimeError(
        "No Hugging Face authentication token found. "
        "Run `hf auth login` or set the `HF_TOKEN` environment variable before deploying."
    )


def deploy_hf_space(
    *,
    repo_id: str = DEFAULT_SPACE_REPO_ID,
    repo_root: Path = DEFAULT_REPO_ROOT,
    private: bool = False,
    dry_run: bool = False,
    stage_dir: Path | None = None,
    commit_message: str = DEFAULT_COMMIT_MESSAGE,
    token: str | None = None,
    api_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Stage, audit, and optionally deploy PhenoCel Spatial Atlas to HF Spaces."""
    validated_repo_id = validate_repo_id(repo_id)
    cleaned_commit = commit_message.strip() or DEFAULT_COMMIT_MESSAGE

    def _run_with_dir(target_stage_dir: Path, *, clean_existing: bool) -> dict[str, Any]:
        summary = stage_space_bundle(
            repo_root,
            target_stage_dir,
            clean_existing=clean_existing,
        )
        result: dict[str, Any] = {
            "repo_id": validated_repo_id,
            "space_url": f"https://huggingface.co/spaces/{validated_repo_id}",
            "dry_run": dry_run,
            "private": private,
            "commit_message": cleaned_commit,
            "file_count": summary.file_count,
            "total_bytes": summary.total_bytes,
            "stage_dir": str(summary.stage_dir) if stage_dir is not None else None,
            "commit_url": None,
        }
        if dry_run:
            return result

        resolved_token = _resolve_hf_token(token)
        if api_factory is not None:
            api = api_factory(token=resolved_token)
        else:
            from huggingface_hub import HfApi

            api = HfApi(token=resolved_token)

        api.create_repo(
            repo_id=validated_repo_id,
            repo_type="space",
            space_sdk="docker",
            private=private,
            exist_ok=True,
        )
        commit_info = api.upload_folder(
            repo_id=validated_repo_id,
            repo_type="space",
            folder_path=str(summary.stage_dir),
            commit_message=cleaned_commit,
            delete_patterns=["**"],
        )
        commit_url = getattr(commit_info, "commit_url", None)
        result["commit_url"] = str(commit_url) if commit_url else None
        return result

    if stage_dir is not None:
        return _run_with_dir(stage_dir, clean_existing=True)

    with tempfile.TemporaryDirectory(prefix="phenocel_hf_space_") as tmp_dir:
        return _run_with_dir(Path(tmp_dir), clean_existing=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stage and deploy PhenoCel Spatial Atlas (Zero-GPU Docker CPU) "
            "to Hugging Face Spaces."
        ),
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_SPACE_REPO_ID,
        help=f"Target Hugging Face Space repo_id (default: {DEFAULT_SPACE_REPO_ID}).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Path to the PhenoCel repository root.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private if it does not already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage and strictly verify the bundle locally without uploading.",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help="Optional directory to materialize and keep the staged bundle for inspection.",
    )
    parser.add_argument(
        "--commit-message",
        default=DEFAULT_COMMIT_MESSAGE,
        help="Commit message used for the Space upload.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        result = deploy_hf_space(
            repo_id=args.repo_id,
            repo_root=args.repo_root,
            private=args.private,
            dry_run=args.dry_run,
            stage_dir=args.stage_dir,
            commit_message=args.commit_message,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
