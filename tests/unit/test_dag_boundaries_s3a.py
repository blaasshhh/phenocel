"""Strict DAG boundary and Zero-PyTorch runtime isolation tests for S3A layers."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = REPO_ROOT / "src" / "phenocel"

FORBIDDEN_SCORING_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel.index",
        "phenocel.inference",
        "phenocel.enrichment",
        "phenocel.mcp",
        "phenocel.reports",
        "phenocel.cli",
        "pyarrow",
        "huggingface_hub",
        "httpx",
        "torch",
        "transformers",
        "rdkit",
        "pandas",
    }
)

FORBIDDEN_INDEX_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel.scoring",
        "phenocel.inference",
        "phenocel.enrichment",
        "phenocel.mcp",
        "phenocel.reports",
        "phenocel.cli",
        "torch",
        "transformers",
        "rdkit",
        "pandas",
    }
)

FORBIDDEN_ENRICHMENT_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel.scoring",
        "phenocel.index",
        "phenocel.inference",
        "phenocel.mcp",
        "phenocel.reports",
        "phenocel.cli",
        "torch",
        "transformers",
        "rdkit",
        "pandas",
        "numpy",
        "scipy",
        "pyarrow",
        "huggingface_hub",
    }
)


def _scan_forbidden_imports(
    pkg_dir: Path,
    forbidden_roots: frozenset[str],
    forbidden_siblings: frozenset[str],
) -> list[str]:
    """AST-scan all Python files under ``pkg_dir`` for forbidden absolute & relative imports."""
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, f"No Python files found under {pkg_dir}"

    violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in forbidden_roots:
                        if alias.name == forbidden or alias.name.startswith(f"{forbidden}."):
                            violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level > 0:
                    rel_root = module.split(".", 1)[0] if module else ""
                    if rel_root in forbidden_siblings:
                        violations.append(
                            f"{py_file.name}:{node.lineno}: relative import .{module}"
                        )
                    if not module:
                        for alias in node.names:
                            if alias.name in forbidden_siblings:
                                violations.append(
                                    f"{py_file.name}:{node.lineno}: relative import {alias.name}"
                                )
                for forbidden in forbidden_roots:
                    if module == forbidden or module.startswith(f"{forbidden}."):
                        violations.append(
                            f"{py_file.name}:{node.lineno}: from {module} import ..."
                        )
                if module == "phenocel":
                    for alias in node.names:
                        full = f"phenocel.{alias.name}"
                        if full in forbidden_roots:
                            violations.append(
                                f"{py_file.name}:{node.lineno}: from phenocel import {alias.name}"
                            )
    return violations


def test_scoring_package_dag_ast_forbids_disallowed_imports() -> None:
    """``src/phenocel/scoring/`` imports ONLY stdlib, numpy, scipy, and ``phenocel.schemas``."""
    violations = _scan_forbidden_imports(
        SRC_PKG / "scoring",
        FORBIDDEN_SCORING_IMPORTS,
        frozenset({"index", "inference", "enrichment", "mcp", "reports", "cli"}),
    )
    assert not violations, f"Forbidden imports in src/phenocel/scoring/: {violations}"


def test_index_package_dag_ast_and_lazy_huggingface_hub() -> None:
    """``src/phenocel/index/`` respects DAG and never imports ``huggingface_hub`` at top level."""
    index_dir = SRC_PKG / "index"
    violations = _scan_forbidden_imports(
        index_dir,
        FORBIDDEN_INDEX_IMPORTS,
        frozenset({"scoring", "inference", "enrichment", "mcp", "reports", "cli"}),
    )
    assert not violations, f"Forbidden imports in src/phenocel/index/: {violations}"

    # Verify huggingface_hub is NEVER imported at module top-level (only lazily inside a function).
    top_level_hf: list[str] = []
    for py_file in sorted(index_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name == "huggingface_hub" or alias.name.startswith("huggingface_hub."):
                        top_level_hf.append(f"{py_file.name}:{stmt.lineno}")
            elif isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ""
                if mod == "huggingface_hub" or mod.startswith("huggingface_hub."):
                    top_level_hf.append(f"{py_file.name}:{stmt.lineno}")
    assert not top_level_hf, f"Top-level huggingface_hub import in index/: {top_level_hf}"


def test_enrichment_package_dag_ast_forbids_disallowed_imports() -> None:
    """``src/phenocel/enrichment/`` strictly forbids scoring, index, inference, torch, pandas."""
    enrichment_dir = SRC_PKG / "enrichment"
    violations = _scan_forbidden_imports(
        enrichment_dir,
        FORBIDDEN_ENRICHMENT_IMPORTS,
        frozenset({"scoring", "index", "inference", "mcp", "reports", "cli"}),
    )
    assert not violations, f"Forbidden imports in src/phenocel/enrichment/: {violations}"


def _run_isolated_import_check(import_stmt: str, forbidden_modules: tuple[str, ...]) -> None:
    code = (
        "import sys\n"
        f"{import_stmt}\n"
        f"forbidden = {list(forbidden_modules)!r}\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Forbidden modules loaded: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    )


def test_clean_subprocess_import_isolation() -> None:
    """Clean subprocesses verify zero runtime coupling across scoring, index, enrichment, torch."""
    _run_isolated_import_check(
        "import phenocel.scoring",
        (
            "phenocel.index",
            "phenocel.enrichment",
            "pyarrow",
            "huggingface_hub",
            "httpx",
            "torch",
            "transformers",
            "pandas",
            "rdkit",
        ),
    )
    _run_isolated_import_check(
        "import phenocel.index",
        (
            "phenocel.scoring",
            "phenocel.enrichment",
            "huggingface_hub",
            "httpx",
            "torch",
            "transformers",
            "pandas",
            "rdkit",
        ),
    )
    _run_isolated_import_check(
        "import phenocel.enrichment",
        (
            "phenocel.scoring",
            "phenocel.index",
            "pyarrow",
            "scipy",
            "huggingface_hub",
            "torch",
            "transformers",
            "pandas",
            "rdkit",
        ),
    )
