"""Strict V2-S6 DAG boundary and Zero-PyTorch/Zero-FastMCP/lazy-import isolation tests.

Covers:
- ``src/phenocel/sdk.py``: never imports ``fastmcp``, ``typer``, ``phenocel.mcp``,
  ``torch``, ``transformers``, ``duckdb``, ``scanpy``, ``anndata``, ``pandas``, or
  ``h5py`` at top level; keeps ``phenocel.reports``, ``phenocel.enrichment``, and
  ``phenocel.predictors`` strictly lazy (outside ``if TYPE_CHECKING:``).
- ``src/phenocel/cli.py``: never imports ``fastmcp``, ``mcp``, ``uvicorn``,
  ``starlette``, ``torch``, ``transformers``, ``duckdb``, ``scanpy``, ``anndata``,
  ``pandas``, ``h5py``, ``phenocel.mcp``, ``phenocel.reports``,
  ``phenocel.enrichment``, or ``phenocel.predictors`` at module top level
  (outside ``if TYPE_CHECKING:``).
- ``src/phenocel/enrichment/``: imports ONLY ``phenocel.schemas`` (and sibling
  ``phenocel.enrichment``) internally.
- Clean subprocess import test for ``phenocel``, ``phenocel.sdk``, and ``phenocel.cli``.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_FILE = REPO_ROOT / "src" / "phenocel" / "sdk.py"
CLI_FILE = REPO_ROOT / "src" / "phenocel" / "cli.py"
ENRICHMENT_DIR = REPO_ROOT / "src" / "phenocel" / "enrichment"

FORBIDDEN_SDK_ANYWHERE: frozenset[str] = frozenset(
    {
        "fastmcp",
        "typer",
        "phenocel.mcp",
        "torch",
        "transformers",
        "duckdb",
        "scanpy",
        "anndata",
        "pandas",
        "h5py",
    }
)

FORBIDDEN_SDK_TOP_LEVEL: frozenset[str] = frozenset(
    {
        *FORBIDDEN_SDK_ANYWHERE,
        "phenocel.reports",
        "phenocel.enrichment",
        "phenocel.predictors",
    }
)

FORBIDDEN_CLI_ANYWHERE: frozenset[str] = frozenset(
    {
        "fastmcp",
        "mcp",
        "uvicorn",
        "starlette",
        "torch",
        "transformers",
        "duckdb",
        "scanpy",
        "anndata",
        "pandas",
        "h5py",
    }
)

FORBIDDEN_CLI_TOP_LEVEL: frozenset[str] = frozenset(
    {
        *FORBIDDEN_CLI_ANYWHERE,
        "phenocel.mcp",
        "phenocel.reports",
        "phenocel.enrichment",
        "phenocel.predictors",
    }
)

ALLOWED_ENRICHMENT_INTERNAL: frozenset[str] = frozenset(
    {
        "phenocel.schemas",
        "phenocel.enrichment",
    }
)

FORBIDDEN_ENRICHMENT_EXTERNAL: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "duckdb",
        "scanpy",
        "anndata",
        "pandas",
        "numpy",
        "scipy",
        "pyarrow",
        "h5py",
        "fastmcp",
        "mcp",
        "typer",
        "uvicorn",
        "starlette",
        "huggingface_hub",
    }
)

SUBPROCESS_FORBIDDEN_MODULES: tuple[str, ...] = (
    "torch",
    "transformers",
    "duckdb",
    "scanpy",
    "anndata",
    "pandas",
    "h5py",
    "fastmcp",
    "mcp",
    "uvicorn",
    "starlette",
    "phenocel.reports",
    "phenocel.reports.html_export",
    "phenocel.enrichment",
    "phenocel.predictors",
    "phenocel.mcp",
)


def _is_type_checking_guard(node: ast.If) -> bool:
    """Return True for ``if TYPE_CHECKING:`` or ``if typing.TYPE_CHECKING:`` guards."""
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _extract_import_targets(
    node: ast.Import | ast.ImportFrom,
    *,
    pkg_prefix: str = "phenocel",
) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            out.append((node.lineno, alias.name))
    else:
        mod = node.module or ""
        if node.level == 0:
            if mod:
                out.append((node.lineno, mod))
            if mod == "phenocel":
                for alias in node.names:
                    out.append((node.lineno, f"phenocel.{alias.name}"))
        elif node.level == 1:
            resolved = f"{pkg_prefix}.{mod}" if mod else pkg_prefix
            out.append((node.lineno, resolved))
            if not mod:
                for alias in node.names:
                    out.append((node.lineno, f"{pkg_prefix}.{alias.name}"))
        else:
            if mod:
                out.append((node.lineno, f"phenocel.{mod}"))
            else:
                for alias in node.names:
                    out.append((node.lineno, f"phenocel.{alias.name}"))
    return out


def _iter_all_imports(
    tree: ast.Module,
    *,
    pkg_prefix: str = "phenocel",
    skip_type_checking: bool = False,
) -> list[tuple[int, str]]:
    """Collect all imports across the module, optionally skipping ``if TYPE_CHECKING:`` blocks."""
    out: list[tuple[int, str]] = []

    def _visit(stmt: ast.stmt) -> None:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            out.extend(_extract_import_targets(stmt, pkg_prefix=pkg_prefix))
            return
        if skip_type_checking and isinstance(stmt, ast.If) and _is_type_checking_guard(stmt):
            for child in stmt.orelse:
                _visit(child)
            return
        for child_node in ast.iter_child_nodes(stmt):
            if isinstance(child_node, ast.stmt):
                _visit(child_node)

    for top_stmt in tree.body:
        _visit(top_stmt)
    return out


def _iter_runtime_top_level_imports(
    tree: ast.Module,
    *,
    pkg_prefix: str = "phenocel",
) -> list[tuple[int, str]]:
    """Collect module-level imports executed at import time (skipping ``if TYPE_CHECKING:``)."""
    out: list[tuple[int, str]] = []

    def _visit_top(stmt: ast.stmt) -> None:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            out.extend(_extract_import_targets(stmt, pkg_prefix=pkg_prefix))
            return
        # Function bodies are lazy (not executed at module import time)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(stmt, ast.If) and _is_type_checking_guard(stmt):
            for child in stmt.orelse:
                _visit_top(child)
            return
        for child_node in ast.iter_child_nodes(stmt):
            if isinstance(child_node, ast.stmt):
                _visit_top(child_node)

    for top_stmt in tree.body:
        _visit_top(top_stmt)
    return out


def _matches(mod_name: str, targets: frozenset[str]) -> bool:
    return any(mod_name == t or mod_name.startswith(f"{t}.") for t in targets)


def test_sdk_dag_ast_boundaries() -> None:
    """``src/phenocel/sdk.py`` enforces strict DAG and lazy-import boundaries."""
    assert SDK_FILE.is_file(), f"Missing {SDK_FILE}"
    tree = ast.parse(SDK_FILE.read_text(encoding="utf-8"), filename=str(SDK_FILE))

    anywhere_violations = [
        f"sdk.py:{line}: {mod}"
        for line, mod in _iter_all_imports(tree, skip_type_checking=False)
        if _matches(mod, FORBIDDEN_SDK_ANYWHERE)
    ]
    top_level_violations = [
        f"sdk.py:{line}: {mod}"
        for line, mod in _iter_runtime_top_level_imports(tree)
        if _matches(mod, FORBIDDEN_SDK_TOP_LEVEL)
    ]

    assert not anywhere_violations, (
        f"Forbidden imports anywhere in sdk.py: {anywhere_violations}"
    )
    assert not top_level_violations, (
        f"Forbidden top-level runtime imports in sdk.py: {top_level_violations}"
    )


def test_cli_dag_ast_boundaries() -> None:
    """``src/phenocel/cli.py`` never imports server/heavy/lazy modules at top level."""
    assert CLI_FILE.is_file(), f"Missing {CLI_FILE}"
    tree = ast.parse(CLI_FILE.read_text(encoding="utf-8"), filename=str(CLI_FILE))

    anywhere_violations = [
        f"cli.py:{line}: {mod}"
        for line, mod in _iter_all_imports(tree, skip_type_checking=False)
        if _matches(mod, FORBIDDEN_CLI_ANYWHERE)
    ]
    top_level_violations = [
        f"cli.py:{line}: {mod}"
        for line, mod in _iter_runtime_top_level_imports(tree)
        if _matches(mod, FORBIDDEN_CLI_TOP_LEVEL)
    ]

    assert not anywhere_violations, (
        f"Forbidden imports anywhere in cli.py: {anywhere_violations}"
    )
    assert not top_level_violations, (
        f"Forbidden top-level runtime imports in cli.py: {top_level_violations}"
    )


def test_enrichment_dag_ast_strict_schemas_only() -> None:
    """``src/phenocel/enrichment/`` imports ONLY ``phenocel.schemas`` internally."""
    py_files = sorted(ENRICHMENT_DIR.rglob("*.py"))
    assert py_files, f"Expected Python files under {ENRICHMENT_DIR}"

    internal_violations: list[str] = []
    external_violations: list[str] = []

    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for line, mod in _iter_all_imports(tree, pkg_prefix="phenocel.enrichment"):
            if _matches(mod, FORBIDDEN_ENRICHMENT_EXTERNAL):
                external_violations.append(f"{rel}:{line}: {mod}")
            if (mod == "phenocel" or mod.startswith("phenocel.")) and not _matches(
                mod, ALLOWED_ENRICHMENT_INTERNAL
            ):
                internal_violations.append(f"{rel}:{line}: {mod}")

    assert not internal_violations, (
        f"Internal DAG violations in enrichment/: {internal_violations}"
    )
    assert not external_violations, (
        f"External dep violations in enrichment/: {external_violations}"
    )


def test_subprocess_clean_import_phenocel_sdk_and_cli() -> None:
    """Subprocess importing ``phenocel``, ``phenocel.sdk``, and ``phenocel.cli`` stays isolated."""
    blocked_list = list(SUBPROCESS_FORBIDDEN_MODULES)
    script = (
        "import sys\n"
        f"_FORBIDDEN = {blocked_list!r}\n"
        "_BLOCKED_ROOTS = {\n"
        "    'torch', 'transformers', 'duckdb', 'scanpy', 'anndata', 'pandas', 'h5py',\n"
        "    'fastmcp', 'mcp', 'uvicorn', 'starlette',\n"
        "}\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in _BLOCKED_ROOTS:\n"
        "            raise ImportError(f'Blocked import during clean import check: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import phenocel\n"
        "import phenocel.sdk\n"
        "import phenocel.cli\n"
        "leaked = [\n"
        "    mod for mod in _FORBIDDEN\n"
        "    if mod in sys.modules or any(k.startswith(mod + '.') for k in sys.modules)\n"
        "]\n"
        "assert not leaked, f'Forbidden modules loaded into sys.modules: {leaked}'\n"
        "print('V2_S6_DAG_ISOLATION_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "V2_S6_DAG_ISOLATION_OK" in proc.stdout
