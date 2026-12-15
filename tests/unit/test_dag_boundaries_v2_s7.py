"""Strict V2-S7 DAG boundary, Zero-FastMCP, Zero-PyTorch & lazy-import tests.

Covers:
- AST inspection of ``src/phenocel/mcp/*.py``, ``src/phenocel/sdk.py``, and ``src/phenocel/cli.py``
  forbidding top-level ``fastmcp``, ``mcp``, ``uvicorn``, ``starlette``, ``torch``,
  ``transformers``, ``duckdb``, ``scanpy``, ``anndata``, ``pandas``, and ``h5py``.
- Clean subprocess import test with a ``sys.meta_path`` blocker proving all MCP v2 modules,
  SDK, and CLI import cleanly without optional/heavy dependencies and without eagerly loading
  ``phenocel.reports`` or ``phenocel.predictors``.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = REPO_ROOT / "src" / "phenocel"
MCP_DIR = SRC_PKG / "mcp"
SDK_FILE = SRC_PKG / "sdk.py"
CLI_FILE = SRC_PKG / "cli.py"

BLOCKED_HEAVY_AND_OPTIONAL: frozenset[str] = frozenset(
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

FORBIDDEN_MCP_V2_TOP_LEVEL: frozenset[str] = frozenset(
    {
        *BLOCKED_HEAVY_AND_OPTIONAL,
        "phenocel.reports",
        "phenocel.enrichment",
        "phenocel.predictors",
    }
)

FORBIDDEN_SDK_ANYWHERE: frozenset[str] = frozenset(
    {
        "fastmcp",
        "typer",
        "phenocel.mcp",
        *BLOCKED_HEAVY_AND_OPTIONAL,
    }
)

FORBIDDEN_CLI_TOP_LEVEL: frozenset[str] = frozenset(
    {
        *BLOCKED_HEAVY_AND_OPTIONAL,
        "phenocel.mcp",
        "phenocel.reports",
        "phenocel.enrichment",
        "phenocel.predictors",
    }
)


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _extract_targets(node: ast.Import | ast.ImportFrom) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            out.append((node.lineno, alias.name))
    else:
        mod = node.module or ""
        if mod:
            out.append((node.lineno, mod))
        if mod == "phenocel":
            for alias in node.names:
                out.append((node.lineno, f"phenocel.{alias.name}"))
    return out


def _iter_runtime_top_level_imports(tree: ast.Module) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []

    def _visit(stmt: ast.stmt) -> None:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            out.extend(_extract_targets(stmt))
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(stmt, ast.If) and _is_type_checking_guard(stmt):
            for child in stmt.orelse:
                _visit(child)
            return
        for child_node in ast.iter_child_nodes(stmt):
            if isinstance(child_node, ast.stmt):
                _visit(child_node)

    for top in tree.body:
        _visit(top)
    return out


def _iter_all_imports(tree: ast.Module) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.extend(_extract_targets(node))
    return out


def _matches(mod_name: str, targets: frozenset[str]) -> bool:
    return any(mod_name == t or mod_name.startswith(f"{t}.") for t in targets)


def test_v2_s7_mcp_sdk_cli_ast_boundaries() -> None:
    """Enforce AST DAG and Zero-FastMCP/Zero-PyTorch boundaries across MCP, SDK, and CLI."""
    mcp_files = sorted(MCP_DIR.glob("*.py"))
    assert {p.name for p in mcp_files} >= {
        "__init__.py",
        "artifacts.py",
        "resources.py",
        "server.py",
        "server_v2.py",
        "service.py",
    }

    violations: list[str] = []
    for py_file in mcp_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for line, mod in _iter_runtime_top_level_imports(tree):
            if _matches(mod, BLOCKED_HEAVY_AND_OPTIONAL):
                violations.append(f"mcp/{py_file.name}:{line}: top-level {mod}")
            if py_file.name in {"artifacts.py", "resources.py", "server_v2.py"} and _matches(
                mod, FORBIDDEN_MCP_V2_TOP_LEVEL
            ):
                violations.append(f"mcp/{py_file.name}:{line}: eager {mod}")

    # artifacts.py and resources.py must never reference fastmcp/torch/heavy anywhere.
    for strict_file in (MCP_DIR / "artifacts.py", MCP_DIR / "resources.py"):
        tree = ast.parse(strict_file.read_text(encoding="utf-8"), filename=str(strict_file))
        for line, mod in _iter_all_imports(tree):
            if _matches(mod, BLOCKED_HEAVY_AND_OPTIONAL):
                violations.append(f"mcp/{strict_file.name}:{line}: anywhere {mod}")

    sdk_tree = ast.parse(SDK_FILE.read_text(encoding="utf-8"), filename=str(SDK_FILE))
    for line, mod in _iter_all_imports(sdk_tree):
        if _matches(mod, FORBIDDEN_SDK_ANYWHERE):
            violations.append(f"sdk.py:{line}: anywhere {mod}")

    cli_tree = ast.parse(CLI_FILE.read_text(encoding="utf-8"), filename=str(CLI_FILE))
    for line, mod in _iter_runtime_top_level_imports(cli_tree):
        if _matches(mod, FORBIDDEN_CLI_TOP_LEVEL):
            violations.append(f"cli.py:{line}: top-level {mod}")

    assert not violations, f"V2-S7 DAG violations: {violations}"


def test_v2_s7_subprocess_isolated_imports_no_fastmcp_no_torch_no_eager_reports() -> None:
    """Clean subprocess with blocked optional/heavy deps imports all MCP v2, SDK, & CLI cleanly."""
    blocked = sorted(BLOCKED_HEAVY_AND_OPTIONAL)
    script = (
        "import sys\n"
        f"BLOCKED = set({blocked!r})\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in BLOCKED:\n"
        "            raise ImportError(f'Blocked optional/heavy dependency: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import phenocel\n"
        "import phenocel.sdk\n"
        "import phenocel.cli\n"
        "assert 'phenocel.reports' not in sys.modules, 'phenocel.reports loaded eagerly'\n"
        "assert 'phenocel.predictors' not in sys.modules, 'phenocel.predictors loaded eagerly'\n"
        "import phenocel.mcp\n"
        "import phenocel.mcp.artifacts\n"
        "import phenocel.mcp.resources\n"
        "import phenocel.mcp.server\n"
        "import phenocel.mcp.server_v2\n"
        "for mod in BLOCKED:\n"
        "    assert mod not in sys.modules, f'Unexpectedly imported {mod}'\n"
        "assert 'phenocel.reports' not in sys.modules, 'phenocel.reports loaded eagerly'\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "OK"
