"""Strict V2-S1 DAG boundary and Zero-PyTorch/DuckDB/Scanpy/Pandas/h5py isolation tests."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = REPO_ROOT / "src" / "phenocel"

FORBIDDEN_HEAVY_DEPS: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "duckdb",
        "scanpy",
        "anndata",
        "pandas",
        "fastmcp",
        "mcp",
        "modal",
        "rdkit",
    }
)

FORBIDDEN_IDS_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel.io",
        "phenocel.packs",
        "phenocel.index",
        "phenocel.functional",
        "phenocel.scoring",
        "phenocel.predictors",
        "phenocel.inference",
        "phenocel.enrichment",
        "phenocel.reports",
        "phenocel.sdk",
        "phenocel.mcp",
        "phenocel.cli",
        "httpx",
        "urllib",
        "socket",
        "http",
        "numpy",
        "scipy",
        "h5py",
        "huggingface_hub",
        "typer",
        *FORBIDDEN_HEAVY_DEPS,
    }
)

FORBIDDEN_IO_ALL_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel.packs",
        "phenocel.index",
        "phenocel.functional",
        "phenocel.scoring",
        "phenocel.predictors",
        "phenocel.inference",
        "phenocel.enrichment",
        "phenocel.reports",
        "phenocel.sdk",
        "phenocel.mcp",
        "phenocel.cli",
        "httpx",
        "huggingface_hub",
        "typer",
        "scipy",
        *FORBIDDEN_HEAVY_DEPS,
    }
)


def _iter_imports(tree: ast.AST, *, top_level_only: bool = False) -> list[tuple[int, str]]:
    nodes = (
        list(tree.body)
        if (top_level_only and isinstance(tree, ast.Module))
        else list(ast.walk(tree))
    )
    out: list[tuple[int, str]] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                out.append((node.lineno, mod))
            if mod == "phenocel":
                for alias in node.names:
                    out.append((node.lineno, f"phenocel.{alias.name}"))
    return out


def _matches(mod_name: str, forbidden: frozenset[str]) -> bool:
    return any(mod_name == f or mod_name.startswith(f"{f}.") for f in forbidden)


def test_ids_package_dag_and_zero_network_ast() -> None:
    ids_dir = SRC_PKG / "ids"
    py_files = sorted(ids_dir.rglob("*.py"))
    assert py_files

    violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for line, mod in _iter_imports(tree):
            if _matches(mod, FORBIDDEN_IDS_IMPORTS):
                violations.append(f"{py_file.name}:{line}: {mod}")
    assert not violations, f"DAG/network violations in src/phenocel/ids/: {violations}"


def test_io_package_dag_and_strictly_lazy_h5py_ast() -> None:
    io_dir = SRC_PKG / "io"
    py_files = sorted(io_dir.rglob("*.py"))
    assert py_files

    dag_violations: list[str] = []
    top_h5py_violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for line, mod in _iter_imports(tree):
            if _matches(mod, FORBIDDEN_IO_ALL_IMPORTS):
                dag_violations.append(f"{py_file.name}:{line}: {mod}")
        for line, mod in _iter_imports(tree, top_level_only=True):
            if mod == "h5py" or mod.startswith("h5py."):
                top_h5py_violations.append(f"{py_file.name}:{line}: {mod}")

    assert not dag_violations, f"DAG violations in src/phenocel/io/: {dag_violations}"
    assert not top_h5py_violations, f"Top-level h5py import in io/: {top_h5py_violations}"


def test_subprocess_isolated_imports_zero_heavy_or_optional_deps() -> None:
    blocked = sorted((*FORBIDDEN_HEAVY_DEPS, "h5py"))
    script = (
        "import sys\n"
        f"_BLOCKED = {set(blocked)!r}\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in _BLOCKED:\n"
        "            raise ImportError(f'Blocked: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import phenocel\n"
        "import phenocel.schemas\n"
        "import phenocel.ids\n"
        "import phenocel.io\n"
        "assert phenocel.ids.resolve_gene_id('PDL1').hgnc_symbol == 'CD274'\n"
        "assert phenocel.ids.classify_kinase_family('EGFR') == 'tyrosine'\n"
        "assert phenocel.ids.classify_kinase_family('MTOR') == 'ser_thr'\n"
        "loaded = sorted(m for m in _BLOCKED if m in sys.modules)\n"
        "assert not loaded, f'Forbidden modules loaded: {loaded}'\n"
        "print('V2_S1_ISOLATION_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "V2_S1_ISOLATION_OK" in proc.stdout
