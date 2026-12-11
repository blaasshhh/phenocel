"""Strict V2-S2 DAG boundary and lazy-import isolation tests for ``phenocel.packs``."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKS_DIR = REPO_ROOT / "src" / "phenocel" / "packs"

ALLOWED_INTERNAL_ROOTS: frozenset[str] = frozenset(
    {
        "phenocel.schemas",
        "phenocel.ids",
        "phenocel.packs",
    }
)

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

FORBIDDEN_PACKS_ANYWHERE: frozenset[str] = frozenset(
    {
        "phenocel.io",
        "phenocel.index",
        "phenocel.functional",
        "phenocel.scoring",
        "phenocel.predictors",
        "phenocel.inference",
        "phenocel.enrichment",
        "phenocel.reports",
        "phenocel.sdk",
        "phenocel.cli",
        "phenocel.mcp",
        *FORBIDDEN_HEAVY_DEPS,
    }
)

STRICTLY_LAZY_DEPS: frozenset[str] = frozenset(
    {
        "h5py",
        "httpx",
        "huggingface_hub",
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
            if node.level == 0:
                if mod:
                    out.append((node.lineno, mod))
                if mod == "phenocel":
                    for alias in node.names:
                        out.append((node.lineno, f"phenocel.{alias.name}"))
            elif node.level == 1:
                resolved = f"phenocel.packs.{mod}" if mod else "phenocel.packs"
                out.append((node.lineno, resolved))
            elif node.level == 2:
                if mod:
                    out.append((node.lineno, f"phenocel.{mod}"))
                else:
                    for alias in node.names:
                        out.append((node.lineno, f"phenocel.{alias.name}"))
    return out


def _matches(mod_name: str, targets: frozenset[str]) -> bool:
    return any(mod_name == t or mod_name.startswith(f"{t}.") for t in targets)


def test_packs_dag_boundaries_and_strictly_lazy_deps_ast() -> None:
    """AST audit: packs/ imports only schemas/ids/packs internally and keeps h5py/httpx/hf lazy."""
    py_files = sorted(PACKS_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under src/phenocel/packs/"

    forbidden_violations: list[str] = []
    internal_violations: list[str] = []
    top_lazy_violations: list[str] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for line, mod in _iter_imports(tree):
            if _matches(mod, FORBIDDEN_PACKS_ANYWHERE):
                forbidden_violations.append(f"{py_file.name}:{line}: {mod}")
            if (mod == "phenocel" or mod.startswith("phenocel.")) and not _matches(
                mod, ALLOWED_INTERNAL_ROOTS
            ):
                internal_violations.append(f"{py_file.name}:{line}: {mod}")

        for line, mod in _iter_imports(tree, top_level_only=True):
            if _matches(mod, STRICTLY_LAZY_DEPS):
                top_lazy_violations.append(f"{py_file.name}:{line}: {mod}")

    assert not forbidden_violations, (
        f"Forbidden imports in src/phenocel/packs/: {forbidden_violations}"
    )
    assert not internal_violations, (
        f"Disallowed internal phenocel imports in src/phenocel/packs/: {internal_violations}"
    )
    assert not top_lazy_violations, (
        f"Top-level import of strictly lazy dep in src/phenocel/packs/: {top_lazy_violations}"
    )


def test_subprocess_isolated_packs_import_zero_heavy_or_lazy_deps() -> None:
    """Importing phenocel.packs modules succeeds with heavy deps + h5py/httpx/hf blocked."""
    blocked = sorted((*FORBIDDEN_HEAVY_DEPS, *STRICTLY_LAZY_DEPS))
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
        "import phenocel.packs\n"
        "import phenocel.packs.manifest\n"
        "import phenocel.packs.types\n"
        "import phenocel.packs.registry\n"
        "import phenocel.packs.lincs_importer\n"
        "loaded = sorted(m for m in _BLOCKED if m in sys.modules)\n"
        "assert not loaded, f'Forbidden or lazy modules loaded at import time: {loaded}'\n"
        "print('V2_S2_ISOLATION_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "V2_S2_ISOLATION_OK" in proc.stdout
