"""Strict V2-S5 DAG boundary and Zero-PyTorch/Zero-DuckDB isolation tests for predictors."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICTORS_DIR = REPO_ROOT / "src" / "phenocel" / "predictors"

ALLOWED_PREDICTORS_INTERNAL: frozenset[str] = frozenset(
    {
        "phenocel.schemas",
        "phenocel.predictors",
    }
)

FORBIDDEN_PREDICTORS_EXTERNAL_ANYWHERE: frozenset[str] = frozenset(
    {
        "duckdb",
        "pyarrow",
        "scipy",
        "pandas",
        "scanpy",
        "anndata",
        "h5py",
        "fastmcp",
        "mcp",
        "uvicorn",
        "starlette",
        "typer",
        "modal",
        "rdkit",
    }
)

FORBIDDEN_PREDICTORS_TOP_LEVEL: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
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
            if node.level > 0:
                out.append((node.lineno, f".{mod}"))
                continue
            if mod:
                out.append((node.lineno, mod))
            if mod == "phenocel":
                for alias in node.names:
                    out.append((node.lineno, f"phenocel.{alias.name}"))
    return out


def _matches(mod_name: str, targets: frozenset[str]) -> bool:
    return any(mod_name == t or mod_name.startswith(f"{t}.") for t in targets)


def test_predictors_dag_ast_strict_schemas_only_and_zero_top_level_ml() -> None:
    """``src/phenocel/predictors/`` imports ONLY schemas internally & zero top-level torch/hf."""
    py_files = sorted(PREDICTORS_DIR.rglob("*.py"))
    assert py_files, f"Expected Python files under {PREDICTORS_DIR}"

    internal_violations: list[str] = []
    external_violations: list[str] = []
    top_level_violations: list[str] = []

    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        for line, mod in _iter_imports(tree):
            if _matches(mod, FORBIDDEN_PREDICTORS_EXTERNAL_ANYWHERE):
                external_violations.append(f"{rel}:{line}: {mod}")
            if (mod == "phenocel" or mod.startswith("phenocel.")) and not _matches(
                mod, ALLOWED_PREDICTORS_INTERNAL
            ):
                internal_violations.append(f"{rel}:{line}: {mod}")
            if mod.startswith("."):
                internal_violations.append(f"{rel}:{line}: relative import {mod}")

        for line, mod in _iter_imports(tree, top_level_only=True):
            if _matches(mod, FORBIDDEN_PREDICTORS_TOP_LEVEL):
                top_level_violations.append(f"{rel}:{line}: {mod}")

    assert not internal_violations, f"Internal DAG violations in predictors/: {internal_violations}"
    assert not external_violations, f"External dep violations in predictors/: {external_violations}"
    assert not top_level_violations, (
        f"Top-level ML/HF imports in predictors/: {top_level_violations}"
    )


def test_subprocess_isolated_predictors_and_inference_import() -> None:
    """Importing predictors, cellgemma, rhaister, and inference loads zero heavy/lazy deps."""
    blocked = sorted(FORBIDDEN_PREDICTORS_EXTERNAL_ANYWHERE | FORBIDDEN_PREDICTORS_TOP_LEVEL)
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
        "import phenocel.predictors\n"
        "import phenocel.predictors.cellgemma\n"
        "import phenocel.predictors.rhaister\n"
        "import phenocel.inference\n"
        "loaded = sorted(m for m in _BLOCKED if m in sys.modules)\n"
        "assert not loaded, f'Forbidden modules loaded: {loaded}'\n"
        "print('V2_S5_PREDICTORS_DAG_ISOLATION_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "V2_S5_PREDICTORS_DAG_ISOLATION_OK" in proc.stdout
