"""Strict V2-S4 DAG boundary and zero-heavy-dep isolation tests for functional & scoring."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FUNCTIONAL_DIR = REPO_ROOT / "src" / "phenocel" / "functional"
SCORING_DIR = REPO_ROOT / "src" / "phenocel" / "scoring"
PACKS_DIR = REPO_ROOT / "src" / "phenocel" / "packs"

FORBIDDEN_HEAVY_AND_NETWORK_DEPS: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "duckdb",
        "scanpy",
        "anndata",
        "pandas",
        "pyarrow",
        "h5py",
        "httpx",
        "huggingface_hub",
        "fastmcp",
        "mcp",
        "modal",
        "rdkit",
    }
)

ALLOWED_FUNCTIONAL_INTERNAL: frozenset[str] = frozenset(
    {
        "phenocel.schemas",
        "phenocel.functional",
    }
)

ALLOWED_SCORING_INTERNAL: frozenset[str] = frozenset(
    {
        "phenocel.schemas",
        "phenocel.functional",
        "phenocel.scoring",
    }
)

ALLOWED_PACKS_INTERNAL: frozenset[str] = frozenset(
    {
        "phenocel.schemas",
        "phenocel.ids",
        "phenocel.packs",
    }
)


def _iter_imports(tree: ast.AST, pkg_prefix: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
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
                resolved = f"{pkg_prefix}.{mod}" if mod else pkg_prefix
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


def _audit_dir(
    pkg_dir: Path,
    pkg_prefix: str,
    allowed_internal: frozenset[str],
    forbidden_external: frozenset[str],
) -> None:
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, f"Expected Python files under {pkg_dir}"

    ext_violations: list[str] = []
    int_violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for line, mod in _iter_imports(tree, pkg_prefix):
            if _matches(mod, forbidden_external):
                ext_violations.append(f"{py_file.relative_to(REPO_ROOT)}:{line}: {mod}")
            if (mod == "phenocel" or mod.startswith("phenocel.")) and not _matches(
                mod, allowed_internal
            ):
                int_violations.append(f"{py_file.relative_to(REPO_ROOT)}:{line}: {mod}")

    assert not ext_violations, f"Forbidden external imports in {pkg_prefix}: {ext_violations}"
    assert not int_violations, f"Forbidden internal imports in {pkg_prefix}: {int_violations}"


def test_functional_dag_ast_strict() -> None:
    """``phenocel.functional`` imports ONLY schemas internally and zero pyarrow/network/heavy."""
    _audit_dir(
        FUNCTIONAL_DIR,
        "phenocel.functional",
        ALLOWED_FUNCTIONAL_INTERNAL,
        FORBIDDEN_HEAVY_AND_NETWORK_DEPS,
    )


def test_scoring_dag_ast_strict() -> None:
    """``phenocel.scoring`` imports ONLY schemas + functional internally and zero packs/pyarrow."""
    _audit_dir(
        SCORING_DIR,
        "phenocel.scoring",
        ALLOWED_SCORING_INTERNAL,
        FORBIDDEN_HEAVY_AND_NETWORK_DEPS,
    )


def test_packs_still_never_imports_functional_or_scoring() -> None:
    """``phenocel.packs`` remains strictly downstream-free (imports only schemas + ids)."""
    _audit_dir(
        PACKS_DIR,
        "phenocel.packs",
        ALLOWED_PACKS_INTERNAL,
        frozenset(
            {
                "torch",
                "transformers",
                "duckdb",
                "scanpy",
                "anndata",
                "pandas",
                "fastmcp",
                "modal",
                "rdkit",
            }
        ),
    )


def test_subprocess_isolated_functional_and_scoring_import() -> None:
    """Importing functional & scoring succeeds with pyarrow/torch/httpx blocked."""
    blocked = sorted(FORBIDDEN_HEAVY_AND_NETWORK_DEPS)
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
        "import phenocel.functional\n"
        "import phenocel.scoring\n"
        "loaded = sorted(m for m in _BLOCKED if m in sys.modules)\n"
        "assert not loaded, f'Forbidden modules loaded: {loaded}'\n"
        "print('V2_S4_DAG_ISOLATION_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "V2_S4_DAG_ISOLATION_OK" in proc.stdout
