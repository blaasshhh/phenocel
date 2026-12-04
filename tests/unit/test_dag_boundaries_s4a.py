"""Strict DAG boundary, Zero-PyTorch, and Zero-FastMCP isolation tests for S4A layers."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = REPO_ROOT / "src" / "phenocel"

HEAVY_OR_OPTIONAL_DEPS: tuple[str, ...] = (
    "fastmcp",
    "mcp",
    "uvicorn",
    "starlette",
    "torch",
    "transformers",
    "bitsandbytes",
    "modal",
    "rdkit",
    "pandas",
)

FORBIDDEN_SCHEMAS_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel",
        "numpy",
        "scipy",
        "pyarrow",
        "safetensors",
        "httpx",
        "huggingface_hub",
        "typer",
        *HEAVY_OR_OPTIONAL_DEPS,
    }
)

FORBIDDEN_INFERENCE_IMPORTS: frozenset[str] = frozenset(
    {
        "phenocel.index",
        "phenocel.scoring",
        "phenocel.enrichment",
        "phenocel.mcp",
        "phenocel.reports",
        "phenocel.cli",
        "pyarrow",
        "scipy",
        "typer",
        "fastmcp",
        "mcp",
        "uvicorn",
        "starlette",
        "modal",
        "rdkit",
        "pandas",
    }
)

FORBIDDEN_INFERENCE_TOP_LEVEL: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "huggingface_hub",
    }
)


def _iter_imports(tree: ast.AST, *, top_level_only: bool = False) -> list[tuple[int, str]]:
    """Return ``(lineno, module_or_name)`` for all imports (or strictly top-level statements)."""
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


def _matches_any(mod_name: str, forbidden: frozenset[str]) -> bool:
    return any(mod_name == f or mod_name.startswith(f"{f}.") for f in forbidden)


def test_schemas_and_root_init_dag_ast_boundaries() -> None:
    """``schemas.py`` imports only stdlib/pydantic; ``__init__.py`` forbids mcp/cli/heavy deps."""
    schemas_file = SRC_PKG / "schemas.py"
    schemas_tree = ast.parse(schemas_file.read_text(encoding="utf-8"), filename=str(schemas_file))
    schemas_violations = [
        f"schemas.py:{line}: {mod}"
        for line, mod in _iter_imports(schemas_tree)
        if _matches_any(mod, FORBIDDEN_SCHEMAS_IMPORTS)
    ]
    assert not schemas_violations, f"Forbidden imports in schemas.py: {schemas_violations}"

    init_file = SRC_PKG / "__init__.py"
    init_tree = ast.parse(init_file.read_text(encoding="utf-8"), filename=str(init_file))
    forbidden_init = frozenset(
        {"phenocel.mcp", "phenocel.cli", "phenocel.reports", *HEAVY_OR_OPTIONAL_DEPS}
    )
    init_violations = [
        f"__init__.py:{line}: {mod}"
        for line, mod in _iter_imports(init_tree)
        if _matches_any(mod, forbidden_init)
    ]
    assert not init_violations, f"Forbidden imports in __init__.py: {init_violations}"


def test_inference_package_dag_and_zero_top_level_torch() -> None:
    """``src/phenocel/inference/`` respects DAG and has zero top-level torch/transformers/hf_hub."""
    inf_dir = SRC_PKG / "inference"
    py_files = sorted(inf_dir.rglob("*.py"))
    assert py_files

    dag_violations: list[str] = []
    top_violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for line, mod in _iter_imports(tree):
            if _matches_any(mod, FORBIDDEN_INFERENCE_IMPORTS):
                dag_violations.append(f"{py_file.name}:{line}: {mod}")
        for line, mod in _iter_imports(tree, top_level_only=True):
            if _matches_any(mod, FORBIDDEN_INFERENCE_TOP_LEVEL):
                top_violations.append(f"{py_file.name}:{line}: {mod}")

    assert not dag_violations, f"DAG violations in inference/: {dag_violations}"
    assert not top_violations, f"Top-level ML/HF imports in inference/: {top_violations}"


def test_mcp_and_cli_forbid_top_level_fastmcp_and_torch() -> None:
    """MCP service/resources/init/server and CLI forbid top-level fastmcp and torch."""
    forbidden_all = frozenset(HEAVY_OR_OPTIONAL_DEPS)

    strict_zero_files = [
        SRC_PKG / "mcp" / "__init__.py",
        SRC_PKG / "mcp" / "service.py",
        SRC_PKG / "mcp" / "resources.py",
        SRC_PKG / "cli.py",
    ]
    violations: list[str] = []
    for py_file in strict_zero_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for line, mod in _iter_imports(tree):
            if _matches_any(mod, forbidden_all):
                violations.append(f"{py_file.name}:{line}: {mod}")
    assert not violations, f"Forbidden optional/heavy imports: {violations}"

    # server.py must have ZERO top-level imports of fastmcp/mcp/uvicorn/starlette/torch.
    server_file = SRC_PKG / "mcp" / "server.py"
    server_tree = ast.parse(server_file.read_text(encoding="utf-8"), filename=str(server_file))
    server_top_violations = [
        f"server.py:{line}: {mod}"
        for line, mod in _iter_imports(server_tree, top_level_only=True)
        if _matches_any(mod, forbidden_all)
    ]
    assert not server_top_violations, (
        f"Top-level optional/heavy imports in server.py: {server_top_violations}"
    )


def _blocked_meta_path_prelude(blocked: tuple[str, ...]) -> str:
    return (
        "import sys\n"
        f"_BLOCKED = {set(blocked)!r}\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in _BLOCKED:\n"
        "            raise ImportError(f'Blocked optional dependency: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
    )


def test_subprocess_core_imports_and_cli_run_without_fastmcp_or_torch(
    synthetic_indices_root: Path,
) -> None:
    """Block fastmcp/mcp/uvicorn/starlette/torch/etc. via sys.meta_path and run core + CLI."""
    prelude = _blocked_meta_path_prelude(HEAVY_OR_OPTIONAL_DEPS)

    # 1) Core package and CLI imports succeed cleanly with zero blocked deps loaded.
    import_script = (
        prelude
        + "import phenocel\n"
        + "import phenocel.schemas\n"
        + "import phenocel.inference\n"
        + "import phenocel.mcp\n"
        + "import phenocel.mcp.service\n"
        + "import phenocel.mcp.server\n"
        + "import phenocel.cli\n"
        + f"loaded = [m for m in {list(HEAVY_OR_OPTIONAL_DEPS)!r} if m in sys.modules]\n"
        + "assert not loaded, f'Blocked deps loaded: {loaded}'\n"
        + "print('IMPORTS_OK')\n"
    )
    proc_imp = subprocess.run(
        [sys.executable, "-c", import_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_imp.returncode == 0, f"STDOUT: {proc_imp.stdout}\nSTDERR: {proc_imp.stderr}"
    assert "IMPORTS_OK" in proc_imp.stdout

    # 2) Run search, reverse, and target --format json in isolated subprocesses with deps blocked.
    cli_commands = [
        [
            "search",
            "--gene",
            "ABL1",
            "--context",
            "k562_aligned",
            "--top-k",
            "3",
            "--index-root",
            str(synthetic_indices_root),
            "--offline",
            "--format",
            "json",
        ],
        [
            "reverse",
            "--up",
            "EGFR,MYC,ABL1",
            "--down",
            "BCR,HDAC1,MTOR",
            "--context",
            "tahoe_solid",
            "--top-k",
            "3",
            "--index-root",
            str(synthetic_indices_root),
            "--offline",
            "--format",
            "json",
        ],
        [
            "target",
            "--gene",
            "EGFR",
            "--direction",
            "down",
            "--context",
            "tahoe_solid",
            "--top-k",
            "3",
            "--index-root",
            str(synthetic_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    ]
    for argv in cli_commands:
        cmd_script = (
            prelude
            + "import phenocel.cli as cli_mod\n"
            + f"sys.argv = ['phenocel', *{argv!r}]\n"
            + "cli_mod.main()\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", cmd_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"CLI {argv[0]} failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
        payload = json.loads(proc.stdout)
        assert "provenance" in payload
        assert "research_use_only_notice" in payload

    # 3) Run `phenocel serve-mcp` without fastmcp -> clean exit code 2 with install instructions.
    serve_script = (
        prelude
        + "import phenocel.cli as cli_mod\n"
        + "sys.argv = ['phenocel', 'serve-mcp', '--transport', 'stdio', '--offline']\n"
        + "cli_mod.main()\n"
    )
    proc_serve = subprocess.run(
        [sys.executable, "-c", serve_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_serve.returncode == 2, (
        f"Expected exit code 2, got {proc_serve.returncode}\n"
        f"STDOUT: {proc_serve.stdout}\nSTDERR: {proc_serve.stderr}"
    )
    assert "phenocel[mcp]" in proc_serve.stderr
    assert proc_serve.stdout == ""
