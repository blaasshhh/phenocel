"""Transport integration tests for hardened MCP v2 (``streamable-http`` ASGI + ``stdio`` + CLI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

fastmcp = pytest.importorskip("fastmcp")
httpx2 = pytest.importorskip("httpx2")

from fastmcp.client.transports import StdioTransport, StreamableHttpTransport  # noqa: E402

import phenocel.cli as cli_mod  # noqa: E402
from phenocel.mcp.resources import (  # noqa: E402
    DOCS_TARA_GUARDRAILS_URI,
    PACK_METADATA_URI_TEMPLATE,
    PACKS_CATALOG_URI,
)
from phenocel.mcp.server import create_http_app  # noqa: E402
from phenocel.mcp.server import main as mcp_main  # noqa: E402
from phenocel.mcp.server_v2 import create_http_app_v2  # noqa: E402
from phenocel.schemas import (  # noqa: E402
    ExportReportResponseV2,
    PackListResponse,
    ScreeningResponseV2,
)
from phenocel.sdk import PhenoCel  # noqa: E402

from .test_mcp_v2_server import (  # noqa: E402
    EXPECTED_V2_STATIC_RESOURCES,
    EXPECTED_V2_TOOLS,
    _build_mcp_v2_pack_fixture,
)

runner = CliRunner()


@pytest.mark.asyncio
async def test_mcp_v2_streamable_http_asgi_zero_open_ports(tmp_path: Path) -> None:
    """Exercise full MCP v2 protocol over ``streamable-http`` ASGI with zero bound ports."""
    pack_root = tmp_path / "packs"
    report_dir = tmp_path / "reports"
    fx = _build_mcp_v2_pack_fixture(pack_root)

    with PhenoCel(pack_root=pack_root, offline=True) as sdk:
        app_v2 = create_http_app_v2(sdk, report_dir=report_dir, path="/mcp")

        def _client_factory(**kwargs: Any) -> Any:
            return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app_v2), **kwargs)

        async with app_v2.lifespan(app_v2):
            transport = StreamableHttpTransport(
                url="http://testserver/mcp",
                httpx_client_factory=_client_factory,
            )
            async with fastmcp.Client(transport) as client:
                tools = await client.list_tools()
                assert {t.name for t in tools} == EXPECTED_V2_TOOLS
                assert all(t.output_schema is not None for t in tools)

                resources = await client.list_resources()
                assert {str(r.uri) for r in resources} == EXPECTED_V2_STATIC_RESOURCES

                templates = await client.list_resource_templates()
                assert len(templates) == 1
                assert templates[0].uri_template == PACK_METADATA_URI_TEMPLATE

                cat_txt = (await client.read_resource(PACKS_CATALOG_URI))[0].text
                cat_obj = json.loads(cat_txt)
                assert any(p["pack_id"] == "mcp_v2_comm" for p in cat_obj["packs"])

                guard_txt = (await client.read_resource(DOCS_TARA_GUARDRAILS_URI))[0].text
                assert "not_measured != 0.0" in guard_txt

                res_packs = await client.call_tool("list_packs", {"include_remote": False})
                assert not res_packs.is_error
                parsed_packs = PackListResponse.model_validate(res_packs.structured_content)
                assert any(p.pack_id == "mcp_v2_comm" for p in parsed_packs.packs)

                res_rev = await client.call_tool(
                    "reverse_disease_signature",
                    {"pack_id": "mcp_v2_comm", "lfc_map": fx["sig_lfc"], "top_k": 3},
                )
                assert not res_rev.is_error
                parsed_rev = ScreeningResponseV2.model_validate(res_rev.structured_content)
                assert parsed_rev.results[0].perturbation_id == "cmpd_sirolimus"

        # Also verify unified create_http_app(sdk) delegates to v2 cleanly.
        app_unified = create_http_app(sdk, report_dir=report_dir, path="/mcp")

        def _client_factory_u(**kwargs: Any) -> Any:
            return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app_unified), **kwargs)

        async with app_unified.lifespan(app_unified):
            transport_u = StreamableHttpTransport(
                url="http://testserver/mcp",
                httpx_client_factory=_client_factory_u,
            )
            async with fastmcp.Client(transport_u) as client:
                tools_u = await client.list_tools()
                assert {t.name for t in tools_u} == EXPECTED_V2_TOOLS


@pytest.mark.asyncio
async def test_mcp_v2_stdio_real_handshake_and_sandboxed_export(tmp_path: Path) -> None:
    """Verify real MCP v2 ``stdio`` subprocess handshake, clean stdout, and sandboxed report."""
    pack_root = tmp_path / "packs"
    report_dir = tmp_path / "stdio_reports"
    _build_mcp_v2_pack_fixture(pack_root)

    transport = StdioTransport(
        command=sys.executable,
        args=[
            "-m",
            "phenocel.mcp.server",
            "--transport",
            "stdio",
            "--pack-root",
            str(pack_root),
            "--report-dir",
            str(report_dir),
            "--offline",
        ],
    )
    async with fastmcp.Client(transport) as client:
        tools = await client.list_tools()
        assert {t.name for t in tools} == EXPECTED_V2_TOOLS

        res_packs = await client.call_tool("list_packs", {"include_remote": False})
        assert not res_packs.is_error
        packs = PackListResponse.model_validate(res_packs.structured_content)
        assert "mcp_v2_comm" in {p.pack_id for p in packs.packs}

        res_c = await client.call_tool(
            "find_target_modulators",
            {"pack_id": "mcp_v2_comm", "target_genes": ["CD274"], "direction": "down", "top_k": 3},
        )
        assert not res_c.is_error
        parsed_c = ScreeningResponseV2.model_validate(res_c.structured_content)
        assert parsed_c.results[0].perturbation_id == "cmpd_sirolimus"
        assert parsed_c.artifact_id is not None

        res_exp = await client.call_tool(
            "export_report",
            {
                "artifact_id": parsed_c.artifact_id,
                "filename_slug": "stdio_mode_c.html",
                "title": "Stdio MCP v2 Report",
            },
        )
        assert not res_exp.is_error
        parsed_exp = ExportReportResponseV2.model_validate(res_exp.structured_content)
        out_path = Path(parsed_exp.output_path)
        assert out_path.is_file()
        assert out_path.parent == report_dir.resolve()
        assert "Stdio MCP v2 Report" in out_path.read_text(encoding="utf-8")


def test_cli_serve_mcp_v2_dispatch_and_conflict_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify ``phenocel serve-mcp`` v2 default dispatch and conflict rejection (exit code 2)."""
    import phenocel.mcp.server as server_mod

    dispatched: list[dict[str, Any]] = []
    monkeypatch.setattr(server_mod, "run_server", lambda **kw: dispatched.append(kw))

    pack_root = tmp_path / "packs"
    report_dir = tmp_path / "reports"
    res_ok = runner.invoke(
        cli_mod.app,
        [
            "serve-mcp",
            "--transport",
            "streamable-http",
            "--port",
            "8777",
            "--pack-root",
            str(pack_root),
            "--report-dir",
            str(report_dir),
            "--max-artifacts",
            "16",
            "--allow-non-commercial",
            "--offline",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.stderr
    assert len(dispatched) == 1
    assert dispatched[0]["transport"] == "streamable-http"
    assert dispatched[0]["port"] == 8777
    assert isinstance(dispatched[0]["service"], PhenoCel)
    assert dispatched[0]["service"].allow_non_commercial is True
    assert dispatched[0]["artifact_store"].max_entries == 16
    assert dispatched[0]["report_dir"] == report_dir

    # Conflict between --pack-root and --index-root exits cleanly with code 2.
    res_conflict = runner.invoke(
        cli_mod.app,
        [
            "serve-mcp",
            "--pack-root",
            str(pack_root),
            "--index-root",
            str(tmp_path / "indices"),
        ],
    )
    assert res_conflict.exit_code == 2
    assert "Cannot combine" in res_conflict.stderr

    # Same conflict on phenocel-mcp main() exits with code 2.
    with pytest.raises(SystemExit) as exc_info:
        mcp_main(["--pack-root", str(pack_root), "--legacy-v01"])
    assert exc_info.value.code == 2
    assert "Cannot combine" in capsys.readouterr().err
