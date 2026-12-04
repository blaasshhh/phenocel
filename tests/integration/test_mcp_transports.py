"""Transport integration tests for ``phenocel-mcp`` (``streamable-http`` ASGI + ``stdio``)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

fastmcp = pytest.importorskip("fastmcp")
httpx2 = pytest.importorskip("httpx2")

from fastmcp.client.transports import StdioTransport, StreamableHttpTransport  # noqa: E402

from phenocel.mcp.resources import (  # noqa: E402
    DOCS_GUARDRAILS_URI,
    INDICES_CATALOG_URI,
)
from phenocel.mcp.server import create_http_app, main, run_server  # noqa: E402
from phenocel.mcp.service import PhenoCelService  # noqa: E402
from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE, ScreeningResponse  # noqa: E402


@pytest.mark.asyncio
async def test_streamable_http_asgi_end_to_end_zero_open_ports(
    integration_service: PhenoCelService,
) -> None:
    """Exercise full MCP protocol over ``streamable-http`` ASGI with zero bound sockets."""
    app = create_http_app(integration_service, path="/mcp")

    def _client_factory(**kwargs: Any) -> Any:
        return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), **kwargs)

    async with app.lifespan(app):
        transport = StreamableHttpTransport(
            url="http://testserver/mcp",
            httpx_client_factory=_client_factory,
        )
        async with fastmcp.Client(transport) as client:
            tools = await client.list_tools()
            assert len(tools) == 6
            assert all(t.output_schema is not None for t in tools)

            resources = await client.list_resources()
            assert any(str(r.uri) == INDICES_CATALOG_URI for r in resources)
            templates = await client.list_resource_templates()
            assert len(templates) == 1
            assert templates[0].uri_template == "phenocel://contexts/{context_id}/metadata"

            # Read resource over HTTP.
            meta_txt = (await client.read_resource("phenocel://contexts/tahoe_solid/metadata"))[
                0
            ].text
            meta = json.loads(meta_txt)
            assert meta["context_id"] == "tahoe_solid"
            assert meta["research_use_only_notice"] == RESEARCH_USE_ONLY_NOTICE

            # Invoke Mode A over HTTP.
            res = await client.call_tool(
                "search_phenocopies",
                {"gene_symbol": "ABL1", "context_id": "k562_aligned", "top_k": 3},
            )
            assert not res.is_error
            parsed = ScreeningResponse.model_validate(res.structured_content)
            assert parsed.results[0].name == "drug-00"
            assert parsed.provenance.context_id == "k562_aligned"


@pytest.mark.asyncio
async def test_stdio_real_handshake_and_clean_stdout(
    integration_indices_root: Path,
) -> None:
    """Verify real MCP ``stdio`` handshake over subprocess pipes with zero stray stdout noise."""
    transport = StdioTransport(
        command=sys.executable,
        args=[
            "-m",
            "phenocel.mcp.server",
            "--transport",
            "stdio",
            "--index-root",
            str(integration_indices_root),
            "--offline",
        ],
    )
    async with fastmcp.Client(transport) as client:
        tools = await client.list_tools()
        assert {t.name for t in tools} == {
            "search_phenocopies",
            "reverse_disease_signature",
            "find_target_modulators",
            "simulate_perturbation",
            "explain_match",
            "export_report",
        }

        guard_txt = (await client.read_resource(DOCS_GUARDRAILS_URI))[0].text
        assert "~49%" in guard_txt

        res = await client.call_tool(
            "find_target_modulators",
            {"target_genes": ["GPNMB"], "direction": "up", "context_id": "tahoe_solid", "top_k": 3},
        )
        assert not res.is_error
        parsed = ScreeningResponse.model_validate(res.structured_content)
        assert parsed.results[0].name == "drug-05"


def test_run_server_dispatch_and_missing_fastmcp_exit_2(
    monkeypatch: pytest.MonkeyPatch,
    integration_service: PhenoCelService,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify ``run_server`` transport dispatch with ``show_banner=False`` and exit code 2."""
    calls: list[dict[str, Any]] = []

    class _FakeServer:
        def run(self, **kwargs: Any) -> None:
            calls.append(kwargs)

    monkeypatch.setattr("phenocel.mcp.server.create_mcp_server", lambda _svc: _FakeServer())

    run_server(transport="stdio", show_banner=False, service=integration_service)
    run_server(
        transport="streamable-http",
        host="127.0.0.1",
        port=9123,
        path="/custom",
        show_banner=False,
        service=integration_service,
    )
    assert calls == [
        {"transport": "stdio", "show_banner": False},
        {
            "transport": "streamable-http",
            "host": "127.0.0.1",
            "port": 9123,
            "path": "/custom",
            "show_banner": False,
        },
    ]

    with pytest.raises(ValueError, match="Unsupported MCP transport"):
        run_server(transport="invalid", service=integration_service)  # type: ignore[arg-type]

    def _raise_missing(*_args: Any, **_kwargs: Any) -> Any:
        raise ImportError(
            'FastMCP is not installed. Install MCP support with: pip install "phenocel[mcp]"'
        )

    monkeypatch.setattr("phenocel.mcp.server.run_server", _raise_missing)
    with pytest.raises(SystemExit) as exc_info:
        main(["--transport", "stdio", "--offline"])
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "phenocel[mcp]" in captured.err
    assert captured.out == ""
