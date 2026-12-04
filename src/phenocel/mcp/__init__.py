"""PhenoCel MCP service, read-only resources, and lazy FastMCP server factory.

Importing ``phenocel.mcp`` never imports ``fastmcp``, ``mcp``, ``uvicorn``,
``starlette``, ``torch``, or ``transformers``.
"""

from __future__ import annotations

from phenocel.mcp.resources import (
    CONTEXT_METADATA_URI_TEMPLATE,
    DOCS_BIOMCP_MD,
    DOCS_BIOMCP_URI,
    DOCS_CONTEXTS_MD,
    DOCS_CONTEXTS_URI,
    DOCS_GUARDRAILS_MD,
    DOCS_GUARDRAILS_URI,
    INDICES_CATALOG_URI,
)
from phenocel.mcp.server import create_http_app, create_mcp_server, run_server
from phenocel.mcp.service import AssetsProvider, PhenoCelService, ReportRenderer

__all__ = [
    "AssetsProvider",
    "CONTEXT_METADATA_URI_TEMPLATE",
    "DOCS_BIOMCP_MD",
    "DOCS_BIOMCP_URI",
    "DOCS_CONTEXTS_MD",
    "DOCS_CONTEXTS_URI",
    "DOCS_GUARDRAILS_MD",
    "DOCS_GUARDRAILS_URI",
    "INDICES_CATALOG_URI",
    "PhenoCelService",
    "ReportRenderer",
    "create_http_app",
    "create_mcp_server",
    "run_server",
]
