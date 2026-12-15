"""PhenoCel MCP service, read-only resources, and lazy FastMCP server factory.

Importing ``phenocel.mcp`` never imports ``fastmcp``, ``mcp``, ``uvicorn``,
``starlette``, ``torch``, or ``transformers``.
"""

from __future__ import annotations

from phenocel.mcp.artifacts import (
    DEFAULT_MAX_ARTIFACTS,
    ENV_REPORT_DIR,
    SessionArtifactStore,
    SimulationQueryContext,
    StoredArtifact,
    default_report_dir,
    resolve_sandboxed_report_path,
)
from phenocel.mcp.resources import (
    CONTEXT_METADATA_URI_TEMPLATE,
    DOCS_AGENT_RECIPES_MD,
    DOCS_AGENT_RECIPES_URI,
    DOCS_BIOMCP_MD,
    DOCS_BIOMCP_URI,
    DOCS_CONTEXTS_MD,
    DOCS_CONTEXTS_URI,
    DOCS_GUARDRAILS_MD,
    DOCS_GUARDRAILS_URI,
    DOCS_TARA_GUARDRAILS_MD,
    DOCS_TARA_GUARDRAILS_URI,
    INDICES_CATALOG_URI,
    PACK_METADATA_URI_TEMPLATE,
    PACKS_CATALOG_URI,
)
from phenocel.mcp.server import create_http_app, create_mcp_server, run_server
from phenocel.mcp.server_v2 import create_http_app_v2, create_mcp_server_v2, run_server_v2
from phenocel.mcp.service import AssetsProvider, PhenoCelService, ReportRenderer

__all__ = [
    "AssetsProvider",
    "CONTEXT_METADATA_URI_TEMPLATE",
    "DEFAULT_MAX_ARTIFACTS",
    "DOCS_AGENT_RECIPES_MD",
    "DOCS_AGENT_RECIPES_URI",
    "DOCS_BIOMCP_MD",
    "DOCS_BIOMCP_URI",
    "DOCS_CONTEXTS_MD",
    "DOCS_CONTEXTS_URI",
    "DOCS_GUARDRAILS_MD",
    "DOCS_GUARDRAILS_URI",
    "DOCS_TARA_GUARDRAILS_MD",
    "DOCS_TARA_GUARDRAILS_URI",
    "ENV_REPORT_DIR",
    "INDICES_CATALOG_URI",
    "PACKS_CATALOG_URI",
    "PACK_METADATA_URI_TEMPLATE",
    "PhenoCelService",
    "ReportRenderer",
    "SessionArtifactStore",
    "SimulationQueryContext",
    "StoredArtifact",
    "create_http_app",
    "create_http_app_v2",
    "create_mcp_server",
    "create_mcp_server_v2",
    "default_report_dir",
    "resolve_sandboxed_report_path",
    "run_server",
    "run_server_v2",
]
