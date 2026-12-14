"""Self-contained portable HTML report generation for PhenoCel v0.2."""

from __future__ import annotations

from phenocel.reports.html_export import (
    STRINGDB_MAX_GENES,
    STRINGDB_SPECIES_HUMAN,
    build_html_report,
    build_opentargets_url,
    build_stringdb_url,
    render_html_report,
)

__all__ = [
    "STRINGDB_MAX_GENES", "STRINGDB_SPECIES_HUMAN",
    "build_html_report", "build_opentargets_url", "build_stringdb_url", "render_html_report",
]
