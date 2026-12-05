"""Self-contained portable HTML report generation for PhenoCel.

DAG invariant: this package imports ONLY Python standard library modules
(zero network/socket/subprocess modules) and ``phenocel.schemas``. No
``torch``, ``numpy``, ``scipy``, ``httpx``, ``fastmcp``, or sibling
``phenocel.*`` imports are permitted.
"""

from __future__ import annotations

from phenocel.reports.html_export import (
    STRINGDB_MAX_GENES,
    STRINGDB_SPECIES_HUMAN,
    build_html_report,
    build_stringdb_url,
    render_html_report,
)

__all__ = [
    "STRINGDB_MAX_GENES",
    "STRINGDB_SPECIES_HUMAN",
    "build_html_report",
    "build_stringdb_url",
    "render_html_report",
]
