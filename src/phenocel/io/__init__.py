"""Bioinformatic I/O readers for discrete lists, DE tables, and lazy ``.h5ad`` files."""

from __future__ import annotations

from phenocel.io.h5ad import load_h5ad
from phenocel.io.tables import (
    detect_de_format,
    load_de_table,
    load_discrete_signature,
    load_signature_from_table,
)
from phenocel.io.types import (
    DEFormat,
    DuplicatePolicy,
    H5ADEncoding,
    LoadedDETable,
    LoadedH5AD,
    LoadedSignature,
    NonFiniteAudit,
    SignatureSourceFormat,
)

__all__ = [
    "DEFormat",
    "DuplicatePolicy",
    "H5ADEncoding",
    "LoadedDETable",
    "LoadedH5AD",
    "LoadedSignature",
    "NonFiniteAudit",
    "SignatureSourceFormat",
    "detect_de_format",
    "load_de_table",
    "load_discrete_signature",
    "load_h5ad",
    "load_signature_from_table",
]
