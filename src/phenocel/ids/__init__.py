"""100% offline human biological identifier bridge (HGNC, Ensembl, UniProt, Entrez)."""

from __future__ import annotations

from phenocel.ids.bridge import (
    AmbiguityPolicy,
    GeneIdRecord,
    IdBridge,
    IdNamespace,
    classify_kinase_family,
    get_default_id_bridge,
    is_alphafold_kinome_ser_thr_eligible,
    map_to_uniprot,
    resolve_gene_id,
    resolve_gene_ids,
    verify_bundled_ids_integrity,
)

__all__ = [
    "AmbiguityPolicy",
    "GeneIdRecord",
    "IdBridge",
    "IdNamespace",
    "classify_kinase_family",
    "get_default_id_bridge",
    "is_alphafold_kinome_ser_thr_eligible",
    "map_to_uniprot",
    "resolve_gene_id",
    "resolve_gene_ids",
    "verify_bundled_ids_integrity",
]
