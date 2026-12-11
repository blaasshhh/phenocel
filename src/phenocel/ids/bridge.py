"""100% offline human biological identifier bridge (HGNC / Ensembl / UniProt / Entrez).

DAG invariant: imports ONLY Python stdlib, ``pyarrow.parquet``, and ``phenocel.schemas``.
Zero network access at query time; bundled table is strictly ``commercial_safe``
(HGNC CC0-1.0 + UniProt pkinfam.txt CC-BY-4.0).
"""

from __future__ import annotations

import hashlib
import importlib.resources as importlib_resources
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

import pyarrow.parquet as pq

from phenocel.schemas import (
    IdMappingEntry,
    IdMappingReport,
    IdResolutionStatus,
    KinaseFamily,
)

AmbiguityPolicy = Literal["mark_ambiguous", "prefer_protein_coding", "first_lexicographic"]
IdNamespace = Literal["auto", "hgnc_id", "symbol", "ensembl", "uniprot", "entrez"]

_PARQUET_FILENAME = "hgnc_human_ids_v1.parquet"
_MANIFEST_FILENAME = "manifest.json"

_HGNC_ID_RE = re.compile(r"^HGNC:(\d+)$", flags=re.IGNORECASE)
_ENSEMBL_RE = re.compile(r"^(ENSG\d{6,})(?:\.\d+)?$", flags=re.IGNORECASE)
_ENTREZ_PREFIX_RE = re.compile(r"^(?:ENTREZ|NCBIGENE|NCBI):(\d+)$", flags=re.IGNORECASE)
_DIGITS_RE = re.compile(r"^\d+$")
_UNIPROT_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$",
    flags=re.IGNORECASE,
)

_AFK_LEGAL_REMINDER = (
    "AlphaFold Kinome (external API at alphafold.ebi.ac.uk) is licensed strictly "
    "CC BY-NC 4.0 (non-commercial) and covers 372 Ser/Thr kinases (0 tyrosine kinases). "
    "PhenoCel's kinase_family=='ser_thr' check is a commercial-safe taxonomic pre-filter "
    "(derived from UniProt pkinfam.txt CC-BY-4.0, 390 entries) that never redistributes "
    "AlphaFold Kinome data; verify final kinase coverage directly against the external API."
)


@dataclass(frozen=True, slots=True)
class GeneIdRecord:
    """Immutable human gene identifier and kinase-family record."""

    hgnc_id: str
    hgnc_symbol: str
    ensembl_id: str | None
    uniprot_ids: tuple[str, ...]
    entrez_id: int | None
    prev_symbols: tuple[str, ...]
    alias_symbols: tuple[str, ...]
    is_protein_coding: bool
    kinase_family: KinaseFamily
    uniprot_kinase_group: str | None


def _bundled_data_path(filename: str) -> Path:
    resource = importlib_resources.files("phenocel.ids.data").joinpath(filename)
    return Path(str(resource))


class IdBridge:
    """Deterministic, 100% offline human gene identifier resolver."""

    def __init__(
        self,
        records: Sequence[GeneIdRecord],
        *,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self._records: tuple[GeneIdRecord, ...] = tuple(records)
        self._manifest: dict[str, Any] = dict(manifest) if manifest is not None else {}

        self._by_symbol: dict[str, GeneIdRecord] = {}
        self._by_hgnc_id: dict[str, GeneIdRecord] = {}
        ensembl_tmp: dict[str, list[GeneIdRecord]] = {}
        entrez_tmp: dict[int, list[GeneIdRecord]] = {}
        uniprot_tmp: dict[str, list[GeneIdRecord]] = {}
        prev_tmp: dict[str, list[GeneIdRecord]] = {}
        alias_tmp: dict[str, list[GeneIdRecord]] = {}

        for rec in self._records:
            self._by_symbol[rec.hgnc_symbol.upper()] = rec
            self._by_hgnc_id[rec.hgnc_id.upper()] = rec
            if rec.ensembl_id:
                ensembl_tmp.setdefault(rec.ensembl_id.upper(), []).append(rec)
            if rec.entrez_id is not None:
                entrez_tmp.setdefault(rec.entrez_id, []).append(rec)
            for acc in rec.uniprot_ids:
                uniprot_tmp.setdefault(acc.upper(), []).append(rec)
            for prev in rec.prev_symbols:
                prev_tmp.setdefault(prev.upper(), []).append(rec)
            for alias in rec.alias_symbols:
                alias_tmp.setdefault(alias.upper(), []).append(rec)

        self._by_ensembl: dict[str, tuple[GeneIdRecord, ...]] = {
            k: tuple(v) for k, v in ensembl_tmp.items()
        }
        self._by_entrez: dict[int, tuple[GeneIdRecord, ...]] = {
            k: tuple(v) for k, v in entrez_tmp.items()
        }
        self._by_uniprot: dict[str, tuple[GeneIdRecord, ...]] = {
            k: tuple(v) for k, v in uniprot_tmp.items()
        }
        self._by_prev: dict[str, tuple[GeneIdRecord, ...]] = {
            k: tuple(v) for k, v in prev_tmp.items()
        }
        self._by_alias: dict[str, tuple[GeneIdRecord, ...]] = {
            k: tuple(v) for k, v in alias_tmp.items()
        }

    @classmethod
    def from_parquet(
        cls,
        parquet_path: Path,
        *,
        manifest_path: Path | None = None,
    ) -> IdBridge:
        """Load an ``IdBridge`` from a local Parquet file with zero network access."""
        table = pq.read_table(parquet_path)
        pydict = table.to_pydict()
        n_rows = table.num_rows

        hgnc_ids = pydict["hgnc_id"]
        symbols = pydict["hgnc_symbol"]
        ensembl_ids = pydict["ensembl_id"]
        uniprot_lists = pydict["uniprot_ids"]
        entrez_ids = pydict["entrez_id"]
        prev_lists = pydict["prev_symbols"]
        alias_lists = pydict["alias_symbols"]
        is_pcs = pydict["is_protein_coding"]
        kinase_families = pydict["kinase_family"]
        kinase_groups = pydict["uniprot_kinase_group"]

        records: list[GeneIdRecord] = []
        for i in range(n_rows):
            records.append(
                GeneIdRecord(
                    hgnc_id=str(hgnc_ids[i]),
                    hgnc_symbol=str(symbols[i]),
                    ensembl_id=str(ensembl_ids[i]) if ensembl_ids[i] is not None else None,
                    uniprot_ids=tuple(str(u) for u in (uniprot_lists[i] or ())),
                    entrez_id=int(entrez_ids[i]) if entrez_ids[i] is not None else None,
                    prev_symbols=tuple(str(p) for p in (prev_lists[i] or ())),
                    alias_symbols=tuple(str(a) for a in (alias_lists[i] or ())),
                    is_protein_coding=bool(is_pcs[i]),
                    kinase_family=cast(KinaseFamily, str(kinase_families[i])),
                    uniprot_kinase_group=(
                        str(kinase_groups[i]) if kinase_groups[i] is not None else None
                    ),
                )
            )

        manifest: dict[str, Any] = {}
        if manifest_path is not None and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(records, manifest=manifest)

    @property
    def n_genes(self) -> int:
        return len(self._records)

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    def get_by_symbol(self, hgnc_symbol: str) -> GeneIdRecord | None:
        return self._by_symbol.get(hgnc_symbol.strip().upper())

    def _select_candidate(
        self,
        raw_query: str,
        candidates: tuple[GeneIdRecord, ...],
        resolved_status: IdResolutionStatus,
        policy: AmbiguityPolicy,
    ) -> tuple[IdMappingEntry, GeneIdRecord | None]:
        if len(candidates) == 1:
            rec = candidates[0]
            return (
                IdMappingEntry(
                    query_id=raw_query,
                    hgnc_symbol=rec.hgnc_symbol,
                    status=resolved_status,
                    candidates=[rec.hgnc_symbol],
                    uniprot_ids=list(rec.uniprot_ids),
                    kinase_family=rec.kinase_family,
                ),
                rec,
            )

        if policy == "prefer_protein_coding":
            pc = [rec for rec in candidates if rec.is_protein_coding]
            if len(pc) == 1:
                rec = pc[0]
                return (
                    IdMappingEntry(
                        query_id=raw_query,
                        hgnc_symbol=rec.hgnc_symbol,
                        status=resolved_status,
                        candidates=[rec.hgnc_symbol],
                        uniprot_ids=list(rec.uniprot_ids),
                        kinase_family=rec.kinase_family,
                    ),
                    rec,
                )
        elif policy == "first_lexicographic":
            rec = sorted(candidates, key=lambda r: r.hgnc_symbol)[0]
            return (
                IdMappingEntry(
                    query_id=raw_query,
                    hgnc_symbol=rec.hgnc_symbol,
                    status=resolved_status,
                    candidates=[rec.hgnc_symbol],
                    uniprot_ids=list(rec.uniprot_ids),
                    kinase_family=rec.kinase_family,
                ),
                rec,
            )

        sorted_syms = sorted(rec.hgnc_symbol for rec in candidates)
        return (
            IdMappingEntry(
                query_id=raw_query,
                hgnc_symbol=None,
                status="ambiguous",
                candidates=sorted_syms,
                uniprot_ids=[],
                kinase_family=None,
            ),
            None,
        )

    def _resolve_internal(
        self,
        query_id: str | int,
        *,
        namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    ) -> tuple[IdMappingEntry, GeneIdRecord | None]:
        if isinstance(query_id, bool):
            raise TypeError("query_id must be a str or int, not bool")

        raw_str = str(query_id).strip()
        if not raw_str:
            return (
                IdMappingEntry(query_id="<blank>", status="unresolved"),
                None,
            )

        upper = raw_str.upper()

        def _unresolved() -> tuple[IdMappingEntry, GeneIdRecord | None]:
            return (IdMappingEntry(query_id=raw_str, status="unresolved"), None)

        if namespace == "hgnc_id":
            key = upper if upper.startswith("HGNC:") else f"HGNC:{upper}"
            rec = self._by_hgnc_id.get(key)
            if rec is None:
                return _unresolved()
            return self._select_candidate(raw_str, (rec,), "resolved_exact", ambiguity_policy)

        if namespace == "ensembl":
            m_ens = _ENSEMBL_RE.match(upper)
            ens_key = m_ens.group(1) if m_ens else upper.split(".", 1)[0]
            cands = self._by_ensembl.get(ens_key)
            if not cands:
                return _unresolved()
            return self._select_candidate(raw_str, cands, "resolved_ensembl", ambiguity_policy)

        if namespace == "entrez":
            m_ent = _ENTREZ_PREFIX_RE.match(upper)
            digits = m_ent.group(1) if m_ent else upper
            if not _DIGITS_RE.match(digits):
                return _unresolved()
            cands = self._by_entrez.get(int(digits))
            if not cands:
                return _unresolved()
            return self._select_candidate(raw_str, cands, "resolved_entrez", ambiguity_policy)

        if namespace == "uniprot":
            m_up = _UNIPROT_RE.match(upper)
            up_key = m_up.group(1) if m_up else upper.split("-", 1)[0]
            cands = self._by_uniprot.get(up_key)
            if not cands:
                return _unresolved()
            return self._select_candidate(raw_str, cands, "resolved_uniprot", ambiguity_policy)

        if namespace == "symbol":
            exact = self._by_symbol.get(upper)
            if exact is not None:
                return self._select_candidate(
                    raw_str, (exact,), "resolved_exact", ambiguity_policy
                )
            prev_cands = self._by_prev.get(upper)
            if prev_cands:
                return self._select_candidate(
                    raw_str, prev_cands, "resolved_prev_symbol", ambiguity_policy
                )
            alias_cands = self._by_alias.get(upper)
            if alias_cands:
                return self._select_candidate(
                    raw_str, alias_cands, "resolved_alias", ambiguity_policy
                )
            return _unresolved()

        # namespace == "auto" deterministic priority cascade:
        # 1) HGNC:<id>
        if _HGNC_ID_RE.match(upper):
            rec = self._by_hgnc_id.get(upper)
            if rec is not None:
                return self._select_candidate(raw_str, (rec,), "resolved_exact", ambiguity_policy)
            return _unresolved()

        # 2) Ensembl (ENSG... with optional .version suffix)
        m_ens = _ENSEMBL_RE.match(upper)
        if m_ens:
            cands = self._by_ensembl.get(m_ens.group(1))
            if cands:
                return self._select_candidate(
                    raw_str, cands, "resolved_ensembl", ambiguity_policy
                )
            return _unresolved()

        # 3) Entrez (explicit prefix or purely numeric / int)
        m_ent = _ENTREZ_PREFIX_RE.match(upper)
        if m_ent or isinstance(query_id, int) or _DIGITS_RE.match(upper):
            digits = m_ent.group(1) if m_ent else upper
            cands = self._by_entrez.get(int(digits))
            if cands:
                return self._select_candidate(raw_str, cands, "resolved_entrez", ambiguity_policy)
            return _unresolved()

        # 4) Exact approved HGNC symbol ALWAYS precedes prev_symbol, alias, and UniProt.
        exact = self._by_symbol.get(upper)
        if exact is not None:
            return self._select_candidate(raw_str, (exact,), "resolved_exact", ambiguity_policy)

        # 5) UniProt accession (canonical 6/10-char with optional -isoform)
        m_up = _UNIPROT_RE.match(upper)
        if m_up:
            cands = self._by_uniprot.get(m_up.group(1))
            if cands:
                return self._select_candidate(
                    raw_str, cands, "resolved_uniprot", ambiguity_policy
                )

        # 6) Previous official HGNC symbol (higher confidence than colloquial alias)
        prev_cands = self._by_prev.get(upper)
        if prev_cands:
            return self._select_candidate(
                raw_str, prev_cands, "resolved_prev_symbol", ambiguity_policy
            )

        # 7) Colloquial HGNC alias symbol
        alias_cands = self._by_alias.get(upper)
        if alias_cands:
            return self._select_candidate(
                raw_str, alias_cands, "resolved_alias", ambiguity_policy
            )

        return _unresolved()

    def resolve(
        self,
        query_id: str | int,
        *,
        namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    ) -> IdMappingEntry:
        """Resolve a single biological identifier to canonical HGNC + UniProt + kinase family."""
        entry, _ = self._resolve_internal(
            query_id,
            namespace=namespace,
            ambiguity_policy=ambiguity_policy,
        )
        return entry

    def resolve_record(
        self,
        query_id: str | int,
        *,
        namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    ) -> GeneIdRecord | None:
        """Resolve a single identifier directly to its ``GeneIdRecord`` (or ``None``)."""
        _, rec = self._resolve_internal(
            query_id,
            namespace=namespace,
            ambiguity_policy=ambiguity_policy,
        )
        return rec

    def resolve_many(
        self,
        query_ids: Sequence[str | int],
        *,
        namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    ) -> tuple[list[IdMappingEntry], IdMappingReport]:
        """Resolve a batch of biological identifiers with an auditable ``IdMappingReport``."""
        entries: list[IdMappingEntry] = []
        counts: Counter[str] = Counter()
        ambiguous_ids: dict[str, list[str]] = {}
        unresolved_ids: list[str] = []
        symbol_hits: Counter[str] = Counter()

        for qid in query_ids:
            entry = self.resolve(
                qid,
                namespace=namespace,
                ambiguity_policy=ambiguity_policy,
            )
            entries.append(entry)
            counts[entry.status] += 1
            if entry.status == "ambiguous":
                ambiguous_ids[entry.query_id] = list(entry.candidates)
            elif entry.status == "unresolved":
                unresolved_ids.append(entry.query_id)
            elif entry.hgnc_symbol is not None:
                symbol_hits[entry.hgnc_symbol] += 1

        duplicates = {sym: cnt for sym, cnt in sorted(symbol_hits.items()) if cnt > 1}
        report = IdMappingReport(
            input_namespace=namespace,
            n_input=len(query_ids),
            n_resolved_exact=counts["resolved_exact"],
            n_resolved_prev_symbol=counts["resolved_prev_symbol"],
            n_resolved_alias=counts["resolved_alias"],
            n_resolved_ensembl=counts["resolved_ensembl"],
            n_resolved_uniprot=counts["resolved_uniprot"],
            n_resolved_entrez=counts["resolved_entrez"],
            n_ambiguous=counts["ambiguous"],
            n_unresolved=counts["unresolved"],
            ambiguous_ids=ambiguous_ids,
            unresolved_ids=unresolved_ids,
            duplicate_genes_collapsed=duplicates,
        )
        return entries, report

    def map_to_uniprot(
        self,
        query_id: str | int,
        *,
        namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    ) -> list[str]:
        """Return canonical UniProt accessions for ``query_id`` (empty list if unresolved)."""
        rec = self.resolve_record(
            query_id,
            namespace=namespace,
            ambiguity_policy=ambiguity_policy,
        )
        return list(rec.uniprot_ids) if rec is not None else []

    def classify_kinase_family(
        self,
        query_id: str | int,
        *,
        namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    ) -> KinaseFamily | None:
        """Return ``ser_thr | tyrosine | atypical | non_kinase`` (or ``None`` if unresolved)."""
        rec = self.resolve_record(
            query_id,
            namespace=namespace,
            ambiguity_policy=ambiguity_policy,
        )
        return rec.kinase_family if rec is not None else None

    def is_alphafold_kinome_ser_thr_eligible(
        self,
        query_id: str | int,
        *,
        namespace: IdNamespace = "auto",
        ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    ) -> tuple[bool, str]:
        """Commercial-safe taxonomic pre-filter for the external AlphaFold Kinome recipe.

        Uses ``kinase_family == "ser_thr"`` derived strictly from UniProt ``pkinfam.txt``
        (CC-BY-4.0, 390 human Ser/Thr entries including the 5 PIKK Ser/Thr protein kinases)
        to reject 100% of tyrosine kinases, atypical/lipid kinases, and non-kinases WITHOUT
        ever redistributing AlphaFold Kinome's CC BY-NC 4.0 372-kinase table. Final coverage
        must be validated directly against the external ``alphafold.ebi.ac.uk`` API under
        its CC BY-NC 4.0 non-commercial terms.
        """
        entry, rec = self._resolve_internal(
            query_id,
            namespace=namespace,
            ambiguity_policy=ambiguity_policy,
        )
        if rec is None:
            return (
                False,
                f"Identifier {entry.query_id!r} could not be unambiguously resolved "
                f"(status={entry.status}). {_AFK_LEGAL_REMINDER}",
            )

        if rec.kinase_family == "ser_thr":
            uniprot_str = ", ".join(rec.uniprot_ids) if rec.uniprot_ids else "none"
            group_note = (
                f" [UniProt group: {rec.uniprot_kinase_group}]"
                if rec.uniprot_kinase_group
                else ""
            )
            return (
                True,
                f"{rec.hgnc_symbol} (UniProt: {uniprot_str}) passed the commercial-safe "
                f"Ser/Thr kinase taxonomic pre-filter{group_note}. {_AFK_LEGAL_REMINDER}",
            )

        if rec.kinase_family == "tyrosine":
            return (
                False,
                f"{rec.hgnc_symbol} is a tyrosine kinase (kinase_family='tyrosine'): "
                f"strictly excluded because AlphaFold Kinome covers 0 tyrosine kinases. "
                f"{_AFK_LEGAL_REMINDER}",
            )

        return (
            False,
            f"{rec.hgnc_symbol} has kinase_family={rec.kinase_family!r} (not a canonical "
            f"Ser/Thr protein kinase); excluded by pre-filter. {_AFK_LEGAL_REMINDER}",
        )


@lru_cache(maxsize=1)
def get_default_id_bridge() -> IdBridge:
    """Lazily load and cache the bundled commercial-safe offline human ID bridge."""
    parquet_path = _bundled_data_path(_PARQUET_FILENAME)
    manifest_path = _bundled_data_path(_MANIFEST_FILENAME)
    return IdBridge.from_parquet(parquet_path, manifest_path=manifest_path)


def verify_bundled_ids_integrity() -> bool:
    """Verify the SHA-256 of the bundled Parquet table matches its ``manifest.json``."""
    parquet_path = _bundled_data_path(_PARQUET_FILENAME)
    manifest_path = _bundled_data_path(_MANIFEST_FILENAME)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = str(manifest["parquet_sha256"])
    actual = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    return actual == expected


def resolve_gene_id(
    query_id: str | int,
    *,
    namespace: IdNamespace = "auto",
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
) -> IdMappingEntry:
    return get_default_id_bridge().resolve(
        query_id,
        namespace=namespace,
        ambiguity_policy=ambiguity_policy,
    )


def resolve_gene_ids(
    query_ids: Sequence[str | int],
    *,
    namespace: IdNamespace = "auto",
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
) -> tuple[list[IdMappingEntry], IdMappingReport]:
    return get_default_id_bridge().resolve_many(
        query_ids,
        namespace=namespace,
        ambiguity_policy=ambiguity_policy,
    )


def map_to_uniprot(
    query_id: str | int,
    *,
    namespace: IdNamespace = "auto",
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
) -> list[str]:
    return get_default_id_bridge().map_to_uniprot(
        query_id,
        namespace=namespace,
        ambiguity_policy=ambiguity_policy,
    )


def classify_kinase_family(
    query_id: str | int,
    *,
    namespace: IdNamespace = "auto",
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
) -> KinaseFamily | None:
    return get_default_id_bridge().classify_kinase_family(
        query_id,
        namespace=namespace,
        ambiguity_policy=ambiguity_policy,
    )


def is_alphafold_kinome_ser_thr_eligible(
    query_id: str | int,
    *,
    namespace: IdNamespace = "auto",
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
) -> tuple[bool, str]:
    return get_default_id_bridge().is_alphafold_kinome_ser_thr_eligible(
        query_id,
        namespace=namespace,
        ambiguity_policy=ambiguity_policy,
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
