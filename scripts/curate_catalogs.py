"""Deterministic CPU curation pipeline for PhenoCel v0.1 drug and CRISPR catalogs (Gate 4).

Curates two versioned Apache Parquet catalogs (ZSTD-compressed, pure PyArrow,
zero Pandas) together with a complete audit trail (``skipped_entries.jsonl``) and
reproducibility summary JSON (``benchmarks/s2a_gate4_catalog_summary.json``):

1. ``catalog_drugs_v0.1.parquet`` — Broad Drug Repurposing Hub (``20200324``)
   filtered to ``Launched + Phase 3`` (``inclusion_tier="core_clinical"``) plus
   4 explicitly mapped ``< Phase 3`` Benchmark 2 positive-control anchors
   (``inclusion_tier="benchmark_anchor"``), desalted and standardized with RDKit
   (``LargestFragmentChooser(preferOrganic=True)``), organic chemistry filtered
   (carbon-containing, allowed elements ``H/B/C/N/O/F/P/S/Cl/Br/I``,
   ``50.0 <= MW <= 1200.0``, ``heavy_atom_count >= 5``), and deterministically
   deduplicated by full 27-character InChIKey (``perturbation_id = f"drug_{inchikey}"``).
2. ``catalog_crispr_v0.1.parquet`` — Union of Open Targets ``MONDO_0004992``
   top-500 ``protein_coding`` cancer targets, Broad Hub ``core_clinical`` drug
   targets (appearing in ``>= 2`` retained clinical drugs), the 14 mandatory
   Benchmark 2 K562 CRISPRi genes, and optional local COSMIC TSV, intersected
   strictly with ``kg_sentences.json`` (non-blank descriptive text, never a bare
   gene symbol), ``controls_sample.json`` ``shared_18127`` (``tahoe ∩ k562``),
   and K562 basal expression thresholds.

Drug name policy:
    ``drug_name`` stores ``broad_pert_iname.strip()`` verbatim (single-line,
    non-blank) to avoid mangling chemical prefixes such as ``5-fluorouracil``,
    ``N-acetylcysteine``, ``JQ1-(+)``, ``OTX015``, and ``NVP-AUY922``. Benchmark 2
    common aliases (``JQ1``, ``Birabresib``, ``Luminespib``, ``Barasertib``) are
    stored in ``benchmark_alias``.

Zero-RDKit / Zero-Pandas import contract:
    This module can be imported cleanly in the core ``[dev]`` environment without
    ``rdkit`` or ``pandas`` installed. RDKit is imported lazily ONLY inside
    chemistry standardization helpers.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from phenocel.index.alignment import (
    MODEL_ID,
    MODEL_REVISION,
    TAHOE_TARGET_UMI,
    ControlsDataset,
    build_gene_alignment_map,
    compute_gene_basal_stats,
    load_controls_sample,
    renormalize_k562_to_tahoe,
    verify_batch_source_ordinal_invariance,
)

# ---------------------------------------------------------------------------
# Pinned Source & Curation Constants
# ---------------------------------------------------------------------------

BROAD_HUB_VERSION: Final[str] = "20200324"
BROAD_DRUGS_URL: Final[str] = (
    "https://s3.amazonaws.com/data.clue.io/repurposing/downloads/"
    "repurposing_drugs_20200324.txt"
)
BROAD_SAMPLES_URL: Final[str] = (
    "https://s3.amazonaws.com/data.clue.io/repurposing/downloads/"
    "repurposing_samples_20200324.txt"
)
OPENTARGETS_GRAPHQL_URL: Final[str] = "https://api.platform.opentargets.org/api/v4/graphql"
OPENTARGETS_DISEASE_ID: Final[str] = "MONDO_0004992"
OPENTARGETS_TOP_N: Final[int] = 500

CORE_CLINICAL_PHASES: Final[frozenset[str]] = frozenset({"Launched", "Phase 3"})

# Explicit < Phase 3 Benchmark 2 anchors from Broad Hub (keyed by lowercased pert_iname).
BENCHMARK2_ANCHOR_MAP: Final[dict[str, str]] = {
    "jq1-(+)": "JQ1",
    "otx015": "Birabresib",
    "nvp-auy922": "Luminespib",
    "barasertib": "Barasertib",
}

# 20 Benchmark 2 K562 positive-control drugs (display_name -> lowercased Broad pert_iname).
BENCHMARK2_K562_DRUGS: Final[dict[str, str]] = {
    "Imatinib": "imatinib",
    "Dasatinib": "dasatinib",
    "Nilotinib": "nilotinib",
    "Vorinostat": "vorinostat",
    "Panobinostat": "panobinostat",
    "Everolimus": "everolimus",
    "Sirolimus": "sirolimus",
    "JQ1": "jq1-(+)",
    "Birabresib": "otx015",
    "Tanespimycin": "tanespimycin",
    "Luminespib": "nvp-auy922",
    "Bortezomib": "bortezomib",
    "Carfilzomib": "carfilzomib",
    "Etoposide": "etoposide",
    "Doxorubicin": "doxorubicin",
    "Barasertib": "barasertib",
    "Methotrexate": "methotrexate",
    "Gemcitabine": "gemcitabine",
    "Hydroxyurea": "hydroxyurea",
    "Selinexor": "selinexor",
}
BENCHMARK2_K562_DRUG_KEYS: Final[frozenset[str]] = frozenset(BENCHMARK2_K562_DRUGS.values())

# 3 tahoe_solid EGFR smoke-test drugs.
TAHOE_EGFR_SMOKE_DRUGS: Final[dict[str, str]] = {
    "Osimertinib": "osimertinib",
    "Gefitinib": "gefitinib",
    "Erlotinib": "erlotinib",
}

# 15 S1B pilot drugs (3 positive controls + 12 distractors).
S1B_PILOT_DRUGS: Final[dict[str, str]] = {
    "Imatinib": "imatinib",
    "Vorinostat": "vorinostat",
    "Everolimus": "everolimus",
    "Erlotinib": "erlotinib",
    "Vemurafenib": "vemurafenib",
    "Trametinib": "trametinib",
    "Palbociclib": "palbociclib",
    "Ruxolitinib": "ruxolitinib",
    "Dexamethasone": "dexamethasone",
    "Metformin": "metformin",
    "Atorvastatin": "atorvastatin",
    "Celecoxib": "celecoxib",
    "Tamoxifen": "tamoxifen",
    "Ciprofloxacin": "ciprofloxacin",
    "Losartan": "losartan",
}
S1B_PILOT_DRUG_KEYS: Final[frozenset[str]] = frozenset(S1B_PILOT_DRUGS.values())

# 14 mandatory Benchmark 2 K562 CRISPRi genes.
BENCHMARK2_K562_CRISPR_GENES: Final[tuple[str, ...]] = (
    "BCR",
    "ABL1",
    "HDAC1",
    "HDAC2",
    "MTOR",
    "MYC",
    "HSP90AA1",
    "PSMB5",
    "TOP2A",
    "AURKB",
    "DHFR",
    "RRM1",
    "RRM2",
    "XPO1",
)
BENCHMARK2_K562_CRISPR_SET: Final[frozenset[str]] = frozenset(BENCHMARK2_K562_CRISPR_GENES)

ALLOWED_ORGANIC_ELEMENTS: Final[frozenset[str]] = frozenset(
    {"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
)
MIN_MOLECULAR_WEIGHT: Final[float] = 50.0
MAX_MOLECULAR_WEIGHT: Final[float] = 1200.0
MIN_HEAVY_ATOMS: Final[int] = 5

DRUG_NAME_POLICY: Final[str] = (
    "broad_pert_iname verbatim (trimmed, single-line); preserves chemical prefixes "
    "(e.g., 5-fluorouracil, N-acetylcysteine, JQ1-(+), OTX015, NVP-AUY922); "
    "Benchmark 2 aliases are stored in benchmark_alias."
)

PHASE_RANK_ORDER: Final[dict[str, int]] = {
    "Launched": 0,
    "Phase 3": 1,
    "Phase 2/Phase 3": 2,
    "Phase 2": 3,
    "Phase 1/Phase 2": 4,
    "Phase 1": 5,
    "Preclinical": 6,
    "Withdrawn": 7,
}

# Verified S1B empirical parameters for S2B GPU projection.
S2B_ENGINE: Final[str] = "vllm==0.34.0"
S2B_DEFAULT_THROUGHPUT_TOK_PER_S: Final[float] = 837.33
S2B_MAX_NEW_TOKENS: Final[int] = 4096
S2B_GPU_NAME: Final[str] = "NVIDIA L40S"
S2B_GPU_HOURLY_USD: Final[float] = 1.95
S2B_STARTER_CREDIT_USD: Final[float] = 30.0
S2B_MEAN_TOKENS_CAPPED_4096: Final[dict[str, float]] = {
    "tahoe_native": 2553.0,
    "tahoe_renorm": 3481.2,
    "k562_crispr": 2885.5,
}

DRUGS_PARQUET_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("perturbation_id", pa.string(), nullable=False),
        pa.field("drug_name", pa.string(), nullable=False),
        pa.field("broad_pert_iname", pa.string(), nullable=False),
        pa.field("benchmark_alias", pa.string(), nullable=True),
        pa.field("smiles_canonical", pa.string(), nullable=False),
        pa.field("inchikey", pa.string(), nullable=False),
        pa.field("molecular_weight", pa.float64(), nullable=False),
        pa.field("heavy_atom_count", pa.int32(), nullable=False),
        pa.field("clinical_phase", pa.string(), nullable=False),
        pa.field("inclusion_tier", pa.string(), nullable=False),
        pa.field("moa", pa.string(), nullable=True),
        pa.field("moa_list", pa.list_(pa.string()), nullable=False),
        pa.field("known_targets", pa.list_(pa.string()), nullable=False),
        pa.field("disease_area", pa.string(), nullable=True),
        pa.field("indication", pa.string(), nullable=True),
        pa.field("broad_id", pa.string(), nullable=False),
        pa.field("pubchem_cid", pa.string(), nullable=True),
        pa.field("qc_incompatible", pa.bool_(), nullable=False),
        pa.field("is_benchmark2_positive", pa.bool_(), nullable=False),
        pa.field("is_s1b_pilot", pa.bool_(), nullable=False),
        pa.field("merged_synonyms", pa.list_(pa.string()), nullable=False),
    ]
)

CRISPR_PARQUET_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("perturbation_id", pa.string(), nullable=False),
        pa.field("gene_symbol", pa.string(), nullable=False),
        pa.field("ensembl_id", pa.string(), nullable=True),
        pa.field("sources", pa.list_(pa.string()), nullable=False),
        pa.field("opentargets_cancer_score", pa.float64(), nullable=True),
        pa.field("broad_drug_count", pa.int32(), nullable=False),
        pa.field("in_kg_sentences", pa.bool_(), nullable=False),
        pa.field("in_shared_18127", pa.bool_(), nullable=False),
        pa.field("k562_mean_expr", pa.float32(), nullable=False),
        pa.field("k562_expressed_frac", pa.float32(), nullable=False),
        pa.field("tahoe_mean_expr", pa.float32(), nullable=False),
        pa.field("tahoe_expressed_frac", pa.float32(), nullable=False),
        pa.field("is_benchmark2_positive", pa.bool_(), nullable=False),
        pa.field("kg_sentence_sha256", pa.string(), nullable=False),
    ]
)

_OPENTARGETS_QUERY: Final[str] = """
query CancerTargets($efoId: String!, $index: Int!, $size: Int!) {
  meta {
    dataVersion {
      year
      month
      iteration
    }
  }
  disease(efoId: $efoId) {
    id
    name
    associatedTargets(page: { index: $index, size: $size }) {
      count
      rows {
        score
        target {
          id
          approvedSymbol
          biotype
        }
      }
    }
  }
}
"""


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StandardizedMolecule:
    """Validated, desalted, canonical RDKit small molecule."""

    smiles_canonical: str
    inchikey: str
    molecular_weight: float
    heavy_atom_count: int


@dataclass
class _DrugCandidate:
    """Internal pre-deduplication drug candidate."""

    perturbation_id: str
    drug_name: str
    broad_pert_iname: str
    benchmark_alias: str | None
    smiles_canonical: str
    inchikey: str
    molecular_weight: float
    heavy_atom_count: int
    clinical_phase: str
    inclusion_tier: str
    moa: str | None
    moa_list: list[str]
    known_targets: list[str]
    disease_area: str | None
    indication: str | None
    broad_id: str
    pubchem_cid: str | None
    qc_incompatible: bool
    is_benchmark2_positive: bool
    is_s1b_pilot: bool
    n_qc0_samples: int
    merged_synonyms: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Generic I/O, Hashing, and Download Helpers
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _require_or_download_url(
    url: str,
    dest_path: Path,
    *,
    offline: bool,
    label: str,
) -> Path:
    """Return a cached file path, downloading it when online and absent."""
    if dest_path.exists():
        return dest_path
    if offline:
        raise FileNotFoundError(
            f"Offline mode active and required {label} file is missing: {dest_path}"
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()
        tmp_path.write_bytes(response.content)
    tmp_path.replace(dest_path)
    return dest_path


def _resolve_hf_asset(
    explicit_path: Path | None,
    filename: str,
    *,
    offline: bool,
) -> Path:
    """Resolve a pinned ``google/cellgemma-e4b`` file either explicitly or via HF Hub."""
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(f"Explicit file not found: {explicit_path}")
        return explicit_path

    try:
        resolved = hf_hub_download(
            repo_id=MODEL_ID,
            filename=filename,
            revision=MODEL_REVISION,
            local_files_only=offline,
        )
    except Exception as exc:
        if offline:
            raise FileNotFoundError(
                f"Offline mode active and HF cached asset {MODEL_ID}@{MODEL_REVISION}:{filename} "
                "is not available locally."
            ) from exc
        raise
    return Path(resolved)


def fetch_or_load_opentargets(
    cache_path: Path,
    *,
    offline: bool,
    disease_id: str = OPENTARGETS_DISEASE_ID,
    top_n: int = OPENTARGETS_TOP_N,
) -> tuple[str, list[dict[str, Any]]]:
    """Load cached Open Targets targets or fetch top-``top_n`` protein-coding targets."""
    if not cache_path.exists():
        if offline:
            raise FileNotFoundError(
                f"Offline mode active and Open Targets file is missing: {cache_path}"
            )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        targets: list[dict[str, Any]] = []
        seen_symbols: set[str] = set()
        data_version = "unknown"
        disease_name = ""
        page_size = 250
        page_idx = 0

        with httpx.Client(timeout=60.0) as client:
            while len(targets) < top_n:
                payload = {
                    "query": _OPENTARGETS_QUERY,
                    "variables": {"efoId": disease_id, "index": page_idx, "size": page_size},
                }
                response: httpx.Response | None = None
                last_exc: Exception | None = None
                for attempt in range(3):
                    try:
                        response = client.post(OPENTARGETS_GRAPHQL_URL, json=payload)
                        response.raise_for_status()
                        break
                    except Exception as exc:  # pragma: no cover - network retry path
                        last_exc = exc
                        time.sleep(1.5 * (attempt + 1))
                if response is None:
                    raise RuntimeError(
                        f"Failed to query Open Targets GraphQL API for {disease_id}"
                    ) from last_exc

                body = response.json()
                if "errors" in body and body["errors"]:
                    raise RuntimeError(f"Open Targets GraphQL errors: {body['errors']}")

                data = body.get("data", {})
                dv = (data.get("meta") or {}).get("dataVersion") or {}
                if dv:
                    year = dv.get("year")
                    month = dv.get("month")
                    iteration = dv.get("iteration")
                    parts = [str(p) for p in (year, month, iteration) if p is not None]
                    if parts:
                        data_version = ".".join(parts)

                disease = data.get("disease") or {}
                disease_name = str(disease.get("name") or disease_name)
                assoc = disease.get("associatedTargets") or {}
                rows = assoc.get("rows") or []
                if not rows:
                    break

                for row in rows:
                    target = row.get("target") or {}
                    biotype = str(target.get("biotype") or "").strip().lower()
                    if biotype != "protein_coding":
                        continue
                    symbol = str(target.get("approvedSymbol") or "").strip().upper()
                    if not symbol or symbol in seen_symbols:
                        continue
                    seen_symbols.add(symbol)
                    targets.append(
                        {
                            "gene_symbol": symbol,
                            "ensembl_id": str(target.get("id") or "").strip() or None,
                            "score": float(row.get("score") or 0.0),
                            "biotype": "protein_coding",
                        }
                    )
                    if len(targets) >= top_n:
                        break

                if len(rows) < page_size:
                    break
                page_idx += 1

        cached_payload = {
            "opentargets_version": data_version,
            "disease_id": disease_id,
            "disease_name": disease_name,
            "top_n": top_n,
            "targets": targets,
        }
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(cached_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        tmp_path.replace(cache_path)

    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and "targets" in raw:
        version = str(raw.get("opentargets_version") or "unknown")
        loaded_targets = list(raw["targets"])
    elif isinstance(raw, Mapping) and "data" in raw:
        data = raw["data"]
        dv = (data.get("meta") or {}).get("dataVersion") or {}
        version_parts = [
            str(dv[k]) for k in ("year", "month", "iteration") if dv.get(k) is not None
        ]
        version = ".".join(version_parts) or "unknown"
        rows = ((data.get("disease") or {}).get("associatedTargets") or {}).get("rows") or []
        loaded_targets = []
        for row in rows:
            target = row.get("target") or {}
            biotype = str(target.get("biotype") or "protein_coding").strip().lower()
            if biotype != "protein_coding":
                continue
            symbol = str(target.get("approvedSymbol") or "").strip().upper()
            if symbol:
                loaded_targets.append(
                    {
                        "gene_symbol": symbol,
                        "ensembl_id": str(target.get("id") or "").strip() or None,
                        "score": float(row.get("score") or 0.0),
                        "biotype": "protein_coding",
                    }
                )
    else:
        raise ValueError(f"Unrecognized Open Targets JSON format in {cache_path}")

    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in loaded_targets:
        biotype = str(entry.get("biotype", "protein_coding")).strip().lower()
        if biotype != "protein_coding":
            continue
        symbol = str(entry.get("gene_symbol") or entry.get("approvedSymbol") or "").strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        raw_score = entry.get("score")
        score = float(raw_score) if raw_score is not None else 0.0
        ensembl_raw = entry.get("ensembl_id") or entry.get("id")
        ensembl_id = str(ensembl_raw).strip() if ensembl_raw else None
        normalized.append(
            {
                "gene_symbol": symbol,
                "ensembl_id": ensembl_id,
                "score": score,
                "biotype": "protein_coding",
            }
        )
        if len(normalized) >= top_n:
            break

    return version, normalized


def load_cosmic_genes(cosmic_file: Path) -> set[str]:
    """Load optional user-supplied local COSMIC TSV gene symbols."""
    if not cosmic_file.exists():
        raise FileNotFoundError(f"COSMIC TSV file not found: {cosmic_file}")

    genes: set[str] = set()
    with cosmic_file.open("r", encoding="utf-8", errors="replace") as handle:
        header_cols: list[str] | None = None
        gene_col_idx = 0
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("!"):
                continue
            parts = raw_line.rstrip("\r\n").split("\t")
            if header_cols is None:
                lowered = [col.strip().lower() for col in parts]
                matched_idx: int | None = None
                for candidate_name in ("gene symbol", "gene_symbol", "symbol", "hgnc_symbol"):
                    if candidate_name in lowered:
                        matched_idx = lowered.index(candidate_name)
                        break
                if matched_idx is not None:
                    header_cols = parts
                    gene_col_idx = matched_idx
                    continue
                header_cols = ["col0"]
                gene_col_idx = 0

            if gene_col_idx < len(parts):
                symbol = parts[gene_col_idx].strip().upper()
                if symbol:
                    genes.add(symbol)
    return genes


# ---------------------------------------------------------------------------
# Defensive Broad Hub TSV Parser
# ---------------------------------------------------------------------------


def _unquote_tsv_field(value: str) -> str:
    """Unwrap balanced RFC-4180 outer double-quotes (used by Broad Hub CXSMILES)."""
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1].replace('""', '"')
    return value


def parse_broad_tsv(
    path: Path,
    *,
    entity_type: str,
    skipped_entries: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], int]:
    """Parse a Broad Repurposing Hub TSV while auditing comment and malformed rows.

    Splits strictly on ``\\t`` per physical line and unwraps balanced RFC-4180
    outer double-quotes (required for Broad Hub CXSMILES fields such as
    ``"C[C@@H]1... |c:11,t:7|"``) without breaking on internal chemical quote
    characters. Rows with shifted or missing columns are recorded to
    ``skipped_entries`` with ``reason="malformed_tsv_row"``.
    """
    rows: list[dict[str, str]] = []
    malformed_count = 0
    header: list[str] | None = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            clean_line = raw_line.rstrip("\r\n")
            if not clean_line or clean_line.startswith("!"):
                continue
            parts = clean_line.split("\t")
            if header is None:
                header = [_unquote_tsv_field(col).strip() for col in parts]
                if not header or any(not col for col in header):
                    raise ValueError(f"Invalid header in {path} at line {line_number}: {header!r}")
                continue
            if len(parts) != len(header):
                malformed_count += 1
                skipped_entries.append(
                    {
                        "entity_type": entity_type,
                        "identifier": f"line_{line_number}",
                        "reason": "malformed_tsv_row",
                        "detail": (
                            f"Expected {len(header)} tab-separated columns, got {len(parts)}"
                        ),
                        "raw_preview": clean_line[:160],
                    }
                )
                continue
            unquoted = [_unquote_tsv_field(part) for part in parts]
            rows.append(dict(zip(header, unquoted, strict=True)))

    if header is None:
        raise ValueError(f"No header line found in Broad Hub TSV: {path}")

    return rows, malformed_count


# ---------------------------------------------------------------------------
# Lazy RDKit Chemistry Standardization
# ---------------------------------------------------------------------------


def _import_rdkit() -> tuple[Any, Any, Any, Any]:
    """Lazily import RDKit modules only when chemical curation executes."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, inchi
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except ImportError as exc:  # pragma: no cover - exercised when rdkit absent
        raise RuntimeError(
            "RDKit is required for small-molecule SMILES desalting and canonicalization. "
            'Install the optional batch extra or run via: uv run --with "rdkit>=2024.3" '
            "python scripts/curate_catalogs.py ..."
        ) from exc

    RDLogger.DisableLog("rdApp.*")
    return Chem, Descriptors, inchi, rdMolStandardize


def _get_rdkit_version() -> str:
    """Return installed RDKit version string without importing RDKit at module load."""
    try:
        return importlib.metadata.version("rdkit")
    except importlib.metadata.PackageNotFoundError:
        try:
            import rdkit

            return str(getattr(rdkit, "__version__", "unknown"))
        except ImportError:
            return "not_installed"


def standardize_smiles_rdkit(raw_smiles: str) -> tuple[StandardizedMolecule | None, str | None]:
    """Desalt, filter, canonicalize SMILES, and compute 27-char InChIKey via RDKit.

    Returns ``(StandardizedMolecule, None)`` on success or ``(None, reason)`` on
    rejection. Every chemical exception is isolated cleanly.
    """
    Chem, Descriptors, inchi, rdMolStandardize = _import_rdkit()

    smiles_clean = raw_smiles.strip()
    if not smiles_clean:
        return None, "missing_smiles"
    if "\n" in smiles_clean or "\r" in smiles_clean:
        return None, "multiline_smiles"

    try:
        mol = Chem.MolFromSmiles(smiles_clean)
        if mol is None:
            return None, "invalid_smiles"

        chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        desalted = chooser.choose(mol)
        if desalted is None:
            return None, "desalt_failed"

        Chem.SanitizeMol(desalted)

        elements = {atom.GetSymbol() for atom in desalted.GetAtoms()}
        if "C" not in elements:
            return None, "inorganic_no_carbon"
        disallowed = elements - ALLOWED_ORGANIC_ELEMENTS
        if disallowed:
            return None, f"disallowed_element:{','.join(sorted(disallowed))}"

        mw = float(Descriptors.MolWt(desalted))
        if not math.isfinite(mw) or mw < MIN_MOLECULAR_WEIGHT or mw > MAX_MOLECULAR_WEIGHT:
            return None, "mw_out_of_range"

        heavy_atoms = int(desalted.GetNumHeavyAtoms())
        if heavy_atoms < MIN_HEAVY_ATOMS:
            return None, "too_few_heavy_atoms"

        smiles_canonical = str(Chem.MolToSmiles(desalted, isomericSmiles=True, canonical=True))
        if not smiles_canonical or "\n" in smiles_canonical or "\r" in smiles_canonical:
            return None, "invalid_canonical_smiles"

        inchikey = str(inchi.MolToInchiKey(desalted)).strip()
        if len(inchikey) != 27:
            return None, "invalid_inchikey"

        return (
            StandardizedMolecule(
                smiles_canonical=smiles_canonical,
                inchikey=inchikey,
                molecular_weight=round(mw, 6),
                heavy_atom_count=heavy_atoms,
            ),
            None,
        )
    except Exception as exc:
        return None, f"rdkit_exception:{type(exc).__name__}"


# ---------------------------------------------------------------------------
# Drug Curation, Sample Fallback & Deterministic Deduplication
# ---------------------------------------------------------------------------


def _parse_pipe_list(raw: str, *, uppercase: bool = False) -> list[str]:
    """Split a Broad Hub pipe-delimited string into sorted unique trimmed tokens."""
    if not raw:
        return []
    tokens = {
        (part.strip().upper() if uppercase else part.strip())
        for part in raw.split("|")
        if part.strip()
    }
    return sorted(tokens)


def _clean_optional_text(raw: str, *, treat_na_as_none: bool = False) -> str | None:
    """Return a trimmed string or ``None`` if blank (or ``NA`` when configured)."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    if treat_na_as_none and cleaned.upper() == "NA":
        return None
    return cleaned


def _phase_rank(phase: str) -> int:
    """Return deterministic ascending rank for a clinical phase string."""
    return PHASE_RANK_ORDER.get(phase.strip(), 99)


def curate_drugs(
    drug_rows_raw: Sequence[Mapping[str, str]],
    sample_rows_raw: Sequence[Mapping[str, str]],
    *,
    skipped_entries: list[dict[str, Any]],
    require_moa: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Curate Broad Hub drugs with sample fallback, RDKit standardization, and dedup."""
    samples_by_name: dict[str, list[Mapping[str, str]]] = {}
    for sample in sample_rows_raw:
        pert_key = sample.get("pert_iname", "").strip().lower()
        if pert_key:
            samples_by_name.setdefault(pert_key, []).append(sample)

    candidate_core = 0
    candidate_anchors = 0
    passing_candidates: list[_DrugCandidate] = []

    for row in drug_rows_raw:
        raw_name = row.get("pert_iname", "")
        drug_name = raw_name.strip()
        if not drug_name or "\n" in drug_name or "\r" in drug_name:
            skipped_entries.append(
                {
                    "entity_type": "drug",
                    "identifier": repr(raw_name),
                    "reason": "invalid_drug_name",
                }
            )
            continue

        pert_lower = drug_name.lower()
        clinical_phase = row.get("clinical_phase", "").strip()
        is_core = clinical_phase in CORE_CLINICAL_PHASES
        is_anchor = (not is_core) and (pert_lower in BENCHMARK2_ANCHOR_MAP)

        if not is_core and not is_anchor:
            continue

        inclusion_tier = "core_clinical" if is_core else "benchmark_anchor"
        if is_core:
            candidate_core += 1
        else:
            candidate_anchors += 1

        moa = _clean_optional_text(row.get("moa", ""))
        moa_list = _parse_pipe_list(row.get("moa", ""), uppercase=False)
        known_targets = _parse_pipe_list(row.get("target", ""), uppercase=True)
        disease_area = _clean_optional_text(row.get("disease_area", ""))
        indication = _clean_optional_text(row.get("indication", ""))
        benchmark_alias = BENCHMARK2_ANCHOR_MAP.get(pert_lower)
        is_bm2 = pert_lower in BENCHMARK2_K562_DRUG_KEYS
        is_pilot = pert_lower in S1B_PILOT_DRUG_KEYS

        if require_moa and moa is None and not is_bm2:
            skipped_entries.append(
                {
                    "entity_type": "drug",
                    "identifier": drug_name,
                    "reason": "missing_moa",
                    "clinical_phase": clinical_phase,
                    "inclusion_tier": inclusion_tier,
                }
            )
            continue

        samples = samples_by_name.get(pert_lower, [])
        if not samples:
            skipped_entries.append(
                {
                    "entity_type": "drug",
                    "identifier": drug_name,
                    "reason": "no_sample_record",
                    "clinical_phase": clinical_phase,
                    "inclusion_tier": inclusion_tier,
                }
            )
            continue

        sorted_samples = sorted(
            samples,
            key=lambda s: (
                0 if s.get("qc_incompatible", "").strip() == "0" else 1,
                s.get("broad_id", "").strip(),
            ),
        )
        n_qc0_samples = sum(
            1 for s in sorted_samples if s.get("qc_incompatible", "").strip() == "0"
        )

        chosen_mol: StandardizedMolecule | None = None
        chosen_sample: Mapping[str, str] | None = None
        sample_failure_reasons: list[str] = []

        for sample in sorted_samples:
            raw_smiles = sample.get("smiles", "")
            mol, fail_reason = standardize_smiles_rdkit(raw_smiles)
            if mol is not None:
                chosen_mol = mol
                chosen_sample = sample
                break
            sample_failure_reasons.append(fail_reason or "unknown_chemistry_failure")

        if chosen_mol is None or chosen_sample is None:
            primary_reason = (
                sample_failure_reasons[0] if sample_failure_reasons else "no_valid_sample"
            )
            skipped_entries.append(
                {
                    "entity_type": "drug",
                    "identifier": drug_name,
                    "reason": primary_reason,
                    "clinical_phase": clinical_phase,
                    "inclusion_tier": inclusion_tier,
                    "n_samples_tried": len(sorted_samples),
                    "sample_failure_reasons": sample_failure_reasons,
                }
            )
            continue

        perturbation_id = f"drug_{chosen_mol.inchikey}"
        broad_id = chosen_sample.get("broad_id", "").strip()
        pubchem_cid = _clean_optional_text(
            chosen_sample.get("pubchem_cid", ""), treat_na_as_none=True
        )
        qc_incompatible = chosen_sample.get("qc_incompatible", "").strip() != "0"

        passing_candidates.append(
            _DrugCandidate(
                perturbation_id=perturbation_id,
                drug_name=drug_name,
                broad_pert_iname=drug_name,
                benchmark_alias=benchmark_alias,
                smiles_canonical=chosen_mol.smiles_canonical,
                inchikey=chosen_mol.inchikey,
                molecular_weight=chosen_mol.molecular_weight,
                heavy_atom_count=chosen_mol.heavy_atom_count,
                clinical_phase=clinical_phase,
                inclusion_tier=inclusion_tier,
                moa=moa,
                moa_list=moa_list,
                known_targets=known_targets,
                disease_area=disease_area,
                indication=indication,
                broad_id=broad_id,
                pubchem_cid=pubchem_cid,
                qc_incompatible=qc_incompatible,
                is_benchmark2_positive=is_bm2,
                is_s1b_pilot=is_pilot,
                n_qc0_samples=n_qc0_samples,
            )
        )

    # Deterministic deduplication by full 27-char InChIKey.
    by_inchikey: dict[str, list[_DrugCandidate]] = {}
    for cand in passing_candidates:
        by_inchikey.setdefault(cand.inchikey, []).append(cand)

    final_rows: list[dict[str, Any]] = []
    for inchikey in sorted(by_inchikey.keys()):
        group = by_inchikey[inchikey]
        group_sorted = sorted(
            group,
            key=lambda c: (
                0 if (c.is_benchmark2_positive or c.is_s1b_pilot) else 1,
                _phase_rank(c.clinical_phase),
                0 if c.moa is not None else 1,
                0 if len(c.known_targets) > 0 else 1,
                -c.n_qc0_samples,
                c.broad_pert_iname.lower(),
            ),
        )
        winner = group_sorted[0]
        merged_synonyms: set[str] = set()
        is_bm2_merged = winner.is_benchmark2_positive
        is_pilot_merged = winner.is_s1b_pilot
        alias_merged = winner.benchmark_alias

        for loser in group_sorted[1:]:
            if loser.broad_pert_iname != winner.broad_pert_iname:
                merged_synonyms.add(loser.broad_pert_iname)
            is_bm2_merged = is_bm2_merged or loser.is_benchmark2_positive
            is_pilot_merged = is_pilot_merged or loser.is_s1b_pilot
            if alias_merged is None and loser.benchmark_alias is not None:
                alias_merged = loser.benchmark_alias
            skipped_entries.append(
                {
                    "entity_type": "drug",
                    "identifier": loser.broad_pert_iname,
                    "reason": "duplicate_inchikey",
                    "inchikey": inchikey,
                    "kept_perturbation_id": winner.perturbation_id,
                    "kept_drug_name": winner.drug_name,
                }
            )

        final_rows.append(
            {
                "perturbation_id": winner.perturbation_id,
                "drug_name": winner.drug_name,
                "broad_pert_iname": winner.broad_pert_iname,
                "benchmark_alias": alias_merged,
                "smiles_canonical": winner.smiles_canonical,
                "inchikey": winner.inchikey,
                "molecular_weight": winner.molecular_weight,
                "heavy_atom_count": winner.heavy_atom_count,
                "clinical_phase": winner.clinical_phase,
                "inclusion_tier": winner.inclusion_tier,
                "moa": winner.moa,
                "moa_list": winner.moa_list,
                "known_targets": winner.known_targets,
                "disease_area": winner.disease_area,
                "indication": winner.indication,
                "broad_id": winner.broad_id,
                "pubchem_cid": winner.pubchem_cid,
                "qc_incompatible": winner.qc_incompatible,
                "is_benchmark2_positive": is_bm2_merged,
                "is_s1b_pilot": is_pilot_merged,
                "merged_synonyms": sorted(merged_synonyms),
            }
        )

    final_rows.sort(key=lambda r: r["perturbation_id"])

    # Mandatory uniqueness invariant on full 27-char InChIKey perturbation_id.
    unique_ids = {r["perturbation_id"] for r in final_rows}
    if len(unique_ids) != len(final_rows):  # pragma: no cover - defensive invariant
        raise RuntimeError(
            f"Duplicate perturbation_id detected after InChIKey dedup: "
            f"{len(unique_ids)} unique vs {len(final_rows)} rows"
        )

    phase_counts = dict(sorted(Counter(r["clinical_phase"] for r in final_rows).items()))
    stats: dict[str, Any] = {
        "candidate_drugs_total": candidate_core + candidate_anchors,
        "candidate_core_clinical": candidate_core,
        "candidate_benchmark_anchors": candidate_anchors,
        "retained_total": len(final_rows),
        "retained_core_clinical": sum(
            1 for r in final_rows if r["inclusion_tier"] == "core_clinical"
        ),
        "retained_benchmark_anchors": sum(
            1 for r in final_rows if r["inclusion_tier"] == "benchmark_anchor"
        ),
        "retained_with_moa": sum(1 for r in final_rows if r["moa"] is not None),
        "retained_without_moa": sum(1 for r in final_rows if r["moa"] is None),
        "qc_incompatible_retained_count": sum(1 for r in final_rows if r["qc_incompatible"]),
        "clinical_phase_counts": phase_counts,
    }
    return final_rows, stats


# ---------------------------------------------------------------------------
# MoA Class Counting (Exact + Atomic moa_list)
# ---------------------------------------------------------------------------


def _summarize_class_counter(counts: Counter[str]) -> dict[str, Any]:
    """Summarize MoA class counts (>=2 and >=5 classes + compound coverage)."""
    classes_ge_2 = {k: v for k, v in counts.items() if v >= 2}
    classes_ge_5 = {k: v for k, v in counts.items() if v >= 5}
    top_10 = [
        {"moa": moa, "count": count}
        for moa, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]
    return {
        "n_unique_classes": len(counts),
        "classes_ge_2": len(classes_ge_2),
        "classes_ge_5": len(classes_ge_5),
        "top_10_classes": top_10,
    }


def compute_moa_class_stats(drug_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact-``moa`` and atomic-``moa_list`` class counts for core & all curated."""
    cohorts = {
        "core_clinical": [r for r in drug_rows if r["inclusion_tier"] == "core_clinical"],
        "all_curated": list(drug_rows),
    }
    result: dict[str, Any] = {}
    for cohort_name, rows in cohorts.items():
        exact_counter: Counter[str] = Counter()
        atomic_counter: Counter[str] = Counter()
        for row in rows:
            if row["moa"]:
                exact_counter[str(row["moa"])] += 1
            for atomic_moa in row["moa_list"]:
                atomic_counter[str(atomic_moa)] += 1

        exact_summary = _summarize_class_counter(exact_counter)
        exact_summary["compounds_in_classes_ge_2"] = sum(
            1 for r in rows if r["moa"] and exact_counter[str(r["moa"])] >= 2
        )
        exact_summary["compounds_in_classes_ge_5"] = sum(
            1 for r in rows if r["moa"] and exact_counter[str(r["moa"])] >= 5
        )

        atomic_summary = _summarize_class_counter(atomic_counter)
        atomic_summary["compounds_in_classes_ge_2"] = sum(
            1 for r in rows if any(atomic_counter[str(m)] >= 2 for m in r["moa_list"])
        )
        atomic_summary["compounds_in_classes_ge_5"] = sum(
            1 for r in rows if any(atomic_counter[str(m)] >= 5 for m in r["moa_list"])
        )

        result[cohort_name] = {
            "n_compounds": len(rows),
            "n_compounds_with_moa": sum(1 for r in rows if r["moa"]),
            "exact_moa": exact_summary,
            "atomic_moa_list": atomic_summary,
        }
    return result


# ---------------------------------------------------------------------------
# CRISPR Gene Curation
# ---------------------------------------------------------------------------


def _validate_kg_sentence(
    gene_symbol: str,
    kg_upper_map: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    """Apply exact ``prompt_builder._lookup_kg_sentence`` validation without importing inference."""
    gene_upper = gene_symbol.upper()
    if gene_upper not in kg_upper_map:
        return None, "missing_kg_sentence"
    raw = kg_upper_map[gene_upper]
    if not isinstance(raw, str):
        return None, "invalid_kg_sentence"
    sentence = raw.strip()
    if not sentence or sentence.upper() == gene_upper:
        return None, "invalid_kg_sentence"
    return sentence, None


def curate_crispr_genes(
    *,
    opentargets_targets: Sequence[Mapping[str, Any]],
    retained_drugs: Sequence[Mapping[str, Any]],
    kg_sentences: Mapping[str, Any],
    k562_controls: ControlsDataset,
    tahoe_controls: ControlsDataset,
    skipped_entries: list[dict[str, Any]],
    cosmic_genes: set[str] | None = None,
    min_k562_mean_expr: float = 0.10,
    min_k562_expressed_frac: float = 0.20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Curate K562-expressed CRISPRi target genes verified against ``kg_sentences.json``."""
    alignment = build_gene_alignment_map(k562_controls.genes, tahoe_controls.genes)
    shared_set = set(alignment.shared_genes)
    k562_stats_map = compute_gene_basal_stats(k562_controls).as_dict()
    tahoe_stats_map = compute_gene_basal_stats(tahoe_controls).as_dict()
    kg_upper_map = {str(k).strip().upper(): v for k, v in kg_sentences.items()}

    # Count target appearances across retained core_clinical drugs.
    broad_target_counts: Counter[str] = Counter()
    for drug in retained_drugs:
        if drug["inclusion_tier"] != "core_clinical":
            continue
        for target_gene in set(drug["known_targets"]):
            gene_norm = str(target_gene).strip().upper()
            if gene_norm:
                broad_target_counts[gene_norm] += 1

    ot_info: dict[str, tuple[str | None, float]] = {}
    candidate_sources: dict[str, set[str]] = {}

    for entry in opentargets_targets:
        gene = str(entry["gene_symbol"]).strip().upper()
        if not gene:
            continue
        ensembl = entry.get("ensembl_id")
        score = float(entry["score"])
        prev = ot_info.get(gene)
        if prev is None or score > prev[1]:
            ot_info[gene] = (str(ensembl) if ensembl else None, score)
        candidate_sources.setdefault(gene, set()).add("opentargets_cancer")

    for gene, count in broad_target_counts.items():
        if count >= 2:
            candidate_sources.setdefault(gene, set()).add("broad_clinical_targets")

    for gene in BENCHMARK2_K562_CRISPR_GENES:
        candidate_sources.setdefault(gene, set()).add("benchmark2_positive")

    if cosmic_genes:
        for gene in cosmic_genes:
            gene_norm = gene.strip().upper()
            if gene_norm:
                candidate_sources.setdefault(gene_norm, set()).add("cosmic_cgc")

    candidate_by_source: Counter[str] = Counter()
    for srcs in candidate_sources.values():
        for src in srcs:
            candidate_by_source[src] += 1

    retained_rows: list[dict[str, Any]] = []
    retained_by_source: Counter[str] = Counter()

    for gene in sorted(candidate_sources.keys()):
        sources_list = sorted(candidate_sources[gene])
        sentence, kg_err = _validate_kg_sentence(gene, kg_upper_map)
        if kg_err is not None or sentence is None:
            skipped_entries.append(
                {
                    "entity_type": "crispr_gene",
                    "identifier": gene,
                    "reason": kg_err or "invalid_kg_sentence",
                    "sources": sources_list,
                }
            )
            continue

        k562_stat = k562_stats_map.get(gene)
        tahoe_stat = tahoe_stats_map.get(gene)
        if k562_stat is None:
            skipped_entries.append(
                {
                    "entity_type": "crispr_gene",
                    "identifier": gene,
                    "reason": "not_in_k562_controls",
                    "sources": sources_list,
                }
            )
            continue

        if gene not in shared_set or tahoe_stat is None:
            skipped_entries.append(
                {
                    "entity_type": "crispr_gene",
                    "identifier": gene,
                    "reason": "not_in_shared_18127",
                    "sources": sources_list,
                    "k562_mean_expr": round(k562_stat["mean_expr"], 6),
                    "k562_expressed_frac": round(k562_stat["expressed_frac"], 6),
                }
            )
            continue

        if (
            k562_stat["mean_expr"] < min_k562_mean_expr
            or k562_stat["expressed_frac"] < min_k562_expressed_frac
        ):
            skipped_entries.append(
                {
                    "entity_type": "crispr_gene",
                    "identifier": gene,
                    "reason": "below_k562_expression_threshold",
                    "sources": sources_list,
                    "k562_mean_expr": round(k562_stat["mean_expr"], 6),
                    "k562_expressed_frac": round(k562_stat["expressed_frac"], 6),
                    "tahoe_mean_expr": round(tahoe_stat["mean_expr"], 6),
                    "tahoe_expressed_frac": round(tahoe_stat["expressed_frac"], 6),
                }
            )
            continue

        ot_entry = ot_info.get(gene)
        ensembl_id = ot_entry[0] if ot_entry is not None else None
        ot_score = ot_entry[1] if ot_entry is not None else None

        for src in sources_list:
            retained_by_source[src] += 1

        retained_rows.append(
            {
                "perturbation_id": f"crispr_{gene}",
                "gene_symbol": gene,
                "ensembl_id": ensembl_id,
                "sources": sources_list,
                "opentargets_cancer_score": ot_score,
                "broad_drug_count": int(broad_target_counts.get(gene, 0)),
                "in_kg_sentences": True,
                "in_shared_18127": True,
                "k562_mean_expr": float(np.float32(k562_stat["mean_expr"])),
                "k562_expressed_frac": float(np.float32(k562_stat["expressed_frac"])),
                "tahoe_mean_expr": float(np.float32(tahoe_stat["mean_expr"])),
                "tahoe_expressed_frac": float(np.float32(tahoe_stat["expressed_frac"])),
                "is_benchmark2_positive": gene in BENCHMARK2_K562_CRISPR_SET,
                "kg_sentence_sha256": hashlib.sha256(sentence.encode("utf-8")).hexdigest(),
            }
        )

    retained_rows.sort(key=lambda r: r["gene_symbol"])

    stats: dict[str, Any] = {
        "candidates_total": len(candidate_sources),
        "candidates_by_source": dict(sorted(candidate_by_source.items())),
        "retained_total": len(retained_rows),
        "retained_by_source": dict(sorted(retained_by_source.items())),
    }
    return retained_rows, stats


# ---------------------------------------------------------------------------
# Positive Control Audit, Alignment Verification & S2B Cost Projection
# ---------------------------------------------------------------------------


def audit_positive_controls(
    drug_rows: Sequence[Mapping[str, Any]],
    crispr_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify 100% survival of Benchmark 2, EGFR smoke, and S1B pilot positive controls."""
    drug_lookup: dict[str, Mapping[str, Any]] = {}
    for row in drug_rows:
        drug_lookup[str(row["broad_pert_iname"]).strip().lower()] = row
        if row.get("benchmark_alias"):
            drug_lookup[str(row["benchmark_alias"]).strip().lower()] = row
        for syn in row.get("merged_synonyms", []):
            drug_lookup[str(syn).strip().lower()] = row

    def _check_drug_panel(panel: Mapping[str, str]) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        missing: list[str] = []
        for display_name, broad_key in panel.items():
            matched = drug_lookup.get(broad_key.lower()) or drug_lookup.get(display_name.lower())
            if matched is None:
                missing.append(display_name)
            else:
                entries.append(
                    {
                        "name": display_name,
                        "matched_drug_name": matched["drug_name"],
                        "benchmark_alias": matched["benchmark_alias"],
                        "perturbation_id": matched["perturbation_id"],
                        "inchikey": matched["inchikey"],
                        "clinical_phase": matched["clinical_phase"],
                        "inclusion_tier": matched["inclusion_tier"],
                        "moa": matched["moa"],
                        "qc_incompatible": matched["qc_incompatible"],
                    }
                )
        return {
            "n_expected": len(panel),
            "n_found": len(entries),
            "all_survived": len(missing) == 0,
            "missing": missing,
            "entries": entries,
        }

    crispr_lookup: dict[str, Mapping[str, Any]] = {
        str(row["gene_symbol"]).upper(): row for row in crispr_rows
    }
    crispr_entries: list[dict[str, Any]] = []
    crispr_missing: list[str] = []
    for gene in BENCHMARK2_K562_CRISPR_GENES:
        matched_gene = crispr_lookup.get(gene)
        if matched_gene is None:
            crispr_missing.append(gene)
        else:
            crispr_entries.append(
                {
                    "gene_symbol": matched_gene["gene_symbol"],
                    "perturbation_id": matched_gene["perturbation_id"],
                    "k562_mean_expr": round(float(matched_gene["k562_mean_expr"]), 6),
                    "k562_expressed_frac": round(float(matched_gene["k562_expressed_frac"]), 6),
                    "tahoe_mean_expr": round(float(matched_gene["tahoe_mean_expr"]), 6),
                    "sources": matched_gene["sources"],
                }
            )

    bm2_drugs = _check_drug_panel(BENCHMARK2_K562_DRUGS)
    egfr_drugs = _check_drug_panel(TAHOE_EGFR_SMOKE_DRUGS)
    pilot_drugs = _check_drug_panel(S1B_PILOT_DRUGS)
    bm2_crispr = {
        "n_expected": len(BENCHMARK2_K562_CRISPR_GENES),
        "n_found": len(crispr_entries),
        "all_survived": len(crispr_missing) == 0,
        "missing": crispr_missing,
        "entries": crispr_entries,
    }

    return {
        "benchmark2_k562_drugs": bm2_drugs,
        "tahoe_solid_egfr_smoke_drugs": egfr_drugs,
        "s1b_pilot_drugs": pilot_drugs,
        "benchmark2_k562_crispr_genes": bm2_crispr,
        "all_positive_controls_survived": (
            bm2_drugs["all_survived"]
            and egfr_drugs["all_survived"]
            and pilot_drugs["all_survived"]
            and bm2_crispr["all_survived"]
        ),
    }


def verify_controls_alignment(
    k562_controls: ControlsDataset,
    tahoe_controls: ControlsDataset,
    *,
    top_k: int = 1000,
) -> dict[str, Any]:
    """Run batch K562->Tahoe renormalization and verify 100% Source: ordinal invariance."""
    alignment = build_gene_alignment_map(k562_controls.genes, tahoe_controls.genes)
    renorm = renormalize_k562_to_tahoe(
        k562_controls.expression_matrix,
        k562_controls.genes,
        tahoe_controls.genes,
        alignment=alignment,
    )
    n_passed, n_checked = verify_batch_source_ordinal_invariance(
        k562_controls.expression_matrix,
        k562_controls.genes,
        renorm,
        tahoe_controls.genes,
        top_k=top_k,
        alignment=alignment,
    )

    shared_umi = np.expm1(
        k562_controls.expression_matrix[:, alignment.src_indices].astype(np.float64)
    ).sum(axis=1)
    retained_pct = (shared_umi / k562_controls.umi_sums) * 100.0
    renorm_umi = np.expm1(renorm.astype(np.float64)).sum(axis=1)

    return {
        "tahoe_gene_count": tahoe_controls.n_genes,
        "k562_gene_count": k562_controls.n_genes,
        "shared_gene_count": alignment.n_shared,
        "target_umi": TAHOE_TARGET_UMI,
        "top_k_verified": top_k,
        "n_cells_checked": n_checked,
        "n_cells_passed": n_passed,
        "all_passed": n_passed == n_checked,
        "umi_mass_retained_pct_min": float(retained_pct.min()),
        "umi_mass_retained_pct_mean": float(retained_pct.mean()),
        "umi_mass_retained_pct_max": float(retained_pct.max()),
        "renorm_umi_sum_min": float(renorm_umi.min()),
        "renorm_umi_sum_max": float(renorm_umi.max()),
    }


def _resolve_s1b_throughput(s1b_benchmark_file: Path | None) -> tuple[float, str | None]:
    """Read S1B effective throughput when present, defaulting to 837.33 tok/s."""
    if s1b_benchmark_file is not None and s1b_benchmark_file.exists():
        try:
            payload = json.loads(s1b_benchmark_file.read_text(encoding="utf-8"))
            val = payload["gate3"]["gate2_3_runtime_summary"]["effective_tokens_per_s"]
            if isinstance(val, (int, float)) and math.isfinite(val) and val > 0.0:
                return round(float(val), 2), s1b_benchmark_file.as_posix()
        except Exception:
            pass
    return S2B_DEFAULT_THROUGHPUT_TOK_PER_S, None


def compute_s2b_gpu_projection(
    drug_rows: Sequence[Mapping[str, Any]],
    crispr_rows: Sequence[Mapping[str, Any]],
    *,
    throughput_tok_per_s: float = S2B_DEFAULT_THROUGHPUT_TOK_PER_S,
    s1b_source_file: str | None = None,
) -> dict[str, Any]:
    """Project S2B Modal GPU token volume, hours, and USD cost across 3 cohorts × n_repeats."""
    n_crispr = len(crispr_rows)

    cohorts: dict[str, list[Mapping[str, Any]]] = {
        "all_curated": list(drug_rows),
        "with_moa_only": [
            r for r in drug_rows if (r["moa"] is not None) or bool(r["is_benchmark2_positive"])
        ],
        "launched_only_plus_anchors": [
            r
            for r in drug_rows
            if (r["clinical_phase"] == "Launched") or bool(r["is_benchmark2_positive"])
        ],
    }

    mean_tahoe_native = S2B_MEAN_TOKENS_CAPPED_4096["tahoe_native"]
    mean_tahoe_renorm = S2B_MEAN_TOKENS_CAPPED_4096["tahoe_renorm"]
    mean_k562_crispr = S2B_MEAN_TOKENS_CAPPED_4096["k562_crispr"]

    cohort_projections: dict[str, Any] = {}
    for cohort_name, cohort_drugs in cohorts.items():
        n_drugs = len(cohort_drugs)
        total_perturbations = 2 * n_drugs + n_crispr
        per_repeat: dict[str, Any] = {}
        for n_repeats in (5, 3):
            total_generations = n_repeats * total_perturbations
            est_tokens = float(
                n_repeats
                * (
                    n_drugs * mean_tahoe_native
                    + n_drugs * mean_tahoe_renorm
                    + n_crispr * mean_k562_crispr
                )
            )
            est_gpu_hours = est_tokens / throughput_tok_per_s / 3600.0
            est_cost_usd = est_gpu_hours * S2B_GPU_HOURLY_USD
            per_repeat[f"n_repeats_{n_repeats}"] = {
                "n_repeats": n_repeats,
                "total_generations": total_generations,
                "estimated_tokens": round(est_tokens, 1),
                "estimated_gpu_hours": round(est_gpu_hours, 4),
                "estimated_cost_usd": round(est_cost_usd, 2),
                "fits_30_usd_starter_credit": est_cost_usd <= S2B_STARTER_CREDIT_USD,
            }
        cohort_projections[cohort_name] = {
            "n_drugs": n_drugs,
            "n_crispr": n_crispr,
            "total_perturbations": total_perturbations,
            "projections": per_repeat,
        }

    return {
        "assumptions": {
            "engine": S2B_ENGINE,
            "throughput_tok_per_sec": throughput_tok_per_s,
            "s1b_benchmark_file": s1b_source_file,
            "max_new_tokens": S2B_MAX_NEW_TOKENS,
            "gpu": S2B_GPU_NAME,
            "gpu_hourly_usd": S2B_GPU_HOURLY_USD,
            "starter_credit_usd": S2B_STARTER_CREDIT_USD,
            "mean_tokens_capped_4096": dict(S2B_MEAN_TOKENS_CAPPED_4096),
            "mean_tokens_capped_4096_provenance": (
                "Measured directly from S1B .cache/s1b/gate2_3_results.jsonl (240 tasks capped at "
                "max_new_tokens=4096: tahoe_native n=20, tahoe_renorm n=104, k562_crispr n=26)."
            ),
            "overhead_note": (
                "Steady-state decode cost at 837.33 tok/s (batch 32) excludes Modal container "
                "cold-start and vLLM weight-load overhead (~146 s ≈ $0.08 per worker); cohorts "
                "within <$1 of the $30 Starter credit should budget worker startup margin."
            ),
        },
        "cohorts": cohort_projections,
    }


# ---------------------------------------------------------------------------
# Deterministic Artifact Writers & End-to-End Orchestration
# ---------------------------------------------------------------------------


def write_parquet_deterministic(
    rows: Sequence[Mapping[str, Any]],
    schema: pa.Schema,
    output_path: Path,
) -> None:
    """Write a ZSTD-compressed Parquet file deterministically via PyArrow."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict[str, list[Any]] = {col.name: [] for col in schema}
    for row in rows:
        for col in schema:
            columns[col.name].append(row[col.name])
    table = pa.Table.from_pydict(columns, schema=schema)
    pq.write_table(table, output_path, compression="zstd", store_schema=True)


def write_skipped_jsonl_deterministic(
    skipped_entries: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Sort and write ``skipped_entries.jsonl`` deterministically with LF endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_entries = sorted(
        skipped_entries,
        key=lambda e: (
            str(e.get("entity_type", "")),
            str(e.get("reason", "")),
            str(e.get("identifier", "")),
        ),
    )
    lines = [
        json.dumps(entry, sort_keys=True, ensure_ascii=False)
        for entry in sorted_entries
    ]
    content = ("\n".join(lines) + "\n") if lines else ""
    output_path.write_text(content, encoding="utf-8", newline="\n")


def run_curation_pipeline(
    *,
    broad_drugs_file: Path | None = None,
    broad_samples_file: Path | None = None,
    opentargets_file: Path | None = None,
    controls_file: Path | None = None,
    kg_sentences_file: Path | None = None,
    cosmic_file: Path | None = None,
    cache_dir: Path = Path(".cache/s2a"),
    output_dir: Path = Path(".cache/catalogs/v0.1"),
    summary_output: Path = Path("benchmarks/s2a_gate4_catalog_summary.json"),
    s1b_benchmark_file: Path | None = Path("benchmarks/s1b_gates_1_2_3.json"),
    require_moa: bool = False,
    min_k562_mean_expr: float = 0.10,
    min_k562_expressed_frac: float = 0.20,
    offline: bool = False,
    alignment_top_k: int = 1000,
    expected_tahoe_umi: float | None = None,
    expected_k562_umi: float | None = None,
) -> dict[str, Any]:
    """Execute the full Gate 4 deterministic catalog curation pipeline."""
    drugs_tsv = (
        broad_drugs_file
        if broad_drugs_file is not None
        else _require_or_download_url(
            BROAD_DRUGS_URL,
            cache_dir / f"repurposing_drugs_{BROAD_HUB_VERSION}.txt",
            offline=offline,
            label="Broad Hub drugs TSV",
        )
    )
    if not drugs_tsv.exists():
        raise FileNotFoundError(f"Broad Hub drugs file not found: {drugs_tsv}")

    samples_tsv = (
        broad_samples_file
        if broad_samples_file is not None
        else _require_or_download_url(
            BROAD_SAMPLES_URL,
            cache_dir / f"repurposing_samples_{BROAD_HUB_VERSION}.txt",
            offline=offline,
            label="Broad Hub samples TSV",
        )
    )
    if not samples_tsv.exists():
        raise FileNotFoundError(f"Broad Hub samples file not found: {samples_tsv}")

    ot_cache = (
        opentargets_file
        if opentargets_file is not None
        else cache_dir / f"opentargets_cancer_targets_{OPENTARGETS_DISEASE_ID}.json"
    )
    opentargets_version, opentargets_targets = fetch_or_load_opentargets(
        ot_cache,
        offline=offline,
    )

    resolved_controls = _resolve_hf_asset(
        controls_file, "controls_sample.json", offline=offline
    )
    resolved_kg = _resolve_hf_asset(
        kg_sentences_file, "kg_sentences.json", offline=offline
    )

    k562_controls = load_controls_sample(
        resolved_controls, "k562", expected_umi=expected_k562_umi
    )
    tahoe_controls = load_controls_sample(
        resolved_controls, "tahoe", expected_umi=expected_tahoe_umi
    )
    kg_sentences: dict[str, Any] = json.loads(resolved_kg.read_text(encoding="utf-8"))
    cosmic_genes = load_cosmic_genes(cosmic_file) if cosmic_file is not None else None

    skipped_entries: list[dict[str, Any]] = []
    broad_drug_rows, malformed_drug_rows = parse_broad_tsv(
        drugs_tsv, entity_type="broad_drug_row", skipped_entries=skipped_entries
    )
    broad_sample_rows, malformed_sample_rows = parse_broad_tsv(
        samples_tsv, entity_type="broad_sample_row", skipped_entries=skipped_entries
    )

    curated_drugs, drug_stats = curate_drugs(
        broad_drug_rows,
        broad_sample_rows,
        skipped_entries=skipped_entries,
        require_moa=require_moa,
    )
    curated_crispr, crispr_stats = curate_crispr_genes(
        opentargets_targets=opentargets_targets,
        retained_drugs=curated_drugs,
        kg_sentences=kg_sentences,
        k562_controls=k562_controls,
        tahoe_controls=tahoe_controls,
        skipped_entries=skipped_entries,
        cosmic_genes=cosmic_genes,
        min_k562_mean_expr=min_k562_mean_expr,
        min_k562_expressed_frac=min_k562_expressed_frac,
    )

    drugs_parquet_path = output_dir / "catalog_drugs_v0.1.parquet"
    crispr_parquet_path = output_dir / "catalog_crispr_v0.1.parquet"
    skipped_jsonl_path = output_dir / "skipped_entries.jsonl"

    write_parquet_deterministic(curated_drugs, DRUGS_PARQUET_SCHEMA, drugs_parquet_path)
    write_parquet_deterministic(curated_crispr, CRISPR_PARQUET_SCHEMA, crispr_parquet_path)
    write_skipped_jsonl_deterministic(skipped_entries, skipped_jsonl_path)

    drug_skip_reasons = dict(
        sorted(
            Counter(
                e["reason"] for e in skipped_entries if e.get("entity_type") == "drug"
            ).items()
        )
    )
    crispr_skip_reasons = dict(
        sorted(
            Counter(
                e["reason"] for e in skipped_entries if e.get("entity_type") == "crispr_gene"
            ).items()
        )
    )
    all_skip_reasons = dict(
        sorted(
            Counter(
                f"{e.get('entity_type')}:{e.get('reason')}" for e in skipped_entries
            ).items()
        )
    )

    drug_stats["broad_drugs_rows_parsed"] = len(broad_drug_rows)
    drug_stats["broad_samples_rows_parsed"] = len(broad_sample_rows)
    drug_stats["broad_malformed_drug_rows_skipped"] = malformed_drug_rows
    drug_stats["broad_malformed_sample_rows_skipped"] = malformed_sample_rows
    drug_stats["broad_malformed_rows_skipped"] = malformed_drug_rows + malformed_sample_rows
    drug_stats["skipped_by_reason"] = drug_skip_reasons

    crispr_stats["skipped_by_reason"] = crispr_skip_reasons

    moa_stats = compute_moa_class_stats(curated_drugs)
    positive_audit = audit_positive_controls(curated_drugs, curated_crispr)
    alignment_verif = verify_controls_alignment(
        k562_controls, tahoe_controls, top_k=alignment_top_k
    )
    throughput_tok_s, s1b_src = _resolve_s1b_throughput(s1b_benchmark_file)
    s2b_projection = compute_s2b_gpu_projection(
        curated_drugs,
        curated_crispr,
        throughput_tok_per_s=throughput_tok_s,
        s1b_source_file=s1b_src,
    )

    summary: dict[str, Any] = {
        "provenance": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "broad_hub_version": BROAD_HUB_VERSION,
            "opentargets_disease_id": OPENTARGETS_DISEASE_ID,
            "opentargets_version": opentargets_version,
            "drug_name_policy": DRUG_NAME_POLICY,
            "chemical_filter_policy": {
                "desalter": "rdMolStandardize.LargestFragmentChooser(preferOrganic=True)",
                "require_carbon": True,
                "allowed_elements": sorted(ALLOWED_ORGANIC_ELEMENTS),
                "min_mw": MIN_MOLECULAR_WEIGHT,
                "max_mw": MAX_MOLECULAR_WEIGHT,
                "min_heavy_atoms": MIN_HEAVY_ATOMS,
                "perturbation_id_format": "drug_{full_27char_inchikey}",
                "core_clinical_phases": sorted(CORE_CLINICAL_PHASES),
                "benchmark_anchor_map": dict(BENCHMARK2_ANCHOR_MAP),
            },
            "crispr_expression_threshold": {
                "min_k562_mean_expr": min_k562_mean_expr,
                "min_k562_expressed_frac": min_k562_expressed_frac,
            },
            "cosmic_file_supplied": cosmic_file is not None,
            "require_moa": require_moa,
            "offline": offline,
            "rdkit_version": _get_rdkit_version(),
            "pyarrow_version": pa.__version__,
        },
        "artifacts": {
            "catalog_drugs_v0.1.parquet": {
                "path": str(drugs_parquet_path.as_posix()),
                "sha256": compute_file_sha256(drugs_parquet_path),
                "size_bytes": drugs_parquet_path.stat().st_size,
                "row_count": len(curated_drugs),
            },
            "catalog_crispr_v0.1.parquet": {
                "path": str(crispr_parquet_path.as_posix()),
                "sha256": compute_file_sha256(crispr_parquet_path),
                "size_bytes": crispr_parquet_path.stat().st_size,
                "row_count": len(curated_crispr),
            },
            "skipped_entries.jsonl": {
                "path": str(skipped_jsonl_path.as_posix()),
                "sha256": compute_file_sha256(skipped_jsonl_path),
                "size_bytes": skipped_jsonl_path.stat().st_size,
                "row_count": len(skipped_entries),
            },
        },
        "drug_curation_stats": drug_stats,
        "moa_class_stats": moa_stats,
        "crispr_curation_stats": crispr_stats,
        "skipped_summary_all": all_skip_reasons,
        "positive_control_audit": positive_audit,
        "alignment_verification": alignment_verif,
        "s2b_gpu_projection": s2b_projection,
    }

    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``scripts/curate_catalogs.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Curate deterministic PhenoCel v0.1 drug (Broad Hub + RDKit) and "
            "CRISPR (OpenTargets/Broad/COSMIC ∩ kg_sentences ∩ K562) catalogs."
        )
    )
    parser.add_argument("--broad-drugs-file", type=Path, default=None)
    parser.add_argument("--broad-samples-file", type=Path, default=None)
    parser.add_argument("--opentargets-file", type=Path, default=None)
    parser.add_argument("--controls-file", type=Path, default=None)
    parser.add_argument("--kg-sentences-file", type=Path, default=None)
    parser.add_argument("--cosmic-file", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/s2a"))
    parser.add_argument("--output-dir", type=Path, default=Path(".cache/catalogs/v0.1"))
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("benchmarks/s2a_gate4_catalog_summary.json"),
    )
    parser.add_argument(
        "--s1b-benchmark-file",
        type=Path,
        default=Path("benchmarks/s1b_gates_1_2_3.json"),
    )
    parser.add_argument("--require-moa", action="store_true", default=False)
    parser.add_argument("--min-k562-mean-expr", type=float, default=0.10)
    parser.add_argument("--min-k562-expressed-frac", type=float, default=0.20)
    parser.add_argument("--offline", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Gate 4 catalog curation."""
    args = build_arg_parser().parse_args(argv)
    summary = run_curation_pipeline(
        broad_drugs_file=args.broad_drugs_file,
        broad_samples_file=args.broad_samples_file,
        opentargets_file=args.opentargets_file,
        controls_file=args.controls_file,
        kg_sentences_file=args.kg_sentences_file,
        cosmic_file=args.cosmic_file,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        summary_output=args.summary_output,
        s1b_benchmark_file=args.s1b_benchmark_file,
        require_moa=args.require_moa,
        min_k562_mean_expr=args.min_k562_mean_expr,
        min_k562_expressed_frac=args.min_k562_expressed_frac,
        offline=args.offline,
    )
    drugs_art = summary["artifacts"]["catalog_drugs_v0.1.parquet"]
    crispr_art = summary["artifacts"]["catalog_crispr_v0.1.parquet"]
    skipped_art = summary["artifacts"]["skipped_entries.jsonl"]
    align = summary["alignment_verification"]
    pos = summary["positive_control_audit"]

    print(
        f"[S2A Gate 4] Curated {drugs_art['row_count']} drugs "
        f"(sha256={drugs_art['sha256'][:12]}...) and "
        f"{crispr_art['row_count']} CRISPR genes "
        f"(sha256={crispr_art['sha256'][:12]}...); "
        f"audited {skipped_art['row_count']} skipped entries."
    )
    print(
        f"[S2A Gate 4] Alignment ordinal invariance: "
        f"{align['n_cells_passed']}/{align['n_cells_checked']} K562 cells passed "
        f"({align['shared_gene_count']} shared genes)."
    )
    print(
        f"[S2A Gate 4] Positive controls 100% survived: "
        f"{pos['all_positive_controls_survived']}"
    )
    print(f"[S2A Gate 4] Summary written to {args.summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
