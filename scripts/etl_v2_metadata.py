"""Commercial-safe metadata enrichment, RDKit scaffold clustering, and viability ETL (v0.2).

3-source ``commercial_safe`` drug metadata hierarchy (ZERO Broad Hub 20200324, ZERO Parse
10M PBMC, ZERO STATE, ZERO ChEMBL SQLite/bulk dumps, ZERO AlphaFold Kinome):

1. Primary upstream atlas metadata:
   - Tahoe-100M ``drug_metadata.parquet`` (``CC0-1.0``)
   - EmeraldBay ``drug_metadata.parquet`` (``CC-BY-4.0``)
2. Authoritative FDA approval status:
   - FDA Orange Book ``products.txt`` ZIP (US Public Domain)
3. Secondary structured pharmacology enrichment:
   - Open Targets Platform GraphQL v4 (``CC0-1.0``, ``apiVersion 26.9.0`` / ``dataVersion 26.09``)
     using verified ``Drug`` fields (``maximumClinicalStage``, ``synonyms { label source }``,
     ``mechanismsOfAction``).

Broad Institute DepMap PRISM 24Q2 Guardrail (April 2, 2026 Terms of Use):
   - Default (``include_prism_24q2=False``): strictly ``commercial_safe``. Tahoe viability
     uses ONLY ``EmeraldBay 5d`` (``CC-BY-4.0``, 11/379 matched drugs); unmatched drugs
     remain strictly ``viability_status="not_measured"`` under the Tara Rule.
   - Opt-in ``include_prism_24q2=True`` MUST be paired with ``allow_non_commercial=True``
     (otherwise raises ``PermissionError``) and AUTOMATICALLY downgrades
     ``license_tier = "academic_nc"`` with explicit Broad Institute DepMap April 2, 2026
     non-commercial attribution.

Zero-heavy-dep top-level contract:
   Only Python stdlib, ``numpy``, ``pyarrow``, ``httpx``, and lightweight ``phenocel``
   schema/ID/pack types are imported at top level. ``rdkit`` is strictly lazy via
   ``_import_rdkit()``.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
import re
import time
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import httpx
import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from phenocel.ids.bridge import IdBridge, get_default_id_bridge
from phenocel.packs.types import PackPerturbationInput, ViabilityRowInput
from phenocel.schemas import LicenseTier

# ---------------------------------------------------------------------------
# Pinned Sources, Guardrail Constants, and Salt Normalization Vocabulary
# ---------------------------------------------------------------------------

DEFAULT_METADATA_CACHE_DIR: Final[Path] = Path(".cache/v2_s3/metadata")

FDA_ORANGE_BOOK_URL: Final[str] = "https://www.fda.gov/media/76860/download?attachment"
FDA_ORANGE_BOOK_CACHE_FILENAME: Final[str] = "fda_orange_book.zip"

OPEN_TARGETS_GRAPHQL_URL: Final[str] = "https://api.platform.opentargets.org/api/v4/graphql"
OPEN_TARGETS_CACHE_FILENAME: Final[str] = "open_targets_drugs_v26_09.json"

PRISM_NC_LICENSE_STRING: Final[str] = (
    "Broad Institute DepMap Terms of Use "
    "(Last Revised April 2, 2026 — Non-Commercial Research Only)"
)
PRISM_NC_ATTRIBUTION: Final[str] = (
    "DepMap PRISM Repurposing Public 24Q2 (Figshare DOI 10.6084/m9.figshare.25917643.v1; "
    "governed by Broad Institute DepMap Terms of Use, Last Revised April 2, 2026 — "
    "non-commercial academic research only)"
)

PROHIBITED_SOURCE_TOKENS: Final[tuple[str, ...]] = (
    "broad_hub",
    "broad_repurposing",
    "parse_10m",
    "parse_pbmc",
    "parse-de-rhaister",
    "parse",
    "state_model",
    "arc_state",
    "state",
    "chembl_dump",
    "chembl_sqlite",
    "alphafold_kinome",
)

PRISM_SOURCE_TOKENS: Final[tuple[str, ...]] = (
    "depmap_prism",
    "prism_24q2",
    "repurposing_public_24q2",
)

_SALT_WORDS: Final[frozenset[str]] = frozenset(
    {
        "hydrochloride",
        "dihydrochloride",
        "trihydrochloride",
        "monohydrochloride",
        "hcl",
        "ditosylate",
        "tosylate",
        "mesylate",
        "dimesylate",
        "methanesulfonate",
        "maleate",
        "dimaleate",
        "fumarate",
        "hemifumarate",
        "tartrate",
        "bitartrate",
        "citrate",
        "succinate",
        "sulfate",
        "hemisulfate",
        "disulfate",
        "phosphate",
        "diphosphate",
        "sodium",
        "disodium",
        "monosodium",
        "potassium",
        "calcium",
        "magnesium",
        "acetate",
        "diacetate",
        "benzoate",
        "bromide",
        "hydrobromide",
        "chloride",
        "besylate",
        "besilate",
        "malate",
        "oxalate",
        "hydrate",
        "monohydrate",
        "dihydrate",
        "trihydrate",
        "hemihydrate",
        "sesquihydrate",
        "anhydrous",
        "triflate",
        "trifluoroacetate",
        "tromethamine",
        "pamoate",
        "propionate",
        "valerate",
        "palmitate",
        "stearate",
        "nitrate",
        "lactate",
        "gluconate",
        "esylate",
        "isethionate",
        "xinafoate",
        "embonate",
        "meglumine",
        "saccharate",
        "formate",
        "salicylate",
        "sodiate",
        "ethanolate",
        "solvate",
        "dimethanesulfonate",
        "dimethyl",
        "sulfoxide",
        "dmso",
    }
)

_OT_STAGE_LABELS: Final[dict[str, str]] = {
    "APPROVAL": "Approved",
    "PHASE_4": "Phase 4",
    "PHASE_3": "Phase 3",
    "PHASE_2_3": "Phase 2/3",
    "PHASE_2": "Phase 2",
    "PHASE_1_2": "Phase 1/2",
    "PHASE_1": "Phase 1",
    "EARLY_PHASE_1": "Early Phase 1",
    "PRECLINICAL": "Preclinical",
    "IND": "IND",
}

_NON_ALNUM_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
_PAREN_TRAIL_RE: Final[re.Pattern[str]] = re.compile(r"\s*\([^)]*\)\s*")
_TARGET_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[,;|/]+")
_SOURCE_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9_]+")


# ---------------------------------------------------------------------------
# Lazy Optional RDKit Loader
# ---------------------------------------------------------------------------


def _import_rdkit() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Lazily import RDKit modules only when computing chemical structures/scaffolds."""
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import inchi, rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for canonical SMILES, InChIKey, and Murcko scaffold clustering. "
            'Run via: uv run --no-sync --with "rdkit>=2024.3" ...'
        ) from exc
    RDLogger.DisableLog("rdApp.*")
    return Chem, DataStructs, inchi, rdFingerprintGenerator, MurckoScaffold, rdMolStandardize


# ---------------------------------------------------------------------------
# Strict LF JSON Helper
# ---------------------------------------------------------------------------


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json_obj(obj.tolist())
    return obj


def write_json_lf(path: Path, payload: Any) -> None:
    """Atomically write strict UTF-8 LF-only JSON (rejecting NaN/Inf)."""
    clean = _sanitize_json_obj(payload)
    text = json.dumps(clean, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Drug Name Normalization & Target Symbol Canonicalization
# ---------------------------------------------------------------------------


def normalize_drug_name(name: str) -> str:
    """Normalize a drug name to canonical lowercase whitespace-collapsed form."""
    cleaned = str(name or "").strip().lower()
    if not cleaned:
        return ""
    return _NON_ALNUM_RE.sub(" ", cleaned).strip()


def strip_drug_salts(name: str) -> str:
    """Normalize a drug name and strip common pharmaceutical salt/hydrate suffixes."""
    no_paren = _PAREN_TRAIL_RE.sub(" ", str(name or "")).strip()
    norm = normalize_drug_name(no_paren)
    if not norm:
        return ""
    tokens = norm.split()
    kept = [tok for tok in tokens if tok not in _SALT_WORDS]
    return " ".join(kept) if kept else norm


def normalize_target_symbols(
    raw_targets: Sequence[str] | str | None,
    *,
    bridge: IdBridge | None = None,
) -> tuple[str, ...]:
    """Parse and canonicalize known target gene symbols via offline ``IdBridge``."""
    if raw_targets is None:
        return ()
    tokens: list[str] = []
    if isinstance(raw_targets, str):
        raw_items = [raw_targets]
    else:
        raw_items = [str(x) for x in raw_targets if x is not None]

    for item in raw_items:
        for piece in _TARGET_SPLIT_RE.split(item):
            cleaned = piece.strip()
            if not cleaned or cleaned.lower() in ("none", "nan", "null", "unclear", "n/a", "-"):
                continue
            tokens.append(cleaned)

    if not tokens:
        return ()

    active_bridge = bridge or get_default_id_bridge()
    entries, _report = active_bridge.resolve_many(
        tokens,
        namespace="symbol",
        ambiguity_policy="prefer_protein_coding",
    )
    resolved: list[str] = []
    seen: set[str] = set()
    for raw_tok, entry in zip(tokens, entries, strict=True):
        sym = entry.hgnc_symbol if entry.hgnc_symbol is not None else raw_tok.upper()
        if sym and sym not in seen:
            seen.add(sym)
            resolved.append(sym)
    return tuple(resolved)


def _clean_optional_text(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "null", "unclear", "n/a", "unknown"):
        return None
    return s


# ---------------------------------------------------------------------------
# Source 2: FDA Orange Book (US Public Domain)
# ---------------------------------------------------------------------------


def parse_fda_orange_book_text(products_txt: str) -> dict[str, dict[str, Any]]:
    """Parse tilde-delimited FDA Orange Book ``products.txt`` into normalized ingredient lookup.

    Handles multi-ingredient products separated by ``;`` and records both exact normalized
    and salt-stripped keys alongside product types (``RX``, ``OTC``, ``DISCN``).
    """
    lines = [ln for ln in products_txt.splitlines() if ln.strip()]
    if not lines:
        return {}
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter="~")
    lookup: dict[str, dict[str, Any]] = {}

    for row in reader:
        raw_ing = str(row.get("Ingredient") or "").strip()
        if not raw_ing:
            continue
        prod_type = str(row.get("Type") or "").strip().upper() or "UNKNOWN"
        parts = [p.strip() for p in raw_ing.split(";") if p.strip()]
        keys: set[str] = set()
        # Include full ingredient string and each individual component (exact + salt-stripped)
        for candidate in [raw_ing, *parts]:
            norm = normalize_drug_name(candidate)
            if norm:
                keys.add(norm)
            stripped = strip_drug_salts(candidate)
            if stripped:
                keys.add(stripped)

        for key in keys:
            rec = lookup.setdefault(
                key,
                {
                    "ingredient_norm": key,
                    "types": set(),
                    "is_multi_ingredient_only": True,
                    "sample_ingredients": set(),
                },
            )
            rec["types"].add(prod_type)
            if len(parts) == 1:
                rec["is_multi_ingredient_only"] = False
            if len(rec["sample_ingredients"]) < 5:
                rec["sample_ingredients"].add(raw_ing)

    return {
        k: {
            "ingredient_norm": v["ingredient_norm"],
            "types": sorted(v["types"]),
            "is_multi_ingredient_only": bool(v["is_multi_ingredient_only"]),
            "sample_ingredients": sorted(v["sample_ingredients"]),
        }
        for k, v in lookup.items()
    }


def parse_fda_orange_book_zip(zip_path: Path) -> dict[str, dict[str, Any]]:
    """Extract and parse ``products.txt`` from a local FDA Orange Book ZIP archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        prod_names = [n for n in zf.namelist() if Path(n).name.lower() == "products.txt"]
        if not prod_names:
            raise ValueError(f"FDA Orange Book ZIP at {zip_path} does not contain products.txt")
        raw_text = zf.read(prod_names[0]).decode("utf-8", errors="replace")
    return parse_fda_orange_book_text(raw_text)


def fetch_or_load_fda_orange_book(
    cache_dir: Path = DEFAULT_METADATA_CACHE_DIR,
    *,
    offline: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch (or load cached) FDA Orange Book ZIP and parse normalized active ingredients."""
    zip_path = cache_dir / FDA_ORANGE_BOOK_CACHE_FILENAME
    if not zip_path.is_file() or zip_path.stat().st_size == 0:
        if offline:
            raise FileNotFoundError(
                f"Offline mode active and FDA Orange Book ZIP missing: {zip_path}"
            )
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = zip_path.with_suffix(".zip.tmp")
        with httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True) as client:
            for attempt in range(4):
                try:
                    resp = client.get(
                        FDA_ORANGE_BOOK_URL,
                        headers={"User-Agent": "PhenoCel-ETL/0.2 (Apache-2.0)"},
                    )
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}", request=resp.request, response=resp
                        )
                    resp.raise_for_status()
                    tmp.write_bytes(resp.content)
                    tmp.replace(zip_path)
                    break
                except Exception:
                    tmp.unlink(missing_ok=True)
                    if attempt == 3:
                        raise
                    time.sleep(2.0 ** (attempt + 1))
    return parse_fda_orange_book_zip(zip_path)


def match_fda_orange_book(
    drug_name: str,
    ob_lookup: Mapping[str, Mapping[str, Any]],
) -> bool:
    """Return True iff ``drug_name`` matches an active ingredient in the FDA Orange Book."""
    norm = normalize_drug_name(drug_name)
    if norm and norm in ob_lookup:
        return True
    stripped = strip_drug_salts(drug_name)
    return bool(stripped and stripped in ob_lookup)


# ---------------------------------------------------------------------------
# Source 3: Open Targets Platform GraphQL v4 (CC0-1.0, v26.09)
# ---------------------------------------------------------------------------

_OT_DRUG_FIELDS_FRAGMENT: Final[str] = """
  id
  name
  maximumClinicalStage
  drugType
  synonyms { label source }
  mechanismsOfAction {
    rows {
      mechanismOfAction
      actionType
      targets { approvedSymbol }
    }
  }
"""


def parse_open_targets_drug_object(drug_obj: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a single Open Targets 26.09 ``Drug`` GraphQL object into a compact record."""
    ot_id = _clean_optional_text(drug_obj.get("id"))
    name = _clean_optional_text(drug_obj.get("name")) or ""
    raw_stage = _clean_optional_text(drug_obj.get("maximumClinicalStage"))
    stage = raw_stage.upper() if raw_stage else None
    drug_type = _clean_optional_text(drug_obj.get("drugType"))

    synonyms: list[str] = []
    seen_syn: set[str] = set()
    for syn_item in drug_obj.get("synonyms") or ():
        if isinstance(syn_item, Mapping):
            lbl = _clean_optional_text(syn_item.get("label"))
        else:
            lbl = _clean_optional_text(syn_item)
        if lbl and lbl.lower() not in seen_syn:
            seen_syn.add(lbl.lower())
            synonyms.append(lbl)

    moa_list: list[str] = []
    target_syms: list[str] = []
    seen_moa: set[str] = set()
    seen_tgt: set[str] = set()
    moa_block = drug_obj.get("mechanismsOfAction") or {}
    for row in moa_block.get("rows") or ():
        if not isinstance(row, Mapping):
            continue
        m_txt = _clean_optional_text(row.get("mechanismOfAction"))
        if m_txt and m_txt.lower() not in seen_moa:
            seen_moa.add(m_txt.lower())
            moa_list.append(m_txt)
        for tgt in row.get("targets") or ():
            if isinstance(tgt, Mapping):
                sym = _clean_optional_text(tgt.get("approvedSymbol"))
                if sym and sym.upper() not in seen_tgt:
                    seen_tgt.add(sym.upper())
                    target_syms.append(sym.upper())

    return {
        "id": ot_id,
        "name": name,
        "maximumClinicalStage": stage,
        "drugType": drug_type,
        "synonyms": synonyms,
        "mechanisms_of_action": moa_list,
        "target_symbols": target_syms,
    }


def match_open_targets_candidates(
    query_name: str,
    hits: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Select the safest matching Open Targets ``Drug`` candidate, avoiding collisions.

    Priority cascade:
    1. Exact normalized ``Drug.name`` match.
    2. Salt-stripped ``Drug.name`` match.
    3. Exact normalized ``Drug.synonyms[].label`` match.
    4. Salt-stripped ``Drug.synonyms[].label`` match (requiring length >= 4 to prevent
       short-code collisions).
    """
    q_norm = normalize_drug_name(query_name)
    q_strip = strip_drug_salts(query_name)
    if not q_norm:
        return None

    parsed_candidates: list[dict[str, Any]] = []
    for hit in hits:
        obj = hit.get("object") if isinstance(hit.get("object"), Mapping) else hit
        if not isinstance(obj, Mapping) or not obj.get("name"):
            continue
        parsed_candidates.append(parse_open_targets_drug_object(obj))

    if not parsed_candidates:
        return None

    # 1. Exact normalized Drug.name
    for cand in parsed_candidates:
        if normalize_drug_name(cand["name"]) == q_norm:
            return cand

    # 2. Salt-stripped Drug.name
    if q_strip:
        for cand in parsed_candidates:
            if strip_drug_salts(cand["name"]) == q_strip:
                return cand

    # 3. Exact normalized synonym label
    for cand in parsed_candidates:
        for syn in cand["synonyms"]:
            if normalize_drug_name(syn) == q_norm:
                return cand

    # 4. Salt-stripped synonym label (guarded against short ambiguous tokens)
    if len(q_strip) >= 4:
        for cand in parsed_candidates:
            for syn in cand["synonyms"]:
                if strip_drug_salts(syn) == q_strip:
                    return cand

    return None


def _build_ot_batch_query(batch_size: int) -> str:
    var_decls = ", ".join(f"$q{i}: String!" for i in range(batch_size))
    aliases = []
    for i in range(batch_size):
        aliases.append(
            f'  q{i}: search(queryString: $q{i}, entityNames: ["drug"], '
            f"page: {{index: 0, size: 5}}) {{"
            f"    hits {{ id name object {{ ... on Drug {{ {_OT_DRUG_FIELDS_FRAGMENT} }} }} }}"
            f"  }}"
        )
    body = "\n".join(aliases)
    return (
        f"query BatchDrugs({var_decls}) {{\n"
        f"  meta {{ apiVersion {{ x y z }} dataVersion {{ year month }} }}\n"
        f"{body}\n"
        f"}}"
    )


def fetch_or_load_open_targets_drugs(
    drug_names: Sequence[str],
    cache_dir: Path = DEFAULT_METADATA_CACHE_DIR,
    *,
    offline: bool = False,
    batch_size: int = 10,
) -> dict[str, Any]:
    """Query Open Targets Platform GraphQL v4 (``v26.09``) with deterministic disk cache.

    Returns a dict ``{"meta": ..., "drugs": {normalized_query_name: matched_record | None}}``.
    """
    cache_path = cache_dir / OPEN_TARGETS_CACHE_FILENAME
    cached: dict[str, Any] = {"meta": {}, "drugs": {}}
    if cache_path.is_file():
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("drugs"), dict):
            cached = loaded

    drugs_map: dict[str, Any] = cached.setdefault("drugs", {})
    unique_queries: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for raw_name in drug_names:
        norm = normalize_drug_name(raw_name)
        if not norm or norm in seen_q:
            continue
        seen_q.add(norm)
        if norm not in drugs_map:
            unique_queries.append((norm, raw_name.strip()))

    if not unique_queries:
        return cached

    if offline:
        # In offline mode, return cached entries gracefully; uncached entries resolve as None.
        return cached

    with httpx.Client(timeout=httpx.Timeout(30.0, read=90.0), follow_redirects=True) as client:
        for start in range(0, len(unique_queries), max(1, int(batch_size))):
            chunk = unique_queries[start : start + max(1, int(batch_size))]
            query_str = _build_ot_batch_query(len(chunk))
            variables = {
                f"q{i}": strip_drug_salts(raw_nm) or raw_nm
                for i, (_norm, raw_nm) in enumerate(chunk)
            }
            payload: dict[str, Any] | None = None
            for attempt in range(4):
                try:
                    resp = client.post(
                        OPEN_TARGETS_GRAPHQL_URL,
                        json={"query": query_str, "variables": variables},
                    )
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}", request=resp.request, response=resp
                        )
                    resp.raise_for_status()
                    payload = resp.json()
                    if payload.get("errors"):
                        raise RuntimeError(f"Open Targets GraphQL errors: {payload['errors'][:2]}")
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(min(20.0, 2.0 ** (attempt + 1)))

            assert payload is not None
            data = payload.get("data") or {}
            if data.get("meta") and not cached.get("meta"):
                cached["meta"] = {
                    "apiVersion": data["meta"].get("apiVersion"),
                    "dataVersion": data["meta"].get("dataVersion"),
                    "fetched_at_utc": datetime.now(UTC).isoformat(),
                    "license": "CC0-1.0",
                }
            for i, (norm_key, raw_nm) in enumerate(chunk):
                hits = (data.get(f"q{i}") or {}).get("hits") or []
                matched = match_open_targets_candidates(raw_nm, hits)
                drugs_map[norm_key] = matched

    write_json_lf(cache_path, cached)
    return cached


# ---------------------------------------------------------------------------
# Offline RDKit Canonical SMILES, InChIKey-27, Murcko Scaffold & Clustering
# ---------------------------------------------------------------------------


def compute_rdkit_chemistry(
    name_to_smiles: Mapping[str, str | None],
    *,
    tanimoto_threshold: float = 0.40,
    allow_missing_rdkit: bool = False,
) -> dict[str, dict[str, str | None]]:
    """Compute canonical isomeric SMILES, InChIKey-27, Murcko scaffold, and cluster IDs.

    Connected-component clustering merges molecules that either share an identical
    non-empty Bemis-Murcko scaffold SMILES OR have ECFP4 (Morgan r=2, 2048-bit)
    Tanimoto similarity >= ``tanimoto_threshold`` (default ``0.40``). Cluster IDs
    (``SC_0001``, ``SC_0002``, ...) are assigned deterministically. Note that
    ``smiles_canonical`` preserves the input salt form as a canonical isomeric
    SMILES, whereas ``inchikey``, ``inchikey14``, ``murcko_scaffold``, and
    ``scaffold_cluster_id`` are derived from the desalted ``LargestFragmentChooser``
    organic parent so identical active ingredients cluster and cross-reference cleanly.
    """
    keys_sorted = sorted(name_to_smiles.keys())
    empty_out: dict[str, dict[str, str | None]] = {
        k: {
            "smiles_canonical": _clean_optional_text(name_to_smiles[k]),
            "inchikey": None,
            "inchikey14": None,
            "murcko_scaffold": None,
            "scaffold_cluster_id": None,
        }
        for k in keys_sorted
    }
    if not any(_clean_optional_text(name_to_smiles[k]) for k in keys_sorted):
        return empty_out

    try:
        Chem, DataStructs, inchi, rdFingerprintGenerator, MurckoScaffold, rdMolStandardize = (
            _import_rdkit()
        )
    except ImportError:
        if allow_missing_rdkit:
            return empty_out
        raise

    lfc = rdMolStandardize.LargestFragmentChooser()
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    out: dict[str, dict[str, str | None]] = {}
    valid_keys: list[str] = []
    fps: list[Any] = []
    scaffolds: list[str | None] = []

    for k in keys_sorted:
        raw_smi = _clean_optional_text(name_to_smiles[k])
        if raw_smi is None:
            out[k] = {
                "smiles_canonical": None,
                "inchikey": None,
                "inchikey14": None,
                "murcko_scaffold": None,
                "scaffold_cluster_id": None,
            }
            continue
        mol = Chem.MolFromSmiles(raw_smi)
        if mol is None:
            out[k] = {
                "smiles_canonical": None,
                "inchikey": None,
                "inchikey14": None,
                "murcko_scaffold": None,
                "scaffold_cluster_id": None,
            }
            continue

        smi_canon = str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        try:
            parent = lfc.choose(mol)
            if parent is None or parent.GetNumAtoms() == 0:
                parent = mol
        except Exception:
            parent = mol

        try:
            ik = str(inchi.MolToInchiKey(parent) or "").strip() or None
        except Exception:
            ik = None
        ik14 = ik[:14] if ik and len(ik) >= 14 else None

        murcko_smi: str | None = None
        try:
            scaf_mol = MurckoScaffold.GetScaffoldForMol(parent)
            if (
                scaf_mol is not None
                and scaf_mol.GetNumAtoms() > 0
                and scaf_mol.GetRingInfo().NumRings() > 0
            ):
                s_str = str(Chem.MolToSmiles(scaf_mol, canonical=True, isomericSmiles=False))
                murcko_smi = s_str if s_str else None
        except Exception:
            murcko_smi = None

        fp = morgan_gen.GetFingerprint(parent)
        out[k] = {
            "smiles_canonical": smi_canon,
            "inchikey": ik,
            "inchikey14": ik14,
            "murcko_scaffold": murcko_smi,
            "scaffold_cluster_id": None,
        }
        valid_keys.append(k)
        fps.append(fp)
        scaffolds.append(murcko_smi)

    n_valid = len(valid_keys)
    if n_valid == 0:
        return out

    # Deterministic union-find over canonical ordering of valid molecules
    parent_uf = list(range(n_valid))

    def _find(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent_uf[rb] = ra
            else:
                parent_uf[ra] = rb

    # 1. Exact Murcko scaffold merges
    scaf_first: dict[str, int] = {}
    for idx, scaf in enumerate(scaffolds):
        if scaf is not None:
            prev = scaf_first.get(scaf)
            if prev is None:
                scaf_first[scaf] = idx
            else:
                _union(prev, idx)

    # 2. ECFP4 Tanimoto >= threshold merges (BulkTanimotoSimilarity in C++)
    thresh = float(tanimoto_threshold)
    for i in range(n_valid - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        for offset, sim in enumerate(sims):
            if float(sim) >= thresh:
                _union(i, i + 1 + offset)

    # Assign deterministic cluster IDs ordered by canonical representative sort key
    comps: dict[int, list[int]] = {}
    for idx in range(n_valid):
        comps.setdefault(_find(idx), []).append(idx)

    def _comp_sort_key(members: list[int]) -> tuple[str, str, str]:
        best_keys = [
            (
                out[valid_keys[m]]["murcko_scaffold"] or "~",
                out[valid_keys[m]]["inchikey"] or "~",
                valid_keys[m],
            )
            for m in members
        ]
        return min(best_keys)

    ordered_comps = sorted(comps.values(), key=_comp_sort_key)
    for cluster_num, members in enumerate(ordered_comps, start=1):
        cid = f"SC_{cluster_num:04d}"
        for m in members:
            out[valid_keys[m]]["scaffold_cluster_id"] = cid

    return out


# ---------------------------------------------------------------------------
# Clinical Phase Reconciliation & Enriched Drug Record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EnrichedDrugMetadata:
    """Per-compound commercial-safe enriched metadata record."""

    raw_name: str
    normalized_name: str
    smiles_canonical: str | None
    inchikey: str | None
    inchikey14: str | None
    murcko_scaffold: str | None
    scaffold_cluster_id: str | None
    moa: str | None
    clinical_phase: str | None
    known_targets: tuple[str, ...]
    metadata_source: str
    fda_orange_book_approved: bool
    open_targets_id: str | None
    open_targets_stage: str | None


def reconcile_clinical_phase(
    *,
    fda_approved: bool,
    ot_stage: str | None,
    upstream_approved: bool,
    upstream_trials: bool,
) -> str | None:
    """Reconcile clinical approval/trial phase across FDA Orange Book, Open Targets, and atlas."""
    if fda_approved:
        return "FDA Approved (Orange Book)"
    if ot_stage:
        mapped = _OT_STAGE_LABELS.get(ot_stage.upper())
        if mapped:
            return mapped
    if upstream_approved:
        return "Approved"
    if upstream_trials:
        return "Clinical Trials"
    return "Preclinical"


def enrich_drug_table(
    primary_rows: Sequence[Mapping[str, Any]],
    *,
    primary_source_tag: str,
    cache_dir: Path = DEFAULT_METADATA_CACHE_DIR,
    offline: bool = False,
    fda_lookup: Mapping[str, Mapping[str, Any]] | None = None,
    open_targets_cache: Mapping[str, Any] | None = None,
    bridge: IdBridge | None = None,
    allow_missing_rdkit: bool = False,
) -> dict[str, EnrichedDrugMetadata]:
    """Enrich Tahoe or EmeraldBay drug rows via the 3-source ``commercial_safe`` hierarchy."""
    active_bridge = bridge or get_default_id_bridge()
    drug_names = [str(r.get("drug") or "").strip() for r in primary_rows if r.get("drug")]

    ob_map = (
        fda_lookup
        if fda_lookup is not None
        else fetch_or_load_fda_orange_book(cache_dir, offline=offline)
    )
    ot_data = (
        open_targets_cache
        if open_targets_cache is not None
        else fetch_or_load_open_targets_drugs(drug_names, cache_dir, offline=offline)
    )
    ot_drugs: Mapping[str, Any] = ot_data.get("drugs") or {}

    name_to_smiles: dict[str, str | None] = {}
    for row in primary_rows:
        dname = str(row.get("drug") or "").strip()
        if not dname:
            continue
        smi = _clean_optional_text(row.get("canonical_smiles") or row.get("canonical-smiles"))
        name_to_smiles[dname] = smi

    chem_map = compute_rdkit_chemistry(name_to_smiles, allow_missing_rdkit=allow_missing_rdkit)

    enriched: dict[str, EnrichedDrugMetadata] = {}
    for row in primary_rows:
        dname = str(row.get("drug") or "").strip()
        if not dname:
            continue
        norm = normalize_drug_name(dname)
        sources = [primary_source_tag]

        fda_ok = match_fda_orange_book(dname, ob_map)
        if fda_ok:
            sources.append("fda_orange_book")

        ot_rec = ot_drugs.get(norm)
        if isinstance(ot_rec, Mapping) and ot_rec.get("id"):
            sources.append("open_targets")
            ot_id = str(ot_rec.get("id"))
            ot_stage = _clean_optional_text(ot_rec.get("maximumClinicalStage"))
            ot_moas = [str(m) for m in (ot_rec.get("mechanisms_of_action") or ()) if m]
            ot_targets = [str(t) for t in (ot_rec.get("target_symbols") or ()) if t]
        else:
            ot_id = None
            ot_stage = None
            ot_moas = []
            ot_targets = []

        # MoA: prefer primary moa-fine, then moa-broad, then backfill from Open Targets ONLY
        primary_moa = _clean_optional_text(row.get("moa-fine")) or _clean_optional_text(
            row.get("moa-broad")
        )
        if primary_moa is not None:
            moa = primary_moa
        elif ot_moas:
            moa = "; ".join(ot_moas[:3])
        else:
            moa = None

        # Known targets: union primary targets + Open Targets approvedSymbols via IdBridge
        raw_primary_targets = _clean_optional_text(row.get("targets"))
        raw_t_list: list[str] = []
        if raw_primary_targets:
            raw_t_list.append(raw_primary_targets)
        raw_t_list.extend(ot_targets)
        known_targets = normalize_target_symbols(raw_t_list, bridge=active_bridge)

        up_approved = (
            str(row.get("human-approved") or row.get("human-use") or "").strip().lower() == "yes"
        )
        up_trials = str(row.get("clinical-trials") or "").strip().lower() == "yes"
        clinical_phase = reconcile_clinical_phase(
            fda_approved=fda_ok,
            ot_stage=ot_stage,
            upstream_approved=up_approved,
            upstream_trials=up_trials,
        )

        chem = chem_map.get(dname, {})
        enriched[dname] = EnrichedDrugMetadata(
            raw_name=dname,
            normalized_name=norm,
            smiles_canonical=chem.get("smiles_canonical"),
            inchikey=chem.get("inchikey"),
            inchikey14=chem.get("inchikey14"),
            murcko_scaffold=chem.get("murcko_scaffold"),
            scaffold_cluster_id=chem.get("scaffold_cluster_id"),
            moa=moa,
            clinical_phase=clinical_phase,
            known_targets=known_targets,
            metadata_source="+".join(sources),
            fda_orange_book_approved=fda_ok,
            open_targets_id=ot_id,
            open_targets_stage=ot_stage,
        )

    return enriched


# ---------------------------------------------------------------------------
# Viability Layer (Tail-CVaR x Bulk-Sparing) + PRISM 24Q2 Legal Guardrail
# ---------------------------------------------------------------------------


def compute_viability_metrics(
    line_values: NDArray[np.float64],
    *,
    min_lines: int = 10,
    is_prism: bool = True,
) -> dict[str, Any]:
    """Compute Tara-compliant ``pan_toxicity``, ``driver_selectivity``, and class.

    Exact frozen V2-Gate-F Tail-CVaR x Bulk-Sparing formulation:
    both PRISM 24Q2 (log2FC vs DMSO, ``0 = control``) and EmeraldBay 5d (``growth_rate``)
    use negative values for reduced viability / cell kill.
    """
    vals = np.asarray(line_values, dtype=np.float64)
    fin = vals[np.isfinite(vals)]
    n_lines = int(fin.size)
    if n_lines < int(min_lines):
        return {
            "viability_status": "not_measured",
            "n_lines_measured": n_lines,
            "q50": None,
            "cvar_05": None,
            "cvar_02": None,
            "pan_toxicity": None,
            "driver_selectivity": None,
            "viability_class": "not_measured",
        }

    s = np.sort(fin)
    q50 = float(np.median(s))
    k05 = max(3, int(math.ceil(0.05 * n_lines)))
    k02 = max(3, int(math.ceil(0.02 * n_lines)))
    cvar05 = float(np.mean(s[:k05]))
    cvar02 = float(np.mean(s[:k02]))

    pan_tox = max(0.0, -q50)
    if is_prism:
        delta_tail = max(0.0, q50 - cvar05, 0.85 * (q50 - cvar02))
        psi_spare = math.exp(-pan_tox)
        driver_sel = delta_tail * psi_spare
        if pan_tox >= 1.5:
            vclass = "pan_cytotoxic"
        elif driver_sel >= 1.0:
            vclass = "driver_selective"
        else:
            vclass = "non_toxic_or_cytostatic"
    else:
        delta_tail = max(0.0, q50 - cvar05)
        psi_spare = math.exp(-pan_tox)
        driver_sel = delta_tail * psi_spare
        if pan_tox >= 1.0:
            vclass = "pan_cytotoxic"
        elif driver_sel >= 0.40:
            vclass = "driver_selective"
        else:
            vclass = "non_toxic_or_cytostatic"

    return {
        "viability_status": "measured",
        "n_lines_measured": n_lines,
        "q50": q50,
        "cvar_05": cvar05,
        "cvar_02": cvar02,
        "pan_toxicity": pan_tox,
        "driver_selectivity": driver_sel,
        "viability_class": vclass,
    }


def resolve_prism_license_policy(
    *,
    include_prism_24q2: bool,
    allow_non_commercial: bool,
    base_license_tier: LicenseTier = "commercial_safe",
    base_upstream_license: str = "CC0-1.0",
    base_attribution: str = "",
) -> tuple[LicenseTier, str, str]:
    """Enforce the blocking Broad Institute April 2, 2026 PRISM 24Q2 license guardrail.

    - ``include_prism_24q2=False``: returns the unmodified ``commercial_safe`` policy.
    - ``include_prism_24q2=True`` without ``allow_non_commercial=True``: raises
      ``PermissionError`` immediately.
    - ``include_prism_24q2=True`` with ``allow_non_commercial=True``: forces
      ``license_tier = "academic_nc"`` and appends the April 2, 2026 Broad Institute
      DepMap non-commercial terms to ``upstream_license`` and ``attribution``.
    """
    if not include_prism_24q2:
        return base_license_tier, base_upstream_license, base_attribution

    if not allow_non_commercial:
        raise PermissionError(
            "BLOCKED: --include-prism-24q2 requires explicit --allow-non-commercial. "
            "Broad Institute DepMap Terms of Use (Last Revised April 2, 2026) restrict "
            "DepMap/PRISM 24Q2 data to non-commercial research only, so PRISM 24Q2 CANNOT "
            "be included in a commercial_safe pack."
        )

    nc_license = (
        f"{base_upstream_license} + {PRISM_NC_LICENSE_STRING}"
        if base_upstream_license.strip()
        else PRISM_NC_LICENSE_STRING
    )
    nc_attribution = (
        f"{base_attribution}; {PRISM_NC_ATTRIBUTION}"
        if base_attribution.strip()
        else PRISM_NC_ATTRIBUTION
    )
    return "academic_nc", nc_license, nc_attribution


def parse_condition_tuples(raw_condition: str) -> list[tuple[str, float]]:
    """Parse Tahoe/EmeraldBay condition string ``\"[('Drug', 0.5, 'uM'), ...]\"``."""
    s = str(raw_condition or "").strip()
    if not s:
        return []
    try:
        parsed = ast.literal_eval(s)
    except Exception:
        return []
    if not isinstance(parsed, (list, tuple)):
        return []
    out: list[tuple[str, float]] = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        drug = str(item[0]).strip()
        try:
            conc = float(item[1])
        except (TypeError, ValueError):
            continue
        if drug and math.isfinite(conc):
            out.append((drug, conc))
    return out


def is_dmso_condition(raw_condition: str) -> bool:
    """Return True if condition string represents a DMSO control (``DMSO_T0`` / ``DMSO_TF``)."""
    tuples = parse_condition_tuples(raw_condition)
    if not tuples:
        return "dmso" in str(raw_condition or "").lower()
    return all(d.upper() in ("DMSO", "DMSO_TF", "DMSO_T0") for d, _c in tuples)


def _select_nearest_dose_metric(
    dose_map: Mapping[float, Mapping[str, Any]],
    target_dose_um: float | None,
) -> Mapping[str, Any] | None:
    """Select single-concentration EmeraldBay metric closest in log10-dose to ``target_dose_um``.

    Never pools inactive nanomolar doses with active micromolar doses (avoids diluting
    ``pan_toxicity`` and inflating ``driver_selectivity``). When ``target_dose_um`` is
    omitted, selects the concentration closest to the standard ``1.0 uM`` screening scale.
    """
    measured_doses = [
        (float(d), m)
        for d, m in dose_map.items()
        if math.isfinite(float(d))
        and float(d) > 0.0
        and m.get("viability_status") == "measured"
    ]
    if not measured_doses:
        return None
    ref = (
        float(target_dose_um)
        if target_dose_um is not None
        and math.isfinite(float(target_dose_um))
        and float(target_dose_um) > 0.0
        else 1.0
    )
    measured_doses.sort(key=lambda item: (abs(math.log10(item[0] / ref)), -item[0]))
    return measured_doses[0][1]


def load_emeraldbay_viability_tables(
    summary_stats_path: Path,
    *,
    drug_name_to_ik14: Mapping[str, str | None] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute EmeraldBay 5d viability metrics per condition, single drug (by dose), & InChIKey-14.

    Avoids cross-concentration pooling: per-drug entries retain ``by_dose`` maps so callers
    can match each query concentration to its nearest EmeraldBay single-agent concentration.
    """
    rows = pq.read_table(summary_stats_path).to_pylist()
    by_cond_vals: dict[str, list[float]] = {}
    by_single_drug_dose_vals: dict[str, dict[float, list[float]]] = {}

    for row in rows:
        cond_str = str(row.get("condition") or "").strip()
        if not cond_str or is_dmso_condition(cond_str):
            continue
        gr = row.get("growth_rate")
        if gr is None or not math.isfinite(float(gr)):
            continue
        gr_f = float(gr)
        by_cond_vals.setdefault(cond_str, []).append(gr_f)
        parsed = parse_condition_tuples(cond_str)
        if len(parsed) == 1:
            conc = float(parsed[0][1])
            dnorm = normalize_drug_name(parsed[0][0])
            dstrip = strip_drug_salts(parsed[0][0])
            if dnorm and math.isfinite(conc) and conc > 0.0:
                by_single_drug_dose_vals.setdefault(dnorm, {}).setdefault(conc, []).append(gr_f)
            if dstrip and dstrip != dnorm and math.isfinite(conc) and conc > 0.0:
                by_single_drug_dose_vals.setdefault(dstrip, {}).setdefault(conc, []).append(gr_f)

    by_condition: dict[str, dict[str, Any]] = {}
    for cond_str, vals in by_cond_vals.items():
        by_condition[cond_str] = compute_viability_metrics(
            np.asarray(vals, dtype=np.float64),
            min_lines=10,
            is_prism=False,
        )

    by_drug_name: dict[str, dict[str, Any]] = {}
    by_ik14: dict[str, dict[str, Any]] = {}
    norm_ik14: dict[str, str] = {}
    if drug_name_to_ik14:
        for raw_d, ik14 in drug_name_to_ik14.items():
            if ik14:
                norm_ik14[normalize_drug_name(raw_d)] = ik14
                norm_ik14[strip_drug_salts(raw_d)] = ik14

    for dkey, dose_vals in by_single_drug_dose_vals.items():
        dose_metrics: dict[float, dict[str, Any]] = {
            conc: compute_viability_metrics(
                np.asarray(vals, dtype=np.float64),
                min_lines=10,
                is_prism=False,
            )
            for conc, vals in sorted(dose_vals.items())
        }
        rep = _select_nearest_dose_metric(dose_metrics, target_dose_um=1.0)
        entry: dict[str, Any] = (
            dict(rep)
            if rep is not None
            else {
                "viability_status": "not_measured",
                "n_lines_measured": 0,
                "pan_toxicity": None,
                "driver_selectivity": None,
                "viability_class": "not_measured",
            }
        )
        entry["by_dose"] = dose_metrics
        by_drug_name[dkey] = entry
        ik14 = norm_ik14.get(dkey)
        if ik14 and ik14 not in by_ik14:
            by_ik14[ik14] = entry

    return by_condition, by_drug_name, by_ik14


def load_prism_24q2_viability_lookup(
    prism_dir: Path,
    *,
    allow_non_commercial: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load DepMap PRISM 24Q2 viability metrics (strictly gated by ``allow_non_commercial``)."""
    if not allow_non_commercial:
        raise PermissionError(
            "Cannot load DepMap PRISM 24Q2 without explicit allow_non_commercial=True "
            "(Broad Institute DepMap Terms of Use, Last Revised April 2, 2026)."
        )
    comp_path = prism_dir / "Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv"
    mat_path = prism_dir / "Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv"

    id_to_name: dict[str, str] = {}
    with comp_path.open("r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            cid = str(row.get("IDs") or "").strip()
            dnm = str(row.get("Drug.Name") or "").strip()
            if cid and dnm:
                id_to_name[cid] = dnm

    by_name: dict[str, dict[str, Any]] = {}
    with mat_path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        _header = next(reader, None)
        for row in reader:
            if not row:
                continue
            cid = row[0].strip()
            dnm = id_to_name.get(cid)
            if not dnm:
                continue
            vals: list[float] = []
            for cell in row[1:]:
                if not cell or cell == "NA":
                    continue
                try:
                    fv = float(cell)
                except ValueError:
                    continue
                if math.isfinite(fv):
                    vals.append(fv)
            vm = compute_viability_metrics(
                np.asarray(vals, dtype=np.float64),
                min_lines=10,
                is_prism=True,
            )
            if vm["viability_status"] == "measured":
                norm = normalize_drug_name(dnm)
                stripped = strip_drug_salts(dnm)
                if norm and norm not in by_name:
                    by_name[norm] = vm
                if stripped and stripped not in by_name:
                    by_name[stripped] = vm
    return by_name


def build_viability_row_from_metric(
    metric: Mapping[str, Any] | None,
    *,
    experimental_source: str,
) -> ViabilityRowInput:
    """Convert a ``compute_viability_metrics`` dict into a Tara-compliant ``ViabilityRowInput``."""
    if not metric or metric.get("viability_status") != "measured":
        return ViabilityRowInput(
            viability_status="not_measured",
            experimental_source=None,
            viability_score=None,
            selectivity_index=None,
        )
    pan_tox = metric.get("pan_toxicity")
    sel_idx = metric.get("driver_selectivity")
    if pan_tox is None or not math.isfinite(float(pan_tox)):
        return ViabilityRowInput(
            viability_status="not_measured",
            experimental_source=None,
            viability_score=None,
            selectivity_index=None,
        )
    return ViabilityRowInput(
        viability_status="measured",
        experimental_source=experimental_source,  # type: ignore[arg-type]
        viability_score=float(pan_tox),
        selectivity_index=None if sel_idx is None else float(sel_idx),
    )


def build_tahoe_viability_rows(
    perturbation_drugs: Sequence[str],
    enriched_tahoe: Mapping[str, EnrichedDrugMetadata],
    *,
    emeraldbay_by_name: Mapping[str, Mapping[str, Any]],
    emeraldbay_by_ik14: Mapping[str, Mapping[str, Any]],
    perturbation_doses: Sequence[float | None] | None = None,
    include_prism_24q2: bool = False,
    allow_non_commercial: bool = False,
    prism_by_name: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[ViabilityRowInput]:
    """Build Tara-pure viability rows for Tahoe perturbations.

    Default (``include_prism_24q2=False``): uses ONLY ``EmeraldBay 5d`` (``CC-BY-4.0``),
    selecting the nearest single-agent EmeraldBay concentration per Tahoe dose (never
    pooling inactive nanomolar doses with micromolar cytotoxic doses); all unmatched
    drugs emit ``ViabilityRowInput(viability_status="not_measured", ...)``.
    """
    if include_prism_24q2 and not allow_non_commercial:
        raise PermissionError(
            "BLOCKED: include_prism_24q2=True requires allow_non_commercial=True."
        )
    if perturbation_doses is not None and len(perturbation_doses) != len(perturbation_drugs):
        raise ValueError(
            f"perturbation_doses length ({len(perturbation_doses)}) != "
            f"perturbation_drugs length ({len(perturbation_drugs)})"
        )

    rows: list[ViabilityRowInput] = []
    for idx, dname in enumerate(perturbation_drugs):
        dose_um = perturbation_doses[idx] if perturbation_doses is not None else None
        norm = normalize_drug_name(dname)
        stripped = strip_drug_salts(dname)
        meta = enriched_tahoe.get(dname)
        ik14 = meta.inchikey14 if meta is not None else None

        eb_entry = (
            (emeraldbay_by_ik14.get(ik14) if ik14 else None)
            or emeraldbay_by_name.get(norm)
            or emeraldbay_by_name.get(stripped)
        )
        eb_metric: Mapping[str, Any] | None = None
        if eb_entry is not None:
            by_dose = eb_entry.get("by_dose")
            if isinstance(by_dose, Mapping) and by_dose:
                eb_metric = _select_nearest_dose_metric(by_dose, target_dose_um=dose_um)
            else:
                eb_metric = eb_entry
        if eb_metric and eb_metric.get("viability_status") == "measured":
            rows.append(
                build_viability_row_from_metric(eb_metric, experimental_source="emeraldbay_5d")
            )
            continue

        if include_prism_24q2 and prism_by_name is not None:
            pr_metric = prism_by_name.get(norm) or prism_by_name.get(stripped)
            if pr_metric and pr_metric.get("viability_status") == "measured":
                rows.append(
                    build_viability_row_from_metric(pr_metric, experimental_source="depmap_prism")
                )
                continue

        rows.append(
            ViabilityRowInput(
                viability_status="not_measured",
                experimental_source=None,
                viability_score=None,
                selectivity_index=None,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Anti-Contamination Validator (3-Tier Licensing Integrity)
# ---------------------------------------------------------------------------


def _extract_source_tokens(text: str) -> set[str]:
    low = str(text or "").lower()
    raw_tokens = {tok for tok in _SOURCE_TOKEN_SPLIT_RE.split(low) if tok}
    return raw_tokens


def assert_commercial_safe_metadata(
    perturbations: Sequence[PackPerturbationInput],
    *,
    license_tier: LicenseTier = "commercial_safe",
    viability_rows: Sequence[ViabilityRowInput] | None = None,
    upstream_license: str = "",
    attribution: str = "",
) -> None:
    """Reject prohibited non-commercial / SA sources in Pack v2 metadata & viability rows.

    Always rejects Broad Hub 20200324, Parse 10M PBMC, STATE, ChEMBL dumps, and AlphaFold
    Kinome in ``commercial_safe`` metadata; additionally rejects ``depmap_prism`` /
    ``prism_24q2`` whenever ``license_tier == "commercial_safe"``.
    """
    violations: list[str] = []

    def _scan_text(label: str, text: str | None) -> None:
        if not text:
            return
        low = text.lower()
        tokens = _extract_source_tokens(low)
        for bad in PROHIBITED_SOURCE_TOKENS:
            if bad in tokens or (len(bad) >= 6 and bad in low):
                violations.append(f"{label} references prohibited source {bad!r} ({text!r})")
        if license_tier == "commercial_safe":
            for pbad in PRISM_SOURCE_TOKENS:
                if pbad in tokens or pbad in low:
                    violations.append(
                        f"{label} references non-commercial PRISM source {pbad!r} in a "
                        f"commercial_safe pack ({text!r})"
                    )

    if license_tier == "commercial_safe":
        _scan_text("upstream_license", upstream_license)
        _scan_text("attribution", attribution)

    for idx, pert in enumerate(perturbations):
        _scan_text(f"perturbations[{idx}].metadata_source", pert.metadata_source)

    if viability_rows is not None and license_tier == "commercial_safe":
        for idx, vrow in enumerate(viability_rows):
            if vrow.experimental_source == "depmap_prism":
                violations.append(
                    f"viability_rows[{idx}] uses experimental_source='depmap_prism' in a "
                    "commercial_safe pack (Broad Institute April 2, 2026 Terms prohibit "
                    "commercial use)"
                )

    if violations:
        sample = "; ".join(violations[:5])
        raise ValueError(
            f"Metadata license contamination check FAILED "
            f"({len(violations)} violation(s)): {sample}"
        )


# ---------------------------------------------------------------------------
# CLI Entrypoint (Pre-fetch / Inspect Commercial-Safe Metadata Cache)
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Fetch and enrich commercial_safe metadata "
            "(FDA Orange Book + Open Targets + RDKit)."
        )
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_METADATA_CACHE_DIR,
        help="Cache directory for FDA Orange Book ZIP and Open Targets JSON.",
    )
    p.add_argument(
        "--tahoe-drug-meta",
        type=Path,
        default=Path(".cache/v2_gates/tahoe_meta/drug_metadata.parquet"),
    )
    p.add_argument(
        "--emeraldbay-drug-meta",
        type=Path,
        default=Path(".cache/v2_s0/f/emeraldbay/drug_metadata.parquet"),
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="Zero network I/O; use cached files only.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    tahoe_rows = (
        pq.read_table(args.tahoe_drug_meta).to_pylist() if args.tahoe_drug_meta.is_file() else []
    )
    eb_rows = (
        pq.read_table(args.emeraldbay_drug_meta).to_pylist()
        if args.emeraldbay_drug_meta.is_file()
        else []
    )

    all_names = [str(r.get("drug") or "").strip() for r in (*tahoe_rows, *eb_rows) if r.get("drug")]
    fda_map = fetch_or_load_fda_orange_book(args.cache_dir, offline=args.offline)
    ot_cache = fetch_or_load_open_targets_drugs(all_names, args.cache_dir, offline=args.offline)

    tahoe_enr = enrich_drug_table(
        tahoe_rows,
        primary_source_tag="tahoe",
        cache_dir=args.cache_dir,
        offline=args.offline,
        fda_lookup=fda_map,
        open_targets_cache=ot_cache,
    )
    eb_enr = enrich_drug_table(
        eb_rows,
        primary_source_tag="emeraldbay",
        cache_dir=args.cache_dir,
        offline=args.offline,
        fda_lookup=fda_map,
        open_targets_cache=ot_cache,
    )
    summary = {
        "fda_orange_book_normalized_keys": len(fda_map),
        "open_targets_meta": ot_cache.get("meta"),
        "tahoe": {
            "n_drugs": len(tahoe_enr),
            "n_fda_approved": sum(1 for v in tahoe_enr.values() if v.fda_orange_book_approved),
            "n_open_targets_matched": sum(1 for v in tahoe_enr.values() if v.open_targets_id),
            "n_with_inchikey": sum(1 for v in tahoe_enr.values() if v.inchikey),
            "n_with_murcko": sum(1 for v in tahoe_enr.values() if v.murcko_scaffold),
            "n_clusters": len(
                {v.scaffold_cluster_id for v in tahoe_enr.values() if v.scaffold_cluster_id}
            ),
        },
        "emeraldbay": {
            "n_drugs": len(eb_enr),
            "n_fda_approved": sum(1 for v in eb_enr.values() if v.fda_orange_book_approved),
            "n_open_targets_matched": sum(1 for v in eb_enr.values() if v.open_targets_id),
            "n_with_inchikey": sum(1 for v in eb_enr.values() if v.inchikey),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
