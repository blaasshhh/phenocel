"""Build the offline commercial-safe HGNC + UniProt human gene ID bridge table.

Upstream sources (100% ``commercial_safe``, zero CC-BY-NC / CC-BY-SA):
- HGNC ``hgnc_complete_set.txt`` (CC0-1.0 Public Domain Dedication)
- UniProt ``pkinfam.txt`` (Creative Commons Attribution CC-BY-4.0)

Usage:
    uv run --no-sync python scripts/build_ids_table.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

HGNC_TSV_URL = (
    "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
)
UNIPROT_PKINFAM_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/complete/docs/pkinfam.txt"
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "src" / "phenocel" / "ids" / "data"
PARQUET_FILENAME = "hgnc_human_ids_v1.parquet"
MANIFEST_FILENAME = "manifest.json"

# PIKK (PI3K-related) catalytic Ser/Thr protein kinases in UniProt pkinfam
# "Atypical: PI3/PI4-kinase family" (explicitly distinguished from lipid PI3Ks
# PIK3CA/B/D/G and PIK3C2A with EC 2.7.1.153).
PIKK_SER_THR_SYMBOLS: frozenset[str] = frozenset({"MTOR", "ATM", "ATR", "PRKDC", "SMG1"})

_HUMAN_UNIPROT_RE = re.compile(r"_HUMAN\s*\(\s*([A-Z0-9-]+)\s*\)")
_RELEASE_RE = re.compile(r"^Release:\s*(.+)$", flags=re.MULTILINE)


def parse_uniprot_pkinfam(text: str) -> tuple[dict[str, list[str]], str]:
    """Parse UniProt ``pkinfam.txt`` into ``{uniprot_accession: [section_names]}``."""
    release_match = _RELEASE_RE.search(text)
    release_str = release_match.group(1).strip() if release_match else "unknown"

    lines = text.splitlines()
    cur_section: str | None = None
    acc_to_sections: dict[str, list[str]] = {}
    for idx, line in enumerate(lines):
        if (
            line.startswith("====")
            and idx + 2 < len(lines)
            and lines[idx + 2].startswith("====")
        ):
            cur_section = lines[idx + 1].strip()
            continue
        if cur_section and "_HUMAN" in line:
            match = _HUMAN_UNIPROT_RE.search(line)
            if match:
                acc = match.group(1).strip().upper()
                secs = acc_to_sections.setdefault(acc, [])
                if cur_section not in secs:
                    secs.append(cur_section)
    return acc_to_sections, release_str


def classify_kinase(
    *,
    hgnc_symbol: str,
    enzyme_ids: list[str],
    pkinfam_sections: list[str],
) -> tuple[str, str | None]:
    """Classify a human gene into ``ser_thr | tyrosine | atypical | non_kinase``.

    Rules (reproducible, strictly derived from CC-BY-4.0 UniProt ``pkinfam.txt``
    and CC0-1.0 HGNC ``enzyme_id``):
    - ``Tyr protein kinase family`` (90 genes) OR ``EC 2.7.10.*`` inside ``Other``
      (``WEE1``, ``WEE2``) -> ``"tyrosine"``.
    - PIKK Ser/Thr protein kinases (``MTOR``, ``ATM``, ``ATR``, ``PRKDC``, ``SMG1``)
      -> ``"ser_thr"`` (preserving verbatim ``uniprot_kinase_group``).
    - Standard eukaryotic Ser/Thr families (``AGC``, ``CAMK``, ``CK1``, ``CMGC``,
      ``NEK``, ``STE``, ``TKL``, ``Other`` excl. ``EC 2.7.10.*``) -> ``"ser_thr"``.
    - Remaining ``Atypical:*`` (lipid ``PIK3*``, ``ADCK*``, ``Alpha-type``, ``FAST``,
      ``PDK/BCKDK``, ``RIO-type``) and ``RGC`` -> ``"atypical"``.
    - Non-kinases -> ``"non_kinase"``.
    """
    if not pkinfam_sections:
        return "non_kinase", None

    group_label = "; ".join(pkinfam_sections)

    if any("Tyr protein kinase family" in sec for sec in pkinfam_sections):
        return "tyrosine", group_label

    # Pure Tyr-specific kinases placed in Manning "Other" (WEE1, WEE2: EC 2.7.10.2 only).
    # Dual-specificity / Ser/Thr kinases with EC 2.7.11.* or explicit Ser/Thr family
    # (e.g. EIF2AK2/PKR, MAP3K11/MLK3) remain classified as "ser_thr".
    has_tyr_ec = any(ec.startswith("2.7.10.") for ec in enzyme_ids)
    has_ser_thr_ec = any(ec.startswith("2.7.11.") for ec in enzyme_ids)
    in_ser_thr_family = any("Ser/Thr" in sec for sec in pkinfam_sections)
    if has_tyr_ec and not has_ser_thr_ec and not in_ser_thr_family:
        return "tyrosine", group_label

    if hgnc_symbol in PIKK_SER_THR_SYMBOLS:
        return "ser_thr", group_label

    if any(
        sec.startswith("Atypical:") or sec.startswith("RGC ")
        for sec in pkinfam_sections
    ):
        return "atypical", group_label

    return "ser_thr", group_label


def _split_pipe(raw: str) -> list[str]:
    return [part.strip() for part in raw.split("|") if part.strip()]


def build_table_from_texts(
    *,
    hgnc_text: str,
    pkinfam_text: str,
    out_dir: Path,
    hgnc_last_modified: str | None = None,
) -> dict[str, Any]:
    """Compile ``hgnc_human_ids_v1.parquet`` and ``manifest.json`` deterministically."""
    acc_to_sections, pkinfam_release = parse_uniprot_pkinfam(pkinfam_text)

    reader = csv.DictReader(io.StringIO(hgnc_text), delimiter="\t")
    approved_rows = [row for row in reader if (row.get("status") or "").strip() == "Approved"]
    approved_rows.sort(key=lambda r: (r["symbol"].strip().upper(), r["hgnc_id"].strip()))

    cols: dict[str, list[Any]] = {
        "hgnc_id": [],
        "hgnc_symbol": [],
        "ensembl_id": [],
        "uniprot_ids": [],
        "entrez_id": [],
        "prev_symbols": [],
        "alias_symbols": [],
        "is_protein_coding": [],
        "kinase_family": [],
        "uniprot_kinase_group": [],
    }
    kf_counts: Counter[str] = Counter()

    for row in approved_rows:
        symbol = row["symbol"].strip()
        hgnc_id = row["hgnc_id"].strip()
        ensembl_id = (row.get("ensembl_gene_id") or "").strip() or None
        uniprot_ids = _split_pipe(row.get("uniprot_ids") or "")
        entrez_raw = (row.get("entrez_id") or "").strip()
        entrez_id = int(entrez_raw) if entrez_raw.isdigit() else None
        prev_symbols = _split_pipe(row.get("prev_symbol") or "")
        alias_symbols = _split_pipe(row.get("alias_symbol") or "")
        is_pc = (row.get("locus_group") or "").strip() == "protein-coding gene"
        enzyme_ids = _split_pipe(row.get("enzyme_id") or "")

        sections: list[str] = []
        for acc in uniprot_ids:
            for sec in acc_to_sections.get(acc.upper(), []):
                if sec not in sections:
                    sections.append(sec)

        kinase_family, kinase_group = classify_kinase(
            hgnc_symbol=symbol.upper(),
            enzyme_ids=enzyme_ids,
            pkinfam_sections=sections,
        )
        kf_counts[kinase_family] += 1

        cols["hgnc_id"].append(hgnc_id)
        cols["hgnc_symbol"].append(symbol)
        cols["ensembl_id"].append(ensembl_id)
        cols["uniprot_ids"].append(uniprot_ids)
        cols["entrez_id"].append(entrez_id)
        cols["prev_symbols"].append(prev_symbols)
        cols["alias_symbols"].append(alias_symbols)
        cols["is_protein_coding"].append(is_pc)
        cols["kinase_family"].append(kinase_family)
        cols["uniprot_kinase_group"].append(kinase_group)

    schema = pa.schema(
        [
            ("hgnc_id", pa.string()),
            ("hgnc_symbol", pa.string()),
            ("ensembl_id", pa.string()),
            ("uniprot_ids", pa.list_(pa.string())),
            ("entrez_id", pa.int64()),
            ("prev_symbols", pa.list_(pa.string())),
            ("alias_symbols", pa.list_(pa.string())),
            ("is_protein_coding", pa.bool_()),
            ("kinase_family", pa.string()),
            ("uniprot_kinase_group", pa.string()),
        ]
    )
    table = pa.table(cols, schema=schema)

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / PARQUET_FILENAME
    pq.write_table(table, parquet_path, compression="zstd", compression_level=12)

    parquet_bytes = parquet_path.read_bytes()
    sha256_hex = hashlib.sha256(parquet_bytes).hexdigest()

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "artifact": PARQUET_FILENAME,
        "license_tier": "commercial_safe",
        "n_genes": len(approved_rows),
        "n_protein_coding": sum(cols["is_protein_coding"]),
        "kinase_family_counts": dict(sorted(kf_counts.items())),
        "pikk_ser_thr_symbols": sorted(PIKK_SER_THR_SYMBOLS),
        "parquet_size_bytes": len(parquet_bytes),
        "parquet_sha256": sha256_hex,
        "upstream_sources": [
            {
                "name": "HGNC Complete Set",
                "url": HGNC_TSV_URL,
                "spdx_license": "CC0-1.0",
                "last_modified": hgnc_last_modified or "local_file",
                "attribution": (
                    "HUGO Gene Nomenclature Committee (HGNC), EMBL-EBI "
                    "(https://www.genenames.org/, CC0-1.0 Public Domain)."
                ),
            },
            {
                "name": "UniProt Human & Mouse Protein Kinases (pkinfam.txt)",
                "url": UNIPROT_PKINFAM_URL,
                "spdx_license": "CC-BY-4.0",
                "release": pkinfam_release,
                "attribution": (
                    "UniProt Consortium (https://www.uniprot.org/terms, "
                    "Creative Commons Attribution CC-BY-4.0)."
                ),
            },
        ],
        "built_at_utc": datetime.now(UTC).isoformat(),
    }

    manifest_path = out_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--hgnc-file", type=Path, default=None)
    parser.add_argument("--pkinfam-file", type=Path, default=None)
    args = parser.parse_args()

    hgnc_last_modified: str | None = None
    if args.hgnc_file is not None:
        hgnc_text = args.hgnc_file.read_text(encoding="utf-8")
    else:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            resp = client.get(HGNC_TSV_URL)
            resp.raise_for_status()
            hgnc_text = resp.text
            hgnc_last_modified = resp.headers.get("last-modified")

    if args.pkinfam_file is not None:
        pkinfam_text = args.pkinfam_file.read_text(encoding="utf-8")
    else:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            resp_pk = client.get(UNIPROT_PKINFAM_URL)
            resp_pk.raise_for_status()
            pkinfam_text = resp_pk.text

    manifest = build_table_from_texts(
        hgnc_text=hgnc_text,
        pkinfam_text=pkinfam_text,
        out_dir=args.out_dir,
        hgnc_last_modified=hgnc_last_modified,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
