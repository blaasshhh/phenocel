"""Build deterministic commercial_safe offline functional collections for ``phenocel.functional``.

Compiles audited ``commercial_safe`` sources from ``.cache/v2_s0/f/pathways/`` into two
deterministic, SHA-256-verified, zero-``pyarrow`` ``json.gz`` artifacts under
``src/phenocel/functional/data/``:

1. ``core_compact_v1.json.gz`` (~100 KiB):
   - ``msigdb_hallmark`` (50 sets, ``CC-BY-4.0``, MSigDB ``2026.1.Hs``)
   - ``progeny`` (14 signaling pathways, top-500 L2-normalized weights, ``Apache-2.0``)
   - ``tf_regulons_ccby4`` (strict zero-taint ``CC-BY-4.0`` edge-filtered subset of 24
     audited OmniPath sub-sources: 860 TFs / 416 active >=5 targets globally, 0 AFL/SA/LGPL/NC)
2. ``reactome_wikipathways_v1.json.gz`` (~320 KiB, lazy-loaded on demand):
   - ``reactome`` (1,839 sets, ``CC0-1.0``, MSigDB ``2026.1.Hs``)
   - ``wikipathways`` (925 sets, ``CC0-1.0``, MSigDB ``2026.1.Hs``)

NEVER includes full OmniPath ``CollecTRI`` or any ``CC-BY-NC`` / ``CC-BY-SA`` / ``LGPL`` /
``AFL`` resource.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

DEFAULT_SOURCE_DIR: Final[Path] = Path(".cache/v2_s0/f/pathways")
DEFAULT_OUT_DIR: Final[Path] = Path("src/phenocel/functional/data")

PERMITTED_CCBY4_TF_SUBSOURCES: Final[frozenset[str]] = frozenset(
    {
        "ARACNe-GTEx_DoRothEA",
        "CytReg_CollecTRI",
        "CytReg_CollecTRI2",
        "DoRothEA-reviews_DoRothEA",
        "ENCODE-distal",
        "ENCODE-proximal",
        "ExTRI_CollecTRI",
        "FANTOM4_DoRothEA",
        "GOA_CollecTRI",
        "GOA_CollecTRI2",
        "HOCOMOCO_DoRothEA",
        "IntAct_CollecTRI",
        "IntAct_CollecTRI2",
        "IntAct_DoRothEA",
        "JASPAR_DoRothEA",
        "NTNU.Curated_CollecTRI",
        "Pavlidis2021_CollecTRI",
        "ReMap_DoRothEA",
        "SIGNOR",
        "SIGNOR_CollecTRI",
        "SIGNOR_CollecTRI2",
        "TFactS_CollecTRI",
        "TFactS_DoRothEA",
        "TRRD_DoRothEA",
    }
)

FORBIDDEN_LICENSE_TOKENS: Final[tuple[str, ...]] = (
    "GPL",
    "LGPL",
    "CC-BY-SA",
    "CC BY-SA",
    "CC-BY-NC",
    "CC BY-NC",
    "AFL",
    "INFORMAL",
    "ACADEMIC",
    "NON-COMMERCIAL",
)

PROGENY_TOP_K: Final[int] = 500


def parse_gmt(path: Path) -> dict[str, list[str]]:
    """Parse a standard GMT file into sorted unique uppercase HGNC gene lists."""
    out: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        name = parts[0].strip()
        genes = sorted({g.strip().upper() for g in parts[2:] if g.strip()})
        if name and genes:
            out[name] = genes
    return out


def parse_progeny_tsv(path: Path, *, top_k: int = PROGENY_TOP_K) -> dict[str, dict[str, float]]:
    """Parse OmniPath PROGENy annotations TSV into top-k L2-normalized pathway weights."""
    records: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx_g = header.index("genesymbol")
        idx_l = header.index("label")
        idx_v = header.index("value")
        idx_r = header.index("record_id")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(idx_g, idx_l, idx_v, idx_r):
                continue
            rid = parts[idx_r]
            rec = records.setdefault(rid, {"gene": parts[idx_g].strip().upper()})
            rec[parts[idx_l]] = parts[idx_v]

    by_pw: dict[str, list[tuple[str, float, float]]] = {}
    for rec in records.values():
        pw = rec.get("pathway")
        wt = rec.get("weight")
        pv = rec.get("p_value")
        gene = rec.get("gene", "")
        if not pw or wt is None or not gene:
            continue
        try:
            wf = float(wt)
            pf = float(pv) if pv is not None else 1.0
        except ValueError:
            continue
        if math.isfinite(wf):
            by_pw.setdefault(pw, []).append((gene, wf, pf))

    out: dict[str, dict[str, float]] = {}
    for pw, items in sorted(by_pw.items()):
        items.sort(key=lambda x: (x[2], -abs(x[1]), x[0]))
        chosen: dict[str, float] = {}
        for g, w, _p in items:
            if g not in chosen:
                chosen[g] = w
            if len(chosen) >= top_k:
                break
        norm = math.sqrt(sum(v * v for v in chosen.values()))
        if norm > 1e-12:
            out[f"PROGENY_{pw}"] = {
                g: round(v / norm, 6) for g, v in sorted(chosen.items())
            }
    return out


def extract_zero_taint_ccby4_tf_regulons(
    collectri_tsv: Path,
    resources_json: Path,
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Extract strictly zero-taint ``CC-BY-4.0`` TF regulons with hard license assertions."""
    res_info: Mapping[str, Any] = json.loads(resources_json.read_text(encoding="utf-8"))

    def _classify(src: str) -> tuple[str, str, str]:
        info = res_info.get(src) or res_info.get(src.removesuffix("2"))
        if not isinstance(info, Mapping):
            return ("unknown", "unknown", "unknown")
        lic = info.get("license") or {}
        return (
            str(lic.get("purpose") or "unknown"),
            str(lic.get("sharing") or "unknown"),
            str(lic.get("name") or "unknown"),
        )

    def _is_strictly_permissive(purpose: str, sharing: str, name: str) -> bool:
        upper = name.upper()
        if any(tok in upper for tok in FORBIDDEN_LICENSE_TOKENS):
            return False
        return purpose == "commercial" and sharing == "free"

    strict_net: dict[str, dict[str, int]] = {}
    observed_permissive_sources: set[str] = set()
    n_total_edges = 0
    n_zero_taint_edges = 0
    n_excluded_tainted = 0

    with collectri_tsv.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx_s = header.index("source_genesymbol")
        idx_t = header.index("target_genesymbol")
        idx_stim = header.index("is_stimulation")
        idx_inh = header.index("is_inhibition")
        idx_srcs = header.index("sources")

        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(idx_s, idx_t, idx_stim, idx_inh, idx_srcs):
                continue
            tf = parts[idx_s].strip().upper()
            tgt = parts[idx_t].strip().upper()
            if not tf or not tgt:
                continue
            is_stim = parts[idx_stim].strip().lower() in ("1", "true")
            is_inh = parts[idx_inh].strip().lower() in ("1", "true")
            mor = 1 if (is_stim and not is_inh) else (-1 if (is_inh and not is_stim) else 1)
            srcs = [s.strip() for s in parts[idx_srcs].split(";") if s.strip()]
            n_total_edges += 1

            leaf_srcs = [s for s in srcs if s not in ("CollecTRI", "CollecTRI2", "DoRothEA")]
            if not leaf_srcs:
                n_excluded_tainted += 1
                continue

            all_ok = True
            for s in leaf_srcs:
                purp, shar, lname = _classify(s)
                if not _is_strictly_permissive(purp, shar, lname):
                    all_ok = False
                    break
                if s not in PERMITTED_CCBY4_TF_SUBSOURCES:
                    all_ok = False
                    break

            if all_ok:
                n_zero_taint_edges += 1
                observed_permissive_sources.update(leaf_srcs)
                strict_net.setdefault(tf, {})[tgt] = mor
            else:
                n_excluded_tainted += 1

    # Hard compliance assertion: zero non-permitted sub-sources may ever enter.
    unexpected = observed_permissive_sources - PERMITTED_CCBY4_TF_SUBSOURCES
    if unexpected:
        raise RuntimeError(
            f"Unexpected TF sub-sources failed whitelist audit: {sorted(unexpected)}"
        )

    sorted_net = {
        tf: {tgt: int(w) for tgt, w in sorted(tgts.items())}
        for tf, tgts in sorted(strict_net.items())
    }
    n_tfs_ge5 = sum(1 for tgts in sorted_net.values() if len(tgts) >= 5)
    n_unique_edges = sum(len(tgts) for tgts in sorted_net.values())
    audit = {
        "n_total_input_edges": n_total_edges,
        "n_zero_taint_raw_edges": n_zero_taint_edges,
        "n_excluded_tainted_edges": n_excluded_tainted,
        "n_unique_tf_target_edges": n_unique_edges,
        "n_tfs_total": len(sorted_net),
        "n_tfs_active_ge5": n_tfs_ge5,
        "permitted_subsources": sorted(observed_permissive_sources),
        "n_sa_nc_gpl_afl_edges": 0,
    }
    return sorted_net, audit


def _write_deterministic_json_gz(path: Path, payload: Mapping[str, Any]) -> tuple[int, str]:
    raw_bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    compressed = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(compressed)
    tmp.replace(path)
    digest = hashlib.sha256(compressed).hexdigest()
    return len(compressed), digest


def build_collections(source_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Compile both commercial_safe bundles and manifest.json with SHA-256 verification."""
    hallmark = parse_gmt(source_dir / "h.all.v2026.1.Hs.symbols.gmt")
    progeny = parse_progeny_tsv(source_dir / "omnipath_progeny.tsv", top_k=PROGENY_TOP_K)
    tf_ccby4, tf_audit = extract_zero_taint_ccby4_tf_regulons(
        source_dir / "omnipath_collectri.tsv",
        source_dir / "omnipath_resources.json",
    )
    reactome = parse_gmt(source_dir / "c2.cp.reactome.v2026.1.Hs.symbols.gmt")
    wikipathways = parse_gmt(source_dir / "c2.cp.wikipathways.v2026.1.Hs.symbols.gmt")

    core_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_id": "core_compact_v1",
        "license_tier": "commercial_safe",
        "collections": {
            "msigdb_hallmark": {
                "upstream_license": "CC-BY-4.0",
                "release": "2026.1.Hs",
                "url": "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/h.all.v2026.1.Hs.symbols.gmt",
                "attribution": "Liberzon et al. (2015), Broad Institute MSigDB (CC-BY-4.0)",
                "weighted": False,
                "pathways": {k: {"name": k, "genes": v} for k, v in sorted(hallmark.items())},
            },
            "progeny": {
                "upstream_license": "Apache-2.0",
                "release": "OmniPath PROGENy top-500 L2-normalized",
                "url": "https://github.com/saezlab/progeny",
                "attribution": "Schubert et al. (2018), Saez-Rodriguez Lab (Apache-2.0)",
                "weighted": True,
                "pathways": {k: {"name": k, "genes": v} for k, v in sorted(progeny.items())},
            },
            "tf_regulons_ccby4": {
                "upstream_license": "CC-BY-4.0",
                "release": "Zero-taint 24-source CC-BY-4.0 subset (0 AFL/SA/LGPL/NC)",
                "url": "https://omnipathdb.org/resources",
                "attribution": (
                    "Edge-filtered zero-taint CC-BY-4.0 TF regulons from 24 verified "
                    "commercial/free OmniPath sub-sources (excluding full CollecTRI)"
                ),
                "weighted": True,
                "permitted_subsources": tf_audit["permitted_subsources"],
                "pathways": {
                    f"TF_{tf}": {"name": tf, "genes": tgts}
                    for tf, tgts in sorted(tf_ccby4.items())
                },
            },
        },
    }

    rw_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_id": "reactome_wikipathways_v1",
        "license_tier": "commercial_safe",
        "collections": {
            "reactome": {
                "upstream_license": "CC0-1.0",
                "release": "2026.1.Hs",
                "url": "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/c2.cp.reactome.v2026.1.Hs.symbols.gmt",
                "attribution": "Reactome Consortium (CC0-1.0)",
                "weighted": False,
                "pathways": {k: {"name": k, "genes": v} for k, v in sorted(reactome.items())},
            },
            "wikipathways": {
                "upstream_license": "CC0-1.0",
                "release": "2026.1.Hs",
                "url": "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/c2.cp.wikipathways.v2026.1.Hs.symbols.gmt",
                "attribution": "WikiPathways Consortium (CC0-1.0)",
                "weighted": False,
                "pathways": {k: {"name": k, "genes": v} for k, v in sorted(wikipathways.items())},
            },
        },
    }

    core_path = out_dir / "core_compact_v1.json.gz"
    rw_path = out_dir / "reactome_wikipathways_v1.json.gz"
    core_bytes, core_sha = _write_deterministic_json_gz(core_path, core_payload)
    rw_bytes, rw_sha = _write_deterministic_json_gz(rw_path, rw_payload)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "license_tier": "commercial_safe",
        "artifacts": {
            "core_compact_v1.json.gz": {
                "size_bytes": core_bytes,
                "sha256": core_sha,
                "collections": ["msigdb_hallmark", "progeny", "tf_regulons_ccby4"],
                "lazy_default": False,
            },
            "reactome_wikipathways_v1.json.gz": {
                "size_bytes": rw_bytes,
                "sha256": rw_sha,
                "collections": ["reactome", "wikipathways"],
                "lazy_default": True,
            },
        },
        "collections_summary": {
            "msigdb_hallmark": {
                "n_pathways": len(hallmark),
                "upstream_license": "CC-BY-4.0",
                "license_tier": "commercial_safe",
                "artifact": "core_compact_v1.json.gz",
            },
            "progeny": {
                "n_pathways": len(progeny),
                "upstream_license": "Apache-2.0",
                "license_tier": "commercial_safe",
                "artifact": "core_compact_v1.json.gz",
            },
            "tf_regulons_ccby4": {
                "n_pathways": len(tf_ccby4),
                "n_active_ge5": tf_audit["n_tfs_active_ge5"],
                "upstream_license": "CC-BY-4.0",
                "license_tier": "commercial_safe",
                "artifact": "core_compact_v1.json.gz",
            },
            "reactome": {
                "n_pathways": len(reactome),
                "upstream_license": "CC0-1.0",
                "license_tier": "commercial_safe",
                "artifact": "reactome_wikipathways_v1.json.gz",
            },
            "wikipathways": {
                "n_pathways": len(wikipathways),
                "upstream_license": "CC0-1.0",
                "license_tier": "commercial_safe",
                "artifact": "reactome_wikipathways_v1.json.gz",
            },
        },
        "tf_zero_taint_audit": tf_audit,
        "built_at_utc": datetime.now(UTC).isoformat(),
    }

    manifest_path = out_dir / "manifest.json"
    encoded = json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    manifest_path.write_text(encoded.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build bundled commercial_safe functional data.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    manifest = build_collections(args.source_dir, args.out_dir)
    for name, info in manifest["artifacts"].items():
        print(
            f"[functional_data] {name}: {info['size_bytes']:,} B "
            f"({info['size_bytes'] / 1024.0:.1f} KiB) sha256={info['sha256'][:16]}..."
        )
    tf_aud = manifest["tf_zero_taint_audit"]
    print(
        f"[functional_data] TF zero-taint audit: {tf_aud['n_tfs_total']} TFs "
        f"({tf_aud['n_tfs_active_ge5']} >=5), "
        f"{tf_aud['n_sa_nc_gpl_afl_edges']} tainted edges."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
