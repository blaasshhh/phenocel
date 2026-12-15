"""Validate, stage, and publish official PhenoCel v0.2 Pack v2 releases to Hugging Face.

All remote pack uploads are strictly gated before any network activity:
1. Every pack must exist at ``<packs_root>/<pack_id>/<version>/manifest.json``.
2. Full SHA-256 and byte-size integrity via ``verify_pack_integrity(..., full_sha256=True)``
   must pass, including the pinned ``manifest.json`` SHA-256 trust anchor unless
   ``--allow-unpinned`` is explicitly passed.
3. ``license_tier`` MUST be ``"commercial_safe"`` (``academic_nc`` and
   ``local_import_only`` packs are unconditionally refused).
4. ``evidence_tier`` MUST be ``"experimental_direct"``.
5. Remote paths ``<pack_id>/<version>/<rel_key>`` match ``PackRegistry.ensure_local``
   (``repo_subdir=None``, ``revision="v0.2"``) with zero duplicate copies and zero
   collision with frozen ``v0.1/`` indices.

Invoke with ``--dry-run`` to perform 100% offline verification with zero network calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phenocel.packs.manifest import (
    PackIntegrityError,
    PackLicenseError,
    PackNotAvailableError,
    load_manifest_json,
    sha256_file,
    validate_pack_segment,
    verify_pack_integrity,
)
from phenocel.packs.registry import (
    DEFAULT_PACK_RELEASE_TAG,
    DEFAULT_PACK_REPO_ID,
    OFFICIAL_REMOTE_CATALOG,
    PINNED_MANIFEST_SHA256,
)

DEFAULT_PACKS_ROOT = Path(".cache/packs/v0.2")
DEFAULT_PACK_VERSION = "0.2.0"
DEFAULT_OFFICIAL_PACK_IDS: tuple[str, ...] = tuple(
    entry.pack_id for entry in OFFICIAL_REMOTE_CATALOG
)


def parse_pack_ids(raw: str | None) -> tuple[str, ...]:
    """Parse an optional comma-separated ``--packs`` argument into pack IDs."""
    if raw is None or not raw.strip():
        return DEFAULT_OFFICIAL_PACK_IDS
    seen: set[str] = set()
    ordered: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        validate_pack_segment(cleaned, label="pack_id")
        if cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    if not ordered:
        raise ValueError("--packs must contain at least one valid pack_id")
    return tuple(ordered)


def validate_staging_packs(
    *,
    packs_root: str | Path = DEFAULT_PACKS_ROOT,
    repo_id: str = DEFAULT_PACK_REPO_ID,
    tag: str = DEFAULT_PACK_RELEASE_TAG,
    pack_ids: Sequence[str] | None = None,
    version: str = DEFAULT_PACK_VERSION,
    allow_unpinned: bool = False,
    pinned_manifest_sha256: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Validate local Pack v2 directories for HF Datasets staging (zero network calls).

    Returns a portable, JSON-serializable summary dict containing zero host
    absolute paths.
    """
    root_path = Path(packs_root)
    safe_version = validate_pack_segment(version, label="version")
    selected_ids = (
        tuple(pack_ids) if pack_ids is not None else DEFAULT_OFFICIAL_PACK_IDS
    )
    if not selected_ids:
        raise ValueError("pack_ids must not be empty")

    pinned_table = (
        PINNED_MANIFEST_SHA256
        if pinned_manifest_sha256 is None
        else pinned_manifest_sha256
    )
    tag_pins = pinned_table.get(tag, {})

    pack_summaries: list[dict[str, Any]] = []
    total_files = 0
    total_bytes = 0

    for raw_pack_id in selected_ids:
        pack_id = validate_pack_segment(raw_pack_id, label="pack_id")
        pack_dir = root_path / pack_id / safe_version
        manifest_path = pack_dir / "manifest.json"
        if not manifest_path.is_file():
            raise PackNotAvailableError(
                f"Expected staged pack manifest at {pack_id}/{safe_version}/manifest.json "
                "was not found."
            )

        manifest = load_manifest_json(manifest_path)
        if manifest.pack_id != pack_id or manifest.version != safe_version:
            raise PackIntegrityError(
                f"Manifest identity mismatch for {pack_id}/{safe_version}: "
                f"got ({manifest.pack_id!r}, {manifest.version!r})"
            )

        if manifest.license_tier != "commercial_safe":
            raise PackLicenseError(
                f"Refusing to stage/publish pack '{pack_id}@{safe_version}' with "
                f"license_tier={manifest.license_tier!r}. Only 'commercial_safe' packs "
                "may be published to the official Hugging Face Datasets repository."
            )

        if manifest.evidence_tier != "experimental_direct":
            raise PackIntegrityError(
                f"Refusing to stage/publish pack '{pack_id}@{safe_version}' with "
                f"evidence_tier={manifest.evidence_tier!r}. Official v0.2 release packs "
                "must declare evidence_tier='experimental_direct'."
            )

        expected_manifest_sha: str | None = None
        if not allow_unpinned:
            expected_manifest_sha = tag_pins.get(pack_id)
            if expected_manifest_sha is None:
                raise PackIntegrityError(
                    f"No pinned manifest.json SHA-256 registered for '{pack_id}' "
                    f"under tag {tag!r}. Update PINNED_MANIFEST_SHA256[{tag!r}] or "
                    "pass --allow-unpinned explicitly."
                )

        report = verify_pack_integrity(
            pack_dir,
            full_sha256=True,
            expected_manifest_sha256=expected_manifest_sha,
        )
        if not report.ok:
            raise PackIntegrityError(
                f"Integrity verification failed for '{pack_id}@{safe_version}': "
                f"{'; '.join(report.mismatches)}"
            )

        actual_manifest_sha = sha256_file(manifest_path)
        rel_files: list[str] = ["manifest.json", *manifest.expected_artifact_files()]
        path_in_repo = f"{pack_id}/{safe_version}"

        file_entries: list[dict[str, Any]] = []
        pack_bytes = 0
        for rel_key in rel_files:
            fpath = pack_dir / rel_key
            size_bytes = int(fpath.stat().st_size)
            file_sha = (
                actual_manifest_sha
                if rel_key == "manifest.json"
                else manifest.sha256_map[rel_key]
            )
            pack_bytes += size_bytes
            file_entries.append(
                {
                    "relative_path": rel_key,
                    "repo_path": f"{path_in_repo}/{rel_key}",
                    "size_bytes": size_bytes,
                    "sha256": file_sha,
                }
            )

        total_files += len(file_entries)
        total_bytes += pack_bytes

        pack_summaries.append(
            {
                "pack_id": pack_id,
                "version": safe_version,
                "evidence_tier": manifest.evidence_tier,
                "license_tier": manifest.license_tier,
                "upstream_license": manifest.upstream_license,
                "n_perturbations": manifest.n_perturbations,
                "n_genes": manifest.n_genes,
                "n_cell_lines": len(manifest.cell_lines),
                "layers_available": list(manifest.layers_available),
                "path_in_repo": path_in_repo,
                "manifest_sha256": actual_manifest_sha,
                "pinned_sha256_verified": expected_manifest_sha is not None,
                "n_files": len(file_entries),
                "total_bytes": pack_bytes,
                "total_mib": round(pack_bytes / (1024.0 * 1024.0), 3),
                "files": file_entries,
            }
        )

    return {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "tag": tag,
        "version": safe_version,
        "allow_unpinned": allow_unpinned,
        "n_packs": len(pack_summaries),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024.0 * 1024.0), 3),
        "packs": pack_summaries,
    }


def publish_packs(
    *,
    packs_root: str | Path = DEFAULT_PACKS_ROOT,
    repo_id: str = DEFAULT_PACK_REPO_ID,
    tag: str = DEFAULT_PACK_RELEASE_TAG,
    pack_ids: Sequence[str] | None = None,
    version: str = DEFAULT_PACK_VERSION,
    dry_run: bool = False,
    allow_unpinned: bool = False,
    pinned_manifest_sha256: Mapping[str, Mapping[str, str]] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Validate and optionally publish official v0.2 packs to Hugging Face Datasets."""
    summary = validate_staging_packs(
        packs_root=packs_root,
        repo_id=repo_id,
        tag=tag,
        pack_ids=pack_ids,
        version=version,
        allow_unpinned=allow_unpinned,
        pinned_manifest_sha256=pinned_manifest_sha256,
    )
    summary["dry_run"] = bool(dry_run)
    summary["published"] = False

    if dry_run:
        return summary

    # Strictly lazy import so --dry-run and CI tests never touch HF Hub networking.
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    root_path = Path(packs_root)
    uploaded_packs: list[str] = []

    for pack in summary["packs"]:
        pack_id = str(pack["pack_id"])
        pack_version = str(pack["version"])
        pack_dir = root_path / pack_id / pack_version
        allow_patterns = [str(f["relative_path"]) for f in pack["files"]]
        api.upload_folder(
            folder_path=str(pack_dir),
            path_in_repo=str(pack["path_in_repo"]),
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=allow_patterns,
            commit_message=f"Publish PhenoCel Pack v2 {pack_id}@{pack_version} ({tag})",
        )
        uploaded_packs.append(f"{pack_id}@{pack_version}")

    api.create_tag(
        repo_id=repo_id,
        tag=tag,
        repo_type="dataset",
        exist_ok=True,
        tag_message=f"PhenoCel Pack v2 release {tag} ({', '.join(uploaded_packs)})",
    )
    summary["published"] = True
    summary["uploaded_packs"] = uploaded_packs
    return summary


def _format_human_summary(summary: Mapping[str, Any]) -> str:
    mode = "DRY-RUN (0 network calls)" if summary.get("dry_run") else "PUBLISHED"
    lines: list[str] = [
        f"PhenoCel Pack v2 HF Staging Summary [{mode}]",
        f"  repo_id    : {summary['repo_id']} (repo_type={summary['repo_type']})",
        f"  tag        : {summary['tag']} (version={summary['version']})",
        f"  packs      : {summary['n_packs']} packs, {summary['total_files']} files, "
        f"{summary['total_bytes']:,} bytes ({summary['total_mib']:.3f} MiB)",
        "",
    ]
    for pack in summary["packs"]:
        pin_status = "pinned" if pack["pinned_sha256_verified"] else "unpinned"
        lines.append(
            f"- {pack['pack_id']}@{pack['version']} "
            f"[{pack['evidence_tier']} | {pack['license_tier']}] "
            f"-> {pack['path_in_repo']}/"
        )
        lines.append(
            f"    manifest_sha256 ({pin_status}): {pack['manifest_sha256']}"
        )
        lines.append(
            f"    files: {pack['n_files']} | size: {pack['total_bytes']:,} bytes "
            f"({pack['total_mib']:.3f} MiB) | rows={pack['n_perturbations']} "
            f"genes={pack['n_genes']} lines={pack['n_cell_lines']}"
        )
        for entry in pack["files"]:
            lines.append(
                f"      * {entry['repo_path']} ({entry['size_bytes']:,} B)"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``publish_hf_packs_v2.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate and publish official commercial_safe PhenoCel v0.2 Pack v2 "
            "directories to Hugging Face Datasets."
        )
    )
    parser.add_argument(
        "--packs-root",
        type=Path,
        default=DEFAULT_PACKS_ROOT,
        help="Local root containing <pack_id>/<version>/ directories (default: .cache/packs/v0.2).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_PACK_REPO_ID,
        help=f"Target Hugging Face dataset repository ID (default: {DEFAULT_PACK_REPO_ID}).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=DEFAULT_PACK_RELEASE_TAG,
        help=f"Dataset git release tag (default: {DEFAULT_PACK_RELEASE_TAG}).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=DEFAULT_PACK_VERSION,
        help=f"Pack semantic version directory (default: {DEFAULT_PACK_VERSION}).",
    )
    parser.add_argument(
        "--packs",
        type=str,
        default=None,
        help=(
            "Optional comma-separated subset of pack IDs "
            f"(default: {','.join(DEFAULT_OFFICIAL_PACK_IDS)})."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate integrity, licensing, pins, and repo paths offline with 0 network calls.",
    )
    parser.add_argument(
        "--allow-unpinned",
        action="store_true",
        default=False,
        help="Skip PINNED_MANIFEST_SHA256 verification (default: False).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="as_json",
        help="Emit machine-readable JSON summary without host absolute paths.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    pack_ids = parse_pack_ids(args.packs)
    summary = publish_packs(
        packs_root=args.packs_root,
        repo_id=args.repo_id,
        tag=args.tag,
        pack_ids=pack_ids,
        version=args.version,
        dry_run=args.dry_run,
        allow_unpinned=args.allow_unpinned,
    )
    if args.as_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(_format_human_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
