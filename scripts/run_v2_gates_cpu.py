"""CPU Empirical Decision Gates (A + D + E) for PhenoCel v0.2 design ($0.00 GPU).

Executes three 100% Zero-GPU / Zero-Modal empirical gates over frozen PhenoCel v0.1
indices and lightweight public experimental references:

- **Gate A — Leakage Ablation (``seen`` vs ``unseen``), ECFP4 Tanimoto Prior, &
  Scaffold-Hopping**:
  Strict 1:1 priority bijections (``v0.1 <-> Tahoe-100M`` with RDKit desalting and
  ``v0.1 <-> L1000`` under BOTH primary ``l1000_mean_cp`` and sensitivity
  ``compoundinfo_beta.txt`` — Architect Adjustment #3), Benchmark 1 ``seen``/``unseen``
  partitions, pure chemical ``ECFP4 Tanimoto`` baseline, and per-query Bemis-Murcko +
  Tanimoto >= 0.40 scaffold-hopping control.
- **Gate D — Mode C Moderation (D1) & Szalai Panel Decoupling (D2)**:
  - D1: Intra-decoder limma/SAM ``s0`` shrinkage, minimum LFC effect floor +
    ``low_dynamic_range_alert``, Stage 1 <-> Stage 2 sign guard across 10 diagnostic
    queries (including full Broad Hub EGFR inhibitor audit), and basal-expression
    ``float16`` storage footprint.
  - D2: Orthogonal drug-anchored ``acute_stress_z`` vs ``prolif_arrest_z`` axes on
    ``stage1_csc`` and two-tier full-permutation Benchmark 4 re-evaluation across all
    7 CREEDS cohorts (``K = 1,870``).
- **Gate E — Experimental-First Pilot (Tahoe-100M + Replogle K562/RPE1 + Licenses,
  Zero ``stage1_ranks.npz``)**:
  Streaming plate-by-plate ``tahoe-de-rhaister/cell_eval`` aggregation, DMSO basal
  dispersion scale sensitivity (``row_robust_zscore`` vs ``col_then_row_zscore`` —
  Adjustment #1), real organ coverage audit (Adjustment #2), symmetric Benchmark 1 &
  Benchmark 4 head-to-head on exact ``K_shared``, experimental dose-response
  monotonicity (``0.05 -> 0.5 -> 5.0 uM``), Replogle K562/RPE1 legacy-HDF5 audit &
  zero-padding-free Mode A pilot (Adjustment #5), continuous v0.2 index size/latency
  projections, commercial license audit (Adjustment #4), and Tahoe coverage trade-off.

Zero-heavy-dep top-level contract:
    Top-level imports use ONLY stdlib, ``numpy``, ``scipy``, ``pyarrow``, ``httpx``,
    ``phenocel.*``, and sibling scripts. ``rdkit`` and ``h5py`` are strictly lazy
    inside functions (run via ``uv run --no-sync --with "rdkit>=2024.3"
    --with "h5py>=3.10" python scripts/run_v2_gates_cpu.py ...``).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import scipy.sparse as sparse
from numpy.typing import NDArray

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_null_distributions as bnd  # noqa: E402
import run_benchmarks as rb  # noqa: E402
import run_s3c_external_benchmarks as s3c  # noqa: E402

from phenocel.index import (  # noqa: E402
    DEFAULT_INDEX_VERSION,
    MODEL_ID,
    MODEL_REVISION,
    ContextIndex,
    IndexRegistry,
    build_gene_alignment_map,
    compute_gene_basal_stats,
    load_controls_sample,
    renormalize_k562_to_tahoe,
    sha256_file,
)
from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE  # noqa: E402
from phenocel.scoring import (  # noqa: E402
    COSINE_EPS,
    STAGE2_ZSCORE_EPS,
    STRESS_ALERT_Z,
    STRESS_HIGH_Z,
    DualSpaceScorer,
    compute_tau_vectorized,
    robust_zscore,
    select_top_extreme,
)

# ---------------------------------------------------------------------------
# Pinned External Sources & Constants
# ---------------------------------------------------------------------------

DEFAULT_INDICES_ROOT: Path = Path(".cache/indices")
DEFAULT_CATALOG_DRUGS: Path = Path(".cache/catalogs/v0.1/catalog_drugs_v0.1.parquet")
DEFAULT_S3C_CACHE: Path = Path(".cache/s3c/v0.1")
DEFAULT_MODE_B_FIXTURE: Path = Path("benchmarks/s3c_mode_b_cohorts_v0.1.json")
DEFAULT_V2_CACHE: Path = Path(".cache/v2_gates")
DEFAULT_OUTPUT: Path = Path("benchmarks/v2_gates_a_d_e.json")

VALID_GATES: frozenset[str] = frozenset({"gate_a", "gate_d", "gate_e"})

# Tahoe-100M (CC0-1.0)
TAHOE_100M_REPO: str = "tahoebio/Tahoe-100M"
TAHOE_100M_REV: str = "349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"
TAHOE_100M_LICENSE: str = "cc0-1.0"
TAHOE_META_FILES: tuple[str, ...] = (
    "drug_metadata.parquet",
    "cell_line_metadata.parquet",
    "sample_metadata.parquet",
    "gene_metadata.parquet",
)

# tahoe-de-rhaister (CC0-1.0)
TAHOE_DE_REPO: str = "tahoebio/tahoe-de-rhaister"
TAHOE_DE_REV: str = "c7963cf334bec0683225d41c9586d900ca6303a2"
TAHOE_DE_LICENSE: str = "cc0-1.0"
TAHOE_N_PLATES: int = 14
TAHOE_DMSO_CENTROIDS_REL: str = "zeroshot/cell_line_centroids_dmso_hvg.parquet"

# Parse 10M PBMC derivative repo (for Adjustment #4 license audit ONLY; never downloaded)
PARSE_DE_REPO: str = "tahoebio/parse-de-rhaister"
PARSE_DE_PINNED_FALLBACK_SHA: str = "ddcc2a90baa46a0737a7f4093828455b7fcdf6e4"

# Replogle et al. 2022 (Cell 2022, Figshare 20029387, CC BY 4.0)
REPLOGLE_FIGSHARE_ID: str = "20029387"
REPLOGLE_DOI: str = "10.25452/figshare.plus.20029387.v1"
REPLOGLE_LICENSE: str = "CC-BY-4.0"
REPLOGLE_FILES: dict[str, dict[str, Any]] = {
    "k562_essential": {
        "filename": "K562_essential_normalized_bulk_01.h5ad",
        "url": "https://ndownloader.figshare.com/files/35780870",
        "md5": "30496767641cd2e660ee6ecb5baee132",
        "expected_bytes": 79_766_954,
    },
    "rpe1": {
        "filename": "rpe1_normalized_bulk_01.h5ad",
        "url": "https://ndownloader.figshare.com/files/35775512",
        "md5": "6f1e7d6a09e2f869759e3c4526b7f171",
        "expected_bytes": 95_350_546,
    },
}

TAHOE_TARGET_DOSES: tuple[float, ...] = (0.05, 0.5, 5.0)
TAHOE_TARGET_ORGANS: tuple[str, ...] = ("Liver", "Bowel", "Breast", "Lung", "Skin")
COHORT_TO_TAHOE_ORGAN: dict[str, str] = {
    "hcc": "Liver",
    "colorectal": "Bowel",
    "breast": "Breast",
    "nsclc": "Lung",
    "melanoma": "Skin",
}

TAHOE_UNINFORMATIVE_MOAS: frozenset[str] = frozenset(
    {"", "unclear", "unknown", "other", "none", "na", "n/a", "-666"}
)
TAHOE_BARE_VEHICLE_NAMES: frozenset[str] = frozenset({"DMSO", "DMSO_TF"})

# Gate A constants
GATE_A_METRICS: tuple[str, ...] = (
    "stage1_xsum_n150_tau",
    "stage1_xcos_n150_tau",
    "stage2_xsum_n150_tau",
    "naive_full_cosine_raw_lfc",
    "naive_full_cosine_zscore",
    "ecfp4_tanimoto",
)
SCAFFOLD_HOP_TANIMOTO_THRESHOLD: float = 0.40

# Gate D constants
GATE_D1_QUERIES: dict[str, tuple[tuple[str, Literal["up", "down"]], ...]] = {
    "tahoe_solid": (
        ("GPNMB", "up"),
        ("GPNMB", "down"),
        ("EGFR", "down"),
        ("VIM", "down"),
        ("KRT7", "down"),
    ),
    "k562_aligned": (
        ("MYC", "down"),
        ("HDAC1", "down"),
        ("MTOR", "down"),
        ("HBG2", "down"),
        ("HBG2", "up"),
    ),
}
GATE_D1_DELTA_MINS: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10)
GATE_D1_S1_GUARDS: tuple[Literal["none", "no_contradiction", "require_stage1_support"], ...] = (
    "none",
    "no_contradiction",
    "require_stage1_support",
)
GATE_D1_INERT_AUDIT_DRUGS: dict[str, tuple[str, ...]] = {
    "EGFR:down": ("dichlorophen", "avanafil", "erlotinib", "osimertinib", "gefitinib"),
    "GPNMB:up": ("capecitabine",),
}


# ---------------------------------------------------------------------------
# Lazy Optional Dependency Loaders (Zero Top-Level rdkit / h5py)
# ---------------------------------------------------------------------------


def _get_optional_pkg_version(pkg_name: str) -> str:
    """Return package version via importlib.metadata without importing it."""
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _import_rdkit_v2() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Lazily import RDKit submodules strictly inside chemistry functions."""
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import inchi, rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "RDKit is required for Gate A / Gate E chemistry operations. Run via: "
            'uv run --no-sync --with "rdkit>=2024.3" --with "h5py>=3.10" '
            "python scripts/run_v2_gates_cpu.py ..."
        ) from exc

    RDLogger.DisableLog("rdApp.*")
    return Chem, DataStructs, inchi, rdFingerprintGenerator, MurckoScaffold, rdMolStandardize


def _import_h5py() -> Any:
    """Lazily import ``h5py`` strictly inside Replogle HDF5 reader."""
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "h5py is required to read Replogle .h5ad files. Run via: "
            'uv run --no-sync --with "rdkit>=2024.3" --with "h5py>=3.10" '
            "python scripts/run_v2_gates_cpu.py ..."
        ) from exc
    return h5py


# ---------------------------------------------------------------------------
# Atomic Download, MD5 Verification, and Strict --offline Cache Manager
# ---------------------------------------------------------------------------


def compute_file_md5(path: Path) -> str:
    """Compute lowercase hexadecimal MD5 digest of a file in 1 MiB chunks."""
    hasher = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_or_require_file(
    url: str,
    dest_path: Path,
    *,
    offline: bool,
    expected_md5: str | None = None,
    label: str = "artifact",
) -> Path:
    """Return cached file path, downloading atomically when online and absent.

    In ``offline=True`` mode, NEVER opens a network connection and raises
    ``FileNotFoundError`` if ``dest_path`` is missing (or ``ValueError`` if
    ``expected_md5`` fails verification).
    """
    if dest_path.is_file():
        if expected_md5 is not None:
            actual_md5 = compute_file_md5(dest_path)
            if actual_md5 != expected_md5.lower():
                if offline:
                    raise ValueError(
                        f"Offline MD5 mismatch for {label} ({dest_path}): "
                        f"got {actual_md5}, expected {expected_md5.lower()}"
                    )
                dest_path.unlink(missing_ok=True)
            else:
                return dest_path
        else:
            return dest_path

    if offline:
        raise FileNotFoundError(
            f"Offline mode active and required {label} file is missing: {dest_path}"
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".tmp")
    hasher = hashlib.md5()
    try:
        with (
            httpx.Client(
                timeout=httpx.Timeout(30.0, read=300.0), follow_redirects=True
            ) as client,
            client.stream("GET", url) as resp,
        ):
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_bytes(1 << 20):
                    fh.write(chunk)
                    hasher.update(chunk)
        if expected_md5 is not None:
            actual_md5 = hasher.hexdigest()
            if actual_md5 != expected_md5.lower():
                raise ValueError(
                    f"Downloaded MD5 mismatch for {label} ({url}): "
                    f"got {actual_md5}, expected {expected_md5.lower()}"
                )
        tmp_path.replace(dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


def ensure_tahoe_metadata_cache(cache_root: Path, *, offline: bool) -> dict[str, Path]:
    """Ensure lightweight Tahoe-100M metadata Parquets exist in ``cache_root/tahoe_meta``."""
    meta_dir = cache_root / "tahoe_meta"
    out: dict[str, Path] = {}
    for fn in TAHOE_META_FILES:
        url = (
            f"https://huggingface.co/datasets/{TAHOE_100M_REPO}/resolve/"
            f"{TAHOE_100M_REV}/metadata/{fn}"
        )
        key = fn.removesuffix(".parquet")
        out[key] = download_or_require_file(
            url, meta_dir / fn, offline=offline, label=f"Tahoe-100M metadata/{fn}"
        )
    return out


def ensure_tahoe_cell_eval_cache(
    cache_root: Path, *, offline: bool
) -> tuple[list[Path], Path]:
    """Ensure 14 ``cell_eval`` plates and DMSO HVG centroids exist in ``cache_root/tahoe``."""
    tahoe_dir = cache_root / "tahoe"
    plate_paths: list[Path] = []
    for plate_num in range(1, TAHOE_N_PLATES + 1):
        rel = f"cell_eval/plate_plate{plate_num}.parquet"
        url = f"https://huggingface.co/datasets/{TAHOE_DE_REPO}/resolve/{TAHOE_DE_REV}/{rel}"
        plate_paths.append(
            download_or_require_file(
                url,
                tahoe_dir / rel,
                offline=offline,
                label=f"tahoe-de-rhaister {rel}",
            )
        )
    dmso_url = (
        f"https://huggingface.co/datasets/{TAHOE_DE_REPO}/resolve/"
        f"{TAHOE_DE_REV}/{TAHOE_DMSO_CENTROIDS_REL}"
    )
    dmso_path = download_or_require_file(
        dmso_url,
        tahoe_dir / TAHOE_DMSO_CENTROIDS_REL,
        offline=offline,
        label=f"tahoe-de-rhaister {TAHOE_DMSO_CENTROIDS_REL}",
    )
    return plate_paths, dmso_path


def ensure_replogle_cache(cache_root: Path, *, offline: bool) -> dict[str, Path]:
    """Ensure MD5-verified Replogle K562 & RPE1 bulk .h5ad files exist locally."""
    rep_dir = cache_root / "replogle"
    out: dict[str, Path] = {}
    for key, spec in REPLOGLE_FILES.items():
        out[key] = download_or_require_file(
            str(spec["url"]),
            rep_dir / str(spec["filename"]),
            offline=offline,
            expected_md5=str(spec["md5"]),
            label=f"Replogle 2022 {spec['filename']}",
        )
    return out


def load_or_fetch_hf_repo_audit(cache_root: Path, *, offline: bool) -> dict[str, Any]:
    """Fetch/cache lightweight HF dataset API metadata (SHA + card license) for Gate E5."""
    audit_path = cache_root / "tahoe_meta" / "hf_repo_audit.json"
    if audit_path.is_file():
        return dict(json.loads(audit_path.read_text(encoding="utf-8")))
    if offline:
        raise FileNotFoundError(
            f"Offline mode active and HF repo audit cache is missing: {audit_path}"
        )

    repos = (TAHOE_100M_REPO, TAHOE_DE_REPO, PARSE_DE_REPO)
    records: dict[str, Any] = {}
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for repo in repos:
            resp = client.get(f"https://huggingface.co/api/datasets/{repo}")
            resp.raise_for_status()
            body = resp.json()
            card_data = body.get("cardData") or {}
            tags = [str(t) for t in (body.get("tags") or []) if "license" in str(t).lower()]
            records[repo] = {
                "repo_id": repo,
                "sha": str(body.get("sha") or ""),
                "card_license": card_data.get("license"),
                "license_tags": sorted(tags),
                "last_modified": body.get("lastModified"),
            }
    rb.write_json_strict(audit_path, records)
    return records


# ---------------------------------------------------------------------------
# Shared Continuous Stage 2 Standardization & Empirical Null Helpers
# ---------------------------------------------------------------------------


def standardize_stage2_matrix(
    lfc_matrix: NDArray[Any],
    *,
    mode: Literal["row_robust_zscore", "col_then_row_zscore"] = "row_robust_zscore",
    eps: float = STAGE2_ZSCORE_EPS,
) -> NDArray[np.float64]:
    """Standardize a 2D ``(M, G)`` continuous perturbation matrix into ``float64``.

    - ``row_robust_zscore``: promotes to ``float64`` and applies ``robust_zscore``
      independently to each row (exact v0.1 ``STAGE2_ZSCORE_CONTRACT``).
    - ``col_then_row_zscore``: promotes to ``float64``, applies ``robust_zscore``
      column-wise across all ``M`` rows to remove gene-level basal-expression scale
      dominance, then applies ``robust_zscore`` row-wise across all ``G`` genes.
    """
    arr = np.asarray(lfc_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"lfc_matrix must be 2D (got shape {arr.shape})")
    m, g = arr.shape
    if m == 0 or g == 0:
        return np.empty((m, g), dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("lfc_matrix contains non-finite values")

    work = arr.copy()
    if mode == "col_then_row_zscore":
        for col_j in range(g):
            work[:, col_j] = robust_zscore(work[:, col_j], eps=eps)
    elif mode != "row_robust_zscore":
        raise ValueError(f"Unsupported standardization mode: {mode!r}")

    z_out = np.empty((m, g), dtype=np.float64)
    for row_i in range(m):
        z_out[row_i] = robust_zscore(work[row_i], eps=eps)
    return z_out


def build_continuous_stage2_nulls(
    lfc_f16: NDArray[np.float16],
    *,
    mode: Literal["row_robust_zscore", "col_then_row_zscore"] = "row_robust_zscore",
    top_ns: Sequence[int] = (150, 100, 50),
    eps: float = STAGE2_ZSCORE_EPS,
    sample_cols: int = 64,
) -> dict[str, Any]:
    """Build real empirical all-vs-all continuous Stage 2 nulls (ZERO ``stage1_ranks.npz``)."""
    f16_arr = np.asarray(lfc_f16, dtype=np.float16)
    z_mat = standardize_stage2_matrix(f16_arr, mode=mode, eps=eps)
    grid_f32 = bnd.build_quantile_grid()
    grid_f64 = grid_f32.astype(np.float64)

    metrics: dict[str, dict[str, Any]] = {}
    for top_n in top_ns:
        n_int = int(top_n)
        s_xsum_raw, s_xcos_raw, _q_sup = rb.compute_stage2_all_vs_all(z_mat, top_n=n_int)
        null_xsum = bnd.summarize_off_diagonal_null(
            s_xsum_raw.astype(np.float32), grid_f32, sample_cols=sample_cols
        )
        null_xcos = bnd.summarize_off_diagonal_null(
            s_xcos_raw.astype(np.float32), grid_f32, sample_cols=sample_cols
        )
        s_xsum_tau = rb.calibrate_matrix_tau(s_xsum_raw, null_xsum["q_matrix"], grid_f64)
        s_xcos_tau = rb.calibrate_matrix_tau(s_xcos_raw, null_xcos["q_matrix"], grid_f64)
        metrics[f"stage2_xsum_n{n_int}"] = {
            "raw": s_xsum_raw,
            "tau": s_xsum_tau,
            "q_matrix": null_xsum["q_matrix"],
            "theta95": float(null_xsum["theta95"]),
            "promiscuity": null_xsum["promiscuity"],
            "tau_audit": null_xsum["tau_audit"],
        }
        metrics[f"stage2_xcos_n{n_int}"] = {
            "raw": s_xcos_raw,
            "tau": s_xcos_tau,
            "q_matrix": null_xcos["q_matrix"],
            "theta95": float(null_xcos["theta95"]),
            "promiscuity": null_xcos["promiscuity"],
            "tau_audit": null_xcos["tau_audit"],
        }

    return {
        "mode": mode,
        "z_mat": z_mat,
        "quantile_grid_f32": grid_f32,
        "quantile_grid_f64": grid_f64,
        "metrics": metrics,
    }


def score_continuous_query_against_z_catalog(
    query_vec: NDArray[np.float64],
    catalog_z: NDArray[np.float64],
    *,
    top_n: int,
    q_xsum_f32: NDArray[np.float32] | None = None,
    q_xcos_f32: NDArray[np.float32] | None = None,
    quantile_grid_f64: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Score a continuous 1D query vector against a standardized ``(M, G)`` catalog."""
    m, g = catalog_z.shape
    if query_vec.shape != (g,):
        raise ValueError(f"query_vec shape {query_vec.shape} != ({g},)")
    nz = np.flatnonzero(query_vec != 0.0).astype(np.int64, copy=False)
    if nz.size == 0:
        zeros = np.zeros(m, dtype=np.float64)
        out: dict[str, NDArray[np.float64]] = {"xsum_raw": zeros, "xcos_raw": zeros.copy()}
        if q_xsum_f32 is not None and quantile_grid_f64 is not None:
            out["xsum_tau"] = zeros.copy()
        if q_xcos_f32 is not None and quantile_grid_f64 is not None:
            out["xcos_tau"] = zeros.copy()
        return out

    pos_c, pos_v, neg_c, neg_v = select_top_extreme(nz, query_vec[nz], top_n)
    n_pos, n_neg = int(pos_c.size), int(neg_c.size)
    if n_pos + n_neg == 0:
        zeros = np.zeros(m, dtype=np.float64)
        out = {"xsum_raw": zeros, "xcos_raw": zeros.copy()}
        if q_xsum_f32 is not None and quantile_grid_f64 is not None:
            out["xsum_tau"] = zeros.copy()
        if q_xcos_f32 is not None and quantile_grid_f64 is not None:
            out["xcos_tau"] = zeros.copy()
        return out

    s_cols = np.concatenate([pos_c, neg_c])
    s_signs = np.concatenate(
        [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
    )
    s_vals = np.concatenate([pos_v, neg_v])
    norm_q = float(np.linalg.norm(s_vals))
    q_unit = (s_vals / norm_q) if norm_q > 0.0 else np.zeros_like(s_vals)

    z_sub = catalog_z[:, s_cols]
    xsum_raw = (z_sub @ s_signs).astype(np.float64, copy=False)
    num = z_sub @ q_unit
    ref_sq = np.einsum("ij,ij->i", z_sub, z_sub)
    xcos_raw = np.clip(num / (np.sqrt(np.maximum(0.0, ref_sq)) + COSINE_EPS), -1.0, 1.0)

    out = {"xsum_raw": xsum_raw, "xcos_raw": xcos_raw}
    if q_xsum_f32 is not None and quantile_grid_f64 is not None:
        out["xsum_tau"] = compute_tau_vectorized(xsum_raw, q_xsum_f32, quantile_grid_f64)
    if q_xcos_f32 is not None and quantile_grid_f64 is not None:
        out["xcos_tau"] = compute_tau_vectorized(xcos_raw, q_xcos_f32, quantile_grid_f64)
    return out


def score_signed_gene_set_against_z_catalog(
    up_cols: NDArray[np.int64],
    down_cols: NDArray[np.int64],
    catalog_z: NDArray[np.float64],
    *,
    top_n: int,
    q_xsum_f32: NDArray[np.float32] | None = None,
    quantile_grid_f64: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Score ordered discrete ``(up_cols, down_cols)`` via Stage 2 XSum + empirical tau."""
    m = int(catalog_z.shape[0])
    u_sel = up_cols[:top_n]
    d_sel = down_cols[:top_n]
    n_u, n_d = int(u_sel.size), int(d_sel.size)
    if n_u + n_d == 0:
        zeros = np.zeros(m, dtype=np.float64)
        return zeros, (zeros.copy() if q_xsum_f32 is not None else None)
    s_cols = np.concatenate([u_sel, d_sel])
    s_signs = np.concatenate([np.ones(n_u, dtype=np.float64), -np.ones(n_d, dtype=np.float64)])
    xsum_raw = (catalog_z[:, s_cols] @ s_signs).astype(np.float64, copy=False)
    xsum_tau = (
        compute_tau_vectorized(xsum_raw, q_xsum_f32, quantile_grid_f64)
        if q_xsum_f32 is not None and quantile_grid_f64 is not None
        else None
    )
    return xsum_raw, xsum_tau


# ---------------------------------------------------------------------------
# Gate A — Leakage Ablation (seen vs unseen), ECFP4 Prior, & Scaffold-Hopping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TahoeDrugChem:
    """Chemically standardized Tahoe-100M drug record."""

    drug_name: str
    targets: str | None
    moa_broad: str | None
    moa_fine: str | None
    human_approved: str | None
    clinical_trials: str | None
    canonical_smiles: str | None
    ik27_desalted: str
    ik14_desalted: str
    ik27_uncharged: str
    ik14_uncharged: str
    ik27_raw: str
    ik14_raw: str


@dataclass(frozen=True)
class TahoeBijection:
    """Strict 1:1 priority bijection between PhenoCel v0.1 drugs and Tahoe-100M."""

    pid_to_tahoe: dict[str, str]
    tahoe_to_pid: dict[str, str]
    pid_to_tier: dict[str, int]
    tier_counts: dict[str, int]
    n_tahoe_total: int
    n_tahoe_with_smiles: int
    n_tahoe_rdkit_parsed: int
    n_collisions: int
    collisions_sample: list[dict[str, Any]]
    unmatched_tahoe_drugs: list[str]
    tahoe_by_name: dict[str, TahoeDrugChem]


def extract_tahoe_drug_chemistry(
    drug_metadata_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[TahoeDrugChem], int, int]:
    """Compute both desalted and raw RDKit InChIKey-27/14 for Tahoe-100M drugs."""
    Chem, _DataStructs, inchi, _rfg, _Murcko, rdMolStandardize = _import_rdkit_v2()
    chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    uncharger = rdMolStandardize.Uncharger()

    out: list[TahoeDrugChem] = []
    n_with_smiles = 0
    n_parsed = 0
    seen_names: set[str] = set()

    for row in drug_metadata_rows:
        raw_drug = str(row.get("drug") or "").strip()
        if not raw_drug or raw_drug in seen_names:
            continue
        seen_names.add(raw_drug)

        raw_smi = row.get("canonical_smiles")
        smi = str(raw_smi).strip() if raw_smi is not None else ""
        ik27_raw = ""
        ik14_raw = ""
        ik27_des = ""
        ik14_des = ""
        ik27_unch = ""
        ik14_unch = ""

        if smi:
            n_with_smiles += 1
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    n_parsed += 1
                    try:
                        ik_r = str(inchi.MolToInchiKey(mol)).strip().upper()
                        if len(ik_r) == 27 and "-" in ik_r:
                            ik27_raw = ik_r
                            ik14_raw = ik_r[:14]
                    except Exception:
                        pass
                    try:
                        des = chooser.choose(mol)
                        if des is not None:
                            Chem.SanitizeMol(des)
                            ik_d = str(inchi.MolToInchiKey(des)).strip().upper()
                            if len(ik_d) == 27 and "-" in ik_d:
                                ik27_des = ik_d
                                ik14_des = ik_d[:14]
                            try:
                                unch = uncharger.uncharge(des)
                                if unch is not None:
                                    Chem.SanitizeMol(unch)
                                    ik_u = str(inchi.MolToInchiKey(unch)).strip().upper()
                                    if len(ik_u) == 27 and "-" in ik_u:
                                        ik27_unch = ik_u
                                        ik14_unch = ik_u[:14]
                            except Exception:
                                pass
                    except Exception:
                        pass
            except Exception:
                pass

        out.append(
            TahoeDrugChem(
                drug_name=raw_drug,
                targets=None if row.get("targets") is None else str(row.get("targets")).strip(),
                moa_broad=(
                    None if row.get("moa-broad") is None else str(row.get("moa-broad")).strip()
                ),
                moa_fine=(
                    None if row.get("moa-fine") is None else str(row.get("moa-fine")).strip()
                ),
                human_approved=(
                    None
                    if row.get("human-approved") is None
                    else str(row.get("human-approved")).strip()
                ),
                clinical_trials=(
                    None
                    if row.get("clinical-trials") is None
                    else str(row.get("clinical-trials")).strip()
                ),
                canonical_smiles=smi or None,
                ik27_desalted=ik27_des,
                ik14_desalted=ik14_des,
                ik27_uncharged=ik27_unch,
                ik14_uncharged=ik14_unch,
                ik27_raw=ik27_raw,
                ik14_raw=ik14_raw,
            )
        )

    return out, n_with_smiles, n_parsed


def _build_v01_drug_descriptors(
    index: ContextIndex,
    ext_meta: s3c.ExtendedMetadata,
    catalog_broad_info: Mapping[str, Mapping[str, str | None]],
) -> list[dict[str, Any]]:
    """Build normalized chemical and lexical descriptors for all v0.1 small molecules."""
    meta = index.metadata
    out: list[dict[str, Any]] = []
    for row_i in range(index.n_perturbations):
        if meta.modality[row_i] != "small_molecule":
            continue
        pid = meta.perturbation_id[row_i]
        ik27 = (ext_meta.inchikey[row_i] or "").strip().upper()
        if not ik27 and pid.startswith("drug_") and len(pid) == 32:
            ik27 = pid[5:].upper()
        ik14 = ik27[:14] if len(ik27) >= 14 else ""

        binfo = catalog_broad_info.get(pid, {})
        broad_iname = (binfo.get("broad_pert_iname") or "").strip()

        exact_names: set[str] = set()
        for raw_n in (meta.name[row_i], meta.benchmark_alias[row_i], broad_iname):
            if raw_n and raw_n.strip():
                cleaned = raw_n.strip().lower()
                exact_names.add(cleaned)
                stripped = s3c.strip_trailing_salt_words(cleaned)
                if stripped is not None:
                    exact_names.add(stripped)

        syn_names: set[str] = set()
        for raw_s in meta.merged_synonyms[row_i]:
            if raw_s and raw_s.strip():
                cleaned = raw_s.strip().lower()
                syn_names.add(cleaned)
                stripped = s3c.strip_trailing_salt_words(cleaned)
                if stripped is not None:
                    syn_names.add(stripped)

        norm_names: set[str] = set()
        for raw_n in exact_names | syn_names:
            tok = s3c.is_valid_match_token(raw_n)
            if tok is not None:
                norm_names.add(tok[1])

        out.append(
            {
                "row_index": row_i,
                "pid": pid,
                "name": meta.name[row_i],
                "is_launched": (meta.clinical_phase[row_i] or "").strip().lower() == "launched",
                "ik27": ik27,
                "ik14": ik14,
                "exact_names": exact_names,
                "syn_names": syn_names,
                "norm_names": norm_names,
            }
        )
    return out


_PAREN_SUFFIX_RE: re.Pattern[str] = re.compile(r"\s*\([^)]*\)\s*$")
EGFR_MOA_RE: re.Pattern[str] = re.compile(r"\b(?:egfr|erbb1)\b", re.IGNORECASE)


def _tahoe_name_variants(raw_name: str) -> tuple[set[str], set[str]]:
    """Extract clean lowercased and alnum-normalized parent name variants for a Tahoe drug.

    Strips outer whitespace, trailing parenthetical salt/solvate qualifiers (e.g.
    ``Doxorubicin (hydrochloride)`` -> ``doxorubicin``), and trailing salt words,
    while enforcing ``s3c.is_valid_match_token`` (``BARE_SALT_BLOCKLIST`` & ``len >= 3``).
    """
    low = raw_name.strip().lower()
    raw_candidates: list[str] = [low]
    no_paren = _PAREN_SUFFIX_RE.sub("", low).strip()
    if no_paren and no_paren != low:
        raw_candidates.append(no_paren)
    for base in list(raw_candidates):
        stripped = s3c.strip_trailing_salt_words(base)
        if stripped is not None and stripped not in raw_candidates:
            raw_candidates.append(stripped)

    exact_set: set[str] = set()
    norm_set: set[str] = set()
    for nm in raw_candidates:
        tok = s3c.is_valid_match_token(nm)
        if tok is not None:
            exact_set.add(tok[0])
            norm_set.add(tok[1])
    return exact_set, norm_set


def _tahoe_lexical_tie_priority(
    tn_exact: set[str],
    tn_norm: set[str],
    d: Mapping[str, Any],
) -> int:
    """Deterministic lexical tie-break priority for Tier 0/1 stereoisomer disambiguation."""
    if tn_exact & d["exact_names"]:
        return 0
    if tn_exact & d["syn_names"]:
        return 1
    if tn_norm & d["norm_names"]:
        return 2
    return 3


def is_canonical_egfr_inhibitor(
    moa: str | None,
    moa_list: Sequence[str],
    known_targets: Sequence[str],
) -> tuple[bool, bool, bool]:
    """Return ``(is_union, in_moa_word_boundary, in_known_targets_egfr)``.

    Uses strict word-boundary regex ``\\b(?:egfr|erbb1)\\b`` so ``VEGFR inhibitor``
    never falsely matches ``EGFR``.
    """
    in_moa = bool(moa is not None and EGFR_MOA_RE.search(moa)) or any(
        bool(EGFR_MOA_RE.search(tok)) for tok in moa_list
    )
    in_tgt = any(t.strip().upper() == "EGFR" for t in known_targets)
    return (in_moa or in_tgt), in_moa, in_tgt


def build_v01_to_tahoe_bijection(
    index: ContextIndex,
    ext_meta: s3c.ExtendedMetadata,
    catalog_broad_info: Mapping[str, Mapping[str, str | None]],
    tahoe_chem_rows: Sequence[TahoeDrugChem],
    *,
    n_tahoe_with_smiles: int | None = None,
    n_tahoe_rdkit_parsed: int | None = None,
) -> TahoeBijection:
    """Build strict 1:1 priority bijection ``v0.1 <-> Tahoe-100M``.

    Priority tiers:
      0: ``tier0_ik27_desalted_or_raw`` (desalted InChIKey-27 preferred over raw in tie-break)
      1: ``tier1_ik14_unclaimed`` (unclaimed v0.1 & unclaimed Tahoe drugs only)
      2: ``tier2_norm_name_unclaimed`` (unclaimed only; exact lower > salt-stripped > alnum_norm;
         enforcing ``BARE_SALT_BLOCKLIST`` and ``len >= 3``)
    """
    drug_descs = _build_v01_drug_descriptors(index, ext_meta, catalog_broad_info)
    tahoe_by_name = {t.drug_name: t for t in tahoe_chem_rows}

    t_ik27_des: dict[str, set[str]] = {}
    t_ik27_unch: dict[str, set[str]] = {}
    t_ik27_raw: dict[str, set[str]] = {}
    t_ik14_des: dict[str, set[str]] = {}
    t_ik14_unch: dict[str, set[str]] = {}
    t_ik14_raw: dict[str, set[str]] = {}
    t_exact_name: dict[str, set[str]] = {}
    t_norm_name: dict[str, set[str]] = {}
    t_variants_by_name: dict[str, tuple[set[str], set[str]]] = {}

    for t in tahoe_chem_rows:
        if t.ik27_desalted:
            t_ik27_des.setdefault(t.ik27_desalted, set()).add(t.drug_name)
        if t.ik27_uncharged:
            t_ik27_unch.setdefault(t.ik27_uncharged, set()).add(t.drug_name)
        if t.ik27_raw:
            t_ik27_raw.setdefault(t.ik27_raw, set()).add(t.drug_name)
        if t.ik14_desalted:
            t_ik14_des.setdefault(t.ik14_desalted, set()).add(t.drug_name)
        if t.ik14_uncharged:
            t_ik14_unch.setdefault(t.ik14_uncharged, set()).add(t.drug_name)
        if t.ik14_raw:
            t_ik14_raw.setdefault(t.ik14_raw, set()).add(t.drug_name)

        tn_exact, tn_norm = _tahoe_name_variants(t.drug_name)
        t_variants_by_name[t.drug_name] = (tn_exact, tn_norm)
        for ex in tn_exact:
            t_exact_name.setdefault(ex, set()).add(t.drug_name)
        for nm in tn_norm:
            t_norm_name.setdefault(nm, set()).add(t.drug_name)

    pid_to_tahoe: dict[str, str] = {}
    tahoe_to_pid: dict[str, str] = {}
    pid_to_tier: dict[str, int] = {}
    collisions: list[dict[str, Any]] = []
    seen_collisions: set[tuple[str, str, int]] = set()

    for tier in (0, 1, 2):
        # Gather deterministic candidate edges (sort_key, pid, tahoe_name, v01_name).
        edges: list[tuple[tuple[int, int, int, int, int, str], str, str, str]] = []
        for d in drug_descs:
            pid = str(d["pid"])
            if pid in pid_to_tahoe:
                continue

            matched_t: dict[str, tuple[int, int]] = {}  # tahoe_name -> (sub_prio, lex_prio)
            if tier == 0:
                ik27 = str(d["ik27"])
                if ik27:
                    for sub_p, bucket in (
                        (0, t_ik27_des),
                        (1, t_ik27_unch),
                        (2, t_ik27_raw),
                    ):
                        for tn in bucket.get(ik27, ()):
                            if tn not in matched_t:
                                ex_set, nm_set = t_variants_by_name[tn]
                                matched_t[tn] = (
                                    sub_p,
                                    _tahoe_lexical_tie_priority(ex_set, nm_set, d),
                                )
            elif tier == 1:
                ik14 = str(d["ik14"])
                if ik14:
                    for sub_p, bucket in (
                        (0, t_ik14_des),
                        (1, t_ik14_unch),
                        (2, t_ik14_raw),
                    ):
                        for tn in bucket.get(ik14, ()):
                            if tn not in matched_t:
                                ex_set, nm_set = t_variants_by_name[tn]
                                matched_t[tn] = (
                                    sub_p,
                                    _tahoe_lexical_tie_priority(ex_set, nm_set, d),
                                )
            elif tier == 2:
                for nm in d["exact_names"]:
                    for tn in t_exact_name.get(nm, ()):
                        matched_t[tn] = (0, 0)
                for nm in d["syn_names"]:
                    for tn in t_exact_name.get(nm, ()):
                        if tn not in matched_t:
                            matched_t[tn] = (1, 1)
                for nm in d["norm_names"]:
                    for tn in t_norm_name.get(nm, ()):
                        if tn not in matched_t:
                            matched_t[tn] = (2, 2)

            for tn, (sub_p, ex_p) in sorted(matched_t.items()):
                if tn in tahoe_to_pid:
                    ckey = (pid, tn, tier)
                    if ckey not in seen_collisions:
                        seen_collisions.add(ckey)
                        collisions.append(
                            {
                                "tahoe_drug": tn,
                                "winner_pid": tahoe_to_pid[tn],
                                "winner_tier": pid_to_tier[tahoe_to_pid[tn]],
                                "excluded_pid": pid,
                                "excluded_name": str(d["name"]),
                                "excluded_tier": tier,
                                "reason": "tahoe_drug_already_claimed",
                            }
                        )
                    continue
                sort_key = (
                    tier,
                    sub_p,
                    ex_p,
                    0 if d["is_launched"] else 1,
                    int(d["row_index"]),
                    tn,
                )
                edges.append((sort_key, pid, tn, str(d["name"])))

        edges.sort(key=lambda item: item[0])
        for _key, pid, tn, v01_name in edges:
            if pid in pid_to_tahoe:
                ckey = (pid, tn, tier)
                if ckey not in seen_collisions:
                    seen_collisions.add(ckey)
                    collisions.append(
                        {
                            "tahoe_drug": tn,
                            "winner_pid": pid,
                            "winner_tahoe_drug": pid_to_tahoe[pid],
                            "excluded_pid": pid,
                            "excluded_name": v01_name,
                            "excluded_tier": tier,
                            "reason": "v01_pid_already_matched_other_tahoe_entry",
                        }
                    )
                continue
            if tn in tahoe_to_pid:
                ckey = (pid, tn, tier)
                if ckey not in seen_collisions:
                    seen_collisions.add(ckey)
                    collisions.append(
                        {
                            "tahoe_drug": tn,
                            "winner_pid": tahoe_to_pid[tn],
                            "winner_tier": pid_to_tier[tahoe_to_pid[tn]],
                            "excluded_pid": pid,
                            "excluded_name": v01_name,
                            "excluded_tier": tier,
                            "reason": "tahoe_drug_won_by_higher_priority_v01",
                        }
                    )
                continue
            pid_to_tahoe[pid] = tn
            tahoe_to_pid[tn] = pid
            pid_to_tier[pid] = tier

    tier_labels = {
        0: "tier0_ik27_desalted_or_raw",
        1: "tier1_ik14_unclaimed",
        2: "tier2_norm_name_unclaimed",
    }
    tier_counts = {lbl: 0 for lbl in tier_labels.values()}
    for t_val in pid_to_tier.values():
        tier_counts[tier_labels[t_val]] += 1

    unmatched = sorted(t.drug_name for t in tahoe_chem_rows if t.drug_name not in tahoe_to_pid)
    n_smi = (
        int(n_tahoe_with_smiles)
        if n_tahoe_with_smiles is not None
        else sum(1 for t in tahoe_chem_rows if t.canonical_smiles)
    )
    n_prs = (
        int(n_tahoe_rdkit_parsed)
        if n_tahoe_rdkit_parsed is not None
        else sum(1 for t in tahoe_chem_rows if t.ik27_raw or t.ik27_desalted)
    )

    return TahoeBijection(
        pid_to_tahoe=dict(sorted(pid_to_tahoe.items())),
        tahoe_to_pid=dict(sorted(tahoe_to_pid.items())),
        pid_to_tier=pid_to_tier,
        tier_counts=tier_counts,
        n_tahoe_total=len(tahoe_chem_rows),
        n_tahoe_with_smiles=n_smi,
        n_tahoe_rdkit_parsed=n_prs,
        n_collisions=len(collisions),
        collisions_sample=collisions[:30],
        unmatched_tahoe_drugs=unmatched,
        tahoe_by_name=tahoe_by_name,
    )


def map_v01_to_compoundinfo_beta(
    index: ContextIndex,
    ext_meta: s3c.ExtendedMetadata,
    catalog_broad_info: Mapping[str, Mapping[str, str | None]],
    compoundinfo_rows: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """Sensitivity L1000 mapping (Adjustment #3): ``v0.1`` vs ALL ``compoundinfo_beta.txt``.

    Priority tiers: ``tier0_ik27`` > ``tier1_ik14_unclaimed`` > ``tier2_norm_name_unclaimed``
    enforcing ``BARE_SALT_BLOCKLIST`` and ``len >= 3`` via ``s3c.is_valid_match_token``.
    """
    ci_ik27: set[str] = set()
    ci_ik14: set[str] = set()
    ci_exact: set[str] = set()
    ci_norm: set[str] = set()

    for row in compoundinfo_rows:
        ik = row.get("inchi_key", "").strip().upper()
        if len(ik) == 27 and "-" in ik:
            ci_ik27.add(ik)
            ci_ik14.add(ik[:14])

        raw_names: list[str] = []
        cn = row.get("cmap_name", "").strip()
        if cn:
            raw_names.append(cn)
        aliases = row.get("compound_aliases", "").strip()
        if aliases:
            for piece in aliases.split("|"):
                cleaned = piece.strip()
                if cleaned and cleaned not in {"-", "-666", '""'}:
                    raw_names.append(cleaned)

        for nm in raw_names:
            tok = s3c.is_valid_match_token(nm)
            if tok is not None:
                ci_exact.add(tok[0])
                ci_norm.add(tok[1])
            stripped = s3c.strip_trailing_salt_words(nm)
            if stripped is not None:
                tok_s = s3c.is_valid_match_token(stripped)
                if tok_s is not None:
                    ci_exact.add(tok_s[0])
                    ci_norm.add(tok_s[1])

    drug_descs = _build_v01_drug_descriptors(index, ext_meta, catalog_broad_info)
    pid_to_tier: dict[str, int] = {}
    tier_labels = {
        0: "tier0_ik27",
        1: "tier1_ik14_unclaimed",
        2: "tier2_norm_name_unclaimed",
    }
    tier_counts = {lbl: 0 for lbl in tier_labels.values()}

    for d in drug_descs:
        pid = str(d["pid"])
        matched_tier: int | None = None
        if d["ik27"] and d["ik27"] in ci_ik27:
            matched_tier = 0
        elif d["ik14"] and d["ik14"] in ci_ik14:
            matched_tier = 1
        elif any(nm in ci_exact for nm in d["exact_names"] | d["syn_names"]) or any(
            nm in ci_norm for nm in d["norm_names"]
        ):
            matched_tier = 2

        if matched_tier is not None:
            pid_to_tier[pid] = matched_tier
            tier_counts[tier_labels[matched_tier]] += 1

    return {
        "n_compoundinfo_rows": len(compoundinfo_rows),
        "n_v01_matched": len(pid_to_tier),
        "tier_counts": tier_counts,
        "matched_pids": set(pid_to_tier.keys()),
        "pid_to_tier": pid_to_tier,
    }


def compute_ecfp4_tanimoto_and_scaffolds(
    smiles_list: Sequence[str | None],
) -> tuple[NDArray[np.float64], list[str], int, int]:
    """Compute exact leave-one-out ECFP4 (r=2, 2048b) Tanimoto matrix & Bemis-Murcko scaffolds."""
    Chem, DataStructs, _inchi, rdFingerprintGenerator, MurckoScaffold, _rdMolStd = (
        _import_rdkit_v2()
    )
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    n = len(smiles_list)
    fps: list[Any] = []
    scaffolds: list[str] = []
    n_failed = 0
    n_acyclic = 0

    for raw_smi in smiles_list:
        smi = (raw_smi or "").strip()
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            n_failed += 1
            fps.append(None)
            scaffolds.append("")
            continue
        fps.append(gen.GetFingerprint(mol))
        scaf = str(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "")
        if not scaf:
            n_acyclic += 1
        scaffolds.append(scaf)

    mat = np.zeros((n, n), dtype=np.float64)
    valid_indices = [i for i, fp in enumerate(fps) if fp is not None]
    valid_fps = [fps[i] for i in valid_indices]
    if valid_indices:
        v_idx_arr = np.asarray(valid_indices, dtype=np.int64)
        for pos_i, orig_i in enumerate(valid_indices):
            sims = DataStructs.BulkTanimotoSimilarity(valid_fps[pos_i], valid_fps)
            mat[orig_i, v_idx_arr] = np.asarray(sims, dtype=np.float64)

    return mat, scaffolds, n_failed, n_acyclic


def build_scaffold_hopping_valid_mask(
    tanimoto_matrix: NDArray[np.float64],
    murcko_scaffolds: Sequence[str],
    *,
    tanimoto_threshold: float = SCAFFOLD_HOP_TANIMOTO_THRESHOLD,
) -> NDArray[np.bool_]:
    """Build ``(P, P)`` boolean mask of allowed scaffold-hopping candidates per query.

    Excludes ``k == q``, ``Tanimoto(q, k) >= tanimoto_threshold``, OR
    ``(murcko[q] != "" and murcko[q] == murcko[k])`` (acyclic empty scaffolds NEVER collide!).
    """
    p = int(tanimoto_matrix.shape[0])
    if tanimoto_matrix.shape != (p, p) or len(murcko_scaffolds) != p:
        raise ValueError(
            f"Shape mismatch: tanimoto={tanimoto_matrix.shape}, scaffolds={len(murcko_scaffolds)}"
        )

    excluded = tanimoto_matrix >= float(tanimoto_threshold)
    np.fill_diagonal(excluded, True)

    scaf_groups: dict[str, list[int]] = {}
    for i, scaf in enumerate(murcko_scaffolds):
        if scaf:
            scaf_groups.setdefault(scaf, []).append(i)
    for members in scaf_groups.values():
        if len(members) > 1:
            idx = np.asarray(members, dtype=np.int64)
            excluded[np.ix_(idx, idx)] = True

    return (~excluded).astype(np.bool_, copy=False)


def _compute_masked_ranks_and_inv(
    score_matrix: NDArray[np.float64],
    pool_global_rows: NDArray[np.int64],
    valid_cand_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int64]]:
    """Compute exact per-query tie-safe average ranks & deterministic descending ranks on mask.

    Masked candidates (``~valid_cand_mask``) are set to ``-inf`` before descending sort,
    placing all ``V_q`` finite valid candidates in columns ``0 .. V_q - 1`` in exact
    ``(-score, global_row_idx)`` order. Their 1-based ascending tie-averaged ranks within
    the valid pool are ``V_q - 0.5 * (start + end)``.
    """
    p_size = int(pool_global_rows.size)
    sub = np.where(valid_cand_mask, score_matrix, -np.inf).astype(np.float64, copy=False)
    n_valid = valid_cand_mask.sum(axis=1, dtype=np.int64)
    is_sorted = bool(p_size <= 1 or np.all(np.diff(pool_global_rows) > 0))

    if is_sorted:
        order = np.argsort(-sub, axis=1, kind="stable")
    else:
        order = np.empty((p_size, p_size), dtype=np.int64)
        for i in range(p_size):
            order[i] = np.lexsort((pool_global_rows, -sub[i]))

    sorted_vals = np.take_along_axis(sub, order, axis=1)
    diff = np.empty((p_size, p_size), dtype=np.bool_)
    diff[:, 0] = True
    diff[:, 1:] = sorted_vals[:, 1:] != sorted_vals[:, :-1]
    idx_grid = np.broadcast_to(np.arange(p_size, dtype=np.int32), (p_size, p_size))
    starts = np.maximum.accumulate(np.where(diff, idx_grid, 0), axis=1)
    diff_end = np.empty((p_size, p_size), dtype=np.bool_)
    diff_end[:, -1] = True
    diff_end[:, :-1] = diff[:, 1:]
    ends = np.minimum.accumulate(
        np.where(diff_end, idx_grid, p_size - 1)[:, ::-1], axis=1
    )[:, ::-1]

    asc_avg = n_valid[:, None].astype(np.float64) - 0.5 * (
        starts.astype(np.float64) + ends.astype(np.float64)
    )
    ranks_out = np.empty((p_size, p_size), dtype=np.float64)
    np.put_along_axis(ranks_out, order, asc_avg, axis=1)

    inv_out = np.empty((p_size, p_size), dtype=np.int32)
    rank_seq = np.broadcast_to(np.arange(1, p_size + 1, dtype=np.int32), (p_size, p_size))
    np.put_along_axis(inv_out, order, rank_seq, axis=1)
    return ranks_out, inv_out, n_valid


def evaluate_scaffold_hopping_from_ranks(
    score_matrix: NDArray[np.float64],
    ranks_mat: NDArray[np.float64],
    inv_rank_mat: NDArray[np.int32],
    n_valid_vec: NDArray[np.int64],
    valid_cand_mask: NDArray[np.bool_],
    full_cohort_moa_configs: Mapping[str, dict[str, list[int]]],
    *,
    stratum_local_indices: Sequence[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate per-query scaffold-hopping retrieval using precomputed masked ranks."""
    p_size = int(score_matrix.shape[0])
    stratum_set = (
        set(int(i) for i in stratum_local_indices)
        if stratum_local_indices is not None
        else set(range(p_size))
    )
    out: dict[str, dict[str, Any]] = {}

    for cfg_name, class_members in full_cohort_moa_configs.items():
        cls_aurocs: list[float] = []
        cls_r10: list[float] = []
        cls_r10_cap: list[float] = []
        cls_h10: list[float] = []
        cls_p10: list[float] = []
        cls_mrr: list[float] = []

        query_to_pos_union: dict[int, set[int]] = {}
        query_seen_in_any_class: set[int] = set()
        n_pos_pairs_before = 0
        n_pos_pairs_remaining = 0

        for members in class_members.values():
            q_in_s = [q for q in members if q in stratum_set]
            if not q_in_s:
                continue
            q_aurocs: list[float] = []
            q_r10: list[float] = []
            q_r10_cap: list[float] = []
            q_h10: list[float] = []
            q_p10: list[float] = []
            q_mrr: list[float] = []

            for q in q_in_s:
                query_seen_in_any_class.add(q)
                n_cands_q = int(n_valid_vec[q])
                others_all = [m for m in members if m != q]
                others_valid = [m for m in others_all if bool(valid_cand_mask[q, m])]
                n_pos_pairs_before += len(others_all)
                n_pos_pairs_remaining += len(others_valid)

                n_pos = len(others_valid)
                n_neg = n_cands_q - n_pos
                if n_pos <= 0 or n_neg <= 0:
                    continue

                query_to_pos_union.setdefault(q, set()).update(others_valid)
                pos_arr = np.asarray(others_valid, dtype=np.int64)
                ranks_q = ranks_mat[q]
                inv_q = inv_rank_mat[q]
                k_eff = min(10, n_cands_q)

                u_stat = float(np.sum(ranks_q[pos_arr])) - (float(n_pos) * float(n_pos + 1)) / 2.0
                q_aurocs.append(float(np.clip(u_stat / (float(n_pos) * float(n_neg)), 0.0, 1.0)))

                pos_ord = inv_q[pos_arr]
                top10_hits = int(np.sum(pos_ord <= k_eff))
                first_rank = int(np.min(pos_ord))
                q_r10.append(float(top10_hits) / float(n_pos))
                q_r10_cap.append(float(top10_hits) / float(min(10, n_pos)))
                q_h10.append(1.0 if top10_hits > 0 else 0.0)
                q_p10.append(float(top10_hits) / float(k_eff))
                q_mrr.append(1.0 / float(first_rank))

            if q_aurocs:
                cls_aurocs.append(float(np.mean(q_aurocs)))
                cls_r10.append(float(np.mean(q_r10)))
                cls_r10_cap.append(float(np.mean(q_r10_cap)))
                cls_h10.append(float(np.mean(q_h10)))
                cls_p10.append(float(np.mean(q_p10)))
                cls_mrr.append(float(np.mean(q_mrr)))

        valid_queries: list[int] = []
        qm_aurocs: list[float] = []
        qm_r10: list[float] = []
        qm_r10_cap: list[float] = []
        qm_h10: list[float] = []
        qm_p10: list[float] = []
        qm_mrr: list[float] = []
        pos_score_chunks: list[NDArray[np.float64]] = []
        all_valid_score_chunks: list[NDArray[np.float64]] = []
        eff_pools: list[int] = []

        for q in sorted(query_to_pos_union.keys()):
            pos_sorted = sorted(query_to_pos_union[q])
            n_cands_q = int(n_valid_vec[q])
            n_pos = len(pos_sorted)
            n_neg = n_cands_q - n_pos
            if n_pos <= 0 or n_neg <= 0:
                continue
            valid_queries.append(q)
            eff_pools.append(n_cands_q)
            pos_arr = np.asarray(pos_sorted, dtype=np.int64)
            pos_score_chunks.append(score_matrix[q, pos_arr])
            all_valid_score_chunks.append(score_matrix[q, valid_cand_mask[q]])

            ranks_q = ranks_mat[q]
            inv_q = inv_rank_mat[q]
            k_eff = min(10, n_cands_q)

            u_stat = float(np.sum(ranks_q[pos_arr])) - (float(n_pos) * float(n_pos + 1)) / 2.0
            qm_aurocs.append(float(np.clip(u_stat / (float(n_pos) * float(n_neg)), 0.0, 1.0)))

            pos_ord = inv_q[pos_arr]
            top10_hits = int(np.sum(pos_ord <= k_eff))
            first_rank = int(np.min(pos_ord))
            qm_r10.append(float(top10_hits) / float(n_pos))
            qm_r10_cap.append(float(top10_hits) / float(min(10, n_pos)))
            qm_h10.append(1.0 if top10_hits > 0 else 0.0)
            qm_p10.append(float(top10_hits) / float(k_eff))
            qm_mrr.append(1.0 / float(first_rank))

        n_dropped_pairs = n_pos_pairs_before - n_pos_pairs_remaining
        n_q_dropped = len(query_seen_in_any_class) - len(valid_queries)

        if not valid_queries:
            out[cfg_name] = {
                "n_classes": 0,
                "n_queries": 0,
                "n_queries_dropped_no_remaining_pos": int(n_q_dropped),
                "n_pos_pairs_before_mask": int(n_pos_pairs_before),
                "n_pos_pairs_dropped": int(n_dropped_pairs),
                "n_pos_pairs_remaining": int(n_pos_pairs_remaining),
                "mean_effective_pool_size": None,
                "macro_auroc": None,
                "micro_auroc": None,
                "query_mean_auroc": None,
                "macro_recall_at_10": None,
                "macro_recall_at_10_capped": None,
                "macro_hit_at_10": None,
                "macro_precision_at_10": None,
                "macro_mrr": None,
                "query_mean_recall_at_10": None,
                "query_mean_recall_at_10_capped": None,
                "query_mean_hit_at_10": None,
                "query_mean_precision_at_10": None,
                "query_mean_mrr": None,
            }
            continue

        all_valid_sorted = np.sort(np.concatenate(all_valid_score_chunks))
        pos_scores_all = np.concatenate(pos_score_chunks)
        n_p_tot = int(pos_scores_all.size)
        n_n_tot = int(all_valid_sorted.size) - n_p_tot
        if n_p_tot > 0 and n_n_tot > 0:
            idx_l = int(
                np.searchsorted(all_valid_sorted, pos_scores_all, side="left").sum(dtype=np.int64)
            )
            idx_r = int(
                np.searchsorted(all_valid_sorted, pos_scores_all, side="right").sum(dtype=np.int64)
            )
            u_micro = 0.5 * float(idx_l + idx_r - n_p_tot * n_p_tot)
            micro_auc = float(np.clip(u_micro / (float(n_p_tot) * float(n_n_tot)), 0.0, 1.0))
        else:
            micro_auc = 0.5

        out[cfg_name] = {
            "n_classes": int(len(cls_aurocs)),
            "n_queries": int(len(valid_queries)),
            "n_queries_dropped_no_remaining_pos": int(n_q_dropped),
            "n_pos_pairs_before_mask": int(n_pos_pairs_before),
            "n_pos_pairs_dropped": int(n_dropped_pairs),
            "n_pos_pairs_remaining": int(n_pos_pairs_remaining),
            "mean_effective_pool_size": rb._safe_float(np.mean(eff_pools)),
            "macro_auroc": rb._safe_float(np.mean(cls_aurocs)),
            "micro_auroc": rb._safe_float(micro_auc),
            "query_mean_auroc": rb._safe_float(np.mean(qm_aurocs)),
            "macro_recall_at_10": rb._safe_float(np.mean(cls_r10)),
            "macro_recall_at_10_capped": rb._safe_float(np.mean(cls_r10_cap)),
            "macro_hit_at_10": rb._safe_float(np.mean(cls_h10)),
            "macro_precision_at_10": rb._safe_float(np.mean(cls_p10)),
            "macro_mrr": rb._safe_float(np.mean(cls_mrr)),
            "query_mean_recall_at_10": rb._safe_float(np.mean(qm_r10)),
            "query_mean_recall_at_10_capped": rb._safe_float(np.mean(qm_r10_cap)),
            "query_mean_hit_at_10": rb._safe_float(np.mean(qm_h10)),
            "query_mean_precision_at_10": rb._safe_float(np.mean(qm_p10)),
            "query_mean_mrr": rb._safe_float(np.mean(qm_mrr)),
        }

    return out


def evaluate_scaffold_hopping_on_pool(
    score_matrix: NDArray[np.float64],
    pool_global_rows: NDArray[np.int64],
    full_cohort_moa_configs: Mapping[str, dict[str, list[int]]],
    valid_cand_mask: NDArray[np.bool_],
    *,
    stratum_local_indices: Sequence[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Convenience wrapper computing masked ranks once and evaluating scaffold-hopping."""
    ranks_mat, inv_rank_mat, n_valid_vec = _compute_masked_ranks_and_inv(
        score_matrix, pool_global_rows, valid_cand_mask
    )
    return evaluate_scaffold_hopping_from_ranks(
        score_matrix,
        ranks_mat,
        inv_rank_mat,
        n_valid_vec,
        valid_cand_mask,
        full_cohort_moa_configs,
        stratum_local_indices=stratum_local_indices,
    )


def compute_chem_vs_transcriptomic_correlations(
    score_matrix: NDArray[np.float64],
    tanimoto_matrix: NDArray[np.float64],
    exact_moa_classes: Mapping[str, list[int]],
    *,
    random_sample_size: int = 200_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute Spearman & Pearson correlation between connectivity and ECFP4 Tanimoto.

    Evaluated over (1) ALL directed same-MoA off-diagonal pairs and (2) deterministic
    fixed-seed off-diagonal pairs + exact all-off-diagonal Pearson.
    """
    p = int(score_matrix.shape[0])
    same_mask = np.zeros((p, p), dtype=np.bool_)
    for members in exact_moa_classes.values():
        if len(members) > 1:
            idx = np.asarray(members, dtype=np.int64)
            same_mask[np.ix_(idx, idx)] = True
    np.fill_diagonal(same_mask, False)

    s_same = score_matrix[same_mask]
    t_same = tanimoto_matrix[same_mask]

    off_mask = ~np.eye(p, dtype=np.bool_)
    s_off = score_matrix[off_mask]
    t_off = tanimoto_matrix[off_mask]
    n_off = int(s_off.size)

    # Exact Pearson over all off-diagonal pairs; exact Spearman if small else deterministic sample.
    off_pearson = rb._safe_pearson_pair(s_off, t_off)
    if n_off <= random_sample_size:
        off_spearman = rb._safe_spearman_pair(s_off, t_off)
        n_off_spearman = n_off
    else:
        rng = np.random.default_rng(seed)
        pick = rng.choice(n_off, size=random_sample_size, replace=False)
        off_spearman = rb._safe_spearman_pair(s_off[pick], t_off[pick])
        n_off_spearman = int(random_sample_size)

    return {
        "same_moa_directed_pairs": {
            "n_pairs": int(s_same.size),
            "spearman": rb._safe_float(rb._safe_spearman_pair(s_same, t_same)),
            "pearson": rb._safe_float(rb._safe_pearson_pair(s_same, t_same)),
            "mean_tanimoto": rb._safe_float(np.mean(t_same)) if s_same.size else 0.0,
            "frac_tanimoto_ge_040": (
                rb._safe_float(np.mean(t_same >= SCAFFOLD_HOP_TANIMOTO_THRESHOLD))
                if s_same.size
                else 0.0
            ),
        },
        "all_offdiag_directed_pairs": {
            "n_pairs_total": n_off,
            "n_pairs_spearman": n_off_spearman,
            "spearman_seed": int(seed) if n_off > random_sample_size else None,
            "spearman": rb._safe_float(off_spearman),
            "pearson_exact_all": rb._safe_float(off_pearson),
            "mean_tanimoto": rb._safe_float(np.mean(t_off)) if n_off else 0.0,
            "frac_tanimoto_ge_040": (
                rb._safe_float(np.mean(t_off >= SCAFFOLD_HOP_TANIMOTO_THRESHOLD))
                if n_off
                else 0.0
            ),
        },
    }


def _build_seen_unseen_partitions(
    pool_pids: Sequence[str],
    tahoe_pids: set[str],
    l1000_pids: set[str],
) -> dict[str, list[int]]:
    """Partition local pool indices ``0..P-1`` into binary and granular seen/unseen strata."""
    seen_union: list[int] = []
    unseen_both: list[int] = []
    seen_tahoe: list[int] = []
    seen_tahoe_and_l1000: list[int] = []
    seen_tahoe_only: list[int] = []
    seen_l1000_only: list[int] = []

    for loc_i, pid in enumerate(pool_pids):
        in_t = pid in tahoe_pids
        in_l = pid in l1000_pids
        if in_t or in_l:
            seen_union.append(loc_i)
        else:
            unseen_both.append(loc_i)
        if in_t:
            seen_tahoe.append(loc_i)
            if in_l:
                seen_tahoe_and_l1000.append(loc_i)
            else:
                seen_tahoe_only.append(loc_i)
        elif in_l:
            seen_l1000_only.append(loc_i)

    return {
        "seen_in_l1000_or_tahoe": seen_union,
        "unseen_in_l1000_and_tahoe": unseen_both,
        "seen_in_tahoe_100m": seen_tahoe,
        "seen_in_tahoe_and_l1000": seen_tahoe_and_l1000,
        "seen_in_tahoe_only": seen_tahoe_only,
        "seen_in_l1000_only": seen_l1000_only,
        "unseen_both": unseen_both,
    }


def _run_gate_a_for_context(
    *,
    index: ContextIndex,
    ext_meta: s3c.ExtendedMetadata,
    tahoe_pids: set[str],
    l1000_primary_pids: set[str],
    l1000_sens_pids: set[str],
    ecfp4_tanimoto_full: NDArray[np.float64],
    murcko_scaffolds_full: Sequence[str],
    n_acyclic_full: int,
    n_failed_smiles_full: int,
) -> dict[str, Any]:
    """Execute Gate A on a single ``ContextIndex`` (``tahoe_solid`` or ``k562_aligned``)."""
    t0 = time.perf_counter()
    meta = index.metadata
    drug_global_rows = np.asarray(
        [i for i in range(index.n_perturbations) if meta.modality[i] == "small_molecule"],
        dtype=np.int64,
    )
    n_drugs = int(drug_global_rows.size)
    v_stress_drugs = meta.viability_stress_score[drug_global_rows].astype(np.float64)
    core_mask = np.fromiter(
        (meta.inclusion_tier[int(r)] == "core_clinical" for r in drug_global_rows),
        dtype=np.bool_,
        count=n_drugs,
    )
    szalai_cohorts: dict[str, NDArray[np.int64]] = {
        "all": np.flatnonzero(core_mask).astype(np.int64),
        "non_toxic_z_le_2": np.flatnonzero(
            core_mask & (v_stress_drugs <= float(STRESS_ALERT_Z))
        ).astype(np.int64),
    }

    # Build cohort structures, strata, and scaffold-hopping masks once per Szalai stratum.
    cohort_specs: dict[str, dict[str, Any]] = {}
    for cohort_key, local_pos in szalai_cohorts.items():
        pool_global = drug_global_rows[local_pos]
        p_size = int(pool_global.size)
        pool_pids = [meta.perturbation_id[int(r)] for r in pool_global.tolist()]

        full_moa_cfgs = {
            "exact_moa_ge2": rb.extract_moa_class_members(
                index, pool_global, mode="exact_moa", min_class_size=2
            ),
            "atomic_moa_list_ge2": rb.extract_moa_class_members(
                index, pool_global, mode="atomic_moa_list", min_class_size=2
            ),
        }

        # Partitions
        prim_parts = _build_seen_unseen_partitions(pool_pids, tahoe_pids, l1000_primary_pids)
        sens_parts = _build_seen_unseen_partitions(pool_pids, tahoe_pids, l1000_sens_pids)

        # 4 S3C therapeutic domains
        dom_parts: dict[str, list[int]] = {d: [] for d in s3c.THERAPEUTIC_DOMAIN_PRIORITY}
        for loc_i, glob_r in enumerate(pool_global.tolist()):
            dom = s3c.classify_therapeutic_domain(meta.moa[glob_r], meta.moa_list[glob_r])
            dom_parts[dom].append(loc_i)

        all_axes_strata: dict[str, dict[str, list[int]]] = {
            "leakage_primary_l1000_mean_cp_union_tahoe": prim_parts,
            "leakage_sensitivity_compoundinfo_beta_union_tahoe": sens_parts,
            "therapeutic_domain_strata": dom_parts,
        }

        within_moa_cfgs: dict[str, dict[str, dict[str, dict[str, list[int]]]]] = {}
        for axis_name, s_map in all_axes_strata.items():
            within_moa_cfgs[axis_name] = {}
            for s_name, s_locs in s_map.items():
                sub_global = pool_global[np.asarray(s_locs, dtype=np.int64)]
                if sub_global.size >= 2:
                    within_moa_cfgs[axis_name][s_name] = {
                        "exact_moa_ge2": rb.extract_moa_class_members(
                            index, sub_global, mode="exact_moa", min_class_size=2
                        ),
                        "atomic_moa_list_ge2": rb.extract_moa_class_members(
                            index, sub_global, mode="atomic_moa_list", min_class_size=2
                        ),
                    }
                else:
                    within_moa_cfgs[axis_name][s_name] = {
                        "exact_moa_ge2": {},
                        "atomic_moa_list_ge2": {},
                    }

        sub_tan = ecfp4_tanimoto_full[np.ix_(local_pos, local_pos)]
        sub_scafs = [murcko_scaffolds_full[int(i)] for i in local_pos.tolist()]
        valid_mask = build_scaffold_hopping_valid_mask(
            sub_tan, sub_scafs, tanimoto_threshold=SCAFFOLD_HOP_TANIMOTO_THRESHOLD
        )

        cohort_specs[cohort_key] = {
            "local_pos": local_pos,
            "pool_global": pool_global,
            "pool_size": p_size,
            "full_moa_cfgs": full_moa_cfgs,
            "all_axes_strata": all_axes_strata,
            "within_moa_cfgs": within_moa_cfgs,
            "sub_tan": sub_tan,
            "valid_mask": valid_mask,
            "n_acyclic_empty_murcko": sum(1 for sc in sub_scafs if not sc),
            "n_unique_nonempty_murcko": len({sc for sc in sub_scafs if sc}),
            "global_standard": {},
            "global_scaffold_hopping": {},
            "axes_standard": {
                axis_name: {
                    s_name: {
                        "n_stratum_drugs": len(s_locs),
                        "query_stratum_over_full_cohort_pool": {},
                        "within_stratum_pool": {},
                    }
                    for s_name, s_locs in s_map.items()
                }
                for axis_name, s_map in all_axes_strata.items()
            },
            "axes_scaffold_hopping": {
                axis_name: {
                    s_name: {
                        "n_stratum_drugs": len(s_locs),
                        "query_stratum_over_full_masked_pool": {},
                    }
                    for s_name, s_locs in s_map.items()
                }
                for axis_name, s_map in all_axes_strata.items()
            },
            "chem_transcriptomic_correlations": {},
        }

    def _eval_metric(metric_name: str, full_drug_matrix: NDArray[np.float64]) -> None:
        for _cohort_key, spec in cohort_specs.items():
            local_pos: NDArray[np.int64] = spec["local_pos"]
            pool_global: NDArray[np.int64] = spec["pool_global"]
            p_size: int = spec["pool_size"]
            sub_mat = full_drug_matrix[np.ix_(local_pos, local_pos)]
            full_moa_cfgs = spec["full_moa_cfgs"]

            # 1. Standard ranking pass (once per metric & Szalai stratum)
            sub_for_rank = sub_mat.copy()
            np.fill_diagonal(sub_for_rank, -np.inf)
            is_sorted = bool(p_size <= 1 or np.all(np.diff(pool_global) > 0))
            ranks_mat, inv_rank_mat = rb._compute_single_pass_ranks_and_inv(
                sub_for_rank, pool_global, is_global_sorted=is_sorted
            )
            del sub_for_rank

            all_local = list(range(p_size))
            spec["global_standard"][metric_name] = s3c.evaluate_query_stratum_over_full_cohort_pool(
                sub_mat, p_size, ranks_mat, inv_rank_mat, full_moa_cfgs, all_local
            )

            for axis_name, s_map in spec["all_axes_strata"].items():
                for s_name, s_locs in s_map.items():
                    spec["axes_standard"][axis_name][s_name][
                        "query_stratum_over_full_cohort_pool"
                    ][metric_name] = s3c.evaluate_query_stratum_over_full_cohort_pool(
                        sub_mat, p_size, ranks_mat, inv_rank_mat, full_moa_cfgs, s_locs
                    )
                    if len(s_locs) >= 2:
                        s_arr = np.asarray(s_locs, dtype=np.int64)
                        spec["axes_standard"][axis_name][s_name]["within_stratum_pool"][
                            metric_name
                        ] = rb.evaluate_score_matrix_on_stratum(
                            sub_mat[np.ix_(s_arr, s_arr)],
                            pool_global[s_arr],
                            spec["within_moa_cfgs"][axis_name][s_name],
                        )
                    else:
                        spec["axes_standard"][axis_name][s_name]["within_stratum_pool"][
                            metric_name
                        ] = {
                            cfg: {"n_classes": 0, "n_queries": 0, "n_pool": len(s_locs)}
                            for cfg in ("exact_moa_ge2", "atomic_moa_list_ge2")
                        }
            del ranks_mat, inv_rank_mat

            # 2. Scaffold-hopping masked ranking pass (once per metric & Szalai stratum)
            valid_mask = spec["valid_mask"]
            m_ranks, m_inv, m_nvalid = _compute_masked_ranks_and_inv(
                sub_mat, pool_global, valid_mask
            )
            spec["global_scaffold_hopping"][metric_name] = evaluate_scaffold_hopping_from_ranks(
                sub_mat, m_ranks, m_inv, m_nvalid, valid_mask, full_moa_cfgs
            )
            for axis_name, s_map in spec["all_axes_strata"].items():
                for s_name, s_locs in s_map.items():
                    spec["axes_scaffold_hopping"][axis_name][s_name][
                        "query_stratum_over_full_masked_pool"
                    ][metric_name] = evaluate_scaffold_hopping_from_ranks(
                        sub_mat,
                        m_ranks,
                        m_inv,
                        m_nvalid,
                        valid_mask,
                        full_moa_cfgs,
                        stratum_local_indices=s_locs,
                    )
            del m_ranks, m_inv, m_nvalid

            if metric_name in ("stage1_xsum_n150_tau", "naive_full_cosine_raw_lfc"):
                spec["chem_transcriptomic_correlations"][metric_name] = (
                    compute_chem_vs_transcriptomic_correlations(
                        sub_mat, spec["sub_tan"], full_moa_cfgs["exact_moa_ge2"]
                    )
                )

    grid = index.quantile_grid

    # Metric 1-2: Stage 1 XSum & XCos n=150 tau
    stage1_drugs_csr = index.stage1_csc.tocsr()[drug_global_rows]
    s1_xsum_raw, s1_xcos_raw = rb.compute_stage1_all_vs_all(stage1_drugs_csr, top_n=150)
    del stage1_drugs_csr

    q_s1_xsum = index.null_quantiles("stage1_xsum_n150")[drug_global_rows]
    s1_xsum_tau = rb.calibrate_matrix_tau(s1_xsum_raw, q_s1_xsum, grid)
    del s1_xsum_raw
    _eval_metric("stage1_xsum_n150_tau", s1_xsum_tau)
    del s1_xsum_tau

    q_s1_xcos = index.null_quantiles("stage1_xcos_n150")[drug_global_rows]
    s1_xcos_tau = rb.calibrate_matrix_tau(s1_xcos_raw, q_s1_xcos, grid)
    del s1_xcos_raw
    _eval_metric("stage1_xcos_n150_tau", s1_xcos_tau)
    del s1_xcos_tau

    # Metric 3: Naive full-genome raw LFC cosine
    raw_lfc_drugs = np.asarray(index.stage2_lfc[drug_global_rows], dtype=np.float64)
    s_naive_raw = rb.compute_full_genome_cosine_matrix(raw_lfc_drugs)
    del raw_lfc_drugs
    _eval_metric("naive_full_cosine_raw_lfc", s_naive_raw)
    del s_naive_raw

    # Metric 4-5: Stage 2 Z-score cosine + stage2_xsum_n150_tau
    z_contract = index.manifest.get("stage2_zscore_contract")
    stage2_eps = (
        float(z_contract["eps"])
        if isinstance(z_contract, Mapping) and "eps" in z_contract
        else STAGE2_ZSCORE_EPS
    )
    z_drugs = rb.compute_stage2_z_matrix(index.stage2_lfc, drug_global_rows, eps=stage2_eps)
    s_naive_z = rb.compute_full_genome_cosine_matrix(z_drugs)
    _eval_metric("naive_full_cosine_zscore", s_naive_z)
    del s_naive_z

    s2_xsum_raw, _s2_xcos_raw, _q_sup = rb.compute_stage2_all_vs_all(z_drugs, top_n=150)
    del z_drugs, _s2_xcos_raw, _q_sup
    q_s2_xsum = index.null_quantiles("stage2_xsum_n150")[drug_global_rows]
    s2_xsum_tau = rb.calibrate_matrix_tau(s2_xsum_raw, q_s2_xsum, grid)
    del s2_xsum_raw
    _eval_metric("stage2_xsum_n150_tau", s2_xsum_tau)
    del s2_xsum_tau

    # Metric 6: Pure chemical ECFP4 Tanimoto baseline
    _eval_metric("ecfp4_tanimoto", ecfp4_tanimoto_full)

    # Assemble clean serializable output per Szalai cohort
    cohorts_out: dict[str, Any] = {}
    for cohort_key, spec in cohort_specs.items():
        # Explicit Adjustment #3 delta summary (primary l1000_mean_cp vs sensitivity compoundinfo)
        adj3_delta: dict[str, Any] = {}
        prim_ax = spec["axes_standard"]["leakage_primary_l1000_mean_cp_union_tahoe"]
        sens_ax = spec["axes_standard"]["leakage_sensitivity_compoundinfo_beta_union_tahoe"]
        for part_key in ("seen_in_l1000_or_tahoe", "unseen_in_l1000_and_tahoe"):
            part_d: dict[str, Any] = {
                "n_drugs_primary": int(prim_ax[part_key]["n_stratum_drugs"]),
                "n_drugs_sensitivity": int(sens_ax[part_key]["n_stratum_drugs"]),
                "delta_n_drugs_sens_minus_prim": int(
                    sens_ax[part_key]["n_stratum_drugs"] - prim_ax[part_key]["n_stratum_drugs"]
                ),
                "by_metric_exact_moa_ge2": {},
            }
            for m_name in GATE_A_METRICS:
                pm = prim_ax[part_key]["query_stratum_over_full_cohort_pool"][m_name][
                    "exact_moa_ge2"
                ]
                sm = sens_ax[part_key]["query_stratum_over_full_cohort_pool"][m_name][
                    "exact_moa_ge2"
                ]
                p_auc = pm.get("macro_auroc")
                s_auc = sm.get("macro_auroc")
                p_r10 = pm.get("macro_recall_at_10")
                s_r10 = sm.get("macro_recall_at_10")
                part_d["by_metric_exact_moa_ge2"][m_name] = {
                    "primary_macro_auroc": p_auc,
                    "sensitivity_macro_auroc": s_auc,
                    "delta_macro_auroc_sens_minus_prim": (
                        rb._safe_float(s_auc - p_auc)
                        if p_auc is not None and s_auc is not None
                        else None
                    ),
                    "primary_macro_recall_at_10": p_r10,
                    "sensitivity_macro_recall_at_10": s_r10,
                    "delta_macro_recall_at_10_sens_minus_prim": (
                        rb._safe_float(s_r10 - p_r10)
                        if p_r10 is not None and s_r10 is not None
                        else None
                    ),
                }
            adj3_delta[part_key] = part_d

        cohorts_out[cohort_key] = {
            "n_pool": int(spec["pool_size"]),
            "full_cohort_qualifying_classes": {
                k: len(v) for k, v in spec["full_moa_cfgs"].items()
            },
            "scaffold_audit": {
                "tanimoto_exclusion_threshold": SCAFFOLD_HOP_TANIMOTO_THRESHOLD,
                "n_acyclic_empty_murcko": int(spec["n_acyclic_empty_murcko"]),
                "n_unique_nonempty_murcko": int(spec["n_unique_nonempty_murcko"]),
            },
            "global_standard": spec["global_standard"],
            "global_scaffold_hopping": spec["global_scaffold_hopping"],
            "axes_standard": spec["axes_standard"],
            "axes_scaffold_hopping": spec["axes_scaffold_hopping"],
            "adjustment3_l1000_definition_delta": adj3_delta,
            "chem_transcriptomic_correlations": spec["chem_transcriptomic_correlations"],
        }

    return {
        "context_id": index.context_id,
        "role": "primary" if index.context_id == "tahoe_solid" else "diagnostic_replicate",
        "n_drugs_total": n_drugs,
        "n_failed_smiles": int(n_failed_smiles_full),
        "n_acyclic_empty_murcko_all_drugs": int(n_acyclic_full),
        "tau_frozen_pre_stratum_filtering": True,
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "core_clinical": cohorts_out,
    }


def run_gate_a(
    *,
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    tahoe_ext_meta: s3c.ExtendedMetadata,
    k562_ext_meta: s3c.ExtendedMetadata,
    catalog_broad_info: Mapping[str, Mapping[str, str | None]],
    tahoe_bijection: TahoeBijection,
    l1000_bijection: s3c.SharedDrugBijection,
    compoundinfo_rows: Sequence[Mapping[str, str]],
) -> tuple[dict[str, Any], NDArray[np.float64], list[str]]:
    """Run Gate A across ``tahoe_solid`` (primary) and ``k562_aligned`` (diagnostic)."""
    t0 = time.perf_counter()

    # Sensitivity L1000 mapping against ALL 39,321 rows of compoundinfo_beta.txt (Adjustment #3)
    ci_map = map_v01_to_compoundinfo_beta(
        tahoe_index, tahoe_ext_meta, catalog_broad_info, compoundinfo_rows
    )

    tahoe_pids = set(tahoe_bijection.pid_to_tahoe.keys())
    l1000_primary_pids = set(l1000_bijection.pid_to_uuids.keys())
    l1000_sens_pids = set(ci_map["matched_pids"])

    # Compute ECFP4 Tanimoto & Bemis-Murcko scaffolds ONCE for all 2,763 small molecules.
    t_drug_rows = [
        i
        for i in range(tahoe_index.n_perturbations)
        if tahoe_index.metadata.modality[i] == "small_molecule"
    ]
    k_drug_rows = [
        i
        for i in range(k562_index.n_perturbations)
        if k562_index.metadata.modality[i] == "small_molecule"
    ]
    t_drug_pids = [tahoe_index.metadata.perturbation_id[i] for i in t_drug_rows]
    k_drug_pids = [k562_index.metadata.perturbation_id[i] for i in k_drug_rows]
    t_smiles = [tahoe_ext_meta.smiles_canonical[i] for i in t_drug_rows]

    t_ecfp4, t_scaffolds, t_failed, t_acyclic = compute_ecfp4_tanimoto_and_scaffolds(t_smiles)
    if t_drug_pids == k_drug_pids:
        k_ecfp4, k_scaffolds, k_failed, k_acyclic = t_ecfp4, t_scaffolds, t_failed, t_acyclic
    else:
        pid_to_tpos = {pid: idx for idx, pid in enumerate(t_drug_pids)}
        perm = np.asarray([pid_to_tpos[pid] for pid in k_drug_pids], dtype=np.int64)
        k_ecfp4 = t_ecfp4[np.ix_(perm, perm)]
        k_scaffolds = [t_scaffolds[int(i)] for i in perm.tolist()]
        k_failed, k_acyclic = t_failed, sum(1 for s in k_scaffolds if not s)

    only_in_ci = sorted(l1000_sens_pids - l1000_primary_pids)
    only_in_l1000_cp = sorted(l1000_primary_pids - l1000_sens_pids)
    pid_to_name = {
        tahoe_index.metadata.perturbation_id[i]: tahoe_index.metadata.name[i] for i in t_drug_rows
    }

    bijection_audits = {
        "v01_to_tahoe_100m": {
            "n_v01_drugs": len(t_drug_rows),
            "n_tahoe_drugs_total": tahoe_bijection.n_tahoe_total,
            "n_tahoe_with_smiles": tahoe_bijection.n_tahoe_with_smiles,
            "n_tahoe_rdkit_parsed": tahoe_bijection.n_tahoe_rdkit_parsed,
            "n_matched_1_to_1": len(tahoe_bijection.pid_to_tahoe),
            "tier_counts": tahoe_bijection.tier_counts,
            "n_collisions": tahoe_bijection.n_collisions,
            "collisions_sample": tahoe_bijection.collisions_sample,
            "n_unmatched_tahoe_drugs": len(tahoe_bijection.unmatched_tahoe_drugs),
            "unmatched_tahoe_drugs": tahoe_bijection.unmatched_tahoe_drugs,
        },
        "v01_to_l1000_dual_definition_adjustment3": {
            "primary_l1000_mean_cp": {
                "n_matched": len(l1000_primary_pids),
                "tier_counts": l1000_bijection.tier_counts,
                "n_union_with_tahoe": len(l1000_primary_pids | tahoe_pids),
                "n_unseen_both": len(set(t_drug_pids) - (l1000_primary_pids | tahoe_pids)),
            },
            "sensitivity_compoundinfo_beta": {
                "n_compoundinfo_rows": ci_map["n_compoundinfo_rows"],
                "n_matched": len(l1000_sens_pids),
                "tier_counts": ci_map["tier_counts"],
                "n_union_with_tahoe": len(l1000_sens_pids | tahoe_pids),
                "n_unseen_both": len(set(t_drug_pids) - (l1000_sens_pids | tahoe_pids)),
            },
            "delta_compoundinfo_minus_l1000_mean_cp": {
                "n_in_compoundinfo_only": len(only_in_ci),
                "n_in_l1000_mean_cp_only": len(only_in_l1000_cp),
                "net_l1000_count_diff": len(l1000_sens_pids) - len(l1000_primary_pids),
                "net_union_tahoe_count_diff": (
                    len(l1000_sens_pids | tahoe_pids) - len(l1000_primary_pids | tahoe_pids)
                ),
                "sample_in_compoundinfo_only": [
                    {"perturbation_id": pid, "name": pid_to_name.get(pid, "")}
                    for pid in only_in_ci[:25]
                ],
                "sample_in_l1000_mean_cp_only": [
                    {"perturbation_id": pid, "name": pid_to_name.get(pid, "")}
                    for pid in only_in_l1000_cp[:25]
                ],
            },
        },
    }

    print("  [Gate A] Running tahoe_solid (primary)...", flush=True)
    tahoe_res = _run_gate_a_for_context(
        index=tahoe_index,
        ext_meta=tahoe_ext_meta,
        tahoe_pids=tahoe_pids,
        l1000_primary_pids=l1000_primary_pids,
        l1000_sens_pids=l1000_sens_pids,
        ecfp4_tanimoto_full=t_ecfp4,
        murcko_scaffolds_full=t_scaffolds,
        n_acyclic_full=t_acyclic,
        n_failed_smiles_full=t_failed,
    )
    print("  [Gate A] Running k562_aligned (diagnostic)...", flush=True)
    k562_res = _run_gate_a_for_context(
        index=k562_index,
        ext_meta=k562_ext_meta,
        tahoe_pids=tahoe_pids,
        l1000_primary_pids=l1000_primary_pids,
        l1000_sens_pids=l1000_sens_pids,
        ecfp4_tanimoto_full=k_ecfp4,
        murcko_scaffolds_full=k_scaffolds,
        n_acyclic_full=k_acyclic,
        n_failed_smiles_full=k_failed,
    )

    gate_a_payload = {
        "gate": "gate_a_leakage_ecfp4_scaffold_hopping",
        "metrics_evaluated": list(GATE_A_METRICS),
        "scaffold_hopping_rule": (
            f"Exclude candidate k for query q when Tanimoto(q, k) >= "
            f"{SCAFFOLD_HOP_TANIMOTO_THRESHOLD:.2f} OR (murcko(q) != '' and "
            "murcko(q) == murcko(k)) from BOTH positives and negatives per query; "
            "acyclic molecules (murcko == '') never collide as same scaffold."
        ),
        "bijection_audits": bijection_audits,
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "contexts": {
            "tahoe_solid": tahoe_res,
            "k562_aligned": k562_res,
        },
    }
    return gate_a_payload, t_ecfp4, t_scaffolds


# ---------------------------------------------------------------------------
# Gate D — Mode C Moderation (D1) & Szalai Panel Decoupling (D2)
# ---------------------------------------------------------------------------


def compute_moderated_target_specificity(
    lfc_targets: NDArray[Any],
    target_signs: NDArray[Any],
    stage2_l2_norm: NDArray[Any],
    n_genes: int,
    *,
    s0: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute limma/SAM moderated Mode C specificity ``mean(sign*lfc) / (rms_off + s0)``."""
    lfc_t = np.asarray(lfc_targets, dtype=np.float64)
    if lfc_t.ndim == 1:
        lfc_t = lfc_t[:, None]
    signs = np.asarray(target_signs, dtype=np.float64)
    l2_norm = np.asarray(stage2_l2_norm, dtype=np.float64)
    t_count = int(lfc_t.shape[1])
    n_off = int(n_genes) - t_count
    if n_off < 1:
        raise ValueError(f"n_genes ({n_genes}) must exceed target count ({t_count})")
    if not math.isfinite(float(s0)) or float(s0) <= 0.0:
        raise ValueError(f"s0 must be finite and > 0 (got {s0!r})")

    mean_signed_lfc = (lfc_t @ signs) / float(t_count)
    target_sq = np.einsum("ij,ij->i", lfc_t, lfc_t)
    off_target_sq = np.maximum(0.0, l2_norm * l2_norm - target_sq)
    off_target_rms = np.sqrt(off_target_sq / float(n_off))
    spec_s0 = (mean_signed_lfc / (off_target_rms + float(s0))).astype(np.float64, copy=False)
    return spec_s0, mean_signed_lfc, off_target_rms


def evaluate_moderated_mode_c_query(
    *,
    lfc_target: NDArray[np.float64],
    stage1_target: NDArray[np.float64],
    stage2_l2_norm: NDArray[np.float64],
    n_genes: int,
    direction: Literal["up", "down"],
    drug_names: Sequence[str],
    drug_pids: Sequence[str],
    drug_moas: Sequence[str | None],
    drug_phases: Sequence[str | None],
    drug_global_rows: NDArray[np.int64],
    viability_z: NDArray[np.float64],
    promiscuity: NDArray[np.float64],
    positive_local_indices: Sequence[int] | None = None,
    tracked_drug_names_lower: Sequence[str] = (),
    delta_mins: Sequence[float] = GATE_D1_DELTA_MINS,
    s1_guards: Sequence[Literal["none", "no_contradiction", "require_stage1_support"]] = (
        GATE_D1_S1_GUARDS
    ),
) -> dict[str, Any]:
    """Evaluate moderated Mode C grid ``(s0 x delta_min x s1_guard)`` strictly intra-decoder."""
    m = int(lfc_target.size)
    sign_val = 1.0 if direction == "up" else -1.0
    signed_lfc = sign_val * lfc_target
    target_sq = lfc_target * lfc_target
    off_target_rms = np.sqrt(
        np.maximum(0.0, stage2_l2_norm * stage2_l2_norm - target_sq) / float(n_genes - 1)
    )

    s0_grid: dict[str, float] = {
        "v01_1e-8": 1e-8,
        "p25_rms_off": float(np.percentile(off_target_rms, 25)),
        "median_rms_off": float(np.median(off_target_rms)),
        "p75_rms_off": float(np.percentile(off_target_rms, 75)),
    }

    max_signed_lfc = float(np.max(signed_lfc)) if m > 0 else 0.0
    max_abs_lfc = float(np.max(np.abs(lfc_target))) if m > 0 else 0.0
    p95_signed_lfc = float(np.percentile(signed_lfc, 95)) if m > 0 else 0.0

    # Map tracked drug names (case-insensitive) to local indices.
    name_to_local: dict[str, int] = {}
    for loc_i, nm in enumerate(drug_names):
        low = nm.strip().lower()
        if low and low not in name_to_local:
            name_to_local[low] = loc_i
    tracked_map = {
        key.strip().lower(): name_to_local[key.strip().lower()]
        for key in tracked_drug_names_lower
        if key.strip().lower() in name_to_local
    }

    pos_arr = (
        np.asarray(sorted(set(int(i) for i in positive_local_indices)), dtype=np.int64)
        if positive_local_indices
        else np.empty(0, dtype=np.int64)
    )
    pos_set = set(pos_arr.tolist())

    grid_results: dict[str, dict[str, Any]] = {}
    for s0_label, s0_val in s0_grid.items():
        spec_s0, _ms, _rms = compute_moderated_target_specificity(
            lfc_target,
            np.asarray([sign_val], dtype=np.float64),
            stage2_l2_norm,
            n_genes,
            s0=s0_val,
        )
        span = float(np.max(np.abs(spec_s0))) + 1.0 if m > 0 else 1.0

        for dmin in delta_mins:
            dmin_f = float(dmin)
            if dmin_f <= 0.0:
                floor_mask = signed_lfc > 0.0
                low_dyn_alert = bool(max_signed_lfc <= 0.0)
            else:
                floor_mask = signed_lfc >= dmin_f
                low_dyn_alert = bool(max_signed_lfc < dmin_f)
            n_pass_floor = int(np.sum(floor_mask))

            for guard_name in s1_guards:
                if guard_name == "none":
                    guard_mask = np.ones(m, dtype=np.bool_)
                elif guard_name == "no_contradiction":
                    guard_mask = (stage1_target == 0.0) | ((sign_val * stage1_target) > 0.0)
                elif guard_name == "require_stage1_support":
                    guard_mask = (sign_val * stage1_target) > 0.0
                else:
                    raise ValueError(f"Unknown s1_guard: {guard_name!r}")

                eligible = floor_mask & guard_mask
                n_eligible = int(np.sum(eligible))

                # Two-tier full-permutation ranking over ALL M drugs (never shrinking U or |P|).
                tier_arr = (~eligible).astype(np.int8)  # 0=eligible, 1=relegated
                full_order = np.lexsort((drug_global_rows, -signed_lfc, -spec_s0, tier_arr))
                rank_by_loc = np.empty(m, dtype=np.int64)
                rank_by_loc[full_order] = np.arange(1, m + 1, dtype=np.int64)

                elig_locs = full_order[:n_eligible]
                top5_entries = [
                    {
                        "rank": r_i + 1,
                        "perturbation_id": drug_pids[int(loc)],
                        "name": drug_names[int(loc)],
                        "moa": drug_moas[int(loc)],
                        "clinical_phase": drug_phases[int(loc)],
                        "spec_s0": rb._safe_float(spec_s0[int(loc)]),
                        "signed_lfc": rb._safe_float(signed_lfc[int(loc)]),
                        "target_lfc": rb._safe_float(lfc_target[int(loc)]),
                        "stage1_weight": rb._safe_float(stage1_target[int(loc)]),
                        "off_target_rms": rb._safe_float(off_target_rms[int(loc)]),
                        "viability_stress_score": rb._safe_float(viability_z[int(loc)]),
                        "promiscuity_score": rb._safe_float(promiscuity[int(loc)]),
                    }
                    for r_i, loc in enumerate(elig_locs[:5].tolist())
                ]

                tracked_status: dict[str, Any] = {}
                for low_nm, loc in tracked_map.items():
                    tracked_status[low_nm] = {
                        "name": drug_names[loc],
                        "eligible": bool(eligible[loc]),
                        "passes_effect_floor": bool(floor_mask[loc]),
                        "passes_s1_guard": bool(guard_mask[loc]),
                        "rank_two_tier_full_pool": int(rank_by_loc[loc]),
                        "rank_among_eligible": (
                            int(rank_by_loc[loc]) if bool(eligible[loc]) else None
                        ),
                        "spec_s0": rb._safe_float(spec_s0[loc]),
                        "signed_lfc": rb._safe_float(signed_lfc[loc]),
                        "target_lfc": rb._safe_float(lfc_target[loc]),
                        "stage1_weight": rb._safe_float(stage1_target[loc]),
                        "off_target_rms": rb._safe_float(off_target_rms[loc]),
                    }

                pos_eval: dict[str, Any] | None = None
                if pos_arr.size > 0 and pos_arr.size < m:
                    auroc_scores = np.where(eligible, spec_s0 + 10.0 * span, spec_s0 - 10.0 * span)
                    auc = rb.compute_exact_binary_auroc(auroc_scores, pos_arr)
                    pos_ranks = rank_by_loc[pos_arr]
                    elig_top25 = set(elig_locs[:25].tolist())
                    elig_top50 = set(elig_locs[:50].tolist())
                    hits_25 = len(elig_top25 & pos_set)
                    hits_50 = len(elig_top50 & pos_set)
                    best_rk = int(np.min(pos_ranks))
                    med_rk = float(np.median(pos_ranks))
                    n_pos_elig = int(np.sum(eligible[pos_arr]))
                    pos_eval = {
                        "n_positives": int(pos_arr.size),
                        "n_positives_eligible": n_pos_elig,
                        "n_universe": m,
                        "auroc_two_tier": rb._safe_float(auc),
                        "mrr_best": rb._safe_float(1.0 / float(best_rk)),
                        "mrr_mean": rb._safe_float(np.mean(1.0 / pos_ranks.astype(np.float64))),
                        "best_rank": best_rk,
                        "median_rank": rb._safe_float(med_rk),
                        "hits_at_25": int(hits_25),
                        "hits_at_50": int(hits_50),
                        "recall_at_25": rb._safe_float(float(hits_25) / float(pos_arr.size)),
                        "recall_at_50": rb._safe_float(float(hits_50) / float(pos_arr.size)),
                    }

                cfg_key = f"{s0_label}__delta_{dmin_f:.2f}__s1_{guard_name}"
                grid_results[cfg_key] = {
                    "s0_label": s0_label,
                    "s0_value": rb._safe_float(s0_val),
                    "delta_min": rb._safe_float(dmin_f),
                    "s1_guard": guard_name,
                    "low_dynamic_range_alert": low_dyn_alert,
                    "n_passing_floor": n_pass_floor,
                    "n_eligible": n_eligible,
                    "top5_eligible": top5_entries,
                    "tracked_drugs": tracked_status,
                    "canonical_positives_eval": pos_eval,
                }

    return {
        "n_drugs_decoder_pool": m,
        "direction": direction,
        "s0_grid_intra_decoder": {k: rb._safe_float(v) for k, v in s0_grid.items()},
        "off_target_rms_summary": rb._summarize_1d(off_target_rms),
        "signed_lfc_summary": {
            **rb._summarize_1d(signed_lfc),
            "max_signed_lfc": rb._safe_float(max_signed_lfc),
            "max_abs_target_lfc": rb._safe_float(max_abs_lfc),
            "p95_signed_lfc": rb._safe_float(p95_signed_lfc),
            "n_signed_pos": int(np.sum(signed_lfc > 0.0)),
            "n_signed_neg": int(np.sum(signed_lfc < 0.0)),
            "n_signed_zero": int(np.sum(signed_lfc == 0.0)),
            "n_stage1_supporting": int(np.sum((sign_val * stage1_target) > 0.0)),
            "n_stage1_contradicting": int(np.sum((sign_val * stage1_target) < 0.0)),
        },
        "grid_results": grid_results,
    }


def measure_basal_expression_storage_footprint(
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    controls_path: Path | None,
) -> dict[str, Any]:
    """Measure exact byte footprint of embedding ``basal_mean_expr`` + ``basal_expressed_frac``."""
    if controls_path is None or not controls_path.is_file():
        return {"controls_loaded": False}

    tahoe_ctrl = load_controls_sample(controls_path, "tahoe")
    k562_ctrl = load_controls_sample(controls_path, "k562")
    k562_renorm_mat = renormalize_k562_to_tahoe(
        k562_ctrl.expression_matrix, k562_ctrl.genes, tahoe_ctrl.genes
    )

    t_stats = compute_gene_basal_stats(tahoe_ctrl)
    k_native_stats = compute_gene_basal_stats(k562_ctrl)
    k_renorm_mean = np.mean(k562_renorm_mat, axis=0, dtype=np.float64).astype(np.float32)
    k_renorm_frac = np.mean(k562_renorm_mat > 0.0, axis=0, dtype=np.float64).astype(np.float32)

    def _pack_for_vocab(
        vocab: Sequence[str],
        src_genes: Sequence[str],
        mean_arr: NDArray[np.float32],
        frac_arr: NDArray[np.float32],
    ) -> dict[str, Any]:
        src_map = {g.upper(): i for i, g in enumerate(src_genes)}
        g = len(vocab)
        mean_f16 = np.zeros(g, dtype=np.float16)
        frac_f16 = np.zeros(g, dtype=np.float16)
        n_mapped = 0
        for col_i, sym in enumerate(vocab):
            s_i = src_map.get(sym.upper())
            if s_i is not None:
                mean_f16[col_i] = np.float16(mean_arr[s_i])
                frac_f16[col_i] = np.float16(frac_arr[s_i])
                n_mapped += 1

        buf_mean = io.BytesIO()
        np.save(buf_mean, mean_f16)
        buf_frac = io.BytesIO()
        np.save(buf_frac, frac_f16)
        buf_npz = io.BytesIO()
        np.savez_compressed(buf_npz, basal_mean_expr=mean_f16, basal_expressed_frac=frac_f16)

        raw_npy_total = buf_mean.tell() + buf_frac.tell()
        npz_bytes = buf_npz.tell()
        return {
            "n_genes": g,
            "n_genes_mapped": n_mapped,
            "dtype": "float16",
            "raw_payload_bytes": int(mean_f16.nbytes + frac_f16.nbytes),
            "npy_mean_bytes": int(buf_mean.tell()),
            "npy_frac_bytes": int(buf_frac.tell()),
            "npy_total_bytes": int(raw_npy_total),
            "npz_compressed_bytes": int(npz_bytes),
            "npz_compressed_kb": rb._safe_float(npz_bytes / 1024.0),
        }

    return {
        "controls_loaded": True,
        "controls_path": rb._portable_path_str(controls_path),
        "tahoe_solid": _pack_for_vocab(
            tahoe_index.gene_vocab, tahoe_ctrl.genes, t_stats.mean_expr, t_stats.expressed_frac
        ),
        "k562_aligned_renorm_umi_1543": _pack_for_vocab(
            k562_index.gene_vocab,
            tahoe_ctrl.genes,
            k_renorm_mean,
            k_renorm_frac,
        ),
        "k562_aligned_native_umi_12142": _pack_for_vocab(
            k562_index.gene_vocab,
            k562_ctrl.genes,
            k_native_stats.mean_expr,
            k_native_stats.expressed_frac,
        ),
    }


def run_gate_d1_mode_c(
    *,
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    controls_path: Path | None,
) -> dict[str, Any]:
    """Run Gate D1: Moderated Mode C across all 10 diagnostic queries + EGFR audit."""
    t0 = time.perf_counter()

    # Load basal stats for attaching gene basal expression to each diagnostic query.
    basal_by_ctx: dict[str, dict[str, dict[str, Any]]] = {"tahoe_solid": {}, "k562_aligned": {}}
    if controls_path is not None and controls_path.is_file():
        t_ctrl = load_controls_sample(controls_path, "tahoe")
        k_ctrl = load_controls_sample(controls_path, "k562")
        k_ren_mat = renormalize_k562_to_tahoe(
            k_ctrl.expression_matrix, k_ctrl.genes, t_ctrl.genes
        )
        t_st = compute_gene_basal_stats(t_ctrl)
        k_ren_mean = np.mean(k_ren_mat, axis=0, dtype=np.float64)
        k_ren_frac = np.mean(k_ren_mat > 0.0, axis=0, dtype=np.float64)
        k_ren_max = np.max(k_ren_mat, axis=0)
        t_idx_cells = [
            int(x) for x in tahoe_index.manifest.get("control_cell_indices", [0, 1, 2, 3, 4])
        ]
        k_idx_cells = [
            int(x) for x in k562_index.manifest.get("control_cell_indices", [0, 1, 2, 3, 4])
        ]
        t_gene_pos = {g: i for i, g in enumerate(t_ctrl.genes)}

        for gene, _d in GATE_D1_QUERIES["tahoe_solid"]:
            g_u = gene.upper()
            if g_u in t_gene_pos:
                ci = t_gene_pos[g_u]
                b = t_st.get(g_u) or {}
                cvals = [float(t_ctrl.expression_matrix[c, ci]) for c in t_idx_cells]
                basal_by_ctx["tahoe_solid"][g_u] = {
                    **b,
                    "indexed_control_cell_values": cvals,
                    "indexed_control_cells_mean": rb._safe_float(np.mean(cvals)),
                }
        for gene, _d in GATE_D1_QUERIES["k562_aligned"]:
            g_u = gene.upper()
            if g_u in t_gene_pos:
                ci = t_gene_pos[g_u]
                cvals = [float(k_ren_mat[c, ci]) for c in k_idx_cells]
                basal_by_ctx["k562_aligned"][g_u] = {
                    "mean_expr": rb._safe_float(k_ren_mean[ci]),
                    "expressed_frac": rb._safe_float(k_ren_frac[ci]),
                    "max_expr": rb._safe_float(k_ren_max[ci]),
                    "indexed_control_cell_values": cvals,
                    "indexed_control_cells_mean": rb._safe_float(np.mean(cvals)),
                }

    contexts_out: dict[str, Any] = {}
    for ctx_name, idx in (("tahoe_solid", tahoe_index), ("k562_aligned", k562_index)):
        meta = idx.metadata
        drug_rows = np.asarray(
            [i for i in range(idx.n_perturbations) if meta.modality[i] == "small_molecule"],
            dtype=np.int64,
        )
        drug_names = [meta.name[int(r)] for r in drug_rows.tolist()]
        drug_pids = [meta.perturbation_id[int(r)] for r in drug_rows.tolist()]
        drug_moas = [meta.moa[int(r)] for r in drug_rows.tolist()]
        drug_phases = [meta.clinical_phase[int(r)] for r in drug_rows.tolist()]
        l2_norms = meta.stage2_l2_norm[drug_rows].astype(np.float64)
        v_z = meta.viability_stress_score[drug_rows].astype(np.float64)
        prom = meta.promiscuity_score[drug_rows].astype(np.float64)

        # Canonical Broad Hub EGFR inhibitors in tahoe_solid (strict word-boundary, zero VEGFR)
        egfr_pos_local: list[int] = []
        egfr_moa_only_local: list[int] = []
        egfr_target_only_local: list[int] = []
        if ctx_name == "tahoe_solid":
            for loc_i, g_r in enumerate(drug_rows.tolist()):
                is_union, in_moa, in_tgt = is_canonical_egfr_inhibitor(
                    meta.moa[g_r], meta.moa_list[g_r], meta.known_targets[g_r]
                )
                if in_moa:
                    egfr_moa_only_local.append(loc_i)
                if in_tgt:
                    egfr_target_only_local.append(loc_i)
                if is_union:
                    egfr_pos_local.append(loc_i)

        queries_out: dict[str, Any] = {}
        for gene, direction in GATE_D1_QUERIES[ctx_name]:
            qkey = f"{gene}:{direction}"
            col = idx.gene_to_col.get(gene.upper())
            if col is None:
                queries_out[qkey] = {"available": False, "reason": f"{gene} not in vocab"}
                continue
            lfc_col = np.asarray(idx.stage2_lfc[drug_rows, col], dtype=np.float64)
            s1_col = idx.stage1_csc[:, col][drug_rows].toarray().ravel().astype(np.float64)
            pos_locs = (
                egfr_pos_local if (ctx_name == "tahoe_solid" and qkey == "EGFR:down") else None
            )
            tracked = GATE_D1_INERT_AUDIT_DRUGS.get(qkey, ())
            q_eval = evaluate_moderated_mode_c_query(
                lfc_target=lfc_col,
                stage1_target=s1_col,
                stage2_l2_norm=l2_norms,
                n_genes=idx.n_genes,
                direction=direction,
                drug_names=drug_names,
                drug_pids=drug_pids,
                drug_moas=drug_moas,
                drug_phases=drug_phases,
                drug_global_rows=drug_rows,
                viability_z=v_z,
                promiscuity=prom,
                positive_local_indices=pos_locs,
                tracked_drug_names_lower=tracked,
            )
            q_eval["available"] = True
            q_eval["target_gene"] = gene.upper()
            q_eval["basal_expression"] = basal_by_ctx[ctx_name].get(gene.upper())
            if ctx_name == "tahoe_solid" and qkey == "EGFR:down":
                q_eval["canonical_egfr_inhibitor_set"] = {
                    "match_rule": (
                        "word-boundary regex \\b(?:egfr|erbb1)\\b on moa/moa_list OR "
                        "exact 'EGFR' in known_targets (excludes VEGFR)"
                    ),
                    "n_union": len(egfr_pos_local),
                    "n_moa_word_boundary_egfr": len(egfr_moa_only_local),
                    "n_known_targets_contains_EGFR": len(egfr_target_only_local),
                    "drug_names_union": sorted(drug_names[i] for i in egfr_pos_local),
                }
            queries_out[qkey] = q_eval

        contexts_out[ctx_name] = {
            "context_id": ctx_name,
            "n_genes": idx.n_genes,
            "n_drugs_decoder_pool": int(drug_rows.size),
            "decoder_used": sorted({str(meta.decoder_used[int(r)]) for r in drug_rows.tolist()}),
            "queries": queries_out,
        }

    footprint = measure_basal_expression_storage_footprint(tahoe_index, k562_index, controls_path)
    return {
        "part": "gate_d1_moderated_mode_c",
        "delta_min_grid": list(GATE_D1_DELTA_MINS),
        "s1_guard_grid": list(GATE_D1_S1_GUARDS),
        "basal_expression_float16_footprint": footprint,
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "contexts": contexts_out,
    }


def compute_decoupled_szalai_axes(
    stage1_csr: sparse.csr_matrix,
    gene_vocab: Sequence[str],
    modalities: Sequence[str],
    *,
    eps: float = 1e-8,
    eps_cos: float = COSINE_EPS,
) -> dict[str, Any]:
    """Compute drug-anchored ``szalai_combined``, ``acute_stress_z``, and ``prolif_arrest_z``.

    Uses exact ``bnd.compute_szalai_guardrail`` cosine + ``small_molecule``-anchored
    median/MAD standardization:
    - ``szalai_combined``: ``+1`` on ``SZALAI_STRESS_UP`` (6), ``-1`` on ``SZALAI_PROLIF_DOWN`` (4)
    - ``acute_stress_z``: ``+1 / sqrt(6)`` on ``SZALAI_STRESS_UP`` (6)
    - ``prolif_arrest_z``: ``-1 / sqrt(4)`` on ``SZALAI_PROLIF_DOWN`` (4) (higher = stronger arrest)
    """
    csr = stage1_csr.tocsr()
    m, g = csr.shape
    gene_to_col = {gene.upper(): i for i, gene in enumerate(gene_vocab)}

    sq = csr.astype(np.float64)
    sq.data **= 2
    norms = np.sqrt(np.asarray(sq.sum(axis=1)).ravel())

    drug_mask = np.array([mod == "small_molecule" for mod in modalities], dtype=bool)
    n_drugs = int(drug_mask.sum())
    ref_modality = "small_molecule" if n_drugs > 0 else "all_rows_fallback"

    def _compute_axis(up_genes: Sequence[str], down_genes: Sequence[str]) -> dict[str, Any]:
        v = np.zeros(g, dtype=np.float64)
        present_up: list[str] = []
        present_down: list[str] = []
        missing: list[str] = []
        for sym in up_genes:
            col = gene_to_col.get(sym.upper())
            if col is not None:
                v[col] = 1.0
                present_up.append(sym.upper())
            else:
                missing.append(sym.upper())
        for sym in down_genes:
            col = gene_to_col.get(sym.upper())
            if col is not None:
                v[col] = -1.0
                present_down.append(sym.upper())
            else:
                missing.append(sym.upper())

        norm_v = math.sqrt(float(len(up_genes) + len(down_genes)))
        dots = np.asarray(csr.astype(np.float64) @ v, dtype=np.float64).ravel()
        raw_cos = np.clip(dots / (norms * norm_v + eps_cos), -1.0, 1.0)
        ref_vals = raw_cos[drug_mask] if n_drugs > 0 else raw_cos
        ref_med, ref_mad, ref_scale, _is_c = bnd.compute_robust_location_scale(ref_vals, eps=eps)
        z_arr = ((raw_cos - ref_med) / ref_scale).astype(np.float64, copy=False)
        return {
            "raw_cosine": raw_cos,
            "z": z_arr,
            "ref_median": rb._safe_float(ref_med),
            "ref_mad": rb._safe_float(ref_mad),
            "ref_scale": rb._safe_float(ref_scale),
            "ref_modality": ref_modality,
            "ref_n_drugs": n_drugs,
            "present_up": present_up,
            "present_down": present_down,
            "missing": missing,
        }

    return {
        "szalai_combined": _compute_axis(bnd.SZALAI_STRESS_UP, bnd.SZALAI_PROLIF_DOWN),
        "acute_stress_z": _compute_axis(bnd.SZALAI_STRESS_UP, ()),
        "prolif_arrest_z": _compute_axis((), bnd.SZALAI_PROLIF_DOWN),
    }


def _audit_decoupled_szalai_context(
    index: ContextIndex,
    axes: Mapping[str, Mapping[str, Any]],
    approved_oncology_pids: set[str],
) -> dict[str, Any]:
    """Audit correlations, threshold counts, and MoA enrichments for all 3 Szalai axes."""
    meta = index.metadata
    drug_rows = np.asarray(
        [i for i in range(index.n_perturbations) if meta.modality[i] == "small_molecule"],
        dtype=np.int64,
    )
    n_drugs = int(drug_rows.size)

    z_comb = axes["szalai_combined"]["z"][drug_rows]
    z_stress = axes["acute_stress_z"]["z"][drug_rows]
    z_prolif = axes["prolif_arrest_z"]["z"][drug_rows]
    stored_z = meta.viability_stress_score[drug_rows].astype(np.float64)
    parity_max_diff = float(np.max(np.abs(z_comb - stored_z))) if n_drugs else 0.0

    cyto_mask = np.zeros(n_drugs, dtype=np.bool_)
    benign_mask = np.zeros(n_drugs, dtype=np.bool_)
    app_onc_ot_mask = np.zeros(n_drugs, dtype=np.bool_)
    app_onc_broad_mask = np.zeros(n_drugs, dtype=np.bool_)

    for loc_i, r in enumerate(drug_rows.tolist()):
        pid = meta.perturbation_id[r]
        tokens: list[str] = []
        if meta.moa_list[r]:
            tokens.extend(t.strip().lower() for t in meta.moa_list[r] if t and t.strip())
        elif meta.moa[r]:
            tokens.extend(p.strip().lower() for p in meta.moa[r].split("|") if p.strip())
        if any(kw in tok for tok in tokens for kw in rb.CYTOTOXIC_MOA_KEYWORDS):
            cyto_mask[loc_i] = True
        if any(kw in tok for tok in tokens for kw in rb.BENIGN_MOA_KEYWORDS):
            benign_mask[loc_i] = True
        if pid in approved_oncology_pids:
            app_onc_ot_mask[loc_i] = True
        is_launched = (meta.clinical_phase[r] or "").strip().lower() == "launched"
        if (
            is_launched
            and s3c.classify_therapeutic_domain(meta.moa[r], meta.moa_list[r])
            == "intracellular_oncology_proliferative_epigenetic"
        ):
            app_onc_broad_mask[loc_i] = True

    def _pair_corr(a: NDArray[np.float64], b: NDArray[np.float64]) -> dict[str, float]:
        return {
            "pearson": rb._safe_float(rb._safe_pearson_pair(a, b)),
            "spearman": rb._safe_float(rb._safe_spearman_pair(a, b)),
        }

    def _contrast_auroc(
        vals: NDArray[np.float64], pos_m: NDArray[np.bool_], neg_m: NDArray[np.bool_]
    ) -> float | None:
        # Exclude overlap if any so contrast is strictly disjoint.
        p_idx = np.flatnonzero(pos_m & ~neg_m)
        n_idx = np.flatnonzero(neg_m & ~pos_m)
        if p_idx.size == 0 or n_idx.size == 0:
            return None
        comb_idx = np.concatenate([p_idx, n_idx])
        return rb._safe_float(
            rb.compute_exact_binary_auroc(vals[comb_idx], np.arange(p_idx.size, dtype=np.int64))
        )

    per_axis_stats: dict[str, Any] = {}
    for ax_name, z_vec in (
        ("szalai_combined", z_comb),
        ("acute_stress_z", z_stress),
        ("prolif_arrest_z", z_prolif),
    ):
        groups_out: dict[str, Any] = {}
        for g_label, g_mask in (
            ("all_drugs", np.ones(n_drugs, dtype=np.bool_)),
            ("cytotoxic_moa", cyto_mask),
            ("benign_moa", benign_mask),
            ("approved_oncology_ot_7cohorts", app_onc_ot_mask),
            ("approved_oncology_broad_launched", app_onc_broad_mask),
        ):
            sub = z_vec[g_mask]
            groups_out[g_label] = {
                "n": int(sub.size),
                "summary": rb._summarize_1d(sub),
                "n_gt_2": int(np.sum(sub > float(STRESS_ALERT_Z))),
                "frac_gt_2": (
                    rb._safe_float(np.mean(sub > float(STRESS_ALERT_Z))) if sub.size else 0.0
                ),
                "n_gt_3": int(np.sum(sub > float(STRESS_HIGH_Z))),
                "frac_gt_3": (
                    rb._safe_float(np.mean(sub > float(STRESS_HIGH_Z))) if sub.size else 0.0
                ),
            }
        per_axis_stats[ax_name] = {
            "ref_median": axes[ax_name]["ref_median"],
            "ref_mad": axes[ax_name]["ref_mad"],
            "ref_scale": axes[ax_name]["ref_scale"],
            "auroc_cytotoxic_vs_benign": _contrast_auroc(z_vec, cyto_mask, benign_mask),
            "auroc_approved_oncology_ot_vs_benign": _contrast_auroc(
                z_vec, app_onc_ot_mask, benign_mask
            ),
            "auroc_approved_oncology_broad_vs_benign": _contrast_auroc(
                z_vec, app_onc_broad_mask, benign_mask
            ),
            "groups": groups_out,
        }

    return {
        "context_id": index.context_id,
        "n_drugs": n_drugs,
        "szalai_combined_parity_max_abs_diff": rb._safe_float(parity_max_diff),
        "pairwise_correlations_drugs": {
            "combined_vs_acute_stress": _pair_corr(z_comb, z_stress),
            "combined_vs_prolif_arrest": _pair_corr(z_comb, z_prolif),
            "acute_stress_vs_prolif_arrest": _pair_corr(z_stress, z_prolif),
        },
        "axes": per_axis_stats,
    }


def _audit_top25_decoupled_confounders(
    *,
    top25_local: Sequence[int],
    shared_pids: Sequence[str],
    context_index: ContextIndex,
    z_comb_shared: NDArray[np.float64],
    z_stress_shared: NDArray[np.float64],
    z_prolif_shared: NDArray[np.float64],
    approved_pids: set[str],
    phase3_plus_pids: set[str],
) -> dict[str, Any]:
    """Audit Top-25 Mode B reversers across all 3 Szalai axes + cytotoxic MoA."""
    meta = context_index.metadata
    n_eval = len(top25_local)
    if n_eval == 0:
        return {
            "n_top25_evaluated": 0,
            "n_top25_indicated_approved": 0,
            "n_top25_indicated_phase3_plus": 0,
            "frac_unindicated_cytotoxic_moa": 0.0,
            "frac_unindicated_szalai_combined_z_gt_2": 0.0,
            "frac_unindicated_szalai_combined_z_gt_3": 0.0,
            "frac_unindicated_acute_stress_z_gt_2": 0.0,
            "frac_unindicated_acute_stress_z_gt_3": 0.0,
            "frac_unindicated_prolif_arrest_z_gt_2": 0.0,
            "frac_unindicated_prolif_arrest_z_gt_3": 0.0,
        }

    c_cyto = c_c2 = c_c3 = c_s2 = c_s3 = c_p2 = c_p3 = n_app = n_p3 = 0
    for loc in top25_local:
        pid = shared_pids[loc]
        row_i = context_index.row_of(pid)
        in_app = pid in approved_pids
        in_p3 = pid in phase3_plus_pids
        if in_app:
            n_app += 1
        if in_p3:
            n_p3 += 1
        if not in_p3:
            if s3c._is_cytotoxic_moa(meta.moa[row_i], meta.moa_list[row_i]):
                c_cyto += 1
            if float(z_comb_shared[loc]) > float(STRESS_ALERT_Z):
                c_c2 += 1
            if float(z_comb_shared[loc]) > float(STRESS_HIGH_Z):
                c_c3 += 1
            if float(z_stress_shared[loc]) > float(STRESS_ALERT_Z):
                c_s2 += 1
            if float(z_stress_shared[loc]) > float(STRESS_HIGH_Z):
                c_s3 += 1
            if float(z_prolif_shared[loc]) > float(STRESS_ALERT_Z):
                c_p2 += 1
            if float(z_prolif_shared[loc]) > float(STRESS_HIGH_Z):
                c_p3 += 1

    denom = float(n_eval)
    return {
        "n_top25_evaluated": n_eval,
        "n_top25_indicated_approved": n_app,
        "n_top25_indicated_phase3_plus": n_p3,
        "frac_unindicated_cytotoxic_moa": rb._safe_float(c_cyto / denom),
        "frac_unindicated_szalai_combined_z_gt_2": rb._safe_float(c_c2 / denom),
        "frac_unindicated_szalai_combined_z_gt_3": rb._safe_float(c_c3 / denom),
        "frac_unindicated_acute_stress_z_gt_2": rb._safe_float(c_s2 / denom),
        "frac_unindicated_acute_stress_z_gt_3": rb._safe_float(c_s3 / denom),
        "frac_unindicated_prolif_arrest_z_gt_2": rb._safe_float(c_p2 / denom),
        "frac_unindicated_prolif_arrest_z_gt_3": rb._safe_float(c_p3 / denom),
    }


def run_gate_d2_szalai_decoupling(
    *,
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    l1000_bijection: s3c.SharedDrugBijection,
    mode_b_fixture: Mapping[str, Any],
    s3c_cache_dir: Path,
) -> dict[str, Any]:
    """Run Gate D2: Decoupled Szalai axes & Benchmark 4 two-tier re-evaluation (K=1,870)."""
    t0 = time.perf_counter()
    cohorts = list(mode_b_fixture["cohorts"])

    approved_oncology_pids: set[str] = set()
    for coh in cohorts:
        for rec in coh.get("ground_truth_approved", []):
            approved_oncology_pids.add(str(rec["perturbation_id"]))

    axes_by_ctx: dict[str, dict[str, Any]] = {}
    context_audits: dict[str, Any] = {}
    for ctx_id, idx in (("tahoe_solid", tahoe_index), ("k562_aligned", k562_index)):
        axes = compute_decoupled_szalai_axes(
            idx.stage1_csc.tocsr(), idx.gene_vocab, idx.metadata.modality
        )
        axes_by_ctx[ctx_id] = axes
        context_audits[ctx_id] = _audit_decoupled_szalai_context(
            idx, axes, approved_oncology_pids
        )

    indices_by_ctx = {"tahoe_solid": tahoe_index, "k562_aligned": k562_index}
    scorers_by_ctx = {cid: DualSpaceScorer(idx) for cid, idx in indices_by_ctx.items()}
    r2s_dir = s3c_cache_dir / "ranktwosided_mode_b"

    method_order: tuple[str, ...] = (
        "unfiltered",
        "szalai_combined_le_3",
        "acute_stress_z_le_3",
        "prolif_arrest_z_le_3",
        "szalai_combined_le_2",
        "acute_stress_z_le_2",
        "prolif_arrest_z_le_2",
        "sigcom_lincs_top150",
        "sigcom_lincs_full_signature",
    )

    per_cohort_out: dict[str, Any] = {}
    for coh in cohorts:
        cid = str(coh["cohort_id"])
        ctx_id = str(coh["context_id"])
        idx = indices_by_ctx[ctx_id]
        scorer = scorers_by_ctx[ctx_id]
        meta = idx.metadata

        drug_rows = np.asarray(
            [i for i in range(idx.n_perturbations) if meta.modality[i] == "small_molecule"],
            dtype=np.int64,
        )
        all_pids = [meta.perturbation_id[int(r)] for r in drug_rows.tolist()]
        pid_to_all_loc = {pid: i for i, pid in enumerate(all_pids)}

        shared_pids = [pid for pid in all_pids if pid in l1000_bijection.pid_to_uuids]
        shared_all_loc = np.asarray([pid_to_all_loc[pid] for pid in shared_pids], dtype=np.int64)
        shared_global_rows = drug_rows[shared_all_loc]

        up_syms = [str(g) for g, _ in coh["up_genes"]]
        dn_syms = [str(g) for g, _ in coh["down_genes"]]
        sig_q = scorer.signature_query(up_syms, dn_syms, label=cid)
        s1_res = scorer.search(
            sig_q,
            direction="reverse",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=len(all_pids),
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        s1_tau_all = np.zeros(len(all_pids), dtype=np.float64)
        s1_raw_all = np.zeros(len(all_pids), dtype=np.float64)
        for cand in s1_res.candidates:
            loc = pid_to_all_loc[cand.perturbation_id]
            s1_tau_all[loc] = float(cand.tau_score)
            s1_raw_all[loc] = float(cand.stage1_xsum or 0.0)

        s1_tau = s1_tau_all[shared_all_loc]
        s1_raw = s1_raw_all[shared_all_loc]

        z_comb = axes_by_ctx[ctx_id]["szalai_combined"]["z"][shared_global_rows]
        z_stress = axes_by_ctx[ctx_id]["acute_stress_z"]["z"][shared_global_rows]
        z_prolif = axes_by_ctx[ctx_id]["prolif_arrest_z"]["z"][shared_global_rows]

        # Cached SigCom LINCS responses (strictly local, ZERO HTTP!)
        r2s_150_path = r2s_dir / f"{cid}_top_150.json.gz"
        r2s_full_path = r2s_dir / f"{cid}_full.json.gz"
        if not r2s_150_path.is_file() or not r2s_full_path.is_file():
            raise FileNotFoundError(
                f"Cached SigCom LINCS Mode B files missing for {cid}: "
                f"{r2s_150_path}, {r2s_full_path}"
            )
        r2s_150 = s3c._read_json_gz(r2s_150_path)
        r2s_full = s3c._read_json_gz(r2s_full_path)
        lincs_150 = s3c.aggregate_lincs_scores_to_shared_drugs(
            {str(u): float(z) for u, z in r2s_150["scores"]},
            l1000_bijection,
            shared_pids,
            direction="reverse",
            agg="extreme",
        )
        lincs_full = s3c.aggregate_lincs_scores_to_shared_drugs(
            {str(u): float(z) for u, z in r2s_full["scores"]},
            l1000_bijection,
            shared_pids,
            direction="reverse",
            agg="extreme",
        )

        zeros_s = np.zeros(len(shared_pids), dtype=np.float64)

        def _pheno_bundle(
            rel_mask: NDArray[np.bool_] | None,
            tau_v: NDArray[np.float64] = s1_tau,
            raw_v: NDArray[np.float64] = s1_raw,
        ) -> dict[str, Any]:
            if rel_mask is None:
                auc_sc = -tau_v
            else:
                auc_sc = np.where(rel_mask, -1000.0 - tau_v, 1000.0 - tau_v)
            return {
                "auroc_scores": auc_sc,
                "sort_primary": tau_v,
                "sort_secondary": raw_v,
                "relegate_mask": rel_mask,
                "strict_sign_mask": tau_v < 0.0,
            }

        bundles: dict[str, dict[str, Any]] = {
            "unfiltered": _pheno_bundle(None),
            "szalai_combined_le_3": _pheno_bundle(z_comb > float(STRESS_HIGH_Z)),
            "acute_stress_z_le_3": _pheno_bundle(z_stress > float(STRESS_HIGH_Z)),
            "prolif_arrest_z_le_3": _pheno_bundle(z_prolif > float(STRESS_HIGH_Z)),
            "szalai_combined_le_2": _pheno_bundle(z_comb > float(STRESS_ALERT_Z)),
            "acute_stress_z_le_2": _pheno_bundle(z_stress > float(STRESS_ALERT_Z)),
            "prolif_arrest_z_le_2": _pheno_bundle(z_prolif > float(STRESS_ALERT_Z)),
            "sigcom_lincs_top150": {
                "auroc_scores": -lincs_150,
                "sort_primary": lincs_150,
                "sort_secondary": zeros_s,
                "relegate_mask": None,
                "strict_sign_mask": lincs_150 < 0.0,
            },
            "sigcom_lincs_full_signature": {
                "auroc_scores": -lincs_full,
                "sort_primary": lincs_full,
                "sort_secondary": zeros_s,
                "relegate_mask": None,
                "strict_sign_mask": lincs_full < 0.0,
            },
        }

        shared_pid_set = set(shared_pids)
        app_pos = {str(x["perturbation_id"]) for x in coh["ground_truth_approved"]} & shared_pid_set
        p3_pos = {
            str(x["perturbation_id"]) for x in coh["ground_truth_phase3_plus"]
        } & shared_pid_set

        by_tier: dict[str, dict[str, Any]] = {}
        top25_by_method: dict[str, list[int]] = {}
        for tier_name, pos_set in (("approved", app_pos), ("phase3_plus", p3_pos)):
            by_tier[tier_name] = {}
            for m_name in method_order:
                b = bundles[m_name]
                res_m, top25_loc = s3c.evaluate_mode_b_method_on_universe(
                    universe_ids=shared_pids,
                    positive_ids=pos_set,
                    auroc_scores=b["auroc_scores"],
                    sort_primary=b["sort_primary"],
                    sort_secondary=b["sort_secondary"],
                    relegate_mask=b["relegate_mask"],
                    strict_sign_eligible_mask=b["strict_sign_mask"],
                )
                by_tier[tier_name][m_name] = res_m
                if tier_name == "phase3_plus":
                    top25_by_method[m_name] = top25_loc

        top25_audit = {
            m_name: _audit_top25_decoupled_confounders(
                top25_local=top25_by_method[m_name],
                shared_pids=shared_pids,
                context_index=idx,
                z_comb_shared=z_comb,
                z_stress_shared=z_stress,
                z_prolif_shared=z_prolif,
                approved_pids=app_pos,
                phase3_plus_pids=p3_pos,
            )
            for m_name in method_order
        }

        per_cohort_out[cid] = {
            "cohort_id": cid,
            "context_id": ctx_id,
            "lineage_group": coh["lineage_group"],
            "n_universe": len(shared_pids),
            "n_approved": len(app_pos),
            "n_phase3_plus": len(p3_pos),
            "shared_drug_universe": by_tier,
            "top25_confounder_audit": top25_audit,
        }

    # Macro-averages over all_7_cohorts, solid_tumors_5, myeloid_leukemias_2
    groups = {
        "all_7_cohorts": [c["cohort_id"] for c in cohorts],
        "solid_tumors_5": [
            c["cohort_id"] for c in cohorts if c["lineage_group"] == "solid_tumors_5"
        ],
        "myeloid_leukemias_2": [
            c["cohort_id"] for c in cohorts if c["lineage_group"] == "myeloid_leukemias_2"
        ],
    }
    ret_keys = (
        "auroc",
        "best_rank",
        "median_rank",
        "median_percentile",
        "hit_at_25",
        "hit_at_50",
        "recall_at_25",
        "recall_at_50",
    )
    audit_keys = (
        "n_top25_indicated_approved",
        "n_top25_indicated_phase3_plus",
        "frac_unindicated_cytotoxic_moa",
        "frac_unindicated_szalai_combined_z_gt_2",
        "frac_unindicated_szalai_combined_z_gt_3",
        "frac_unindicated_acute_stress_z_gt_2",
        "frac_unindicated_acute_stress_z_gt_3",
        "frac_unindicated_prolif_arrest_z_gt_2",
        "frac_unindicated_prolif_arrest_z_gt_3",
    )

    macro_summary: dict[str, Any] = {}
    for g_name, cids in groups.items():
        g_tiers: dict[str, Any] = {}
        for tier_name in ("approved", "phase3_plus"):
            g_tiers[tier_name] = {
                m_name: s3c._macro_average_dicts(
                    [per_cohort_out[c]["shared_drug_universe"][tier_name][m_name] for c in cids],
                    ret_keys,
                )
                for m_name in method_order
            }
        g_audit = {
            m_name: s3c._macro_average_dicts(
                [per_cohort_out[c]["top25_confounder_audit"][m_name] for c in cids],
                audit_keys,
            )
            for m_name in method_order
        }
        macro_summary[g_name] = {
            "cohort_ids": cids,
            "retrieval": g_tiers,
            "top25_confounder_audit": g_audit,
        }

    return {
        "part": "gate_d2_szalai_decoupling_benchmark4",
        "n_shared_drugs_universe": len(l1000_bijection.pid_to_uuids),
        "methods_compared": list(method_order),
        "fairness_policy": (
            "Strict two-tier full-permutation relegation via "
            "run_s3c_external_benchmarks.evaluate_mode_b_method_on_universe; "
            "flagged drugs are relegated below unflagged rather than dropped from U or |P|."
        ),
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "context_szalai_axis_audits": context_audits,
        "macro_summaries": macro_summary,
        "per_cohort": per_cohort_out,
    }


def run_gate_d(
    *,
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    controls_path: Path | None,
    l1000_bijection: s3c.SharedDrugBijection,
    mode_b_fixture: Mapping[str, Any],
    s3c_cache_dir: Path,
) -> dict[str, Any]:
    """Run Gate D (D1 Mode C Moderation + D2 Szalai Decoupling)."""
    t0 = time.perf_counter()
    print("  [Gate D] Running D1 (Moderated Mode C)...", flush=True)
    d1 = run_gate_d1_mode_c(
        tahoe_index=tahoe_index, k562_index=k562_index, controls_path=controls_path
    )
    print("  [Gate D] Running D2 (Szalai Decoupling in Benchmark 4)...", flush=True)
    d2 = run_gate_d2_szalai_decoupling(
        tahoe_index=tahoe_index,
        k562_index=k562_index,
        l1000_bijection=l1000_bijection,
        mode_b_fixture=mode_b_fixture,
        s3c_cache_dir=s3c_cache_dir,
    )
    return {
        "gate": "gate_d_mode_c_and_szalai_decoupling",
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "d1_moderated_mode_c": d1,
        "d2_szalai_decoupling_benchmark4": d2,
    }


# ---------------------------------------------------------------------------
# Gate E — Experimental-First Pilot (Tahoe-100M + Replogle + Licenses)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TahoeCatalogMatrix:
    """Continuous experimental Tahoe-100M catalog (ZERO ``stage1_ranks.npz``)."""

    label: str
    drugs: tuple[str, ...]
    genes: tuple[str, ...]
    lfc_f16: NDArray[np.float16]
    obs_counts: tuple[int, ...]


@dataclass(frozen=True)
class ReplogleBulkDataset:
    """Parsed Replogle et al. 2022 bulk CRISPRi dataset with promoter deduplication."""

    dataset_name: str
    perturbed_genes: tuple[str, ...]
    var_genes: tuple[str, ...]
    var_ensembl_ids: tuple[str, ...]
    matrix_f32: NDArray[np.float32]
    n_obs_raw: int
    n_obs_core_control: int
    n_obs_non_targeting_excluded: int
    n_obs_retained: int
    n_obs_unique_genes: int
    n_obs_multi_promoter_genes: int
    n_var_raw: int
    n_var_unique_genes: int
    n_var_duplicate_symbols_merged: int
    n_raw_nonfinite_entries: int = 0
    n_raw_nan_entries: int = 0
    n_raw_inf_entries: int = 0
    nonfinite_gene_counts: tuple[tuple[str, int], ...] = ()


def load_tahoe_cell_line_map(cell_line_meta_path: Path) -> dict[str, tuple[str, str]]:
    """Deduplicate ``cell_line_metadata.parquet`` by Cellosaur ID -> ``(cell_name, Organ)``."""
    table = pq.read_table(
        cell_line_meta_path,
        columns=["Cell_ID_Cellosaur", "cell_name", "Organ"],
        use_threads=False,
    )
    out: dict[str, tuple[str, str]] = {}
    for cid_raw, cname_raw, org_raw in zip(
        table["Cell_ID_Cellosaur"].to_pylist(),
        table["cell_name"].to_pylist(),
        table["Organ"].to_pylist(),
        strict=True,
    ):
        cid = str(cid_raw or "").strip()
        if cid and cid not in out:
            out[cid] = (str(cname_raw or "").strip(), str(org_raw or "UNKNOWN").strip())
    del table
    pa.default_memory_pool().release_unused()
    return out


def aggregate_tahoe_cell_eval_plates(
    plate_paths: Sequence[Path],
    cell_line_map: Mapping[str, tuple[str, str]],
    *,
    target_doses: Sequence[float] = TAHOE_TARGET_DOSES,
    target_organs: Sequence[str] = TAHOE_TARGET_ORGANS,
) -> dict[str, Any]:
    """Stream ``plate_plate{1..14}.parquet`` plate-by-plate into pan-solid & organ matrices."""
    t0 = time.perf_counter()
    target_organ_set = set(target_organs)

    gene_cols: tuple[str, ...] | None = None
    pan_sums: dict[tuple[str, float], NDArray[np.float64]] = {}
    pan_counts: dict[tuple[str, float], int] = {}
    org_sums: dict[tuple[str, str, float], NDArray[np.float64]] = {}
    org_counts: dict[tuple[str, str, float], int] = {}
    obs_lines_by_organ: dict[str, set[str]] = {}
    all_obs_lines: set[str] = set()
    n_rows_total = 0
    n_rows_skipped_vehicle = 0
    n_rows_unparsed = 0
    total_plate_bytes = 0

    for plate_path in plate_paths:
        total_plate_bytes += int(plate_path.stat().st_size)
        pf = pq.ParquetFile(plate_path)
        cols = [c for c in pf.schema_arrow.names if c not in ("cell_line", "treatment")]
        cols_tuple = tuple(str(c).strip().upper() for c in cols)
        if gene_cols is None:
            gene_cols = cols_tuple
        elif cols_tuple != gene_cols:
            raise ValueError(f"Gene column mismatch in {plate_path.name}")
        g = len(cols)

        for batch in pf.iter_batches(batch_size=512):
            cls_list = batch.column("cell_line").to_pylist()
            tr_list = batch.column("treatment").to_pylist()
            # Extract (B, G) float64 numeric block cleanly.
            mat = np.empty((batch.num_rows, g), dtype=np.float64)
            for j, cname in enumerate(cols):
                mat[:, j] = batch.column(cname).to_numpy(zero_copy_only=False)

            for row_i in range(batch.num_rows):
                n_rows_total += 1
                cl_id = str(cls_list[row_i] or "").strip()
                all_obs_lines.add(cl_id)
                _cname, organ = cell_line_map.get(cl_id, (cl_id, "UNKNOWN"))
                obs_lines_by_organ.setdefault(organ, set()).add(cl_id)

                try:
                    parsed = ast.literal_eval(str(tr_list[row_i]))
                    if not isinstance(parsed, (list, tuple)) or len(parsed) != 1:
                        n_rows_unparsed += 1
                        continue
                    drug_raw, conc_raw, _unit = parsed[0]
                    drug_name = str(drug_raw).strip()
                    dose_um = round(float(conc_raw), 6)
                except Exception:
                    n_rows_unparsed += 1
                    continue

                if not drug_name or drug_name.upper() in TAHOE_BARE_VEHICLE_NAMES:
                    n_rows_skipped_vehicle += 1
                    continue

                row_vec = mat[row_i]
                if not bool(np.all(np.isfinite(row_vec))):
                    continue

                pkey = (drug_name, dose_um)
                if pkey in pan_sums:
                    pan_sums[pkey] += row_vec
                    pan_counts[pkey] += 1
                else:
                    pan_sums[pkey] = row_vec.copy()
                    pan_counts[pkey] = 1

                if organ in target_organ_set:
                    okey = (organ, drug_name, dose_um)
                    if okey in org_sums:
                        org_sums[okey] += row_vec
                        org_counts[okey] += 1
                    else:
                        org_sums[okey] = row_vec.copy()
                        org_counts[okey] = 1

        del pf
        pa.default_memory_pool().release_unused()

    if gene_cols is None:
        raise ValueError("No Tahoe cell_eval plates provided")
    g_dim = len(gene_cols)

    # Assemble per-dose pan-solid catalogs (float16).
    per_dose: dict[float, TahoeCatalogMatrix] = {}
    dose_means_by_drug: dict[str, list[tuple[NDArray[np.float64], int]]] = {}
    for dose_um in target_doses:
        d_f = round(float(dose_um), 6)
        drugs_d = sorted(drug for (drug, d) in pan_sums if d == d_f)
        arr = np.empty((len(drugs_d), g_dim), dtype=np.float16)
        cnts: list[int] = []
        for idx_i, drug in enumerate(drugs_d):
            cnt = pan_counts[(drug, d_f)]
            mean_v = pan_sums[(drug, d_f)] / float(cnt)
            arr[idx_i] = mean_v.astype(np.float16)
            cnts.append(cnt)
            dose_means_by_drug.setdefault(drug, []).append((mean_v, cnt))
        per_dose[d_f] = TahoeCatalogMatrix(
            label=f"pan_solid_{d_f}uM",
            drugs=tuple(drugs_d),
            genes=gene_cols,
            lfc_f16=arr,
            obs_counts=tuple(cnts),
        )

    # Pan-solid all_doses: equal-weight mean across each drug's available dose-level means.
    all_drugs = sorted(dose_means_by_drug.keys())
    all_arr = np.empty((len(all_drugs), g_dim), dtype=np.float16)
    all_cnts: list[int] = []
    for idx_i, drug in enumerate(all_drugs):
        entries = dose_means_by_drug[drug]
        stacked = np.mean([v for v, _c in entries], axis=0)
        all_arr[idx_i] = stacked.astype(np.float16)
        all_cnts.append(sum(c for _v, c in entries))
    pan_all_doses = TahoeCatalogMatrix(
        label="pan_solid_all_doses",
        drugs=tuple(all_drugs),
        genes=gene_cols,
        lfc_f16=all_arr,
        obs_counts=tuple(all_cnts),
    )

    # Organ-specific catalogs (Adjustment #2: 0 lines -> None cleanly, never silent zeros/NaN!)
    organ_catalogs: dict[str, TahoeCatalogMatrix | None] = {}
    organ_coverage: dict[str, Any] = {}
    meta_lines_by_organ: dict[str, list[str]] = {}
    for cid, (_cn, org) in cell_line_map.items():
        meta_lines_by_organ.setdefault(org, []).append(cid)

    for org in target_organs:
        obs_cls = sorted(obs_lines_by_organ.get(org, set()))
        organ_coverage[org] = {
            "n_lines_in_metadata": len(meta_lines_by_organ.get(org, ())),
            "n_lines_in_cell_eval": len(obs_cls),
            "observed_cell_lines": [
                {"cell_line_id": cid, "cell_name": cell_line_map.get(cid, (cid, org))[0]}
                for cid in obs_cls
            ],
        }
        if not obs_cls:
            organ_catalogs[org] = None
            continue

        target_dose_set = {round(float(d), 6) for d in target_doses}
        org_dose_means: dict[str, list[tuple[NDArray[np.float64], int]]] = {}
        for (o_k, drug, d_f), s_vec in org_sums.items():
            if o_k != org or d_f not in target_dose_set:
                continue
            cnt = org_counts[(o_k, drug, d_f)]
            org_dose_means.setdefault(drug, []).append((s_vec / float(cnt), cnt))

        o_drugs = sorted(org_dose_means.keys())
        if not o_drugs:
            organ_catalogs[org] = None
            continue
        o_arr = np.empty((len(o_drugs), g_dim), dtype=np.float16)
        o_cnts: list[int] = []
        for idx_i, drug in enumerate(o_drugs):
            entries = org_dose_means[drug]
            o_arr[idx_i] = np.mean([v for v, _c in entries], axis=0).astype(np.float16)
            o_cnts.append(sum(c for _v, c in entries))
        organ_catalogs[org] = TahoeCatalogMatrix(
            label=f"organ_{org.lower()}_all_doses",
            drugs=tuple(o_drugs),
            genes=gene_cols,
            lfc_f16=o_arr,
            obs_counts=tuple(o_cnts),
        )

    all_organs_observed_counts = {
        org: len(cls_set) for org, cls_set in sorted(obs_lines_by_organ.items())
    }

    return {
        "gene_vocab": gene_cols,
        "per_dose": per_dose,
        "pan_all_doses": pan_all_doses,
        "organ_catalogs": organ_catalogs,
        "organ_coverage_audit": {
            "n_cell_lines_observed_total": len(all_obs_lines),
            "all_organs_observed_line_counts": all_organs_observed_counts,
            "target_5_organs": organ_coverage,
        },
        "ingest_summary": {
            "n_plates": len(plate_paths),
            "total_plate_bytes": int(total_plate_bytes),
            "n_rows_total": int(n_rows_total),
            "n_rows_skipped_vehicle": int(n_rows_skipped_vehicle),
            "n_rows_unparsed": int(n_rows_unparsed),
            "n_unique_drugs_all_doses": len(all_drugs),
            "n_drugs_per_dose": {str(d): len(cat.drugs) for d, cat in per_dose.items()},
            "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        },
    }


def audit_tahoe_scale_vs_dmso_basal(
    pan_all_doses: TahoeCatalogMatrix,
    dmso_centroids_path: Path,
) -> dict[str, Any]:
    """Adjustment #1: Inspect ``cell_eval`` delta dispersion vs DMSO basal expression."""
    table = pq.read_table(dmso_centroids_path, use_threads=False)
    dmso_gene_cols = [c for c in table.column_names if c not in ("cell_line_id", "plate")]
    dmso_col_map = {str(c).strip().upper(): c for c in dmso_gene_cols}

    aligned_genes: list[str] = []
    pan_cols: list[int] = []
    dmso_means_list: list[float] = []
    dmso_stds_list: list[float] = []

    for j, g in enumerate(pan_all_doses.genes):
        orig_c = dmso_col_map.get(g)
        if orig_c is None:
            continue
        col_vals = np.asarray(table[orig_c].to_numpy(zero_copy_only=False), dtype=np.float64)
        aligned_genes.append(g)
        pan_cols.append(j)
        dmso_means_list.append(float(np.mean(col_vals)))
        dmso_stds_list.append(float(np.std(col_vals)))

    n_dmso_rows = int(table.num_rows)
    del table
    pa.default_memory_pool().release_unused()

    dmso_mean = np.asarray(dmso_means_list, dtype=np.float64)
    dmso_std = np.asarray(dmso_stds_list, dtype=np.float64)
    pan_f64 = np.asarray(pan_all_doses.lfc_f16[:, pan_cols], dtype=np.float64)

    delta_std = np.std(pan_f64, axis=0)
    delta_var = np.var(pan_f64, axis=0)
    delta_med = np.median(pan_f64, axis=0)
    delta_mad = np.median(np.abs(pan_f64 - delta_med[None, :]), axis=0)
    delta_mean_abs = np.mean(np.abs(pan_f64), axis=0)

    top10_var_idx = np.argsort(-delta_var)[:10]
    top10_highest_var = [
        {
            "rank": r_i + 1,
            "gene": aligned_genes[int(idx)],
            "delta_std": rb._safe_float(delta_std[int(idx)]),
            "delta_var": rb._safe_float(delta_var[int(idx)]),
            "delta_mad": rb._safe_float(delta_mad[int(idx)]),
            "dmso_mean_expr": rb._safe_float(dmso_mean[int(idx)]),
            "dmso_std_expr": rb._safe_float(dmso_std[int(idx)]),
        }
        for r_i, idx in enumerate(top10_var_idx.tolist())
    ]

    return {
        "n_dmso_centroid_rows": n_dmso_rows,
        "n_genes_aligned": len(aligned_genes),
        "dmso_mean_expr_summary": rb._summarize_1d(dmso_mean),
        "cell_eval_delta_std_summary": rb._summarize_1d(delta_std),
        "cell_eval_delta_mad_summary": rb._summarize_1d(delta_mad),
        "correlations_with_dmso_mean_expr": {
            "delta_std": {
                "pearson": rb._safe_float(rb._safe_pearson_pair(delta_std, dmso_mean)),
                "spearman": rb._safe_float(rb._safe_spearman_pair(delta_std, dmso_mean)),
            },
            "delta_var": {
                "pearson": rb._safe_float(rb._safe_pearson_pair(delta_var, dmso_mean)),
                "spearman": rb._safe_float(rb._safe_spearman_pair(delta_var, dmso_mean)),
            },
            "delta_mad": {
                "pearson": rb._safe_float(rb._safe_pearson_pair(delta_mad, dmso_mean)),
                "spearman": rb._safe_float(rb._safe_spearman_pair(delta_mad, dmso_mean)),
            },
            "delta_mean_abs": {
                "pearson": rb._safe_float(rb._safe_pearson_pair(delta_mean_abs, dmso_mean)),
                "spearman": rb._safe_float(rb._safe_spearman_pair(delta_mean_abs, dmso_mean)),
            },
        },
        "top10_highest_variance_genes": top10_highest_var,
    }


def extract_moa_classes_from_labels(
    labels: Sequence[str | None],
    *,
    min_class_size: int = 2,
    exclude_set: frozenset[str] = TAHOE_UNINFORMATIVE_MOAS,
) -> dict[str, list[int]]:
    """Build qualifying MoA class -> local indices excluding uninformative labels."""
    n_pool = len(labels)
    raw: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        if lbl is None:
            continue
        norm = lbl.strip().lower()
        if not norm or norm in exclude_set:
            continue
        raw.setdefault(norm, []).append(i)
    return {
        cls_name: members
        for cls_name, members in sorted(raw.items())
        if len(members) >= min_class_size and len(members) < n_pool
    }


def _decode_h5_str_array(raw: Any) -> list[str]:
    """Decode an HDF5 string/bytes/object 1D array into Python ``str`` list."""
    out: list[str] = []
    for item in raw:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8", errors="replace"))
        elif isinstance(item, np.bytes_):
            out.append(item.tobytes().decode("utf-8", errors="replace"))
        else:
            out.append(str(item))
    return out


def _read_anndata_str_column(group: Any, col_name: str) -> list[str]:
    """Read string/categorical column supporting legacy ``__categories`` & modern AnnData."""
    h5py = _import_h5py()
    obj = group[col_name]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = _decode_h5_str_array(obj["categories"][:])
        codes = np.asarray(obj["codes"][:], dtype=np.int64)
        return [cats[int(c)] if 0 <= int(c) < len(cats) else "" for c in codes.tolist()]

    if "__categories" in group and col_name in group["__categories"]:
        cats = _decode_h5_str_array(group["__categories"][col_name][:])
        codes = np.asarray(obj[:], dtype=np.int64)
        return [cats[int(c)] if 0 <= int(c) < len(cats) else "" for c in codes.tolist()]

    return _decode_h5_str_array(obj[:])


def parse_replogle_obs_gene_symbol(raw_label: str) -> str | None:
    """Parse HGNC gene symbol from Replogle ``{id}_{SYMBOL}_{PROMOTER}_{ENSG|nan}``."""
    cleaned = raw_label.strip()
    if not cleaned or "non-targeting" in cleaned.lower():
        return None
    parts = cleaned.split("_")
    if len(parts) >= 4 and (
        parts[-1].upper().startswith("ENSG")
        or parts[-1].upper().startswith("ENSMUSG")
        or parts[-1].lower() == "nan"
    ):
        sym = "_".join(parts[1:-2]).strip().upper()
        return sym or None
    if len(parts) >= 2:
        sym = parts[1].strip().upper()
        return sym or None
    return cleaned.upper() or None


def read_replogle_h5ad(path: Path, *, dataset_name: str | None = None) -> ReplogleBulkDataset:
    """Read a Replogle et al. 2022 normalized bulk ``.h5ad`` via lazy ``h5py``.

    Supports legacy AnnData 0.1.0 ``var/__categories/gene_name`` as well as modern
    categorical groups and plain string datasets; excludes ``core_control`` and
    ``non-targeting`` rows; aggregates multiple promoter transcripts per gene and any
    duplicate ``var`` symbols by deterministic unweighted mean.
    """
    h5py = _import_h5py()
    with h5py.File(path, "r") as fh:
        x_raw = np.asarray(fh["X"][:], dtype=np.float64)
        obs = fh["obs"]
        var = fh["var"]

        obs_labels = _read_anndata_str_column(obs, "gene_transcript")
        if "core_control" in obs:
            core_ctrl = np.asarray(obs["core_control"][:], dtype=np.bool_)
        else:
            core_ctrl = np.zeros(len(obs_labels), dtype=np.bool_)

        var_names_raw = _read_anndata_str_column(var, "gene_name")
        var_ids_raw = (
            _read_anndata_str_column(var, "gene_id")
            if "gene_id" in var
            else ["" for _ in var_names_raw]
        )

    n_obs_raw, n_var_raw = x_raw.shape
    if len(obs_labels) != n_obs_raw or len(var_names_raw) != n_var_raw:
        raise ValueError(
            f"Shape mismatch in {path}: X={x_raw.shape}, obs={len(obs_labels)}, "
            f"var={len(var_names_raw)}"
        )

    # Audit and sanitize upstream non-finite entries (e.g. RPE1 zero-std +inf in ATF3/CCL2).
    bad_mask = ~np.isfinite(x_raw)
    n_bad = int(bad_mask.sum())
    n_nan = int(np.isnan(x_raw).sum())
    n_inf = int(np.isinf(x_raw).sum())
    nonfinite_by_gene: dict[str, int] = {}
    if n_bad > 0:
        bad_cols = np.flatnonzero(bad_mask.any(axis=0))
        for col_j in bad_cols.tolist():
            g_sym = var_names_raw[col_j].strip().upper() or f"COL_{col_j}"
            nonfinite_by_gene[g_sym] = nonfinite_by_gene.get(g_sym, 0) + int(
                bad_mask[:, col_j].sum()
            )
        x_raw = np.where(bad_mask, 0.0, x_raw)

    # Deduplicate var columns by uppercase HGNC symbol (deterministic unweighted mean).
    var_groups: dict[str, list[int]] = {}
    var_order: list[str] = []
    var_first_ensg: dict[str, str] = {}
    for j, (raw_g, raw_ensg) in enumerate(zip(var_names_raw, var_ids_raw, strict=True)):
        sym = raw_g.strip().upper()
        if not sym:
            continue
        if sym not in var_groups:
            var_order.append(sym)
            var_groups[sym] = []
            var_first_ensg[sym] = raw_ensg.strip()
        var_groups[sym].append(j)

    n_var_unique = len(var_order)
    n_var_dups = n_var_raw - n_var_unique
    if n_var_dups == 0 and len(var_order) == n_var_raw:
        x_var = x_raw
    else:
        x_var = np.empty((n_obs_raw, n_var_unique), dtype=np.float64)
        for new_j, sym in enumerate(var_order):
            cols = var_groups[sym]
            if len(cols) == 1:
                x_var[:, new_j] = x_raw[:, cols[0]]
            else:
                x_var[:, new_j] = np.mean(x_raw[:, cols], axis=1)

    # Filter obs controls & aggregate multi-promoter transcripts per perturbed gene.
    n_core_ctrl = int(np.sum(core_ctrl))
    n_excl = 0
    obs_groups: dict[str, list[int]] = {}
    for i, (raw_lbl, is_cc) in enumerate(zip(obs_labels, core_ctrl.tolist(), strict=True)):
        if is_cc or "non-targeting" in raw_lbl.lower():
            n_excl += 1
            continue
        sym = parse_replogle_obs_gene_symbol(raw_lbl)
        if sym is None:
            n_excl += 1
            continue
        obs_groups.setdefault(sym, []).append(i)

    pert_genes = sorted(obs_groups.keys())
    n_multi_prom = sum(1 for rows in obs_groups.values() if len(rows) > 1)
    n_retained = sum(len(rows) for rows in obs_groups.values())
    mat_out = np.empty((len(pert_genes), n_var_unique), dtype=np.float32)
    for new_i, sym in enumerate(pert_genes):
        rows = obs_groups[sym]
        if len(rows) == 1:
            mat_out[new_i] = x_var[rows[0]].astype(np.float32)
        else:
            mat_out[new_i] = np.mean(x_var[rows], axis=0).astype(np.float32)

    if not bool(np.all(np.isfinite(mat_out))):
        raise ValueError(f"Non-finite values detected after reading {path}")

    return ReplogleBulkDataset(
        dataset_name=dataset_name or path.stem,
        perturbed_genes=tuple(pert_genes),
        var_genes=tuple(var_order),
        var_ensembl_ids=tuple(var_first_ensg[g] for g in var_order),
        matrix_f32=mat_out,
        n_obs_raw=int(n_obs_raw),
        n_obs_core_control=n_core_ctrl,
        n_obs_non_targeting_excluded=n_excl,
        n_obs_retained=n_retained,
        n_obs_unique_genes=len(pert_genes),
        n_obs_multi_promoter_genes=n_multi_prom,
        n_var_raw=int(n_var_raw),
        n_var_unique_genes=n_var_unique,
        n_var_duplicate_symbols_merged=n_var_dups,
        n_raw_nonfinite_entries=n_bad,
        n_raw_nan_entries=n_nan,
        n_raw_inf_entries=n_inf,
        nonfinite_gene_counts=tuple(sorted(nonfinite_by_gene.items())),
    )


def _evaluate_dose_response_subset(
    drugs: Sequence[str],
    per_dose: Mapping[float, TahoeCatalogMatrix],
) -> dict[str, Any]:
    """Compute dose-response monotonicity (``0.05 -> 0.5 -> 5.0 uM``) for ``drugs``."""
    n = len(drugs)
    if n == 0:
        return {"n_drugs": 0}

    dose_idx_maps = {d: {nm: i for i, nm in enumerate(cat.drugs)} for d, cat in per_dose.items()}
    mats: dict[float, NDArray[np.float64]] = {}
    z_mats: dict[float, NDArray[np.float64]] = {}
    l2_norms: dict[float, NDArray[np.float64]] = {}
    l1_norms: dict[float, NDArray[np.float64]] = {}

    for d in TAHOE_TARGET_DOSES:
        rows = np.asarray([dose_idx_maps[d][nm] for nm in drugs], dtype=np.int64)
        arr = np.asarray(per_dose[d].lfc_f16[rows], dtype=np.float64)
        mats[d] = arr
        z_mats[d] = standardize_stage2_matrix(arr, mode="row_robust_zscore")
        l2_norms[d] = np.linalg.norm(arr, axis=1)
        l1_norms[d] = np.sum(np.abs(arr), axis=1)

    l2_005, l2_05, l2_5 = l2_norms[0.05], l2_norms[0.5], l2_norms[5.0]
    l1_005, l1_05, l1_5 = l1_norms[0.05], l1_norms[0.5], l1_norms[5.0]

    def _pair_cos(a: NDArray[np.float64], b: NDArray[np.float64]) -> dict[str, float | int]:
        num = np.einsum("ij,ij->i", a, b)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + COSINE_EPS
        return rb._summarize_1d(np.clip(num / den, -1.0, 1.0))

    def _wilcoxon_low_less_high(
        low_vals: Sequence[float],
        high_vals: Sequence[float],
    ) -> dict[str, float | int]:
        raw = rb._safe_wilcoxon_less(low_vals, high_vals)
        return {
            "n_pairs": raw["n_pairs"],
            "n_nonzero": raw["n_nonzero"],
            "n_increased_with_dose": raw["n_improved"],
            "n_tied": raw["n_tied"],
            "n_decreased_with_dose": raw["n_worsened"],
            "median_delta_low_minus_high": raw["median_delta_aligned_minus_misaligned"],
            "mean_delta_low_minus_high": raw["mean_delta_aligned_minus_misaligned"],
            "statistic": raw["statistic"],
            "pvalue_one_sided_less": raw["pvalue_one_sided_less"],
        }

    eps_r = 1e-12
    return {
        "n_drugs": n,
        "l2_norm_summary": {
            "0.05_uM": rb._summarize_1d(l2_005),
            "0.5_uM": rb._summarize_1d(l2_05),
            "5.0_uM": rb._summarize_1d(l2_5),
        },
        "l1_norm_summary": {
            "0.05_uM": rb._summarize_1d(l1_005),
            "0.5_uM": rb._summarize_1d(l1_05),
            "5.0_uM": rb._summarize_1d(l1_5),
        },
        "l2_monotonicity": {
            "strict_005_lt_05_lt_5_rate": rb._safe_float(
                np.mean((l2_005 < l2_05) & (l2_05 < l2_5))
            ),
            "gt_5_over_005_rate": rb._safe_float(np.mean(l2_5 > l2_005)),
            "gt_05_over_005_rate": rb._safe_float(np.mean(l2_05 > l2_005)),
            "gt_5_over_05_rate": rb._safe_float(np.mean(l2_5 > l2_05)),
            "median_fold_05_over_005": rb._safe_float(np.median(l2_05 / (l2_005 + eps_r))),
            "median_fold_5_over_05": rb._safe_float(np.median(l2_5 / (l2_05 + eps_r))),
            "median_fold_5_over_005": rb._safe_float(np.median(l2_5 / (l2_005 + eps_r))),
            "wilcoxon_005_less_05": _wilcoxon_low_less_high(l2_005.tolist(), l2_05.tolist()),
            "wilcoxon_05_less_5": _wilcoxon_low_less_high(l2_05.tolist(), l2_5.tolist()),
            "wilcoxon_005_less_5": _wilcoxon_low_less_high(l2_005.tolist(), l2_5.tolist()),
        },
        "l1_monotonicity": {
            "strict_005_lt_05_lt_5_rate": rb._safe_float(
                np.mean((l1_005 < l1_05) & (l1_05 < l1_5))
            ),
            "gt_5_over_005_rate": rb._safe_float(np.mean(l1_5 > l1_005)),
            "median_fold_5_over_005": rb._safe_float(np.median(l1_5 / (l1_005 + eps_r))),
        },
        "cross_dose_cosine_raw_delta": {
            "0.05_vs_0.5": _pair_cos(mats[0.05], mats[0.5]),
            "0.5_vs_5.0": _pair_cos(mats[0.5], mats[5.0]),
            "0.05_vs_5.0": _pair_cos(mats[0.05], mats[5.0]),
        },
        "cross_dose_cosine_robust_z": {
            "0.05_vs_0.5": _pair_cos(z_mats[0.05], z_mats[0.5]),
            "0.5_vs_5.0": _pair_cos(z_mats[0.5], z_mats[5.0]),
            "0.05_vs_5.0": _pair_cos(z_mats[0.05], z_mats[5.0]),
        },
    }


def _evaluate_continuous_mode_a_pilot(
    *,
    panel_specs: Sequence[rb.Benchmark2QuerySpec],
    query_matrix_by_source: Mapping[str, Mapping[str, NDArray[np.float64]]],
    drug_lfc_f16: NDArray[np.float16],
    drug_pids: Sequence[str],
    inhibitor_to_pid: Mapping[str, str],
    top_ns: Sequence[int] = (150,),
    reference_stage1_scores: Mapping[str, Mapping[str, float]] | None = None,
    reference_stage1_tie: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate Mode A B2 retrieval on an EXACT shared gene intersection (ZERO zero-padding)."""
    n_drugs, n_genes = drug_lfc_f16.shape
    pid_set = set(drug_pids)

    # Filter panel to genes present in ALL query sources and with >=1 inhibitor in drug_pids.
    active_panel: list[rb.Benchmark2QuerySpec] = []
    inh_to_items: dict[str, tuple[str, ...]] = {}
    for spec in panel_specs:
        if not all(spec.gene in qmap for qmap in query_matrix_by_source.values()):
            continue
        found_inhs: list[str] = []
        for inh in spec.inhibitors:
            pid = inhibitor_to_pid.get(inh)
            if pid is not None and pid in pid_set:
                inh_to_items[inh] = (pid,)
                found_inhs.append(inh)
        if found_inhs:
            active_panel.append(
                rb.Benchmark2QuerySpec(
                    gene=spec.gene,
                    table_row=spec.table_row,
                    table_label=spec.table_label,
                    axis_id=spec.axis_id,
                    axis_label=spec.axis_label,
                    inhibitors=tuple(found_inhs),
                    pathway=spec.pathway,
                )
            )

    if not active_panel or n_drugs < 2 or n_genes < 2:
        return {
            "n_intersected_genes": int(n_genes),
            "n_drugs_pool": int(n_drugs),
            "n_b2_genes_covered": len(active_panel),
            "n_b2_axes_covered": len({s.axis_id for s in active_panel}),
            "n_inhibitors_covered": len(inh_to_items),
            "covered_b2_genes": [s.gene for s in active_panel],
            "covered_inhibitors": sorted(inh_to_items.keys()),
            "results": {},
        }

    # Build real empirical drug x drug null strictly on the intersected gene vocabulary!
    null_state = build_continuous_stage2_nulls(
        drug_lfc_f16, mode="row_robust_zscore", top_ns=top_ns, sample_cols=min(64, n_drugs)
    )
    z_drugs = null_state["z_mat"]
    grid_f64 = null_state["quantile_grid_f64"]

    results_out: dict[str, Any] = {}
    for src_name, q_map in query_matrix_by_source.items():
        src_res: dict[str, Any] = {}
        for top_n in top_ns:
            n_int = int(top_n)
            m_xsum = null_state["metrics"][f"stage2_xsum_n{n_int}"]
            m_xcos = null_state["metrics"][f"stage2_xcos_n{n_int}"]
            xsum_tau_dict: dict[str, dict[str, float]] = {}
            xsum_raw_dict: dict[str, dict[str, float]] = {}
            xcos_tau_dict: dict[str, dict[str, float]] = {}
            xcos_raw_dict: dict[str, dict[str, float]] = {}

            for spec in active_panel:
                q_z = robust_zscore(q_map[spec.gene], eps=STAGE2_ZSCORE_EPS)
                sc = score_continuous_query_against_z_catalog(
                    q_z,
                    z_drugs,
                    top_n=n_int,
                    q_xsum_f32=m_xsum["q_matrix"],
                    q_xcos_f32=m_xcos["q_matrix"],
                    quantile_grid_f64=grid_f64,
                )
                xsum_tau_dict[spec.gene] = dict(
                    zip(drug_pids, sc["xsum_tau"].tolist(), strict=True)
                )
                xsum_raw_dict[spec.gene] = dict(
                    zip(drug_pids, sc["xsum_raw"].tolist(), strict=True)
                )
                xcos_tau_dict[spec.gene] = dict(
                    zip(drug_pids, sc["xcos_tau"].tolist(), strict=True)
                )
                xcos_raw_dict[spec.gene] = dict(
                    zip(drug_pids, sc["xcos_raw"].tolist(), strict=True)
                )

            src_res[f"stage2_xsum_n{n_int}_tau"] = s3c._evaluate_rank_dict_on_b2_panel(
                active_panel,
                xsum_tau_dict,
                inh_to_items,
                drug_pids,
                secondary_tie_scores=xsum_raw_dict,
            )
            src_res[f"stage2_xcos_n{n_int}_tau"] = s3c._evaluate_rank_dict_on_b2_panel(
                active_panel,
                xcos_tau_dict,
                inh_to_items,
                drug_pids,
                secondary_tie_scores=xcos_raw_dict,
            )
        results_out[src_name] = src_res

    if reference_stage1_scores is not None:
        results_out["cellgemma_k562_stage1_reference"] = {
            "stage1_xsum_n150_tau": s3c._evaluate_rank_dict_on_b2_panel(
                active_panel,
                reference_stage1_scores,
                inh_to_items,
                drug_pids,
                secondary_tie_scores=reference_stage1_tie,
            )
        }

    return {
        "n_intersected_genes": int(n_genes),
        "n_drugs_pool": int(n_drugs),
        "n_b2_genes_covered": len(active_panel),
        "n_b2_axes_covered": len({s.axis_id for s in active_panel}),
        "n_inhibitors_covered": len(inh_to_items),
        "covered_b2_genes": [s.gene for s in active_panel],
        "covered_axes": sorted({s.axis_id for s in active_panel}),
        "covered_inhibitors": sorted(inh_to_items.keys()),
        "null_tau_audit_xsum_n150": (
            null_state["metrics"]["stage2_xsum_n150"]["tau_audit"]
            if "stage2_xsum_n150" in null_state["metrics"]
            else None
        ),
        "results": results_out,
    }


def _benchmark_continuous_v2_index_footprint_and_latency(
    *,
    label: str,
    lfc_f16: NDArray[np.float16],
    q_xsum_n150: NDArray[np.float32],
    q_xcos_n150: NDArray[np.float32],
    q_xsum_n100: NDArray[np.float32],
    q_xcos_n100: NDArray[np.float32],
    quantile_grid_f32: NDArray[np.float32],
    n_queries: int = 50,
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure exact disk size, RAM footprint, and warm query latency (ZERO stage1_ranks.npz)."""
    m, g = lfc_f16.shape
    buf_lfc = io.BytesIO()
    np.save(buf_lfc, np.asarray(lfc_f16, dtype=np.float16))
    lfc_npy_bytes = buf_lfc.tell()

    buf_null = io.BytesIO()
    np.savez_compressed(
        buf_null,
        quantile_grid=quantile_grid_f32,
        stage2_xsum_n150_q=q_xsum_n150,
        stage2_xcos_n150_q=q_xcos_n150,
        stage2_xsum_n100_q=q_xsum_n100,
        stage2_xcos_n100_q=q_xcos_n100,
    )
    null_npz_bytes = buf_null.tell()

    # Warm pre-standardized Stage 2 row stats (matching DualSpaceScorer.Stage2RowStats).
    # In v0.2 continuous mode, storing pre-normalized float16 Z or float16 LFC + (med, scale) f64:
    lfc_ram = int(lfc_f16.nbytes)
    row_stats_ram = int(m * 8 * 2)  # med + scale float64
    null_ram = int(
        q_xsum_n150.nbytes + q_xcos_n150.nbytes + q_xsum_n100.nbytes + q_xcos_n100.nbytes
    )

    # Precompute med/scale once (just like DualSpaceScorer.warmup_stage2()).
    meds = np.empty(m, dtype=np.float64)
    scales = np.empty(m, dtype=np.float64)
    for r in range(m):
        med, _mad, sc, is_c = bnd.compute_robust_location_scale(
            np.asarray(lfc_f16[r], dtype=np.float64), eps=STAGE2_ZSCORE_EPS
        )
        meds[r] = med
        scales[r] = 1.0 if is_c else sc

    rng = np.random.default_rng(seed)
    k_q = min(n_queries, m)
    q_rows = rng.choice(m, size=k_q, replace=False)
    grid_f64 = quantile_grid_f32.astype(np.float64)
    # Build synthetic 150-up/150-down column queries directly from sampled rows.
    queries: list[tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]] = []
    for r in q_rows.tolist():
        vec = (np.asarray(lfc_f16[r], dtype=np.float64) - meds[r]) / scales[r]
        nz = np.flatnonzero(vec != 0.0).astype(np.int64)
        pos_c, pos_v, neg_c, neg_v = select_top_extreme(nz, vec[nz], 150)
        s_cols = np.concatenate([pos_c, neg_c])
        s_signs = np.concatenate(
            [np.ones(pos_c.size, dtype=np.float64), -np.ones(neg_c.size, dtype=np.float64)]
        )
        s_vals = np.concatenate([pos_v, neg_v])
        q_unit = s_vals / (float(np.linalg.norm(s_vals)) + COSINE_EPS)
        queries.append((s_cols, s_signs, q_unit))

    # Warmup 3 queries
    for s_cols, s_signs, q_unit in queries[: min(3, len(queries))]:
        sub_z = (np.asarray(lfc_f16[:, s_cols], dtype=np.float64) - meds[:, None]) / scales[:, None]
        raw_xsum = sub_z @ s_signs
        _ = compute_tau_vectorized(raw_xsum, q_xsum_n150, grid_f64)
        _ = (sub_z @ q_unit) / (np.sqrt(np.einsum("ij,ij->i", sub_z, sub_z)) + COSINE_EPS)

    lat_ms: list[float] = []
    for s_cols, s_signs, q_unit in queries:
        t0 = time.perf_counter()
        sub_z = (np.asarray(lfc_f16[:, s_cols], dtype=np.float64) - meds[:, None]) / scales[:, None]
        raw_xsum = sub_z @ s_signs
        _tau_xsum = compute_tau_vectorized(raw_xsum, q_xsum_n150, grid_f64)
        raw_xcos = np.clip(
            (sub_z @ q_unit) / (np.sqrt(np.einsum("ij,ij->i", sub_z, sub_z)) + COSINE_EPS),
            -1.0,
            1.0,
        )
        _tau_xcos = compute_tau_vectorized(raw_xcos, q_xcos_n150, grid_f64)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(lat_ms, dtype=np.float64)
    return {
        "label": label,
        "shape": [int(m), int(g)],
        "has_stage1_ranks_npz": False,
        "disk_stage2_lfc_npy_bytes": int(lfc_npy_bytes),
        "disk_null_distributions_npz_bytes": int(null_npz_bytes),
        "disk_total_bytes": int(lfc_npy_bytes + null_npz_bytes),
        "disk_total_mb": rb._safe_float((lfc_npy_bytes + null_npz_bytes) / (1024.0 * 1024.0)),
        "ram_total_bytes": int(lfc_ram + row_stats_ram + null_ram),
        "ram_total_mb": rb._safe_float((lfc_ram + row_stats_ram + null_ram) / (1024.0 * 1024.0)),
        "warm_query_latency_ms": {
            "n_queries": int(lat_arr.size),
            "p50_ms": rb._safe_float(np.percentile(lat_arr, 50)),
            "p95_ms": rb._safe_float(np.percentile(lat_arr, 95)),
            "mean_ms": rb._safe_float(np.mean(lat_arr)),
            "max_ms": rb._safe_float(np.max(lat_arr)),
        },
    }


def build_license_audit_and_coverage_tradeoff(
    *,
    hf_repo_audit: Mapping[str, Any],
    tahoe_2k_genes: Sequence[str],
    tahoe_full_gene_meta_path: Path,
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    mode_b_fixture: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Gate E5 License Audit (Adjustment #4) and Tahoe Coverage Trade-Off table."""
    parse_api = hf_repo_audit.get(PARSE_DE_REPO, {})
    tahoe_api = hf_repo_audit.get(TAHOE_100M_REPO, {})
    tahoe_de_api = hf_repo_audit.get(TAHOE_DE_REPO, {})

    license_audit = {
        "adjustment4_policy": (
            "Distinguish upstream source license from derivative Hugging Face dataset card "
            "license; Apache-2.0 commercial redistribution requires upstream commercial clearance."
        ),
        "datasets": {
            "tahoe_100m": {
                "repo_id": TAHOE_100M_REPO,
                "pinned_revision": TAHOE_100M_REV,
                "hf_api_sha": tahoe_api.get("sha", TAHOE_100M_REV),
                "upstream_license": "CC0-1.0",
                "hf_card_license": tahoe_api.get("card_license", TAHOE_100M_LICENSE),
                "commercial_redistributable": True,
                "notes": "Public domain dedication (CC0-1.0); clean for v0.2 experimental index.",
            },
            "tahoe_de_rhaister": {
                "repo_id": TAHOE_DE_REPO,
                "pinned_revision": TAHOE_DE_REV,
                "hf_api_sha": tahoe_de_api.get("sha", TAHOE_DE_REV),
                "upstream_license": "CC0-1.0",
                "hf_card_license": tahoe_de_api.get("card_license", TAHOE_DE_LICENSE),
                "commercial_redistributable": True,
                "notes": "Derivative of Tahoe-100M released under CC0-1.0.",
            },
            "replogle_2022": {
                "source": f"Figshare {REPLOGLE_FIGSHARE_ID}",
                "doi": REPLOGLE_DOI,
                "upstream_license": REPLOGLE_LICENSE,
                "commercial_redistributable": True,
                "notes": "CC BY 4.0 permits commercial redistribution with attribution.",
            },
            "parse_10m_pbmc": {
                "upstream_dataset": "Parse Biosciences 10M PBMC (GigaScience / Parse portal)",
                "upstream_license": "CC-BY-NC-4.0",
                "derivative_repo_id": PARSE_DE_REPO,
                "derivative_hf_api_sha": parse_api.get("sha", PARSE_DE_PINNED_FALLBACK_SHA),
                "derivative_hf_card_license": parse_api.get("card_license", "cc-by-4.0"),
                "license_conflict_detected": True,
                "commercial_redistributable": False,
                "notes": (
                    "CRITICAL CONFLICT (Adjustment #4): Upstream Parse 10M PBMC carries "
                    "CC BY-NC 4.0 (Non-Commercial), whereas derivative tahoebio/parse-de-rhaister "
                    "declares cc-by-4.0 on its HF card. Downstream redistribution cannot remove "
                    "upstream NC restrictions without licensor consent; DO NOT bundle in "
                    "commercial Apache-2.0 indices."
                ),
            },
            "broad_hub_20200324": {
                "source": "Broad Drug Repurposing Hub 20200324 (clue.io)",
                "upstream_license": "CC-BY-4.0 with Clue.io Non-Commercial / RUO terms",
                "commercial_redistributable": False,
                "notes": "Metadata/annotations governed by Clue.io non-commercial RUO terms.",
            },
            "creeds_v1_0": {
                "source": "Ma'ayan Lab CREEDS disease_signatures-v1.0.json",
                "upstream_license": "CC-BY-4.0",
                "commercial_redistributable": True,
                "notes": "CC BY 4.0 with citation (Wang et al., Nature Communications 2016).",
            },
            "open_targets_26_09": {
                "source": "Open Targets Platform GraphQL v4 (release 26.09)",
                "upstream_license": "Apache-2.0 / CC0-1.0",
                "commercial_redistributable": True,
                "notes": "Open Targets platform data and API are permissively licensed.",
            },
        },
    }

    # Exact gene overlap measurement from Tahoe-100M gene_metadata.parquet (62,710 genes)
    gtab = pq.read_table(tahoe_full_gene_meta_path, columns=["gene_symbol"], use_threads=False)
    full_62k_set = {
        str(g).strip().upper() for g in gtab["gene_symbol"].to_pylist() if g and str(g).strip()
    }
    n_full_rows = int(gtab.num_rows)
    del gtab
    pa.default_memory_pool().release_unused()

    hvg_2k_set = {g.strip().upper() for g in tahoe_2k_genes}
    tahoe_v01_set = set(tahoe_index.gene_vocab)
    k562_v01_set = set(k562_index.gene_vocab)
    szalai_10 = list(bnd.SZALAI_STRESS_UP) + list(bnd.SZALAI_PROLIF_DOWN)
    mode_c_targets = sorted(
        {
            g.upper()
            for q_list in GATE_D1_QUERIES.values()
            for g, _d in q_list
        }
    )
    solid_cohorts = [
        c for c in mode_b_fixture["cohorts"] if c["lineage_group"] == "solid_tumors_5"
    ]

    def _measure_vocab_coverage(vocab_set: set[str]) -> dict[str, Any]:
        sz_pres = [g for g in szalai_10 if g in vocab_set]
        sz_miss = [g for g in szalai_10 if g not in vocab_set]
        mc_pres = [g for g in mode_c_targets if g in vocab_set]
        mc_miss = [g for g in mode_c_targets if g not in vocab_set]
        creeds_cov: dict[str, Any] = {}
        cov_ratios: list[float] = []
        for coh in solid_cohorts:
            up_g = [str(g).upper() for g, _ in coh["up_genes"]]
            dn_g = [str(g).upper() for g, _ in coh["down_genes"]]
            n_up_m = sum(1 for g in up_g if g in vocab_set)
            n_dn_m = sum(1 for g in dn_g if g in vocab_set)
            tot = len(up_g) + len(dn_g)
            ratio = float(n_up_m + n_dn_m) / float(tot) if tot > 0 else 0.0
            cov_ratios.append(ratio)
            creeds_cov[str(coh["cohort_id"])] = {
                "n_up_input": len(up_g),
                "n_down_input": len(dn_g),
                "n_up_matched": n_up_m,
                "n_down_matched": n_dn_m,
                "coverage_ratio": rb._safe_float(ratio),
            }
        return {
            "n_unique_uppercase_symbols": len(vocab_set),
            "overlap_tahoe_solid_19720": len(vocab_set & tahoe_v01_set),
            "overlap_k562_aligned_18127": len(vocab_set & k562_v01_set),
            "szalai_10_present_count": len(sz_pres),
            "szalai_10_present": sz_pres,
            "szalai_10_missing": sz_miss,
            "mode_c_8_unique_targets_present_count": len(mc_pres),
            "mode_c_8_unique_targets_present": mc_pres,
            "mode_c_8_unique_targets_missing": mc_miss,
            "creeds_solid_5_mean_coverage_ratio": rb._safe_float(np.mean(cov_ratios)),
            "creeds_solid_5_per_cohort": creeds_cov,
        }

    hvg_cov = _measure_vocab_coverage(hvg_2k_set)
    full_cov = _measure_vocab_coverage(full_62k_set)

    tradeoff = {
        "gene_metadata_total_rows": n_full_rows,
        "gene_metadata_unique_uppercase_symbols": len(full_62k_set),
        "representations": {
            "cell_eval_2k_hvg": {
                "source_repo": TAHOE_DE_REPO,
                "n_genes": len(hvg_2k_set),
                "download_size_gb": 0.99492,
                "n_files": 14,
                "stat_type": "pseudobulk linear delta mean(treated) - mean(control)",
                "downloaded_in_v2_g1": True,
                "coverage": hvg_cov,
            },
            "pdex_full_genome": {
                "source_repo": TAHOE_DE_REPO,
                "n_genes": n_full_rows,
                "download_size_gb": 40.60,
                "n_files": 1,
                "stat_type": "full-genome differential expression summary",
                "downloaded_in_v2_g1": False,
                "coverage": full_cov,
            },
            "pseudobulk_differential_expression_pydeseq2": {
                "source_repo": TAHOE_100M_REPO,
                "n_genes": n_full_rows,
                "download_size_gb": 88.86,
                "n_files": 1026,
                "stat_type": "PyDESeq2 pseudobulk log2FoldChange + Wald statistics",
                "downloaded_in_v2_g1": False,
                "coverage": full_cov,
            },
        },
    }
    return license_audit, tradeoff


def run_gate_e(
    *,
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    tahoe_bijection: TahoeBijection,
    l1000_bijection: s3c.SharedDrugBijection,
    mode_b_fixture: Mapping[str, Any],
    s3c_cache_dir: Path,
    v2_cache_root: Path,
    ecfp4_tanimoto_tahoe: NDArray[np.float64],
    murcko_scaffolds_tahoe: Sequence[str],
    offline: bool,
) -> dict[str, Any]:
    """Run Gate E: Tahoe-100M continuous pilot + Replogle K562/RPE1 + License Audit."""
    t0 = time.perf_counter()

    # 1. Ensure caches & stream-aggregate Tahoe cell_eval plates.
    meta_paths = ensure_tahoe_metadata_cache(v2_cache_root, offline=offline)
    plate_paths, dmso_path = ensure_tahoe_cell_eval_cache(v2_cache_root, offline=offline)
    replogle_paths = ensure_replogle_cache(v2_cache_root, offline=offline)
    hf_repo_audit = load_or_fetch_hf_repo_audit(v2_cache_root, offline=offline)

    print("  [Gate E] Streaming 14 tahoe-de-rhaister cell_eval plates...", flush=True)
    cell_line_map = load_tahoe_cell_line_map(meta_paths["cell_line_metadata"])
    agg = aggregate_tahoe_cell_eval_plates(plate_paths, cell_line_map)
    tahoe_genes: tuple[str, ...] = agg["gene_vocab"]
    per_dose: dict[float, TahoeCatalogMatrix] = agg["per_dose"]
    pan_all: TahoeCatalogMatrix = agg["pan_all_doses"]
    organ_catalogs: dict[str, TahoeCatalogMatrix | None] = agg["organ_catalogs"]

    # 2. Adjustment #1: Scale sensitivity diagnostic vs DMSO basal expression
    print("  [Gate E] Auditing cell_eval dispersion vs DMSO basal centroids...", flush=True)
    scale_audit = audit_tahoe_scale_vs_dmso_basal(pan_all, dmso_path)

    # 3. Build real empirical continuous Stage 2 nulls for Tahoe pan-solid (both standardizations!)
    print("  [Gate E] Building Tahoe continuous Stage 2 empirical nulls...", flush=True)
    tahoe_nulls_row: dict[str, dict[str, Any]] = {}
    tahoe_nulls_col_row: dict[str, dict[str, Any]] = {}
    dose_cats: dict[str, TahoeCatalogMatrix] = {
        "0.05uM": per_dose[0.05],
        "0.5uM": per_dose[0.5],
        "5.0uM": per_dose[5.0],
        "all_doses": pan_all,
    }
    for d_label, cat in dose_cats.items():
        tahoe_nulls_row[d_label] = build_continuous_stage2_nulls(
            cat.lfc_f16, mode="row_robust_zscore", top_ns=(150, 100, 50)
        )
        tahoe_nulls_col_row[d_label] = build_continuous_stage2_nulls(
            cat.lfc_f16, mode="col_then_row_zscore", top_ns=(150, 100, 50)
        )

    # Organ-specific empirical nulls (Adjustment #2: preserve None cleanly if 0 lines!)
    organ_nulls_row: dict[str, dict[str, Any] | None] = {}
    organ_nulls_col_row: dict[str, dict[str, Any] | None] = {}
    for org, o_cat in organ_catalogs.items():
        if o_cat is None or len(o_cat.drugs) < 2:
            organ_nulls_row[org] = None
            organ_nulls_col_row[org] = None
        else:
            organ_nulls_row[org] = build_continuous_stage2_nulls(
                o_cat.lfc_f16, mode="row_robust_zscore", top_ns=(150,)
            )
            organ_nulls_col_row[org] = build_continuous_stage2_nulls(
                o_cat.lfc_f16, mode="col_then_row_zscore", top_ns=(150,)
            )

    # 4. Prepare CellGemma tahoe_solid full-19,720 & exact 2,000-HVG restricted score matrices
    print("  [Gate E] Preparing CellGemma tahoe_solid full & 2k-HVG baselines...", flush=True)
    t_meta = tahoe_index.metadata
    t_drug_rows = np.asarray(
        [i for i in range(tahoe_index.n_perturbations) if t_meta.modality[i] == "small_molecule"],
        dtype=np.int64,
    )
    t_drug_pids = [t_meta.perturbation_id[int(r)] for r in t_drug_rows.tolist()]
    pid_to_tlocal = {pid: i for i, pid in enumerate(t_drug_pids)}

    # Overlap between tahoe_solid (19,720) and Tahoe cell_eval (2,000 HVGs)
    cg_hvg_align = build_gene_alignment_map(tahoe_genes, tahoe_index.gene_vocab)
    cg_2k_cols = cg_hvg_align.dst_indices
    cg_2k_lfc_f16 = np.asarray(
        tahoe_index.stage2_lfc[t_drug_rows][:, cg_2k_cols], dtype=np.float16
    )
    cg_2k_nulls = build_continuous_stage2_nulls(
        cg_2k_lfc_f16, mode="row_robust_zscore", top_ns=(150, 100)
    )

    # CellGemma full 19,720 matrices (Stage 1 & Stage 2 XSum/XCos n=150 tau + naive cosines)
    grid_cg = tahoe_index.quantile_grid
    s1_csr = tahoe_index.stage1_csc.tocsr()[t_drug_rows]
    cg_s1_xsum_raw, cg_s1_xcos_raw = rb.compute_stage1_all_vs_all(s1_csr, top_n=150)
    del s1_csr
    cg_s1_xsum_tau = rb.calibrate_matrix_tau(
        cg_s1_xsum_raw, tahoe_index.null_quantiles("stage1_xsum_n150")[t_drug_rows], grid_cg
    )
    cg_s1_xcos_tau = rb.calibrate_matrix_tau(
        cg_s1_xcos_raw, tahoe_index.null_quantiles("stage1_xcos_n150")[t_drug_rows], grid_cg
    )
    del cg_s1_xsum_raw, cg_s1_xcos_raw

    cg_raw_lfc = np.asarray(tahoe_index.stage2_lfc[t_drug_rows], dtype=np.float64)
    cg_naive_raw = rb.compute_full_genome_cosine_matrix(cg_raw_lfc)
    del cg_raw_lfc
    cg_z_full = rb.compute_stage2_z_matrix(tahoe_index.stage2_lfc, t_drug_rows)
    cg_naive_z = rb.compute_full_genome_cosine_matrix(cg_z_full)
    cg_s2_xsum_raw, cg_s2_xcos_raw, _qs = rb.compute_stage2_all_vs_all(cg_z_full, top_n=150)
    del cg_z_full, _qs
    cg_s2_xsum_tau = rb.calibrate_matrix_tau(
        cg_s2_xsum_raw, tahoe_index.null_quantiles("stage2_xsum_n150")[t_drug_rows], grid_cg
    )
    cg_s2_xcos_tau = rb.calibrate_matrix_tau(
        cg_s2_xcos_raw, tahoe_index.null_quantiles("stage2_xcos_n150")[t_drug_rows], grid_cg
    )
    del cg_s2_xsum_raw, cg_s2_xcos_raw

    cg_2k_naive_raw = rb.compute_full_genome_cosine_matrix(cg_2k_lfc_f16.astype(np.float64))
    cg_2k_naive_z = rb.compute_full_genome_cosine_matrix(cg_2k_nulls["z_mat"])

    # ------------------------------------------------------------------
    # E1: Benchmark 1 Symmetric Head-to-Head on K_shared & Native Tahoe
    # ------------------------------------------------------------------
    print("  [Gate E] Running E1 (Benchmark 1 symmetric K_shared & native Tahoe)...", flush=True)

    def _eval_native_tahoe_b1(d_label: str) -> dict[str, Any]:
        cat = dose_cats[d_label]
        tmap = tahoe_bijection.tahoe_by_name
        moa_fine_labels = [tmap[d].moa_fine if d in tmap else None for d in cat.drugs]
        moa_broad_labels = [tmap[d].moa_broad if d in tmap else None for d in cat.drugs]
        moa_cfgs = {
            "tahoe_moa_fine_ge2": extract_moa_classes_from_labels(
                moa_fine_labels, min_class_size=2
            ),
            "tahoe_moa_broad_ge2": extract_moa_classes_from_labels(
                moa_broad_labels, min_class_size=2
            ),
        }
        pool_rows = np.arange(len(cat.drugs), dtype=np.int64)
        out_modes: dict[str, Any] = {}
        for std_name, n_state in (
            ("row_robust_zscore", tahoe_nulls_row[d_label]),
            ("col_then_row_zscore", tahoe_nulls_col_row[d_label]),
        ):
            mats_eval = {
                "stage2_xsum_n150_tau": n_state["metrics"]["stage2_xsum_n150"]["tau"],
                "stage2_xcos_n150_tau": n_state["metrics"]["stage2_xcos_n150"]["tau"],
                "stage2_xsum_n100_tau": n_state["metrics"]["stage2_xsum_n100"]["tau"],
                "stage2_xsum_n50_tau": n_state["metrics"]["stage2_xsum_n50"]["tau"],
                "naive_full_cosine_raw_lfc": rb.compute_full_genome_cosine_matrix(
                    cat.lfc_f16.astype(np.float64)
                ),
                "naive_full_cosine_zscore": rb.compute_full_genome_cosine_matrix(n_state["z_mat"]),
            }
            out_modes[std_name] = {
                m_k: rb.evaluate_score_matrix_on_stratum(mat, pool_rows, moa_cfgs)
                for m_k, mat in mats_eval.items()
            }
        return {
            "n_tahoe_drugs": len(cat.drugs),
            "n_with_informative_moa_fine": sum(
                1
                for lbl in moa_fine_labels
                if lbl is not None and lbl.strip().lower() not in TAHOE_UNINFORMATIVE_MOAS
            ),
            "qualifying_classes": {k: len(v) for k, v in moa_cfgs.items()},
            "null_tau_audit_row_xsum_n150": tahoe_nulls_row[d_label]["metrics"][
                "stage2_xsum_n150"
            ]["tau_audit"],
            "by_standardization": out_modes,
        }

    cg_b1_mats: dict[str, NDArray[np.float64]] = {
        "s1_xsum_tau": cg_s1_xsum_tau,
        "s1_xcos_tau": cg_s1_xcos_tau,
        "s2_xsum_tau": cg_s2_xsum_tau,
        "s2_xcos_tau": cg_s2_xcos_tau,
        "naive_raw": cg_naive_raw,
        "naive_z": cg_naive_z,
        "cg_2k_naive_raw": cg_2k_naive_raw,
        "cg_2k_naive_z": cg_2k_naive_z,
    }

    def _eval_k_shared_b1(
        d_label: str, *, restrict_drugs: set[str] | None = None
    ) -> dict[str, Any]:
        cat = dose_cats[d_label]
        cat_pos = {d: i for i, d in enumerate(cat.drugs)}
        shared_pairs: list[tuple[str, str, int, int, int]] = []
        # Deterministic ordering matching tahoe_solid drug row order
        for t_loc, pid in enumerate(t_drug_pids):
            t_name = tahoe_bijection.pid_to_tahoe.get(pid)
            if t_name is None or t_name not in cat_pos:
                continue
            if restrict_drugs is not None and t_name not in restrict_drugs:
                continue
            g_row = int(t_drug_rows[t_loc])
            shared_pairs.append((pid, t_name, t_loc, g_row, cat_pos[t_name]))

        k_n = len(shared_pairs)
        t_locs = np.asarray([x[2] for x in shared_pairs], dtype=np.int64)
        g_rows = np.asarray([x[3] for x in shared_pairs], dtype=np.int64)
        c_locs = np.asarray([x[4] for x in shared_pairs], dtype=np.int64)
        tahoe_moa_fine = [
            tahoe_bijection.tahoe_by_name[x[1]].moa_fine
            if x[1] in tahoe_bijection.tahoe_by_name
            else None
            for x in shared_pairs
        ]

        moa_cfgs = {
            "broad_exact_moa_ge2": rb.extract_moa_class_members(
                tahoe_index, g_rows, mode="exact_moa", min_class_size=2
            ),
            "tahoe_moa_fine_ge2": extract_moa_classes_from_labels(tahoe_moa_fine, min_class_size=2),
        }

        sub_tan = ecfp4_tanimoto_tahoe[np.ix_(t_locs, t_locs)]
        sub_scafs = [murcko_scaffolds_tahoe[int(i)] for i in t_locs.tolist()]
        valid_mask = build_scaffold_hopping_valid_mask(
            sub_tan, sub_scafs, tanimoto_threshold=SCAFFOLD_HOP_TANIMOTO_THRESHOLD
        )

        def _score_bundle(mat_k: NDArray[np.float64]) -> dict[str, Any]:
            return {
                "standard": rb.evaluate_score_matrix_on_stratum(mat_k, g_rows, moa_cfgs),
                "scaffold_hopping": evaluate_scaffold_hopping_on_pool(
                    mat_k, g_rows, moa_cfgs, valid_mask
                ),
            }

        tahoe_raw_cos = rb.compute_full_genome_cosine_matrix(
            cat.lfc_f16[c_locs].astype(np.float64)
        )
        arms: dict[str, Any] = {
            "tahoe_exp_row_robust_zscore": {
                "stage2_xsum_n150_tau": _score_bundle(
                    tahoe_nulls_row[d_label]["metrics"]["stage2_xsum_n150"]["tau"][
                        np.ix_(c_locs, c_locs)
                    ]
                ),
                "stage2_xcos_n150_tau": _score_bundle(
                    tahoe_nulls_row[d_label]["metrics"]["stage2_xcos_n150"]["tau"][
                        np.ix_(c_locs, c_locs)
                    ]
                ),
                "stage2_xsum_n100_tau": _score_bundle(
                    tahoe_nulls_row[d_label]["metrics"]["stage2_xsum_n100"]["tau"][
                        np.ix_(c_locs, c_locs)
                    ]
                ),
                "stage2_xsum_n50_tau": _score_bundle(
                    tahoe_nulls_row[d_label]["metrics"]["stage2_xsum_n50"]["tau"][
                        np.ix_(c_locs, c_locs)
                    ]
                ),
                "naive_full_cosine_raw_lfc": _score_bundle(tahoe_raw_cos),
                "naive_full_cosine_zscore": _score_bundle(
                    rb.compute_full_genome_cosine_matrix(tahoe_nulls_row[d_label]["z_mat"][c_locs])
                ),
            },
            "tahoe_exp_col_then_row_zscore": {
                "stage2_xsum_n150_tau": _score_bundle(
                    tahoe_nulls_col_row[d_label]["metrics"]["stage2_xsum_n150"]["tau"][
                        np.ix_(c_locs, c_locs)
                    ]
                ),
                "stage2_xcos_n150_tau": _score_bundle(
                    tahoe_nulls_col_row[d_label]["metrics"]["stage2_xcos_n150"]["tau"][
                        np.ix_(c_locs, c_locs)
                    ]
                ),
                "stage2_xsum_n100_tau": _score_bundle(
                    tahoe_nulls_col_row[d_label]["metrics"]["stage2_xsum_n100"]["tau"][
                        np.ix_(c_locs, c_locs)
                    ]
                ),
                "naive_full_cosine_zscore": _score_bundle(
                    rb.compute_full_genome_cosine_matrix(
                        tahoe_nulls_col_row[d_label]["z_mat"][c_locs]
                    )
                ),
            },
            "cellgemma_tahoe_solid_full_19720": {
                "stage1_xsum_n150_tau": _score_bundle(
                    cg_b1_mats["s1_xsum_tau"][np.ix_(t_locs, t_locs)]
                ),
                "stage1_xcos_n150_tau": _score_bundle(
                    cg_b1_mats["s1_xcos_tau"][np.ix_(t_locs, t_locs)]
                ),
                "stage2_xsum_n150_tau": _score_bundle(
                    cg_b1_mats["s2_xsum_tau"][np.ix_(t_locs, t_locs)]
                ),
                "stage2_xcos_n150_tau": _score_bundle(
                    cg_b1_mats["s2_xcos_tau"][np.ix_(t_locs, t_locs)]
                ),
                "naive_full_cosine_raw_lfc": _score_bundle(
                    cg_b1_mats["naive_raw"][np.ix_(t_locs, t_locs)]
                ),
                "naive_full_cosine_zscore": _score_bundle(
                    cg_b1_mats["naive_z"][np.ix_(t_locs, t_locs)]
                ),
            },
            "cellgemma_tahoe_solid_2k_hvg": {
                "stage2_xsum_n150_tau": _score_bundle(
                    cg_2k_nulls["metrics"]["stage2_xsum_n150"]["tau"][np.ix_(t_locs, t_locs)]
                ),
                "stage2_xcos_n150_tau": _score_bundle(
                    cg_2k_nulls["metrics"]["stage2_xcos_n150"]["tau"][np.ix_(t_locs, t_locs)]
                ),
                "stage2_xsum_n100_tau": _score_bundle(
                    cg_2k_nulls["metrics"]["stage2_xsum_n100"]["tau"][np.ix_(t_locs, t_locs)]
                ),
                "naive_full_cosine_raw_lfc": _score_bundle(
                    cg_b1_mats["cg_2k_naive_raw"][np.ix_(t_locs, t_locs)]
                ),
                "naive_full_cosine_zscore": _score_bundle(
                    cg_b1_mats["cg_2k_naive_z"][np.ix_(t_locs, t_locs)]
                ),
            },
            "ecfp4_tanimoto": {
                "ecfp4_tanimoto": _score_bundle(sub_tan),
            },
        }
        return {
            "n_k_shared": k_n,
            "n_core_clinical_in_k_shared": sum(
                1 for r in g_rows.tolist() if t_meta.inclusion_tier[r] == "core_clinical"
            ),
            "qualifying_classes": {k: len(v) for k, v in moa_cfgs.items()},
            "arms": arms,
        }

    drugs_in_all_3_doses = (
        set(per_dose[0.05].drugs) & set(per_dose[0.5].drugs) & set(per_dose[5.0].drugs)
    )
    dose_labels_e1 = ("0.05uM", "0.5uM", "5.0uM", "all_doses")
    e1_results = {
        "n_tahoe_2k_hvg_overlap_with_tahoe_solid_19720": int(cg_hvg_align.n_shared),
        "native_tahoe_catalog": {
            d_label: _eval_native_tahoe_b1(d_label) for d_label in dose_labels_e1
        },
        "k_shared_per_dose": {d_label: _eval_k_shared_b1(d_label) for d_label in dose_labels_e1},
        "k_shared_all_3_doses_common": {
            d_label: _eval_k_shared_b1(d_label, restrict_drugs=drugs_in_all_3_doses)
            for d_label in dose_labels_e1
        },
    }

    # Free large intermediate all-vs-all CellGemma matrices before E2-E4
    cg_b1_mats.clear()
    del cg_s1_xsum_tau, cg_s1_xcos_tau, cg_s2_xsum_tau, cg_s2_xcos_tau, cg_naive_raw, cg_naive_z
    del cg_2k_naive_raw, cg_2k_naive_z

    # ------------------------------------------------------------------
    # E2: Benchmark 4 Symmetric Head-to-Head (5 solid cohorts)
    # ------------------------------------------------------------------
    print("  [Gate E] Running E2 (Benchmark 4 on 5 solid cohorts)...", flush=True)
    solid_cohorts = [
        c for c in mode_b_fixture["cohorts"] if c["lineage_group"] == "solid_tumors_5"
    ]
    tahoe_scorer = DualSpaceScorer(tahoe_index)
    tahoe_scorer.warmup_stage2()
    tahoe_gene_to_col = {g: i for i, g in enumerate(tahoe_genes)}
    cg_2k_gene_to_col = {g: i for i, g in enumerate(cg_hvg_align.shared_genes)}
    r2s_dir = s3c_cache_dir / "ranktwosided_mode_b"

    # Universes on pan_all (all matched v0.1 drugs in Tahoe-100M, and triple intersection w/ LINCS)
    pan_drug_to_idx = {d: i for i, d in enumerate(pan_all.drugs)}
    k_shared_pids = [
        pid
        for pid in t_drug_pids
        if pid in tahoe_bijection.pid_to_tahoe
        and tahoe_bijection.pid_to_tahoe[pid] in pan_drug_to_idx
    ]
    k_shared_lincs_pids = [pid for pid in k_shared_pids if pid in l1000_bijection.pid_to_uuids]

    def _score_tahoe_cat_mode_b(
        cat: TahoeCatalogMatrix,
        null_state: Mapping[str, Any],
        up_syms: Sequence[str],
        dn_syms: Sequence[str],
        cd_map: Mapping[str, float],
        target_pids: Sequence[str],
    ) -> dict[str, Any]:
        up_c = np.asarray(
            [tahoe_gene_to_col[g] for g in up_syms if g in tahoe_gene_to_col], dtype=np.int64
        )
        dn_c = np.asarray(
            [tahoe_gene_to_col[g] for g in dn_syms if g in tahoe_gene_to_col], dtype=np.int64
        )
        raw_xsum, tau_xsum = score_signed_gene_set_against_z_catalog(
            up_c,
            dn_c,
            null_state["z_mat"],
            top_n=150,
            q_xsum_f32=null_state["metrics"]["stage2_xsum_n150"]["q_matrix"],
            quantile_grid_f64=null_state["quantile_grid_f64"],
        )
        assert tau_xsum is not None
        d_to_pos = {d: i for i, d in enumerate(cat.drugs)}
        out_tau = np.zeros(len(target_pids), dtype=np.float64)
        out_raw = np.zeros(len(target_pids), dtype=np.float64)
        out_rc = np.zeros(len(target_pids), dtype=np.float64)

        q_vec = np.zeros(len(cat.genes), dtype=np.float64)
        for g, val in cd_map.items():
            col = tahoe_gene_to_col.get(g)
            if col is not None:
                q_vec[col] = val
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            raw_mat = cat.lfc_f16.astype(np.float64)
            rc_all = np.clip(
                -(raw_mat @ q_vec) / (np.linalg.norm(raw_mat, axis=1) * q_norm + COSINE_EPS),
                -1.0,
                1.0,
            )
        else:
            rc_all = np.zeros(len(cat.drugs), dtype=np.float64)

        n_present = 0
        for i, pid in enumerate(target_pids):
            t_nm = tahoe_bijection.pid_to_tahoe.get(pid)
            if t_nm is not None and t_nm in d_to_pos:
                pos = d_to_pos[t_nm]
                out_tau[i] = float(tau_xsum[pos])
                out_raw[i] = float(raw_xsum[pos])
                out_rc[i] = float(rc_all[pos])
                n_present += 1

        return {
            "tau": out_tau,
            "raw": out_raw,
            "rev_cos_raw": out_rc,
            "n_universe_covered": n_present,
            "n_up_matched": int(up_c.size),
            "n_down_matched": int(dn_c.size),
        }

    e2_methods_base: tuple[str, ...] = (
        "tahoe_pan_0.05uM_row_z",
        "tahoe_pan_0.5uM_row_z",
        "tahoe_pan_5.0uM_row_z",
        "tahoe_pan_all_doses_row_z",
        "tahoe_pan_0.05uM_col_row_z",
        "tahoe_pan_0.5uM_col_row_z",
        "tahoe_pan_5.0uM_col_row_z",
        "tahoe_pan_all_doses_col_row_z",
        "tahoe_pan_all_doses_rev_cos_raw",
        "tahoe_organ_specific_row_z",
        "tahoe_organ_specific_col_row_z",
        "cellgemma_full_19720_s1_xsum_tau",
        "cellgemma_full_19720_s2_xsum_tau",
        "cellgemma_2k_hvg_s2_xsum_tau",
    )
    e2_methods_with_lincs: tuple[str, ...] = (
        *e2_methods_base,
        "sigcom_lincs_top150",
        "sigcom_lincs_full_signature",
    )

    def _eval_cohort_universe(
        u_pids: Sequence[str],
        *,
        include_lincs: bool,
        org: str,
        up_syms: Sequence[str],
        dn_syms: Sequence[str],
        cd_map: Mapping[str, float],
        app_all: set[str],
        p3_all: set[str],
        cg_s1_map: Mapping[str, tuple[float, float]],
        cg_s2_map: Mapping[str, tuple[float, float]],
        cg2k_tau_all: NDArray[np.float64],
        cg2k_raw_all: NDArray[np.float64],
        lincs_map_150: Mapping[str, float],
        lincs_map_full: Mapping[str, float],
    ) -> dict[str, Any]:
        u_set = set(u_pids)
        u_app = app_all & u_set
        u_p3 = p3_all & u_set
        zeros_u = np.zeros(len(u_pids), dtype=np.float64)

        arm_bundles: dict[str, dict[str, Any] | None] = {}
        for d_lbl in ("0.05uM", "0.5uM", "5.0uM", "all_doses"):
            sc_r = _score_tahoe_cat_mode_b(
                dose_cats[d_lbl], tahoe_nulls_row[d_lbl], up_syms, dn_syms, cd_map, u_pids
            )
            arm_bundles[f"tahoe_pan_{d_lbl}_row_z"] = {
                "auroc_scores": -sc_r["tau"],
                "sort_primary": sc_r["tau"],
                "sort_secondary": sc_r["raw"],
                "strict_sign_mask": sc_r["tau"] < 0.0,
            }
            if d_lbl == "all_doses":
                arm_bundles["tahoe_pan_all_doses_rev_cos_raw"] = {
                    "auroc_scores": sc_r["rev_cos_raw"],
                    "sort_primary": -sc_r["rev_cos_raw"],
                    "sort_secondary": zeros_u,
                    "strict_sign_mask": sc_r["rev_cos_raw"] > 0.0,
                }
            sc_cr = _score_tahoe_cat_mode_b(
                dose_cats[d_lbl], tahoe_nulls_col_row[d_lbl], up_syms, dn_syms, cd_map, u_pids
            )
            arm_bundles[f"tahoe_pan_{d_lbl}_col_row_z"] = {
                "auroc_scores": -sc_cr["tau"],
                "sort_primary": sc_cr["tau"],
                "sort_secondary": sc_cr["raw"],
                "strict_sign_mask": sc_cr["tau"] < 0.0,
            }

        # Organ-specific (Adjustment #2: cleanly None if 0 lines!)
        o_cat = organ_catalogs.get(org)
        o_null_r = organ_nulls_row.get(org)
        o_null_cr = organ_nulls_col_row.get(org)
        if o_cat is None or o_null_r is None or o_null_cr is None:
            arm_bundles["tahoe_organ_specific_row_z"] = None
            arm_bundles["tahoe_organ_specific_col_row_z"] = None
        else:
            sc_or = _score_tahoe_cat_mode_b(o_cat, o_null_r, up_syms, dn_syms, cd_map, u_pids)
            sc_ocr = _score_tahoe_cat_mode_b(o_cat, o_null_cr, up_syms, dn_syms, cd_map, u_pids)
            arm_bundles["tahoe_organ_specific_row_z"] = {
                "auroc_scores": -sc_or["tau"],
                "sort_primary": sc_or["tau"],
                "sort_secondary": sc_or["raw"],
                "strict_sign_mask": sc_or["tau"] < 0.0,
            }
            arm_bundles["tahoe_organ_specific_col_row_z"] = {
                "auroc_scores": -sc_ocr["tau"],
                "sort_primary": sc_ocr["tau"],
                "sort_secondary": sc_ocr["raw"],
                "strict_sign_mask": sc_ocr["tau"] < 0.0,
            }

        # CellGemma full 19,720 & 2k HVG
        cg1_t = np.asarray([cg_s1_map[p][0] for p in u_pids], dtype=np.float64)
        cg1_r = np.asarray([cg_s1_map[p][1] for p in u_pids], dtype=np.float64)
        cg2_t = np.asarray([cg_s2_map[p][0] for p in u_pids], dtype=np.float64)
        cg2_r = np.asarray([cg_s2_map[p][1] for p in u_pids], dtype=np.float64)
        u_tloc = np.asarray([pid_to_tlocal[p] for p in u_pids], dtype=np.int64)
        cg2k_t = cg2k_tau_all[u_tloc]
        cg2k_r = cg2k_raw_all[u_tloc]

        arm_bundles["cellgemma_full_19720_s1_xsum_tau"] = {
            "auroc_scores": -cg1_t,
            "sort_primary": cg1_t,
            "sort_secondary": cg1_r,
            "strict_sign_mask": cg1_t < 0.0,
        }
        arm_bundles["cellgemma_full_19720_s2_xsum_tau"] = {
            "auroc_scores": -cg2_t,
            "sort_primary": cg2_t,
            "sort_secondary": cg2_r,
            "strict_sign_mask": cg2_t < 0.0,
        }
        arm_bundles["cellgemma_2k_hvg_s2_xsum_tau"] = {
            "auroc_scores": -cg2k_t,
            "sort_primary": cg2k_t,
            "sort_secondary": cg2k_r,
            "strict_sign_mask": cg2k_t < 0.0,
        }

        if include_lincs:
            l150 = s3c.aggregate_lincs_scores_to_shared_drugs(
                lincs_map_150, l1000_bijection, u_pids, direction="reverse", agg="extreme"
            )
            lfull = s3c.aggregate_lincs_scores_to_shared_drugs(
                lincs_map_full, l1000_bijection, u_pids, direction="reverse", agg="extreme"
            )
            arm_bundles["sigcom_lincs_top150"] = {
                "auroc_scores": -l150,
                "sort_primary": l150,
                "sort_secondary": zeros_u,
                "strict_sign_mask": l150 < 0.0,
            }
            arm_bundles["sigcom_lincs_full_signature"] = {
                "auroc_scores": -lfull,
                "sort_primary": lfull,
                "sort_secondary": zeros_u,
                "strict_sign_mask": lfull < 0.0,
            }

        m_list = e2_methods_with_lincs if include_lincs else e2_methods_base
        tiers_out: dict[str, dict[str, Any]] = {}
        for tier_name, pos_set in (("approved", u_app), ("phase3_plus", u_p3)):
            tiers_out[tier_name] = {}
            for m_name in m_list:
                b = arm_bundles[m_name]
                if b is None:
                    tiers_out[tier_name][m_name] = None
                    continue
                res_m, _top25 = s3c.evaluate_mode_b_method_on_universe(
                    universe_ids=u_pids,
                    positive_ids=pos_set,
                    auroc_scores=b["auroc_scores"],
                    sort_primary=b["sort_primary"],
                    sort_secondary=b["sort_secondary"],
                    relegate_mask=None,
                    strict_sign_eligible_mask=b["strict_sign_mask"],
                )
                tiers_out[tier_name][m_name] = res_m
        return {
            "n_universe": len(u_pids),
            "n_approved": len(u_app),
            "n_phase3_plus": len(u_p3),
            "tiers": tiers_out,
        }

    e2_per_cohort: dict[str, Any] = {}
    for coh in solid_cohorts:
        cid = str(coh["cohort_id"])
        org = COHORT_TO_TAHOE_ORGAN[cid]
        up_pairs = coh["up_genes"]
        dn_pairs = coh["down_genes"]
        up_syms = [str(g).upper() for g, _ in up_pairs]
        dn_syms = [str(g).upper() for g, _ in dn_pairs]
        cd_map = {str(g).upper(): float(v) for g, v in up_pairs}
        cd_map.update({str(g).upper(): float(v) for g, v in dn_pairs})

        # CellGemma full 19,720 Stage 1 & Stage 2 XSum tau
        sig_q = tahoe_scorer.signature_query(up_syms, dn_syms, label=cid)
        cg_s1_res = tahoe_scorer.search(
            sig_q,
            direction="reverse",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=len(t_drug_pids),
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        lfc_q = tahoe_scorer.lfc_query(cd_map, label=cid)
        cg_s2_res = tahoe_scorer.search(
            lfc_q,
            direction="reverse",
            rank_metric="stage2_xsum",
            top_n=150,
            top_k=len(t_drug_pids),
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        cg_s1_map = {
            c.perturbation_id: (float(c.tau_score), float(c.stage1_xsum or 0.0))
            for c in cg_s1_res.candidates
        }
        cg_s2_map = {
            c.perturbation_id: (float(c.tau_score), float(c.stage2_xsum or 0.0))
            for c in cg_s2_res.candidates
        }

        # CellGemma 2k-HVG Stage 2 XSum tau
        cg2k_up = np.asarray(
            [cg_2k_gene_to_col[g] for g in up_syms if g in cg_2k_gene_to_col], dtype=np.int64
        )
        cg2k_dn = np.asarray(
            [cg_2k_gene_to_col[g] for g in dn_syms if g in cg_2k_gene_to_col], dtype=np.int64
        )
        cg2k_raw_all, cg2k_tau_all = score_signed_gene_set_against_z_catalog(
            cg2k_up,
            cg2k_dn,
            cg_2k_nulls["z_mat"],
            top_n=150,
            q_xsum_f32=cg_2k_nulls["metrics"]["stage2_xsum_n150"]["q_matrix"],
            quantile_grid_f64=cg_2k_nulls["quantile_grid_f64"],
        )
        assert cg2k_tau_all is not None

        # SigCom LINCS cached scores
        r2s_150 = s3c._read_json_gz(r2s_dir / f"{cid}_top_150.json.gz")
        r2s_full = s3c._read_json_gz(r2s_dir / f"{cid}_full.json.gz")
        lincs_map_150 = {str(u): float(z) for u, z in r2s_150["scores"]}
        lincs_map_full = {str(u): float(z) for u, z in r2s_full["scores"]}

        app_all = {str(x["perturbation_id"]) for x in coh["ground_truth_approved"]}
        p3_all = {str(x["perturbation_id"]) for x in coh["ground_truth_phase3_plus"]}

        n_up_2k = sum(1 for g in up_syms if g in tahoe_gene_to_col)
        n_dn_2k = sum(1 for g in dn_syms if g in tahoe_gene_to_col)
        tot_in = len(up_syms) + len(dn_syms)
        e2_per_cohort[cid] = {
            "cohort_id": cid,
            "target_organ": org,
            "organ_n_lines_in_cell_eval": agg["organ_coverage_audit"]["target_5_organs"][org][
                "n_lines_in_cell_eval"
            ],
            "creeds_coverage_in_tahoe_2k_hvg": {
                "n_up_input": len(up_syms),
                "n_down_input": len(dn_syms),
                "n_up_matched": n_up_2k,
                "n_down_matched": n_dn_2k,
                "coverage_ratio": rb._safe_float((n_up_2k + n_dn_2k) / float(max(1, tot_in))),
            },
            "k_shared_tahoe": _eval_cohort_universe(
                k_shared_pids,
                include_lincs=False,
                org=org,
                up_syms=up_syms,
                dn_syms=dn_syms,
                cd_map=cd_map,
                app_all=app_all,
                p3_all=p3_all,
                cg_s1_map=cg_s1_map,
                cg_s2_map=cg_s2_map,
                cg2k_tau_all=cg2k_tau_all,
                cg2k_raw_all=cg2k_raw_all,
                lincs_map_150=lincs_map_150,
                lincs_map_full=lincs_map_full,
            ),
            "k_shared_tahoe_inter_lincs": _eval_cohort_universe(
                k_shared_lincs_pids,
                include_lincs=True,
                org=org,
                up_syms=up_syms,
                dn_syms=dn_syms,
                cd_map=cd_map,
                app_all=app_all,
                p3_all=p3_all,
                cg_s1_map=cg_s1_map,
                cg_s2_map=cg_s2_map,
                cg2k_tau_all=cg2k_tau_all,
                cg2k_raw_all=cg2k_raw_all,
                lincs_map_150=lincs_map_150,
                lincs_map_full=lincs_map_full,
            ),
        }

    ret_keys_e2 = (
        "auroc",
        "best_rank",
        "median_rank",
        "median_percentile",
        "hit_at_25",
        "hit_at_50",
        "recall_at_25",
        "recall_at_50",
    )

    def _macro_e2(universe_key: str, methods: Sequence[str]) -> dict[str, Any]:
        out_u: dict[str, Any] = {}
        for tier_name in ("approved", "phase3_plus"):
            out_t: dict[str, Any] = {}
            for m_name in methods:
                valid_dicts = [
                    e2_per_cohort[c["cohort_id"]][universe_key]["tiers"][tier_name][m_name]
                    for c in solid_cohorts
                    if e2_per_cohort[c["cohort_id"]][universe_key]["tiers"][tier_name][m_name]
                    is not None
                ]
                out_t[m_name] = (
                    s3c._macro_average_dicts(valid_dicts, ret_keys_e2) if valid_dicts else None
                )
            out_u[tier_name] = out_t
        return out_u

    cg2k_strict_sign_diag = {
        "k_shared_tahoe": {
            str(c["cohort_id"]): int(
                e2_per_cohort[str(c["cohort_id"])]["k_shared_tahoe"]["tiers"]["approved"][
                    "cellgemma_2k_hvg_s2_xsum_tau"
                ]["n_eligible_strict_sign"]
            )
            for c in solid_cohorts
        },
        "k_shared_tahoe_inter_lincs": {
            str(c["cohort_id"]): int(
                e2_per_cohort[str(c["cohort_id"])]["k_shared_tahoe_inter_lincs"]["tiers"][
                    "approved"
                ]["cellgemma_2k_hvg_s2_xsum_tau"]["n_eligible_strict_sign"]
            )
            for c in solid_cohorts
        },
        "interpretation_note": (
            "Scoring undersized CREEDS queries (36-95 genes/tail in 2k HVGs) against skewed "
            "CellGemma 2k-HVG Stage 2 nulls calibrated at top_n=150 shifts most candidates to "
            "tau > 0, collapsing strict_sign Hit@25/50 while full-permutation AUROC and best_rank "
            "remain informative; always weigh AUROC/best_rank alongside strict_sign hits."
        ),
    }

    e2_results = {
        "n_k_shared_tahoe": len(k_shared_pids),
        "n_k_shared_tahoe_inter_lincs": len(k_shared_lincs_pids),
        "cellgemma_2k_hvg_undersized_directional_shift_diagnostic": cg2k_strict_sign_diag,
        "macro_solid_tumors_5": {
            "k_shared_tahoe": _macro_e2("k_shared_tahoe", e2_methods_base),
            "k_shared_tahoe_inter_lincs": _macro_e2(
                "k_shared_tahoe_inter_lincs", e2_methods_with_lincs
            ),
        },
        "per_cohort": e2_per_cohort,
    }

    # ------------------------------------------------------------------
    # E3: Experimental Dose-Response Monotonicity (0.05 -> 0.5 -> 5.0 uM)
    # ------------------------------------------------------------------
    print("  [Gate E] Running E3 (Experimental dose-response monotonicity)...", flush=True)
    all_3d_sorted = sorted(drugs_in_all_3_doses)
    k_shared_3d_sorted = sorted(
        d for d in all_3d_sorted if d in tahoe_bijection.tahoe_to_pid
    )
    by_domain_3d: dict[str, list[str]] = {dom: [] for dom in s3c.THERAPEUTIC_DOMAIN_PRIORITY}
    for d_name in k_shared_3d_sorted:
        pid = tahoe_bijection.tahoe_to_pid[d_name]
        row_i = tahoe_index.row_of(pid)
        dom = s3c.classify_therapeutic_domain(t_meta.moa[row_i], t_meta.moa_list[row_i])
        by_domain_3d[dom].append(d_name)

    e3_results = {
        "all_tahoe_3doses": _evaluate_dose_response_subset(all_3d_sorted, per_dose),
        "k_shared_3doses": _evaluate_dose_response_subset(k_shared_3d_sorted, per_dose),
        "k_shared_3doses_by_s3c_therapeutic_domain": {
            dom: _evaluate_dose_response_subset(d_list, per_dose)
            for dom, d_list in by_domain_3d.items()
        },
    }

    # ------------------------------------------------------------------
    # E4: Replogle K562 & RPE1 Diagnostic + Mode A Pilot (Adjustment #5)
    # ------------------------------------------------------------------
    print("  [Gate E] Running E4 (Replogle K562/RPE1 audit + Mode A pilot)...", flush=True)
    rep_k562 = read_replogle_h5ad(replogle_paths["k562_essential"], dataset_name="k562_essential")
    rep_rpe1 = read_replogle_h5ad(replogle_paths["rpe1"], dataset_name="rpe1")

    k_meta = k562_index.metadata
    k_crispr_genes = {
        k_meta.name[i].strip().upper()
        for i in range(k562_index.n_perturbations)
        if k_meta.modality[i] == "crispr_knockdown"
    }
    b2_genes = [spec.gene for spec in rb.BENCHMARK2_PANEL]
    szalai_10 = list(bnd.SZALAI_STRESS_UP) + list(bnd.SZALAI_PROLIF_DOWN)
    myeloid_cohorts = [
        c for c in mode_b_fixture["cohorts"] if c["lineage_group"] == "myeloid_leukemias_2"
    ]

    def _audit_replogle(ds: ReplogleBulkDataset) -> dict[str, Any]:
        var_set = set(ds.var_genes)
        obs_set = set(ds.perturbed_genes)
        b2_pres = [g for g in b2_genes if g in obs_set]
        b2_miss = [g for g in b2_genes if g not in obs_set]
        sz_pres = [g for g in szalai_10 if g in var_set]
        sz_miss = [g for g in szalai_10 if g not in var_set]
        creeds_m: dict[str, Any] = {}
        for coh in myeloid_cohorts:
            up_g = [str(g).upper() for g, _ in coh["up_genes"]]
            dn_g = [str(g).upper() for g, _ in coh["down_genes"]]
            nu = sum(1 for g in up_g if g in var_set)
            nd = sum(1 for g in dn_g if g in var_set)
            tot = len(up_g) + len(dn_g)
            creeds_m[str(coh["cohort_id"])] = {
                "n_up_input": len(up_g),
                "n_down_input": len(dn_g),
                "n_up_matched": nu,
                "n_down_matched": nd,
                "coverage_ratio": rb._safe_float((nu + nd) / float(max(1, tot))),
            }
        return {
            "dataset_name": ds.dataset_name,
            "n_obs_raw": ds.n_obs_raw,
            "n_obs_core_control": ds.n_obs_core_control,
            "n_obs_non_targeting_excluded": ds.n_obs_non_targeting_excluded,
            "n_obs_retained": ds.n_obs_retained,
            "n_obs_unique_perturbed_genes": ds.n_obs_unique_genes,
            "n_obs_multi_promoter_genes": ds.n_obs_multi_promoter_genes,
            "n_var_raw": ds.n_var_raw,
            "n_var_unique_genes": ds.n_var_unique_genes,
            "n_var_duplicate_symbols_merged": ds.n_var_duplicate_symbols_merged,
            "n_raw_nonfinite_entries_sanitized_to_zero": ds.n_raw_nonfinite_entries,
            "n_raw_nan_entries": ds.n_raw_nan_entries,
            "n_raw_inf_entries": ds.n_raw_inf_entries,
            "raw_nonfinite_gene_counts": dict(ds.nonfinite_gene_counts),
            "var_overlap_k562_aligned_18127": len(var_set & set(k562_index.gene_vocab)),
            "var_overlap_tahoe_solid_19720": len(var_set & set(tahoe_index.gene_vocab)),
            "var_overlap_tahoe_2k_hvg": len(var_set & set(tahoe_genes)),
            "szalai_10_present_count": len(sz_pres),
            "szalai_10_present": sz_pres,
            "szalai_10_missing": sz_miss,
            "creeds_myeloid_coverage": creeds_m,
            "obs_overlap_b2_14_genes_count": len(b2_pres),
            "obs_overlap_b2_14_genes_present": b2_pres,
            "obs_overlap_b2_14_genes_missing": b2_miss,
            "obs_overlap_k562_aligned_428_crispr": len(obs_set & k_crispr_genes),
        }

    # Resolve Benchmark 2 inhibitor -> perturbation_id in k562_aligned
    inh_to_pid: dict[str, str] = {}
    for spec in rb.BENCHMARK2_PANEL:
        for inh in spec.inhibitors:
            if inh not in inh_to_pid:
                with contextlib.suppress(KeyError, ValueError):
                    r_inh = k562_index.resolve(inh, modality="small_molecule")
                    inh_to_pid[inh] = k_meta.perturbation_id[r_inh]

    # Precompute CellGemma K562 Stage 1 reference scores for covered B2 genes
    k_drug_rows = np.asarray(
        [i for i in range(k562_index.n_perturbations) if k_meta.modality[i] == "small_molecule"],
        dtype=np.int64,
    )
    k_drug_pids = [k_meta.perturbation_id[int(r)] for r in k_drug_rows.tolist()]
    k_scorer = DualSpaceScorer(k562_index)
    cg_k562_s1_scores: dict[str, dict[str, float]] = {}
    cg_k562_s1_tie: dict[str, dict[str, float]] = {}
    for spec in rb.BENCHMARK2_PANEL:
        if spec.gene not in set(rep_k562.perturbed_genes):
            continue
        q_row = k562_index.crispr_row(spec.gene)
        q_sig = k_scorer.indexed_query(q_row)
        res = k_scorer.search(
            q_sig,
            direction="mimic",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=len(k_drug_pids),
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        cg_k562_s1_scores[spec.gene] = {
            c.perturbation_id: float(c.tau_score) for c in res.candidates
        }
        cg_k562_s1_tie[spec.gene] = {
            c.perturbation_id: float(c.stage1_xsum or 0.0) for c in res.candidates
        }

    # Pilot Mode A (a): Replogle K562 vs CellGemma K562 on V_a (NO zero-padding!)
    align_va = build_gene_alignment_map(rep_k562.var_genes, k562_index.gene_vocab)
    rep_k562_pert_pos = {g: i for i, g in enumerate(rep_k562.perturbed_genes)}
    q_va_rep: dict[str, NDArray[np.float64]] = {}
    q_va_cg: dict[str, NDArray[np.float64]] = {}
    for spec in rb.BENCHMARK2_PANEL:
        if spec.gene not in rep_k562_pert_pos:
            continue
        q_va_rep[spec.gene] = rep_k562.matrix_f32[rep_k562_pert_pos[spec.gene]][
            align_va.src_indices
        ].astype(np.float64)
        k_cr_row = k562_index.crispr_row(spec.gene)
        q_va_cg[spec.gene] = np.asarray(
            k562_index.stage2_lfc[k_cr_row][align_va.dst_indices], dtype=np.float64
        )

    drugs_va_all_f16 = np.asarray(
        k562_index.stage2_lfc[k_drug_rows][:, align_va.dst_indices], dtype=np.float16
    )
    pilot_mode_a_k562_all = _evaluate_continuous_mode_a_pilot(
        panel_specs=rb.BENCHMARK2_PANEL,
        query_matrix_by_source={
            "replogle_k562_experimental": q_va_rep,
            "cellgemma_k562_stage2": q_va_cg,
        },
        drug_lfc_f16=drugs_va_all_f16,
        drug_pids=k_drug_pids,
        inhibitor_to_pid=inh_to_pid,
        top_ns=(150,),
        reference_stage1_scores=cg_k562_s1_scores,
        reference_stage1_tie=cg_k562_s1_tie,
    )

    # Also on K_shared_tahoe subset of k562_aligned drugs (same exact drugs as Tahoe-100M!)
    k_shared_set = set(k_shared_pids)
    k_shared_in_k562_pos = [i for i, pid in enumerate(k_drug_pids) if pid in k_shared_set]
    k_shared_in_k562_pids = [k_drug_pids[i] for i in k_shared_in_k562_pos]
    drugs_va_kshared_f16 = drugs_va_all_f16[np.asarray(k_shared_in_k562_pos, dtype=np.int64)]
    pilot_mode_a_k562_kshared = _evaluate_continuous_mode_a_pilot(
        panel_specs=rb.BENCHMARK2_PANEL,
        query_matrix_by_source={
            "replogle_k562_experimental": q_va_rep,
            "cellgemma_k562_stage2": q_va_cg,
        },
        drug_lfc_f16=drugs_va_kshared_f16,
        drug_pids=k_shared_in_k562_pids,
        inhibitor_to_pid=inh_to_pid,
        top_ns=(150,),
        reference_stage1_scores=cg_k562_s1_scores,
        reference_stage1_tie=cg_k562_s1_tie,
    )
    del drugs_va_all_f16, drugs_va_kshared_f16

    # Pilot Mode A (b): Replogle K562 vs CellGemma K562 vs shared Tahoe exp drugs (NO zero-pad!)
    # CellGemma K562 vocab is 18,127, so V_b = Replogle_var & Tahoe_2k & k562_vocab for 1:1 parity.
    vb_2way = build_gene_alignment_map(rep_k562.var_genes, tahoe_genes)
    vb_3way = build_gene_alignment_map(vb_2way.shared_genes, k562_index.gene_vocab)
    rep_var_pos = {g: i for i, g in enumerate(rep_k562.var_genes)}
    vb_rep_cols = np.asarray([rep_var_pos[g] for g in vb_3way.shared_genes], dtype=np.int64)
    vb_tahoe_cols = np.asarray([tahoe_gene_to_col[g] for g in vb_3way.shared_genes], dtype=np.int64)
    vb_cg_cols = vb_3way.dst_indices

    q_vb_rep: dict[str, NDArray[np.float64]] = {}
    q_vb_cg: dict[str, NDArray[np.float64]] = {}
    for spec in rb.BENCHMARK2_PANEL:
        if spec.gene not in rep_k562_pert_pos:
            continue
        q_vb_rep[spec.gene] = rep_k562.matrix_f32[rep_k562_pert_pos[spec.gene]][
            vb_rep_cols
        ].astype(np.float64)
        k_cr_row = k562_index.crispr_row(spec.gene)
        q_vb_cg[spec.gene] = np.asarray(
            k562_index.stage2_lfc[k_cr_row][vb_cg_cols], dtype=np.float64
        )

    pilot_mode_a_tahoe_exp: dict[str, Any] = {
        "n_genes_replogle_inter_tahoe_2k": int(vb_2way.n_shared),
        "n_genes_3way_replogle_tahoe_2k_k562_vocab": int(vb_3way.n_shared),
        "reference_stage1_note": (
            f"CellGemma K562 Stage 1 ({k562_index.n_genes} genes vs CellGemma K562 predicted "
            f"drugs on the exact same K_shared={len(k_shared_pids)} PIDs) is reported in "
            "a_vs_k562_aligned_k_shared_tahoe_drugs and omitted from this block to preserve "
            f"strict {vb_3way.n_shared}-gene / Tahoe-experimental symmetry."
        ),
        "by_dose": {},
    }
    for d_lbl in ("0.05uM", "0.5uM", "5.0uM", "all_doses"):
        cat = dose_cats[d_lbl]
        cat_d_pos = {d: i for i, d in enumerate(cat.drugs)}
        d_pids_shared: list[str] = []
        d_rows_in_cat: list[int] = []
        for pid in k_drug_pids:
            t_nm = tahoe_bijection.pid_to_tahoe.get(pid)
            if t_nm is not None and t_nm in cat_d_pos:
                d_pids_shared.append(pid)
                d_rows_in_cat.append(cat_d_pos[t_nm])
        sub_lfc_vb = np.asarray(
            cat.lfc_f16[np.asarray(d_rows_in_cat, dtype=np.int64)][:, vb_tahoe_cols],
            dtype=np.float16,
        )
        pilot_mode_a_tahoe_exp["by_dose"][d_lbl] = _evaluate_continuous_mode_a_pilot(
            panel_specs=rb.BENCHMARK2_PANEL,
            query_matrix_by_source={
                "replogle_k562_experimental": q_vb_rep,
                "cellgemma_k562_stage2": q_vb_cg,
            },
            drug_lfc_f16=sub_lfc_vb,
            drug_pids=d_pids_shared,
            inhibitor_to_pid=inh_to_pid,
            top_ns=(150, 100, 50),
            reference_stage1_scores=None,
            reference_stage1_tie=None,
        )

    # Continuous v0.2 Index Size & Latency Projection (NO stage1_ranks.npz!)
    print("  [Gate E] Measuring continuous v0.2 index size & latency (no stage1)...", flush=True)
    rep_k562_f16 = rep_k562.matrix_f32.astype(np.float16)
    rep_rpe1_f16 = rep_rpe1.matrix_f32.astype(np.float16)
    rep_k562_nulls = build_continuous_stage2_nulls(
        rep_k562_f16, mode="row_robust_zscore", top_ns=(150, 100), sample_cols=32
    )
    rep_rpe1_nulls = build_continuous_stage2_nulls(
        rep_rpe1_f16, mode="row_robust_zscore", top_ns=(150, 100), sample_cols=32
    )

    grid_f32 = bnd.build_quantile_grid()
    size_latency_proj = {
        "tahoe_2k_hvg_experimental": _benchmark_continuous_v2_index_footprint_and_latency(
            label="tahoe_2k_hvg_experimental",
            lfc_f16=pan_all.lfc_f16,
            q_xsum_n150=tahoe_nulls_row["all_doses"]["metrics"]["stage2_xsum_n150"]["q_matrix"],
            q_xcos_n150=tahoe_nulls_row["all_doses"]["metrics"]["stage2_xcos_n150"]["q_matrix"],
            q_xsum_n100=tahoe_nulls_row["all_doses"]["metrics"]["stage2_xsum_n100"]["q_matrix"],
            q_xcos_n100=tahoe_nulls_row["all_doses"]["metrics"]["stage2_xcos_n100"]["q_matrix"],
            quantile_grid_f32=grid_f32,
        ),
        "replogle_k562_essential": _benchmark_continuous_v2_index_footprint_and_latency(
            label="replogle_k562_essential",
            lfc_f16=rep_k562_f16,
            q_xsum_n150=rep_k562_nulls["metrics"]["stage2_xsum_n150"]["q_matrix"],
            q_xcos_n150=rep_k562_nulls["metrics"]["stage2_xcos_n150"]["q_matrix"],
            q_xsum_n100=rep_k562_nulls["metrics"]["stage2_xsum_n100"]["q_matrix"],
            q_xcos_n100=rep_k562_nulls["metrics"]["stage2_xcos_n100"]["q_matrix"],
            quantile_grid_f32=grid_f32,
        ),
        "replogle_rpe1": _benchmark_continuous_v2_index_footprint_and_latency(
            label="replogle_rpe1",
            lfc_f16=rep_rpe1_f16,
            q_xsum_n150=rep_rpe1_nulls["metrics"]["stage2_xsum_n150"]["q_matrix"],
            q_xcos_n150=rep_rpe1_nulls["metrics"]["stage2_xcos_n150"]["q_matrix"],
            q_xsum_n100=rep_rpe1_nulls["metrics"]["stage2_xsum_n100"]["q_matrix"],
            q_xcos_n100=rep_rpe1_nulls["metrics"]["stage2_xcos_n100"]["q_matrix"],
            quantile_grid_f32=grid_f32,
        ),
        "extrapolated_2763x19720_continuous_only": (
            _benchmark_continuous_v2_index_footprint_and_latency(
                label="extrapolated_2763x19720_continuous_only",
                lfc_f16=np.asarray(tahoe_index.stage2_lfc[t_drug_rows], dtype=np.float16),
                q_xsum_n150=tahoe_index.null_quantiles("stage2_xsum_n150")[t_drug_rows],
                q_xcos_n150=tahoe_index.null_quantiles("stage2_xcos_n150")[t_drug_rows],
                q_xsum_n100=tahoe_index.null_quantiles("stage2_xsum_n100")[t_drug_rows],
                q_xcos_n100=tahoe_index.null_quantiles("stage2_xcos_n100")[t_drug_rows],
                quantile_grid_f32=grid_f32,
            )
        ),
    }

    e4_results = {
        "replogle_coverage_audit": {
            "k562_essential": _audit_replogle(rep_k562),
            "rpe1": _audit_replogle(rep_rpe1),
        },
        "pilot_mode_a_adjustment5": {
            "zero_padding_policy": (
                "Strictly ZERO zero-padding: both queries and target drug catalogs are "
                "projected onto exact gene intersections and robust-Z standardized on the "
                "intersection only."
            ),
            "a_vs_k562_aligned_all_2763_drugs": pilot_mode_a_k562_all,
            "a_vs_k562_aligned_k_shared_tahoe_drugs": pilot_mode_a_k562_kshared,
            "b_vs_shared_tahoe_experimental_drugs": pilot_mode_a_tahoe_exp,
        },
        "continuous_v2_size_and_latency_projection_no_stage1": size_latency_proj,
    }

    # ------------------------------------------------------------------
    # E5: License Audit (Adjustment #4) & Tahoe Coverage Trade-Off Table
    # ------------------------------------------------------------------
    print("  [Gate E] Building E5 (License Audit & Tahoe Coverage Trade-Off)...", flush=True)
    license_audit, coverage_tradeoff = build_license_audit_and_coverage_tradeoff(
        hf_repo_audit=hf_repo_audit,
        tahoe_2k_genes=tahoe_genes,
        tahoe_full_gene_meta_path=meta_paths["gene_metadata"],
        tahoe_index=tahoe_index,
        k562_index=k562_index,
        mode_b_fixture=mode_b_fixture,
    )

    return {
        "gate": "gate_e_experimental_first_pilot",
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "tahoe_ingest_summary": agg["ingest_summary"],
        "adjustment2_real_organ_coverage_audit": agg["organ_coverage_audit"],
        "adjustment1_scale_sensitivity_vs_dmso_basal": scale_audit,
        "e1_benchmark1_symmetric_k_shared": e1_results,
        "e2_benchmark4_symmetric_solid_5": e2_results,
        "e3_experimental_dose_response_monotonicity": e3_results,
        "e4_replogle_diagnostic_and_mode_a_pilot": e4_results,
        "e5_license_audit_adjustment4": license_audit,
        "e5_tahoe_coverage_tradeoff": coverage_tradeoff,
    }


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_only_gates(raw: str) -> set[str]:
    """Parse and validate ``--only`` comma-separated gate selector."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "all":
        return set(VALID_GATES)
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    invalid = [p for p in parts if p not in VALID_GATES]
    if invalid:
        raise ValueError(
            f"Unsupported --only gates {invalid!r}; expected 'all' or subset of "
            f"{sorted(VALID_GATES)}"
        )
    return set(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run PhenoCel v0.2 CPU Empirical Decision Gates (A + D + E, $0.00 GPU) "
            "with strict --offline determinism and Zero-PyTorch core compliance."
        )
    )
    parser.add_argument(
        "--indices-root",
        type=Path,
        default=DEFAULT_INDICES_ROOT,
        help="Root directory containing <index_version>/{tahoe_solid,k562_aligned}.",
    )
    parser.add_argument(
        "--index-version",
        type=str,
        default=DEFAULT_INDEX_VERSION,
        help="Frozen index version subdirectory (default: v0.1).",
    )
    parser.add_argument(
        "--catalog-drugs",
        type=Path,
        default=DEFAULT_CATALOG_DRUGS,
        help="Path to catalog_drugs_v0.1.parquet (optional broad_id / pert_iname).",
    )
    parser.add_argument(
        "--s3c-cache",
        type=Path,
        default=DEFAULT_S3C_CACHE,
        help="Local S3C cache directory (.cache/s3c/v0.1).",
    )
    parser.add_argument(
        "--mode-b-fixture",
        type=Path,
        default=DEFAULT_MODE_B_FIXTURE,
        help="Frozen CREEDS + Open Targets 26.09 Mode B cohorts JSON.",
    )
    parser.add_argument(
        "--controls-path",
        type=Path,
        default=None,
        help="Optional explicit controls_sample.json path (auto-discovers HF cache).",
    )
    parser.add_argument(
        "--v2-cache",
        type=Path,
        default=DEFAULT_V2_CACHE,
        help="Cache directory for Tahoe-100M / tahoe-de-rhaister / Replogle artifacts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path (default: benchmarks/v2_gates_a_d_e.json).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset of gate_a,gate_d,gate_e or 'all'.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Strictly forbid all HTTP traffic; fail with FileNotFoundError if caches absent.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    gates = parse_only_gates(args.only)
    offline = bool(args.offline)
    t_total = time.perf_counter()

    controls_path = rb.resolve_controls_path(args.controls_path)
    reg = IndexRegistry(root=args.indices_root, version=args.index_version, offline=True)

    with (
        ContextIndex.load("tahoe_solid", registry=reg) as tahoe_idx,
        ContextIndex.load("k562_aligned", registry=reg) as k562_idx,
    ):
        tahoe_ext = s3c.load_extended_metadata(tahoe_idx)
        k562_ext = s3c.load_extended_metadata(k562_idx)
        broad_info = s3c.load_catalog_broad_info(args.catalog_drugs)

        # Shared L1000 & Mode B fixture assets (always local in .cache/s3c/v0.1 & benchmarks/)
        l1000_cp_catalog = s3c.load_or_fetch_l1000_mean_cp_catalog(
            args.s3c_cache, None, offline=True
        )
        compoundinfo_rows = s3c.load_or_fetch_compoundinfo_beta(args.s3c_cache, None, offline=True)
        l1000_bijection = s3c.build_shared_drug_universe_bijection(
            tahoe_idx, tahoe_ext, broad_info, l1000_cp_catalog, compoundinfo_rows
        )

        if not args.mode_b_fixture.is_file():
            raise FileNotFoundError(f"Mode B fixture not found: {args.mode_b_fixture}")
        mode_b_fixture = json.loads(args.mode_b_fixture.read_text(encoding="utf-8"))

        # Tahoe-100M drug bijection (needed by Gate A and Gate E)
        tahoe_bijection: TahoeBijection | None = None
        if "gate_a" in gates or "gate_e" in gates:
            meta_paths = ensure_tahoe_metadata_cache(args.v2_cache, offline=offline)
            drug_rows_tahoe = pq.read_table(
                meta_paths["drug_metadata"], use_threads=False
            ).to_pylist()
            tahoe_chem, n_smi, n_prs = extract_tahoe_drug_chemistry(drug_rows_tahoe)
            tahoe_bijection = build_v01_to_tahoe_bijection(
                tahoe_idx,
                tahoe_ext,
                broad_info,
                tahoe_chem,
                n_tahoe_with_smiles=n_smi,
                n_tahoe_rdkit_parsed=n_prs,
            )

        payload: dict[str, Any] = {
            "schema_version": "phenocel_v2_gates_a_d_e_v1",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "offline_mode": offline,
            "gates_executed": sorted(gates),
            "provenance": {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "index_version": args.index_version,
                "indices_root": rb._portable_path_str(args.indices_root),
                "tahoe_solid_manifest_sha256": sha256_file(
                    tahoe_idx.context_dir / "manifest.json"
                ),
                "k562_aligned_manifest_sha256": sha256_file(
                    k562_idx.context_dir / "manifest.json"
                ),
                "controls_sample_path": rb._portable_path_str(controls_path),
                "mode_b_fixture_path": rb._portable_path_str(args.mode_b_fixture),
                "mode_b_fixture_sha256": sha256_file(args.mode_b_fixture),
                "v2_cache_root": rb._portable_path_str(args.v2_cache),
                "external_revisions": {
                    "tahoe_100m": {
                        "repo_id": TAHOE_100M_REPO,
                        "revision": TAHOE_100M_REV,
                        "license": TAHOE_100M_LICENSE,
                    },
                    "tahoe_de_rhaister": {
                        "repo_id": TAHOE_DE_REPO,
                        "revision": TAHOE_DE_REV,
                        "license": TAHOE_DE_LICENSE,
                    },
                    "replogle_2022": {
                        "figshare_id": REPLOGLE_FIGSHARE_ID,
                        "doi": REPLOGLE_DOI,
                        "license": REPLOGLE_LICENSE,
                        "k562_essential_md5": REPLOGLE_FILES["k562_essential"]["md5"],
                        "rpe1_md5": REPLOGLE_FILES["rpe1"]["md5"],
                    },
                },
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "pyarrow_version": pa.__version__,
                "rdkit_version": _get_optional_pkg_version("rdkit"),
                "h5py_version": _get_optional_pkg_version("h5py"),
                "platform": platform.platform(),
                "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
            },
        }

        runtimes: dict[str, float] = {}
        t_ecfp4: NDArray[np.float64] | None = None
        t_scaffolds: list[str] | None = None

        if "gate_a" in gates:
            assert tahoe_bijection is not None
            print("[1/3] Running Gate A (Leakage + ECFP4 + Scaffold-Hopping)...", flush=True)
            gate_a_res, t_ecfp4, t_scaffolds = run_gate_a(
                tahoe_index=tahoe_idx,
                k562_index=k562_idx,
                tahoe_ext_meta=tahoe_ext,
                k562_ext_meta=k562_ext,
                catalog_broad_info=broad_info,
                tahoe_bijection=tahoe_bijection,
                l1000_bijection=l1000_bijection,
                compoundinfo_rows=compoundinfo_rows,
            )
            payload["gate_a_leakage_ecfp4_scaffold_hopping"] = gate_a_res
            runtimes["gate_a_s"] = float(gate_a_res["elapsed_seconds"])
            print(f"      Gate A done in {runtimes['gate_a_s']:.2f} s", flush=True)

        if "gate_d" in gates:
            print("[2/3] Running Gate D (Mode C Moderation + Szalai Decoupling)...", flush=True)
            gate_d_res = run_gate_d(
                tahoe_index=tahoe_idx,
                k562_index=k562_idx,
                controls_path=controls_path,
                l1000_bijection=l1000_bijection,
                mode_b_fixture=mode_b_fixture,
                s3c_cache_dir=args.s3c_cache,
            )
            payload["gate_d_mode_c_and_szalai_decoupling"] = gate_d_res
            runtimes["gate_d_s"] = float(gate_d_res["elapsed_seconds"])
            print(f"      Gate D done in {runtimes['gate_d_s']:.2f} s", flush=True)

        if "gate_e" in gates:
            assert tahoe_bijection is not None
            if t_ecfp4 is None or t_scaffolds is None:
                t_d_rows = [
                    i
                    for i in range(tahoe_idx.n_perturbations)
                    if tahoe_idx.metadata.modality[i] == "small_molecule"
                ]
                t_ecfp4, t_scaffolds, _nf, _na = compute_ecfp4_tanimoto_and_scaffolds(
                    [tahoe_ext.smiles_canonical[i] for i in t_d_rows]
                )
            print("[3/3] Running Gate E (Experimental-First Pilot + Licenses)...", flush=True)
            gate_e_res = run_gate_e(
                tahoe_index=tahoe_idx,
                k562_index=k562_idx,
                tahoe_bijection=tahoe_bijection,
                l1000_bijection=l1000_bijection,
                mode_b_fixture=mode_b_fixture,
                s3c_cache_dir=args.s3c_cache,
                v2_cache_root=args.v2_cache,
                ecfp4_tanimoto_tahoe=t_ecfp4,
                murcko_scaffolds_tahoe=t_scaffolds,
                offline=offline,
            )
            payload["gate_e_experimental_first_pilot"] = gate_e_res
            runtimes["gate_e_s"] = float(gate_e_res["elapsed_seconds"])
            print(f"      Gate E done in {runtimes['gate_e_s']:.2f} s", flush=True)

        runtimes["total_s"] = rb._safe_float(time.perf_counter() - t_total)
        payload["runtime_seconds"] = runtimes

        rb.write_json_strict(args.output, payload)
        print(
            f"V2 Gates (A+D+E) JSON written to {args.output} (total {runtimes['total_s']:.2f} s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
