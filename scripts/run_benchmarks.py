"""Reproducible scientific benchmarks and empirical calibration for PhenoCel v0.1.

Executes CPU-only, Zero-PyTorch / Zero-Modal / Zero-pandas / Zero-scikit-learn
validation suites directly over frozen PhenoCel v0.1 indices:

1. **Benchmark 1 — MoA Self-Retrieval** (``SCIENTIFIC_METHODOLOGY.md`` §4.1):
   Leave-one-out retrieval over ``tahoe_solid`` (primary) and ``k562_aligned``
   (diagnostic, post-calibration ``small_molecule`` slice) across ``core_clinical``
   (with 4 Szalai cytotoxicity strata: ``all``, ``non_toxic_z_le_2``,
   ``non_high_toxic_z_le_3``, ``toxic_stratum_z_gt_2``) and ``all_curated``;
   20-metric ablation matrix (Stage 1/2 ``XSum``/``XCos`` raw & ``tau`` at
   ``top_n in {100, 150}``, vectorized Stage 2 Spearman ``rho``, and naive
   full-genome raw-LFC & robust-Z cosine baselines).
2. **Benchmark 2 — Lineage-Aligned Positive Controls & Solid-Tumor Smokes** (§4.2):
   - 14 K562 CRISPRi queries vs 20 canonical inhibitors in ``k562_aligned``
     summarized at 14-query, 13-table-row, and 11-independent-axis levels +
     ``PSMB5``/``Bortezomib``/``Carfilzomib`` cytotoxicity guardrail audit.
   - Lineage-misalignment ablation (K562 CRISPRi projected onto ``shared_18127``
     vs ``tahoe_solid`` drugs, with Stage 2 robust Z-scores computed strictly on
     ``shared_18127`` for BOTH sides — zero-padding forbidden) + Wilcoxon paired
     rank test.
   - ``EGFR`` solid-tumor vs K562 smoke test (14-gene MAPK/PI3K effector panel,
     ``Osimertinib``/``Gefitinib``/``Erlotinib`` concordance, MoA self-retrieval,
     Mode C comparison).
   - ``GPNMB`` Mode C smoke test in ``tahoe_solid`` for BOTH ``direction="up"``
     and ``direction="down"`` (unfiltered & guardrailed) + ``controls_sample.json``
     basal cell-level audit explaining why ``control_cell_indices=[0..4]`` yields
     zero negative LFCs.
3. **Empirical Calibration of S3A Defaults & Guardrails**:
   Joint ``(rank_metric, top_n)`` trade-off, Szalai threshold sweep
   (``Z in {1.5, 2.0, 2.5, 3.0, 3.5}``), promiscuity threshold audit, and
   short-signature conservative ``tau`` attenuation quantification.
4. **Consolidation**:
   Merges CPU benchmarks + optional Gate 5 quantization JSON into canonical
   ``benchmarks/results_v0.1.json`` with full provenance and limitations.

Strict dependency contract: stdlib, ``numpy``, ``scipy``, ``pyarrow``, and ``phenocel.*``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pyarrow as pa
import scipy
import scipy.sparse as sparse
from numpy.typing import NDArray
from scipy import stats

from phenocel.index import (
    DEFAULT_INDEX_VERSION,
    MODEL_ID,
    MODEL_REVISION,
    PINNED_MANIFEST_SHA256,
    ContextIndex,
    IndexRegistry,
    build_gene_alignment_map,
    compute_gene_basal_stats,
    load_controls_sample,
    sha256_file,
)
from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE
from phenocel.scoring import (
    COSINE_EPS,
    DEFAULT_RANK_METRIC,
    DEFAULT_TOP_N,
    PROMISCUITY_ALERT_THRESHOLD,
    STAGE2_ZSCORE_EPS,
    STRESS_ALERT_Z,
    STRESS_HIGH_Z,
    DualSpaceScorer,
    QuerySignature,
    RankMetric,
    build_toxicity_alert,
    compute_tau_vectorized,
    null_metric_key,
    robust_zscore,
    select_top_extreme,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Panel Definitions
# ---------------------------------------------------------------------------

DEFAULT_INDICES_ROOT: Path = Path(".cache/indices")
DEFAULT_CONTROLS_SNAPSHOT: Path = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--google--cellgemma-e4b"
    / "snapshots"
    / MODEL_REVISION
    / "controls_sample.json"
)
DEFAULT_LATENCY_SUMMARY: Path = Path("benchmarks/s3a_scoring_latency.json")

VALID_ONLY_SECTIONS: frozenset[str] = frozenset(
    {"benchmark1", "benchmark2", "calibration", "consolidate"}
)

BENCHMARK1_METRIC_NAMES: tuple[str, ...] = (
    "stage1_xsum_n100_tau",
    "stage1_xsum_n100_raw",
    "stage1_xsum_n150_tau",
    "stage1_xsum_n150_raw",
    "stage1_xcos_n100_tau",
    "stage1_xcos_n100_raw",
    "stage1_xcos_n150_tau",
    "stage1_xcos_n150_raw",
    "stage2_xsum_n100_tau",
    "stage2_xsum_n100_raw",
    "stage2_xsum_n150_tau",
    "stage2_xsum_n150_raw",
    "stage2_xcos_n100_tau",
    "stage2_xcos_n100_raw",
    "stage2_xcos_n150_tau",
    "stage2_xcos_n150_raw",
    "stage2_spearman_n100",
    "stage2_spearman_n150",
    "naive_full_cosine_raw_lfc",
    "naive_full_cosine_zscore",
)

SZALAI_STRATA: tuple[str, ...] = (
    "all",
    "non_toxic_z_le_2",
    "non_high_toxic_z_le_3",
    "toxic_stratum_z_gt_2",
)


@dataclass(frozen=True)
class Benchmark2QuerySpec:
    """Single K562 CRISPRi query specification mapped to §4.2 table row and axis."""

    gene: str
    table_row: int
    table_label: str
    axis_id: str
    axis_label: str
    inhibitors: tuple[str, ...]
    pathway: str


BENCHMARK2_PANEL: tuple[Benchmark2QuerySpec, ...] = (
    Benchmark2QuerySpec(
        gene="BCR",
        table_row=1,
        table_label="BCR",
        axis_id="bcr_abl1",
        axis_label="BCR-ABL1",
        inhibitors=("Imatinib", "Dasatinib", "Nilotinib"),
        pathway="BCR-ABL1 oncogenic fusion (Ph+)",
    ),
    Benchmark2QuerySpec(
        gene="ABL1",
        table_row=2,
        table_label="ABL1",
        axis_id="bcr_abl1",
        axis_label="BCR-ABL1",
        inhibitors=("Imatinib", "Dasatinib", "Nilotinib"),
        pathway="BCR-ABL1 effector tyrosine kinase",
    ),
    Benchmark2QuerySpec(
        gene="HDAC1",
        table_row=3,
        table_label="HDAC1",
        axis_id="hdac1_2",
        axis_label="HDAC1/HDAC2",
        inhibitors=("Vorinostat", "Panobinostat"),
        pathway="Class I histone deacetylase epigenetic remodeling",
    ),
    Benchmark2QuerySpec(
        gene="HDAC2",
        table_row=4,
        table_label="HDAC2",
        axis_id="hdac1_2",
        axis_label="HDAC1/HDAC2",
        inhibitors=("Vorinostat", "Panobinostat"),
        pathway="Class I histone deacetylase (redundant with HDAC1)",
    ),
    Benchmark2QuerySpec(
        gene="MTOR",
        table_row=5,
        table_label="MTOR",
        axis_id="mtor",
        axis_label="MTOR",
        inhibitors=("Everolimus", "Sirolimus"),
        pathway="mTORC1 growth and translation signaling",
    ),
    Benchmark2QuerySpec(
        gene="MYC",
        table_row=6,
        table_label="MYC",
        axis_id="myc_bet",
        axis_label="MYC (BET/BRD4)",
        inhibitors=("JQ1", "Birabresib"),
        pathway="BET/BRD4-MYC transcriptional axis",
    ),
    Benchmark2QuerySpec(
        gene="HSP90AA1",
        table_row=7,
        table_label="HSP90AA1",
        axis_id="hsp90",
        axis_label="HSP90AA1",
        inhibitors=("Tanespimycin", "Luminespib"),
        pathway="HSP90 chaperone oncoprotein stability",
    ),
    Benchmark2QuerySpec(
        gene="PSMB5",
        table_row=8,
        table_label="PSMB5",
        axis_id="psmb5",
        axis_label="PSMB5 (Proteasome)",
        inhibitors=("Bortezomib", "Carfilzomib"),
        pathway="20S proteasome beta-5 subunit (viability/stress control)",
    ),
    Benchmark2QuerySpec(
        gene="TOP2A",
        table_row=9,
        table_label="TOP2A",
        axis_id="top2a",
        axis_label="TOP2A",
        inhibitors=("Etoposide", "Doxorubicin"),
        pathway="DNA topoisomerase II alpha / replicative damage",
    ),
    Benchmark2QuerySpec(
        gene="AURKB",
        table_row=10,
        table_label="AURKB",
        axis_id="aurkb",
        axis_label="AURKB",
        inhibitors=("Barasertib",),
        pathway="Aurora B mitotic kinase",
    ),
    Benchmark2QuerySpec(
        gene="DHFR",
        table_row=11,
        table_label="DHFR",
        axis_id="dhfr",
        axis_label="DHFR",
        inhibitors=("Methotrexate",),
        pathway="Folate metabolism / nucleotide synthesis",
    ),
    Benchmark2QuerySpec(
        gene="RRM1",
        table_row=12,
        table_label="RRM1 / RRM2",
        axis_id="rrm1_2",
        axis_label="RRM1/RRM2",
        inhibitors=("Gemcitabine", "Hydroxyurea"),
        pathway="Ribonucleotide reductase large subunit",
    ),
    Benchmark2QuerySpec(
        gene="RRM2",
        table_row=12,
        table_label="RRM1 / RRM2",
        axis_id="rrm1_2",
        axis_label="RRM1/RRM2",
        inhibitors=("Gemcitabine", "Hydroxyurea"),
        pathway="Ribonucleotide reductase small subunit",
    ),
    Benchmark2QuerySpec(
        gene="XPO1",
        table_row=13,
        table_label="XPO1",
        axis_id="xpo1",
        axis_label="XPO1",
        inhibitors=("Selinexor",),
        pathway="Exportin-1 nuclear export",
    ),
)

BENCHMARK2_PRIMARY_METRICS: tuple[tuple[RankMetric, int], ...] = (
    ("stage1_xsum", 150),
    ("stage1_xsum", 100),
    ("stage1_xcos", 150),
    ("stage1_xcos", 100),
    ("stage2_xsum", 150),
    ("stage2_xcos", 150),
)

BENCHMARK2_ALL_CALIBRATION_METRICS: tuple[tuple[RankMetric, int], ...] = (
    *BENCHMARK2_PRIMARY_METRICS,
    ("stage2_xsum", 100),
    ("stage2_xcos", 100),
)

EGFR_SMOKE_DRUGS: tuple[str, ...] = ("Osimertinib", "Gefitinib", "Erlotinib")
EGFR_MAPK_PANEL: tuple[str, ...] = (
    "EGFR",
    "DUSP6",
    "SPRY2",
    "SPRY4",
    "ETV4",
    "ETV5",
    "CCND1",
    "FOS",
    "FOSL1",
    "EGR1",
    "PHLDA1",
    "MYC",
    "AREG",
    "EREG",
)

CYTOTOXIC_MOA_KEYWORDS: tuple[str, ...] = (
    "proteasome",
    "topoisomerase",
    "tubulin",
    "hsp",
    "cdk",
    "rna polymerase",
    "dna synthesis",
)
BENIGN_MOA_KEYWORDS: tuple[str, ...] = (
    "hmgcr",
    "angiotensin",
    "histamine",
    "adrenergic",
    "calcium channel",
)
SZALAI_SWEEP_THRESHOLDS: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5)
PROMISCUITY_SWEEP_THRESHOLDS: tuple[float, ...] = (0.10, 0.12, 0.15, 0.20, 0.25)
SHORT_SIGNATURE_CONFIGS: tuple[tuple[str, int, int], ...] = (
    ("sym_10", 10, 10),
    ("sym_25", 25, 25),
    ("sym_50", 50, 50),
    ("sym_100", 100, 100),
    ("sym_150", 150, 150),
    ("asym_10_50", 10, 50),
)

_STAGE1_BLOCK_SIZE: int = 512
_STAGE2_BLOCK_SIZE: int = 256
_MICRO_AUROC_ROW_CHUNK: int = 256


# ---------------------------------------------------------------------------
# Strict JSON & Numeric Hygiene Helpers
# ---------------------------------------------------------------------------


def assert_all_finite_json(obj: Any, *, path: str = "$") -> None:
    """Recursively reject ``NaN``/``Inf`` floats anywhere in a JSON payload."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite numpy float {val!r} at {path}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_all_finite_json(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite_json(v, path=f"{path}[{i}]")


def write_json_strict(path: Path, payload: Mapping[str, Any]) -> None:
    """Write strictly finite, sorted UTF-8 LF JSON to ``path``."""
    assert_all_finite_json(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _safe_float(val: float | np.floating[Any]) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite float, got {val!r}")
    return fval


def _summarize_1d(arr: NDArray[np.float64]) -> dict[str, float | int]:
    """Compact deterministic summary statistics for a non-empty 1D finite array."""
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "min": _safe_float(np.min(arr)),
        "p05": _safe_float(np.percentile(arr, 5)),
        "p25": _safe_float(np.percentile(arr, 25)),
        "p50": _safe_float(np.percentile(arr, 50)),
        "p75": _safe_float(np.percentile(arr, 75)),
        "p90": _safe_float(np.percentile(arr, 90)),
        "p95": _safe_float(np.percentile(arr, 95)),
        "p99": _safe_float(np.percentile(arr, 99)),
        "max": _safe_float(np.max(arr)),
        "mean": _safe_float(np.mean(arr)),
        "std": _safe_float(np.std(arr)),
    }


def _safe_spearman_pair(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Anti-NaN Spearman correlation between two equal-length 1D arrays."""
    if a.size < 2 or a.size != b.size:
        return 0.0
    ra = np.asarray(stats.rankdata(a), dtype=np.float64)
    rb = np.asarray(stats.rankdata(b), dtype=np.float64)
    ca = ra - float(np.mean(ra))
    cb = rb - float(np.mean(rb))
    denom = float(np.linalg.norm(ca)) * float(np.linalg.norm(cb))
    if not math.isfinite(denom) or denom <= 0.0:
        return 0.0
    return float(np.clip(float(np.dot(ca, cb)) / denom, -1.0, 1.0))


def _safe_pearson_pair(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Anti-NaN Pearson correlation between two equal-length 1D arrays."""
    if a.size < 2 or a.size != b.size:
        return 0.0
    ca = a - float(np.mean(a))
    cb = b - float(np.mean(b))
    denom = float(np.linalg.norm(ca)) * float(np.linalg.norm(cb))
    if not math.isfinite(denom) or denom <= 0.0:
        return 0.0
    return float(np.clip(float(np.dot(ca, cb)) / denom, -1.0, 1.0))


def _safe_wilcoxon_less(
    aligned: Sequence[float],
    misaligned: Sequence[float],
) -> dict[str, float | int]:
    """Paired Wilcoxon signed-rank test (H1: aligned < misaligned), zero-diff safe."""
    a = np.asarray(aligned, dtype=np.float64)
    b = np.asarray(misaligned, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Invalid paired arrays for Wilcoxon test: {a.shape} vs {b.shape}")
    diffs = a - b
    n_improved = int(np.sum(diffs < 0.0))
    n_tied = int(np.sum(diffs == 0.0))
    n_worsened = int(np.sum(diffs > 0.0))
    n_nonzero = n_improved + n_worsened
    if n_nonzero == 0:
        stat_val, p_val = 0.0, 1.0
    else:
        res = stats.wilcoxon(a, b, alternative="less", zero_method="wilcox")
        stat_val = _safe_float(res.statistic)
        p_val = _safe_float(res.pvalue)
    return {
        "n_pairs": int(a.size),
        "n_nonzero": n_nonzero,
        "n_improved": n_improved,
        "n_tied": n_tied,
        "n_worsened": n_worsened,
        "median_delta_aligned_minus_misaligned": _safe_float(np.median(diffs)),
        "mean_delta_aligned_minus_misaligned": _safe_float(np.mean(diffs)),
        "statistic": stat_val,
        "pvalue_one_sided_less": p_val,
    }


# ---------------------------------------------------------------------------
# Exact Tie-Safe Retrieval Metrics (Pure NumPy / SciPy)
# ---------------------------------------------------------------------------


def compute_exact_binary_auroc(
    scores: NDArray[np.float64],
    pos_indices: NDArray[np.int64],
) -> float:
    """Exact tie-safe Mann-Whitney U AUROC via ``scipy.stats.rankdata(..., method='average')``."""
    n_total = int(scores.size)
    n_pos = int(pos_indices.size)
    n_neg = n_total - n_pos
    if n_pos <= 0 or n_neg <= 0:
        raise ValueError(f"AUROC requires >=1 positive and >=1 negative (got {n_pos}, {n_neg})")
    ranks = np.asarray(stats.rankdata(scores, method="average"), dtype=np.float64)
    rank_sum_pos = float(np.sum(ranks[pos_indices]))
    u_stat = rank_sum_pos - (float(n_pos) * float(n_pos + 1)) / 2.0
    return float(np.clip(u_stat / (float(n_pos) * float(n_neg)), 0.0, 1.0))


def compute_exact_micro_auroc(
    score_matrix: NDArray[np.float64],
    query_local_indices: NDArray[np.int64],
    pos_local_by_query: Sequence[NDArray[np.int64]],
    *,
    row_chunk: int = _MICRO_AUROC_ROW_CHUNK,
) -> float:
    """Exact tie-safe pair-pooled global micro-AUROC across all off-diagonal ``(q, k)`` pairs.

    Sorts all off-diagonal scores once (``all_sorted``) and locates the much smaller
    positive score vector via ``np.searchsorted(..., side="left"/"right")``, using the
    exact Mann-Whitney identity ``U = 0.5 * (sum(idx_l) + sum(idx_r) - n_p^2)`` (valid
    under arbitrary ties).
    """
    _ = row_chunk
    n_queries = int(query_local_indices.size)
    n_pool = int(score_matrix.shape[1])
    if n_queries == 0 or n_pool < 2:
        raise ValueError("Micro-AUROC requires >= 1 query and pool size >= 2")

    pos_chunks: list[NDArray[np.float64]] = []
    for q_idx, pos_cols in zip(query_local_indices.tolist(), pos_local_by_query, strict=True):
        if pos_cols.size > 0:
            pos_chunks.append(score_matrix[q_idx, pos_cols])
    if not pos_chunks:
        raise ValueError("Micro-AUROC requires at least one positive pair")

    pos_scores = np.concatenate(pos_chunks).astype(np.float64, copy=False)
    n_p = int(pos_scores.size)
    total_pairs = n_queries * (n_pool - 1)
    n_n = total_pairs - n_p
    if n_n <= 0:
        raise ValueError("Micro-AUROC requires at least one negative pair")

    sub = score_matrix[query_local_indices, :]
    keep = np.ones((n_queries, n_pool), dtype=np.bool_)
    keep[np.arange(n_queries, dtype=np.int64), query_local_indices] = False
    all_sorted = np.sort(sub[keep])

    idx_l = int(np.searchsorted(all_sorted, pos_scores, side="left").sum(dtype=np.int64))
    idx_r = int(np.searchsorted(all_sorted, pos_scores, side="right").sum(dtype=np.int64))
    u_stat = 0.5 * float(idx_l + idx_r - n_p * n_p)
    return float(np.clip(u_stat / (float(n_p) * float(n_n)), 0.0, 1.0))


# ---------------------------------------------------------------------------
# MoA Class Extraction & Stratum Evaluation (Benchmark 1)
# ---------------------------------------------------------------------------


def extract_moa_class_members(
    index: ContextIndex,
    pool_global_rows: NDArray[np.int64],
    *,
    mode: Literal["exact_moa", "atomic_moa_list"],
    min_class_size: int,
) -> dict[str, list[int]]:
    """Build qualifying MoA class -> list of local pool indices strictly inside the pool."""
    meta = index.metadata
    raw_classes: dict[str, list[int]] = {}

    for local_i, global_r in enumerate(pool_global_rows.tolist()):
        if mode == "exact_moa":
            moa_str = meta.moa[global_r]
            if moa_str is not None:
                norm = moa_str.strip().lower()
                if norm:
                    raw_classes.setdefault(norm, []).append(local_i)
        else:
            seen_labels: set[str] = set()
            entries = meta.moa_list[global_r]
            if entries:
                for tok in entries:
                    for piece in tok.split("|"):
                        norm = piece.strip().lower()
                        if norm and norm not in seen_labels:
                            seen_labels.add(norm)
                            raw_classes.setdefault(norm, []).append(local_i)
            elif meta.moa[global_r] is not None:
                for piece in meta.moa[global_r].split("|"):
                    norm = piece.strip().lower()
                    if norm and norm not in seen_labels:
                        seen_labels.add(norm)
                        raw_classes.setdefault(norm, []).append(local_i)

    n_pool = int(pool_global_rows.size)
    return {
        cls_name: members
        for cls_name, members in sorted(raw_classes.items())
        if len(members) >= min_class_size and len(members) < n_pool
    }


def _evaluate_moa_config_from_precomputed_ranks(
    score_matrix: NDArray[np.float64],
    pool_size: int,
    q_to_row: Mapping[int, int],
    ranks_mat: NDArray[np.float64],
    inv_rank_mat: NDArray[np.int32],
    class_members: Mapping[str, list[int]],
) -> dict[str, Any]:
    """Compute exact macro-by-class, query-mean, and pair-pooled micro retrieval metrics."""
    if not class_members or pool_size < 2:
        return {
            "n_classes": 0,
            "n_queries": 0,
            "n_pool": pool_size,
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

    n_cands = pool_size - 1
    k_eff = min(10, n_cands)

    # 1. Macro-by-class: equal weight per qualifying class c.
    cls_aurocs: list[float] = []
    cls_r10: list[float] = []
    cls_r10_cap: list[float] = []
    cls_h10: list[float] = []
    cls_p10: list[float] = []
    cls_mrr: list[float] = []

    query_to_pos_union: dict[int, set[int]] = {}

    for members in class_members.values():
        n_pos = len(members) - 1
        n_neg = n_cands - n_pos
        if n_pos <= 0 or n_neg <= 0:
            continue

        q_aurocs: list[float] = []
        q_r10: list[float] = []
        q_r10_cap: list[float] = []
        q_h10: list[float] = []
        q_p10: list[float] = []
        q_mrr: list[float] = []

        for q in members:
            others = [m for m in members if m != q]
            query_to_pos_union.setdefault(q, set()).update(others)

            pos_arr = np.asarray(others, dtype=np.int64)
            r_idx = q_to_row[q]
            ranks_q = ranks_mat[r_idx]
            inv_rank_q = inv_rank_mat[r_idx]

            u_stat = float(np.sum(ranks_q[pos_arr])) - (float(n_pos) * float(n_pos + 1)) / 2.0
            q_aurocs.append(float(np.clip(u_stat / (float(n_pos) * float(n_neg)), 0.0, 1.0)))

            pos_order_ranks = inv_rank_q[pos_arr]
            top10_hits = int(np.sum(pos_order_ranks <= k_eff))
            first_rank = int(np.min(pos_order_ranks))

            q_r10.append(float(top10_hits) / float(n_pos))
            q_r10_cap.append(float(top10_hits) / float(min(10, n_pos)))
            q_h10.append(1.0 if top10_hits > 0 else 0.0)
            q_p10.append(float(top10_hits) / float(k_eff))
            q_mrr.append(1.0 / float(first_rank))

        cls_aurocs.append(float(np.mean(q_aurocs)))
        cls_r10.append(float(np.mean(q_r10)))
        cls_r10_cap.append(float(np.mean(q_r10_cap)))
        cls_h10.append(float(np.mean(q_h10)))
        cls_p10.append(float(np.mean(q_p10)))
        cls_mrr.append(float(np.mean(q_mrr)))

    # 2. Query-mean & pair-pooled micro-global across all qualifying queries q.
    valid_queries: list[int] = []
    valid_pos_pool_arrays: list[NDArray[np.int64]] = []
    qm_aurocs: list[float] = []
    qm_r10: list[float] = []
    qm_r10_cap: list[float] = []
    qm_h10: list[float] = []
    qm_p10: list[float] = []
    qm_mrr: list[float] = []

    for q in sorted(query_to_pos_union.keys()):
        pos_sorted_pool = sorted(query_to_pos_union[q])
        n_pos = len(pos_sorted_pool)
        n_neg = n_cands - n_pos
        if n_pos <= 0 or n_neg <= 0:
            continue
        valid_queries.append(q)
        pos_pool_arr = np.asarray(pos_sorted_pool, dtype=np.int64)
        valid_pos_pool_arrays.append(pos_pool_arr)

        r_idx = q_to_row[q]
        ranks_q = ranks_mat[r_idx]
        inv_rank_q = inv_rank_mat[r_idx]

        u_stat = float(np.sum(ranks_q[pos_pool_arr])) - (float(n_pos) * float(n_pos + 1)) / 2.0
        qm_aurocs.append(float(np.clip(u_stat / (float(n_pos) * float(n_neg)), 0.0, 1.0)))

        pos_order_ranks = inv_rank_q[pos_pool_arr]
        top10_hits = int(np.sum(pos_order_ranks <= k_eff))
        first_rank = int(np.min(pos_order_ranks))

        qm_r10.append(float(top10_hits) / float(n_pos))
        qm_r10_cap.append(float(top10_hits) / float(min(10, n_pos)))
        qm_h10.append(1.0 if top10_hits > 0 else 0.0)
        qm_p10.append(float(top10_hits) / float(k_eff))
        qm_mrr.append(1.0 / float(first_rank))

    if not valid_queries:
        return {
            "n_classes": 0,
            "n_queries": 0,
            "n_pool": pool_size,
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

    micro_auroc = compute_exact_micro_auroc(
        score_matrix,
        np.asarray(valid_queries, dtype=np.int64),
        valid_pos_pool_arrays,
    )

    return {
        "n_classes": int(len(cls_aurocs)),
        "n_queries": int(len(valid_queries)),
        "n_pool": int(pool_size),
        "macro_auroc": _safe_float(np.mean(cls_aurocs)),
        "micro_auroc": _safe_float(micro_auroc),
        "query_mean_auroc": _safe_float(np.mean(qm_aurocs)),
        "macro_recall_at_10": _safe_float(np.mean(cls_r10)),
        "macro_recall_at_10_capped": _safe_float(np.mean(cls_r10_cap)),
        "macro_hit_at_10": _safe_float(np.mean(cls_h10)),
        "macro_precision_at_10": _safe_float(np.mean(cls_p10)),
        "macro_mrr": _safe_float(np.mean(cls_mrr)),
        "query_mean_recall_at_10": _safe_float(np.mean(qm_r10)),
        "query_mean_recall_at_10_capped": _safe_float(np.mean(qm_r10_cap)),
        "query_mean_hit_at_10": _safe_float(np.mean(qm_h10)),
        "query_mean_precision_at_10": _safe_float(np.mean(qm_p10)),
        "query_mean_mrr": _safe_float(np.mean(qm_mrr)),
    }


def _compute_single_pass_ranks_and_inv(
    sub_block: NDArray[np.float64],
    pool_global_rows: NDArray[np.int64],
    *,
    is_global_sorted: bool,
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Compute exact candidate average ranks and deterministic ``(-score, row_idx)`` ranks."""
    q_count, p_size = sub_block.shape
    if is_global_sorted:
        order = np.argsort(-sub_block, axis=1, kind="stable")
    else:
        order = np.empty((q_count, p_size), dtype=np.int64)
        for i in range(q_count):
            order[i] = np.lexsort((pool_global_rows, -sub_block[i]))

    sorted_vals = np.take_along_axis(sub_block, order, axis=1)
    diff = np.empty((q_count, p_size), dtype=np.bool_)
    diff[:, 0] = True
    diff[:, 1:] = sorted_vals[:, 1:] != sorted_vals[:, :-1]
    idx_grid = np.broadcast_to(np.arange(p_size, dtype=np.int32), (q_count, p_size))
    starts = np.maximum.accumulate(np.where(diff, idx_grid, 0), axis=1)
    diff_end = np.empty((q_count, p_size), dtype=np.bool_)
    diff_end[:, -1] = True
    diff_end[:, :-1] = diff[:, 1:]
    ends = np.minimum.accumulate(
        np.where(diff_end, idx_grid, p_size - 1)[:, ::-1], axis=1
    )[:, ::-1]
    # Diagonal entry is -inf at descending index p_size - 1; finite candidates span 0..p_size-2.
    # Ascending 1-based rank among p_size - 1 finite candidates is (p_size - 1) - 0.5*(start + end).
    asc_avg = float(p_size - 1) - 0.5 * (starts.astype(np.float64) + ends.astype(np.float64))

    ranks_out = np.empty((q_count, p_size), dtype=np.float64)
    np.put_along_axis(ranks_out, order, asc_avg, axis=1)

    inv_out = np.empty((q_count, p_size), dtype=np.int32)
    rank_seq = np.broadcast_to(np.arange(1, p_size + 1, dtype=np.int32), (q_count, p_size))
    np.put_along_axis(inv_out, order, rank_seq, axis=1)
    return ranks_out, inv_out


def evaluate_score_matrix_on_stratum(
    score_matrix: NDArray[np.float64],
    pool_global_rows: NDArray[np.int64],
    moa_configs: Mapping[str, dict[str, list[int]]],
) -> dict[str, dict[str, Any]]:
    """Evaluate a ``(P, P)`` score matrix across all MoA configs sharing one ranking pass."""
    pool_size = int(pool_global_rows.size)
    if score_matrix.shape != (pool_size, pool_size):
        raise ValueError(
            f"score_matrix shape {score_matrix.shape} != expected ({pool_size}, {pool_size})"
        )

    all_queries_sorted = sorted(
        {q for cls_map in moa_configs.values() for members in cls_map.values() for q in members}
    )
    q_to_row = {q: i for i, q in enumerate(all_queries_sorted)}
    q_count = len(all_queries_sorted)

    if pool_size >= 2 and q_count > 0:
        q_arr = np.asarray(all_queries_sorted, dtype=np.int64)
        sub_all = score_matrix[q_arr, :].copy()
        sub_all[np.arange(q_count, dtype=np.int64), q_arr] = -np.inf
        is_sorted = bool(np.all(np.diff(pool_global_rows) > 0))
        n_workers = min(8, os.cpu_count() or 1)
        if q_count >= 256 and n_workers > 1:
            chunks = np.array_split(np.arange(q_count, dtype=np.int64), n_workers)
            ranks_mat = np.empty((q_count, pool_size), dtype=np.float64)
            inv_rank_mat = np.empty((q_count, pool_size), dtype=np.int32)

            def _rank_chunk(idx_chunk: NDArray[np.int64]) -> tuple[
                NDArray[np.int64], NDArray[np.float64], NDArray[np.int32]
            ]:
                r_c, inv_c = _compute_single_pass_ranks_and_inv(
                    sub_all[idx_chunk], pool_global_rows, is_global_sorted=is_sorted
                )
                return idx_chunk, r_c, inv_c

            with ThreadPoolExecutor(max_workers=n_workers) as pool_ex:
                for idx_c, r_c, inv_c in pool_ex.map(_rank_chunk, chunks):
                    ranks_mat[idx_c] = r_c
                    inv_rank_mat[idx_c] = inv_c
        else:
            ranks_mat, inv_rank_mat = _compute_single_pass_ranks_and_inv(
                sub_all, pool_global_rows, is_global_sorted=is_sorted
            )
    else:
        ranks_mat = np.empty((0, pool_size), dtype=np.float64)
        inv_rank_mat = np.empty((0, pool_size), dtype=np.int32)

    cfg_items = list(moa_configs.items())
    n_cfg_workers = min(len(cfg_items), os.cpu_count() or 1)
    if q_count >= 256 and n_cfg_workers > 1:
        with ThreadPoolExecutor(max_workers=n_cfg_workers) as pool_ex:
            futs = [
                (
                    cfg_name,
                    pool_ex.submit(
                        _evaluate_moa_config_from_precomputed_ranks,
                        score_matrix,
                        pool_size,
                        q_to_row,
                        ranks_mat,
                        inv_rank_mat,
                        cls_map,
                    ),
                )
                for cfg_name, cls_map in cfg_items
            ]
            return {cfg_name: fut.result() for cfg_name, fut in futs}

    return {
        cfg_name: _evaluate_moa_config_from_precomputed_ranks(
            score_matrix, pool_size, q_to_row, ranks_mat, inv_rank_mat, cls_map
        )
        for cfg_name, cls_map in cfg_items
    }


# ---------------------------------------------------------------------------
# Vectorized All-vs-All Score Matrix Operators (1:1 Parity with DualSpaceScorer)
# ---------------------------------------------------------------------------


def _assemble_csr_operators(
    m: int,
    g: int,
    sign_indices: list[NDArray[np.int64]],
    sign_data: list[NDArray[np.float64]],
    val_indices: list[NDArray[np.int64]],
    val_data: list[NDArray[np.float64]],
    row_nnz: list[int],
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(row_nnz, out=indptr[1:])
    total_nnz = int(indptr[-1])
    if total_nnz == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_d = np.empty(0, dtype=np.float64)
        z = sparse.csr_matrix((empty_d, empty_i, indptr), shape=(m, g), dtype=np.float64)
        return z, z.copy(), z.copy()

    all_cols = np.concatenate(sign_indices).astype(np.int32, copy=False)
    all_sign = np.concatenate(sign_data).astype(np.float64, copy=False)
    all_val_cols = np.concatenate(val_indices).astype(np.int32, copy=False)
    all_val = np.concatenate(val_data).astype(np.float64, copy=False)
    all_mask = np.ones(total_nnz, dtype=np.float64)

    q_sign = sparse.csr_matrix((all_sign, all_cols, indptr.copy()), shape=(m, g), dtype=np.float64)
    q_val = sparse.csr_matrix(
        (all_val, all_val_cols, indptr.copy()), shape=(m, g), dtype=np.float64
    )
    q_mask = sparse.csr_matrix(
        (all_mask, all_cols.copy(), indptr.copy()), shape=(m, g), dtype=np.float64
    )
    q_sign.sort_indices()
    q_val.sort_indices()
    q_mask.sort_indices()
    return q_sign, q_val, q_mask


def compute_stage1_all_vs_all(
    stage1_csr: sparse.csr_matrix,
    top_n: int,
    *,
    block_size: int = _STAGE1_BLOCK_SIZE,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute directed ``(D, D)`` ``(S_xsum, S_xcos)`` in ``float64`` with exact scorer parity."""
    csr = stage1_csr.tocsr()
    m, g = csr.shape
    sign_idx: list[NDArray[np.int64]] = []
    sign_dat: list[NDArray[np.float64]] = []
    val_idx: list[NDArray[np.int64]] = []
    val_dat: list[NDArray[np.float64]] = []
    row_nnz: list[int] = []

    for row_i in range(m):
        start = int(csr.indptr[row_i])
        end = int(csr.indptr[row_i + 1])
        if start == end:
            row_nnz.append(0)
            continue
        r_cols = csr.indices[start:end].astype(np.int64, copy=False)
        r_vals = csr.data[start:end].astype(np.float64, copy=False)
        pos_c, pos_v, neg_c, neg_v = select_top_extreme(r_cols, r_vals, top_n)
        n_pos = int(pos_c.size)
        n_neg = int(neg_c.size)
        n_tot = n_pos + n_neg
        row_nnz.append(n_tot)
        if n_tot == 0:
            continue
        s_cols = np.concatenate([pos_c, neg_c])
        s_signs = np.concatenate(
            [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
        )
        s_vals = np.concatenate([pos_v, neg_v])
        norm_q = float(np.linalg.norm(s_vals))
        s_unit = s_vals / norm_q if norm_q > 0.0 else np.zeros_like(s_vals)
        sign_idx.append(s_cols)
        sign_dat.append(s_signs)
        val_idx.append(s_cols)
        val_dat.append(s_unit)

    q_sign, q_val, q_mask = _assemble_csr_operators(
        m, g, sign_idx, sign_dat, val_idx, val_dat, row_nnz
    )
    s_xsum = np.empty((m, m), dtype=np.float64)
    s_xcos = np.empty((m, m), dtype=np.float64)
    step = max(1, int(block_size))
    for col_start in range(0, m, step):
        col_end = min(m, col_start + step)
        r_block = csr[col_start:col_end].toarray().astype(np.float64, copy=False)
        r_block_t = r_block.T
        s_xsum[:, col_start:col_end] = q_sign @ r_block_t
        num = q_val @ r_block_t
        ref_sq = q_mask @ (r_block * r_block).T
        denom = np.sqrt(np.maximum(0.0, ref_sq)) + COSINE_EPS
        s_xcos[:, col_start:col_end] = np.clip(num / denom, -1.0, 1.0)
    return s_xsum, s_xcos


def compute_stage2_z_matrix(
    stage2_lfc_f16: NDArray[np.float16],
    row_indices: NDArray[np.int64],
    *,
    eps: float = STAGE2_ZSCORE_EPS,
    chunk_rows: int = 128,
) -> NDArray[np.float64]:
    """Compute Stage 2 robust Z-score matrix strictly per ``STAGE2_ZSCORE_CONTRACT``."""
    m = int(row_indices.size)
    g = int(stage2_lfc_f16.shape[1])
    z_mat = np.empty((m, g), dtype=np.float64)
    step = max(1, int(chunk_rows))
    for start in range(0, m, step):
        end = min(m, start + step)
        chunk = np.asarray(stage2_lfc_f16[row_indices[start:end]], dtype=np.float64)
        meds = np.median(chunk, axis=1)
        mads = np.median(np.abs(chunk - meds[:, None]), axis=1)
        pos_mad = mads > 0.0
        for local_i in range(end - start):
            dst_row = start + local_i
            if bool(pos_mad[local_i]):
                scale = 1.4826 * float(mads[local_i]) + eps
                z_mat[dst_row] = (chunk[local_i] - float(meds[local_i])) / scale
            else:
                z_mat[dst_row] = robust_zscore(chunk[local_i], eps=eps)
    return z_mat


def compute_stage2_all_vs_all(
    z_mat: NDArray[np.float64],
    top_n: int,
    *,
    block_size: int = _STAGE2_BLOCK_SIZE,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    list[tuple[NDArray[np.int64], NDArray[np.float64]]],
]:
    """Compute directed ``(D, D)`` Stage 2 ``(S_xsum, S_xcos)`` and per-query ``(S_q, q_vals)``."""
    m, g = z_mat.shape
    col_arange = np.arange(g, dtype=np.int64)
    sign_idx: list[NDArray[np.int64]] = []
    sign_dat: list[NDArray[np.float64]] = []
    val_idx: list[NDArray[np.int64]] = []
    val_dat: list[NDArray[np.float64]] = []
    row_nnz: list[int] = []
    query_supports: list[tuple[NDArray[np.int64], NDArray[np.float64]]] = []

    for row_i in range(m):
        z_row = z_mat[row_i]
        nz_cols = np.flatnonzero(z_row != 0.0)
        if nz_cols.size < g:
            active_cols = nz_cols
            active_vals = z_row[nz_cols]
        else:
            active_cols = col_arange
            active_vals = z_row
        pos_c, pos_v, neg_c, neg_v = select_top_extreme(active_cols, active_vals, top_n)
        n_pos = int(pos_c.size)
        n_neg = int(neg_c.size)
        n_tot = n_pos + n_neg
        row_nnz.append(n_tot)
        if n_tot == 0:
            query_supports.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)))
            continue
        s_cols = np.concatenate([pos_c, neg_c])
        s_signs = np.concatenate(
            [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
        )
        s_vals = np.concatenate([pos_v, neg_v])
        norm_q = float(np.linalg.norm(s_vals))
        s_unit = s_vals / norm_q if norm_q > 0.0 else np.zeros_like(s_vals)
        sign_idx.append(s_cols)
        sign_dat.append(s_signs)
        val_idx.append(s_cols)
        val_dat.append(s_unit)
        query_supports.append((s_cols, s_vals))

    q_sign, q_val, q_mask = _assemble_csr_operators(
        m, g, sign_idx, sign_dat, val_idx, val_dat, row_nnz
    )
    s_xsum = np.empty((m, m), dtype=np.float64)
    s_xcos = np.empty((m, m), dtype=np.float64)
    step = max(1, int(block_size))
    for col_start in range(0, m, step):
        col_end = min(m, col_start + step)
        z_block = z_mat[col_start:col_end]
        z_block_t = z_block.T
        s_xsum[:, col_start:col_end] = q_sign @ z_block_t
        num = q_val @ z_block_t
        ref_sq = q_mask @ (z_block * z_block).T
        denom = np.sqrt(np.maximum(0.0, ref_sq)) + COSINE_EPS
        s_xcos[:, col_start:col_end] = np.clip(num / denom, -1.0, 1.0)
    return s_xsum, s_xcos, query_supports


def compute_stage2_spearman_all_vs_all(
    z_mat: NDArray[np.float64],
    query_supports: Sequence[tuple[NDArray[np.int64], NDArray[np.float64]]],
    *,
    rank_matrix_f: NDArray[Any] | None = None,
    active_query_indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Vectorized all-vs-all Stage 2 Spearman ``rho`` (1:1 parity with ``_safe_spearman_rows``).

    Zero Python loops over ``M x M`` pairs: uses Fortran-contiguous column slicing,
    exact tie-averaged permutation-invariant rank dot products, and thread parallelism
    across queries.
    """
    m = int(z_mat.shape[0])
    s_rho = np.zeros((m, m), dtype=np.float64)
    src_f = rank_matrix_f if rank_matrix_f is not None else np.asfortranarray(z_mat)
    q_list = (
        list(active_query_indices) if active_query_indices is not None else list(range(m))
    )

    def _compute_one(q_idx: int) -> tuple[int, NDArray[np.float64]]:
        s_cols, q_vals = query_supports[q_idx]
        n_cols = int(s_cols.size)
        if n_cols < 2:
            return q_idx, np.zeros(m, dtype=np.float64)
        q_ranks = np.asarray(stats.rankdata(q_vals), dtype=np.float64)
        q_centered = q_ranks - float(np.mean(q_ranks))
        q_norm = float(np.linalg.norm(q_centered))
        if not math.isfinite(q_norm) or q_norm == 0.0:
            return q_idx, np.zeros(m, dtype=np.float64)

        sub = src_f[:, s_cols]
        order = np.argsort(sub, axis=1, kind="quicksort")
        sorted_a = np.take_along_axis(sub, order, axis=1)
        diff = np.empty((m, n_cols), dtype=np.bool_)
        diff[:, 0] = True
        diff[:, 1:] = sorted_a[:, 1:] != sorted_a[:, :-1]
        idx_grid = np.broadcast_to(np.arange(n_cols, dtype=np.int32), (m, n_cols))
        starts = np.maximum.accumulate(np.where(diff, idx_grid, 0), axis=1)
        diff_end = np.empty((m, n_cols), dtype=np.bool_)
        diff_end[:, -1] = True
        diff_end[:, :-1] = diff[:, 1:]
        ends = np.minimum.accumulate(
            np.where(diff_end, idx_grid, n_cols - 1)[:, ::-1], axis=1
        )[:, ::-1]
        c_centered = (0.5 * (starts + ends) - 0.5 * float(n_cols - 1)).astype(np.float64)
        c_norms = np.linalg.norm(c_centered, axis=1)
        dots = np.einsum("ij,ij->i", c_centered, q_centered[order])
        denom = q_norm * c_norms
        valid = np.isfinite(denom) & (denom > 0.0)
        row_out = np.zeros(m, dtype=np.float64)
        if bool(np.any(valid)):
            row_out[valid] = np.clip(dots[valid] / denom[valid], -1.0, 1.0)
        row_out[~np.isfinite(row_out)] = 0.0
        return q_idx, row_out

    n_workers = min(10, os.cpu_count() or 1)
    if len(q_list) >= 64 and n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool_ex:
            for q_idx, row_out in pool_ex.map(_compute_one, q_list):
                s_rho[q_idx] = row_out
    else:
        for q_idx in q_list:
            _, row_out = _compute_one(q_idx)
            s_rho[q_idx] = row_out
    return s_rho


def compute_full_genome_cosine_matrix(mat_f64: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute exact full-genome ``(D, D)`` cosine similarity matrix in ``float64``."""
    norms = np.linalg.norm(mat_f64, axis=1)
    unit = mat_f64 / (norms[:, None] + COSINE_EPS)
    return np.clip(unit @ unit.T, -1.0, 1.0).astype(np.float64, copy=False)


def calibrate_matrix_tau(
    s_raw: NDArray[np.float64],
    q_rows_f32: NDArray[np.float32],
    quantile_grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply exact ``compute_tau_vectorized`` row-by-row using frozen catalog quantiles."""
    m = int(s_raw.shape[0])
    s_tau = np.empty_like(s_raw, dtype=np.float64)
    n_workers = min(8, os.cpu_count() or 1)
    if m >= 256 and n_workers > 1:
        chunks = np.array_split(np.arange(m, dtype=np.int64), n_workers)

        def _cal_chunk(rows: NDArray[np.int64]) -> None:
            for r in rows.tolist():
                s_tau[r] = compute_tau_vectorized(s_raw[r], q_rows_f32, quantile_grid)

        with ThreadPoolExecutor(max_workers=n_workers) as pool_ex:
            list(pool_ex.map(_cal_chunk, chunks))
    else:
        for row_i in range(m):
            s_tau[row_i] = compute_tau_vectorized(s_raw[row_i], q_rows_f32, quantile_grid)
    return s_tau


# ---------------------------------------------------------------------------
# Benchmark 1: MoA Self-Retrieval
# ---------------------------------------------------------------------------


def _build_stratum_masks(
    viability_z: NDArray[np.float64],
    base_mask: NDArray[np.bool_],
) -> dict[str, NDArray[np.bool_]]:
    return {
        "all": base_mask.copy(),
        "non_toxic_z_le_2": base_mask & (viability_z <= float(STRESS_ALERT_Z)),
        "non_high_toxic_z_le_3": base_mask & (viability_z <= float(STRESS_HIGH_Z)),
        "toxic_stratum_z_gt_2": base_mask & (viability_z > float(STRESS_ALERT_Z)),
    }


def _run_benchmark1_for_context(index: ContextIndex) -> dict[str, Any]:
    """Run full 20-metric Benchmark 1 ablation for a single ``ContextIndex``."""
    t0 = time.perf_counter()
    meta = index.metadata
    m_total = index.n_perturbations
    drug_global_rows = np.asarray(
        [i for i in range(m_total) if meta.modality[i] == "small_molecule"],
        dtype=np.int64,
    )
    n_drugs = int(drug_global_rows.size)
    if n_drugs < 2:
        raise ValueError(
            f"Benchmark 1 requires >= 2 small_molecule rows in {index.context_id!r} (got {n_drugs})"
        )

    v_stress_drugs = meta.viability_stress_score[drug_global_rows].astype(np.float64)
    tier_core_mask = np.fromiter(
        (meta.inclusion_tier[int(r)] == "core_clinical" for r in drug_global_rows),
        dtype=np.bool_,
        count=n_drugs,
    )
    all_curated_mask = np.ones(n_drugs, dtype=np.bool_)

    # Cohorts & strata to evaluate:
    # - core_clinical: all 4 Szalai strata
    # - all_curated: "all" (diagnostic)
    cohort_strata: dict[str, dict[str, NDArray[np.int64]]] = {
        "core_clinical": {
            s_name: np.flatnonzero(s_mask).astype(np.int64)
            for s_name, s_mask in _build_stratum_masks(v_stress_drugs, tier_core_mask).items()
        },
        "all_curated": {
            "all": np.flatnonzero(all_curated_mask).astype(np.int64),
        },
    }

    # Precompute qualifying MoA class maps strictly inside each (cohort, stratum).
    cohort_moa_configs: dict[str, dict[str, dict[str, dict[str, list[int]]]]] = {}
    cohort_pool_info: dict[str, dict[str, dict[str, Any]]] = {}

    for cohort_name, strata_map in cohort_strata.items():
        cohort_moa_configs[cohort_name] = {}
        cohort_pool_info[cohort_name] = {}
        for stratum_name, local_pos in strata_map.items():
            pool_global = drug_global_rows[local_pos]
            moa_cfgs: dict[str, dict[str, list[int]]] = {
                "exact_moa_ge2": extract_moa_class_members(
                    index, pool_global, mode="exact_moa", min_class_size=2
                ),
                "exact_moa_ge5": extract_moa_class_members(
                    index, pool_global, mode="exact_moa", min_class_size=5
                ),
                "atomic_moa_list_ge2": extract_moa_class_members(
                    index, pool_global, mode="atomic_moa_list", min_class_size=2
                ),
                "atomic_moa_list_ge5": extract_moa_class_members(
                    index, pool_global, mode="atomic_moa_list", min_class_size=5
                ),
            }
            cohort_moa_configs[cohort_name][stratum_name] = moa_cfgs
            n_with_moa = sum(
                1
                for r in pool_global.tolist()
                if (meta.moa[r] is not None and meta.moa[r].strip()) or len(meta.moa_list[r]) > 0
            )
            cohort_pool_info[cohort_name][stratum_name] = {
                "n_pool": int(pool_global.size),
                "n_with_moa": int(n_with_moa),
                "n_null_moa_distractors": int(pool_global.size - n_with_moa),
                "qualifying_classes": {k: len(v) for k, v in moa_cfgs.items()},
                "qualifying_queries": {
                    k: len({q for members in v.values() for q in members})
                    for k, v in moa_cfgs.items()
                },
            }

    results_by_cohort: dict[str, dict[str, dict[str, Any]]] = {
        cohort_name: {
            stratum_name: {
                "pool_summary": cohort_pool_info[cohort_name][stratum_name],
                "metrics": {},
            }
            for stratum_name in strata_map
        }
        for cohort_name, strata_map in cohort_strata.items()
    }

    def _record_matrix(metric_name: str, full_drug_matrix: NDArray[np.float64]) -> None:
        for cohort_name, strata_map in cohort_strata.items():
            for stratum_name, local_pos in strata_map.items():
                pool_global = drug_global_rows[local_pos]
                sub_mat = (
                    full_drug_matrix
                    if local_pos.size == n_drugs
                    and bool(np.array_equal(local_pos, np.arange(n_drugs, dtype=np.int64)))
                    else full_drug_matrix[np.ix_(local_pos, local_pos)]
                )
                results_by_cohort[cohort_name][stratum_name]["metrics"][metric_name] = (
                    evaluate_score_matrix_on_stratum(
                        sub_mat, pool_global, cohort_moa_configs[cohort_name][stratum_name]
                    )
                )

    grid = index.quantile_grid

    # --- Stage 1 operators (top_n in {100, 150}) ---
    stage1_drugs_csr = index.stage1_csc.tocsr()[drug_global_rows]
    for top_n in (100, 150):
        t_step = time.perf_counter()
        s_xsum_raw, s_xcos_raw = compute_stage1_all_vs_all(stage1_drugs_csr, top_n=top_n)
        _record_matrix(f"stage1_xsum_n{top_n}_raw", s_xsum_raw)
        q_xsum = index.null_quantiles(f"stage1_xsum_n{top_n}")[drug_global_rows]
        s_xsum_tau = calibrate_matrix_tau(s_xsum_raw, q_xsum, grid)
        _record_matrix(f"stage1_xsum_n{top_n}_tau", s_xsum_tau)
        del s_xsum_raw, s_xsum_tau

        _record_matrix(f"stage1_xcos_n{top_n}_raw", s_xcos_raw)
        q_xcos = index.null_quantiles(f"stage1_xcos_n{top_n}")[drug_global_rows]
        s_xcos_tau = calibrate_matrix_tau(s_xcos_raw, q_xcos, grid)
        _record_matrix(f"stage1_xcos_n{top_n}_tau", s_xcos_tau)
        del s_xcos_raw, s_xcos_tau
        print(
            f"      [{index.context_id}] Stage 1 n={top_n} (4 metrics) done in "
            f"{time.perf_counter() - t_step:.1f} s",
            flush=True,
        )
    del stage1_drugs_csr

    # Identify all drug local positions that appear as queries in any cohort/stratum.
    active_drug_queries: set[int] = set()
    for cohort_name, strata_map in cohort_strata.items():
        for stratum_name, local_pos in strata_map.items():
            for cls_map in cohort_moa_configs[cohort_name][stratum_name].values():
                for members in cls_map.values():
                    for local_in_stratum in members:
                        active_drug_queries.add(int(local_pos[local_in_stratum]))
    active_query_list = sorted(active_drug_queries)

    # --- Naive full-genome cosine on raw persisted float16 -> float64 LFCs ---
    raw_lfc_f16_f = np.asfortranarray(np.asarray(index.stage2_lfc[drug_global_rows]))
    raw_lfc_drugs = np.asarray(raw_lfc_f16_f, dtype=np.float64)
    s_naive_raw = compute_full_genome_cosine_matrix(raw_lfc_drugs)
    _record_matrix("naive_full_cosine_raw_lfc", s_naive_raw)
    del s_naive_raw, raw_lfc_drugs

    # --- Stage 2 robust Z-score matrix (STAGE2_ZSCORE_CONTRACT) ---
    z_contract = index.manifest.get("stage2_zscore_contract")
    stage2_eps = (
        float(z_contract["eps"])
        if isinstance(z_contract, Mapping) and "eps" in z_contract
        else STAGE2_ZSCORE_EPS
    )
    z_drugs = compute_stage2_z_matrix(index.stage2_lfc, drug_global_rows, eps=stage2_eps)

    s_naive_z = compute_full_genome_cosine_matrix(z_drugs)
    _record_matrix("naive_full_cosine_zscore", s_naive_z)
    del s_naive_z

    for top_n in (100, 150):
        t_step = time.perf_counter()
        s2_xsum_raw, s2_xcos_raw, q_supports = compute_stage2_all_vs_all(z_drugs, top_n=top_n)
        _record_matrix(f"stage2_xsum_n{top_n}_raw", s2_xsum_raw)
        q_s2_xsum = index.null_quantiles(f"stage2_xsum_n{top_n}")[drug_global_rows]
        s2_xsum_tau = calibrate_matrix_tau(s2_xsum_raw, q_s2_xsum, grid)
        _record_matrix(f"stage2_xsum_n{top_n}_tau", s2_xsum_tau)
        del s2_xsum_raw, s2_xsum_tau

        _record_matrix(f"stage2_xcos_n{top_n}_raw", s2_xcos_raw)
        q_s2_xcos = index.null_quantiles(f"stage2_xcos_n{top_n}")[drug_global_rows]
        s2_xcos_tau = calibrate_matrix_tau(s2_xcos_raw, q_s2_xcos, grid)
        _record_matrix(f"stage2_xcos_n{top_n}_tau", s2_xcos_tau)
        del s2_xcos_raw, s2_xcos_tau

        s2_rho = compute_stage2_spearman_all_vs_all(
            z_drugs,
            q_supports,
            rank_matrix_f=raw_lfc_f16_f,
            active_query_indices=active_query_list,
        )
        _record_matrix(f"stage2_spearman_n{top_n}", s2_rho)
        del s2_rho, q_supports
        print(
            f"      [{index.context_id}] Stage 2 n={top_n} (5 metrics incl. Spearman) done in "
            f"{time.perf_counter() - t_step:.1f} s",
            flush=True,
        )

    del z_drugs, raw_lfc_f16_f

    # --- Explicit Validation Summary (§4.1 criterion) ---
    validation_checks: dict[str, Any] = {}
    core_strata = results_by_cohort["core_clinical"]
    for stratum_name in ("all", "non_toxic_z_le_2"):
        m_map = core_strata[stratum_name]["metrics"]
        stratum_checks: dict[str, Any] = {}
        for moa_cfg in (
            "exact_moa_ge2",
            "exact_moa_ge5",
            "atomic_moa_list_ge2",
            "atomic_moa_list_ge5",
        ):
            base_raw = m_map["naive_full_cosine_raw_lfc"][moa_cfg]
            base_z = m_map["naive_full_cosine_zscore"][moa_cfg]
            cfg_out: dict[str, Any] = {}
            for cand_m in (
                "stage1_xsum_n150_tau",
                "stage1_xsum_n100_tau",
                "stage1_xcos_n150_tau",
                "stage1_xcos_n100_tau",
            ):
                cm = m_map[cand_m][moa_cfg]
                if cm["macro_auroc"] is None or base_raw["macro_auroc"] is None:
                    cfg_out[cand_m] = {"evaluable": False}
                    continue
                beats_raw_macro_auc = cm["macro_auroc"] > base_raw["macro_auroc"]
                beats_z_macro_auc = cm["macro_auroc"] > base_z["macro_auroc"]
                beats_raw_micro_auc = cm["micro_auroc"] > base_raw["micro_auroc"]
                beats_z_micro_auc = cm["micro_auroc"] > base_z["micro_auroc"]
                beats_raw_r10 = cm["macro_recall_at_10"] > base_raw["macro_recall_at_10"]
                beats_z_r10 = cm["macro_recall_at_10"] > base_z["macro_recall_at_10"]
                beats_raw_qr10 = cm["query_mean_recall_at_10"] > base_raw["query_mean_recall_at_10"]
                beats_z_qr10 = cm["query_mean_recall_at_10"] > base_z["query_mean_recall_at_10"]
                cfg_out[cand_m] = {
                    "evaluable": True,
                    "delta_macro_auroc_vs_raw_lfc": _safe_float(
                        cm["macro_auroc"] - base_raw["macro_auroc"]
                    ),
                    "delta_macro_auroc_vs_zscore": _safe_float(
                        cm["macro_auroc"] - base_z["macro_auroc"]
                    ),
                    "delta_micro_auroc_vs_raw_lfc": _safe_float(
                        cm["micro_auroc"] - base_raw["micro_auroc"]
                    ),
                    "delta_micro_auroc_vs_zscore": _safe_float(
                        cm["micro_auroc"] - base_z["micro_auroc"]
                    ),
                    "delta_macro_recall_at_10_vs_raw_lfc": _safe_float(
                        cm["macro_recall_at_10"] - base_raw["macro_recall_at_10"]
                    ),
                    "delta_macro_recall_at_10_vs_zscore": _safe_float(
                        cm["macro_recall_at_10"] - base_z["macro_recall_at_10"]
                    ),
                    "beats_both_naive_macro_auroc": bool(beats_raw_macro_auc and beats_z_macro_auc),
                    "beats_both_naive_micro_auroc": bool(beats_raw_micro_auc and beats_z_micro_auc),
                    "beats_both_naive_macro_recall_at_10": bool(beats_raw_r10 and beats_z_r10),
                    "beats_both_naive_query_recall_at_10": bool(beats_raw_qr10 and beats_z_qr10),
                    "beats_both_naive_all_primary": bool(
                        beats_raw_macro_auc
                        and beats_z_macro_auc
                        and beats_raw_micro_auc
                        and beats_z_micro_auc
                        and beats_raw_r10
                        and beats_z_r10
                    ),
                }
            stratum_checks[moa_cfg] = cfg_out
        validation_checks[stratum_name] = stratum_checks

    return {
        "context_id": index.context_id,
        "role": "primary" if index.context_id == "tahoe_solid" else "diagnostic_replicate",
        "n_drugs_evaluated": n_drugs,
        "n_genes": index.n_genes,
        "tau_background_n": index.background_n,
        "tau_frozen_pre_stratum_filtering": True,
        "elapsed_seconds": _safe_float(time.perf_counter() - t0),
        "cohorts": results_by_cohort,
        "validation_summary": validation_checks,
    }


def run_benchmark1(
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
) -> dict[str, Any]:
    """Run Benchmark 1 (MoA Self-Retrieval) on ``tahoe_solid`` and ``k562_aligned``."""
    t0 = time.perf_counter()
    tahoe_res = _run_benchmark1_for_context(tahoe_index)
    k562_res = _run_benchmark1_for_context(k562_index)
    return {
        "benchmark": "benchmark1_moa_self_retrieval",
        "methodology_section": "SCIENTIFIC_METHODOLOGY.md §4.1",
        "metric_ablation_names": list(BENCHMARK1_METRIC_NAMES),
        "szalai_strata_definitions": {
            "all": "All compounds in active cohort",
            "non_toxic_z_le_2": f"viability_stress_score <= {STRESS_ALERT_Z:.1f}",
            "non_high_toxic_z_le_3": f"viability_stress_score <= {STRESS_HIGH_Z:.1f}",
            "toxic_stratum_z_gt_2": f"viability_stress_score > {STRESS_ALERT_Z:.1f}",
        },
        "tie_break_policy": "(-score, global_row_index)",
        "auroc_method": "exact Mann-Whitney U via scipy.stats.rankdata(method='average')",
        "elapsed_seconds": _safe_float(time.perf_counter() - t0),
        "contexts": {
            "tahoe_solid": tahoe_res,
            "k562_aligned": k562_res,
        },
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Lineage-Aligned Positive Controls, Misalignment & Solid Smokes
# ---------------------------------------------------------------------------


def _percentile_from_rank(rank_1based: int, n_pool: int) -> float:
    if n_pool <= 1:
        return 0.0
    return float(100.0 * float(rank_1based - 1) / float(n_pool - 1))


def _aggregate_b2_query_records(
    per_query_records: list[dict[str, Any]],
    n_drugs: int,
) -> dict[str, Any]:
    """Compute exact 14-query, 13-table-row, and 11-independent-axis aggregations."""
    top1_cut = max(1, int(round(0.01 * float(n_drugs))))
    top5_cut = max(1, int(round(0.05 * float(n_drugs))))

    def _summarize_group_items(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "n_groups": 0,
                "top_1pct_rank_cutoff": top1_cut,
                "top_5pct_rank_cutoff": top5_cut,
                "top_1pct_rate": None,
                "top_5pct_rate": None,
                "top_10_rate": None,
                "tau_gt_80_rate": None,
                "median_best_rank": None,
                "mean_best_rank": None,
                "median_best_percentile": None,
                "mean_best_percentile": None,
                "median_best_tau": None,
                "mrr_best_inhibitor": None,
                "mrr_mean_inhibitor": None,
            }
        return {
            "n_groups": len(items),
            "top_1pct_rank_cutoff": top1_cut,
            "top_5pct_rank_cutoff": top5_cut,
            "top_1pct_rate": _safe_float(np.mean([it["top_1pct_hit"] for it in items])),
            "top_5pct_rate": _safe_float(np.mean([it["top_5pct_hit"] for it in items])),
            "top_10_rate": _safe_float(np.mean([it["top_10_hit"] for it in items])),
            "tau_gt_80_rate": _safe_float(np.mean([it["tau_gt_80_hit"] for it in items])),
            "median_best_rank": _safe_float(np.median([it["best_rank"] for it in items])),
            "mean_best_rank": _safe_float(np.mean([it["best_rank"] for it in items])),
            "median_best_percentile": _safe_float(
                np.median([it["best_percentile"] for it in items])
            ),
            "mean_best_percentile": _safe_float(np.mean([it["best_percentile"] for it in items])),
            "median_best_tau": _safe_float(np.median([it["best_tau"] for it in items])),
            "mrr_best_inhibitor": _safe_float(np.mean([it["best_rr"] for it in items])),
            "mrr_mean_inhibitor": _safe_float(np.mean([it["mean_rr"] for it in items])),
        }

    # Add per-query hit indicators.
    q_items: list[dict[str, Any]] = []
    for rec in per_query_records:
        br = int(rec["best_rank"])
        bt = float(rec["best_tau"])
        q_items.append(
            {
                **rec,
                "top_1pct_hit": 1.0 if br <= top1_cut else 0.0,
                "top_5pct_hit": 1.0 if br <= top5_cut else 0.0,
                "top_10_hit": 1.0 if br <= 10 else 0.0,
                "tau_gt_80_hit": 1.0 if bt > 80.0 else 0.0,
            }
        )

    # 13 table rows (averaging RRM1/RRM2 in Row 12).
    row_groups: dict[int, list[dict[str, Any]]] = {}
    for rec in q_items:
        row_groups.setdefault(int(rec["table_row"]), []).append(rec)

    rows_13: list[dict[str, Any]] = []
    for row_num in sorted(row_groups.keys()):
        grp = row_groups[row_num]
        rows_13.append(
            {
                "table_row": row_num,
                "table_label": grp[0]["table_label"],
                "axis_id": grp[0]["axis_id"],
                "genes": [g["gene"] for g in grp],
                "best_rank": _safe_float(np.mean([g["best_rank"] for g in grp])),
                "best_rank_min": int(min(g["best_rank"] for g in grp)),
                "best_percentile": _safe_float(np.mean([g["best_percentile"] for g in grp])),
                "best_tau": _safe_float(np.mean([g["best_tau"] for g in grp])),
                "mean_rank": _safe_float(np.mean([g["mean_rank"] for g in grp])),
                "mean_percentile": _safe_float(np.mean([g["mean_percentile"] for g in grp])),
                "mean_tau": _safe_float(np.mean([g["mean_tau"] for g in grp])),
                "best_rr": _safe_float(np.mean([g["best_rr"] for g in grp])),
                "mean_rr": _safe_float(np.mean([g["mean_rr"] for g in grp])),
                "top_1pct_hit": _safe_float(np.mean([g["top_1pct_hit"] for g in grp])),
                "top_5pct_hit": _safe_float(np.mean([g["top_5pct_hit"] for g in grp])),
                "top_10_hit": _safe_float(np.mean([g["top_10_hit"] for g in grp])),
                "tau_gt_80_hit": _safe_float(np.mean([g["tau_gt_80_hit"] for g in grp])),
            }
        )

    # 11 strictly deduplicated biological target axes (averaging BCR/ABL1, HDAC1/2, RRM1/2).
    axis_order: list[str] = []
    axis_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in q_items:
        aid = str(rec["axis_id"])
        if aid not in axis_groups:
            axis_order.append(aid)
            axis_groups[aid] = []
        axis_groups[aid].append(rec)

    axes_11: list[dict[str, Any]] = []
    for aid in axis_order:
        grp = axis_groups[aid]
        axes_11.append(
            {
                "axis_id": aid,
                "axis_label": grp[0]["axis_label"],
                "genes": [g["gene"] for g in grp],
                "inhibitors": list(grp[0]["inhibitors"]),
                "best_rank": _safe_float(np.mean([g["best_rank"] for g in grp])),
                "best_rank_min": int(min(g["best_rank"] for g in grp)),
                "best_percentile": _safe_float(np.mean([g["best_percentile"] for g in grp])),
                "best_tau": _safe_float(np.mean([g["best_tau"] for g in grp])),
                "mean_rank": _safe_float(np.mean([g["mean_rank"] for g in grp])),
                "mean_percentile": _safe_float(np.mean([g["mean_percentile"] for g in grp])),
                "mean_tau": _safe_float(np.mean([g["mean_tau"] for g in grp])),
                "best_rr": _safe_float(np.mean([g["best_rr"] for g in grp])),
                "mean_rr": _safe_float(np.mean([g["mean_rr"] for g in grp])),
                "top_1pct_hit": _safe_float(np.mean([g["top_1pct_hit"] for g in grp])),
                "top_5pct_hit": _safe_float(np.mean([g["top_5pct_hit"] for g in grp])),
                "top_10_hit": _safe_float(np.mean([g["top_10_hit"] for g in grp])),
                "tau_gt_80_hit": _safe_float(np.mean([g["tau_gt_80_hit"] for g in grp])),
            }
        )

    return {
        "n_drugs_pool": int(n_drugs),
        "per_query_14": q_items,
        "summary_14_queries": _summarize_group_items(q_items),
        "table_rows_13": rows_13,
        "summary_13_table_rows": _summarize_group_items(rows_13),
        "axes_11": axes_11,
        "summary_11_axes": _summarize_group_items(axes_11),
    }


def _extract_raw_from_candidate(cand: Any, rank_metric: RankMetric) -> float:
    mapping = {
        "stage1_xsum": cand.stage1_xsum,
        "stage1_xcos": cand.stage1_xcos,
        "stage2_xsum": cand.stage2_xsum,
        "stage2_xcos": cand.stage2_xcos,
    }
    val = mapping[rank_metric]
    if val is None:
        raise RuntimeError(f"Expected non-null {rank_metric} on ScoredCandidate")
    return _safe_float(val)


def _rank_records_from_arrays(
    panel_specs: Sequence[Benchmark2QuerySpec],
    inhibitor_rows_by_name: Mapping[str, int],
    target_index: ContextIndex,
    scores_by_gene: Mapping[str, tuple[NDArray[np.float64], NDArray[np.float64]]],
    drug_global_rows: NDArray[np.int64],
    *,
    rank_by: Literal["tau", "raw"],
    promiscuity_vec: NDArray[np.float32] | None,
) -> dict[str, Any]:
    """Compute exact 1..N_drugs ranks for Benchmark 2 queries from aligned score arrays."""
    meta = target_index.metadata
    n_drugs = int(drug_global_rows.size)
    global_to_local = {int(r): i for i, r in enumerate(drug_global_rows.tolist())}

    per_query: list[dict[str, Any]] = []
    for spec in panel_specs:
        tau_vec, raw_vec = scores_by_gene[spec.gene]
        if rank_by == "tau":
            order = np.lexsort((drug_global_rows, -raw_vec, -tau_vec))
        else:
            order = np.lexsort((drug_global_rows, -raw_vec))
        ranks_1based = np.empty(n_drugs, dtype=np.int64)
        ranks_1based[order] = np.arange(1, n_drugs + 1, dtype=np.int64)

        inh_details: list[dict[str, Any]] = []
        for inh_name in spec.inhibitors:
            g_row = inhibitor_rows_by_name[inh_name]
            l_idx = global_to_local[g_row]
            r_1 = int(ranks_1based[l_idx])
            pct = _percentile_from_rank(r_1, n_drugs)
            v_z = _safe_float(meta.viability_stress_score[g_row])
            tox = build_toxicity_alert(v_z, meta.stress_genes_triggered[g_row])
            prom = (
                _safe_float(promiscuity_vec[g_row])
                if promiscuity_vec is not None
                else _safe_float(meta.promiscuity_score[g_row])
            )
            inh_details.append(
                {
                    "inhibitor_label": inh_name,
                    "catalog_name": meta.name[g_row],
                    "perturbation_id": meta.perturbation_id[g_row],
                    "row_index": int(g_row),
                    "rank": r_1,
                    "percentile": _safe_float(pct),
                    "tau_score": _safe_float(tau_vec[l_idx]),
                    "raw_score": _safe_float(raw_vec[l_idx]),
                    "viability_stress_score": v_z,
                    "toxicity_severity": tox.severity,
                    "is_pan_toxic_confounder": bool(tox.is_pan_toxic_confounder),
                    "promiscuity_score": prom,
                }
            )

        best_entry = min(inh_details, key=lambda d: (d["rank"], d["row_index"]))
        per_query.append(
            {
                "gene": spec.gene,
                "table_row": spec.table_row,
                "table_label": spec.table_label,
                "axis_id": spec.axis_id,
                "axis_label": spec.axis_label,
                "pathway": spec.pathway,
                "inhibitors": list(spec.inhibitors),
                "inhibitor_results": inh_details,
                "best_inhibitor": best_entry["inhibitor_label"],
                "best_rank": int(best_entry["rank"]),
                "best_percentile": _safe_float(best_entry["percentile"]),
                "best_tau": _safe_float(best_entry["tau_score"]),
                "best_raw_score": _safe_float(best_entry["raw_score"]),
                "best_rr": _safe_float(1.0 / float(best_entry["rank"])),
                "mean_rank": _safe_float(np.mean([d["rank"] for d in inh_details])),
                "mean_percentile": _safe_float(np.mean([d["percentile"] for d in inh_details])),
                "mean_tau": _safe_float(np.mean([d["tau_score"] for d in inh_details])),
                "mean_rr": _safe_float(np.mean([1.0 / float(d["rank"]) for d in inh_details])),
            }
        )

    return _aggregate_b2_query_records(per_query, n_drugs)


def evaluate_k562_positive_controls(
    k562_index: ContextIndex,
    *,
    panel: Sequence[Benchmark2QuerySpec] = BENCHMARK2_PANEL,
    metrics: Sequence[tuple[RankMetric, int]] = BENCHMARK2_ALL_CALIBRATION_METRICS,
) -> dict[str, Any]:
    """Evaluate Benchmark 2 positive controls in ``k562_aligned`` via ``DualSpaceScorer``."""
    scorer = DualSpaceScorer(k562_index)
    scorer.warmup_stage2()
    meta = k562_index.metadata

    # Filter panel to genes and inhibitors present in the provided index (all 14/20 in v0.1).
    active_panel: list[Benchmark2QuerySpec] = []
    inhibitor_rows: dict[str, int] = {}
    for spec in panel:
        try:
            k562_index.crispr_row(spec.gene)
        except (KeyError, ValueError):
            continue
        found_inhs: list[str] = []
        for inh in spec.inhibitors:
            try:
                r = k562_index.resolve(inh, modality="small_molecule")
                inhibitor_rows[inh] = r
                found_inhs.append(inh)
            except (KeyError, ValueError):
                continue
        if found_inhs:
            active_panel.append(
                Benchmark2QuerySpec(
                    gene=spec.gene,
                    table_row=spec.table_row,
                    table_label=spec.table_label,
                    axis_id=spec.axis_id,
                    axis_label=spec.axis_label,
                    inhibitors=tuple(found_inhs),
                    pathway=spec.pathway,
                )
            )

    n_drugs = k562_index.n_drugs
    queries_by_gene = {
        spec.gene: scorer.indexed_query(k562_index.crispr_row(spec.gene)) for spec in active_panel
    }

    metrics_out: dict[str, Any] = {}
    raw_metrics_out: dict[str, Any] = {}
    drug_global_rows = np.asarray(
        [i for i in range(k562_index.n_perturbations) if meta.modality[i] == "small_molecule"],
        dtype=np.int64,
    )
    global_to_local = {int(r): i for i, r in enumerate(drug_global_rows.tolist())}

    for rank_metric, top_n in metrics:
        mkey = null_metric_key(rank_metric, top_n)
        per_query_tau: list[dict[str, Any]] = []
        scores_for_raw: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}

        for spec in active_panel:
            res = scorer.search(
                queries_by_gene[spec.gene],
                direction="mimic",
                rank_metric=rank_metric,
                top_n=top_n,
                top_k=n_drugs,
                strict_sign=False,
                modalities=("small_molecule",),
                max_matched_genes=0,
            )
            rank_by_row: dict[int, tuple[int, Any]] = {}
            tau_arr = np.empty(n_drugs, dtype=np.float64)
            raw_arr = np.empty(n_drugs, dtype=np.float64)
            for pos_0, cand in enumerate(res.candidates):
                rank_by_row[cand.row_index] = (pos_0 + 1, cand)
                l_idx = global_to_local[cand.row_index]
                tau_arr[l_idx] = float(cand.tau_score)
                raw_arr[l_idx] = _extract_raw_from_candidate(cand, rank_metric)
            scores_for_raw[spec.gene] = (tau_arr, raw_arr)

            inh_details: list[dict[str, Any]] = []
            for inh_name in spec.inhibitors:
                g_row = inhibitor_rows[inh_name]
                rank_1, cand = rank_by_row[g_row]
                pct = _percentile_from_rank(rank_1, n_drugs)
                raw_val = _extract_raw_from_candidate(cand, rank_metric)
                inh_details.append(
                    {
                        "inhibitor_label": inh_name,
                        "catalog_name": cand.name,
                        "perturbation_id": cand.perturbation_id,
                        "row_index": int(g_row),
                        "rank": int(rank_1),
                        "percentile": _safe_float(pct),
                        "tau_score": _safe_float(cand.tau_score),
                        "raw_score": raw_val,
                        "viability_stress_score": _safe_float(cand.viability_stress_score),
                        "toxicity_severity": cand.toxicity_alert.severity,
                        "is_pan_toxic_confounder": bool(
                            cand.toxicity_alert.is_pan_toxic_confounder
                        ),
                        "promiscuity_score": _safe_float(cand.promiscuity_score),
                    }
                )

            best_entry = min(inh_details, key=lambda d: (d["rank"], d["row_index"]))
            per_query_tau.append(
                {
                    "gene": spec.gene,
                    "table_row": spec.table_row,
                    "table_label": spec.table_label,
                    "axis_id": spec.axis_id,
                    "axis_label": spec.axis_label,
                    "pathway": spec.pathway,
                    "inhibitors": list(spec.inhibitors),
                    "inhibitor_results": inh_details,
                    "best_inhibitor": best_entry["inhibitor_label"],
                    "best_rank": int(best_entry["rank"]),
                    "best_percentile": _safe_float(best_entry["percentile"]),
                    "best_tau": _safe_float(best_entry["tau_score"]),
                    "best_raw_score": _safe_float(best_entry["raw_score"]),
                    "best_rr": _safe_float(1.0 / float(best_entry["rank"])),
                    "mean_rank": _safe_float(np.mean([d["rank"] for d in inh_details])),
                    "mean_percentile": _safe_float(np.mean([d["percentile"] for d in inh_details])),
                    "mean_tau": _safe_float(np.mean([d["tau_score"] for d in inh_details])),
                    "mean_rr": _safe_float(np.mean([1.0 / float(d["rank"]) for d in inh_details])),
                }
            )

        metrics_out[mkey] = _aggregate_b2_query_records(per_query_tau, n_drugs)
        raw_metrics_out[f"{mkey}_raw"] = _rank_records_from_arrays(
            active_panel,
            inhibitor_rows,
            k562_index,
            scores_for_raw,
            drug_global_rows,
            rank_by="raw",
            promiscuity_vec=k562_index.null_promiscuity(mkey),
        )

    # Explicit PSMB5 cytotoxicity guardrail audit.
    psmb5_audit: dict[str, Any] = {"present": False}
    if "PSMB5" in queries_by_gene:
        psmb5_row = k562_index.crispr_row("PSMB5")
        psmb5_v = _safe_float(meta.viability_stress_score[psmb5_row])
        psmb5_tox = build_toxicity_alert(psmb5_v, meta.stress_genes_triggered[psmb5_row])

        drug_audits: dict[str, Any] = {}
        for d_name in ("Bortezomib", "Carfilzomib"):
            if d_name not in inhibitor_rows:
                continue
            dr = inhibitor_rows[d_name]
            dv = _safe_float(meta.viability_stress_score[dr])
            dtox = build_toxicity_alert(dv, meta.stress_genes_triggered[dr])
            drug_audits[d_name] = {
                "perturbation_id": meta.perturbation_id[dr],
                "row_index": int(dr),
                "viability_stress_score": dv,
                "severity": dtox.severity,
                "is_pan_toxic_confounder": bool(dtox.is_pan_toxic_confounder),
                "stress_genes_triggered": list(dtox.stress_genes_triggered),
                "promiscuity_score": _safe_float(meta.promiscuity_score[dr]),
            }

        rank_comparison: dict[str, Any] = {}
        for rank_metric, top_n in BENCHMARK2_PRIMARY_METRICS:
            mkey = null_metric_key(rank_metric, top_n)
            res_unfilt = scorer.search(
                queries_by_gene["PSMB5"],
                direction="mimic",
                rank_metric=rank_metric,
                top_n=top_n,
                top_k=n_drugs,
                strict_sign=False,
                modalities=("small_molecule",),
                exclude_high_toxicity=False,
                max_matched_genes=0,
            )
            res_filt = scorer.search(
                queries_by_gene["PSMB5"],
                direction="mimic",
                rank_metric=rank_metric,
                top_n=top_n,
                top_k=n_drugs,
                strict_sign=False,
                modalities=("small_molecule",),
                exclude_high_toxicity=True,
                max_matched_genes=0,
            )
            unfilt_map = {c.row_index: (i + 1, c) for i, c in enumerate(res_unfilt.candidates)}
            filt_map = {c.row_index: (i + 1, c) for i, c in enumerate(res_filt.candidates)}

            per_drug_cmp: dict[str, Any] = {}
            for d_name in ("Bortezomib", "Carfilzomib"):
                if d_name not in inhibitor_rows:
                    continue
                dr = inhibitor_rows[d_name]
                u_rank, u_cand = unfilt_map[dr]
                f_entry = filt_map.get(dr)
                per_drug_cmp[d_name] = {
                    "rank_unfiltered": int(u_rank),
                    "percentile_unfiltered": _safe_float(
                        _percentile_from_rank(u_rank, res_unfilt.diagnostics.n_candidates_eligible)
                    ),
                    "tau_score": _safe_float(u_cand.tau_score),
                    "retained_with_exclude_high_toxicity": f_entry is not None,
                    "rank_with_exclude_high_toxicity": (
                        int(f_entry[0]) if f_entry is not None else None
                    ),
                }

            rank_comparison[mkey] = {
                "n_eligible_unfiltered": int(res_unfilt.diagnostics.n_candidates_eligible),
                "n_eligible_exclude_high_toxicity": int(res_filt.diagnostics.n_candidates_eligible),
                "n_excluded_high_toxicity": int(
                    res_unfilt.diagnostics.n_candidates_eligible
                    - res_filt.diagnostics.n_candidates_eligible
                ),
                "inhibitors": per_drug_cmp,
                "top5_unfiltered": [
                    {
                        "rank": i + 1,
                        "name": c.name,
                        "moa": c.moa,
                        "tau_score": _safe_float(c.tau_score),
                        "viability_stress_score": _safe_float(c.viability_stress_score),
                        "severity": c.toxicity_alert.severity,
                    }
                    for i, c in enumerate(res_unfilt.candidates[:5])
                ],
                "top5_exclude_high_toxicity": [
                    {
                        "rank": i + 1,
                        "name": c.name,
                        "moa": c.moa,
                        "tau_score": _safe_float(c.tau_score),
                        "viability_stress_score": _safe_float(c.viability_stress_score),
                        "severity": c.toxicity_alert.severity,
                    }
                    for i, c in enumerate(res_filt.candidates[:5])
                ],
            }

        psmb5_audit = {
            "present": True,
            "psmb5_crispr": {
                "perturbation_id": meta.perturbation_id[psmb5_row],
                "row_index": int(psmb5_row),
                "viability_stress_score": psmb5_v,
                "severity": psmb5_tox.severity,
                "is_pan_toxic_confounder": bool(psmb5_tox.is_pan_toxic_confounder),
                "stress_genes_triggered": list(psmb5_tox.stress_genes_triggered),
            },
            "inhibitors": drug_audits,
            "ranking_comparison_by_metric": rank_comparison,
        }

    return {
        "context_id": k562_index.context_id,
        "n_queries": len(active_panel),
        "n_unique_inhibitors": len(inhibitor_rows),
        "n_drugs_pool": int(n_drugs),
        "metrics_tau": metrics_out,
        "metrics_raw": raw_metrics_out,
        "psmb5_cytotoxicity_guardrail_audit": psmb5_audit,
    }


def evaluate_lineage_misalignment_ablation(
    k562_index: ContextIndex,
    tahoe_index: ContextIndex,
    aligned_results: Mapping[str, Any],
    *,
    panel: Sequence[Benchmark2QuerySpec] = BENCHMARK2_PANEL,
) -> dict[str, Any]:
    """Lineage-misalignment ablation: K562 CRISPRi on ``shared_18127`` vs ``tahoe_solid``.

    MANDATORY ADJUSTMENT #4:
    For Stage 2 (``stage2_xsum_n150``, ``stage2_xcos_n150``), robust Z-scores are
    computed strictly on the ``shared_18127`` gene intersection for BOTH the K562
    CRISPRi query AND the ``tahoe_solid`` drug vectors (NEVER zero-padding the
    1,593 ``tahoe``-exclusive genes).
    """
    alignment = build_gene_alignment_map(k562_index.gene_vocab, tahoe_index.gene_vocab)
    k562_to_tahoe_col: dict[int, int] = {
        int(s_i): int(d_i)
        for s_i, d_i in zip(
            alignment.src_indices.tolist(), alignment.dst_indices.tolist(), strict=True
        )
    }

    active_panel: list[Benchmark2QuerySpec] = []
    tahoe_inh_rows: dict[str, int] = {}
    for spec in panel:
        try:
            k562_index.crispr_row(spec.gene)
        except (KeyError, ValueError):
            continue
        found: list[str] = []
        for inh in spec.inhibitors:
            try:
                r = tahoe_index.resolve(inh, modality="small_molecule")
                tahoe_inh_rows[inh] = r
                found.append(inh)
            except (KeyError, ValueError):
                continue
        if found:
            active_panel.append(
                Benchmark2QuerySpec(
                    gene=spec.gene,
                    table_row=spec.table_row,
                    table_label=spec.table_label,
                    axis_id=spec.axis_id,
                    axis_label=spec.axis_label,
                    inhibitors=tuple(found),
                    pathway=spec.pathway,
                )
            )

    tahoe_meta = tahoe_index.metadata
    tahoe_drug_rows = np.asarray(
        [
            i
            for i in range(tahoe_index.n_perturbations)
            if tahoe_meta.modality[i] == "small_molecule"
        ],
        dtype=np.int64,
    )
    n_drugs = int(tahoe_drug_rows.size)
    global_to_local = {int(r): i for i, r in enumerate(tahoe_drug_rows.tolist())}

    # --- Stage 1 misaligned via DualSpaceScorer(tahoe_index) on shared_18127 projection ---
    tahoe_scorer = DualSpaceScorer(tahoe_index)
    s1_queries_in_tahoe: dict[str, QuerySignature] = {}
    for spec in active_panel:
        k_row = k562_index.crispr_row(spec.gene)
        k_cols, k_vals = k562_index.stage1_row(k_row)
        mapped_cols: list[int] = []
        mapped_vals: list[float] = []
        for c, v in zip(k_cols.tolist(), k_vals.tolist(), strict=True):
            t_col = k562_to_tahoe_col.get(c)
            if t_col is not None:
                mapped_cols.append(t_col)
                mapped_vals.append(float(v))
        t_c_arr = np.asarray(mapped_cols, dtype=np.int64)
        t_v_arr = np.asarray(mapped_vals, dtype=np.float64)
        t_c_arr.flags.writeable = False
        t_v_arr.flags.writeable = False
        empty_c = np.empty(0, dtype=np.int64)
        empty_v = np.empty(0, dtype=np.float64)
        empty_c.flags.writeable = False
        empty_v.flags.writeable = False
        s1_queries_in_tahoe[spec.gene] = QuerySignature(
            origin="external_signature",
            stage1_cols=t_c_arr,
            stage1_vals=t_v_arr,
            stage2_cols=empty_c,
            stage2_vals=empty_v,
            exclude_row=None,
            n_input_genes=int(k_cols.size),
            n_matched_genes=int(t_c_arr.size),
            label=f"k562_crispr_{spec.gene}_on_tahoe",
        )

    misaligned_tau: dict[str, Any] = {}
    misaligned_raw: dict[str, Any] = {}

    for rank_metric in ("stage1_xsum", "stage1_xcos"):
        rm_typed = cast(RankMetric, rank_metric)
        mkey = null_metric_key(rm_typed, 150)
        scores_by_gene: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        for spec in active_panel:
            res = tahoe_scorer.search(
                s1_queries_in_tahoe[spec.gene],
                direction="mimic",
                rank_metric=rm_typed,
                top_n=150,
                top_k=n_drugs,
                strict_sign=False,
                modalities=("small_molecule",),
                max_matched_genes=0,
            )
            tau_vec = np.empty(n_drugs, dtype=np.float64)
            raw_vec = np.empty(n_drugs, dtype=np.float64)
            for cand in res.candidates:
                l_idx = global_to_local[cand.row_index]
                tau_vec[l_idx] = float(cand.tau_score)
                raw_vec[l_idx] = _extract_raw_from_candidate(cand, rm_typed)
            scores_by_gene[spec.gene] = (tau_vec, raw_vec)

        prom_vec = tahoe_index.null_promiscuity(mkey)
        misaligned_tau[mkey] = _rank_records_from_arrays(
            active_panel,
            tahoe_inh_rows,
            tahoe_index,
            scores_by_gene,
            tahoe_drug_rows,
            rank_by="tau",
            promiscuity_vec=prom_vec,
        )
        misaligned_raw[f"{mkey}_raw"] = _rank_records_from_arrays(
            active_panel,
            tahoe_inh_rows,
            tahoe_index,
            scores_by_gene,
            tahoe_drug_rows,
            rank_by="raw",
            promiscuity_vec=prom_vec,
        )

    # --- Stage 2 misaligned strictly on shared_18127 (NO zero-padding of tahoe-only genes) ---
    z_contract = tahoe_index.manifest.get("stage2_zscore_contract")
    stage2_eps = (
        float(z_contract["eps"])
        if isinstance(z_contract, Mapping) and "eps" in z_contract
        else STAGE2_ZSCORE_EPS
    )
    k562_shared_cols = alignment.src_indices
    tahoe_shared_cols = alignment.dst_indices
    n_shared = alignment.n_shared

    z_tahoe_shared = np.empty((n_drugs, n_shared), dtype=np.float64)
    for start in range(0, n_drugs, 128):
        end = min(n_drugs, start + 128)
        rows_slice = tahoe_drug_rows[start:end]
        sub_f64 = np.asarray(
            tahoe_index.stage2_lfc[rows_slice][:, tahoe_shared_cols], dtype=np.float64
        )
        meds = np.median(sub_f64, axis=1)
        mads = np.median(np.abs(sub_f64 - meds[:, None]), axis=1)
        pos_mad = mads > 0.0
        for local_i in range(end - start):
            if bool(pos_mad[local_i]):
                scale = 1.4826 * float(mads[local_i]) + stage2_eps
                z_tahoe_shared[start + local_i] = (
                    sub_f64[local_i] - float(meds[local_i])
                ) / scale
            else:
                z_tahoe_shared[start + local_i] = robust_zscore(sub_f64[local_i], eps=stage2_eps)

    q_s2_xsum_null = tahoe_index.null_quantiles("stage2_xsum_n150")[tahoe_drug_rows]
    q_s2_xcos_null = tahoe_index.null_quantiles("stage2_xcos_n150")[tahoe_drug_rows]
    grid = tahoe_index.quantile_grid

    s2_xsum_scores: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    s2_xcos_scores: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    shared_arange = np.arange(n_shared, dtype=np.int64)

    for spec in active_panel:
        k_row = k562_index.crispr_row(spec.gene)
        q_lfc_shared = np.asarray(
            k562_index.stage2_lfc[k_row][k562_shared_cols], dtype=np.float64
        )
        q_z_shared = robust_zscore(q_lfc_shared, eps=stage2_eps)
        nz = np.flatnonzero(q_z_shared != 0.0)
        act_cols = nz if nz.size < n_shared else shared_arange
        act_vals = q_z_shared[nz] if nz.size < n_shared else q_z_shared
        pos_c, pos_v, neg_c, neg_v = select_top_extreme(act_cols, act_vals, 150)
        n_pos, n_neg = int(pos_c.size), int(neg_c.size)
        if n_pos + n_neg == 0:
            raw_xsum = np.zeros(n_drugs, dtype=np.float64)
            raw_xcos = np.zeros(n_drugs, dtype=np.float64)
        else:
            s_cols = np.concatenate([pos_c, neg_c])
            s_signs = np.concatenate(
                [np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)]
            )
            s_vals = np.concatenate([pos_v, neg_v])
            norm_q = float(np.linalg.norm(s_vals))
            q_unit = (s_vals / norm_q) if norm_q > 0.0 else np.zeros_like(s_vals)
            z_sub = z_tahoe_shared[:, s_cols]
            raw_xsum = (z_sub @ s_signs).astype(np.float64, copy=False)
            num = z_sub @ q_unit
            ref_sq = np.einsum("ij,ij->i", z_sub, z_sub)
            raw_xcos = np.clip(num / (np.sqrt(np.maximum(0.0, ref_sq)) + COSINE_EPS), -1.0, 1.0)

        tau_xsum = compute_tau_vectorized(raw_xsum, q_s2_xsum_null, grid)
        tau_xcos = compute_tau_vectorized(raw_xcos, q_s2_xcos_null, grid)
        s2_xsum_scores[spec.gene] = (tau_xsum, raw_xsum)
        s2_xcos_scores[spec.gene] = (tau_xcos, raw_xcos)

    del z_tahoe_shared

    for mkey, sc_map in (
        ("stage2_xsum_n150", s2_xsum_scores),
        ("stage2_xcos_n150", s2_xcos_scores),
    ):
        prom_vec = tahoe_index.null_promiscuity(mkey)
        misaligned_tau[mkey] = _rank_records_from_arrays(
            active_panel,
            tahoe_inh_rows,
            tahoe_index,
            sc_map,
            tahoe_drug_rows,
            rank_by="tau",
            promiscuity_vec=prom_vec,
        )
        misaligned_raw[f"{mkey}_raw"] = _rank_records_from_arrays(
            active_panel,
            tahoe_inh_rows,
            tahoe_index,
            sc_map,
            tahoe_drug_rows,
            rank_by="raw",
            promiscuity_vec=prom_vec,
        )

    # --- Paired comparisons + Wilcoxon signed-rank test (H1: aligned < misaligned) ---
    paired_comparisons: dict[str, Any] = {}
    for mkey in (
        "stage1_xsum_n150",
        "stage1_xcos_n150",
        "stage2_xsum_n150",
        "stage2_xcos_n150",
    ):
        for variant, al_dict, mis_dict in (
            ("tau", aligned_results["metrics_tau"][mkey], misaligned_tau[mkey]),
            ("raw", aligned_results["metrics_raw"][f"{mkey}_raw"], misaligned_raw[f"{mkey}_raw"]),
        ):
            comp_key = f"{mkey}_{variant}"
            level_out: dict[str, Any] = {}
            for level_name, list_key, sum_key in (
                ("queries_14", "per_query_14", "summary_14_queries"),
                ("table_rows_13", "table_rows_13", "summary_13_table_rows"),
                ("axes_11", "axes_11", "summary_11_axes"),
            ):
                al_rows = al_dict[list_key]
                mis_rows = mis_dict[list_key]
                al_best_ranks = [float(r["best_rank"]) for r in al_rows]
                mis_best_ranks = [float(r["best_rank"]) for r in mis_rows]
                al_mean_ranks = [float(r["mean_rank"]) for r in al_rows]
                mis_mean_ranks = [float(r["mean_rank"]) for r in mis_rows]

                al_sum = al_dict[sum_key]
                mis_sum = mis_dict[sum_key]
                if not al_rows or not mis_rows:
                    level_out[level_name] = {
                        "aligned_summary": al_sum,
                        "misaligned_summary": mis_sum,
                        "delta_mrr_best_aligned_minus_misaligned": None,
                        "delta_mrr_mean_aligned_minus_misaligned": None,
                        "delta_median_best_rank_aligned_minus_misaligned": None,
                        "wilcoxon_best_rank": None,
                        "wilcoxon_mean_rank": None,
                    }
                    continue
                level_out[level_name] = {
                    "aligned_summary": al_sum,
                    "misaligned_summary": mis_sum,
                    "delta_mrr_best_aligned_minus_misaligned": _safe_float(
                        al_sum["mrr_best_inhibitor"] - mis_sum["mrr_best_inhibitor"]
                    ),
                    "delta_mrr_mean_aligned_minus_misaligned": _safe_float(
                        al_sum["mrr_mean_inhibitor"] - mis_sum["mrr_mean_inhibitor"]
                    ),
                    "delta_median_best_rank_aligned_minus_misaligned": _safe_float(
                        al_sum["median_best_rank"] - mis_sum["median_best_rank"]
                    ),
                    "wilcoxon_best_rank": _safe_wilcoxon_less(al_best_ranks, mis_best_ranks),
                    "wilcoxon_mean_rank": _safe_wilcoxon_less(al_mean_ranks, mis_mean_ranks),
                }
            paired_comparisons[comp_key] = level_out

    return {
        "n_shared_genes": int(n_shared),
        "n_tahoe_exclusive_genes_excluded_from_stage2": int(tahoe_index.n_genes - n_shared),
        "stage2_intersection_zscore_policy": (
            "robust_zscore computed strictly on shared_18127 intersection for BOTH K562 "
            "CRISPRi query and tahoe_solid drug vectors (zero-padding forbidden)."
        ),
        "misaligned_tau": misaligned_tau,
        "misaligned_raw": misaligned_raw,
        "paired_comparisons_aligned_vs_misaligned": paired_comparisons,
    }


def _evaluate_egfr_context_metrics(
    index: ContextIndex,
    egfr_drug_rows: Mapping[str, int],
) -> dict[str, Any]:
    """Evaluate EGFR/MAPK panel modulation, pairwise concordance, MoA retrieval, and Mode C."""
    scorer = DualSpaceScorer(index)
    scorer.warmup_stage2()
    meta = index.metadata

    present_panel = [g for g in EGFR_MAPK_PANEL if g in index.gene_to_col]
    missing_panel = [g for g in EGFR_MAPK_PANEL if g not in index.gene_to_col]
    panel_cols = np.asarray([index.gene_to_col[g] for g in present_panel], dtype=np.int64)

    # Per-drug Stage 1 & Stage 2 effects on EGFR + MAPK effectors.
    per_drug: dict[str, Any] = {}
    panel_lfc_vecs: dict[str, NDArray[np.float64]] = {}
    for d_name, row_i in egfr_drug_rows.items():
        s1_cols, s1_vals = index.stage1_row(row_i)
        s1_map = {int(c): float(v) for c, v in zip(s1_cols.tolist(), s1_vals.tolist(), strict=True)}
        lfc_vec = np.asarray(index.stage2_lfc[row_i][panel_cols], dtype=np.float64)
        z_row = scorer.stage2_stats.row_zscore(row_i)
        z_panel = z_row[panel_cols]
        panel_lfc_vecs[d_name] = lfc_vec

        gene_effects: dict[str, dict[str, float]] = {}
        for j, g in enumerate(present_panel):
            col = int(panel_cols[j])
            gene_effects[g] = {
                "stage1_weight": _safe_float(s1_map.get(col, 0.0)),
                "stage2_lfc": _safe_float(lfc_vec[j]),
                "stage2_z": _safe_float(z_panel[j]),
            }

        downstream_idx = [j for j, g in enumerate(present_panel) if g != "EGFR"]
        ds_lfc = lfc_vec[downstream_idx] if downstream_idx else np.empty(0, dtype=np.float64)
        ds_s1 = np.asarray(
            [s1_map.get(int(panel_cols[j]), 0.0) for j in downstream_idx], dtype=np.float64
        )
        per_drug[d_name] = {
            "perturbation_id": meta.perturbation_id[row_i],
            "row_index": int(row_i),
            "moa": meta.moa[row_i],
            "viability_stress_score": _safe_float(meta.viability_stress_score[row_i]),
            "promiscuity_score": _safe_float(meta.promiscuity_score[row_i]),
            "egfr_effect": gene_effects.get("EGFR"),
            "downstream_mapk_mean_stage2_lfc": (
                _safe_float(np.mean(ds_lfc)) if ds_lfc.size else 0.0
            ),
            "downstream_mapk_mean_stage1_weight": (
                _safe_float(np.mean(ds_s1)) if ds_s1.size else 0.0
            ),
            "downstream_mapk_n_negative_stage2_lfc": int(np.sum(ds_lfc < 0.0)),
            "downstream_mapk_n_negative_stage1": int(np.sum(ds_s1 < 0.0)),
            "panel_gene_effects": gene_effects,
        }

    # Pairwise concordance & MoA self-retrieval ranks among EGFR inhibitors.
    drug_names = list(egfr_drug_rows.keys())
    n_drugs = index.n_drugs
    egfr_moa_rows = {
        i
        for i in range(index.n_perturbations)
        if meta.modality[i] == "small_molecule"
        and (
            (meta.moa[i] is not None and "egfr inhibitor" in meta.moa[i].lower())
            or any("egfr inhibitor" in t.lower() for t in meta.moa_list[i])
        )
    }

    pairwise: list[dict[str, Any]] = []
    moa_retrieval: dict[str, Any] = {}
    for q_name in drug_names:
        q_row = egfr_drug_rows[q_name]
        q_sig = scorer.indexed_query(q_row)
        res_s1_xsum = scorer.search(
            q_sig,
            direction="mimic",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=n_drugs,
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        res_s1_xcos = scorer.search(
            q_sig,
            direction="mimic",
            rank_metric="stage1_xcos",
            top_n=150,
            top_k=n_drugs,
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        res_s2_xsum = scorer.search(
            q_sig,
            direction="mimic",
            rank_metric="stage2_xsum",
            top_n=150,
            top_k=n_drugs,
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        res_s2_xcos = scorer.search(
            q_sig,
            direction="mimic",
            rank_metric="stage2_xcos",
            top_n=150,
            top_k=n_drugs,
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        m_s1_xsum = {c.row_index: (i + 1, c) for i, c in enumerate(res_s1_xsum.candidates)}
        m_s1_xcos = {c.row_index: (i + 1, c) for i, c in enumerate(res_s1_xcos.candidates)}
        m_s2_xsum = {c.row_index: (i + 1, c) for i, c in enumerate(res_s2_xsum.candidates)}
        m_s2_xcos = {c.row_index: (i + 1, c) for i, c in enumerate(res_s2_xcos.candidates)}

        # Compute MoA self-retrieval AUROC for this EGFR query against all other EGFR inhibitors.
        other_egfr = egfr_moa_rows - {q_row}
        cand_taus = np.asarray([c.tau_score for c in res_s1_xsum.candidates], dtype=np.float64)
        pos_idx = np.asarray(
            [i for i, c in enumerate(res_s1_xsum.candidates) if c.row_index in other_egfr],
            dtype=np.int64,
        )
        egfr_auroc = (
            compute_exact_binary_auroc(cand_taus, pos_idx)
            if pos_idx.size > 0 and pos_idx.size < cand_taus.size
            else None
        )
        other_ranks_all = sorted(
            int(m_s1_xsum[r][0]) for r in other_egfr if r in m_s1_xsum
        )
        trio_ranks = {
            t_name: {
                "stage1_xsum_n150_rank": int(m_s1_xsum[egfr_drug_rows[t_name]][0]),
                "stage1_xsum_n150_tau": _safe_float(m_s1_xsum[egfr_drug_rows[t_name]][1].tau_score),
                "stage1_xcos_n150_rank": int(m_s1_xcos[egfr_drug_rows[t_name]][0]),
                "stage1_xcos_n150_tau": _safe_float(m_s1_xcos[egfr_drug_rows[t_name]][1].tau_score),
                "stage2_xsum_n150_rank": int(m_s2_xsum[egfr_drug_rows[t_name]][0]),
                "stage2_xsum_n150_tau": _safe_float(m_s2_xsum[egfr_drug_rows[t_name]][1].tau_score),
                "stage2_xcos_n150_rank": int(m_s2_xcos[egfr_drug_rows[t_name]][0]),
                "stage2_xcos_n150_tau": _safe_float(m_s2_xcos[egfr_drug_rows[t_name]][1].tau_score),
            }
            for t_name in drug_names
            if t_name != q_name
        }
        moa_retrieval[q_name] = {
            "n_other_egfr_inhibitors_in_catalog": len(other_egfr),
            "stage1_xsum_n150_auroc": egfr_auroc,
            "stage1_xsum_n150_median_rank_all_egfr": (
                _safe_float(np.median(other_ranks_all)) if other_ranks_all else None
            ),
            "stage1_xsum_n150_top10_hits_all_egfr": int(sum(1 for r in other_ranks_all if r <= 10)),
            "trio_peer_ranks": trio_ranks,
        }

        for t_name in drug_names:
            if t_name == q_name:
                continue
            t_row = egfr_drug_rows[t_name]
            v_q = panel_lfc_vecs[q_name]
            v_t = panel_lfc_vecs[t_name]
            cos_mapk = float(
                np.dot(v_q, v_t)
                / (float(np.linalg.norm(v_q)) * float(np.linalg.norm(v_t)) + COSINE_EPS)
            )
            pairwise.append(
                {
                    "query": q_name,
                    "candidate": t_name,
                    "stage1_xsum_n150_tau": _safe_float(m_s1_xsum[t_row][1].tau_score),
                    "stage1_xsum_n150_raw": _safe_float(m_s1_xsum[t_row][1].stage1_xsum or 0.0),
                    "stage1_xsum_n150_rank": int(m_s1_xsum[t_row][0]),
                    "stage1_xcos_n150_tau": _safe_float(m_s1_xcos[t_row][1].tau_score),
                    "stage1_xcos_n150_raw": _safe_float(m_s1_xcos[t_row][1].stage1_xcos or 0.0),
                    "stage2_xsum_n150_tau": _safe_float(m_s2_xsum[t_row][1].tau_score),
                    "stage2_xcos_n150_tau": _safe_float(m_s2_xcos[t_row][1].tau_score),
                    "mapk_panel_lfc_cosine": _safe_float(cos_mapk),
                    "mapk_panel_lfc_spearman": _safe_float(_safe_spearman_pair(v_q, v_t)),
                }
            )

    # Mode C target_modulators(["EGFR"], direction="down")
    mode_c_strict = scorer.target_modulators(
        ["EGFR"], direction="down", top_k=10, strict_sign=True, modalities=("small_molecule",)
    )
    mode_c_all = scorer.target_modulators(
        ["EGFR"], direction="down", top_k=n_drugs, strict_sign=False, modalities=("small_molecule",)
    )
    mc_map = {c.row_index: (i + 1, c) for i, c in enumerate(mode_c_all.candidates)}
    egfr_col = index.gene_to_col["EGFR"]
    egfr_lfc_all = np.asarray(
        index.stage2_lfc[
            [i for i in range(index.n_perturbations) if meta.modality[i] == "small_molecule"],
            egfr_col,
        ],
        dtype=np.float64,
    )

    mode_c_trio: dict[str, Any] = {}
    for d_name, row_i in egfr_drug_rows.items():
        r_1, cand = mc_map[row_i]
        mode_c_trio[d_name] = {
            "rank_all_drugs": int(r_1),
            "percentile": _safe_float(_percentile_from_rank(r_1, n_drugs)),
            "target_specificity_score": _safe_float(cand.target_specificity_score or 0.0),
            "tau_score": _safe_float(cand.tau_score),
            "egfr_stage2_lfc": _safe_float(cand.target_details[0].stage2_lfc),
            "egfr_stage1_weight": _safe_float(cand.target_details[0].stage1_weight),
        }

    return {
        "context_id": index.context_id,
        "mapk_panel_present": present_panel,
        "mapk_panel_missing": missing_panel,
        "per_drug_effects": per_drug,
        "pairwise_concordance": pairwise,
        "pairwise_mean_stage1_xsum_n150_tau": (
            _safe_float(np.mean([p["stage1_xsum_n150_tau"] for p in pairwise])) if pairwise else 0.0
        ),
        "pairwise_mean_stage1_xcos_n150_tau": (
            _safe_float(np.mean([p["stage1_xcos_n150_tau"] for p in pairwise])) if pairwise else 0.0
        ),
        "pairwise_mean_mapk_lfc_cosine": (
            _safe_float(np.mean([p["mapk_panel_lfc_cosine"] for p in pairwise]))
            if pairwise
            else 0.0
        ),
        "moa_self_retrieval": moa_retrieval,
        "egfr_stage2_lfc_distribution": {
            **_summarize_1d(egfr_lfc_all),
            "n_pos": int(np.sum(egfr_lfc_all > 0.0)),
            "n_neg": int(np.sum(egfr_lfc_all < 0.0)),
            "n_zero": int(np.sum(egfr_lfc_all == 0.0)),
        },
        "mode_c_egfr_down": {
            "n_candidates_eligible_strict_sign": int(
                mode_c_strict.diagnostics.n_candidates_eligible
            ),
            "top_10_strict_sign": [
                {
                    "rank": i + 1,
                    "perturbation_id": c.perturbation_id,
                    "name": c.name,
                    "moa": c.moa,
                    "clinical_phase": c.clinical_phase,
                    "target_specificity_score": _safe_float(c.target_specificity_score or 0.0),
                    "tau_score": _safe_float(c.tau_score),
                    "egfr_stage2_lfc": _safe_float(c.target_details[0].stage2_lfc),
                    "egfr_stage1_weight": _safe_float(c.target_details[0].stage1_weight),
                    "viability_stress_score": _safe_float(c.viability_stress_score),
                    "toxicity_severity": c.toxicity_alert.severity,
                    "promiscuity_score": _safe_float(c.promiscuity_score),
                }
                for i, c in enumerate(mode_c_strict.candidates)
            ],
            "trio_ranks": mode_c_trio,
        },
    }


def evaluate_egfr_smoke(
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    controls_path: Path | None,
) -> dict[str, Any]:
    """Evaluate solid-tumor ``EGFR`` smoke test in ``tahoe_solid`` vs ``k562_aligned``."""
    basal_comparison: dict[str, Any] = {"controls_loaded": False}
    if controls_path is not None and controls_path.is_file():
        tahoe_ctrl = load_controls_sample(controls_path, "tahoe")
        k562_ctrl = load_controls_sample(controls_path, "k562")
        t_stats = compute_gene_basal_stats(tahoe_ctrl)
        k_stats = compute_gene_basal_stats(k562_ctrl)
        panel_basal: dict[str, Any] = {}
        for gene in EGFR_MAPK_PANEL:
            panel_basal[gene] = {
                "tahoe": t_stats.get(gene),
                "k562": k_stats.get(gene),
            }
        basal_comparison = {
            "controls_loaded": True,
            "egfr_tahoe": t_stats.get("EGFR"),
            "egfr_k562": k_stats.get("EGFR"),
            "mapk_panel_basal": panel_basal,
        }

    tahoe_drugs: dict[str, int] = {}
    k562_drugs: dict[str, int] = {}
    for d_name in EGFR_SMOKE_DRUGS:
        with contextlib.suppress(KeyError, ValueError):
            tahoe_drugs[d_name] = tahoe_index.resolve(d_name, modality="small_molecule")
        with contextlib.suppress(KeyError, ValueError):
            k562_drugs[d_name] = k562_index.resolve(d_name, modality="small_molecule")

    return {
        "target_gene": "EGFR",
        "smoke_drugs": list(EGFR_SMOKE_DRUGS),
        "mapk_pi3k_effector_panel": list(EGFR_MAPK_PANEL),
        "basal_expression": basal_comparison,
        "tahoe_solid": (
            _evaluate_egfr_context_metrics(tahoe_index, tahoe_drugs)
            if tahoe_drugs and "EGFR" in tahoe_index.gene_to_col
            else {"available": False}
        ),
        "k562_aligned": (
            _evaluate_egfr_context_metrics(k562_index, k562_drugs)
            if k562_drugs and "EGFR" in k562_index.gene_to_col
            else {"available": False}
        ),
    }


def evaluate_gpnmb_smoke(
    tahoe_index: ContextIndex,
    controls_path: Path | None,
) -> dict[str, Any]:
    """Evaluate ``GPNMB`` Mode C smoke in ``tahoe_solid`` for BOTH ``up`` and ``down``."""
    if "GPNMB" not in tahoe_index.gene_to_col:
        return {"available": False, "reason": "GPNMB not in tahoe_solid gene_vocab"}

    scorer = DualSpaceScorer(tahoe_index)
    gpnmb_col = tahoe_index.gene_to_col["GPNMB"]

    def _serialize_mode_c(res: Any) -> dict[str, Any]:
        return {
            "n_candidates_total": int(res.diagnostics.n_candidates_total),
            "n_candidates_eligible": int(res.diagnostics.n_candidates_eligible),
            "n_returned": int(res.diagnostics.n_returned),
            "background_n": int(res.diagnostics.background_n),
            "strict_sign": bool(res.diagnostics.strict_sign),
            "exclude_high_toxicity": bool(res.diagnostics.exclude_high_toxicity),
            "max_promiscuity_filter": res.diagnostics.max_promiscuity_filter,
            "top_10": [
                {
                    "rank": i + 1,
                    "perturbation_id": c.perturbation_id,
                    "name": c.name,
                    "moa": c.moa,
                    "clinical_phase": c.clinical_phase,
                    "target_specificity_score": _safe_float(c.target_specificity_score or 0.0),
                    "tau_score": _safe_float(c.tau_score),
                    "gpnmb_stage2_lfc": _safe_float(c.target_details[0].stage2_lfc),
                    "gpnmb_stage1_weight": _safe_float(c.target_details[0].stage1_weight),
                    "viability_stress_score": _safe_float(c.viability_stress_score),
                    "toxicity_severity": c.toxicity_alert.severity,
                    "is_pan_toxic_confounder": bool(c.toxicity_alert.is_pan_toxic_confounder),
                    "promiscuity_score": _safe_float(c.promiscuity_score),
                    "promiscuity_alert": bool(c.promiscuity_alert),
                }
                for i, c in enumerate(res.candidates)
            ],
        }

    up_unfilt = scorer.target_modulators(
        ["GPNMB"], direction="up", top_k=10, strict_sign=True, modalities=("small_molecule",)
    )
    up_guard = scorer.target_modulators(
        ["GPNMB"],
        direction="up",
        top_k=10,
        strict_sign=True,
        modalities=("small_molecule",),
        exclude_high_toxicity=True,
        max_promiscuity=float(PROMISCUITY_ALERT_THRESHOLD),
    )
    down_unfilt = scorer.target_modulators(
        ["GPNMB"], direction="down", top_k=10, strict_sign=True, modalities=("small_molecule",)
    )
    down_guard = scorer.target_modulators(
        ["GPNMB"],
        direction="down",
        top_k=10,
        strict_sign=True,
        modalities=("small_molecule",),
        exclude_high_toxicity=True,
        max_promiscuity=float(PROMISCUITY_ALERT_THRESHOLD),
    )
    down_nonstrict = scorer.target_modulators(
        ["GPNMB"], direction="down", top_k=10, strict_sign=False, modalities=("small_molecule",)
    )

    lfc_col = np.asarray(tahoe_index.stage2_lfc[:, gpnmb_col], dtype=np.float64)
    s1_col = tahoe_index.stage1_csc[:, gpnmb_col].toarray().ravel().astype(np.float64)

    basal_audit: dict[str, Any] = {"controls_loaded": False}
    if controls_path is not None and controls_path.is_file():
        tahoe_ctrl = load_controls_sample(controls_path, "tahoe")
        if "GPNMB" in tahoe_ctrl.genes:
            ci = tahoe_ctrl.genes.index("GPNMB")
            col_expr = tahoe_ctrl.expression_matrix[:, ci].astype(np.float64)
            pos_cells = np.flatnonzero(col_expr > 0.0)
            ctrl_indices_raw = tahoe_index.manifest.get("control_cell_indices", [0, 1, 2, 3, 4])
            ctrl_indices = [int(x) for x in ctrl_indices_raw if 0 <= int(x) < tahoe_ctrl.n_cells]
            ctrl_vals = [float(col_expr[i]) for i in ctrl_indices]
            n_pos_in_ctrl = int(sum(1 for v in ctrl_vals if v > 0.0))
            basal_audit = {
                "controls_loaded": True,
                "n_cells_total": int(tahoe_ctrl.n_cells),
                "mean_expr_all_cells": _safe_float(np.mean(col_expr)),
                "max_expr_all_cells": _safe_float(np.max(col_expr)),
                "expressed_frac_all_cells": _safe_float(np.mean(col_expr > 0.0)),
                "n_positive_cells": int(pos_cells.size),
                "positive_cell_indices": [int(i) for i in pos_cells.tolist()],
                "positive_cell_values": [_safe_float(col_expr[int(i)]) for i in pos_cells.tolist()],
                "index_control_cell_indices": ctrl_indices,
                "index_control_cell_values": [_safe_float(v) for v in ctrl_vals],
                "n_positive_in_index_control_cells": n_pos_in_ctrl,
                "mechanistic_explanation": (
                    "ExpressionDecoder enforces predicted_expr >= 0.0 via exponential soft-clamp; "
                    f"because GPNMB basal expression is 0.0 in {len(ctrl_indices) - n_pos_in_ctrl}"
                    f"/{len(ctrl_indices)} indexed control cells ({ctrl_indices}), "
                    "LFC = predicted_expr - 0.0 >= 0.0 identically, preventing negative LFCs and "
                    "explaining why direction='down' with strict_sign=True returns 0 hits."
                ),
            }

    return {
        "available": True,
        "target_gene": "GPNMB",
        "context_id": tahoe_index.context_id,
        "stage2_lfc_distribution": {
            **_summarize_1d(lfc_col),
            "n_pos": int(np.sum(lfc_col > 0.0)),
            "n_neg": int(np.sum(lfc_col < 0.0)),
            "n_zero": int(np.sum(lfc_col == 0.0)),
        },
        "stage1_weight_distribution": {
            **_summarize_1d(s1_col),
            "n_pos": int(np.sum(s1_col > 0.0)),
            "n_neg": int(np.sum(s1_col < 0.0)),
            "n_zero": int(np.sum(s1_col == 0.0)),
        },
        "controls_basal_audit": basal_audit,
        "direction_up_unfiltered": _serialize_mode_c(up_unfilt),
        "direction_up_guardrailed": _serialize_mode_c(up_guard),
        "direction_down_unfiltered": _serialize_mode_c(down_unfilt),
        "direction_down_guardrailed": _serialize_mode_c(down_guard),
        "direction_down_strict_sign_false_diagnostic": _serialize_mode_c(down_nonstrict),
    }


def run_benchmark2(
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    controls_path: Path | None,
) -> dict[str, Any]:
    """Run full Benchmark 2: K562 controls, misalignment ablation, EGFR & GPNMB smokes."""
    t0 = time.perf_counter()
    k562_controls = evaluate_k562_positive_controls(k562_index)
    misalignment = evaluate_lineage_misalignment_ablation(
        k562_index, tahoe_index, k562_controls
    )
    egfr_smoke = evaluate_egfr_smoke(tahoe_index, k562_index, controls_path)
    gpnmb_smoke = evaluate_gpnmb_smoke(tahoe_index, controls_path)
    return {
        "benchmark": "benchmark2_positive_controls_and_smokes",
        "methodology_section": "SCIENTIFIC_METHODOLOGY.md §4.2",
        "elapsed_seconds": _safe_float(time.perf_counter() - t0),
        "k562_aligned_positive_controls": k562_controls,
        "lineage_misalignment_ablation": misalignment,
        "solid_tumor_smoke_egfr": egfr_smoke,
        "solid_tumor_smoke_gpnmb": gpnmb_smoke,
    }


# ---------------------------------------------------------------------------
# Section 3: Empirical Calibration of S3A Defaults & Guardrails
# ---------------------------------------------------------------------------


def _compute_stage1_polarity_nnz_stats(index: ContextIndex) -> dict[str, Any]:
    """Measure per-polarity Stage 1 gene counts and undersized rates for top_n=100 vs 150."""
    csr = index.stage1_csc.tocsr()
    meta = index.metadata
    m = index.n_perturbations
    n_up = np.zeros(m, dtype=np.int64)
    n_dn = np.zeros(m, dtype=np.int64)
    for row_i in range(m):
        d = csr.data[csr.indptr[row_i] : csr.indptr[row_i + 1]]
        n_up[row_i] = int(np.sum(d > 0.0))
        n_dn[row_i] = int(np.sum(d < 0.0))

    def _sub_summary(mask: NDArray[np.bool_]) -> dict[str, Any]:
        u = n_up[mask].astype(np.float64)
        d = n_dn[mask].astype(np.float64)
        tot = u + d
        if u.size == 0:
            return {"n": 0}
        return {
            "n": int(u.size),
            "stage1_nnz": _summarize_1d(tot),
            "n_up": _summarize_1d(u),
            "n_down": _summarize_1d(d),
            "undersized_at_100": {
                "n_up_lt_100": int(np.sum(u < 100.0)),
                "n_down_lt_100": int(np.sum(d < 100.0)),
                "n_either_lt_100": int(np.sum((u < 100.0) | (d < 100.0))),
                "frac_either_lt_100": _safe_float(np.mean((u < 100.0) | (d < 100.0))),
            },
            "undersized_at_150": {
                "n_up_lt_150": int(np.sum(u < 150.0)),
                "n_down_lt_150": int(np.sum(d < 150.0)),
                "n_either_lt_150": int(np.sum((u < 150.0) | (d < 150.0))),
                "frac_either_lt_150": _safe_float(np.mean((u < 150.0) | (d < 150.0))),
            },
        }

    out: dict[str, Any] = {"all_rows": _sub_summary(np.ones(m, dtype=np.bool_))}
    for mod in ("small_molecule", "crispr_knockdown"):
        mod_mask = np.fromiter((x == mod for x in meta.modality), dtype=np.bool_, count=m)
        if bool(np.any(mod_mask)):
            out[mod] = _sub_summary(mod_mask)
    return out


def _audit_szalai_context(index: ContextIndex) -> dict[str, Any]:
    """Sweep Szalai toxicity thresholds over cytotoxic vs benign non-oncology MoA contrast."""
    meta = index.metadata
    m = index.n_perturbations
    drug_rows = np.asarray(
        [i for i in range(m) if meta.modality[i] == "small_molecule"], dtype=np.int64
    )
    crispr_rows = np.asarray(
        [i for i in range(m) if meta.modality[i] == "crispr_knockdown"], dtype=np.int64
    )
    z_drugs = meta.viability_stress_score[drug_rows].astype(np.float64)

    def _drug_moa_text(global_r: int) -> str:
        parts: list[str] = []
        if meta.moa[global_r]:
            parts.append(meta.moa[global_r].lower())
        for tok in meta.moa_list[global_r]:
            parts.append(tok.lower())
        return " | ".join(parts)

    cyto_mask = np.zeros(drug_rows.size, dtype=np.bool_)
    benign_mask = np.zeros(drug_rows.size, dtype=np.bool_)
    subclass_masks: dict[str, NDArray[np.bool_]] = {
        kw: np.zeros(drug_rows.size, dtype=np.bool_) for kw in CYTOTOXIC_MOA_KEYWORDS
    }

    for local_i, g_r in enumerate(drug_rows.tolist()):
        txt = _drug_moa_text(g_r)
        is_c = False
        for kw in CYTOTOXIC_MOA_KEYWORDS:
            if kw in txt:
                subclass_masks[kw][local_i] = True
                is_c = True
        is_b = any(kw in txt for kw in BENIGN_MOA_KEYWORDS)
        if is_c and not is_b:
            cyto_mask[local_i] = True
        elif is_b and not is_c:
            benign_mask[local_i] = True

    n_cyto = int(np.sum(cyto_mask))
    n_benign = int(np.sum(benign_mask))

    contrast_auroc: float | None = None
    if n_cyto > 0 and n_benign > 0:
        contrast_scores = np.concatenate([z_drugs[cyto_mask], z_drugs[benign_mask]])
        contrast_pos = np.arange(n_cyto, dtype=np.int64)
        contrast_auroc = compute_exact_binary_auroc(contrast_scores, contrast_pos)

    sweep: dict[str, Any] = {}
    for z_thr in SZALAI_SWEEP_THRESHOLDS:
        flagged = z_drugs > z_thr
        tp = int(np.sum(flagged & cyto_mask))
        fn = n_cyto - tp
        fp = int(np.sum(flagged & benign_mask))
        tn = n_benign - fp

        recall = float(tp) / float(n_cyto) if n_cyto > 0 else 0.0
        fpr = float(fp) / float(n_benign) if n_benign > 0 else 0.0
        precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        haldane_or = ((float(tp) + 0.5) * (float(tn) + 0.5)) / (
            (float(fp) + 0.5) * (float(fn) + 0.5)
        )
        if n_cyto > 0 and n_benign > 0:
            f_stat, f_pval = stats.fisher_exact([[tp, fn], [fp, tn]], alternative="greater")
            fisher_or = float(f_stat) if math.isfinite(float(f_stat)) else None
            fisher_p = _safe_float(f_pval)
        else:
            fisher_or = None
            fisher_p = 1.0

        sweep_entry: dict[str, Any] = {
            "threshold_z": float(z_thr),
            "drugs_flagged_n": int(np.sum(flagged)),
            "drugs_flagged_frac": _safe_float(np.mean(flagged)),
            "tp_cytotoxic": tp,
            "fn_cytotoxic": fn,
            "fp_benign": fp,
            "tn_benign": tn,
            "cytotoxic_recall": _safe_float(recall),
            "benign_false_positive_rate": _safe_float(fpr),
            "contrast_precision": _safe_float(precision),
            "contrast_f1": _safe_float(f1),
            "haldane_odds_ratio": _safe_float(haldane_or),
            "fisher_exact_odds_ratio": fisher_or,
            "fisher_exact_pvalue_greater": fisher_p,
        }
        if crispr_rows.size > 0:
            z_crispr = meta.viability_stress_score[crispr_rows].astype(np.float64)
            sweep_entry["crispr_flagged_n"] = int(np.sum(z_crispr > z_thr))
            sweep_entry["crispr_flagged_frac"] = _safe_float(np.mean(z_crispr > z_thr))
        sweep[f"z_gt_{z_thr:.1f}"] = sweep_entry

    subclass_stats: dict[str, Any] = {}
    for kw, smask in subclass_masks.items():
        vals = z_drugs[smask]
        if vals.size == 0:
            subclass_stats[kw] = {"n": 0}
        else:
            subclass_stats[kw] = {
                "n": int(vals.size),
                "median_z": _safe_float(np.median(vals)),
                "mean_z": _safe_float(np.mean(vals)),
                "frac_gt_2_0": _safe_float(np.mean(vals > 2.0)),
                "frac_gt_3_0": _safe_float(np.mean(vals > 3.0)),
            }

    anchor_drugs = (
        "Bortezomib",
        "Carfilzomib",
        "Doxorubicin",
        "Etoposide",
        "Panobinostat",
        "Vorinostat",
        "Imatinib",
        "Everolimus",
        "Atorvastatin",
        "Losartan",
        "Metformin",
    )
    anchor_audit: dict[str, Any] = {}
    for d_name in anchor_drugs:
        try:
            r = index.resolve(d_name, modality="small_molecule")
        except (KeyError, ValueError):
            continue
        vz = _safe_float(meta.viability_stress_score[r])
        tox = build_toxicity_alert(vz, meta.stress_genes_triggered[r])
        anchor_audit[d_name] = {
            "viability_stress_score": vz,
            "severity": tox.severity,
            "is_pan_toxic_confounder": bool(tox.is_pan_toxic_confounder),
            "stress_genes_triggered": list(tox.stress_genes_triggered),
        }

    return {
        "context_id": index.context_id,
        "n_drugs": int(drug_rows.size),
        "n_crispr": int(crispr_rows.size),
        "n_cytotoxic_moa_drugs": n_cyto,
        "n_benign_moa_drugs": n_benign,
        "continuous_viability_z_auroc_cyto_vs_benign": contrast_auroc,
        "drugs_viability_z_summary": _summarize_1d(z_drugs),
        "cytotoxic_viability_z_summary": (
            _summarize_1d(z_drugs[cyto_mask]) if n_cyto > 0 else {"n": 0}
        ),
        "benign_viability_z_summary": (
            _summarize_1d(z_drugs[benign_mask]) if n_benign > 0 else {"n": 0}
        ),
        "threshold_sweep": sweep,
        "cytotoxic_subclass_breakdown": subclass_stats,
        "anchor_drugs": anchor_audit,
    }


def _audit_promiscuity_context(index: ContextIndex) -> dict[str, Any]:
    """Audit ``promiscuity_score`` distribution, sweep thresholds, and positive controls."""
    meta = index.metadata
    m = index.n_perturbations
    drug_rows = np.asarray(
        [i for i in range(m) if meta.modality[i] == "small_molecule"], dtype=np.int64
    )
    crispr_rows = np.asarray(
        [i for i in range(m) if meta.modality[i] == "crispr_knockdown"], dtype=np.int64
    )

    # Read stage1_nnz from metadata.parquet directly if available, else compute from CSC.
    stage1_nnz_all = np.asarray(
        (index.stage1_csc != 0).sum(axis=1), dtype=np.float64
    ).ravel()
    v_stress_drugs = meta.viability_stress_score[drug_rows].astype(np.float64)

    by_metric: dict[str, Any] = {}
    for mkey in (
        "stage1_xsum_n150",
        "stage1_xsum_n100",
        "stage1_xcos_n150",
        "stage1_xcos_n100",
        "stage2_xsum_n150",
        "stage2_xcos_n150",
    ):
        prom_all = index.null_promiscuity(mkey).astype(np.float64)
        p_drugs = prom_all[drug_rows]
        sweep: dict[str, Any] = {}
        for thr in PROMISCUITY_SWEEP_THRESHOLDS:
            entry: dict[str, Any] = {
                "threshold": float(thr),
                "drugs_flagged_n": int(np.sum(p_drugs >= thr)),
                "drugs_flagged_frac": _safe_float(np.mean(p_drugs >= thr)),
            }
            if crispr_rows.size > 0:
                p_cr = prom_all[crispr_rows]
                entry["crispr_flagged_n"] = int(np.sum(p_cr >= thr))
                entry["crispr_flagged_frac"] = _safe_float(np.mean(p_cr >= thr))
            sweep[f"ge_{thr:.2f}"] = entry

        by_metric[mkey] = {
            "drugs_summary": _summarize_1d(p_drugs),
            "crispr_summary": (
                _summarize_1d(prom_all[crispr_rows]) if crispr_rows.size > 0 else {"n": 0}
            ),
            "threshold_sweep": sweep,
            "corr_with_viability_z_drugs": {
                "spearman": _safe_float(_safe_spearman_pair(p_drugs, v_stress_drugs)),
                "pearson": _safe_float(_safe_pearson_pair(p_drugs, v_stress_drugs)),
            },
            "corr_with_stage1_nnz_drugs": {
                "spearman": _safe_float(
                    _safe_spearman_pair(p_drugs, stage1_nnz_all[drug_rows])
                ),
                "pearson": _safe_float(
                    _safe_pearson_pair(p_drugs, stage1_nnz_all[drug_rows])
                ),
            },
        }

    # Positive controls + top-10 most promiscuous under metadata primary promiscuity_score.
    prom_primary = meta.promiscuity_score.astype(np.float64)
    pos_ctrl_names = sorted(
        {
            *(inh for spec in BENCHMARK2_PANEL for inh in spec.inhibitors),
            *EGFR_SMOKE_DRUGS,
            "Atorvastatin",
            "Losartan",
            "Metformin",
        }
    )
    pos_ctrl_values: dict[str, Any] = {}
    for d_name in pos_ctrl_names:
        try:
            r = index.resolve(d_name, modality="small_molecule")
        except (KeyError, ValueError):
            continue
        val = _safe_float(prom_primary[r])
        pos_ctrl_values[d_name] = {
            "promiscuity_score_stage1_xsum_n150": val,
            "flagged_at_0_15": bool(val >= float(PROMISCUITY_ALERT_THRESHOLD)),
            "viability_stress_score": _safe_float(meta.viability_stress_score[r]),
        }

    top_order = np.argsort(-prom_primary[drug_rows])[:10]
    top_10_drugs = [
        {
            "rank": i + 1,
            "name": meta.name[int(drug_rows[idx])],
            "moa": meta.moa[int(drug_rows[idx])],
            "promiscuity_score": _safe_float(prom_primary[int(drug_rows[idx])]),
            "viability_stress_score": _safe_float(
                meta.viability_stress_score[int(drug_rows[idx])]
            ),
        }
        for i, idx in enumerate(top_order.tolist())
    ]

    return {
        "context_id": index.context_id,
        "provisional_threshold": float(PROMISCUITY_ALERT_THRESHOLD),
        "by_metric": by_metric,
        "positive_controls_and_anchors": pos_ctrl_values,
        "top_10_most_promiscuous_drugs": top_10_drugs,
    }


def _audit_short_signature_attenuation_context(
    index: ContextIndex,
    *,
    n_sample: int = 100,
    seed: int = 2026,
) -> dict[str, Any]:
    """Quantify conservative ``tau`` attenuation on short/asymmetric signatures."""
    csr = index.stage1_csc.tocsr()
    m = index.n_perturbations
    eligible_rows: list[int] = []
    for row_i in range(m):
        d = csr.data[csr.indptr[row_i] : csr.indptr[row_i + 1]]
        if int(np.sum(d > 0.0)) >= 150 and int(np.sum(d < 0.0)) >= 150:
            eligible_rows.append(row_i)

    if not eligible_rows:
        return {"context_id": index.context_id, "n_eligible_queries": 0, "n_sampled": 0}

    rng = np.random.default_rng(seed)
    k_sample = min(int(n_sample), len(eligible_rows))
    sampled_rows = np.sort(
        rng.choice(np.asarray(eligible_rows, dtype=np.int64), size=k_sample, replace=False)
    )

    # Extract top-150 positive and top-150 negative gene arrays once per sampled query.
    query_extremes: list[
        tuple[int, NDArray[np.int64], NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]
    ] = []
    for q_row in sampled_rows.tolist():
        cols, vals = index.stage1_row(q_row)
        pos_c, pos_v, neg_c, neg_v = select_top_extreme(cols, vals, 150)
        query_extremes.append((q_row, pos_c, pos_v, neg_c, neg_v))

    scorer = DualSpaceScorer(index)
    grid = index.quantile_grid
    all_rows = np.arange(m, dtype=np.int64)

    def _score_tau_for_subset(
        pos_c: NDArray[np.int64],
        pos_v: NDArray[np.float64],
        neg_c: NDArray[np.int64],
        neg_v: NDArray[np.float64],
        *,
        rank_metric: Literal["stage1_xsum", "stage1_xcos"],
        q_rows_f32: NDArray[np.float32],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        need_xcos = rank_metric == "stage1_xcos"
        xsum, xcos, _, _, _ = scorer._score_stage1_all(
            pos_c, pos_v, neg_c, neg_v, need_xcos_all=need_xcos
        )
        raw = xcos if need_xcos and xcos is not None else xsum
        tau = compute_tau_vectorized(raw, q_rows_f32, grid)
        return tau, raw

    def _top10_set(
        tau_off: NDArray[np.float64],
        raw_off: NDArray[np.float64],
        rows_off: NDArray[np.int64],
    ) -> set[int]:
        k_top = min(10, int(rows_off.size))
        order = np.lexsort((rows_off, -raw_off, -tau_off))[:k_top]
        return {int(rows_off[idx]) for idx in order.tolist()}

    results: dict[str, Any] = {}
    for rank_metric_str in ("stage1_xsum", "stage1_xcos"):
        rm = cast(Literal["stage1_xsum", "stage1_xcos"], rank_metric_str)
        for top_n in (150, 100):
            mkey = f"{rm}_n{top_n}"
            q_null = index.null_quantiles(mkey)

            # Precompute full reference at top_n for every sampled query.
            full_refs: list[tuple[NDArray[np.float64], NDArray[np.float64], set[int]]] = []
            full_abs_taus_all: list[NDArray[np.float64]] = []
            for q_row, pos_c, pos_v, neg_c, neg_v in query_extremes:
                tau_f, raw_f = _score_tau_for_subset(
                    pos_c[:top_n],
                    pos_v[:top_n],
                    neg_c[:top_n],
                    neg_v[:top_n],
                    rank_metric=rm,
                    q_rows_f32=q_null,
                )
                off_mask = all_rows != q_row
                tau_off = tau_f[off_mask]
                raw_off = raw_f[off_mask]
                rows_off = all_rows[off_mask]
                full_refs.append((tau_off, raw_off, _top10_set(tau_off, raw_off, rows_off)))
                full_abs_taus_all.append(np.abs(tau_off))
            baseline_mean_abs_tau = float(np.mean(np.concatenate(full_abs_taus_all)))

            cfg_results: dict[str, Any] = {}
            for cfg_label, l_up_req, l_dn_req in SHORT_SIGNATURE_CONFIGS:
                l_up = min(l_up_req, top_n)
                l_dn = min(l_dn_req, top_n)
                abs_tau_chunks: list[NDArray[np.float64]] = []
                spearman_vs_full_tau: list[float] = []
                spearman_vs_full_raw: list[float] = []
                top10_overlaps: list[float] = []

                for (q_row, pos_c, pos_v, neg_c, neg_v), (
                    ref_tau,
                    ref_raw,
                    ref_top10,
                ) in zip(query_extremes, full_refs, strict=True):
                    tau_t, raw_t = _score_tau_for_subset(
                        pos_c[:l_up],
                        pos_v[:l_up],
                        neg_c[:l_dn],
                        neg_v[:l_dn],
                        rank_metric=rm,
                        q_rows_f32=q_null,
                    )
                    off_mask = all_rows != q_row
                    tau_off = tau_t[off_mask]
                    raw_off = raw_t[off_mask]
                    rows_off = all_rows[off_mask]
                    abs_tau_chunks.append(np.abs(tau_off))
                    spearman_vs_full_tau.append(_safe_spearman_pair(tau_off, ref_tau))
                    spearman_vs_full_raw.append(_safe_spearman_pair(raw_off, ref_raw))
                    trunc_top10 = _top10_set(tau_off, raw_off, rows_off)
                    denom_k = float(max(1, len(ref_top10)))
                    top10_overlaps.append(float(len(trunc_top10 & ref_top10)) / denom_k)

                all_abs = np.concatenate(abs_tau_chunks)
                mean_abs = float(np.mean(all_abs))
                cfg_results[cfg_label] = {
                    "l_up_requested": int(l_up_req),
                    "l_down_requested": int(l_dn_req),
                    "l_up_effective": int(l_up),
                    "l_down_effective": int(l_dn),
                    "undersized_signature_triggered": bool(l_up < top_n or l_dn < top_n),
                    "mean_abs_tau": _safe_float(mean_abs),
                    "p95_abs_tau": _safe_float(np.percentile(all_abs, 95)),
                    "p99_abs_tau": _safe_float(np.percentile(all_abs, 99)),
                    "frac_abs_tau_ge_90": _safe_float(np.mean(all_abs >= 90.0)),
                    "frac_abs_tau_ge_95": _safe_float(np.mean(all_abs >= 95.0)),
                    "attenuation_ratio_vs_full": (
                        _safe_float(mean_abs / baseline_mean_abs_tau)
                        if baseline_mean_abs_tau > 0.0
                        else 1.0
                    ),
                    "mean_candidate_rank_spearman_tau_vs_full": _safe_float(
                        np.mean(spearman_vs_full_tau)
                    ),
                    "mean_candidate_rank_spearman_raw_vs_full": _safe_float(
                        np.mean(spearman_vs_full_raw)
                    ),
                    "mean_top10_overlap_vs_full": _safe_float(np.mean(top10_overlaps)),
                }

            results[mkey] = cfg_results

    return {
        "context_id": index.context_id,
        "seed": int(seed),
        "n_eligible_queries": int(len(eligible_rows)),
        "n_sampled": int(k_sample),
        "by_metric_and_top_n": results,
    }


def run_calibration(
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    benchmark1_results: Mapping[str, Any] | None,
    benchmark2_results: Mapping[str, Any] | None,
    latency_summary: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Run Section 3 empirical calibration of S3A defaults and biological guardrails."""
    t0 = time.perf_counter()

    # 1. Joint (rank_metric, top_n) comparison matrix across B1, B2, nnz undersized, and latency.
    nnz_stats = {
        "tahoe_solid": _compute_stage1_polarity_nnz_stats(tahoe_index),
        "k562_aligned": _compute_stage1_polarity_nnz_stats(k562_index),
    }

    joint_table: dict[str, Any] = {}
    for rank_metric in ("stage1_xsum", "stage1_xcos", "stage2_xsum", "stage2_xcos"):
        for top_n in (100, 150):
            mkey = f"{rank_metric}_n{top_n}"
            b1_tau_key = f"{mkey}_tau"
            row: dict[str, Any] = {
                "rank_metric": rank_metric,
                "top_n": top_n,
                "is_provisional_default": (
                    rank_metric == DEFAULT_RANK_METRIC and top_n == DEFAULT_TOP_N
                ),
            }

            if benchmark1_results is not None:
                b1_ctx = benchmark1_results["contexts"]
                t_all = b1_ctx["tahoe_solid"]["cohorts"]["core_clinical"]["all"]["metrics"][
                    b1_tau_key
                ]
                t_nt = b1_ctx["tahoe_solid"]["cohorts"]["core_clinical"]["non_toxic_z_le_2"][
                    "metrics"
                ][b1_tau_key]
                k_all = b1_ctx["k562_aligned"]["cohorts"]["core_clinical"]["all"]["metrics"][
                    b1_tau_key
                ]
                row["b1_tahoe_core_all_exact_ge2"] = t_all["exact_moa_ge2"]
                row["b1_tahoe_core_all_atomic_ge2"] = t_all["atomic_moa_list_ge2"]
                row["b1_tahoe_core_nontox_exact_ge2"] = t_nt["exact_moa_ge2"]
                row["b1_tahoe_core_nontox_atomic_ge2"] = t_nt["atomic_moa_list_ge2"]
                row["b1_k562_core_all_exact_ge2"] = k_all["exact_moa_ge2"]
                row["b1_k562_core_all_atomic_ge2"] = k_all["atomic_moa_list_ge2"]

            if benchmark2_results is not None:
                b2_m = benchmark2_results["k562_aligned_positive_controls"]["metrics_tau"].get(mkey)
                if b2_m is not None:
                    row["b2_k562_axes_11"] = b2_m["summary_11_axes"]
                    row["b2_k562_queries_14"] = b2_m["summary_14_queries"]

            if latency_summary is not None and "contexts" in latency_summary:
                lat_entry: dict[str, Any] = {}
                lat_metric_key = f"{rank_metric.split('_')[0]}_xsum_n{top_n}"
                for ctx_id in ("tahoe_solid", "k562_aligned"):
                    ctx_lat = latency_summary["contexts"].get(ctx_id, {}).get("latency_ms", {})
                    mode_b_sig = ctx_lat.get("mode_b_signature", {}).get(lat_metric_key)
                    mode_a_warm = (
                        ctx_lat.get("mode_a_indexed", {})
                        .get("warm_cached", {})
                        .get(lat_metric_key)
                    )
                    lat_entry[ctx_id] = {
                        "mode_b_sig_p50_ms": (
                            mode_b_sig["search_core"]["p50_ms"] if mode_b_sig else None
                        ),
                        "mode_b_sig_p95_ms": (
                            mode_b_sig["search_core"]["p95_ms"] if mode_b_sig else None
                        ),
                        "mode_a_warm_p50_ms": (
                            mode_a_warm["search_core"]["p50_ms"] if mode_a_warm else None
                        ),
                        "mode_a_warm_p95_ms": (
                            mode_a_warm["search_core"]["p95_ms"] if mode_a_warm else None
                        ),
                    }
                row["s3a_latency_reference"] = lat_entry

            joint_table[mkey] = row

    # 2. Szalai toxicity threshold audit.
    szalai_audit = {
        "provisional_thresholds": {
            "STRESS_ALERT_Z": float(STRESS_ALERT_Z),
            "STRESS_HIGH_Z": float(STRESS_HIGH_Z),
        },
        "cytotoxic_moa_keywords": list(CYTOTOXIC_MOA_KEYWORDS),
        "benign_moa_keywords": list(BENIGN_MOA_KEYWORDS),
        "contexts": {
            "tahoe_solid": _audit_szalai_context(tahoe_index),
            "k562_aligned": _audit_szalai_context(k562_index),
        },
    }

    # 3. Promiscuity threshold audit.
    promiscuity_audit = {
        "provisional_threshold": float(PROMISCUITY_ALERT_THRESHOLD),
        "contexts": {
            "tahoe_solid": _audit_promiscuity_context(tahoe_index),
            "k562_aligned": _audit_promiscuity_context(k562_index),
        },
    }

    # 4. Short-signature conservative tau attenuation audit.
    short_sig_audit = {
        "configs": [
            {"label": lbl, "l_up": lu, "l_down": ld}
            for lbl, lu, ld in SHORT_SIGNATURE_CONFIGS
        ],
        "contexts": {
            "tahoe_solid": _audit_short_signature_attenuation_context(tahoe_index, seed=2026),
            "k562_aligned": _audit_short_signature_attenuation_context(k562_index, seed=2027),
        },
    }

    return {
        "calibration": "s3a_defaults_and_guardrails_audit",
        "provisional_s3a_constants": {
            "DEFAULT_RANK_METRIC": DEFAULT_RANK_METRIC,
            "DEFAULT_TOP_N": int(DEFAULT_TOP_N),
            "STRESS_ALERT_Z": float(STRESS_ALERT_Z),
            "STRESS_HIGH_Z": float(STRESS_HIGH_Z),
            "PROMISCUITY_ALERT_THRESHOLD": float(PROMISCUITY_ALERT_THRESHOLD),
        },
        "elapsed_seconds": _safe_float(time.perf_counter() - t0),
        "stage1_polarity_nnz_and_undersized_rates": nnz_stats,
        "joint_metric_and_top_n_comparison": joint_table,
        "szalai_toxicity_threshold_audit": szalai_audit,
        "promiscuity_threshold_audit": promiscuity_audit,
        "short_signature_tau_attenuation": short_sig_audit,
    }


# ---------------------------------------------------------------------------
# Provenance & Consolidation (`benchmarks/results_v0.1.json`)
# ---------------------------------------------------------------------------


def _portable_path_str(path: Path | None) -> str | None:
    """Serialize a filesystem path without leaking local usernames or OS separators."""
    if path is None:
        return None
    try:
        resolved = path.resolve()
    except OSError:
        return path.as_posix()
    try:
        rel_cwd = resolved.relative_to(Path.cwd().resolve())
        return rel_cwd.as_posix()
    except ValueError:
        pass
    try:
        rel_home = resolved.relative_to(Path.home().resolve())
        return f"~/{rel_home.as_posix()}"
    except ValueError:
        pass
    return path.as_posix()


def build_provenance_block(
    indices_root: Path,
    index_version: str,
    tahoe_index: ContextIndex | None,
    k562_index: ContextIndex | None,
    controls_path: Path | None,
    latency_path: Path | None,
    quant_summary_path: Path | None,
    *,
    s3c_summary_path: Path | None = None,
    s3c_fixture_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble full reproducible provenance block for benchmark JSON outputs."""
    contexts_prov: dict[str, Any] = {}
    for ctx_name, idx in (("tahoe_solid", tahoe_index), ("k562_aligned", k562_index)):
        if idx is None:
            continue
        manifest_file = idx.context_dir / "manifest.json"
        m_sha = sha256_file(manifest_file) if manifest_file.is_file() else None
        pinned = PINNED_MANIFEST_SHA256.get(index_version, {}).get(ctx_name)
        manifest = idx.manifest
        contexts_prov[ctx_name] = {
            "context_id": idx.context_id,
            "cell_lineage": manifest.get("cell_lineage"),
            "manifest_sha256": m_sha,
            "pinned_manifest_sha256_match": (
                bool(m_sha == pinned) if (m_sha is not None and pinned is not None) else None
            ),
            "artifact_sha256_map": dict(manifest.get("sha256_map", {})),
            "n_perturbations": idx.n_perturbations,
            "n_drugs": idx.n_drugs,
            "n_crispr": idx.n_crispr,
            "n_genes": idx.n_genes,
            "decoders_used": list(manifest.get("decoders_used", [])),
            "concentration_um": manifest.get("concentration_um"),
            "n_repeats": manifest.get("n_repeats"),
            "control_cell_indices": list(manifest.get("control_cell_indices", [])),
            "serving_engine": manifest.get("serving_engine"),
            "quantization": manifest.get("quantization"),
        }

    ref_manifest = (
        tahoe_index.manifest
        if tahoe_index is not None
        else (k562_index.manifest if k562_index is not None else {})
    )
    return {
        "model_id": str(ref_manifest.get("model_id", MODEL_ID)),
        "model_revision": str(ref_manifest.get("model_revision", MODEL_REVISION)),
        "index_version": index_version,
        "indices_root": _portable_path_str(indices_root),
        "concentration_um": float(ref_manifest.get("concentration_um", 0.5)),
        "n_repeats_index": int(ref_manifest.get("n_repeats", 5)),
        "serving_engine": str(ref_manifest.get("serving_engine", "vllm==0.34.0")),
        "quantization_index": str(ref_manifest.get("quantization", "bf16")),
        "contexts": contexts_prov,
        "controls_sample_path": _portable_path_str(controls_path),
        "controls_sample_sha256": (
            sha256_file(controls_path)
            if controls_path is not None and controls_path.is_file()
            else None
        ),
        "s3a_latency_summary_path": (
            _portable_path_str(latency_path)
            if latency_path is not None and latency_path.is_file()
            else None
        ),
        "gate5_quantization_summary_path": (
            _portable_path_str(quant_summary_path)
            if quant_summary_path is not None and quant_summary_path.is_file()
            else None
        ),
        "s3c_external_summary_path": (
            _portable_path_str(s3c_summary_path)
            if s3c_summary_path is not None and s3c_summary_path.is_file()
            else None
        ),
        "s3c_mode_b_cohorts_fixture_path": (
            _portable_path_str(s3c_fixture_path)
            if s3c_fixture_path is not None and s3c_fixture_path.is_file()
            else None
        ),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pyarrow_version": pa.__version__,
        "platform": platform.platform(),
        "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
    }


def build_limitations_block() -> list[dict[str, str]]:
    """Canonical scientific limitations documented in ``SCIENTIFIC_METHODOLOGY.md`` §5.1."""
    return [
        {
            "id": "biological_signal_ceiling_49pct",
            "summary": (
                "google/cellgemma-e4b recovers ~49% of achievable biological perturbation "
                "signal across 32 held-out partitions (~51% variance uncaptured in silico). "
                "All PhenoCel rankings are Research-Use-Only preclinical hypotheses requiring "
                "wet-lab experimental validation."
            ),
        },
        {
            "id": "ood_perturbation_and_mechanism_attenuation",
            "summary": (
                "Official Tahoe Pearson delta drops from 0.76±0.01 (Unseen Pert./Cell) to "
                "0.56±0.02 (Unseen Perturbation) and 0.56±0.01 (Unseen Mechanism); K562 "
                "CRISPRi (Nadig/Replogle) Pearson delta is 0.45±0.02."
            ),
        },
        {
            "id": "monoculture_context_and_no_pk_adme",
            "summary": (
                "Simulated profiles represent monoculture tumor cell lines (tahoe_solid and "
                "k562_aligned) without immune microenvironment, clonal heterogeneity, "
                "pharmacokinetics/ADME, or direct binding affinities (Kd/IC50)."
            ),
        },
        {
            "id": "low_basal_gene_non_negativity_floor",
            "summary": (
                "Genes with zero basal expression across indexed control cells (e.g., GPNMB "
                "in tahoe control cells [0..4], overall mean=0.00131; EGFR=0.000 in k562) "
                "cannot yield negative Stage 2 LFCs under ExpressionDecoder's non-negativity "
                "soft-clamp, causing Mode C direction='down' with strict_sign=True to return 0."
            ),
        },
        {
            "id": "mixed_modality_background_k562_aligned",
            "summary": (
                "In k562_aligned, the all-vs-all empirical null combines 2,763 drugs and 428 "
                "CRISPRi perturbations (promiscuity Pearson vs drugs-only = 0.9912; mean "
                "|delta_tau| in tail>=90 = 1.38)."
            ),
        },
    ]


def consolidate_benchmark_results(
    *,
    cpu_payload: Mapping[str, Any],
    quant_summary: Mapping[str, Any] | None,
    s3c_summary: Mapping[str, Any] | None = None,
    provenance_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Consolidate CPU benchmarks (B1, B2, calibration), Gate 5 JSON, and optional S3C summary."""
    prov = dict(provenance_override or cpu_payload.get("provenance", {}))
    if s3c_summary is not None:
        s3c_prov = s3c_summary.get("provenance")
        if isinstance(s3c_prov, Mapping):
            fixture_ref = s3c_prov.get("mode_b_cohorts_fixture_path")
            if isinstance(fixture_ref, str) and not prov.get("s3c_mode_b_cohorts_fixture_path"):
                prov["s3c_mode_b_cohorts_fixture_path"] = fixture_ref

    out: dict[str, Any] = {
        "schema_version": "phenocel_benchmarks_v0.1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "index_version": str(prov.get("index_version", DEFAULT_INDEX_VERSION)),
        "provenance": prov,
        "limitations": build_limitations_block(),
    }
    if "benchmark1_moa_self_retrieval" in cpu_payload:
        b1_block = dict(cpu_payload["benchmark1_moa_self_retrieval"])
        if s3c_summary is not None and "block1_apriori_biological_stratification" in s3c_summary:
            b1_block["apriori_biological_stratification"] = s3c_summary[
                "block1_apriori_biological_stratification"
            ]
        out["benchmark1_moa_self_retrieval"] = b1_block
    if "benchmark2_positive_controls" in cpu_payload:
        b2_block = dict(cpu_payload["benchmark2_positive_controls"])
        if s3c_summary is not None and "block2_mode_a_sigcom_lincs" in s3c_summary:
            b2_block["external_comparison_sigcom_lincs"] = s3c_summary[
                "block2_mode_a_sigcom_lincs"
            ]
        out["benchmark2_positive_controls"] = b2_block
    if "calibration_s3a_defaults_and_guardrails" in cpu_payload:
        out["calibration_s3a_defaults_and_guardrails"] = cpu_payload[
            "calibration_s3a_defaults_and_guardrails"
        ]
    if quant_summary is not None:
        out["benchmark3_quantization"] = dict(quant_summary)
    elif "benchmark3_quantization" in cpu_payload:
        out["benchmark3_quantization"] = cpu_payload["benchmark3_quantization"]
    else:
        out["benchmark3_quantization"] = {
            "status": "pending",
            "note": (
                "Gate 5 quantization benchmark not yet supplied; pass "
                "--quant-summary benchmarks/s3b_gate5_quantization.json to consolidate."
            ),
        }
    if s3c_summary is not None and "block3_mode_b_disease_reversal" in s3c_summary:
        out["benchmark4_mode_b_disease_reversal"] = s3c_summary["block3_mode_b_disease_reversal"]
    elif "benchmark4_mode_b_disease_reversal" in cpu_payload:
        out["benchmark4_mode_b_disease_reversal"] = cpu_payload[
            "benchmark4_mode_b_disease_reversal"
        ]
    if "runtime_seconds" in cpu_payload:
        out["runtime_seconds"] = cpu_payload["runtime_seconds"]
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_only_sections(raw: str) -> set[str]:
    """Parse and validate ``--only`` comma-separated stage selector."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "all":
        return {"benchmark1", "benchmark2", "calibration", "consolidate"}
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    invalid = [p for p in parts if p not in VALID_ONLY_SECTIONS]
    if invalid:
        raise ValueError(
            f"Unsupported --only sections {invalid!r}; valid options are "
            f"'all' or subset of {sorted(VALID_ONLY_SECTIONS)}"
        )
    return set(parts)


def resolve_controls_path(explicit: Path | None) -> Path | None:
    """Resolve ``controls_sample.json`` path from explicit arg or HF snapshot default."""
    if explicit is not None:
        return explicit.expanduser()
    if DEFAULT_CONTROLS_SNAPSHOT.is_file():
        return DEFAULT_CONTROLS_SNAPSHOT
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run PhenoCel v0.1 scientific benchmarks (Benchmarks 1 & 2, S3A calibration, "
            "and Gate 5 consolidation) in 100% Zero-GPU CPU mode."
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
        help="Index release version subdirectory (default: v0.1).",
    )
    parser.add_argument(
        "--controls-path",
        type=Path,
        default=None,
        help="Optional path to official controls_sample.json (auto-discovers HF snapshot).",
    )
    parser.add_argument(
        "--quant-summary",
        type=Path,
        default=None,
        help="Optional path to Gate 5 quantization summary JSON for consolidation.",
    )
    parser.add_argument(
        "--s3c-summary",
        type=Path,
        default=None,
        help="Optional path to S3C external benchmarks summary JSON for consolidation.",
    )
    parser.add_argument(
        "--cpu-partial",
        type=Path,
        default=None,
        help="Optional precomputed CPU partial JSON used by --only consolidate.",
    )
    parser.add_argument(
        "--latency-summary",
        type=Path,
        default=DEFAULT_LATENCY_SUMMARY,
        help="Optional path to S3A latency JSON (default: benchmarks/s3a_scoring_latency.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output JSON path (default: .cache/s3b/<ver>/benchmarks_cpu_partial.json for "
            "partial runs, benchmarks/results_<ver>.json for full/consolidate runs)."
        ),
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset of benchmark1,benchmark2,calibration,consolidate or 'all'.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    sections = parse_only_sections(args.only)

    is_consolidate_run = "consolidate" in sections
    output_path: Path = (
        args.output
        if args.output is not None
        else (
            Path(f"benchmarks/results_{args.index_version}.json")
            if is_consolidate_run
            else Path(f".cache/s3b/{args.index_version}/benchmarks_cpu_partial.json")
        )
    )

    controls_path = resolve_controls_path(args.controls_path)
    latency_path: Path | None = (
        args.latency_summary
        if args.latency_summary is not None and args.latency_summary.is_file()
        else None
    )
    latency_data: dict[str, Any] | None = (
        json.loads(latency_path.read_text(encoding="utf-8")) if latency_path is not None else None
    )
    quant_data: dict[str, Any] | None = (
        json.loads(args.quant_summary.read_text(encoding="utf-8"))
        if args.quant_summary is not None and args.quant_summary.is_file()
        else None
    )
    if args.quant_summary is not None and not args.quant_summary.is_file():
        raise FileNotFoundError(f"--quant-summary file not found: {args.quant_summary}")

    if args.s3c_summary is not None and not args.s3c_summary.is_file():
        raise FileNotFoundError(f"--s3c-summary file not found: {args.s3c_summary}")
    s3c_data: dict[str, Any] | None = (
        json.loads(args.s3c_summary.read_text(encoding="utf-8"))
        if args.s3c_summary is not None
        else None
    )
    s3c_fixture_path: Path | None = None
    if s3c_data is not None:
        raw_fixture = s3c_data.get("provenance", {}).get("mode_b_cohorts_fixture_path")
        if isinstance(raw_fixture, str) and raw_fixture.strip():
            cand_fixture = Path(raw_fixture)
            if cand_fixture.is_file():
                s3c_fixture_path = cand_fixture

    # Pure consolidation from existing CPU partial JSON without re-running CPU benchmarks.
    if sections == {"consolidate"}:
        partial_path = (
            args.cpu_partial
            if args.cpu_partial is not None
            else Path(f".cache/s3b/{args.index_version}/benchmarks_cpu_partial.json")
        )
        if not partial_path.is_file():
            raise FileNotFoundError(
                f"Cannot run --only consolidate: CPU partial JSON not found at {partial_path}"
            )
        cpu_partial = json.loads(partial_path.read_text(encoding="utf-8"))
        prov_override: dict[str, Any] | None = None
        reg = IndexRegistry(root=args.indices_root, version=args.index_version, offline=True)
        if reg.is_local_complete("tahoe_solid") and reg.is_local_complete("k562_aligned"):
            with (
                ContextIndex.load("tahoe_solid", registry=reg) as tahoe_idx,
                ContextIndex.load("k562_aligned", registry=reg) as k562_idx,
            ):
                prov_override = build_provenance_block(
                    args.indices_root,
                    args.index_version,
                    tahoe_idx,
                    k562_idx,
                    controls_path,
                    latency_path,
                    args.quant_summary,
                    s3c_summary_path=args.s3c_summary,
                    s3c_fixture_path=s3c_fixture_path,
                )
        elif args.quant_summary is not None or args.s3c_summary is not None:
            prov_override = dict(cpu_partial.get("provenance", {}))
            if args.quant_summary is not None:
                prov_override["gate5_quantization_summary_path"] = _portable_path_str(
                    args.quant_summary
                )
            if args.s3c_summary is not None:
                prov_override["s3c_external_summary_path"] = _portable_path_str(args.s3c_summary)
            if s3c_fixture_path is not None:
                prov_override["s3c_mode_b_cohorts_fixture_path"] = _portable_path_str(
                    s3c_fixture_path
                )

        consolidated = consolidate_benchmark_results(
            cpu_payload=cpu_partial,
            quant_summary=quant_data,
            s3c_summary=s3c_data,
            provenance_override=prov_override,
        )
        write_json_strict(output_path, consolidated)
        print(f"Consolidated benchmark results written to {output_path}")
        return 0

    t_total = time.perf_counter()
    reg = IndexRegistry(root=args.indices_root, version=args.index_version, offline=True)
    with (
        ContextIndex.load("tahoe_solid", registry=reg) as tahoe_idx,
        ContextIndex.load("k562_aligned", registry=reg) as k562_idx,
    ):
        prov = build_provenance_block(
            args.indices_root,
            args.index_version,
            tahoe_idx,
            k562_idx,
            controls_path,
            latency_path,
            args.quant_summary,
            s3c_summary_path=args.s3c_summary,
            s3c_fixture_path=s3c_fixture_path,
        )

        payload: dict[str, Any] = {
            "schema_version": "phenocel_benchmarks_v0.1",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "index_version": args.index_version,
            "sections_executed": sorted(sections),
            "provenance": prov,
            "limitations": build_limitations_block(),
        }
        runtimes: dict[str, float] = {}

        b1_res: dict[str, Any] | None = None
        if "benchmark1" in sections:
            print("[1/3] Running Benchmark 1 (MoA Self-Retrieval)...", flush=True)
            b1_res = run_benchmark1(tahoe_idx, k562_idx)
            payload["benchmark1_moa_self_retrieval"] = b1_res
            runtimes["benchmark1_s"] = float(b1_res["elapsed_seconds"])
            print(f"      Benchmark 1 done in {runtimes['benchmark1_s']:.2f} s", flush=True)

        b2_res: dict[str, Any] | None = None
        if "benchmark2" in sections:
            print("[2/3] Running Benchmark 2 (Positive Controls + Smokes)...", flush=True)
            b2_res = run_benchmark2(tahoe_idx, k562_idx, controls_path)
            payload["benchmark2_positive_controls"] = b2_res
            runtimes["benchmark2_s"] = float(b2_res["elapsed_seconds"])
            print(f"      Benchmark 2 done in {runtimes['benchmark2_s']:.2f} s", flush=True)

        if "calibration" in sections:
            print("[3/3] Running Section 3 (Empirical Calibration & Guardrails)...", flush=True)
            cal_res = run_calibration(tahoe_idx, k562_idx, b1_res, b2_res, latency_data)
            payload["calibration_s3a_defaults_and_guardrails"] = cal_res
            runtimes["calibration_s"] = float(cal_res["elapsed_seconds"])
            print(f"      Calibration done in {runtimes['calibration_s']:.2f} s", flush=True)

        runtimes["total_s"] = _safe_float(time.perf_counter() - t_total)
        payload["runtime_seconds"] = runtimes

        if is_consolidate_run or quant_data is not None or s3c_data is not None:
            payload = consolidate_benchmark_results(
                cpu_payload=payload,
                quant_summary=quant_data,
                s3c_summary=s3c_data,
                provenance_override=prov,
            )

        write_json_strict(output_path, payload)
        print(
            f"Benchmark results written to {output_path} (total {runtimes['total_s']:.2f} s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
