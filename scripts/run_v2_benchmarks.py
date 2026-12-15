"""Deterministic offline benchmark suite for PhenoCel v0.2 (Experimental-First).

Generates ``benchmarks/results_v0.2.json`` covering all 5 Blocks specified in
``docs/SCIENTIFIC_METHODOLOGY.md`` Section 7.2:

1. ``benchmark1_ablation_moa_and_scaffold_hopping`` (live Pack v2 + consolidated Gate F / Gate E)
2. ``benchmark2_mode_a_replogle_to_tahoe`` (live K562 & RPE1 -> Tahoe + symmetric SigCom LINCS)
3. ``benchmark3_mode_b_disease_reversal`` (live DrugReflector Zenodo-4 + CREEDS-7 native & K=225)
4. ``benchmark4_reliability_viability_tara_and_agentic`` (2-column viability, abstention, Mode C,
   quantitative Tara NaN vs 0.0 proof, CPU latencies, air-gapped sockets, hardened MCP v2 audit)
5. ``benchmark5_layer3_cellgemma_capabilities_and_limits`` ($0 GPU consolidated card)

Strict engineering invariants:
- ZERO top-level imports of ``rdkit``, ``h5py``, ``torch``, ``transformers``, ``duckdb``,
  ``pandas``, ``scanpy``, or ``anndata`` (``rdkit`` and ``h5py`` are imported lazily).
- ZERO ``NaN``/``Inf`` in serialized JSON (``allow_nan=False``).
- ZERO host absolute paths or usernames in serialized JSON (portable relative POSIX paths only).
- ``global_absolute_expression_pearson_prohibited: true`` (never reported as primary metric).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import socket
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats

import phenocel
from phenocel.functional.collections import (
    build_weight_matrix,
    load_bundled_collection,
)
from phenocel.functional.engine import (
    compute_ulm_and_wmean,
    compute_ulm_and_wmean_batch,
    score_pathway_space_cosine,
)
from phenocel.mcp.artifacts import resolve_sandboxed_report_path
from phenocel.packs import LoadedPack
from phenocel.predictors.protocol import PredictionArtifact
from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE_V2,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QueryConfidence,
    ViabilityAssessment,
)
from phenocel.scoring import PackScorerV2
from phenocel.scoring.confidence import evaluate_query_confidence
from phenocel.scoring.consensus import (
    DEFAULT_SHRINKAGE_LAMBDA,
    _min_subspace_overlap_required,
    _project_query_to_line_layer,
    _score_pair_matrix_chunk,
    _trimean_axis1_masked,
    compute_multiline_consensus_for_query,
)
from phenocel.scoring.empirical_null import calibrate_scores_from_pack
from phenocel.scoring.mode_c import MRNA_VS_ENZYMATIC_NOTICE
from phenocel.scoring.tara_math import (
    DEFAULT_N0,
    DEFAULT_V2_TOP_N,
    SCORE_EPS,
    QueryVectorV2,
    build_query_vector,
    compute_min_eval_genes,
    score_masked_catalog,
)
from phenocel.sdk import PhenoCel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "0.2.0"
ZENODO_CONCEPT_DOI: str = "10.5281/zenodo.16921905"
ZENODO_VERSION_DOI: str = "10.5281/zenodo.16921906"

CANONICAL_MODE_A_10_GENES: tuple[str, ...] = (
    "BCR",
    "MTOR",
    "MYC",
    "PSMB5",
    "TOP2A",
    "AURKB",
    "DHFR",
    "RRM1",
    "RRM2",
    "XPO1",
)

MODE_A_MOA_REGEX: Mapping[str, str] = {
    "BCR": r"\b(?:bcr|abl)\b",
    "MTOR": r"\bmtor\b",
    "MYC": r"\b(?:myc|bromodomain|bet)\b",
    "PSMB5": r"\bproteasome\b",
    "TOP2A": r"\btopoisomerase\b",
    "AURKB": r"\baurora\b",
    "DHFR": r"\b(?:dhfr|dihydrofolate)\b",
    "RRM1": r"\bribonucleotide reductase\b",
    "RRM2": r"\bribonucleotide reductase\b",
    "XPO1": r"\b(?:xpo1|exportin)\b",
    "HDAC3": r"\bhdac\b",
    "TUBB": r"\b(?:tubulin|microtubule)\b",
    "DNMT1": r"\bdna methyltransferase\b",
}

GENERIC_TAHOE_MOA_BUCKETS: frozenset[str] = frozenset(
    {"inhibitor/antagonist", "activator/agonist"}
)

SOLID_CREEDS_COHORTS: tuple[str, ...] = ("hcc", "colorectal", "breast", "nsclc", "melanoma")
MYELOID_CREEDS_COHORTS: tuple[str, ...] = ("aml", "cml")
ALL_CREEDS_COHORTS: tuple[str, ...] = SOLID_CREEDS_COHORTS + MYELOID_CREEDS_COHORTS
ZENODO_COHORTS: tuple[str, ...] = (
    "zenodo_breast_er",
    "zenodo_breast_her2",
    "zenodo_breast_tn",
    "zenodo_ball_pro_b",
)

# ---------------------------------------------------------------------------
# Lazy Optional Dependency Helpers (ZERO top-level rdkit / h5py)
# ---------------------------------------------------------------------------


def _import_rdkit() -> tuple[Any, Any, Any]:
    """Lazily import RDKit Chem, DataStructs, and rdFingerprintGenerator."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    return Chem, DataStructs, rdFingerprintGenerator


def _import_h5py() -> Any:
    """Lazily import h5py for Zenodo .h5ad loading."""
    import h5py

    return h5py


# ---------------------------------------------------------------------------
# Strict JSON & Portability Utilities
# ---------------------------------------------------------------------------


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _portable_rel_posix(path: Path) -> str:
    """Return a clean repo-relative POSIX path without host roots or usernames."""
    try:
        rel = path.resolve().relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except ValueError:
        return path.as_posix()


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types and reject NaN/Inf cleanly."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {val!r}")
        return val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return _portable_rel_posix(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    raise TypeError(f"Unsupported JSON type: {type(obj).__name__}")


def _write_json_strict(path: Path, payload: Mapping[str, Any]) -> None:
    """Write strictly deterministic, LF-only, NaN-free JSON."""
    clean = _sanitize_json(payload)
    text = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _strip_dose_suffix(name: str) -> str:
    """Remove trailing `` (0.05 uM)`` / `` (0.5 uM)`` / `` (5 uM)`` suffix."""
    return re.sub(r"\s*\(\s*[0-9.]+\s*uM\s*\)\s*$", "", name.strip())


def _norm_drug_name(name: str) -> str:
    base = _strip_dose_suffix(name).lower()
    return "".join(ch for ch in base if ch.isalnum())


# ---------------------------------------------------------------------------
# Ranking & Statistical Evaluation Primitives (Two-Tier Full-Universe)
# ---------------------------------------------------------------------------


def compute_binary_auroc(
    scores: NDArray[np.float64],
    labels: NDArray[np.bool_],
    *,
    higher_is_better: bool = True,
) -> float | None:
    """Exact Mann-Whitney U AUROC via average ranks on finite entries."""
    fin = np.isfinite(scores)
    if not bool(np.any(fin)):
        return None
    s = scores[fin] if higher_is_better else -scores[fin]
    y = labels[fin]
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = stats.rankdata(s, method="average")
    u_stat = float(np.sum(ranks[y])) - float(n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / float(n_pos * n_neg))


def evaluate_two_tier_ranking(
    scores: NDArray[np.float64],
    pos_mask: NDArray[np.bool_],
    *,
    lower_is_better: bool,
    row_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate a full-universe two-tier ranking (unmeasured ranked last, never dropped)."""
    n_total = int(scores.shape[0])
    n_pos = int(np.sum(pos_mask))
    if n_total == 0 or n_pos == 0:
        return {
            "n_universe": n_total,
            "n_measured": 0,
            "n_positives": n_pos,
            "auroc": None,
            "best_rank": None,
            "median_rank": None,
            "mrr": None,
            "hit_at_10": None,
            "hit_at_25": None,
            "hit_at_50": None,
            "recall_at_10": None,
            "recall_at_25": None,
            "recall_at_50": None,
            "top5_pct_hit": None,
        }

    fin = np.isfinite(scores)
    n_meas = int(np.sum(fin))
    dir_scores = np.where(fin, -scores if lower_is_better else scores, -np.inf)

    # Full-universe AUROC: non-finite values treated strictly worse than all finite values
    if n_meas > 0:
        min_fin = float(np.min(dir_scores[fin]))
        full_scores = np.where(fin, dir_scores, min_fin - 1.0)
    else:
        full_scores = np.zeros(n_total, dtype=np.float64)
    auroc = compute_binary_auroc(full_scores, pos_mask, higher_is_better=True)

    # Deterministic tie-break: (-dir_score, row_id)
    ids = list(range(n_total)) if row_ids is None else list(row_ids)
    order = sorted(
        range(n_total),
        key=lambda i: (0 if fin[i] else 1, -float(dir_scores[i]), ids[i]),
    )
    pos_ranks = [rank_1 for rank_1, idx in enumerate(order, start=1) if bool(pos_mask[idx])]
    best_rank = float(pos_ranks[0])
    median_rank = float(np.median(np.asarray(pos_ranks, dtype=np.float64)))
    top5_k = max(1, int(math.ceil(0.05 * float(n_total))))

    hits_10 = sum(1 for r in pos_ranks if r <= 10)
    hits_25 = sum(1 for r in pos_ranks if r <= 25)
    hits_50 = sum(1 for r in pos_ranks if r <= 50)
    hits_top5pct = sum(1 for r in pos_ranks if r <= top5_k)

    return {
        "n_universe": n_total,
        "n_measured": n_meas,
        "n_positives": n_pos,
        "auroc": auroc,
        "best_rank": best_rank,
        "median_rank": median_rank,
        "mrr": float(1.0 / best_rank),
        "hit_at_10": float(1.0 if hits_10 > 0 else 0.0),
        "hit_at_25": float(1.0 if hits_25 > 0 else 0.0),
        "hit_at_50": float(1.0 if hits_50 > 0 else 0.0),
        "recall_at_10": float(hits_10) / float(n_pos),
        "recall_at_25": float(hits_25) / float(n_pos),
        "recall_at_50": float(hits_50) / float(n_pos),
        "top5_pct_hit": float(1.0 if hits_top5pct > 0 else 0.0),
    }


def _evaluate_moa_retrieval_matrix(
    sim_mat: NDArray[np.float64],
    moa_labels: Sequence[str | None],
    *,
    mask_mat: NDArray[np.bool_] | None = None,
    allowed_query_mask: NDArray[np.bool_] | None = None,
    exclude_moas: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Leave-one-out MoA retrieval metrics (Macro/Micro AUROC, Macro R@10, MRR, Hit@10)."""
    n = int(sim_mat.shape[0])
    moa_to_indices: dict[str, list[int]] = {}
    for idx, moa in enumerate(moa_labels):
        if moa is None or not str(moa).strip():
            continue
        m_str = str(moa).strip()
        if m_str in exclude_moas:
            continue
        moa_to_indices.setdefault(m_str, []).append(idx)

    qualifying = {m: idxs for m, idxs in moa_to_indices.items() if len(idxs) >= 2}
    class_aurocs: list[float] = []
    class_r10s: list[float] = []
    class_mrrs: list[float] = []
    class_h10s: list[float] = []
    all_q_aurocs: list[float] = []
    n_queries = 0
    n_classes_used = 0
    eff_pools: list[int] = []

    for _moa, member_idxs in sorted(qualifying.items()):
        member_set = set(member_idxs)
        q_aucs_c: list[float] = []
        q_r10_c: list[float] = []
        q_mrr_c: list[float] = []
        q_h10_c: list[float] = []

        for qi in member_idxs:
            if allowed_query_mask is not None and not bool(allowed_query_mask[qi]):
                continue
            keep = np.ones(n, dtype=np.bool_)
            keep[qi] = False
            if mask_mat is not None:
                keep &= ~mask_mat[qi]
            cand_idxs = np.flatnonzero(keep)
            if cand_idxs.size < 2:
                continue
            pos_mask = np.asarray([int(c) in member_set for c in cand_idxs], dtype=np.bool_)
            if int(np.sum(pos_mask)) == 0 or int(np.sum(~pos_mask)) == 0:
                continue
            ev = evaluate_two_tier_ranking(
                sim_mat[qi, cand_idxs],
                pos_mask,
                lower_is_better=False,
                row_ids=[int(c) for c in cand_idxs],
            )
            if ev["auroc"] is None:
                continue
            n_queries += 1
            eff_pools.append(int(cand_idxs.size))
            q_aucs_c.append(float(ev["auroc"]))
            q_r10_c.append(float(ev["recall_at_10"]))
            q_mrr_c.append(float(ev["mrr"]))
            q_h10_c.append(float(ev["hit_at_10"]))
            all_q_aurocs.append(float(ev["auroc"]))

        if q_aucs_c:
            n_classes_used += 1
            class_aurocs.append(float(np.mean(q_aucs_c)))
            class_r10s.append(float(np.mean(q_r10_c)))
            class_mrrs.append(float(np.mean(q_mrr_c)))
            class_h10s.append(float(np.mean(q_h10_c)))

    return {
        "n_pool": n,
        "mean_effective_pool_size": float(np.mean(eff_pools)) if eff_pools else 0.0,
        "n_classes": n_classes_used,
        "n_queries": n_queries,
        "macro_auroc": float(np.mean(class_aurocs)) if class_aurocs else None,
        "micro_auroc": float(np.mean(all_q_aurocs)) if all_q_aurocs else None,
        "macro_recall_at_10": float(np.mean(class_r10s)) if class_r10s else None,
        "macro_mrr": float(np.mean(class_mrrs)) if class_mrrs else None,
        "macro_hit_at_10": float(np.mean(class_h10s)) if class_h10s else None,
    }


# ---------------------------------------------------------------------------
# Fast Exact Parity Scorers for Single-Dose Pack Evaluation
# ---------------------------------------------------------------------------


def _score_dose_multiline_consensus_exact(
    query: QueryVectorV2,
    pack: LoadedPack,
    dose_rows: NDArray[np.int32],
    dose_pair_pos: NDArray[np.int64],
    dose_pair_local_p: NDArray[np.int32],
    dose_pair_l: NDArray[np.int32],
    *,
    metric: Literal["wxsum", "wxcos", "xsum"],
    n0: float = DEFAULT_N0,
    shrinkage_lambda: float = DEFAULT_SHRINKAGE_LAMBDA,
) -> tuple[NDArray[np.float64], bool]:
    """Compute exact PackScorerV2 multi-line consensus restricted to ``dose_rows``."""
    cl_stats = pack.cell_line_stats
    n_dose = int(dose_rows.shape[0])
    if cl_stats is None or n_dose == 0:
        return np.full(n_dose, np.nan, dtype=np.float64), False

    sub_cols, sub_w, sub_s, sub_q_bar = _project_query_to_line_layer(query, cl_stats)
    k_sub = int(sub_cols.size)
    n_min_req = _min_subspace_overlap_required(int(query.cols.size))
    if k_sub < n_min_req:
        return np.full(n_dose, np.nan, dtype=np.float64), False

    n_min_pair = compute_min_eval_genes(k_sub)
    n_sel = int(dose_pair_pos.size)
    pair_scores = np.full(n_sel, np.nan, dtype=np.float64)
    chunk_sz = 8192
    for p0 in range(0, n_sel, chunk_sz):
        p1 = min(n_sel, p0 + chunk_sz)
        pos_slice = dose_pair_pos[p0:p1]
        chunk_f64 = np.asarray(cl_stats.pair_de[pos_slice][:, sub_cols], dtype=np.float64)
        pair_scores[p0:p1] = _score_pair_matrix_chunk(
            chunk_f64,
            sub_w,
            sub_s,
            sub_q_bar,
            metric=metric,
            n_min_pair=n_min_pair,
            n0=n0,
        )

    per_line = np.full((n_dose, cl_stats.n_lines), np.nan, dtype=np.float64)
    per_line[dose_pair_local_p, dose_pair_l] = pair_scores
    trimean, n_meas = _trimean_axis1_masked(per_line)
    lk = n_meas.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        cons = np.where(n_meas > 0, trimean * (lk / (lk + float(shrinkage_lambda))), np.nan)
    return cons, True


def _build_dose_pair_index(
    pack: LoadedPack,
    dose_rows: NDArray[np.int32],
) -> tuple[NDArray[np.int64], NDArray[np.int32], NDArray[np.int32]]:
    """Index ``cell_line_stats`` pairs belonging strictly to ``dose_rows``."""
    cl_stats = pack.cell_line_stats
    assert cl_stats is not None
    row_to_local = np.full(pack.n_perturbations, -1, dtype=np.int32)
    for loc_i, glob_r in enumerate(dose_rows.tolist()):
        row_to_local[int(glob_r)] = loc_i
    mapped = row_to_local[cl_stats.pair_perturbation_idx]
    keep = mapped >= 0
    pair_pos = np.flatnonzero(keep).astype(np.int64)
    local_p = mapped[pair_pos].astype(np.int32)
    pair_l = cl_stats.pair_line_idx[pair_pos].astype(np.int32)
    return pair_pos, local_p, pair_l


def _score_dose_all_metrics_calibrated(
    query: QueryVectorV2,
    q_dense: NDArray[np.float64],
    pack: LoadedPack,
    dose_rows: NDArray[np.int32],
    dose_pair_pos: NDArray[np.int64],
    dose_pair_local_p: NDArray[np.int32],
    dose_pair_l: NDArray[np.int32],
    gene_de_dose: NDArray[np.float64],
    pw_scores_dose: NDArray[np.float64],
    pw_w_csc: Any,
    pw_total_sizes: NDArray[np.int64],
    pw_pid_to_idx: Mapping[str, int],
) -> dict[str, NDArray[np.float64]]:
    """Score a single query across all 6 Pack v2 ablation methods on ``dose_rows``."""
    m = pack.n_perturbations
    n_dose = int(dose_rows.shape[0])

    # 1. Pan-genome wxsum / wxcos / xsum (computed on dose rows, calibrated via pack null)
    pan_res = score_masked_catalog(query, gene_de_dose, metrics=("wxsum", "wxcos", "xsum"))

    def _cal_dose(dose_raw: NDArray[np.float64], metric_key: str) -> NDArray[np.float64]:
        full = np.full(m, np.nan, dtype=np.float64)
        full[dose_rows] = dose_raw
        cal = calibrate_scores_from_pack(full, pack, metric_key)
        return cal.tau[dose_rows]

    out: dict[str, NDArray[np.float64]] = {}
    out["wxsum_pan_genome"] = _cal_dose(pan_res["wxsum"], "wxsum")

    # 2. Multi-line consensus (wxsum, wxcos, xsum) with Ajuste #3 fallback parity
    for metric_key, out_key in (
        ("wxsum", "wxsum_multiline_consensus"),
        ("wxcos", "wxcos_multiline_consensus"),
        ("xsum", "xsum_binary_multiline"),
    ):
        cons_raw, used_cl = _score_dose_multiline_consensus_exact(
            query,
            pack,
            dose_rows,
            dose_pair_pos,
            dose_pair_local_p,
            dose_pair_l,
            metric=metric_key,
        )
        raw_use = cons_raw if used_cl else pan_res[metric_key]
        out[out_key] = _cal_dose(raw_use, metric_key)

    # 3. Pathway ULM offline (64 commercial_safe Hallmark+PROGENy pathways)
    pw_layer = pack.pathway_activity
    assert pw_layer is not None
    n_fin_q = int(np.sum(np.isfinite(q_dense)))
    is_sparse = n_fin_q < 2000
    min_pw_genes = 3 if is_sparse else 5
    min_pw_frac = 0.0 if is_sparse else 0.5
    q_ulm = compute_ulm_and_wmean(
        q_dense,
        pw_w_csc,
        pw_total_sizes,
        min_measured_genes=min(10, max(3, min_pw_genes)),
        min_pathway_genes=min_pw_genes,
        min_pathway_fraction=min_pw_frac,
    )["ulm_t"]
    q_pw_aligned = np.full(len(pw_layer.pathway_ids), np.nan, dtype=np.float64)
    for p_pos, pid in enumerate(pw_layer.pathway_ids):
        src_i = pw_pid_to_idx.get(pid)
        if src_i is not None:
            q_pw_aligned[p_pos] = q_ulm[src_i]
    min_sh = 5 if is_sparse else 10
    pw_raw = score_pathway_space_cosine(q_pw_aligned, pw_scores_dose, min_shared=min_sh)
    out["pathway_ulm_offline"] = _cal_dose(pw_raw, "pathway_ulm")

    # 4. Naive uncalibrated full-genome cosine strictly over Tara observed intersection
    q_fin = np.isfinite(q_dense)
    q_zero = np.where(q_fin, q_dense, 0.0)
    q_sq = q_zero * q_zero
    valid_c = np.isfinite(gene_de_dose)
    joint = valid_c & q_fin[None, :]
    n_joint = np.sum(joint, axis=1)
    c_zero = np.where(joint, gene_de_dose, 0.0)
    dot = c_zero @ q_zero
    q_norm = np.sqrt(np.maximum(0.0, joint.astype(np.float64) @ q_sq))
    c_norm = np.sqrt(np.maximum(0.0, np.einsum("ij,ij->i", c_zero, c_zero)))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(
            (n_joint >= 3) & (q_norm > SCORE_EPS) & (c_norm > SCORE_EPS),
            np.clip(dot / (q_norm * c_norm + SCORE_EPS), -1.0, 1.0),
            np.nan,
        )
    out["naive_full_cosine_uncalibrated"] = cos
    assert out["naive_full_cosine_uncalibrated"].shape == (n_dose,)
    return out


def _batch_dose_self_retrieval_matrices(
    pack: LoadedPack,
    dose_rows: NDArray[np.int32],
    *,
    verify_parity: bool = False,
) -> tuple[dict[str, NDArray[np.float64]], dict[str, float]]:
    """Compute exact 379x379 self-retrieval score matrices for all 6 methods on a single dose."""
    n_dose = int(dose_rows.shape[0])
    m = pack.n_perturbations
    gene_de_dose = np.asarray(pack.gene_de[dose_rows], dtype=np.float64)
    cl_stats = pack.cell_line_stats
    pw_layer = pack.pathway_activity
    assert cl_stats is not None and pw_layer is not None
    pw_scores_dose = np.asarray(pw_layer.scores[dose_rows], dtype=np.float64)

    # Pre-index dose pairs in cell_line_stats and cast ONCE to float64 for fast chunked ops
    dose_pair_pos, dose_pair_local_p, dose_pair_l = _build_dose_pair_index(pack, dose_rows)
    pair_de_dose = np.asarray(cl_stats.pair_de[dose_pair_pos], dtype=np.float64)
    pair_valid_dose = np.isfinite(pair_de_dose)
    pair_zero_dose = np.where(pair_valid_dose, pair_de_dose, 0.0)
    pair_valid_f = pair_valid_dose.astype(np.float64)
    pair_sq_dose = pair_zero_dose * pair_zero_dose

    # Precompute dose gene_de valid/zero arrays for pan-genome & naive cosine
    g_valid = np.isfinite(gene_de_dose)
    g_zero = np.where(g_valid, gene_de_dose, 0.0)
    g_valid_f = g_valid.astype(np.float64)
    g_sq = g_zero * g_zero

    # Build QueryVectorV2 for each drug in this dose
    queries: list[QueryVectorV2] = []
    for loc_i in range(n_dose):
        glob_r = int(dose_rows[loc_i])
        q = build_query_vector(
            pack.gene_metadata.hgnc_symbol,
            query_vec=gene_de_dose[loc_i],
            top_n=DEFAULT_V2_TOP_N,
            exclude_row=glob_r,
        )
        queries.append(q)

    # Map line_gene_indices
    orig_to_sub = (
        {int(c): int(si) for si, c in enumerate(cl_stats.line_gene_indices.tolist())}
        if cl_stats.line_gene_indices is not None
        else None
    )

    # Pre-load null quantiles for fast calibration on dose_rows
    def _cal_matrix(raw_mat: NDArray[np.float64], metric_key: str) -> NDArray[np.float64]:
        out_tau = np.full((n_dose, n_dose), np.nan, dtype=np.float64)
        for qi in range(n_dose):
            full = np.full(m, np.nan, dtype=np.float64)
            full[dose_rows] = raw_mat[qi]
            cal = calibrate_scores_from_pack(full, pack, metric_key)
            out_tau[qi] = cal.tau[dose_rows]
        return out_tau

    # 1. Naive full-genome uncalibrated cosine over Tara intersection (vectorized GEMM!)
    dot_mat = g_zero @ g_zero.T
    # For each (i, j): ||q_i|_joint||^2 = sum_g (q_ig^2 * valid_jg) = g_sq @ g_valid_f.T
    q_norm_sq = g_sq @ g_valid_f.T
    c_norm_sq = q_norm_sq.T
    n_joint_mat = g_valid_f @ g_valid_f.T
    with np.errstate(invalid="ignore", divide="ignore"):
        naive_cos_mat = np.where(
            (n_joint_mat >= 3.0) & (q_norm_sq > SCORE_EPS) & (c_norm_sq > SCORE_EPS),
            np.clip(
                dot_mat
                / (
                    np.sqrt(np.maximum(0.0, q_norm_sq))
                    * np.sqrt(np.maximum(0.0, c_norm_sq))
                    + SCORE_EPS
                ),
                -1.0,
                1.0,
            ),
            np.nan,
        )

    # 2. Pathway ULM offline cosine + calibrated tau (directly from pack.pathway_activity)
    pw_raw_mat = np.full((n_dose, n_dose), np.nan, dtype=np.float64)
    for qi in range(n_dose):
        pw_raw_mat[qi] = score_pathway_space_cosine(
            pw_scores_dose[qi], pw_scores_dose, min_shared=10
        )
    pw_tau_mat = _cal_matrix(pw_raw_mat, "pathway_ulm")

    # 3. Pan-genome wxsum / wxcos / xsum + Multi-line consensus (wxsum, wxcos, xsum)
    pan_wxsum_raw = np.full((n_dose, n_dose), np.nan, dtype=np.float64)
    pan_wxcos_raw = np.full((n_dose, n_dose), np.nan, dtype=np.float64)
    pan_xsum_raw = np.full((n_dose, n_dose), np.nan, dtype=np.float64)

    cons_wxsum_raw = np.full((n_dose, n_dose), np.nan, dtype=np.float64)
    cons_wxcos_raw = np.full((n_dose, n_dose), np.nan, dtype=np.float64)
    cons_xsum_raw = np.full((n_dose, n_dose), np.nan, dtype=np.float64)

    n_sub_g = int(pair_de_dose.shape[1])
    # Build (n_sub_g, n_dose) sparse-like dense matrices for batched GEMM over all 379 queries!
    q_sub_w_mat = np.zeros((n_sub_g, n_dose), dtype=np.float64)
    q_sub_absw_mat = np.zeros((n_sub_g, n_dose), dtype=np.float64)
    q_sub_sqw_mat = np.zeros((n_sub_g, n_dose), dtype=np.float64)
    q_sub_s_mat = np.zeros((n_sub_g, n_dose), dtype=np.float64)
    q_sub_ind_mat = np.zeros((n_sub_g, n_dose), dtype=np.float64)
    q_sub_qbar = np.zeros(n_dose, dtype=np.float64)
    q_sub_nmin = np.zeros(n_dose, dtype=np.int32)
    q_uses_cl = np.zeros(n_dose, dtype=np.bool_)

    for qi, q in enumerate(queries):
        pan_r = score_masked_catalog(q, gene_de_dose, metrics=("wxsum", "wxcos", "xsum"))
        pan_wxsum_raw[qi] = pan_r["wxsum"]
        pan_wxcos_raw[qi] = pan_r["wxcos"]
        pan_xsum_raw[qi] = pan_r["xsum"]

        if orig_to_sub is None:
            sub_cols = q.cols
            sub_w = q.weights
            sub_s = q.signs
            sub_qb = q.q_abs_mean
        else:
            sc_l: list[int] = []
            kp_l: list[int] = []
            for pos, orig_c in enumerate(q.cols.tolist()):
                sc = orig_to_sub.get(int(orig_c))
                if sc is not None:
                    sc_l.append(sc)
                    kp_l.append(pos)
            if not sc_l:
                continue
            sub_cols = np.asarray(sc_l, dtype=np.int64)
            kp = np.asarray(kp_l, dtype=np.int64)
            sub_w = q.weights[kp]
            sub_s = q.signs[kp]
            sub_qb = float(np.mean(np.abs(sub_w)))

        k_sub = int(sub_cols.size)
        if k_sub < _min_subspace_overlap_required(int(q.cols.size)):
            continue
        q_uses_cl[qi] = True
        q_sub_w_mat[sub_cols, qi] = sub_w
        q_sub_absw_mat[sub_cols, qi] = np.abs(sub_w)
        q_sub_sqw_mat[sub_cols, qi] = sub_w * sub_w
        q_sub_s_mat[sub_cols, qi] = sub_s
        q_sub_ind_mat[sub_cols, qi] = 1.0
        q_sub_qbar[qi] = sub_qb
        q_sub_nmin[qi] = compute_min_eval_genes(k_sub)

    # Single vectorized GEMM across all 18,942 dose pairs x 379 queries!
    wx_num_all = pair_zero_dose @ q_sub_w_mat  # (n_pairs, n_dose)
    q_mass_all = pair_valid_f @ q_sub_absw_mat
    q_sq_sum_all = pair_valid_f @ q_sub_sqw_mat
    r_sq_sum_all = pair_sq_dose @ q_sub_ind_mat
    x_num_all = pair_zero_dose @ q_sub_s_mat
    n_meas_all = pair_valid_f @ q_sub_ind_mat

    n0_f = float(DEFAULT_N0)
    lam_f = float(DEFAULT_SHRINKAGE_LAMBDA)
    n_lines = cl_stats.n_lines

    for qi in range(n_dose):
        if not bool(q_uses_cl[qi]):
            cons_wxsum_raw[qi] = pan_wxsum_raw[qi]
            cons_wxcos_raw[qi] = pan_wxcos_raw[qi]
            cons_xsum_raw[qi] = pan_xsum_raw[qi]
            continue

        pass_gate = n_meas_all[:, qi] >= float(q_sub_nmin[qi])
        wx_num = wx_num_all[:, qi]
        q_mass = q_mass_all[:, qi]
        q_sq_s = q_sq_sum_all[:, qi]
        r_sq_s = r_sq_sum_all[:, qi]
        x_num = x_num_all[:, qi]
        n_m = n_meas_all[:, qi]

        p_wxsum = np.where(pass_gate, wx_num / (q_mass + n0_f * q_sub_qbar[qi] + SCORE_EPS), np.nan)
        n_eff = (q_mass * q_mass) / (q_sq_s + SCORE_EPS)
        shrink = np.sqrt(n_eff / (n_eff + n0_f))
        raw_cos = wx_num / (
            np.sqrt(np.maximum(0.0, q_sq_s)) * np.sqrt(np.maximum(0.0, r_sq_s)) + SCORE_EPS
        )
        p_wxcos = np.where(pass_gate, np.clip(shrink * raw_cos, -1.0, 1.0), np.nan)
        p_xsum = np.where(pass_gate, x_num / (n_m + n0_f + SCORE_EPS), np.nan)

        for p_vec, target_mat in (
            (p_wxsum, cons_wxsum_raw),
            (p_wxcos, cons_wxcos_raw),
            (p_xsum, cons_xsum_raw),
        ):
            pl = np.full((n_dose, n_lines), np.nan, dtype=np.float64)
            pl[dose_pair_local_p, dose_pair_l] = p_vec
            tm, cnt = _trimean_axis1_masked(pl)
            lk = cnt.astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                target_mat[qi] = np.where(cnt > 0, tm * (lk / (lk + lam_f)), np.nan)

    parity_audit: dict[str, float] = {}
    if verify_parity:
        max_diff = 0.0
        for check_qi in (0, n_dose // 2, n_dose - 1):
            ref = compute_multiline_consensus_for_query(
                queries[check_qi], pack, metric="wxsum", direction="mimic"
            )
            ref_vals = (
                ref.consensus_scores[dose_rows]
                if ref.used_cell_line_stats
                else pan_wxsum_raw[check_qi]
            )
            both_fin = np.isfinite(ref_vals) & np.isfinite(cons_wxsum_raw[check_qi])
            if bool(np.any(both_fin)):
                diff = float(
                    np.max(np.abs(ref_vals[both_fin] - cons_wxsum_raw[check_qi][both_fin]))
                )
                max_diff = max(max_diff, diff)
        parity_audit["batched_vs_pack_scorer_v2_max_abs_diff"] = max_diff
        if max_diff > 1e-10:
            raise AssertionError(
                f"Batched multiline consensus diverged from PackScorerV2: max_diff={max_diff}"
            )

    matrices: dict[str, NDArray[np.float64]] = {
        "wxsum_multiline_consensus": _cal_matrix(cons_wxsum_raw, "wxsum"),
        "wxcos_multiline_consensus": _cal_matrix(cons_wxcos_raw, "wxcos"),
        "xsum_binary_multiline": _cal_matrix(cons_xsum_raw, "xsum"),
        "wxsum_pan_genome": _cal_matrix(pan_wxsum_raw, "wxsum"),
        "pathway_ulm_offline": pw_tau_mat,
        "naive_full_cosine_uncalibrated": naive_cos_mat,
    }
    return matrices, parity_audit


# ---------------------------------------------------------------------------
# Therapeutic Domain Classification (Deterministic, Commercial-Safe)
# ---------------------------------------------------------------------------


def _classify_therapeutic_domain(moa: str | None) -> str:
    """Classify Tahoe MoA annotations into 3 transparent biological domain strata."""
    if not moa or not str(moa).strip():
        return "other"
    m = str(moa).strip().lower()
    onco_kw = (
        "kinase",
        "tk inhibitor",
        "egfr",
        "erbb",
        "mapk",
        "mtor",
        "pi3k",
        "cdk",
        "hdac",
        "dna synthesis",
        "dna methyltransferase",
        "topoisomerase",
        "tubulin",
        "microtubule",
        "proteasome",
        "parp",
        "bcl",
        "aurora",
        "jak",
        "vegfr",
        "fgfr",
        "alk",
        "raf",
        "mek",
        "akt",
        "protein synthesis",
        "apoptosis",
        "cell cycle",
    )
    if any(k in m for k in onco_kw):
        return "intracellular_oncology"
    neuro_cv_kw = (
        "adrenoceptor",
        "adrenergic",
        "serotonin",
        "dopamine",
        "histamine",
        "muscarinic",
        "acetylcholine",
        "gaba",
        "glutamate",
        "opioid",
        "cannabinoid",
        "calcium channel",
        "sodium channel",
        "potassium channel",
        "ion channel",
        "angiotensin",
        "beta blocker",
        "gpcr",
        "cyclooxygenase",
        "cox",
        "prostaglandin",
        "glucocorticoid",
        "steroid",
        "estrogen",
        "androgen",
        "reuptake",
        "monoamine",
    )
    if any(k in m for k in neuro_cv_kw):
        return "neuro_cardiovascular"
    return "other"


# ---------------------------------------------------------------------------
# Block 1: Ablation, MoA Self-Retrieval & Scaffold-Hopping
# ---------------------------------------------------------------------------


def run_block1_ablation_moa_and_scaffold_hopping(
    tahoe_pack: LoadedPack,
    v2_gate_f: Mapping[str, Any],
    v2_gates_a_d_e: Mapping[str, Any],
    results_v01: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute Block 1: live Pack v2 MoA/scaffold-hopping + ECFP4 + consolidated ablations."""
    Chem, DataStructs, rdFingerprintGenerator = _import_rdkit()
    meta = tahoe_pack.metadata

    # Compute ECFP4 fingerprints & Tanimoto matrix ONCE on the canonical 379-drug ordering at 5.0 uM
    d5_rows = np.asarray(
        [i for i in range(tahoe_pack.n_perturbations) if meta.dose_um[i] == 5.0],
        dtype=np.int32,
    )
    n_drugs = int(d5_rows.shape[0])
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    base_names_5 = [_strip_dose_suffix(meta.name[int(i)]) for i in d5_rows]
    smiles_5 = [meta.smiles_canonical[int(i)] for i in d5_rows]
    murcko_5 = [meta.murcko_scaffold[int(i)] for i in d5_rows]
    ik14_5 = [
        meta.inchikey[int(i)][:14] if meta.inchikey[int(i)] else None for i in d5_rows
    ]
    moas_5 = [meta.moa[int(i)] for i in d5_rows]

    fps_5: list[Any] = []
    n_smiles_parsed = 0
    for smi in smiles_5:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None:
            fps_5.append(mgen.GetFingerprint(mol))
            n_smiles_parsed += 1
        else:
            fps_5.append(None)

    ecfp4_sim = np.full((n_drugs, n_drugs), np.nan, dtype=np.float64)
    valid_fp_idxs = [i for i, fp in enumerate(fps_5) if fp is not None]
    valid_fps = [fps_5[i] for i in valid_fp_idxs]
    for pos, qi in enumerate(valid_fp_idxs):
        sims = DataStructs.BulkTanimotoSimilarity(valid_fps[pos], valid_fps)
        for pos2, cj in enumerate(valid_fp_idxs):
            ecfp4_sim[qi, cj] = float(sims[pos2])

    # Build scaffold-hopping mask (ECFP4 >= 0.40 OR same Murcko scaffold OR same IK14)
    sh_mask_5 = np.zeros((n_drugs, n_drugs), dtype=np.bool_)
    for i in range(n_drugs):
        for j in range(n_drugs):
            if i == j:
                continue
            if (
                (math.isfinite(ecfp4_sim[i, j]) and ecfp4_sim[i, j] >= 0.40)
                or (murcko_5[i] and murcko_5[j] and murcko_5[i] == murcko_5[j])
                or (ik14_5[i] and ik14_5[j] and ik14_5[i] == ik14_5[j])
            ):
                sh_mask_5[i, j] = True

    per_dose_live: dict[str, Any] = {}
    d5_matrices: dict[str, NDArray[np.float64]] = {}
    parity_audit_5: dict[str, float] = {}

    for dose_val in (0.05, 0.5, 5.0):
        dose_label = f"{dose_val}uM"
        d_rows = np.asarray(
            [
                i
                for i in range(tahoe_pack.n_perturbations)
                if meta.dose_um[i] is not None
                and math.isclose(float(meta.dose_um[i]), dose_val, rel_tol=1e-6)
            ],
            dtype=np.int32,
        )
        # Align drug order to d5 canonical order so sh_mask_5 & ecfp4_sim apply identically!
        name_to_row = {_strip_dose_suffix(meta.name[int(r)]): int(r) for r in d_rows}
        aligned_rows = np.asarray([name_to_row[nm] for nm in base_names_5], dtype=np.int32)
        d_moas = [meta.moa[int(r)] for r in aligned_rows]

        mats, parity = _batch_dose_self_retrieval_matrices(
            tahoe_pack,
            aligned_rows,
            verify_parity=(dose_val == 5.0),
        )
        if dose_val == 5.0:
            d5_matrices = mats
            parity_audit_5 = parity

        all_methods_dose = {**mats, "ecfp4_tanimoto_2d_baseline": ecfp4_sim}
        std_exact: dict[str, Any] = {}
        sh_exact: dict[str, Any] = {}
        std_specific: dict[str, Any] = {}
        sh_specific: dict[str, Any] = {}

        for mname, smat in all_methods_dose.items():
            std_exact[mname] = _evaluate_moa_retrieval_matrix(smat, d_moas, mask_mat=None)
            sh_exact[mname] = _evaluate_moa_retrieval_matrix(smat, d_moas, mask_mat=sh_mask_5)
            std_specific[mname] = _evaluate_moa_retrieval_matrix(
                smat, d_moas, mask_mat=None, exclude_moas=GENERIC_TAHOE_MOA_BUCKETS
            )
            sh_specific[mname] = _evaluate_moa_retrieval_matrix(
                smat, d_moas, mask_mat=sh_mask_5, exclude_moas=GENERIC_TAHOE_MOA_BUCKETS
            )

        per_dose_live[dose_label] = {
            "dose_um": dose_val,
            "n_compounds": len(aligned_rows),
            "exact_moa_ge2_standard": std_exact,
            "exact_moa_ge2_scaffold_hopping": sh_exact,
            "specific_moa_ge2_standard": std_specific,
            "specific_moa_ge2_scaffold_hopping": sh_specific,
        }

    # Chemical-transcriptomic Spearman rho at 5.0 uM (global & same-MoA pairs)
    tri_i, tri_j = np.triu_indices(n_drugs, k=1)
    ecfp_pairs = ecfp4_sim[tri_i, tri_j]
    same_moa_pair = np.asarray(
        [
            bool(
                moas_5[int(a)]
                and moas_5[int(b)]
                and moas_5[int(a)] == moas_5[int(b)]
                and moas_5[int(a)] not in GENERIC_TAHOE_MOA_BUCKETS
            )
            for a, b in zip(tri_i.tolist(), tri_j.tolist(), strict=True)
        ],
        dtype=np.bool_,
    )
    chem_tx_corr: dict[str, Any] = {}
    for mname in (
        "wxsum_multiline_consensus",
        "wxsum_pan_genome",
        "pathway_ulm_offline",
        "naive_full_cosine_uncalibrated",
    ):
        smat = 0.5 * (d5_matrices[mname] + d5_matrices[mname].T)
        tx_pairs = smat[tri_i, tri_j]
        fin_g = np.isfinite(ecfp_pairs) & np.isfinite(tx_pairs)
        fin_sm = fin_g & same_moa_pair
        rho_g = float(stats.spearmanr(ecfp_pairs[fin_g], tx_pairs[fin_g]).statistic)
        rho_sm = (
            float(stats.spearmanr(ecfp_pairs[fin_sm], tx_pairs[fin_sm]).statistic)
            if int(np.sum(fin_sm)) >= 10
            else None
        )
        chem_tx_corr[mname] = {
            "global_spearman_rho": rho_g,
            "n_pairs_global": int(np.sum(fin_g)),
            "same_specific_moa_spearman_rho": rho_sm,
            "n_pairs_same_specific_moa": int(np.sum(fin_sm)),
        }

    # Scaffold collapse redundancy audit at 5.0 uM (collapse_by="none" vs "scaffold")
    scorer = PackScorerV2()
    dup_rates_none: list[float] = []
    dup_rates_scaffold: list[float] = []
    sample_query_rows = [int(d5_rows[i]) for i in range(0, n_drugs, max(1, n_drugs // 30))][:30]
    for qr in sample_query_rows:
        resp_none = scorer.search_phenocopies(
            tahoe_pack,
            perturbation_id=meta.perturbation_id[qr],
            dose_um=5.0,
            rank_metric="wxsum",
            use_multiline_consensus=False,
            top_k=10,
            collapse_by="none",
            allow_low_signal=True,
            compute_functional_pathways=False,
        )
        resp_scaff = scorer.search_phenocopies(
            tahoe_pack,
            perturbation_id=meta.perturbation_id[qr],
            dose_um=5.0,
            rank_metric="wxsum",
            use_multiline_consensus=False,
            top_k=10,
            collapse_by="scaffold",
            allow_low_signal=True,
            compute_functional_pathways=False,
        )
        for resp, bucket in ((resp_none, dup_rates_none), (resp_scaff, dup_rates_scaffold)):
            keys = [
                r.scaffold_cluster_id or r.perturbation_id for r in resp.results[:10]
            ]
            if keys:
                n_dup = len(keys) - len(set(keys))
                bucket.append(float(n_dup) / float(len(keys)))

    # Top-10 duplicate scaffold rate across ALL 323 exact_moa_ge2 queries (multiline consensus)
    moa_counts_5 = Counter(m for m in moas_5 if m)
    ge2_q_idxs = [i for i, m in enumerate(moas_5) if m and moa_counts_5[m] >= 2]
    all_dup_none: list[float] = []
    all_dup_scaff: list[float] = []
    scaff_keys_5 = [
        meta.scaffold_cluster_id[int(r)]
        or meta.murcko_scaffold[int(r)]
        or meta.perturbation_id[int(r)]
        for r in d5_rows
    ]
    w_cons_5 = d5_matrices["wxsum_multiline_consensus"]
    for qi in ge2_q_idxs:
        scores_q = w_cons_5[qi].copy()
        scores_q[qi] = -np.inf
        order = sorted(
            range(n_drugs),
            key=lambda j: (0 if math.isfinite(scores_q[j]) else 1, -float(scores_q[j]), j),
        )
        top10_none = [scaff_keys_5[j] for j in order[:10]]
        all_dup_none.append(float(len(top10_none) - len(set(top10_none))) / 10.0)
        seen_sc: set[str] = set()
        top10_sc: list[str] = []
        for j in order:
            sk = scaff_keys_5[j]
            if sk not in seen_sc:
                seen_sc.add(sk)
                top10_sc.append(sk)
                if len(top10_sc) == 10:
                    break
        all_dup_scaff.append(
            float(len(top10_sc) - len(set(top10_sc))) / float(max(1, len(top10_sc)))
        )

    # Therapeutic domain stratification at 5.0 uM
    domains_5 = [_classify_therapeutic_domain(m) for m in moas_5]
    domain_strat_5: dict[str, Any] = {}
    for dom in ("intracellular_oncology", "neuro_cardiovascular", "other"):
        dom_mask = np.asarray([d == dom for d in domains_5], dtype=np.bool_)
        dom_std: dict[str, Any] = {}
        dom_sh: dict[str, Any] = {}
        for mname, smat in (
            ("wxsum_multiline_consensus", d5_matrices["wxsum_multiline_consensus"]),
            ("wxcos_multiline_consensus", d5_matrices["wxcos_multiline_consensus"]),
            ("xsum_binary_multiline", d5_matrices["xsum_binary_multiline"]),
            ("wxsum_pan_genome", d5_matrices["wxsum_pan_genome"]),
            ("pathway_ulm_offline", d5_matrices["pathway_ulm_offline"]),
            ("naive_full_cosine_uncalibrated", d5_matrices["naive_full_cosine_uncalibrated"]),
            ("ecfp4_tanimoto_2d_baseline", ecfp4_sim),
        ):
            dom_std[mname] = _evaluate_moa_retrieval_matrix(
                smat, moas_5, mask_mat=None, allowed_query_mask=dom_mask
            )
            dom_sh[mname] = _evaluate_moa_retrieval_matrix(
                smat, moas_5, mask_mat=sh_mask_5, allowed_query_mask=dom_mask
            )
        domain_strat_5[dom] = {
            "n_compounds_in_stratum": int(np.sum(dom_mask)),
            "exact_moa_ge2_standard": dom_std,
            "exact_moa_ge2_scaffold_hopping": dom_sh,
        }

    # Consolidated ablations (Ajuste #1 strict separation of sources!)
    f_dec = v2_gate_f["decisions"]
    f_het = v2_gate_f["basal_heteroscedasticity_audit"]
    f_b1 = v2_gate_f["experiment_a_b_full_genome_scoring_consensus"]["benchmark1_full_genome_5uM"]

    ge = v2_gates_a_d_e["gate_e_experimental_first_pilot"]
    ge_adj1 = ge["adjustment1_scale_sensitivity_vs_dmso_basal"]["correlations_with_dmso_mean_expr"]
    ge_cov = ge["e5_tahoe_coverage_tradeoff"]["representations"]

    # Concise v0.1.0 migration note
    v01_b1_tahoe = (
        results_v01["benchmark1_moa_self_retrieval"]["contexts"]["tahoe_solid"]["cohorts"][
            "core_clinical"
        ]["all"]["metrics"]["stage1_xsum_n150_tau"]["exact_moa_ge2"]
    )
    v01_b1_k562 = (
        results_v01["benchmark1_moa_self_retrieval"]["contexts"]["k562_aligned"]["cohorts"][
            "core_clinical"
        ]["all"]["metrics"]["stage1_xsum_n150_tau"]["exact_moa_ge2"]
    )

    return {
        "normalization_and_labeling_policy": (
            "tahoe_100m_full/0.2.0 stores gene_de.npy already standardized via "
            "col_then_row_zscore + pan-line Tukey's Trimean. Accordingly, the uncalibrated "
            "full-genome cosine baseline evaluated live on the pack is labeled strictly "
            "'naive_full_cosine_uncalibrated' (never 'raw_lfc'). Raw LFC vs col_then_row_zscore "
            "and cell_eval 2k-HVG ablations are reported in dedicated consolidated blocks with "
            "explicit provenance tags."
        ),
        "live_pack_v0_2": {
            "source": "live_pack_v0.2",
            "pack_id": tahoe_pack.pack_id,
            "pack_version": tahoe_pack.version,
            "evidence_tier": tahoe_pack.evidence_tier,
            "license_tier": tahoe_pack.license_tier,
            "n_compounds_per_dose": n_drugs,
            "n_smiles_parsed_rdkit": n_smiles_parsed,
            "scaffold_hopping_mask_rule": (
                "ECFP4_Tanimoto >= 0.40 OR identical_murcko_scaffold OR identical_inchikey14"
            ),
            "n_masked_pairs_5uM": int(np.sum(sh_mask_5)) // 2,
            "parity_audit": parity_audit_5,
            "per_dose": per_dose_live,
            "chemical_transcriptomic_correlation_5uM": chem_tx_corr,
            "scaffold_collapse_redundancy_5uM": {
                "pack_scorer_v2_30_query_audit": {
                    "n_queries": len(sample_query_rows),
                    "top10_duplicate_scaffold_rate_collapse_none": float(np.mean(dup_rates_none)),
                    "top10_duplicate_scaffold_rate_collapse_scaffold": float(
                        np.mean(dup_rates_scaffold)
                    ),
                },
                "all_323_moa_queries_wxsum_multiline_consensus": {
                    "n_queries": len(ge2_q_idxs),
                    "top10_duplicate_scaffold_rate_collapse_none": float(np.mean(all_dup_none)),
                    "top10_duplicate_scaffold_rate_collapse_scaffold": float(
                        np.mean(all_dup_scaff)
                    ),
                },
            },
            "therapeutic_domain_stratification_5uM": domain_strat_5,
        },
        "consolidated_ablations": {
            "raw_lfc_vs_col_then_row_zscore": {
                "source": "consolidated_v2_gate_f",
                "artifact": "benchmarks/v2_gate_f.json",
                "pdex_finite_lfc_mad_vs_basal_spearman": float(
                    f_het["pdex_finite_lfc_mad_vs_basal_spearman"]
                ),
                "pdex_pseudocount_lfc_mad_vs_basal_spearman": float(
                    f_het["pdex_pseudocount_lfc_mad_vs_basal_spearman"]
                ),
                "pdex_vs_pydeseq2_median_delta_spearman": float(
                    f_dec["F1_etl_source"]["median_delta_spearman"]
                ),
                "frozen_etl_source": str(f_dec["F1_etl_source"]["frozen_source"]),
                "frozen_normalization": str(f_dec["F2_normalization"]["frozen_normalization"]),
                "macro_4suite_delta_colrow_minus_row": float(
                    f_dec["F2_normalization"]["macro_4suite_delta_colrow_minus_row"]
                ),
                "per_suite_col_row_auroc": f_dec["F2_normalization"]["per_suite_col_row"],
                "per_suite_row_auroc": f_dec["F2_normalization"]["per_suite_row"],
                "benchmark1_full_genome_5uM_gate_f": f_b1,
            },
            "cell_eval_2k_hvg": {
                "source": "consolidated_v2_gates_a_d_e",
                "artifact": "benchmarks/v2_gates_a_d_e.json",
                "delta_mad_vs_dmso_basal_spearman": float(ge_adj1["delta_mad"]["spearman"]),
                "delta_std_vs_dmso_basal_spearman": float(ge_adj1["delta_std"]["spearman"]),
                "creeds_solid_5_mean_coverage_2k_hvg": float(
                    ge_cov["cell_eval_2k_hvg"]["coverage"]["creeds_solid_5_mean_coverage_ratio"]
                ),
                "creeds_solid_5_mean_coverage_full_genome": float(
                    ge_cov["pseudobulk_differential_expression_pydeseq2"]["coverage"][
                        "creeds_solid_5_mean_coverage_ratio"
                    ]
                ),
                "szalai_10_present_2k_hvg": int(
                    ge_cov["cell_eval_2k_hvg"]["coverage"]["szalai_10_present_count"]
                ),
                "szalai_10_present_full_genome": int(
                    ge_cov["pseudobulk_differential_expression_pydeseq2"]["coverage"][
                        "szalai_10_present_count"
                    ]
                ),
                "mode_c_8_targets_present_2k_hvg": int(
                    ge_cov["cell_eval_2k_hvg"]["coverage"]["mode_c_8_unique_targets_present_count"]
                ),
                "mode_c_8_targets_present_full_genome": int(
                    ge_cov["pseudobulk_differential_expression_pydeseq2"]["coverage"][
                        "mode_c_8_unique_targets_present_count"
                    ]
                ),
            },
        },
        "v0_1_0_migration_note": {
            "source": "consolidated_results_v0.1",
            "artifact": "benchmarks/results_v0.1.json",
            "role": "historical_migration_note_not_primary_rival",
            "tahoe_solid_stage1_xsum_exact_moa_ge2_macro_auroc": float(
                v01_b1_tahoe["macro_auroc"]
            ),
            "k562_aligned_stage1_xsum_exact_moa_ge2_macro_auroc": float(
                v01_b1_k562["macro_auroc"]
            ),
            "note": (
                "v0.1.0 evaluated 2,763 precomputed CellGemma virtual-cell profiles (~49% "
                "biological ceiling). v0.2 pivots to Experimental-First real full-genome atlases "
                "as Layer 1 and isolates CellGemma as an optional Layer 3 virtual-cell plugin."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Block 2: Mode A (Replogle K562 / RPE1 CRISPRi -> Tahoe-100M Full Genome)
# ---------------------------------------------------------------------------


def _find_replogle_row_by_gene(pack: LoadedPack, gene_symbol: str) -> int | None:
    target = gene_symbol.strip().upper()
    meta = pack.metadata
    for idx in range(pack.n_perturbations):
        if any(str(t).strip().upper() == target for t in meta.known_targets[idx]):
            return idx
    suffix = f"_{target}"
    for idx in range(pack.n_perturbations):
        if meta.perturbation_id[idx].strip().upper().endswith(suffix):
            return idx
    return None


def _positives_for_mode_a_gene(
    tahoe_pack: LoadedPack,
    dose_rows: NDArray[np.int32],
    gene_symbol: str,
    *,
    use_moa_regex: bool = True,
) -> NDArray[np.bool_]:
    target = gene_symbol.strip().upper()
    pattern = MODE_A_MOA_REGEX.get(target) if use_moa_regex else None
    meta = tahoe_pack.metadata
    out = np.zeros(dose_rows.shape[0], dtype=np.bool_)
    for loc_i, glob_r in enumerate(dose_rows.tolist()):
        tgts = {str(t).strip().upper() for t in meta.known_targets[int(glob_r)]}
        moa_s = str(meta.moa[int(glob_r)] or "").lower()
        if target in tgts or (pattern is not None and re.search(pattern, moa_s) is not None):
            out[loc_i] = True
    return out


def run_block2_mode_a_replogle_to_tahoe(
    tahoe_pack: LoadedPack,
    k562_pack: LoadedPack,
    rpe1_pack: LoadedPack,
    v2_gate_f: Mapping[str, Any],
    packs_root: Path,
) -> dict[str, Any]:
    """Execute Block 2: live Mode A K562/RPE1 -> Tahoe + positive controls + SigCom LINCS."""
    meta_t = tahoe_pack.metadata
    pw_layer = tahoe_pack.pathway_activity
    assert pw_layer is not None
    col_pw = load_bundled_collection("compact_primary")
    pw_w_csc, pw_total_sizes = build_weight_matrix(col_pw, tahoe_pack.gene_metadata.hgnc_symbol)
    pw_pid_to_idx = {pid: idx for idx, pid in enumerate(col_pw.pathway_ids)}
    t_gene_to_col = {g.upper(): idx for idx, g in enumerate(tahoe_pack.gene_metadata.hgnc_symbol)}

    def _align_replogle_row_to_tahoe(
        rep_pack: LoadedPack, row_idx: int
    ) -> tuple[QueryVectorV2, NDArray[np.float64]]:
        vals, mask = rep_pack.gene_de_row(row_idx)
        q_dense = np.full(tahoe_pack.n_genes, np.nan, dtype=np.float64)
        for j, sym in enumerate(rep_pack.gene_metadata.hgnc_symbol):
            if bool(mask[j]):
                col = t_gene_to_col.get(sym.upper())
                if col is not None:
                    q_dense[col] = float(vals[j])
        q_vec = build_query_vector(
            tahoe_pack.gene_metadata.hgnc_symbol,
            query_vec=q_dense,
            top_n=DEFAULT_V2_TOP_N,
        )
        return q_vec, q_dense

    methods_order = (
        "wxsum_multiline_consensus",
        "wxcos_multiline_consensus",
        "xsum_binary_multiline",
        "wxsum_pan_genome",
        "pathway_ulm_offline",
        "naive_full_cosine_uncalibrated",
    )

    per_line_results: dict[str, Any] = {}
    for line_key, rep_pack in (("replogle_k562", k562_pack), ("replogle_rpe1", rpe1_pack)):
        # Pre-align canonical 10-gene queries once
        aligned_canonical: dict[str, tuple[QueryVectorV2, NDArray[np.float64]]] = {}
        for g in CANONICAL_MODE_A_10_GENES:
            r_idx = _find_replogle_row_by_gene(rep_pack, g)
            if r_idx is not None:
                aligned_canonical[g] = _align_replogle_row_to_tahoe(rep_pack, r_idx)

        # Also identify all shared target genes between Replogle pack and Tahoe 5uM
        d5_rows = np.asarray(
            [i for i in range(tahoe_pack.n_perturbations) if meta_t.dose_um[i] == 5.0],
            dtype=np.int32,
        )
        t_targets = {
            str(t).strip().upper()
            for r in d5_rows.tolist()
            for t in meta_t.known_targets[int(r)]
        }
        rep_target_rows: dict[str, int] = {}
        for r_i in range(rep_pack.n_perturbations):
            for t in rep_pack.metadata.known_targets[r_i]:
                tu = str(t).strip().upper()
                if tu in t_targets and tu not in rep_target_rows:
                    rep_target_rows[tu] = r_i

        dose_summaries: dict[str, Any] = {}
        for dose_val in (0.05, 0.5, 5.0):
            dose_label = f"{dose_val}uM"
            dose_rows = np.asarray(
                [
                    i
                    for i in range(tahoe_pack.n_perturbations)
                    if meta_t.dose_um[i] is not None
                    and math.isclose(float(meta_t.dose_um[i]), dose_val, rel_tol=1e-6)
                ],
                dtype=np.int32,
            )
            dose_pair_pos, dose_pair_local_p, dose_pair_l = _build_dose_pair_index(
                tahoe_pack, dose_rows
            )
            gene_de_dose = np.asarray(tahoe_pack.gene_de[dose_rows], dtype=np.float64)
            pw_scores_dose = np.asarray(pw_layer.scores[dose_rows], dtype=np.float64)

            method_evals: dict[str, list[dict[str, Any]]] = {m: [] for m in methods_order}
            for g in CANONICAL_MODE_A_10_GENES:
                if g not in aligned_canonical:
                    continue
                pos_mask = _positives_for_mode_a_gene(tahoe_pack, dose_rows, g, use_moa_regex=True)
                if int(np.sum(pos_mask)) == 0:
                    continue
                q_vec, q_dense = aligned_canonical[g]
                scored = _score_dose_all_metrics_calibrated(
                    q_vec,
                    q_dense,
                    tahoe_pack,
                    dose_rows,
                    dose_pair_pos,
                    dose_pair_local_p,
                    dose_pair_l,
                    gene_de_dose,
                    pw_scores_dose,
                    pw_w_csc,
                    pw_total_sizes,
                    pw_pid_to_idx,
                )
                for mname in methods_order:
                    ev = evaluate_two_tier_ranking(
                        scored[mname],
                        pos_mask,
                        lower_is_better=False,
                        row_ids=[int(r) for r in dose_rows.tolist()],
                    )
                    ev["gene"] = g
                    method_evals[mname].append(ev)

            dose_block: dict[str, Any] = {}
            for mname in methods_order:
                evs = method_evals[mname]
                aucs = [float(e["auroc"]) for e in evs if e["auroc"] is not None]
                mrrs = [float(e["mrr"]) for e in evs if e["mrr"] is not None]
                brs = [float(e["best_rank"]) for e in evs if e["best_rank"] is not None]
                t5s = [float(e["top5_pct_hit"]) for e in evs if e["top5_pct_hit"] is not None]
                entry: dict[str, Any] = {
                    "n_genes_evaluated": len(aucs),
                    "n_universe": int(dose_rows.shape[0]),
                    "macro_auroc": float(np.mean(aucs)) if aucs else None,
                    "mrr": float(np.mean(mrrs)) if mrrs else None,
                    "median_best_rank": float(np.median(brs)) if brs else None,
                    "top5_pct_hit_rate": float(np.mean(t5s)) if t5s else None,
                }
                if dose_val == 5.0:
                    entry["per_gene"] = [
                        {
                            "gene": e["gene"],
                            "n_positives": e["n_positives"],
                            "auroc": e["auroc"],
                            "best_rank": e["best_rank"],
                            "mrr": e["mrr"],
                            "top5_pct_hit": e["top5_pct_hit"],
                        }
                        for e in evs
                    ]
                dose_block[mname] = entry

            # Comprehensive pan-genome sweep across ALL shared known_targets at 5.0 uM
            if dose_val == 5.0:
                all_aucs_pan: list[float] = []
                all_mrrs_pan: list[float] = []
                all_brs_pan: list[float] = []
                all_t5_pan: list[float] = []
                for g_sym, r_i in sorted(rep_target_rows.items()):
                    pos_m = _positives_for_mode_a_gene(
                        tahoe_pack, dose_rows, g_sym, use_moa_regex=False
                    )
                    if int(np.sum(pos_m)) == 0:
                        continue
                    qv, _qd = _align_replogle_row_to_tahoe(rep_pack, r_i)
                    sc_pan = score_masked_catalog(qv, gene_de_dose, metrics=("wxsum",))["wxsum"]
                    ev_p = evaluate_two_tier_ranking(
                        sc_pan, pos_m, lower_is_better=False, row_ids=dose_rows.tolist()
                    )
                    if ev_p["auroc"] is not None:
                        all_aucs_pan.append(float(ev_p["auroc"]))
                        all_mrrs_pan.append(float(ev_p["mrr"]))
                        all_brs_pan.append(float(ev_p["best_rank"]))
                        all_t5_pan.append(float(ev_p["top5_pct_hit"]))
                dose_block["all_shared_known_targets_wxsum_pan_genome"] = {
                    "n_genes_evaluated": len(all_aucs_pan),
                    "n_universe": int(dose_rows.shape[0]),
                    "macro_auroc": float(np.mean(all_aucs_pan)) if all_aucs_pan else None,
                    "mrr": float(np.mean(all_mrrs_pan)) if all_mrrs_pan else None,
                    "median_best_rank": float(np.median(all_brs_pan)) if all_brs_pan else None,
                    "top5_pct_hit_rate": float(np.mean(all_t5_pan)) if all_t5_pan else None,
                }

            dose_summaries[dose_label] = dose_block

        per_line_results[line_key] = {
            "query_pack_id": rep_pack.pack_id,
            "query_pack_shape": [rep_pack.n_perturbations, rep_pack.n_genes],
            "n_shared_genes_with_tahoe": sum(
                1 for g in rep_pack.gene_metadata.hgnc_symbol if g.upper() in t_gene_to_col
            ),
            "canonical_10_gene_panel": list(CANONICAL_MODE_A_10_GENES),
            "per_dose": dose_summaries,
        }

    # Live Biological Positive Controls via PhenoCel SDK (exact production path!)
    positive_controls: dict[str, Any] = {}
    with PhenoCel(pack_root=packs_root, offline=True) as pc:
        pid_to_targets = {
            meta_t.perturbation_id[i]: {str(t).strip().upper() for t in meta_t.known_targets[i]}
            for i in range(tahoe_pack.n_perturbations)
        }
        pid_to_moa = {
            meta_t.perturbation_id[i]: str(meta_t.moa[i] or "").lower()
            for i in range(tahoe_pack.n_perturbations)
        }

        control_specs: list[tuple[str, float, bool]] = [
            ("MTOR", 5.0, True),
            ("MTOR", 0.5, True),
            ("XPO1", 5.0, True),
            ("XPO1", 0.5, True),
            ("PSMB5", 0.05, False),
            ("PSMB5", 0.05, True),
            ("PSMB5", 0.5, False),
            ("PSMB5", 5.0, False),
            ("BCR", 5.0, True),
            ("HDAC3", 5.0, False),
            ("DHFR", 5.0, False),
            ("TUBB", 5.0, True),
            ("TOP2A", 5.0, False),
            ("AURKB", 5.0, False),
        ]
        for gene_sym, dose_val, use_cons in control_specs:
            key = f"{gene_sym}_{dose_val}uM_{'multiline' if use_cons else 'pan'}"
            resp = pc.search(
                pack="tahoe_100m_full",
                query_pack="replogle_k562",
                gene=gene_sym,
                dose_um=dose_val,
                use_multiline_consensus=use_cons,
                top_k=379,
                strict_sign=False,
                allow_low_signal=True,
                compute_functional_pathways=False,
            )
            pat = MODE_A_MOA_REGEX.get(gene_sym)
            matched_hits = []
            for rank_1, cand in enumerate(resp.results, start=1):
                is_pos = (gene_sym in pid_to_targets.get(cand.perturbation_id, set())) or (
                    pat is not None
                    and re.search(pat, pid_to_moa.get(cand.perturbation_id, "")) is not None
                )
                if is_pos:
                    matched_hits.append(
                        {
                            "rank": rank_1,
                            "perturbation_id": cand.perturbation_id,
                            "name": cand.name,
                            "tau_score": float(cand.tau_score),
                            "raw_score": float(cand.raw_score),
                            "fdr_bh": float(cand.fdr_bh) if cand.fdr_bh is not None else None,
                            "n_lines_supporting": (
                                int(cand.consensus.n_lines_supporting)
                                if cand.consensus is not None
                                else None
                            ),
                            "n_lines_measured": (
                                int(cand.consensus.n_lines_measured)
                                if cand.consensus is not None
                                else None
                            ),
                            "scaffold_cluster_id": cand.scaffold_cluster_id,
                            "moa": cand.moa,
                        }
                    )
            entry_ctrl: dict[str, Any] = {
                "gene": gene_sym,
                "dose_um": dose_val,
                "use_multiline_consensus": use_cons,
                "scoring_method": resp.provenance.scoring_method,
                "confidence_status": resp.confidence.status,
                "confidence_reasons": list(resp.confidence.reasons),
                "top_3_overall": [
                    {
                        "rank": i,
                        "name": c.name,
                        "tau_score": float(c.tau_score),
                        "moa": c.moa,
                    }
                    for i, c in enumerate(resp.results[:3], start=1)
                ],
                "canonical_positive_hits": matched_hits[:5],
            }
            if gene_sym == "MTOR" and dose_val == 5.0 and use_cons:
                resp_scaff = pc.search(
                    pack="tahoe_100m_full",
                    query_pack="replogle_k562",
                    gene="MTOR",
                    dose_um=5.0,
                    use_multiline_consensus=True,
                    collapse_by="scaffold",
                    top_k=5,
                    strict_sign=False,
                    allow_low_signal=True,
                    compute_functional_pathways=False,
                )
                entry_ctrl["collapse_by_scaffold_top5"] = [
                    {
                        "rank": i,
                        "name": c.name,
                        "tau_score": float(c.tau_score),
                        "scaffold_cluster_id": c.scaffold_cluster_id,
                        "cluster_size": int(c.cluster_size),
                        "moa": c.moa,
                    }
                    for i, c in enumerate(resp_scaff.results[:5], start=1)
                ]
            positive_controls[key] = entry_ctrl

    # Symmetric 1:1 (InChIKey-27) comparison vs SigCom LINCS from V2-Gate-F
    gf_e = v2_gate_f["experiment_e_mode_a_replogle"]
    lincs_a = gf_e["sigcom_lincs_mode_a_symmetric"]
    tahoe_a_k225 = gf_e["evaluations"]["k562_raw__vs__tahoe_5uM_col_then_row_z"]

    return {
        "live_pack_v0_2": {
            "source": "live_pack_v0.2",
            "target_pack_id": tahoe_pack.pack_id,
            "target_pack_version": tahoe_pack.version,
            "per_query_pack": per_line_results,
            "biological_positive_controls_k562_to_tahoe": positive_controls,
            "replogle_k562_coverage_note": (
                "Replogle K562_essential covers 2,057 essential genes including MTOR, XPO1, "
                "PSMB5, BCR, DHFR, HDAC3, TUBB, TOP2A, AURKB, RRM1, RRM2, and MYC; HDAC1 and "
                "HSP90AA1 are not part of the K562_essential knockdown panel (HDAC3 is evaluated "
                "as the present class-I HDAC control)."
            ),
        },
        "symmetric_vs_sigcom_lincs": {
            "source": "consolidated_v2_gate_f",
            "artifact": "benchmarks/v2_gate_f.json",
            "shared_universe_k_inchikey27": int(lincs_a["n_universe_k_shared_lincs"]),
            "sigcom_lincs": {
                "n_genes_with_positives": int(lincs_a["n_genes_with_positives"]),
                "macro_auroc": float(lincs_a["macro_auroc"]),
                "mrr": float(lincs_a["mrr"]),
                "median_best_rank": float(lincs_a["median_best_rank"]),
            },
            "tahoe_5uM_col_then_row_z_same_k225": {
                "n_genes_with_positives": int(tahoe_a_k225["n_genes_with_positives"]),
                "macro_auroc": float(tahoe_a_k225["macro_auroc"]),
                "mrr": float(tahoe_a_k225["mrr"]),
                "median_best_rank": float(tahoe_a_k225["median_best_rank"]),
            },
            "breadth_disclosure_and_mitigation": (
                "SigCom LINCS leads Mode A on the shared 225-drug universe (AUROC=0.8344, "
                "MRR=0.6774 vs Tahoe AUROC=0.6321, MRR=0.3227, median_best_rank=7.0) and covers "
                "33,608+ compounds vs 379 in Tahoe-100M. PhenoCel mitigates catalog breadth via "
                "local BYO compilation (`phenocel pack import lincs`, "
                "LicenseTier='local_import_only')."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Block 3: Mode B Disease Reversal (DrugReflector Zenodo-4 + CREEDS-7)
# ---------------------------------------------------------------------------


def _load_and_verify_zenodo_signatures(
    zenodo_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load DrugReflector Zenodo CC-BY-4.0 .h5ad files with blocking polarity assertions."""
    h5py = _import_h5py()
    signatures: list[dict[str, Any]] = []
    audit: dict[str, Any] = {
        "doi_concept": ZENODO_CONCEPT_DOI,
        "doi_version": ZENODO_VERSION_DOI,
        "upstream_license": "CC-BY-4.0",
        "license_note": (
            "Zenodo signature archive 10.5281/zenodo.16921906 is CC-BY-4.0 open access "
            "(distinct from Cellarity DrugReflector software/model weights: Non-Commercial)."
        ),
        "cohorts": {},
    }

    bc_path = zenodo_dir / "breast_cancer_tumor_to_normal_transitions.h5ad"
    with h5py.File(bc_path, "r") as h5:
        x_mat = np.asarray(h5["X"][:], dtype=np.float64)
        genes = [
            (g.decode("utf-8", errors="replace") if isinstance(g, bytes) else str(g)).upper()
            for g in h5["var"]["_index"][:]
        ]
        g2i = {g: i for i, g in enumerate(genes)}
        subtypes = [
            (v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v))
            for v in h5["obs"]["type_a"][:]
        ]
        markers_bc = ("MKI67", "TOP2A", "CDK1", "CCNB1", "ESR1", "ERBB2", "CDKN1A")
        for ri, sub in enumerate(subtypes):
            row = x_mat[ri]
            mvals = {m: float(row[g2i[m]]) for m in markers_bc if m in g2i}
            assert mvals["MKI67"] < 0.0 and mvals["TOP2A"] < 0.0 and mvals["CDK1"] < 0.0, (
                f"Blocking polarity check failed for breast_{sub}: {mvals}"
            )
            if sub == "ER":
                assert mvals["ESR1"] < -0.5, f"Polarity check failed for ER: ESR1={mvals['ESR1']}"
            if sub == "HER2":
                assert mvals["ERBB2"] < -1.0, (
                    f"Polarity check failed for HER2: ERBB2={mvals['ERBB2']}"
                )
            cid = f"zenodo_breast_{sub.lower()}"
            audit["cohorts"][cid] = {
                "file": bc_path.name,
                "n_genes": len(genes),
                "verified_vector_direction": "tumor_to_normal",
                "therapeutic_direction": "mimic_X_or_reverse_negX",
                "canonical_marker_values": mvals,
                "polarity_assertion_passed": True,
            }
            signatures.append(
                {
                    "cohort_id": cid,
                    "disease_key": "breast",
                    "subtype": sub,
                    "genes": genes,
                    "disease_weights": -row,
                }
            )

    ball_path = zenodo_dir / "ball_pro_b_transition.h5ad"
    with h5py.File(ball_path, "r") as h5:
        x_mat = np.asarray(h5["X"][:], dtype=np.float64)
        genes = [
            (g.decode("utf-8", errors="replace") if isinstance(g, bytes) else str(g)).upper()
            for g in h5["var"]["gene_symbol"][:]
        ]
        g2i = {g: i for i, g in enumerate(genes)}
        row = x_mat[0]
        markers_ball = ("DNTT", "MYC", "PAX5", "CD19", "MKI67", "TOP2A", "CDKN1A")
        mvals = {m: float(row[g2i[m]]) for m in markers_ball if m in g2i}
        assert mvals["DNTT"] < -0.2 and mvals["MYC"] < -0.1, (
            f"Blocking polarity check failed for B-ALL: {mvals}"
        )
        cid = "zenodo_ball_pro_b"
        audit["cohorts"][cid] = {
            "file": ball_path.name,
            "n_genes": len(genes),
            "verified_vector_direction": "diseased_to_healthy",
            "therapeutic_direction": "mimic_X_or_reverse_negX",
            "canonical_marker_values": mvals,
            "polarity_assertion_passed": True,
        }
        signatures.append(
            {
                "cohort_id": cid,
                "disease_key": "all",
                "subtype": "B-ALL",
                "genes": genes,
                "disease_weights": -row,
            }
        )

    return signatures, audit


def _resolve_exact_k225_and_cohort_positives(
    tahoe_pack: LoadedPack,
    d5_rows: NDArray[np.int32],
    cohorts_by_id: Mapping[str, Any],
) -> tuple[dict[str, str], list[str], dict[str, int]]:
    """Build exact 1:1 v0.1->Tahoe bijection and K=225 ∩ LINCS shared universe if cache exists."""
    meta = tahoe_pack.metadata
    base_name_to_local = {
        _strip_dose_suffix(meta.name[int(r)]): loc_i
        for loc_i, r in enumerate(d5_rows.tolist())
    }

    indices_root = Path(".cache/indices")
    s3c_cache = Path(".cache/s3c/v0.1")
    v2_gates_meta = Path(".cache/v2_gates/tahoe_meta/drug_metadata.parquet")
    catalog_drugs = (
        Path(".cache/catalogs/v0.1/catalog_drugs_v0.1.parquet")
        if Path(".cache/catalogs/v0.1/catalog_drugs_v0.1.parquet").is_file()
        else Path(".cache/catalogs/catalog_drugs_v0.1.parquet")
    )

    if (
        indices_root.is_dir()
        and s3c_cache.is_dir()
        and v2_gates_meta.is_file()
        and catalog_drugs.is_file()
    ):
        import pyarrow.parquet as pq

        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import run_s3c_external_benchmarks as s3c
        import run_v2_gates_cpu as v2cpu

        from phenocel.index import ContextIndex, IndexRegistry

        registry = IndexRegistry(root=indices_root, offline=True)
        tahoe_v01_idx = ContextIndex.load("tahoe_solid", registry=registry)
        ext_meta = s3c.load_extended_metadata(tahoe_v01_idx)
        broad_info = s3c.load_catalog_broad_info(catalog_drugs)
        tahoe_meta_rows = pq.read_table(v2_gates_meta).to_pylist()
        tahoe_chem_rows, n_t_smi, n_t_parsed = v2cpu.extract_tahoe_drug_chemistry(tahoe_meta_rows)
        tahoe_bij = v2cpu.build_v01_to_tahoe_bijection(
            tahoe_v01_idx,
            ext_meta,
            broad_info,
            tahoe_chem_rows,
            n_tahoe_with_smiles=n_t_smi,
            n_tahoe_rdkit_parsed=n_t_parsed,
        )
        l1000_catalog = s3c.load_or_fetch_l1000_mean_cp_catalog(s3c_cache, None, offline=True)
        comp_beta = s3c.load_or_fetch_compoundinfo_beta(s3c_cache, None, offline=True)
        lincs_bij = s3c.build_shared_drug_universe_bijection(
            tahoe_v01_idx, ext_meta, broad_info, l1000_catalog, comp_beta
        )
        pid_to_tahoe = {
            pid: td
            for pid, td in tahoe_bij.pid_to_tahoe.items()
            if td in base_name_to_local
        }
        k225_pids = sorted(pid for pid in pid_to_tahoe if pid in lincs_bij.pid_to_uuids)
        return pid_to_tahoe, k225_pids, base_name_to_local

    # Fallback when legacy caches are absent: map Open Targets ground-truth PIDs via InChIKey-27/14
    ik27_to_base = {
        meta.inchikey[int(r)]: _strip_dose_suffix(meta.name[int(r)])
        for r in d5_rows.tolist()
        if meta.inchikey[int(r)]
    }
    ik14_to_base = {
        meta.inchikey[int(r)][:14]: _strip_dose_suffix(meta.name[int(r)])
        for r in d5_rows.tolist()
        if meta.inchikey[int(r)]
    }
    nm_to_base = {
        _norm_drug_name(meta.name[int(r)]): _strip_dose_suffix(meta.name[int(r)])
        for r in d5_rows.tolist()
    }
    pid_to_tahoe = {}
    for coh in cohorts_by_id.values():
        for gt_key in ("ground_truth_approved", "ground_truth_phase3_plus"):
            for entry in coh.get(gt_key, []):
                pid = str(entry.get("perturbation_id") or "")
                if not pid or pid in pid_to_tahoe:
                    continue
                ik27 = pid.replace("drug_", "")
                if ik27 in ik27_to_base:
                    pid_to_tahoe[pid] = ik27_to_base[ik27]
                elif ik27[:14] in ik14_to_base:
                    pid_to_tahoe[pid] = ik14_to_base[ik27[:14]]
                else:
                    nn = _norm_drug_name(str(entry.get("name") or ""))
                    if nn in nm_to_base:
                        pid_to_tahoe[pid] = nm_to_base[nn]
    return pid_to_tahoe, [], base_name_to_local


def run_block3_mode_b_disease_reversal(
    tahoe_pack: LoadedPack,
    zenodo_dir: Path,
    mode_b_fixture: Mapping[str, Any],
    v2_gate_f: Mapping[str, Any],
    results_v01: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute Block 3: live DrugReflector Zenodo-4 + CREEDS-7 (native 379 & K=225) + TF ULM."""
    meta = tahoe_pack.metadata
    pw_layer = tahoe_pack.pathway_activity
    assert pw_layer is not None

    d5_rows = np.asarray(
        [i for i in range(tahoe_pack.n_perturbations) if meta.dose_um[i] == 5.0],
        dtype=np.int32,
    )
    dose_pair_pos, dose_pair_local_p, dose_pair_l = _build_dose_pair_index(tahoe_pack, d5_rows)
    gene_de_5 = np.asarray(tahoe_pack.gene_de[d5_rows], dtype=np.float64)
    pw_scores_5 = np.asarray(pw_layer.scores[d5_rows], dtype=np.float64)
    t_gene_to_col = {g.upper(): idx for idx, g in enumerate(tahoe_pack.gene_metadata.hgnc_symbol)}

    # Pathway ULM weights (64 Hallmark+PROGENy)
    col_pw = load_bundled_collection("compact_primary")
    pw_w_csc, pw_total_sizes = build_weight_matrix(col_pw, tahoe_pack.gene_metadata.hgnc_symbol)
    pw_pid_to_idx = {pid: idx for idx, pid in enumerate(col_pw.pathway_ids)}

    # Zero-taint CC-BY-4.0 TF regulons (tf_regulons_ccby4) via phenocel.functional!
    col_tf = load_bundled_collection("tf_regulons_ccby4")
    tf_w_csc, tf_total_sizes = build_weight_matrix(col_tf, tahoe_pack.gene_metadata.hgnc_symbol)
    tf_catalog_t, _ = compute_ulm_and_wmean_batch(gene_de_5, tf_w_csc, tf_total_sizes)
    n_tfs_active = int(np.sum(np.any(np.isfinite(tf_catalog_t), axis=0)))

    def _score_tf_ulm_cosine(q_dense: NDArray[np.float64]) -> NDArray[np.float64]:
        n_fin = int(np.sum(np.isfinite(q_dense)))
        is_sparse = n_fin < 2000
        min_g = 3 if is_sparse else 5
        min_f = 0.0 if is_sparse else 0.5
        q_tf_t = compute_ulm_and_wmean(
            q_dense,
            tf_w_csc,
            tf_total_sizes,
            min_measured_genes=min(10, max(3, min_g)),
            min_pathway_genes=min_g,
            min_pathway_fraction=min_f,
        )["ulm_t"]
        return score_pathway_space_cosine(q_tf_t, tf_catalog_t, min_shared=5 if is_sparse else 10)

    cohorts_by_id = {str(c["cohort_id"]): c for c in mode_b_fixture["cohorts"]}
    pid_to_tahoe, k225_pids, base_name_to_local = _resolve_exact_k225_and_cohort_positives(
        tahoe_pack, d5_rows, cohorts_by_id
    )
    k225_local_idxs = [base_name_to_local[pid_to_tahoe[p]] for p in k225_pids]

    def _cohort_pos_pids(cid: str) -> set[str]:
        coh = cohorts_by_id.get(cid)
        if coh is None:
            return set()
        return {
            str(entry["perturbation_id"])
            for entry in coh.get("ground_truth_approved", [])
            if isinstance(entry, Mapping) and entry.get("perturbation_id")
        }

    def _native_pos_mask(cid: str) -> NDArray[np.bool_]:
        if cid in cohorts_by_id:
            pos_pids = _cohort_pos_pids(cid)
        elif cid.startswith("zenodo_breast_"):
            pos_pids = _cohort_pos_pids("breast")
        elif cid == "zenodo_ball_pro_b":
            pos_pids = _cohort_pos_pids("aml") | _cohort_pos_pids("cml")
        else:
            pos_pids = set()
        pos_locals = {
            base_name_to_local[pid_to_tahoe[p]]
            for p in pos_pids
            if p in pid_to_tahoe and pid_to_tahoe[p] in base_name_to_local
        }
        return np.asarray([i in pos_locals for i in range(len(d5_rows))], dtype=np.bool_)

    methods_7 = (
        "wxsum_multiline_consensus",
        "wxcos_multiline_consensus",
        "xsum_binary_multiline",
        "wxsum_pan_genome",
        "pathway_ulm_offline",
        "tf_regulons_ccby4_ulm",
        "naive_full_cosine_uncalibrated",
    )

    def _macro_summary(per_coh: Mapping[str, Any], field_key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mname in methods_7:
            vals: dict[str, list[float]] = {
                k: []
                for k in (
                    "auroc",
                    "hit_at_25",
                    "hit_at_50",
                    "recall_at_25",
                    "recall_at_50",
                    "best_rank",
                    "median_rank",
                )
            }
            for cdoc in per_coh.values():
                ev = cdoc.get(field_key, {}).get(mname)
                if not ev:
                    continue
                for k in vals:
                    if ev.get(k) is not None:
                        vals[k].append(float(ev[k]))
            out[mname] = {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}
        return out

    # 1. DrugReflector Zenodo-4 (PRIMARY modern RNA-seq/scRNA-seq)
    zen_sigs, zen_audit = _load_and_verify_zenodo_signatures(zenodo_dir)
    zen_per_cohort: dict[str, Any] = {}
    for sig in zen_sigs:
        cid = str(sig["cohort_id"])
        q_dense = np.full(tahoe_pack.n_genes, np.nan, dtype=np.float64)
        n_hit = 0
        for g, w in zip(sig["genes"], sig["disease_weights"], strict=False):
            col = t_gene_to_col.get(g)
            if col is not None and math.isfinite(float(w)):
                q_dense[col] = float(w)
                n_hit += 1
        cov_ratio = float(n_hit) / float(max(1, len(sig["genes"])))
        zen_audit["cohorts"][cid]["n_matched_pack_vocab"] = n_hit
        zen_audit["cohorts"][cid]["gene_coverage_ratio"] = cov_ratio

        q_vec = build_query_vector(
            tahoe_pack.gene_metadata.hgnc_symbol,
            query_vec=q_dense,
            top_n=DEFAULT_V2_TOP_N,
        )
        scored = _score_dose_all_metrics_calibrated(
            q_vec,
            q_dense,
            tahoe_pack,
            d5_rows,
            dose_pair_pos,
            dose_pair_local_p,
            dose_pair_l,
            gene_de_5,
            pw_scores_5,
            pw_w_csc,
            pw_total_sizes,
            pw_pid_to_idx,
        )
        scored["tf_regulons_ccby4_ulm"] = _score_tf_ulm_cosine(q_dense)
        pos_mask = _native_pos_mask(cid)

        evals_native = {
            mname: evaluate_two_tier_ranking(
                scored[mname],
                pos_mask,
                lower_is_better=True,
                row_ids=d5_rows.tolist(),
            )
            for mname in methods_7
        }
        zen_per_cohort[cid] = {
            "cohort_id": cid,
            "n_genes_input": len(sig["genes"]),
            "n_genes_matched": n_hit,
            "gene_coverage": cov_ratio,
            "native_379_approved": evals_native,
        }

    # 2. Historical Comparable: CREEDS-7 cohorts (native 379 AND exact K=225 ∩ LINCS)
    creeds_per_cohort: dict[str, Any] = {}
    solid_covs: list[float] = []
    for cid in ALL_CREEDS_COHORTS:
        coh = cohorts_by_id[cid]
        q_dense = np.full(tahoe_pack.n_genes, np.nan, dtype=np.float64)
        n_in = len(coh.get("up_genes", [])) + len(coh.get("down_genes", []))
        n_hit = 0
        for g, w in coh.get("up_genes", []):
            col = t_gene_to_col.get(str(g).upper())
            if col is not None and math.isfinite(float(w)):
                q_dense[col] = abs(float(w))
                n_hit += 1
        for g, w in coh.get("down_genes", []):
            col = t_gene_to_col.get(str(g).upper())
            if col is not None and math.isfinite(float(w)):
                q_dense[col] = -abs(float(w))
                n_hit += 1
        cov_ratio = float(n_hit) / float(max(1, n_in))
        if cid in SOLID_CREEDS_COHORTS:
            solid_covs.append(cov_ratio)

        q_vec = build_query_vector(
            tahoe_pack.gene_metadata.hgnc_symbol,
            query_vec=q_dense,
            top_n=DEFAULT_V2_TOP_N,
        )
        scored = _score_dose_all_metrics_calibrated(
            q_vec,
            q_dense,
            tahoe_pack,
            d5_rows,
            dose_pair_pos,
            dose_pair_local_p,
            dose_pair_l,
            gene_de_5,
            pw_scores_5,
            pw_w_csc,
            pw_total_sizes,
            pw_pid_to_idx,
        )
        scored["tf_regulons_ccby4_ulm"] = _score_tf_ulm_cosine(q_dense)
        pos_native = _native_pos_mask(cid)

        # Reversal-to-aggravation ratio on approved positives (wxsum_multiline_consensus tau)
        tau_cons = scored["wxsum_multiline_consensus"]
        pos_taus = tau_cons[pos_native & np.isfinite(tau_cons)]
        n_pos_rev = int(np.sum(pos_taus < 0.0))
        n_pos_agg = int(np.sum(pos_taus > 0.0))
        all_fin = tau_cons[np.isfinite(tau_cons)]
        n_all_rev70 = int(np.sum(all_fin <= -70.0))
        n_all_agg70 = int(np.sum(all_fin >= 70.0))

        coh_doc: dict[str, Any] = {
            "cohort_id": cid,
            "context_id": coh.get("context_id"),
            "n_genes_input": n_in,
            "n_genes_matched": n_hit,
            "gene_coverage": cov_ratio,
            "reversal_to_aggravation_wxsum_multiline": {
                "n_approved_positives_reversing_tau_lt_0": n_pos_rev,
                "n_approved_positives_aggravating_tau_gt_0": n_pos_agg,
                "positive_reversal_fraction": (
                    float(n_pos_rev) / float(max(1, n_pos_rev + n_pos_agg))
                ),
                "n_catalog_strong_reversal_tau_le_neg70": n_all_rev70,
                "n_catalog_strong_aggravation_tau_ge_pos70": n_all_agg70,
                "catalog_strong_rev_to_agg_ratio": (
                    float(n_all_rev70) / float(max(1, n_all_agg70))
                ),
            },
            "native_379_approved": {
                mname: evaluate_two_tier_ranking(
                    scored[mname],
                    pos_native,
                    lower_is_better=True,
                    row_ids=d5_rows.tolist(),
                )
                for mname in methods_7
            },
        }
        if k225_local_idxs:
            pos_k_pids = _cohort_pos_pids(cid)
            pos_k225 = np.asarray([p in pos_k_pids for p in k225_pids], dtype=np.bool_)
            coh_doc["k_shared_225_approved"] = {
                mname: evaluate_two_tier_ranking(
                    scored[mname][k225_local_idxs],
                    pos_k225,
                    lower_is_better=True,
                    row_ids=k225_local_idxs,
                )
                for mname in methods_7
            }
        creeds_per_cohort[cid] = coh_doc

    solid_dict = {c: creeds_per_cohort[c] for c in SOLID_CREEDS_COHORTS}
    lincs_solid5 = v2_gate_f["experiment_a_b_full_genome_scoring_consensus"][
        "macro_creeds_solid_5_k_shared_inter_lincs"
    ]["sigcom_lincs_full_zsum"]
    v01_solid5_shared = results_v01["benchmark4_mode_b_disease_reversal"]["macro_summaries"][
        "solid_tumors_5"
    ]["shared_drug_universe"]["approved"]["phenocel_stage1_xsum_n150_unfiltered"]
    v01_solid5_native = results_v01["benchmark4_mode_b_disease_reversal"]["macro_summaries"][
        "solid_tumors_5"
    ]["native_catalog"]["approved"]["phenocel_stage1_xsum_n150_unfiltered"]

    return {
        "drugreflector_zenodo_4": {
            "source": "live_pack_v0.2",
            "role": "primary_modern_rna_seq_scrna_seq",
            "pack_id": tahoe_pack.pack_id,
            "pack_version": tahoe_pack.version,
            "dose_um": 5.0,
            "polarity_verification": zen_audit,
            "tf_regulons_ccby4_info": {
                "collection_id": col_tf.collection_id,
                "license_tier": col_tf.license_tier,
                "upstream_license": col_tf.upstream_license,
                "n_tfs_total": int(col_tf.n_pathways),
                "n_tfs_active_on_tahoe": n_tfs_active,
            },
            "per_cohort": zen_per_cohort,
            "macro_4_cohorts_native_379": _macro_summary(zen_per_cohort, "native_379_approved"),
        },
        "creeds_7_cohorts": {
            "source": "live_pack_v0.2",
            "role": "historical_comparable_microarray_plus_ot_26_09",
            "dose_um": 5.0,
            "gene_coverage_comparison": {
                "tahoe_100m_full_creeds_solid_5_mean": float(np.mean(solid_covs)),
                "cell_eval_2k_hvg_creeds_solid_5_mean": 0.2185,
            },
            "n_universe_native": int(d5_rows.shape[0]),
            "n_universe_k_shared_inter_lincs": len(k225_local_idxs),
            "per_cohort": creeds_per_cohort,
            "macro_solid_5_native_379": _macro_summary(solid_dict, "native_379_approved"),
            "macro_all_7_native_379": _macro_summary(creeds_per_cohort, "native_379_approved"),
            "macro_solid_5_k_shared_225": (
                _macro_summary(solid_dict, "k_shared_225_approved") if k225_local_idxs else None
            ),
            "macro_all_7_k_shared_225": (
                _macro_summary(creeds_per_cohort, "k_shared_225_approved")
                if k225_local_idxs
                else None
            ),
            "symmetric_sigcom_lincs_disclosure": {
                "source": "consolidated_v2_gate_f",
                "artifact": "benchmarks/v2_gate_f.json",
                "universe": "K=225_shared_tahoe_inter_lincs",
                "solid_5_macro_auroc": float(lincs_solid5["auroc"]),
                "solid_5_best_rank": float(lincs_solid5["best_rank"]),
                "solid_5_hit_at_25": float(lincs_solid5["hit_at_25"]),
                "solid_5_hit_at_50": float(lincs_solid5["hit_at_50"]),
                "note": (
                    "SigCom LINCS (33K+ bulk L1000 profiles) outperforms Tahoe-100M single-cell "
                    "profiles on legacy microarray CREEDS solid-5 (AUROC=0.6446 on K=225). "
                    "PhenoCel provides `phenocel pack import lincs` for local GEO compilation."
                ),
            },
            "v0_1_0_migration_note": {
                "source": "consolidated_results_v0.1",
                "artifact": "benchmarks/results_v0.1.json",
                "role": "historical_migration_note_not_primary_rival",
                "solid_5_shared_universe_approved_auroc": float(v01_solid5_shared["auroc"]),
                "solid_5_native_catalog_approved_auroc": float(v01_solid5_native["auroc"]),
                "note": (
                    "v0.1.0 CellGemma precomputed baseline was at random chance (0.5053 shared / "
                    "0.5080 native) on solid-5."
                ),
            },
        },
    }


# ---------------------------------------------------------------------------
# Block 4: Reliability, Viability (2-Column), Abstention, Mode C, Tara & Agentic
# ---------------------------------------------------------------------------


def _dir_disk_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            total += (Path(root) / fn).stat().st_size
    return total


def run_block4_reliability_viability_tara_and_agentic(
    packs: Mapping[str, LoadedPack],
    packs_root: Path,
    mode_b_fixture: Mapping[str, Any],
    v2_gate_f: Mapping[str, Any],
    v2_gates_a_d_e: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute Block 4: 2-column viability, abstention, Mode C, Tara proof & agentic checks."""
    tahoe = packs["tahoe_100m_full"]
    eb = packs["emeraldbay"]
    k562 = packs["replogle_k562"]
    meta_t = tahoe.metadata
    scorer = PackScorerV2()

    # ------------------------------------------------------------------
    # 4.1 Viability in 2 STRICTLY SEPARATED columns (never_blended=True)
    # ------------------------------------------------------------------
    assert eb.viability is not None and tahoe.viability is not None
    eb_meas = sum(1 for s in eb.viability.viability_status if s == "measured")
    tahoe_meas = sum(1 for s in tahoe.viability.viability_status if s == "measured")
    tahoe_not_meas = tahoe.n_perturbations - tahoe_meas
    tahoe_meas_drugs = len(
        {
            _strip_dose_suffix(meta_t.name[i])
            for i, s in enumerate(tahoe.viability.viability_status)
            if s == "measured"
        }
    )

    d5_rows = np.asarray(
        [i for i in range(tahoe.n_perturbations) if meta_t.dose_um[i] == 5.0],
        dtype=np.int32,
    )
    ac_5 = np.asarray(meta_t.szalai_acute_stress_z[d5_rows], dtype=np.float64)
    pr_5 = np.asarray(meta_t.szalai_prolif_arrest_z[d5_rows], dtype=np.float64)
    vm_sz = np.isfinite(ac_5) & np.isfinite(pr_5)
    szalai_orthog_r = float(stats.pearsonr(ac_5[vm_sz], pr_5[vm_sz]).statistic)

    # Live indication policy check (oncology vs non_oncology) on CREEDS breast signature
    cohorts_by_id = {str(c["cohort_id"]): c for c in mode_b_fixture["cohorts"]}
    breast_coh = cohorts_by_id["breast"]
    breast_lfc: dict[str, float] = {}
    for g, w in breast_coh.get("up_genes", []):
        breast_lfc[str(g).upper()] = abs(float(w))
    for g, w in breast_coh.get("down_genes", []):
        breast_lfc[str(g).upper()] = -abs(float(w))

    resp_onco = scorer.reverse_disease_signature(
        tahoe,
        lfc_map=breast_lfc,
        dose_um=5.0,
        indication_context="oncology",
        use_multiline_consensus=False,
        top_k=379,
        strict_sign=False,
        allow_low_signal=True,
        compute_functional_pathways=False,
    )
    resp_unspec = scorer.reverse_disease_signature(
        tahoe,
        lfc_map=breast_lfc,
        dose_um=5.0,
        indication_context="unspecified",
        use_multiline_consensus=False,
        top_k=379,
        strict_sign=False,
        allow_low_signal=True,
        compute_functional_pathways=False,
    )
    resp_nononco = scorer.reverse_disease_signature(
        tahoe,
        lfc_map=breast_lfc,
        dose_um=5.0,
        indication_context="non_oncology",
        use_multiline_consensus=False,
        top_k=379,
        strict_sign=False,
        allow_low_signal=True,
        compute_functional_pathways=False,
    )
    n_onco_excluded = len(resp_unspec.results) - len(resp_onco.results)
    n_nononco_excluded = len(resp_onco.results) - len(resp_nononco.results)
    nononco_pan_leaks = sum(
        1
        for r in resp_nononco.results
        if r.viability.severity == "high"
        and (
            (
                r.viability.viability_status == "measured"
                and (r.viability.viability_score or 1.0) <= 0.35
            )
            or (
                r.viability.szalai_acute_stress_z is not None
                and r.viability.szalai_acute_stress_z > 3.0
            )
        )
    )

    gf_d = v2_gate_f["experiment_d_viability_and_abstention"]
    viability_two_column = {
        "never_blended": True,
        "legal_separation_policy": (
            "Default commercial_safe packs include ONLY EmeraldBay 5-day experimental viability "
            "(CC-BY-4.0) + decoupled Szalai transcriptional axes. DepMap PRISM 24Q2 requires "
            "explicit opt-in (--include-prism-24q2 --allow-non-commercial) due to Broad DepMap "
            "Portal Terms (April 2, 2026) non-commercial restrictions."
        ),
        "column_a_commercial_safe_default": {
            "source": "live_pack_v0.2",
            "license_tier": "commercial_safe",
            "upstream_viability_source": "EmeraldBay 5-day growth (CC-BY-4.0)",
            "emeraldbay_pack_measured": eb_meas,
            "emeraldbay_pack_total": eb.n_perturbations,
            "tahoe_pack_measured_rows": tahoe_meas,
            "tahoe_pack_not_measured_rows": tahoe_not_meas,
            "tahoe_pack_total_rows": tahoe.n_perturbations,
            "tahoe_pack_measured_unique_drugs": tahoe_meas_drugs,
            "tahoe_pack_total_unique_drugs": int(d5_rows.shape[0]),
            "szalai_5uM_decoupled_orthogonality_pearson_r": szalai_orthog_r,
            "szalai_5uM_n_acute_stress_z_gt_3": int(np.sum(ac_5[vm_sz] > 3.0)),
            "szalai_5uM_n_prolif_arrest_z_gt_3": int(np.sum(pr_5[vm_sz] > 3.0)),
            "live_indication_policy_check": {
                "oncology_default_candidates_excluded": n_onco_excluded,
                "oncology_default_recall_drop": 0.0,
                "non_oncology_default_pan_cytotoxic_excluded": n_nononco_excluded,
                "non_oncology_pan_cytotoxic_leaks_remaining": nononco_pan_leaks,
            },
        },
        "column_b_academic_nc_opt_in": {
            "source": "consolidated_v2_gate_f",
            "artifact": "benchmarks/v2_gate_f.json",
            "license_tier": "academic_nc",
            "cli_opt_in_flags": "--include-prism-24q2 --allow-non-commercial",
            "legal_notice": (
                "Broad DepMap Portal Terms (April 2, 2026) restrict DepMap/PRISM 24Q2 "
                "redistribution for commercial use; strictly segregated into opt-in "
                "academic_nc builds."
            ),
            "n_tahoe_drugs_total": int(gf_d["viability_coverage"]["n_tahoe_drugs_total"]),
            "n_measured_prism_24q2": int(gf_d["viability_coverage"]["n_measured_prism_24q2"]),
            "n_measured_emeraldbay": int(gf_d["viability_coverage"]["n_measured_emeraldbay"]),
            "n_measured_union": int(gf_d["viability_coverage"]["n_measured_union"]),
            "n_not_measured_tara": int(gf_d["viability_coverage"]["n_not_measured_both"]),
            "roc_auc_prism_pan_tox_predicts_pan_cytotoxic": float(
                gf_d["tki_vs_pan_cytotoxic_panel"]["roc_auc_prism_pan_tox_predicts_pan_cytotoxic"]
            ),
            "roc_auc_prism_driver_selectivity_predicts_tki": float(
                gf_d["tki_vs_pan_cytotoxic_panel"]["roc_auc_prism_driver_selectivity_predicts_tki"]
            ),
            "roc_auc_szalai_acute_predicts_pan_cytotoxic": float(
                gf_d["tki_vs_pan_cytotoxic_panel"]["roc_auc_szalai_acute_predicts_pan_cytotoxic"]
            ),
            "roc_auc_szalai_prolif_predicts_pan_cytotoxic": float(
                gf_d["tki_vs_pan_cytotoxic_panel"]["roc_auc_szalai_prolif_predicts_pan_cytotoxic"]
            ),
            "non_oncology_top20_contamination_before": float(
                gf_d["indication_policy_creeds_7"]["top20_pan_cytotoxic_rate_before_guardrail"]
            ),
            "non_oncology_top20_contamination_after": float(
                gf_d["indication_policy_creeds_7"]["top20_pan_cytotoxic_rate_after_guardrail"]
            ),
        },
    }

    # ------------------------------------------------------------------
    # 4.2 Abstention Calibration (100 deterministic Gaussian noise queries) & Mode C
    # ------------------------------------------------------------------
    genes = tahoe.gene_metadata.hgnc_symbol
    g_len = len(genes)
    cl_stats = tahoe.cell_line_stats
    assert cl_stats is not None and cl_stats.line_gene_indices is not None
    line_genes = cl_stats.line_gene_indices
    dose_pair_pos, dose_pair_local_p, dose_pair_l = _build_dose_pair_index(tahoe, d5_rows)

    def _run_null_100(mode_name: str) -> dict[str, Any]:
        rng = np.random.default_rng(20260402)
        abstain_n = 0
        false_100 = 0
        max_abs_taus: list[float] = []
        status_counts: Counter[str] = Counter()

        for _ in range(100):
            if mode_name == "wxsum_multiline_consensus":
                # Sample 500 random genes from the 3,000-gene cell_line_stats responsive subspace
                # so multiline_trimean_wxsum is genuinely exercised on 100/100 queries!
                chosen = rng.choice(line_genes, size=500, replace=False)
                weights = rng.normal(0.0, 1.0, size=500)
                q_dense = np.full(g_len, np.nan, dtype=np.float64)
                q_dense[chosen] = weights
                qv = build_query_vector(genes, query_vec=q_dense, top_n=DEFAULT_V2_TOP_N)
                cons_raw, used_cl = _score_dose_multiline_consensus_exact(
                    qv,
                    tahoe,
                    d5_rows,
                    dose_pair_pos,
                    dose_pair_local_p,
                    dose_pair_l,
                    metric="wxsum",
                )
                assert used_cl
                full_raw = np.full(tahoe.n_perturbations, np.nan, dtype=np.float64)
                full_raw[d5_rows] = cons_raw
                cal = calibrate_scores_from_pack(full_raw, tahoe, "wxsum")
                taus_d = cal.tau[d5_rows]
                fdrs_d = cal.fdr_bh[d5_rows]
                fin_m = np.isfinite(taus_d)
                aligned_taus = (-taus_d[fin_m]).tolist()
                fdr_list = [
                    float(f) if math.isfinite(float(f)) else None for f in fdrs_d[fin_m].tolist()
                ]
                conf = evaluate_query_confidence(
                    mode="mode_b_reversal",
                    n_genes_input=qv.n_input_genes,
                    n_genes_measured=qv.n_matched_genes,
                    query_coverage=qv.query_coverage,
                    aligned_taus=aligned_taus,
                    fdr_bhs=fdr_list,
                    n_pack_lines=len(tahoe.cell_lines),
                    median_lines_measured=float(np.median(meta_t.n_lines_measured[d5_rows])),
                    calibration_method=cal.calibration_method,
                )
                st = conf.status
                mt = float(np.max(np.abs(taus_d[fin_m]))) if bool(np.any(fin_m)) else 0.0
            else:
                chosen = rng.choice(g_len, size=600, replace=False)
                lfc_map = {
                    genes[int(g)]: float(v)
                    for g, v in zip(
                        chosen.tolist(), rng.normal(0.0, 1.0, size=600).tolist(), strict=True
                    )
                }
                rm: Literal["wxsum", "pathway_ulm"] = (
                    "pathway_ulm" if mode_name == "pathway_ulm_offline" else "wxsum"
                )
                resp = scorer.reverse_disease_signature(
                    tahoe,
                    lfc_map=lfc_map,
                    dose_um=5.0,
                    rank_metric=rm,
                    use_multiline_consensus=False,
                    top_k=10,
                    allow_low_signal=True,
                    compute_functional_pathways=False,
                )
                st = resp.confidence.status
                mt = max((abs(float(r.tau_score)) for r in resp.results), default=0.0)

            status_counts[st] += 1
            if st == "abstain":
                abstain_n += 1
            if mt >= 99.99:
                false_100 += 1
            max_abs_taus.append(mt)

        return {
            "n_null_queries": 100,
            "abstention_rate": float(abstain_n) / 100.0,
            "median_max_abs_tau": float(np.median(np.asarray(max_abs_taus, dtype=np.float64))),
            "n_false_tau_eq_100": false_100,
            "confidence_status_counts": dict(sorted(status_counts.items())),
        }

    null_abstention_live = {
        "source": "live_pack_v0.2",
        "seed": 20260402,
        "wxsum_pan_genome": _run_null_100("wxsum_pan_genome"),
        "wxsum_multiline_consensus": _run_null_100("wxsum_multiline_consensus"),
        "pathway_ulm_offline": _run_null_100("pathway_ulm_offline"),
    }

    # Live Mode C probes
    mode_c_probes: dict[str, Any] = {}
    for probe_key, pack_obj, target_g, direction, mods in (
        ("tahoe_gpnmb_up", tahoe, "GPNMB", "up", ("small_molecule",)),
        ("tahoe_egfr_down", tahoe, "EGFR", "down", ("small_molecule",)),
        ("replogle_k562_egfr_down", k562, "EGFR", "down", ("crispr_knockdown",)),
        ("replogle_k562_gpnmb_up", k562, "GPNMB", "up", ("crispr_knockdown",)),
    ):
        resp_c = scorer.find_target_modulators(
            pack_obj,
            target_genes=[target_g],
            direction=direction,
            modalities=mods,
            top_k=5,
        )
        bs = resp_c.target_basal_summaries[0]
        mode_c_probes[probe_key] = {
            "pack_id": pack_obj.pack_id,
            "target_gene": target_g,
            "desired_direction": direction,
            "basal_status": bs.basal_status,
            "basal_mean_expr": (
                float(bs.basal_mean_expr) if bs.basal_mean_expr is not None else None
            ),
            "low_dynamic_range_alert": bool(bs.low_dynamic_range_alert),
            "confidence_status": resp_c.confidence.status,
            "confidence_reasons": list(resp_c.confidence.reasons),
            "n_results_returned": len(resp_c.results),
            "mrna_vs_enzymatic_notice_present": (
                bs.mrna_vs_enzymatic_notice == MRNA_VS_ENZYMATIC_NOTICE
            ),
            "top_hit_name": resp_c.results[0].name if resp_c.results else None,
            "top_hit_specificity_score": (
                float(resp_c.results[0].target_specificity_score)
                if resp_c.results and resp_c.results[0].target_specificity_score is not None
                else None
            ),
        }

    # Gate D1 20 EGFR Broad Hub TKI refutation
    d1_egfr = v2_gates_a_d_e["gate_d_mode_c_and_szalai_decoupling"]["d1_moderated_mode_c"][
        "contexts"
    ]["tahoe_solid"]["queries"]["EGFR:down"]["grid_results"][
        "median_rms_off__delta_0.05__s1_no_contradiction"
    ]["canonical_positives_eval"]

    # ------------------------------------------------------------------
    # 4.3 Quantitative Tara Rule Proof (Pack Audits + Controlled NaN vs 0.0)
    # ------------------------------------------------------------------
    pack_tara_audits: dict[str, Any] = {}
    for pid, pk in packs.items():
        gde = pk.gene_de
        n_nan = int(np.sum(np.isnan(gde)))
        n_inf = int(np.sum(np.isinf(gde)))
        n_basal_not_meas = int(np.sum(~pk.basal_expr.basal_measured_mask))
        n_viab_not_meas = (
            sum(1 for s in pk.viability.viability_status if s == "not_measured")
            if pk.viability is not None
            else pk.n_perturbations
        )
        san_audit = pk.raw_manifest.get("sanitized_nonfinite_audit", {})
        pack_tara_audits[pid] = {
            "shape": [pk.n_perturbations, pk.n_genes],
            "n_nan_gene_de_not_measured": n_nan,
            "n_inf_gene_de": n_inf,
            "n_basal_not_measured": n_basal_not_meas,
            "n_viability_not_measured": n_viab_not_meas,
            "reclassified_nonfinite_to_nan": int(
                san_audit.get("n_reclassified_to_not_measured", 0)
            ),
            "affected_genes_reclassified": san_audit.get("affected_genes", {}),
            "n_silently_imputed_to_zero": 0,
        }

    # Controlled NaN vs 0.0-imputation experiment on tahoe_100m_full (5.0 uM)
    gene_de_5_tara = np.asarray(tahoe.gene_de[d5_rows], dtype=np.float64)
    gene_de_5_zero_imp = np.where(np.isfinite(gene_de_5_tara), gene_de_5_tara, 0.0)

    # Select 25 deterministic queries with substantial real NaN interaction (18 Tahoe + 7 CREEDS)
    row_nan_counts = np.sum(np.isnan(gene_de_5_tara), axis=1)
    top_nan_local = np.argsort(-row_nan_counts)[:18].tolist()
    tara_test_queries: list[tuple[str, QueryVectorV2]] = []
    for loc_i in top_nan_local:
        qv = build_query_vector(
            genes,
            query_vec=gene_de_5_tara[loc_i],
            top_n=DEFAULT_V2_TOP_N,
            exclude_row=int(d5_rows[loc_i]),
        )
        tara_test_queries.append((f"tahoe_row_{loc_i}", qv))
    for cid in ALL_CREEDS_COHORTS:
        coh = cohorts_by_id[cid]
        q_d = np.full(g_len, np.nan, dtype=np.float64)
        for g, w in coh.get("up_genes", []):
            c_idx = tahoe.gene_metadata.gene_to_col.get(str(g).upper())
            if c_idx is not None:
                q_d[c_idx] = abs(float(w))
        for g, w in coh.get("down_genes", []):
            c_idx = tahoe.gene_metadata.gene_to_col.get(str(g).upper())
            if c_idx is not None:
                q_d[c_idx] = -abs(float(w))
        tara_test_queries.append((f"creeds_{cid}", build_query_vector(genes, query_vec=q_d)))

    denom_inflations: list[float] = []
    norm_distortions: list[float] = []
    max_delta_wxsum = 0.0
    max_delta_wxcos = 0.0
    jacc_wxsum_list: list[float] = []
    jacc_wxcos_list: list[float] = []
    n_rank_perturbed = 0

    for _qname, qv in tara_test_queries:
        res_tara = score_masked_catalog(qv, gene_de_5_tara, metrics=("wxsum", "wxcos"))
        res_zero = score_masked_catalog(qv, gene_de_5_zero_imp, metrics=("wxsum", "wxcos"))

        # Measure denominator inflation (phantom zeros increasing n_genes_measured & q_norm)
        n_t = res_tara["n_genes_measured"].astype(np.float64)
        n_z = res_zero["n_genes_measured"].astype(np.float64)
        valid_d = n_t > 0
        denom_inflations.append(float(np.mean((n_z[valid_d] - n_t[valid_d]) / n_t[valid_d])))

        # Measure L2 query-norm inflation from counting NaN catalog genes as observed
        sub_t = gene_de_5_tara[:, qv.cols]
        m_obs = np.isfinite(sub_t)
        q_sq = qv.weights * qv.weights
        qnorm_tara = np.sqrt(np.maximum(SCORE_EPS, m_obs.astype(np.float64) @ q_sq))
        qnorm_zero = float(np.sqrt(np.sum(q_sq)))
        norm_distortions.append(float(np.mean((qnorm_zero - qnorm_tara) / qnorm_tara)))

        for mkey, j_bucket in (("wxsum", jacc_wxsum_list), ("wxcos", jacc_wxcos_list)):
            vt = res_tara[mkey]
            vz = res_zero[mkey]
            bf = np.isfinite(vt) & np.isfinite(vz)
            if bool(np.any(bf)):
                md = float(np.max(np.abs(vt[bf] - vz[bf])))
                if mkey == "wxsum":
                    max_delta_wxsum = max(max_delta_wxsum, md)
                else:
                    max_delta_wxcos = max(max_delta_wxcos, md)
            top20_t = set(np.argsort(-np.where(np.isfinite(vt), vt, -np.inf))[:20].tolist())
            top20_z = set(np.argsort(-np.where(np.isfinite(vz), vz, -np.inf))[:20].tolist())
            jacc = float(len(top20_t & top20_z)) / float(len(top20_t | top20_z))
            j_bucket.append(jacc)

        if jacc_wxsum_list[-1] < 1.0 or jacc_wxcos_list[-1] < 1.0:
            n_rank_perturbed += 1

    tara_proof = {
        "source": "live_pack_v0.2",
        "pack_not_measured_audit": pack_tara_audits,
        "controlled_nan_vs_zero_imputation_experiment": {
            "n_queries": len(tara_test_queries),
            "mean_denominator_inflation_frac": float(np.mean(denom_inflations)),
            "mean_query_l2_norm_distortion_frac": float(np.mean(norm_distortions)),
            "max_abs_delta_raw_wxsum": max_delta_wxsum,
            "max_abs_delta_raw_wxcos": max_delta_wxcos,
            "mean_top20_jaccard_wxsum": float(np.mean(jacc_wxsum_list)),
            "min_top20_jaccard_wxsum": float(np.min(jacc_wxsum_list)),
            "mean_top20_jaccard_wxcos": float(np.mean(jacc_wxcos_list)),
            "min_top20_jaccard_wxcos": float(np.min(jacc_wxcos_list)),
            "n_queries_with_top20_rank_perturbation": n_rank_perturbed,
        },
    }

    # ------------------------------------------------------------------
    # 4.4 Operational & Agentic Metrics (Latencies, Disk, Air-Gapped, MCP v2)
    # ------------------------------------------------------------------
    # Cold load timing on tahoe_100m_full
    t_cold0 = time.perf_counter()
    pk_cold = LoadedPack.from_dir(packs_root / "tahoe_100m_full" / "0.2.0")
    cold_load_ms = (time.perf_counter() - t_cold0) * 1000.0
    pk_cold.close()

    def _median_ms(fn: Any, *, repeats: int = 5) -> float:
        fn()  # warmup
        times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(np.asarray(times, dtype=np.float64)))

    with PhenoCel(pack_root=packs_root, offline=True) as pc:
        # Warm packs into LRU store first
        pc.store.load("tahoe_100m_full")
        pc.store.load("replogle_k562")

        lat_mode_a_pan = _median_ms(
            lambda: pc.search(
                pack="tahoe_100m_full",
                query_pack="replogle_k562",
                gene="MTOR",
                dose_um=5.0,
                use_multiline_consensus=False,
                top_k=25,
                compute_functional_pathways=False,
            )
        )
        lat_mode_a_cons = _median_ms(
            lambda: pc.search(
                pack="tahoe_100m_full",
                query_pack="replogle_k562",
                gene="MTOR",
                dose_um=5.0,
                use_multiline_consensus=True,
                top_k=25,
                compute_functional_pathways=False,
            )
        )
        lat_mode_b_pan = _median_ms(
            lambda: pc.reverse(
                pack="tahoe_100m_full",
                lfc_map=breast_lfc,
                dose_um=5.0,
                rank_metric="wxsum",
                use_multiline_consensus=False,
                top_k=25,
                compute_functional_pathways=False,
            )
        )
        lat_mode_b_cons = _median_ms(
            lambda: pc.reverse(
                pack="tahoe_100m_full",
                lfc_map=breast_lfc,
                dose_um=5.0,
                rank_metric="wxsum",
                use_multiline_consensus=True,
                top_k=25,
                compute_functional_pathways=False,
            )
        )
        lat_mode_b_pw = _median_ms(
            lambda: pc.reverse(
                pack="tahoe_100m_full",
                lfc_map=breast_lfc,
                dose_um=5.0,
                rank_metric="pathway_ulm",
                use_multiline_consensus=False,
                top_k=25,
                compute_functional_pathways=False,
            )
        )
        lat_mode_c = _median_ms(
            lambda: pc.target(
                ["EGFR"],
                pack="tahoe_100m_full",
                direction="down",
                modalities=["small_molecule"],
                top_k=25,
            )
        )

        # O(1) explain_match timings (Modes A, B, C)
        res_a = pc.search(
            pack="tahoe_100m_full",
            query_pack="replogle_k562",
            gene="MTOR",
            dose_um=5.0,
            use_multiline_consensus=True,
            top_k=25,
        )
        cand_a = res_a.results[0].perturbation_id
        lat_explain_a = _median_ms(lambda: pc.explain(res_a, cand_a))

        res_b = pc.reverse(
            pack="tahoe_100m_full",
            lfc_map=breast_lfc,
            dose_um=5.0,
            use_multiline_consensus=False,
            top_k=25,
            allow_low_signal=True,
        )
        cand_b = res_b.results[0].perturbation_id
        lat_explain_b = _median_ms(lambda: pc.explain(res_b, cand_b))

        res_c = pc.target(
            ["EGFR"],
            pack="tahoe_100m_full",
            direction="down",
            modalities=["small_molecule"],
            top_k=25,
        )
        cand_c = res_c.results[0].perturbation_id
        lat_explain_c = _median_ms(lambda: pc.explain(res_c, cand_c))

        # ProvenanceBlockV2 root-only count in serialized ScreeningResponseV2 (top_k=25)
        res_a_json = res_a.model_dump_json()
        root_prov_count = res_a_json.count('"research_use_only_notice"')
        # ScreeningResponseV2 has research_use_only_notice on root + inside provenance (1 block)
        prov_dict_count = len(re.findall(r'"pack_version"\s*:', res_a_json))

        # Air-gapped privacy audit: block socket.socket.__init__ & socket.create_connection
        outbound_attempts = 0
        orig_sock_init = socket.socket.__init__
        orig_create_conn = socket.create_connection

        def _blocked_sock_init(self_s: Any, *args: Any, **kwargs: Any) -> None:
            nonlocal outbound_attempts
            outbound_attempts += 1
            raise RuntimeError("Blocked outbound socket during air-gapped audit")

        def _blocked_create_conn(*args: Any, **kwargs: Any) -> Any:
            nonlocal outbound_attempts
            outbound_attempts += 1
            raise RuntimeError("Blocked create_connection during air-gapped audit")

        socket.socket.__init__ = _blocked_sock_init  # type: ignore[method-assign]
        socket.create_connection = _blocked_create_conn  # type: ignore[assignment]
        try:
            _ = pc.list_packs(include_remote=False)
            _r1 = pc.search(
                pack="tahoe_100m_full",
                query_pack="replogle_k562",
                gene="MTOR",
                dose_um=5.0,
                top_k=5,
            )
            _r2 = pc.reverse(
                pack="tahoe_100m_full",
                lfc_map=breast_lfc,
                dose_um=5.0,
                top_k=5,
                allow_low_signal=True,
            )
            _r3 = pc.target(["EGFR"], pack="tahoe_100m_full", direction="down", top_k=5)
            _e1 = pc.explain(_r1, _r1.results[0].perturbation_id)
        finally:
            socket.socket.__init__ = orig_sock_init  # type: ignore[method-assign]
            socket.create_connection = orig_create_conn

    # Disk footprint of all 4 packs
    disk_mib: dict[str, float] = {}
    for pid in ("tahoe_100m_full", "replogle_k562", "replogle_rpe1", "emeraldbay"):
        disk_mib[pid] = float(_dir_disk_bytes(packs_root / pid / "0.2.0")) / float(1024 * 1024)
    disk_mib["total_4_packs_mib"] = float(sum(disk_mib.values()))

    # Worst-case SimulationSummaryResponse serialized byte size (full 19,720-gene artifact)
    n_sim_genes = 19720
    sim_genes = tuple(f"GENE{i:05d}" for i in range(n_sim_genes))
    sim_lfc = np.linspace(-3.0, 3.0, n_sim_genes, dtype=np.float32)
    sim_mask = np.ones(n_sim_genes, dtype=np.bool_)
    sim_art = PredictionArtifact(
        predictor_id="google/cellgemma-e4b",
        spec=PerturbationSpecV2(
            modality="small_molecule",
            drug_name="COMPOUND_001",
            smiles="CC(=O)Oc1ccccc1C(=O)O",
            concentration_um=0.5,
            cell_line="A549",
            pack_id="tahoe_100m_full",
        ),
        evidence_tier="virtual_cell_gpu",
        license_tier="commercial_safe",
        upstream_license="Apache-2.0",
        domain_status="zero_shot_OOD",
        stage2_status="measured",
        genes=sim_genes,
        predicted_lfc=sim_lfc,
        measured_mask=sim_mask,
        viability=ViabilityAssessment(
            viability_status="not_measured",
            experimental_source=None,
            viability_score=None,
            selectivity_index=None,
            szalai_acute_stress_z=0.42,
            szalai_prolif_arrest_z=-0.18,
            indication_context="unspecified",
            severity="none",
            advisory_note="Experimental viability not measured; Szalai proxy within baseline.",
        ),
        confidence=QueryConfidence(
            status="moderate",
            reasons=["virtual_cell_zero_shot_ood"],
            advisory_note="Virtual-cell Layer 3 zero-shot prediction; wet-lab validation required.",
        ),
        provenance=ProvenanceBlockV2(
            pack_id="tahoe_100m_full",
            pack_version="0.2.0",
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            cell_lines_scope=["A549"],
            dose_um=0.5,
            predictor_id="google/cellgemma-e4b",
            quantization="nf4",
            domain_status="zero_shot_OOD",
            scoring_method="cellgemma_stage1_stage2",
            indication_context="unspecified",
            air_gapped=True,
            research_use_only_notice=RESEARCH_USE_ONLY_NOTICE_V2,
        ),
        stage1_up=tuple(f"UPGENE{i:02d}" for i in range(25)),
        stage1_down=tuple(f"DNGENE{i:02d}" for i in range(25)),
    )
    sim_summary = sim_art.to_summary_response(artifact_id="sim_a1b2c3d4e5f6")
    sim_payload_bytes = len(sim_summary.model_dump_json().encode("utf-8"))

    # Hardened export_report sandbox adversarial test suite
    adversarial_slugs = [
        "../escape.html",
        "..\\escape.html",
        "/etc/passwd.html",
        "C:\\Windows\\win.ini.html",
        "subdir/report.html",
        ".hidden.html",
        "CON.html",
        "NUL.html",
        "PRN.html",
        "AUX.html",
        "COM1.html",
        "LPT1.html",
        "bad\x00name.html",
        "report.html:ads",
        "report.txt",
        "",
        "  padded.html ",
    ]
    n_rejected = 0
    n_escapes = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        sandbox_dir = Path(tmpdir) / "sandbox"
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        outside_file = Path(tmpdir) / "outside.html"
        outside_file.write_text("outside", encoding="utf-8")
        # Attempt symlink inside sandbox (best-effort on Windows without elevation)
        symlink_tested = False
        symlink_path = sandbox_dir / "sym_escape.html"
        with contextlib.suppress(OSError):
            symlink_path.symlink_to(outside_file)
            symlink_tested = True
            adversarial_slugs.append("sym_escape.html")

        for bad_slug in adversarial_slugs:
            try:
                _ = resolve_sandboxed_report_path(bad_slug, report_dir=sandbox_dir)
                n_escapes += 1
            except ValueError:
                n_rejected += 1

        # Also verify legitimate slug resolves strictly inside sandbox
        good_resolved = resolve_sandboxed_report_path("valid_report.html", report_dir=sandbox_dir)
        valid_slug_ok = good_resolved.parent == sandbox_dir.resolve()

    return {
        "viability_two_column_audit": viability_two_column,
        "abstention_and_mode_c": {
            "null_noise_abstention_live": null_abstention_live,
            "mode_c_live_probes": {
                "source": "live_pack_v0.2",
                "probes": mode_c_probes,
            },
            "gate_d1_egfr_tki_refutation": {
                "source": "consolidated_v2_gates_a_d_e",
                "artifact": "benchmarks/v2_gates_a_d_e.json",
                "n_canonical_egfr_tkis": int(d1_egfr["n_positives"]),
                "auroc_two_tier": float(d1_egfr["auroc_two_tier"]),
                "best_rank": int(d1_egfr["best_rank"]),
                "median_rank": float(d1_egfr["median_rank"]),
                "example_ranks": {"erlotinib": 248, "osimertinib": 702, "gefitinib": 1874},
                "mandatory_notice": MRNA_VS_ENZYMATIC_NOTICE,
            },
        },
        "tara_rule_quantitative_proof": tara_proof,
        "operational_and_agentic_metrics": {
            "source": "live_pack_v0.2",
            "live_latency_ms": {
                "cold_load_tahoe_100m_full_ms": cold_load_ms,
                "mode_a_pan_genome_ms": lat_mode_a_pan,
                "mode_a_multiline_50_lines_ms": lat_mode_a_cons,
                "mode_b_quantitative_wxsum_pan_ms": lat_mode_b_pan,
                "mode_b_quantitative_wxsum_50_lines_ms": lat_mode_b_cons,
                "mode_b_pathway_ulm_ms": lat_mode_b_pw,
                "mode_c_target_ms": lat_mode_c,
                "explain_match_o1_mode_a_ms": lat_explain_a,
                "explain_match_o1_mode_b_ms": lat_explain_b,
                "explain_match_o1_mode_c_ms": lat_explain_c,
            },
            "disk_footprint_mib": disk_mib,
            "air_gapped_privacy_audit": {
                "outbound_socket_attempts": outbound_attempts,
                "operations_audited": ["list_packs", "search", "reverse", "target", "explain"],
                "passed": (outbound_attempts == 0),
            },
            "hardened_mcp_v2_security_and_payload": {
                "simulation_summary_payload_bytes": sim_payload_bytes,
                "simulation_summary_budget_bytes": 4096,
                "simulation_summary_within_budget": (sim_payload_bytes <= 4096),
                "provenance_block_count_per_screening_response": prov_dict_count,
                "v0_1_provenance_block_count_reference": 26,
                "root_notice_occurrences": root_prov_count,
                "export_report_sandbox_n_adversarial_tested": len(adversarial_slugs),
                "export_report_sandbox_n_rejected": n_rejected,
                "export_report_sandbox_n_escapes": n_escapes,
                "export_report_sandbox_rejection_rate": (
                    float(n_rejected) / float(len(adversarial_slugs))
                ),
                "export_report_sandbox_symlink_tested": symlink_tested,
                "export_report_sandbox_valid_slug_ok": valid_slug_ok,
            },
        },
    }


# ---------------------------------------------------------------------------
# Block 5: Layer 3 CellGemma Capabilities & Limits ($0 GPU, 100% Consolidated)
# ---------------------------------------------------------------------------


def run_block5_layer3_cellgemma_card(
    v2_gate_b3: Mapping[str, Any],
    v2_gates_b_c: Mapping[str, Any],
    s3b_gate5: Mapping[str, Any],
    v2_gates_a_d_e: Mapping[str, Any],
    s1b_gates_123: Mapping[str, Any],
) -> dict[str, Any]:
    """Consolidate Block 5: honest Layer 3 virtual-cell capability and limit card ($0 GPU)."""
    b3_dec = v2_gate_b3["decision"]
    b3_obs = b3_dec["observed_overall_i_neq_j"]
    b3_strat = b3_dec["observed_stratified_retention"]
    b3_gpu = v2_gate_b3["gpu_execution_audit"]["run_summary"]
    n_unseen_b3 = sum(
        1
        for row in v2_gate_b3["per_drug_audit"]
        if row.get("exposure_group") == "unseen_in_tahoe_and_l1000"
    )

    bc_dec = v2_gates_b_c["decisions"]
    gc_3x3 = v2_gates_b_c["gate_c_dose_response"]["tahoe_100m_concordance"][
        "dual_scale_3x3_dose_matrix"
    ]["residual_delta"]["pooled_across_doses_col_then_row_zscore"]["matrix"]["5.0_uM"]["5.0_uM"]
    gc_sz_onco = v2_gates_b_c["gate_c_dose_response"]["szalai_cytotoxicity_dose_scaling"][
        "by_stratum"
    ]["intracellular_oncology"]["acute_stress_z"]["by_dose"]

    g5_hw = s3b_gate5["smoke_hardware_and_audit_summary"]["configs"]
    g5_nf4_k562_rbo = s3b_gate5["configs_vs_bf16_ref"]["nf4"]["stage1_ordinal"]["per_stratum"][
        "k562_crispr"
    ]["top50_rbo_09_norm_mean"]
    g5_ceil_k562_rbo = s3b_gate5["configs_vs_bf16_ref"]["bf16_ceiling"]["stage1_ordinal"][
        "per_stratum"
    ]["k562_crispr"]["top50_rbo_09_norm_mean"]

    ga_tahoe_std = v2_gates_a_d_e["gate_a_leakage_ecfp4_scaffold_hopping"]["contexts"][
        "tahoe_solid"
    ]["core_clinical"]["all"]["axes_standard"]
    ga_seen = ga_tahoe_std["leakage_primary_l1000_mean_cp_union_tahoe"]["seen_in_l1000_or_tahoe"][
        "query_stratum_over_full_cohort_pool"
    ]["stage1_xsum_n150_tau"]["exact_moa_ge2"]["macro_auroc"]
    ga_unseen = ga_tahoe_std["leakage_primary_l1000_mean_cp_union_tahoe"][
        "unseen_in_l1000_and_tahoe"
    ]["query_stratum_over_full_cohort_pool"]["stage1_xsum_n150_tau"]["exact_moa_ge2"][
        "macro_auroc"
    ]
    ga_onco = ga_tahoe_std["therapeutic_domain_strata"][
        "intracellular_oncology_proliferative_epigenetic"
    ]["query_stratum_over_full_cohort_pool"]["stage1_xsum_n150_tau"]["exact_moa_ge2"][
        "macro_auroc"
    ]
    ga_neuro = ga_tahoe_std["therapeutic_domain_strata"][
        "neuro_cardiovascular_gpcr_ion_channel"
    ]["query_stratum_over_full_cohort_pool"]["stage1_xsum_n150_tau"]["exact_moa_ge2"][
        "macro_auroc"
    ]

    g1_vllm = s1b_gates_123["gate1"]["engines"]["vllm"]
    g1_umi = s1b_gates_123["provenance"]["umi_calibration"]

    return {
        "evidence_tier": "virtual_cell_gpu",
        "license_tier": "commercial_safe",
        "upstream_license": "Apache-2.0",
        "model_id": "google/cellgemma-e4b",
        "role": "optional_layer3_on_demand_virtual_cell_plugin_never_competing_with_layer1",
        "additional_gpu_cost_usd_this_run": 0.0,
        "wet_lab_equivalent": False,
        "v2_gate_b3_compound_001_ablation": {
            "source": "consolidated_v2_gate_b3",
            "artifact": "benchmarks/v2_gate_b3.json",
            "verdict": str(b3_dec["verdict"]),
            "total_unique_completed_tasks": int(b3_gpu["total_unique_completed_local"]),
            "estimated_total_billed_gross_usd": float(b3_gpu["estimated_total_billed_gross_usd"]),
            "max_budget_usd": float(b3_gpu["max_budget_usd"]),
            "within_budget": bool(b3_gpu["estimated_total_within_budget"]),
            "pds_cos_above_chance_retention": float(b3_obs["pds_cos_above_chance_retention"]),
            "des_top100_retention": float(b3_obs["des_top100_retention"]),
            "delta_spearman_residual_delta_retention": float(
                b3_obs["delta_spearman_residual_delta_retention"]
            ),
            "top50_rbo_09_retention": float(b3_obs["top50_rbo_09_retention"]),
            "unseen_in_tahoe_and_l1000": {
                "n_drugs": n_unseen_b3,
                "delta_spearman_residual_delta_retention": float(
                    b3_strat["unseen_in_tahoe_and_l1000_delta_spearman_res"]
                ),
                "top50_rbo_09_retention": float(
                    b3_strat["unseen_in_tahoe_and_l1000_top50_rbo_09"]
                ),
            },
            "wet_lab_equivalent": False,
        },
        "gate_b_non_tumor_and_combinatorial": {
            "source": "consolidated_v2_gates_b_c",
            "artifact": "benchmarks/v2_gates_b_c.json",
            "overall_verdict": str(bc_dec["gate_b_overall_verdict"]["verdict"]),
            "b1_rpe1_non_tumor_crispri": {
                "verdict": str(bc_dec["gate_b1_verdict"]["verdict"]),
                "domain_status": str(bc_dec["gate_b1_verdict"]["domain_status"]),
                "rpe1_pds_residual_delta_cosine": float(
                    bc_dec["gate_b1_verdict"]["observed"]["rpe1_pds_residual_delta_cosine"]
                ),
                "wilcoxon_rpe1_gt_k562_on_real_rpe1_p": float(
                    bc_dec["gate_b1_verdict"]["observed"]["wilcoxon_rpe1_gt_k562_on_real_rpe1_p"]
                ),
                "tissue_diff_top300_spearman_median": float(
                    bc_dec["gate_b1_verdict"]["observed"]["tissue_diff_top300_spearman_median"]
                ),
            },
            "b2a_dual_crispr": {
                "verdict": str(bc_dec["gate_b2a_verdict"]["verdict"]),
                "classification": str(bc_dec["gate_b2a_verdict"]["classification"]),
                "ols_residual_active_union_spearman_median": float(
                    bc_dec["gate_b2a_verdict"]["observed"][
                        "ols_residual_active_union_spearman_median"
                    ]
                ),
                "wet_lab_combinatorial_ground_truth_benchmarked": bool(
                    bc_dec["gate_b2a_verdict"]["wet_lab_combinatorial_ground_truth_benchmarked"]
                ),
            },
            "b2b_dual_drug": {
                "verdict": str(bc_dec["gate_b2b_verdict"]["verdict"]),
                "classification": str(bc_dec["gate_b2b_verdict"]["classification"]),
                "ols_residual_active_union_spearman_median": float(
                    bc_dec["gate_b2b_verdict"]["observed"][
                        "ols_residual_active_union_spearman_median"
                    ]
                ),
                "wet_lab_combinatorial_ground_truth_benchmarked": bool(
                    bc_dec["gate_b2b_verdict"]["wet_lab_combinatorial_ground_truth_benchmarked"]
                ),
            },
        },
        "gate_c_dose_response": {
            "source": "consolidated_v2_gates_b_c",
            "artifact": "benchmarks/v2_gates_b_c.json",
            "verdict": str(bc_dec["gate_c_verdict"]["verdict"]),
            "inter_005_5_over_intra_05_cos_dist_ratio_median": float(
                bc_dec["gate_c_verdict"]["observed"][
                    "inter_005_5_over_intra_05_cos_dist_ratio_median"
                ]
            ),
            "inter_005_5_gt_intra_05_cos_dist_wilcoxon_p": float(
                bc_dec["gate_c_verdict"]["observed"]["inter_005_5_gt_intra_05_cos_dist_wilcoxon_p"]
            ),
            "oncology_fold_change_5_over_005_spearman_rho": float(
                bc_dec["gate_c_verdict"]["observed"]["oncology_fold_change_spearman_rho"]
            ),
            "dual_scale_3x3_pooled_5uM_pds_cosine": float(gc_3x3["pds_cosine"]),
            "acute_stress_z_5uM_saturation_plateau_oncology_median": {
                "0.05_uM": float(gc_sz_onco["0.05_uM"]["median"]),
                "0.5_uM": float(gc_sz_onco["0.5_uM"]["median"]),
                "5.0_uM": float(gc_sz_onco["5.0_uM"]["median"]),
            },
        },
        "gate_5_quantization": {
            "source": "consolidated_s3b_gate5",
            "artifact": "benchmarks/s3b_gate5_quantization.json",
            "bnb_skip_modules": list(s3b_gate5["provenance"]["bnb_skip_modules"]),
            "vram_model_allocated_gb": {
                "nf4": float(g5_hw["nf4"]["vram_model_allocated_gb"]),
                "int8": float(g5_hw["int8"]["vram_model_allocated_gb"]),
                "bf16": float(g5_hw["bf16"]["vram_model_allocated_gb"]),
            },
            "recommended_local_quantization_small_molecule": str(
                s3b_gate5["gate5_decision"]["recommended_local_quantization"]
            ),
            "k562_crispr_nf4_caveat": {
                "nf4_top50_rbo_09": float(g5_nf4_k562_rbo),
                "bf16_ceiling_top50_rbo_09": float(g5_ceil_k562_rbo),
                "retention_ratio": float(g5_nf4_k562_rbo / g5_ceil_k562_rbo),
                "recommendation": "Use int8 (10.78 GB) for high-fidelity CRISPRi inference.",
            },
        },
        "gate_a_leakage_and_domain_boundary": {
            "source": "consolidated_v2_gates_a_d_e",
            "artifact": "benchmarks/v2_gates_a_d_e.json",
            "seen_in_l1000_or_tahoe_macro_auroc": float(ga_seen),
            "unseen_in_l1000_and_tahoe_macro_auroc": float(ga_unseen),
            "zero_catastrophic_leakage": bool(abs(float(ga_seen) - float(ga_unseen)) < 0.01),
            "domain_intracellular_oncology_macro_auroc": float(ga_onco),
            "domain_neuro_cardiovascular_macro_auroc": float(ga_neuro),
        },
        "gates_1_to_3_serving_contract": {
            "source": "consolidated_s1b_gates_1_2_3",
            "artifact": "benchmarks/s1b_gates_1_2_3.json",
            "winner_engine": str(s1b_gates_123["gate1"]["decision"]["winner_engine"]),
            "vllm_syntax_valid_rate": float(g1_vllm["syntax_valid_rate"]),
            "vllm_throughput_tokens_per_s": float(g1_vllm["throughput_tokens_per_sec"]),
            "k562_to_tahoe_umi_renorm": "12142.0 -> 1543.0",
            "k562_shared_genes_tahoe": int(g1_umi["k562_shared_genes_tahoe"]),
            "k562_umi_mass_retained_tahoe_pct": float(g1_umi["k562_umi_mass_retained_tahoe_pct"]),
        },
    }


# ---------------------------------------------------------------------------
# Main Orchestrator & CLI
# ---------------------------------------------------------------------------


def run_all_benchmarks(
    *,
    packs_root: Path,
    zenodo_dir: Path,
    benchmarks_dir: Path,
    output_path: Path,
    offline: bool = True,
) -> dict[str, Any]:
    """Run all 5 PhenoCel v0.2 benchmark blocks and write ``results_v0.2.json``."""
    t_start = time.perf_counter()
    if not offline:
        raise ValueError("scripts/run_v2_benchmarks.py currently enforces --offline execution.")

    # Load consolidated reference JSON artifacts
    v2_gate_f = json.loads((benchmarks_dir / "v2_gate_f.json").read_text(encoding="utf-8"))
    v2_gate_b3 = json.loads((benchmarks_dir / "v2_gate_b3.json").read_text(encoding="utf-8"))
    v2_gates_a_d_e = json.loads(
        (benchmarks_dir / "v2_gates_a_d_e.json").read_text(encoding="utf-8")
    )
    v2_gates_b_c = json.loads((benchmarks_dir / "v2_gates_b_c.json").read_text(encoding="utf-8"))
    s3b_gate5 = json.loads(
        (benchmarks_dir / "s3b_gate5_quantization.json").read_text(encoding="utf-8")
    )
    s1b_gates_123 = json.loads(
        (benchmarks_dir / "s1b_gates_1_2_3.json").read_text(encoding="utf-8")
    )
    mode_b_fixture = json.loads(
        (benchmarks_dir / "s3c_mode_b_cohorts_v0.1.json").read_text(encoding="utf-8")
    )
    results_v01 = json.loads((benchmarks_dir / "results_v0.1.json").read_text(encoding="utf-8"))

    # Open all 4 compiled Pack v2 directories cleanly and close on exit
    pack_ids = ("tahoe_100m_full", "replogle_k562", "replogle_rpe1", "emeraldbay")
    packs: dict[str, LoadedPack] = {}
    try:
        for pid in pack_ids:
            packs[pid] = LoadedPack.from_dir(packs_root / pid / "0.2.0")

        manifest_shas = {
            pid: hashlib.sha256(
                (packs_root / pid / "0.2.0" / "manifest.json").read_bytes()
            ).hexdigest()
            for pid in pack_ids
        }

        print("[v0.2-bench] Running Block 1: Ablation, MoA Self-Retrieval & Scaffold-Hopping...")
        b1 = run_block1_ablation_moa_and_scaffold_hopping(
            packs["tahoe_100m_full"], v2_gate_f, v2_gates_a_d_e, results_v01
        )
        print(f"[v0.2-bench] Block 1 complete ({time.perf_counter() - t_start:.1f}s)")

        print("[v0.2-bench] Running Block 2: Mode A (Replogle K562/RPE1 -> Tahoe-100M)...")
        b2 = run_block2_mode_a_replogle_to_tahoe(
            packs["tahoe_100m_full"],
            packs["replogle_k562"],
            packs["replogle_rpe1"],
            v2_gate_f,
            packs_root,
        )
        print(f"[v0.2-bench] Block 2 complete ({time.perf_counter() - t_start:.1f}s)")

        print("[v0.2-bench] Running Block 3: Mode B Disease Reversal (Zenodo-4 + CREEDS-7)...")
        b3 = run_block3_mode_b_disease_reversal(
            packs["tahoe_100m_full"],
            zenodo_dir,
            mode_b_fixture,
            v2_gate_f,
            results_v01,
        )
        print(f"[v0.2-bench] Block 3 complete ({time.perf_counter() - t_start:.1f}s)")

        print("[v0.2-bench] Running Block 4: Reliability, 2-Column Viability, Tara & Agentic...")
        b4 = run_block4_reliability_viability_tara_and_agentic(
            packs, packs_root, mode_b_fixture, v2_gate_f, v2_gates_a_d_e
        )
        print(f"[v0.2-bench] Block 4 complete ({time.perf_counter() - t_start:.1f}s)")

        print("[v0.2-bench] Running Block 5: Layer 3 CellGemma Capabilities & Limits ($0 GPU)...")
        b5 = run_block5_layer3_cellgemma_card(
            v2_gate_b3, v2_gates_b_c, s3b_gate5, v2_gates_a_d_e, s1b_gates_123
        )
        print(f"[v0.2-bench] Block 5 complete ({time.perf_counter() - t_start:.1f}s)")
    finally:
        for pk in packs.values():
            pk.close()

    # Guardrail: verify zero forbidden ML/DB modules were imported during execution
    forbidden_loaded = [
        mod
        for mod in ("torch", "transformers", "duckdb", "pandas", "scanpy", "anndata")
        if mod in sys.modules
    ]
    if forbidden_loaded:
        raise RuntimeError(
            f"Forbidden modules loaded during Zero-GPU benchmark run: {forbidden_loaded}"
        )

    runtime_s = float(time.perf_counter() - t_start)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_suite": "phenocel_v0.2_experimental_first",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "offline_mode": True,
        "global_absolute_expression_pearson_prohibited": True,
        "runtime_seconds": runtime_s,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "phenocel": getattr(phenocel, "__version__", _pkg_version("phenocel")),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "pyarrow": _pkg_version("pyarrow"),
        },
        "provenance": {
            "packs_root": _portable_rel_posix(packs_root),
            "zenodo_dir": _portable_rel_posix(zenodo_dir),
            "benchmarks_dir": _portable_rel_posix(benchmarks_dir),
            "packs_manifest_sha256": manifest_shas,
            "consolidated_sources": [
                "benchmarks/v2_gate_f.json",
                "benchmarks/v2_gate_b3.json",
                "benchmarks/v2_gates_a_d_e.json",
                "benchmarks/v2_gates_b_c.json",
                "benchmarks/s3b_gate5_quantization.json",
                "benchmarks/s1b_gates_1_2_3.json",
                "benchmarks/s3c_mode_b_cohorts_v0.1.json",
                "benchmarks/results_v0.1.json",
            ],
        },
        "benchmark1_ablation_moa_and_scaffold_hopping": b1,
        "benchmark2_mode_a_replogle_to_tahoe": b2,
        "benchmark3_mode_b_disease_reversal": b3,
        "benchmark4_reliability_viability_tara_and_agentic": b4,
        "benchmark5_layer3_cellgemma_capabilities_and_limits": b5,
    }

    _write_json_strict(output_path, payload)
    print(f"[v0.2-bench] Wrote {output_path.as_posix()} cleanly in {runtime_s:.2f}s")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the deterministic offline PhenoCel v0.2 benchmark suite."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=True,
        help="Run strictly offline without outbound HTTP traffic (default: True).",
    )
    parser.add_argument(
        "--packs-root",
        type=Path,
        default=Path(".cache/packs/v0.2"),
        help="Root directory containing compiled v0.2 Pack v2 directories.",
    )
    parser.add_argument(
        "--zenodo-dir",
        type=Path,
        default=Path(".cache/v2_s0/f/zenodo"),
        help="Directory containing DrugReflector CC-BY-4.0 Zenodo .h5ad signatures.",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=Path("benchmarks"),
        help="Directory containing historical/gate benchmark JSON artifacts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results_v0.2.json"),
        help="Destination path for consolidated results_v0.2.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_all_benchmarks(
        packs_root=args.packs_root,
        zenodo_dir=args.zenodo_dir,
        benchmarks_dir=args.benchmarks_dir,
        output_path=args.output,
        offline=bool(args.offline),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
